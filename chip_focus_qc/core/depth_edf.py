"""Per-pixel depth-map extended depth of field (EDF) — the default focus engine.

For every pixel we find the z-plane where the local image is sharpest, build a
smooth depth map from those choices, and take each output pixel from its depth
(linearly interpolated between the two nearest planes). Unlike patch fusion this
follows thin, long structures such as myotubes that cross several depths.

Design choices:
  * Raw intensities are preserved: output pixels are (interpolated) original
    values, never percentile-clipped or rescaled.
  * Streaming over z: only a few full-size 2D arrays live on the device at once,
    so large 20x stacks fit on the GPU.
  * Backend: PyTorch on CUDA when available, PyTorch CPU (multi-threaded) next,
    SciPy as the last fallback. All three give the same result up to float noise.

Focus measure: local energy of the Laplacian of a lightly denoised plane.
Depth regularisation: confidence-weighted (normalised) Gaussian smoothing, so
noisy argmax choices in empty background do not create flicker; low-support
regions fall back to a wider smoothing scale.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass

import numpy as np

LOGGER = logging.getLogger(__name__)
EPS = 1e-12

#: detail level -> (noise sigma, focus window sigma, depth smoothing sigma), in pixels
#: at ~0.74 um/px (10x). Scaled for other pixel sizes / very large images.
DETAIL_PRESETS: dict[str, tuple[float, float, float]] = {
    "standard": (1.0, 6.0, 8.0),
    "maximum": (0.8, 4.0, 5.0),
}


@dataclass(slots=True)
class EDFResult:
    image: np.ndarray  # float32, raw intensity units
    depth: np.ndarray  # float32 fractional z index per pixel
    confidence: np.ndarray  # float32 in [0, 1]: how clearly one depth is sharpest
    best_plane_index: int
    best_plane: np.ndarray  # float32 raw best single plane
    tissue_mask: np.ndarray  # bool: pixels with real structure (used for checks)
    sharpness_edf: float
    sharpness_best_plane: float
    edge_depth_fraction: float  # tissue share whose sharpest plane is the first/last plane
    tissue_confidence: float
    backend: str
    runtime_seconds: float

    @property
    def sharpness_gain(self) -> float:
        """Relative sharpness gain of the EDF over the best single plane."""

        return float(self.sharpness_edf / max(self.sharpness_best_plane, EPS) - 1.0)


# --------------------------------------------------------------------------- backends


class _NumpyOps:
    name = "numpy_scipy_cpu"

    def __init__(self) -> None:
        from scipy import ndimage

        self._ndi = ndimage

    def asarray(self, a: np.ndarray):
        return np.asarray(a, dtype=np.float32)

    def to_numpy(self, a) -> np.ndarray:
        return np.asarray(a, dtype=np.float32)

    def zeros(self, shape):
        return np.zeros(shape, dtype=np.float32)

    def gauss(self, a, sigma: float):
        return self._ndi.gaussian_filter(a, sigma, mode="reflect").astype(np.float32, copy=False)

    def laplace(self, a):
        return self._ndi.laplace(a, mode="reflect").astype(np.float32, copy=False)

    def gradient_energy(self, a):
        gy, gx = np.gradient(a)
        return gy * gy + gx * gx


class _TorchOps:
    def __init__(self, device: str) -> None:
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.name = "torch_cuda" if self.device.type == "cuda" else "torch_cpu"
        self._kernels: dict[float, object] = {}
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=self.device)
        self._lap = lap.reshape(1, 1, 3, 3)

    def asarray(self, a: np.ndarray):
        return self.torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=self.device)

    def to_numpy(self, a) -> np.ndarray:
        return a.detach().to("cpu").numpy().astype(np.float32, copy=False)

    def zeros(self, shape):
        return self.torch.zeros(shape, dtype=self.torch.float32, device=self.device)

    def _kernel(self, sigma: float):
        key = round(float(sigma), 4)
        if key not in self._kernels:
            radius = max(1, int(math.ceil(4.0 * sigma)))
            x = self.torch.arange(-radius, radius + 1, dtype=self.torch.float32, device=self.device)
            k = self.torch.exp(-(x * x) / (2.0 * sigma * sigma))
            self._kernels[key] = (k / k.sum(), radius)
        return self._kernels[key]

    def gauss(self, a, sigma: float):
        F = self.torch.nn.functional
        k, r = self._kernel(sigma)
        x = a[None, None]
        h, w = a.shape
        # Reflect padding needs pad < dim; clamp for tiny images (tests).
        ry, rx = min(r, h - 1), min(r, w - 1)
        x = F.pad(x, (0, 0, ry, ry), mode="reflect") if ry > 0 else x
        ky = k[r - ry : r + ry + 1] if ry < r else k
        x = F.conv2d(x, (ky / ky.sum()).reshape(1, 1, -1, 1))
        x = F.pad(x, (rx, rx, 0, 0), mode="reflect") if rx > 0 else x
        kx = k[r - rx : r + rx + 1] if rx < r else k
        x = F.conv2d(x, (kx / kx.sum()).reshape(1, 1, 1, -1))
        return x[0, 0]

    def laplace(self, a):
        F = self.torch.nn.functional
        x = F.pad(a[None, None], (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x, self._lap)[0, 0]

    def gradient_energy(self, a):
        gy, gx = self.torch.gradient(a)
        return gy * gy + gx * gx


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def select_backend(device: str = "auto", memory_fraction: float = 0.70, cpu_fraction: float = 0.70):
    """Pick GPU when available, else CPU. ``device``: auto | cuda | cpu | numpy."""

    device = (device or "auto").lower()
    if device in ("auto", "cuda", "gpu") and _torch_available():
        import torch

        if torch.cuda.is_available():
            try:
                torch.cuda.set_per_process_memory_fraction(float(memory_fraction), 0)
            except Exception:  # already set / unsupported: harmless
                pass
            return _TorchOps("cuda:0")
        if device in ("cuda", "gpu"):
            LOGGER.warning("CUDA requested but not available; using CPU")
    if device in ("auto", "cpu", "cuda", "gpu") and _torch_available():
        import torch

        threads = max(1, int((os.cpu_count() or 1) * float(cpu_fraction)))
        try:
            torch.set_num_threads(threads)
        except Exception:
            pass
        return _TorchOps("cpu")
    return _NumpyOps()


# --------------------------------------------------------------------------- algorithm


def _scaled_sigmas(detail: str, height: int, width: int, pixel_size_um: float | None) -> tuple[float, float, float]:
    noise, window, smooth = DETAIL_PRESETS.get(detail, DETAIL_PRESETS["standard"])
    scale = 1.0
    if pixel_size_um and pixel_size_um > 0:
        # Keep the physical window roughly constant (presets tuned at 0.74 um/px),
        # but never shrink it below the 10x preset: small windows get noisy.
        scale = float(np.clip(0.74 / pixel_size_um, 1.0, 2.0))
    elif min(height, width) > 2500:
        scale = 1.5
    return noise, window * scale, smooth * scale


def depth_map_edf(
    stack: np.ndarray,
    *,
    detail: str = "standard",
    device: str = "auto",
    pixel_size_um: float | None = None,
    ops=None,
) -> EDFResult:
    """Fuse a [Z, Y, X] stack into one all-in-focus image (raw intensity units)."""

    started = time.perf_counter()
    arr = np.asarray(stack, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError("stack must have shape [Z, Y, X]")
    z_count, height, width = arr.shape
    ops = ops or select_backend(device)
    s_noise, s_window, s_smooth = _scaled_sigmas(detail, height, width, pixel_size_um)

    if z_count == 1:
        plane = arr[0].copy()
        mask = _tissue_mask_np(plane)
        return EDFResult(
            image=plane, depth=np.zeros((height, width), np.float32),
            confidence=np.ones((height, width), np.float32), best_plane_index=0, best_plane=plane,
            tissue_mask=mask, sharpness_edf=1.0, sharpness_best_plane=1.0, edge_depth_fraction=0.0,
            tissue_confidence=1.0, backend=ops.name, runtime_seconds=time.perf_counter() - started,
        )

    # Pass 1 (streaming): per-pixel max focus, its z, running sum; per-plane mean focus.
    best_val = best_idx = sum_val = None
    plane_scores = np.zeros(z_count, dtype=np.float64)
    for z in range(z_count):
        p = ops.asarray(arr[z])
        lap = ops.laplace(ops.gauss(p, s_noise))
        fm = ops.gauss(lap * lap, s_window)
        plane_scores[z] = float(fm.mean())
        if best_val is None:
            best_val, sum_val = fm, fm.clone() if hasattr(fm, "clone") else fm.copy()
            best_idx = ops.zeros((height, width))
        else:
            better = fm > best_val
            best_idx = best_idx * (~better) + better * float(z)
            best_val = best_val * (~better) + fm * better
            sum_val = sum_val + fm

    mean_val = sum_val / float(z_count)
    confidence = (best_val - mean_val) / (best_val + EPS)  # 0 = flat focus curve, ->1 = sharp peak
    # Tissue: where the sharpest plane shows clearly more structure than typical.
    focus_np = ops.to_numpy(best_val)
    tissue_np = _tissue_mask_from_focus(focus_np)

    # Depth regularisation: normalised convolution with confidence^2 weights.
    weight = confidence * confidence * ops.asarray(tissue_np.astype(np.float32) * 0.9 + 0.1)
    support = ops.gauss(weight, s_smooth)
    fine = ops.gauss(best_idx * weight, s_smooth) / (support + EPS)
    wide_w = ops.gauss(weight, 4.0 * s_smooth)
    wide = ops.gauss(best_idx * weight, 4.0 * s_smooth) / (wide_w + EPS)
    k = float(np.median(ops.to_numpy(weight))) * 0.5 + 1e-6
    alpha = support / (support + k)
    depth = alpha * fine + (1.0 - alpha) * wide
    depth = depth.clamp(0.0, z_count - 1.0) if hasattr(depth, "clamp") else np.clip(depth, 0.0, z_count - 1.0)

    # Pass 2 (streaming): linear interpolation between the two nearest planes.
    image = ops.zeros((height, width))
    for z in range(z_count):
        w = 1.0 - (depth - float(z)).abs() if hasattr(depth, "abs") else 1.0 - np.abs(depth - float(z))
        w = w.clamp(min=0.0) if hasattr(w, "clamp") else np.maximum(w, 0.0)
        image = image + ops.asarray(arr[z]) * w

    best_plane_index = int(np.argmax(plane_scores))
    best_plane = arr[best_plane_index].copy()
    image_np = ops.to_numpy(image)
    depth_np = ops.to_numpy(depth)
    conf_np = np.clip(ops.to_numpy(confidence), 0.0, 1.0)

    sharp_edf = _masked_sharpness(ops, image_np, tissue_np, s_noise)
    sharp_best = _masked_sharpness(ops, best_plane, tissue_np, s_noise)
    tissue_depth = depth_np[tissue_np] if np.any(tissue_np) else depth_np.ravel()
    edge_fraction = float(np.mean((tissue_depth < 0.5) | (tissue_depth > z_count - 1.5)))
    tissue_conf = float(np.mean(conf_np[tissue_np])) if np.any(tissue_np) else float(np.mean(conf_np))

    return EDFResult(
        image=image_np, depth=depth_np, confidence=conf_np, best_plane_index=best_plane_index,
        best_plane=best_plane, tissue_mask=tissue_np, sharpness_edf=sharp_edf,
        sharpness_best_plane=sharp_best, edge_depth_fraction=edge_fraction,
        tissue_confidence=tissue_conf, backend=ops.name,
        runtime_seconds=time.perf_counter() - started,
    )


def _tissue_mask_from_focus(focus: np.ndarray) -> np.ndarray:
    """Pixels whose best focus energy is well above the image's typical level."""

    flat = focus[:: max(1, focus.shape[0] // 256), :: max(1, focus.shape[1] // 256)]
    thr = float(np.percentile(flat, 50))
    return focus > thr


def _tissue_mask_np(plane: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    sm = ndimage.gaussian_filter(plane.astype(np.float32), 1.0)
    fm = ndimage.gaussian_filter(ndimage.laplace(sm) ** 2, 6.0)
    return _tissue_mask_from_focus(fm)


def _masked_sharpness(ops, image: np.ndarray, mask: np.ndarray, s_noise: float) -> float:
    t = ops.gauss(ops.asarray(image), s_noise)
    energy = ops.to_numpy(ops.gradient_energy(t))
    return float(np.mean(energy[mask])) if np.any(mask) else float(np.mean(energy))
