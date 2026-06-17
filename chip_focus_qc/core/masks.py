"""Region-aware masks used to keep focus scoring/metrics on biology, not hardware.

All masks are boolean, full image resolution. Chip walls, pillars, sharp borders
and bubbles are captured by ``hardware_edge``/``artifact`` so they can be
down-weighted. ``cell_texture`` approximates mid-frequency biological texture
before real segmentation exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chip_focus_qc.core.preprocessing import robust_normalize_plane

EPS = 1e-6


def _integral_image(image: np.ndarray) -> np.ndarray:
    ii = np.zeros((image.shape[0] + 1, image.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(image.astype(np.float64), axis=0), axis=1)
    return ii


def box_mean(image: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a (2*radius+1) box using a summed-area table (O(N))."""

    h, w = image.shape
    ii = _integral_image(image)
    r = max(1, int(radius))
    y0 = np.clip(np.arange(h) - r, 0, h)
    y1 = np.clip(np.arange(h) + r + 1, 0, h)
    x0 = np.clip(np.arange(w) - r, 0, w)
    x1 = np.clip(np.arange(w) + r + 1, 0, w)
    area = ((y1 - y0)[:, None] * (x1 - x0)[None, :]).astype(np.float64)
    total = (
        ii[np.ix_(y1, x1)] - ii[np.ix_(y0, x1)] - ii[np.ix_(y1, x0)] + ii[np.ix_(y0, x0)]
    )
    return (total / np.maximum(area, 1.0)).astype(np.float32)


def local_std(image: np.ndarray, radius: int) -> np.ndarray:
    mean = box_mean(image, radius)
    mean_sq = box_mean(image * image, radius)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return np.sqrt(var).astype(np.float32)


def _gradient_magnitude(image: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(image.astype(np.float32))
    return np.sqrt(gx * gx + gy * gy).astype(np.float32)


@dataclass(slots=True)
class RegionMasks:
    biological_roi: np.ndarray
    cell_texture: np.ndarray
    hardware_edge: np.ndarray
    artifact: np.ndarray
    saturation: np.ndarray
    low_signal: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "biological_roi_mask": self.biological_roi,
            "cell_texture_mask": self.cell_texture,
            "hardware_edge_mask": self.hardware_edge,
            "artifact_mask": self.artifact,
            "saturation_mask": self.saturation,
            "low_signal_mask": self.low_signal,
        }

    def fractions(self) -> dict[str, float]:
        return {name: float(np.mean(mask)) for name, mask in self.as_dict().items()}


def build_region_masks(raw_stack: np.ndarray, scoring_stack: np.ndarray, config) -> RegionMasks:
    """Estimate region masks from the raw and preprocessed (scoring) stacks."""

    z, h, w = raw_stack.shape
    raw_ref = robust_normalize_plane(np.median(raw_stack, axis=0))
    texture_ref = np.max(scoring_stack, axis=0).astype(np.float32)

    small_r = max(2, int(round(min(h, w) / 256)))
    device_r = max(4, int(round(min(h, w) / 64)))

    # Saturation: near-black or near-white in the raw reference.
    saturation = (raw_ref <= 0.02) | (raw_ref >= 0.98)

    # Hardware edges: strong edges of a *blurred* image emphasize device-scale
    # structures (walls/pillars/borders/bubbles) over fine cell texture.
    blurred = box_mean(raw_ref, device_r)
    device_grad = _gradient_magnitude(blurred)
    hw_thresh = np.percentile(device_grad, config.hardware_edge_percentile)
    hardware_edge = device_grad >= hw_thresh
    # Grow hardware edges slightly so the wall vicinity is excluded too.
    hardware_edge = box_mean(hardware_edge.astype(np.float32), small_r) > 0.15

    # Local texture energy for cell-vs-flat discrimination.
    texture_std = local_std(texture_ref, small_r)
    lo = np.percentile(texture_std, config.cell_texture_low_percentile)
    hi = np.percentile(texture_std, config.cell_texture_high_percentile)
    low_signal = texture_std < np.percentile(texture_std, 35.0)

    # Bright large blobs (bubbles) -> artifacts.
    bright_blob = box_mean((raw_ref > 0.9).astype(np.float32), device_r) > 0.5
    artifact = saturation | hardware_edge | bright_blob

    # Cell texture: mid-frequency texture, away from hardware/artifacts/flat areas.
    cell_texture = (texture_std >= lo) & (texture_std <= hi) & (~hardware_edge) & (~artifact)

    # Exclude an outer frame to avoid image-border bias.
    margin = max(1, int(round(min(h, w) * 0.02)))
    frame = np.zeros((h, w), dtype=bool)
    frame[margin:h - margin, margin:w - margin] = True

    biological_roi = (~hardware_edge) & (~artifact) & (~low_signal) & frame
    if float(np.mean(biological_roi)) < 0.02:
        biological_roi = (~hardware_edge) & (~saturation) & frame
    if float(np.mean(biological_roi)) < 0.01:
        biological_roi = frame.copy()

    return RegionMasks(
        biological_roi=biological_roi,
        cell_texture=cell_texture,
        hardware_edge=hardware_edge,
        artifact=artifact,
        saturation=saturation,
        low_signal=low_signal,
    )
