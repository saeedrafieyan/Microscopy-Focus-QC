"""Preprocessing for focus *scoring* only.

These transforms improve where the focus selector looks (illumination/background
gradients from bubbles and wells bias global focus metrics). They are applied to
a separate *scoring stack*; the fused image pixels are still taken from the
robust-normalized raw intensities, so raw intensity outputs are not destroyed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-6


@dataclass(slots=True)
class PreprocessingInfo:
    enabled: bool
    background_correction: bool
    background_grid: int
    denoise_for_scoring: bool
    denoise_strength: float
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "background_correction": self.background_correction,
            "background_grid": self.background_grid,
            "denoise_for_scoring": self.denoise_for_scoring,
            "denoise_strength": self.denoise_strength,
            "notes": list(self.notes),
        }


def robust_normalize_plane(plane: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    arr = np.asarray(plane, dtype=np.float32)
    lo, hi = np.percentile(arr, [p_low, p_high])
    return np.clip((arr - lo) / max(float(hi - lo), EPS), 0.0, 1.0).astype(np.float32)


def _coarse_grid_median(image: np.ndarray, gh: int, gw: int) -> np.ndarray:
    h, w = image.shape
    ys = np.linspace(0, h, gh + 1).astype(int)
    xs = np.linspace(0, w, gw + 1).astype(int)
    grid = np.empty((gh, gw), dtype=np.float32)
    for i in range(gh):
        for j in range(gw):
            block = image[ys[i]:max(ys[i] + 1, ys[i + 1]), xs[j]:max(xs[j] + 1, xs[j + 1])]
            grid[i, j] = float(np.median(block)) if block.size else 0.0
    return grid


def _bilinear_upsample(grid: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    gh, gw = grid.shape
    h, w = shape
    if gh == 1 and gw == 1:
        return np.full(shape, grid[0, 0], dtype=np.float32)
    yi = np.linspace(0, gh - 1, h)
    xi = np.linspace(0, gw - 1, w)
    y0 = np.floor(yi).astype(int)
    y1 = np.minimum(y0 + 1, gh - 1)
    wy = (yi - y0).astype(np.float32)
    x0 = np.floor(xi).astype(int)
    x1 = np.minimum(x0 + 1, gw - 1)
    wx = (xi - x0).astype(np.float32)
    g_y0 = grid[y0]  # (h, gw)
    g_y1 = grid[y1]
    top = g_y0[:, x0] * (1 - wx) + g_y0[:, x1] * wx
    bot = g_y1[:, x0] * (1 - wx) + g_y1[:, x1] * wx
    return (top * (1 - wy)[:, None] + bot * wy[:, None]).astype(np.float32)


def estimate_background(image: np.ndarray, grid: int) -> np.ndarray:
    """Large-kernel illumination/background estimate via coarse-median + upsample."""

    h, w = image.shape
    gh = max(1, min(grid, h))
    gw = max(1, min(grid, w))
    coarse = _coarse_grid_median(image, gh, gw)
    return _bilinear_upsample(coarse, (h, w))


def _gaussian_blur_separable(image: np.ndarray, strength: float) -> np.ndarray:
    """Light separable blur for scoring-only denoising (numpy, no scipy)."""

    radius = max(1, int(round(strength * 3.0)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    sigma = max(0.5, strength * radius)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    pad = radius
    padded = np.pad(image, ((pad, pad), (0, 0)), mode="reflect")
    tmp = np.zeros_like(image)
    for k, off in zip(kernel, range(-radius, radius + 1)):
        tmp += k * padded[pad + off:pad + off + image.shape[0], :]
    padded = np.pad(tmp, ((0, 0), (pad, pad)), mode="reflect")
    out = np.zeros_like(image)
    for k, off in zip(kernel, range(-radius, radius + 1)):
        out += k * padded[:, pad + off:pad + off + image.shape[1]]
    return out.astype(np.float32)


def preprocess_plane(plane: np.ndarray, config) -> np.ndarray:
    """Return a scoring version of one plane (normalized, background-corrected)."""

    norm = robust_normalize_plane(plane)
    if config.preprocess_enabled and config.background_correction:
        background = estimate_background(norm, config.background_grid)
        corrected = norm - background
        # Re-normalize the corrected residual to [0, 1] so metric scales are stable.
        lo, hi = np.percentile(corrected, [1.0, 99.0])
        norm = np.clip((corrected - lo) / max(float(hi - lo), EPS), 0.0, 1.0).astype(np.float32)
    if config.preprocess_enabled and config.denoise_for_scoring and config.denoise_strength > 0.0:
        norm = _gaussian_blur_separable(norm, config.denoise_strength)
    return norm.astype(np.float32)


def build_scoring_stack(stack: np.ndarray, config) -> tuple[np.ndarray, PreprocessingInfo]:
    """Build the preprocessed scoring stack and record what was done."""

    notes: list[str] = []
    if not config.preprocess_enabled:
        notes.append("preprocessing_disabled")
        scoring = np.stack(
            [robust_normalize_plane(stack[z]) for z in range(stack.shape[0])], axis=0
        )
    else:
        if config.background_correction:
            notes.append(f"background_correction(grid={config.background_grid})")
        if config.denoise_for_scoring and config.denoise_strength > 0.0:
            notes.append(f"scoring_denoise(strength={config.denoise_strength})")
        scoring = np.stack(
            [preprocess_plane(stack[z], config) for z in range(stack.shape[0])], axis=0
        )
    info = PreprocessingInfo(
        enabled=config.preprocess_enabled,
        background_correction=config.preprocess_enabled and config.background_correction,
        background_grid=config.background_grid,
        denoise_for_scoring=config.preprocess_enabled and config.denoise_for_scoring,
        denoise_strength=config.denoise_strength,
        notes=notes,
    )
    return scoring.astype(np.float32), info
