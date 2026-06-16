from __future__ import annotations

from dataclasses import dataclass

import numpy as np


EPS = 1e-8


@dataclass(slots=True)
class MetricMaps:
    laplacian_var: np.ndarray
    tenengrad: np.ndarray
    high_frequency: np.ndarray
    local_contrast: np.ndarray
    blur_effect_focus: np.ndarray | None = None

    def as_dict(self) -> dict[str, np.ndarray]:
        data = {
            "laplacian_var": self.laplacian_var,
            "tenengrad": self.tenengrad,
            "high_frequency": self.high_frequency,
            "local_contrast": self.local_contrast,
        }
        if self.blur_effect_focus is not None:
            data["blur_effect_focus"] = self.blur_effect_focus
        return data


def robust_normalize(image: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(arr, [p_low, p_high])
    return np.clip((arr - lo) / max(float(hi - lo), EPS), 0.0, 1.0).astype(np.float32)


def patch_slices(height: int, width: int, patch_size: int) -> list[tuple[slice, slice]]:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    patches: list[tuple[slice, slice]] = []
    for y0 in range(0, height - patch_size + 1, patch_size):
        for x0 in range(0, width - patch_size + 1, patch_size):
            patches.append((slice(y0, y0 + patch_size), slice(x0, x0 + patch_size)))
    if not patches:
        size = min(height, width)
        patches.append((slice(0, size), slice(0, size)))
    return patches


def infer_grid_shape(height: int, width: int, patch_size: int) -> tuple[int, int]:
    rows = max(1, (height - patch_size) // patch_size + 1)
    cols = max(1, (width - patch_size) // patch_size + 1)
    return rows, cols


def _laplacian(patch: np.ndarray) -> np.ndarray:
    padded = np.pad(patch, 1, mode="edge")
    center = padded[1:-1, 1:-1]
    return (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * center
    )


def _sobel_energy(patch: np.ndarray) -> float:
    padded = np.pad(patch, 1, mode="edge")
    gx = (
        -padded[:-2, :-2]
        - 2.0 * padded[1:-1, :-2]
        - padded[2:, :-2]
        + padded[:-2, 2:]
        + 2.0 * padded[1:-1, 2:]
        + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2]
        - 2.0 * padded[:-2, 1:-1]
        - padded[:-2, 2:]
        + padded[2:, :-2]
        + 2.0 * padded[2:, 1:-1]
        + padded[2:, 2:]
    )
    return float(np.mean(gx * gx + gy * gy))


def _box_blur_3x3(image: np.ndarray) -> np.ndarray:
    padded = np.pad(image, 1, mode="edge")
    total = np.zeros_like(image, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            total += padded[dy : dy + image.shape[0], dx : dx + image.shape[1]]
    return total / 9.0


def compute_patch_metric_maps(
    image: np.ndarray,
    patch_size: int,
    include_blur_effect: bool = False,
) -> MetricMaps:
    normalized = robust_normalize(image)
    height, width = normalized.shape
    grid_shape = infer_grid_shape(height, width, patch_size)
    slices = patch_slices(height, width, patch_size)

    lap = np.zeros(len(slices), dtype=np.float32)
    ten = np.zeros(len(slices), dtype=np.float32)
    high = np.zeros(len(slices), dtype=np.float32)
    contrast = np.zeros(len(slices), dtype=np.float32)
    blur_focus = np.zeros(len(slices), dtype=np.float32) if include_blur_effect else None

    for idx, (ys, xs) in enumerate(slices):
        patch = normalized[ys, xs]
        lap_response = _laplacian(patch)
        lap[idx] = float(np.var(lap_response))
        ten[idx] = _sobel_energy(patch)
        high[idx] = float(np.mean((patch - _box_blur_3x3(patch)) ** 2))
        q10, q90 = np.percentile(patch, [10.0, 90.0])
        contrast[idx] = float(q90 - q10)
        if blur_focus is not None:
            try:
                from skimage.measure import blur_effect

                blur_focus[idx] = float(1.0 - blur_effect(patch))
            except Exception:
                blur_focus[idx] = np.nan

    def shaped(values: np.ndarray) -> np.ndarray:
        return values.reshape(grid_shape)

    return MetricMaps(
        laplacian_var=shaped(lap),
        tenengrad=shaped(ten),
        high_frequency=shaped(high),
        local_contrast=shaped(contrast),
        blur_effect_focus=shaped(blur_focus) if blur_focus is not None else None,
    )


def normalize_metric_stack(metric_stack: np.ndarray) -> np.ndarray:
    values = metric_stack[np.isfinite(metric_stack)]
    if values.size == 0:
        return np.zeros_like(metric_stack, dtype=np.float32)
    lo, hi = np.percentile(values, [5.0, 95.0])
    return np.clip((metric_stack - lo) / max(float(hi - lo), EPS), 0.0, 1.0).astype(np.float32)


def combine_metric_maps(
    metric_maps_by_z: list[MetricMaps],
    metric_weights: dict[str, float] | None = None,
) -> np.ndarray:
    metric_names = list(metric_maps_by_z[0].as_dict().keys())
    normalized_metrics = []
    weights = []
    for name in metric_names:
        weight = 1.0 if metric_weights is None else float(metric_weights.get(name, 1.0))
        if weight <= 0.0:
            continue
        stack = np.stack([m.as_dict()[name] for m in metric_maps_by_z], axis=0)
        normalized_metrics.append(normalize_metric_stack(stack))
        weights.append(weight)
    if not normalized_metrics:
        shape = metric_maps_by_z[0].laplacian_var.shape
        return np.zeros((len(metric_maps_by_z), *shape), dtype=np.float32)
    stacked = np.stack(normalized_metrics, axis=0)
    weight_arr = np.asarray(weights, dtype=np.float32).reshape((-1, 1, 1, 1))
    return np.nansum(stacked * weight_arr, axis=0).astype(np.float32) / max(float(sum(weights)), EPS)


def signal_to_noise_proxy(image: np.ndarray) -> float:
    arr = robust_normalize(image)
    signal = float(np.percentile(arr, 95.0) - np.percentile(arr, 5.0))
    noise = float(np.median(np.abs(arr - np.median(arr))) * 1.4826)
    return signal / max(noise, EPS)
