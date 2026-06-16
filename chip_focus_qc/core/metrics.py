from __future__ import annotations

import numpy as np


def z_map_smoothness(z_map: np.ndarray) -> float:
    """Return 1 for smooth maps and values near 0 for noisy maps."""

    arr = np.asarray(z_map, dtype=np.float32)
    if arr.size <= 1:
        return 1.0
    dy = np.abs(np.diff(arr, axis=0)).mean() if arr.shape[0] > 1 else 0.0
    dx = np.abs(np.diff(arr, axis=1)).mean() if arr.shape[1] > 1 else 0.0
    return float(1.0 / (1.0 + dx + dy))


def block_artifact_score(image: np.ndarray, patch_size: int, patch_stride: int) -> float:
    """Estimate boundary artifacts by comparing patch-boundary gradients to global gradients."""

    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2 or min(arr.shape) < 3:
        return 0.0
    gy, gx = np.gradient(arr)
    grad = np.sqrt(gx * gx + gy * gy)
    global_grad = float(np.mean(grad)) + 1e-8
    lines = []
    step = max(1, patch_stride)
    for y in range(step, arr.shape[0], step):
        lines.append(float(np.mean(grad[max(0, y - 1) : min(arr.shape[0], y + 1), :])))
    for x in range(step, arr.shape[1], step):
        lines.append(float(np.mean(grad[:, max(0, x - 1) : min(arr.shape[1], x + 1)])))
    if not lines:
        return 0.0
    return float(max(0.0, np.mean(lines) / global_grad - 1.0))


def saturation_fraction(stack: np.ndarray, low: float = 0.001, high: float = 0.999) -> float:
    arr = np.asarray(stack, dtype=np.float32)
    lo, hi = np.percentile(arr, [1.0, 99.0])
    if hi <= lo:
        return 1.0
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return float(np.mean((norm <= low) | (norm >= high)))


def low_signal_score(stack: np.ndarray) -> float:
    arr = np.asarray(stack, dtype=np.float32)
    p5, p95 = np.percentile(arr, [5.0, 95.0])
    spread = float(p95 - p5)
    scale = float(np.percentile(arr, 99.0) - np.percentile(arr, 1.0)) + 1e-8
    return float(1.0 - np.clip(spread / scale, 0.0, 1.0))


def texture_density(image: np.ndarray) -> float:
    arr = np.asarray(image, dtype=np.float32)
    gy, gx = np.gradient(arr)
    grad = np.sqrt(gx * gx + gy * gy)
    threshold = np.percentile(grad, 75.0)
    return float(np.mean(grad > threshold))


def edge_density(image: np.ndarray) -> float:
    arr = np.asarray(image, dtype=np.float32)
    gy, gx = np.gradient(arr)
    grad = np.sqrt(gx * gx + gy * gy)
    threshold = np.percentile(grad, 90.0)
    return float(np.mean(grad > threshold))
