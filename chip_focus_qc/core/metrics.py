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


# --- Comparison metrics: fused image vs best single z-plane ------------------


def focus_energy_map(image: np.ndarray) -> np.ndarray:
    """Tenengrad-style gradient energy map (higher = sharper)."""

    arr = np.asarray(image, dtype=np.float32)
    gy, gx = np.gradient(arr)
    return (gx * gx + gy * gy).astype(np.float32)


def tenengrad_focus(image: np.ndarray) -> float:
    """Scalar focus score (mean gradient energy) for a 2D image."""

    return float(np.mean(focus_energy_map(image)))


def _center_edge_masks(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean (center, edge) masks. Center = inner 50% box."""

    h, w = shape
    cy0, cy1 = h // 4, h - h // 4
    cx0, cx1 = w // 4, w - w // 4
    center = np.zeros(shape, dtype=bool)
    center[max(cy0, 0):max(cy1, cy0 + 1), max(cx0, 0):max(cx1, cx0 + 1)] = True
    return center, ~center


def regional_focus_scores(image: np.ndarray) -> dict[str, float]:
    """Focus score over the whole image and over center/edge regions."""

    energy = focus_energy_map(image)
    if energy.ndim != 2:
        return {"overall": 0.0, "central": 0.0, "edge": 0.0}
    center_mask, edge_mask = _center_edge_masks(energy.shape)
    return {
        "overall": float(np.mean(energy)),
        "central": float(np.mean(energy[center_mask])) if center_mask.any() else 0.0,
        "edge": float(np.mean(energy[edge_mask])) if edge_mask.any() else 0.0,
    }


def _relative_improvement(fused: float, baseline: float) -> float:
    return float((fused - baseline) / (abs(baseline) + 1e-8))


def focus_improvement_over_best_z(fused_image: np.ndarray, best_z_image: np.ndarray) -> dict[str, float]:
    """Relative focus improvement of the fused image over the best single z-plane.

    Positive values mean the fused image is sharper than the best single plane.
    """

    fused = regional_focus_scores(fused_image)
    base = regional_focus_scores(best_z_image)
    return {
        "overall": _relative_improvement(fused["overall"], base["overall"]),
        "central": _relative_improvement(fused["central"], base["central"]),
        "edge": _relative_improvement(fused["edge"], base["edge"]),
    }


def high_confidence_area_fraction(confidence_map: np.ndarray, threshold: float) -> float:
    arr = np.asarray(confidence_map, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr >= threshold))


def unresolved_area_fraction(confidence_map: np.ndarray, min_confidence: float) -> float:
    arr = np.asarray(confidence_map, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr < min_confidence))


def z_map_noise_score(z_map: np.ndarray) -> float:
    """Return 0 for smooth z-maps and values toward 1 for noisy/speckled maps."""

    return float(1.0 - z_map_smoothness(z_map))


# --- Phase 1.9: sharp-structure preservation metrics ------------------------


def _norm_plane(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(arr, [1.0, 99.0])
    return np.clip((arr - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)


def is_fluorescence_like(stack: np.ndarray) -> bool:
    """Heuristic: dark background with sparse bright structures (DAPI/fluorescence)."""

    z = stack.shape[0]
    plane = _norm_plane(np.asarray(stack[z // 2], dtype=np.float32))
    median = float(np.median(plane))
    p99 = float(np.percentile(plane, 99.0))
    foreground_fraction = float(np.mean(plane > median + 0.2))
    return bool(median < 0.30 and foreground_fraction < 0.30 and (p99 - median) > 0.30)


def local_win_loss_fractions(
    candidate: np.ndarray, best_z: np.ndarray, mask: np.ndarray | None = None
) -> tuple[float, float]:
    """Fraction of (masked) pixels where candidate is locally sharper / less sharp than best-z."""

    diff = focus_energy_map(candidate) - focus_energy_map(best_z)
    if mask is not None and np.any(mask):
        diff = diff[mask]
    if diff.size == 0:
        return 0.0, 0.0
    eps = 1e-7
    return float(np.mean(diff > eps)), float(np.mean(diff < -eps))


def softening_score(
    candidate: np.ndarray, best_z: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """Loss of local sharpness vs best-z (0 = no softening, higher = more softening)."""

    ec = focus_energy_map(candidate)
    eb = focus_energy_map(best_z)
    if mask is not None and np.any(mask):
        ec, eb = ec[mask], eb[mask]
    if eb.size == 0:
        return 0.0
    loss = np.maximum(eb - ec, 0.0)
    return float(np.mean(loss) / (np.mean(eb) + 1e-7))


def nuclear_sharpness_score(image: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean local gradient energy over the (cell/nuclear) mask."""

    e = focus_energy_map(image)
    if mask is not None and np.any(mask):
        return float(np.mean(e[mask]))
    return float(np.mean(e))


def segmentation_snr(image: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Downstream-relevant proxy: foreground/background separation in the cell region.

    Higher = brighter, better-separated structures (nuclei/cells) over background,
    which is what makes segmentation/counting easier. Computed as
    (mean foreground - mean background) / std(background) within the mask.
    """

    img = np.asarray(image, dtype=np.float32)
    region = img[mask] if (mask is not None and np.any(mask)) else img.ravel()
    if region.size < 16:
        return 0.0
    thr = float(np.percentile(region, 75.0))
    fg = region[region >= thr]
    bg = region[region < thr]
    if fg.size == 0 or bg.size == 0:
        return 0.0
    return float((float(np.mean(fg)) - float(np.mean(bg))) / (float(np.std(bg)) + 1e-6))
