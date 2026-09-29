from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.metrics import block_artifact_score, z_map_smoothness
from chip_focus_qc.metrics import EPS, MetricMaps, compute_patch_metric_maps, normalize_metric_stack
from chip_focus_qc.visualization import save_preview_png


@dataclass(frozen=True, slots=True)
class PatchGrid:
    y_positions: list[int]
    x_positions: list[int]
    patch_size: int

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.y_positions), len(self.x_positions)

    @property
    def count(self) -> int:
        rows, cols = self.shape
        return rows * cols


@dataclass(slots=True)
class FusionResult:
    fused_image: np.ndarray
    selected_z_map: np.ndarray
    selected_z_fullres: np.ndarray
    confidence_map: np.ndarray
    patch_confidence: np.ndarray
    patch_focus_scores: np.ndarray
    patch_grid: PatchGrid
    mean_fusion_confidence: float
    median_fusion_confidence: float
    unresolved_patch_fraction: float
    z_map_smoothness: float
    block_artifact_score: float
    warning_flags: list[str]
    # Phase 1.7 traceability (defaults so other algorithms need not set them).
    z_map_noise_before: float = 0.0
    z_map_noise_after: float = 0.0
    z_map_smoothness_before: float = 1.0
    z_map_smoothness_after: float = 1.0
    confidence_weighting_used: bool = False
    artifact_weighting_used: bool = False


def robust_normalize_stack(stack: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    """Normalize all z-planes using one percentile range for consistent fusion."""

    arr = np.asarray(stack, dtype=np.float32)
    lo, hi = np.percentile(arr, [p_low, p_high])
    return np.clip((arr - lo) / max(float(hi - lo), EPS), 0.0, 1.0).astype(np.float32)


def register_stack_xy(stack: np.ndarray, method: str) -> np.ndarray:
    """Optionally register z-planes in x/y against the middle z-plane."""

    if method == "none":
        return stack
    if method != "phase_cross_correlation":
        raise ValueError("registration_method must be phase_cross_correlation or none")
    try:
        from scipy.ndimage import shift as ndi_shift
        from skimage.registration import phase_cross_correlation
    except Exception as exc:
        raise RuntimeError(
            "registration_enabled requires scipy and scikit-image for phase_cross_correlation"
        ) from exc

    reference = stack[stack.shape[0] // 2]
    registered = np.empty_like(stack, dtype=np.float32)
    for z in range(stack.shape[0]):
        shift, _error, _phase = phase_cross_correlation(reference, stack[z], upsample_factor=10)
        registered[z] = ndi_shift(stack[z], shift=shift, order=1, mode="nearest")
    return registered


def overlapping_patch_grid(height: int, width: int, patch_size: int, patch_stride: int) -> PatchGrid:
    """Generate overlapping patch starts that cover the full image extent."""

    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if patch_stride <= 0:
        raise ValueError("patch_stride must be positive")
    size = min(patch_size, height, width)

    def starts(length: int) -> list[int]:
        if length <= size:
            return [0]
        values = list(range(0, length - size + 1, patch_stride))
        last = length - size
        if values[-1] != last:
            values.append(last)
        return values

    return PatchGrid(y_positions=starts(height), x_positions=starts(width), patch_size=size)


def blending_window(patch_size: int, window_type: str) -> np.ndarray:
    """Create a 2D blending window for overlap-add fusion."""

    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if window_type == "uniform":
        one_d = np.ones(patch_size, dtype=np.float32)
    elif window_type == "hann":
        one_d = np.hanning(patch_size).astype(np.float32)
    elif window_type == "cosine":
        x = np.linspace(-np.pi / 2.0, np.pi / 2.0, patch_size, dtype=np.float32)
        one_d = np.cos(x)
    elif window_type == "gaussian":
        x = np.linspace(-1.0, 1.0, patch_size, dtype=np.float32)
        one_d = np.exp(-(x * x) / (2.0 * 0.35 * 0.35)).astype(np.float32)
    else:
        raise ValueError("fusion_window_type must be hann, gaussian, cosine, or uniform")
    window = np.outer(one_d, one_d).astype(np.float32)
    return np.maximum(window, 1e-4)


def _metric_weights(config: FocusQCConfig) -> dict[str, float]:
    return {
        "laplacian_var": config.laplacian_weight,
        "tenengrad": config.tenengrad_weight,
        "high_frequency": config.high_frequency_weight,
        "local_contrast": config.local_contrast_weight,
        "blur_effect_focus": config.blur_effect_weight,
    }


def _weighted_metric_score(metric_maps: list[MetricMaps], weights: dict[str, float]) -> np.ndarray:
    metric_names = list(metric_maps[0].as_dict().keys())
    normalized = []
    used_weights = []
    for name in metric_names:
        weight = float(weights.get(name, 1.0))
        if weight <= 0.0:
            continue
        stack = np.stack([maps.as_dict()[name] for maps in metric_maps], axis=0)
        normalized.append(normalize_metric_stack(stack))
        used_weights.append(weight)
    if not normalized:
        rows, cols = metric_maps[0].laplacian_var.shape
        return np.zeros((len(metric_maps), rows, cols), dtype=np.float32)
    weight_arr = np.asarray(used_weights, dtype=np.float32).reshape((-1, 1, 1, 1))
    return np.nansum(np.stack(normalized, axis=0) * weight_arr, axis=0) / max(
        float(sum(used_weights)), EPS
    )


def compute_patch_focus_scores(
    normalized_stack: np.ndarray,
    grid: PatchGrid,
    config: FocusQCConfig,
) -> np.ndarray:
    """Compute combined focus scores with shape [Z, patch_rows, patch_cols]."""

    z_count = normalized_stack.shape[0]
    rows, cols = grid.shape
    scores = np.zeros((z_count, rows, cols), dtype=np.float32)
    for row_idx, y0 in enumerate(grid.y_positions):
        for col_idx, x0 in enumerate(grid.x_positions):
            patch_stack = normalized_stack[
                :, y0 : y0 + grid.patch_size, x0 : x0 + grid.patch_size
            ]
            metric_maps = [
                compute_patch_metric_maps(
                    patch_stack[z],
                    patch_size=grid.patch_size,
                    include_blur_effect=config.include_blur_effect or config.blur_effect_weight > 0.0,
                )
                for z in range(z_count)
            ]
            scores[:, row_idx, col_idx] = _weighted_metric_score(
                metric_maps, _metric_weights(config)
            )[:, 0, 0]
    return scores


def select_z_and_confidence(patch_focus_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select best z per patch and compute confidence from best-vs-second score margin."""

    best_z = np.argmax(patch_focus_scores, axis=0).astype(np.int16)
    sorted_scores = np.sort(patch_focus_scores, axis=0)
    best = sorted_scores[-1]
    second = sorted_scores[-2] if patch_focus_scores.shape[0] > 1 else np.zeros_like(best)
    margin = np.clip(best - second, 0.0, 1.0)
    confidence = np.clip(0.5 * best + 0.5 * margin, 0.0, 1.0).astype(np.float32)
    return best_z, confidence


def _median_filter_3x3(arr: np.ndarray) -> np.ndarray:
    padded = np.pad(arr, 1, mode="edge")
    stack = np.stack(
        [
            padded[dy : dy + arr.shape[0], dx : dx + arr.shape[1]]
            for dy in range(3)
            for dx in range(3)
        ],
        axis=0,
    )
    return np.median(stack, axis=0)


def smooth_selected_z_map(
    selected_z: np.ndarray,
    method: str = "mean",
    strength: float = 0.5,
    confidence: np.ndarray | None = None,
) -> np.ndarray:
    """Spatially regularize patch z choices.

    Methods:
      none             - no smoothing
      mean             - iterative neighborhood averaging (legacy)
      median           - 3x3 median filter (removes isolated z spikes)
      confidence_aware - blend toward neighborhood, trusting confident patches
    """

    if method == "none" or strength <= 0.0 or selected_z.size <= 1:
        return selected_z.astype(np.int16, copy=True)

    if method == "median":
        out = selected_z.astype(np.float32)
        for _ in range(max(1, int(round(strength * 2.0)))):
            out = _median_filter_3x3(out)
        return np.rint(out).astype(np.int16)

    smoothed = selected_z.astype(np.float32)
    iterations = max(1, int(round(strength * 3.0)))
    if method == "confidence_aware" and confidence is not None and confidence.shape == selected_z.shape:
        # Low-confidence patches are pulled toward their neighbors more strongly.
        conf = np.clip(confidence.astype(np.float32), 0.0, 1.0)
        trust = conf  # high conf -> keep own value
        for _ in range(iterations):
            padded = np.pad(smoothed, 1, mode="edge")
            neighborhood = sum(
                padded[dy : dy + smoothed.shape[0], dx : dx + smoothed.shape[1]]
                for dy in range(3)
                for dx in range(3)
            ) / 9.0
            alpha = strength * (1.0 - trust)
            smoothed = (1.0 - alpha) * smoothed + alpha * neighborhood
        return np.rint(smoothed).astype(np.int16)

    # mean (legacy)
    for _ in range(iterations):
        padded = np.pad(smoothed, 1, mode="edge")
        neighborhood = sum(
            padded[dy : dy + smoothed.shape[0], dx : dx + smoothed.shape[1]]
            for dy in range(3)
            for dx in range(3)
        ) / 9.0
        smoothed = (1.0 - strength) * smoothed + strength * neighborhood
    return np.rint(smoothed).astype(np.int16)


def _patch_artifact_fraction(
    artifact_mask: np.ndarray, grid: PatchGrid
) -> np.ndarray:
    """Mean artifact coverage per patch, in [0, 1]."""

    rows, cols = grid.shape
    frac = np.zeros((rows, cols), dtype=np.float32)
    size = grid.patch_size
    for r, y0 in enumerate(grid.y_positions):
        for c, x0 in enumerate(grid.x_positions):
            frac[r, c] = float(np.mean(artifact_mask[y0 : y0 + size, x0 : x0 + size]))
    return frac


def fuse_stack(
    stack: np.ndarray,
    config: FocusQCConfig,
    scoring_stack: np.ndarray | None = None,
    artifact_mask: np.ndarray | None = None,
) -> FusionResult:
    """Reconstruct a single all-in-focus image from a z-stack with overlap-add blending.

    ``scoring_stack`` (preprocessed) drives z-selection; fused pixels still come
    from the robust-normalized raw intensities, so raw intensity is preserved.
    Blending is confidence- and artifact-aware:
        final_weight = spatial_window * confidence_weight * artifact_inverse_weight
    """

    raw_stack = np.asarray(stack, dtype=np.float32)
    if raw_stack.ndim != 3:
        raise ValueError("stack must have shape [Z, Y, X]")
    if config.registration_enabled:
        raw_stack = register_stack_xy(raw_stack, config.registration_method)
    normalized_stack = robust_normalize_stack(raw_stack)
    score_stack = (
        np.asarray(scoring_stack, dtype=np.float32)
        if scoring_stack is not None
        else normalized_stack
    )
    _, height, width = normalized_stack.shape
    grid = overlapping_patch_grid(height, width, config.patch_size, config.patch_stride)
    patch_scores = compute_patch_focus_scores(score_stack, grid, config)
    selected_z_raw, patch_confidence = select_z_and_confidence(patch_scores)

    smoothness_before = z_map_smoothness(selected_z_raw)
    method = config.z_smoothing_method if config.z_smoothing_enabled else "none"
    selected_z = smooth_selected_z_map(
        selected_z_raw,
        method=method,
        strength=config.z_smoothing_strength,
        confidence=patch_confidence,
    )
    smoothness_after = z_map_smoothness(selected_z)

    # Per-patch blending weights.
    conf_used = bool(config.confidence_weighted_blending)
    art_used = bool(config.artifact_aware_blending and artifact_mask is not None)
    artifact_frac = (
        _patch_artifact_fraction(np.asarray(artifact_mask, dtype=np.float32) > 0.5, grid)
        if art_used
        else None
    )

    window = blending_window(grid.patch_size, config.fusion_window_type)
    fused_sum = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    z_sum = np.zeros((height, width), dtype=np.float32)
    confidence_sum = np.zeros((height, width), dtype=np.float32)

    for row_idx, y0 in enumerate(grid.y_positions):
        for col_idx, x0 in enumerate(grid.x_positions):
            z = int(selected_z[row_idx, col_idx])
            ys = slice(y0, y0 + grid.patch_size)
            xs = slice(x0, x0 + grid.patch_size)
            conf = float(patch_confidence[row_idx, col_idx])
            scale = 1.0
            if conf_used:
                scale *= max(conf, 0.05)  # low-confidence patches contribute less
            if art_used:
                scale *= 1.0 / (1.0 + 3.0 * float(artifact_frac[row_idx, col_idx]))
            weighted = window * scale
            fused_sum[ys, xs] += normalized_stack[z, ys, xs] * weighted
            weight_sum[ys, xs] += weighted
            z_sum[ys, xs] += float(z) * weighted
            confidence_sum[ys, xs] += conf * weighted

    fused = fused_sum / np.maximum(weight_sum, EPS)
    z_full = z_sum / np.maximum(weight_sum, EPS)
    confidence_full = confidence_sum / np.maximum(weight_sum, EPS)
    unresolved = float(np.mean(patch_confidence < config.min_fusion_confidence))
    warnings: list[str] = []
    if unresolved > config.max_unresolved_patch_fraction:
        warnings.append("high_unresolved_patch_fraction")
    if float(np.mean(patch_confidence)) < config.min_fusion_confidence:
        warnings.append("low_mean_fusion_confidence")

    return FusionResult(
        fused_image=fused.astype(np.float32),
        selected_z_map=selected_z,
        selected_z_fullres=z_full.astype(np.float32),
        confidence_map=confidence_full.astype(np.float32),
        patch_confidence=patch_confidence,
        patch_focus_scores=patch_scores,
        patch_grid=grid,
        mean_fusion_confidence=float(np.mean(patch_confidence)),
        median_fusion_confidence=float(np.median(patch_confidence)),
        unresolved_patch_fraction=unresolved,
        z_map_smoothness=smoothness_after,
        block_artifact_score=block_artifact_score(fused, grid.patch_size, config.patch_stride),
        warning_flags=warnings,
        z_map_noise_before=float(1.0 - smoothness_before),
        z_map_noise_after=float(1.0 - smoothness_after),
        z_map_smoothness_before=float(smoothness_before),
        z_map_smoothness_after=float(smoothness_after),
        confidence_weighting_used=conf_used,
        artifact_weighting_used=art_used,
    )


def partition_window(patch_size: int, overlap: int) -> np.ndarray:
    """Trapezoidal partition-of-unity window: flat (=1) interior, linear ramp over
    ``overlap`` pixels at each edge. With stride = patch_size - overlap, interior
    pixels receive weight from exactly one patch (hard, no cross-z averaging) and
    only the overlap bands feather between neighbouring patches (seam-aware)."""

    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    r = int(max(0, min(overlap, patch_size // 2)))
    w = np.ones(patch_size, dtype=np.float32)
    if r > 0:
        ramp = (np.arange(1, r + 1, dtype=np.float32)) / (r + 1)
        w[:r] = ramp
        w[-r:] = ramp[::-1]
    return np.maximum(np.outer(w, w).astype(np.float32), 1e-4)


def hard_patch_best_plane_fusion(
    stack: np.ndarray,
    config: FocusQCConfig,
    scoring_stack: np.ndarray | None = None,
    artifact_mask: np.ndarray | None = None,
) -> FusionResult:
    """Hard local best-plane fusion: copy the selected z-plane into each patch
    interior (no averaging across z), feathering only at patch borders. Designed to
    preserve sharp nuclei/fluorescence structures that overlap-add softens.

    Confidence is used only to decide whether a patch is *trusted*: an untrusted
    patch (confidence below ``min_fusion_confidence``) falls back to the global
    best z-plane rather than averaging multiple planes.
    """

    raw_stack = np.asarray(stack, dtype=np.float32)
    if raw_stack.ndim != 3:
        raise ValueError("stack must have shape [Z, Y, X]")
    if config.registration_enabled:
        raw_stack = register_stack_xy(raw_stack, config.registration_method)
    normalized_stack = robust_normalize_stack(raw_stack)
    score_stack = (
        np.asarray(scoring_stack, dtype=np.float32) if scoring_stack is not None else normalized_stack
    )
    _, height, width = normalized_stack.shape
    grid = overlapping_patch_grid(height, width, config.patch_size, config.patch_stride)
    patch_scores = compute_patch_focus_scores(score_stack, grid, config)
    selected_z_raw, patch_confidence = select_z_and_confidence(patch_scores)
    smoothness_before = z_map_smoothness(selected_z_raw)
    method = config.z_smoothing_method if config.z_smoothing_enabled else "none"
    selected_z = smooth_selected_z_map(
        selected_z_raw, method=method, strength=config.z_smoothing_strength, confidence=patch_confidence
    )
    smoothness_after = z_map_smoothness(selected_z)

    # Global best plane for low-confidence (untrusted) patches.
    global_best = int(np.argmax(patch_scores.mean(axis=(1, 2))))

    overlap = max(0, grid.patch_size - config.patch_stride)
    window = partition_window(grid.patch_size, overlap)
    fused_sum = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    z_sum = np.zeros((height, width), dtype=np.float32)
    confidence_sum = np.zeros((height, width), dtype=np.float32)

    for row_idx, y0 in enumerate(grid.y_positions):
        for col_idx, x0 in enumerate(grid.x_positions):
            conf = float(patch_confidence[row_idx, col_idx])
            z = int(selected_z[row_idx, col_idx])
            if conf < config.min_fusion_confidence:
                z = global_best  # trust gate: use global best plane, never average
            ys = slice(y0, y0 + grid.patch_size)
            xs = slice(x0, x0 + grid.patch_size)
            fused_sum[ys, xs] += normalized_stack[z, ys, xs] * window
            weight_sum[ys, xs] += window
            z_sum[ys, xs] += float(z) * window
            confidence_sum[ys, xs] += conf * window

    fused = fused_sum / np.maximum(weight_sum, EPS)
    z_full = z_sum / np.maximum(weight_sum, EPS)
    confidence_full = confidence_sum / np.maximum(weight_sum, EPS)
    unresolved = float(np.mean(patch_confidence < config.min_fusion_confidence))
    warnings: list[str] = []
    if unresolved > config.max_unresolved_patch_fraction:
        warnings.append("high_unresolved_patch_fraction")

    return FusionResult(
        fused_image=fused.astype(np.float32),
        selected_z_map=selected_z,
        selected_z_fullres=z_full.astype(np.float32),
        confidence_map=confidence_full.astype(np.float32),
        patch_confidence=patch_confidence,
        patch_focus_scores=patch_scores,
        patch_grid=grid,
        mean_fusion_confidence=float(np.mean(patch_confidence)),
        median_fusion_confidence=float(np.median(patch_confidence)),
        unresolved_patch_fraction=unresolved,
        z_map_smoothness=smoothness_after,
        block_artifact_score=block_artifact_score(fused, grid.patch_size, config.patch_stride),
        warning_flags=warnings,
        z_map_noise_before=float(1.0 - smoothness_before),
        z_map_noise_after=float(1.0 - smoothness_after),
        z_map_smoothness_before=float(smoothness_before),
        z_map_smoothness_after=float(smoothness_after),
        confidence_weighting_used=False,
        artifact_weighting_used=False,
    )


def convert_output_dtype(image: np.ndarray, dtype_name: str) -> np.ndarray:
    """Convert normalized float image to requested output dtype."""

    arr = np.clip(image, 0.0, 1.0)
    if dtype_name == "float32":
        return arr.astype(np.float32)
    if dtype_name == "uint8":
        return (arr * 255.0).round().astype(np.uint8)
    if dtype_name == "uint16":
        return (arr * 65535.0).round().astype(np.uint16)
    raise ValueError("output_dtype must be uint8, uint16, or float32")


def save_fused_image(image: np.ndarray, tiff_path: Path, preview_path: Path, config: FocusQCConfig) -> None:
    if config.save_tiff:
        import tifffile

        tiff_path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(tiff_path, convert_output_dtype(image, config.output_dtype))
    if config.save_png_preview:
        save_preview_png(image, preview_path, config.preview_percentiles)
