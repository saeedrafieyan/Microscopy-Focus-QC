from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chip_focus_qc.metrics import MetricMaps, combine_metric_maps
from chip_focus_qc.weighting import biologically_relevant_mask, center_weight_mask


@dataclass(slots=True)
class ZStackSelection:
    combined_focus: np.ndarray
    center_weights: np.ndarray
    relevant_mask: np.ndarray
    best_z_global: int
    best_z_center: int
    per_patch_best_z: np.ndarray
    defocused_mask: np.ndarray
    global_focus_by_z: np.ndarray
    center_focus_by_z: np.ndarray
    center_focus_score: float
    global_focus_score: float
    defocused_area_fraction: float
    z_consistency_score: float


def select_best_z_stack(
    metric_maps_by_z: list[MetricMaps],
    center_weight: float,
    center_sigma: float,
    relevance_quantile: float,
    defocus_quantile: float,
    metric_weights: dict[str, float] | None = None,
    defocus_threshold_mode: str = "quantile",
    defocus_threshold_value: float | None = None,
) -> ZStackSelection:
    if not metric_maps_by_z:
        raise ValueError("metric_maps_by_z cannot be empty")

    combined = combine_metric_maps(metric_maps_by_z, metric_weights=metric_weights)
    _, rows, cols = combined.shape
    weights = center_weight_mask((rows, cols), center_weight=center_weight, sigma=center_sigma)
    relevant = biologically_relevant_mask(weights, relevance_quantile=relevance_quantile)

    global_by_z = combined.mean(axis=(1, 2))
    center_by_z = (combined * weights[None, :, :]).sum(axis=(1, 2))
    best_z_global = int(np.argmax(global_by_z))
    best_z_center = int(np.argmax(center_by_z))
    per_patch_best_z = np.argmax(combined, axis=0).astype(np.int16)

    central_best_values = per_patch_best_z[relevant]
    if central_best_values.size:
        counts = np.bincount(central_best_values.astype(np.int64), minlength=combined.shape[0])
        z_consistency = float(counts.max() / central_best_values.size)
    else:
        z_consistency = 1.0

    best_center_map = combined[best_z_center]
    central_scores = best_center_map[relevant]
    threshold_value = defocus_quantile if defocus_threshold_value is None else defocus_threshold_value
    if defocus_threshold_mode == "absolute":
        adaptive_threshold = float(threshold_value)
    elif defocus_threshold_mode == "quantile":
        adaptive_threshold = float(np.quantile(central_scores, threshold_value))
    else:
        raise ValueError("defocus_threshold_mode must be 'quantile' or 'absolute'")
    defocused_mask = np.logical_and(best_center_map < adaptive_threshold, relevant)
    defocused_fraction = float(np.mean(central_scores < adaptive_threshold))

    return ZStackSelection(
        combined_focus=combined,
        center_weights=weights,
        relevant_mask=relevant,
        best_z_global=best_z_global,
        best_z_center=best_z_center,
        per_patch_best_z=per_patch_best_z,
        defocused_mask=defocused_mask,
        global_focus_by_z=global_by_z.astype(np.float32),
        center_focus_by_z=center_by_z.astype(np.float32),
        center_focus_score=float(center_by_z[best_z_center]),
        global_focus_score=float(global_by_z[best_z_global]),
        defocused_area_fraction=defocused_fraction,
        z_consistency_score=z_consistency,
    )
