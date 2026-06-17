"""Region-aware focus-improvement metrics.

Global Tenengrad improvement is biased by chip hardware/borders/noise. These
metrics restrict the comparison (fused vs best-z) to biologically relevant
regions and down-weight artifacts, so fusion benefit is judged honestly.
"""

from __future__ import annotations

import numpy as np

from chip_focus_qc.core.masks import RegionMasks
from chip_focus_qc.core.metrics import focus_energy_map

EPS = 1e-6


def _masked_mean(energy: np.ndarray, mask: np.ndarray) -> float:
    if mask is None:
        return float(np.mean(energy))
    if not np.any(mask):
        return 0.0
    return float(np.mean(energy[mask]))


def _rel(fused: float, baseline: float) -> float:
    return float((fused - baseline) / (abs(baseline) + EPS))


def _center_mask(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    m = np.zeros(shape, dtype=bool)
    m[h // 4:h - h // 4, w // 4:w - w // 4] = True
    return m


def region_aware_improvements(
    fused_image: np.ndarray,
    best_z_image: np.ndarray,
    confidence_map: np.ndarray,
    masks: RegionMasks,
    block_artifact_score: float,
) -> dict[str, float]:
    """Compute the Phase 1.7 region-aware improvement metrics."""

    e_f = focus_energy_map(fused_image)
    e_b = focus_energy_map(best_z_image)

    roi = masks.biological_roi
    cells = masks.cell_texture
    not_hardware = ~masks.hardware_edge & ~masks.saturation
    not_artifact = ~masks.artifact

    roi_impr = _rel(_masked_mean(e_f, roi), _masked_mean(e_b, roi))
    cell_impr = _rel(_masked_mean(e_f, cells), _masked_mean(e_b, cells))
    edge_excl = _rel(_masked_mean(e_f, not_hardware), _masked_mean(e_b, not_hardware))

    # Confidence-weighted: weight both energies by the fused confidence map.
    conf = np.clip(np.asarray(confidence_map, dtype=np.float32), 0.0, 1.0)
    if conf.shape != e_f.shape:
        conf = np.full(e_f.shape, float(np.mean(conf)) if conf.size else 0.0, dtype=np.float32)
    wsum = float(np.sum(conf)) + EPS
    cw_f = float(np.sum(conf * e_f)) / wsum
    cw_b = float(np.sum(conf * e_b)) / wsum
    conf_weighted = _rel(cw_f, cw_b)

    # Artifact-penalized: ROI improvement on the non-artifact region, minus a
    # direct penalty for block artifacts introduced by fusion.
    artifact_region_impr = _rel(_masked_mean(e_f, roi & not_artifact), _masked_mean(e_b, roi & not_artifact))
    artifact_penalized = artifact_region_impr - float(block_artifact_score)

    central = _rel(_masked_mean(e_f, _center_mask(e_f.shape)), _masked_mean(e_b, _center_mask(e_b.shape)))
    hardware = _rel(_masked_mean(e_f, masks.hardware_edge), _masked_mean(e_b, masks.hardware_edge))

    return {
        "biological_roi_focus_improvement": roi_impr,
        "cell_texture_focus_improvement": cell_impr,
        "edge_excluded_focus_improvement": edge_excl,
        "confidence_weighted_focus_improvement": conf_weighted,
        "artifact_penalized_focus_improvement": artifact_penalized,
        "central_region_focus_improvement": central,
        "hardware_region_focus_improvement": hardware,
    }


def recommend_output(
    *,
    num_z: int,
    improvements: dict[str, float],
    masks: RegionMasks,
    artifact_risk: float,
    config,
) -> tuple[str, str, str, float]:
    """Decide whether to recommend the fused image or the best-z reference.

    Returns (recommended_output_type, reason, fusion_benefit_status, benefit_signal).
    fusion_benefit_status in {improved, neutral, worse, not_applicable_single_z}.
    """

    if num_z <= 1:
        return (
            "best_z_reference",
            "single z-plane: no complementary focus to fuse",
            "not_applicable_single_z",
            0.0,
        )
    benefit = primary_benefit_signal(improvements, masks)
    min_impr = config.recommend_min_roi_improvement
    max_risk = config.recommend_max_artifact_risk
    if benefit >= min_impr and artifact_risk <= max_risk:
        return (
            "fused_image",
            f"biological-region focus improved by {benefit:+.3f} with acceptable artifact risk {artifact_risk:.2f}",
            "improved",
            benefit,
        )
    if benefit <= -min_impr:
        return (
            "best_z_reference",
            f"fusion reduced biological-region focus ({benefit:+.3f}); best-z is sharper",
            "worse",
            benefit,
        )
    if benefit >= min_impr and artifact_risk > max_risk:
        return (
            "best_z_reference",
            f"fusion improved focus ({benefit:+.3f}) but artifact risk {artifact_risk:.2f} is too high",
            "neutral",
            benefit,
        )
    return (
        "best_z_reference",
        f"no clear biological improvement ({benefit:+.3f}); best-z is the safer choice",
        "neutral",
        benefit,
    )


def primary_benefit_signal(improvements: dict[str, float], masks: RegionMasks) -> float:
    """Pick the metric that best represents biological benefit for this image.

    Prefer cell-texture improvement when enough cell-like texture exists,
    otherwise fall back to the biological ROI improvement.
    """

    cell_fraction = float(np.mean(masks.cell_texture))
    if cell_fraction >= 0.03:
        return float(improvements["cell_texture_focus_improvement"])
    return float(improvements["biological_roi_focus_improvement"])
