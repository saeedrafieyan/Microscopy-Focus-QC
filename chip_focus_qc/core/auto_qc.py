from __future__ import annotations

from dataclasses import dataclass, field

from chip_focus_qc.config import FocusQCConfig

# Three transparent QC outcomes.
AUTO_PASS = "auto_pass"
AUTO_WARN = "auto_warn"
AUTO_FAIL = "auto_fail"


@dataclass(slots=True)
class FusionQCMetrics:
    """Inputs to the auto QC decision for one fused series."""

    mean_fusion_confidence: float
    unresolved_patch_fraction: float
    focus_improvement_overall: float
    block_artifact_score: float
    z_map_noise_score: float
    saturation_fraction: float
    low_signal_score: float
    high_confidence_area_fraction: float
    algorithm_fell_back: bool = False
    algorithm_fallback_reason: str = ""


@dataclass(slots=True)
class AutoQCResult:
    status: str
    reasons: list[str] = field(default_factory=list)

    @property
    def reasons_text(self) -> str:
        return ";".join(self.reasons)


def evaluate_auto_qc(metrics: FusionQCMetrics, config: FocusQCConfig) -> AutoQCResult:
    """Decide auto_qc_status with explicit, calibrated, recorded reasons.

    Informational conditions (few z-planes, low SNR, chunking, sparse texture)
    are recorded separately as warning_flags by the pipeline and intentionally do
    NOT force a warn here. Only true quality problems escalate the status.
    """

    fail: list[str] = []
    warn: list[str] = []

    # --- FAIL conditions (output is likely unusable) ---
    if metrics.mean_fusion_confidence < config.min_fusion_confidence:
        fail.append(
            f"mean_fusion_confidence {metrics.mean_fusion_confidence:.3f} "
            f"< min {config.min_fusion_confidence:.3f}"
        )
    if metrics.unresolved_patch_fraction > config.unresolved_patch_fraction_fail:
        fail.append(
            f"unresolved_patch_fraction {metrics.unresolved_patch_fraction:.3f} "
            f"> fail {config.unresolved_patch_fraction_fail:.3f}"
        )
    if metrics.focus_improvement_overall < config.focus_improvement_fail:
        fail.append(
            f"focus_improvement_over_best_z {metrics.focus_improvement_overall:.3f} "
            f"< fail {config.focus_improvement_fail:.3f} (fused is worse than best single z)"
        )
    if metrics.low_signal_score > config.low_signal_fail:
        fail.append(
            f"low_signal_score {metrics.low_signal_score:.3f} > fail {config.low_signal_fail:.3f}"
        )

    # --- WARN conditions (usable but review recommended) ---
    if metrics.unresolved_patch_fraction > config.max_unresolved_patch_fraction:
        warn.append(
            f"unresolved_patch_fraction {metrics.unresolved_patch_fraction:.3f} "
            f"> warn {config.max_unresolved_patch_fraction:.3f}"
        )
    if metrics.block_artifact_score > config.block_artifact_warn:
        warn.append(
            f"block_artifact_score {metrics.block_artifact_score:.3f} "
            f"> warn {config.block_artifact_warn:.3f}"
        )
    if metrics.z_map_noise_score > config.z_map_noise_warn:
        warn.append(
            f"z_map_noise_score {metrics.z_map_noise_score:.3f} > warn {config.z_map_noise_warn:.3f}"
        )
    if metrics.saturation_fraction > config.saturation_warn:
        warn.append(
            f"saturation_fraction {metrics.saturation_fraction:.3f} > warn {config.saturation_warn:.3f}"
        )
    if metrics.high_confidence_area_fraction < config.high_confidence_area_warn:
        warn.append(
            f"high_confidence_area_fraction {metrics.high_confidence_area_fraction:.3f} "
            f"< warn {config.high_confidence_area_warn:.3f}"
        )
    if config.focus_improvement_fail <= metrics.focus_improvement_overall < config.focus_improvement_warn:
        warn.append(
            f"focus_improvement_over_best_z {metrics.focus_improvement_overall:.3f} "
            f"< warn {config.focus_improvement_warn:.3f} (fused not sharper than best single z)"
        )
    if metrics.algorithm_fell_back:
        warn.append(
            f"algorithm fallback: {metrics.algorithm_fallback_reason or 'requested method unavailable'}"
        )

    if fail:
        return AutoQCResult(status=AUTO_FAIL, reasons=fail + warn)
    if warn:
        return AutoQCResult(status=AUTO_WARN, reasons=warn)
    return AutoQCResult(status=AUTO_PASS, reasons=["all calibrated checks passed"])
