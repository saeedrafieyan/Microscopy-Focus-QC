from __future__ import annotations

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.auto_qc import (
    AUTO_FAIL,
    AUTO_PASS,
    AUTO_WARN,
    FusionQCMetrics,
    evaluate_auto_qc,
)


def _good_metrics(**overrides) -> FusionQCMetrics:
    base = dict(
        mean_fusion_confidence=0.75,
        unresolved_patch_fraction=0.0,
        focus_improvement_overall=0.2,
        block_artifact_score=0.05,
        z_map_noise_score=0.1,
        saturation_fraction=0.0,
        low_signal_score=0.1,
        high_confidence_area_fraction=0.9,
        algorithm_fell_back=False,
        algorithm_fallback_reason="",
    )
    base.update(overrides)
    return FusionQCMetrics(**base)


def test_good_output_passes() -> None:
    result = evaluate_auto_qc(_good_metrics(), FocusQCConfig())
    assert result.status == AUTO_PASS
    assert result.reasons


def test_low_confidence_fails() -> None:
    result = evaluate_auto_qc(_good_metrics(mean_fusion_confidence=0.1), FocusQCConfig())
    assert result.status == AUTO_FAIL
    assert any("mean_fusion_confidence" in r for r in result.reasons)


def test_fused_worse_than_best_z_fails() -> None:
    result = evaluate_auto_qc(_good_metrics(focus_improvement_overall=-0.5), FocusQCConfig())
    assert result.status == AUTO_FAIL
    assert any("focus_improvement_over_best_z" in r for r in result.reasons)


def test_block_artifacts_warn_not_fail() -> None:
    result = evaluate_auto_qc(_good_metrics(block_artifact_score=0.9), FocusQCConfig())
    assert result.status == AUTO_WARN
    assert any("block_artifact_score" in r for r in result.reasons)


def test_fallback_triggers_warn_with_reason() -> None:
    result = evaluate_auto_qc(
        _good_metrics(algorithm_fell_back=True, algorithm_fallback_reason="pyramid is a placeholder"),
        FocusQCConfig(),
    )
    assert result.status == AUTO_WARN
    assert any("fallback" in r for r in result.reasons)
