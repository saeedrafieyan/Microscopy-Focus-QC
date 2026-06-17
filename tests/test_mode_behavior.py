from __future__ import annotations

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.adaptive_config import auto_configure_stack


def _stack(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((5, 256, 256), dtype=np.float32)


def test_fast_and_quality_modes_are_distinct() -> None:
    stack = _stack()
    fast = auto_configure_stack(stack, FocusQCConfig(mode="fast_preview"))
    quality = auto_configure_stack(stack, FocusQCConfig(mode="quality"))

    assert fast.selected_algorithm == "max_focus"
    assert quality.selected_algorithm == "pyramid"
    assert fast.selected_algorithm != quality.selected_algorithm
    assert fast.config.patch_size > quality.config.patch_size


def test_quality_mode_uses_real_pyramid_without_fallback() -> None:
    quality = auto_configure_stack(_stack(), FocusQCConfig(mode="quality"))
    assert quality.requested_algorithm == "pyramid"
    assert quality.selected_algorithm == "pyramid"
    assert quality.algorithm_status == "experimental"
    assert quality.algorithm_fallback_reason == ""


def test_balanced_mode_uses_patch_without_fallback() -> None:
    balanced = auto_configure_stack(_stack(), FocusQCConfig(mode="balanced"))
    assert balanced.selected_algorithm == "patch"
    assert balanced.algorithm_fallback_reason == ""


def test_baseline_mode_uses_best_z() -> None:
    baseline = auto_configure_stack(_stack(), FocusQCConfig(mode="baseline"))
    assert baseline.selected_algorithm == "best_z"


def test_each_mode_records_behavior_summary_and_auto_params() -> None:
    for mode in ("fast_preview", "balanced", "quality", "baseline", "low_memory"):
        decision = auto_configure_stack(_stack(), FocusQCConfig(mode=mode))
        assert decision.mode_behavior_summary.startswith(mode)
        # All visible parameters were auto-selected and recorded.
        for key in ("patch_size", "patch_stride", "fusion_window_type", "z_smoothing_method"):
            assert key in decision.auto_selected_parameters
