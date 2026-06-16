from __future__ import annotations

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.adaptive_config import auto_configure_stack


def test_auto_parameter_selection_for_small_image() -> None:
    stack = np.random.default_rng(1).random((5, 256, 256), dtype=np.float32)
    decision = auto_configure_stack(stack, FocusQCConfig(mode="auto"))

    assert decision.config.patch_size <= 96
    assert decision.config.patch_stride <= decision.config.patch_size
    assert decision.fusion_mode == "adaptive_fusion"


def test_auto_parameter_selection_for_large_image() -> None:
    stack = np.random.default_rng(2).random((5, 1600, 1600), dtype=np.float32)
    decision = auto_configure_stack(stack, FocusQCConfig(mode="balanced"))

    assert decision.config.patch_size >= 96
    assert decision.resource_info.max_workers >= 1


def test_auto_parameter_selection_single_plane() -> None:
    stack = np.random.default_rng(3).random((1, 256, 256), dtype=np.float32)
    decision = auto_configure_stack(stack, FocusQCConfig())

    assert decision.fusion_mode == "single_plane_passthrough"
    assert decision.selected_algorithm == "best_z"
    assert not decision.config.z_smoothing_enabled


def test_auto_parameter_selection_two_planes() -> None:
    stack = np.random.default_rng(4).random((2, 256, 256), dtype=np.float32)
    decision = auto_configure_stack(stack, FocusQCConfig())

    assert decision.fusion_mode == "limited_z_fusion"
    assert "limited_z_fusion" in decision.warnings


def test_adaptive_patch_stride_selection() -> None:
    stack = np.random.default_rng(5).random((5, 512, 512), dtype=np.float32)
    fast = auto_configure_stack(stack, FocusQCConfig(mode="fast"))
    quality = auto_configure_stack(stack, FocusQCConfig(mode="quality"))

    assert fast.config.patch_stride >= quality.config.patch_stride
