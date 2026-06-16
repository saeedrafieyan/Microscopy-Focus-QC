from __future__ import annotations

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.fusion_algorithms import ALGORITHM_REGISTRY, run_algorithm


def test_algorithm_registry_contains_required_algorithms() -> None:
    for name in ["patch", "pyramid", "wavelet", "max_focus", "best_z", "deep_edof"]:
        assert name in ALGORITHM_REGISTRY


def test_best_z_baseline_generation() -> None:
    stack = np.stack(
        [np.zeros((64, 64), dtype=np.float32), np.eye(64, dtype=np.float32)],
        axis=0,
    )
    result = run_algorithm("best_z", stack, FocusQCConfig()).result

    assert result.fused_image.shape == (64, 64)
    assert result.mean_fusion_confidence == 1.0
