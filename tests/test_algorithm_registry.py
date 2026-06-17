from __future__ import annotations

import numpy as np
import pytest

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.fusion_algorithms import (
    ALGORITHM_REGISTRY,
    ALGORITHM_SPECS,
    algorithm_metadata,
    resolve_algorithm,
    run_algorithm,
)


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


def test_algorithm_specs_expose_honest_status_metadata() -> None:
    assert ALGORITHM_SPECS["patch"].status == "stable"
    assert ALGORITHM_SPECS["max_focus"].status == "stable"
    assert ALGORITHM_SPECS["best_z"].status == "stable"
    assert ALGORITHM_SPECS["pyramid"].status == "experimental"
    assert ALGORITHM_SPECS["wavelet"].status == "unavailable"
    assert ALGORITHM_SPECS["deep_edof"].status == "stub"
    # No algorithm claims GPU acceleration yet (GPU is detection-only).
    assert all(spec.supports_gpu is False for name, spec in ALGORITHM_SPECS.items() if name != "deep_edof")


def test_algorithm_metadata_has_required_keys() -> None:
    meta = algorithm_metadata()
    required = {
        "status",
        "expected_speed",
        "expected_quality",
        "supports_gpu",
        "supports_chunking",
        "requires_optional_dependency",
        "dependency_available",
        "fallback_allowed",
        "fallback_to",
    }
    for spec in meta.values():
        assert required.issubset(spec.keys())


def test_resolve_stable_algorithm_does_not_fall_back() -> None:
    resolved = resolve_algorithm("patch")
    assert resolved.name == "patch"
    assert resolved.fell_back is False
    assert resolved.fallback_reason == ""


def test_resolve_pyramid_is_real_and_does_not_fall_back() -> None:
    resolved = resolve_algorithm("pyramid")
    assert resolved.requested == "pyramid"
    assert resolved.name == "pyramid"
    assert resolved.fell_back is False
    assert resolved.status == "experimental"


def test_resolve_wavelet_unavailable_falls_back_with_reason() -> None:
    resolved = resolve_algorithm("wavelet")
    assert resolved.name != "wavelet"
    assert resolved.fallback_reason


def test_resolve_deep_edof_stub_is_blocked() -> None:
    with pytest.raises(RuntimeError):
        resolve_algorithm("deep_edof")
