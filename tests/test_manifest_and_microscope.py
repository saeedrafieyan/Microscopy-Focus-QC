from __future__ import annotations

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.io.output_manifest import read_output_manifest, write_output_manifest
from chip_focus_qc.microscope.adaptive_acquisition import (
    SimpleAdaptiveAcquisitionStrategy,
    simulate_adaptive_acquisition,
)
from chip_focus_qc.microscope.mock_controller import MockMicroscopeController


def test_output_manifest_schema(tmp_path) -> None:
    path = tmp_path / "metadata" / "output_manifest.json"
    manifest = {"software": "chip_focus_qc", "records": [{"file_name": "x.nd2"}]}
    write_output_manifest(path, manifest)

    loaded = read_output_manifest(path)

    assert loaded["software"] == "chip_focus_qc"
    assert "records" in loaded


def test_mock_microscope_controller() -> None:
    stack = np.random.default_rng(1).random((3, 32, 32), dtype=np.float32)
    scope = MockMicroscopeController(stack)

    image = scope.capture_at_z(2.0)

    assert image.shape == (32, 32)
    assert scope.get_z_position() == 2.0


def test_adaptive_acquisition_simulation_from_stack() -> None:
    stack = np.random.default_rng(2).random((3, 64, 64), dtype=np.float32)
    scope = MockMicroscopeController(stack)
    strategy = SimpleAdaptiveAcquisitionStrategy(max_planes=2)
    config = FocusQCConfig(patch_size=32, patch_stride=32, z_smoothing_enabled=False)

    result, history = simulate_adaptive_acquisition(scope, strategy, config)

    assert result.fused_image.shape == (64, 64)
    assert 1 <= len(history) <= 2
