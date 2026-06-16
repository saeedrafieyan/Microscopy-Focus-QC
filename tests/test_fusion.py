from __future__ import annotations

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.fusion import (
    blending_window,
    fuse_stack,
    overlapping_patch_grid,
    select_z_and_confidence,
)


def test_overlapping_patch_grid_covers_edges() -> None:
    grid = overlapping_patch_grid(height=100, width=120, patch_size=40, patch_stride=20)

    assert grid.y_positions[0] == 0
    assert grid.x_positions[0] == 0
    assert grid.y_positions[-1] == 60
    assert grid.x_positions[-1] == 80
    assert grid.count > 1


def test_blending_window_generation() -> None:
    window = blending_window(32, "hann")

    assert window.shape == (32, 32)
    assert np.all(window > 0)
    assert window[16, 16] > window[0, 0]


def test_selected_z_map_and_confidence() -> None:
    scores = np.zeros((3, 2, 2), dtype=np.float32)
    scores[2, :, :] = 0.8
    scores[1, 0, 0] = 0.9

    selected_z, confidence = select_z_and_confidence(scores)

    assert selected_z[0, 0] == 1
    assert selected_z[1, 1] == 2
    assert confidence.shape == (2, 2)
    assert np.all((confidence >= 0.0) & (confidence <= 1.0))


def test_fused_image_reconstruction_on_synthetic_stack() -> None:
    y, x = np.indices((96, 96))
    checker = ((x + y) % 2).astype(np.float32)
    stack = np.stack(
        [
            np.full((96, 96), 0.5, dtype=np.float32),
            checker,
        ],
        axis=0,
    )
    config = FocusQCConfig(
        patch_size=48,
        patch_stride=24,
        fusion_window_type="hann",
        z_smoothing_enabled=False,
        min_fusion_confidence=0.05,
    )

    result = fuse_stack(stack, config)

    assert result.fused_image.shape == (96, 96)
    assert result.selected_z_map.shape == result.patch_confidence.shape
    assert int(np.median(result.selected_z_map)) == 1
    assert result.mean_fusion_confidence > 0.0
