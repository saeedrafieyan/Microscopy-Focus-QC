from __future__ import annotations

import numpy as np

from chip_focus_qc.metrics import compute_patch_metric_maps
from chip_focus_qc.selection import select_best_z_stack


def _plane_with_center_texture(center: bool) -> np.ndarray:
    image = np.full((192, 192), 0.5, dtype=np.float32)
    if center:
        texture = (np.indices((64, 64)).sum(axis=0) % 2).astype(np.float32)
        image[64:128, 64:128] = texture
    else:
        texture = (np.indices((64, 64)).sum(axis=0) % 2).astype(np.float32)
        image[:64, :64] = texture
    return image


def test_z_stack_best_plane_selection_uses_center_priority() -> None:
    planes = [_plane_with_center_texture(False), _plane_with_center_texture(True)]
    maps = [compute_patch_metric_maps(plane, patch_size=64) for plane in planes]

    selection = select_best_z_stack(
        maps,
        center_weight=0.9,
        center_sigma=0.35,
        relevance_quantile=0.6,
        defocus_quantile=0.25,
    )

    assert selection.best_z_center == 1
    assert selection.center_focus_score > 0.0
    assert 0.0 <= selection.z_consistency_score <= 1.0
    assert selection.per_patch_best_z.shape == (3, 3)
