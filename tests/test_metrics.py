from __future__ import annotations

import numpy as np

from chip_focus_qc.metrics import compute_patch_metric_maps


def test_focus_metrics_score_sharp_patch_above_blurred_patch() -> None:
    sharp = np.indices((128, 128)).sum(axis=0) % 2
    blurred = np.full((128, 128), 0.5, dtype=np.float32)

    sharp_maps = compute_patch_metric_maps(sharp.astype(np.float32), patch_size=64)
    blurred_maps = compute_patch_metric_maps(blurred, patch_size=64)

    assert sharp_maps.laplacian_var.mean() > blurred_maps.laplacian_var.mean()
    assert sharp_maps.tenengrad.mean() > blurred_maps.tenengrad.mean()
    assert sharp_maps.high_frequency.mean() > blurred_maps.high_frequency.mean()
