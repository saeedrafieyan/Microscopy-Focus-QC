from __future__ import annotations

import numpy as np

from chip_focus_qc.core.metrics import (
    focus_improvement_over_best_z,
    high_confidence_area_fraction,
    regional_focus_scores,
    tenengrad_focus,
    unresolved_area_fraction,
    z_map_noise_score,
)


def _checkerboard(size: int = 64) -> np.ndarray:
    rows = np.arange(size)[:, None]
    cols = np.arange(size)[None, :]
    return ((rows + cols) % 2).astype(np.float32)


def test_sharper_image_has_higher_focus() -> None:
    sharp = _checkerboard()
    blurry = np.full_like(sharp, 0.5)
    assert tenengrad_focus(sharp) > tenengrad_focus(blurry)


def test_focus_improvement_positive_when_fused_is_sharper() -> None:
    fused = _checkerboard()
    best_z = np.full_like(fused, 0.5)
    improvement = focus_improvement_over_best_z(fused, best_z)
    assert set(improvement) == {"overall", "central", "edge"}
    assert improvement["overall"] > 0.0


def test_focus_improvement_negative_when_fused_is_worse() -> None:
    best_z = _checkerboard()
    fused = np.full_like(best_z, 0.5)
    improvement = focus_improvement_over_best_z(fused, best_z)
    assert improvement["overall"] < 0.0


def test_regional_focus_scores_keys() -> None:
    scores = regional_focus_scores(_checkerboard())
    assert set(scores) == {"overall", "central", "edge"}


def test_confidence_area_fractions() -> None:
    conf = np.array([[0.1, 0.6], [0.9, 0.2]], dtype=np.float32)
    assert high_confidence_area_fraction(conf, 0.5) == 0.5
    assert unresolved_area_fraction(conf, 0.25) == 0.5


def test_z_map_noise_score_bounds() -> None:
    smooth = np.zeros((8, 8), dtype=np.float32)
    noisy = np.random.default_rng(0).integers(0, 5, size=(8, 8)).astype(np.float32)
    assert 0.0 <= z_map_noise_score(smooth) <= 1.0
    assert z_map_noise_score(noisy) > z_map_noise_score(smooth)
