from __future__ import annotations

import numpy as np

from chip_focus_qc.weighting import biologically_relevant_mask, center_weight_mask


def test_center_weighting_prioritizes_middle_and_normalizes() -> None:
    weights = center_weight_mask((5, 5), center_weight=0.8, sigma=0.4)

    assert np.isclose(weights.sum(), 1.0)
    assert weights[2, 2] > weights[0, 0]
    assert weights[2, 2] > weights[0, 2]


def test_relevant_mask_selects_center_region() -> None:
    weights = center_weight_mask((5, 5), center_weight=0.8, sigma=0.4)
    mask = biologically_relevant_mask(weights, relevance_quantile=0.7)

    assert mask[2, 2]
    assert not mask[0, 0]
