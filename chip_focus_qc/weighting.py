from __future__ import annotations

import numpy as np


def center_weight_mask(
    grid_shape: tuple[int, int],
    center_weight: float = 0.7,
    sigma: float = 0.38,
) -> np.ndarray:
    """Return normalized radial/Gaussian patch weights.

    The center_weight parameter controls the mixture between uniform evidence
    and biology-prior evidence:

        w = (1 - center_weight) * uniform + center_weight * gaussian_center

    The Gaussian term is exp(-r^2 / (2*sigma^2)), where r is measured on a
    normalized grid with image center at (0, 0). After construction, weights are
    normalized to sum to 1 so scores are comparable across image sizes.
    """

    rows, cols = grid_shape
    y = np.linspace(-1.0, 1.0, rows, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, cols, dtype=np.float32)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    radius_sq = xx * xx + yy * yy
    gaussian = np.exp(-radius_sq / (2.0 * sigma * sigma)).astype(np.float32)
    uniform = np.ones_like(gaussian, dtype=np.float32)
    weights = (1.0 - center_weight) * uniform + center_weight * gaussian
    return weights / max(float(weights.sum()), 1e-8)


def biologically_relevant_mask(
    weights: np.ndarray,
    relevance_quantile: float = 0.55,
) -> np.ndarray:
    threshold = float(np.quantile(weights, relevance_quantile))
    return weights >= threshold
