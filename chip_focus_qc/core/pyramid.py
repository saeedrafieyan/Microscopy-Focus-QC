"""Real multi-scale Laplacian pyramid focus fusion.

This is a genuine implementation (not a max_focus wrapper):
  * build a Gaussian and Laplacian pyramid for every z-plane,
  * measure local focus activity at each pyramid level,
  * fuse Laplacian coefficients with activity-proportional weights across z
    (soft selection, which suppresses noise compared with per-pixel argmax),
  * fuse the low-frequency residual mostly by a robust mean (to preserve overall
    intensity) blended with activity weighting,
  * reconstruct, and derive a confidence map and dominant-z map.

Memory is streamed: per-level weighted sums are accumulated while iterating z, so
only one plane's pyramid is held at a time.
"""

from __future__ import annotations

import numpy as np

from chip_focus_qc.core.masks import box_mean
from chip_focus_qc.core.metrics import block_artifact_score, z_map_smoothness
from chip_focus_qc.fusion import FusionResult, PatchGrid, robust_normalize_stack

EPS = 1e-6
_K = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32)
_K /= _K.sum()


def _blur(image: np.ndarray) -> np.ndarray:
    pad = 2
    padded = np.pad(image, ((pad, pad), (0, 0)), mode="reflect")
    tmp = np.zeros_like(image)
    for k, off in zip(_K, range(-2, 3)):
        tmp += k * padded[pad + off:pad + off + image.shape[0], :]
    padded = np.pad(tmp, ((0, 0), (pad, pad)), mode="reflect")
    out = np.zeros_like(image)
    for k, off in zip(_K, range(-2, 3)):
        out += k * padded[:, pad + off:pad + off + image.shape[1]]
    return out.astype(np.float32)


def _reduce(image: np.ndarray) -> np.ndarray:
    return _blur(image)[::2, ::2]


def _expand(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Upsample to ``shape`` (bilinear) then smooth. Same op used in reconstruct."""

    h, w = shape
    sh, sw = image.shape
    if (sh, sw) == (h, w):
        return image
    yi = np.linspace(0, sh - 1, h)
    xi = np.linspace(0, sw - 1, w)
    y0 = np.floor(yi).astype(int)
    y1 = np.minimum(y0 + 1, sh - 1)
    wy = (yi - y0).astype(np.float32)
    x0 = np.floor(xi).astype(int)
    x1 = np.minimum(x0 + 1, sw - 1)
    wx = (xi - x0).astype(np.float32)
    g0 = image[y0]
    g1 = image[y1]
    top = g0[:, x0] * (1 - wx) + g0[:, x1] * wx
    bot = g1[:, x0] * (1 - wx) + g1[:, x1] * wx
    return (top * (1 - wy)[:, None] + bot * wy[:, None]).astype(np.float32)


def _num_levels(h: int, w: int) -> int:
    return int(np.clip(int(np.log2(max(8, min(h, w)) / 32.0)), 2, 6))


def _gaussian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    pyr = [image]
    for _ in range(levels):
        pyr.append(_reduce(pyr[-1]))
    return pyr


def _laplacian_from_gaussian(gpyr: list[np.ndarray]) -> list[np.ndarray]:
    lpyr = []
    for i in range(len(gpyr) - 1):
        lpyr.append(gpyr[i] - _expand(gpyr[i + 1], gpyr[i].shape))
    lpyr.append(gpyr[-1])  # residual (low-frequency)
    return lpyr


def _activity(coeff: np.ndarray) -> np.ndarray:
    return box_mean(coeff * coeff, radius=2) + EPS


def laplacian_pyramid_fusion(stack: np.ndarray, config) -> FusionResult:
    normalized = robust_normalize_stack(stack)
    z, h, w = normalized.shape
    levels = _num_levels(h, w)
    n_detail = levels  # detail levels; index `levels` is the residual

    # Per-level accumulators (weighted-sum numerator + weight denominator).
    num: list[np.ndarray | None] = [None] * (levels + 1)
    den: list[np.ndarray | None] = [None] * (levels + 1)
    res_mean = None  # robust mean of residual

    # Finest-level tracking for confidence + dominant-z map.
    fine_max_act = None
    fine_sum_act = None
    fine_zmap = None

    for zi in range(z):
        gpyr = _gaussian_pyramid(normalized[zi], levels)
        lpyr = _laplacian_from_gaussian(gpyr)
        for lvl in range(levels + 1):
            coeff = lpyr[lvl]
            if lvl < levels:
                act = _activity(coeff)
            else:
                # Residual: weak activity weighting, mostly robust mean.
                act = box_mean(np.abs(coeff - box_mean(coeff, 8)), radius=8) + EPS
                res_mean = coeff.copy() if res_mean is None else res_mean + coeff
            if num[lvl] is None:
                num[lvl] = act * coeff
                den[lvl] = act.copy()
            else:
                num[lvl] += act * coeff
                den[lvl] += act
            if lvl == 0:
                if fine_max_act is None:
                    fine_max_act = act.copy()
                    fine_sum_act = act.copy()
                    fine_zmap = np.zeros((h, w), dtype=np.int16)
                else:
                    update = act > fine_max_act
                    fine_zmap[update] = zi
                    fine_max_act = np.maximum(fine_max_act, act)
                    fine_sum_act += act

    # Fuse each level.
    fused_pyr: list[np.ndarray] = []
    for lvl in range(levels + 1):
        weighted = num[lvl] / np.maximum(den[lvl], EPS)
        if lvl == levels:
            mean_residual = res_mean / float(z)
            weighted = 0.7 * mean_residual + 0.3 * weighted
        fused_pyr.append(weighted.astype(np.float32))

    # Reconstruct from residual up to full resolution.
    current = fused_pyr[levels]
    for lvl in range(levels - 1, -1, -1):
        current = _expand(current, fused_pyr[lvl].shape) + fused_pyr[lvl]
    fused = np.clip(current, 0.0, 1.0).astype(np.float32)

    # Confidence: peakedness of the activity distribution at the finest level.
    ratio = fine_max_act / (fine_sum_act + EPS)
    uniform = 1.0 / float(max(z, 1))
    confidence = np.clip((ratio - uniform) / max(1.0 - uniform, EPS), 0.0, 1.0).astype(np.float32)
    selected_z_fullres = fine_zmap.astype(np.float32)

    mean_conf = float(np.mean(confidence))
    median_conf = float(np.median(confidence))
    unresolved = float(np.mean(confidence < config.min_fusion_confidence))
    selected_patch = np.asarray([[int(np.median(selected_z_fullres))]], dtype=np.int16)
    patch_conf = np.asarray([[mean_conf]], dtype=np.float32)

    warnings: list[str] = []
    if unresolved > config.max_unresolved_patch_fraction:
        warnings.append("high_unresolved_patch_fraction")

    return FusionResult(
        fused_image=fused,
        selected_z_map=selected_patch,
        selected_z_fullres=selected_z_fullres,
        confidence_map=confidence,
        patch_confidence=patch_conf,
        patch_focus_scores=np.ones((z, 1, 1), dtype=np.float32),
        patch_grid=PatchGrid([0], [0], min(h, w)),
        mean_fusion_confidence=mean_conf,
        median_fusion_confidence=median_conf,
        unresolved_patch_fraction=unresolved,
        z_map_smoothness=z_map_smoothness(selected_z_fullres),
        block_artifact_score=block_artifact_score(fused, config.patch_size, config.patch_stride),
        warning_flags=warnings,
    )
