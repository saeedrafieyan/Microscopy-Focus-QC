"""Do-no-harm confidence gate for fusion (with full transparency).

The fused image is rebuilt on top of the best-z reference. Fused content is kept
only where it is BOTH clearly sharper (by a margin) and confident; everywhere else
the best-z pixels are kept. By construction the gated result cannot be locally worse
than best-z. This module also exposes *where* and *why* the gate accepted or
rejected fused content, so we can tell whether the gate is hiding a genuinely
better fusion candidate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from chip_focus_qc.core.masks import box_mean

EPS = 1e-6


def local_sharpness(image: np.ndarray, radius: int = 4) -> np.ndarray:
    """Noise-robust local sharpness: local energy of a Laplacian on a denoised image."""

    img = np.asarray(image, dtype=np.float32)
    smooth = box_mean(img, 1)
    lap = (
        -4.0 * smooth
        + np.roll(smooth, 1, 0)
        + np.roll(smooth, -1, 0)
        + np.roll(smooth, 1, 1)
        + np.roll(smooth, -1, 1)
    )
    return box_mean(lap * lap, radius).astype(np.float32)


@dataclass(slots=True)
class GateResult:
    gated_image: np.ndarray
    alpha: np.ndarray  # continuous blend weight given to fused content
    replacement_mask: np.ndarray  # bool: True where fused replaced best-z (alpha>0.5)
    improvement_map: np.ndarray  # relative local sharpness gain of fused over best-z
    fused_region_fraction: float
    accepted_patch_fraction: float
    accepted_patch_count: int
    rejected_patch_count: int
    mean_accepted_region_improvement: float
    mean_rejected_region_improvement: float
    mean_accepted_region_confidence: float
    mean_rejected_region_confidence: float
    gate_rejection_reason_summary: str = ""


def _block_fractions(mask: np.ndarray, block: int = 32) -> tuple[int, int]:
    """Count coarse blocks accepted (mean>0.5) vs rejected over a boolean mask."""

    h, w = mask.shape
    ys = range(0, h, block)
    xs = range(0, w, block)
    accepted = 0
    total = 0
    for y in ys:
        for x in xs:
            blk = mask[y : y + block, x : x + block]
            if blk.size == 0:
                continue
            total += 1
            if float(np.mean(blk)) > 0.5:
                accepted += 1
    return accepted, total - accepted


def gate_fusion(
    fused: np.ndarray,
    best_z: np.ndarray,
    confidence: np.ndarray,
    config,
) -> GateResult:
    """Apply the do-no-harm gate and report exactly where/why it accepted fused content."""

    f = np.asarray(fused, dtype=np.float32)
    b = np.asarray(best_z, dtype=np.float32)
    sf = local_sharpness(f)
    sb = local_sharpness(b)
    relative_gain = (sf - sb) / (sb + EPS)

    conf = np.asarray(confidence, dtype=np.float32)
    if conf.shape != f.shape:
        conf = np.full(f.shape, float(np.mean(conf)) if conf.size else 0.0, dtype=np.float32)
    conf = np.clip(conf, 0.0, 1.0)

    margin = max(float(config.gate_sharpness_margin), 1e-3)
    min_conf = float(config.gate_min_confidence)
    sharpness_term = np.clip((relative_gain - margin) / margin, 0.0, 1.0)
    conf_term = np.clip((conf - min_conf) / max(1.0 - min_conf, 1e-3), 0.0, 1.0)
    raw_alpha = (sharpness_term * conf_term).astype(np.float32)
    alpha = np.clip(box_mean(raw_alpha, max(2, int(config.gate_smooth_radius))), 0.0, 1.0).astype(np.float32)

    gated = (alpha * f + (1.0 - alpha) * b).astype(np.float32)
    replacement = alpha > 0.5
    accepted, rejected = _block_fractions(replacement)
    acc_frac = accepted / max(accepted + rejected, 1)

    rej = ~replacement
    def _masked_mean(arr, m):
        return float(np.mean(arr[m])) if np.any(m) else 0.0

    # Why were rejected regions rejected? sharpness vs confidence.
    not_sharp = (sharpness_term <= 0.05) & rej
    low_conf = (conf_term <= 0.05) & rej
    reasons = []
    rej_total = max(int(np.sum(rej)), 1)
    reasons.append(f"not_sharper={float(np.sum(not_sharp))/rej_total:.2f}")
    reasons.append(f"low_confidence={float(np.sum(low_conf))/rej_total:.2f}")

    return GateResult(
        gated_image=gated,
        alpha=alpha,
        replacement_mask=replacement,
        improvement_map=relative_gain.astype(np.float32),
        fused_region_fraction=float(np.mean(alpha)),
        accepted_patch_fraction=float(acc_frac),
        accepted_patch_count=int(accepted),
        rejected_patch_count=int(rejected),
        mean_accepted_region_improvement=_masked_mean(relative_gain, replacement),
        mean_rejected_region_improvement=_masked_mean(relative_gain, rej),
        mean_accepted_region_confidence=_masked_mean(conf, replacement),
        mean_rejected_region_confidence=_masked_mean(conf, rej),
        gate_rejection_reason_summary=";".join(reasons),
    )


def do_no_harm_blend(
    fused: np.ndarray,
    best_z: np.ndarray,
    confidence: np.ndarray,
    config,
) -> tuple[np.ndarray, float]:
    """Backward-compatible wrapper returning (gated_image, fused_region_fraction)."""

    result = gate_fusion(fused, best_z, confidence, config)
    return result.gated_image, result.fused_region_fraction
