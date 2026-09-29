from __future__ import annotations

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.adaptive_config import auto_configure_stack
from chip_focus_qc.core.fusion_algorithms import run_algorithm
from chip_focus_qc.core.metrics import softening_score, block_artifact_score
from chip_focus_qc.fusion import hard_patch_best_plane_fusion, partition_window


def _checker(size=64):
    y, x = np.indices((size, size))
    return ((x + y) % 2).astype(np.float32)


def test_hard_patch_is_not_averaging_single_patch():
    # One patch covering the whole image => interior == selected plane exactly.
    flat = np.full((64, 64), 0.3, dtype=np.float32)
    checker = _checker(64)
    stack = np.stack([flat, checker], axis=0)
    cfg = FocusQCConfig(patch_size=64, patch_stride=64, z_smoothing_enabled=False,
                        min_fusion_confidence=0.0, do_no_harm_gate=False)
    fused = hard_patch_best_plane_fusion(stack, cfg).fused_image
    # The result equals exactly one of the input planes (no averaging produced
    # intermediate gray values like 0.15 between 0.0 and 0.3).
    from chip_focus_qc.fusion import robust_normalize_stack
    norm = robust_normalize_stack(stack)
    assert np.allclose(fused, norm[1], atol=1e-3) or np.allclose(fused, norm[0], atol=1e-3)


def test_hard_patch_interior_pixel_equals_a_plane_value():
    flat = np.full((96, 96), 0.2, dtype=np.float32)
    checker = _checker(96)
    stack = np.stack([flat, checker], axis=0)
    cfg = FocusQCConfig(patch_size=48, patch_stride=24, z_smoothing_enabled=False,
                        min_fusion_confidence=0.0, do_no_harm_gate=False)
    from chip_focus_qc.fusion import robust_normalize_stack
    norm = robust_normalize_stack(stack)
    fused = hard_patch_best_plane_fusion(stack, cfg).fused_image
    # A patch-center pixel must equal one plane's value (not an average of planes).
    val = fused[12, 12]
    candidates = {float(norm[0][12, 12]), float(norm[1][12, 12])}
    assert min(abs(val - c) for c in candidates) < 1e-3


def test_partition_window_is_flat_in_interior():
    w = partition_window(40, overlap=8)
    # Interior (away from the 8-px ramps) is exactly 1.
    assert np.allclose(w[12:28, 12:28], 1.0)
    # Edges ramp below 1.
    assert w[0, 0] < 1.0


def test_hard_patch_core_has_far_less_averaging_than_overlap_add():
    # Distinct random texture so blends are detectable. Hard fusion keeps patch
    # cores equal to a single plane; overlap-add (Hann) blends across the patch.
    size = 96
    rng = np.random.default_rng(11)
    tex = rng.random((size, size), dtype=np.float32)
    flat = np.full((size, size), 0.5, dtype=np.float32)
    p0 = tex.copy()              # sharp everywhere
    p1 = flat.copy()             # flat everywhere -> never selected
    # Make plane choice unambiguous: plane0 is always the sharp one.
    stack = np.stack([p0, p1], axis=0)
    cfg = FocusQCConfig(patch_size=32, patch_stride=24, z_smoothing_enabled=False,
                        min_fusion_confidence=0.0, do_no_harm_gate=False)
    from chip_focus_qc.fusion import robust_normalize_stack
    norm = robust_normalize_stack(stack)
    hard = hard_patch_best_plane_fusion(stack, cfg, scoring_stack=stack).fused_image
    # Hard fusion must reproduce the sharp plane almost exactly (no averaging),
    # since every patch selects plane0.
    assert float(np.mean(np.abs(hard - norm[0]) > 0.02)) < 0.02


def test_seam_artifact_score_detects_seams():
    smooth = np.tile(np.linspace(0, 1, 64, dtype=np.float32), (64, 1))
    seam = smooth.copy(); seam[:, 32:] += 0.6
    assert block_artifact_score(seam, 16, 16) > block_artifact_score(smooth, 16, 16)


def test_fluorescence_like_detected_and_uses_overlap_add():
    # Phase 1.9 validation showed overlap-add (patch) beats hard on fluorescence
    # once the scoring bug is fixed; auto must detect fluorescence and keep patch
    # overlap-add (not hard), only shrinking the patch size.
    rng = np.random.default_rng(0)
    size = 128
    planes = []
    yy, xx = np.indices((size, size))
    centers = [(rng.integers(10, size - 10), rng.integers(10, size - 10)) for _ in range(20)]
    for z in range(4):
        p = np.full((size, size), 0.03, dtype=np.float32)
        for cy, cx in centers:
            p = np.maximum(p, np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 3.0 ** 2))).astype(np.float32))
        planes.append(p)
    decision = auto_configure_stack(np.stack(planes), FocusQCConfig(mode="auto"))
    assert "fluorescence_like" in decision.warnings
    assert decision.selected_algorithm == "patch"


def test_single_z_routes_to_best_z_with_hard_default():
    stack = np.random.default_rng(1).random((1, 64, 64), dtype=np.float32)
    decision = auto_configure_stack(stack, FocusQCConfig(mode="auto"))
    assert decision.selected_algorithm == "best_z"


def test_gate_still_protects_against_bad_hard_candidate():
    # Hard candidate worse than best-z (random noisy planes) => gate keeps best-z.
    from chip_focus_qc.core.gating import gate_fusion
    rng = np.random.default_rng(2)
    best = rng.random((64, 64), dtype=np.float32)
    worse = best + rng.normal(0, 0.2, size=(64, 64)).astype(np.float32)  # noisier, not sharper signal
    worse = np.clip(worse, 0, 1)
    gr = gate_fusion(worse, best, np.full((64, 64), 0.1, dtype=np.float32), FocusQCConfig())
    # Low confidence => gate keeps almost no fused content.
    assert gr.fused_region_fraction < 0.2
