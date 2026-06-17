from __future__ import annotations

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.adaptive_config import auto_configure_stack
from chip_focus_qc.core.fusion_algorithms import run_algorithm
from chip_focus_qc.core.masks import RegionMasks, build_region_masks
from chip_focus_qc.core.preprocessing import build_scoring_stack
from chip_focus_qc.core.pyramid import laplacian_pyramid_fusion
from chip_focus_qc.core.region_metrics import recommend_output, region_aware_improvements
from chip_focus_qc.core.metrics import z_map_smoothness
from chip_focus_qc.fusion import fuse_stack, smooth_selected_z_map


def _complementary_stack(n=6, size=192) -> np.ndarray:
    rng = np.random.default_rng(0)
    planes = []
    for z in range(n):
        p = rng.random((size, size), dtype=np.float32) * 0.12
        y = 16 + 22 * z
        p[y : y + 12, 16 : size - 16] = 1.0
        planes.append(p)
    return np.stack(planes, axis=0)


def _wall_and_texture_stack(size=128) -> np.ndarray:
    rng = np.random.default_rng(1)
    base = np.tile(np.linspace(0.2, 0.8, size, dtype=np.float32), (size, 1))  # illumination gradient
    base[:, 12:16] = 1.0  # bright straight device wall
    base[40:90, 40:90] += rng.random((50, 50), dtype=np.float32) * 0.3  # textured "cells"
    return np.stack([base, base + 0.01, base - 0.01], axis=0).astype(np.float32)


# --- masks ---

def test_hardware_edge_mask_flags_wall_and_cell_texture_present() -> None:
    raw = _wall_and_texture_stack()
    scoring, _ = build_scoring_stack(raw, FocusQCConfig())
    masks = build_region_masks(raw, scoring, FocusQCConfig())
    assert masks.hardware_edge[:, 8:20].any()  # wall flagged as hardware
    assert masks.cell_texture.mean() > 0.0  # some cell-like texture detected
    assert masks.biological_roi.mean() > 0.0


def test_artifact_mask_includes_saturation() -> None:
    raw = _wall_and_texture_stack()
    raw[:, 100:110, 100:110] = 1.0  # saturated blob
    scoring, _ = build_scoring_stack(raw, FocusQCConfig())
    masks = build_region_masks(raw, scoring, FocusQCConfig())
    assert masks.saturation[100:110, 100:110].any()
    assert masks.artifact[100:110, 100:110].any()


# --- region metrics ignore hardware edges ---

def test_region_metrics_ignore_hardware_edges() -> None:
    shape = (64, 64)
    best = np.full(shape, 0.3, dtype=np.float32)
    fused = best.copy()
    y, x = np.indices((8, 64))
    fused[0:8, :] = ((x + y) % 2).astype(np.float32)  # sharpen ONLY the hardware band

    hw = np.zeros(shape, dtype=bool); hw[0:8, :] = True
    roi = np.zeros(shape, dtype=bool); roi[30:60, :] = True
    masks = RegionMasks(
        biological_roi=roi, cell_texture=roi, hardware_edge=hw,
        artifact=hw, saturation=np.zeros(shape, bool), low_signal=np.zeros(shape, bool),
    )
    impr = region_aware_improvements(fused, best, np.ones(shape, np.float32), masks, 0.0)
    assert abs(impr["biological_roi_focus_improvement"]) < 1e-3  # ROI unchanged
    assert impr["hardware_region_focus_improvement"] > 0.1  # change confined to hardware


# --- blending flags ---

def test_confidence_and_artifact_blending_flags() -> None:
    stack = _complementary_stack()
    cfg = FocusQCConfig(patch_size=48, patch_stride=24)
    mask = np.zeros(stack.shape[1:], dtype=bool)
    mask[:20, :] = True
    with_mask = fuse_stack(stack, cfg, artifact_mask=mask)
    without_mask = fuse_stack(stack, cfg)
    assert with_mask.confidence_weighting_used is True
    assert with_mask.artifact_weighting_used is True
    assert without_mask.artifact_weighting_used is False


# --- z-map smoothing ---

def test_z_smoothing_reduces_noise() -> None:
    rng = np.random.default_rng(7)
    noisy = rng.integers(0, 6, size=(16, 16)).astype(np.int16)
    smoothed = smooth_selected_z_map(noisy, method="median", strength=1.0)
    assert z_map_smoothness(smoothed) > z_map_smoothness(noisy)


# --- real pyramid is not max_focus ---

def test_real_pyramid_differs_from_max_focus() -> None:
    stack = _complementary_stack()
    cfg = FocusQCConfig()
    pyr = laplacian_pyramid_fusion(stack, cfg)
    mx = run_algorithm("max_focus", stack, cfg).result
    assert pyr.fused_image.shape == stack.shape[1:]
    assert float(np.mean(np.abs(pyr.fused_image - mx.fused_image))) > 0.01


# --- recommendation logic ---

def test_recommendation_best_z_when_fusion_worse() -> None:
    shape = (32, 32)
    masks = RegionMasks(
        biological_roi=np.ones(shape, bool), cell_texture=np.ones(shape, bool),
        hardware_edge=np.zeros(shape, bool), artifact=np.zeros(shape, bool),
        saturation=np.zeros(shape, bool), low_signal=np.zeros(shape, bool),
    )
    impr = {
        "biological_roi_focus_improvement": -0.3,
        "cell_texture_focus_improvement": -0.3,
    }
    rec_type, _reason, status, _benefit = recommend_output(
        num_z=10, improvements=impr, masks=masks, artifact_risk=0.1, config=FocusQCConfig()
    )
    assert rec_type == "best_z_reference"
    assert status == "worse"


def test_recommendation_single_z_not_applicable() -> None:
    shape = (16, 16)
    masks = RegionMasks(
        biological_roi=np.ones(shape, bool), cell_texture=np.ones(shape, bool),
        hardware_edge=np.zeros(shape, bool), artifact=np.zeros(shape, bool),
        saturation=np.zeros(shape, bool), low_signal=np.zeros(shape, bool),
    )
    rec_type, _r, status, _b = recommend_output(
        num_z=1, improvements={"biological_roi_focus_improvement": 0.0, "cell_texture_focus_improvement": 0.0},
        masks=masks, artifact_risk=0.0, config=FocusQCConfig(),
    )
    assert rec_type == "best_z_reference"
    assert status == "not_applicable_single_z"


# --- adaptive selection of all visible parameters ---

def test_adaptive_selects_all_visible_parameters() -> None:
    decision = auto_configure_stack(_complementary_stack(), FocusQCConfig(mode="auto"))
    auto = decision.auto_selected_parameters
    expected = {
        "patch_size", "patch_stride", "fusion_window_type", "center_weight", "center_sigma",
        "defocus_threshold_mode", "defocus_threshold_value", "laplacian_weight", "tenengrad_weight",
        "high_frequency_weight", "local_contrast_weight", "blur_effect_weight",
        "z_smoothing_enabled", "z_smoothing_strength", "z_smoothing_method",
        "registration_enabled", "registration_method", "min_fusion_confidence",
        "max_unresolved_patch_fraction", "output_dtype", "background_correction",
        "denoise_for_scoring", "denoise_strength", "algorithm",
    }
    assert expected.issubset(auto.keys())
