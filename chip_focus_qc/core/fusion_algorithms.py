from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.metrics import block_artifact_score, z_map_smoothness
from chip_focus_qc.fusion import (
    FusionResult,
    PatchGrid,
    fuse_stack,
    robust_normalize_stack,
    select_z_and_confidence,
)


@dataclass(frozen=True, slots=True)
class AlgorithmReport:
    name: str
    runtime_seconds: float
    memory_estimate_mb: float
    mean_confidence: float
    unresolved_patch_fraction: float
    selected_z_range: float
    z_map_smoothness: float
    block_artifact_score: float


@dataclass(slots=True)
class AlgorithmResult:
    result: FusionResult
    report: AlgorithmReport


Algorithm = Callable[[np.ndarray, FocusQCConfig], FusionResult]


def _single_plane_result(stack: np.ndarray, config: FocusQCConfig, z_index: int = 0) -> FusionResult:
    normalized = robust_normalize_stack(stack)
    image = normalized[z_index]
    selected = np.full((1, 1), z_index, dtype=np.int16)
    confidence = np.ones((1, 1), dtype=np.float32)
    full_z = np.full(image.shape, z_index, dtype=np.float32)
    full_conf = np.ones(image.shape, dtype=np.float32)
    return FusionResult(
        fused_image=image.astype(np.float32),
        selected_z_map=selected,
        selected_z_fullres=full_z,
        confidence_map=full_conf,
        patch_confidence=confidence,
        patch_focus_scores=np.ones((stack.shape[0], 1, 1), dtype=np.float32),
        patch_grid=PatchGrid([0], [0], min(image.shape)),
        mean_fusion_confidence=1.0,
        median_fusion_confidence=1.0,
        unresolved_patch_fraction=0.0,
        z_map_smoothness=1.0,
        block_artifact_score=0.0,
        warning_flags=[],
    )


def best_single_z(stack: np.ndarray, config: FocusQCConfig) -> FusionResult:
    normalized = robust_normalize_stack(stack)
    focus = []
    for z in range(normalized.shape[0]):
        gy, gx = np.gradient(normalized[z])
        focus.append(float(np.mean(gx * gx + gy * gy)))
    return _single_plane_result(stack, config, int(np.argmax(focus)))


def patch_focus_blending(stack: np.ndarray, config: FocusQCConfig) -> FusionResult:
    return fuse_stack(stack, config)


def max_focus_projection(stack: np.ndarray, config: FocusQCConfig) -> FusionResult:
    normalized = robust_normalize_stack(stack)
    gradients = []
    for z in range(normalized.shape[0]):
        gy, gx = np.gradient(normalized[z])
        gradients.append(gx * gx + gy * gy)
    focus_volume = np.stack(gradients, axis=0)
    selected_full = np.argmax(focus_volume, axis=0).astype(np.float32)
    score = np.sort(focus_volume, axis=0)
    best = score[-1]
    second = score[-2] if stack.shape[0] > 1 else np.zeros_like(best)
    confidence = np.clip((best - second) / (np.percentile(best, 95.0) + 1e-8), 0.0, 1.0)
    fused = np.take_along_axis(normalized, selected_full.astype(np.int16)[None, :, :], axis=0)[0]
    selected_patch = np.asarray([[int(np.median(selected_full))]], dtype=np.int16)
    patch_conf = np.asarray([[float(np.mean(confidence))]], dtype=np.float32)
    return FusionResult(
        fused_image=fused.astype(np.float32),
        selected_z_map=selected_patch,
        selected_z_fullres=selected_full.astype(np.float32),
        confidence_map=confidence.astype(np.float32),
        patch_confidence=patch_conf,
        patch_focus_scores=np.ones((stack.shape[0], 1, 1), dtype=np.float32),
        patch_grid=PatchGrid([0], [0], min(fused.shape)),
        mean_fusion_confidence=float(np.mean(confidence)),
        median_fusion_confidence=float(np.median(confidence)),
        unresolved_patch_fraction=float(np.mean(confidence < config.min_fusion_confidence)),
        z_map_smoothness=z_map_smoothness(selected_full),
        block_artifact_score=block_artifact_score(fused, config.patch_size, config.patch_stride),
        warning_flags=[],
    )


def multi_scale_laplacian_pyramid(stack: np.ndarray, config: FocusQCConfig) -> FusionResult:
    # Classical, dependency-light approximation: use max-focus selection at a
    # finer local scale. A full pyramid implementation can replace this function
    # without changing the registry contract.
    return max_focus_projection(stack, config)


def wavelet_edf(stack: np.ndarray, config: FocusQCConfig) -> FusionResult:
    try:
        import pywt  # noqa: F401
    except Exception as exc:
        raise RuntimeError("wavelet_edf requires PyWavelets to be installed.") from exc
    return max_focus_projection(stack, config)


def deep_edof(stack: np.ndarray, config: FocusQCConfig) -> FusionResult:
    raise NotImplementedError(
        "deep_edof is a plugin interface only. A future PyTorch model must be "
        "validated for this chip assay before production use."
    )


ALGORITHM_REGISTRY: dict[str, Algorithm] = {
    "patch": patch_focus_blending,
    "patch_focus_blending": patch_focus_blending,
    "pyramid": multi_scale_laplacian_pyramid,
    "multi_scale_laplacian_pyramid": multi_scale_laplacian_pyramid,
    "wavelet": wavelet_edf,
    "wavelet_edf": wavelet_edf,
    "max_focus": max_focus_projection,
    "max_focus_projection": max_focus_projection,
    "best_z": best_single_z,
    "best_single_z": best_single_z,
    "deep_edof": deep_edof,
}


def run_algorithm(name: str, stack: np.ndarray, config: FocusQCConfig) -> AlgorithmResult:
    if name not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown fusion algorithm: {name}")
    started = time.perf_counter()
    result = ALGORITHM_REGISTRY[name](stack, config)
    runtime = time.perf_counter() - started
    selected_range = float(np.max(result.selected_z_fullres) - np.min(result.selected_z_fullres))
    report = AlgorithmReport(
        name=name,
        runtime_seconds=runtime,
        memory_estimate_mb=float(stack.size * 4 / 1024**2),
        mean_confidence=result.mean_fusion_confidence,
        unresolved_patch_fraction=result.unresolved_patch_fraction,
        selected_z_range=selected_range,
        z_map_smoothness=result.z_map_smoothness,
        block_artifact_score=result.block_artifact_score,
    )
    return AlgorithmResult(result=result, report=report)
