from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.metrics import block_artifact_score, z_map_smoothness
from chip_focus_qc.fusion import (
    FusionResult,
    PatchGrid,
    fuse_stack,
    hard_patch_best_plane_fusion,
    robust_normalize_stack,
    select_z_and_confidence,
)

# Algorithm status vocabulary (honest registry contract):
#   stable       - real, validated-enough implementation, safe to present to users
#   experimental - real implementation, not yet validated for this assay
#   placeholder  - NOT a real implementation; aliases another method, must fall back
#   stub         - interface only; cannot run, must be blocked unless configured
#   unavailable  - real design but a required optional dependency is missing
STATUS_STABLE = "stable"
STATUS_EXPERIMENTAL = "experimental"
STATUS_PLACEHOLDER = "placeholder"
STATUS_STUB = "stub"
STATUS_UNAVAILABLE = "unavailable"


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


def best_single_z(stack: np.ndarray, config: FocusQCConfig, **_: object) -> FusionResult:
    normalized = robust_normalize_stack(stack)
    focus = []
    for z in range(normalized.shape[0]):
        gy, gx = np.gradient(normalized[z])
        focus.append(float(np.mean(gx * gx + gy * gy)))
    return _single_plane_result(stack, config, int(np.argmax(focus)))


def patch_focus_blending(
    stack: np.ndarray,
    config: FocusQCConfig,
    scoring_stack: np.ndarray | None = None,
    artifact_mask: np.ndarray | None = None,
    **_: object,
) -> FusionResult:
    return fuse_stack(stack, config, scoring_stack=scoring_stack, artifact_mask=artifact_mask)


def hard_patch_best_plane(
    stack: np.ndarray,
    config: FocusQCConfig,
    scoring_stack: np.ndarray | None = None,
    artifact_mask: np.ndarray | None = None,
    **_: object,
) -> FusionResult:
    return hard_patch_best_plane_fusion(
        stack, config, scoring_stack=scoring_stack, artifact_mask=artifact_mask
    )


def max_focus_projection(stack: np.ndarray, config: FocusQCConfig, **_: object) -> FusionResult:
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


def multi_scale_laplacian_pyramid(
    stack: np.ndarray,
    config: FocusQCConfig,
    **_: object,
) -> FusionResult:
    # REAL multi-scale Laplacian pyramid fusion (see core/pyramid.py). Marked
    # experimental until validated on real chip data.
    from chip_focus_qc.core.pyramid import laplacian_pyramid_fusion

    return laplacian_pyramid_fusion(stack, config)


def wavelet_edf(stack: np.ndarray, config: FocusQCConfig, **_: object) -> FusionResult:
    # UNAVAILABLE. No real wavelet extended-depth-of-field transform is
    # implemented. The registry marks this 'unavailable' so resolve_algorithm()
    # falls back to a real method and records the reason; it never runs silently.
    raise NotImplementedError(
        "wavelet_edf is not implemented. Real wavelet EDF (PyWavelets) is a future task."
    )


def deep_edof(stack: np.ndarray, config: FocusQCConfig, **_: object) -> FusionResult:
    raise NotImplementedError(
        "deep_edof is a plugin interface only. A validated PyTorch model path must "
        "be configured before this method can run for a chip assay."
    )


@dataclass(frozen=True, slots=True)
class AlgorithmSpec:
    """Honest, machine-readable description of a fusion algorithm."""

    name: str
    func: Algorithm
    status: str
    expected_speed: str  # fast | medium | slow
    expected_quality: str  # low | medium | high | unknown
    supports_gpu: bool
    supports_chunking: bool
    requires_optional_dependency: bool
    dependency_module: str | None
    fallback_allowed: bool
    fallback_to: str | None
    description: str
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def dependency_available(self) -> bool:
        if not self.requires_optional_dependency or self.dependency_module is None:
            return True
        return importlib.util.find_spec(self.dependency_module) is not None

    def as_metadata(self) -> dict[str, object]:
        return {
            "name": self.name,
            "status": self.status,
            "expected_speed": self.expected_speed,
            "expected_quality": self.expected_quality,
            "supports_gpu": self.supports_gpu,
            "supports_chunking": self.supports_chunking,
            "requires_optional_dependency": self.requires_optional_dependency,
            "dependency_module": self.dependency_module,
            "dependency_available": self.dependency_available(),
            "fallback_allowed": self.fallback_allowed,
            "fallback_to": self.fallback_to,
            "description": self.description,
        }


# NOTE: No current algorithm executes on a GPU backend, so supports_gpu is False
# everywhere. This is deliberate honesty: GPU is detected for future use only.
_SPECS: list[AlgorithmSpec] = [
    AlgorithmSpec(
        name="patch",
        func=patch_focus_blending,
        status=STATUS_STABLE,
        expected_speed="medium",
        expected_quality="high",
        supports_gpu=False,
        supports_chunking=False,
        requires_optional_dependency=False,
        dependency_module=None,
        fallback_allowed=False,
        fallback_to=None,
        description="Overlapping patch focus selection with overlap-add blending.",
        aliases=("patch_focus_blending", "patch_overlap_add"),
    ),
    AlgorithmSpec(
        name="hard_patch_best_plane",
        func=hard_patch_best_plane,
        status=STATUS_STABLE,
        expected_speed="medium",
        expected_quality="high",
        supports_gpu=False,
        supports_chunking=False,
        requires_optional_dependency=False,
        dependency_module=None,
        fallback_allowed=False,
        fallback_to=None,
        description="Hard local best-plane selection with seam-aware border feathering "
        "(no cross-z averaging; preserves sharp nuclei/fluorescence).",
        aliases=("hard_patch",),
    ),
    AlgorithmSpec(
        name="max_focus",
        func=max_focus_projection,
        status=STATUS_STABLE,
        expected_speed="fast",
        expected_quality="medium",
        supports_gpu=False,
        supports_chunking=False,
        requires_optional_dependency=False,
        dependency_module=None,
        fallback_allowed=False,
        fallback_to=None,
        description="Per-pixel maximum-gradient z selection (fast, no spatial regularization).",
        aliases=("max_focus_projection",),
    ),
    AlgorithmSpec(
        name="best_z",
        func=best_single_z,
        status=STATUS_STABLE,
        expected_speed="fast",
        expected_quality="low",
        supports_gpu=False,
        supports_chunking=False,
        requires_optional_dependency=False,
        dependency_module=None,
        fallback_allowed=False,
        fallback_to=None,
        description="Single best global z-plane baseline (no fusion).",
        aliases=("best_single_z",),
    ),
    AlgorithmSpec(
        name="pyramid",
        func=multi_scale_laplacian_pyramid,
        status=STATUS_EXPERIMENTAL,
        expected_speed="slow",
        expected_quality="high",
        supports_gpu=False,
        supports_chunking=False,
        requires_optional_dependency=False,
        dependency_module=None,
        fallback_allowed=False,
        fallback_to=None,
        description="Real multi-scale Laplacian pyramid fusion (experimental until validated).",
        aliases=("multi_scale_laplacian_pyramid",),
    ),
    AlgorithmSpec(
        name="wavelet",
        func=wavelet_edf,
        status=STATUS_UNAVAILABLE,
        expected_speed="medium",
        expected_quality="unknown",
        supports_gpu=False,
        supports_chunking=False,
        requires_optional_dependency=True,
        dependency_module="pywt",
        fallback_allowed=True,
        fallback_to="patch",
        description="Wavelet extended-depth-of-field fusion (UNAVAILABLE, not implemented).",
        aliases=("wavelet_edf",),
    ),
    AlgorithmSpec(
        name="deep_edof",
        func=deep_edof,
        status=STATUS_STUB,
        expected_speed="slow",
        expected_quality="unknown",
        supports_gpu=True,
        supports_chunking=True,
        requires_optional_dependency=True,
        dependency_module="torch",
        fallback_allowed=False,
        fallback_to=None,
        description="Deep extended-depth-of-field plugin interface (STUB, requires a validated model).",
    ),
]


def _build_registry(specs: list[AlgorithmSpec]) -> dict[str, AlgorithmSpec]:
    registry: dict[str, AlgorithmSpec] = {}
    for spec in specs:
        registry[spec.name] = spec
        for alias in spec.aliases:
            registry[alias] = spec
    return registry


ALGORITHM_SPECS: dict[str, AlgorithmSpec] = _build_registry(_SPECS)

# Backward-compatible name -> callable mapping (kept for existing imports/tests).
ALGORITHM_REGISTRY: dict[str, Algorithm] = {name: spec.func for name, spec in ALGORITHM_SPECS.items()}


def algorithm_metadata() -> dict[str, dict[str, object]]:
    """Return honest metadata for every canonical algorithm (for manifests/reports)."""

    return {spec.name: spec.as_metadata() for spec in _SPECS}


@dataclass(frozen=True, slots=True)
class ResolvedAlgorithm:
    requested: str
    name: str
    spec: AlgorithmSpec
    status: str
    fallback_reason: str

    @property
    def fell_back(self) -> bool:
        return self.name != self.requested


def get_spec(name: str) -> AlgorithmSpec:
    if name not in ALGORITHM_SPECS:
        raise ValueError(f"Unknown fusion algorithm: {name}")
    return ALGORITHM_SPECS[name]


def resolve_algorithm(name: str, *, allow_stub: bool = False, _depth: int = 0) -> ResolvedAlgorithm:
    """Resolve a requested algorithm to one that can honestly run.

    Placeholders and missing-dependency methods fall back to their declared
    ``fallback_to`` target and the reason is recorded. Stubs are blocked unless
    a real plugin is explicitly configured (``allow_stub``).
    """

    if _depth > 4:
        raise ValueError(f"Algorithm fallback chain too deep starting at {name!r}")
    spec = get_spec(name)
    requested = spec.name

    if spec.status == STATUS_STUB and not allow_stub:
        raise RuntimeError(
            f"Algorithm {requested!r} is a stub and cannot run: {spec.description} "
            f"Configure a validated plugin/model before use."
        )

    if spec.requires_optional_dependency and not spec.dependency_available():
        reason = (
            f"{requested} requires optional dependency '{spec.dependency_module}', "
            "which is not installed"
        )
        if spec.fallback_allowed and spec.fallback_to:
            fallback = resolve_algorithm(spec.fallback_to, allow_stub=allow_stub, _depth=_depth + 1)
            return ResolvedAlgorithm(
                requested=requested,
                name=fallback.name,
                spec=fallback.spec,
                status=fallback.spec.status,
                fallback_reason=f"{reason}; fell back to {fallback.name}",
            )
        raise RuntimeError(reason)

    if spec.status in (STATUS_PLACEHOLDER, STATUS_UNAVAILABLE):
        label = "a placeholder" if spec.status == STATUS_PLACEHOLDER else "unavailable"
        reason = f"{requested} is {label} ({spec.description})"
        if spec.fallback_allowed and spec.fallback_to:
            fallback = resolve_algorithm(spec.fallback_to, allow_stub=allow_stub, _depth=_depth + 1)
            return ResolvedAlgorithm(
                requested=requested,
                name=fallback.name,
                spec=fallback.spec,
                status=fallback.spec.status,
                fallback_reason=f"{reason}; fell back to {fallback.name}",
            )
        raise RuntimeError(reason)

    return ResolvedAlgorithm(
        requested=requested,
        name=spec.name,
        spec=spec,
        status=spec.status,
        fallback_reason="",
    )


def run_algorithm(
    name: str, stack: np.ndarray, config: FocusQCConfig, **kwargs: object
) -> AlgorithmResult:
    if name not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown fusion algorithm: {name}")
    started = time.perf_counter()
    result = ALGORITHM_REGISTRY[name](stack, config, **kwargs)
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


def run_resolved_algorithm(
    resolved: ResolvedAlgorithm, stack: np.ndarray, config: FocusQCConfig
) -> AlgorithmResult:
    """Run an already-resolved algorithm (the one that honestly executed)."""

    return run_algorithm(resolved.name, stack, config)
