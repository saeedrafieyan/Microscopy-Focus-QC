from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.fusion_algorithms import ResolvedAlgorithm, resolve_algorithm
from chip_focus_qc.core.metrics import (
    edge_density,
    focus_energy_map,
    is_fluorescence_like,
    low_signal_score,
    saturation_fraction,
    texture_density,
)
from chip_focus_qc.core.resource_manager import ResourceInfo, choose_resources
from chip_focus_qc.fusion import overlapping_patch_grid
from chip_focus_qc.metrics import signal_to_noise_proxy


@dataclass(frozen=True, slots=True)
class ModeProfile:
    name: str
    patch_scale: float
    stride_fraction: float
    algorithm: str
    smoothing_floor: float | None
    summary: str


# Visible production modes: auto, fast_preview, balanced, quality, baseline.
# low_memory / microscope_online_prototype remain as advanced/legacy presets.
MODE_PROFILES: dict[str, ModeProfile] = {
    "fast_preview": ModeProfile(
        "fast_preview", 1.5, 1.0, "max_focus", None,
        "fast_preview: per-pixel max-focus projection, large patches/stride; lowest runtime, preview quality",
    ),
    "balanced": ModeProfile(
        "balanced", 1.0, 0.5, "patch", None,
        "balanced: overlapping patch focus blending at moderate stride (default practical method)",
    ),
    "quality": ModeProfile(
        "quality", 0.75, 0.4, "pyramid", 0.5,
        "quality: real multi-scale Laplacian pyramid fusion (experimental), finest detail",
    ),
    "baseline": ModeProfile(
        "baseline", 1.0, 1.0, "best_z", None,
        "baseline: single best-z plane, no fusion (reference only)",
    ),
    "low_memory": ModeProfile(
        "low_memory", 1.75, 0.9, "patch", None,
        "low_memory: large patches/near-full stride to reduce patch count and memory",
    ),
    "microscope_online_prototype": ModeProfile(
        "microscope_online_prototype", 1.5, 1.0, "max_focus", None,
        "microscope_online_prototype: fast focus evaluation for adaptive acquisition (PROTOTYPE)",
    ),
}
_MODE_ALIASES = {"fast": "fast_preview"}


def _resolve_mode(mode: str) -> str:
    if mode == "auto":
        return "balanced"
    mode = _MODE_ALIASES.get(mode, mode)
    return mode if mode in MODE_PROFILES else "balanced"


@dataclass(frozen=True, slots=True)
class AutoFusionDecision:
    config: FocusQCConfig
    fusion_mode: str
    selected_algorithm: str
    requested_algorithm: str
    algorithm_status: str
    algorithm_fallback_reason: str
    mode_behavior_summary: str
    resource_info: ResourceInfo
    texture_density: float
    edge_density: float
    signal_to_noise_proxy: float
    saturation_fraction: float
    low_signal_score: float
    focus_separability: float
    auto_selected_parameters: dict[str, object]
    warnings: list[str]

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["resource_info"] = self.resource_info.as_dict()
        return data


def _base_patch_size(height: int, width: int, texture: float) -> int:
    min_dim = min(height, width)
    if min_dim < 512:
        base = 64
    elif min_dim < 1400:
        base = 96
    elif min_dim < 2500:
        base = 128
    else:
        base = 160
    if texture < 0.12:
        base = min(256, int(base * 1.5))
    elif texture > 0.28:
        base = max(48, int(base * 0.75))
    return base


def _focus_separability(stack: np.ndarray) -> float:
    """How much focus varies across z (0 = flat/no complementary focus, 1 = strong)."""

    sub = stack[:, ::4, ::4].astype(np.float32)
    curve = np.array([float(np.mean(focus_energy_map(sub[z]))) for z in range(sub.shape[0])])
    if curve.size <= 1:
        return 0.0
    lo, hi = float(curve.min()), float(curve.max())
    return float((hi - lo) / (hi + 1e-8))


def auto_configure_stack(stack: np.ndarray, base_config: FocusQCConfig) -> AutoFusionDecision:
    """Inspect a z-stack and choose ALL fusion parameters adaptively for this series."""

    z, height, width = stack.shape
    middle = np.asarray(stack[z // 2], dtype=np.float32)
    texture = texture_density(middle)
    edges = edge_density(middle)
    snr = signal_to_noise_proxy(middle)
    saturation = saturation_fraction(stack)
    low_signal = low_signal_score(stack)
    separability = _focus_separability(stack)
    fluorescence_like = bool(z > 1 and is_fluorescence_like(stack))
    warnings: list[str] = []
    if fluorescence_like:
        warnings.append("fluorescence_like")

    requested_mode = base_config.mode
    mode = _resolve_mode(requested_mode)
    profile = MODE_PROFILES[mode]

    # --- patch geometry ---
    if base_config.auto_parameters:
        patch_size = max(32, min(int(_base_patch_size(height, width, texture) * profile.patch_scale), min(height, width)))
        if fluorescence_like and requested_mode == "auto":
            # Smaller patches preserve sharp local nuclei for hard best-plane fusion.
            patch_size = max(48, int(patch_size * 0.6))
        patch_stride = max(8, int(patch_size * profile.stride_fraction))
    else:
        patch_size = min(base_config.patch_size, height, width)
        patch_stride = min(base_config.patch_stride, patch_size)

    fusion_mode = "adaptive_fusion"
    if z == 1:
        fusion_mode = "single_plane_passthrough"
        warnings.append("single_z_plane")
    elif z == 2:
        fusion_mode = "limited_z_fusion"
        warnings.append("limited_z_fusion")
    elif z < 4:
        warnings.append("few_z_planes")
    if separability < 0.15 and z > 1:
        warnings.append("low_focus_separability")

    # --- adaptive secondary parameters (only when auto_parameters) ---
    auto: dict[str, object] = {}
    if base_config.auto_parameters:
        # Focus-cue weights adapt to noise/texture.
        laplacian_w = base_config.laplacian_weight
        tenengrad_w = base_config.tenengrad_weight
        high_freq_w = base_config.high_frequency_weight
        local_contrast_w = base_config.local_contrast_weight
        blur_w = base_config.blur_effect_weight
        if snr < 4.0:
            high_freq_w *= 0.5
            local_contrast_w *= 1.5
            tenengrad_w *= 1.2
            warnings.append("high_noise_or_low_snr")
        if texture < 0.12:
            warnings.append("sparse_texture")

        fusion_window = "gaussian" if (snr < 4.0 or texture < 0.12) else "hann"
        center_weight = 0.8 if edges > 0.12 else 0.7
        center_sigma = 0.45 if min(height, width) >= 1400 else 0.38

        smoothing_enabled = z > 1
        smoothing_strength = base_config.z_smoothing_strength
        if profile.smoothing_floor is not None:
            smoothing_strength = max(smoothing_strength, profile.smoothing_floor)
        if texture < 0.12:
            smoothing_strength = max(smoothing_strength, 0.7)
        if z < 4:
            smoothing_strength = min(smoothing_strength, 0.35)
        smoothing_method = "median" if snr < 3.0 else "confidence_aware"

        # Preprocessing adapts to noise; background correction on for chip data.
        background_correction = True
        denoise_for_scoring = snr < 3.5
        denoise_strength = 0.4 if denoise_for_scoring else 0.0

        min_conf = 0.20 if snr < 4.0 else base_config.min_fusion_confidence
        max_unresolved = base_config.max_unresolved_patch_fraction
        output_dtype = base_config.output_dtype  # uint16 default keeps detail

        auto = {
            "patch_size": patch_size,
            "patch_stride": min(patch_stride, patch_size),
            "fusion_window_type": fusion_window,
            "center_weight": center_weight,
            "center_sigma": center_sigma,
            "defocus_threshold_mode": "quantile",
            "defocus_threshold_value": 0.25,
            "laplacian_weight": laplacian_w,
            "tenengrad_weight": tenengrad_w,
            "high_frequency_weight": high_freq_w,
            "local_contrast_weight": local_contrast_w,
            "blur_effect_weight": blur_w,
            "z_smoothing_enabled": smoothing_enabled,
            "z_smoothing_strength": smoothing_strength,
            "z_smoothing_method": smoothing_method,
            "registration_enabled": False,
            "registration_method": "none",
            "min_fusion_confidence": min_conf,
            "max_unresolved_patch_fraction": max_unresolved,
            "output_dtype": output_dtype,
            "background_correction": background_correction,
            "denoise_for_scoring": denoise_for_scoring,
            "denoise_strength": denoise_strength,
        }
    else:
        auto = {"patch_size": patch_size, "patch_stride": min(patch_stride, patch_size)}

    grid = overlapping_patch_grid(height, width, patch_size, patch_stride)
    resources = choose_resources(
        z=z, height=height, width=width,
        patch_rows=grid.shape[0], patch_cols=grid.shape[1],
        device=base_config.device, require_gpu=base_config.require_gpu,
        target_cpu_fraction=base_config.target_cpu_fraction,
        target_memory_fraction=base_config.target_memory_fraction,
        max_workers=base_config.max_workers, gpu_memory_fraction=base_config.gpu_memory_fraction,
    )
    if resources.chunked and base_config.auto_parameters:
        auto["patch_stride"] = max(int(auto["patch_stride"]), int(patch_size * 0.9))
        warnings.append("chunked_or_low_memory_processing")
    if saturation > 0.15:
        warnings.append("high_saturation")
    if low_signal > 0.65:
        warnings.append("low_signal")

    # --- algorithm choice + honest resolution ---
    if base_config.algorithm and base_config.algorithm != "auto":
        requested_algorithm = base_config.algorithm
    elif z == 1:
        requested_algorithm = "best_z"
    else:
        # Phase 1.9 validation: on fluorescence (DAPI/Myosin) stacks, overlap-add
        # with corrected scoring beats both best-z and hard_patch_best_plane in the
        # nuclear region, so auto keeps the profile method (patch overlap-add) and
        # only adapts patch size for fluorescence (see patch-geometry above).
        requested_algorithm = profile.algorithm
    resolved: ResolvedAlgorithm = resolve_algorithm(requested_algorithm)

    summary = profile.summary
    if resolved.fell_back:
        warnings.append("algorithm_fallback")
        summary = f"{summary} [fallback: {resolved.fallback_reason}]"

    overrides = {
        "mode": mode,
        "algorithm": resolved.name,
        "backend": resources.backend,
        "device": resources.device,
        **auto,
    }
    config = base_config.merged_with_cli(overrides)
    return AutoFusionDecision(
        config=config,
        fusion_mode=fusion_mode,
        selected_algorithm=resolved.name,
        requested_algorithm=resolved.requested,
        algorithm_status=resolved.status,
        algorithm_fallback_reason=resolved.fallback_reason,
        mode_behavior_summary=summary,
        resource_info=resources,
        texture_density=texture,
        edge_density=edges,
        signal_to_noise_proxy=snr,
        saturation_fraction=saturation,
        low_signal_score=low_signal,
        focus_separability=separability,
        auto_selected_parameters={k: (float(v) if isinstance(v, np.floating) else v) for k, v in overrides.items()},
        warnings=warnings,
    )
