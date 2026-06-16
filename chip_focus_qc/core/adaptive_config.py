from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.metrics import edge_density, low_signal_score, saturation_fraction, texture_density
from chip_focus_qc.core.resource_manager import ResourceInfo, choose_resources
from chip_focus_qc.fusion import overlapping_patch_grid
from chip_focus_qc.metrics import signal_to_noise_proxy


@dataclass(frozen=True, slots=True)
class AutoFusionDecision:
    config: FocusQCConfig
    fusion_mode: str
    selected_algorithm: str
    resource_info: ResourceInfo
    texture_density: float
    edge_density: float
    signal_to_noise_proxy: float
    saturation_fraction: float
    low_signal_score: float
    warnings: list[str]

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["resource_info"] = self.resource_info.as_dict()
        return data


def _choose_patch_size(height: int, width: int, texture: float, mode: str) -> int:
    min_dim = min(height, width)
    if min_dim < 512:
        base = 64
    elif min_dim < 1400:
        base = 96
    elif min_dim < 2500:
        base = 128
    else:
        base = 192
    if texture < 0.12:
        base = min(256, int(base * 1.5))
    elif texture > 0.28:
        base = max(48, int(base * 0.75))
    if mode == "fast":
        base = min(256, int(base * 1.5))
    elif mode == "quality":
        base = max(48, int(base * 0.75))
    elif mode == "low_memory":
        base = min(256, int(base * 1.75))
    return max(32, min(base, min_dim))


def _choose_algorithm(mode: str, requested: str, num_z: int) -> str:
    if requested != "auto":
        return requested
    if num_z == 1:
        return "best_z"
    if mode == "fast":
        return "max_focus"
    if mode == "quality":
        return "pyramid"
    if mode == "low_memory":
        return "patch"
    return "patch"


def auto_configure_stack(stack: np.ndarray, base_config: FocusQCConfig) -> AutoFusionDecision:
    """Inspect a z-stack and choose fusion parameters for this series."""

    z, height, width = stack.shape
    middle = np.asarray(stack[z // 2], dtype=np.float32)
    texture = texture_density(middle)
    edges = edge_density(middle)
    snr = signal_to_noise_proxy(middle)
    saturation = saturation_fraction(stack)
    low_signal = low_signal_score(stack)
    warnings: list[str] = []

    mode = base_config.mode if base_config.mode != "auto" else "balanced"
    if base_config.auto_parameters:
        patch_size = _choose_patch_size(height, width, texture, mode)
        stride_fraction = 1.0 if mode == "fast" else 0.5
        if mode == "quality":
            stride_fraction = 0.4
        if mode == "low_memory":
            stride_fraction = 0.9
        patch_stride = max(8, int(patch_size * stride_fraction))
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

    high_frequency_weight = base_config.high_frequency_weight
    local_contrast_weight = base_config.local_contrast_weight
    tenengrad_weight = base_config.tenengrad_weight
    smoothing_strength = base_config.z_smoothing_strength
    smoothing_enabled = base_config.z_smoothing_enabled
    if snr < 4.0:
        high_frequency_weight *= 0.5
        local_contrast_weight *= 1.5
        tenengrad_weight *= 1.2
        warnings.append("high_noise_or_low_snr")
    if texture < 0.12:
        smoothing_strength = max(smoothing_strength, 0.7)
        warnings.append("sparse_texture")
    if z < 4:
        smoothing_strength = min(smoothing_strength, 0.35)
    if z == 1:
        smoothing_enabled = False

    grid = overlapping_patch_grid(height, width, patch_size, patch_stride)
    resources = choose_resources(
        z=z,
        height=height,
        width=width,
        patch_rows=grid.shape[0],
        patch_cols=grid.shape[1],
        device=base_config.device,
        require_gpu=base_config.require_gpu,
        target_cpu_fraction=base_config.target_cpu_fraction,
        target_memory_fraction=base_config.target_memory_fraction,
        max_workers=base_config.max_workers,
        gpu_memory_fraction=base_config.gpu_memory_fraction,
    )
    if resources.chunked and base_config.auto_parameters:
        patch_stride = max(patch_stride, int(patch_size * 0.9))
        warnings.append("chunked_or_low_memory_processing")
    if saturation > 0.15:
        warnings.append("high_saturation")
    if low_signal > 0.65:
        warnings.append("low_signal")

    selected_algorithm = _choose_algorithm(mode, base_config.algorithm, z)
    config = base_config.merged_with_cli(
        {
            "mode": mode,
            "patch_size": patch_size,
            "patch_stride": min(patch_stride, patch_size),
            "algorithm": selected_algorithm,
            "high_frequency_weight": high_frequency_weight,
            "local_contrast_weight": local_contrast_weight,
            "tenengrad_weight": tenengrad_weight,
            "z_smoothing_enabled": smoothing_enabled,
            "z_smoothing_strength": smoothing_strength,
            "backend": resources.backend,
            "device": resources.device,
        }
    )
    return AutoFusionDecision(
        config=config,
        fusion_mode=fusion_mode,
        selected_algorithm=selected_algorithm,
        resource_info=resources,
        texture_density=texture,
        edge_density=edges,
        signal_to_noise_proxy=snr,
        saturation_fraction=saturation,
        low_signal_score=low_signal,
        warnings=warnings,
    )
