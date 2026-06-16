from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class FocusQCConfig:
    input: Path = Path("./data_nd2")
    output: Path = Path("./outputs")
    workflow: str = "fuse"
    mode: str = "auto"
    algorithm: str = "auto"
    device: str = "auto"
    resource_profile: str = "auto"
    auto_parameters: bool = True
    require_gpu: bool = False
    target_cpu_fraction: float = 0.80
    target_memory_fraction: float = 0.80
    max_workers: int | str = "auto"
    chunk_size: int | str = "auto"
    gpu_memory_fraction: float = 0.80
    backend: str = "auto"
    patch_size: int = 96
    patch_stride: int = 48
    fusion_window_type: str = "hann"
    center_weight: float = 0.7
    center_sigma: float = 0.38
    z_smoothing_enabled: bool = True
    z_smoothing_strength: float = 0.5
    registration_enabled: bool = False
    registration_method: str = "none"
    min_fusion_confidence: float = 0.25
    max_unresolved_patch_fraction: float = 0.35
    output_dtype: str = "uint16"
    save_tiff: bool = True
    save_png_preview: bool = True
    relevance_quantile: float = 0.55
    defocus_quantile: float = 0.25
    defocus_threshold_mode: str = "quantile"
    defocus_threshold_value: float = 0.25
    laplacian_weight: float = 1.0
    tenengrad_weight: float = 1.0
    high_frequency_weight: float = 1.0
    local_contrast_weight: float = 1.0
    blur_effect_weight: float = 0.0
    z_inconsistency_penalty: float = 0.15
    min_center_focus_score: float = 0.35
    max_defocused_area_fraction: float = 0.35
    min_z_consistency_score: float = 0.55
    channels: list[int] | None = None
    time_indices: list[int] | None = None
    positions: list[int] | None = None
    include_blur_effect: bool = False
    preview_percentiles: tuple[float, float] = (1.0, 99.0)

    @classmethod
    def from_yaml(cls, path: Path) -> "FocusQCConfig":
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key in ("input", "output"):
            if key in data:
                data[key] = Path(data[key])
        if "preview_percentiles" in data:
            data["preview_percentiles"] = tuple(data["preview_percentiles"])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def merged_with_cli(self, overrides: dict[str, Any]) -> "FocusQCConfig":
        values = {name: getattr(self, name) for name in self.__dataclass_fields__}
        for key, value in overrides.items():
            if value is not None:
                values[key] = value
        return FocusQCConfig(**values)
