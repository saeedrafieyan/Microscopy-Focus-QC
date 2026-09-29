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
    target_cpu_fraction: float = 0.70  # use ~70% of available CPU resources
    target_memory_fraction: float = 0.70
    max_workers: int | str = "auto"
    chunk_size: int | str = "auto"
    gpu_memory_fraction: float = 0.70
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
    # --- Phase 1.7: preprocessing (applied to the scoring stack only) ---
    preprocess_enabled: bool = True
    background_correction: bool = True
    background_grid: int = 24  # coarse grid cells per axis for illumination estimate
    denoise_for_scoring: bool = False
    denoise_strength: float = 0.0  # 0..1; gaussian-ish blur on the scoring stack only
    # --- Phase 1.7: region-aware masks ---
    hardware_edge_percentile: float = 97.0  # gradient percentile flagged as device/border
    cell_texture_low_percentile: float = 55.0
    cell_texture_high_percentile: float = 97.0
    # --- Phase 1.7: confidence/artifact-aware blending ---
    confidence_weighted_blending: bool = True
    artifact_aware_blending: bool = True
    # --- Phase 1.7: z-map smoothing ---
    z_smoothing_method: str = "confidence_aware"  # none|mean|median|confidence_aware
    # --- Phase 1.7: recommended-output logic ---
    recommend_min_roi_improvement: float = 0.02
    recommend_max_artifact_risk: float = 0.45
    recommend_max_softening: float = 0.20  # max acceptable loss of sharp detail vs best-z
    recommend_max_seam_artifact: float = 0.35
    # --- Phase 1.8: do-no-harm confidence gate ---
    # The fused image is built on top of best-z; fused content is only kept where
    # it is BOTH clearly sharper and confident, so output is never worse than best-z.
    do_no_harm_gate: bool = True
    gate_min_confidence: float = 0.30
    gate_sharpness_margin: float = 0.05
    gate_smooth_radius: int = 8
    save_ungated_candidate: bool = False
    # --- Phase 1.8: optional conservative post-processing (derived output only) ---
    enable_postprocessing: bool = False
    postprocess_method: str = "none"  # none|classical|n2v_plugin|care_plugin|deconvolution_plugin
    postprocess_unsharp_amount: float = 0.4
    postprocess_denoise_strength: float = 0.3
    postprocess_clahe_for_preview: bool = False
    # auto_qc calibration thresholds (transparent and configurable)
    high_confidence_threshold: float = 0.5
    high_confidence_area_warn: float = 0.5
    block_artifact_warn: float = 0.35
    z_map_noise_warn: float = 0.65
    saturation_warn: float = 0.15
    low_signal_warn: float = 0.65
    low_signal_fail: float = 0.85
    unresolved_patch_fraction_fail: float = 0.75
    focus_improvement_warn: float = 0.0
    focus_improvement_fail: float = -0.05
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
