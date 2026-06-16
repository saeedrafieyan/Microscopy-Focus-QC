from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.adaptive_config import AutoFusionDecision, auto_configure_stack
from chip_focus_qc.core.fusion_algorithms import AlgorithmResult, best_single_z, run_algorithm
from chip_focus_qc.core.metrics import low_signal_score, saturation_fraction
from chip_focus_qc.fusion import FusionResult, save_fused_image
from chip_focus_qc.labels import LabelStore
from chip_focus_qc.nd2_io import PlaneSeries, iter_nd2_plane_series
from chip_focus_qc.outputs import ensure_output_layout
from chip_focus_qc.reports import write_fusion_html_report
from chip_focus_qc.visualization import save_heatmap_png, save_preview_png

LOGGER = logging.getLogger(__name__)

FUSION_COLUMNS = [
    "file_name",
    "file_path",
    "series_id",
    "channel",
    "time_index",
    "position_index",
    "num_z",
    "image_height",
    "image_width",
    "selected_algorithm",
    "fusion_mode",
    "auto_config_mode",
    "patch_size",
    "patch_stride",
    "patch_rows",
    "patch_cols",
    "num_patches",
    "device",
    "backend",
    "num_workers",
    "memory_budget_mb",
    "estimated_memory_mb",
    "runtime_seconds",
    "mean_fusion_confidence",
    "median_fusion_confidence",
    "unresolved_patch_fraction",
    "selected_z_min",
    "selected_z_max",
    "selected_z_mean",
    "selected_z_std",
    "selected_z_range",
    "z_map_smoothness",
    "block_artifact_score",
    "saturation_fraction",
    "low_signal_score",
    "auto_qc_status",
    "fused_image_path",
    "best_z_reference_path",
    "z_map_path",
    "confidence_map_path",
    "metadata_path",
    "warning_flags",
]


@dataclass(slots=True)
class FusionRecord:
    file_name: str
    file_path: str
    series_id: str
    channel: int
    time_index: int
    position_index: int | None
    num_z: int
    image_height: int
    image_width: int
    selected_algorithm: str
    fusion_mode: str
    auto_config_mode: str
    patch_size: int
    patch_stride: int
    patch_rows: int
    patch_cols: int
    num_patches: int
    device: str
    backend: str
    num_workers: int
    memory_budget_mb: float
    estimated_memory_mb: float
    runtime_seconds: float
    mean_fusion_confidence: float
    median_fusion_confidence: float
    unresolved_patch_fraction: float
    selected_z_min: int
    selected_z_max: int
    selected_z_mean: float
    selected_z_std: float
    selected_z_range: float
    z_map_smoothness: float
    block_artifact_score: float
    saturation_fraction: float
    low_signal_score: float
    auto_qc_status: str
    fused_image_path: str
    best_z_reference_path: str
    z_map_path: str
    confidence_map_path: str
    metadata_path: str
    warning_flags: str

    def as_row(self) -> dict[str, object]:
        return {column: getattr(self, column) for column in FUSION_COLUMNS}


def _series_stack(series: PlaneSeries) -> np.ndarray:
    return np.stack(series.planes, axis=0).astype(np.float32)


def _write_metadata(series: PlaneSeries, metadata_dir: Path) -> Path:
    path = metadata_dir / f"{series.label}_metadata.json"
    path.write_text(json.dumps(series.metadata, indent=2, default=str), encoding="utf-8")
    return path


def _save_maps(result: FusionResult, label: str, layout, config: FocusQCConfig) -> tuple[Path, Path]:
    z_npy = layout.z_maps / f"{label}_z_map.npy"
    confidence_npy = layout.confidence_maps / f"{label}_confidence_map.npy"
    np.save(z_npy, result.selected_z_fullres.astype(np.float32))
    np.save(confidence_npy, result.confidence_map.astype(np.float32))
    z_png = layout.z_maps / f"{label}_z_map.png"
    confidence_png = layout.confidence_maps / f"{label}_confidence_map.png"
    max_z = max(float(np.max(result.selected_z_fullres)), 1.0)
    save_heatmap_png(result.selected_z_fullres / max_z, z_png, title=f"{label} selected z-map")
    save_heatmap_png(result.confidence_map, confidence_png, title=f"{label} confidence")
    return z_npy, confidence_npy


def analyze_fusion_series(
    series: PlaneSeries,
    config: FocusQCConfig,
    output_dir: Path,
) -> FusionRecord:
    layout = ensure_output_layout(output_dir)
    stack = _series_stack(series)
    decision = auto_configure_stack(stack, config)
    effective_config = decision.config
    started = time.perf_counter()
    algorithm_result = run_algorithm(decision.selected_algorithm, stack, effective_config)
    runtime_seconds = time.perf_counter() - started
    result = algorithm_result.result
    label = series.label
    fused_tiff = layout.fused_images / f"{label}_fused.tif"
    fused_preview = layout.previews / f"{label}_fused.png"
    save_fused_image(result.fused_image, fused_tiff, fused_preview, effective_config)
    z_map_path, confidence_map_path = _save_maps(result, label, layout, effective_config)
    best_z_result = best_single_z(stack, effective_config)
    best_z_reference_path = layout.best_z_references / f"{label}_best_z_reference.png"
    save_preview_png(best_z_result.fused_image, best_z_reference_path, effective_config.preview_percentiles)

    focus_score_path = layout.focus_scores / f"{label}_patch_focus_scores.npz"
    np.savez_compressed(
        focus_score_path,
        patch_focus_scores=result.patch_focus_scores,
        selected_z_map=result.selected_z_map,
        patch_confidence=result.patch_confidence,
    )
    curve = {
        "z": [int(z) for z in series.z_indices],
        "mean_patch_focus": [float(v) for v in result.patch_focus_scores.mean(axis=(1, 2))],
    }
    (layout.focus_curves / f"{label}_fusion_focus_curve.json").write_text(
        json.dumps(curve, indent=2), encoding="utf-8"
    )
    metadata_path = _write_metadata(series, layout.metadata)
    comparison_path = layout.algorithm_comparisons / f"{label}_algorithm_report.json"
    comparison_path.write_text(
        json.dumps(
            {
                "selected_algorithm": decision.selected_algorithm,
                "algorithm_report": asdict(algorithm_result.report),
                "auto_config": decision.as_dict(),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    height, width = stack.shape[1:]
    selected_range = float(np.max(result.selected_z_fullres) - np.min(result.selected_z_fullres))
    warnings = [*decision.warnings, *result.warning_flags]
    sat = saturation_fraction(stack)
    low_signal = low_signal_score(stack)
    if result.block_artifact_score > 0.35:
        warnings.append("possible_block_artifacts")
    if result.z_map_smoothness < 0.35:
        warnings.append("noisy_z_map")
    if sat > 0.15:
        warnings.append("high_saturation")
    if low_signal > 0.65:
        warnings.append("low_signal")
    auto_qc_status = "auto_pass"
    if warnings or result.unresolved_patch_fraction > effective_config.max_unresolved_patch_fraction:
        auto_qc_status = "auto_warn"
    if (
        result.mean_fusion_confidence < effective_config.min_fusion_confidence
        or result.unresolved_patch_fraction > 0.75
    ):
        auto_qc_status = "auto_fail"
    patch_rows, patch_cols = result.patch_grid.shape
    return FusionRecord(
        file_name=series.file_path.name,
        file_path=str(series.file_path),
        series_id=label,
        channel=series.channel,
        time_index=series.time_index,
        position_index=series.position_index,
        num_z=len(series.z_indices),
        image_height=height,
        image_width=width,
        selected_algorithm=decision.selected_algorithm,
        fusion_mode=decision.fusion_mode,
        auto_config_mode=effective_config.mode,
        patch_size=effective_config.patch_size,
        patch_stride=effective_config.patch_stride,
        patch_rows=patch_rows,
        patch_cols=patch_cols,
        num_patches=result.patch_grid.count,
        device=decision.resource_info.device,
        backend=decision.resource_info.backend,
        num_workers=decision.resource_info.max_workers,
        memory_budget_mb=decision.resource_info.memory_budget_mb,
        estimated_memory_mb=decision.resource_info.estimated_memory_mb,
        runtime_seconds=runtime_seconds,
        mean_fusion_confidence=result.mean_fusion_confidence,
        median_fusion_confidence=result.median_fusion_confidence,
        unresolved_patch_fraction=result.unresolved_patch_fraction,
        selected_z_min=int(np.min(result.selected_z_map)),
        selected_z_max=int(np.max(result.selected_z_map)),
        selected_z_mean=float(np.mean(result.selected_z_map)),
        selected_z_std=float(np.std(result.selected_z_map)),
        selected_z_range=selected_range,
        z_map_smoothness=result.z_map_smoothness,
        block_artifact_score=result.block_artifact_score,
        saturation_fraction=sat,
        low_signal_score=low_signal,
        auto_qc_status=auto_qc_status,
        fused_image_path=str(fused_tiff if effective_config.save_tiff else fused_preview),
        best_z_reference_path=str(best_z_reference_path),
        z_map_path=str(z_map_path),
        confidence_map_path=str(confidence_map_path),
        metadata_path=str(metadata_path),
        warning_flags=";".join(dict.fromkeys(warnings)),
    )


def run_fusion_pipeline(config: FocusQCConfig) -> pd.DataFrame:
    """Run the all-in-focus fusion workflow for every ND2 series in a folder."""

    layout = ensure_output_layout(config.output)
    nd2_files = sorted(config.input.glob("*.nd2"))
    if not nd2_files:
        LOGGER.warning("No ND2 files found in %s", config.input)

    rows: list[dict[str, object]] = []
    for file_path in tqdm(nd2_files, desc="ND2 fusion"):
        LOGGER.info("Fusing %s", file_path)
        for series in iter_nd2_plane_series(
            file_path,
            channels=config.channels,
            time_indices=config.time_indices,
            positions=config.positions,
        ):
            record = analyze_fusion_series(series, config, config.output)
            rows.append(record.as_row())

    table = pd.DataFrame(rows, columns=FUSION_COLUMNS)
    csv_path = layout.focus_scores / "fusion_scores.csv"
    parquet_path = layout.focus_scores / "fusion_scores.parquet"
    table.to_csv(csv_path, index=False)
    table.to_parquet(parquet_path, index=False)
    (layout.logs / "fusion_parameters.json").write_text(
        json.dumps(asdict(config), indent=2, default=str), encoding="utf-8"
    )
    write_fusion_html_report(table, layout.reports / "fusion_report.html")
    LabelStore(layout.labels / "qc_labels.sqlite").record_fusion_run(
        asdict(config), config.input, config.output, table
    )
    performance = {
        "num_records": int(len(table)),
        "mean_runtime_seconds": float(table["runtime_seconds"].mean()) if not table.empty else 0.0,
        "selected_backends": sorted(table["backend"].dropna().unique().tolist()) if not table.empty else [],
        "mean_memory_budget_mb": float(table["memory_budget_mb"].mean()) if not table.empty else 0.0,
        "mean_estimated_memory_mb": float(table["estimated_memory_mb"].mean()) if not table.empty else 0.0,
    }
    (layout.logs / "performance_summary.json").write_text(
        json.dumps(performance, indent=2, default=str), encoding="utf-8"
    )
    manifest = {
        "software": "chip_focus_qc",
        "workflow": "adaptive_focus_fusion",
        "fusion_scores": str(csv_path),
        "records": rows,
    }
    (layout.metadata / "output_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    LOGGER.info("Wrote %s and %s", csv_path, parquet_path)
    return table
