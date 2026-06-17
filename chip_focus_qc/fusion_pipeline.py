from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from chip_focus_qc import __version__
from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.adaptive_config import auto_configure_stack
from chip_focus_qc.core.auto_qc import FusionQCMetrics, evaluate_auto_qc
from chip_focus_qc.core.fusion_algorithms import algorithm_metadata, best_single_z, run_algorithm
from chip_focus_qc.core.masks import build_region_masks
from chip_focus_qc.core.metrics import (
    focus_improvement_over_best_z,
    high_confidence_area_fraction,
    saturation_fraction,
    low_signal_score,
    unresolved_area_fraction,
)
from chip_focus_qc.core.preprocessing import build_scoring_stack
from chip_focus_qc.core.region_metrics import recommend_output, region_aware_improvements
from chip_focus_qc.fusion import FusionResult, save_fused_image
from chip_focus_qc.io.output_manifest import build_fusion_manifest, write_output_manifest
from chip_focus_qc.labels import LabelStore
from chip_focus_qc.nd2_io import PlaneSeries, iter_nd2_plane_series
from chip_focus_qc.outputs import ensure_output_layout
from chip_focus_qc.reports import write_fusion_html_report, write_fusion_qc_calibration_report
from chip_focus_qc.visualization import (
    save_binary_mask_png,
    save_contact_sheet,
    save_heatmap_png,
    save_preview_png,
)

LOGGER = logging.getLogger(__name__)

FUSION_COLUMNS = [
    "software_version",
    "file_name",
    "file_path",
    "series_id",
    "channel",
    "time_index",
    "position_index",
    "num_z",
    "is_single_z",
    "image_height",
    "image_width",
    "requested_algorithm",
    "selected_algorithm",
    "selected_algorithm_status",
    "algorithm_fallback_reason",
    "fusion_mode",
    "auto_config_mode",
    "mode_behavior_summary",
    "focus_separability",
    "patch_size",
    "patch_stride",
    "patch_rows",
    "patch_cols",
    "num_patches",
    "fusion_window_type",
    "z_smoothing_method",
    "background_correction_used",
    "denoise_for_scoring_used",
    "confidence_weighting_used",
    "artifact_weighting_used",
    "device",
    "backend",
    "num_workers",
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
    "z_map_noise_before",
    "z_map_noise_after",
    "block_artifact_score",
    "artifact_risk",
    "global_focus_improvement_over_best_z",
    "biological_roi_focus_improvement",
    "cell_texture_focus_improvement",
    "edge_excluded_focus_improvement",
    "confidence_weighted_focus_improvement",
    "artifact_penalized_focus_improvement",
    "central_region_focus_improvement",
    "hardware_region_focus_improvement",
    "benefit_signal",
    "biological_roi_fraction",
    "cell_texture_fraction",
    "hardware_edge_fraction",
    "artifact_fraction",
    "high_confidence_area_fraction",
    "unresolved_area_fraction",
    "saturation_fraction",
    "low_signal_score",
    "recommended_output_type",
    "recommended_output_reason",
    "fusion_benefit_status",
    "auto_qc_status",
    "auto_qc_reasons",
    "fused_image_path",
    "best_z_reference_path",
    "z_map_path",
    "confidence_map_path",
    "contact_sheet_path",
    "metadata_path",
    "warning_flags",
]


@dataclass(slots=True)
class FusionRecord:
    values: dict[str, object]

    def as_row(self) -> dict[str, object]:
        return {column: self.values.get(column) for column in FUSION_COLUMNS}


def _series_stack(series: PlaneSeries) -> np.ndarray:
    return np.stack(series.planes, axis=0).astype(np.float32)


def _write_metadata(series: PlaneSeries, metadata_dir: Path, extra: dict) -> Path:
    path = metadata_dir / f"{series.label}_metadata.json"
    payload = {"nd2_metadata": series.metadata, "fusion_metadata": extra}
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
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
    num_z = stack.shape[0]
    decision = auto_configure_stack(stack, config)
    effective_config = decision.config

    # Preprocessing (scoring stack only) + region masks.
    scoring_stack, preproc = build_scoring_stack(stack, effective_config)
    masks = build_region_masks(stack, scoring_stack, effective_config)
    # Use the hardware mask to damp device edges in the patch scoring stack.
    hw = masks.hardware_edge.astype(np.float32)
    scoring_for_patch = (scoring_stack * (1.0 - 0.85 * hw)[None, :, :]).astype(np.float32)

    started = time.perf_counter()
    algorithm_result = run_algorithm(
        decision.selected_algorithm,
        stack,
        effective_config,
        scoring_stack=scoring_for_patch,
        artifact_mask=masks.artifact,
    )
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

    # Save region masks.
    mask_paths = {}
    for name, mask in masks.as_dict().items():
        p = layout.region_masks / f"{label}_{name}.png"
        save_binary_mask_png(mask, p)
        mask_paths[name] = str(p)

    # Region-aware metrics.
    improvements = region_aware_improvements(
        result.fused_image, best_z_result.fused_image, result.confidence_map, masks,
        result.block_artifact_score,
    )
    global_impr = focus_improvement_over_best_z(result.fused_image, best_z_result.fused_image)["overall"]
    high_conf_area = high_confidence_area_fraction(result.confidence_map, effective_config.high_confidence_threshold)
    unresolved_area = unresolved_area_fraction(result.confidence_map, effective_config.min_fusion_confidence)
    # Artifact risk covers block seams and noisy/speckled z-maps (the latter via
    # 1 - smoothness so it applies to per-pixel methods like max_focus/pyramid too).
    artifact_risk = float(
        max(result.block_artifact_score, result.z_map_noise_after, 1.0 - result.z_map_smoothness)
    )

    rec_type, rec_reason, benefit_status, benefit_signal = recommend_output(
        num_z=num_z, improvements=improvements, masks=masks,
        artifact_risk=artifact_risk, config=effective_config,
    )

    # Contact sheet (fused/best-z/maps + masks).
    contact_dir = layout.reports / "contact_sheets"
    contact_dir.mkdir(parents=True, exist_ok=True)
    contact_sheet_path = contact_dir / f"{label}_contact_sheet.png"
    save_contact_sheet(
        [
            ("Best-z reference", best_z_result.fused_image, "gray"),
            ("Fused (all-in-focus)", result.fused_image, "gray"),
            ("Selected z-map", result.selected_z_fullres, "viridis"),
            ("Confidence map", result.confidence_map, "magma"),
            ("Biological ROI", masks.biological_roi.astype(np.float32), "gray"),
            ("Cell texture", masks.cell_texture.astype(np.float32), "gray"),
            ("Hardware edges", masks.hardware_edge.astype(np.float32), "gray"),
            ("Artifact", masks.artifact.astype(np.float32), "gray"),
        ],
        contact_sheet_path,
        title=f"{label} | algo={decision.selected_algorithm} | {benefit_status} | "
        f"ROI focus {improvements['biological_roi_focus_improvement']:+.3f}",
    )

    focus_score_path = layout.focus_scores / f"{label}_patch_focus_scores.npz"
    np.savez_compressed(
        focus_score_path,
        patch_focus_scores=result.patch_focus_scores,
        selected_z_map=result.selected_z_map,
        patch_confidence=result.patch_confidence,
    )

    fractions = masks.fractions()
    fusion_meta = {
        "software_version": __version__,
        "preprocessing": preproc.as_dict(),
        "mask_fractions": fractions,
        "mask_paths": mask_paths,
        "auto_selected_parameters": decision.auto_selected_parameters,
        "region_improvements": improvements,
        "recommended_output_type": rec_type,
        "recommended_output_reason": rec_reason,
        "fusion_benefit_status": benefit_status,
    }
    metadata_path = _write_metadata(series, layout.metadata, fusion_meta)
    comparison_path = layout.algorithm_comparisons / f"{label}_algorithm_report.json"
    comparison_path.write_text(
        json.dumps(
            {
                "software_version": __version__,
                "requested_algorithm": decision.requested_algorithm,
                "selected_algorithm": decision.selected_algorithm,
                "selected_algorithm_status": decision.algorithm_status,
                "algorithm_fallback_reason": decision.algorithm_fallback_reason,
                "mode_behavior_summary": decision.mode_behavior_summary,
                "algorithm_report": asdict(algorithm_result.report),
                "global_focus_improvement_over_best_z": global_impr,
                "region_improvements": improvements,
                "auto_config": decision.as_dict(),
            },
            indent=2, default=str,
        ),
        encoding="utf-8",
    )

    height, width = stack.shape[1:]
    selected_range = float(np.max(result.selected_z_fullres) - np.min(result.selected_z_fullres))
    sat = saturation_fraction(stack)
    low_signal = low_signal_score(stack)
    warnings = [*decision.warnings, *result.warning_flags]

    qc = evaluate_auto_qc(
        FusionQCMetrics(
            mean_fusion_confidence=result.mean_fusion_confidence,
            unresolved_patch_fraction=result.unresolved_patch_fraction,
            focus_improvement_overall=benefit_signal if num_z > 1 else 0.0,
            block_artifact_score=result.block_artifact_score,
            z_map_noise_score=result.z_map_noise_after,
            saturation_fraction=sat,
            low_signal_score=low_signal,
            high_confidence_area_fraction=high_conf_area,
            algorithm_fell_back=bool(decision.algorithm_fallback_reason),
            algorithm_fallback_reason=decision.algorithm_fallback_reason,
        ),
        effective_config,
    )

    patch_rows, patch_cols = result.patch_grid.shape
    values = {
        "software_version": __version__,
        "file_name": series.file_path.name,
        "file_path": str(series.file_path),
        "series_id": label,
        "channel": series.channel,
        "time_index": series.time_index,
        "position_index": series.position_index,
        "num_z": num_z,
        "is_single_z": bool(num_z <= 1),
        "image_height": height,
        "image_width": width,
        "requested_algorithm": decision.requested_algorithm,
        "selected_algorithm": decision.selected_algorithm,
        "selected_algorithm_status": decision.algorithm_status,
        "algorithm_fallback_reason": decision.algorithm_fallback_reason,
        "fusion_mode": decision.fusion_mode,
        "auto_config_mode": effective_config.mode,
        "mode_behavior_summary": decision.mode_behavior_summary,
        "focus_separability": decision.focus_separability,
        "patch_size": effective_config.patch_size,
        "patch_stride": effective_config.patch_stride,
        "patch_rows": patch_rows,
        "patch_cols": patch_cols,
        "num_patches": result.patch_grid.count,
        "fusion_window_type": effective_config.fusion_window_type,
        "z_smoothing_method": effective_config.z_smoothing_method if effective_config.z_smoothing_enabled else "none",
        "background_correction_used": preproc.background_correction,
        "denoise_for_scoring_used": preproc.denoise_for_scoring,
        "confidence_weighting_used": result.confidence_weighting_used,
        "artifact_weighting_used": result.artifact_weighting_used,
        "device": decision.resource_info.device,
        "backend": decision.resource_info.backend,
        "num_workers": decision.resource_info.max_workers,
        "runtime_seconds": runtime_seconds,
        "mean_fusion_confidence": result.mean_fusion_confidence,
        "median_fusion_confidence": result.median_fusion_confidence,
        "unresolved_patch_fraction": result.unresolved_patch_fraction,
        "selected_z_min": int(np.min(result.selected_z_map)),
        "selected_z_max": int(np.max(result.selected_z_map)),
        "selected_z_mean": float(np.mean(result.selected_z_map)),
        "selected_z_std": float(np.std(result.selected_z_map)),
        "selected_z_range": selected_range,
        "z_map_smoothness": result.z_map_smoothness,
        "z_map_noise_before": result.z_map_noise_before,
        "z_map_noise_after": result.z_map_noise_after,
        "block_artifact_score": result.block_artifact_score,
        "artifact_risk": artifact_risk,
        "global_focus_improvement_over_best_z": float(global_impr),
        "biological_roi_focus_improvement": improvements["biological_roi_focus_improvement"],
        "cell_texture_focus_improvement": improvements["cell_texture_focus_improvement"],
        "edge_excluded_focus_improvement": improvements["edge_excluded_focus_improvement"],
        "confidence_weighted_focus_improvement": improvements["confidence_weighted_focus_improvement"],
        "artifact_penalized_focus_improvement": improvements["artifact_penalized_focus_improvement"],
        "central_region_focus_improvement": improvements["central_region_focus_improvement"],
        "hardware_region_focus_improvement": improvements["hardware_region_focus_improvement"],
        "benefit_signal": float(benefit_signal),
        "biological_roi_fraction": fractions["biological_roi_mask"],
        "cell_texture_fraction": fractions["cell_texture_mask"],
        "hardware_edge_fraction": fractions["hardware_edge_mask"],
        "artifact_fraction": fractions["artifact_mask"],
        "high_confidence_area_fraction": high_conf_area,
        "unresolved_area_fraction": unresolved_area,
        "saturation_fraction": sat,
        "low_signal_score": low_signal,
        "recommended_output_type": rec_type,
        "recommended_output_reason": rec_reason,
        "fusion_benefit_status": benefit_status,
        "auto_qc_status": qc.status,
        "auto_qc_reasons": qc.reasons_text,
        "fused_image_path": str(fused_tiff if effective_config.save_tiff else fused_preview),
        "best_z_reference_path": str(best_z_reference_path),
        "z_map_path": str(z_map_path),
        "confidence_map_path": str(confidence_map_path),
        "contact_sheet_path": str(contact_sheet_path),
        "metadata_path": str(metadata_path),
        "warning_flags": ";".join(dict.fromkeys(warnings)),
    }
    return FusionRecord(values=values)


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
        json.dumps({"software_version": __version__, **asdict(config)}, indent=2, default=str),
        encoding="utf-8",
    )
    write_fusion_html_report(table, layout.reports / "fusion_report.html")
    write_fusion_qc_calibration_report(table, layout.reports / "fusion_qc_calibration_report.html")
    LabelStore(layout.labels / "qc_labels.sqlite").record_fusion_run(
        asdict(config), config.input, config.output, table
    )
    multi = table[~table["is_single_z"].astype(bool)] if not table.empty else table
    performance = {
        "software_version": __version__,
        "num_records": int(len(table)),
        "num_single_z": int(table["is_single_z"].astype(bool).sum()) if not table.empty else 0,
        "num_true_multi_z": int(len(multi)),
        "mean_runtime_seconds": float(table["runtime_seconds"].mean()) if not table.empty else 0.0,
        "mean_biological_roi_focus_improvement": float(multi["biological_roi_focus_improvement"].mean())
        if not multi.empty else 0.0,
        "num_fused_recommended": int((multi["recommended_output_type"] == "fused_image").sum())
        if not multi.empty else 0,
        "num_best_z_recommended": int((multi["recommended_output_type"] == "best_z_reference").sum())
        if not multi.empty else 0,
    }
    (layout.logs / "performance_summary.json").write_text(
        json.dumps(performance, indent=2, default=str), encoding="utf-8"
    )
    manifest = build_fusion_manifest(
        table=table, config=asdict(config), input_dir=config.input, output_dir=config.output,
        fusion_scores_csv=csv_path, algorithm_specs=algorithm_metadata(),
    )
    write_output_manifest(layout.metadata / "output_manifest.json", manifest)
    LOGGER.info("Wrote %s and %s", csv_path, parquet_path)
    return table
