from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.metrics import compute_patch_metric_maps, infer_grid_shape, signal_to_noise_proxy
from chip_focus_qc.nd2_io import PlaneSeries, iter_nd2_plane_series
from chip_focus_qc.reports import write_html_report
from chip_focus_qc.schema import CSV_COLUMNS, FocusRecord
from chip_focus_qc.selection import select_best_z_stack
from chip_focus_qc.visualization import save_heatmap_png, save_mask_png, save_preview_png

LOGGER = logging.getLogger(__name__)


def _warning_flags(
    center_focus_score: float,
    defocused_area_fraction: float,
    z_consistency_score: float,
    penalized_center_score: float,
    config: FocusQCConfig,
) -> list[str]:
    flags: list[str] = []
    if center_focus_score < config.min_center_focus_score:
        flags.append("low_center_focus")
    if defocused_area_fraction > config.max_defocused_area_fraction:
        flags.append("high_defocused_area_fraction")
    if z_consistency_score < config.min_z_consistency_score:
        flags.append("inconsistent_central_best_z")
    if center_focus_score >= config.min_center_focus_score and penalized_center_score < config.min_center_focus_score:
        flags.append("z_inconsistency_penalty_lowered_score")
    return flags


def analyze_series(series: PlaneSeries, config: FocusQCConfig) -> tuple[FocusRecord, object, object, object, object, dict[str, list[float]]]:
    image_height, image_width = series.planes[0].shape
    patch_rows, patch_cols = infer_grid_shape(image_height, image_width, config.patch_size)
    sizes = series.metadata.get("sizes", {})
    num_positions = max(int(sizes.get("P", sizes.get("V", sizes.get("M", 1)))), 1)
    metric_maps = [
        compute_patch_metric_maps(
            plane,
            patch_size=config.patch_size,
            include_blur_effect=config.include_blur_effect,
        )
        for plane in series.planes
    ]
    selection = select_best_z_stack(
        metric_maps_by_z=metric_maps,
        center_weight=config.center_weight,
        center_sigma=config.center_sigma,
        relevance_quantile=config.relevance_quantile,
        defocus_quantile=config.defocus_quantile,
        metric_weights={
            "laplacian_var": config.laplacian_weight,
            "tenengrad": config.tenengrad_weight,
            "high_frequency": config.high_frequency_weight,
            "local_contrast": config.local_contrast_weight,
            "blur_effect_focus": config.blur_effect_weight,
        },
        defocus_threshold_mode=config.defocus_threshold_mode,
        defocus_threshold_value=config.defocus_threshold_value,
    )

    penalized_center_score = selection.center_focus_score - config.z_inconsistency_penalty * (
        1.0 - selection.z_consistency_score
    )
    flags = _warning_flags(
        selection.center_focus_score,
        selection.defocused_area_fraction,
        selection.z_consistency_score,
        penalized_center_score,
        config,
    )
    recommended = not flags and penalized_center_score >= config.min_center_focus_score
    best_center_plane = series.planes[selection.best_z_center]
    snr_proxy = signal_to_noise_proxy(best_center_plane)

    record = FocusRecord(
        file_name=series.file_path.name,
        file_path=str(series.file_path),
        channel=series.channel,
        time_index=series.time_index,
        position_index=series.position_index,
        best_z_global=selection.best_z_global,
        best_z_center=selection.best_z_center,
        center_focus_score=selection.center_focus_score,
        global_focus_score=selection.global_focus_score,
        defocused_area_fraction=selection.defocused_area_fraction,
        z_consistency_score=selection.z_consistency_score,
        signal_to_noise_proxy=snr_proxy,
        image_height=image_height,
        image_width=image_width,
        patch_size=config.patch_size,
        patch_rows=patch_rows,
        patch_cols=patch_cols,
        patches_per_plane=patch_rows * patch_cols,
        num_z=len(series.z_indices),
        num_channels=int(sizes.get("C", 1)),
        num_timepoints=int(sizes.get("T", 1)),
        num_positions=num_positions,
        total_patches_analyzed=len(series.z_indices) * patch_rows * patch_cols,
        recommended_for_downstream_analysis=recommended,
        warning_flags=";".join(flags),
    )
    focus_curve = {
        "z": [int(z) for z in series.z_indices],
        "global_focus_score": [float(v) for v in selection.global_focus_by_z],
        "center_focus_score": [float(v) for v in selection.center_focus_by_z],
    }
    return (
        record,
        best_center_plane,
        selection.combined_focus[selection.best_z_center],
        selection.defocused_mask,
        selection.center_weights,
        focus_curve,
    )


def _write_metadata(series: PlaneSeries, output_dir: Path) -> None:
    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    path = metadata_dir / f"{series.label}_metadata.json"
    path.write_text(json.dumps(series.metadata, indent=2, default=str), encoding="utf-8")


def run_pipeline(config: FocusQCConfig) -> pd.DataFrame:
    config.output.mkdir(parents=True, exist_ok=True)
    nd2_files = sorted(config.input.glob("*.nd2"))
    if not nd2_files:
        LOGGER.warning("No ND2 files found in %s", config.input)

    rows: list[dict[str, object]] = []
    for file_path in tqdm(nd2_files, desc="ND2 files"):
        LOGGER.info("Reading %s", file_path)
        for series in iter_nd2_plane_series(
            file_path,
            channels=config.channels,
            time_indices=config.time_indices,
            positions=config.positions,
        ):
            LOGGER.info("Analyzing %s", series.label)
            record, best_image, focus_heatmap, defocused_mask, center_weights, focus_curve = analyze_series(series, config)
            rows.append(record.as_row())

            preview_path = config.output / "previews" / f"{series.label}_best_z.png"
            heatmap_path = config.output / "heatmaps" / f"{series.label}_focus_heatmap.png"
            mask_path = config.output / "masks" / f"{series.label}_defocused_mask.png"
            weights_path = config.output / "center_weights" / f"{series.label}_center_weight_map.png"
            curve_path = config.output / "focus_curves" / f"{series.label}_focus_curve.json"
            save_preview_png(best_image, preview_path, config.preview_percentiles)
            save_heatmap_png(focus_heatmap, heatmap_path, title=series.label)
            save_mask_png(defocused_mask, mask_path, title=f"{series.label} defocused patches")
            save_heatmap_png(center_weights, weights_path, title=f"{series.label} center weights")
            curve_path.parent.mkdir(parents=True, exist_ok=True)
            curve_path.write_text(json.dumps(focus_curve, indent=2), encoding="utf-8")
            _write_metadata(series, config.output)

    table = pd.DataFrame(rows, columns=CSV_COLUMNS)
    csv_path = config.output / "focus_scores.csv"
    parquet_path = config.output / "focus_scores.parquet"
    table.to_csv(csv_path, index=False)
    table.to_parquet(parquet_path, index=False)
    write_html_report(table, config.output / "reports" / "focus_qc_report.html")
    LOGGER.info("Wrote %s and %s", csv_path, parquet_path)
    return table
