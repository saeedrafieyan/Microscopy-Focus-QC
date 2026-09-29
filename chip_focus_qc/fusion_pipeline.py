from __future__ import annotations

import json
import logging
import os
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
from chip_focus_qc.core.gating import gate_fusion, local_sharpness
from chip_focus_qc.core.masks import build_region_masks
from chip_focus_qc.core.postprocessing import postprocess
from chip_focus_qc.core.metrics import (
    focus_improvement_over_best_z,
    high_confidence_area_fraction,
    is_fluorescence_like,
    local_win_loss_fractions,
    low_signal_score,
    nuclear_sharpness_score,
    saturation_fraction,
    segmentation_snr,
    softening_score,
    unresolved_area_fraction,
)
from chip_focus_qc.core.preprocessing import build_scoring_stack
from chip_focus_qc.core.region_metrics import primary_benefit_signal, region_aware_improvements
from chip_focus_qc.fusion import FusionResult, save_fused_image
from chip_focus_qc.io.output_manifest import build_fusion_manifest, write_output_manifest
from chip_focus_qc.labels import LabelStore
from chip_focus_qc.nd2_io import PlaneSeries, iter_nd2_plane_series
from chip_focus_qc.outputs import ensure_fusion_layout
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
    "do_no_harm_gate_used",
    "fused_region_fraction",
    "accepted_patch_count",
    "rejected_patch_count",
    "accepted_patch_fraction",
    "mean_accepted_region_improvement",
    "mean_rejected_region_improvement",
    "mean_accepted_region_confidence",
    "mean_rejected_region_confidence",
    "gate_rejection_reason_summary",
    "postprocessing_used",
    "postprocessing_method",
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
    "dapi_region_focus_improvement",
    "nuclear_sharpness_candidate",
    "nuclear_sharpness_best_z",
    "softening_score",
    "seam_artifact_score",
    "candidate_vs_bestz_local_win_fraction",
    "candidate_vs_bestz_local_loss_fraction",
    "seg_snr_candidate",
    "seg_snr_best_z",
    "seg_snr_improvement",
    "is_fluorescence_like",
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
    "ungated_fusion_candidate_path",
    "gated_fused_image_path",
    "postprocessed_image_path",
    "replacement_mask_path",
    "improvement_heatmap_path",
    "arrays_path",
    "series_dir",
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


def _write_metadata(path: Path, series: PlaneSeries, extra: dict) -> Path:
    payload = {"nd2_metadata": series.metadata, "fusion_metadata": extra}
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def analyze_fusion_series(
    series: PlaneSeries,
    config: FocusQCConfig,
    output_dir: Path,
) -> FusionRecord:
    layout = ensure_fusion_layout(output_dir)
    stack = _series_stack(series)
    num_z = stack.shape[0]
    decision = auto_configure_stack(stack, config)
    effective_config = decision.config

    # Preprocessing (scoring stack only) + region masks.
    scoring_stack, preproc = build_scoring_stack(stack, effective_config)
    masks = build_region_masks(stack, scoring_stack, effective_config)
    fluorescence_like = bool(num_z > 1 and is_fluorescence_like(stack))
    # Hardware-edge damping suppresses chip walls in brightfield scoring, but it
    # WRONGLY suppresses bright fluorescence nuclei (which read as strong edges) and
    # corrupts z-selection. Skip damping for fluorescence-like stacks.
    if fluorescence_like:
        scoring_for_patch = scoring_stack
    else:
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
    best_z_result = best_single_z(stack, effective_config)
    best_z_image = best_z_result.fused_image

    # The pure fusion result BEFORE the gate (this is what we evaluate to decide
    # whether fusion genuinely improves on best-z).
    ungated_candidate = np.array(result.fused_image, dtype=np.float32, copy=True)
    confidence_map = result.confidence_map

    # Region-aware metrics are computed on the UNGATED candidate vs best-z so the
    # gate can never hide whether fusion actually improved anything.
    improvements = region_aware_improvements(
        ungated_candidate, best_z_image, confidence_map, masks, result.block_artifact_score
    )
    global_impr = focus_improvement_over_best_z(ungated_candidate, best_z_image)["overall"]
    # Phase 1.9: sharp-structure preservation (cell/nuclear region = cell_texture mask).
    nuc_cand = nuclear_sharpness_score(ungated_candidate, masks.cell_texture)
    nuc_best = nuclear_sharpness_score(best_z_image, masks.cell_texture)
    dapi_region_improvement = float((nuc_cand - nuc_best) / (nuc_best + 1e-7))
    softening = softening_score(ungated_candidate, best_z_image, masks.cell_texture)
    seam_artifact = float(result.block_artifact_score)
    win_frac, loss_frac = local_win_loss_fractions(ungated_candidate, best_z_image, masks.biological_roi)
    # Downstream proxy: foreground/background separation for segmentation (cell region).
    seg_snr_cand = segmentation_snr(ungated_candidate, masks.cell_texture)
    seg_snr_best = segmentation_snr(best_z_image, masks.cell_texture)
    seg_snr_improvement = float((seg_snr_cand - seg_snr_best) / (abs(seg_snr_best) + 1e-6))
    high_conf_area = high_confidence_area_fraction(confidence_map, effective_config.high_confidence_threshold)
    unresolved_area = unresolved_area_fraction(confidence_map, effective_config.min_fusion_confidence)
    artifact_risk = float(
        max(result.block_artifact_score, result.z_map_noise_after, 1.0 - result.z_map_smoothness)
    )
    # benefit_status reflects the UNGATED fusion's pure improvement in biological
    # regions (the gate, not this status, is the safety mechanism).
    benefit_signal = float(primary_benefit_signal(improvements, masks))
    min_impr = effective_config.recommend_min_roi_improvement
    if num_z <= 1:
        benefit_status = "not_applicable_single_z"
    elif benefit_signal >= min_impr:
        benefit_status = "improved"
    elif benefit_signal <= -min_impr:
        benefit_status = "worse"
    else:
        benefit_status = "neutral"

    # Do-no-harm gate: rebuild on top of best-z (never locally worse than best-z).
    is_fusion = bool(num_z > 1 and decision.selected_algorithm != "best_z")
    gate_enabled = bool(effective_config.do_no_harm_gate)
    gate_used = bool(is_fusion and gate_enabled)
    shape = ungated_candidate.shape

    def _default_stats(frac: float, reason: str) -> dict:
        return {
            "fused_region_fraction": frac, "accepted_patch_count": 0, "rejected_patch_count": 0,
            "accepted_patch_fraction": frac,
            "mean_accepted_region_improvement": 0.0, "mean_rejected_region_improvement": 0.0,
            "mean_accepted_region_confidence": 0.0, "mean_rejected_region_confidence": 0.0,
            "gate_rejection_reason_summary": reason,
        }

    if gate_used:
        gate = gate_fusion(ungated_candidate, best_z_image, confidence_map, effective_config)
        gated_image = gate.gated_image
        replacement_mask = gate.replacement_mask
        improvement_map = gate.improvement_map
        gate_stats = {
            "fused_region_fraction": gate.fused_region_fraction,
            "accepted_patch_count": gate.accepted_patch_count,
            "rejected_patch_count": gate.rejected_patch_count,
            "accepted_patch_fraction": gate.accepted_patch_fraction,
            "mean_accepted_region_improvement": gate.mean_accepted_region_improvement,
            "mean_rejected_region_improvement": gate.mean_rejected_region_improvement,
            "mean_accepted_region_confidence": gate.mean_accepted_region_confidence,
            "mean_rejected_region_confidence": gate.mean_rejected_region_confidence,
            "gate_rejection_reason_summary": gate.gate_rejection_reason_summary,
        }
    elif is_fusion and not gate_enabled:
        # User disabled the gate: ship the ungated candidate as-is.
        gated_image = ungated_candidate
        sf, sb = local_sharpness(ungated_candidate), local_sharpness(best_z_image)
        improvement_map = ((sf - sb) / (sb + 1e-6)).astype(np.float32)
        replacement_mask = np.ones(shape, dtype=bool)
        gate_stats = _default_stats(1.0, "gate_disabled")
        gate_stats["mean_accepted_region_improvement"] = float(np.mean(improvement_map))
        gate_stats["mean_accepted_region_confidence"] = float(np.mean(confidence_map))
    else:
        # No fusion (baseline best_z or single-z): output IS best-z.
        gated_image = ungated_candidate
        improvement_map = np.zeros(shape, dtype=np.float32)
        replacement_mask = np.zeros(shape, dtype=bool)
        gate_stats = _default_stats(0.0, "no_fusion")

    # fused_images/ holds the recommended output; update result so maps/contact use it.
    result.fused_image = gated_image

    if num_z <= 1:
        rec_type, rec_reason = "best_z_reference", "single z-plane: no complementary focus to fuse"
    elif not is_fusion:
        rec_type, rec_reason = "best_z_reference", "baseline best-z (no fusion algorithm selected)"
    elif not gate_enabled:
        rec_type = "fused_image"
        rec_reason = "do-no-harm gate disabled: ungated fusion candidate is the primary output"
    elif (
        benefit_status == "improved"
        and gate_stats["fused_region_fraction"] >= 0.05
        and softening <= effective_config.recommend_max_softening
        and seam_artifact <= effective_config.recommend_max_seam_artifact
    ):
        rec_type = "fused_image"
        rec_reason = (
            f"fusion improved biological regions (+{benefit_signal:.3f}); gate accepted "
            f"{gate_stats['fused_region_fraction']*100:.0f}% of the field; "
            f"softening {softening:.2f}, seams {seam_artifact:.2f} acceptable"
        )
    elif benefit_status == "improved" and (
        softening > effective_config.recommend_max_softening
        or seam_artifact > effective_config.recommend_max_seam_artifact
    ):
        rec_type = "best_z_reference"
        rec_reason = (
            f"ungated fusion improved ROI (+{benefit_signal:.3f}) but softening "
            f"{softening:.2f} / seams {seam_artifact:.2f} exceed limits; best-z is safer"
        )
    elif benefit_status == "improved":
        rec_type = "best_z_reference"
        rec_reason = (
            f"ungated fusion improved ROI (+{benefit_signal:.3f}) but the gate kept only "
            f"{gate_stats['fused_region_fraction']*100:.1f}%; gate may be too conservative"
        )
    else:
        rec_type = "best_z_reference"
        rec_reason = f"fusion did not improve biological regions ({benefit_signal:+.3f}); best-z is safer"

    # --- save scientific outputs into ONE per-series folder ---
    sd = layout.series_dir(label)
    save_fused_image(gated_image, sd / "fused.tif", sd / "fused.png", effective_config)
    gated_path = sd / ("fused.tif" if effective_config.save_tiff else "fused.png")
    best_z_reference_path = sd / "best_z.png"
    save_preview_png(best_z_image, best_z_reference_path, effective_config.preview_percentiles)

    # Preview PNGs (for GUI/report); raw arrays go into a single arrays.npz below.
    z_map_path = sd / "z_map.png"
    confidence_map_path = sd / "confidence.png"
    max_z = max(float(np.max(result.selected_z_fullres)), 1.0)
    save_heatmap_png(result.selected_z_fullres / max_z, z_map_path, title=f"{label} selected z-map")
    save_heatmap_png(confidence_map, confidence_map_path, title=f"{label} confidence")

    ungated_path = ""
    if effective_config.save_ungated_candidate or not gate_used:
        save_fused_image(ungated_candidate, sd / "ungated_candidate.tif", sd / "ungated_candidate.png", effective_config)
        ungated_path = str(sd / ("ungated_candidate.tif" if effective_config.save_tiff else "ungated_candidate.png"))

    replacement_mask_path = sd / "replacement_mask.png"
    save_binary_mask_png(replacement_mask, replacement_mask_path)
    improvement_heatmap_path = sd / "improvement.png"
    save_heatmap_png(np.clip(improvement_map, -1.0, 1.0) * 0.5 + 0.5, improvement_heatmap_path,
                     title=f"{label} fusion-vs-best-z improvement (green>0)")

    # Optional conservative post-processing of the gated recommended output.
    postproc = postprocess(gated_image, effective_config)
    postprocessed_path = ""
    if postproc.image is not None:
        save_fused_image(postproc.image, sd / "postprocessed.tif", sd / "postprocessed.png", effective_config)
        postprocessed_path = str(sd / ("postprocessed.tif" if effective_config.save_tiff else "postprocessed.png"))

    # All raw arrays in a single bundle (replaces the scattered .npy/.npz files).
    arrays_path = sd / "arrays.npz"
    np.savez_compressed(
        arrays_path,
        selected_z_fullres=result.selected_z_fullres.astype(np.float32),
        confidence_map=confidence_map.astype(np.float32),
        replacement_mask=replacement_mask.astype(np.uint8),
        improvement_map=improvement_map.astype(np.float32),
        selected_z_map=result.selected_z_map,
        patch_focus_scores=result.patch_focus_scores,
        patch_confidence=result.patch_confidence,
        biological_roi_mask=masks.biological_roi.astype(np.uint8),
        cell_texture_mask=masks.cell_texture.astype(np.uint8),
        hardware_edge_mask=masks.hardware_edge.astype(np.uint8),
        artifact_mask=masks.artifact.astype(np.uint8),
    )

    contact_sheet_path = sd / "contact_sheet.png"
    save_contact_sheet(
        [
            ("Best-z reference", best_z_image, "gray"),
            ("Ungated fusion candidate", ungated_candidate, "gray"),
            ("Gated recommended output", gated_image, "gray"),
            ("Replacement mask (white=fused kept)", replacement_mask.astype(np.float32), "gray"),
            ("Improvement vs best-z", np.clip(improvement_map, -1, 1) * 0.5 + 0.5, "magma"),
            ("Selected z-map", result.selected_z_fullres, "viridis"),
            ("Confidence map", confidence_map, "magma"),
            ("Biological ROI", masks.biological_roi.astype(np.float32), "gray"),
            ("Cell texture", masks.cell_texture.astype(np.float32), "gray"),
            ("Hardware edges", masks.hardware_edge.astype(np.float32), "gray"),
            ("Artifact", masks.artifact.astype(np.float32), "gray"),
        ],
        contact_sheet_path,
        title=f"{label} | algo={decision.selected_algorithm} | benefit={benefit_status} | "
        f"ungated ROI {improvements['biological_roi_focus_improvement']:+.3f} | "
        f"gate kept {gate_stats['fused_region_fraction']*100:.0f}%",
    )

    fractions = masks.fractions()
    fusion_meta = {
        "software_version": __version__,
        "preprocessing": preproc.as_dict(),
        "mask_fractions": fractions,
        "auto_selected_parameters": decision.auto_selected_parameters,
        "region_improvements": improvements,
        "gate": {"used": gate_used, **gate_stats},
        "postprocessing": postproc.as_dict(),
        "recommended_output_type": rec_type,
        "recommended_output_reason": rec_reason,
        "fusion_benefit_status": benefit_status,
        "algorithm_report": asdict(algorithm_result.report),
        "global_focus_improvement_over_best_z": global_impr,
        "auto_config": decision.as_dict(),
    }
    metadata_path = _write_metadata(sd / "metadata.json", series, fusion_meta)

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
        "do_no_harm_gate_used": gate_used,
        "fused_region_fraction": float(gate_stats["fused_region_fraction"]),
        "accepted_patch_count": gate_stats["accepted_patch_count"],
        "rejected_patch_count": gate_stats["rejected_patch_count"],
        "accepted_patch_fraction": float(gate_stats["accepted_patch_fraction"]),
        "mean_accepted_region_improvement": float(gate_stats["mean_accepted_region_improvement"]),
        "mean_rejected_region_improvement": float(gate_stats["mean_rejected_region_improvement"]),
        "mean_accepted_region_confidence": float(gate_stats["mean_accepted_region_confidence"]),
        "mean_rejected_region_confidence": float(gate_stats["mean_rejected_region_confidence"]),
        "gate_rejection_reason_summary": gate_stats["gate_rejection_reason_summary"],
        "postprocessing_used": postproc.enabled,
        "postprocessing_method": postproc.method,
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
        "dapi_region_focus_improvement": dapi_region_improvement,
        "nuclear_sharpness_candidate": float(nuc_cand),
        "nuclear_sharpness_best_z": float(nuc_best),
        "softening_score": float(softening),
        "seam_artifact_score": seam_artifact,
        "candidate_vs_bestz_local_win_fraction": float(win_frac),
        "candidate_vs_bestz_local_loss_fraction": float(loss_frac),
        "seg_snr_candidate": float(seg_snr_cand),
        "seg_snr_best_z": float(seg_snr_best),
        "seg_snr_improvement": seg_snr_improvement,
        "is_fluorescence_like": fluorescence_like,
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
        "fused_image_path": str(gated_path),
        "best_z_reference_path": str(best_z_reference_path),
        "z_map_path": str(z_map_path),
        "confidence_map_path": str(confidence_map_path),
        "contact_sheet_path": str(contact_sheet_path),
        "ungated_fusion_candidate_path": ungated_path,
        "gated_fused_image_path": str(gated_path),
        "postprocessed_image_path": postprocessed_path,
        "replacement_mask_path": str(replacement_mask_path),
        "improvement_heatmap_path": str(improvement_heatmap_path),
        "arrays_path": str(arrays_path),
        "series_dir": str(sd),
        "metadata_path": str(metadata_path),
        "warning_flags": ";".join(dict.fromkeys(warnings)),
    }
    return FusionRecord(values=values)


def _resolve_workers(config: FocusQCConfig) -> int:
    """Worker count from the ~70% resource target, capped for memory safety."""

    cpu = os.cpu_count() or 1
    if config.max_workers in ("auto", None):
        workers = max(1, int(cpu * float(config.target_cpu_fraction)))
    else:
        try:
            workers = max(1, int(config.max_workers))
        except (TypeError, ValueError):
            workers = max(1, int(cpu * float(config.target_cpu_fraction)))
    return int(min(workers, 8))  # cap: large 20x stacks are memory-heavy


def process_one_file(file_path: Path, config: FocusQCConfig, output_dir: Path) -> tuple[str, list[dict], str]:
    """Process every series in one ND2 file. Top-level so it is picklable for parallelism."""

    rows: list[dict] = []
    try:
        for series in iter_nd2_plane_series(
            file_path, channels=config.channels, time_indices=config.time_indices, positions=config.positions
        ):
            rows.append(analyze_fusion_series(series, config, output_dir).as_row())
        return (file_path.name, rows, "")
    except Exception as exc:  # corrupt/unreadable ND2 must not abort the whole run
        LOGGER.warning("Skipping unreadable ND2 %s: %s", file_path, exc)
        return (file_path.name, rows, f"{type(exc).__name__}: {exc}")


def run_fusion_pipeline(
    config: FocusQCConfig,
    files: list[Path] | None = None,
    on_file_done=None,
) -> pd.DataFrame:
    """Run all-in-focus fusion over a folder or an explicit list of ND2 files.

    ``files`` lets the caller process selected files (file-based, not just whole
    folders). ``on_file_done(rows, file_name)`` is called as each file completes so
    the GUI can show results incrementally. Files are processed in parallel using
    ~70% of CPU cores (capped) and fall back to sequential on any pool error.
    """

    layout = ensure_fusion_layout(config.output)
    if files is not None:
        nd2_files = [Path(f) for f in files]
    else:
        nd2_files = sorted(config.input.glob("*.nd2"))
    if not nd2_files:
        LOGGER.warning("No ND2 files found")

    rows: list[dict[str, object]] = []
    skipped: list[str] = []
    workers = _resolve_workers(config)
    use_parallel = workers > 1 and len(nd2_files) > 1

    def _record(name: str, frows: list[dict], err: str) -> None:
        if err:
            skipped.append(f"{name}: {err}")
        rows.extend(frows)
        if on_file_done is not None:
            try:
                on_file_done(frows, name)
            except Exception:  # a GUI callback failure must not abort processing
                LOGGER.exception("on_file_done callback failed for %s", name)

    if use_parallel:
        try:
            from concurrent.futures import ProcessPoolExecutor, as_completed

            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(process_one_file, f, config, config.output): f for f in nd2_files
                }
                for future in as_completed(futures):
                    name, frows, err = future.result()
                    _record(name, frows, err)
        except Exception as exc:
            LOGGER.warning("Parallel processing failed (%s); running sequentially", exc)
            use_parallel = False
            rows, skipped = [], []

    if not use_parallel:
        for file_path in tqdm(nd2_files, desc="ND2 fusion"):
            name, frows, err = process_one_file(file_path, config, config.output)
            _record(name, frows, err)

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
        "mean_fused_region_fraction": float(multi["fused_region_fraction"].mean()) if not multi.empty else 0.0,
        "skipped_files": skipped,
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
