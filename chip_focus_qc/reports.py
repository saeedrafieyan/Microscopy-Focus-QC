from __future__ import annotations

import html
import os
from collections import Counter
from pathlib import Path

import pandas as pd

from chip_focus_qc import PROJECT_NAME, __version__

_STYLE = """
    body { font-family: Arial, sans-serif; margin: 2rem; color: #222; }
    h1 { margin-bottom: 0.2rem; }
    .subtitle { color: #666; margin-top: 0; }
    table { border-collapse: collapse; width: 100%; font-size: 0.85rem; }
    th, td { border: 1px solid #ddd; padding: 0.4rem; text-align: left; vertical-align: top; }
    th { background: #f2f4f7; }
    .summary { display: flex; gap: 1rem; margin: 1rem 0 1.5rem; flex-wrap: wrap; }
    .metric { border: 1px solid #ddd; padding: 0.8rem; border-radius: 6px; }
    .metric strong { display: block; font-size: 1.3rem; }
    .card { border: 1px solid #ddd; border-radius: 8px; padding: 1rem; margin-bottom: 1.2rem; }
    .card h3 { margin: 0 0 0.5rem; }
    .thumbs { display: flex; gap: 0.6rem; flex-wrap: wrap; margin-top: 0.6rem; }
    .thumb { text-align: center; font-size: 0.75rem; color: #555; }
    .thumb img { max-width: 240px; max-height: 200px; border: 1px solid #ccc; display: block; }
    .pass { color: #1a7f37; font-weight: bold; }
    .warn { color: #9a6700; font-weight: bold; }
    .fail { color: #b3261e; font-weight: bold; }
    .placeholder, .stub, .unavailable { color: #b3261e; }
    .stable { color: #1a7f37; }
    .reason { font-size: 0.8rem; color: #555; }
    .disclaimer { background: #fff7e6; border: 1px solid #f0c36d; padding: 0.6rem 0.9rem;
                  border-radius: 6px; font-size: 0.85rem; }
"""


def _rel(target: str | float | None, report_dir: Path) -> str | None:
    if target is None or (isinstance(target, float)) or str(target) in ("", "nan"):
        return None
    path = Path(str(target))
    try:
        return os.path.relpath(path, report_dir).replace(os.sep, "/")
    except (ValueError, OSError):
        return path.as_uri() if path.is_absolute() else str(path)


def _status_class(status: str) -> str:
    return {"auto_pass": "pass", "auto_warn": "warn", "auto_fail": "fail"}.get(str(status), "")


def _g(row: pd.Series, key: str, default: object = "") -> object:
    return row[key] if key in row and not pd.isna(row[key]) else default


def _fnum(value: object, fmt: str = "{:.3f}") -> str:
    try:
        return fmt.format(float(value))
    except (TypeError, ValueError):
        return str(value)


def write_html_report(table: pd.DataFrame, output_path: Path) -> None:
    """Legacy best-z QC report."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ranked = table.sort_values(
        ["recommended_for_downstream_analysis", "center_focus_score"],
        ascending=[False, False],
    )
    summary = {
        "files_or_series": len(ranked),
        "recommended": int(ranked["recommended_for_downstream_analysis"].sum())
        if not ranked.empty
        else 0,
        "mean_center_focus": float(ranked["center_focus_score"].mean()) if not ranked.empty else 0.0,
        "mean_defocused_area_fraction": float(ranked["defocused_area_fraction"].mean())
        if not ranked.empty
        else 0.0,
    }
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{PROJECT_NAME} - Focus QC Report</title>
  <style>{_STYLE}</style>
</head>
<body>
  <h1>{PROJECT_NAME}</h1>
  <p class="subtitle">Best-z Focus QC Report &middot; software version {__version__}</p>
  <div class="summary">
    <div class="metric"><strong>{summary["files_or_series"]}</strong>series analyzed</div>
    <div class="metric"><strong>{summary["recommended"]}</strong>recommended</div>
    <div class="metric"><strong>{summary["mean_center_focus"]:.3f}</strong>mean center focus</div>
    <div class="metric"><strong>{summary["mean_defocused_area_fraction"]:.3f}</strong>mean defocused fraction</div>
  </div>
  {ranked.to_html(index=False, escape=True)}
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")


def _series_card(row: pd.Series, report_dir: Path) -> str:
    status = str(_g(row, "auto_qc_status", "n/a"))
    algo_status = str(_g(row, "selected_algorithm_status", "n/a"))
    fallback = str(_g(row, "algorithm_fallback_reason", ""))
    reasons = str(_g(row, "auto_qc_reasons", ""))
    warnings = str(_g(row, "warning_flags", ""))
    rec_type = str(_g(row, "recommended_output_type", "n/a"))
    rec_reason = str(_g(row, "recommended_output_reason", ""))
    benefit = str(_g(row, "fusion_benefit_status", "n/a"))
    label = str(_g(row, "series_id", _g(row, "file_name")))
    root = Path(str(_g(row, "z_map_path", report_dir))).parent.parent

    thumbs = []
    image_panels = [
        ("best-z reference", _g(row, "best_z_reference_path", None)),
        ("ungated fusion candidate", _g(row, "ungated_fusion_candidate_path", None)),
        ("gated recommended output", _g(row, "fused_image_path", None)),
        ("postprocessed", _g(row, "postprocessed_image_path", None)),
        ("replacement mask (white=fused)", _g(row, "replacement_mask_path", None)),
        ("improvement vs best-z", _g(row, "improvement_heatmap_path", None)),
        ("z-map", _g(row, "z_map_path", None)),
        ("confidence map", _g(row, "confidence_map_path", None)),
    ]
    for name, raw in image_panels:
        if not raw or str(raw) in ("", "nan"):
            continue
        # Prefer PNG previews for arrays/TIFFs stored alongside.
        if name in ("gated recommended output", "ungated fusion candidate", "postprocessed"):
            raw = str(Path(str(raw)).with_suffix(".png"))
        if name in ("z-map", "confidence map", "improvement vs best-z"):
            raw = str(Path(str(raw)).with_suffix(".png"))
        rel = _rel(raw, report_dir)
        if rel and (report_dir / rel).exists():
            thumbs.append(f'<div class="thumb"><img src="{html.escape(rel)}" alt="{name}">{name}</div>')
    # Region masks.
    for mask_name in ("biological_roi_mask", "cell_texture_mask", "hardware_edge_mask", "artifact_mask"):
        rel = _rel(str(root / "region_masks" / f"{label}_{mask_name}.png"), report_dir)
        if rel and (report_dir / rel).exists():
            thumbs.append(
                f'<div class="thumb"><img src="{html.escape(rel)}" alt="{mask_name}">{mask_name}</div>'
            )

    rec_cls = "pass" if rec_type == "fused_image" else "warn"
    rows = [
        ("Recommended output", f'<span class="{rec_cls}">{html.escape(rec_type)}</span> &mdash; {html.escape(rec_reason)}'),
        ("Fusion benefit", html.escape(benefit)),
        ("Mode / fusion", f"{html.escape(str(_g(row, 'auto_config_mode')))} ({html.escape(str(_g(row, 'fusion_mode')))})"),
        ("Mode behavior", html.escape(str(_g(row, "mode_behavior_summary")))),
        ("Algorithm", f"{html.escape(str(_g(row, 'selected_algorithm')))} "
                      f"(<span class='{algo_status}'>{html.escape(algo_status)}</span>, "
                      f"requested {html.escape(str(_g(row, 'requested_algorithm')))})"),
        ("Fallback reason", html.escape(fallback) if fallback else "&ndash;"),
        ("Patch size / stride", f"{_g(row, 'patch_size')} / {_g(row, 'patch_stride')}"),
        ("Focus separability", _fnum(_g(row, "focus_separability"))),
        ("Biological ROI focus Δ", _fnum(_g(row, "biological_roi_focus_improvement"))),
        ("Cell-texture focus Δ", _fnum(_g(row, "cell_texture_focus_improvement"))),
        ("Edge-excluded focus Δ", _fnum(_g(row, "edge_excluded_focus_improvement"))),
        ("Confidence-weighted focus Δ", _fnum(_g(row, "confidence_weighted_focus_improvement"))),
        ("Artifact-penalized focus Δ", _fnum(_g(row, "artifact_penalized_focus_improvement"))),
        ("Central focus Δ", _fnum(_g(row, "central_region_focus_improvement"))),
        ("Hardware focus Δ (not optimized)", _fnum(_g(row, "hardware_region_focus_improvement"))),
        ("Global focus Δ (biased; reference)", _fnum(_g(row, "global_focus_improvement_over_best_z"))),
        ("Mean confidence / high-conf area", f"{_fnum(_g(row, 'mean_fusion_confidence'))} / {_fnum(_g(row, 'high_confidence_area_fraction'))}"),
        ("Z-map noise before / after", f"{_fnum(_g(row, 'z_map_noise_before'))} / {_fnum(_g(row, 'z_map_noise_after'))}"),
        ("Artifact risk", _fnum(_g(row, "artifact_risk"))),
        ("Ungated fusion improved over best-z?",
         f"<b>{html.escape(benefit)}</b> (ROI {_fnum(_g(row, 'biological_roi_focus_improvement'))})"),
        ("Do-no-harm gate used", html.escape(str(_g(row, "do_no_harm_gate_used")))),
        ("Gate kept fused (fraction / patches accepted/rejected)",
         f"{_fnum(_g(row, 'fused_region_fraction'))} / "
         f"{_g(row, 'accepted_patch_count')}/{_g(row, 'rejected_patch_count')}"),
        ("Mean accepted vs rejected improvement",
         f"{_fnum(_g(row, 'mean_accepted_region_improvement'))} vs {_fnum(_g(row, 'mean_rejected_region_improvement'))}"),
        ("Gate rejection reasons", html.escape(str(_g(row, "gate_rejection_reason_summary")))),
        ("Post-processing", f"{_g(row, 'postprocessing_used')} ({_g(row, 'postprocessing_method')}) "
                            f"&mdash; derived preview/segmentation image, not quantitative"),
        ("Blending conf / artifact weighting", f"{_g(row, 'confidence_weighting_used')} / {_g(row, 'artifact_weighting_used')}"),
        ("Warnings (informational)", html.escape(warnings) if warnings else "&ndash;"),
    ]
    table_rows = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    return f"""
  <div class="card">
    <h3>{html.escape(label)}
        <span class="{_status_class(status)}">[{html.escape(status)}]</span>
        <span class="reason">num_z={_g(row, 'num_z')}{' (single-z)' if bool(_g(row, 'is_single_z', False)) else ''}</span></h3>
    <table>{table_rows}</table>
    <p class="reason"><strong>QC reasons:</strong> {html.escape(reasons) if reasons else 'n/a'}</p>
    <div class="thumbs">{''.join(thumbs)}</div>
  </div>
"""


def write_fusion_html_report(table: pd.DataFrame, output_path: Path) -> None:
    """Write the per-series all-in-focus fusion report with thumbnails and traceability."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir = output_path.parent
    ranked = table.sort_values("mean_fusion_confidence", ascending=False) if not table.empty else table
    multi = ranked[~ranked["is_single_z"].astype(bool)] if (not ranked.empty and "is_single_z" in ranked) else ranked
    mean_confidence = float(ranked["mean_fusion_confidence"].mean()) if not ranked.empty else 0.0
    mean_roi = (
        float(multi["biological_roi_focus_improvement"].mean())
        if not multi.empty and "biological_roi_focus_improvement" in multi else 0.0
    )
    n_fused = int((multi["recommended_output_type"] == "fused_image").sum()) if not multi.empty else 0
    n_bestz = int((multi["recommended_output_type"] == "best_z_reference").sum()) if not multi.empty else 0
    status_counts = (
        Counter(ranked["auto_qc_status"]) if not ranked.empty and "auto_qc_status" in ranked else Counter()
    )
    status_line = ", ".join(f"{k}: {v}" for k, v in sorted(status_counts.items())) or "n/a"
    cards = "".join(_series_card(row, report_dir) for _, row in ranked.iterrows())
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{PROJECT_NAME} - Focus Fusion Report</title>
  <style>{_STYLE}</style>
</head>
<body>
  <h1>{PROJECT_NAME}</h1>
  <p class="subtitle">All-in-focus Fusion Report &middot; software version {__version__}</p>
  <p class="disclaimer">Fused images are computational reconstructions intended for visualization,
  segmentation, counting, tracking preprocessing, and morphology review. They must not be treated
  as raw quantitative intensity data without assay-specific validation.</p>
  <div class="summary">
    <div class="metric"><strong>{len(ranked)}</strong>series ({len(multi)} true multi-z)</div>
    <div class="metric"><strong>{mean_confidence:.3f}</strong>mean confidence</div>
    <div class="metric"><strong>{mean_roi:+.3f}</strong>mean ROI focus Δ (multi-z)</div>
    <div class="metric"><strong>{n_fused} / {n_bestz}</strong>fused / best-z recommended</div>
    <div class="metric"><strong>{status_line}</strong>auto QC status</div>
  </div>
  <p class="reason">Region-aware metrics (biological ROI, cell texture, edge-excluded, confidence-weighted,
  artifact-penalized) judge fusion benefit; the global Tenengrad metric is reported only for reference
  because it is biased by chip hardware, borders, and noise.</p>
  {cards}
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")


def write_fusion_qc_calibration_report(table: pd.DataFrame, output_path: Path) -> None:
    """Write a report explaining how auto_qc_status was assigned and how it is calibrated."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    if not table.empty:
        if "auto_qc_status" in table:
            status_counts = Counter(table["auto_qc_status"].dropna())
        for value in table.get("auto_qc_reasons", pd.Series(dtype=str)).dropna():
            for reason in str(value).split(";"):
                reason = reason.strip()
                if reason:
                    # Drop trailing numeric specifics so reasons aggregate.
                    key = reason.split(" ")[0]
                    reason_counts[key] += 1
        for value in table.get("warning_flags", pd.Series(dtype=str)).dropna():
            for flag in str(value).split(";"):
                flag = flag.strip()
                if flag:
                    warning_counts[flag] += 1

    def _counter_rows(counter: Counter[str]) -> str:
        if not counter:
            return "<tr><td colspan='2'>none</td></tr>"
        return "".join(
            f"<tr><td>{html.escape(str(k))}</td><td>{v}</td></tr>"
            for k, v in counter.most_common()
        )

    per_series_rows = ""
    if not table.empty:
        for _, row in table.iterrows():
            status = str(_g(row, "auto_qc_status", "n/a"))
            per_series_rows += (
                f"<tr><td>{html.escape(str(_g(row, 'series_id', _g(row, 'file_name'))))}</td>"
                f"<td class='{_status_class(status)}'>{html.escape(status)}</td>"
                f"<td>{_fnum(_g(row, 'mean_fusion_confidence'))}</td>"
                f"<td>{_fnum(_g(row, 'unresolved_patch_fraction'))}</td>"
                f"<td>{_fnum(_g(row, 'focus_improvement_over_best_z'))}</td>"
                f"<td class='reason'>{html.escape(str(_g(row, 'auto_qc_reasons')))}</td></tr>"
            )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{PROJECT_NAME} - Fusion QC Calibration Report</title>
  <style>{_STYLE}</style>
</head>
<body>
  <h1>{PROJECT_NAME}</h1>
  <p class="subtitle">Fusion QC Calibration Report &middot; software version {__version__}</p>
  <p>This report explains how <code>auto_qc_status</code> is decided. Informational flags
  (few z-planes, low SNR, chunking, sparse texture) are recorded as warnings but do NOT by
  themselves force a warn status. Only the calibrated thresholds below escalate the status.</p>

  <h2>Status distribution</h2>
  <table><tr><th>status</th><th>count</th></tr>{_counter_rows(status_counts)}</table>

  <h2>QC reason frequency</h2>
  <table><tr><th>reason</th><th>count</th></tr>{_counter_rows(reason_counts)}</table>

  <h2>Informational warning frequency</h2>
  <table><tr><th>flag</th><th>count</th></tr>{_counter_rows(warning_counts)}</table>

  <h2>Per-series status and reasons</h2>
  <table>
    <tr><th>series</th><th>status</th><th>mean conf.</th><th>unresolved</th>
        <th>focus improvement</th><th>reasons</th></tr>
    {per_series_rows or "<tr><td colspan='6'>no records</td></tr>"}
  </table>
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")
