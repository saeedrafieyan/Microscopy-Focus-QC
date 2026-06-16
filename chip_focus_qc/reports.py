from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_html_report(table: pd.DataFrame, output_path: Path) -> None:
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
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Chip Focus QC Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 2rem; color: #222; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 0.9rem; }}
    th, td {{ border: 1px solid #ddd; padding: 0.45rem; text-align: left; }}
    th {{ background: #f2f4f7; }}
    .summary {{ display: flex; gap: 1rem; margin-bottom: 1.5rem; }}
    .metric {{ border: 1px solid #ddd; padding: 0.8rem; border-radius: 6px; }}
    .metric strong {{ display: block; font-size: 1.4rem; }}
  </style>
</head>
<body>
  <h1>Chip Focus QC Report</h1>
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
    output_path.write_text(html, encoding="utf-8")


def write_fusion_html_report(table: pd.DataFrame, output_path: Path) -> None:
    """Write a compact HTML summary for all-in-focus fusion outputs."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ranked = table.sort_values("mean_fusion_confidence", ascending=False) if not table.empty else table
    mean_confidence = float(ranked["mean_fusion_confidence"].mean()) if not ranked.empty else 0.0
    mean_unresolved = float(ranked["unresolved_patch_fraction"].mean()) if not ranked.empty else 0.0
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Chip Focus Fusion Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 2rem; color: #222; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 0.9rem; }}
    th, td {{ border: 1px solid #ddd; padding: 0.45rem; text-align: left; }}
    th {{ background: #f2f4f7; }}
    .summary {{ display: flex; gap: 1rem; margin-bottom: 1.5rem; }}
    .metric {{ border: 1px solid #ddd; padding: 0.8rem; border-radius: 6px; }}
    .metric strong {{ display: block; font-size: 1.4rem; }}
  </style>
</head>
<body>
  <h1>Chip Focus Fusion Report</h1>
  <p>Fused images are intended for visualization, segmentation, counting, tracking
  preprocessing, and morphology review. They should not be treated as raw
  quantitative intensity data unless validated.</p>
  <div class="summary">
    <div class="metric"><strong>{len(ranked)}</strong>series fused</div>
    <div class="metric"><strong>{mean_confidence:.3f}</strong>mean confidence</div>
    <div class="metric"><strong>{mean_unresolved:.3f}</strong>mean unresolved patch fraction</div>
  </div>
  {ranked.to_html(index=False, escape=True)}
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
