from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(slots=True)
class ReviewPaths:
    input_dir: Path
    output_dir: Path
    focus_scores_csv: Path
    metadata_dir: Path
    previews_dir: Path
    heatmaps_dir: Path


def infer_review_paths(input_dir: Path, output_dir: Path) -> ReviewPaths:
    """Infer all GUI review paths from the selected input and output folders."""

    return ReviewPaths(
        input_dir=Path(input_dir),
        output_dir=Path(output_dir),
        focus_scores_csv=Path(output_dir) / "focus_scores" / "fusion_scores.csv",
        metadata_dir=Path(output_dir) / "metadata",
        previews_dir=Path(output_dir) / "previews",
        heatmaps_dir=Path(output_dir) / "heatmaps",
    )


@dataclass(slots=True)
class SelectedSeries:
    row_index: int
    row: pd.Series
    preview_path: Path
    heatmap_path: Path
    metadata_path: Path
