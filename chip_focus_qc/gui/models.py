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


@dataclass(slots=True)
class SelectedSeries:
    row_index: int
    row: pd.Series
    preview_path: Path
    heatmap_path: Path
    metadata_path: Path
