from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CSV_COLUMNS = [
    "file_name",
    "file_path",
    "channel",
    "time_index",
    "position_index",
    "best_z_global",
    "best_z_center",
    "center_focus_score",
    "global_focus_score",
    "defocused_area_fraction",
    "z_consistency_score",
    "signal_to_noise_proxy",
    "image_height",
    "image_width",
    "patch_size",
    "patch_rows",
    "patch_cols",
    "patches_per_plane",
    "num_z",
    "num_channels",
    "num_timepoints",
    "num_positions",
    "total_patches_analyzed",
    "recommended_for_downstream_analysis",
    "warning_flags",
]


@dataclass(slots=True)
class FocusRecord:
    file_name: str
    file_path: str
    channel: int
    time_index: int
    position_index: int | None
    best_z_global: int
    best_z_center: int
    center_focus_score: float
    global_focus_score: float
    defocused_area_fraction: float
    z_consistency_score: float
    signal_to_noise_proxy: float
    image_height: int
    image_width: int
    patch_size: int
    patch_rows: int
    patch_cols: int
    patches_per_plane: int
    num_z: int
    num_channels: int
    num_timepoints: int
    num_positions: int
    total_patches_analyzed: int
    recommended_for_downstream_analysis: bool
    warning_flags: str

    def as_row(self) -> dict[str, object]:
        return {column: getattr(self, column) for column in CSV_COLUMNS}


@dataclass(slots=True)
class AnalysisArtifact:
    source_path: Path
    label: str
    best_z_image: object
    focus_heatmap: object
