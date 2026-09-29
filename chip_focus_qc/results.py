from __future__ import annotations

from pathlib import Path

import pandas as pd

from chip_focus_qc.schema import CSV_COLUMNS
from chip_focus_qc.fusion_pipeline import FUSION_COLUMNS


def load_focus_scores(csv_path: Path) -> pd.DataFrame:
    """Load and validate a focus score CSV produced by the QC pipeline."""

    if not csv_path.exists():
        raise FileNotFoundError(f"Focus score CSV not found: {csv_path}")
    table = pd.read_csv(csv_path)
    missing = [column for column in CSV_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(f"Malformed focus score CSV. Missing columns: {missing}")
    return table


#: Minimum columns the GUI needs; everything else is read tolerantly.
_CORE_FUSION_COLUMNS = ["file_name", "fused_image_path", "best_z_reference_path"]


def load_fusion_scores(output_dir: Path) -> pd.DataFrame:
    """Load fusion score table from the standard output layout.

    Only a small set of core columns is required so results written by any recent
    schema version still load; the GUI reads the rest tolerantly.
    """

    csv_path = Path(output_dir) / "focus_scores" / "fusion_scores.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Fusion score CSV not found: {csv_path}")
    table = pd.read_csv(csv_path)
    missing = [c for c in _CORE_FUSION_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"Not a fusion results CSV (missing {missing}): {csv_path}")
    return table


def fused_preview_path_for_row(row: pd.Series) -> Path:
    # Per-series layout: the preview PNG sits next to the fused output (fused.png).
    return Path(str(row["fused_image_path"])).with_suffix(".png")


def best_z_reference_path_for_row(row: pd.Series) -> Path:
    """Best-z reference preview path, from the CSV column when present."""

    if "best_z_reference_path" in row and not pd.isna(row["best_z_reference_path"]):
        return Path(str(row["best_z_reference_path"]))
    fused_path = Path(str(row["fused_image_path"]))
    output_root = fused_path.parent.parent
    return output_root / "best_z_references" / f"{fused_path.stem}_best_z_reference.png"


def z_map_png_path_for_row(row: pd.Series) -> Path:
    return Path(str(row["z_map_path"])).with_suffix(".png")


def confidence_png_path_for_row(row: pd.Series) -> Path:
    return Path(str(row["confidence_map_path"])).with_suffix(".png")


def preview_path_for_row(output_dir: Path, row: pd.Series) -> Path:
    label = _series_label(row)
    return output_dir / "previews" / f"{label}_best_z.png"


def heatmap_path_for_row(output_dir: Path, row: pd.Series) -> Path:
    label = _series_label(row)
    return output_dir / "heatmaps" / f"{label}_focus_heatmap.png"


def metadata_path_for_row(output_dir: Path, row: pd.Series) -> Path:
    label = _series_label(row)
    return output_dir / "metadata" / f"{label}_metadata.json"


def defocused_mask_path_for_row(output_dir: Path, row: pd.Series) -> Path:
    label = _series_label(row)
    return output_dir / "masks" / f"{label}_defocused_mask.png"


def center_weight_path_for_row(output_dir: Path, row: pd.Series) -> Path:
    label = _series_label(row)
    return output_dir / "center_weights" / f"{label}_center_weight_map.png"


def focus_curve_path_for_row(output_dir: Path, row: pd.Series) -> Path:
    label = _series_label(row)
    return output_dir / "focus_curves" / f"{label}_focus_curve.json"


def _series_label(row: pd.Series) -> str:
    stem = Path(str(row["file_name"])).stem
    pos = "none" if pd.isna(row["position_index"]) else str(int(row["position_index"]))
    return f"{stem}_T{int(row['time_index'])}_C{int(row['channel'])}_P{pos}"
