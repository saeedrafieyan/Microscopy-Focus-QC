from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


LABEL_COLUMNS = [
    "file_name",
    "file_path",
    "channel",
    "time_index",
    "position_index",
    "label",
    "accepted_recommended_z",
    "manual_best_z",
    "comments",
    "rejected",
    "approved_for_downstream_segmentation",
    "created_at",
    "updated_at",
]

REVIEW_LABELS = [
    "good_fusion",
    "acceptable_fusion",
    "bad_fusion",
    "block_artifacts",
    "wrong_patch_selection",
    "edge_artifact_selected",
    "debris_selected",
    "bubble_selected",
    "unfocused_regions_remain",
    "over_sharpened",
    "good_for_cell_segmentation",
    "bad_for_cell_segmentation",
    "rejected",
    "approved_for_downstream_segmentation",
    "good_focus",
    "acceptable_focus",
    "bad_focus",
    "wrong_best_z",
    "tilted_sample",
    "edge_artifact",
    "bubble_or_debris",
    "low_signal",
    "wrong_channel",
    "good_for_cell_counting",
    "bad_for_cell_counting",
]


@dataclass(slots=True)
class HumanLabel:
    file_name: str
    file_path: str
    channel: int
    time_index: int
    position_index: int | None
    label: str
    accepted_recommended_z: bool
    manual_best_z: int | None
    comments: str
    rejected: bool
    approved_for_downstream_segmentation: bool
    created_at: str | None = None
    updated_at: str | None = None


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class LabelStore:
    """SQLite storage for human focus QC labels and parameter run history."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS images (
                    id INTEGER PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    channel INTEGER NOT NULL,
                    time_index INTEGER NOT NULL,
                    position_index INTEGER,
                    UNIQUE(file_path, channel, time_index, position_index)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS focus_qc_results (
                    id INTEGER PRIMARY KEY,
                    image_id INTEGER NOT NULL,
                    best_z_global INTEGER NOT NULL,
                    best_z_center INTEGER NOT NULL,
                    center_focus_score REAL NOT NULL,
                    global_focus_score REAL NOT NULL,
                    defocused_area_fraction REAL NOT NULL,
                    z_consistency_score REAL NOT NULL,
                    recommended_for_downstream_analysis INTEGER NOT NULL,
                    warning_flags TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(image_id) REFERENCES images(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS human_labels (
                    id INTEGER PRIMARY KEY,
                    image_id INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    accepted_recommended_z INTEGER NOT NULL,
                    manual_best_z INTEGER,
                    comments TEXT NOT NULL,
                    rejected INTEGER NOT NULL,
                    approved_for_downstream_segmentation INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(image_id) REFERENCES images(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS parameter_runs (
                    id INTEGER PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    parameter_values TEXT NOT NULL,
                    input_folder TEXT NOT NULL,
                    output_folder TEXT NOT NULL,
                    number_of_files_processed INTEGER NOT NULL,
                    number_recommended INTEGER NOT NULL,
                    number_rejected INTEGER NOT NULL,
                    mean_center_focus_score REAL NOT NULL,
                    mean_defocused_area_fraction REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fusion_runs (
                    id INTEGER PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    input_folder TEXT NOT NULL,
                    output_folder TEXT NOT NULL,
                    number_of_series INTEGER NOT NULL,
                    mean_fusion_confidence REAL NOT NULL,
                    mean_unresolved_patch_fraction REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fusion_parameters (
                    id INTEGER PRIMARY KEY,
                    fusion_run_id INTEGER NOT NULL,
                    parameter_values TEXT NOT NULL,
                    FOREIGN KEY(fusion_run_id) REFERENCES fusion_runs(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fused_outputs (
                    id INTEGER PRIMARY KEY,
                    fusion_run_id INTEGER,
                    image_id INTEGER NOT NULL,
                    num_z INTEGER NOT NULL,
                    image_height INTEGER NOT NULL,
                    image_width INTEGER NOT NULL,
                    patch_size INTEGER NOT NULL,
                    patch_stride INTEGER NOT NULL,
                    number_of_patches INTEGER NOT NULL,
                    mean_fusion_confidence REAL NOT NULL,
                    unresolved_patch_fraction REAL NOT NULL,
                    selected_z_min INTEGER NOT NULL,
                    selected_z_max INTEGER NOT NULL,
                    selected_z_mean REAL NOT NULL,
                    selected_z_std REAL NOT NULL,
                    fused_image_path TEXT NOT NULL,
                    z_map_path TEXT NOT NULL,
                    confidence_map_path TEXT NOT NULL,
                    warning_flags TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(fusion_run_id) REFERENCES fusion_runs(id),
                    FOREIGN KEY(image_id) REFERENCES images(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS patch_focus_scores (
                    id INTEGER PRIMARY KEY,
                    fused_output_id INTEGER NOT NULL,
                    focus_scores_path TEXT NOT NULL,
                    FOREIGN KEY(fused_output_id) REFERENCES fused_outputs(id)
                )
                """
            )
            # Phase 1.6 traceability columns. Added via migration so existing
            # databases keep working without a manual rebuild.
            self._add_missing_columns(
                conn,
                "fused_outputs",
                {
                    "software_version": "TEXT",
                    "requested_algorithm": "TEXT",
                    "selected_algorithm": "TEXT",
                    "selected_algorithm_status": "TEXT",
                    "algorithm_fallback_reason": "TEXT",
                    "fusion_mode": "TEXT",
                    "auto_qc_status": "TEXT",
                    "auto_qc_reasons": "TEXT",
                    "focus_improvement_over_best_z": "REAL",
                },
            )

    @staticmethod
    def _add_missing_columns(
        conn: sqlite3.Connection, table: str, columns: dict[str, str]
    ) -> None:
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, col_type in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {col_type}")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS region_annotations (
                    id INTEGER PRIMARY KEY,
                    image_id INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    geometry_json TEXT NOT NULL,
                    comments TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(image_id) REFERENCES images(id)
                )
                """
            )

    def upsert_focus_results(self, table: pd.DataFrame) -> None:
        timestamp = now_iso()
        with self._connect() as conn:
            for _, row in table.iterrows():
                image_id = self._image_id(conn, row)
                conn.execute(
                    """
                    INSERT INTO focus_qc_results (
                        image_id, best_z_global, best_z_center, center_focus_score,
                        global_focus_score, defocused_area_fraction, z_consistency_score,
                        recommended_for_downstream_analysis, warning_flags, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        image_id,
                        int(row["best_z_global"]),
                        int(row["best_z_center"]),
                        float(row["center_focus_score"]),
                        float(row["global_focus_score"]),
                        float(row["defocused_area_fraction"]),
                        float(row["z_consistency_score"]),
                        int(bool(row["recommended_for_downstream_analysis"])),
                        str(row["warning_flags"] or ""),
                        timestamp,
                    ),
                )

    def save_human_label(self, label: HumanLabel) -> None:
        created = label.created_at or now_iso()
        updated = now_iso()
        row = pd.Series(
            {
                "file_name": label.file_name,
                "file_path": label.file_path,
                "channel": label.channel,
                "time_index": label.time_index,
                "position_index": label.position_index,
            }
        )
        with self._connect() as conn:
            image_id = self._image_id(conn, row)
            conn.execute(
                """
                INSERT INTO human_labels (
                    image_id, label, accepted_recommended_z, manual_best_z, comments,
                    rejected, approved_for_downstream_segmentation, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    image_id,
                    label.label,
                    int(label.accepted_recommended_z),
                    label.manual_best_z,
                    label.comments,
                    int(label.rejected),
                    int(label.approved_for_downstream_segmentation),
                    created,
                    updated,
                ),
            )

    def export_labels(self, output_dir: Path) -> pd.DataFrame:
        output_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            table = pd.read_sql_query(
                """
                SELECT i.file_name, i.file_path, i.channel, i.time_index, i.position_index,
                       h.label, h.accepted_recommended_z, h.manual_best_z, h.comments,
                       h.rejected, h.approved_for_downstream_segmentation,
                       h.created_at, h.updated_at
                FROM human_labels h
                JOIN images i ON i.id = h.image_id
                ORDER BY h.updated_at DESC
                """,
                conn,
            )
        table.to_csv(output_dir / "human_labels.csv", index=False)
        table.to_parquet(output_dir / "human_labels.parquet", index=False)
        return table

    def record_parameter_run(
        self,
        parameter_values: dict[str, Any],
        input_folder: Path,
        output_folder: Path,
        result_table: pd.DataFrame,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO parameter_runs (
                    timestamp, parameter_values, input_folder, output_folder,
                    number_of_files_processed, number_recommended, number_rejected,
                    mean_center_focus_score, mean_defocused_area_fraction
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso(),
                    json.dumps(parameter_values, default=str, sort_keys=True),
                    str(input_folder),
                    str(output_folder),
                    int(len(result_table)),
                    int(result_table["recommended_for_downstream_analysis"].sum())
                    if not result_table.empty
                    else 0,
                    int((~result_table["recommended_for_downstream_analysis"].astype(bool)).sum())
                    if not result_table.empty
                    else 0,
                    float(result_table["center_focus_score"].mean()) if not result_table.empty else 0.0,
                    float(result_table["defocused_area_fraction"].mean())
                    if not result_table.empty
                    else 0.0,
                ),
            )

    def record_fusion_run(
        self,
        parameter_values: dict[str, Any],
        input_folder: Path,
        output_folder: Path,
        result_table: pd.DataFrame,
    ) -> int:
        timestamp = now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO fusion_runs (
                    timestamp, input_folder, output_folder, number_of_series,
                    mean_fusion_confidence, mean_unresolved_patch_fraction
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    str(input_folder),
                    str(output_folder),
                    int(len(result_table)),
                    float(result_table["mean_fusion_confidence"].mean())
                    if not result_table.empty
                    else 0.0,
                    float(result_table["unresolved_patch_fraction"].mean())
                    if not result_table.empty
                    else 0.0,
                ),
            )
            run_id = int(cursor.lastrowid)
            conn.execute(
                """
                INSERT INTO fusion_parameters (fusion_run_id, parameter_values)
                VALUES (?, ?)
                """,
                (run_id, json.dumps(parameter_values, default=str, sort_keys=True)),
            )
            for _, row in result_table.iterrows():
                image_id = self._image_id(conn, row)
                conn.execute(
                    """
                    INSERT INTO fused_outputs (
                        fusion_run_id, image_id, num_z, image_height, image_width,
                        patch_size, patch_stride, number_of_patches,
                        mean_fusion_confidence, unresolved_patch_fraction,
                        selected_z_min, selected_z_max, selected_z_mean, selected_z_std,
                        fused_image_path, z_map_path, confidence_map_path, warning_flags,
                        created_at,
                        software_version, requested_algorithm, selected_algorithm,
                        selected_algorithm_status, algorithm_fallback_reason, fusion_mode,
                        auto_qc_status, auto_qc_reasons, focus_improvement_over_best_z
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                              ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        image_id,
                        int(row["num_z"]),
                        int(row["image_height"]),
                        int(row["image_width"]),
                        int(row["patch_size"]),
                        int(row["patch_stride"]),
                        int(row["num_patches"] if "num_patches" in row else row["number_of_patches"]),
                        float(row["mean_fusion_confidence"]),
                        float(row["unresolved_patch_fraction"]),
                        int(row["selected_z_min"]),
                        int(row["selected_z_max"]),
                        float(row["selected_z_mean"]),
                        float(row["selected_z_std"]),
                        str(row["fused_image_path"]),
                        str(row["z_map_path"]),
                        str(row["confidence_map_path"]),
                        str(row["warning_flags"] or ""),
                        timestamp,
                        str(row.get("software_version", "")),
                        str(row.get("requested_algorithm", "")),
                        str(row.get("selected_algorithm", "")),
                        str(row.get("selected_algorithm_status", "")),
                        str(row.get("algorithm_fallback_reason", "")),
                        str(row.get("fusion_mode", "")),
                        str(row.get("auto_qc_status", "")),
                        str(row.get("auto_qc_reasons", "")),
                        float(row["focus_improvement_over_best_z"])
                        if "focus_improvement_over_best_z" in row
                        and not pd.isna(row["focus_improvement_over_best_z"])
                        else None,
                    ),
                )
            return run_id

    def _image_id(self, conn: sqlite3.Connection, row: pd.Series) -> int:
        position = None if pd.isna(row.get("position_index")) else int(row["position_index"])
        cursor = conn.execute(
            """
            SELECT id FROM images
            WHERE file_path = ?
              AND channel = ?
              AND time_index = ?
              AND (position_index IS ? OR position_index = ?)
            """,
            (str(row["file_path"]), int(row["channel"]), int(row["time_index"]), position, position),
        )
        existing = cursor.fetchone()
        if existing is not None:
            return int(existing[0])
        conn.execute(
            """
            INSERT OR IGNORE INTO images (
                file_name, file_path, channel, time_index, position_index
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(row["file_name"]),
                str(row["file_path"]),
                int(row["channel"]),
                int(row["time_index"]),
                position,
            ),
        )
        cursor = conn.execute(
            """
            SELECT id FROM images
            WHERE file_path = ?
              AND channel = ?
              AND time_index = ?
              AND (position_index IS ? OR position_index = ?)
            """,
            (str(row["file_path"]), int(row["channel"]), int(row["time_index"]), position, position),
        )
        return int(cursor.fetchone()[0])


def effective_best_z(recommended_z: int, manual_best_z: int | None) -> int:
    """Return the manual z-plane override when present; otherwise the recommendation."""

    return recommended_z if manual_best_z is None else manual_best_z
