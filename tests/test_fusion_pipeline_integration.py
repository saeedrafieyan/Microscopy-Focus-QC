from __future__ import annotations

import numpy as np
import pandas as pd

from chip_focus_qc import PROJECT_NAME, __version__
from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.fusion_algorithms import algorithm_metadata
from chip_focus_qc.fusion_pipeline import FUSION_COLUMNS, analyze_fusion_series
from chip_focus_qc.io.output_manifest import build_fusion_manifest
from chip_focus_qc.nd2_io import PlaneSeries
from chip_focus_qc.reports import (
    write_fusion_html_report,
    write_fusion_qc_calibration_report,
)


def _synthetic_series(tmp_path) -> PlaneSeries:
    rng = np.random.default_rng(3)
    planes = []
    for z in range(4):
        plane = rng.random((64, 64), dtype=np.float32) * 0.2
        # Put a sharp feature in a different location per plane.
        y = 8 + 12 * z
        plane[y : y + 8, 8:56] = 1.0
        planes.append(plane)
    return PlaneSeries(
        file_path=tmp_path / "synthetic.nd2",
        channel=0,
        time_index=0,
        position_index=None,
        extra_indices={},
        z_indices=list(range(4)),
        planes=planes,
        metadata={"source": "synthetic"},
    )


def test_analyze_fusion_series_records_traceability(tmp_path) -> None:
    series = _synthetic_series(tmp_path)
    config = FocusQCConfig(mode="balanced", save_tiff=False)
    record = analyze_fusion_series(series, config, tmp_path / "out")
    row = record.as_row()

    assert set(FUSION_COLUMNS).issubset(row.keys())
    assert row["software_version"] == __version__
    assert row["selected_algorithm"] == "patch"
    assert row["selected_algorithm_status"] == "stable"
    assert row["auto_qc_status"] in {"auto_pass", "auto_warn", "auto_fail"}
    assert row["auto_qc_reasons"]
    assert "biological_roi_focus_improvement" in row
    assert "global_focus_improvement_over_best_z" in row
    assert row["recommended_output_type"] in {"fused_image", "best_z_reference"}
    assert row["fusion_benefit_status"] in {"improved", "neutral", "worse", "not_applicable_single_z"}
    # Contact sheet and best-z reference were written.
    from pathlib import Path

    assert Path(str(row["contact_sheet_path"])).exists()
    assert Path(str(row["best_z_reference_path"])).exists()


def test_quality_mode_uses_real_pyramid_in_row(tmp_path) -> None:
    series = _synthetic_series(tmp_path)
    record = analyze_fusion_series(series, FocusQCConfig(mode="quality", save_tiff=False), tmp_path / "outq")
    row = record.as_row()
    assert row["requested_algorithm"] == "pyramid"
    assert row["selected_algorithm"] == "pyramid"
    assert row["selected_algorithm_status"] == "experimental"
    assert not row["algorithm_fallback_reason"]


def test_reports_and_manifest_carry_project_name(tmp_path) -> None:
    series = _synthetic_series(tmp_path)
    record = analyze_fusion_series(series, FocusQCConfig(mode="balanced", save_tiff=False), tmp_path / "out")
    table = pd.DataFrame([record.as_row()], columns=FUSION_COLUMNS)

    report = tmp_path / "reports" / "fusion_report.html"
    calibration = tmp_path / "reports" / "fusion_qc_calibration_report.html"
    write_fusion_html_report(table, report)
    write_fusion_qc_calibration_report(table, calibration)

    assert PROJECT_NAME in report.read_text(encoding="utf-8")
    assert PROJECT_NAME in calibration.read_text(encoding="utf-8")
    assert "auto_qc" in calibration.read_text(encoding="utf-8").lower()

    manifest = build_fusion_manifest(
        table=table,
        config={"mode": "balanced"},
        input_dir=tmp_path,
        output_dir=tmp_path / "out",
        fusion_scores_csv=tmp_path / "out" / "focus_scores" / "fusion_scores.csv",
        algorithm_specs=algorithm_metadata(),
    )
    assert manifest["project_name"] == PROJECT_NAME
    assert manifest["software_version"] == __version__
    assert manifest["algorithm_specs"]["pyramid"]["status"] == "experimental"
    assert manifest["algorithm_specs"]["deep_edof"]["status"] == "stub"
