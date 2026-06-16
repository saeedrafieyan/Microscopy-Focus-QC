from __future__ import annotations

import pandas as pd

from chip_focus_qc.schema import CSV_COLUMNS, FocusRecord


def test_output_table_schema() -> None:
    record = FocusRecord(
        file_name="example.nd2",
        file_path="/tmp/example.nd2",
        channel=0,
        time_index=0,
        position_index=None,
        best_z_global=2,
        best_z_center=3,
        center_focus_score=0.8,
        global_focus_score=0.7,
        defocused_area_fraction=0.1,
        z_consistency_score=0.9,
        signal_to_noise_proxy=12.0,
        image_height=512,
        image_width=768,
        patch_size=96,
        patch_rows=5,
        patch_cols=8,
        patches_per_plane=40,
        num_z=4,
        num_channels=1,
        num_timepoints=1,
        num_positions=1,
        total_patches_analyzed=160,
        recommended_for_downstream_analysis=True,
        warning_flags="",
    )
    table = pd.DataFrame([record.as_row()], columns=CSV_COLUMNS)

    assert list(table.columns) == CSV_COLUMNS
    assert bool(table.loc[0, "recommended_for_downstream_analysis"])
