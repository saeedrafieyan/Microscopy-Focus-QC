from __future__ import annotations

import pandas as pd

from chip_focus_qc.labels import HumanLabel, LabelStore, effective_best_z


def test_sqlite_label_storage_and_export(tmp_path) -> None:
    store = LabelStore(tmp_path / "qc_labels.sqlite")
    store.save_human_label(
        HumanLabel(
            file_name="example.nd2",
            file_path="/data/example.nd2",
            channel=0,
            time_index=0,
            position_index=None,
            label="good_focus",
            accepted_recommended_z=True,
            manual_best_z=None,
            comments="Looks usable",
            rejected=False,
            approved_for_downstream_segmentation=True,
        )
    )

    table = store.export_labels(tmp_path)

    assert len(table) == 1
    assert table.loc[0, "label"] == "good_focus"
    assert (tmp_path / "human_labels.csv").exists()
    assert (tmp_path / "human_labels.parquet").exists()


def test_parameter_run_serialization(tmp_path) -> None:
    store = LabelStore(tmp_path / "qc_labels.sqlite")
    results = pd.DataFrame(
        [
            {
                "recommended_for_downstream_analysis": True,
                "center_focus_score": 0.8,
                "defocused_area_fraction": 0.1,
            },
            {
                "recommended_for_downstream_analysis": False,
                "center_focus_score": 0.2,
                "defocused_area_fraction": 0.5,
            },
        ]
    )

    store.record_parameter_run({"patch_size": 96}, tmp_path / "in", tmp_path / "out", results)

    assert (tmp_path / "qc_labels.sqlite").exists()


def test_sqlite_fused_output_storage(tmp_path) -> None:
    store = LabelStore(tmp_path / "labels" / "qc_labels.sqlite")
    table = pd.DataFrame(
        [
            {
                "file_name": "example.nd2",
                "file_path": "/data/example.nd2",
                "channel": 0,
                "time_index": 0,
                "position_index": None,
                "num_z": 3,
                "image_height": 64,
                "image_width": 64,
                "patch_size": 32,
                "patch_stride": 16,
                "number_of_patches": 9,
                "mean_fusion_confidence": 0.7,
                "unresolved_patch_fraction": 0.1,
                "selected_z_min": 0,
                "selected_z_max": 2,
                "selected_z_mean": 1.0,
                "selected_z_std": 0.5,
                "fused_image_path": "/out/fused.tif",
                "z_map_path": "/out/z.npy",
                "confidence_map_path": "/out/conf.npy",
                "warning_flags": "",
            }
        ]
    )

    run_id = store.record_fusion_run(
        {"patch_size": 32},
        tmp_path / "input",
        tmp_path / "output",
        table,
    )

    assert run_id == 1
    assert (tmp_path / "labels" / "qc_labels.sqlite").exists()


def test_manual_z_override() -> None:
    assert effective_best_z(3, None) == 3
    assert effective_best_z(3, 5) == 5
