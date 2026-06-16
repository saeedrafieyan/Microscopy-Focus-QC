from __future__ import annotations

from chip_focus_qc.outputs import OUTPUT_SUBFOLDERS, ensure_output_layout


def test_automatic_output_subfolder_creation(tmp_path) -> None:
    ensure_output_layout(tmp_path)

    for folder in OUTPUT_SUBFOLDERS:
        assert (tmp_path / folder).is_dir()
