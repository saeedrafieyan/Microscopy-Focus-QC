from __future__ import annotations

from chip_focus_qc.gui.models import infer_review_paths


def test_gui_path_inference_from_output_folder(tmp_path) -> None:
    paths = infer_review_paths(tmp_path / "pictures", tmp_path / "outputs")

    assert paths.input_dir == tmp_path / "pictures"
    assert paths.focus_scores_csv == tmp_path / "outputs" / "focus_scores" / "fusion_scores.csv"
    assert paths.metadata_dir == tmp_path / "outputs" / "metadata"
    assert paths.previews_dir == tmp_path / "outputs" / "previews"
