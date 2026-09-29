from __future__ import annotations

from pathlib import Path

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.gating import gate_fusion
from chip_focus_qc.core.postprocessing import postprocess
from chip_focus_qc.fusion_pipeline import analyze_fusion_series
from chip_focus_qc.nd2_io import PlaneSeries


def _series(tmp_path, n=4, size=128) -> PlaneSeries:
    rng = np.random.default_rng(5)
    half = size // 2
    quad = [(0, half, 0, half), (0, half, half, size), (half, size, 0, half), (half, size, half, size)]
    planes = []
    for z in range(n):
        p = np.full((size, size), 0.4, dtype=np.float32)
        y0, y1, x0, x1 = quad[z % 4]
        p[y0:y1, x0:x1] += rng.random((y1 - y0, x1 - x0), dtype=np.float32) * 0.5
        planes.append(p)
    return PlaneSeries(
        file_path=tmp_path / "syn.nd2", channel=0, time_index=0, position_index=None,
        extra_indices={}, z_indices=list(range(n)), planes=planes, metadata={},
    )


def _row(tmp_path, out, **kw):
    return analyze_fusion_series(_series(tmp_path), FocusQCConfig(save_tiff=False, **kw), tmp_path / out).as_row()


def test_ungated_candidate_saved_when_requested(tmp_path):
    row = _row(tmp_path, "a", mode="balanced", save_ungated_candidate=True)
    p = Path(str(row["ungated_fusion_candidate_path"]))
    assert p.exists()


def test_gated_output_saved_separately_from_ungated(tmp_path):
    # save_tiff=True so the gated TIFF lands in fused_images/.
    row = analyze_fusion_series(
        _series(tmp_path), FocusQCConfig(save_tiff=True, mode="balanced", save_ungated_candidate=True),
        tmp_path / "b",
    ).as_row()
    gated = Path(str(row["gated_fused_image_path"]))
    ungated = Path(str(row["ungated_fusion_candidate_path"]))
    assert gated.exists() and ungated.exists()
    assert gated != ungated
    # Per-series layout: both live in the same series folder with distinct names.
    assert gated.parent == ungated.parent
    assert gated.name.startswith("fused")
    assert ungated.name.startswith("ungated_candidate")


def test_replacement_mask_and_improvement_heatmap_generated(tmp_path):
    row = _row(tmp_path, "c", mode="balanced")
    assert Path(str(row["replacement_mask_path"])).exists()
    assert Path(str(row["improvement_heatmap_path"])).exists()  # .npy
    assert Path(str(row["improvement_heatmap_path"])).with_suffix(".png").exists()


def test_disable_gate_flag_ships_ungated(tmp_path):
    row = _row(tmp_path, "d", mode="balanced", do_no_harm_gate=False)
    assert row["do_no_harm_gate_used"] is False
    assert row["recommended_output_type"] == "fused_image"
    assert float(row["fused_region_fraction"]) == 1.0


def test_postprocessing_saved_only_when_enabled(tmp_path):
    off = _row(tmp_path, "e_off", mode="balanced")
    assert off["postprocessing_used"] is False
    assert str(off["postprocessed_image_path"]) in ("", "nan")

    on = _row(tmp_path, "e_on", mode="balanced", enable_postprocessing=True, postprocess_method="classical")
    assert on["postprocessing_used"] is True
    pp = Path(str(on["postprocessed_image_path"]))
    assert pp.exists() and pp.name.startswith("postprocessed")


def test_postprocessing_does_not_overwrite_fusion_outputs(tmp_path):
    row = _row(tmp_path, "f", mode="balanced", save_ungated_candidate=True,
               enable_postprocessing=True, postprocess_method="classical")
    paths = {Path(str(row[k])) for k in
             ("gated_fused_image_path", "ungated_fusion_candidate_path", "postprocessed_image_path")}
    assert len(paths) == 3  # all distinct
    assert all(p.exists() for p in paths)


def test_gate_transparency_columns_present(tmp_path):
    row = _row(tmp_path, "g", mode="balanced")
    for col in ("accepted_patch_count", "rejected_patch_count", "accepted_patch_fraction",
                "mean_accepted_region_improvement", "mean_rejected_region_improvement",
                "gate_rejection_reason_summary"):
        assert col in row


def test_classical_postprocess_changes_image_but_plugins_disabled():
    img = np.random.default_rng(0).random((64, 64), dtype=np.float32)
    cfg = FocusQCConfig(enable_postprocessing=True, postprocess_method="classical")
    res = postprocess(img, cfg)
    assert res.image is not None and res.enabled
    assert float(np.mean(np.abs(res.image - img))) > 0.0
    assert res.warning  # carries the "derived output" warning

    for method in ("n2v_plugin", "care_plugin", "deconvolution_plugin"):
        cfg2 = FocusQCConfig(enable_postprocessing=True, postprocess_method=method)
        r = postprocess(img, cfg2)
        assert r.image is None and r.enabled is False and "not configured" in r.warning


def test_gate_fusion_reports_accepted_and_rejected():
    best = np.full((96, 96), 0.5, dtype=np.float32)
    y, x = np.indices((96, 96))
    fused = ((x + y) % 2).astype(np.float32)  # sharp everywhere
    gr = gate_fusion(fused, best, np.ones((96, 96), np.float32), FocusQCConfig())
    assert gr.replacement_mask.any()
    assert gr.accepted_patch_count >= 0 and gr.rejected_patch_count >= 0
    assert 0.0 <= gr.fused_region_fraction <= 1.0
