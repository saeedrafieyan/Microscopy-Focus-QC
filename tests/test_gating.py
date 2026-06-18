from __future__ import annotations

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.core.gating import do_no_harm_blend, local_sharpness
from chip_focus_qc.core.metrics import focus_improvement_over_best_z


def _checker(size=64) -> np.ndarray:
    y, x = np.indices((size, size))
    return ((x + y) % 2).astype(np.float32)


def test_gate_collapses_to_best_z_when_fused_is_blurrier() -> None:
    best_z = _checker()
    fused = np.full_like(best_z, 0.5)  # blurry / no detail
    conf = np.ones_like(best_z)
    gated, fraction = do_no_harm_blend(fused, best_z, conf, FocusQCConfig())
    assert fraction < 0.05
    assert float(np.mean(np.abs(gated - best_z))) < 1e-3


def test_gate_never_worse_than_best_z() -> None:
    best_z = _checker()
    fused = np.full_like(best_z, 0.5)
    gated, _ = do_no_harm_blend(fused, best_z, np.ones_like(best_z), FocusQCConfig())
    impr = focus_improvement_over_best_z(gated, best_z)["overall"]
    assert impr >= -1e-3  # cannot be worse than best-z


def test_gate_keeps_fused_where_sharper_and_confident() -> None:
    best_z = np.full((64, 64), 0.5, dtype=np.float32)  # flat
    fused = _checker()  # sharp
    conf = np.ones_like(best_z)
    gated, fraction = do_no_harm_blend(fused, best_z, conf, FocusQCConfig())
    assert fraction > 0.5
    assert float(np.mean(local_sharpness(gated))) > float(np.mean(local_sharpness(best_z)))


def test_gate_ignores_sharp_but_low_confidence_fusion() -> None:
    best_z = np.full((64, 64), 0.5, dtype=np.float32)
    fused = _checker()
    low_conf = np.zeros_like(best_z)  # below gate_min_confidence
    gated, fraction = do_no_harm_blend(fused, best_z, low_conf, FocusQCConfig())
    assert fraction < 0.05
    assert float(np.mean(np.abs(gated - best_z))) < 1e-3


def _quadrant_texture_stack(size=96) -> list[np.ndarray]:
    """4 planes; each has a different quadrant sharply textured (complementary focus)."""

    rng = np.random.default_rng(5)
    half = size // 2
    quadrants = [(0, half, 0, half), (0, half, half, size), (half, size, 0, half), (half, size, half, size)]
    planes = []
    for z in range(4):
        p = np.full((size, size), 0.4, dtype=np.float32)  # smooth base everywhere
        y0, y1, x0, x1 = quadrants[z]
        p[y0:y1, x0:x1] += rng.random((y1 - y0, x1 - x0), dtype=np.float32) * 0.5  # sharp cell-like texture
        planes.append(p)
    return planes


def test_pipeline_gate_does_not_worsen_roi_vs_ungated(tmp_path) -> None:
    from pathlib import Path

    from chip_focus_qc.nd2_io import PlaneSeries
    from chip_focus_qc.fusion_pipeline import analyze_fusion_series

    planes = _quadrant_texture_stack()

    def _row(gate: bool, out: str) -> dict:
        series = PlaneSeries(
            file_path=Path("g.nd2"), channel=0, time_index=0, position_index=None,
            extra_indices={}, z_indices=list(range(len(planes))), planes=list(planes), metadata={},
        )
        cfg = FocusQCConfig(mode="balanced", save_tiff=False, do_no_harm_gate=gate)
        return analyze_fusion_series(series, cfg, tmp_path / out).as_row()

    gated = _row(True, "gated")
    ungated = _row(False, "ungated")

    assert gated["do_no_harm_gate_used"] is True
    assert ungated["do_no_harm_gate_used"] is False
    # Do-no-harm guarantee: gated fusion is not worse than best-z in the ROI...
    assert gated["biological_roi_focus_improvement"] >= -0.02
    # ...while still capturing genuine complementary focus when it exists.
    assert gated["biological_roi_focus_improvement"] > 0.1
    assert gated["fusion_benefit_status"] in {"improved", "neutral"}
