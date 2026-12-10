"""Phase 4 (user feedback, Nov 2026): TIFF robustness, fluorescence max projection, composite
TIFF, Excel output, central-channel area for epsilon, hand-drawn areas, thickness of dim
myotubes, fast depth map on large images, session results window."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ndi = pytest.importorskip("scipy.ndimage")
pytest.importorskip("skimage")
tifffile = pytest.importorskip("tifffile")

from chip_focus_qc.analysis.chips import central_channel_box  # noqa: E402
from chip_focus_qc.analysis.pipeline import AnalysisSettings  # noqa: E402
from chip_focus_qc.analysis.thickness import measure_thickness  # noqa: E402
from chip_focus_qc.core import depth_edf as de  # noqa: E402
from chip_focus_qc.focus_images import (  # noqa: E402
    EXCEL_NAME, FOCUSED_DIR, load_summary, load_table, remeasure, run_focus_images, save_area,
)
from chip_focus_qc.tiff_io import iter_tiff_fields  # noqa: E402

from test_phase3_analysis import PX, three_chip_stack  # noqa: E402


# ----------------------------------------------------------------------------- TIFF input


def test_rgb_tiff_stack_is_read_as_z_planes(tmp_path):
    data = np.zeros((4, 64, 80, 3), np.uint8)
    p = tmp_path / "rgb_stack.tif"
    tifffile.imwrite(p, data, imagej=True, photometric="rgb")
    f = next(iter_tiff_fields(p))
    assert f.num_z == 4 and f.channel_names == ["Red", "Green", "Blue"]
    assert f.load_channel(1).shape == (4, 64, 80)


def test_degenerate_tiff_gives_a_clear_message(tmp_path):
    p = tmp_path / "line.tif"
    tifffile.imwrite(p, np.zeros((3, 1, 500), np.uint16), photometric="minisblack")
    with pytest.raises(ValueError, match="pixels|layout"):
        next(iter_tiff_fields(p))


# ----------------------------------------------------------------------------- fluorescence


def _fluor_stack(h=200, w=260):
    """A bright, smooth (texture-free) myotube in focus at plane 2; confocal-like dark
    out-of-focus planes. Depth-from-sharpness has no texture to lock onto inside it."""

    yy, xx = np.mgrid[0:h, 0:w]
    tube = ((np.abs(yy - h / 2) < 25) & (xx > 20) & (xx < w - 20)).astype(np.float32)
    rng = np.random.default_rng(0)
    planes = []
    for z in range(5):
        gain = [0.15, 0.4, 1.0, 0.4, 0.15][z]
        img = ndi.gaussian_filter(tube, 2 + 2 * abs(z - 2)) * 3000 * gain + 200
        planes.append(img + rng.normal(0, 20, img.shape))
    return np.clip(np.stack(planes), 0, 65535).astype(np.uint16)


def test_max_projection_has_no_holes_in_smooth_signal():
    st = _fluor_stack()
    r = de.max_projection(st, ops=de._NumpyOps())
    centre = r.image[90:110, 60:200]
    assert centre.min() > 0.9 * 3200  # every pixel of the tube keeps its in-focus brightness
    assert r.best_plane_index == 2


def test_fluorescence_uses_max_projection_and_composite_tiff(tmp_path):
    src = tmp_path / "two_fluor.tif"
    st = _fluor_stack()
    data = np.stack([st, st // 2], axis=1)  # Z, C, Y, X
    tifffile.imwrite(src, data, imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "unit": "um", "Labels": ["DAPI", "FITC"] * 5})
    table = run_focus_images([src], tmp_path, device="numpy")
    row = table.iloc[0]
    assert row["Result"].startswith("Max projection") and row["fluorescence_method"] == "max"
    comp = Path(row["composite_tif"])
    assert comp.exists()
    with tifffile.TiffFile(comp) as t:
        assert t.series[0].shape == (2, 200, 260)
        assert t.imagej_metadata.get("mode") == "composite"
    # The old method stays available.
    table = run_focus_images([src], tmp_path, device="numpy", fluorescence="edf")
    assert table.iloc[0]["Result"].startswith(("All-in-focus", "Best single plane"))


# ----------------------------------------------------------------------------- outputs


def test_excel_and_charts_are_written(tmp_path):
    src = tmp_path / "three_chips.tif"
    three_chip_stack(src)
    table = run_focus_images([src], tmp_path, device="numpy", analysis=AnalysisSettings(enabled=True, split_chips=True))
    out = tmp_path / FOCUSED_DIR
    xlsx = out / EXCEL_NAME
    assert xlsx.exists()
    import pandas as pd

    sheets = pd.read_excel(xlsx, sheet_name=None)
    assert {"Epsilon", "Thickness per chip", "Thickness all myotubes", "Directionality histograms"} <= set(sheets)
    eps = sheets["Epsilon"]
    assert len(eps) == 3 and eps["Epsilon"].dtype.kind == "f"  # numbers, not text
    hist = sheets["Directionality histograms"]
    assert len(hist) == 90 and sum("Amount" in c for c in hist.columns) == 3
    # CSV tables no longer clutter the main folder.
    assert not (out / "epsilon_summary.csv").exists()
    row = table.iloc[0]
    assert Path(row["directionality_png"]).exists() and Path(row["thickness_png"]).exists()
    assert (out / "Chips" / "three_chips_chip1_composite.tif").exists()
    # The exact Directionality input is saved, to compare with Fiji.
    assert list((out / "_details" / "directionality").glob("*_directionality_input.tif"))


def _dumbbell(h=500, w=1400):
    """Two round wells joined by a narrow channel (as in the chip photo)."""

    yy, xx = np.mgrid[0:h, 0:w]
    m = ((yy - 250) ** 2 + (xx - 250) ** 2 < 200 ** 2) | ((yy - 250) ** 2 + (xx - 1150) ** 2 < 200 ** 2)
    m |= (np.abs(yy - 250) < 60) & (xx > 250) & (xx < 1150)
    return m


def test_central_channel_is_found_in_dumbbell_chip():
    m = _dumbbell()
    rng = np.random.default_rng(0)
    img = m * 2000.0 + 300 + rng.normal(0, 30, m.shape)
    box = central_channel_box([("FITC", img.astype(np.float32))], PX)
    assert box is not None
    x0, y0, x1, y1 = box
    assert 430 <= x0 <= 650 and 750 <= x1 <= 970  # inside the channel, clear of the wells
    assert 170 <= y0 <= 205 and 295 <= y1 <= 330
    # A plain rectangle has no channel: the whole chip is used.
    rect = np.zeros((300, 900), np.float32)
    rect[50:250, 50:850] = 2000
    assert central_channel_box([("FITC", rect + 300)], PX) is None


def test_hand_drawn_area_is_used_when_measuring_again(tmp_path):
    src = tmp_path / "three_chips.tif"
    three_chip_stack(src)
    settings = AnalysisSettings(enabled=True, split_chips=True, expected_chips=3, thickness=False)
    run_focus_images([src], tmp_path, device="numpy", analysis=settings)
    eps = load_table(tmp_path, "epsilon_summary.csv")
    assert set(eps["Area"]) == {"whole chip"}  # rectangles: no central channel
    # Draw an area inside chip 2 (x 460..740 in the full image).
    save_area(tmp_path, "three_chips", [[500, 80, 700, 220]])
    rows = load_summary(tmp_path).to_dict("records")
    remeasure(tmp_path, rows, settings)
    eps = load_table(tmp_path, "epsilon_summary.csv")
    areas = dict(zip(eps["Chip"], eps["Area"]))
    assert areas["2"] == "drawn by hand" and areas["1"] == "whole chip"
    assert len(eps) == 3
    angle = float(eps[eps["Chip"] == "2"]["Preferred angle (deg)"].iloc[0])
    assert abs((angle - 35 + 90) % 180 - 90) < 5


# ----------------------------------------------------------------------------- thickness


def test_dim_myotubes_are_measured_next_to_bright_ones():
    h, w = 500, 1000
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w), np.float32)
    truth = [(100, 8.0, 1.0), (200, 14.0, 0.15), (300, 10.0, 0.6), (400, 20.0, 0.25)]
    for y0, wd, b in truth:
        img += b * (np.abs(yy - y0) * PX <= wd / 2) * ((xx > 50) & (xx < 950))
    img = ndi.gaussian_filter(img, 0.8 / PX) * 3000 + 400
    img += np.random.default_rng(2).normal(0, 25, img.shape)
    t = measure_thickness(img, PX)
    for y0, wd, _ in truth:
        segs = [s for s in t.segments if abs(s["y_px"] - y0) < 15]
        assert segs, f"myotube at y={y0} missed"
        long = max(segs, key=lambda s: s["length"])
        assert abs(long["thickness"] - wd) < 2.0
        assert long["length"] > 400


# ----------------------------------------------------------------------------- speed


def test_binned_depth_map_matches_full_resolution(monkeypatch):
    rng = np.random.default_rng(0)
    h, w = 600, 800
    tex = ndi.gaussian_filter(rng.random((h, w)).astype(np.float32), 1.5) * 4000 + 1000
    blur = ndi.gaussian_filter(tex, 4.0)
    xx = np.mgrid[0:h, 0:w][1]
    true_z = (2 + 1.8 * np.sin(xx / 200.0)).astype(np.float32)
    stack = np.stack([np.clip(1 - np.abs(true_z - z) / 1.5, 0, 1) * tex
                      + (1 - np.clip(1 - np.abs(true_z - z) / 1.5, 0, 1)) * blur for z in range(5)])
    full = de.depth_map_edf(stack, ops=de._NumpyOps())
    monkeypatch.setattr(de, "FAST_MAX_PIXELS", 100_000)
    fast = de.depth_map_edf(stack, ops=de._NumpyOps())
    assert fast.image.shape == full.image.shape
    assert float(np.abs(fast.depth - full.depth)[50:-50, 50:-50].mean()) < 0.2
    assert float(np.abs(fast.image - full.image).mean() / full.image.mean()) < 0.01


# ----------------------------------------------------------------------------- GUI


def test_window_shows_charts_and_session_results(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import chip_focus_qc.gui.app_settings as app_settings
    from chip_focus_qc.gui.qt_compat import QApplication

    src = tmp_path / "three_chips.tif"
    three_chip_stack(src)
    run_focus_images([src], tmp_path, device="numpy", analysis=AnalysisSettings(enabled=True, split_chips=True, expected_chips=3))
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", tmp_path / "settings.json")
    app_settings.save_settings({"dataset_root": str(tmp_path), "results_root": str(tmp_path)})

    from chip_focus_qc.gui.simple_window import DIRECTIONALITY_VIEW, THICKNESS_VIEW, SimpleWindow

    app = QApplication.instance() or QApplication([])
    w = SimpleWindow()
    w.measure_check.setChecked(True)
    w.file_list.setCurrentItem(w.file_list.item(0))
    views = {b.text(): b for b in w.channel_group.buttons()}
    for name in (DIRECTIONALITY_VIEW, THICKNESS_VIEW):
        views[name].setChecked(True)
        path, _ = w._image_path()
        assert path is not None and path.exists()
    assert w.draw_button.isVisibleTo(w) and w.fluor_combo.currentData() == "max"

    # Drawing an area stores it for this image (chip 2 of 3).
    w._area_drawn(500, 80, 700, 220)
    assert w._drawn_areas() == [[500, 80, 700, 220]]
    w._area_drawn(510, 90, 690, 210)  # same chip: replaces the previous area
    assert len(w._drawn_areas()) == 1
    w._area_drawn(100, 80, 300, 220)  # chip 1: added
    assert len(w._drawn_areas()) == 2

    w._session_files.add("three_chips.tif")
    w._open_results_window()
    rw = w._results_window
    assert rw.table.rowCount() == 3
    rw.table.selectRow(0)
    p, _ = rw._current_path()
    assert p is not None and p.exists()
    rw.close()
    w.close()
    app.processEvents()
