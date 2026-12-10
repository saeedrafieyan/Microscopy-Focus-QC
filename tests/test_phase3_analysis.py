"""Phase 3: TIFF input, chip splitting, Directionality port, epsilon (CODF), thickness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ndi = pytest.importorskip("scipy.ndimage")
pytest.importorskip("skimage")

from chip_focus_qc.analysis.directionality import bin_centres, directionality  # noqa: E402
from chip_focus_qc.analysis.epsilon import codf_kernel, fit_epsilon  # noqa: E402
from chip_focus_qc.analysis.pipeline import AnalysisSettings, pick_analysis_channel  # noqa: E402
from chip_focus_qc.analysis.preprocess import PreprocessSettings, equalize, preprocess  # noqa: E402
from chip_focus_qc.analysis.thickness import measure_thickness  # noqa: E402
from chip_focus_qc.focus_images import FOCUSED_DIR, load_table, run_focus_images  # noqa: E402

PX = 0.74


def _lines(h, w, angle_deg, period=14, width_um=8.0, seed=0):
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.radians(angle_deg)
    u = (-np.sin(a) * xx - np.cos(a) * yy)
    d = np.abs((u % period) - period / 2) * PX
    return (d <= width_um / 2).astype(np.float32)


def three_chip_stack(path: Path, angles=(0, 35, -60), widths=(8.0, 11.0, 14.0)) -> None:
    """ImageJ hyperstack Z=5, C=3 (DAPI, FITC, DIASCOPIC) with three chips side by side."""

    import tifffile

    h, w = 300, 1200
    rng = np.random.default_rng(3)
    fitc = np.zeros((h, w), np.float32)
    region = np.zeros((h, w), bool)
    for k, (ang, wd) in enumerate(zip(angles, widths)):
        x0 = 60 + k * 400
        ys, xs = slice(40, 260), slice(x0, x0 + 280)
        fitc[ys, xs] = _lines(220, 280, ang, period=int(2.4 * wd / PX), width_um=wd, seed=k)
        region[ys, xs] = True
    dapi = (rng.random((h, w)) > 0.995) & region
    dapi = ndi.gaussian_filter(dapi.astype(np.float32), 2) * 40
    planes = []
    for z in range(5):
        blur = abs(z - 2) * 1.5 + 0.01  # sharpest at the middle plane
        f = ndi.gaussian_filter(fitc * 3000 + 300, blur) + rng.normal(0, 40, (h, w))
        dp = ndi.gaussian_filter(dapi * 3000 + 200, blur)
        bf = ndi.gaussian_filter(region * 400.0 + 2000, blur) + rng.normal(0, 30, (h, w))
        planes.append(np.stack([dp, f, bf]))
    data = np.clip(np.stack(planes), 0, 65535).astype(np.uint16)
    tifffile.imwrite(path, data, imagej=True, resolution=(1 / PX, 1 / PX),
                     metadata={"axes": "ZCYX", "unit": "um", "Labels": ["DAPI", "FITC", "DIASCOPIC"] * 5})


def test_epsilon_matches_marco_reference_shape():
    theta = bin_centres()
    y = 0.011 * codf_kernel(theta, 0.71, -4.45)
    fit = fit_epsilon(theta, y)
    assert abs(fit.epsilon - 0.71) < 1e-4 and abs(fit.preferred_angle_deg + 4.45) < 1e-2
    assert fit.r_squared > 0.9999


def test_epsilon_is_near_zero_for_flat_histogram():
    theta = bin_centres()
    rng = np.random.default_rng(0)
    y = np.full(theta.size, 1 / theta.size) * (1 + 0.05 * rng.standard_normal(theta.size))
    assert fit_epsilon(theta, y).epsilon < 0.08


@pytest.mark.parametrize("angle", [0, 30, -45, 70])
def test_directionality_finds_line_angle(angle):
    img = (_lines(400, 600, angle) * 3000 + 500).astype(np.uint16)
    d = directionality(preprocess(img, PreprocessSettings()))
    assert abs(d.histogram.sum() - 1) < 1e-9 and d.histogram.size == 90
    diff = (d.direction_deg - angle + 90) % 180 - 90
    assert abs(diff) < 2.5
    e = fit_epsilon(d.directions_deg, d.histogram)
    assert e.epsilon > 0.8


def test_equalize_matches_imagej_identity_on_flat_histogram():
    img = np.arange(256, dtype=np.uint8).reshape(16, 16)
    out = equalize(img)
    assert out[0, 0] == 0 and out[-1, -1] == 255 and np.all(np.diff(out.ravel().astype(int)) >= 0)


def test_thickness_of_known_tube():
    yy, xx = np.mgrid[0:600, 0:900]
    img = np.full((600, 900), 500.0)
    img[(np.abs(yy - 300.3) * PX <= 6.0) & (xx > 80) & (xx < 820)] += 3000  # 12 um wide
    img += np.random.default_rng(1).normal(0, 50, img.shape)
    t = measure_thickness(img, PX)
    longest = max(t.segments, key=lambda s: s["length"])
    assert abs(longest["thickness"] - 12.0) < 1.5 and t.summary()["unit"] == "um"


def test_myosin_channel_is_picked():
    assert pick_analysis_channel(["DAPI", "FITC", "DIASCOPIC"]) == "FITC"
    assert pick_analysis_channel(["Red", "Green", "Blue"]) == "Green"
    assert pick_analysis_channel(["DAPI", "DIASCOPIC"]) == "DAPI"


def test_three_chip_tiff_end_to_end(tmp_path):
    src = tmp_path / "three_chips.tif"
    three_chip_stack(src)
    settings = AnalysisSettings(enabled=True, split_chips=True, expected_chips=None)
    table = run_focus_images([src], tmp_path, device="numpy", analysis=settings)
    out = tmp_path / FOCUSED_DIR
    row = table.iloc[0]
    assert "Chip 3" in row["Analysis"] and row["Planes"] == "5"

    eps = load_table(tmp_path, "epsilon_summary.csv")
    assert list(eps["Chip"]) == ["1", "2", "3"] and set(eps["Channel"]) == {"FITC"}
    angles = [float(a) for a in eps["Preferred angle (deg)"]]
    for got, want in zip(angles, (0, 35, -60)):
        assert abs((got - want + 90) % 180 - 90) < 4
    assert all(float(e) > 0.6 for e in eps["Epsilon"])
    assert "Bandpass" in eps["Steps used"].iloc[0]

    for k in (1, 2, 3):
        for ch in ("DAPI", "FITC", "DIASCOPIC"):
            assert (out / "Chips" / f"three_chips_chip{k}_{ch}.tif").exists()

    thick = load_table(tmp_path, "myotube_thickness_summary.csv")
    means = [float(v) for v in thick["Mean thickness (um)"]]
    for got, want in zip(means, (8.0, 11.0, 14.0)):
        assert abs(got - want) < 2.5
    assert len(load_table(tmp_path, "myotube_thickness_all.csv")) >= 3

    # Re-running replaces this file's rows instead of duplicating them.
    run_focus_images([src], tmp_path, device="numpy", analysis=settings)
    assert len(load_table(tmp_path, "epsilon_summary.csv")) == 3


def test_expected_chip_count_is_respected(tmp_path):
    src = tmp_path / "chips.tif"
    three_chip_stack(src)
    settings = AnalysisSettings(enabled=True, split_chips=True, expected_chips=1, thickness=False)
    run_focus_images([src], tmp_path, device="numpy", analysis=settings)
    assert len(load_table(tmp_path, "epsilon_summary.csv")) == 1


def test_window_lists_tiffs_and_shows_measurements(tmp_path, monkeypatch):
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

    from chip_focus_qc.gui.simple_window import CHIPS_VIEW, SimpleWindow

    app = QApplication.instance() or QApplication([])
    w = SimpleWindow()
    names = [w.file_list.item(i).text() for i in range(w.file_list.count())]
    assert any("three_chips.tif" in n for n in names)
    w.file_list.setCurrentItem(w.file_list.item(0))
    assert "Measurements" in w.note_label.text() and "Chip 3" in w.note_label.text()
    chips = [b for b in w.channel_group.buttons() if b.text() == CHIPS_VIEW]
    assert chips
    chips[0].setChecked(True)
    path, _ = w._image_path()
    assert path is not None and path.exists()
    w.measure_check.setChecked(True)
    w.chips_combo.setCurrentIndex(w.chips_combo.findData(3))
    assert w.analysis.enabled and w.analysis.expected_chips == 3
    w.close()
    app.processEvents()


def test_cli_measure(tmp_path):
    from chip_focus_qc.cli import main

    src = tmp_path / "in"
    src.mkdir()
    three_chip_stack(src / "sample.tif")
    assert main(["focus", "--input", str(src), "--output", str(tmp_path / "out"), "--device", "numpy",
                 "--measure", "--chips", "3", "--no-thickness"]) == 0
    eps = load_table(tmp_path / "out", "epsilon_summary.csv")
    assert len(eps) == 3


def test_thickness_on_brightfield_is_optional(tmp_path):
    from chip_focus_qc.analysis.pipeline import analyze_image

    img = _lines(300, 300, 20, period=int(2.4 * 10 / PX), width_um=10, seed=1) * 3000 + 300
    rows = {}
    for on in (True, False):
        settings = AnalysisSettings(enabled=True, split_chips=False, orientation=False,
                                    thickness_brightfield=on)
        res = analyze_image(file_name="bf.tif", base=f"bf{on}", field_label="", channels=[("DIASCOPIC", img)],
                            pixel_size_um=PX, source_dtype="uint16", out_dir=tmp_path / str(on),
                            settings=settings)
        rows[on] = res["thickness_rows"]
    assert rows[True] and not rows[False]
    assert AnalysisSettings.from_dict({}).thickness_brightfield  # on by default


def test_nuclei_count_area_and_fusion_index():
    from chip_focus_qc.analysis.general import measure_general

    rng = np.random.default_rng(5)
    px = 1.0
    h = w = 400
    dapi = rng.normal(100, 8, (h, w)).astype(np.float32)
    myo = rng.normal(100, 8, (h, w)).astype(np.float32)
    myo[:, :200] += 900  # left half stained
    yy, xx = np.mgrid[0:h, 0:w]
    centres = [(y, x) for y in range(30, 380, 40) for x in range(30, 380, 40)]  # 9 x 9 = 81 nuclei
    for y, x in centres:
        dapi += 1500 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 3.5 ** 2))
    g = measure_general(("DAPI", dapi), ("Myosin", myo), px)
    row = g.row()
    assert abs(row["Nuclei"] - 81) <= 2
    assert abs(row["Positive area (%)"] - 50) < 3
    inside = sum(1 for _, x in centres if x < 200)
    assert abs(row["Fusion index (%)"] - 100 * inside / 81) < 4


def test_general_measurements_in_tables(tmp_path):
    src = tmp_path / "chips.tif"
    three_chip_stack(src)
    run_focus_images([src], tmp_path, device="numpy",
                     analysis=AnalysisSettings(enabled=True, split_chips=True, expected_chips=3, thickness=False))
    t = load_table(tmp_path, "nuclei_and_area.csv")
    assert len(t) == 3 and (t["Nuclei channel"] == "DAPI").all() and (t["Signal channel"] == "FITC").all()
    assert (t["Positive area (%)"].astype(float) > 0).all()
