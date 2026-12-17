"""Phase 5 (Dec 2026): measuring already-focused PNG pictures, rotating an image before
measuring, chip splitting only when ticked, and a window that fits small laptop screens."""

from __future__ import annotations

import json

import numpy as np
import pytest

ndi = pytest.importorskip("scipy.ndimage")
pytest.importorskip("skimage")
tifffile = pytest.importorskip("tifffile")

from chip_focus_qc.analysis.pipeline import AnalysisSettings, inner_box, rotate_image  # noqa: E402
from chip_focus_qc.focus_images import (  # noqa: E402
    EPSILON_TABLE, FOCUSED_DIR, _save_png, load_rotations, load_summary, load_table, remeasure, run_focus_images,
    save_area, save_rotation,
)
from chip_focus_qc.picture_io import read_picture  # noqa: E402

from test_phase3_analysis import PX, three_chip_stack  # noqa: E402


def _myotube_picture(h=300, w=400, angle_deg=20.0, seed=0):
    """Dark background with bright parallel lines (fluorescence-like), values 0..1."""

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.deg2rad(angle_deg)
    u = -xx * np.sin(t) + yy * np.cos(t)
    img = 0.05 + 0.8 * (np.cos(2 * np.pi * u / 14.0) > 0.6)
    return np.clip(ndi.gaussian_filter(img, 1.2) + rng.normal(0, 0.02, (h, w)), 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------- pictures


def test_pictures_saved_by_the_program_remember_channel_and_pixel_size(tmp_path):
    from chip_focus_qc.channels import ChannelInfo

    img = _myotube_picture()
    _save_png(img, tmp_path / "x_FITC.png", 1.5, ("FITC", ChannelInfo(False, (0.0, 1.0, 0.0))))
    data, names, px, dtype, infos = read_picture(tmp_path / "x_FITC.png")
    assert names == ["FITC"] and px == pytest.approx(1.5) and dtype == "uint8"
    assert data.shape == (1, 1, 1, 300, 400) and not infos["FITC"].transmitted
    # The scale bar (bottom right) is removed before measuring.
    corner = data[0, 0, 0, 250:, 250:]
    assert (corner == 255).sum() == 0  # the white bar is gone (the picture itself stays below 255)
    from PIL import Image

    assert (np.asarray(Image.open(tmp_path / "x_FITC.png"))[250:, 250:] == 255).sum() > 50


def test_plain_pictures(tmp_path):
    from PIL import Image

    grey = (_myotube_picture() * 255).astype(np.uint8)
    Image.fromarray(grey).save(tmp_path / "plain.png")
    data, names, px, _, infos = read_picture(tmp_path / "plain.png")
    assert names == ["Picture"] and px is None and not infos["Picture"].transmitted  # dark background

    # Brightfield-like (bright background) -> transmitted.
    Image.fromarray(255 - grey // 3).save(tmp_path / "bf.png")
    assert read_picture(tmp_path / "bf.png")[4]["Picture"].transmitted

    # Pixel size from a TIFF with the same name next to it.
    tifffile.imwrite(tmp_path / "plain.tif", grey, imagej=True, resolution=(1 / 0.65, 1 / 0.65),
                     metadata={"unit": "um"})
    assert read_picture(tmp_path / "plain.png")[2] == pytest.approx(0.65, rel=1e-3)

    # Colour: split into colours, empty ones left out, blue = nuclei.
    rgb = np.zeros((120, 160, 3), np.uint8)
    rgb[..., 1] = grey[:120, :160]
    rgb[40:50, 40:50, 2] = 200
    Image.fromarray(rgb).save(tmp_path / "rgb.png")
    data, names, _, _, infos = read_picture(tmp_path / "rgb.png")
    assert names == ["Green", "Blue"] and infos["Blue"].nuclear and data.shape[2] == 2


def test_png_is_measured_like_the_original(tmp_path):
    img = _myotube_picture(angle_deg=30.0)
    _save_png(img, tmp_path / "tubes.png", 1.0)
    out = tmp_path / "out"
    table = run_focus_images([tmp_path / "tubes.png"], out, device="numpy",
                             analysis=AnalysisSettings(enabled=True, thickness=False, general=False))
    row = table.iloc[0]
    assert row["Result"].startswith("Single plane")
    eps = load_table(out, EPSILON_TABLE)
    assert len(eps) == 1 and eps.iloc[0]["Area"] == "whole image"
    assert abs(abs(float(eps.iloc[0]["Preferred angle (deg)"])) - 30.0) < 6.0
    # The pixel size travels on: the saved focused TIFF has it.
    tif = json.loads(row["channel_tifs"])["Picture"]
    with tifffile.TiffFile(tif) as t:
        from chip_focus_qc.tiff_io import _pixel_size_um

        assert _pixel_size_um(t, t.pages[0]) == pytest.approx(1.0, rel=1e-3)


def test_pixel_size_setting_for_pictures_without_one(tmp_path):
    from PIL import Image

    Image.fromarray((_myotube_picture() * 255).astype(np.uint8)).save(tmp_path / "plain.png")
    out = tmp_path / "out"
    table = run_focus_images([tmp_path / "plain.png"], out, device="numpy",
                             analysis=AnalysisSettings(enabled=True, orientation=False, general=False,
                                                       pixel_size_um=0.5))
    assert " um " in table.iloc[0]["Analysis"] or "um (" in table.iloc[0]["Analysis"]


# ----------------------------------------------------------------------------- rotation


def test_rotation_is_clockwise_and_keeps_the_size():
    img = np.zeros((101, 201), np.float32)
    img[50, 150] = 1000.0  # right of the centre (100, 50)
    r = rotate_image(img, 90)
    y, x = np.unravel_index(np.argmax(r), r.shape)
    assert r.shape == img.shape and abs(x - 100) <= 1 and abs(y - 100) <= 1  # moved down = clockwise
    assert rotate_image(img, 0) is img
    x0, y0, x1, y1 = inner_box(1080, 1280, 3)
    assert 0 < x0 < 60 and 0 < y0 < 60 and x1 < 1280 and y1 < 1080


def test_rotation_changes_the_preferred_angle_not_epsilon(tmp_path):
    img = _myotube_picture(h=320, w=320, angle_deg=20.0)
    _save_png(img, tmp_path / "tubes.png", 1.0)
    settings = AnalysisSettings(enabled=True, thickness=False, general=False)
    run_focus_images([tmp_path / "tubes.png"], tmp_path, device="numpy", analysis=settings)
    before = load_table(tmp_path, EPSILON_TABLE).iloc[0]
    save_rotation(tmp_path, "tubes", 10.0)
    assert load_rotations(tmp_path) == {"tubes": 10.0}
    rows = remeasure(tmp_path, load_summary(tmp_path).to_dict("records"), settings)
    after = load_table(tmp_path, EPSILON_TABLE).iloc[0]
    assert "rotated 10" in rows[0]["Analysis"] and float(after["Rotation (deg, clockwise)"]) == 10.0
    assert "inside the rotated picture" in after["Area"]
    turn = float(after["Preferred angle (deg)"]) - float(before["Preferred angle (deg)"])
    assert abs(abs(turn) - 10.0) < 3.0
    assert abs(float(after["Epsilon"]) - float(before["Epsilon"])) < 0.15
    save_rotation(tmp_path, "tubes", 0)
    assert load_rotations(tmp_path) == {}


# ----------------------------------------------------------------------------- chips only when ticked


def test_chips_are_split_only_when_asked(tmp_path):
    assert AnalysisSettings().split_chips is False
    src = tmp_path / "three_chips.tif"
    three_chip_stack(src)
    table = run_focus_images([src], tmp_path, device="numpy",
                             analysis=AnalysisSettings(enabled=True, thickness=False))
    assert "Chip 2" not in table.iloc[0]["Analysis"]
    assert not (tmp_path / FOCUSED_DIR / "Chips").exists()
    assert load_table(tmp_path, EPSILON_TABLE).iloc[0]["Area"] == "whole image"


def test_old_settings_switch_chip_splitting_off_once(tmp_path, monkeypatch):
    import chip_focus_qc.gui.app_settings as app_settings

    path = tmp_path / "settings.json"
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", path)
    path.write_text(json.dumps({"settings_version": "2", "detail": "standard",
                                "analysis": json.dumps({"enabled": True, "split_chips": True})}))
    s = app_settings.load_settings()
    assert json.loads(s["analysis"])["split_chips"] is False and s["detail"] == "standard"
    app_settings.save_settings({"analysis": json.dumps({"enabled": True, "split_chips": True})})
    assert json.loads(app_settings.load_settings()["analysis"])["split_chips"] is True  # the user's new choice


# ----------------------------------------------------------------------------- window


def test_window_fits_a_small_laptop_screen_and_rotates(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import chip_focus_qc.gui.app_settings as app_settings
    from chip_focus_qc.gui.qt_compat import QApplication

    img = _myotube_picture()
    _save_png(img, tmp_path / "tubes.png", 1.0)
    run_focus_images([tmp_path / "tubes.png"], tmp_path, device="numpy",
                     analysis=AnalysisSettings(enabled=True, thickness=False))
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", tmp_path / "settings.json")
    app_settings.save_settings({"dataset_root": str(tmp_path), "results_root": str(tmp_path),
                                "analysis": json.dumps({"enabled": True})})

    from chip_focus_qc.gui.simple_window import SimpleWindow

    app = QApplication.instance() or QApplication([])
    w = SimpleWindow()
    short = w.minimumSizeHint().width()
    # Long folder paths are cut off instead of making the window wider (it was 2330 px before).
    w.dataset_root = "C:/" + "very long folder name/" * 30
    w._update_folder_labels()
    assert w.minimumSizeHint().width() == short and short < 1300
    assert not w.split_check.isChecked() and not w.chips_combo.isEnabled()
    names = [w.file_list.item(i).data(0x0100) for i in range(w.file_list.count())]
    assert any(str(n).endswith("tubes.png") for n in names)
    w.file_list.setCurrentRow(0)
    save_area(tmp_path, "tubes", [[10, 10, 100, 100]])
    w._update_area_tools()
    assert w.rotate_spin.isVisibleTo(w)
    w.rotate_spin.setValue(4.5)
    assert load_rotations(tmp_path) == {"tubes": 4.5}
    assert w._drawn_areas() == []  # areas of the unturned image are removed
    assert w.viewer._pixmap_item.rotation() == pytest.approx(4.5)
    w.split_check.setChecked(True)
    assert w.analysis.split_chips and w.chips_combo.isEnabled()
    w.close()
    app.processEvents()


def test_pictures_can_also_be_saved_without_scale_bar(tmp_path):
    from PIL import Image

    from chip_focus_qc.focus_images import PLAIN_DIR

    _save_png(_myotube_picture(), tmp_path / "tubes.png", 1.0)
    out = tmp_path / "out"
    run_focus_images([tmp_path / "tubes.png"], out, device="numpy",
                     analysis=AnalysisSettings(enabled=True, orientation=False))
    assert not (out / FOCUSED_DIR / PLAIN_DIR).exists()  # off by default
    run_focus_images([tmp_path / "tubes.png"], out, device="numpy", plain_pictures=True,
                     analysis=AnalysisSettings(enabled=True, orientation=False))
    with_bar = np.asarray(Image.open(out / FOCUSED_DIR / "tubes_Picture.png"))
    plain = np.asarray(Image.open(out / FOCUSED_DIR / PLAIN_DIR / "tubes_Picture.png"))
    assert with_bar.shape == plain.shape
    diff = with_bar != plain
    ys, xs = np.nonzero(diff)
    assert diff.sum() > 50 and ys.min() > 200 and xs.min() > 200  # they differ only at the bar (bottom right)
    # The plain copy can be measured again too (it keeps pixel size and channel).
    assert read_picture(out / FOCUSED_DIR / PLAIN_DIR / "tubes_Picture.png")[1:3] == (["Picture"], 1.0)


# ----------------------------------------------------------------------------- scale bar correctness


@pytest.mark.parametrize("px_um, width", [(1.333415425561274, 2560), (3.342227804652868, 1280), (0.65, 2048),
                                          (0.1083, 512)])
def test_scale_bar_has_exactly_the_right_length(tmp_path, px_um, width):
    from PIL import Image

    from chip_focus_qc.scale_bar import nice_length_um

    _save_png(np.zeros((width * 3 // 4, width), np.float32), tmp_path / "bar.png", px_um)
    a = np.asarray(Image.open(tmp_path / "bar.png"))
    runs = []
    for row in a:
        d = np.diff(np.concatenate([[0], (row == 255).astype(int), [0]]))
        if (d == 1).any():
            runs.append(int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max()))
    length = nice_length_um(width * px_um)
    assert max(runs) == round(length / px_um)  # within half a pixel of the true length
    assert abs(max(runs) * px_um - length) <= px_um / 2


def test_tiff_pixel_size_sources(tmp_path):
    from chip_focus_qc.tiff_io import _pixel_size_um

    def px(path):
        with tifffile.TiffFile(path) as t:
            return _pixel_size_um(t, t.pages[0])

    img = np.zeros((32, 32), np.uint16)
    tifffile.imwrite(tmp_path / "a.tif", img, resolution=(72, 72), resolutionunit="INCH")
    assert px(tmp_path / "a.tif") is None  # image-editor 72 dpi is not a calibration
    tifffile.imwrite(tmp_path / "b.tif", img, resolution=(300, 300), resolutionunit="CENTIMETER")
    assert px(tmp_path / "b.tif") is None
    tifffile.imwrite(tmp_path / "c.tif", img, resolution=(1e4 / 0.65, 1e4 / 0.65), resolutionunit="CENTIMETER")
    assert px(tmp_path / "c.tif") == pytest.approx(0.65)
    tifffile.imwrite(tmp_path / "d.tif", img, imagej=True, resolution=(1 / 1.333, 1 / 1.333), metadata={"unit": "micron"})
    assert px(tmp_path / "d.tif") == pytest.approx(1.333)
    tifffile.imwrite(tmp_path / "e.ome.tif", img, metadata={"PhysicalSizeX": 0.325, "PhysicalSizeXUnit": "µm"})
    assert px(tmp_path / "e.ome.tif") == pytest.approx(0.325)
