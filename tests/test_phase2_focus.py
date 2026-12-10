"""Phase 2: depth-map EDF engine, simple focused-image outputs, simple GUI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from chip_focus_qc.core.depth_edf import EDFResult, _NumpyOps, depth_map_edf, select_backend
from chip_focus_qc.focus_images import (
    FOCUSED_DIR,
    channel_color,
    judge,
    load_summary,
    make_composite,
    run_focus_images,
)
from chip_focus_qc.nd2_io import ND2Field, is_already_focused

ndi = pytest.importorskip("scipy.ndimage")


def _two_depth_stack(seed: int = 0) -> np.ndarray:
    """5 planes: left half sharp in plane 1, right half sharp in plane 3, others blurred."""

    rng = np.random.default_rng(seed)
    tex = ndi.gaussian_filter(rng.random((96, 128)).astype(np.float32), 1.0) * 4000 + 1000
    blur = ndi.gaussian_filter(tex, 3.0)
    far = ndi.gaussian_filter(tex, 5.0)
    p1, p3 = blur.copy(), blur.copy()
    p1[:, :64] = tex[:, :64]
    p3[:, 64:] = tex[:, 64:]
    return np.stack([far, p1, blur, p3, far]).astype(np.float32)


def _grad_energy(img: np.ndarray, sl) -> float:
    gy, gx = np.gradient(ndi.gaussian_filter(img, 1.0))
    return float(np.mean((gy * gy + gx * gx)[sl]))


def test_edf_takes_each_region_from_its_sharp_plane():
    stack = _two_depth_stack()
    r = depth_map_edf(stack, ops=_NumpyOps())
    left, right = (slice(10, -10), slice(10, 50)), (slice(10, -10), slice(78, -10))
    assert _grad_energy(r.image, left) > 0.8 * _grad_energy(stack[1], left)
    assert _grad_energy(r.image, right) > 0.8 * _grad_energy(stack[3], right)
    assert r.sharpness_gain > 0.2
    assert abs(np.mean(r.depth[left]) - 1) < 0.5 and abs(np.mean(r.depth[right]) - 3) < 0.5


def test_edf_preserves_raw_intensity_units():
    stack = _two_depth_stack()
    r = depth_map_edf(stack, ops=_NumpyOps())
    assert r.image.min() >= stack.min() - 1e-3 and r.image.max() <= stack.max() + 1e-3
    flat = np.full((4, 40, 40), 1234.0, dtype=np.float32)
    assert np.allclose(depth_map_edf(flat, ops=_NumpyOps()).image, 1234.0, atol=1e-2)


def test_single_plane_is_passed_through():
    plane = _two_depth_stack()[:1]
    r = depth_map_edf(plane, ops=_NumpyOps())
    assert np.array_equal(r.image, plane[0])
    assert judge(r, 1).quality == "Single plane"


def test_torch_and_scipy_backends_agree():
    pytest.importorskip("torch")
    stack = _two_depth_stack(1)
    a = depth_map_edf(stack, ops=_NumpyOps()).image
    b = depth_map_edf(stack, ops=select_backend("cpu")).image
    assert float(np.mean(np.abs(a - b))) / float(np.mean(a)) < 0.01


def _result(gain: float, edge: float = 0.0, conf: float = 0.5) -> EDFResult:
    z = np.zeros((2, 2), np.float32)
    return EDFResult(z, z, z, 0, z, z.astype(bool), 1.0 + gain, 1.0, edge, conf, "numpy", 0.0)


def test_verdicts_are_plain_and_honest():
    assert judge(_result(0.4), 10).quality == "Good"
    v = judge(_result(-0.3), 10)
    assert v.quality == "Check" and not v.use_edf and "single plane" in v.note
    slightly = judge(_result(-0.05), 10)
    assert slightly.quality == "Good" and not slightly.use_edf
    assert judge(_result(0.4, edge=0.6), 10).quality == "Check"
    assert judge(_result(0.4, edge=0.6), 3).quality == "Good"  # 3 planes: edge check not meaningful
    flat = judge(_result(0.4, conf=0.05), 10)  # planes look alike: flat sample, never "blurry"
    assert flat.quality == "Good" and not flat.use_edf


def test_nikon_focused_files_are_detected():
    assert is_already_focused(Path("PBS_1_10X_Myosin_DAPI_z-stack - Focused EDF Document.nd2"))
    assert is_already_focused(Path("PBS_1_10X_Z-STACK_ND_0.4_.nd2 - FocusedDoc.nd2"))
    assert is_already_focused(Path("PBS_2_10X_Z-STACK_ND_0.5 focused.nd2"))
    assert not is_already_focused(Path("PBS_1_10X_DAPI_z-stack_.nd2"))
    assert not is_already_focused(Path("sample_unfocused.nd2"))


def test_channel_colours_myosin_green_dapi_blue():
    assert channel_color("DAPI")[2] == 1.0
    assert channel_color("FITC") == (0.0, 1.0, 0.0)
    assert channel_color("DIASCOPIC") is None
    rgb = make_composite([("DAPI", np.ones((4, 4)), (0.0, 1.0)), ("FITC", np.zeros((4, 4)), (0.0, 1.0))])
    assert rgb[..., 2].mean() == 1.0 and rgb[..., 1].mean() < 0.5


def _fake_field(path: Path, stacks: dict[str, np.ndarray]) -> ND2Field:
    names = list(stacks)
    return ND2Field(
        file_path=path, time_index=0, position_index=None, extra_indices={}, channel_names=names,
        num_z=next(iter(stacks.values())).shape[0], pixel_size_um=0.74, source_dtype="uint16",
        multi_time=False, multi_position=False, _loader=lambda c: stacks[names[c]],
    )


def test_run_focus_images_writes_simple_outputs(tmp_path, monkeypatch):
    import chip_focus_qc.focus_images as fi

    good = tmp_path / "chip_A.nd2"
    broken = tmp_path / "chip_B.nd2"
    nikon = tmp_path / "chip_A - Focused EDF Document.nd2"
    stacks = {"DAPI": _two_depth_stack(2), "FITC": _two_depth_stack(3)}

    def fake_iter(path):
        if Path(path) == broken:
            raise OSError("bad chunk map")
        yield _fake_field(Path(path), stacks)

    monkeypatch.setattr(fi, "iter_nd2_fields", fake_iter)
    seen = []
    table = run_focus_images([good, broken, nikon], tmp_path, device="numpy",
                             on_file_done=lambda rows, name, i, n: seen.append((name, i, n)))
    out = tmp_path / FOCUSED_DIR
    assert [s[0] for s in seen] == ["chip_A.nd2", "chip_B.nd2"]  # Nikon file skipped
    import tifffile

    tif = tifffile.imread(out / "chip_A_FITC.tif")
    assert tif.dtype == np.uint16 and tif.max() > 1000
    assert (out / "chip_A_DAPI.png").exists() and (out / "chip_A_composite.png").exists()
    row = table[table["File"] == "chip_A.nd2"].iloc[0]
    assert row["Quality"] == "Good"
    assert Path(json.loads(row["best_plane_pngs"])["FITC"]).exists()
    assert table[table["File"] == "chip_B.nd2"].iloc[0]["Result"] == "Could not read file"

    # Re-processing one file replaces its rows and keeps the others.
    run_focus_images([good], tmp_path, device="numpy")
    again = load_summary(tmp_path)
    assert sorted(again["File"]) == ["chip_A.nd2", "chip_B.nd2"]


def test_simple_window_shows_results(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import chip_focus_qc.focus_images as fi
    import chip_focus_qc.gui.app_settings as settings
    from chip_focus_qc.gui.qt_compat import QApplication, Qt

    good = tmp_path / "chip_A.nd2"
    good.write_bytes(b"")
    (tmp_path / "chip_A - FocusedDoc.nd2").write_bytes(b"")
    monkeypatch.setattr(fi, "iter_nd2_fields", lambda p: iter([_fake_field(Path(p), {"FITC": _two_depth_stack()})]))
    run_focus_images([good], tmp_path, device="numpy")
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    settings.save_settings({"dataset_root": str(tmp_path), "results_root": str(tmp_path)})

    from chip_focus_qc.gui.simple_window import SimpleWindow

    app = QApplication.instance() or QApplication([])
    w = SimpleWindow()
    assert w.file_list.count() == 2
    nikon = [w.file_list.item(i) for i in range(2) if "Nikon" in w.file_list.item(i).text()][0]
    # Nikon-focused files are greyed out and never part of "process all"; they can be
    # ticked explicitly to be measured.
    assert nikon.foreground().color().name() == "#8c959f"
    assert nikon.data(Qt.ItemDataRole.UserRole) not in w._processable_files()
    item = [w.file_list.item(i) for i in range(2) if w.file_list.item(i) is not nikon][0]
    w.file_list.setCurrentItem(item)
    assert "Good" in w.quality_badge.text()
    assert [b.text() for b in w.channel_group.buttons()] == ["FITC"]
    w.before_button.setChecked(True)
    path, caption = w._image_path()
    assert path.exists() and "best_plane" in path.name
    w._save_feedback("good")
    assert (tmp_path / FOCUSED_DIR / "feedback.csv").exists()
    w.close()
    app.processEvents()


def test_positions_are_labelled_one_based(tmp_path, monkeypatch):
    import chip_focus_qc.focus_images as fi

    path = tmp_path / "multi.nd2"

    def fake_iter(p):
        for pos in range(3):
            f = _fake_field(Path(p), {"DIASCOPIC": _two_depth_stack(pos)})
            f.position_index, f.multi_position, f.num_positions = pos, True, 3
            yield f

    monkeypatch.setattr(fi, "iter_nd2_fields", fake_iter)
    table = run_focus_images([path], tmp_path, device="numpy")
    assert list(table["Field"]) == ["Position 1 of 3", "Position 2 of 3", "Position 3 of 3"]
    assert (tmp_path / FOCUSED_DIR / "multi_Pos2_DIASCOPIC.tif").exists()



def test_file_metadata_wins_over_the_channel_name():
    from chip_focus_qc.analysis.pipeline import nuclear_channel, pick_analysis_channel
    from chip_focus_qc.channels import ChannelInfo

    # Maede's files: TRITC shown in green; Masha's: "TRTC" (typo) is fluorescence, orange in NIS.
    infos = {"TRITC_Cicero_SB": ChannelInfo(False, (0.0, 1.0, 0.0), False, 561, 595, "file"),
             "DAPI_Cicero_SB1": ChannelInfo(False, (0.07, 0.04, 1.0), True, 365, 438, "file"),
             "Odd name": ChannelInfo(True, None, False, source="file")}
    assert channel_color("TRITC_Cicero_SB") == (1.0, 0.0, 0.0)  # name only
    assert channel_color("TRITC_Cicero_SB", infos) == (0.0, 1.0, 0.0)
    rgb = make_composite([("TRITC_Cicero_SB", np.ones((4, 4)), (0.0, 1.0))], infos)
    assert rgb[0, 0, 1] == 1.0 and rgb[0, 0, 0] == 0.0
    assert channel_color("Odd name", infos) is None
    names = ["DAPI_Cicero_SB1", "TRITC_Cicero_SB"]
    assert pick_analysis_channel(names, "auto", infos) == "TRITC_Cicero_SB"
    assert nuclear_channel(names, infos) == "DAPI_Cicero_SB1"
    assert channel_color("TRTC_SD_Chips") == (1.0, 0.0, 0.0)  # typo understood even without metadata


def test_tiff_channel_metadata(tmp_path):
    import tifffile

    from chip_focus_qc.tiff_io import iter_tiff_fields

    data = np.zeros((3, 64, 64), np.uint16)
    ramp = np.arange(256, dtype=np.uint8)
    luts = [np.stack([ramp * 0, ramp * 0, ramp]), np.stack([ramp, ramp * 0, ramp * 0]), np.stack([ramp] * 3)]
    p = tmp_path / "ij.tif"
    tifffile.imwrite(p, data, imagej=True, metadata={"axes": "CYX", "mode": "composite", "LUTs": luts,
                                                     "Labels": ["C1", "C2", "C3"]})
    info = next(iter_tiff_fields(p)).channel_info
    assert info["C1"].color == (0.0, 0.0, 1.0) and info["C2"].color == (1.0, 0.0, 0.0)
    assert info["C3"].transmitted and not info["C1"].transmitted

    p = tmp_path / "ome.ome.tif"
    tifffile.imwrite(p, data, photometric="minisblack", metadata={"axes": "CYX", "Channel": {"Name": ["Nuclei", "Myo", "Trans"]}})
    xml = tifffile.TiffFile(p).ome_metadata
    for name, extra in (("Nuclei", 'ExcitationWavelength="405" EmissionWavelength="450" IlluminationType="Epifluorescence"'),
                        ("Myo", 'EmissionWavelength="520" IlluminationType="Epifluorescence" Color="16711935"'),
                        ("Trans", 'IlluminationType="Transmitted"')):
        xml = xml.replace(f'Name="{name}"', f'Name="{name}" {extra}')
    tifffile.imwrite(p, data, photometric="minisblack", description=xml.encode(), metadata=None)
    info = next(iter_tiff_fields(p)).channel_info
    assert info["Nuclei"].nuclear and not info["Myo"].nuclear and info["Trans"].transmitted
    assert info["Myo"].color == (0.0, 1.0, 0.0)


def test_scale_bar_on_pictures(tmp_path):
    from PIL import Image

    from chip_focus_qc.focus_images import _save_png
    from chip_focus_qc.scale_bar import label_for, nice_length_um

    assert nice_length_um(2000.0) == 200.0       # 18% of 2000 µm = 360 -> 200
    assert nice_length_um(600.0) == 100.0
    assert label_for(2000.0) == "2 mm" and label_for(50.0) == "50 \u00b5m"

    img = np.zeros((400, 600), dtype=np.float32)
    _save_png(img, tmp_path / "bar.png", 1.0)
    _save_png(img, tmp_path / "plain.png", None)
    bar = np.asarray(Image.open(tmp_path / "bar.png"))
    plain = np.asarray(Image.open(tmp_path / "plain.png"))
    assert plain.max() == 0
    # 600 µm wide -> 100 µm bar = 100 white pixels, bottom-right.
    row = bar[400 - 14]
    assert (row == 255).sum() >= 95 and np.flatnonzero(row == 255).min() > 300
