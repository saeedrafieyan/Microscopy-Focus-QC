"""Simple "make focused images" workflow for non-technical users.

One call turns ND2 z-stacks into ready-to-use all-in-focus images:

    <output>/Focused images/<file>_<channel>.tif   16-bit, original intensity values
    <output>/Focused images/<file>_<channel>.png   8-bit display image
    <output>/Focused images/<file>_composite.png   colour merge (multi-channel files)
    <output>/Focused images/<file>_composite.tif   fluorescence channels as an ImageJ composite
    <output>/Focused images/summary.csv            one plain-language row per image
    <output>/Focused images/Measurements.xlsx       epsilon, thickness, histograms (when measured)
    <output>/Focused images/_details/...            best single plane + depth map (for comparison)

Each image gets a plain quality verdict (Good / Check / Single plane) and a
one-sentence note that explains it.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from chip_focus_qc import __version__
from chip_focus_qc.channels import info_for, infos_from_json, infos_to_json
from chip_focus_qc.core.depth_edf import EDFResult, depth_map_edf, max_projection, select_backend
from chip_focus_qc.nd2_io import ND2Field, is_already_focused, iter_nd2_fields  # noqa: F401

LOGGER = logging.getLogger(__name__)

FOCUSED_DIR = "Focused images"
DETAILS_DIR = "_details"
SUMMARY_NAME = "summary.csv"

DETAIL_LEVELS = {"maximum": "Maximum detail (recommended)", "standard": "Standard (a little faster)"}
DEFAULT_DETAIL = "maximum"

#: How fluorescence channels are combined. Brightfield always uses the depth map.
FLUORESCENCE_METHODS = {
    "max": "Brightest plane per pixel (max projection, recommended)",
    "edf": "Sharpest plane per pixel (like brightfield)",
}

#: Quality thresholds (calibrated on the newpics validation set, 41 files).
MIN_GAIN_TO_COMBINE = 0.0  # combined image must be sharper than the best single plane
CLEARLY_WORSE_GAIN = -0.10  # below this, combining clearly failed: ask the user to check
FLAT_CONFIDENCE = 0.15  # focus barely changes across planes: the sample is flat in this range
EDGE_DEPTH_CHECK = 0.45  # tissue share sharpest at the first/last plane (chip walls add ~0.3)
MIN_PLANES_FOR_EDGE_CHECK = 5  # with 3-4 planes most pixels are trivially at an end plane

SUMMARY_COLUMNS = [
    "File", "Field", "Channels", "Planes", "Result", "Quality", "Note",
    "sharpness_gain", "edge_fraction", "confidence", "backend", "seconds",
    "composite_png", "channel_pngs", "channel_tifs", "best_plane_pngs",
    "best_plane_composite_png", "depth_pngs", "file_path", "software_version",
    "Analysis", "chips_overlay_png", "chip_files", "composite_tif", "fluorescence_method",
    "directionality_png", "thickness_png", "image_base", "channel_info", "general_png",
]

#: Analysis tables (one row per chip / per myotube), merged across runs by file name.
#: Kept as CSV under _details/tables; the user-facing file is Measurements.xlsx.
EPSILON_TABLE = "epsilon_summary.csv"
THICKNESS_TABLE = "myotube_thickness_summary.csv"
THICKNESS_ALL_TABLE = "myotube_thickness_all.csv"
HISTOGRAM_TABLE = "directionality_histograms.csv"
GENERAL_TABLE = "nuclei_and_area.csv"
TABLES_DIR = "tables"
EXCEL_NAME = "Measurements.xlsx"
EXCEL_SHEETS = [  # (sheet name, table)
    ("Nuclei and area", GENERAL_TABLE),
    ("Epsilon", EPSILON_TABLE),
    ("Thickness per chip", THICKNESS_TABLE),
    ("Thickness all myotubes", THICKNESS_ALL_TABLE),
    ("Directionality histograms", HISTOGRAM_TABLE),
]

QUALITY_ORDER = {"Could not read": 3, "Check": 2, "Good": 1, "Single plane": 0}


# --------------------------------------------------------------------------- colours


def channel_color(name: str, infos: dict | None = None) -> tuple[float, float, float] | None:
    """RGB colour for a channel in composites; None = grey (transmitted light).
    ``infos``: what the file says about its channels (see ``chip_focus_qc.channels``);
    without it, or for channels it does not know, the name is used."""

    from chip_focus_qc.channels import info_for

    return info_for(name, infos).color


def is_transmitted(name: str, infos: dict | None = None) -> bool:
    """Brightfield / phase / DIC: shown in grey and focused with the depth-map method."""

    from chip_focus_qc.channels import info_for

    return info_for(name, infos).transmitted


def image_padding(image: np.ndarray) -> np.ndarray | None:
    """Pixels outside the recorded area (exactly the minimum value, e.g. 0 where a stitched or
    cropped image was padded), or None when there is no such area."""

    from scipy import ndimage

    pad = image == image.min()
    if not 0.002 < float(pad.mean()) < 0.95:
        return None
    # Solid blocks touching the border only; scattered dark pixels in a dim image are not padding.
    pad = ndimage.binary_opening(pad, structure=np.ones((5, 5), bool))
    lab, n = ndimage.label(pad)
    if n == 0:
        return None
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    pad = np.isin(lab, border[border > 0])
    return pad if 0.002 < float(pad.mean()) < 0.95 else None


def _display_range(image: np.ndarray, transmitted: bool) -> tuple[float, float]:
    sub = image[:: max(1, image.shape[0] // 1024), :: max(1, image.shape[1] // 1024)]
    pad = image_padding(sub)
    if pad is not None:  # black padding must not set the black level
        sub = sub[~pad]
    lo, hi = np.percentile(sub, (0.5, 99.5) if transmitted else (0.5, 99.8))
    return float(lo), float(max(hi, lo + 1e-6))


def _to_unit(image: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((image.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)


def make_composite(channels: list[tuple[str, np.ndarray, tuple[float, float]]],
                   infos: dict | None = None) -> np.ndarray:
    """Additive colour merge; transmitted-light channels form a dimmed grey base.
    ``infos``: channel metadata from the file (see ``channel_color``)."""

    h, w = channels[0][1].shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    has_fluor = any(channel_color(n, infos) is not None for n, _, _ in channels)
    for name, image, (lo, hi) in channels:
        unit = _to_unit(image, lo, hi)
        color = channel_color(name, infos)
        if color is None:
            rgb += unit[..., None] * (0.6 if has_fluor else 1.0)
        else:
            rgb += unit[..., None] * np.asarray(color, dtype=np.float32)
    return np.clip(rgb, 0.0, 1.0)


# --------------------------------------------------------------------------- saving


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", text).strip("_") or "image"


#: sub-folder for copies of the pictures without a scale bar (option "also without scale bar")
PLAIN_DIR = "Without scale bar"


def _save_png(unit_or_rgb: np.ndarray, path: Path, pixel_size_um: float | None = None,
              channel: tuple[str, object] | None = None, also_plain: bool = False) -> None:
    """Save a 0..1 picture. With ``pixel_size_um`` a scale bar is drawn (PNG only; TIFFs stay data).
    The pixel size, the bar's position and (``channel`` = (name, ChannelInfo)) the channel are stored
    in the PNG, so the picture can be measured again later (see picture_io). ``also_plain``: also
    save a copy without the bar in the sub-folder ``PLAIN_DIR``."""

    from PIL import Image, PngImagePlugin

    from chip_focus_qc.picture_io import KEY_CHANNEL, KEY_PIXEL, KEY_SCALE_BAR
    from chip_focus_qc.scale_bar import draw_scale_bar

    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray((np.clip(unit_or_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    meta = PngImagePlugin.PngInfo()
    if pixel_size_um:
        meta.add_text(KEY_PIXEL, repr(float(pixel_size_um)))
    if channel is not None:
        name, info = channel
        meta.add_text(KEY_CHANNEL, json.dumps({"name": name, "info": info.as_dict() if info else None}))
    if also_plain:
        plain = path.parent / PLAIN_DIR / path.name
        plain.parent.mkdir(parents=True, exist_ok=True)
        img.save(plain, compress_level=1, pnginfo=meta)
    box = draw_scale_bar(img, pixel_size_um)
    if box:
        meta.add_text(KEY_SCALE_BAR, json.dumps([int(v) for v in box]))
    # compress_level=1: ~5x faster than the default with slightly larger files.
    img.save(path, compress_level=1, pnginfo=meta)


def _save_tiff(image: np.ndarray, path: Path, source_dtype: str, pixel_size_um: float | None) -> None:
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    if source_dtype.startswith("uint"):
        info = np.iinfo(np.dtype(source_dtype))
        data = np.clip(np.rint(image), info.min, info.max).astype(source_dtype)
    else:
        data = image.astype(np.float32)
    kwargs = {}
    if pixel_size_um:
        kwargs = {"resolution": (1.0 / pixel_size_um, 1.0 / pixel_size_um), "metadata": {"unit": "um"}}
    tifffile.imwrite(path, data, imagej=data.dtype != np.float64, **kwargs)


def _lut(color: tuple[float, float, float] | None) -> np.ndarray:
    ramp = np.arange(256, dtype=np.float32)
    c = (1.0, 1.0, 1.0) if color is None else color
    return np.stack([np.rint(ramp * k) for k in c]).astype(np.uint8)


def save_composite_tiff(channels: list[tuple[str, np.ndarray]], path: Path, source_dtype: str,
                        pixel_size_um: float | None, infos: dict | None = None) -> bool:
    """Fluorescence channels as one ImageJ multi-channel composite (opens in Fiji in colour,
    like Image > Color > Merge Channels). Values are unchanged; brightfield is left out.
    Returns False when there is nothing to merge."""

    import tifffile

    fluor = [(n, img) for n, img in channels if not is_transmitted(n, infos)]
    if not fluor or len(channels) < 2:
        return False
    dtype = source_dtype if source_dtype in ("uint8", "uint16") else "uint16"
    info = np.iinfo(np.dtype(dtype))
    data = np.stack([np.clip(np.rint(img), info.min, info.max).astype(dtype) for _, img in fluor])
    ranges: list[float] = []
    for _, img in fluor:
        ranges += list(_display_range(img, False))
    meta = {"axes": "CYX", "mode": "composite", "Labels": [n for n, _ in fluor],
            "LUTs": [_lut(channel_color(n, infos)) for n, _ in fluor], "Ranges": tuple(ranges)}
    kwargs = {}
    if pixel_size_um:
        kwargs["resolution"] = (1.0 / pixel_size_um, 1.0 / pixel_size_um)
        meta["unit"] = "um"
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, data, imagej=True, metadata=meta, **kwargs)
    return True


def _depth_png(depth: np.ndarray, num_z: int, path: Path, pixel_size_um: float | None = None) -> None:
    """Colour depth map (diagnostic), downsampled to <= 1600 px wide."""

    from matplotlib import colormaps
    from PIL import Image

    from chip_focus_qc.scale_bar import draw_scale_bar

    step = max(1, int(np.ceil(depth.shape[1] / 1600)))
    unit = np.clip(depth[::step, ::step] / max(num_z - 1, 1), 0.0, 1.0)
    lut = (colormaps["viridis"](np.linspace(0.0, 1.0, 256))[:, :3] * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(lut[(unit * 255).astype(np.uint8)])
    draw_scale_bar(img, pixel_size_um * step if pixel_size_um else None)
    img.save(path, compress_level=1)


# --------------------------------------------------------------------------- verdicts


@dataclass(slots=True)
class Verdict:
    result: str
    quality: str
    note: str
    use_edf: bool


def judge(r: EDFResult, num_z: int) -> Verdict:
    """Plain-language verdict for one channel.

    Only relative facts are used (combined vs best single plane, where the focus
    lies in the stack); absolute "blurriness" has no reliable reference, so it is
    never claimed.
    """

    if num_z <= 1:
        return Verdict("Single plane (copied as-is)", "Single plane",
                       "Only one plane was recorded, so there was nothing to combine.", False)
    best = f"Best single plane (plane {r.best_plane_index + 1} of {num_z})"
    if r.tissue_confidence < FLAT_CONFIDENCE:
        return Verdict(best, "Good",
                       "All planes look almost the same (the sample is flat within the imaged depth), "
                       "so the sharpest single plane is used.", False)
    gain = r.sharpness_gain
    if gain < CLEARLY_WORSE_GAIN:
        return Verdict(best, "Check",
                       "Combining planes did not make it sharper, so the sharpest single plane is used. "
                       "Please check the image.", False)
    if gain < MIN_GAIN_TO_COMBINE:
        return Verdict(best, "Good",
                       "The sample is already in focus in one plane, so that plane is used.", False)
    result = f"All-in-focus ({num_z} planes combined)"
    if num_z >= MIN_PLANES_FOR_EDGE_CHECK and r.edge_depth_fraction > EDGE_DEPTH_CHECK:
        pct = int(round(100 * r.edge_depth_fraction))
        return Verdict(result, "Check",
                       f"{pct}% of the sample is sharpest at the first or last plane, so part of it may lie "
                       "outside the imaged depth. Consider a wider z-range next time.", True)
    return Verdict(result, "Good",
                   f"Sharp all-in-focus image, {int(round(100 * gain))}% sharper than the best single plane.", True)


def judge_projection(r: EDFResult, num_z: int) -> Verdict:
    """Verdict for a fluorescence maximum-intensity projection."""

    if num_z <= 1:
        return Verdict("Single plane (copied as-is)", "Single plane",
                       "Only one plane was recorded, so there was nothing to combine.", False)
    result = f"Max projection ({num_z} planes)"
    if num_z >= MIN_PLANES_FOR_EDGE_CHECK and r.edge_depth_fraction > EDGE_DEPTH_CHECK:
        pct = int(round(100 * r.edge_depth_fraction))
        return Verdict(result, "Check",
                       f"{pct}% of the signal is brightest in the first or last plane, so part of the sample "
                       "may lie outside the imaged depth. Consider a wider z-range next time.", True)
    return Verdict(result, "Good",
                   "Each pixel shows its brightest value across the planes (as Fiji's Z Project, Max "
                   "Intensity).", True)


# --------------------------------------------------------------------------- processing


def output_dir_for(output_root: Path) -> Path:
    return Path(output_root) / FOCUSED_DIR


def process_field(field: ND2Field, out_dir: Path, *, detail: str, ops, analysis=None,
                  fluorescence: str = "max", areas: dict | None = None, rotation: float = 0.0,
                  plain_pictures: bool = False, progress=None) -> dict:
    """``progress(fraction, text)`` reports progress within this field (0..1)."""

    started = time.perf_counter()
    details = out_dir / DETAILS_DIR
    base = _safe(field.base_name)
    measuring = analysis is not None and analysis.enabled
    focus_share = 0.75 if measuring else 0.92
    n_ch = max(1, len(field.channel_names))

    def _report(fraction: float, text: str) -> None:
        if progress is not None:
            progress(min(1.0, max(0.0, fraction)), text)

    infos = dict(getattr(field, "channel_info", None) or {})
    per_channel = []
    for c, name in enumerate(field.channel_names):
        lo = focus_share * c / n_ch
        span = focus_share / n_ch
        _report(lo, f"{name}: reading planes")
        stack = field.load_channel(
            c, progress=lambda d, t, lo=lo, span=span, name=name: _report(
                lo + 0.4 * span * d / max(t, 1), f"{name}: reading plane {d} of {t}"))
        plane_cb = (lambda d, t, lo=lo, span=span, name=name: _report(
            lo + span * (0.4 + 0.6 * d / max(t, 1)), f"{name}: focusing plane {d} of {t}"))
        if fluorescence == "max" and not is_transmitted(name, infos) and stack.shape[0] > 1:
            r = max_projection(stack, ops=ops, progress=plane_cb)
            v = judge_projection(r, stack.shape[0])
        else:
            r = depth_map_edf(stack, detail=detail, pixel_size_um=field.pixel_size_um, ops=ops,
                              progress=plane_cb)
            v = judge(r, stack.shape[0])
        final = r.image if v.use_edf else r.best_plane
        per_channel.append((name, r, v, final, stack.shape[0]))
        del stack

    _report(focus_share, "saving images")
    channel_pngs, channel_tifs, best_pngs, depth_pngs = {}, {}, {}, {}
    comp_final, comp_best = [], []
    px = field.pixel_size_um
    jobs = []  # file writing runs in parallel (compression releases the GIL)
    for name, r, v, final, num_z in per_channel:
        tag = f"{base}_{_safe(name)}"
        transmitted = is_transmitted(name, infos)
        rng = _display_range(final, transmitted)
        tif = out_dir / f"{tag}.tif"
        png = out_dir / f"{tag}.png"
        jobs.append((_save_tiff, final, tif, field.source_dtype, field.pixel_size_um))
        ch = (name, info_for(name, infos))
        jobs.append((lambda img, rng_, path, ch=ch: _save_png(_to_unit(img, *rng_), path, px, ch, plain_pictures),
                     final, rng, png))
        channel_tifs[name], channel_pngs[name] = str(tif), str(png)
        # Same display range for the best plane so before/after is a fair comparison.
        best_png = details / f"{tag}_best_plane.png"
        jobs.append((lambda img, rng_, path, ch=ch: _save_png(_to_unit(img, *rng_), path, px, ch), r.best_plane,
                     rng, best_png))
        best_pngs[name] = str(best_png)
        if num_z > 1:
            dp = details / f"{tag}_depth.png"
            jobs.append((_depth_png, r.depth, num_z, dp, px))
            depth_pngs[name] = str(dp)
        comp_final.append((name, final, rng))
        comp_best.append((name, r.best_plane, rng))

    composite_png = best_composite_png = composite_tif = ""
    if len(per_channel) > 1:
        ctif = out_dir / f"{base}_composite.tif"
        if any(not is_transmitted(n, infos) for n, _, _ in comp_final):
            composite_tif = str(ctif)
            jobs.append((save_composite_tiff, [(n, f) for n, f, _ in comp_final], ctif, field.source_dtype,
                         field.pixel_size_um, infos))
        composite_png = str(out_dir / f"{base}_composite.png")
        jobs.append((lambda items, path: _save_png(make_composite(items, infos), path, px, None, plain_pictures),
                     comp_final,
                     Path(composite_png)))
        best_composite_png = str(details / f"{base}_composite_best_plane.png")
        jobs.append((lambda items, path: _save_png(make_composite(items, infos), path, px), comp_best,
                     Path(best_composite_png)))
    _run_jobs(jobs)

    # Field verdict = the worst channel verdict; the note names that channel if needed.
    worst = max(per_channel, key=lambda x: QUALITY_ORDER.get(x[2].quality, 0))
    name_w, r_w, v_w, _, num_z = worst
    note = v_w.note if len(per_channel) == 1 or v_w.quality == "Good" else f"{name_w}: {v_w.note}"
    results = {v.result for _, _, v, _, _ in per_channel}
    field_label = []
    if field.multi_position:
        field_label.append(f"Position {(field.position_index or 0) + 1} of {field.num_positions}")
    if field.multi_time:
        field_label.append(f"Time point {field.time_index + 1} of {field.num_times}")
    field_text = ", ".join(field_label) or "-"
    extra: dict = {"Analysis": "", "chips_overlay_png": "", "chip_files": "", "directionality_png": "",
                   "thickness_png": "", "general_png": ""}
    tables: dict = {}
    if analysis is not None and analysis.enabled:
        from chip_focus_qc.analysis.pipeline import analyze_image

        _report(focus_share + 0.03, "measuring")
        res = analyze_image(
            file_name=field.file_path.name, base=base, field_label=field_text,
            channels=[(name, final) for name, _, _, final, _ in per_channel],
            pixel_size_um=field.pixel_size_um, source_dtype=field.source_dtype,
            out_dir=out_dir, settings=analysis, areas=areas, infos=infos, rotation=rotation,
            plain_pictures=plain_pictures, progress=lambda f, t: _report(focus_share + 0.03 + (0.97 - focus_share) * f, t),
        )
        extra = {"Analysis": res["text"], "chips_overlay_png": res["overlay_png"],
                 "chip_files": json.dumps(res["chip_files"]), "directionality_png": res["directionality_png"],
                 "thickness_png": res["thickness_png"], "general_png": res["general_png"]}
        tables = {EPSILON_TABLE: res["epsilon_rows"], THICKNESS_TABLE: res["thickness_rows"],
                  THICKNESS_ALL_TABLE: res["thickness_all"], HISTOGRAM_TABLE: res["histogram_rows"],
                  GENERAL_TABLE: res["general_rows"]}
    return {
        **extra,
        "_tables": tables,
        "File": field.file_path.name,
        "Field": field_text,
        "Channels": ", ".join(field.channel_names),
        "channel_info": json.dumps(infos_to_json(infos)) if infos else "",
        "Planes": num_z,
        "Result": next(iter(results)) if len(results) == 1 else "Mixed (see note)",
        "Quality": v_w.quality,
        "Note": note,
        "sharpness_gain": round(float(min(r.sharpness_gain for _, r, _, _, _ in per_channel)), 4),
        "edge_fraction": round(float(max(r.edge_depth_fraction for _, r, _, _, _ in per_channel)), 4),
        "confidence": round(float(min(r.tissue_confidence for _, r, _, _, _ in per_channel)), 4),
        "backend": r_w.backend,
        "seconds": round(time.perf_counter() - started, 2),
        "composite_png": composite_png,
        "composite_tif": composite_tif,
        "fluorescence_method": fluorescence,
        "image_base": base,
        "channel_pngs": json.dumps(channel_pngs),
        "channel_tifs": json.dumps(channel_tifs),
        "best_plane_pngs": json.dumps(best_pngs),
        "best_plane_composite_png": best_composite_png,
        "depth_pngs": json.dumps(depth_pngs),
        "file_path": str(field.file_path),
        "software_version": __version__,
    }


def _run_jobs(jobs: list[tuple]) -> None:
    """Run ``(fn, *args)`` jobs on a few threads; the first error is raised."""

    if len(jobs) <= 1:
        for fn, *args in jobs:
            fn(*args)
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(min(8, len(jobs), os.cpu_count() or 1)) as ex:
        futures = [ex.submit(fn, *args) for fn, *args in jobs]
        for fut in futures:
            fut.result()


def iter_fields(path: Path):
    """Fields of an ND2, TIFF or picture (PNG / JPEG) file."""

    from chip_focus_qc.picture_io import is_picture, iter_picture_fields
    from chip_focus_qc.tiff_io import is_tiff, iter_tiff_fields

    if is_picture(path):
        return iter_picture_fields(Path(path))
    return iter_tiff_fields(Path(path)) if is_tiff(path) else iter_nd2_fields(Path(path))


def process_file(path: Path, out_dir: Path, *, detail: str = DEFAULT_DETAIL, ops=None, analysis=None,
                 fluorescence: str = "max", plain_pictures: bool = False, progress=None) -> list[dict]:
    """``progress(fraction, text)``: progress within the current field (fields are not counted
    in advance, so multi-position files restart the fraction per field)."""

    ops = ops or select_backend("auto")
    out_dir.mkdir(parents=True, exist_ok=True)
    measuring = analysis is not None and analysis.enabled
    areas = load_areas(out_dir.parent) if measuring else {}
    rotations = load_rotations(out_dir.parent) if measuring else {}
    rows = []
    default_px = float(getattr(analysis, "pixel_size_um", 0) or 0) if analysis is not None else 0.0
    for f in iter_fields(Path(path)):
        if not f.pixel_size_um and default_px > 0:
            f.pixel_size_um = default_px  # pictures without a recorded pixel size
        prefix = f"{f.base_name}" if (f.multi_position or f.multi_time) else ""
        cb = None
        if progress is not None:
            cb = (lambda fr, text, prefix=prefix: progress(fr, f"{prefix}: {text}" if prefix else text))
        rows.append(process_field(f, out_dir, detail=detail, ops=ops, analysis=analysis,
                                  fluorescence=fluorescence, areas=areas.get(_safe(f.base_name)),
                                  rotation=rotations.get(_safe(f.base_name), 0.0),
                                  plain_pictures=plain_pictures, progress=cb))
    return rows


# --------------------------------------------------------------------------- areas of interest

AREAS_NAME = "areas_of_interest.json"


def _areas_path(output_root: Path) -> Path:
    return output_dir_for(output_root) / DETAILS_DIR / AREAS_NAME


def load_areas(output_root: Path) -> dict:
    """Hand-drawn areas for Directionality: {image base name: [[x0, y0, x1, y1], ...]} in
    full-image pixels. Each chip uses the area whose centre lies inside it."""

    path = _areas_path(output_root)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_area(output_root: Path, base: str, boxes: list[list[int]] | None) -> None:
    """Set (or with ``None``/empty, remove) the hand-drawn areas of one image."""

    data = load_areas(output_root)
    if boxes:
        data[base] = [[int(v) for v in b] for b in boxes]
    else:
        data.pop(base, None)
    path = _areas_path(output_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


ROTATIONS_NAME = "rotations.json"


def _rotations_path(output_root: Path) -> Path:
    return output_dir_for(output_root) / DETAILS_DIR / ROTATIONS_NAME


def load_rotations(output_root: Path) -> dict:
    """Rotation chosen by the user per image: {image base name: degrees, clockwise}."""

    path = _rotations_path(output_root)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return {str(k): float(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def save_rotation(output_root: Path, base: str, degrees: float) -> None:
    """Set (0 removes) the rotation of one image, in degrees clockwise."""

    data = load_rotations(output_root)
    if abs(float(degrees)) > 1e-6:
        data[base] = round(float(degrees), 2)
    else:
        data.pop(base, None)
    path = _rotations_path(output_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def image_base(row: dict) -> str:
    """The safe base name of a summary row's image (used for output names and areas)."""

    if row.get("image_base"):
        return str(row["image_base"])
    tifs = _json_dict(row.get("channel_tifs"))
    for name, tif in tifs.items():
        stem = Path(tif).stem
        suffix = "_" + _safe(name)
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return _safe(Path(str(row.get("File", "image"))).stem)


def _json_dict(value) -> dict:
    try:
        data = json.loads(value) if value else {}
        return data if isinstance(data, dict) else {}
    except (TypeError, ValueError):
        return {}


def remeasure(output_root: Path, rows: list[dict], analysis, plain_pictures: bool = False) -> list[dict]:
    """Measure again from the saved focused images (no refocusing), e.g. after an area of
    interest was drawn. ``rows``: all summary rows of one file. Returns the updated rows."""

    import tifffile

    from chip_focus_qc.analysis.pipeline import analyze_image
    from chip_focus_qc.tiff_io import _pixel_size_um

    out_dir = output_dir_for(output_root)
    areas = load_areas(output_root)
    rotations = load_rotations(output_root)
    default_px = float(getattr(analysis, "pixel_size_um", 0) or 0)
    tables: dict[str, list[dict]] = {EPSILON_TABLE: [], THICKNESS_TABLE: [], THICKNESS_ALL_TABLE: [],
                                     HISTOGRAM_TABLE: [], GENERAL_TABLE: []}
    updated = []
    for row in rows:
        tifs = _json_dict(row.get("channel_tifs"))
        if not tifs:
            updated.append(row)
            continue
        channels, pixel, dtype = [], None, "uint16"
        for name, tif in tifs.items():
            with tifffile.TiffFile(tif) as t:
                channels.append((name, t.asarray().astype(np.float32)))
                pixel = pixel or _pixel_size_um(t, t.pages[0])
                dtype = str(t.pages[0].dtype)
        base = image_base(row)
        res = analyze_image(
            file_name=str(row.get("File")), base=base, field_label=str(row.get("Field", "-")),
            channels=channels, pixel_size_um=pixel or (default_px if default_px > 0 else None), source_dtype=dtype,
            out_dir=out_dir, settings=analysis, areas=areas.get(base),
            infos=infos_from_json(_json_dict(row.get("channel_info"))), rotation=rotations.get(base, 0.0),
            plain_pictures=plain_pictures,
        )
        new = dict(row)
        new.update({"Analysis": res["text"], "chips_overlay_png": res["overlay_png"],
                    "chip_files": json.dumps(res["chip_files"]), "directionality_png": res["directionality_png"],
                    "thickness_png": res["thickness_png"], "general_png": res["general_png"], "image_base": base,
                    "software_version": __version__})
        updated.append(new)
        tables[EPSILON_TABLE] += res["epsilon_rows"]
        tables[THICKNESS_TABLE] += res["thickness_rows"]
        tables[THICKNESS_ALL_TABLE] += res["thickness_all"]
        tables[HISTOGRAM_TABLE] += res["histogram_rows"]
        tables[GENERAL_TABLE] += res["general_rows"]
    names = {str(r.get("File")) for r in rows}
    for name, trows in tables.items():
        _write_table(output_root, name, trows, names)
    write_excel(output_root)
    _write_summary(output_root, updated, {str(r.get("file_path")) for r in rows})
    return updated


def error_row(path: Path, message: str) -> dict:
    row = {c: "" for c in SUMMARY_COLUMNS}
    row.update({
        "File": Path(path).name, "Field": "-", "Result": "Could not read file", "Quality": "Could not read",
        "Note": f"The file could not be opened ({message}). It may be damaged or still being written.",
        "file_path": str(path), "software_version": __version__,
    })
    return row


def load_summary(output_root: Path) -> pd.DataFrame:
    path = output_dir_for(output_root) / SUMMARY_NAME
    if not path.exists():
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for col in SUMMARY_COLUMNS:
        if col not in table.columns:
            table[col] = ""
    return table[SUMMARY_COLUMNS]


def _write_summary(output_root: Path, new_rows: list[dict], processed_files: set[str]) -> pd.DataFrame:
    """Merge: rows for re-processed files replace old ones; other files are kept."""

    old = load_summary(output_root)
    if not old.empty:
        old = old[~old["file_path"].isin(processed_files)]
    new = pd.DataFrame(new_rows, columns=SUMMARY_COLUMNS).astype(str)
    table = pd.concat([old, new], ignore_index=True) if not old.empty else new
    table = table.sort_values(["File", "Field"], kind="stable").reset_index(drop=True)
    path = output_dir_for(output_root) / SUMMARY_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")  # BOM: opens correctly in Excel
    return table


def _table_path(output_root: Path, name: str) -> Path:
    return output_dir_for(output_root) / DETAILS_DIR / TABLES_DIR / name


def load_table(output_root: Path, name: str) -> pd.DataFrame:
    path = _table_path(output_root, name)
    if not path.exists():
        legacy = output_dir_for(output_root) / name  # 0.3.0 kept the tables next to the images
        if not legacy.exists():
            return pd.DataFrame()
        path = legacy
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _write_table(output_root: Path, name: str, new_rows: list[dict], processed_names: set[str]) -> None:
    """Merge an analysis table: rows of re-processed files are replaced, others kept."""

    old = load_table(output_root, name)
    if not old.empty and "File" in old.columns:
        old = old[~old["File"].isin(processed_names)]
    new = pd.DataFrame(new_rows)
    if new.empty and old.empty:
        return
    table = pd.concat([old, new.astype(str)], ignore_index=True) if not old.empty else new.astype(str)
    sort_cols = [c for c in ("File", "Field", "Chip", "Myotube") if c in table.columns]
    if sort_cols:
        table = table.sort_values(sort_cols, kind="stable",
                                  key=lambda col: pd.to_numeric(col, errors="coerce").fillna(0)
                                  if col.name in ("Chip", "Myotube") else col)
    path = _table_path(output_root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")
    legacy = output_dir_for(output_root) / name
    if legacy.exists():  # moved into _details/tables (the Excel file replaces it)
        try:
            legacy.unlink()
        except OSError:
            pass


def _numeric(table: pd.DataFrame) -> pd.DataFrame:
    """Numbers as numbers in Excel (the CSVs are read as text)."""

    out = table.copy()
    for col in out.columns:
        conv = pd.to_numeric(out[col], errors="coerce")
        filled = out[col].astype(str).str.strip() != ""
        if filled.any() and conv[filled].notna().all():
            out[col] = conv
    return out


def _histograms_wide(table: pd.DataFrame) -> pd.DataFrame:
    """One row per direction; per chip an 'Amount' and a 'CODF fit' column."""

    if table.empty:
        return table
    t = _numeric(table)
    t["key"] = t["File"].astype(str) + " | " + t["Field"].astype(str).replace("-", "") + " chip " + t["Chip"].astype(str)
    t["key"] = t["key"].str.replace(" |  chip", " | chip", regex=False)
    wide = None
    for key, g in t.groupby("key", sort=False):
        part = g[["Direction (deg)", "Amount", "CODF fit"]].rename(
            columns={"Amount": f"{key} | Amount", "CODF fit": f"{key} | CODF fit"}).set_index("Direction (deg)")
        wide = part if wide is None else wide.join(part, how="outer")
    return wide.reset_index() if wide is not None else pd.DataFrame()


def write_excel(output_root: Path) -> Path | None:
    """Measurements.xlsx with one sheet per table. If the file is open in Excel (locked),
    a time-stamped copy is written instead; the returned path says where."""

    sheets = []
    for sheet, name in EXCEL_SHEETS:
        table = load_table(output_root, name)
        if table.empty:
            continue
        table = _histograms_wide(table) if name == HISTOGRAM_TABLE else _numeric(table)
        sheets.append((sheet, table))
    if not sheets:
        return None
    path = output_dir_for(output_root) / EXCEL_NAME
    for attempt in (path, path.with_name(f"Measurements_{time.strftime('%Y%m%d_%H%M%S')}.xlsx")):
        try:
            with pd.ExcelWriter(attempt, engine="openpyxl") as xw:
                for sheet, table in sheets:
                    table.to_excel(xw, sheet_name=sheet, index=False)
                    ws = xw.sheets[sheet]
                    ws.freeze_panes = "A2"
                    for i, col in enumerate(table.columns, start=1):
                        width = min(48, max(9, len(str(col)) + 2))
                        ws.column_dimensions[ws.cell(1, i).column_letter].width = width
            return attempt
        except PermissionError:
            LOGGER.warning("%s is open in another program; writing a copy", attempt.name)
    return None


def run_focus_images(
    files: list[Path],
    output_root: Path,
    *,
    detail: str = DEFAULT_DETAIL,
    device: str = "auto",
    on_file_done=None,
    should_stop=None,
    analysis=None,
    skip_already_focused: bool = True,
    fluorescence: str = "max",
    on_progress=None,
    plain_pictures: bool = False,
) -> pd.DataFrame:
    """Make focused images for ``files`` (ND2 or TIFF), optionally followed by analysis
    (chip splitting, epsilon, myotube thickness; see ``analysis.pipeline``).

    Nikon's already-focused files are skipped unless ``skip_already_focused`` is False
    (then they are used as-is, e.g. to analyse them).

    ``on_file_done(rows, file_name, index, total)`` is called after each file;
    ``should_stop()`` lets the GUI cancel between files.
    ``on_progress(fraction, text)`` reports overall progress (0..1) while a file is worked on.
    ``plain_pictures``: also save the pictures without a scale bar (sub-folder ``PLAIN_DIR``).
    """

    out_dir = output_dir_for(output_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Absolute paths so results match the GUI file list regardless of working directory.
    todo = [Path(f).resolve() for f in files if not (skip_already_focused and is_already_focused(Path(f)))]
    ops = select_backend(device)
    LOGGER.info("Focus engine backend: %s", ops.name)
    rows: list[dict] = []
    done: set[str] = set()
    tables: dict[str, list[dict]] = {EPSILON_TABLE: [], THICKNESS_TABLE: [], THICKNESS_ALL_TABLE: [],
                                     HISTOGRAM_TABLE: [], GENERAL_TABLE: []}
    for i, path in enumerate(todo, start=1):
        if should_stop is not None and should_stop():
            break
        cb = None
        if on_progress is not None:
            def cb(fr, text, i=i, n=len(todo), name=path.name):
                try:
                    on_progress((i - 1 + fr) / n, f"File {i} of {n} ({name}): {text}")
                except Exception:
                    LOGGER.exception("on_progress callback failed")
        try:
            file_rows = process_file(path, out_dir, detail=detail, ops=ops, analysis=analysis,
                                     fluorescence=fluorescence, plain_pictures=plain_pictures, progress=cb)
        except Exception as exc:  # a damaged file must never stop the batch
            LOGGER.warning("Could not process %s: %s", path, exc)
            file_rows = [error_row(path, f"{type(exc).__name__}: {exc}")]
        for row in file_rows:
            for name, trows in (row.pop("_tables", None) or {}).items():
                tables[name].extend(trows)
        rows.extend(file_rows)
        done.add(str(path))
        if on_file_done is not None:
            try:
                on_file_done(file_rows, path.name, i, len(todo))
            except Exception:
                LOGGER.exception("on_file_done callback failed for %s", path.name)
    if analysis is not None and analysis.enabled:
        if on_progress is not None and todo:
            on_progress(1.0, "Writing Measurements.xlsx")
        names = {Path(p).name for p in done}
        for name, trows in tables.items():
            _write_table(output_root, name, trows, names)
        write_excel(output_root)
    return _write_summary(output_root, rows, done)
