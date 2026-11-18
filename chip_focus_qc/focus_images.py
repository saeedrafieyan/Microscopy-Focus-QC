"""Simple "make focused images" workflow for non-technical users.

One call turns ND2 z-stacks into ready-to-use all-in-focus images:

    <output>/Focused images/<file>_<channel>.tif   16-bit, original intensity values
    <output>/Focused images/<file>_<channel>.png   8-bit display image
    <output>/Focused images/<file>_composite.png   colour merge (multi-channel files)
    <output>/Focused images/summary.csv            one plain-language row per image
    <output>/Focused images/_details/...            best single plane + depth map (for comparison)

Each image gets a plain quality verdict (Good / Check / Single plane) and a
one-sentence note that explains it.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from chip_focus_qc import __version__
from chip_focus_qc.core.depth_edf import EDFResult, depth_map_edf, select_backend
from chip_focus_qc.nd2_io import ND2Field, is_already_focused, iter_nd2_fields  # noqa: F401

LOGGER = logging.getLogger(__name__)

FOCUSED_DIR = "Focused images"
DETAILS_DIR = "_details"
SUMMARY_NAME = "summary.csv"

DETAIL_LEVELS = {"standard": "Standard (recommended)", "maximum": "Maximum detail"}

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
    "Analysis", "chips_overlay_png", "chip_files",
]

#: Analysis tables (one row per chip / per myotube), merged across runs by file name.
EPSILON_TABLE = "epsilon_summary.csv"
THICKNESS_TABLE = "myotube_thickness_summary.csv"
THICKNESS_ALL_TABLE = "myotube_thickness_all.csv"

QUALITY_ORDER = {"Could not read": 3, "Check": 2, "Good": 1, "Single plane": 0}


# --------------------------------------------------------------------------- colours


def channel_color(name: str) -> tuple[float, float, float] | None:
    """RGB colour for a channel in composites; None = grey (transmitted light)."""

    n = name.lower()
    if any(k in n for k in ("dapi", "hoechst", "blue", "405")):
        return (0.0, 0.35, 1.0)
    if any(k in n for k in ("fitc", "gfp", "488", "myosin", "green", "alexa 488", "af488")):
        return (0.0, 1.0, 0.0)
    if any(k in n for k in ("tritc", "cy3", "rfp", "mcherry", "561", "568", "594", "red", "texas")):
        return (1.0, 0.0, 0.0)
    if any(k in n for k in ("cy5", "647", "far red", "640")):
        return (1.0, 0.0, 1.0)
    return None  # DIASCOPIC / brightfield / phase contrast


def is_transmitted(name: str) -> bool:
    """Brightfield / phase / DIC (DIASCOPIC in Nikon files): shown in grey."""

    return channel_color(name) is None


def _display_range(image: np.ndarray, transmitted: bool) -> tuple[float, float]:
    sub = image[:: max(1, image.shape[0] // 1024), :: max(1, image.shape[1] // 1024)]
    lo, hi = np.percentile(sub, (0.5, 99.5) if transmitted else (0.5, 99.8))
    return float(lo), float(max(hi, lo + 1e-6))


def _to_unit(image: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((image.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)


def make_composite(channels: list[tuple[str, np.ndarray, tuple[float, float]]]) -> np.ndarray:
    """Additive colour merge; transmitted-light channels form a dimmed grey base."""

    h, w = channels[0][1].shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    has_fluor = any(channel_color(n) is not None for n, _, _ in channels)
    for name, image, (lo, hi) in channels:
        unit = _to_unit(image, lo, hi)
        color = channel_color(name)
        if color is None:
            rgb += unit[..., None] * (0.6 if has_fluor else 1.0)
        else:
            rgb += unit[..., None] * np.asarray(color, dtype=np.float32)
    return np.clip(rgb, 0.0, 1.0)


# --------------------------------------------------------------------------- saving


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", text).strip("_") or "image"


def _save_png(unit_or_rgb: np.ndarray, path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    # compress_level=1: ~5x faster than the default with slightly larger files.
    Image.fromarray((np.clip(unit_or_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(path, compress_level=1)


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


def _depth_png(depth: np.ndarray, num_z: int, path: Path) -> None:
    """Colour depth map (diagnostic), downsampled to <= 1600 px wide."""

    from matplotlib import colormaps
    from PIL import Image

    step = max(1, int(np.ceil(depth.shape[1] / 1600)))
    unit = np.clip(depth[::step, ::step] / max(num_z - 1, 1), 0.0, 1.0)
    lut = (colormaps["viridis"](np.linspace(0.0, 1.0, 256))[:, :3] * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(lut[(unit * 255).astype(np.uint8)]).save(path, compress_level=1)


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


# --------------------------------------------------------------------------- processing


def output_dir_for(output_root: Path) -> Path:
    return Path(output_root) / FOCUSED_DIR


def process_field(field: ND2Field, out_dir: Path, *, detail: str, ops, analysis=None) -> dict:
    started = time.perf_counter()
    details = out_dir / DETAILS_DIR
    base = _safe(field.base_name)
    per_channel = []
    for c, name in enumerate(field.channel_names):
        stack = field.load_channel(c)
        r = depth_map_edf(stack, detail=detail, pixel_size_um=field.pixel_size_um, ops=ops)
        v = judge(r, stack.shape[0])
        final = r.image if v.use_edf else r.best_plane
        per_channel.append((name, r, v, final, stack.shape[0]))
        del stack

    channel_pngs, channel_tifs, best_pngs, depth_pngs = {}, {}, {}, {}
    comp_final, comp_best = [], []
    for name, r, v, final, num_z in per_channel:
        tag = f"{base}_{_safe(name)}"
        transmitted = is_transmitted(name)
        rng = _display_range(final, transmitted)
        tif = out_dir / f"{tag}.tif"
        png = out_dir / f"{tag}.png"
        _save_tiff(final, tif, field.source_dtype, field.pixel_size_um)
        _save_png(_to_unit(final, *rng), png)
        channel_tifs[name], channel_pngs[name] = str(tif), str(png)
        # Same display range for the best plane so before/after is a fair comparison.
        best_png = details / f"{tag}_best_plane.png"
        _save_png(_to_unit(r.best_plane, *rng), best_png)
        best_pngs[name] = str(best_png)
        if num_z > 1:
            dp = details / f"{tag}_depth.png"
            _depth_png(r.depth, num_z, dp)
            depth_pngs[name] = str(dp)
        comp_final.append((name, final, rng))
        comp_best.append((name, r.best_plane, rng))

    composite_png = best_composite_png = ""
    if len(per_channel) > 1:
        composite_png = str(out_dir / f"{base}_composite.png")
        _save_png(make_composite(comp_final), Path(composite_png))
        best_composite_png = str(details / f"{base}_composite_best_plane.png")
        _save_png(make_composite(comp_best), Path(best_composite_png))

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
    extra: dict = {"Analysis": "", "chips_overlay_png": "", "chip_files": ""}
    tables: dict = {}
    if analysis is not None and analysis.enabled:
        from chip_focus_qc.analysis.pipeline import analyze_image

        res = analyze_image(
            file_name=field.file_path.name, base=base, field_label=field_text,
            channels=[(name, final) for name, _, _, final, _ in per_channel],
            pixel_size_um=field.pixel_size_um, source_dtype=field.source_dtype,
            out_dir=out_dir, settings=analysis,
        )
        extra = {"Analysis": res["text"], "chips_overlay_png": res["overlay_png"],
                 "chip_files": json.dumps(res["chip_files"])}
        tables = {EPSILON_TABLE: res["epsilon_rows"], THICKNESS_TABLE: res["thickness_rows"],
                  THICKNESS_ALL_TABLE: res["thickness_all"]}
    return {
        **extra,
        "_tables": tables,
        "File": field.file_path.name,
        "Field": field_text,
        "Channels": ", ".join(field.channel_names),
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
        "channel_pngs": json.dumps(channel_pngs),
        "channel_tifs": json.dumps(channel_tifs),
        "best_plane_pngs": json.dumps(best_pngs),
        "best_plane_composite_png": best_composite_png,
        "depth_pngs": json.dumps(depth_pngs),
        "file_path": str(field.file_path),
        "software_version": __version__,
    }


def iter_fields(path: Path):
    """Fields of an ND2 or TIFF file."""

    from chip_focus_qc.tiff_io import is_tiff, iter_tiff_fields

    return iter_tiff_fields(Path(path)) if is_tiff(path) else iter_nd2_fields(Path(path))


def process_file(path: Path, out_dir: Path, *, detail: str = "standard", ops=None, analysis=None) -> list[dict]:
    ops = ops or select_backend("auto")
    out_dir.mkdir(parents=True, exist_ok=True)
    return [process_field(f, out_dir, detail=detail, ops=ops, analysis=analysis) for f in iter_fields(Path(path))]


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


def load_table(output_root: Path, name: str) -> pd.DataFrame:
    path = output_dir_for(output_root) / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _write_table(output_root: Path, name: str, new_rows: list[dict], processed_names: set[str]) -> None:
    """Merge an analysis table: rows of re-processed files are replaced, others kept."""

    old = load_table(output_root, name)
    if not old.empty and "File" in old.columns:
        old = old[~old["File"].isin(processed_names)]
    new = pd.DataFrame(new_rows)
    if new.empty and old.empty:
        return
    table = pd.concat([old, new.astype(str)], ignore_index=True) if not old.empty else new
    sort_cols = [c for c in ("File", "Field", "Chip", "Myotube") if c in table.columns]
    if sort_cols:
        table = table.sort_values(sort_cols, kind="stable",
                                  key=lambda col: pd.to_numeric(col, errors="coerce").fillna(0)
                                  if col.name in ("Chip", "Myotube") else col)
    path = output_dir_for(output_root) / name
    table.to_csv(path, index=False, encoding="utf-8-sig")


def run_focus_images(
    files: list[Path],
    output_root: Path,
    *,
    detail: str = "standard",
    device: str = "auto",
    on_file_done=None,
    should_stop=None,
    analysis=None,
    skip_already_focused: bool = True,
) -> pd.DataFrame:
    """Make focused images for ``files`` (ND2 or TIFF), optionally followed by analysis
    (chip splitting, epsilon, myotube thickness; see ``analysis.pipeline``).

    Nikon's already-focused files are skipped unless ``skip_already_focused`` is False
    (then they are used as-is, e.g. to analyse them).

    ``on_file_done(rows, file_name, index, total)`` is called after each file;
    ``should_stop()`` lets the GUI cancel between files.
    """

    out_dir = output_dir_for(output_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Absolute paths so results match the GUI file list regardless of working directory.
    todo = [Path(f).resolve() for f in files if not (skip_already_focused and is_already_focused(Path(f)))]
    ops = select_backend(device)
    LOGGER.info("Focus engine backend: %s", ops.name)
    rows: list[dict] = []
    done: set[str] = set()
    tables: dict[str, list[dict]] = {EPSILON_TABLE: [], THICKNESS_TABLE: [], THICKNESS_ALL_TABLE: []}
    for i, path in enumerate(todo, start=1):
        if should_stop is not None and should_stop():
            break
        try:
            file_rows = process_file(path, out_dir, detail=detail, ops=ops, analysis=analysis)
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
        names = {Path(p).name for p in done}
        for name, trows in tables.items():
            _write_table(output_root, name, trows, names)
    return _write_summary(output_root, rows, done)
