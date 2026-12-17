"""Per-image analysis after focusing: chip splitting, orientation (epsilon) and thickness.

For each focused image (all channels):
  * split into chips and save every chip/channel as its own TIFF + PNG
    (``Chips/<file>_chip<k>_<channel>.tif``), the chip's fluorescence composite
    (``..._composite.tif``), plus a numbered overlay for checking;
  * on the myosin channel of each chip: ImageJ preprocessing chain -> Directionality
    histogram -> CODF fit -> epsilon, inside the orientation area (the chip's central
    channel, a hand-drawn area, or the whole chip), and myotube thickness (whole chip).

Results are rows for the tables written by focus_images (Measurements.xlsx).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from chip_focus_qc.analysis.chips import (
    Chip, _all_transmitted, brightfield_chip_mask, central_channel_box, chip_overlay, detect_chips,
)
from chip_focus_qc.analysis.directionality import directionality
from chip_focus_qc.analysis.epsilon import codf_kernel, fit_epsilon
from chip_focus_qc.analysis.preprocess import PreprocessSettings, preprocess
from chip_focus_qc.analysis.general import general_overlay, measure_general
from chip_focus_qc.analysis.thickness import measure_thickness, thickness_overlay

LOGGER = logging.getLogger(__name__)

CHIPS_DIR = "Chips"
#: orientation area: "channel" = central channel of each chip (automatic), "whole" = whole chip.
AREA_CHOICES = {"channel": "Central channel of each chip (automatic)", "whole": "Whole chip"}
MYOSIN_KEYS = ("myosin", "fitc", "gfp", "488", "green", "mhc")


@dataclass(slots=True)
class AnalysisSettings:
    enabled: bool = False
    split_chips: bool = False  # tick "these are chips" to split images into chips
    expected_chips: int | None = None  # None = detect automatically
    orientation: bool = True
    orientation_area: str = "channel"
    thickness: bool = True
    thickness_brightfield: bool = True  # also on brightfield-only images (method made for fluorescence)
    general: bool = True  # nuclei count / density, positive area, fusion index
    analysis_channel: str = "auto"  # "auto" = myosin/FITC channel
    pixel_size_um: float = 0.0  # used only for pictures that do not record one (0 = unknown)
    preprocess: PreprocessSettings = field(default_factory=PreprocessSettings)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "AnalysisSettings":
        data = dict(data or {})
        pre = PreprocessSettings(**{k: v for k, v in (data.pop("preprocess", None) or {}).items()
                                    if k in PreprocessSettings.__dataclass_fields__})
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(preprocess=pre, **known)


def pick_analysis_channel(names: list[str], requested: str = "auto", infos: dict | None = None) -> str | None:
    """The channel to measure: the requested one; else the only fluorescence channel that is not a
    nuclear stain (decided from the file's metadata, see ``chip_focus_qc.channels``); with several,
    the one whose name says myosin/FITC, else the first; then a nuclear stain; else brightfield."""

    from chip_focus_qc.channels import info_for

    if requested and requested != "auto":
        for n in names:
            if n.lower() == requested.lower():
                return n
    fluor = [n for n in names if not info_for(n, infos).transmitted]
    cyto = [n for n in fluor if not info_for(n, infos).nuclear]
    if len(cyto) == 1:
        return cyto[0]
    for n in cyto:
        if any(k in n.lower() for k in MYOSIN_KEYS):
            return n
    if cyto:
        return cyto[0]
    if fluor:
        return fluor[0]  # only a nuclear stain: orientation of the nuclei
    return names[0] if names else None


def nuclear_channel(names: list[str], infos: dict | None = None) -> str | None:
    """The nuclear stain (DAPI / Hoechst), from the file's metadata; None if there is none."""

    from chip_focus_qc.channels import info_for

    nuc = [n for n in names if not info_for(n, infos).transmitted and info_for(n, infos).nuclear]
    return nuc[0] if nuc else None


def _plot_directionality(theta, hist, fit, eps_fit, path: Path, title: str) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6, 3.4), dpi=110)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.bar(theta, hist, width=1.8, color="#9ecae1", label="Directionality histogram")
    if eps_fit is not None:
        k = codf_kernel(theta, eps_fit.epsilon, eps_fit.preferred_angle_deg)
        ax.plot(theta, eps_fit.amplitude * k, color="#d62728", lw=2,
                label=f"CODF fit: ε = {eps_fit.epsilon:.3f}, θ₀ = {eps_fit.preferred_angle_deg:.1f}°")
    ax.set_xlabel("Direction (°)")
    ax.set_ylabel("Amount")
    ax.set_xlim(-90, 90)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def _plot_all(curves: list[tuple[str, np.ndarray, np.ndarray, object]], path: Path, title: str) -> None:
    """One panel per chip, for viewing all chips of an image at once."""

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    n = len(curves)
    fig = Figure(figsize=(7, 2.6 * n + 0.4), dpi=100)
    FigureCanvasAgg(fig)
    for i, (label, theta, hist, e) in enumerate(curves, start=1):
        ax = fig.add_subplot(n, 1, i)
        ax.bar(theta, hist, width=1.8, color="#9ecae1")
        k = codf_kernel(theta, e.epsilon, e.preferred_angle_deg)
        ax.plot(theta, e.amplitude * k, color="#d62728", lw=2)
        ax.set_xlim(-90, 90)
        ax.set_ylabel("Amount")
        ax.set_title(f"{label}:  \u03b5 = {e.epsilon:.3f},  \u03b8\u2080 = {e.preferred_angle_deg:.1f}\u00b0,  "
                     f"R\u00b2 = {e.r_squared:.2f}", fontsize=10)
        if i == n:
            ax.set_xlabel("Direction (\u00b0)")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def rotate_image(image: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate clockwise (as seen on screen, like Fiji's Image > Transform > Rotate) about the
    centre; the size is kept. Corners that come from outside the image get the image's lowest
    value, so they are recognised as padding and left out of the measurements."""

    from scipy import ndimage

    if not degrees:
        return image
    img = np.asarray(image, dtype=np.float32)
    low = float(img.min())
    # ndimage turns counter-clockwise for positive angles (rows downwards on screen).
    # Cubic: keeps the image as sharp as possible (linear smoothing lowers nuclei counts).
    out = ndimage.rotate(img, -float(degrees), reshape=False, order=3, mode="constant", cval=low)
    np.clip(out, low, float(img.max()), out=out)  # no cubic overshoot
    # Interpolated edge pixels close to the fill value are padding too.
    out[out < low + 1e-3 * max(float(img.max()) - low, 1e-6)] = low
    return out


def inner_box(h: int, w: int, degrees: float) -> tuple[int, int, int, int]:
    """Largest centred rectangle (same shape as the image) that stays inside the picture after
    rotating it by ``degrees`` with the size kept (x0, y0, x1, y1)."""

    import math

    if not degrees:
        return 0, 0, w, h
    a = math.radians(abs(float(degrees)) % 180.0)
    c, s_ = abs(math.cos(a)), abs(math.sin(a))
    # A centred w*k x h*k box rotated back must fit inside w x h.
    k = min(1.0, w / (w * c + h * s_), h / (w * s_ + h * c))
    bw, bh = int(w * k) - 2, int(h * k) - 2
    x0, y0 = (w - bw) // 2, (h - bh) // 2
    return x0, y0, x0 + max(bw, 1), y0 + max(bh, 1)


def _area_for_chip(chip: Chip, areas: list | None, auto: tuple[int, int, int, int] | None,
                   whole: str = "whole chip"):
    """(box in chip pixels, source) for the orientation measurement of one chip."""

    for b in areas or []:
        x0, y0, x1, y1 = (int(v) for v in b)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if chip.x0 <= cx < chip.x1 and chip.y0 <= cy < chip.y1:
            box = (max(0, x0 - chip.x0), max(0, y0 - chip.y0),
                   min(chip.x1, x1) - chip.x0, min(chip.y1, y1) - chip.y0)
            if box[2] - box[0] >= 16 and box[3] - box[1] >= 16:
                return box, "drawn by hand"
    if auto is not None:
        return auto, "central channel (automatic)"
    return (0, 0, chip.x1 - chip.x0, chip.y1 - chip.y0), whole


def analyze_image(
    *,
    file_name: str,
    base: str,
    field_label: str,
    channels: list[tuple[str, np.ndarray]],
    pixel_size_um: float | None,
    source_dtype: str,
    out_dir: Path,
    settings: AnalysisSettings,
    areas: list | None = None,
    progress=None,
    infos: dict | None = None,
    rotation: float = 0.0,
    plain_pictures: bool = False,
) -> dict:
    """Run chip splitting + measurements. Returns rows for the tables and a short
    human-readable text for the summary. ``areas``: hand-drawn orientation areas
    (full-image pixels) for this image. ``progress(fraction, text)`` reports each chip."""

    from chip_focus_qc.focus_images import (
        DETAILS_DIR, _display_range, _safe, _save_png, _save_tiff, _to_unit, is_transmitted, make_composite,
        save_composite_tiff,
    )

    details = out_dir / DETAILS_DIR
    chips_dir = out_dir / CHIPS_DIR
    rotation = float(rotation or 0.0)
    if rotation:
        channels = [(n, rotate_image(img, rotation)) for n, img in channels]
    h, w = channels[0][1].shape
    chips = (detect_chips(channels, pixel_size_um, settings.expected_chips, infos)
             if settings.split_chips else [Chip(1, 0, h, 0, w)])
    ranges = {n: _display_range(img, is_transmitted(n, infos)) for n, img in channels}

    target = pick_analysis_channel([n for n, _ in channels], settings.analysis_channel, infos)
    eps_rows, thick_rows, thick_all, hist_rows = [], [], [], []
    chip_files: dict[str, dict[str, str]] = {}
    texts = []
    steps = settings.preprocess.describe()
    params = json.dumps(settings.preprocess.as_dict())
    used_areas: list[tuple[int, int, int, int]] = []
    curves = []
    thick_canvas = None
    gen_rows: list[dict] = []
    gen_canvas = None
    nuc_name = nuclear_channel([n for n, _ in channels], infos) if settings.general else None
    sig_name = (target if settings.general and target and target != nuc_name and not is_transmitted(target, infos)
                else None)

    for k, chip in enumerate(chips):
        if progress is not None:
            progress(k / max(1, len(chips)), f"measuring chip {k + 1} of {len(chips)}")
        tag = f"{base}_chip{chip.index}" if settings.split_chips else base
        files = {}
        crops = [(name, chip.crop(img)) for name, img in channels]
        if settings.split_chips:
            for name, crop in crops:
                tif = chips_dir / f"{tag}_{_safe(name)}.tif"
                _save_tiff(crop, tif, source_dtype, pixel_size_um)
                _save_png(_to_unit(crop, *ranges[name]), tif.with_suffix(".png"), pixel_size_um,
                          also_plain=plain_pictures)
                files[name] = str(tif)
            comp = chips_dir / f"{tag}_composite.tif"
            if save_composite_tiff(crops, comp, source_dtype, pixel_size_um, infos):
                files["Composite"] = str(comp)
        chip_files[str(chip.index)] = files
        common = {"File": file_name, "Field": field_label, "Chip": chip.index, "Channel": target or "",
                  "chip_box_xyxy": f"{chip.x0},{chip.y0},{chip.x1},{chip.y1}"}
        gen_text = ""
        if nuc_name or sig_name:
            try:
                cd = dict(crops)
                g = measure_general((nuc_name, cd[nuc_name]) if nuc_name else None,
                                    (sig_name, cd[sig_name]) if sig_name else None, pixel_size_um)
                if g is not None:
                    gen_rows.append({**{k: common[k] for k in ("File", "Field", "Chip")}, **g.row(),
                                     "chip_box_xyxy": common["chip_box_xyxy"]})
                    gen_text = g.text()
                    if gen_canvas is None:
                        gen_canvas = make_composite([(n, im, ranges[n]) for n, im in channels], infos) * 0.85
                    general_overlay(gen_canvas, g, chip.x0, chip.y0)
            except Exception as exc:
                LOGGER.warning("Nuclei / area measurement failed for %s chip %s: %s", file_name, chip.index, exc)
                gen_text = "nuclei / area failed"
        if target is None:
            texts.append(f"Chip {chip.index}: " + (gen_text or "no myosin channel found"))
            continue
        img = chip.crop(dict(channels)[target])
        parts: list[str] = [gen_text] if gen_text else []

        if settings.orientation:
            try:
                auto = None
                if settings.orientation_area == "channel" and settings.split_chips:
                    try:
                        bf_mask = (brightfield_chip_mask(channels[0][1], pixel_size_um, chip)
                                   if _all_transmitted(channels, infos) else None)
                        auto = central_channel_box(crops, pixel_size_um, object_mask=bf_mask, infos=infos)
                    except Exception as exc:  # fall back to the whole chip
                        LOGGER.warning("Central channel not found for %s chip %s: %s", file_name, chip.index, exc)
                (ax0, ay0, ax1, ay1), source = _area_for_chip(
                    chip, areas, auto, "whole chip" if settings.split_chips else "whole image")
                if rotation and source.startswith("whole"):
                    # Keep the empty corners of the rotated picture out: their edges have a direction.
                    ix0, iy0, ix1, iy1 = inner_box(h, w, rotation)
                    bx0, by0 = max(ax0, ix0 - chip.x0), max(ay0, iy0 - chip.y0)
                    bx1, by1 = min(ax1, ix1 - chip.x0), min(ay1, iy1 - chip.y0)
                    if bx1 - bx0 >= 16 and by1 - by0 >= 16:
                        ax0, ay0, ax1, ay1 = bx0, by0, bx1, by1
                        source += " (inside the rotated picture)"
                used_areas.append((chip.x0 + ax0, chip.y0 + ay0, chip.x0 + ax1, chip.y0 + ay1))
                pre = preprocess(img[ay0:ay1, ax0:ax1], settings.preprocess)
                d = directionality(pre)
                e = fit_epsilon(d.directions_deg, d.histogram)
                ddir = details / "directionality"
                ddir.mkdir(parents=True, exist_ok=True)
                # The exact 8-bit image given to Directionality: open it in Fiji to compare.
                fiji_input = ddir / f"{tag}_{_safe(target)}_directionality_input.tif"
                _save_tiff(pre.astype(np.float32), fiji_input, "uint8", pixel_size_um)
                fit = e.amplitude * codf_kernel(d.directions_deg, e.epsilon, e.preferred_angle_deg)
                for th, am, ft in zip(d.directions_deg, d.histogram, fit):
                    hist_rows.append({**{k: common[k] for k in ("File", "Field", "Chip", "Channel")},
                                      "Direction (deg)": round(float(th), 4), "Amount": float(am),
                                      "CODF fit": float(ft)})
                plot = ddir / f"{tag}_{_safe(target)}_directionality.png"
                _plot_directionality(d.directions_deg, d.histogram, None, e, plot, f"{tag} ({target})")
                curves.append((f"Chip {chip.index}" if len(chips) > 1 else target, d.directions_deg, d.histogram, e))
                eps_rows.append({
                    **common,
                    "Epsilon": round(e.epsilon, 5),
                    "Preferred angle (deg)": round(e.preferred_angle_deg, 2),
                    "Fit R2": round(e.r_squared, 5),
                    "Fiji direction (deg)": round(d.direction_deg, 2),
                    "Fiji dispersion (deg)": round(d.dispersion_deg, 2),
                    "Fiji amount": round(d.amount, 4),
                    "Fiji goodness": round(d.goodness, 4),
                    "Area": source,
                    "Rotation (deg, clockwise)": rotation,
                    "Area x0,y0,x1,y1 (px in chip)": f"{ax0},{ay0},{ax1},{ay1}",
                    "Steps used": steps,
                    "Parameters": params,
                    "Directionality input (8-bit)": str(fiji_input),
                    "Plot file": str(plot),
                })
                parts.append(f"\u03b5 = {e.epsilon:.3f}")
            except Exception as exc:  # one bad chip must not stop the rest
                LOGGER.warning("Orientation failed for %s chip %s: %s", file_name, chip.index, exc)
                eps_rows.append({**common, "Epsilon": "", "Steps used": steps, "Parameters": params,
                                 "Note": f"failed: {exc}"})
                parts.append("\u03b5 failed")

        skip_bf = (settings.thickness and not settings.thickness_brightfield and is_transmitted(target, infos))
        if skip_bf:
            parts.append("thickness skipped (brightfield)")
        if settings.thickness and not skip_bf:
            try:
                t = measure_thickness(img, pixel_size_um)
                s = t.summary()
                ov = details / "thickness" / f"{tag}_{_safe(target)}_thickness.png"
                ov_rgb = thickness_overlay(img, t)
                _save_png(ov_rgb, ov, pixel_size_um)
                if thick_canvas is None:
                    full = dict(channels)[target]
                    lo, hi = np.percentile(full[:: max(1, h // 1024), :: max(1, w // 1024)], (1, 99.7))
                    g = np.clip((full.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1) * 0.85
                    thick_canvas = np.stack([g, g, g], axis=-1)
                thick_canvas[chip.y0:chip.y1, chip.x0:chip.x1] = ov_rgb
                unit = s["unit"]
                thick_rows.append({
                    **common,
                    "Myotubes measured": s["n_myotubes"],
                    f"Mean thickness ({unit})": _r(s["mean"]),
                    f"Median thickness ({unit})": _r(s["median"]),
                    f"SD ({unit})": _r(s["sd"]),
                    f"Min ({unit})": _r(s["min"]),
                    f"Max ({unit})": _r(s["max"]),
                    "Overlay file": str(ov),
                })
                for seg in t.segments:
                    thick_all.append({
                        **{k: common[k] for k in ("File", "Field", "Chip", "Channel")},
                        "Myotube": seg["myotube"],
                        f"Thickness ({unit})": _r(seg["thickness"]),
                        f"Length ({unit})": _r(seg["length"]),
                        "x (px in chip)": round(seg["x_px"], 1),
                        "y (px in chip)": round(seg["y_px"], 1),
                    })
                if s["n_myotubes"]:
                    parts.append(f"thickness {s['mean']:.1f} {unit} (n={s['n_myotubes']})")
                else:
                    parts.append("no myotubes measured")
            except Exception as exc:
                LOGGER.warning("Thickness failed for %s chip %s: %s", file_name, chip.index, exc)
                parts.append("thickness failed")
        text = ", ".join(parts)
        texts.append(f"Chip {chip.index}: {text}" if len(chips) > 1 else text)

    overlay_png = ""
    if settings.split_chips or used_areas:
        base_rgb = make_composite([(n, img, ranges[n]) for n, img in channels], infos)
        overlay_png = str(details / f"{base}_chips.png")
        ov_img = chip_overlay(base_rgb, chips if settings.split_chips else [], used_areas)
        # The overlay is shrunk for very large images: scale the bar with it.
        ov_px = pixel_size_um * w / ov_img.shape[1] if pixel_size_um else None
        _save_png(ov_img / 255.0, Path(overlay_png), ov_px)
    directionality_png = ""
    if curves:
        directionality_png = str(details / f"{base}_directionality.png")
        _plot_all(curves, Path(directionality_png), f"{file_name}  ({target})")
    general_png = ""
    if gen_canvas is not None:
        general_png = str(details / f"{base}_nuclei_area.png")
        _save_png(gen_canvas, Path(general_png), pixel_size_um, also_plain=plain_pictures)
    thickness_png = ""
    if thick_canvas is not None:
        thickness_png = str(details / f"{base}_thickness.png")
        _save_png(thick_canvas, Path(thickness_png), pixel_size_um, also_plain=plain_pictures)

    return {
        "epsilon_rows": eps_rows,
        "thickness_rows": thick_rows,
        "thickness_all": thick_all,
        "histogram_rows": hist_rows,
        "chips": len(chips),
        "chip_files": chip_files,
        "overlay_png": overlay_png,
        "directionality_png": directionality_png,
        "thickness_png": thickness_png,
        "general_rows": gen_rows,
        "general_png": general_png,
        "areas": used_areas,
        "analysis_channel": target or "",
        "text": " | ".join(t for t in texts if t) + (f" | rotated {rotation:g}°" if rotation else ""),
    }


def _r(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 3)
