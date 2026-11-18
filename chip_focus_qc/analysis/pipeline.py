"""Per-image analysis after focusing: chip splitting, orientation (epsilon) and thickness.

For each focused image (all channels):
  * split into chips and save every chip/channel as its own TIFF + PNG
    (``Chips/<file>_chip<k>_<channel>.tif``), plus a numbered overlay for checking;
  * on the myosin channel of each chip: ImageJ preprocessing chain -> Directionality
    histogram -> CODF fit -> epsilon, and myotube thickness.

Results are rows for three tables (written by focus_images):
  epsilon_summary.csv, myotube_thickness_summary.csv, myotube_thickness_all.csv
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from chip_focus_qc.analysis.chips import Chip, chip_overlay, detect_chips
from chip_focus_qc.analysis.directionality import directionality
from chip_focus_qc.analysis.epsilon import codf_kernel, fit_epsilon
from chip_focus_qc.analysis.preprocess import PreprocessSettings, preprocess
from chip_focus_qc.analysis.thickness import measure_thickness, thickness_overlay

LOGGER = logging.getLogger(__name__)

CHIPS_DIR = "Chips"
MYOSIN_KEYS = ("myosin", "fitc", "gfp", "488", "green", "mhc")


@dataclass(slots=True)
class AnalysisSettings:
    enabled: bool = False
    split_chips: bool = True
    expected_chips: int | None = None  # None = detect automatically
    orientation: bool = True
    thickness: bool = True
    analysis_channel: str = "auto"  # "auto" = myosin/FITC channel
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


def pick_analysis_channel(names: list[str], requested: str = "auto") -> str | None:
    """The channel to measure: the requested one, else the myosin/FITC channel."""

    from chip_focus_qc.focus_images import is_transmitted

    if requested and requested != "auto":
        for n in names:
            if n.lower() == requested.lower():
                return n
    for n in names:
        if any(k in n.lower() for k in MYOSIN_KEYS):
            return n
    fluor = [n for n in names if not is_transmitted(n)]
    if len(fluor) == 1:
        return fluor[0]
    if len(names) == 1:
        return names[0]
    return None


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
) -> dict:
    """Run chip splitting + measurements. Returns rows for the three tables and a
    short human-readable text for the summary."""

    from chip_focus_qc.focus_images import (
        DETAILS_DIR, _display_range, _safe, _save_png, _save_tiff, _to_unit, is_transmitted, make_composite,
    )

    details = out_dir / DETAILS_DIR
    chips_dir = out_dir / CHIPS_DIR
    h, w = channels[0][1].shape
    chips = (detect_chips(channels, pixel_size_um, settings.expected_chips)
             if settings.split_chips else [Chip(1, 0, h, 0, w)])
    ranges = {n: _display_range(img, is_transmitted(n)) for n, img in channels}
    overlay_png = ""
    if settings.split_chips:
        base_rgb = make_composite([(n, img, ranges[n]) for n, img in channels])
        overlay_png = str(details / f"{base}_chips.png")
        _save_png(chip_overlay(base_rgb, chips) / 255.0, Path(overlay_png))

    target = pick_analysis_channel([n for n, _ in channels], settings.analysis_channel)
    eps_rows, thick_rows, thick_all = [], [], []
    chip_files: dict[str, dict[str, str]] = {}
    texts = []
    steps = settings.preprocess.describe()
    params = json.dumps(settings.preprocess.as_dict())

    for chip in chips:
        tag = f"{base}_chip{chip.index}" if settings.split_chips else base
        files = {}
        for name, img in channels:
            crop = chip.crop(img)
            if settings.split_chips:
                tif = chips_dir / f"{tag}_{_safe(name)}.tif"
                _save_tiff(crop, tif, source_dtype, pixel_size_um)
                _save_png(_to_unit(crop, *ranges[name]), tif.with_suffix(".png"))
                files[name] = str(tif)
        chip_files[str(chip.index)] = files
        common = {"File": file_name, "Field": field_label, "Chip": chip.index, "Channel": target or "",
                  "chip_box_xyxy": f"{chip.x0},{chip.y0},{chip.x1},{chip.y1}"}
        if target is None:
            texts.append(f"Chip {chip.index}: no myosin channel found")
            continue
        img = chip.crop(dict(channels)[target])
        parts: list[str] = []

        if settings.orientation:
            try:
                pre = preprocess(img, settings.preprocess)
                d = directionality(pre)
                e = fit_epsilon(d.directions_deg, d.histogram)
                hist_csv = details / "directionality" / f"{tag}_{_safe(target)}_directionality.csv"
                hist_csv.parent.mkdir(parents=True, exist_ok=True)
                table = d.table()
                table["CODF fit"] = e.amplitude * codf_kernel(d.directions_deg, e.epsilon, e.preferred_angle_deg)
                table.to_csv(hist_csv, index=False, encoding="utf-8-sig")
                plot = hist_csv.with_suffix(".png")
                _plot_directionality(d.directions_deg, d.histogram, None, e, plot, f"{tag} ({target})")
                eps_rows.append({
                    **common,
                    "Epsilon": round(e.epsilon, 5),
                    "Preferred angle (deg)": round(e.preferred_angle_deg, 2),
                    "Fit R2": round(e.r_squared, 5),
                    "Fiji direction (deg)": round(d.direction_deg, 2),
                    "Fiji dispersion (deg)": round(d.dispersion_deg, 2),
                    "Fiji amount": round(d.amount, 4),
                    "Fiji goodness": round(d.goodness, 4),
                    "Steps used": steps,
                    "Parameters": params,
                    "Histogram file": str(hist_csv),
                    "Plot file": str(plot),
                })
                parts.append(f"ε = {e.epsilon:.3f}")
            except Exception as exc:  # one bad chip must not stop the rest
                LOGGER.warning("Orientation failed for %s chip %s: %s", file_name, chip.index, exc)
                eps_rows.append({**common, "Epsilon": "", "Steps used": steps, "Parameters": params,
                                 "Note": f"failed: {exc}"})
                parts.append("ε failed")

        if settings.thickness:
            try:
                t = measure_thickness(img, pixel_size_um)
                s = t.summary()
                ov = details / "thickness" / f"{tag}_{_safe(target)}_thickness.png"
                _save_png(thickness_overlay(img, t), ov)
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

    return {
        "epsilon_rows": eps_rows,
        "thickness_rows": thick_rows,
        "thickness_all": thick_all,
        "chips": len(chips),
        "chip_files": chip_files,
        "overlay_png": overlay_png,
        "analysis_channel": target or "",
        "text": " | ".join(t for t in texts if t),
    }


def _r(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 3)
