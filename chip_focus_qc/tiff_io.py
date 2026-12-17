"""TIFF input (single images, multi-page and multi-channel stacks) as ND2Field objects.

Axis layout comes from tifffile (ImageJ hyperstack / OME metadata). Pages without a
declared meaning (axis 'I'/'Q') are treated as channels when there are at most
``MAX_PAGES_AS_CHANNELS`` of them (e.g. a 3-channel export), otherwise as a z-stack.
RGB images are split into Red / Green / Blue channels.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from chip_focus_qc.nd2_io import ND2Field

TIFF_SUFFIXES = (".tif", ".tiff")
MAX_PAGES_AS_CHANNELS = 6
_UNIT_TO_UM = {"um": 1.0, "micron": 1.0, "microns": 1.0, "µm": 1.0, "\\u00b5m": 1.0, "nm": 1e-3, "mm": 1e3,
               "cm": 1e4, "m": 1e6}


def is_tiff(path: Path) -> bool:
    return Path(path).suffix.lower() in TIFF_SUFFIXES


#: Resolutions of at most this many pixels per inch are screen/print settings written by ordinary
#: software (72, 96, 300 dpi ...), not a microscope calibration (that would be >= 21 um per pixel).
MAX_PRINT_DPI = 1200.0


def _ome_pixel_size_um(tif) -> float | None:
    try:
        if not tif.is_ome:
            return None
        xml = tif.ome_metadata or ""
        m = re.search(r'<(?:\w+:)?Pixels\b[^>]*', xml)
        if not m:
            return None
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(0)))
        size = float(attrs.get("PhysicalSizeX", "") or 0)
        if size <= 0:
            return None
        unit = attrs.get("PhysicalSizeXUnit", "\u00b5m").strip().lower().replace("\u03bc", "\u00b5")
        factor = {"\u00b5m": 1.0, "um": 1.0, "micron": 1.0, "nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6}.get(unit)
        return size * factor if factor else None
    except Exception:
        return None


def _pixel_size_um(tif, page) -> float | None:
    """Pixel size in um: OME PhysicalSizeX, else the resolution tags with ImageJ's unit, else the
    resolution tags in inch/cm, unless they are only a screen/print setting (then unknown)."""

    ome = _ome_pixel_size_um(tif)
    if ome:
        return ome
    try:
        ij = tif.imagej_metadata or {}
        res = page.tags.get("XResolution")
        if res is None:
            return None
        num, den = res.value
        if not num:
            return None
        per_unit = num / den  # pixels per unit
        unit = str(ij.get("unit", "")).strip().lower()
        if unit in _UNIT_TO_UM:
            return _UNIT_TO_UM[unit] / per_unit
        ru = page.tags.get("ResolutionUnit")
        ru = int(ru.value) if ru is not None else 1
        per_inch = per_unit * (2.54 if ru == 3 else 1.0)
        if ru in (2, 3) and per_inch <= MAX_PRINT_DPI:
            return None  # e.g. 72 dpi from an image editor: no calibration
        if ru == 3:  # centimetre
            return 1e4 / per_unit
        if ru == 2:  # inch
            return 25400.0 / per_unit
    except Exception:
        return None
    return None


def _channel_names(tif, n: int, rgb: bool) -> list[str]:
    if rgb and n == 3:
        return ["Red", "Green", "Blue"]
    names: list[str] = []
    try:
        if tif.is_ome:
            names = re.findall(r'<Channel[^>]*\sName="([^"]+)"', tif.ome_metadata or "")
    except Exception:
        names = []
    if len(names) != n:
        try:
            labels = (tif.imagej_metadata or {}).get("Labels") or []
            if len(labels) >= n and all(labels[:n]):
                names = [str(x) for x in labels[:n]]
        except Exception:
            pass
    if len(names) != n:
        names = [f"C{i + 1}" for i in range(n)]
    seen: dict[str, int] = {}
    out = []
    for nme in names:
        nme = re.sub(r"\s+", " ", nme).strip() or "C"
        seen[nme] = seen.get(nme, 0) + 1
        out.append(nme if seen[nme] == 1 else f"{nme}{seen[nme]}")
    return out


MIN_SIDE = 8  # an image side smaller than this means the axes were misread


def _normalise(arr: np.ndarray, axes: str) -> tuple[np.ndarray, bool]:
    """(T, Z, C, Y, X) array from a tifffile series; second value: RGB input."""

    axes = axes.upper()
    rgb = "S" in axes and arr.shape[axes.index("S")] in (3, 4)
    for gen in ("I", "Q"):
        while gen in axes:
            n = arr.shape[axes.index(gen)]
            if n <= MAX_PAGES_AS_CHANNELS and "C" not in axes and not rgb:
                target = "C"
            elif "Z" not in axes:
                target = "Z"
            elif "T" not in axes:
                target = "T"
            else:
                target = "E"  # extra axis: first index is used
            i = axes.index(gen)
            axes = axes[:i] + target + axes[i + 1:]
    if "S" in axes:
        if rgb and "C" in axes and "Z" not in axes:
            # ImageJ has no multi-channel RGB: an RGB stack's page axis is depth.
            i = axes.index("C")
            axes = axes[:i] + "Z" + axes[i + 1:]
        if "C" in axes:  # both: fold samples into channels
            arr = np.moveaxis(arr, axes.index("S"), axes.index("C") + 1)
            axes = axes.replace("S", "")
            ci = axes.index("C")
            arr = arr.reshape(arr.shape[:ci] + (-1,) + arr.shape[ci + 2:])
        else:
            axes = axes.replace("S", "C")
        if rgb and arr.shape[axes.index("C")] == 4:  # drop alpha
            arr = np.take(arr, [0, 1, 2], axis=axes.index("C"))
    for ax in "TZC":
        if ax not in axes:
            arr = arr[np.newaxis]
            axes = ax + axes
    # Collapse unknown extra axes by taking the first index.
    for a in list(axes):
        if a not in "TZCYX" and a in axes:
            arr = np.take(arr, 0, axis=axes.index(a))
            axes = axes.replace(a, "", 1)
    return np.transpose(arr, [axes.index(a) for a in "TZCYX"]), rgb


def _from_pages(tif) -> tuple[np.ndarray, bool]:
    """Fallback: every page is one plane (or an RGB plane); pages are a z-stack, or
    channels when there are only a few of them."""

    planes = [p.asarray() for p in tif.pages]
    shapes = {pl.shape for pl in planes}
    if len(shapes) != 1:
        planes = [planes[0]]  # mixed page sizes (thumbnails, pyramids): first page only
    first = planes[0]
    if first.ndim == 3 and first.shape[-1] in (3, 4):  # RGB pages
        data = np.stack([pl[..., :3] for pl in planes])  # Z, Y, X, S
        return np.moveaxis(data, -1, 1)[np.newaxis], True  # T, Z, C, Y, X
    if first.ndim != 2:
        raise ValueError(f"unsupported page shape {first.shape}")
    data = np.stack(planes)
    if 1 < len(planes) <= MAX_PAGES_AS_CHANNELS:
        return data[np.newaxis, np.newaxis], False  # T, Z=1, C, Y, X
    return data[np.newaxis, :, np.newaxis], False  # T, Z, C=1, Y, X


def read_tiff(file_path: Path) -> tuple[np.ndarray, list[str], float | None, str]:
    """(T, Z, C, Y, X) data, channel names, pixel size (um), source dtype."""

    import tifffile

    file_path = Path(file_path)
    with tifffile.TiffFile(file_path) as tif:
        page = tif.pages[0]
        pixel = _pixel_size_um(tif, page)
        arr = rgb = None
        problem = ""
        try:
            series = tif.series[0]
            arr, rgb = _normalise(np.asarray(series.asarray()), series.axes)
            if min(arr.shape[-2:]) < MIN_SIDE:
                problem = f"axes {series.axes}, shape {series.shape}"
                arr = None
        except Exception as exc:  # unusual metadata: fall back to reading pages
            problem = f"{type(exc).__name__}: {exc}"
            arr = None
        if arr is None:
            try:
                arr, rgb = _from_pages(tif)
            except Exception as exc:
                raise ValueError(f"could not understand the TIFF layout ({problem or exc})") from exc
            if min(arr.shape[-2:]) < MIN_SIDE:
                raise ValueError(f"the image is only {arr.shape[-2]} x {arr.shape[-1]} pixels ({problem})")
        names = _channel_names(tif, arr.shape[2], rgb)
        from chip_focus_qc.channels import tiff_channel_info

        info = tiff_channel_info(tif, names, bool(rgb))
    dtype = str(arr.dtype)
    if dtype == "bool":
        arr = arr.astype(np.uint8)
        dtype = "uint8"
    return arr, names, pixel, dtype, info


def iter_tiff_fields(file_path: Path) -> Iterator[ND2Field]:
    file_path = Path(file_path)
    arr, names, pixel, dtype, info = read_tiff(file_path)
    n_t, n_z, n_c = arr.shape[:3]
    for t in range(n_t):
        def _load(c: int, t=t) -> np.ndarray:
            return arr[t, :, c]

        yield ND2Field(
            file_path=file_path, time_index=t, position_index=None, extra_indices={},
            channel_names=names, channel_info=info, num_z=n_z, pixel_size_um=pixel,
            source_dtype=dtype if dtype.startswith("uint") else "float32",
            multi_time=n_t > 1, multi_position=False, num_times=n_t, num_positions=1, _loader=_load,
        )


def describe(path: Path) -> str:
    """Short human description of a TIFF's layout (used in tests/logs)."""

    fields = list(iter_tiff_fields(path))
    f = fields[0]
    return json.dumps({"fields": len(fields), "z": f.num_z, "channels": f.channel_names, "pixel_um": f.pixel_size_um})
