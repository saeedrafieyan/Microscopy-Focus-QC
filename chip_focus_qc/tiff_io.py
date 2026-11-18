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


def _pixel_size_um(tif, page) -> float | None:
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


def iter_tiff_fields(file_path: Path) -> Iterator[ND2Field]:
    import tifffile

    file_path = Path(file_path)
    with tifffile.TiffFile(file_path) as tif:
        series = tif.series[0]
        axes = series.axes.upper()
        data = series.asarray()
        page = tif.pages[0]
        pixel = _pixel_size_um(tif, page)
        dtype = str(data.dtype)

    # Normalise to (T, Z, C, Y, X).
    arr = np.asarray(data)
    rgb = "S" in axes and arr.shape[axes.index("S")] in (3, 4)
    for gen in ("I", "Q"):
        if gen in axes:
            n = arr.shape[axes.index(gen)]
            target = "C" if (n <= MAX_PAGES_AS_CHANNELS and "C" not in axes) else ("Z" if "Z" not in axes else "T")
            axes = axes.replace(gen, target)
    if "S" in axes:
        if "C" in axes:  # both: fold samples into channels
            arr = np.moveaxis(arr, axes.index("S"), axes.index("C") + 1)
            axes = axes.replace("S", "")
            ci = axes.index("C")
            arr = arr.reshape(arr.shape[:ci] + (-1,) + arr.shape[ci + 2:])
        else:
            axes = axes.replace("S", "C")
        if arr.shape[axes.index("C")] == 4:  # drop alpha
            arr = np.take(arr, [0, 1, 2], axis=axes.index("C"))
    for ax in "TZC":
        if ax not in axes:
            arr = arr[np.newaxis]
            axes = ax + axes
    # Collapse unknown extra axes by taking the first index.
    for a in list(axes):
        if a not in "TZCYX":
            arr = np.take(arr, 0, axis=axes.index(a))
            axes = axes.replace(a, "")
    arr = np.transpose(arr, [axes.index(a) for a in "TZCYX"])
    n_t, n_z, n_c = arr.shape[:3]
    with tifffile.TiffFile(file_path) as tif:
        names = _channel_names(tif, n_c, rgb)

    for t in range(n_t):
        def _load(c: int, t=t) -> np.ndarray:
            return arr[t, :, c].astype(np.float32)

        yield ND2Field(
            file_path=file_path, time_index=t, position_index=None, extra_indices={},
            channel_names=names, num_z=n_z, pixel_size_um=pixel,
            source_dtype=dtype if dtype.startswith("uint") else "float32",
            multi_time=n_t > 1, multi_position=False, num_times=n_t, num_positions=1, _loader=_load,
        )


def describe(path: Path) -> str:
    """Short human description of a TIFF's layout (used in tests/logs)."""

    fields = list(iter_tiff_fields(path))
    f = fields[0]
    return json.dumps({"fields": len(fields), "z": f.num_z, "channels": f.channel_names, "pixel_um": f.pixel_size_um})
