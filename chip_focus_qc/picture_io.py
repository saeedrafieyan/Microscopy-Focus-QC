"""Already-focused pictures (PNG / JPEG) as single-plane fields, e.g. to measure them again.

* Grey pictures are one channel. Whether it is fluorescence or brightfield is decided from
  the picture itself (dark background = fluorescence), unless this program saved it: then
  the channel name and type are stored in the PNG.
* Colour pictures are split into Red / Green / Blue (empty colours are left out). Blue is
  taken as the nuclear stain.
* Pixel size: stored in the PNG by this program, else from a TIFF with the same name next to
  it (this program saves both), else unknown (thickness is then given in pixels).
* A scale bar drawn by this program is removed before measuring.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np

from chip_focus_qc.nd2_io import ND2Field

PICTURE_SUFFIXES = (".png", ".jpg", ".jpeg")
#: PNG text keys written by focus_images._save_png
KEY_PIXEL = "MFQC pixel size um"
KEY_CHANNEL = "MFQC channel"
KEY_SCALE_BAR = "MFQC scale bar box"
DARK_BACKGROUND = 0.35  # median below this share of the bright end = fluorescence


def is_picture(path: Path) -> bool:
    return Path(path).suffix.lower() in PICTURE_SUFFIXES


def _sibling_pixel_size(path: Path) -> float | None:
    for suffix in (".tif", ".tiff"):
        tif_path = path.with_suffix(suffix)
        if tif_path.exists():
            try:
                import tifffile

                from chip_focus_qc.tiff_io import _pixel_size_um

                with tifffile.TiffFile(tif_path) as t:
                    return _pixel_size_um(t, t.pages[0])
            except Exception:
                return None
    return None


def _erase_box(arr: np.ndarray, box) -> None:
    """Fill the scale bar box with the typical value around it (in place)."""

    h, w = arr.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return
    pad = max(4, (y1 - y0) // 3)
    ring = arr[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]
    mask = np.ones(ring.shape[:2], bool)
    mask[(y0 - max(0, y0 - pad)):(y1 - max(0, y0 - pad)), (x0 - max(0, x0 - pad)):(x1 - max(0, x0 - pad))] = False
    fill = np.median(ring[mask], axis=0) if mask.any() else 0
    arr[y0:y1, x0:x1] = fill


def _grey_info(plane: np.ndarray):
    from chip_focus_qc.channels import ChannelInfo

    hi = float(np.percentile(plane, 99.5)) or 1.0
    dark = float(np.median(plane)) < DARK_BACKGROUND * hi
    return ChannelInfo(transmitted=not dark, color=(1.0, 1.0, 1.0) if dark else None, nuclear=False,
                       source="picture")


def read_picture(path: Path) -> tuple[np.ndarray, list[str], float | None, str, dict]:
    """(T=1, Z=1, C, Y, X) data, channel names, pixel size (um), dtype, channel infos."""

    from PIL import Image

    from chip_focus_qc.channels import ChannelInfo

    path = Path(path)
    with Image.open(path) as img:
        text = dict(getattr(img, "text", {}) or {})
        mode = img.mode
        if mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            arr = np.asarray(img)
        elif mode in ("L", "LA", "1"):
            arr = np.asarray(img.convert("L"))
        else:
            arr = np.asarray(img.convert("RGB"))
    arr = np.array(arr)  # writable copy
    if text.get(KEY_SCALE_BAR):
        try:
            _erase_box(arr, json.loads(text[KEY_SCALE_BAR]))
        except Exception:
            pass
    try:
        pixel = float(text[KEY_PIXEL]) if text.get(KEY_PIXEL) else None
    except ValueError:
        pixel = None
    pixel = pixel or _sibling_pixel_size(path)

    if arr.ndim == 3 and np.ptp(arr.astype(np.int16), axis=2).max() <= 2:
        arr = arr[..., 0]  # grey picture stored as RGB
    stored = {}
    if text.get(KEY_CHANNEL):
        try:
            stored = json.loads(text[KEY_CHANNEL])
        except ValueError:
            stored = {}
    if arr.ndim == 2:
        name = str(stored.get("name") or "Picture")
        info = (ChannelInfo.from_dict(stored["info"]) if isinstance(stored.get("info"), dict)
                else _grey_info(arr))
        planes, names, infos = [arr], [name], {name: info}
    else:
        colours = (("Red", (1.0, 0.0, 0.0), False), ("Green", (0.0, 1.0, 0.0), False),
                   ("Blue", (0.0, 0.35, 1.0), True))
        planes, names, infos = [], [], {}
        for i, (name, colour, nuclear) in enumerate(colours):
            plane = arr[..., i]
            if plane.max() == 0:
                continue
            planes.append(plane)
            names.append(name)
            infos[name] = ChannelInfo(False, colour, nuclear, source="picture")
        if not planes:
            planes, names, infos = [arr[..., 1]], ["Green"], {"Green": ChannelInfo(False, (0.0, 1.0, 0.0))}
    data = np.stack(planes)[np.newaxis, np.newaxis]  # T, Z, C, Y, X
    dtype = str(data.dtype) if str(data.dtype).startswith("uint") else "float32"
    return data, names, pixel, dtype, infos


def iter_picture_fields(path: Path) -> Iterator[ND2Field]:
    path = Path(path)
    data, names, pixel, dtype, infos = read_picture(path)

    def _load(c: int) -> np.ndarray:
        return data[0, :, c]

    yield ND2Field(
        file_path=path, time_index=0, position_index=None, extra_indices={}, channel_names=names,
        channel_info=infos, num_z=1, pixel_size_um=pixel, source_dtype=dtype, multi_time=False,
        multi_position=False, num_times=1, num_positions=1, _loader=_load,
    )
