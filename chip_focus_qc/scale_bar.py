"""Scale bar burned into the viewing pictures (PNG).

Only the PNG pictures get a bar. The TIFF files stay untouched data and carry the pixel
size instead, so Fiji shows the scale itself (Analyze > Tools > Scale Bar).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

NICE_STEPS = (1, 2, 5)
TARGET_FRACTION = 0.18  # bar length ~ 18% of the picture width
MIN_WIDTH_PX = 120      # pictures narrower than this get no bar


def nice_length_um(field_width_um: float, fraction: float = TARGET_FRACTION) -> float:
    """Largest 1-2-5 x 10^n length (µm) not longer than ``fraction`` of the field width."""

    target = max(field_width_um * fraction, 1e-6)
    exp = math.floor(math.log10(target))
    best = 10.0 ** exp
    for step in NICE_STEPS:
        value = step * 10.0 ** exp
        if value <= target:
            best = value
    return best


def label_for(length_um: float) -> str:
    if length_um >= 1000:
        mm = length_um / 1000.0
        return f"{mm:g} mm"
    return f"{length_um:g} µm"


@lru_cache(maxsize=16)
def _font(size: int):
    from PIL import ImageFont

    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def draw_scale_bar(image, pixel_size_um: float | None):
    """Draw a white bar with its length on a PIL image (in place), bottom-right.

    A thin dark outline keeps it readable on bright brightfield backgrounds.
    Returns the box (x0, y0, x1, y1) covering bar and label, or None when no bar was drawn."""

    from PIL import ImageDraw

    if not pixel_size_um or pixel_size_um <= 0:
        return None
    w, h = image.size
    if w < MIN_WIDTH_PX or h < MIN_WIDTH_PX // 2:
        return None
    length_um = nice_length_um(w * pixel_size_um)
    bar_px = int(round(length_um / pixel_size_um))
    if bar_px < 4:
        return None
    short = min(w, h)
    thick = max(3, int(round(short / 120)))
    margin = max(6, int(round(short / 30)))
    font_size = max(11, int(round(short / 28)))
    outline = max(1, thick // 3)

    mode = image.mode
    white = 255 if mode == "L" else (255, 255, 255)
    black = 0 if mode == "L" else (0, 0, 0)
    draw = ImageDraw.Draw(image)
    # PIL rectangles include both end points: x0..x1 inclusive is exactly bar_px pixels.
    x1 = w - margin
    x0 = x1 - bar_px + 1
    y1 = h - margin
    y0 = y1 - thick
    draw.rectangle((x0 - outline, y0 - outline, x1 + outline, y1 + outline), fill=black)
    draw.rectangle((x0, y0, x1, y1), fill=white)

    text = label_for(length_um)
    font = _font(font_size)
    stroke = max(1, font_size // 10)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font, stroke_width=stroke)
    tx = (x0 + x1) / 2 - (right - left) / 2 - left
    ty = y0 - outline - 3 - (bottom - top) - top
    box = [x0 - outline - 1, y0 - outline - 1, x1 + outline + 2, y1 + outline + 2]
    if ty < 0:
        return box
    draw.text((tx, ty), text, font=font, fill=white, stroke_width=stroke, stroke_fill=black)
    tb = draw.textbbox((tx, ty), text, font=font, stroke_width=stroke)
    return [int(min(box[0], tb[0]) - 1), int(min(box[1], tb[1]) - 1), int(max(box[2], tb[2]) + 1),
            int(max(box[3], tb[3]) + 1)]


def with_scale_bar(array8: np.ndarray, pixel_size_um: float | None) -> np.ndarray:
    """``array8``: uint8 grey (H, W) or RGB (H, W, 3). Returns a copy with the bar."""

    from PIL import Image

    if not pixel_size_um:
        return array8
    img = Image.fromarray(array8)
    draw_scale_bar(img, pixel_size_um)
    return np.asarray(img)
