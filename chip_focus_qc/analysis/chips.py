"""Find the separate chips (tissue regions) in one image so each can be saved and analysed.

Steps, on a downsampled copy (<= 1024 px):
  1. tissue signal = per-channel robust-normalised intensity (fluorescence) or local
     texture (brightfield), maximum over channels, smoothed;
  2. Otsu threshold, closing, hole filling, removal of small specks;
  3. pieces of the same tissue that lie close together are merged;
  4. if the user says how many chips to expect: keep the largest N regions, or split
     along the chip row at the deepest gaps in the tissue profile when fewer are found;
  5. chips are numbered left-to-right (or top-to-bottom when they are stacked).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_DIM = 1024
MERGE_GAP_UM = 30.0
MARGIN_UM = 25.0
MIN_AREA_FRACTION = 0.01


@dataclass(slots=True)
class Chip:
    index: int  # 1-based, in reading order
    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def slices(self):
        return slice(self.y0, self.y1), slice(self.x0, self.x1)

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.y0:self.y1, self.x0:self.x1]


def _tissue_signal(channels: list[tuple[str, np.ndarray]], step: int, infos: dict | None = None) -> np.ndarray:
    from scipy import ndimage

    from chip_focus_qc.focus_images import is_transmitted

    layers = []
    for name, img in channels:
        small = np.asarray(img, dtype=np.float32)[::step, ::step]
        if is_transmitted(name, infos):
            sm = ndimage.gaussian_filter(small, 1.0)
            small = np.sqrt(np.maximum(ndimage.uniform_filter(sm * sm, 9) - ndimage.uniform_filter(sm, 9) ** 2, 0))
        lo, hi = np.percentile(small, (1, 99.5))
        layers.append(np.clip((small - lo) / max(hi - lo, 1e-6), 0, 1))
    return np.max(np.stack(layers), axis=0)


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=256)
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    w = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(edges[int(np.argmax(between)) + 1])


def _boxes_from_labels(lab: np.ndarray, n: int) -> list[list[int]]:
    from scipy import ndimage

    boxes = []
    for sl in ndimage.find_objects(lab)[:n]:
        if sl is not None:
            boxes.append([sl[0].start, sl[0].stop, sl[1].start, sl[1].stop])
    return boxes


def _merge_close(boxes: list[list[int]], gap: float) -> list[list[int]]:
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if (a[0] - gap < b[1] and b[0] - gap < a[1]) and (a[2] - gap < b[3] and b[2] - gap < a[3]):
                    boxes[i] = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes


def _split_by_profile(mask: np.ndarray, expected: int) -> list[list[int]]:
    """Cut the tissue row into ``expected`` parts at the deepest gaps of its profile."""

    from scipy import ndimage

    best = None
    for axis in (0, 1):  # 0: chips stacked vertically, 1: side by side
        prof = ndimage.uniform_filter1d(mask.mean(axis=1 - axis).astype(np.float64), max(3, mask.shape[axis] // 50))
        idx = np.nonzero(prof > 0.02)[0]
        if idx.size == 0:
            continue
        lo, hi = int(idx[0]), int(idx[-1]) + 1
        seg = prof[lo:hi]
        min_sep = max(1, (hi - lo) // (expected * 2))
        cuts: list[int] = []
        order = np.argsort(seg)
        for k in order:
            if all(abs(int(k) - c) >= min_sep for c in cuts) and min_sep <= k <= len(seg) - min_sep:
                cuts.append(int(k))
            if len(cuts) == expected - 1:
                break
        if len(cuts) != expected - 1:
            continue
        depth = float(np.mean(seg[cuts])) / max(float(seg.max()), 1e-9)
        if best is None or depth < best[0]:
            best = (depth, axis, lo, hi, sorted(cuts))
    if best is None:
        return []
    _, axis, lo, hi, cuts = best
    edges = [lo] + [lo + c for c in cuts] + [hi]
    boxes = []
    for a, b in zip(edges[:-1], edges[1:]):
        part = mask[a:b, :] if axis == 0 else mask[:, a:b]
        ys, xs = np.nonzero(part)
        if ys.size == 0:
            continue
        if axis == 0:
            boxes.append([a + int(ys.min()), a + int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1])
        else:
            boxes.append([int(ys.min()), int(ys.max()) + 1, a + int(xs.min()), a + int(xs.max()) + 1])
    return boxes


def _all_transmitted(channels: list[tuple[str, np.ndarray]], infos: dict | None = None) -> bool:
    from chip_focus_qc.focus_images import is_transmitted

    return all(is_transmitted(n, infos) for n, _ in channels)


def _brightfield_objects(image: np.ndarray, step: int, px: float) -> np.ndarray:
    """Chip/tissue mask for brightfield: the chips are brighter or more textured than the
    dark, smooth walls around them (after removing uneven illumination). Downsampled."""

    from scipy import ndimage

    small = np.asarray(image, dtype=np.float32)[::step, ::step]
    big = 120.0 / px
    m = ndimage.gaussian_filter(small, 10.0 / px)
    m = m - ndimage.gaussian_filter(m, big)
    tex = ndimage.gaussian_filter(ndimage.gaussian_gradient_magnitude(small, 1.0), 10.0 / px)
    tex = tex - ndimage.gaussian_filter(tex, big)
    obj = (m > np.percentile(m, 40)) | (tex > np.percentile(tex, 60))
    r = max(1, int(round(30.0 / px)))
    obj = ndimage.binary_opening(obj, structure=np.ones((2 * r + 1, 2 * r + 1)))
    return ndimage.binary_fill_holes(obj)


def _narrowing(mask: np.ndarray) -> float:
    """How much narrower the middle of the largest object is than its ends (along x):
    max span / span in the middle third; dumbbell chips give clearly > 1."""

    from scipy import ndimage

    lab, n = ndimage.label(mask)
    if n == 0:
        return 0.0
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    m = lab == (int(np.argmax(sizes)) + 1)
    span = m.sum(axis=0).astype(np.float64)
    cols = np.nonzero(span)[0]
    if cols.size < 10:
        return 0.0
    lo, hi = int(cols[0]), int(cols[-1]) + 1
    third = (hi - lo) // 3
    mid = span[lo + third: hi - third]
    if mid.size == 0 or float(np.median(mid)) <= 0:
        return 0.0
    ends = max(float(span[lo:lo + third].max()), float(span[hi - third:hi].max()))
    return ends / float(np.median(mid))


def _merge_along(boxes: list[list[int]], axis: int, gap: float) -> list[list[int]]:
    """Merge pieces of one chip that were cut apart (overlapping or nearly touching
    along the stacking axis)."""

    k0, k1 = (0, 1) if axis == 0 else (2, 3)
    out: list[list[int]] = []
    for b in sorted(boxes, key=lambda b: b[k0]):
        if out and b[k0] - out[-1][k1] < gap:
            a = out[-1]
            out[-1] = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
        else:
            out.append(list(b))
    return out


def _drop_partial(boxes: list[list[int]], axis: int, size: int) -> list[list[int]]:
    """Drop chips cut off by the image edge (clearly shorter than the complete ones)."""

    k0, k1 = (0, 1) if axis == 0 else (2, 3)
    edge = [b[k0] <= 1 or b[k1] >= size - 1 for b in boxes]
    full = [b[k1] - b[k0] for b, e in zip(boxes, edge) if not e]
    if not full:
        return boxes
    ref = float(np.median(full))
    return [b for b, e in zip(boxes, edge) if not e or (b[k1] - b[k0]) >= 0.7 * ref]


def brightfield_chip_mask(image: np.ndarray, pixel_size_um: float | None, chip: "Chip") -> tuple[np.ndarray, int]:
    """Brightfield chip mask computed on the whole image (so illumination correction has
    context), cropped to ``chip``; returns (downsampled mask, step)."""

    h, w = image.shape
    step = max(1, int(np.ceil(max(h, w) / MAX_DIM)))
    obj = _brightfield_objects(image, step, (pixel_size_um or 0.74) * step)
    return obj[chip.y0 // step: -(-chip.y1 // step), chip.x0 // step: -(-chip.x1 // step)], step


def _brightfield_chips(image: np.ndarray, px: float) -> list[list[int]]:
    """Dumbbell-shaped chips in a brightfield image (downsampled boxes y0, y1, x0, x1).

    The chip mask is cut into bands at the dark walls between them (minima of the mask
    profile across the chip row); a band is a chip when its object is long and narrow in
    the middle (the channel between the wells). Bands with pillars or other structures
    are not dumbbell-shaped and are skipped."""

    from scipy import ndimage, signal

    obj = image
    best: list[list[int]] = []
    for axis in (0, 1):  # 0: chips stacked vertically (bands are rows)
        prof = ndimage.gaussian_filter1d(obj.mean(axis=1 - axis).astype(np.float64), max(1.0, 15.0 / px))
        valleys, _ = signal.find_peaks(-prof, prominence=0.15, distance=max(1, int(150.0 / px)))
        edges = [0] + [int(v) for v in valleys] + [obj.shape[axis]]
        boxes = []
        for a, b in zip(edges[:-1], edges[1:]):
            if (b - a) * px < 150.0:
                continue
            band = obj[a:b, :] if axis == 0 else obj[:, a:b].T  # chip's long axis along x
            if _narrowing(band) < MIN_NARROWING:
                continue
            ys, xs = np.nonzero(band)
            y0, y1, x0, x1 = a + int(ys.min()), a + int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            # long and spanning most of the image across the band
            if (x1 - x0) < 2 * (y1 - y0) or (x1 - x0) < 0.5 * band.shape[1]:
                continue
            boxes.append([y0, y1, x0, x1] if axis == 0 else [x0, x1, y0, y1])
        boxes = _drop_partial(boxes, axis, obj.shape[axis])
        boxes = _merge_along(boxes, axis, gap=60.0 / px)
        if len(boxes) > len(best):
            best = boxes
    return best


def detect_chips(
    channels: list[tuple[str, np.ndarray]],
    pixel_size_um: float | None = None,
    expected: int | None = None,
    infos: dict | None = None,
) -> list[Chip]:
    """Return the chips found in an image (always at least one: the whole image)."""

    from scipy import ndimage

    h, w = channels[0][1].shape
    whole = [Chip(1, 0, h, 0, w)]
    if expected == 1:
        return whole
    step = max(1, int(np.ceil(max(h, w) / MAX_DIM)))
    px = (pixel_size_um or 0.74) * step  # um per downsampled pixel
    if _all_transmitted(channels, infos):
        obj = _brightfield_objects(channels[0][1], step, px)
        boxes = _brightfield_chips(obj, px)
        if boxes and (not expected or len(boxes) >= expected):
            if expected:
                sizes = [(b[1] - b[0]) * (b[3] - b[2]) for b in boxes]
                boxes = [boxes[i] for i in np.argsort(sizes)[::-1][:expected]]
            return _number_chips(boxes, step, px, h, w)
    sig = ndimage.gaussian_filter(_tissue_signal(channels, step, infos), max(1.0, 8.0 / px))
    mask = sig > _otsu(sig)
    r = max(1, int(round(12.0 / px)))
    mask = ndimage.binary_closing(mask, structure=np.ones((2 * r + 1, 2 * r + 1)), border_value=0)
    mask = ndimage.binary_fill_holes(mask)
    lab, n = ndimage.label(mask)
    if n == 0:
        return whole
    areas = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    keep = np.nonzero(areas >= MIN_AREA_FRACTION * mask.size)[0] + 1
    order = keep[np.argsort(-areas[keep - 1])]
    relabel = np.zeros(n + 1, dtype=np.int32)
    relabel[order] = np.arange(1, order.size + 1)
    lab = relabel[lab]
    mask = lab > 0
    boxes = _merge_close(_boxes_from_labels(lab, order.size), MERGE_GAP_UM / px)

    if expected and len(boxes) > expected:
        sizes = [(b[1] - b[0]) * (b[3] - b[2]) for b in boxes]
        boxes = [boxes[i] for i in np.argsort(sizes)[::-1][:expected]]
    elif expected and len(boxes) < expected:
        split = _split_by_profile(mask, expected)
        if len(split) == expected:
            boxes = split
    if not boxes:
        return whole
    return _number_chips(boxes, step, px, h, w)


def _number_chips(boxes: list[list[int]], step: int, px: float, h: int, w: int) -> list[Chip]:
    """Downsampled boxes -> full-size chips with a margin, in reading order."""

    # Reading order along the direction in which the chips are spread out.
    cy = np.array([(b[0] + b[1]) / 2 for b in boxes])
    cx = np.array([(b[2] + b[3]) / 2 for b in boxes])
    key = cy if (len(boxes) > 1 and np.ptp(cy) > np.ptp(cx)) else cx
    margin = int(round(MARGIN_UM / px))
    chips = []
    for i, k in enumerate(np.argsort(key), start=1):
        y0, y1, x0, x1 = boxes[k]
        chips.append(Chip(
            i,
            max(0, (y0 - margin) * step), min(h, (y1 + margin) * step),
            max(0, (x0 - margin) * step), min(w, (x1 + margin) * step),
        ))
    return chips


#: central-channel detection: the channel must be clearly narrower than the wells.
MIN_NARROWING = 1.4
BRIDGE_LEVEL = 0.35  # columns whose tissue height is within this fraction above the minimum


def central_channel_box(
    channels: list[tuple[str, np.ndarray]],
    pixel_size_um: float | None = None,
    *,
    object_mask: tuple[np.ndarray, int] | None = None,
    infos: dict | None = None,
) -> tuple[int, int, int, int] | None:
    """Area of interest for orientation in one chip: the narrow channel between the two
    wells (the "bridge" of a dumbbell-shaped chip), as (x0, y0, x1, y1) in chip pixels.

    ``object_mask``: (downsampled chip mask, step), e.g. from ``brightfield_chip_mask``.

    The tissue outline is found as in ``detect_chips``; along the chip's long axis, the
    tissue height is smallest in the channel. Returns None when the chip has no clear
    narrowing (then the whole chip is used).
    """

    from scipy import ndimage

    h, w = channels[0][1].shape
    step = max(1, int(np.ceil(max(h, w) / 512)))
    px = (pixel_size_um or 0.74) * step
    if object_mask is not None:
        mask, step = object_mask
        mask = np.asarray(mask, bool)
    elif _all_transmitted(channels, infos):
        mask = _brightfield_objects(channels[0][1], step, px)
    else:
        sig = ndimage.gaussian_filter(_tissue_signal(channels, step, infos), max(1.0, 8.0 / px))
        if float(np.ptp(sig)) <= 0:
            return None
        mask = sig > _otsu(sig)
        r = max(1, int(round(12.0 / px)))
        mask = ndimage.binary_closing(mask, structure=np.ones((2 * r + 1, 2 * r + 1)), border_value=0)
        mask = ndimage.binary_fill_holes(mask)
    lab, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    mask = lab == (int(np.argmax(sizes)) + 1)
    vertical = mask.shape[0] > mask.shape[1]
    m = mask.T if vertical else mask  # long axis along x
    rows = np.arange(m.shape[0])[:, None]
    has = m.any(axis=0)
    if has.sum() < 10:
        return None
    first = np.where(m, rows, m.shape[0]).min(axis=0)
    last = np.where(m, rows, -1).max(axis=0)
    span = np.where(has, last - first + 1, 0).astype(np.float64)
    span = ndimage.uniform_filter1d(span, max(3, m.shape[1] // 40))
    cols = np.nonzero(has)[0]
    lo, hi = int(cols[0]), int(cols[-1]) + 1
    length = hi - lo
    inner = slice(lo + int(0.15 * length), hi - int(0.15 * length))
    seg = span[inner]
    if seg.size < 3:
        return None
    c = inner.start + int(np.argmin(seg))
    s_min, s_max = float(span[c]), float(span[lo:hi].max())
    if s_min <= 0 or s_max < MIN_NARROWING * s_min:
        return None
    level = s_min + BRIDGE_LEVEL * (s_max - s_min)
    a = c
    while a > lo and span[a - 1] <= level:
        a -= 1
    b = c + 1
    while b < hi and span[b] <= level:
        b += 1
    if b - a < 0.1 * length:
        return None
    pad = int(0.05 * (b - a))
    a, b = a + pad, b - pad
    y0 = int(np.median(first[a:b]))
    y1 = int(np.median(last[a:b])) + 1
    if y1 - y0 < 3:
        return None
    if vertical:  # back to image axes
        a, b, y0, y1 = y0, y1, a, b
    x0, x1, yy0, yy1 = a * step, min(w, b * step), y0 * step, min(h, y1 * step)
    return (int(x0), int(yy0), int(x1), int(yy1))


def chip_overlay(base_rgb: np.ndarray, chips: list[Chip], areas: list[tuple[int, int, int, int]] | None = None) -> np.ndarray:
    """RGB uint8 overlay with numbered chip boxes (for checking the split by eye) and the
    orientation areas (full-image pixels) in cyan."""

    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray((np.clip(base_rgb, 0, 1) * 255).astype(np.uint8))
    scale = max(1, max(img.size) // 1600)
    if scale > 1:
        img = img.resize((img.width // scale, img.height // scale))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", max(18, img.width // 40))
        small = ImageFont.truetype("arial.ttf", max(14, img.width // 70))
    except OSError:
        font = small = ImageFont.load_default()
    for c in chips:
        box = [c.x0 // scale, c.y0 // scale, c.x1 // scale - 1, c.y1 // scale - 1]
        d.rectangle(box, outline=(255, 220, 0), width=max(2, img.width // 400))
        d.text((box[0] + 8, box[1] + 6), f"Chip {c.index}", fill=(255, 220, 0), font=font)
    for x0, y0, x1, y1 in areas or []:
        box = [x0 // scale, y0 // scale, max(x0 // scale + 1, x1 // scale - 1), max(y0 // scale + 1, y1 // scale - 1)]
        d.rectangle(box, outline=(0, 230, 255), width=max(2, img.width // 500))
        d.text((box[0] + 4, box[3] + 2), "\u03b5 area", fill=(0, 230, 255), font=small)
    return np.asarray(img)
