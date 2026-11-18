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


def _tissue_signal(channels: list[tuple[str, np.ndarray]], step: int) -> np.ndarray:
    from scipy import ndimage

    from chip_focus_qc.focus_images import is_transmitted

    layers = []
    for name, img in channels:
        small = np.asarray(img, dtype=np.float32)[::step, ::step]
        if is_transmitted(name):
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


def detect_chips(
    channels: list[tuple[str, np.ndarray]],
    pixel_size_um: float | None = None,
    expected: int | None = None,
) -> list[Chip]:
    """Return the chips found in an image (always at least one: the whole image)."""

    from scipy import ndimage

    h, w = channels[0][1].shape
    whole = [Chip(1, 0, h, 0, w)]
    if expected == 1:
        return whole
    step = max(1, int(np.ceil(max(h, w) / MAX_DIM)))
    px = (pixel_size_um or 0.74) * step  # um per downsampled pixel
    sig = ndimage.gaussian_filter(_tissue_signal(channels, step), max(1.0, 8.0 / px))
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


def chip_overlay(base_rgb: np.ndarray, chips: list[Chip]) -> np.ndarray:
    """RGB uint8 overlay with numbered chip boxes (for checking the split by eye)."""

    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray((np.clip(base_rgb, 0, 1) * 255).astype(np.uint8))
    scale = max(1, max(img.size) // 1600)
    if scale > 1:
        img = img.resize((img.width // scale, img.height // scale))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", max(18, img.width // 40))
    except OSError:
        font = ImageFont.load_default()
    for c in chips:
        box = [c.x0 // scale, c.y0 // scale, c.x1 // scale - 1, c.y1 // scale - 1]
        d.rectangle(box, outline=(255, 220, 0), width=max(2, img.width // 400))
        d.text((box[0] + 8, box[1] + 6), f"Chip {c.index}", fill=(255, 220, 0), font=font)
    return np.asarray(img)
