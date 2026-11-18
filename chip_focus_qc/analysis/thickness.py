"""Myotube thickness (diameter) from the myosin channel.

1. Remove uneven background (Gaussian, sigma 60 um), denoise lightly (sigma 0.7 um).
2. Myosin-positive pixels: intermediate-means threshold (edges measured at half height);
   small specks and holes removed.
3. Centre lines: skeletonise the mask, then cut the skeleton at branch points so a
   network of touching myotubes becomes separate segments ("myotubes").
4. For every segment at least ``min_length_um`` long, the local diameter at each centre-line
   pixel is 2 * (distance to the nearest background pixel) - 0.5 pixel (unbiased for odd and
   even pixel widths, +/- 0.5 pixel); the segment's
   thickness is the median along its length (robust to the ends and to branch points).

Reported per image: every measured myotube (length, thickness) and their mean, median,
SD and count. Widths are in um when the pixel size is known, otherwise in pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class ThicknessResult:
    segments: list[dict]  # one dict per myotube segment
    unit: str  # "um" or "px"
    mask: np.ndarray
    labels: np.ndarray  # segment label per skeleton pixel (0 = none)

    def summary(self) -> dict:
        t = np.array([s["thickness"] for s in self.segments], dtype=np.float64)
        if t.size == 0:
            return {"n_myotubes": 0, "mean": np.nan, "median": np.nan, "sd": np.nan, "min": np.nan,
                    "max": np.nan, "unit": self.unit}
        return {"n_myotubes": int(t.size), "mean": float(t.mean()), "median": float(np.median(t)),
                "sd": float(t.std(ddof=1)) if t.size > 1 else 0.0, "min": float(t.min()),
                "max": float(t.max()), "unit": self.unit}


def _midpoint_threshold(values: np.ndarray) -> float:
    """Iterative intermediate-means (isodata) threshold, started from Otsu on all pixels.

    It settles halfway between the myotube and background levels, i.e. at the half-height
    of a blurred edge, so widths are measured at half maximum whether myotubes are sparse
    or densely packed.
    """

    from chip_focus_qc.analysis.chips import _otsu

    v = np.asarray(values, dtype=np.float64).ravel()
    t = _otsu(v)
    for _ in range(50):
        lo, hi = v[v <= t], v[v > t]
        if lo.size == 0 or hi.size == 0:
            break
        new = 0.5 * (lo.mean() + hi.mean())
        if abs(new - t) < 1e-6 * max(1.0, abs(t)):
            break
        t = new
    return float(t)


def measure_thickness(image: np.ndarray, pixel_size_um: float | None, *, min_length_um: float = 15.0) -> ThicknessResult:
    from scipy import ndimage
    from skimage.morphology import remove_small_holes, remove_small_objects, skeletonize

    px = float(pixel_size_um) if pixel_size_um else None
    um = px or 1.0  # sizes below are in um; without a pixel size, 1 px is treated as 1 unit
    img = np.asarray(image, dtype=np.float32)
    bg = ndimage.gaussian_filter(img, 60.0 / um)
    sig = ndimage.gaussian_filter(img - bg, max(0.5, 0.7 / um))
    if int(np.count_nonzero(sig > 0)) < 100 or float(np.ptp(sig)) <= 0:
        empty = np.zeros(img.shape, bool)
        return ThicknessResult([], "um" if px else "px", empty, np.zeros(img.shape, np.int32))
    mask = sig > _midpoint_threshold(sig)
    min_obj = max(10, int(round(50.0 / (um * um))))  # ~50 um^2
    mask = remove_small_objects(mask, min_size=min_obj)
    mask = remove_small_holes(mask, area_threshold=max(4, int(round(20.0 / (um * um)))))

    skel = skeletonize(mask)
    dist = ndimage.distance_transform_edt(mask)
    neigh = ndimage.convolve(skel.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - skel
    junction = skel & (neigh >= 3)
    pieces = skel & ~ndimage.binary_dilation(junction, structure=np.ones((3, 3)))
    lab, n = ndimage.label(pieces, structure=np.ones((3, 3)))

    segments = []
    out_labels = np.zeros(lab.shape, np.int32)
    min_len_px = min_length_um / um
    if n:
        idx = np.arange(1, n + 1)
        counts = ndimage.sum(pieces, lab, idx)
        for k, cnt in zip(idx, counts):
            if cnt < min_len_px:
                continue
            ys, xs = np.nonzero(lab == k)
            d = dist[ys, xs]
            width_px = np.median(2.0 * d - 0.5)
            if width_px <= 0:
                continue
            segments.append({
                "myotube": len(segments) + 1,
                "thickness": float(width_px * um),
                "length": float(cnt * um),
                "x_px": float(xs.mean()),
                "y_px": float(ys.mean()),
            })
            out_labels[ys, xs] = len(segments)
    return ThicknessResult(segments, "um" if px else "px", mask, out_labels)


def thickness_overlay(image: np.ndarray, result: ThicknessResult) -> np.ndarray:
    """RGB float image: myosin in grey, segmented myotubes outlined green, measured centre
    lines in magenta, so the measurement can be checked by eye."""

    from scipy import ndimage

    img = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(img, (1, 99.7))
    g = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = np.stack([g, g, g], axis=-1) * 0.85
    edge = result.mask & ~ndimage.binary_erosion(result.mask)
    rgb[edge] = (0.1, 0.9, 0.2)
    lines = ndimage.binary_dilation(result.labels > 0)
    rgb[lines] = (1.0, 0.2, 0.9)
    return rgb
