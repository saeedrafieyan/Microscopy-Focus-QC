"""Myotube thickness (diameter) from the myosin channel.

1. Remove uneven background (Gaussian, sigma 60 um), denoise lightly (sigma 1 um).
2. Myosin-positive pixels: each pixel is compared with half of the brightest signal in its
   neighbourhood (~30 um), so every myotube's edge is placed at its own half height
   (full width at half maximum) whether the myotube is bright or dim. Pixels below a
   noise floor are background; small specks and small holes (nuclei, striations) are
   removed/filled.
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


#: neighbourhood for the local peak (um); must exceed the widest myotube.
LOCAL_PEAK_UM = 30.0
#: detection: a pixel belongs to a myotube when brighter than this fraction of the local peak.
DETECT_FRACTION = 0.3
#: noise floor for detection, in robust standard deviations of the background.
NOISE_SIGMAS = 5.0


def _local_peak(sig: np.ndarray, size_px: float) -> np.ndarray:
    """Smooth local maximum of ``sig`` over ~``size_px`` (computed on a binned copy)."""

    from scipy import ndimage

    f = max(1, int(size_px // 8))
    h, w = sig.shape
    ph, pw = (-h) % f, (-w) % f
    a = np.pad(sig, ((0, ph), (0, pw)), mode="edge") if (ph or pw) else sig
    small = a.reshape(a.shape[0] // f, f, a.shape[1] // f, f).max(axis=(1, 3))
    k = max(3, int(round(size_px / f)) | 1)
    peak = ndimage.maximum_filter(small, size=k, mode="nearest")
    peak = ndimage.gaussian_filter(peak, max(0.5, k / 6.0))
    up = np.repeat(np.repeat(peak, f, axis=0), f, axis=1)[:h, :w]
    return np.maximum(up, 0.0)


def _bin_view(a: np.ndarray, f: int, how: str) -> np.ndarray:
    h, w = a.shape
    ph, pw = (-h) % f, (-w) % f
    a = np.pad(a, ((0, ph), (0, pw)), mode="edge") if (ph or pw) else a
    v = a.reshape(a.shape[0] // f, f, a.shape[1] // f, f)
    return v.mean(axis=(1, 3)) if how == "mean" else v.max(axis=(1, 3))


def _background(img: np.ndarray, um: float) -> np.ndarray:
    """Lower envelope of the image (like a rolling ball): the 10th percentile over ~60 um,
    smoothed. Unlike a plain blur it stays at the background level between densely packed
    myotubes, so dim myotubes are not pushed below zero."""

    from scipy import ndimage

    f = max(1, int(round(4.0 / um)))  # ~4 um blocks
    small = _bin_view(img, f, "mean")
    k = max(3, int(round(60.0 / (um * f))) | 1)
    low = ndimage.percentile_filter(small, 10, size=k, mode="nearest")
    low = ndimage.gaussian_filter(low, max(1.0, k / 3.0))
    up = ndimage.zoom(low, f, order=1, mode="nearest", grid_mode=True)
    return up[: img.shape[0], : img.shape[1]]


def _signal(image: np.ndarray, um: float) -> np.ndarray:
    from scipy import ndimage

    img = np.asarray(image, dtype=np.float32)
    return ndimage.gaussian_filter(img - _background(img, um), max(0.5, 1.0 / um))


def _noise(image: np.ndarray, um: float) -> float:
    """Noise level of the smoothed signal, from neighbouring-pixel differences of the raw
    image (insensitive to how much of the image is covered by myotubes)."""

    img = np.asarray(image, dtype=np.float32)
    sub = img[:: max(1, img.shape[0] // 1024), :]
    d = np.diff(sub, axis=1).ravel()
    raw = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2.0)
    sigma_px = max(0.5, 1.0 / um)
    return raw / (2.0 * np.sqrt(np.pi) * sigma_px) + 1e-9


def _peak_source(sig: np.ndarray, um: float) -> np.ndarray:
    """``sig`` without small round bright specks (debris), so they do not hide nearby
    myotubes: grey opening with an ~8 um square removes anything smaller in every
    direction; elongated myotubes keep their brightness along their length."""

    from scipy import ndimage

    k = max(3, int(round(8.0 / um)) | 1)
    return ndimage.grey_opening(sig, size=(k, k))


def segment_myotubes(image: np.ndarray, pixel_size_um: float | None, sig: np.ndarray | None = None) -> np.ndarray:
    """Boolean detection mask of myosin-positive structures (dim and bright alike)."""

    from skimage.morphology import remove_small_holes, remove_small_objects

    um = float(pixel_size_um) if pixel_size_um else 1.0
    if sig is None:
        sig = _signal(image, um)
    if int(np.count_nonzero(sig > 0)) < 100 or float(np.ptp(sig)) <= 0:
        return np.zeros(sig.shape, bool)
    floor = NOISE_SIGMAS * _noise(image, um)
    peak = _local_peak(_peak_source(sig, um), LOCAL_PEAK_UM / um)
    mask = (sig > DETECT_FRACTION * peak) & (sig > floor)
    min_obj = max(10, int(round(50.0 / (um * um))))  # ~50 um^2
    mask = remove_small_objects(mask, min_size=min_obj)
    return remove_small_holes(mask, area_threshold=max(4, int(round(60.0 / (um * um)))))


def measure_thickness(image: np.ndarray, pixel_size_um: float | None, *, min_length_um: float = 15.0) -> ThicknessResult:
    """Detect myotubes, split them into segments, and measure each segment's width at half
    of its own ridge brightness (full width at half maximum)."""

    from scipy import ndimage
    from skimage.morphology import skeletonize

    px = float(pixel_size_um) if pixel_size_um else None
    um = px or 1.0  # sizes below are in um; without a pixel size, 1 px is treated as 1 unit
    unit = "um" if px else "px"
    sig = _signal(image, um)
    detect = segment_myotubes(image, px, sig)
    empty = np.zeros(sig.shape, np.int32)
    if not detect.any():
        return ThicknessResult([], unit, detect, empty)

    skel = skeletonize(detect)
    neigh = ndimage.convolve(skel.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - skel
    junction = skel & (neigh >= 3)
    pieces = skel & ~ndimage.binary_dilation(junction, structure=np.ones((3, 3)))
    lab, n = ndimage.label(pieces, structure=np.ones((3, 3)))
    if n == 0:
        return ThicknessResult([], unit, detect, empty)

    # Each segment's own half-maximum: half of the median brightness along its centre line.
    idx = np.arange(1, n + 1)
    # Centre-line pixels grouped by segment in one pass (not one full-image scan per segment).
    ly, lx = np.nonzero(lab)
    lv = lab[ly, lx]
    vals = sig[ly, lx].astype(np.float64)
    order = np.lexsort((vals, lv))  # by segment, then by brightness
    ly, lx, lv, vals = ly[order], lx[order], lv[order], vals[order]
    starts = np.searchsorted(lv, idx, side="left")
    ends = np.searchsorted(lv, idx, side="right")
    cnts = ends - starts
    ridge = np.zeros(n, np.float64)
    ok = cnts > 0
    lo_i, hi_i = starts + (cnts - 1) // 2, starts + cnts // 2
    ridge[ok] = 0.5 * (vals[lo_i[ok]] + vals[hi_i[ok]])
    thr = np.concatenate([[np.inf], 0.5 * ridge])
    # Every pixel near a myotube is compared with the threshold of its nearest segment.
    reach = max(2, int(round(LOCAL_PEAK_UM / um)))
    dist_to_line, (iy, ix) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    owner = lab[iy, ix]
    del iy, ix
    mask = (dist_to_line <= reach) & (sig > thr[owner])
    del owner, dist_to_line
    mask |= lab > 0
    dist = ndimage.distance_transform_edt(mask)

    segments = []
    out_labels = np.zeros(lab.shape, np.int32)
    min_len_px = min_length_um / um
    for k, s0, s1 in zip(idx, starts, ends):
        cnt = s1 - s0
        if cnt < min_len_px:
            continue
        ys, xs = ly[s0:s1], lx[s0:s1]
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
    return ThicknessResult(segments, unit, mask, out_labels)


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
