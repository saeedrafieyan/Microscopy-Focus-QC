"""General cell / myotube measurements that apply to most stained samples.

From the nuclear stain (DAPI / Hoechst): number of nuclei and their density (per mm²).
From the cytoplasm / myosin channel: the share of the area covered by signal and its mean
intensity. From both: the share of nuclei that lie inside myosin-positive tissue (a fusion
index when the channel is myosin heavy chain). Which channel is which comes from the file's
metadata (see ``chip_focus_qc.channels``).

Nuclei are found as local maxima of a nucleus-sized band-pass (difference of Gaussians) above
the image's noise level; sizes are set in micrometres, so 4x, 10x and confocal images work the
same. In thick 3D tissue, nuclei that overlap in the projection are counted once, so counts are
a lower bound there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NUCLEUS_RADIUS_UM = 5.0
NOISE_FACTOR = 2.0  # threshold: median + 2 x robust SD of the band-passed image
PEAK_SEPARATION = 0.9  # minimum distance between two nuclei, in nucleus radii
MIN_OBJECT_UM2 = 50.0
DEFAULT_PIXEL_UM = 1.0


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=256)
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    w = np.cumsum(p)
    m = np.cumsum(p * edges[:-1])
    var = (m[-1] * w - m) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(edges[int(np.argmax(var))])


def recorded_area(image: np.ndarray) -> np.ndarray:
    """False where the image is padding (see ``focus_images.image_padding``)."""

    from chip_focus_qc.focus_images import image_padding

    pad = image_padding(np.asarray(image))
    return np.ones(image.shape, bool) if pad is None else ~pad


def detect_nuclei(image: np.ndarray, pixel_size_um: float | None,
                  valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(y, x) pixel positions of nuclei; ``valid``: recorded area (peaks next to padding are ignored)."""

    from scipy import ndimage

    px = pixel_size_um or DEFAULT_PIXEL_UM
    r = max(1.0, NUCLEUS_RADIUS_UM / px)
    f = np.asarray(image, dtype=np.float32)
    if valid is not None and not valid.all():
        f = np.where(valid, f, float(np.median(f[valid])))  # no false edge at the padding
    band = ndimage.gaussian_filter(f, max(0.6, r / np.sqrt(2))) - ndimage.gaussian_filter(f, 3 * r)
    inner = None
    if valid is not None and not valid.all():
        inner = ndimage.binary_erosion(valid, iterations=max(1, int(round(2 * r))))
    sample = band[inner][::9] if inner is not None else band[::3, ::3].ravel()
    med = float(np.median(sample))
    sd = float(np.median(np.abs(sample - med))) * 1.4826
    size = max(3, int(round(2 * PEAK_SEPARATION * r)) | 1)
    half = size // 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    peaks = (band == ndimage.maximum_filter(band, footprint=np.hypot(yy, xx) <= size / 2)) & (
        band > med + NOISE_FACTOR * max(sd, 1e-6))
    if inner is not None:
        peaks &= inner
    return np.nonzero(peaks)


def signal_mask(image: np.ndarray, pixel_size_um: float | None, valid: np.ndarray | None = None) -> np.ndarray:
    """Pixels with stained tissue (e.g. myosin): lightly smoothed, Otsu threshold (as in Fiji's
    Auto Threshold "Otsu"), specks smaller than ``MIN_OBJECT_UM2`` dropped. No background
    subtraction, so large evenly stained regions count fully."""

    from scipy import ndimage

    px = pixel_size_um or DEFAULT_PIXEL_UM
    f = np.asarray(image, dtype=np.float32)
    s = ndimage.gaussian_filter(f, max(0.6, 1.5 / px))
    sample = s[valid][::16] if valid is not None and not valid.all() else s[::4, ::4].ravel()
    if float(np.ptp(sample)) <= 0:
        return np.zeros(f.shape, bool)
    mask = ndimage.binary_opening(s > _otsu(sample))
    if valid is not None:
        mask &= valid
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes * px * px >= MIN_OBJECT_UM2
    keep[0] = False
    return keep[lab]


@dataclass
class GeneralResult:
    pixel_size_um: float | None
    area_px: int
    nuclear_channel: str | None = None
    signal_channel: str | None = None
    nuclei_y: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    nuclei_x: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    mask: np.ndarray | None = None
    mean_signal: float | None = None
    valid: np.ndarray | None = None  # recorded area (padding excluded)

    def positive_fraction(self) -> float:
        if self.mask is None:
            return 0.0
        return float(self.mask.sum()) / max(1, self.area_px)

    @property
    def area_mm2(self) -> float | None:
        return self.area_px * self.pixel_size_um ** 2 / 1e6 if self.pixel_size_um else None

    @property
    def n_nuclei(self) -> int | None:
        return int(self.nuclei_y.size) if self.nuclear_channel else None

    def row(self) -> dict:
        unit = "mm²" if self.pixel_size_um else "Mpx"
        area = self.area_mm2 if self.pixel_size_um else self.area_px / 1e6
        out = {"Nuclei channel": self.nuclear_channel or "", "Signal channel": self.signal_channel or "",
               f"Area analysed ({unit})": round(area, 4)}
        if self.nuclear_channel:
            out["Nuclei"] = self.n_nuclei
            out[f"Nuclei per {unit}"] = round(self.n_nuclei / area, 1) if area else ""
        if self.mask is not None:
            out["Positive area (%)"] = round(100.0 * self.positive_fraction(), 2)
            out["Mean signal (positive area)"] = round(self.mean_signal, 2) if self.mean_signal is not None else ""
            if self.nuclear_channel and self.n_nuclei:
                inside = self.mask[self.nuclei_y, self.nuclei_x]
                out["Nuclei in positive area"] = int(inside.sum())
                out["Fusion index (%)"] = round(100.0 * float(inside.mean()), 2)
        return out

    def text(self) -> str:
        parts = []
        if self.nuclear_channel:
            dens = self.row().get("Nuclei per mm²")
            parts.append(f"{self.n_nuclei} nuclei" + (f" ({dens:.0f}/mm²)" if isinstance(dens, float) else ""))
        if self.mask is not None:
            parts.append(f"{100.0 * self.positive_fraction():.1f}% {self.signal_channel}+")
            if self.nuclear_channel and self.n_nuclei:
                parts.append(f"fusion index {100.0 * float(self.mask[self.nuclei_y, self.nuclei_x].mean()):.1f}%")
        return ", ".join(parts)


def measure_general(nuclear: tuple[str, np.ndarray] | None, signal: tuple[str, np.ndarray] | None,
                    pixel_size_um: float | None) -> GeneralResult | None:
    """Measure one image (or chip crop). Returns None when there is nothing to measure."""

    if nuclear is None and signal is None:
        return None
    valid = recorded_area((nuclear or signal)[1])
    for _, img in (c for c in (nuclear, signal) if c is not None):
        valid &= recorded_area(img)
    res = GeneralResult(pixel_size_um=pixel_size_um, area_px=int(valid.sum()))
    res.valid = valid
    if nuclear is not None:
        res.nuclear_channel = nuclear[0]
        res.nuclei_y, res.nuclei_x = detect_nuclei(nuclear[1], pixel_size_um, valid)
    if signal is not None:
        res.signal_channel = signal[0]
        res.mask = signal_mask(signal[1], pixel_size_um, valid)
        if res.mask.any():
            res.mean_signal = float(np.asarray(signal[1], dtype=np.float32)[res.mask].mean())
    return res


def general_overlay(base_rgb: np.ndarray, res: GeneralResult, x0: int = 0, y0: int = 0) -> None:
    """Draw in place on a float RGB image (0..1): positive area outlined in yellow, nuclei as
    dots (magenta inside the positive area, white outside)."""

    from scipy import ndimage

    if res.mask is not None:
        m = res.mask
        edge = m & ~ndimage.binary_erosion(m)
        view = base_rgb[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        view[edge] = (1.0, 0.85, 0.0)
    if res.nuclear_channel and res.nuclei_y.size:
        inside = (res.mask[res.nuclei_y, res.nuclei_x] if res.mask is not None
                  else np.zeros(res.nuclei_y.size, bool))
        h, w = base_rgb.shape[:2]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy = np.clip(res.nuclei_y + y0 + dy, 0, h - 1)
                xx = np.clip(res.nuclei_x + x0 + dx, 0, w - 1)
                base_rgb[yy[inside], xx[inside]] = (1.0, 0.0, 1.0)
                base_rgb[yy[~inside], xx[~inside]] = (1.0, 1.0, 1.0)
