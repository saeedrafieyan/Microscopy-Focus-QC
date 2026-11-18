"""ImageJ preprocessing steps used before Directionality, ported from ImageJ 1.x.

Chain (each step can be switched off; what ran is recorded per image):
  1. Process > FFT > Bandpass Filter   (FFTFilter.java defaults: large 40 px, small 3 px,
     no stripe suppression, autoscale on, saturate on)
  2. Process > Enhance Contrast > Equalize histogram   (ContrastEnhancer.java, sqrt variant).
     Note: in ImageJ the "saturated pixels" value is NOT used when "Equalize histogram" is
     ticked; it only affects plain contrast stretching. We record it but it has no effect.
  3. Image > Type > 8-bit   (TypeConverter scaling from the current min-max range)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(slots=True)
class PreprocessSettings:
    bandpass: bool = True
    bandpass_large_px: float = 40.0
    bandpass_small_px: float = 3.0
    bandpass_autoscale: bool = True
    bandpass_saturate: bool = True
    equalize: bool = True
    saturated_percent: float = 0.35  # recorded only: ignored by ImageJ when equalizing

    def describe(self) -> str:
        steps = []
        if self.bandpass:
            steps.append(f"Bandpass({self.bandpass_large_px:g}-{self.bandpass_small_px:g}px"
                         f"{', autoscale' if self.bandpass_autoscale else ''}"
                         f"{', saturate' if self.bandpass_saturate else ''})")
        if self.equalize:
            steps.append("Equalize histogram (sqrt)")
        steps.append("8-bit")
        steps.append("Directionality (Fourier components, 90 bins)")
        return " > ".join(steps)

    def as_dict(self) -> dict:
        return asdict(self)


def _java_round(x):
    return np.floor(np.asarray(x) + 0.5)


def _stretch_range(img: np.ndarray, saturated: float) -> tuple[float, float]:
    """ContrastEnhancer.stretchHistogram range (saturated % split over both tails)."""

    lo, hi = float(img.min()), float(img.max())
    if saturated <= 0 or hi <= lo:
        return lo, hi
    hist, edges = np.histogram(img, bins=256, range=(lo, hi))
    threshold = int(img.size * saturated / 200.0)
    cum = np.cumsum(hist)
    i_lo = int(np.searchsorted(cum, threshold, side="right"))
    rcum = np.cumsum(hist[::-1])
    i_hi = 255 - int(np.searchsorted(rcum, threshold, side="right"))
    if i_hi <= i_lo:
        return lo, hi
    return float(edges[i_lo]), float(edges[i_hi])


def bandpass(img: np.ndarray, large: float = 40.0, small: float = 3.0,
             autoscale: bool = True, saturate: bool = True, out_dtype=np.uint16) -> np.ndarray:
    """FFT bandpass with mirror padding; returns ``out_dtype`` like ImageJ for 16-bit input."""

    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape
    n = 2
    while n < 1.5 * max(h, w):
        n *= 2
    y0, x0 = int(np.floor((n - h) / 2.0 + 0.5)), int(np.floor((n - w) / 2.0 + 0.5))

    def mirror_idx(length, origin, size):
        u = (np.arange(size) - origin) % (2 * length)
        return np.where(u >= length, 2 * length - 1 - u, u)

    canvas = a[np.ix_(mirror_idx(h, y0, n), mirror_idx(w, x0, n))]
    k = np.fft.fftfreq(n) * n  # integer frequency indices, wrapped
    k2 = k[:, None] ** 2 + k[None, :] ** 2
    sl, ss = (2.0 * large / n) ** 2, (2.0 * small / n) ** 2
    factor = (1.0 - np.exp(-k2 * sl)) * np.exp(-k2 * ss)
    factor[0, 0] = 1.0  # keep the mean
    out = np.real(np.fft.ifft2(np.fft.fft2(canvas) * factor))[y0:y0 + h, x0:x0 + w]
    if not autoscale:
        return np.clip(np.rint(out), 0, np.iinfo(out_dtype).max).astype(out_dtype)
    lo, hi = _stretch_range(out, 1.0 if saturate else 0.0)
    maxv = np.iinfo(out_dtype).max
    scaled = (out - lo) / max(hi - lo, 1e-12) * maxv
    return np.clip(_java_round(scaled), 0, maxv).astype(out_dtype)


def equalize(img: np.ndarray) -> np.ndarray:
    """ImageJ 'Equalize' (square-root histogram variant) for 8- or 16-bit integer images."""

    a = np.asarray(img)
    m = 255 if a.dtype == np.uint8 else 65535
    hist = np.bincount(a.ravel().astype(np.int64), minlength=m + 1).astype(np.float64)
    w = np.where(hist < 2, hist, np.sqrt(hist))
    total = w[0] + 2.0 * w[1:m].sum() + w[m]
    scale = m / total
    # Trapezoidal cumulative sum: s_i = w0 + 2*sum_{k=1}^{i-1} w_k + w_i  (i = 1..m-1)
    c = np.cumsum(w)
    i = np.arange(1, m)
    s = 2.0 * c[i - 1] - w[0] + w[i]
    lut = np.empty(m + 1, dtype=np.float64)
    lut[0] = 0.0
    lut[1:m] = _java_round(s * scale)
    lut[m] = m
    return lut[a.astype(np.int64)].astype(a.dtype)


def to_8bit(img: np.ndarray) -> np.ndarray:
    """ImageJ Type > 8-bit for 16-bit data (scaled from the image's min-max range)."""

    a = np.asarray(img)
    if a.dtype == np.uint8:
        return a
    lo, hi = float(a.min()), float(a.max())
    if a.dtype == np.uint16:
        scale = 256.0 / (hi - lo + 1)
        v = np.floor(np.clip(a.astype(np.float64) - lo, 0, None) * scale + 0.5)
    else:
        v = (a.astype(np.float64) - lo) / max(hi - lo, 1e-12) * 255.0
        v = np.rint(v)
    return np.clip(v, 0, 255).astype(np.uint8)


def to_uint16(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.dtype in (np.uint8, np.uint16):
        return a.astype(np.uint16)
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    return np.rint((a - lo) / max(hi - lo, 1e-12) * 65535).astype(np.uint16)


def preprocess(img: np.ndarray, settings: PreprocessSettings) -> np.ndarray:
    """Run the chain and return the 8-bit image that goes into Directionality."""

    a = to_uint16(img)
    if settings.bandpass:
        a = bandpass(a, settings.bandpass_large_px, settings.bandpass_small_px,
                     settings.bandpass_autoscale, settings.bandpass_saturate)
    if settings.equalize:
        a = equalize(a)
    return to_8bit(a)
