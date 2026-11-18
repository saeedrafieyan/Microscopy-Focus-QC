"""Port of Fiji's Directionality plugin ("Fourier components" method, default settings).

Follows fiji/analyze/directionality/Directionality_.java (v2.3.0):
  * nbins = 90 bin centres from -90 to +90 degrees, both ends included (step 180/89);
  * square blocks of side S = min(W, H) (overlapping blocks along the long axis), each
    multiplied by a separable Blackman window and zero-padded to P = next power of 2 >= S;
  * power spectrum of each block, summed through 90 angular filters:
        radial  exp(-(r - r_c)^2 / r_bw^2), r_c = P//4, r_bw = r_c/2, zero for r < 5 or r > P/2
        angular cos^2((theta - c) / dtheta * pi/2) for |theta - c| < dtheta
  * histogram normalised to sum 1;
  * Gaussian fit y = a + (b - a) exp(-(x - c)^2 / (2 d^2)) over the bins (radians), and the
    "Amount" = sum of histogram values within centre +/- 2 * dispersion.

The Blackman window keeps the plugin's constant third term (0.08*cos(4*pi/S)) so the
numbers match Fiji, quirk included.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FREQ_THRESHOLD = 5.0
SIGMA_NUMBER = 2.0


@dataclass(slots=True)
class DirectionalityResult:
    directions_deg: np.ndarray  # bin centres
    histogram: np.ndarray  # normalised amount per bin (sums to 1)
    fit_curve: np.ndarray  # Gaussian fit evaluated at the bins
    direction_deg: float  # Gaussian centre
    dispersion_deg: float  # Gaussian std
    amount: float  # histogram fraction within centre +/- 2 std
    goodness: float  # 1 - SSE/SST of the Gaussian fit

    def table(self):
        import pandas as pd

        return pd.DataFrame({
            "Direction (deg)": self.directions_deg,
            "Amount": self.histogram,
            "Gaussian fit": self.fit_curve,
        })


def bin_centres(nbins: int = 90, start: float = -90.0, end: float = 90.0) -> np.ndarray:
    return start + np.arange(nbins) * (end - start) / (nbins - 1)


def _blackman(n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    return 0.42 - 0.5 * np.cos(2 * np.pi * k / n) + 0.08 * np.cos(4 * np.pi / n)


def _filters(pad: int, bins_rad: np.ndarray) -> np.ndarray:
    c = pad // 2
    yy, xx = np.mgrid[0:pad, 0:pad].astype(np.float64)
    r = np.hypot(xx - c, yy - c)
    theta = np.arctan2(-(yy - c), xx - c)
    r_c = pad // 4
    r_bw = r_c / 2.0
    radial = np.exp(-((r - r_c) ** 2) / (r_bw ** 2))
    radial[(r < FREQ_THRESHOLD) | (r > pad / 2)] = 0.0
    dtheta = bins_rad[1] - bins_rad[0]
    out = np.zeros((bins_rad.size, pad, pad), dtype=np.float64)
    for i, b in enumerate(bins_rad):
        tc = (b % np.pi) - np.pi / 2  # wrapped to [0, pi), then shifted
        ang = np.zeros_like(theta)
        done = np.zeros_like(theta, dtype=bool)
        for cc in (tc, tc - np.pi, tc + np.pi):
            m = (~done) & (np.abs(theta - cc) < dtheta)
            ang[m] = np.cos((theta[m] - cc) / dtheta * np.pi / 2) ** 2
            done |= m
        out[i] = radial * ang
    return out


def _blocks(h: int, w: int) -> list[tuple[int, int, int]]:
    """(y0, x0, size) of the square analysis blocks, as in the plugin."""

    s = min(h, w)
    if h == w:
        return [(0, 0, s)]
    long_len = max(h, w)
    npad = long_len // s + 1
    step = (long_len - s) // (npad - 1)
    offs = [k * step for k in range(npad)]
    return [(o, 0, s) if h > w else (0, o, s) for o in offs]


def fourier_histogram(image: np.ndarray, nbins: int = 90, start: float = -90.0, end: float = 90.0):
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    bins_deg = bin_centres(nbins, start, end)
    bins_rad = np.radians(bins_deg)
    s = min(h, w)
    pad = 2
    while pad < s:
        pad *= 2
    filters = _filters(pad, bins_rad)
    win = np.outer(_blackman(s), _blackman(s))
    o = (pad - s) // 2
    acc = np.zeros(nbins, dtype=np.float64)
    for y0, x0, sz in _blocks(h, w):
        canvas = np.zeros((pad, pad), dtype=np.float64)
        canvas[o:o + sz, o:o + sz] = img[y0:y0 + sz, x0:x0 + sz] * win
        spec = np.fft.fftshift(np.fft.fft2(canvas))
        power = spec.real ** 2 + spec.imag ** 2
        acc += np.tensordot(filters, power, axes=([1, 2], [0, 1]))
    total = acc.sum()
    hist = acc / total if total > 0 else np.full(nbins, np.nan)
    return bins_deg, hist


def _gauss(x, a, b, c, d):
    return a + (b - a) * np.exp(-((x - c) ** 2) / (2 * d * d))


def directionality(image: np.ndarray, nbins: int = 90, start: float = -90.0, end: float = 90.0) -> DirectionalityResult:
    from scipy.optimize import curve_fit

    bins_deg, hist = fourier_histogram(image, nbins, start, end)
    x = np.radians(bins_deg)
    fit_curve = np.full_like(hist, np.nan)
    centre = disp = goodness = float("nan")
    amount = float("nan")
    if np.all(np.isfinite(hist)):
        p0 = [float(hist.min()), float(hist.max()), float(x[np.argmax(hist)]), 2 * float(x[1] - x[0])]
        try:
            p, _ = curve_fit(_gauss, x, hist, p0=p0, maxfev=20000)
            p[3] = abs(p[3])
            fit_curve = _gauss(x, *p)
            centre, disp = float(p[2]), float(p[3])
            sst = float(np.sum((hist - hist.mean()) ** 2))
            goodness = float(1 - np.sum((hist - fit_curve) ** 2) / sst) if sst > 0 else float("nan")
            sel = (x >= centre - SIGMA_NUMBER * disp) & (x <= centre + SIGMA_NUMBER * disp)
            amount = float(hist[sel].sum())
        except (RuntimeError, ValueError):
            pass
    return DirectionalityResult(
        directions_deg=bins_deg, histogram=hist, fit_curve=fit_curve,
        direction_deg=float(np.degrees(centre)), dispersion_deg=float(np.degrees(disp)),
        amount=amount, goodness=goodness,
    )
