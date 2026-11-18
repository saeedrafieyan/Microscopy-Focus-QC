"""Orientation order parameter epsilon from a Directionality histogram (CODF fit).

Model (circular orientation distribution function, axial so 180-degree periodic):

    f(theta) = (1 - eps^2) / (1 + eps^2 - 2 eps cos(2 (theta - theta0)))
    y_fit(theta) = A * f(theta),   A = sum(y) / sum(f)          ("FIT 2", normalised)

This is the corrected version reviewed by Marco (CODF_flexible_angle_review.xlsx):
  * the preferred direction theta0 is fitted together with eps, so an oblique peak is
    no longer forced onto 0 or 90 degrees (which biased eps downward);
  * eps is constrained to 0 <= eps <= 0.999 and theta0 to -90..90 degrees;
  * several starting angles are tried and the solution with the lowest SSE is kept;
  * all histogram bins are used as given (Fiji exports -90 and +90 as separate rows).

eps is a concentration parameter of this CODF family: 0 = isotropic, -> 1 = aligned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS_MAX = 0.999


@dataclass(slots=True)
class EpsilonFit:
    epsilon: float
    preferred_angle_deg: float
    amplitude: float
    sse: float
    r_squared: float
    n_bins: int

    def as_dict(self) -> dict[str, float]:
        return {
            "epsilon": self.epsilon,
            "preferred_angle_deg": self.preferred_angle_deg,
            "amplitude": self.amplitude,
            "sse": self.sse,
            "r_squared": self.r_squared,
            "n_bins": self.n_bins,
        }


def codf_kernel(theta_deg: np.ndarray, eps: float, theta0_deg: float = 0.0) -> np.ndarray:
    t = np.radians(np.asarray(theta_deg, dtype=np.float64) - theta0_deg)
    return (1.0 - eps * eps) / (1.0 + eps * eps - 2.0 * eps * np.cos(2.0 * t))


def _normalised_fit(theta: np.ndarray, y: np.ndarray, eps: float, theta0: float) -> tuple[np.ndarray, float]:
    f = codf_kernel(theta, eps, theta0)
    amp = float(np.sum(y) / max(np.sum(f), 1e-300))
    return amp * f, amp


def fit_epsilon(theta_deg, amount, *, n_starts: int = 12) -> EpsilonFit:
    """Fit eps and theta0 (normalised FIT 2 with free preferred angle)."""

    from scipy.optimize import least_squares

    theta = np.asarray(theta_deg, dtype=np.float64)
    y = np.asarray(amount, dtype=np.float64)
    ok = np.isfinite(theta) & np.isfinite(y)
    theta, y = theta[ok], y[ok]
    if theta.size < 4 or not np.any(y > 0):
        raise ValueError("histogram needs at least 4 finite bins with signal")

    def residuals(p):
        fit, _ = _normalised_fit(theta, y, p[0], p[1])
        return fit - y

    # Starting angles: an even grid plus the histogram peak; two starting eps values.
    starts = list(np.linspace(-90.0, 90.0, n_starts, endpoint=False)) + [float(theta[np.argmax(y)])]
    best = None
    for t0 in starts:
        for e0 in (0.2, 0.6):
            res = least_squares(
                residuals, x0=[e0, t0], bounds=([0.0, -90.0], [EPS_MAX, 90.0]),
                xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000,
            )
            sse = float(np.sum(res.fun ** 2))
            if best is None or sse < best[0]:
                best = (sse, res.x)
    sse, (eps, theta0) = best
    _, amp = _normalised_fit(theta, y, eps, theta0)
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - sse / sst) if sst > 0 else float("nan")
    # eps ~ 0 leaves theta0 undefined; report it but it carries no meaning then.
    return EpsilonFit(float(eps), float(theta0), amp, sse, r2, int(theta.size))
