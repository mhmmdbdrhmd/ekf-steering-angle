"""Least-squares scale calibration of an estimator against a reference.

Two different fits, for two different jobs.

:func:`fit_scale` -- *through-the-origin* multiplicative fit, ``k`` minimising
``sum((k*m - r)^2)``.  This is the calibration an integrator actually performs:
the encoded output has an arbitrary gain, and one scalar maps it onto whatever
unit the reference speaks.  Because the encoded signal carries a large constant
pivot offset, this fit is dominated by that offset and lands very close to 1
whenever the two signals share a pivot -- which makes it a poor diagnostic but
the right correction.

:func:`fit_amplitude_scale` -- fit *about the pivot*, ``k`` minimising
``sum((k*(m - pivot) - (r - pivot))^2)``.  The DC component is removed first, so
the fit sees only the swing.  This is the one that measures amplitude
attenuation, and the one used in :mod:`ekf_steering_angle.amplitude`.

The gap between the two is worth internalising: an estimator can pass
:func:`fit_scale` with ``k = 1.00`` while :func:`fit_amplitude_scale` says its
swing is 40 % too small.  Reporting only the first is how amplitude attenuation
gets missed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .geometry import PIVOT

__all__ = [
    "fit_scale",
    "fit_amplitude_scale",
    "apply_scale",
    "apply_amplitude_scale",
]


def _finite_mask(model: np.ndarray, reference: np.ndarray,
                 mask: Optional[np.ndarray]) -> np.ndarray:
    ok = np.isfinite(model) & np.isfinite(reference)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    return ok


def fit_scale(model, reference, mask: Optional[np.ndarray] = None,
              min_samples: int = 10) -> float:
    """Multiplicative scale ``k`` such that ``k * model ~ reference``.

    Closed form ``k = sum(m*r) / sum(m^2)``.  Returns ``1.0`` when fewer than
    ``min_samples`` usable pairs are available, so a mostly-invalid estimator
    degrades to "no correction" rather than to a wild number.

    Parameters
    ----------
    model, reference:
        Equal-length arrays.  ``nan`` entries are dropped pairwise.
    mask:
        Optional extra selection, e.g. "moving only".
    """
    m = np.asarray(model, dtype=float)
    r = np.asarray(reference, dtype=float)
    ok = _finite_mask(m, r, mask) & (m != 0.0)
    if ok.sum() < min_samples:
        return 1.0
    denom = float(np.sum(m[ok] * m[ok]))
    if denom <= 0.0:
        return 1.0
    return float(np.sum(m[ok] * r[ok]) / denom)


def fit_amplitude_scale(model, reference, mask: Optional[np.ndarray] = None,
                        pivot: float = PIVOT, min_amplitude: float = 2.0,
                        min_samples: int = 10) -> float:
    """Scale about ``pivot``: ``k*(model - pivot) + pivot ~ reference``.

    Closed form ``k = sum(u*v) / sum(u^2)`` with ``u = model - pivot`` and
    ``v = reference - pivot``.

    Samples closer than ``min_amplitude`` to the pivot are excluded: near the
    pivot ``u`` is small and noisy, the ratio is ill-conditioned, and those
    samples carry almost no information about amplitude anyway.
    """
    u = np.asarray(model, dtype=float) - pivot
    v = np.asarray(reference, dtype=float) - pivot
    ok = _finite_mask(u, v, mask) & (np.abs(u) > min_amplitude)
    if ok.sum() < min_samples:
        return 1.0
    denom = float(np.sum(u[ok] * u[ok]))
    if denom <= 0.0:
        return 1.0
    return float(np.sum(u[ok] * v[ok]) / denom)


def apply_scale(model, k: float):
    """``k * model``."""
    return np.asarray(model, dtype=float) * k


def apply_amplitude_scale(model, k: float, pivot: float = PIVOT):
    """``k * (model - pivot) + pivot``."""
    return k * (np.asarray(model, dtype=float) - pivot) + pivot
