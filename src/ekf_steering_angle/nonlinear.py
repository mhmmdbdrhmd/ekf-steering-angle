"""Amplitude correction as an odd map, not a single multiplier.

The encoder-derived angle systematically under-reads how far the vehicle is
actually turning.  The tempting fix is one multiplier, fitted once.  It does not
work, and it fails in an instructive way.

The under-read is **not constant with amplitude**.  The local correction ratio
is large for small deviations from straight and falls steadily as the turn
deepens.  So a single multiplier chosen to fix deep turns leaves small
deviations under-corrected, and one chosen to fix small deviations
*over-amplifies* every large turn -- turning an under-read into an over-read
and adding error where there was none.

The replacement is an odd, monotonic map about the straight-ahead pivot::

    theta = pivot + p1 * d + p2 * d * |d|,    d = theta_filtered - pivot

Three properties earn it its place:

* **Odd.**  ``d -> -d`` maps to ``-`` the result, so left and right turns are
  corrected identically.  A polynomial with even terms would bias one direction,
  which on a vehicle is a systematic steering error.
* **Fixes the pivot.**  ``d = 0`` maps to ``0``: straight ahead stays straight
  ahead, exactly, no matter what the fit does.  A free intercept would let the
  calibration invent a steering offset.
* **Amplitude-dependent gain.**  The effective gain ``p1 + p2 * |d|`` varies
  with how far you are from straight, which is precisely the effect being
  corrected.

``p2`` is normally negative: the correction weakens as the turn deepens.

Only two numbers are fitted, and they are fitted **once, offline, then frozen**
-- exactly as a single multiplier would have been, just amplitude-dependent.
They are the only place a reference signal ever touches the method; see
:func:`~ekf_steering_angle.leakage.scramble_test` for the proof that the running
estimator never reads one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = ["OddMap", "fit_odd_map", "apply_odd_map", "local_correction_ratio"]


@dataclass(frozen=True)
class OddMap:
    """A fitted amplitude map.  ``p1`` is the small-angle gain."""

    p1: float
    p2: float
    pivot: float = 90.0

    def __call__(self, angle):
        return apply_odd_map(angle, self, )

    @property
    def is_monotonic_to(self) -> float:
        """Largest ``|d|`` for which the map is still monotonic.

        Beyond it the fitted curve turns over and the correction stops making
        physical sense.  ``inf`` when ``p2 >= 0``.  Worth checking against the
        deviation range you actually expect: a map that folds back inside the
        operating range would map two different true angles onto one estimate.
        """
        if self.p2 >= 0.0:
            return float("inf")
        return float(-self.p1 / (2.0 * self.p2))


def apply_odd_map(angle, mapping: OddMap):
    """Apply ``pivot + p1*d + p2*d*|d|``."""
    a = np.asarray(angle, dtype=float)
    d = a - mapping.pivot
    return mapping.pivot + mapping.p1 * d + mapping.p2 * d * np.abs(d)


def fit_odd_map(estimate, reference, mask: Optional[np.ndarray] = None,
                pivot: float = 90.0) -> OddMap:
    """Least-squares fit of ``p1, p2`` with the pivot pinned.

    The design matrix is ``[d, d*|d|]`` with no intercept column -- that is
    what pins straight-ahead to straight-ahead rather than merely encouraging
    it.

    Parameters
    ----------
    estimate:
        Filtered encoder-derived angle.
    reference:
        Reference angle, used here and nowhere else in the method.
    mask:
        Samples to fit on.  Should exclude stationary periods: a parked wheel
        emits no ticks, so those samples carry no amplitude information and
        would drag the fit toward the pivot.
    """
    est = np.asarray(estimate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if est.shape != ref.shape:
        raise ValueError("estimate and reference must have the same shape")

    use = np.isfinite(est) & np.isfinite(ref)
    if mask is not None:
        use &= np.asarray(mask, dtype=bool)
    if use.sum() < 3:
        raise ValueError("not enough valid samples to fit an amplitude map")

    d = est[use] - pivot
    y = ref[use] - pivot
    A = np.column_stack([d, d * np.abs(d)])
    coeffs, *_ = np.linalg.lstsq(A, y, rcond=None)
    return OddMap(p1=float(coeffs[0]), p2=float(coeffs[1]), pivot=pivot)


def local_correction_ratio(estimate, reference, pivot: float = 90.0,
                           bins: int = 8, min_count: int = 20,
                           mask: Optional[np.ndarray] = None):
    """Empirical ``(ref - pivot) / (est - pivot)`` binned by ``|est - pivot|``.

    This is the diagnostic that shows *why* a single multiplier cannot work:
    plot it and the ratio visibly falls as the turn deepens instead of sitting
    on a horizontal line.

    Returns
    -------
    (centres, ratios, counts)
        Bin centres in ``|d|``, the median ratio in each bin, and the number of
        samples.  Bins with fewer than ``min_count`` samples come back ``nan``.
    """
    est = np.asarray(estimate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    use = np.isfinite(est) & np.isfinite(ref)
    if mask is not None:
        use &= np.asarray(mask, dtype=bool)

    d = est[use] - pivot
    y = ref[use] - pivot
    keep = np.abs(d) > 1e-6
    d, y = d[keep], y[keep]

    mag = np.abs(d)
    if mag.size == 0:
        return np.array([]), np.array([]), np.array([], dtype=int)

    edges = np.linspace(0.0, np.percentile(mag, 99.0), bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    ratios = np.full(bins, np.nan)
    counts = np.zeros(bins, dtype=int)

    for i in range(bins):
        sel = (mag >= edges[i]) & (mag < edges[i + 1])
        counts[i] = int(sel.sum())
        if counts[i] >= min_count:
            ratios[i] = float(np.median(y[sel] / d[sel]))

    return centres, ratios, counts
