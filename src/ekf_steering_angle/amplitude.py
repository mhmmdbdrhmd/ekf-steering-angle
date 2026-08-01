"""Amplitude-attenuation analysis.

The filter tracks the *shape* of the steering signal well and systematically
under-shoots its *extrema*.  This is not a bug to be tuned away; it is what
every smoother does at a turning point, and it is made worse here by two
mechanisms specific to this problem:

1. The tick-interval estimator's noise grows with speed, so the filter is
   forced to trust it least exactly during the fast reversals where the extrema
   are sharpest.
2. Both estimators go blind at low speed, and a turn that ends in a slowdown
   loses its measurements precisely at the peak.

The result is a swing that is compressed toward the pivot.  Measuring it means
scoring only at the turning points, not over the whole trace: a whole-trace
RMSE is dominated by the long, well-tracked straight sections and hides the
attenuation almost entirely.

This module provides the extrema detector, the closed-form scale fit at those
extrema, and enough plumbing to be honest about what a single global correction
constant can and cannot do -- see :func:`scale_correction_report`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .geometry import PIVOT

__all__ = [
    "ExtremaConfig",
    "find_extrema",
    "motion_start_index",
    "fit_extrema_scale",
    "extrema_rmse",
    "scale_correction_report",
]


@dataclass(frozen=True)
class ExtremaConfig:
    """Extrema-detection parameters."""

    prominence: float = 18.0
    """Minimum prominence, encoded units, for a turning point to count.

    Measured two-sided: the signal must fall by at least this much on *both*
    sides of the candidate within :attr:`distance` cycles.
    """

    distance: int = 150
    """Minimum spacing between accepted extrema, cycles."""

    smooth_window: int = 25
    """Moving-average window applied before the derivative sign test, cycles.

    Candidates come from sign changes of the *smoothed* derivative, but
    prominence is checked against the *raw* signal, so smoothing localises the
    turning points without shrinking them.
    """


def motion_start_index(speed, speed_hold: float = 0.3, sustain: int = 10,
                       skip_s: float = 5.0, dt: float = 0.02) -> int:
    """First index after the vehicle has properly started moving.

    Returns the first cycle at which ``speed`` stays above ``speed_hold`` for
    ``sustain`` consecutive cycles, plus ``skip_s`` seconds of settling.  The
    stationary warm-up is excluded from every score in this repository: it is
    long, it is trivially "tracked" by any filter that holds its last value,
    and including it flatters the numbers.
    """
    v = np.asarray(speed, dtype=float)
    n = v.size
    for i in range(n - sustain):
        if np.all(v[i:i + sustain] > speed_hold):
            return int(min(n - 1, i + int(skip_s / dt)))
    return 0


def find_extrema(signal, config: ExtremaConfig = ExtremaConfig()
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Locate prominent local maxima and minima.

    Returns
    -------
    tuple of numpy.ndarray
        ``(maxima_indices, minima_indices)``, each sorted ascending.

    Candidates are sign changes of a smoothed first difference.  They are then
    accepted greedily in order of extremeness -- highest maxima first, lowest
    minima first -- each accepted point blocking a window of
    ``+-config.distance`` around it, and only if its prominence within that
    window clears ``config.prominence``.  Greedy-by-extremeness rather than
    left-to-right so that a shallow wiggle cannot claim the window belonging to
    the real turn next to it.
    """
    x = np.asarray(signal, dtype=float)
    w = max(int(config.smooth_window), 1)
    kernel = np.ones(w)
    # Normalise by the number of samples that actually contributed, so the
    # moving average does not droop toward zero at the two ends.  A plain
    # ``convolve(x, ones/w, "same")`` divides the short end-windows by the full
    # width, which drags the smoothed signal toward zero and manufactures a
    # spurious turning point at each end of every recording.
    smooth = np.convolve(x, kernel, mode="same") / np.convolve(
        np.ones_like(x), kernel, mode="same")

    slope = np.sign(np.diff(smooth))
    slope[slope == 0] = 1
    change = np.diff(slope)
    max_candidates = (np.flatnonzero(change < 0) + 1).astype(int)
    min_candidates = (np.flatnonzero(change > 0) + 1).astype(int)

    def _prune(candidates: np.ndarray, is_max: bool) -> np.ndarray:
        if candidates.size == 0:
            return np.empty(0, dtype=int)
        values = x[candidates]
        order = np.argsort(values)[::-1] if is_max else np.argsort(values)
        blocked = np.zeros(x.size, dtype=bool)
        kept: list[int] = []
        for rank in order:
            idx = int(candidates[rank])
            lo = max(0, idx - config.distance)
            hi = min(x.size, idx + config.distance + 1)
            if blocked[lo:hi].any():
                continue
            # Two-sided prominence: the drop has to be there on *both* flanks.
            # A one-sided test accepts the last sample of a rising ramp as a
            # maximum, because inside a truncated window there is nothing to
            # its right to fall back to -- so any recording that ends mid-turn
            # grows a spurious extremum at its final sample.
            left, right = x[lo:idx + 1], x[idx:hi]
            if is_max:
                prominence = min(x[idx] - left.min(), x[idx] - right.min())
            else:
                prominence = min(left.max() - x[idx], right.max() - x[idx])
            if prominence >= config.prominence:
                kept.append(idx)
                blocked[lo:hi] = True
        return np.array(sorted(kept), dtype=int)

    return _prune(max_candidates, True), _prune(min_candidates, False)


def fit_extrema_scale(estimate, reference, indices, pivot: float = PIVOT
                      ) -> tuple[float, float, float]:
    """Best single scale about ``pivot``, fitted only at ``indices``.

    Minimises ``sum((s*(est - pivot) + pivot - ref)^2)`` over the given
    extrema.  Closed form ``s = sum(u*v) / sum(u^2)``.

    Returns
    -------
    tuple
        ``(scale, rmse_before, rmse_after)``, both RMSEs evaluated at the
        extrema only.
    """
    est = np.asarray(estimate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    idx = np.asarray(indices, dtype=int)
    if idx.size == 0:
        return 1.0, float("nan"), float("nan")

    u = est[idx] - pivot
    v = ref[idx] - pivot
    denom = float(np.sum(u * u))
    s = float(np.sum(u * v) / denom) if denom > 0 else 1.0

    before = float(np.sqrt(np.mean((est[idx] - ref[idx]) ** 2)))
    after = float(np.sqrt(np.mean((s * u + pivot - ref[idx]) ** 2)))
    return s, before, after


def extrema_rmse(estimate, reference, indices) -> float:
    """RMSE between two signals evaluated only at ``indices``."""
    est = np.asarray(estimate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    idx = np.asarray(indices, dtype=int)
    if idx.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((est[idx] - ref[idx]) ** 2)))


@dataclass
class ScaleReport:
    """Outcome of fitting one global amplitude correction."""

    indices: np.ndarray
    maxima: np.ndarray
    minima: np.ndarray
    global_scale: float
    """The single constant fitted over every extremum."""

    per_extremum_scale: np.ndarray
    """``(ref - pivot) / (est - pivot)`` at each extremum -- the scale that
    would have been ideal for that turn alone."""

    rmse_before: float
    rmse_after: float
    spread: float
    """Interquartile range of :attr:`per_extremum_scale`.  This is the number
    that decides whether a single constant is defensible."""


def scale_correction_report(estimate, reference, speed=None,
                            config: ExtremaConfig = ExtremaConfig(),
                            pivot: float = PIVOT,
                            min_amplitude: float = 5.0,
                            start: Optional[int] = None) -> ScaleReport:
    """Fit one global amplitude scale and quantify how well it travels.

    A single constant is a *compromise*, and the honest way to report it is
    alongside the spread of the per-extremum ideal scales it is averaging over.
    If that spread is wide -- as it is here, and as it was on field data -- then
    the constant is under-correcting the deep turns while over-correcting the
    shallow ones, and no amount of refitting the constant fixes that.  The
    reason is structural: the ideal scale depends on how fast the reversal was
    and on how much of the turn happened below the estimators' validity floor,
    neither of which is constant across a drive.

    A defensible global correction therefore needs a *reason* to believe the
    attenuation is stationary.  Where it is not, the options are a scale
    scheduled on an observable (turn rate, speed), or accepting the
    attenuation and declaring the reduced swing as the channel's known
    characteristic.  This function gives you the evidence to choose; it does
    not choose for you.

    Parameters
    ----------
    estimate, reference:
        Equal-length signals.
    speed:
        Optional; when given, the stationary warm-up is excluded via
        :func:`motion_start_index`.
    min_amplitude:
        Extrema closer than this to the pivot are excluded from the
        per-extremum ideal scales, where the ratio is ill-conditioned.
    start:
        Explicit start index, overriding ``speed``.
    """
    est = np.asarray(estimate, dtype=float)
    ref = np.asarray(reference, dtype=float)

    if start is None:
        start = motion_start_index(speed) if speed is not None else 0

    est_t = est[start:]
    ref_t = ref[start:]

    maxima, minima = find_extrema(ref_t, config)
    indices = np.sort(np.concatenate([maxima, minima])).astype(int)

    scale, before, after = fit_extrema_scale(est_t, ref_t, indices, pivot=pivot)

    u = est_t[indices] - pivot if indices.size else np.empty(0)
    v = ref_t[indices] - pivot if indices.size else np.empty(0)
    keep = np.abs(u) > min_amplitude
    per_extremum = v[keep] / u[keep] if keep.any() else np.empty(0)
    spread = float(np.subtract(*np.percentile(per_extremum, [75, 25]))) \
        if per_extremum.size >= 4 else float("nan")

    return ScaleReport(
        indices=indices,
        maxima=maxima,
        minima=minima,
        global_scale=scale,
        per_extremum_scale=per_extremum,
        rmse_before=before,
        rmse_after=after,
        spread=abs(spread),
    )
