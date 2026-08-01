"""Accuracy is not the objective.  Read this before trusting an RMSE.

It is easy to build an estimator with an excellent RMSE that is useless on a
vehicle.  Three constraints matter at least as much, and none of them appear in
an error norm:

**Physical feasibility.**  A drawbar has mass and is dragged by a rolling
vehicle.  Its angular acceleration is bounded by physics.  An estimator whose
output demands accelerations the linkage cannot produce is not "slightly noisy"
-- it is reporting motion that did not happen.  Downstream controllers
differentiate that signal and act on it.

**Spectral content.**  The true trajectory is band-limited.  An estimate
carrying substantially more high-frequency power than the reference is
manufacturing detail, whatever its RMSE.

**Latency.**  A smoother that peeks ahead is not deployable.  A causal one that
lags by half a second is deployable and useless -- the vehicle has already
turned.  Latency has to be stated and bounded, not left implicit.

The trap is concrete and easy to fall into.  A wide moving average will often
beat a well-tuned Kalman filter on RMSE while producing angular accelerations
an order of magnitude beyond anything the machine can do -- and, if implemented
with a centred window, while quietly reading samples from the future.  Scoring
on RMSE alone actively selects for that estimator.

So the objective is not "minimise RMSE".  It is::

    minimise RMSE
    subject to  accel_p999  <=  the reference signal's own
                hf_fraction <=  the reference signal's own
                latency     <=  the deployment budget

:func:`evaluate` reports all four together, and :func:`dominates` compares two
estimators on the whole set rather than on any one number.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = ["Scorecard", "accel_tail", "hf_fraction", "evaluate", "dominates"]


@dataclass(frozen=True)
class Scorecard:
    """Every number needed to judge an estimator, not just the flattering one."""

    rmse: float
    accel_p999: float
    """99.9th percentile of |angular acceleration|, units/s^2."""

    hf_fraction: float
    """Fraction of power above :func:`hf_fraction`'s cutoff."""

    latency_s: float
    """Output delay by construction.  A centred window is *negative* latency,
    i.e. it reads the future and cannot be deployed at all."""

    ref_accel_p999: float
    ref_hf_fraction: float

    @property
    def feasible(self) -> bool:
        """True when the estimate is no less physically plausible than the truth."""
        return (self.accel_p999 <= self.ref_accel_p999
                and self.hf_fraction <= self.ref_hf_fraction
                and self.latency_s >= 0.0)

    @property
    def accel_ratio(self) -> float:
        return self.accel_p999 / self.ref_accel_p999 if self.ref_accel_p999 else np.inf

    def __str__(self) -> str:
        flag = "ok " if self.feasible else "VIOLATES"
        return (f"RMSE {self.rmse:6.3f} | accel {self.accel_p999:9.0f} "
                f"({self.accel_ratio:5.1f}x ref) | HF {self.hf_fraction:.4f} "
                f"| lag {self.latency_s*1000:5.0f} ms | {flag}")


def accel_tail(x, dt: float, pct: float = 99.9) -> float:
    """Tail percentile of |second difference| / dt^2.

    The tail rather than the mean: a handful of impossible single-cycle kinks is
    exactly the failure mode, and an average would bury them.
    """
    x = np.asarray(x, dtype=float)
    a = np.diff(x, 2) / (dt ** 2)
    a = a[np.isfinite(a)]
    return float(np.percentile(np.abs(a), pct)) if a.size else float("nan")


def hf_fraction(x, dt: float, cutoff_hz: float = 0.5) -> float:
    """Fraction of signal power above ``cutoff_hz``, mean removed."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 64:
        return float("nan")
    x = x - x.mean()
    power = np.abs(np.fft.rfft(x)) ** 2
    freq = np.fft.rfftfreq(x.size, dt)
    total = power.sum()
    return float(power[freq > cutoff_hz].sum() / total) if total > 0 else float("nan")


def evaluate(estimate, reference, dt: float, latency_s: float = 0.0,
             mask: Optional[np.ndarray] = None,
             cutoff_hz: float = 0.5) -> Scorecard:
    """Score an estimate against a reference on all four criteria at once."""
    est = np.asarray(estimate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    use = np.isfinite(est) & np.isfinite(ref)
    if mask is not None:
        use &= np.asarray(mask, dtype=bool)

    e, r = est[use], ref[use]
    rmse = float(np.sqrt(np.mean((e - r) ** 2))) if e.size else float("nan")
    return Scorecard(
        rmse=rmse,
        accel_p999=accel_tail(e, dt),
        hf_fraction=hf_fraction(e, dt, cutoff_hz),
        latency_s=float(latency_s),
        ref_accel_p999=accel_tail(r, dt),
        ref_hf_fraction=hf_fraction(r, dt, cutoff_hz),
    )


def dominates(a: Scorecard, b: Scorecard) -> bool:
    """True when ``a`` genuinely beats ``b``.

    Requires a feasible estimate that is better on RMSE without being worse on
    plausibility or latency.  An infeasible estimate never dominates a feasible
    one no matter how good its RMSE looks -- which is the whole point.
    """
    if not a.feasible:
        return False
    if not b.feasible:
        return True
    return (a.rmse < b.rmse
            and a.accel_p999 <= b.accel_p999
            and a.latency_s <= b.latency_s)
