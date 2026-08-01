"""The two complementary encoder estimators.

Both compute the *same* geometric quantity -- the encoded steering angle
``pivot + gain * (a/b - b/a)`` from :mod:`ekf_steering_angle.geometry` -- but
from two different observations of the wheel encoders, with two different and
almost disjoint validity regions.  That complementarity is the reason the
estimate can be made continuous.

======================  ================================  ============================
                        count-rate model                  tick-interval model
======================  ================================  ============================
Input                   cumulative tick counters          firmware tick interval
Aggregation             rolling delta over N cycles       none, per-cycle
Latency                 ~N/2 cycles                       one cycle
Blind when              < ~2 ticks/cycle per wheel        no tick within the timeout
Recovers after a stop   after N cycles of motion          within one tick
Noise vs speed          improves with speed               degrades with speed
Proportional to speed   yes                               **inverse** to speed
======================  ================================  ============================

The last row is the trap, and it costs a sign.  See
:func:`tick_interval_estimate`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import GAIN, PIVOT, wheel_signals_to_angle

__all__ = [
    "CountRateConfig",
    "TickIntervalConfig",
    "EstimatorOutput",
    "rolling_count_rate",
    "count_rate_estimate",
    "tick_interval_estimate",
]


@dataclass(frozen=True)
class CountRateConfig:
    """Parameters of the count-rate estimator."""

    window: int = 15
    """Cycles in the rolling delta.  15 cycles at 50 Hz is 300 ms."""

    min_ticks_per_cycle: float = 2.0
    """Validity floor, ticks per cycle per wheel.

    Below roughly two ticks per cycle the rolling delta is dominated by integer
    quantisation rather than by the wheel speed difference we are trying to
    measure.  With a window of ``N`` cycles the delta of a counter is an
    integer with a +-1 tick ambiguity, so the relative error on each wheel
    signal is about ``1 / (rate * N)``.  The encoded angle error is that
    relative error times ``d(theta)/d(r) ~ 2 * gain``, i.e. roughly
    ``2 * gain * sqrt(2) / (rate * N)``.  At ``rate = 2`` and ``N = 15`` with
    the default gain that is already ~5 encoded units; at ``rate = 0.5`` it is
    ~19 and the estimate is worthless.  Hence the floor.
    """


@dataclass(frozen=True)
class TickIntervalConfig:
    """Parameters of the tick-interval estimator."""

    max_interval_us: float = 200_000.0
    """Intervals above this mean the wheel is effectively stopped.

    200 ms of silence on a wheel is, at the default 50 ticks/metre, a speed
    below 0.1 m/s.  The firmware channel modelled in
    :mod:`ekf_steering_angle.synth` grows past this bound on its own when a
    wheel stops, so the single comparison is a complete staleness test.
    """

    swap_inputs: bool = True
    """Feed ``(right_interval, left_interval)`` to the geometry, not
    ``(left, right)``.  Defaults to ``True`` because ``False`` is wrong; see
    :func:`tick_interval_estimate`."""


@dataclass
class EstimatorOutput:
    """Angle estimate plus its per-cycle validity mask.

    ``angle`` is ``nan`` wherever ``valid`` is ``False``; the mask is kept
    separately because downstream code (the EKF's measurement scheduling in
    particular) wants to reason about validity explicitly rather than by
    testing for ``nan``.
    """

    angle: np.ndarray
    valid: np.ndarray

    def __len__(self) -> int:
        return int(self.angle.size)

    @property
    def coverage(self) -> float:
        """Fraction of cycles on which the estimator produced a value."""
        return float(np.mean(self.valid))


def rolling_count_rate(counts: np.ndarray, window: int) -> np.ndarray:
    """Ticks per cycle, as a causal rolling delta of a cumulative counter.

    ``(count[i] - count[i - window]) / window``.  Cycles before the window has
    filled return ``nan``.

    Differencing the counter over a window rather than averaging per-cycle
    differences is both cheaper and exactly equivalent, and it makes the
    quantisation argument in :attr:`CountRateConfig.min_ticks_per_cycle`
    immediate: the numerator is an integer.

    The window is *trailing*, never centred.  A centred window is a cleaner
    estimate offline but is not causal, and this estimator is meant to run in a
    control loop.
    """
    c = np.asarray(counts, dtype=float)
    out = np.full(c.size, np.nan)
    if window < 1:
        raise ValueError("window must be >= 1")
    if c.size > window:
        out[window:] = (c[window:] - c[:-window]) / float(window)
    return out


def count_rate_estimate(count_left, count_right,
                        config: CountRateConfig = CountRateConfig(),
                        pivot: float = PIVOT,
                        gain: float = GAIN) -> EstimatorOutput:
    """Steering angle from the rolling delta of the two tick counters.

    Both wheels must be turning at or above
    :attr:`CountRateConfig.min_ticks_per_cycle` for the cycle to be valid.  The
    counters are in ticks, so the two rolling deltas are directly proportional
    to the two wheel speeds and can go straight into the geometry with no unit
    conversion -- any per-wheel scale factor cancels in the ratio, provided
    both wheels use the same encoder.
    """
    left = rolling_count_rate(count_left, config.window)
    right = rolling_count_rate(count_right, config.window)

    valid = (np.isfinite(left) & np.isfinite(right)
             & (left >= config.min_ticks_per_cycle)
             & (right >= config.min_ticks_per_cycle))

    angle = np.full(left.size, np.nan)
    angle[valid] = wheel_signals_to_angle(left[valid], right[valid],
                                          pivot=pivot, gain=gain)
    return EstimatorOutput(angle=angle, valid=valid)


def tick_interval_estimate(interval_left_us, interval_right_us,
                           config: TickIntervalConfig = TickIntervalConfig(),
                           pivot: float = PIVOT,
                           gain: float = GAIN) -> EstimatorOutput:
    """Steering angle from the per-cycle tick intervals.

    .. warning::
       **The inputs must be swapped.**

       The geometry function expects two quantities *proportional to wheel
       speed*, and returns ``theta > pivot`` when the first argument exceeds
       the second.  A tick interval is proportional to the **reciprocal** of
       wheel speed: the faster wheel produces the *shorter* interval.

       So for the same physical turn, the count-rate model sees
       ``left_counts > right_counts`` while the interval model sees
       ``left_interval < right_interval``.  Passing ``(left_interval,
       right_interval)`` in that order yields an estimate that is correctly
       shaped, correctly scaled, and **mirrored about the pivot** -- every
       right turn reported as a left turn.

       Because it is a reflection rather than a distortion, it survives every
       cheap sanity check: the trace looks plausible, its magnitude is right,
       its dynamics are right, and a least-squares scale calibration against a
       reference will happily fit it (returning a scale near unity, since the
       large pivot offset dominates the fit).  It shows up only as a sign
       disagreement against the other estimator -- which is exactly what fusing
       two estimators buys you, and exactly what a single-estimator pipeline
       would have shipped.

       Passing ``(right_interval, left_interval)`` -- what
       :attr:`TickIntervalConfig.swap_inputs` does by default -- restores the
       correct sign, because ``right_interval / left_interval`` and
       ``left_speed / right_speed`` move together.

    Set ``swap_inputs=False`` only to reproduce the failure; see
    ``tests/test_estimators.py``.
    """
    left = np.asarray(interval_left_us, dtype=float)
    right = np.asarray(interval_right_us, dtype=float)

    valid = (np.isfinite(left) & np.isfinite(right)
             & (left > 0.0) & (right > 0.0)
             & (left <= config.max_interval_us)
             & (right <= config.max_interval_us))

    # Interval is inverse to speed, so (right, left) here corresponds to
    # (left_speed, right_speed) there.
    a, b = (right, left) if config.swap_inputs else (left, right)

    angle = np.full(left.size, np.nan)
    angle[valid] = wheel_signals_to_angle(a[valid], b[valid],
                                          pivot=pivot, gain=gain)
    return EstimatorOutput(angle=angle, valid=valid)
