"""Speed-adaptive complementary filter.

The cheap baseline, and the thing the EKF has to beat.  Two ideas, both driven
by vehicle speed:

**Speed-gated blend.**  The count-rate estimator is worthless below its tick
floor and increasingly good above it, so its weight ramps in linearly from zero
at ``speed_blend_start`` to :attr:`EMAConfig.w_count_max` at
``speed_blend_full``, with the tick-interval estimator taking the remainder.
The count-rate weight is capped well below 1: even at speed it is the laggier
of the two, so it is used as a stabiliser, not as the primary.

**Velocity-dependent time constant.**  Encoder-derived angle is noisiest when
slow (few ticks, long intervals, coarse quantisation) and the vehicle's own
steering dynamics are slowest when slow, so heavy smoothing costs nothing
there.  At speed the opposite holds on both counts.  The time constant is
therefore interpolated exponentially::

    tau(v) = tau_fast + (tau_slow - tau_fast) * exp(-v / v_ref)

from ``tau_slow`` at standstill down to ``tau_fast`` at speed.

Below ``speed_hold`` the output *holds* its last value rather than decaying
toward a meaningless input: neither estimator is trustworthy there, and a
steering angle does not change while the vehicle is not moving.  That last
observation is also the physical justification for the EKF's zero-velocity
update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = ["EMAConfig", "EMAOutput", "speed_adaptive_ema"]


@dataclass(frozen=True)
class EMAConfig:
    """Parameters of the speed-adaptive complementary filter."""

    dt: float = 0.02
    """Cycle period, seconds."""

    speed_hold: float = 0.3
    """Below this speed (m/s) the output holds its last value."""

    speed_blend_start: float = 2.0
    """Speed at which the count-rate estimator starts being blended in."""

    speed_blend_full: float = 4.0
    """Speed at which the count-rate weight reaches ``w_count_max``."""

    w_count_max: float = 0.30
    """Maximum weight given to the count-rate estimator."""

    tau_slow: float = 0.30
    """EMA time constant at standstill, seconds."""

    tau_fast: float = 0.05
    """EMA time constant at high speed, seconds."""

    speed_tau_ref: float = 4.0
    """Characteristic speed of the tau interpolation, m/s."""


@dataclass
class EMAOutput:
    """Filter output plus the intermediate blend, for diagnostics."""

    angle: np.ndarray
    blend: np.ndarray
    """The speed-gated mixture of the two estimators, before smoothing."""

    weight_count: np.ndarray
    """Weight applied to the count-rate estimator, per cycle."""

    tau: np.ndarray
    """Effective EMA time constant, per cycle, seconds."""


def speed_adaptive_ema(count_angle, interval_angle, speed,
                       config: EMAConfig = EMAConfig(),
                       initial: Optional[float] = None) -> EMAOutput:
    """Blend the two estimators and smooth with a speed-scheduled EMA.

    Parameters
    ----------
    count_angle, interval_angle:
        Per-cycle angle estimates, already scale-calibrated.  ``nan`` marks an
        invalid cycle.
    speed:
        Vehicle speed, m/s.
    config:
        See :class:`EMAConfig`.
    initial:
        Optional starting value.  When ``None`` the filter initialises on the
        first valid blended sample and outputs ``nan`` before then.

    Returns
    -------
    EMAOutput
    """
    m1 = np.asarray(count_angle, dtype=float)
    m2 = np.asarray(interval_angle, dtype=float)
    v = np.asarray(speed, dtype=float)
    n = v.size

    blend = np.full(n, np.nan)
    out = np.full(n, np.nan)
    w_hist = np.zeros(n)
    tau_hist = np.zeros(n)

    span = max(config.speed_blend_full - config.speed_blend_start, 1e-9)
    prev = initial if initial is not None else np.nan

    for i in range(n):
        spd = v[i]
        has1 = np.isfinite(m1[i])
        has2 = np.isfinite(m2[i])

        if spd < config.speed_hold:
            raw = np.nan                     # hold: nothing trustworthy here
            w1 = 0.0
        elif has1 and has2:
            frac = np.clip((spd - config.speed_blend_start) / span, 0.0, 1.0)
            w1 = frac * config.w_count_max
            raw = w1 * m1[i] + (1.0 - w1) * m2[i]
        elif has2:
            w1 = 0.0
            raw = m2[i]
        elif has1:
            w1 = 1.0
            raw = m1[i]
        else:
            w1 = 0.0
            raw = np.nan

        blend[i] = raw
        w_hist[i] = w1

        tau = config.tau_fast + (config.tau_slow - config.tau_fast) * np.exp(
            -spd / config.speed_tau_ref)
        tau_hist[i] = tau
        alpha = config.dt / (tau + config.dt)

        if not np.isfinite(raw):
            out[i] = prev                    # hold through the gap
        elif not np.isfinite(prev):
            out[i] = raw                     # first valid sample initialises
            prev = raw
        else:
            out[i] = alpha * raw + (1.0 - alpha) * prev
            prev = out[i]

    return EMAOutput(angle=out, blend=blend, weight_count=w_hist, tau=tau_hist)
