"""Channel conditioning -- clean the wheel signals *before* the ratio.

This module exists because of one measurement fact, and it is the single most
important idea in this repository.

The steering estimate is a ratio of the two wheel channels.  Near straight
ahead the two channels are nearly equal, so the estimate is a *difference of
two nearly-equal noisy quantities* -- the classic noise-amplifying operation.
Worse, tick intervals arrive as integer microsecond counts, so the noise is not
gentle and Gaussian but a hard quantisation staircase.  A one-microsecond step
on either channel becomes a degree-level step on the angle, and it does so most
violently exactly where precision matters most: close to straight.

The conventional pipeline is *compute the angle, then filter it*.  That is
structurally wrong here.  By the time the ratio has been taken, the
quantisation has already been amplified into the signal, and every downstream
filter is trying to remove noise that the pipeline itself manufactured.

So the filtering moves upstream.  Each wheel channel on its own is a single,
smooth, high-SNR physical signal -- an interval that varies slowly as the wheel
speeds up and slows down.  Smoothing *that* is easy and well-posed.  The ratio
is then taken on conditioned channels and the amplification has far less to
work with.

Two stages, both strictly causal:

1. :func:`hampel_causal` -- reject outlier bursts (a dropped or doubled tick)
   without touching clean samples.
2. :func:`wheel_channel_kf` -- a constant-velocity Kalman smoother per channel,
   with speed-adaptive process noise.

The speed adaptation matters more than it looks.  Interval quantisation is
*relatively* worst when intervals are long, i.e. when the wheel is turning
slowly, so the filter should smooth hard at low speed.  At high speed the
channel is already clean and the vehicle is manoeuvring fastest, so the filter
should get out of the way and track.  A fixed process noise has to choose one
or the other and is wrong half the time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = [
    "estimate_noise",
    "HampelConfig",
    "WheelKFConfig",
    "ChannelConditionerConfig",
    "ConditionedChannels",
    "hampel_causal",
    "wheel_channel_kf",
    "condition_channels",
]


@dataclass(frozen=True)
class HampelConfig:
    """Causal Hampel outlier rejector."""

    window: int = 9
    """Trailing window length in samples, including the sample under test."""

    n_sigma: float = 2.5
    """Rejection threshold in robust standard deviations."""

    min_valid: int = 3
    """Minimum valid samples in the window before the test is applied at all.

    Below this the local statistics are meaningless and the sample is passed
    through untouched -- refusing to judge is better than judging on noise.
    """


@dataclass(frozen=True)
class WheelKFConfig:
    """Per-channel constant-velocity Kalman smoother."""

    q: Optional[float] = None
    """Base process-noise sigma on the channel rate, microseconds/second.

    ``None`` derives it from the channel itself (see :func:`estimate_noise`).
    Deriving beats hard-coding: these constants are in microseconds and scale
    with wheel size, encoder resolution and gearing, so a number tuned on one
    vehicle is meaningless on the next.
    """

    r: Optional[float] = None
    """Measurement-noise sigma on the channel, microseconds.  ``None`` derives
    it from the observed sample-to-sample roughness."""

    v_ref: float = 2.0
    """Speed at which the process-noise scale is exactly 1."""

    scale_lo: float = 1.0
    """Lower clamp on the speed-derived process-noise scale (heavy smoothing)."""

    scale_hi: float = 6.0
    """Upper clamp (light smoothing, fast tracking)."""


@dataclass(frozen=True)
class ChannelConditionerConfig:
    """Both stages, plus the validity window."""

    hampel: HampelConfig = HampelConfig()
    kf: WheelKFConfig = WheelKFConfig()
    interval_max_us: Optional[float] = None
    """Absolute staleness cap, microseconds.

    ``None`` means no fixed cap: validity is finite-and-positive only.  A hard
    threshold here is a vehicle-specific calibration -- what counts as "the
    wheel has stopped" depends on encoder resolution and wheel circumference --
    so it is deliberately not given a default.  Set it if you know your vehicle.
    """

    dt: float = 0.02


@dataclass
class ConditionedChannels:
    """Cleaned channels plus the masks that explain what happened to them."""

    left: np.ndarray
    right: np.ndarray
    valid: np.ndarray
    """True where both channels carried usable information."""

    rejected_left: np.ndarray
    rejected_right: np.ndarray
    """True where the Hampel stage replaced a sample."""

    def __len__(self) -> int:
        return int(self.left.size)


def estimate_noise(x) -> tuple:
    """Robustly estimate (measurement sigma, rate sigma) from a channel.

    The measurement noise is taken from the **second** difference, which
    annihilates any locally-linear trend and so measures roughness rather than
    motion.  For white noise ``var(x[i-1] - 2x[i] + x[i+1]) = 6 sigma^2``,
    hence the ``sqrt(6)``.  A median-absolute-deviation scale is used instead
    of a standard deviation so that genuine outliers do not inflate the
    estimate they are supposed to be measured against.

    The rate noise comes from the first difference, which is dominated by real
    motion -- exactly what the process model should be allowed to follow.
    """
    x = np.asarray(x, dtype=float)
    good = x[np.isfinite(x)]
    if good.size < 8:
        return 1.0, 1.0
    d2 = good[2:] - 2.0 * good[1:-1] + good[:-2]
    sigma = 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0)
    d1 = np.diff(good)
    rate = 1.4826 * np.median(np.abs(d1 - np.median(d1)))
    return float(max(sigma, 1e-9)), float(max(rate, 1e-9))


def _robust_scale(window: np.ndarray) -> float:
    """1.4826 * MAD -- the consistent estimator of sigma for Gaussian data."""
    med = np.median(window)
    return 1.4826 * np.median(np.abs(window - med))


def hampel_causal(x, config: HampelConfig = HampelConfig()):
    """Reject outliers using only past samples.

    For each sample, the median and robust scale are computed over the trailing
    window.  A sample is replaced by that median **only** if it lies more than
    ``n_sigma`` robust standard deviations away; otherwise it passes through
    completely untouched.

    That asymmetry is the point.  A moving-average or median filter smooths
    *everything* and therefore lags everything.  This rejects the genuinely
    bad samples and adds no lag at all to the good ones -- which is what you
    want ahead of a Kalman filter, whose own job is the smoothing.

    Returns
    -------
    (cleaned, rejected)
        ``rejected`` marks the samples that were replaced.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    out = x.copy()
    rejected = np.zeros(n, dtype=bool)
    w = max(2, int(config.window))

    for i in range(n):
        if not np.isfinite(x[i]):
            continue
        lo = max(0, i - w + 1)
        window = out[lo:i + 1]
        window = window[np.isfinite(window)]
        if window.size < config.min_valid:
            continue
        med = np.median(window)
        sigma = _robust_scale(window)
        if sigma <= 0.0:
            continue
        if abs(x[i] - med) > config.n_sigma * sigma:
            out[i] = med
            rejected[i] = True
    return out, rejected


def wheel_channel_kf(x, speed, config: WheelKFConfig = WheelKFConfig(),
                     dt: float = 0.02):
    """Smooth one wheel channel with a speed-adaptive constant-velocity KF.

    State is ``[value, rate]``.  The measurement is the channel itself.  The
    process noise on the rate is scaled by speed::

        q_eff = q * clip(speed / v_ref, scale_lo, scale_hi)

    so the filter trusts its model when the wheel is slow (large, coarsely
    quantised intervals) and trusts the measurement when the wheel is fast
    (fine intervals, and real manoeuvre content to track).

    ``nan`` samples are treated as missing: the filter predicts through them
    without updating, which is exactly right when the wheel has stopped
    producing ticks.
    """
    x = np.asarray(x, dtype=float)
    speed = np.asarray(speed, dtype=float)
    n = x.size

    first = np.flatnonzero(np.isfinite(x))
    if first.size == 0:
        return np.full(n, np.nan)

    sigma_hat, rate_hat = estimate_noise(x)
    r_eff = config.r if config.r is not None else sigma_hat
    q_eff_base = config.q if config.q is not None else rate_hat / max(dt, 1e-9)

    F = np.array([[1.0, dt], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[r_eff ** 2]])

    state = np.array([x[first[0]], 0.0])
    P = np.diag([r_eff ** 2, (q_eff_base * 10.0) ** 2])
    out = np.full(n, np.nan)

    for i in range(n):
        scale = np.clip(abs(speed[i]) / config.v_ref, config.scale_lo,
                        config.scale_hi)
        q_eff = q_eff_base * scale
        Q = np.diag([0.0, (q_eff * dt) ** 2])

        state = F @ state
        P = F @ P @ F.T + Q

        if np.isfinite(x[i]):
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            state = state + (K @ (np.array([x[i]]) - H @ state)).ravel()
            A = np.eye(2) - K @ H
            P = A @ P @ A.T + K @ R @ K.T          # Joseph form

        out[i] = state[0]

    return out


def condition_channels(left_us, right_us, speed,
                       config: ChannelConditionerConfig = ChannelConditionerConfig()
                       ) -> ConditionedChannels:
    """Validity mask, then Hampel, then per-channel Kalman -- both wheels.

    This is the whole upstream half of the method.  Feed the result to the
    geometry rather than feeding it raw channels, and the ratio has far less
    quantisation noise to amplify.
    """
    left = np.asarray(left_us, dtype=float).copy()
    right = np.asarray(right_us, dtype=float).copy()

    def _mask(a):
        bad = ~np.isfinite(a) | (a <= 0.0)
        if config.interval_max_us is not None:
            bad |= a >= config.interval_max_us
        a[bad] = np.nan
        return ~bad

    ok_l = _mask(left)
    ok_r = _mask(right)

    left, rej_l = hampel_causal(left, config.hampel)
    right, rej_r = hampel_causal(right, config.hampel)

    left = wheel_channel_kf(left, speed, config.kf, config.dt)
    right = wheel_channel_kf(right, speed, config.kf, config.dt)

    return ConditionedChannels(
        left=left,
        right=right,
        valid=ok_l & ok_r,
        rejected_left=rej_l,
        rejected_right=rej_r,
    )
