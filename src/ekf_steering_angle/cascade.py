"""The full causal cascade: conditioned channels in, calibrated angle out.

::

    intervals -> validity -> Hampel -> per-wheel KF        (channels.py)
              -> geometry on CLEAN channels                (geometry.py)
              -> angle KF: ZUPT + manoeuvre-gated R + Huber + slew cap
              -> causal fixed-lag RTS smoother
              -> frozen odd amplitude map                  (nonlinear.py)

Three ideas here are not in a textbook constant-velocity filter, and each one
exists because of a specific way the plain filter fails.

**Manoeuvre-gated measurement noise.**  The filter distrusts its input by
default, smoothing hard.  Trusting it more only when something real is
happening requires distinguishing a genuine turn from a noise burst, and the
discriminator is the *sign history* of the innovation.  Quantisation noise
alternates sign; a real turn pushes the innovation the same way for many
consecutive cycles.  So the gate tracks an EMA of the **signed** innovation and
opens only on a sustained one-sided bias.  A sub-second burst of large but
alternating innovations -- which would fool any magnitude-based gate -- cannot
open it.

**Speed-scaled slew cap.**  The steering geometry can only change as the
vehicle rolls.  At a standstill the angle physically cannot slew, and at low
speed it can only change slowly.  So the permitted per-cycle change is bounded
by ``slew_per_speed * speed * dt``.  This kills the impossible single-cycle
kinks that survive everything else, and it costs nothing during fast
manoeuvres because the bound grows with speed exactly when the vehicle can
actually move that fast.

**Causal fixed-lag smoother.**  A full RTS backward pass is beautiful and
non-causal -- it needs the whole recording, so it cannot run on a vehicle.
Running the backward pass over a short trailing window instead recovers most of
the benefit for a bounded, known latency of ``lag * dt``.  It is a deliberate
purchase of a small fixed delay for a large reduction in jitter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .channels import ChannelConditionerConfig, ConditionedChannels, condition_channels
from .geometry import GAIN, PIVOT
from .nonlinear import OddMap, apply_odd_map, fit_odd_map

__all__ = ["AngleFilterConfig", "CascadeConfig", "CascadeResult",
           "run_angle_filter", "fixed_lag_smooth", "run_cascade"]


@dataclass(frozen=True)
class AngleFilterConfig:
    """Angle-domain filter tuning.

    Defaults are tuned against the synthetic drive in
    :mod:`ekf_steering_angle.synth`.  They are a starting point for a real
    vehicle, not a recommendation.
    """

    dt: float = 0.02

    q_rate: Optional[float] = None
    """Process-noise sigma on the angular rate.  ``None`` derives it.

    Every noise constant below defaults to ``None`` and is derived from the
    measurement itself.  That is not laziness -- it is the only defensible
    default.  These are absolute magnitudes in the angle's own units, and how
    noisy the measurement is depends on encoder resolution, wheel size, cycle
    rate and how well the upstream conditioning worked.  A value tuned on one
    vehicle silently mistunes the next: too large and the filter over-damps
    until it lags the truth entirely, too small and it tracks the noise.
    Set them explicitly once you have characterised your own vehicle.
    """

    r_steady: Optional[float] = None
    """Measurement sigma when nothing is happening -- deliberately large.
    Derived as :attr:`steady_factor` times the measured roughness."""

    r_manoeuvre: Optional[float] = None
    """Measurement sigma once the gate is fully open.  Derived as the measured
    roughness itself."""

    steady_factor: float = 6.0
    """How much more the filter distrusts the measurement when nothing is
    happening.  Dimensionless, so it *is* portable between vehicles."""

    bias_tau: float = 0.7
    """Time constant of the signed-innovation EMA, seconds."""

    bias_lo: Optional[float] = None
    """Signed-innovation bias below which the gate stays shut.  Derived as one
    measured sigma: less than that is indistinguishable from noise."""

    bias_hi: Optional[float] = None
    """Bias at which the gate is fully open.  Derived as three sigma."""

    huber: Optional[float] = None
    """Innovation magnitude beyond which R is inflated linearly.  Derived as
    four sigma."""

    slew_per_speed: Optional[float] = None
    """Permitted angle rate per unit speed, degrees/second per m/s.

    ``None`` disables the cap.  Unlike the noise constants this one cannot be
    derived from the signal -- it is a genuine property of the steering
    geometry, so it has to be measured or specified rather than guessed.
    """

    speed_hold: float = 0.5
    """Below this the vehicle counts as stationary: no measurement is accepted
    and a zero-rate pseudo-measurement is applied instead."""

    r_zupt: float = 0.05
    """Sigma of the zero-velocity pseudo-measurement on the rate state."""

    use_zupt: bool = True
    use_gate: bool = True
    lag: int = 5
    """Fixed-lag smoother window, cycles.  0 disables it."""


@dataclass(frozen=True)
class CascadeConfig:
    channels: ChannelConditionerConfig = field(default_factory=ChannelConditionerConfig)
    angle: AngleFilterConfig = field(default_factory=AngleFilterConfig)
    pivot: float = PIVOT
    gain: float = GAIN


@dataclass
class CascadeResult:
    t: np.ndarray
    speed: np.ndarray
    conditioned: ConditionedChannels
    angle_raw: np.ndarray
    """Geometry applied to conditioned channels, before the angle filter."""

    angle_filtered: np.ndarray
    """After the angle KF and the fixed-lag smoother, before amplitude."""

    angle: np.ndarray
    """Final output: amplitude map applied."""

    rate: np.ndarray
    std: np.ndarray
    gate: np.ndarray
    """Gate opening in [0, 1] per cycle -- 0 shut, 1 fully open."""

    n_zupt: int
    n_slew_clipped: int
    amplitude_map: Optional[OddMap]

    def __len__(self) -> int:
        return int(self.angle.size)


def _joseph(x, P, z, R, H):
    PHT = P @ H.T
    S = (H @ PHT).item() + R
    K = PHT / S
    innovation = z - (H @ x).item()
    x = x + K[:, 0] * innovation
    A = np.eye(P.shape[0]) - K @ H
    P = A @ P @ A.T + (K * R) @ K.T
    return x, P, innovation


def run_angle_filter(measurement, speed,
                     config: AngleFilterConfig = AngleFilterConfig()):
    """Angle-domain Kalman filter with ZUPT, manoeuvre gating and a slew cap.

    Parameters
    ----------
    measurement:
        Per-cycle angle from the geometry, ``nan`` where unavailable.
    speed:
        Vehicle speed.

    Returns
    -------
    dict with ``angle``, ``rate``, ``std``, ``gate``, ``n_zupt``,
    ``n_slew_clipped``, and the per-cycle filtered states needed by the
    smoother.
    """
    from .channels import estimate_noise

    z = np.asarray(measurement, dtype=float)
    v = np.asarray(speed, dtype=float)
    n = z.size
    dt = config.dt

    # Derive every noise magnitude from the measurement unless pinned.
    sigma, rate_scale = estimate_noise(z)
    r_man = config.r_manoeuvre if config.r_manoeuvre is not None else sigma
    r_std = (config.r_steady if config.r_steady is not None
             else config.steady_factor * sigma)
    q_rate = (config.q_rate if config.q_rate is not None
              else rate_scale / max(dt, 1e-9))
    bias_lo = config.bias_lo if config.bias_lo is not None else 1.0 * sigma
    bias_hi = config.bias_hi if config.bias_hi is not None else 3.0 * sigma
    huber = config.huber if config.huber is not None else 4.0 * sigma
    use_slew = config.slew_per_speed is not None

    F = np.array([[1.0, dt], [0.0, 1.0]])
    Q = np.diag([0.0, (q_rate * dt) ** 2])
    H_ang = np.array([[1.0, 0.0]])
    H_rate = np.array([[0.0, 1.0]])

    finite = np.flatnonzero(np.isfinite(z))
    x = np.array([z[finite[0]] if finite.size else PIVOT, 0.0])
    P = np.diag([r_std ** 2, 1.0])

    ang = np.full(n, np.nan)
    rate = np.full(n, np.nan)
    std = np.full(n, np.nan)
    gate = np.zeros(n)
    xs = np.zeros((n, 2))
    Ps = np.zeros((n, 2, 2))
    bias = 0.0
    alpha = dt / max(config.bias_tau, 1e-9)
    n_zupt = 0
    n_clip = 0
    prev = x[0]

    for i in range(n):
        x = F @ x
        P = F @ P @ F.T + Q

        stationary = abs(v[i]) < config.speed_hold

        if stationary:
            if config.use_zupt:
                x, P, _ = _joseph(x, P, 0.0, config.r_zupt ** 2, H_rate)
                n_zupt += 1
            bias *= (1.0 - alpha)
        elif np.isfinite(z[i]):
            innovation = z[i] - (H_ang @ x).item()
            bias = (1.0 - alpha) * bias + alpha * innovation   # SIGNED

            if config.use_gate:
                span = max(bias_hi - bias_lo, 1e-9)
                g = float(np.clip((abs(bias) - bias_lo) / span, 0.0, 1.0))
            else:
                g = 1.0
            gate[i] = g

            r = r_std - (r_std - r_man) * g
            if np.isfinite(huber) and huber > 0:
                r *= max(1.0, abs(innovation) / huber)
            x, P, _ = _joseph(x, P, z[i], r ** 2, H_ang)

        if use_slew:
            limit = config.slew_per_speed * max(abs(v[i]), 0.0) * dt
            delta = x[0] - prev
            if abs(delta) > limit:
                x[0] = prev + np.sign(delta) * limit
                n_clip += 1
        prev = x[0]

        ang[i] = x[0]
        rate[i] = x[1]
        std[i] = float(np.sqrt(max(P[0, 0], 0.0)))
        xs[i] = x
        Ps[i] = P

    return dict(angle=ang, rate=rate, std=std, gate=gate, states=xs,
                covs=Ps, n_zupt=n_zupt, n_slew_clipped=n_clip, F=F, Q=Q)


def fixed_lag_smooth(states, covs, F, Q, lag: int):
    """Causal fixed-lag RTS: backward pass over ``[i, i+lag]`` only.

    Output ``i`` is available at time ``i + lag``, so the latency is
    ``lag * dt`` -- bounded, known, and small.  A full RTS pass would be
    smoother but needs the end of the recording, which a vehicle does not have.
    """
    states = np.asarray(states, dtype=float)
    covs = np.asarray(covs, dtype=float)
    n = states.shape[0]
    if lag <= 0 or n == 0:
        return states[:, 0].copy()

    out = states[:, 0].copy()
    for i in range(n):
        end = min(i + lag, n - 1)
        xs = states[i:end + 1].copy()
        Ps = covs[i:end + 1].copy()
        for k in range(xs.shape[0] - 2, -1, -1):
            P_pred = F @ Ps[k] @ F.T + Q
            try:
                C = Ps[k] @ F.T @ np.linalg.inv(P_pred)
            except np.linalg.LinAlgError:      # pragma: no cover - degenerate
                continue
            xs[k] = xs[k] + C @ (xs[k + 1] - F @ xs[k])
            Ps[k] = Ps[k] + C @ (Ps[k + 1] - P_pred) @ C.T
        out[i] = xs[0, 0]
    return out


def run_cascade(drive, config: CascadeConfig = CascadeConfig(),
                reference: Optional[np.ndarray] = None,
                amplitude_map: Optional[OddMap] = None,
                fit_amplitude: bool = True) -> CascadeResult:
    """Channel conditioning, geometry, angle filter, smoother, amplitude map.

    ``reference`` is used for exactly one thing: fitting the two amplitude
    constants, offline, once.  Pass a pre-fitted ``amplitude_map`` (or
    ``fit_amplitude=False``) and no reference is touched at all -- which is the
    deployed configuration, and what
    :func:`~ekf_steering_angle.leakage.scramble_test` verifies.
    """
    from .geometry import wheel_signals_to_angle

    speed = np.asarray(drive.speed, dtype=float)
    cond = condition_channels(drive.interval_left_us, drive.interval_right_us,
                              speed, config.channels)

    # Interval is inverse to speed, so the channels are swapped to keep the
    # turn-direction sign.  Geometry on CONDITIONED channels -- the whole point.
    angle_raw = wheel_signals_to_angle(cond.right, cond.left,
                                       pivot=config.pivot, gain=config.gain)
    angle_raw = np.where(cond.valid, angle_raw, np.nan)

    filt = run_angle_filter(angle_raw, speed, config.angle)
    smoothed = fixed_lag_smooth(filt["states"], filt["covs"], filt["F"],
                                filt["Q"], config.angle.lag)

    moving = np.abs(speed) >= config.angle.speed_hold
    mapping = amplitude_map
    if mapping is None and fit_amplitude:
        ref = reference if reference is not None else getattr(drive, "angle_true", None)
        if ref is not None:
            mapping = fit_odd_map(smoothed, ref, mask=moving, pivot=config.pivot)

    angle = apply_odd_map(smoothed, mapping) if mapping is not None else smoothed.copy()

    return CascadeResult(
        t=np.asarray(drive.t, dtype=float),
        speed=speed,
        conditioned=cond,
        angle_raw=angle_raw,
        angle_filtered=smoothed,
        angle=angle,
        rate=filt["rate"],
        std=filt["std"],
        gate=filt["gate"],
        n_zupt=filt["n_zupt"],
        n_slew_clipped=filt["n_slew_clipped"],
        amplitude_map=mapping,
    )
