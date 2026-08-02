"""Two-state Kalman filter over the two encoder estimators.

State
-----
``x = [theta, theta_dot]`` -- encoded steering angle and its rate.

Process
-------
Constant velocity::

    F = [[1, dt],
         [0,  1]]        Q = diag(q_angle^2, q_rate^2)

``q_angle`` defaults to zero: the angle is not given its own random walk, so
position uncertainty enters only through the rate state.  A direct random walk
on the angle is the single most effective way to inject jitter into the output,
because it lets the filter believe the angle can move without the rate ever
being non-zero.

Measurements
------------
Both estimators observe the angle directly, ``H = [1, 0]``, and are applied
sequentially within a cycle.  Their noise is scheduled *in opposite directions*
with speed, because their physics is opposite (see
:mod:`ekf_steering_angle.estimators`):

* count-rate: ``R = (r_count * v_ref_count / v)^2`` -- shrinks with speed, since
  a longer tick count per window means less quantisation.
* tick-interval: ``R = (r_interval * max(1, v / v_ref_interval))^2`` -- grows
  with speed, since a fixed timestamp jitter is a larger fraction of a shorter
  interval.

A Huber-style soft gate inflates the tick-interval variance in proportion to
how far its innovation exceeds ``huber_gate``, so a one-off spike is
down-weighted instead of being either fully trusted or hard-rejected.

Joseph form
-----------
Every covariance update uses::

    P = (I - K H) P (I - K H)^T + K R K^T

rather than the shorter ``P = (I - K H) P``.  The short form is algebraically
equivalent only for the exactly optimal gain; the Joseph form stays symmetric
and positive semi-definite for *any* gain, which matters here because gains get
extreme -- a variance sentinel of 1e8 on a skipped measurement, a near-zero
ZUPT variance, and covariance that can grow across a long stop.  It costs one
extra matrix product on a 2x2.

Zero-velocity updates
---------------------
See :attr:`EKFConfig.use_zupt`.  This is the part of the filter that earns its
keep, and turning it off is a one-line experiment that reproduces the failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .geometry import PIVOT

__all__ = ["EKFConfig", "EKFOutput", "joseph_update", "run_ekf"]

_R_SKIP = 1e8
"""Variance sentinel that effectively disables a measurement."""


@dataclass(frozen=True)
class EKFConfig:
    """Filter tuning.

    The defaults are tuned on the synthetic drive in
    :mod:`ekf_steering_angle.synth` and are a starting point, not a
    recommendation for any particular vehicle.
    """

    dt: float = 0.02
    """Cycle period, seconds."""

    q_angle: float = 0.0
    """Process noise sigma on the angle, encoded units per step.

    Zero gives a clean constant-velocity model.  Raise it above zero if the
    steering can move while the vehicle is stationary -- see
    :attr:`use_zupt`.
    """

    q_rate: float = 0.6
    """Process noise sigma on the angular rate, encoded units/s per step."""

    r_count: float = 8.0
    """Count-rate measurement sigma at ``v_ref_count``."""

    v_ref_count: float = 2.0
    """Speed at which ``r_count`` applies; also the gating floor below which
    the count-rate measurement is skipped entirely."""

    r_interval: float = 6.0
    """Tick-interval measurement sigma at or below ``v_ref_interval``."""

    v_ref_interval: float = 2.0
    """Speed above which the tick-interval variance starts growing."""

    huber_gate: float = 12.0
    """Innovation (encoded units) beyond which the tick-interval variance is
    inflated linearly.  Set to ``inf`` to disable."""

    speed_hold: float = 0.3
    """Below this speed no angle measurement is accepted and, if
    :attr:`use_zupt` is set, a zero-velocity update is applied instead."""

    speed_clip: float = 15.0
    """Speed values are clipped into ``[0.1, speed_clip]`` before entering the
    noise schedules, so a single bad speed sample cannot collapse ``R``."""

    use_zupt: bool = True
    """Apply a zero-velocity update when the vehicle is stationary.

    The update is a pseudo-measurement ``theta_dot = 0`` with variance
    ``r_zupt^2``, applied through ``H = [0, 1]``.  It costs one 2x2 update per
    stationary cycle and it is the difference between a filter that works and
    one that does not:

    Without it, no measurement of any kind reaches the filter while the vehicle
    is stopped -- both estimators are blind, by construction.  The prediction
    step then runs unopposed, and for a constant-velocity model the covariance
    grows without bound: the rate variance linearly in the number of stationary
    cycles, the angle/rate covariance quadratically, and the angle variance
    *cubically*.  A fifteen-second stop at 50 Hz is 750 unopposed predictions.

    When motion resumes, the first measurement therefore arrives at a filter
    whose angle variance dwarfs the measurement variance, so the Kalman gain is
    effectively 1 and the filter snaps onto a single noisy sample -- and,
    through the inflated cross-covariance, hands that sample's error to the
    rate state as a large spurious slope.  The estimate then ramps away from
    the truth and takes seconds to recover, every time.  On a drive with
    several stops that is a filter that is wrong exactly when it is being asked
    a fresh question.

    With the ZUPT, the rate state is pinned during rest, so its variance stops
    growing and the angle variance stops growing with it.  The filter comes out
    of a stop as confident as it went in, and the first real measurement is
    weighted normally.

    The physical claim behind it: *the steering angle cannot change while the
    vehicle is not moving.*  That is exactly true for a trailed or drawbar
    geometry, where the angle is kinematically driven by the motion itself.  It
    is **not** true for a hydraulically steered axle that can be turned at
    standstill.  For that case keep the ZUPT -- the rate really is zero in the
    sense the filter means -- but give :attr:`q_angle` a non-zero value so the
    angle uncertainty still grows during rest.
    """

    r_zupt: float = 0.05
    """Sigma of the zero-velocity pseudo-measurement, encoded units/s."""

    initial_angle: Optional[float] = None
    """Starting angle.  ``None`` warm-starts from the first valid tick-interval
    sample, falling back to ``pivot``.  No reference sensor is consulted."""

    initial_p_angle: float = 50.0
    """Initial angle variance."""

    initial_p_rate: float = 1.0
    """Initial rate variance."""

    slew_max: Optional[float] = None
    """Optional physical clamp on ``|d theta / dt|`` of the *published* angle,
    encoded units per second.  ``None`` (the default) leaves the filter output
    untouched; a real deployment usually wants this set to just above the
    fastest the linkage can physically move, as a last-resort safety net.  It
    is off by default here so that the ZUPT experiment shows the raw filter
    behaviour rather than a clamped version of it."""

    pivot: float = PIVOT
    """Fallback initial angle when nothing else is available."""


@dataclass
class EKFOutput:
    """Filter history."""

    angle: np.ndarray
    rate: np.ndarray
    std: np.ndarray
    """Square root of the angle variance, i.e. the +-1 sigma band."""

    p_angle: np.ndarray
    p_rate: np.ndarray
    innovation_interval: np.ndarray
    """Tick-interval innovation, ``nan`` on cycles where it was not applied."""

    n_zupt: int
    """Number of cycles on which a zero-velocity update was applied."""


def joseph_update(x: np.ndarray, P: np.ndarray, z: float, R: float,
                  H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One scalar Kalman measurement update in Joseph form.

    Parameters
    ----------
    x:
        State, shape ``(n,)``.
    P:
        Covariance, shape ``(n, n)``.
    z, R:
        Scalar measurement and its variance.
    H:
        Observation row, shape ``(1, n)``.

    Returns
    -------
    tuple
        Updated ``(x, P)``.  ``P`` is symmetric and positive semi-definite for
        any gain, which the short-form update does not guarantee.
    """
    PHT = P @ H.T                                  # (n, 1)
    S = (H @ PHT).item() + R                         # scalar innovation variance
    K = PHT / S                                    # (n, 1)
    innovation = z - (H @ x).item()
    x = x + K[:, 0] * innovation
    I_KH = np.eye(x.size) - K @ H
    P = I_KH @ P @ I_KH.T + R * (K @ K.T)          # Joseph form
    return x, P


def run_ekf(count_angle, interval_angle, speed,
            config: EKFConfig = EKFConfig()) -> EKFOutput:
    """Run the filter over a whole recording.

    Parameters
    ----------
    count_angle, interval_angle:
        Per-cycle, scale-calibrated angle estimates; ``nan`` where invalid.
    speed:
        Vehicle speed, m/s.
    config:
        See :class:`EKFConfig`.

    Returns
    -------
    EKFOutput
    """
    m1 = np.asarray(count_angle, dtype=float)
    m2 = np.asarray(interval_angle, dtype=float)
    v = np.asarray(speed, dtype=float)
    n = v.size
    dt = config.dt

    F = np.array([[1.0, dt], [0.0, 1.0]])
    H_angle = np.array([[1.0, 0.0]])
    H_rate = np.array([[0.0, 1.0]])
    Q = np.diag([config.q_angle ** 2, config.q_rate ** 2])

    if config.initial_angle is not None:
        angle0 = float(config.initial_angle)
    else:
        first = np.flatnonzero(np.isfinite(m2))
        angle0 = float(m2[first[0]]) if first.size else float(config.pivot)

    x = np.array([angle0, 0.0])
    P = np.diag([config.initial_p_angle, config.initial_p_rate])

    out_angle = np.empty(n)
    out_rate = np.empty(n)
    out_std = np.empty(n)
    out_p_angle = np.empty(n)
    out_p_rate = np.empty(n)
    out_inn = np.full(n, np.nan)
    n_zupt = 0

    prev_published = angle0
    step_max = None if config.slew_max is None else config.slew_max * dt

    for i in range(n):
        spd = v[i]

        # -- predict ---------------------------------------------------------
        x = F @ x
        P = F @ P @ F.T + Q

        stationary = spd < config.speed_hold

        # -- zero-velocity update -------------------------------------------
        if stationary and config.use_zupt:
            x, P = joseph_update(x, P, 0.0, config.r_zupt ** 2, H_rate)
            n_zupt += 1

        spd_c = float(np.clip(spd, 0.1, config.speed_clip))

        # -- tick-interval measurement --------------------------------------
        R2 = _R_SKIP
        if np.isfinite(m2[i]) and not stationary:
            innovation = m2[i] - (H_angle @ x).item()
            out_inn[i] = innovation
            sigma = config.r_interval * max(1.0, spd_c / config.v_ref_interval)
            huber = max(1.0, abs(innovation) / config.huber_gate) \
                if np.isfinite(config.huber_gate) else 1.0
            R2 = (sigma * huber) ** 2

        # -- count-rate measurement -----------------------------------------
        R1 = _R_SKIP
        if np.isfinite(m1[i]) and spd >= config.v_ref_count:
            R1 = (config.r_count * config.v_ref_count / spd_c) ** 2

        for z, R in ((m2[i], R2), (m1[i], R1)):
            if R < _R_SKIP:
                x, P = joseph_update(x, P, float(z), float(R), H_angle)

        # -- optional physical slew clamp on the published angle -------------
        if step_max is not None and not stationary:
            d = x[0] - prev_published
            if abs(d) > step_max:
                x[0] = prev_published + np.sign(d) * step_max
        prev_published = x[0]

        out_angle[i] = x[0]
        out_rate[i] = x[1]
        out_p_angle[i] = P[0, 0]
        out_p_rate[i] = P[1, 1]
        out_std[i] = np.sqrt(max(P[0, 0], 0.0))

    return EKFOutput(
        angle=out_angle,
        rate=out_rate,
        std=out_std,
        p_angle=out_p_angle,
        p_rate=out_p_rate,
        innovation_interval=out_inn,
        n_zupt=n_zupt,
    )
