"""Synthetic wheel-encoder drive generator.

Everything in this repository -- every figure, every test assertion, every
number quoted in the README -- is produced from this generator.  It is
reproducibly seeded, so ``make_drive(seed=7)`` gives byte-identical output on
any machine with the same numpy version.

What it simulates
-----------------
A vehicle with one incremental encoder per tracked wheel, read by a fixed-rate
control loop (50 Hz by default).  Per cycle the loop can see:

``count_left`` / ``count_right``
    Free-running cumulative tick counters -- monotone integers.  The *only*
    way to get speed out of them is to difference them, and differencing an
    integer counter over a short window is exactly where quantisation bites.

``interval_left_us`` / ``interval_right_us``
    Firmware-reported time between the last two ticks, in microseconds.  A
    per-cycle quantity with no window, so it recovers the instant a wheel
    starts turning again -- but it is inverse to speed, which is the source of
    the sign trap documented in :mod:`ekf_steering_angle.estimators`.

``speed``
    An independent vehicle speed signal, as is normally available on a machine
    bus.  Used only for gating and noise scheduling, never as an angle input.

``angle_true`` / ``speed_true``
    Ground truth, for scoring.  A real installation does not have these; that
    is the entire point of the exercise.

Firmware interval model
-----------------------
The interval channel reports the elapsed time between the last two observed
ticks, *or* the time since the last tick if that is already longer.  That
second clause is what makes the channel self-invalidating: when a wheel stops,
the reported interval grows without bound and crosses
:attr:`EncoderSpec.max_interval_us`, which is precisely the validity test the
tick-interval estimator applies.  Firmware that latches the last interval
forever instead would need a separate staleness flag.

Noise model
-----------
Tick *timestamps* carry Gaussian capture jitter and are quantised to the
capture timer's resolution; interval noise is then the difference of two
jittered timestamps.  This is deliberately not "add noise to the angle": it
reproduces the two opposite noise scalings that the whole filter design turns
on --

* the **count-rate** channel gets *better* with speed (more ticks per window,
  so the +-1 tick quantisation is a smaller fraction), and
* the **tick-interval** channel gets *worse* with speed (a fixed timestamp
  jitter is a larger fraction of a shorter interval).

Those two opposite slopes are why the EKF measurement noise is speed-scheduled
in opposite directions for the two channels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .geometry import GAIN, PIVOT, angle_to_ratio

__all__ = [
    "EncoderSpec",
    "DriveProfile",
    "Drive",
    "DEFAULT_PROFILE",
    "make_drive",
]


@dataclass(frozen=True)
class EncoderSpec:
    """Encoder and acquisition parameters.

    These are round placeholder values chosen to make the simulation legible;
    they are not measurements of any particular vehicle.  ``ticks_per_metre =
    50`` together with a 50 Hz loop makes ticks-per-cycle numerically equal to
    speed in m/s, which keeps the validity discussion easy to follow: the
    count-rate model's ~2 ticks/cycle floor lands at exactly 2 m/s.
    """

    ticks_per_metre: float = 50.0
    """Encoder ticks per metre of wheel travel."""

    timer_quantum_us: float = 1.0
    """Resolution of the capture timer, microseconds."""

    timestamp_jitter_us: float = 80.0
    """1-sigma Gaussian jitter on each tick timestamp, microseconds."""

    max_interval_us: float = 200_000.0
    """Reported intervals above this mean "wheel effectively stopped"."""

    angle_roughness_deg: float = 0.20
    """1-sigma of band-limited *physical* drawbar chatter, degrees.

    The default is calibrated so the synthetic reference's own 99.9th-percentile
    angular acceleration lands in the range measured on field recordings.

    A real trailed drawbar is kicked around by terrain: ruts, stones, load shift.
    That motion is genuine -- the wheels see it, so it must be injected before the
    encoder signals are derived, not added to the reference afterwards.

    Without it the synthetic reference is far smoother than a real one, and any
    feasibility test scored against it is unrealistically strict: every filter
    appears to violate the acceleration bound because the bound is set by a
    drawbar that glides.
    """

    angle_roughness_hz: float = 3.0
    """Corner frequency of that chatter, Hz."""

    reference_quantum_deg: float = 0.1
    """Resolution of the reference angle sensor, degrees.

    A real sensor reports quantised values, and that quantisation shows up in the
    reference's own acceleration tail.  Scoring an estimate against an unquantised
    reference compares it to something no sensor could produce.
    """

    radius_mismatch: float = 1.015
    """Ratio of the two wheels' effective rolling circumference.

    Tyre pressure, wear and load make the left and right rolling radii differ
    by a percent or two on a real machine, and the method is a *ratio* of the
    two wheel signals, so a mismatch of ``m`` biases the ratio by ``m``
    directly.  With ``d(theta)/d(r) ~ 2*gain`` near straight-ahead, 1.5 % of
    mismatch is roughly 1.5 encoded units of apparent steering offset that is
    present whether or not the vehicle is turning.

    This is the dominant systematic error of the whole approach, and it is not
    removable by filtering -- a filter cannot distinguish a constant ratio bias
    from a constant steering angle.  It is set non-zero by default so that
    nothing here is demonstrated on unrealistically matched wheels.  The
    multiplicative scale calibration absorbs only part of it, since the bias is
    an offset and the fit is a gain; removing the rest needs a straight-line
    zeroing procedure, which is out of scope here.
    """

    linkage_saturation: float = 90.0
    """Scale of the steering-angle-to-curvature saturation, encoded units.

    The wheels do not observe the steering angle; they observe *path
    curvature*.  Those two are proportional only for small angles.  Every real
    steering geometry -- Ackermann, articulated, drawbar -- has a curvature
    gain that falls off as the angle grows, so a proxy that is affine in
    curvature systematically **under-reads large steering angles**.

    Modelled here as the odd, saturating map

    .. math::

        d_\\mathrm{curvature} = A \\tanh(d_\\mathrm{steering} / A)

    with ``A = linkage_saturation``.  At the default, a deviation of 25 encoded
    units is under-read by about 2 %, one of 55 units by about 10 %.

    This is the origin of the amplitude attenuation analysed in
    :mod:`ekf_steering_angle.amplitude`, and the reason a *single* global
    amplitude correction is a compromise: the correction the signal needs
    depends on how far from centre it currently is, and no constant can track
    that.  Set to ``inf`` to disable and study filter dynamics in isolation.
    """

    speed_noise: float = 0.03
    """1-sigma noise on the vehicle speed signal, m/s."""

    speed_deadband: float = 0.05
    """Vehicle speed signal reads exactly zero below this, m/s."""


@dataclass(frozen=True)
class DriveProfile:
    """A scripted drive as a list of ``(duration_s, speed_mps, angle)`` knots.

    Speed and encoded angle are linearly interpolated between knots and then
    passed through a short low-pass so the commanded profile is differentiable
    -- a real vehicle cannot step its speed or its steering.
    """

    knots: Sequence[tuple[float, float, float]]
    smooth_s: float = 0.6
    """Time constant of the profile low-pass, seconds."""


DEFAULT_PROFILE = DriveProfile(
    knots=(
        # (seconds to reach this knot, speed [m/s], encoded angle)
        #
        # 1. Stationary warm-up, steering held off-centre.  Nothing turns, no
        #    ticks arrive, both estimators are blind for 14 s.  This is the
        #    phase that destroys a filter without ZUPT.
        (0.0, 0.0, 112.0),
        (14.0, 0.0, 112.0),
        # 2. Creep at 1 m/s = 1 tick/cycle, below the count-rate model's floor,
        #    so only the tick-interval model is alive through here.
        (4.0, 1.0, 108.0),
        (9.0, 1.0, 70.0),
        (2.0, 1.0, 70.0),
        (8.0, 1.2, 122.0),
        # 3. Full stop mid-drive.  The tick-interval channel self-invalidates
        #    within a few cycles; the count-rate window drains more slowly.
        (4.0, 0.0, 122.0),
        (7.0, 0.0, 122.0),
        # 4. Working speed, moderate turns -- both estimators valid.
        (5.0, 3.0, 100.0),
        (7.0, 3.2, 142.0),
        (1.5, 3.2, 142.0),
        (7.0, 3.0, 46.0),
        (1.5, 3.0, 46.0),
        (6.0, 3.4, 134.0),
        (6.0, 3.0, 58.0),
        # 5. Transport speed with fast reversals, up to ~45 encoded units/s.
        #    Amplitude attenuation lives here: the tick-interval channel is at
        #    its noisiest exactly when the turn is at its sharpest, so the
        #    filter has to smooth hardest where it can least afford to.
        (5.0, 5.5, 96.0),
        (2.2, 5.5, 150.0),
        (1.0, 5.5, 150.0),
        (2.4, 5.5, 40.0),
        (1.0, 5.5, 40.0),
        (2.2, 5.5, 148.0),
        (1.0, 5.5, 148.0),
        (2.4, 5.5, 42.0),
        (1.0, 5.5, 42.0),
        (4.0, 5.0, 116.0),
        # 6. Decelerate to a stop.
        (5.0, 0.8, 96.0),
        (4.0, 0.0, 92.0),
        (4.0, 0.0, 92.0),
    ),
    smooth_s=0.40,
)
"""The drive used for every figure and test in this repository.

Just under two minutes covering, in order: a stationary warm-up, a creep phase
below the count-rate model's validity floor, a full mid-drive stop, a
working-speed section where both estimators are valid, a transport-speed
section with fast steering reversals, and a final stop.  The commanded swing
spans roughly 45 to 146 encoded units.
"""


@dataclass
class Drive:
    """One synthetic recording.

    Attributes
    ----------
    t:
        Cycle timestamps, seconds.
    count_left, count_right:
        Cumulative encoder tick counters, integers.
    interval_left_us, interval_right_us:
        Firmware-reported tick intervals, microseconds.  ``nan`` before the
        first tick on that wheel.
    speed:
        Noisy vehicle speed signal, m/s.
    angle_true, speed_true:
        Ground truth, for scoring only.
    dt:
        Nominal cycle period, seconds.
    """

    t: np.ndarray
    count_left: np.ndarray
    count_right: np.ndarray
    interval_left_us: np.ndarray
    interval_right_us: np.ndarray
    speed: np.ndarray
    angle_true: np.ndarray
    speed_true: np.ndarray
    dt: float
    spec: EncoderSpec = field(default_factory=EncoderSpec)

    def __len__(self) -> int:
        return int(self.t.size)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])


def _expand_profile(profile: DriveProfile, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate and smooth the knot list onto the cycle grid."""
    knots = list(profile.knots)
    times = np.cumsum([k[0] for k in knots])
    speeds = np.array([k[1] for k in knots], dtype=float)
    angles = np.array([k[2] for k in knots], dtype=float)

    n = int(round(times[-1] / dt)) + 1
    t = np.arange(n) * dt
    speed = np.interp(t, times, speeds)
    angle = np.interp(t, times, angles)

    # First-order low-pass, applied forward then backward so the profile keeps
    # its phase (this is the *command*, not a measurement -- no causality
    # requirement, and zero-phase keeps ground truth aligned with the ticks).
    alpha = dt / (profile.smooth_s + dt)

    def _lp(x: np.ndarray) -> np.ndarray:
        y = np.empty_like(x)
        acc = x[0]
        for i in range(x.size):
            acc += alpha * (x[i] - acc)
            y[i] = acc
        z = np.empty_like(y)
        acc = y[-1]
        for i in range(y.size - 1, -1, -1):
            acc += alpha * (y[i] - acc)
            z[i] = acc
        return z

    speed = np.maximum(_lp(speed), 0.0)
    angle = _lp(angle)
    return t, speed, angle


def _steering_to_curvature(angle: np.ndarray, pivot: float,
                           saturation: float) -> np.ndarray:
    """Apply the steering-to-curvature saturation, in encoded units."""
    d = angle - pivot
    if not np.isfinite(saturation) or saturation <= 0.0:
        return angle
    return pivot + saturation * np.tanh(d / saturation)


def _wheel_speeds(speed: np.ndarray, angle: np.ndarray,
                  pivot: float, gain: float,
                  saturation: float) -> tuple[np.ndarray, np.ndarray]:
    """Split a centreline speed into left/right wheel speeds for an angle.

    The wheels see curvature, not steering angle, so the commanded angle is
    passed through :func:`_steering_to_curvature` first.  The encoding is then
    inverted -- ``r = v_left / v_right`` -- and ``speed`` distributed so that
    ``(v_left + v_right) / 2 == speed``.
    """
    curvature = _steering_to_curvature(angle, pivot, saturation)
    r = angle_to_ratio(curvature, pivot=pivot, gain=gain)
    v_right = 2.0 * speed / (1.0 + r)
    v_left = v_right * r
    return v_left, v_right


def _tick_times(v: np.ndarray, t: np.ndarray, ticks_per_metre: float,
                phase: float, oversample: int) -> np.ndarray:
    """Exact-ish times at which the encoder ticks.

    Distance is integrated on a grid ``oversample`` times finer than the cycle
    grid, then tick crossings of the ``k / ticks_per_metre`` levels are found
    by linear interpolation of the (monotone) distance curve.
    """
    dt_fine = (t[1] - t[0]) / oversample
    t_fine = np.arange(t.size * oversample) * dt_fine + t[0]
    v_fine = np.interp(t_fine, t, v)
    dist = np.concatenate([[0.0], np.cumsum(v_fine[:-1] * dt_fine)])

    total = dist[-1] * ticks_per_metre
    if total <= phase:
        return np.empty(0)
    # Tick k fires when dist * ticks_per_metre == k + phase.
    levels = (np.arange(int(np.floor(total - phase)) + 1) + phase) / ticks_per_metre
    scaled = dist
    # dist is non-decreasing, so np.interp inverts it directly.  Where the
    # vehicle is stopped the curve is flat; levels never land inside a flat
    # stretch except at its very start, which interp resolves to the earliest
    # time -- the physically correct answer.
    return np.interp(levels, scaled, t_fine)


def _interval_channel(tick_t: np.ndarray, t: np.ndarray, spec: EncoderSpec,
                      rng: np.random.Generator) -> np.ndarray:
    """Firmware-style reported tick interval, per cycle, in microseconds."""
    n = t.size
    out = np.full(n, np.nan)
    if tick_t.size < 2:
        return out

    jitter = rng.normal(0.0, spec.timestamp_jitter_us * 1e-6, size=tick_t.size)
    stamped = tick_t + jitter
    # Capture timestamps are quantised by the timer, and the timer cannot run
    # backwards, so enforce monotonicity after quantisation.
    q = spec.timer_quantum_us * 1e-6
    stamped = np.maximum.accumulate(np.round(stamped / q) * q)

    intervals = np.diff(stamped)  # interval reported once tick k+1 has landed
    # Index, per cycle, of the most recent tick at or before the cycle time.
    idx = np.searchsorted(tick_t, t, side="right") - 1

    have = idx >= 1  # need at least two ticks for an interval
    last_interval = np.where(have, intervals[np.clip(idx - 1, 0, None)], np.nan)
    since_last = t - np.where(idx >= 0, tick_t[np.clip(idx, 0, None)], np.nan)

    # Report the larger of "last measured interval" and "time already elapsed
    # since the last tick" -- a monotone lower bound on the current interval.
    reported = np.where(have, np.maximum(last_interval, since_last), np.nan)
    out = reported * 1e6
    return out


def make_drive(profile: DriveProfile = DEFAULT_PROFILE,
               spec: EncoderSpec = EncoderSpec(),
               cycle_hz: float = 50.0,
               seed: int = 7,
               pivot: float = PIVOT,
               gain: float = GAIN,
               oversample: int = 20) -> Drive:
    """Generate one synthetic recording.

    Parameters
    ----------
    profile:
        The scripted drive.  Defaults to :data:`DEFAULT_PROFILE`.
    spec:
        Encoder and acquisition parameters.
    cycle_hz:
        Control-loop rate.
    seed:
        Seeds a :class:`numpy.random.Generator`; identical seeds give identical
        output.
    pivot, gain:
        Encoding constants, see :mod:`ekf_steering_angle.geometry`.
    oversample:
        Sub-cycle steps used when locating tick times.

    Returns
    -------
    Drive
    """
    dt = 1.0 / cycle_hz
    rng = np.random.default_rng(seed)

    t, speed_true, angle_true = _expand_profile(profile, dt)

    # Physical drawbar chatter: real motion, so it must exist before the wheel
    # signals are derived from the angle -- the encoders genuinely see it.
    if spec.angle_roughness_deg > 0.0:
        rng_rough = np.random.default_rng(seed + 9901)
        w = rng_rough.normal(0.0, 1.0, angle_true.size)
        a = float(np.exp(-2.0 * np.pi * spec.angle_roughness_hz * dt))
        chat = np.empty_like(w)
        acc_ = 0.0
        for i, wi in enumerate(w):                    # one-pole high-pass
            acc_ = a * acc_ + (1.0 - a) * wi
            chat[i] = wi - acc_
        sd = chat.std()
        if sd > 0:
            chat *= spec.angle_roughness_deg / sd
        angle_true = angle_true + chat
    v_left, v_right = _wheel_speeds(speed_true, angle_true, pivot, gain,
                                    spec.linkage_saturation)

    # Independent starting phase per wheel -- the encoders are not synchronised.
    phase_l, phase_r = rng.uniform(0.0, 1.0, size=2)

    # Split the rolling-radius mismatch symmetrically so the mean tick rate is
    # unchanged and only the ratio is biased.
    half = np.sqrt(spec.radius_mismatch)
    tpm_left = spec.ticks_per_metre * half
    tpm_right = spec.ticks_per_metre / half

    tick_l = _tick_times(v_left, t, tpm_left, phase_l, oversample)
    tick_r = _tick_times(v_right, t, tpm_right, phase_r, oversample)

    count_left = np.searchsorted(tick_l, t, side="right").astype(np.int64)
    count_right = np.searchsorted(tick_r, t, side="right").astype(np.int64)

    interval_left = _interval_channel(tick_l, t, spec, rng)
    interval_right = _interval_channel(tick_r, t, spec, rng)

    speed = speed_true + rng.normal(0.0, spec.speed_noise, size=t.size)
    speed = np.maximum(speed, 0.0)
    speed[speed < spec.speed_deadband] = 0.0

    return Drive(
        t=t,
        count_left=count_left,
        count_right=count_right,
        interval_left_us=interval_left,
        interval_right_us=interval_right,
        speed=speed,
        angle_true=(angle_true if spec.reference_quantum_deg <= 0.0
                    else np.round(angle_true / spec.reference_quantum_deg)
                    * spec.reference_quantum_deg),
        speed_true=speed_true,
        dt=dt,
        spec=spec,
    )
