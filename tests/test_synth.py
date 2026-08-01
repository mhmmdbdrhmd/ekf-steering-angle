"""The generator has to be reproducible and physically consistent.

Every claim in this repository rests on it, so it gets checked as carefully as
the filters do.
"""

from __future__ import annotations

import numpy as np
import pytest

from ekf_steering_angle import make_drive
from ekf_steering_angle.synth import EncoderSpec


def test_same_seed_gives_identical_output():
    a = make_drive(seed=7)
    b = make_drive(seed=7)
    for name in ("count_left", "count_right", "interval_left_us",
                 "interval_right_us", "speed", "angle_true"):
        x, y = getattr(a, name), getattr(b, name)
        assert np.array_equal(x, y, equal_nan=True), name


def test_different_seeds_differ():
    a = make_drive(seed=7)
    b = make_drive(seed=8)
    assert not np.array_equal(a.interval_left_us, b.interval_left_us,
                              equal_nan=True)
    # Ground truth also differs, because drawbar chatter is *physical* motion:
    # terrain kicks the drawbar around and the wheels genuinely see it, so it is
    # injected before the encoder signals are derived rather than added to the
    # reference afterwards.  Turn the chatter off and the commanded profile is
    # deterministic again.
    assert not np.array_equal(a.angle_true, b.angle_true)

    from ekf_steering_angle import EncoderSpec
    smooth = EncoderSpec(angle_roughness_deg=0.0, reference_quantum_deg=0.0)
    c = make_drive(seed=7, spec=smooth)
    d = make_drive(seed=8, spec=smooth)
    assert np.array_equal(c.angle_true, d.angle_true)


def test_counters_are_monotone_integers(drive):
    for counts in (drive.count_left, drive.count_right):
        assert np.issubdtype(counts.dtype, np.integer)
        assert np.all(np.diff(counts) >= 0)


def test_tick_rate_matches_commanded_speed(drive):
    """Mean tick rate over both wheels must reproduce vehicle speed.

    This is the generator's core consistency check: if the ticks did not
    integrate to the commanded distance, every estimator built on them would be
    measuring the wrong thing.
    """
    window = 50
    rate_l = np.diff(drive.count_left[::window]) / (window * drive.dt)
    rate_r = np.diff(drive.count_right[::window]) / (window * drive.dt)
    speed_from_ticks = 0.5 * (rate_l + rate_r) / drive.spec.ticks_per_metre

    # Compare against the mean commanded speed *over the same window*, not its
    # instantaneous value at the window edge, or every acceleration ramp
    # registers as an error.
    usable = (drive.speed_true.size // window) * window
    commanded = drive.speed_true[:usable].reshape(-1, window).mean(axis=1)
    n = min(commanded.size, speed_from_ticks.size)
    moving = commanded[:n] > 0.5
    assert np.allclose(speed_from_ticks[:n][moving], commanded[:n][moving],
                       rtol=0.03, atol=0.03)


def test_faster_wheel_has_the_shorter_interval(drive):
    """The inverse relation that forces the estimator's input swap."""
    d_left = np.diff(drive.count_left, prepend=drive.count_left[0])
    d_right = np.diff(drive.count_right, prepend=drive.count_right[0])
    fast = np.convolve(d_left - d_right, np.ones(50) / 50, mode="same")
    both = (np.isfinite(drive.interval_left_us)
            & np.isfinite(drive.interval_right_us)
            & (drive.speed_true > 2.0)
            & (np.abs(fast) > 0.5))
    shorter_left = drive.interval_left_us < drive.interval_right_us
    # Where the left wheel is clearly running faster, its interval is shorter.
    agree = (fast[both] > 0) == shorter_left[both]
    assert np.mean(agree) > 0.95


def test_intervals_self_invalidate_when_stopped(drive):
    """A stopped wheel must push its reported interval past the timeout."""
    limit = drive.spec.max_interval_us
    stopped = drive.speed_true < 0.02
    # Ignore the first two seconds of each stop -- the channel needs time for
    # the elapsed-time clause to overtake the last measured interval.
    idx = np.flatnonzero(stopped)
    settled = idx[idx > 0]
    settled = np.array([i for i in settled if np.all(stopped[max(0, i - 100):i + 1])])
    assert settled.size > 0
    stale = ~np.isfinite(drive.interval_left_us[settled]) | \
        (drive.interval_left_us[settled] > limit)
    assert np.mean(stale) > 0.99


def test_radius_mismatch_biases_the_ratio():
    """A rolling-radius mismatch must show up as an apparent steering offset."""
    matched = make_drive(seed=7, spec=EncoderSpec(radius_mismatch=1.0))
    biased = make_drive(seed=7, spec=EncoderSpec(radius_mismatch=1.03))
    # Compare total tick counts: 3 % more circumference on the left means ~1.5 %
    # more ticks there and ~1.5 % fewer on the right.
    ratio_matched = matched.count_left[-1] / matched.count_right[-1]
    ratio_biased = biased.count_left[-1] / biased.count_right[-1]
    assert ratio_biased / ratio_matched == pytest.approx(1.03, rel=0.01)


def test_linkage_saturation_makes_the_wheels_under_read_large_angles():
    """The wheels see curvature, and curvature saturates with steering angle.

    This is the physical origin of the amplitude attenuation, so it is checked
    directly at the generator rather than only inferred downstream.
    """
    from ekf_steering_angle.synth import _steering_to_curvature

    saturating = _steering_to_curvature(np.array([92.0, 115.0, 145.0]), 90.0, 90.0)
    linear = np.array([92.0, 115.0, 145.0])
    under_read = (linear - 90.0) / (saturating - 90.0)

    assert under_read[0] == pytest.approx(1.0, abs=0.01)   # small angles fine
    assert under_read[1] > 1.01                            # 25 units: ~2 %
    assert under_read[2] > 1.08                            # 55 units: ~10 %
    assert np.all(np.diff(under_read) > 0)                 # grows with magnitude

    disabled = _steering_to_curvature(linear, 90.0, np.inf)
    assert disabled == pytest.approx(linear)


def test_drive_covers_the_intended_regimes(drive):
    assert drive.duration > 100.0
    assert drive.speed_true.min() == pytest.approx(0.0, abs=1e-6)
    assert drive.speed_true.max() > 5.0
    # A creep phase below the count-rate model's 2 ticks/cycle floor...
    ticks_per_cycle = drive.speed_true * drive.spec.ticks_per_metre * drive.dt
    assert np.any((ticks_per_cycle > 0.5) & (ticks_per_cycle < 2.0))
    # ...and a section well above it.
    assert np.any(ticks_per_cycle > 4.0)
    # A swing wide enough for amplitude effects to be visible.
    assert drive.angle_true.max() - drive.angle_true.min() > 90.0


def test_speed_signal_is_below_the_gating_threshold_at_standstill(drive):
    """The speed channel is noisy, so it does not read a clean zero.

    What it must guarantee is weaker and more useful: while the vehicle is
    genuinely stopped it never climbs above the threshold the filters gate on,
    so a stop is never mistaken for motion.
    """
    parked = drive.speed[drive.speed_true < 1e-6]
    assert parked.size > 0
    assert parked.max() < 0.3
    assert np.mean(parked == 0.0) > 0.8
