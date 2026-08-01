"""Validity regions, complementarity, and the input-swap sign trap."""

from __future__ import annotations

import numpy as np
import pytest

from ekf_steering_angle import (CountRateConfig, TickIntervalConfig,
                                count_rate_estimate, rolling_count_rate,
                                tick_interval_estimate)
from ekf_steering_angle.geometry import PIVOT


# --------------------------------------------------------------------------
# The sign trap
# --------------------------------------------------------------------------

def test_tick_interval_needs_its_inputs_swapped(drive):
    """Unswapped, the tick-interval estimate is a mirror image of the truth.

    This is the single easiest way to ship a broken steering channel: the
    unswapped estimate has the right shape, the right magnitude and the right
    dynamics, and is wrong about which way the vehicle is turning.
    """
    swapped = tick_interval_estimate(drive.interval_left_us,
                                     drive.interval_right_us,
                                     TickIntervalConfig(swap_inputs=True))
    unswapped = tick_interval_estimate(drive.interval_left_us,
                                       drive.interval_right_us,
                                       TickIntervalConfig(swap_inputs=False))

    ok = swapped.valid & np.isfinite(drive.angle_true)
    truth = drive.angle_true[ok] - PIVOT

    r_swapped = np.corrcoef(swapped.angle[ok] - PIVOT, truth)[0, 1]
    r_unswapped = np.corrcoef(unswapped.angle[ok] - PIVOT, truth)[0, 1]

    assert r_swapped > 0.98
    assert r_unswapped < -0.98          # mirrored, not merely degraded


def test_unswapped_estimate_is_a_reflection_not_a_distortion(drive):
    """Reflecting the broken estimate about the pivot recovers the good one."""
    swapped = tick_interval_estimate(drive.interval_left_us,
                                     drive.interval_right_us,
                                     TickIntervalConfig(swap_inputs=True))
    unswapped = tick_interval_estimate(drive.interval_left_us,
                                       drive.interval_right_us,
                                       TickIntervalConfig(swap_inputs=False))
    ok = swapped.valid
    mirrored = 2.0 * PIVOT - unswapped.angle[ok]
    assert np.allclose(mirrored, swapped.angle[ok], atol=1e-9)


def test_both_estimators_agree_on_turn_direction(drive):
    """The disagreement a swapped input causes is exactly what fusion catches."""
    count = count_rate_estimate(drive.count_left, drive.count_right)
    interval = tick_interval_estimate(drive.interval_left_us,
                                      drive.interval_right_us)
    both = count.valid & interval.valid
    # Only judge where the turn is clear of the noise floor.
    clear = both & (np.abs(drive.angle_true - PIVOT) > 10.0)
    same_side = np.sign(count.angle[clear] - PIVOT) == \
        np.sign(interval.angle[clear] - PIVOT)
    assert np.mean(same_side) > 0.97


# --------------------------------------------------------------------------
# Validity regions
# --------------------------------------------------------------------------

def test_rolling_count_rate_is_a_causal_delta():
    counts = np.arange(20) * 3          # exactly 3 ticks per cycle
    rate = rolling_count_rate(counts, window=5)
    assert np.all(np.isnan(rate[:5]))
    assert rate[5:] == pytest.approx(3.0)


def test_rolling_count_rate_rejects_bad_window():
    with pytest.raises(ValueError):
        rolling_count_rate(np.arange(10), window=0)


def test_count_rate_is_blind_below_its_tick_floor(drive):
    cfg = CountRateConfig()
    out = count_rate_estimate(drive.count_left, drive.count_right, cfg)
    ticks_per_cycle = drive.speed_true * drive.spec.ticks_per_metre * drive.dt
    creeping = ticks_per_cycle < 0.8 * cfg.min_ticks_per_cycle
    assert creeping.sum() > 100
    assert not out.valid[creeping].any()


def test_count_rate_is_available_at_speed(drive):
    out = count_rate_estimate(drive.count_left, drive.count_right)
    ticks_per_cycle = drive.speed_true * drive.spec.ticks_per_metre * drive.dt
    fast = ticks_per_cycle > 4.0
    assert np.mean(out.valid[fast]) > 0.98


def test_tick_interval_rejects_stale_channels(drive):
    out = tick_interval_estimate(drive.interval_left_us, drive.interval_right_us)
    stopped = drive.speed_true < 0.02
    settled = np.array([i for i in np.flatnonzero(stopped)
                        if np.all(stopped[max(0, i - 100):i + 1])])
    assert not out.valid[settled].any()


def test_tick_interval_recovers_first_after_a_stop(drive, stationary_segments):
    """The reason the pair is complementary rather than redundant.

    After a stop the interval channel is valid again within a tick or two,
    while the count-rate model has to refill a whole window.
    """
    count = count_rate_estimate(drive.count_left, drive.count_right)
    interval = tick_interval_estimate(drive.interval_left_us,
                                      drive.interval_right_us)

    compared = 0
    for _, stop in stationary_segments:
        window = slice(stop, min(stop + int(6.0 / drive.dt), len(drive)))
        i_valid = np.flatnonzero(interval.valid[window])
        c_valid = np.flatnonzero(count.valid[window])
        if i_valid.size == 0 or c_valid.size == 0:
            continue
        compared += 1
        assert i_valid[0] <= c_valid[0]
    assert compared >= 1


def test_the_interval_model_subsumes_the_count_model_in_coverage(drive):
    """What the pair actually buys, stated precisely.

    It is tempting to claim the two estimators fill in each other's gaps.  On
    this drive they do not: the count-rate model's validity region is a strict
    *subset* of the tick-interval model's, because anything moving fast enough
    to give two ticks per cycle is trivially fast enough to keep the interval
    channel fresh.  The count-rate model therefore contributes no coverage at
    all.

    Its contribution is precision, not availability -- see the next test -- and
    that is why the blend caps its weight well below one instead of switching
    over to it.
    """
    count = count_rate_estimate(drive.count_left, drive.count_right)
    interval = tick_interval_estimate(drive.interval_left_us,
                                      drive.interval_right_us)

    count_only = count.valid & ~interval.valid
    assert count_only.sum() == 0
    assert interval.coverage > count.coverage + 0.2
    assert (count.valid | interval.valid).mean() == pytest.approx(
        interval.coverage)


def test_count_model_is_the_more_accurate_one_at_speed(drive):
    """The complementarity is in noise, not in coverage.

    A fixed timestamp jitter is a larger fraction of a shorter interval, so the
    interval channel degrades with speed; a longer tick count per window makes
    quantisation a smaller fraction, so the count channel improves with speed.
    They cross over, and above the crossover the count model is the better
    measurement.  This is exactly what the EKF's opposing noise schedules
    encode.
    """
    from ekf_steering_angle.metrics import rmse

    count = count_rate_estimate(drive.count_left, drive.count_right)
    interval = tick_interval_estimate(drive.interval_left_us,
                                      drive.interval_right_us)
    fast = (drive.speed_true > 4.0) & count.valid & interval.valid
    assert fast.sum() > 200

    assert rmse(count.angle, drive.angle_true, fast) < \
        rmse(interval.angle, drive.angle_true, fast)


def test_invalid_cycles_are_nan(drive):
    for out in (count_rate_estimate(drive.count_left, drive.count_right),
                tick_interval_estimate(drive.interval_left_us,
                                       drive.interval_right_us)):
        assert np.all(np.isnan(out.angle[~out.valid]))
        assert np.all(np.isfinite(out.angle[out.valid]))
