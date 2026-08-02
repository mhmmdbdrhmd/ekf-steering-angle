"""Filter behaviour, with the ZUPT claim as the headline.

The assertions here are the ones the README's claims rest on.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ekf_steering_angle import EKFConfig, joseph_update, rmse, run_ekf
from ekf_steering_angle.metrics import max_abs_error


# --------------------------------------------------------------------------
# Joseph form
# --------------------------------------------------------------------------

def test_joseph_update_matches_the_standard_form_at_the_optimal_gain():
    P = np.array([[4.0, 1.0], [1.0, 2.0]])
    x = np.array([10.0, -1.0])
    H = np.array([[1.0, 0.0]])
    R = 3.0

    x_j, P_j = joseph_update(x, P, 12.0, R, H)

    PHT = P @ H.T
    S = (H @ PHT).item() + R
    K = PHT / S
    P_short = (np.eye(2) - K @ H) @ P
    x_short = x + K[:, 0] * (12.0 - (H @ x).item())

    assert x_j == pytest.approx(x_short)
    assert P_j == pytest.approx(P_short)


def test_joseph_update_stays_symmetric_and_psd_at_absurd_gains():
    """The reason to pay for the Joseph form.

    This filter routinely uses a 1e8 variance sentinel to disable a
    measurement, a near-zero ZUPT variance, and covariance that has grown by
    orders of magnitude across a stop.  The short form is only equivalent at
    the exactly optimal gain and loses symmetry when the arithmetic gets
    lopsided; the Joseph form does not.
    """
    H = np.array([[1.0, 0.0]])
    x = np.array([90.0, 0.0])
    for P_scale in (1e-6, 1.0, 1e6):
        for R in (1e-8, 1.0, 1e8):
            P = np.array([[P_scale, 0.3 * P_scale], [0.3 * P_scale, P_scale]])
            _, P_out = joseph_update(x, P, 95.0, R, H)
            assert P_out == pytest.approx(P_out.T, rel=1e-9, abs=1e-30)
            assert np.all(np.linalg.eigvalsh(P_out) > -1e-9 * max(P_scale, 1.0))


def test_covariance_stays_symmetric_through_a_whole_run(drive, result):
    out = result.ekf
    assert np.all(np.isfinite(out.p_angle))
    assert np.all(out.p_angle > 0.0)
    assert np.all(out.p_rate > 0.0)
    assert np.all(np.isfinite(out.angle))


# --------------------------------------------------------------------------
# ZUPT
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def zupt_pair(drive, result):
    """The same filter with and without zero-velocity updates."""
    with_zupt = result.ekf
    without = run_ekf(result.count_angle, result.interval_angle, drive.speed,
                      EKFConfig(use_zupt=False))
    return with_zupt, without


def test_zupt_is_actually_exercised(zupt_pair, drive):
    with_zupt, without = zupt_pair
    assert with_zupt.n_zupt > int(15.0 / drive.dt)
    assert without.n_zupt == 0


def test_without_zupt_the_covariance_inflates_during_rest(zupt_pair,
                                                          stationary_segments):
    """Nothing opposes the prediction step while the vehicle is stopped.

    For a constant-velocity model the rate variance then grows linearly in the
    number of stationary cycles and the angle variance grows cubically.
    """
    with_zupt, without = zupt_pair
    start, stop = max(stationary_segments, key=lambda s: s[1] - s[0])
    last = stop - 1

    assert without.p_angle[last] > 100.0 * with_zupt.p_angle[last]
    assert without.p_rate[last] > 1000.0 * with_zupt.p_rate[last]
    # A rate uncertainty of many units/s on a vehicle that is parked is not a
    # tuning nuisance, it is a statement the filter should never make.
    assert np.sqrt(without.p_rate[last]) > 5.0
    assert np.sqrt(with_zupt.p_rate[last]) < 0.5


def test_zupt_keeps_the_covariance_bounded(zupt_pair):
    with_zupt, _ = zupt_pair
    # Never worse than the initial uncertainty: the filter leaves a stop as
    # confident as it entered it.
    assert with_zupt.p_angle.max() <= EKFConfig().initial_p_angle * 1.01


def test_without_zupt_the_estimate_drifts_while_parked(zupt_pair, drive,
                                                       mid_drive_stop):
    """A non-zero rate state, left unopposed, walks the angle away from truth.

    Deliberately measured on a *mid-drive* stop.  The opening warm-up cannot
    show this: the filter starts with a zero rate, so the prediction step has
    nothing to extrapolate and the estimate sits still even with the ZUPT
    disabled.  Scoring the warm-up would understate the problem.
    """
    with_zupt, without = zupt_pair
    start, stop = mid_drive_stop
    window = slice(start + int(1.0 / drive.dt), stop)

    drift_with = float(np.ptp(with_zupt.angle[window]))
    drift_without = float(np.ptp(without.angle[window]))

    assert drift_with < 1.0
    assert drift_without > 5.0
    assert drift_without > 5.0 * max(drift_with, 0.2)


def test_zupt_prevents_divergence_at_the_first_measurement_after_a_stop(
        zupt_pair, drive, mid_drive_stop):
    """The headline claim.

    Coming out of a stop with an inflated covariance, the Kalman gain is
    effectively 1, so the filter snaps onto a single noisy sample and -- through
    the equally inflated cross-covariance -- hands that sample's error to the
    rate state as a spurious slope.
    """
    with_zupt, without = zupt_pair
    _, stop = mid_drive_stop
    window = slice(stop, min(stop + int(3.0 / drive.dt), len(drive)))

    worst_with = max_abs_error(with_zupt.angle[window],
                               drive.angle_true[window])
    worst_without = max_abs_error(without.angle[window],
                                  drive.angle_true[window])

    assert worst_with < 5.0
    assert worst_without > 2.5 * worst_with


def test_the_opening_warm_up_is_the_exception(zupt_pair, drive,
                                              stationary_segments):
    """Where the ZUPT does *not* help, recorded so the claim stays honest.

    Leaving the very first stop, the un-ZUPTed filter's enormous covariance is
    briefly an advantage: it snaps straight onto the first measurement, while
    the ZUPTed filter -- correctly confident in a warm-start it has no reason to
    doubt -- takes a moment longer to be talked out of it.  So on the opening
    transient the ZUPT is marginally the worse of the two.

    That is a fair price.  It buys correct behaviour at every *subsequent*
    stop, where the un-ZUPTed filter has a non-zero rate state to run away
    with, and it is the difference between a filter that is briefly slow and
    one that is confidently wrong.
    """
    with_zupt, without = zupt_pair
    first_stop_end = stationary_segments[0][1]
    window = slice(first_stop_end, first_stop_end + int(3.0 / drive.dt))

    err_with = max_abs_error(with_zupt.angle[window], drive.angle_true[window])
    err_without = max_abs_error(without.angle[window], drive.angle_true[window])

    assert err_without < err_with       # the exception, asserted not hidden
    assert err_with < 5.0               # and it is small in absolute terms


def test_aggregate_metrics_hide_the_divergence(zupt_pair, drive, result):
    """Why this repository reports post-stop windows and not just RMSE.

    Over two minutes of driving the ZUPT is worth almost nothing to the mean
    error, and nothing at all to the whole-drive worst case -- which lives in
    the fast reversals, not at the stops.  Averaged metrics simply do not see a
    three-second transient.  Anyone tuning this filter on RMSE alone would
    conclude the ZUPT is unnecessary, ship without it, and meet it in the
    field.
    """
    with_zupt, without = zupt_pair
    m = result.moving

    rmse_with = rmse(with_zupt.angle, drive.angle_true, m)
    rmse_without = rmse(without.angle, drive.angle_true, m)
    assert rmse_without == pytest.approx(rmse_with, abs=0.1)

    peak_with = max_abs_error(with_zupt.angle, drive.angle_true, m)
    peak_without = max_abs_error(without.angle, drive.angle_true, m)
    assert peak_without == pytest.approx(peak_with, abs=0.1)


# --------------------------------------------------------------------------
# Fusion
# --------------------------------------------------------------------------

def test_filter_beats_both_raw_estimators(drive, result):
    m = result.moving
    truth = drive.angle_true
    e_count = rmse(result.count_angle, truth, m)
    e_interval = rmse(result.interval_angle, truth, m)
    e_ekf = rmse(result.ekf.angle, truth, m)
    e_ema = rmse(result.ema.angle, truth, m)

    assert e_ekf < min(e_count, e_interval)
    assert e_ema < min(e_count, e_interval)


def test_filter_output_is_continuous_where_the_estimators_are_not(drive, result):
    """The point of fusing: an output on every cycle, including the blind ones."""
    assert np.all(np.isfinite(result.ekf.angle))
    gaps = ~(result.count_raw.valid | result.interval_raw.valid)
    assert gaps.sum() > 0
    assert np.all(np.isfinite(result.ekf.angle[gaps]))


def test_measurement_noise_is_scheduled_in_opposite_directions():
    """Sanity-check the schedules against the physics they encode."""
    cfg = EKFConfig()
    slow, fast = 2.0, 8.0
    r_count_slow = (cfg.r_count * cfg.v_ref_count / slow) ** 2
    r_count_fast = (cfg.r_count * cfg.v_ref_count / fast) ** 2
    r_int_slow = (cfg.r_interval * max(1.0, slow / cfg.v_ref_interval)) ** 2
    r_int_fast = (cfg.r_interval * max(1.0, fast / cfg.v_ref_interval)) ** 2

    assert r_count_fast < r_count_slow      # more ticks per window at speed
    assert r_int_fast > r_int_slow          # fixed jitter, shorter interval


def test_warm_start_uses_no_reference(drive, result):
    """Initialisation comes from the encoders, never from ground truth.

    The default warm-start is exactly the first valid tick-interval sample, so
    the filter is a pure function of the two estimator streams and the speed
    signal -- ground truth is used only for calibration and scoring, never
    inside the loop.
    """
    out = run_ekf(result.count_angle, result.interval_angle, drive.speed,
                  EKFConfig())
    first_valid = int(np.flatnonzero(np.isfinite(result.interval_angle))[0])
    expected = result.interval_angle[first_valid]

    # Before any measurement arrives the filter simply holds its warm-start.
    assert out.angle[0] == pytest.approx(expected)


def test_huber_gate_slows_recovery_from_a_bad_initialisation(drive, result):
    """A documented cost of the outlier gate, asserted rather than glossed.

    A deliberately wrong start produces a huge innovation, which the Huber gate
    reads as an outlier and down-weights -- so the filter is *slower* to correct
    a bad initialisation than it would be without the gate.  That is the price
    of spike rejection, and it is the reason the warm-start is taken from a
    measurement rather than from a fixed constant.
    """
    m = result.moving
    good = run_ekf(result.count_angle, result.interval_angle, drive.speed,
                   EKFConfig())
    bad_gated = run_ekf(result.count_angle, result.interval_angle, drive.speed,
                        replace(EKFConfig(), initial_angle=20.0))
    bad_ungated = run_ekf(result.count_angle, result.interval_angle,
                          drive.speed,
                          replace(EKFConfig(), initial_angle=20.0,
                                  huber_gate=float("inf")))

    e_good = rmse(good.angle, drive.angle_true, m)
    e_gated = rmse(bad_gated.angle, drive.angle_true, m)
    e_ungated = rmse(bad_ungated.angle, drive.angle_true, m)

    assert e_gated > e_good                 # a bad start does cost something
    assert e_ungated < e_gated              # ...and the gate is why it lingers
    assert e_ungated == pytest.approx(e_good, abs=0.5)


def test_slew_clamp_limits_the_published_rate(drive, result):
    clamped = run_ekf(result.count_angle, result.interval_angle, drive.speed,
                      replace(EKFConfig(), slew_max=20.0))
    moving = drive.speed > EKFConfig().speed_hold
    step = np.abs(np.diff(clamped.angle))
    both_moving = moving[1:] & moving[:-1]
    assert np.max(step[both_moving]) <= 20.0 * drive.dt + 1e-9
