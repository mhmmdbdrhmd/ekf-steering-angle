"""Extrema detection and the honest limits of a single correction constant."""

from __future__ import annotations

import numpy as np
import pytest

from ekf_steering_angle import (ExtremaConfig, find_extrema, fit_extrema_scale,
                                motion_start_index, scale_correction_report)
from ekf_steering_angle.amplitude import extrema_rmse
from ekf_steering_angle.geometry import PIVOT


def test_finds_the_turning_points_of_a_clean_sine():
    t = np.linspace(0, 6 * np.pi, 3000)
    signal = PIVOT + 40.0 * np.sin(t)
    maxima, minima = find_extrema(signal, ExtremaConfig(prominence=20.0,
                                                        distance=200))
    assert maxima.size == 3
    assert minima.size == 3
    assert np.allclose(signal[maxima], PIVOT + 40.0, atol=1.5)
    assert np.allclose(signal[minima], PIVOT - 40.0, atol=1.5)


def test_shallow_wiggles_are_rejected():
    t = np.linspace(0, 6 * np.pi, 3000)
    signal = PIVOT + 40.0 * np.sin(t) + 2.0 * np.sin(37.0 * t)
    maxima, minima = find_extrema(signal, ExtremaConfig(prominence=20.0,
                                                        distance=200))
    assert maxima.size == 3
    assert minima.size == 3


def test_no_extrema_on_a_straight_line():
    maxima, minima = find_extrema(np.full(2000, PIVOT))
    assert maxima.size == 0
    assert minima.size == 0


def test_fit_extrema_scale_recovers_a_known_compression():
    t = np.linspace(0, 6 * np.pi, 3000)
    truth = PIVOT + 40.0 * np.sin(t)
    squashed = PIVOT + (truth - PIVOT) * 0.7
    maxima, minima = find_extrema(truth, ExtremaConfig(prominence=20.0,
                                                       distance=200))
    idx = np.sort(np.concatenate([maxima, minima]))

    scale, before, after = fit_extrema_scale(squashed, truth, idx)
    assert scale == pytest.approx(1.0 / 0.7, rel=1e-3)
    assert after < 0.05 * before


def test_fit_extrema_scale_handles_no_extrema():
    scale, before, after = fit_extrema_scale(np.zeros(10), np.zeros(10),
                                             np.array([], dtype=int))
    assert scale == 1.0
    assert np.isnan(before) and np.isnan(after)


def test_motion_start_skips_the_warm_up(drive):
    start = motion_start_index(drive.speed, dt=drive.dt)
    assert start > int(14.0 / drive.dt)
    assert drive.speed_true[start] > 0.3


# --------------------------------------------------------------------------
# The real signal
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def report(drive, result):
    return scale_correction_report(result.ekf.angle, drive.angle_true,
                                   speed=drive.speed)


def test_the_filter_undershoots_the_extrema(report):
    """Attenuation, not amplification: the fitted scale exceeds 1."""
    assert report.indices.size >= 6
    assert report.global_scale > 1.0


def test_the_global_scale_helps_on_average(report):
    assert report.rmse_after < report.rmse_before


def test_a_single_constant_is_a_compromise(report):
    """The honest caveat, asserted rather than asserted in prose.

    The per-turn ideal scales are not all the same number, so whichever single
    constant is chosen is over-correcting some turns and under-correcting
    others.  The spread is the evidence; it does not shrink by refitting.
    """
    assert report.per_extremum_scale.size >= 6
    assert report.spread > 0.01
    assert report.per_extremum_scale.max() - report.per_extremum_scale.min() > 0.02

    # And the correction cannot be perfect at every turn: at least one extremum
    # is left with a visible residual after the global scale is applied.
    corrected = report.global_scale * (report.per_extremum_scale ** -1.0)
    assert np.any(np.abs(corrected - 1.0) > 0.01)


def test_the_attenuation_mechanism_depends_on_distance_from_centre(drive,
                                                                   report):
    """Why no single constant can be right, traced to its cause.

    The wheels observe path *curvature*, and curvature saturates with steering
    angle, so the geometric under-read grows with how far from centre the
    steering is.  Checked here on the generator's own noiseless map, where the
    relationship is deterministic: it is the mechanism, not a statistic.

    A constant fitted across a whole drive is therefore averaging a quantity
    that genuinely varies, and will under-correct the deep turns while
    over-correcting the shallow ones.  Refitting the constant does not help;
    only scheduling the correction on an observable would.
    """
    from ekf_steering_angle.synth import _steering_to_curvature

    start = motion_start_index(drive.speed, dt=drive.dt)
    truth = drive.angle_true[start:]
    curvature = _steering_to_curvature(truth, PIVOT, drive.spec.linkage_saturation)

    idx = report.indices
    deviation = np.abs(truth[idx] - PIVOT)
    geometric_ideal = (truth[idx] - PIVOT) / (curvature[idx] - PIVOT)

    assert np.all(geometric_ideal > 1.0)
    assert np.corrcoef(deviation, geometric_ideal)[0, 1] > 0.9
    # ...and the spread of that mechanism is what the single constant averages.
    assert geometric_ideal.max() - geometric_ideal.min() > 0.05


def test_both_filters_undershoot_but_by_different_amounts(drive, result):
    """The amount of attenuation is a property of the process model.

    Scored at the same extrema of the same drive:

    * the EMA has no rate state, so it can only ever lag.  Its required
      correction sits above 1 at every turning point, and it is the larger of
      the two.
    * the constant-velocity EKF *extrapolates* through a turning point, which
      partly cancels the geometric under-read, so it needs noticeably less
      correction than the smoother despite tracking the same signal.

    Neither escapes the attenuation -- the dominant term is geometric, not
    dynamic -- but "how much" is not a property of the problem alone.
    """
    ema = scale_correction_report(result.ema.angle, drive.angle_true,
                                  speed=drive.speed)
    ekf = scale_correction_report(result.ekf.angle, drive.angle_true,
                                  speed=drive.speed)

    assert np.all(ema.per_extremum_scale > 1.0)
    assert np.all(ekf.per_extremum_scale > 1.0)
    assert ema.global_scale > ekf.global_scale + 0.03


def test_extrema_rmse_matches_a_manual_computation():
    est = np.array([1.0, 5.0, 3.0, 9.0])
    ref = np.array([1.0, 4.0, 3.0, 7.0])
    idx = np.array([1, 3])
    assert extrema_rmse(est, ref, idx) == pytest.approx(np.sqrt((1 + 4) / 2))
    assert np.isnan(extrema_rmse(est, ref, np.array([], dtype=int)))
