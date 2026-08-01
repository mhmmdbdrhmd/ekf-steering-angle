"""The encoding must be an exact, sign-correct bijection."""

from __future__ import annotations

import numpy as np
import pytest

from ekf_steering_angle.geometry import (GAIN, PIVOT, angle_sensitivity,
                                         angle_to_ratio, ratio_to_angle,
                                         wheel_signals_to_angle)


def test_straight_ahead_is_the_pivot():
    assert ratio_to_angle(1.0) == pytest.approx(PIVOT)
    assert wheel_signals_to_angle(37.0, 37.0) == pytest.approx(PIVOT)


def test_round_trip_is_exact():
    theta = np.linspace(20.0, 160.0, 401)
    assert ratio_to_angle(angle_to_ratio(theta)) == pytest.approx(theta, abs=1e-9)


def test_inverse_is_always_positive():
    # The positive root exists for every finite angle, however extreme.
    theta = np.linspace(-500.0, 700.0, 1001)
    assert np.all(angle_to_ratio(theta) > 0.0)


def test_sign_convention():
    """First argument faster than the second means angle above the pivot."""
    assert wheel_signals_to_angle(1.2, 1.0) > PIVOT
    assert wheel_signals_to_angle(1.0, 1.2) < PIVOT


def test_odd_symmetry_about_the_pivot():
    r = np.array([1.05, 1.3, 1.8, 2.5])
    assert (ratio_to_angle(r) - PIVOT) == pytest.approx(-(ratio_to_angle(1.0 / r) - PIVOT))


def test_strictly_monotonic_in_the_ratio():
    r = np.linspace(0.3, 3.0, 500)
    assert np.all(np.diff(ratio_to_angle(r)) > 0.0)


def test_small_angle_expansion_matches_curvature():
    """r - 1/r -> 2*b/R to first order, so theta is affine in curvature."""
    for b_over_r in (1e-4, 1e-3, 1e-2):
        r = (1.0 + b_over_r / 2.0) / (1.0 - b_over_r / 2.0)
        predicted = PIVOT + GAIN * 2.0 * b_over_r
        assert ratio_to_angle(r) == pytest.approx(predicted, rel=2e-4)


def test_invalid_inputs_become_nan():
    out = wheel_signals_to_angle(np.array([1.0, 0.0, -1.0, np.nan]),
                                 np.array([1.0, 1.0, 1.0, 1.0]))
    assert np.isfinite(out[0])
    assert np.all(np.isnan(out[1:]))


def test_sensitivity_is_twice_the_gain_when_straight():
    assert angle_sensitivity(1.0) == pytest.approx(2.0 * GAIN)


def test_custom_pivot_and_gain_are_honoured():
    assert ratio_to_angle(1.0, pivot=0.0, gain=1.0) == pytest.approx(0.0)
    theta = ratio_to_angle(1.5, pivot=0.0, gain=1.0)
    assert theta == pytest.approx(1.5 - 1.0 / 1.5)
