"""Scale calibration: what it fixes, and what it silently does not."""

from __future__ import annotations

import numpy as np
import pytest

from ekf_steering_angle import (apply_amplitude_scale, apply_scale,
                                fit_amplitude_scale, fit_scale)
from ekf_steering_angle.geometry import PIVOT


def test_recovers_a_known_scale():
    rng = np.random.default_rng(0)
    truth = PIVOT + 30.0 * np.sin(np.linspace(0, 20, 2000))
    model = truth / 1.25 + rng.normal(0, 0.2, truth.size)
    assert fit_scale(model, truth) == pytest.approx(1.25, rel=1e-3)


def test_recovers_a_known_amplitude_scale():
    rng = np.random.default_rng(1)
    truth = PIVOT + 30.0 * np.sin(np.linspace(0, 20, 2000))
    model = PIVOT + (truth - PIVOT) / 1.4 + rng.normal(0, 0.2, truth.size)
    assert fit_amplitude_scale(model, truth) == pytest.approx(1.4, rel=2e-2)


def test_scale_fit_is_blind_to_amplitude_error():
    """The distinction that matters: a through-origin fit hides attenuation.

    A signal whose swing is 40 % too small but whose DC pivot is correct still
    fits a through-the-origin scale of almost exactly 1, because the pivot
    dominates the sums.  Reporting only that number is how amplitude
    attenuation goes unnoticed.
    """
    truth = PIVOT + 30.0 * np.sin(np.linspace(0, 20, 2000))
    squashed = PIVOT + 0.6 * (truth - PIVOT)

    assert fit_scale(squashed, truth) == pytest.approx(1.0, abs=0.02)
    assert fit_amplitude_scale(squashed, truth) == pytest.approx(1.0 / 0.6, rel=1e-6)


def test_scales_converge_near_unity_on_synthetic_data(result):
    """Both estimators measure the same geometric quantity as ground truth.

    So calibration should be a nudge, not a rescue.  Anything far from 1 would
    mean the estimator, the encoding or the generator disagree about what is
    being measured.
    """
    assert result.k_count == pytest.approx(1.0, abs=0.05)
    assert result.k_interval == pytest.approx(1.0, abs=0.05)


def test_calibration_improves_agreement(drive, result):
    from ekf_steering_angle.metrics import rmse
    for raw, k in ((result.count_raw.angle, result.k_count),
                   (result.interval_raw.angle, result.k_interval)):
        before = rmse(raw, drive.angle_true, result.moving)
        after = rmse(apply_scale(raw, k), drive.angle_true, result.moving)
        assert after <= before + 1e-9


def test_degrades_gracefully_without_data():
    assert fit_scale(np.full(5, np.nan), np.zeros(5)) == 1.0
    assert fit_amplitude_scale(np.full(5, np.nan), np.zeros(5)) == 1.0
    assert fit_scale(np.zeros(50), np.ones(50)) == 1.0


def test_mask_is_honoured():
    truth = np.full(100, 100.0)
    model = np.concatenate([np.full(50, 50.0), np.full(50, 1000.0)])
    mask = np.arange(100) < 50
    assert fit_scale(model, truth, mask=mask) == pytest.approx(2.0)


def test_apply_helpers_round_trip():
    x = np.array([80.0, 90.0, 130.0])
    assert apply_scale(x, 2.0) == pytest.approx(2.0 * x)
    scaled = apply_amplitude_scale(x, 1.5, pivot=PIVOT)
    assert scaled == pytest.approx(1.5 * (x - PIVOT) + PIVOT)
    assert apply_amplitude_scale(x, 1.0) == pytest.approx(x)
