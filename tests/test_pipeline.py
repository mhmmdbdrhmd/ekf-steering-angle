"""End-to-end wiring, and the EMA baseline."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ekf_steering_angle import (EMAConfig, PipelineConfig, make_drive, rmse,
                                run_pipeline, speed_adaptive_ema)


def test_pipeline_runs_and_scores(drive, result):
    assert len(result.t) == len(drive)
    assert np.all(np.isfinite(result.ekf.angle))
    assert rmse(result.ekf.angle, drive.angle_true, result.moving) < 6.0


def test_pipeline_without_calibration_still_runs(drive):
    out = run_pipeline(drive, calibrate=False)
    assert out.k_count == 1.0 and out.k_interval == 1.0
    assert np.all(np.isfinite(out.ekf.angle))


def test_pipeline_is_deterministic(drive):
    a = run_pipeline(drive)
    b = run_pipeline(drive)
    assert np.array_equal(a.ekf.angle, b.ekf.angle)


def test_pipeline_respects_a_custom_config(drive):
    cfg = replace(PipelineConfig(), ema=replace(EMAConfig(), tau_slow=2.0))
    out = run_pipeline(drive, config=cfg)
    assert out.ema.tau.max() == pytest.approx(2.0, rel=0.05)


def test_a_second_seed_gives_the_same_qualitative_result(drive, result):
    """Nothing here should depend on one lucky noise realisation."""
    other = make_drive(seed=99)
    out = run_pipeline(other)
    baseline = rmse(result.ekf.angle, drive.angle_true, result.moving)
    assert rmse(out.ekf.angle, other.angle_true, out.moving) == \
        pytest.approx(baseline, rel=0.5)


# --------------------------------------------------------------------------
# EMA baseline
# --------------------------------------------------------------------------

def test_ema_holds_its_output_while_stopped(drive, result, stationary_segments):
    start, stop = max(stationary_segments, key=lambda s: s[1] - s[0])
    window = result.ema.angle[start + int(1.0 / drive.dt):stop]
    finite = window[np.isfinite(window)]
    if finite.size:
        assert np.ptp(finite) < 1e-9      # exactly held, not decayed


def test_ema_time_constant_falls_with_speed(result, drive):
    cfg = EMAConfig()
    fast = drive.speed > 5.0
    slow = drive.speed < 0.5
    assert result.ema.tau[fast].max() < result.ema.tau[slow].min()
    assert result.ema.tau.max() <= cfg.tau_slow + 1e-9
    assert result.ema.tau.min() >= cfg.tau_fast - 1e-9


def test_ema_blends_the_count_model_in_only_at_speed(result, drive):
    cfg = EMAConfig()
    below = drive.speed < cfg.speed_blend_start
    assert np.all(result.ema.weight_count[below & result.count_raw.valid] == 0.0)
    assert result.ema.weight_count.max() == pytest.approx(cfg.w_count_max,
                                                          rel=1e-6)


def test_ema_initialises_on_the_first_valid_sample():
    n = 100
    m2 = np.full(n, np.nan)
    m2[10:] = 95.0
    speed = np.full(n, 3.0)
    out = speed_adaptive_ema(np.full(n, np.nan), m2, speed)
    assert np.all(np.isnan(out.angle[:10]))
    assert out.angle[10] == pytest.approx(95.0)
    assert out.angle[-1] == pytest.approx(95.0, abs=1e-6)


def test_ema_explicit_initial_value_is_used():
    n = 50
    out = speed_adaptive_ema(np.full(n, np.nan), np.full(n, np.nan),
                             np.zeros(n), initial=77.0)
    assert np.all(out.angle == 77.0)
