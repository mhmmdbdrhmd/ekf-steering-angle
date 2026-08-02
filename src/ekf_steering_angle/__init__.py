"""Steering angle estimation from wheel encoders alone.

Recover a usable steering-angle signal on a vehicle that has no steering-angle
sensor, using nothing but the two wheel encoders that are already fitted for
wheel-speed and anti-lock purposes.

The pieces, in the order they compose:

:mod:`~ekf_steering_angle.geometry`
    The differential-wheel-speed relation and its inverse.
:mod:`~ekf_steering_angle.synth`
    Reproducibly seeded synthetic encoder streams.  Every number in this
    repository comes from here.
:mod:`~ekf_steering_angle.channels`
    **Conditioning the wheel channels before the ratio** -- the central idea.
    Causal Hampel rejection plus a speed-adaptive per-wheel Kalman smoother.
:mod:`~ekf_steering_angle.estimators`
    Two complementary estimators of the same geometric quantity, each with an
    explicit validity region.
:mod:`~ekf_steering_angle.cascade`
    The full causal cascade: conditioned channels, geometry, angle filter with
    ZUPT / manoeuvre gating / slew cap, fixed-lag smoother, amplitude map.
:mod:`~ekf_steering_angle.nonlinear`
    Amplitude correction as an odd map, because the under-read is not constant.
:mod:`~ekf_steering_angle.plausibility`
    **Accuracy is not the objective.**  RMSE alongside physical feasibility,
    spectral content and latency -- read this before trusting any error number.
:mod:`~ekf_steering_angle.leakage`
    Scramble test and leave-one-out -- proof that the reference never leaks.
:mod:`~ekf_steering_angle.calibration`
    Least-squares scale calibration against a reference.
:mod:`~ekf_steering_angle.ema`
    Speed-adaptive complementary filter -- the baseline.
:mod:`~ekf_steering_angle.ekf`
    Two-state Kalman filter with Joseph-form updates and zero-velocity updates.
:mod:`~ekf_steering_angle.amplitude`
    Extrema detection and amplitude-attenuation analysis.
:mod:`~ekf_steering_angle.pipeline`
    An earlier two-estimator variant, kept for comparison.  Prefer
    :func:`~ekf_steering_angle.cascade.run_cascade`.

Quick start::

    from ekf_steering_angle import make_drive, run_cascade, evaluate

    drive = make_drive(seed=7)
    result = run_cascade(drive)
    print(evaluate(result.angle, drive.angle_true, dt=0.02, latency_s=0.10))

Score with :func:`~ekf_steering_angle.plausibility.evaluate`, not a bare RMSE --
see that module for why.
"""

from .amplitude import (ExtremaConfig, find_extrema, fit_extrema_scale,
                        motion_start_index, scale_correction_report)
from .cascade import (AngleFilterConfig, CascadeConfig, CascadeResult,
                      fixed_lag_smooth, run_angle_filter, run_cascade)
from .channels import (ChannelConditionerConfig, ConditionedChannels,
                       HampelConfig, WheelKFConfig, condition_channels,
                       hampel_causal, wheel_channel_kf)
from .leakage import (LOOFold, LOOReport, ScrambleReport, leave_one_out,
                      scramble_test)
from .nonlinear import (OddMap, apply_odd_map, fit_odd_map,
                        local_correction_ratio)
from .plausibility import (Scorecard, accel_tail, dominates, evaluate,
                           extrema_error, hf_fraction, window_max_deviation)
from .calibration import (apply_amplitude_scale, apply_scale,
                          fit_amplitude_scale, fit_scale)
from .ekf import EKFConfig, EKFOutput, joseph_update, run_ekf
from .ema import EMAConfig, EMAOutput, speed_adaptive_ema
from .estimators import (CountRateConfig, EstimatorOutput, TickIntervalConfig,
                         count_rate_estimate, rolling_count_rate,
                         tick_interval_estimate)
from .geometry import (GAIN, PIVOT, angle_to_ratio, ratio_to_angle,
                       wheel_signals_to_angle)
from .metrics import max_abs_error, moving_mask, rmse
from .pipeline import PipelineConfig, PipelineResult, run_pipeline
from .synth import (DEFAULT_PROFILE, Drive, DriveProfile, EncoderSpec,
                    make_drive)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # geometry
    "PIVOT", "GAIN", "ratio_to_angle", "wheel_signals_to_angle",
    "angle_to_ratio",
    # synthetic data
    "EncoderSpec", "DriveProfile", "Drive", "DEFAULT_PROFILE", "make_drive",
    # estimators
    "CountRateConfig", "TickIntervalConfig", "EstimatorOutput",
    "rolling_count_rate", "count_rate_estimate", "tick_interval_estimate",
    # calibration
    "fit_scale", "fit_amplitude_scale", "apply_scale", "apply_amplitude_scale",
    # filters
    "EMAConfig", "EMAOutput", "speed_adaptive_ema",
    "EKFConfig", "EKFOutput", "joseph_update", "run_ekf",
    # amplitude
    "ExtremaConfig", "find_extrema", "fit_extrema_scale", "motion_start_index",
    "scale_correction_report",
    # channel conditioning -- filter BEFORE the ratio
    "HampelConfig", "WheelKFConfig", "ChannelConditionerConfig",
    "ConditionedChannels", "hampel_causal", "wheel_channel_kf",
    "condition_channels",
    # amplitude as an odd map
    "OddMap", "fit_odd_map", "apply_odd_map", "local_correction_ratio",
    # the full cascade
    "AngleFilterConfig", "CascadeConfig", "CascadeResult",
    "run_angle_filter", "fixed_lag_smooth", "run_cascade",
    # plausibility -- accuracy is not the objective
    "Scorecard", "accel_tail", "hf_fraction", "extrema_error",
    "window_max_deviation", "evaluate", "dominates",
    # leakage proofs
    "ScrambleReport", "LOOFold", "LOOReport", "scramble_test", "leave_one_out",
    # metrics + pipeline
    "rmse", "moving_mask", "max_abs_error",
    "PipelineConfig", "PipelineResult", "run_pipeline",
]
