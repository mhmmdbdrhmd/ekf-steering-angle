"""End-to-end pipeline: raw encoder channels in, filtered angle out.

The whole method in one function, so that the figures, the tests and any
downstream use all exercise the same path.

::

    counts    -> count-rate estimator    -\\
                                           >- scale calibration -> EMA / EKF
    intervals -> tick-interval estimator -/

The scale calibration needs a reference.  On the synthetic drive that is ground
truth; on a vehicle it is whatever the integrator has available for a
calibration run -- a temporary angle sensor, a survey, a GNSS-derived heading
rate.  It is a *one-off* fit, not a runtime input: after calibration the
pipeline consumes encoder channels only.  Pass ``reference=None`` to skip
calibration entirely and run with unit scales.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .calibration import fit_scale
from .ekf import EKFConfig, EKFOutput, run_ekf
from .ema import EMAConfig, EMAOutput, speed_adaptive_ema
from .estimators import (CountRateConfig, EstimatorOutput, TickIntervalConfig,
                         count_rate_estimate, tick_interval_estimate)
from .geometry import GAIN, PIVOT
from .metrics import moving_mask
from .synth import Drive

__all__ = ["PipelineConfig", "PipelineResult", "run_pipeline"]


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for every stage."""

    count: CountRateConfig = CountRateConfig()
    interval: TickIntervalConfig = TickIntervalConfig()
    ema: EMAConfig = EMAConfig()
    ekf: EKFConfig = EKFConfig()
    pivot: float = PIVOT
    gain: float = GAIN
    speed_hold: float = 0.3
    """Speed below which the vehicle counts as stationary, for calibration
    masking and scoring."""


@dataclass
class PipelineResult:
    """Everything the pipeline produced, for plotting and scoring."""

    t: np.ndarray
    speed: np.ndarray
    count_raw: EstimatorOutput
    interval_raw: EstimatorOutput
    count_angle: np.ndarray
    """Count-rate estimate after scale calibration."""

    interval_angle: np.ndarray
    """Tick-interval estimate after scale calibration."""

    k_count: float
    k_interval: float
    ema: EMAOutput
    ekf: EKFOutput
    reference: Optional[np.ndarray]
    moving: np.ndarray


def run_pipeline(drive: Drive,
                 config: PipelineConfig = PipelineConfig(),
                 reference: Optional[np.ndarray] = None,
                 calibrate: bool = True) -> PipelineResult:
    """Run both estimators, calibrate them, then run both filters.

    Parameters
    ----------
    drive:
        A :class:`ekf_steering_angle.synth.Drive`, or anything exposing the
        same channel attributes.
    config:
        See :class:`PipelineConfig`.
    reference:
        Calibration reference.  Defaults to ``drive.angle_true`` when the drive
        carries ground truth.  Pass ``None`` with ``calibrate=False`` to run
        uncalibrated.
    calibrate:
        When ``False``, both scales are fixed at 1.

    Returns
    -------
    PipelineResult
    """
    if reference is None:
        reference = getattr(drive, "angle_true", None)

    count_raw = count_rate_estimate(drive.count_left, drive.count_right,
                                    config.count, pivot=config.pivot,
                                    gain=config.gain)
    interval_raw = tick_interval_estimate(drive.interval_left_us,
                                          drive.interval_right_us,
                                          config.interval, pivot=config.pivot,
                                          gain=config.gain)

    moving = moving_mask(drive.speed, config.speed_hold)

    if calibrate and reference is not None:
        k1 = fit_scale(count_raw.angle, reference, mask=moving)
        k2 = fit_scale(interval_raw.angle, reference, mask=moving)
    else:
        k1 = k2 = 1.0

    count_angle = count_raw.angle * k1
    interval_angle = interval_raw.angle * k2

    ema = speed_adaptive_ema(count_angle, interval_angle, drive.speed,
                             config.ema)
    ekf = run_ekf(count_angle, interval_angle, drive.speed, config.ekf)

    return PipelineResult(
        t=drive.t,
        speed=drive.speed,
        count_raw=count_raw,
        interval_raw=interval_raw,
        count_angle=count_angle,
        interval_angle=interval_angle,
        k_count=k1,
        k_interval=k2,
        ema=ema,
        ekf=ekf,
        reference=None if reference is None else np.asarray(reference, dtype=float),
        moving=moving,
    )
