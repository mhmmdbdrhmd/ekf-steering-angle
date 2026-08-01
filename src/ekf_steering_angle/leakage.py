"""Prove the estimator never reads the reference.  Do not merely claim it.

Any method that calibrates against a reference invites one obvious question:
did the reference leak into the running estimator?  If it did, the reported
accuracy is meaningless -- the estimator is partly reading the answer.

Assurances do not settle this.  Two mechanical checks do.

**The scramble test** (:func:`scramble_test`).  Run the estimator normally.
Then destroy the reference -- replace it with a constant, or with noise, or with
its own reverse -- and run again with the same frozen calibration.  If the two
outputs are not *bit-for-bit identical*, the reference reached the estimator
somewhere.  This is a proof by construction rather than an argument, and it
fails loudly the moment anyone wires a reference into the signal path by
accident.

**Leave-one-out** (:func:`leave_one_out`).  The calibration constants are fitted
on some drives and evaluated on a drive that was never seen.  If held-out error
matches fitted error, the constants describe a real physical relationship.  If
held-out error is markedly worse, they memorised the calibration set and the
method will not survive contact with a new vehicle.

Both are cheap, both are automated, and together they convert "no leakage" from
a promise into a test that runs in CI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from .cascade import CascadeConfig, run_cascade
from .metrics import rmse
from .nonlinear import OddMap, fit_odd_map

__all__ = ["ScrambleReport", "LOOFold", "LOOReport", "scramble_test",
           "leave_one_out"]


@dataclass
class ScrambleReport:
    identical: bool
    max_abs_difference: float
    n_variants: int

    def __bool__(self) -> bool:
        return self.identical


@dataclass
class LOOFold:
    held_out: int
    p1: float
    p2: float
    rmse_heldout: float
    rmse_fitted_on_all: float


@dataclass
class LOOReport:
    folds: list
    mean_heldout: float
    mean_fitted: float

    @property
    def penalty(self) -> float:
        """How much worse held-out error is than fitted error.

        Near zero means the constants generalise.  Large and positive means
        they memorised.
        """
        return self.mean_heldout - self.mean_fitted


def _scramblers() -> Sequence[Callable[[np.ndarray], np.ndarray]]:
    rng = np.random.default_rng(0)
    return (
        lambda r: np.zeros_like(r),
        lambda r: np.full_like(r, 12345.0),
        lambda r: rng.normal(0.0, 50.0, size=r.shape),
        lambda r: r[::-1].copy(),
    )


def scramble_test(drive, mapping: OddMap,
                  config: CascadeConfig = CascadeConfig()) -> ScrambleReport:
    """Run the cascade with a frozen map against corrupted references.

    The amplitude map is passed in already fitted, which is the deployed
    configuration.  Every variant below replaces the reference with something
    meaningless.  A correct estimator cannot notice.
    """
    base = run_cascade(drive, config, amplitude_map=mapping,
                       fit_amplitude=False).angle

    reference = getattr(drive, "angle_true", None)
    if reference is None:
        reference = np.zeros_like(base)

    worst = 0.0
    identical = True
    variants = _scramblers()
    for fn in variants:
        out = run_cascade(drive, config, reference=fn(np.asarray(reference)),
                          amplitude_map=mapping, fit_amplitude=False).angle
        same = np.array_equal(np.nan_to_num(base, nan=-9e9),
                              np.nan_to_num(out, nan=-9e9))
        identical &= bool(same)
        diff = np.nanmax(np.abs(base - out)) if base.size else 0.0
        worst = max(worst, float(0.0 if np.isnan(diff) else diff))

    return ScrambleReport(identical=identical, max_abs_difference=worst,
                          n_variants=len(variants))


def leave_one_out(drives: Sequence, config: CascadeConfig = CascadeConfig()) -> LOOReport:
    """Fit the amplitude constants on all-but-one drive, score on the held-out one.

    Requires at least two drives.  Each fold reports the held-out RMSE next to
    the RMSE that a map fitted on *everything* achieves on the same drive, so
    the two numbers are directly comparable.
    """
    drives = list(drives)
    if len(drives) < 2:
        raise ValueError("leave-one-out needs at least two drives")

    smoothed, refs, moving = [], [], []
    for d in drives:
        res = run_cascade(d, config, fit_amplitude=False)
        smoothed.append(res.angle_filtered)
        refs.append(np.asarray(d.angle_true, dtype=float))
        moving.append(np.abs(np.asarray(d.speed, dtype=float))
                      >= config.angle.speed_hold)

    all_map = fit_odd_map(np.concatenate(smoothed), np.concatenate(refs),
                          mask=np.concatenate(moving), pivot=config.pivot)

    folds = []
    for i in range(len(drives)):
        keep = [j for j in range(len(drives)) if j != i]
        m = fit_odd_map(np.concatenate([smoothed[j] for j in keep]),
                        np.concatenate([refs[j] for j in keep]),
                        mask=np.concatenate([moving[j] for j in keep]),
                        pivot=config.pivot)
        from .nonlinear import apply_odd_map
        e_out = rmse(apply_odd_map(smoothed[i], m), refs[i], moving[i])
        e_all = rmse(apply_odd_map(smoothed[i], all_map), refs[i], moving[i])
        folds.append(LOOFold(held_out=i, p1=m.p1, p2=m.p2,
                             rmse_heldout=float(e_out),
                             rmse_fitted_on_all=float(e_all)))

    return LOOReport(folds=folds,
                     mean_heldout=float(np.mean([f.rmse_heldout for f in folds])),
                     mean_fitted=float(np.mean([f.rmse_fitted_on_all for f in folds])))
