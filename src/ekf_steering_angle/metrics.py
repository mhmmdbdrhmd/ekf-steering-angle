"""Scoring helpers.

One rule applies throughout: **score over moving cycles only.**  The stationary
phases are long, both estimators are blind through them, and any filter that
simply holds its last value scores perfectly there.  Including them inflates
every number in the same direction and makes two very different filters look
alike.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = ["rmse", "moving_mask", "max_abs_error"]


def moving_mask(speed, speed_hold: float = 0.3) -> np.ndarray:
    """Boolean mask of cycles on which the vehicle is moving."""
    return np.asarray(speed, dtype=float) > speed_hold


def rmse(estimate, reference, mask: Optional[np.ndarray] = None,
         min_samples: int = 5) -> float:
    """RMSE over cycles where both signals are finite and ``mask`` is set."""
    est = np.asarray(estimate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    ok = np.isfinite(est) & np.isfinite(ref)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    if ok.sum() < min_samples:
        return float("nan")
    return float(np.sqrt(np.mean((est[ok] - ref[ok]) ** 2)))


def max_abs_error(estimate, reference, mask: Optional[np.ndarray] = None) -> float:
    """Worst absolute error over the selected cycles."""
    est = np.asarray(estimate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    ok = np.isfinite(est) & np.isfinite(ref)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    if not ok.any():
        return float("nan")
    return float(np.max(np.abs(est[ok] - ref[ok])))
