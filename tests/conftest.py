"""Shared fixtures.

The synthetic drive is deterministic but not free to build, so it is generated
once per session and shared.  Tests must therefore treat it as read-only.
"""

from __future__ import annotations

import numpy as np
import pytest

from ekf_steering_angle import make_drive, run_pipeline

SEED = 7
"""The seed every test and figure uses."""


@pytest.fixture(scope="session")
def drive():
    return make_drive(seed=SEED)


@pytest.fixture(scope="session")
def result(drive):
    return run_pipeline(drive)


@pytest.fixture(scope="session")
def stationary_segments(drive):
    """Start/stop index pairs of stationary stretches longer than two seconds."""
    still = drive.speed <= 0.3
    edges = np.diff(still.astype(int))
    starts = list(np.flatnonzero(edges == 1) + 1)
    stops = list(np.flatnonzero(edges == -1) + 1)
    if still[0]:
        starts.insert(0, 0)
    if still[-1]:
        stops.append(still.size)
    min_len = int(2.0 / drive.dt)
    return [(a, b) for a, b in zip(starts, stops) if b - a >= min_len]


@pytest.fixture(scope="session")
def mid_drive_stop(stationary_segments):
    """The longest stop that the vehicle drives *into*, rather than starts in.

    The opening warm-up is a special case: the filter begins with a zero rate
    state, so an unopposed constant-velocity prediction has nothing to
    extrapolate and the estimate sits still even without a zero-velocity
    update.  The interesting failure needs a stop that is entered while the
    rate state is non-zero, which is what every stop after the first one is.
    """
    later = [seg for seg in stationary_segments if seg[0] > 0]
    assert later, "the drive needs at least one mid-drive stop"
    return max(later, key=lambda s: s[1] - s[0])
