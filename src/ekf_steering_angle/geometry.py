"""Differential-wheel-speed geometry.

A vehicle turning about an instantaneous centre makes its two tracked wheels
travel different distances.  For a track width ``b`` and a turn radius ``R``
measured to the vehicle centreline, the two wheel path lengths per unit of
travel are proportional to ``R + b/2`` and ``R - b/2``, so the ratio of the two
wheel speeds is::

    r = v_outer / v_inner = (R + b/2) / (R - b/2)

The single scalar we can observe from two wheel encoders is therefore ``r``.
Any steering-angle proxy has to be a function of ``r`` alone.

The antisymmetric combination
------------------------------
``r`` itself is a poor coordinate: it is ``1`` when driving straight, and its
two turn directions are ``r`` and ``1/r`` -- multiplicatively symmetric but not
additively so.  The combination

.. math::

    \\phi(r) = r - 1/r

fixes that.  It is zero when straight, odd (``\\phi(1/r) = -\\phi(r)``), strictly
monotonic in ``r``, and to first order in the small quantity ``b/R``::

    r - 1/r  =  2 b / R  +  O((b/R)^3)

i.e. it is proportional to path curvature, which for a fixed wheelbase is
proportional to the steering angle.  That is the whole geometric content of the
method: *curvature is an affine function of* ``r - 1/r``.

Encoded units
-------------
Rather than convert to physical degrees -- which needs a wheelbase, a track
width and a steering linkage model that a bolt-on estimator does not have -- the
output is reported in an *encoded* unit fixed by two constants:

.. math::

    \\theta = \\mathrm{pivot} + \\mathrm{gain} \\cdot (a/b - b/a)

with ``pivot`` the value that means "straight ahead" and ``gain`` setting the
span.  The defaults (pivot 90, gain 50) put straight ahead at 90 and give a
percent-like scale; the numbers in this repository are all in that unit and are
written "deg" purely as a label.  Mapping the encoded unit onto real degrees is
what the least-squares calibration in :mod:`ekf_steering_angle.calibration`
does, against whatever reference the integrator has.

Sign convention
---------------
With ``a`` the left wheel and ``b`` the right wheel, ``theta > pivot`` means the
left wheel is running faster than the right -- a right-hand turn.  Feeding the
arguments the other way round flips the sign.  This matters more than it looks:
see :func:`ekf_steering_angle.estimators.tick_interval_estimate`.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "PIVOT",
    "GAIN",
    "ratio_to_angle",
    "wheel_signals_to_angle",
    "angle_to_ratio",
    "angle_sensitivity",
]

PIVOT = 90.0
"""Encoded value that means "driving straight ahead"."""

GAIN = 50.0
"""Scale factor on the antisymmetric ratio term."""


def ratio_to_angle(ratio, pivot: float = PIVOT, gain: float = GAIN):
    """Map a wheel-signal ratio ``r = a / b`` to an encoded steering angle.

    Parameters
    ----------
    ratio:
        Ratio of the two wheel signals, strictly positive.  Non-positive or
        non-finite entries produce ``nan``.
    pivot, gain:
        Encoding constants, see the module docstring.

    Returns
    -------
    numpy.ndarray or float
        ``pivot + gain * (r - 1/r)``.
    """
    r = np.asarray(ratio, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = pivot + gain * (r - 1.0 / r)
    theta = np.where(np.isfinite(r) & (r > 0.0), theta, np.nan)
    return theta if theta.ndim else float(theta)


def wheel_signals_to_angle(a, b, pivot: float = PIVOT, gain: float = GAIN):
    """Encoded steering angle from two wheel signals.

    Equivalent to ``ratio_to_angle(a / b)`` but guards against division by zero
    and returns ``nan`` wherever either signal is non-positive or non-finite.

    ``theta > pivot`` when ``a > b``.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0.0) & (b > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = pivot + gain * (a / b - b / a)
    theta = np.where(ok, theta, np.nan)
    return theta if theta.ndim else float(theta)


def angle_to_ratio(theta, pivot: float = PIVOT, gain: float = GAIN):
    """Invert :func:`ratio_to_angle`.

    Solving ``d = r - 1/r`` for the positive root of ``r^2 - d r - 1 = 0``::

        r = (d + sqrt(d^2 + 4)) / 2

    The discriminant is never negative, so the inverse exists for every finite
    ``theta`` and is always positive -- the encoding is a bijection from
    ``(0, inf)`` onto the whole real line.  Used by the synthetic generator to
    turn a commanded steering profile back into wheel speeds.
    """
    d = (np.asarray(theta, dtype=float) - pivot) / gain
    r = 0.5 * (d + np.sqrt(d * d + 4.0))
    return r if r.ndim else float(r)


def angle_sensitivity(ratio, gain: float = GAIN):
    """``d(theta)/d(r)`` -- how much encoded angle a unit ratio error buys.

    ``gain * (1 + 1/r^2)``, so ``2 * gain`` when driving straight.  This is the
    error-propagation factor that turns a *relative* wheel-signal error into an
    encoded-angle error, and it is why both estimators need explicit validity
    regions: near ``r = 1`` a 1 % ratio error is already a full encoded unit of
    angle error at the default gain.
    """
    r = np.asarray(ratio, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = gain * (1.0 + 1.0 / (r * r))
    return s if s.ndim else float(s)
