"""Shared helpers for the VacuumTunneling Python port.

Common base of all solvers: the result container, splines, numerical
derivatives and simple 1-D extremum utilities.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Callable

import numpy as np
from scipy.interpolate import CubicSpline, PPoly
from scipy.optimize import brentq

#: Cube root of machine epsilon: near-optimal step for central differences.
CBRT_EPS = float(np.cbrt(np.finfo(float).eps))
EPS = float(np.finfo(float).eps)


# ------------------------------------------------------------------ results

@dataclasses.dataclass
class BounceResult:
    """Bounce solution in physical (un-rescaled) units.

    Attributes:
        bounce: Callable ``r -> field value(s)``.  Returns a float for one
            field and an array with the field axis last for several fields.
            Spline based, so ``bounce(r, nu)`` and ``bounce.derivative()`` are
            available.
        r_max: Radius at which the bounce reaches the false vacuum.
        action: Euclidean action S_E.
        converged: Whether the requested accuracy was reached.
        diagnostics: Solver specific extra information.
    """

    bounce: Callable
    r_max: float
    action: float
    converged: bool
    diagnostics: dict = dataclasses.field(default_factory=dict)

    def __iter__(self):
        # ``bounce, action = result`` mirrors the Mathematica two-element output.
        return iter((self.bounce, self.action))


# ------------------------------------------------------------------ splines

def make_spline(x, y) -> CubicSpline:
    """Cubic (not-a-knot) spline through ``(x, y)``.

    ``y`` may have shape ``(m,)`` or ``(m, k)``; the interpolation axis is 0.
    At least 4 strictly increasing abscissae are required.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.size < 4:
        raise ValueError("make_spline needs at least 4 points")
    if not np.all(np.diff(x) > 0):
        raise ValueError("make_spline needs strictly increasing x")
    return CubicSpline(x, y, axis=0, extrapolate=True)


class VectorSpline:
    """Vector valued spline ``r -> array(nfields,)`` built from column splines."""

    def __init__(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        self.x = x
        self.nfields = y.shape[1]
        self._spline = make_spline(x, y)

    def __call__(self, r, nu: int = 0) -> np.ndarray:
        """Field values, shape ``np.shape(r) + (nfields,)``."""
        return self._spline(r, nu)

    def derivative(self, nu: int = 1) -> Callable:
        return lambda r: self(r, nu)

    @property
    def domain(self):
        return float(self.x[0]), float(self.x[-1])


# -------------------------------------------------------------- derivatives

def _step(value: float) -> float:
    return CBRT_EPS * max(abs(float(value)), 1.0)


def fd_derivative(func: Callable[[float], float]) -> Callable[[float], float]:
    """Central finite-difference derivative of a scalar function."""

    def derivative(x):
        h = _step(x)
        return (func(x + h) - func(x - h)) / (2.0 * h)

    return derivative


def fd_gradient(func: Callable[[np.ndarray], float]) -> Callable[[np.ndarray], np.ndarray]:
    """Central finite-difference gradient of a scalar function of a vector."""

    def gradient(point):
        point = np.asarray(point, dtype=float)
        grad = np.empty_like(point)
        shift = np.zeros_like(point)
        for i in range(point.size):
            shift[i] = _step(point[i])
            grad[i] = (func(point + shift) - func(point - shift)) / (2.0 * shift[i])
            shift[i] = 0.0
        return grad

    return gradient


def scalar_derivative(func, derivative=None) -> Callable[[float], float]:
    """``d func / d phi`` as a callable.

    Uses ``derivative`` if given, the exact spline derivative if ``func`` is a
    scipy ``PPoly`` (e.g. ``CubicSpline``), central finite differences otherwise.
    """
    if derivative is not None:
        return derivative
    if isinstance(func, PPoly):
        return lambda x: float(func(x, 1))
    return fd_derivative(func)


def batch_values(func, points) -> np.ndarray:
    """``func`` applied to every row of a 2-D array of points."""
    return np.array([float(func(np.asarray(point, dtype=float))) for point in points])


# ------------------------------------------------------------------- extrema

def _golden_section(func, lower: float, upper: float, maximize: bool, iterations: int = 200):
    """Golden-section search for the extremum of a unimodal ``func`` on ``[lower, upper]``."""
    sign = -1.0 if maximize else 1.0  # always minimise sign * func
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lower, upper
    c = b - invphi * (b - a)
    d = a + invphi * (b - a)
    fc, fd = sign * func(c), sign * func(d)
    for _ in range(iterations):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - invphi * (b - a)
            fc = sign * func(c)
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = sign * func(d)
        if b - a <= 1e-14 * max(abs(a), abs(b), 1.0):
            break
    x = 0.5 * (a + b)
    return x, float(func(x))


def _refine_extremum(func, lower: float, upper: float, maximize: bool):
    """Extremum of ``func`` inside ``(lower, upper)`` as ``(x, f)``.

    A root of the finite-difference derivative when its sign changes on the
    bracket, golden-section search otherwise.
    """
    deriv = fd_derivative(func)
    d_lo, d_hi = deriv(lower), deriv(upper)
    sign_change = d_lo > 0.0 > d_hi if maximize else d_lo < 0.0 < d_hi
    if sign_change:
        try:
            span = max(abs(upper - lower), 1e-300)
            x = brentq(deriv, lower, upper, xtol=1e-14 * span, rtol=4.0 * EPS)
            return float(x), float(func(x))
        except (ValueError, RuntimeError):
            pass
    return _golden_section(func, lower, upper, maximize)


def maximize_scalar(func, lower: float, upper: float, samples: int = 201):
    """Maximum of ``func`` on ``[lower, upper]`` as ``(x_max, f_max)``.

    Counterpart of ``FindMaximum[{f[x], lower <= x <= upper}, x]``: a coarse
    grid locates the basin, which is then refined.  A monotone function
    yields the interval end point.
    """
    grid = np.linspace(lower, upper, samples)
    values = np.array([float(func(g)) for g in grid])
    if not np.all(np.isfinite(values)):
        raise ValueError("function is not finite on the search interval")
    k = int(np.argmax(values))
    if k == 0 or k == samples - 1:
        return float(grid[k]), float(values[k])
    return _refine_extremum(func, float(grid[k - 1]), float(grid[k + 1]), True)


def find_minima_1d(func, lower: float, upper: float, samples: int = 401):
    """Local minima of ``func`` on ``[lower, upper]`` as ``(x, f)`` sorted by x.

    Helper for users of the top-level API (the Mathematica README finds the
    vacua with ``NSolve`` / ``FindMinimum`` before calling the package).
    """
    grid = np.linspace(lower, upper, samples)
    values = np.array([float(func(g)) for g in grid])
    if not np.all(np.isfinite(values)):
        raise ValueError("function is not finite on the search interval")
    minima = []
    for k in range(samples):
        left = values[k - 1] if k > 0 else np.inf
        right = values[k + 1] if k < samples - 1 else np.inf
        if values[k] <= left and values[k] <= right and values[k] < min(left, right):
            x, f = _refine_extremum(func, float(grid[k - 1]), float(grid[k + 1]), False)
            minima.append((x, f))
    return minima


def tabulate(func, start: float, stop: float, intervals: int = 1000) -> CubicSpline:
    """Spline through ``intervals + 1`` samples of ``func`` on ``[start, stop]``.

    Counterpart of WL ``InterpolationInArea`` (WL 1318-1328): non-finite
    samples are dropped.  Use it for potentials or renormalization factors
    that are only known numerically.  ``start`` and ``stop`` may be reversed.
    """
    grid = np.linspace(min(start, stop), max(start, stop), intervals + 1)
    values = np.array([float(func(g)) for g in grid])
    finite = np.isfinite(values)
    return make_spline(grid[finite], values[finite])


# ----------------------------------------------------------------- progress

def report(on_progress, verbose: bool, stage: str, **info) -> None:
    """Progress hook: callback for machines, one line for humans."""
    if on_progress is not None:
        on_progress(stage, info)
    if verbose:
        details = " ".join(f"{key}={value!r}" for key, value in info.items())
        print(f"[VacuumTunneling] {stage} {details}".rstrip())


def unit_sphere_area(dimension) -> float:
    """Area of the unit (D-1)-sphere: 2 pi^(D/2) / Gamma(D/2)."""
    return 2.0 * math.pi ** (dimension / 2.0) / math.gamma(dimension / 2.0)
