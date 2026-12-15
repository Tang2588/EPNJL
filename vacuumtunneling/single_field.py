"""Single-field bounce: shooting with a forward-Euler integration.

Port of the one-field part of the Mathematica package: the four variants
``AnalyticalPotentialAnalyticalRnormalization``,
``NumbericalPotentialAnalyticalRnormalization``,
``AnalyticalPotentialNumbericalRnormalization`` and
``NumbericalPotentialNumbericalRnormalization`` (WL 1153-1311),
``InterpolationInArea`` (WL 1318-1328), ``FindInitialFieldAndBigR``
(WL 1335-1393), ``GetFieldPoints`` (WL 1456-1502) and ``CalculateTheAction``
(WL 1579-1580).

The WL variants differ only in whether V and Z are tabulated and interpolated
first (``NumericalPotential`` / ``NumericalRenormalization``) so that
``Interpolation`` can differentiate them.  Here everything is a callable, so
they share one code path: pass the splines built by :func:`tabulate_function`
as ``V`` and ``Z`` to get the numerical options.

"Scaled" means the units in which the potential is
``Vn = (V - V(false vacuum)) / bigv`` and radii are ``alpha`` times the
physical ones.
"""
from __future__ import annotations

import math
import warnings
from bisect import bisect_right
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.interpolate import CubicSpline, PPoly
from scipy.optimize import brentq

from .common import (
    EPS,
    BounceResult,
    make_spline,
    maximize_scalar,
    report,
    scalar_derivative,
    tabulate,
    unit_sphere_area,
)

__all__ = [
    "calculate_the_action",
    "find_initial_field_and_big_r",
    "get_field_points",
    "solve_single_field",
    "tabulate_function",
]

#: Euler steps of one trajectory after which it is declared to roll away
#: instead of integrating forever (the WL ``While`` loops have no such bound).
_MAX_STEPS = 1_000_000


# ----------------------------------------------------------------- callables
def _constant(value: float) -> Callable[[float], float]:
    return lambda phi: value


def _horner(coefficients, index: int, dx: float) -> float:
    out = coefficients[0][index]
    for row in coefficients[1:]:
        out = out * dx + row[index]
    return out


class _SplineScalars:
    """Value and derivative of a scipy ``PPoly`` as cheap scalar callables.

    Evaluates the same polynomials as ``spline(x)`` and ``spline(x, 1)`` with
    the same extrapolation, but a pure Python Horner scheme with ``bisect`` is
    about ten times faster per scalar argument than ``PPoly.__call__``, which
    dominates the sequential Euler loop.
    """

    def __init__(self, spline: PPoly) -> None:
        self.knots = [float(knot) for knot in spline.x]
        coefficients = [[float(c) for c in row] for row in spline.c]
        order = len(coefficients)
        self.value_coefficients = coefficients
        self.derivative_coefficients = [
            [(order - 1 - k) * c for c in row] for k, row in enumerate(coefficients[:-1])
        ]
        self.last = len(self.knots) - 2

    def _interval(self, x: float) -> int:
        index = bisect_right(self.knots, x) - 1
        return 0 if index < 0 else (self.last if index > self.last else index)

    def value(self, x: float) -> float:
        index = self._interval(x)
        return _horner(self.value_coefficients, index, x - self.knots[index])

    def derivative(self, x: float) -> float:
        if not self.derivative_coefficients:
            return 0.0
        index = self._interval(x)
        return _horner(self.derivative_coefficients, index, x - self.knots[index])


def _scalar_pair(function, derivative=None):
    """``(value, derivative)`` callables of a scalar function of the field.

    A supplied ``derivative`` wins.  Otherwise an extrapolating ``PPoly`` is
    evaluated exactly through :class:`_SplineScalars` and anything else by the
    central difference of :func:`vacuumtunneling.common.scalar_derivative`.
    """
    if derivative is not None:
        return function, derivative
    if isinstance(function, PPoly) and function.extrapolate is True:
        evaluator = _SplineScalars(function)
        return evaluator.value, evaluator.derivative
    return function, scalar_derivative(function)


def _finite(value, what: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{what} is not finite (got {value!r})")
    return value


def _check_control(dimension, times, accuracy, step_scale) -> tuple[float, float, float, float]:
    """Check the numerical control parameters shared by all entry points."""
    dimension, times, accuracy, step_scale = (
        float(value) for value in (dimension, times, accuracy, step_scale)
    )
    if not math.isfinite(dimension) or dimension < 1.0:
        raise ValueError(f"dimension must be at least 1, got {dimension!r}")
    if not math.isfinite(times) or times < 1.0:
        raise ValueError(f"times_to_find must be at least 1, got {times!r}")
    if not (accuracy > 0.0 and math.isfinite(accuracy)):
        raise ValueError(f"relative_accuracy must be positive, got {accuracy!r}")
    if not (step_scale > 0.0 and math.isfinite(step_scale)):
        raise ValueError(f"step_scale must be positive, got {step_scale!r}")
    return dimension, times, accuracy, step_scale


def _basic_step(phi_max: float, false_vacuum: float, dimension: float) -> float:
    """Radial step of the scaled problem (WL 1355 ``basicdr``, WL 1466 ``dr0``)."""
    return math.sqrt(abs(dimension * (phi_max - false_vacuum) ** 2 / 0.04)) / 2000.0


# ----------------------------------------------------------------- integration
def _integrate(
    z_value: Callable[[float], float],
    dv: Callable[[float], float],
    dz: Callable[[float], float],
    phi0: float,
    dr: float,
    sign: float,
    barrier: float,
    false_vacuum: float,
    friction: float,
    record: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """Forward-Euler integration of the scaled bounce equation from rest.

    WL 1365-1383 when ``record`` is None: stops once the field turns around
    or passes the false vacuum and returns ``(phi, dphi, steps)``.  WL 1472-1498
    with ``record``: exactly ``len(record)`` steps, each stored at its start as
    ``[r, phi, phi', phi'', dr]``, whatever the stopping condition says.
    """
    cphi, cdphi, r, steps = phi0, 0.0, 0.0, 0
    z = _finite(z_value(cphi), "Z at the initial field")
    # WL 1371 / 1479: the friction term vanishes at r = 0 because dphi = 0.
    ddphi = z * _finite(dv(cphi), "V' at the initial field")
    while (record is not None and steps < len(record)) or (
        record is None
        and (cdphi * sign <= 0.0 or (cphi - barrier) * sign >= 0.0)
        and (cphi - false_vacuum) * sign >= 0.0
    ):
        if record is not None:
            record[steps] = (r, cphi, cdphi, ddphi, dr)  # WL 1482-1486
        # WL 1375-1376 / 1488-1489: the old derivative moves the field.
        cdphi, cphi = cdphi + ddphi * dr, cphi + cdphi * dr
        r += dr  # WL 1377 / 1490: the friction term uses the incremented r
        z = z_value(cphi)
        force = z * dv(cphi)
        if z == 0.0 or not math.isfinite(force):
            raise ValueError(f"Z or V' is not finite at phi = {cphi!r} (scaled r = {r!r})")
        # WL 1380 / 1494: bounce equation with Z.
        ddphi = force + 0.5 * dz(cphi) / z * cdphi * cdphi - friction / r * cdphi
        if not math.isfinite(ddphi):
            raise ValueError(f"V, Z or their derivatives are not finite at phi = {cphi!r} "
                             f"(scaled r = {r!r})")
        steps += 1
        if steps > _MAX_STEPS:
            raise RuntimeError(
                f"the trajectory starting at phi = {phi0!r} did not reach the false vacuum "
                f"within {_MAX_STEPS} steps: it rolls away.  Check the vacua, the barrier "
                "and the supercooling flag."
            )
    return cphi, cdphi, steps


def _refine_true_vacuum(derivative, true_vacuum, barrier, samples: int = 201):
    """Root of the scaled potential's derivative nearest ``0.99 tv`` (WL 1348-1350).

    WL uses ``FindRoot`` from ``0.99 tv`` "to prevent wrong true vacuum".  A
    minimum of V is where its derivative changes from negative to positive with
    growing field (a barrier gives the opposite order); the sign change nearest
    the WL start is refined with ``brentq``.  ``true_vacuum`` is kept if there
    is none.
    """
    guess = 0.99 * true_vacuum
    far_end = 2.0 * true_vacuum - barrier  # one barrier-to-tv distance beyond tv
    grid = np.linspace(min(barrier, far_end), max(barrier, far_end), samples)
    values = np.array([float(derivative(g)) for g in grid])
    brackets = [
        k for k in range(samples - 1)
        if values[k] <= 0.0 <= values[k + 1] and np.isfinite(values[k:k + 2]).all()
    ]
    if not brackets:
        return float(true_vacuum)
    k = min(brackets, key=lambda k: abs(0.5 * (grid[k] + grid[k + 1]) - guess))
    if values[k] == 0.0:
        return float(grid[k])
    if values[k + 1] == 0.0:
        return float(grid[k + 1])
    span = abs(true_vacuum - barrier)
    try:
        return float(brentq(derivative, float(grid[k]), float(grid[k + 1]),
                            xtol=1e-12 * max(span, 1e-300), rtol=4.0 * EPS))
    except (ValueError, RuntimeError):
        return float(true_vacuum)


@dataclass(frozen=True)
class _Shooting:
    """Result of the shooting: initial field, number of Euler steps ("big R"), ..."""

    phi0: float
    steps: int
    converged: bool
    phi_max: float
    dr: float
    iterations: int


def _shoot(
    potential: Callable[[float], float],
    renormalization: Callable[[float], float],
    true_vacuum: float,
    false_vacuum: float,
    barrier: float,
    dimension: float,
    times: float,
    accuracy: float,
    step_scale: float,
    supercooling: bool,
    grad_V,
    grad_Z,
    verbose: bool,
    on_progress,
) -> _Shooting:
    """WL 1335-1393 with the control parameters already checked."""
    # WL 1339-1342: derivatives of the scaled potential and of Z.
    z_value, dz = _scalar_pair(renormalization, grad_Z)
    _, dv = _scalar_pair(potential, grad_V)

    # WL 1344-1346: the sign of (phi_max - false vacuum) points from fv to tv.
    phi_max = float(true_vacuum)
    sign = 1.0 if phi_max - false_vacuum > 0.0 else -1.0
    # WL 1348-1350: re-find the true vacuum unless supercooling.
    if not supercooling:
        phi_max = _refine_true_vacuum(dv, true_vacuum, barrier)
    if phi_max == false_vacuum:
        raise ValueError("the true vacuum coincides with the false vacuum")

    # WL 1353-1355
    field_accuracy = abs(barrier - false_vacuum) * accuracy
    derivative_accuracy = accuracy / (5.0 * math.sqrt(dimension))
    dr = _basic_step(phi_max, false_vacuum, dimension) * step_scale
    friction = dimension - 1.0

    # WL 1357-1360: integer weights of the barrier and of phi_max.
    weib, weim = 1, 1
    phi = (weib * barrier + weim * phi_max) / (weib + weim)
    dphi, phi0, steps, iterations = 1.0, phi, 0, 0
    # WL 1362-1388
    while ((abs(phi - false_vacuum) >= field_accuracy or abs(dphi) >= derivative_accuracy)
           and math.log2(weib + weim) <= times):
        phi0 = (weib * barrier + weim * phi_max) / (weib + weim)  # WL 1364
        try:
            phi, dphi, steps = _integrate(  # WL 1365-1383
                z_value, dv, dz, phi0, dr, sign, barrier, false_vacuum, friction
            )
        except (RuntimeError, ValueError, OverflowError):
            # WL 1365-1383 has no step cap, so a rolling-away trial would loop
            # forever there (overflowing to non-finite values on the way, which
            # Python raises as OverflowError instead of returning inf);
            # treat the blow-up as the overshoot branch of WL 1385-1386
            # (towards the barrier) and keep bisecting.  If every trial rolls
            # away the loop below runs out of iterations -> converged False.
            phi, dphi, steps = phi_max, math.inf, 0
        if dphi * sign < 0.0:  # WL 1385-1386: overshoot moves phi0 to the barrier,
            weib, weim = 2 * weib + 1, 2 * weim - 1  # undershoot moves it to phi_max.
        else:
            weib, weim = 2 * weib - 1, 2 * weim + 1
        iterations += 1
        report(on_progress, verbose, "shoot", iteration=iterations, phi0=phi0, steps=steps,
               field=phi, derivative=dphi, weib=weib, weim=weim)

    # WL 1390
    return _Shooting(phi0, steps, math.log2(weib + weim) <= times, phi_max, dr, iterations)


# --------------------------------------------------------------- public API
def tabulate_function(func, false_vacuum, phi_max, intervals: int = 1000) -> CubicSpline:
    """Spline of ``func`` on the field range crossed by the bounce.

    Port of WL ``InterpolationInArea`` (1318-1328): ``intervals`` equal steps
    from the false vacuum to ``phi_max``, the far end of the shooting range;
    samples where ``func`` is not finite are dropped.  Feed the result to
    :func:`solve_single_field` as ``V`` / ``Z`` to emulate ``NumericalPotential``
    / ``NumericalRenormalization``.
    """
    intervals = int(intervals)
    if intervals < 3:
        raise ValueError(f"intervals must be at least 3, got {intervals!r}")
    return tabulate(func, float(false_vacuum), float(phi_max), intervals)


def find_initial_field_and_big_r(
    potential: Callable[[float], float],
    renormalization: Callable[[float], float],
    true_vacuum: float,
    false_vacuum: float,
    barrier: float,
    dimension,
    times,
    accuracy,
    step_scale,
    supercooling: bool,
    *,
    grad_V: Callable[[float], float] | None = None,
    grad_Z: Callable[[float], float] | None = None,
    verbose: bool = False,
    on_progress=None,
) -> tuple[float, int, bool]:
    """Initial field, number of Euler steps and convergence flag (WL 1335-1393).

    Args:
        potential: Scaled potential ``Vn(phi) = (V(phi) - V(fv)) / bigv``.
        renormalization: ``Z(phi)``.
        true_vacuum: Far end of the shooting range (``phi_max``).
        false_vacuum: The false vacuum.
        barrier: Barrier between the vacua.
        dimension, times, accuracy, step_scale: See :func:`solve_single_field`.
        supercooling: Skip the re-search of the true vacuum (WL 1348).
        grad_V, grad_Z: Optional derivatives of ``potential`` and ``renormalization``.
        verbose, on_progress: Progress of every shooting iteration.

    Returns:
        ``(phi0, steps, converged)``: ``steps`` is the number of Euler steps of
        the last trial, the "big R".
    """
    dimension, times, accuracy, step_scale = _check_control(dimension, times, accuracy, step_scale)
    shot = _shoot(potential, renormalization, true_vacuum, false_vacuum, barrier, dimension,
                  times, accuracy, step_scale, bool(supercooling), grad_V, grad_Z, verbose,
                  on_progress)
    return shot.phi0, shot.steps, shot.converged


def get_field_points(
    potential: Callable[[float], float],
    renormalization: Callable[[float], float],
    true_vacuum: float,
    false_vacuum: float,
    barrier: float,
    dimension,
    step_scale,
    initial_field: float,
    n_steps: int,
    *,
    grad_V: Callable[[float], float] | None = None,
    grad_Z: Callable[[float], float] | None = None,
) -> np.ndarray:
    """Repeat the integration of an accepted trial and record every step (WL 1456-1502).

    Args are as for :func:`find_initial_field_and_big_r` (the WL ``times`` and
    ``accuracy`` are not used there); ``initial_field`` and ``n_steps`` are its
    first two results.

    Returns:
        Array of shape ``(n_steps, 5)`` with ``[r, phi, phi', phi'', dr]`` at the
        start of every step, in scaled units.
    """
    n_steps = int(n_steps)
    if not (step_scale > 0.0 and math.isfinite(float(step_scale))):
        raise ValueError(f"step_scale must be positive, got {step_scale!r}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps!r}")
    dimension = float(dimension)
    z_value, dz = _scalar_pair(renormalization, grad_Z)
    _, dv = _scalar_pair(potential, grad_V)
    false_vacuum = float(false_vacuum)
    # WL 1466, 1474: the step follows from the given far end of the range.
    dr = _basic_step(float(true_vacuum), false_vacuum, dimension) * float(step_scale)
    sign = 1.0 if float(true_vacuum) - false_vacuum > 0.0 else -1.0
    points = np.empty((n_steps, 5))
    # WL 1472-1498
    _integrate(z_value, dv, dz, float(initial_field), dr, sign, float(barrier), false_vacuum,
               dimension - 1.0, points)
    return points


def calculate_the_action(
    potential: Callable[[float], float],
    renormalization: Callable[[float], float],
    n_steps: int,
    dimension,
    field_points: np.ndarray,
) -> float:
    """Action of the scaled bounce as a plain rectangle sum (WL 1579-1580).

    Args:
        potential: Scaled potential ``Vn``.
        renormalization: ``Z``.
        n_steps: Number of rows of ``field_points`` to sum over.
        dimension: Spacetime dimension D.
        field_points: Output of :func:`get_field_points`.

    Returns:
        ``2 pi^(D/2) / Gamma(D/2) * sum_q dr r_q^(D-1) [phi_q'^2 / (2 Z) + Vn(phi_q)]``,
        without the ``1 / alpha^(D-2)`` of WL 1187.
    """
    dimension = float(dimension)
    total = math.fsum(
        dr * r ** (dimension - 1.0)
        * (dphi * dphi / (2.0 * renormalization(phi)) + potential(phi))
        for r, phi, dphi, _ddphi, dr in np.asarray(field_points, dtype=float)[:int(n_steps)]
    )
    return total * unit_sphere_area(dimension)


def solve_single_field(
    V: Callable[[float], float],
    Z,
    true_vacuum: float,
    false_vacuum: float,
    *,
    dimension=4,
    times_to_find=50,
    relative_accuracy: float = 0.01,
    step_scale: float = 1.0,
    barrier: float | None = None,
    grad_V: Callable[[float], float] | None = None,
    grad_Z: Callable[[float], float] | None = None,
    supercooling: bool | None = None,
    verbose: bool = False,
    on_progress=None,
) -> BounceResult:
    """Bounce and Euclidean action for one field (WL 1153-1194 and its variants).

    Args:
        V: Potential ``V(phi)``; a scalar callable (spline or analytic).
        Z: Renormalization factor ``Z(phi)``, a scalar callable or a number.
        true_vacuum: Deeper minimum of V.
        false_vacuum: Metastable minimum of V.
        dimension: Spacetime dimension D (WL ``Dimension``).
        times_to_find: Maximum number of shooting iterations (WL ``TimesToFind``).
        relative_accuracy: Requested accuracy of the field and its derivative at
            the false vacuum, in scaled units (WL ``RelativeAccuracy``).
        step_scale: Multiplier of the radial step (WL ``StepScale``).
        barrier: Barrier between the vacua (WL ``BarrierBetweenVacuums``); None
            takes the maximum of V on the closed interval between the vacua.
        grad_V, grad_Z: Optional analytic derivatives of V and Z; splines are
            differentiated exactly, other callables by central differences.
        supercooling: None applies the WL rule (WL 1165), True / False forces it.
        verbose: Print progress lines.
        on_progress: Optional callback ``on_progress(stage, info)``; called with
            stage ``"shoot"`` for every shooting iteration and ``"single_field"``
            at the end.

    Returns:
        :class:`~vacuumtunneling.common.BounceResult` with ``bounce`` a spline of
        ``phi(r)``, ``r_max`` and ``action`` in physical units, and
        ``diagnostics`` with ``phi0``, ``n_steps``, ``barrier``, ``alpha``,
        ``bigv``, ``supercooling``, ``field_points`` (rows ``[r, phi, phi', phi'',
        dr]`` in scaled units), ``dr``, ``phi_max``, ``iterations``,
        ``true_vacuum``, ``false_vacuum`` and ``dimension``.

    Raises:
        ValueError: ``V(true vacuum) > V(false vacuum)``, no barrier between the
            vacua, or a non-finite function value.
        RuntimeError: A trajectory rolls away instead of reaching the false vacuum.
    """
    if not callable(V):
        raise TypeError("V must be a callable V(phi)")
    if not callable(Z):
        Z = _constant(float(Z))
    tv, fv = float(true_vacuum), float(false_vacuum)
    if not (math.isfinite(tv) and math.isfinite(fv)):
        raise ValueError("the vacua must be finite")
    if tv == fv:
        raise ValueError("true vacuum and false vacuum coincide")
    dimension, times, accuracy, step_scale = _check_control(
        dimension, times_to_find, relative_accuracy, step_scale
    )

    v_fv = _finite(V(fv), "V(false vacuum)")
    v_tv = _finite(V(tv), "V(true vacuum)")
    if v_tv > v_fv:
        raise ValueError("V(true vacuum) must be below V(false vacuum); swap the vacua")

    # WL 1162-1164: barrier on the closed interval between the vacua.
    if barrier is None:
        barrier, _ = maximize_scalar(V, min(tv, fv), max(tv, fv))
    barrier = _finite(barrier, "barrier")
    if min(abs(barrier - tv), abs(barrier - fv)) <= 1e-12 * max(abs(tv), abs(fv), abs(barrier)):
        raise ValueError("the barrier coincides with a vacuum: there is no potential "
                         "maximum between the given vacua")

    # WL 1165: supercooling rule fixes the far end of the shooting range.
    if supercooling is None:
        supercooling = abs(tv - barrier) > 10.0 * abs(barrier - fv)
    else:
        supercooling = bool(supercooling)
    phi_max = 10.0 * (barrier - fv) + fv if supercooling else tv

    # WL 1166-1172: rescale the potential.
    bigv = abs(_finite(V(phi_max), "V(phi_max)") - v_fv) / 0.04
    if not bigv > 0.0:
        raise ValueError("the potential difference between the vacua vanishes")
    alpha = math.sqrt(bigv)

    def normalized(phi: float) -> float:
        return (V(phi) - v_fv) / bigv

    grad_normalized = None if grad_V is None else (lambda phi: grad_V(phi) / bigv)

    # WL 1176-1177, 1180-1182: shoot, then repeat the accepted trial.
    shot = _shoot(normalized, Z, phi_max, fv, barrier, dimension, times, accuracy, step_scale,
                  supercooling, grad_normalized, grad_Z, verbose, on_progress)
    if shot.steps < 4:
        raise RuntimeError(f"the integration stopped after {shot.steps} steps; check the "
                           "vacua and the barrier")
    points = get_field_points(normalized, Z, phi_max, fv, barrier, dimension, step_scale,
                              shot.phi0, shot.steps, grad_V=grad_normalized, grad_Z=grad_Z)

    # WL 1185, 1187-1190: physical radii, action and spline of the bounce.
    radii = points[:, 0] / alpha
    action = calculate_the_action(normalized, Z, shot.steps, dimension, points) / alpha ** (dimension - 2.0)
    bounce = make_spline(radii, points[:, 1])
    result = BounceResult(
        bounce=bounce,
        r_max=float(radii[-1]),
        action=float(action),
        converged=shot.converged,
        diagnostics={
            "phi0": shot.phi0,
            "n_steps": shot.steps,
            "barrier": barrier,
            "alpha": alpha,
            "bigv": bigv,
            "supercooling": supercooling,
            "field_points": points,
            "dr": shot.dr,
            "phi_max": shot.phi_max,
            "iterations": shot.iterations,
            "true_vacuum": tv,
            "false_vacuum": fv,
            "dimension": dimension,
        },
    )
    report(on_progress, verbose, "single_field", r_max=result.r_max, action=result.action,
           converged=result.converged, n_steps=shot.steps, iterations=shot.iterations)
    if not result.converged:
        warnings.warn(
            "Fail to find within given times. The result may be incorrect. Please increase "
            "option 'TimesToFind' (times_to_find) or reduce 'RelativeAccuracy' (relative_accuracy).",
            RuntimeWarning,
            stacklevel=2,
        )
    return result
