"""Two-field bounce with separate renormalization factors Z1 and Z2.

Port of the ``Tunneling2`` branch of VacuumTunneling.wl (dispatcher WL
115-122, code WL 466-905): ``Tunneling2`` (driver), ``PathBounce2`` (1-D
bounce along a fixed path), ``CalculateTheAction2`` and the path deformation
``force2`` / ``step2`` / ``defom2``.

The path ``phi(x)`` in field space is parametrised by arc length ``x``.
Projected on the path tangent, the multi-field bounce equation

    phi_i'' + (D-1)/r phi_i' - (dZ_i/dr / Z_i) phi_i'
        + 1/2 sum_j (Z_i/Z_j^2) (dZ_j/dphi_i) (phi_j')^2 - Z_i dV/dphi_i = 0

reduces to one ODE, ``x'' = -termr - termz1 - termz2 - termv`` (WL 703-740),
whose normal component is the ``force2`` used to deform the path.
"""
from __future__ import annotations

import math
import warnings
from typing import Callable

import numpy as np
from scipy.optimize import brentq

from .common import CBRT_EPS, BounceResult, VectorSpline, fd_gradient, make_spline, report, unit_sphere_area

#: Potential / renormalization factor: scalar function of a length-2 vector.
ScalarFun = Callable[[np.ndarray], float]
#: Gradient: length-2 vector function of a length-2 vector.
Gradient = Callable[[np.ndarray], np.ndarray]

_EPS = float(np.finfo(float).eps)
_NEWTON_ITERATIONS = 100
_MAX_EULER_STEPS = 50_000_000
_MAX_DEFORMATION_STEPS = 500  # WL 891: While[j <= 500 && fratio >= 0.02, ...]


# ------------------------------------------------------------------ helpers
def _as_point(value, name: str) -> np.ndarray:
    """Convert ``value`` to a float array of shape (2,)."""
    try:
        point = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a 2-vector of numbers, got {value!r}") from exc
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError(f"{name} must be a finite 2-vector, got {value!r}")
    return point


def _finite_or_none(value) -> float | None:
    """``float(value)`` when it is a finite real number, else None."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _number(value, what: str) -> float:
    """``float(value)`` or a ValueError naming the offending quantity."""
    number = _finite_or_none(value)
    if number is None:
        raise ValueError(f"{what} is not a finite real number (got {value!r}).")
    return number


def _check_gradient(gradient: Callable, point: np.ndarray, name: str) -> None:
    """The gradient must return a length-2 array of finite numbers."""
    try:
        value = np.asarray(gradient(point), dtype=float)
    except Exception as exc:  # the user's callable raised
        raise ValueError(f"{name} raised {type(exc).__name__}: {exc}") from exc
    if value.shape != (2,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must return a length-2 array of finite numbers, got {value!r}")


def _find_root(func: Callable[[float], float], x0: float, span: float | None = None) -> float:
    """Counterpart of ``FindRoot[func[x] == 0, {x, x0}]``.

    Newton's method with a central-difference slope started at ``x0`` (steps
    limited to ``span``).  If Newton's method stalls or diverges, the root is
    bracketed on a grid of half width ``span`` around ``x0`` and refined with
    Brent's method; if that fails too, a warning is issued
    (``FindRoot::cvmit``) and the best iterate is returned.
    """
    x = float(x0)
    f = float(func(x))
    if f == 0.0:
        return x
    best_x, best_f = x, abs(f)
    stalled = 0
    for _ in range(_NEWTON_ITERATIONS):
        h = CBRT_EPS * max(abs(x), 1.0)
        slope = (float(func(x + h)) - float(func(x - h))) / (2.0 * h)
        if not math.isfinite(slope) or slope == 0.0:
            break
        step = -f / slope
        if span is not None:
            step = max(-span, min(span, step))
        x_new = x + step
        f_new = float(func(x_new))
        while not math.isfinite(f_new) and abs(step) > _EPS * max(abs(x), 1.0):
            step *= 0.5
            f_new = float(func(x + step))
        x_new = x + step
        if not math.isfinite(f_new):
            break
        if abs(f_new) < best_f:
            best_x, best_f, stalled = x_new, abs(f_new), 0
        else:
            stalled += 1
        x, f = x_new, f_new
        if f == 0.0 or abs(step) <= 4.0 * _EPS * max(abs(x), 1.0):
            return x
        if stalled >= 3:
            break
    if span is not None and span > 0.0:
        grid = x0 + np.linspace(-span, span, 2001)
        values = np.array([float(func(g)) for g in grid])
        finite = np.isfinite(values)
        changes = np.flatnonzero(finite[1:] & finite[:-1] & (values[1:] * values[:-1] < 0.0))
        if changes.size:
            k = changes[np.argmin(np.abs(grid[changes] - x0))]
            return float(brentq(func, grid[k], grid[k + 1], xtol=1e-14 * span, rtol=4.0 * _EPS))
    warnings.warn(f"_find_root did not converge from x0 = {x0!r}; using the best iterate.",
                  RuntimeWarning, stacklevel=2)
    return best_x


# ------------------------------------------------------------------- model
class _Model:
    """Rescaled potential (WL 483-488) and the two un-rescaled Z's with gradients."""

    def __init__(self, V: ScalarFun, Z1: ScalarFun, Z2: ScalarFun,
                 grad_V: Gradient | None, grad_Z1: Gradient | None, grad_Z2: Gradient | None) -> None:
        self.V = V
        self.Z = (Z1, Z2)
        self.grad_V = fd_gradient(V) if grad_V is None else grad_V
        self.grad_Z = (fd_gradient(Z1) if grad_Z1 is None else grad_Z1,
                       fd_gradient(Z2) if grad_Z2 is None else grad_Z2)
        self.v_false = 0.0  # V at the false vacuum (WL 483)
        self.bigv = 1.0     # |V(true vacuum) - V(false vacuum)| / 0.04 (WL 484)

    def rescale(self, false_vacuum: np.ndarray, true_vacuum: np.ndarray) -> None:
        """WL 483-488."""
        self.v_false = _number(self.V(false_vacuum), "V at the false vacuum")
        self.bigv = abs(_number(self.V(true_vacuum), "V at the true vacuum") - self.v_false) / 0.04

    def vscaled(self, point: np.ndarray) -> float:
        """WL 486: (V - V(false vacuum)) / bigv."""
        return (_number(self.V(point), "V") - self.v_false) / self.bigv

    def grad_vscaled(self, point: np.ndarray) -> np.ndarray:
        """WL 487-488: gradient of ``vscaled``."""
        return np.asarray(self.grad_V(point), dtype=float) / self.bigv

    def at_points(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``z[n, i]``, ``dz[n, i, a] = dZ_i/dphi_a`` and the scaled gradient ``gv[n, a]``."""
        count = len(points)
        z = np.empty((count, 2))
        dz = np.empty((count, 2, 2))
        gv = np.empty((count, 2))
        for k, point in enumerate(points):
            z[k] = (_number(self.Z[0](point), "Z1"), _number(self.Z[1](point), "Z2"))
            dz[k, 0] = np.asarray(self.grad_Z[0](point), dtype=float)
            dz[k, 1] = np.asarray(self.grad_Z[1](point), dtype=float)
            gv[k] = self.grad_vscaled(point)
        return z, dz, gv


# -------------------------------------------------------------------- path
class _StraightPath:
    """``phi(x) = start + direction * x`` with a constant slope (WL 520-523)."""

    def __init__(self, start: np.ndarray, direction: np.ndarray) -> None:
        self.start = np.asarray(start, dtype=float)
        self.direction = np.asarray(direction, dtype=float)

    def point(self, x) -> np.ndarray:
        return self.start + np.asarray(x, dtype=float)[..., None] * self.direction

    def slope(self, x) -> np.ndarray:
        return np.broadcast_to(self.direction, np.shape(x) + (2,))


class _SplinePath:
    """Cubic splines ``line1``, ``line2`` through ``(xlist, points)`` (WL 515-518, 577-582)."""

    def __init__(self, xlist: np.ndarray, points: np.ndarray) -> None:
        self.spline = make_spline(xlist, points)

    def point(self, x) -> np.ndarray:
        return self.spline(x)

    def slope(self, x) -> np.ndarray:
        return self.spline(x, 1)


def _arc_length_xlist(points: np.ndarray) -> np.ndarray:
    """Cumulative chord length of the polyline ``points`` (WL 510-514, 571-575)."""
    dphis = points[1:] - points[:-1]
    dxlist = np.sqrt(np.sum(dphis * dphis, axis=1))
    return np.concatenate(([0.0], np.cumsum(dxlist)))


def _spline_path(points: np.ndarray) -> _SplinePath:
    """Re-parametrise ``points`` by arc length (WL 570-582)."""
    xlist = _arc_length_xlist(points)
    try:
        return _SplinePath(xlist, points)
    except ValueError as exc:
        raise RuntimeError(f"cannot re-parametrise the deformed path by arc length ({exc}); "
                           "the potential, Z1, Z2 or their gradients are probably inaccurate "
                           "on the path") from exc


# ---------------------------------------------------------- PathBounce2
def _path_terms(model: _Model, path, dimension: float, rho: float, x: float, dxdr: float) -> tuple[float, ...]:
    """The four terms of the path equation at ``(rho, x, x')`` (WL 703-740).

    With ``t_i = dphi_i/dx`` and ``v_i = dV_scaled/dphi_i`` along the path:

        termr  = (D-1)/rho x'                                  (WL 703, 0 at rho = 0)
        termz1 = -sum_i (dZ_i/dx / Z_i) t_i^2 x'^2             (WL 715)
        termz2 = 1/2 sum_ij (Z_i/Z_j^2) (dZ_j/dphi_i) t_i t_j^2 x'^2   (WL 732)
        termv  = -sum_i Z_i t_i v_i                            (WL 740)

    and ``x'' = -termr - termz1 - termz2 - termv``.
    """
    phi = path.point(x)
    slope = path.slope(x)
    t1, t2 = float(slope[0]), float(slope[1])
    z1 = _number(model.Z[0](phi), "Z1")
    z2 = _number(model.Z[1](phi), "Z2")
    dz1 = np.asarray(model.grad_Z[0](phi), dtype=float)
    dz2 = np.asarray(model.grad_Z[1](phi), dtype=float)
    dz1d1, dz1d2 = float(dz1[0]), float(dz1[1])
    dz2d1, dz2d2 = float(dz2[0]), float(dz2[1])
    grad = model.grad_vscaled(phi)
    dv1, dv2 = float(grad[0]), float(grad[1])

    termr = 0.0 if rho == 0.0 else (dimension - 1) / rho * dxdr
    termz1 = -(1 / z1 * (dz1d1 * t1 + dz1d2 * t2) * t1 ** 2
               + 1 / z2 * (dz2d1 * t1 + dz2d2 * t2) * t2 ** 2) * dxdr ** 2
    termz2 = 0.5 * (1 / z1 * dz1d1 * t1 ** 3
                    + z1 / z2 ** 2 * dz2d1 * t1 * t2 ** 2
                    + z2 / z1 ** 2 * dz1d2 * t2 * t1 ** 2
                    + 1 / z2 * dz2d2 * t2 ** 3) * dxdr ** 2
    termv = -(z1 * t1 * dv1 + z2 * t2 * dv2)
    return termr, termz1, termz2, termv


def _integrate(model: _Model, path, dimension: float, dr: float, sign: float, thexmax: float,
               falsevacuum: float, parameterx0: float, record: list | None) -> tuple[float, float]:
    """Explicit Euler integration of ``x(rho)`` (WL 755-775, repeated with recording WL 786-806).

    Starts at ``x = parameterx0`` with ``x' = 0`` and ``x'' = -termv``; stops
    when ``x'`` points back to the true vacuum, ``x`` leaves
    ``[falsevacuum, thexmax]`` or ``x`` leaves ``(0.95 x0, thexmax)`` (WL 763).
    Returns the final ``(x, x')``.
    """
    rho = 0.0
    parameterx = parameterx0
    dxdr = 0.0
    ddxdr = -_path_terms(model, path, dimension, 0.0, parameterx, dxdr)[3]
    while ((dxdr * sign <= 0 and parameterx - falsevacuum >= 0 and parameterx < thexmax)
           or 0.95 * parameterx0 < parameterx < thexmax):
        crho, cparameterx, cdxdr = rho, parameterx, dxdr
        rho = crho + dr
        parameterx = cparameterx + cdxdr * dr
        dxdr = cdxdr + ddxdr * dr
        termr, termz1, termz2, termv = _path_terms(model, path, dimension, crho, cparameterx, cdxdr)
        ddxdr = -termr - termz1 - termz2 - termv
        if record is not None:
            record.append((rho, parameterx, dxdr))
    return parameterx, dxdr


def _path_bounce2(model: _Model, path, truevacuum: float, falsevacuum: float, dimension: float,
                  times: int, accuracy: float, step_scale: float, notify: Callable[..., None]) -> tuple[float, np.ndarray, bool]:
    """WL 686-813: bounce along the fixed ``path`` in scaled coordinates.

    ``truevacuum`` / ``falsevacuum`` are path parameters.  Returns
    ``(dr, fieldinfo, convergence)`` with ``fieldinfo`` rows ``(rho, x, dx/drho)``.
    """
    # WL 690-693: Veff(true vacuum) must be < Veff(false vacuum).
    if model.vscaled(path.point(truevacuum)) >= model.vscaled(path.point(falsevacuum)):
        raise ValueError("Wrong potential or VEV: the potential at the true vacuum is not smaller "
                         "than at the false vacuum along the path.")

    span = truevacuum - falsevacuum
    if span == 0.0:  # WL 695 would give Sign[0] = 0 and the search below could never end
        raise ValueError("the true vacuum coincides with the false vacuum along the path.")
    sign = 1.0 if span > 0 else -1.0
    fieldaccuracy = abs(span) * accuracy / 2  # WL 696
    derivativeaccuracy = accuracy / (5 * math.sqrt(dimension))  # WL 697
    basicdr = math.sqrt(abs(dimension * span ** 2 / 0.04)) / 2000  # WL 698
    dr = basicdr * step_scale  # WL 701
    if dr <= 0.0:
        raise ValueError("step_scale must be positive.")

    def termv(x: float) -> float:
        return _path_terms(model, path, dimension, 0.0, x, 0.0)[3]

    thexmax = _find_root(termv, truevacuum, abs(span))  # WL 743
    parameterx = (thexmax + falsevacuum) / 2  # WL 744
    dxdr = 2 * derivativeaccuracy  # WL 745
    weib = 1  # WL 746
    weim = 1  # WL 747
    parameterx0 = parameterx
    trials = 0  # Log[2, weib + weim]: weib + weim doubles every trial

    # WL 751-784: undershoot/overshoot search on the start parameter.
    while ((abs(parameterx - falsevacuum) >= fieldaccuracy or abs(dxdr) >= derivativeaccuracy)
           and math.log2(weib + weim) <= times):
        parameterx0 = (weib * (thexmax + falsevacuum) / 2 + weim * thexmax) / (weib + weim)  # WL 753
        parameterx, dxdr = _integrate(model, path, dimension, dr, sign, thexmax, falsevacuum, parameterx0, None)
        trials += 1
        if dxdr * sign > 0:  # WL 778-781: rolled back before reaching the false vacuum
            weib, weim = 2 * weib - 1, 2 * weim + 1
        else:
            weib, weim = 2 * weib + 1, 2 * weim - 1

    # WL 786-806: integrate once more from the last start and record.
    record: list[tuple[float, float, float]] = []
    _integrate(model, path, dimension, dr, sign, thexmax, falsevacuum, parameterx0, record)
    fieldinfo = np.array([(0.0, parameterx0, 0.0)] + record)  # WL 790
    convergence = not math.log2(weib + weim) > times  # WL 810
    notify("solve", trials=trials, steps=len(fieldinfo), rho_max=float(fieldinfo[-1, 0]), converged=convergence)
    return dr, fieldinfo, convergence


def _calculate_the_action(model: _Model, path, dimension: float, dr: float, fieldinfo: np.ndarray) -> float:
    """WL 816-817: S_{D-1} dr sum_i rho_i^(D-1) [(1/(2Z1) phi1'^2 + 1/(2Z2) phi2'^2) x'_i^2 + V_scaled_i]."""
    rho, x, dxdr = fieldinfo[:, 0], fieldinfo[:, 1], fieldinfo[:, 2]
    slopes = path.slope(x)
    points = path.point(x)
    z = np.array([[_number(model.Z[0](p), "Z1"), _number(model.Z[1](p), "Z2")] for p in points])
    vscaled = np.array([model.vscaled(p) for p in points])
    kinetic = (0.5 * slopes[:, 0] ** 2 / z[:, 0] + 0.5 * slopes[:, 1] ** 2 / z[:, 1]) * dxdr ** 2
    return unit_sphere_area(dimension) * dr * float(np.sum(rho ** (dimension - 1) * (kinetic + vscaled)))


# ------------------------------------------------- path deformation
def _force2(model: _Model, points: np.ndarray, dtdr2: np.ndarray) -> tuple[np.ndarray, float]:
    """WL 820-846: the force on every path point.

    With ``a`` the unit tangent, ``u`` the second derivative of the path
    w.r.t. arc length (both from finite differences, WL 823-833) and
    ``z_i dv_i`` the Z-weighted gradient of the scaled potential:

        fn_i = [u_i - q_i + a_i S + w_i - a_i a.w] (x'_i)^2 - z_i dv_i + a.wv a_i

    where ``q_i = (dZ_i/dx / Z_i) a_i``, ``S = sum_j (dZ_j/dx / Z_j) a_j^2``,
    ``w_i = 1/2 sum_j (Z_i/Z_j^2) (dZ_j/dphi_i) a_j^2`` and ``a.wv = sum_j Z_j a_j dv_j``.
    Returns ``(fn, gvmax)`` with ``gvmax = max |dv_i|`` (WL 839).
    """
    dphis = points[1:] - points[:-1]  # WL 823
    dts = np.sqrt(np.sum(dphis * dphis, axis=1))  # WL 825
    dphidt = dphis / dts[:, None]  # WL 826
    adphidt = 0.5 * (np.vstack((dphidt, dphidt[-1])) + np.vstack((dphidt[0], dphidt)))  # WL 828
    ddphis = adphidt[1:] - adphidt[:-1]  # WL 830
    ddphidt = ddphis / dts[:, None]  # WL 831
    addphidt = 0.5 * (np.vstack((ddphidt, ddphidt[-1])) + np.vstack((ddphidt[0], ddphidt)))  # WL 833

    z, dz, gv = model.at_points(points)  # WL 835-836
    gvmax = float(np.max(np.abs(gv)))  # WL 839

    a, u = adphidt, addphidt
    dzdx = np.einsum("nia,na->ni", dz, a)  # dZ_i/dx
    q = dzdx / z * a
    shift = np.sum(q * a, axis=1)  # S
    # w[n, i] = 1/2 sum_j (Z_i/Z_j^2) (dZ_j/dphi_i) a_j^2.  dz is indexed [Z, direction],
    # so the derivative direction is the output index and Z the summed one.
    w = 0.5 * np.einsum("ni,nji,nj->ni", z, dz / z[:, :, None] ** 2, a ** 2)
    wdot = 2.0 * np.sum(a * w, axis=1)  # sum_j a_j sum_k (Z_j/Z_k^2) (dZ_j/dphi_k) a_k^2
    wv = np.sum(z * a * gv, axis=1)  # a.wv
    # WL 842-843.
    fn = ((u - q + a * shift[:, None] + w - 0.5 * a * wdot[:, None]) * dtdr2[:, None]
          - z * gv + a * wv[:, None])
    return fn, gvmax


def _step2(model: _Model, points: np.ndarray, dtdr2: np.ndarray, instepsize: float) -> tuple[np.ndarray, float, float]:
    """WL 849-872: one (predictor - corrector) step of the path deformation.

    The step is halved until the force changes by less than 10 % (WL 864) or
    reaches ``minstep = 10^-6`` (WL 861).  Returns ``(nextpoints, stepsize, fratio)``
    with ``fratio = max|fn| / gvmax``.
    """
    minstep = 1e-6
    stepsize = instepsize
    f1, gvmax = _force2(model, points, dtdr2)  # WL 852
    fmax = float(np.max(np.abs(f1)))  # WL 854
    fratio = fmax / gvmax  # WL 855
    if not math.isfinite(fratio):
        raise RuntimeError("the force on the path is not finite; check the potential, Z1, Z2 "
                           "and their gradients on the path")
    while True:
        points2 = points + f1 * stepsize * 0.5  # WL 857
        f2, _ = _force2(model, points2, dtdr2)  # WL 859
        if stepsize <= minstep:  # WL 861
            stepsize = minstep
            break
        dfmax = float(np.max(np.abs(f2 - f1)))  # WL 862
        if dfmax < fmax * 0.1:  # WL 864
            break
        stepsize = stepsize * 0.5  # WL 865
    nextpoints = points2 + f2 * stepsize * 0.5  # WL 868
    return nextpoints, stepsize, fratio


def _defom2(model: _Model, points: np.ndarray, dtdr2: np.ndarray, notify: Callable[..., None]) -> tuple[np.ndarray, int, int, float]:
    """WL 875-905: relax the path along the force until it is below 2 % of the gradient.

    Returns ``(points, stay, iterations, fratio)``; ``stay = 1`` when at most
    one iteration ran (WL 901).
    """
    dov = float(np.linalg.norm(points[-1] - points[0]))  # WL 877
    _, _, gv = model.at_points(points)  # WL 879-880
    gvmax = float(np.max(np.sqrt(gv[:, 0] ** 2 + gv[:, 1] ** 2)))  # WL 882
    if not gvmax > 0.0:
        raise ValueError("the gradient of the potential vanishes on the whole path.")
    stepsize = 0.1 * dov / gvmax / len(points)  # WL 885
    pts = points  # WL 886
    j = 0  # WL 887
    k = 0  # WL 888
    fratio = 1.0  # WL 889
    while j <= _MAX_DEFORMATION_STEPS and fratio >= 0.02:  # WL 891
        j += 1
        pts, next_stepsize, fratio = _step2(model, pts, dtdr2, stepsize)  # WL 892
        stepsize = 1.5 * next_stepsize  # WL 896
    if j <= 1:  # WL 901
        k += 1
    notify("relax", iterations=j, fratio=fratio, stay=k)
    return pts, k, j, fratio


# ------------------------------------------------------------------- driver
def tunneling_two_field(V: ScalarFun, Z1: ScalarFun, Z2: ScalarFun, vacuum1, vacuum2, *,
                        dimension: float = 4, times_to_find: int = 50, times_to_deform: int = 20,
                        relative_accuracy: float = 0.01, step_scale: float = 1.0, points_number: int = 100,
                        initial_path: str = "line", grad_V: Gradient | None = None,
                        grad_Z1: Gradient | None = None, grad_Z2: Gradient | None = None,
                        original_bug: bool = False, verbose: bool = False,
                        on_progress: Callable[[str, dict], None] | None = None) -> BounceResult:
    """Bounce for two fields with separate renormalization factors.

    Counterpart of ``Tunneling[potential, {Z1, Z2}, {phi1, phi2}, vacuum1, vacuum2]``
    (WL 115-122 and WL 466-683).

    Args:
        V: Euclidean potential, scalar callable of a length-2 vector.
        Z1, Z2: Renormalization factors of the two fields, same signature.
        vacuum1, vacuum2: The two vacua; they are ordered by ``V`` (WL 472-476),
            so the order does not matter.
        dimension: ``D`` of the Euclidean action.
        times_to_find: Maximum number of undershoot/overshoot trials.
        times_to_deform: Maximum number of path deformations (at least 1).
        relative_accuracy: Requested relative accuracy of the bounce.
        step_scale: Multiplies the Euler step (WL 701).
        points_number: Number of path points (at least 4, needed by the splines).
        initial_path: ``"line"`` (straight line between the vacua) or ``"div"``
            (second coordinate from dV/dphi2 = 0, WL 508-519).
        grad_V, grad_Z1, grad_Z2: Analytic gradients (each returning a length-2
            array) or ``None`` for central finite differences.
        original_bug: ``False`` uses the directional derivative of the scaled
            potential along the path to locate the true vacuum (WL 536).
            ``True`` evaluates the WL expression literally, whose second term
            repeats ``dV/dphi1 * dphi1/dx`` instead of ``dV/dphi2 * dphi2/dx``.
        verbose: Print progress lines.
        on_progress: Called as ``on_progress(stage, info)`` with the same information.

    Returns:
        ``BounceResult`` whose ``bounce`` maps the physical radius ``r`` to
        ``(phi1, phi2)``; ``diagnostics`` holds ``path_points``, ``deformations``,
        ``dr``, ``fieldinfo`` (rows ``rho, x, dx/drho`` in scaled units),
        ``alpha`` and ``bigv``.

    Raises:
        ValueError: Non-numeric potential at the vacua (WL 473), vacua of equal
            potential, too few path points, unknown ``initial_path``, or a
            potential that is not lower at the true vacuum (WL 690).
        RuntimeError: The solve produced non-finite numbers.
    """
    notify = lambda stage, **info: report(on_progress, verbose, stage, **info)  # noqa: E731

    # WL 472-476: order the vacua by the potential.
    vacuum1 = _as_point(vacuum1, "vacuum1")
    vacuum2 = _as_point(vacuum2, "vacuum2")
    value1 = _finite_or_none(V(vacuum1))
    value2 = _finite_or_none(V(vacuum2))
    if value1 is None or value2 is None:
        raise ValueError("Check the potential values at VEVs.")
    if value1 > value2:
        falsevacuum, truevacuum = vacuum1, vacuum2
    elif value1 < value2:
        falsevacuum, truevacuum = vacuum2, vacuum1
    else:
        raise ValueError("The two vacua have the same potential value; cannot tell true from false vacuum.")

    if points_number < 4:
        raise ValueError(f"points_number must be at least 4 to build the path splines (got {points_number}).")
    if initial_path not in ("line", "div"):
        raise ValueError(f"initial_path must be 'line' or 'div' (got {initial_path!r}).")
    if times_to_deform < 1:
        raise ValueError(f"times_to_deform must be at least 1 (got {times_to_deform}).")
    if times_to_find < 0:
        raise ValueError(f"times_to_find must be non-negative (got {times_to_find}).")
    if not (dimension > 0 and step_scale > 0 and relative_accuracy > 0):
        raise ValueError("dimension, step_scale and relative_accuracy must be positive.")
    nofpoints = int(points_number)

    model = _Model(V, Z1, Z2, grad_V, grad_Z1, grad_Z2)
    for name, gradient in (("grad_V", model.grad_V), ("grad_Z1", model.grad_Z[0]), ("grad_Z2", model.grad_Z[1])):
        _check_gradient(gradient, falsevacuum, name)
    _number(Z1(falsevacuum), "Z1 at a vacuum")
    _number(Z2(falsevacuum), "Z2 at a vacuum")

    # WL 483-488: scale the potential so that V_scaled(true vacuum) = -0.04.
    model.rescale(falsevacuum, truevacuum)
    bigv = model.bigv
    scalealpha = math.sqrt(bigv)  # WL 485
    dov = float(np.linalg.norm(truevacuum - falsevacuum))  # WL 506

    # WL 508-526: the initial path.
    if initial_path == "div":
        pointslist = np.empty((nofpoints, 2))
        for i in range(nofpoints):
            first = (truevacuum[0] - falsevacuum[0]) * i / nofpoints + falsevacuum[0]

            def residual(second: float, first: float = first) -> float:
                return float(model.grad_vscaled(np.array([first, second]))[1])

            pointslist[i] = (first, _find_root(residual, (falsevacuum[1] + truevacuum[1]) / 2,
                                               abs(truevacuum[1] - falsevacuum[1])))
        xlist = _arc_length_xlist(pointslist)
        path = _SplinePath(xlist, pointslist)
    else:
        direction = (truevacuum - falsevacuum) / dov
        path = _StraightPath(falsevacuum, direction)
        xlist = np.arange(nofpoints) / (nofpoints - 1) * dov
        pointslist = path.point(xlist)
    notify("start", initial_path=initial_path, bigv=bigv, alpha=scalealpha, dov=dov, points=nofpoints)

    def vlinep(x: float) -> float:
        """WL 536: dV_scaled/dx along the path."""
        slope = path.slope(x)
        grad = model.grad_vscaled(path.point(x))
        first = float(grad[0]) * float(slope[0])
        if original_bug:  # literal WL 536: the second term repeats dV/dphi1 * dphi1/dx
            return first + first
        return first + float(grad[1]) * float(slope[1])

    nowdeform = 0  # WL 529
    staynumber = 0  # WL 530
    stay, iterations, fratio = 0, 0, 1.0
    while nowdeform < times_to_deform:  # WL 535
        nowdeform += 1
        truev = _find_root(vlinep, float(xlist[-1]), dov)  # WL 537
        dr, fieldinfo, converged = _path_bounce2(model, path, truev, 0.0, dimension, times_to_find,
                                                 relative_accuracy, step_scale, notify)  # WL 539
        if not converged:  # WL 540
            warnings.warn("Reach max steps in 1d tunneling. Return the last result.", RuntimeWarning, stacklevel=2)
            break

        # WL 545-551: first fieldinfo row whose x is below every path abscissa inside the bounce.
        xinfo = fieldinfo[:, 1]
        dxdrlist = np.zeros(nofpoints)  # WL 553-558
        for i in range(nofpoints):
            if xlist[i] >= xinfo[0] or xlist[i] <= xinfo[-1]:
                continue
            hits = np.flatnonzero(xinfo <= xlist[i])
            if hits.size == 0:
                raise RuntimeError("internal error: no bounce point below a path abscissa.")
            k = int(hits[0])
            dxdrlist[i] = (fieldinfo[k, 2] + fieldinfo[k - 1, 2]) / 2
        dxdr2list = dxdrlist * dxdrlist  # WL 559

        pointslist_next, stay, iterations, fratio = _defom2(model, pointslist, dxdr2list, notify)  # WL 561
        if stay == 0:  # WL 564
            staynumber = 0
        else:
            staynumber += 1
        if nowdeform >= times_to_deform:  # WL 565
            warnings.warn("Reach max steps in path deformation. Return the last result.", RuntimeWarning, stacklevel=2)
            break
        if staynumber >= 2:  # WL 566
            notify("stay", staynumber=staynumber)
            break

        # WL 570-582: re-parametrise the deformed path by arc length.
        pointslist = pointslist_next
        xlist = _arc_length_xlist(pointslist)
        path = _spline_path(pointslist)

    # WL 673-680: interpolate the bounce in physical units.
    if len(fieldinfo) < 4:
        raise RuntimeError(f"the 1-D integration stopped after {len(fieldinfo)} steps; "
                           "the path does not connect the vacua sensibly (check the vacua, the potential "
                           "and the gradients).")
    radii = fieldinfo[:, 0] / scalealpha
    try:
        bounce = VectorSpline(radii, path.point(fieldinfo[:, 1]))
        action = _calculate_the_action(model, path, dimension, dr, fieldinfo) / scalealpha ** (dimension - 2)
    except ZeroDivisionError as exc:
        raise ValueError("a renormalization factor vanishes on the bounce path.") from exc
    r_max = float(radii[-1])
    if not (math.isfinite(r_max) and math.isfinite(action)):
        raise RuntimeError("the solve produced non-finite numbers; check the potential, Z1, Z2 and their "
                           "gradients along the path.")
    notify("done", deformations=nowdeform, r_max=r_max, action=float(action), converged=bool(converged))
    diagnostics = {
        "path_points": pointslist,          # path used for the final 1-D solve
        "deformations": nowdeform,          # number of path-deformation rounds
        "dr": dr,                           # Euler step in scaled units
        "fieldinfo": fieldinfo,             # rows (rho, x, dx/drho) in scaled units
        "alpha": scalealpha,                # rho = alpha r
        "bigv": bigv,                       # V = bigv * V_scaled
        "true_vacuum": truevacuum,
        "false_vacuum": falsevacuum,
        "truev": truev,                     # path parameter of the true vacuum
        "dov": dov,
        "xlist": xlist,                     # arc-length abscissae of path_points
        "stay": stay,                       # stay flag of the last deformation
        "relax_iterations": iterations,     # steps of the last deformation
        "fratio": fratio,                   # force / gradient ratio after the last deformation
    }
    return BounceResult(bounce=bounce, r_max=r_max, action=float(action), converged=bool(converged),
                        diagnostics=diagnostics)
