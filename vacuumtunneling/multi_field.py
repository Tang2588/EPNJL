"""Multi-field tunnelling with one renormalization factor shared by all fields.

Port of the path deformation method of the Mathematica package: ``T2`` /
``nT2`` (WL 205-459) with the helpers ``dbdr`` (WL 912-921), ``force`` /
``nforce`` (WL 928-1020), ``step`` / ``nstep`` (WL 1027-1066) and ``defom`` /
``ndefom`` (WL 1073-1146).  "WL n" refers to line numbers of
``VacuumTunneling.wl``.

The path is a list of points in field space.  The potential and the
renormalization factor restricted to the path turn it into a 1-D tunnelling
problem in the arc length, solved by the single-field solver; the path is then
moved against the force perpendicular to it and the procedure is repeated.
"""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
from scipy.interpolate import PPoly
from scipy.optimize import brentq

from .common import (
    EPS,
    BounceResult,
    VectorSpline,
    batch_values,
    fd_gradient,
    make_spline,
    maximize_scalar,
    report,
)

__all__ = ["tunneling_multi_field"]

Array = np.ndarray
#: ``(points, dtdr2, ddtdr) -> (force on every point, max |grad V|)``, see :func:`force`.
Force = Callable[[Array, Array, Array], "tuple[Array, float]"]


# ------------------------------------------------------------------ geometry


def _as_points(points) -> Array:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 2:
        raise ValueError("path points must form a 2-D array (npoints, nfields)")
    return points


def _as_vector(values, name: str) -> Array:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a 1-D sequence with one entry per field")
    return values


def arc_lengths(points) -> Array:
    """Cumulative length of the path up to every point, starting at 0 (WL 243-246)."""
    segments = np.diff(_as_points(points), axis=0)
    lengths = np.sqrt(np.sum(segments * segments, axis=1))
    return np.concatenate(([0.0], np.cumsum(lengths)))


def _derivative(func: Callable, order: int) -> Callable[[float], float]:
    """``order``-th derivative of a spline-like function of one variable."""
    if isinstance(func, PPoly):
        return lambda x: float(func(x, order))
    for _ in range(order):
        func = func.derivative()
    return lambda x: float(func(x))


def dbdr(bounce: Callable, ts, maxr: float) -> "tuple[Array, Array]":
    """phi'(r) and phi''(r) of the 1-D bounce where phi(r) equals a path length (WL 912-921).

    Args:
        bounce: The 1-D bounce ``r -> phi``; a scipy ``PPoly`` or anything with
            ``derivative()``.
        ts: Field values (arc lengths along the path).
        maxr: Radius at which the bounce reaches the false vacuum.

    Returns:
        ``(dtdr, ddtdr)``: for every value of ``ts`` inside the range spanned
        by ``bounce(0)`` and ``bounce(maxr)`` the first and second derivative
        at the radius found by Brent's method on ``[0, maxr]``, else ``(0, 0)``.
    """
    if not maxr > 0.0:
        raise ValueError("maxr must be positive")
    ts = np.asarray(ts, dtype=float)
    first = _derivative(bounce, 1)
    second = _derivative(bounce, 2)
    ends = (float(bounce(0.0)), float(bounce(maxr)))
    tmin, tmax = min(ends), max(ends)
    dtdr = np.zeros(ts.shape)
    ddtdr = np.zeros(ts.shape)
    xtol = 1e-14 * maxr
    for p in range(ts.size):
        value = ts.flat[p]
        if tmin <= value <= tmax:
            root = brentq(lambda r: float(bounce(r)) - value, 0.0, maxr, xtol=xtol, rtol=4.0 * EPS)
            dtdr.flat[p] = first(root)
            ddtdr.flat[p] = second(root)
    return dtdr, ddtdr


def _tp(bounce: Callable, tls: Array, maxr: float) -> "tuple[Array, Array]":
    """``tp2 = phi'(r)^2`` and ``tpp = phi''(r)`` at the path points (WL 248-250)."""
    dtdr, ddtdr = dbdr(bounce, tls, maxr)
    return dtdr * dtdr, ddtdr


# ------------------------------------------------------------------- forces


def _path_force(points: Array, dtdr2: Array, gv: Array, gz: Array, zs: Array) -> "tuple[Array, float]":
    """Force on every path point from the gradients of V and Z there (WL 931-959).

    Shared body of ``force`` (WL 928-961) and ``nforce`` (WL 968-1020).
    """
    dphis = points[1:] - points[:-1]                                                 # WL 931
    dts = np.sqrt(np.sum(dphis * dphis, axis=1))                                     # WL 933
    dphidt = dphis / dts[:, None]                                                    # WL 934
    adphidt = (np.vstack([dphidt, dphidt[-1:]]) + np.vstack([dphidt[:1], dphidt])) / 2.0   # WL 938
    ddphis = adphidt[1:] - adphidt[:-1]                                              # WL 941
    ddphidt = ddphis / dts[:, None]                                                  # WL 942
    addphidt = (np.vstack([ddphidt, ddphidt[-1:]]) + np.vstack([ddphidt[:1], ddphidt])) / 2.0   # WL 946
    gvmax = float(np.max(np.abs(gv)))                                                # WL 953
    fg = dtdr2[:, None] * gz / zs[:, None] / 2.0 - zs[:, None] * gv                  # WL 955
    fng = fg - np.sum(fg * adphidt, axis=1)[:, None] * adphidt                       # WL 958
    fn = addphidt * dtdr2[:, None] + fng                                             # WL 959
    return fn, gvmax


def force(points, dtdr2, ddtdr, z: Callable, dvdf: Callable, dzdf: Callable) -> "tuple[Array, float]":
    """Force on the path points, gradients of V and Z given as functions (WL 928-961).

    Args:
        points: Path, shape ``(npoints, nfields)``.
        dtdr2: ``phi'(r)^2`` of the reduced 1-D bounce at every point.
        ddtdr: ``phi''(r)`` there; accepted as in the original, not used.
        z: ``Z(point) -> float``.
        dvdf, dzdf: Gradient of V, resp. Z, at a point.

    Returns:
        ``(fn, gvmax)``: the force (``gvmax`` is the largest ``|grad V|``
        component on the path).
    """
    points = _as_points(points)
    gv = np.array([np.asarray(dvdf(point), dtype=float) for point in points])       # WL 949
    zs = batch_values(z, points)                                                     # WL 950
    gz = np.array([np.asarray(dzdf(point), dtype=float) for point in points])       # WL 952
    return _path_force(points, np.asarray(dtdr2, dtype=float), gv, gz, zs)


def fd_point_gradients(func: Callable, points: Array, dov: float) -> Array:
    """Finite-difference gradients of a scalar function at the path points (WL 986-1011).

    Central differences per component with the step ``deltaphi = dov / n``.
    """
    points = _as_points(points)
    deltaphi = dov / points.shape[0]                                                 # WL 986
    centre = batch_values(func, points)                                              # WL 995
    gradient = np.empty(points.shape)
    shift = np.zeros(points.shape[1])
    for i in range(points.shape[1]):
        shift[i] = deltaphi
        right = (batch_values(func, points + shift) - centre) / deltaphi             # WL 997-999
        left = (centre - batch_values(func, points - shift)) / deltaphi              # WL 998-1000
        gradient[:, i] = (right + left) / 2.0                                        # WL 1001
        shift[i] = 0.0
    return gradient


def nforce(points, dtdr2, ddtdr, v: Callable, z: Callable, dov: float) -> "tuple[Array, float]":
    """:func:`force` with finite-difference gradients of step ``dov / n`` (WL 968-1020).

    Args:
        points: Path, shape ``(npoints, nfields)``.
        dtdr2: ``phi'(r)^2`` of the reduced 1-D bounce at every point.
        ddtdr: ``phi''(r)`` there; accepted as in the original, not used.
        v, z: ``V(point)``, ``Z(point)``.
        dov: Distance between the vacua; sets the finite-difference step.
    """
    points = _as_points(points)
    gv = fd_point_gradients(v, points, dov)                                          # WL 993-1001
    zs = batch_values(z, points)                                                     # WL 1005
    gz = fd_point_gradients(z, points, dov)                                          # WL 1003-1011
    return _path_force(points, np.asarray(dtdr2, dtype=float), gv, gz, zs)


# -------------------------------------------------------------------- steps


def step(points, dtdr2, ddtdr, instepsize: float, eval_force: Force) -> "tuple[Array, float, float]":
    """Move the path points by one midpoint predictor-corrector step (WL 1027-1045, nstep WL 1052-1066).

    The step is halved until the force changes by less than 10% of its maximum
    or the step reaches ``1e-6``.

    Args:
        points: Path, shape ``(npoints, nfields)``.
        dtdr2, ddtdr: Passed on to ``eval_force``.
        instepsize: Step size to start with.
        eval_force: ``eval_force(points, dtdr2, ddtdr) -> (fn, gvmax)``.

    Returns:
        ``(nextpoints, stepsize, fratio)``: the moved points, the step size
        that was used and ``max |fn| / gvmax`` before the move.
    """
    minstep = 1e-6
    stepsize = instepsize
    f1, gvmax = eval_force(points, dtdr2, ddtdr)
    fmax = float(np.max(np.abs(f1)))
    with np.errstate(divide="ignore", invalid="ignore"):   # WL: x/0 gives Infinity or Indeterminate
        fratio = float(np.float64(fmax) / np.float64(gvmax))
    while True:
        points2 = points + f1 * stepsize * 0.5
        f2 = eval_force(points2, dtdr2, ddtdr)[0]
        if stepsize <= minstep:
            stepsize = minstep
            break
        dfmax = float(np.max(np.abs(f2 - f1)))
        if dfmax < fmax * 0.1:
            break
        stepsize *= 0.5
    nextpoints = points2 + f2 * stepsize * 0.5
    return nextpoints, stepsize, fratio


def defom(points, dtdr2, ddtdr, eval_force: Force, eval_grad_V: Callable[[Array], Array], dov: float) -> "tuple[Array, bool]":
    """Relax the path until the force perpendicular to it is small (WL 1073-1101, ndefom WL 1108-1146).

    At most 501 steps while ``fratio >= 0.02``; the step starts at
    ``0.1 * dov / max |grad V| / n`` and grows by 1.5 per step.

    Args:
        points: Path, shape ``(npoints, nfields)``.
        dtdr2, ddtdr: Passed on to ``eval_force``.
        eval_force: ``eval_force(points, dtdr2, ddtdr) -> (fn, gvmax)``: bound
            :func:`force` or :func:`nforce`.
        eval_grad_V: ``eval_grad_V(points) -> (npoints, nfields)``: gradient of
            V at the points.
        dov: Distance between the vacua.  WL 1076 takes ``|last - first|`` of
            the current points in ``defom`` and the original distance in ``ndefom``.

    Returns:
        ``(points, stay)``: the relaxed points and ``stay`` = True when at
        most one step was needed (WL 1097: ``k = 1``).
    """
    points = _as_points(points)
    n = points.shape[0]
    gv = eval_grad_V(points)                                                         # WL 1078
    gvm = float(np.max(np.sqrt(np.sum(gv * gv, axis=1))))                            # WL 980-981
    if not gvm > 0.0:
        raise ValueError("The gradient of V vanishes on the path, so the deformation step size is undefined.")
    stepsize = 0.1 * dov / gvm / n                                                   # WL 1082
    pts, j, fratio = points, 0, 1.0
    while j <= 500 and fratio >= 0.02:                                               # WL 1088
        j += 1
        pts, stepsize, fratio = step(pts, dtdr2, ddtdr, stepsize, eval_force)
        stepsize *= 1.5                                                              # WL 1093
    if not np.all(np.isfinite(pts)):
        raise ValueError("The path deformation produced non-finite points.")
    return pts, j <= 1                                                               # WL 1097


# ------------------------------------------------------------ the T2 driver


def _path_potentials(points: Array, V: Callable, Z: Callable) -> "tuple[Array, Callable, Callable]":
    """Arc lengths and the splines of V and Z along a path (WL 272-281)."""
    tls = arc_lengths(points)
    vt = make_spline(tls, batch_values(V, points))
    zt = make_spline(tls, batch_values(Z, points))
    return tls, vt, zt


def _radius_spline(path: Array, tls: Array, result: BounceResult) -> VectorSpline:
    """Path point as a function of the radius on ``i * r_max / 100``, i = 0..100 (WL 321-325)."""
    sp = VectorSpline(tls, path)
    rs = np.arange(101) * float(result.r_max) / 100.0
    ts = np.array([float(result.bounce(r)) for r in rs])
    return VectorSpline(rs, sp(ts))


def tunneling_multi_field(V: Callable, Z: Callable, vacuum1, vacuum2, *, solver: Callable | None = None,
                          dimension: int = 4, times_to_find: int = 50, times_to_deform: int = 20,
                          relative_accuracy: float = 0.01, step_scale: float = 1.0, points_number: int = 100,
                          barrier: float | None = None, numerical: bool = False, grad_V: Callable | None = None,
                          grad_Z: Callable | None = None, verbose: bool = False,
                          on_progress: Callable | None = None) -> BounceResult:
    """Bounce and Euclidean action of several fields with one shared renormalization factor.

    Port of ``T2`` (WL 205-361).  With ``numerical=True`` the gradients of V and
    Z on the path are taken by the finite differences of ``nT2`` / ``nforce``
    (WL 368-459, 968-1020) instead of supplied functions or accurate ones; the
    rest is the same, so the extra test described below runs in both modes
    (WL ``nT2`` itself has no such block).

    The vacua are ordered by potential value (the higher one is the false
    vacuum, WL 216).  The path starts as the straight line between them,
    truncated at ten times the barrier distance when the barrier lies very
    close to the false vacuum (WL 223).  The potential restricted to the path
    gives a 1-D problem in the arc length; its bounce supplies the force
    perpendicular to the path (WL 255-294).  Up to ``times_to_deform``
    deformations are made, stopping when the relaxation of the path needed at
    most one step in two consecutive deformations.

    As in WL 296-350 ("extra test"), the returned action is the one of a last
    1-D solve on the final path shifted by the displacement of the *second*
    deformation, while the returned ``bounce`` follows the final path itself
    and is defined on ``[0, r_max]`` of its solve.  The un-shifted action and
    the radius of the shifted solve are in ``diagnostics``.  This needs at
    least two deformations, hence ``times_to_deform >= 2``.

    Args:
        V: ``V(point) -> float`` for a length-n vector.
        Z: ``Z(point) -> float``.
        vacuum1, vacuum2: The vacua, length-n sequences.
        solver: Solver of the 1-D problem along the path:
            ``solver(V1, Z1, true_vacuum, false_vacuum, *, dimension, times_to_find,
            relative_accuracy, step_scale, barrier, supercooling, verbose, on_progress) -> BounceResult``
            with ``V1``, ``Z1`` splines of the arc length, ``true_vacuum`` the
            path length and ``false_vacuum = 0``.  None: the single-field solver.
        dimension: Dimension D of spacetime.
        times_to_find: Maximum shooting steps of every 1-D solve.
        times_to_deform: Maximum number of path deformations (at least 2).
        relative_accuracy: Requested accuracy of every 1-D bounce.
        step_scale: Multiplier of the integration step of every 1-D solve.
        points_number: Number of path intervals, i.e. ``points_number + 1`` points.
        barrier: Barrier position along the path (in arc length), passed to
            every 1-D solve; None finds it automatically.
        numerical: Take the gradients of V and Z by finite differences with
            the step ``distance / points_number`` as WL ``nT2`` does.
        grad_V, grad_Z: Analytical gradients ``point -> array``; None uses
            accurate central differences (ignored with ``numerical=True``).
        verbose: Print progress information.
        on_progress: Optional callback ``on_progress(stage, info)``.

    Returns:
        ``BounceResult`` whose ``bounce`` maps the radius to the point of the
        path, shape ``(nfields,)``.  Diagnostics: ``path_points``, the final
        path; ``path_arc_lengths``; ``deformations``; ``path_converged`` (the
        loop ended because the path stopped moving); ``action_converged`` (the
        1-D solve reached the accuracy at the last deformation);
        ``always_converged`` (at every intermediate path);
        ``extra_test_converged`` (both solves of the extra test);
        ``barrier_1d`` and ``truncated`` (initial line); ``action_unshifted``
        and ``r_max_shifted`` (the two solves of the extra test).

    Raises:
        ValueError: Inconsistent vacua, ``times_to_deform < 2`` or
            ``points_number < 4``.
    """
    vac1, vac2 = _as_vector(vacuum1, "vacuum1"), _as_vector(vacuum2, "vacuum2")
    if vac1.size != vac2.size:
        raise ValueError("Number of fields has to be same as dimension of vacuums.")
    if not isinstance(times_to_deform, (int, np.integer)) or times_to_deform < 2:
        raise ValueError(
            "times_to_deform must be an integer of at least 2: the action is evaluated on the path shifted by "
            "the displacement of the second deformation (WL 319).")
    if not isinstance(points_number, (int, np.integer)) or points_number < 4:
        raise ValueError("points_number must be an integer of at least 4: the path is represented by a cubic spline.")
    if solver is None:
        from .single_field import solve_single_field  # lazy: avoids a circular import

        solver = solve_single_field

    # WL 216-223: order the vacua, straight line of arc length t, truncation.
    values = (float(V(vac1)), float(V(vac2)))
    if not all(np.isfinite(values)):
        raise ValueError("V is not finite at the vacua")
    if values[0] == values[1]:
        raise ValueError("The two vacua have the same potential value")
    false_vacuum, true_vacuum = (vac1, vac2) if values[0] > values[1] else (vac2, vac1)
    dov = float(np.linalg.norm(vac1 - vac2))
    if not dov > 0.0:
        raise ValueError("The two vacua coincide.")

    def line(t: float) -> Array:
        return false_vacuum + (true_vacuum - false_vacuum) / dov * t

    barrier1d, _ = maximize_scalar(lambda t: float(V(line(t))), 0.0, dov)
    truncated = dov > 10.0 * barrier1d
    if truncated:
        true_vacuum = line(10.0 * barrier1d)
        dov = 10.0 * barrier1d

    def solve_along(vt: Callable, zt: Callable, true_vacuum_value: float) -> BounceResult | None:
        """1-D problem in the arc length (WL 230-233, 283-286).

        Path deformation can move the endpoints so that the reduced potential
        flattens or reverses; WL tolerates that and limps on with whatever the
        intermediate solve produced, so a degenerate reduced problem is
        reported as a warning and ``None`` instead of an exception.
        """
        end = float(true_vacuum_value)
        first, second = (end, 0.0) if float(vt(end)) <= float(vt(0.0)) else (0.0, end)
        try:
            return solver(vt, zt, first, second, dimension=dimension,
                          times_to_find=times_to_find, relative_accuracy=relative_accuracy,
                          step_scale=step_scale, barrier=barrier, supercooling=None,
                          verbose=verbose, on_progress=on_progress)
        except (ValueError, RuntimeError, OverflowError) as error:
            warnings.warn(f"reduced 1-D solve failed ({error}); keeping the previous path",
                          RuntimeWarning, stacklevel=2)
            return None

    result = solve_along(lambda t: float(V(line(t))), lambda t: float(Z(line(t))), dov)
    if result is None:
        raise ValueError("the 1-D problem along the straight line between the vacua "
                         "is degenerate; check the vacua and the barrier")

    # WL 237-250: equidistant points on the line, arc lengths, dphi/dr and d²phi/dr².
    n = int(points_number)
    path_points = false_vacuum + np.arange(n + 1)[:, None] / n * (true_vacuum - false_vacuum)
    tls = arc_lengths(path_points)
    tp2, tpp = _tp(result.bounce, tls, result.r_max)

    if numerical:
        def eval_force(pts, dtdr2, ddtdr):
            return nforce(pts, dtdr2, ddtdr, V, Z, dov)

        def eval_grad_V(pts):
            return fd_point_gradients(V, pts, dov)

        def path_dov(pts):
            return dov
    else:
        grad_v = grad_V if grad_V is not None else fd_gradient(V)                       # WL 227
        grad_z = grad_Z if grad_Z is not None else fd_gradient(Z)                       # WL 228

        def eval_force(pts, dtdr2, ddtdr):
            return force(pts, dtdr2, ddtdr, Z, grad_v, grad_z)

        def eval_grad_V(pts):
            return np.array([np.asarray(grad_v(point), dtype=float) for point in pts])

        def path_dov(pts):
            return float(np.linalg.norm(pts[-1] - pts[0]))                               # WL 1076

    # WL 255-294: deform the path, re-spline V and Z, re-solve the 1-D problem.
    q = 0
    staynumber = 0
    always_converged = True
    last_convergence = bool(result.converged)
    displacements: "list[Array]" = []
    while q < times_to_deform:
        q += 1
        last_convergence = bool(result.converged)
        always_converged = always_converged and last_convergence
        new_points, stay = defom(path_points, tp2, tpp, eval_force, eval_grad_V, path_dov(path_points))
        displacements.append(new_points - path_points)
        staynumber = staynumber + 1 if stay else 0
        report(on_progress, verbose, "multi_field_deform", iteration=q, stay=stay,
               action=result.action, converged=last_convergence)
        if staynumber >= 2 or q >= times_to_deform:
            break
        tls, vt, zt = _path_potentials(new_points, V, Z)
        step_result = solve_along(vt, zt, tls[-1])
        if step_result is None:
            # WL limps on: the deformed path is accepted and the deformation
            # continues with the stale bounce of the last successful solve,
            # so the path can relax into the valley and recover.
            path_points = new_points
            continue
        result = step_result
        tp2, tpp = _tp(result.bounce, tls, result.r_max)
        path_points = new_points
    path_converged = staynumber >= 2

    # WL 296-318 (*extra test*): solve on the latest deformed path.
    final_tls, vt, zt = _path_potentials(new_points, V, Z)
    result_unshifted = result
    step_unshifted = solve_along(vt, zt, final_tls[-1])
    if step_unshifted is not None:
        result_unshifted = step_unshifted
    shifted_points = new_points + (displacements[1] if len(displacements) >= 2 else 0.0)  # WL 319
    fr = _radius_spline(new_points, final_tls, result_unshifted)                          # WL 321-325
    tls, vt, zt = _path_potentials(shifted_points, V, Z)                                 # WL 327-336
    step_shifted = solve_along(vt, zt, tls[-1])                                          # WL 338-341
    if step_shifted is not None:
        result = step_shifted

    # WL 351-359: warnings of the original, as RuntimeWarnings.
    if q >= times_to_deform:
        warnings.warn("Path deformation can not complete in given times. The result may be incorrect.",
                      RuntimeWarning, stacklevel=2)
    if not last_convergence:
        warnings.warn("Reach max steps in 1d tunneling. The result may be incorrect. ",
                      RuntimeWarning, stacklevel=2)
    elif not always_converged:
        warnings.warn("Reach accuracy in final step, but did not in some intermediate path.",
                      RuntimeWarning, stacklevel=2)
    extra_test_converged = bool(result_unshifted.converged) and bool(result.converged)
    if not extra_test_converged:
        warnings.warn("The 1-D solve giving the final action did not reach the requested accuracy. "
                      "The result may be incorrect.", RuntimeWarning, stacklevel=2)

    report(on_progress, verbose, "multi_field_done", deformations=q, path_converged=path_converged,
           action=result.action)
    diagnostics = {
        "path_points": new_points,
        "path_arc_lengths": final_tls,
        "deformations": q,
        "path_converged": path_converged,
        "action_converged": last_convergence,
        "always_converged": always_converged,
        "extra_test_converged": extra_test_converged,
        "barrier_1d": barrier1d,
        "truncated": truncated,
        "action_unshifted": float(result_unshifted.action),
        "r_max_shifted": float(result.r_max),
    }
    return BounceResult(bounce=fr, r_max=float(result_unshifted.r_max), action=float(result.action),
                        converged=path_converged and last_convergence and extra_test_converged,
                        diagnostics=diagnostics)
