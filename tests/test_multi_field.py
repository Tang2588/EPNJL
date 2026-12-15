"""Tests of ``vacuumtunneling.multi_field``.

Run directly (``python tests/test_multi_field.py``); every ``test_*`` function
returns a short message with the key numbers.
"""
from __future__ import annotations

import math
import sys
import time
import traceback
import unittest
import warnings

import numpy as np
from scipy.interpolate import CubicSpline

from vacuumtunneling import multi_field as mf
from vacuumtunneling.common import BounceResult

SOLVER_OPTIONS = ("dimension", "times_to_find", "relative_accuracy", "step_scale",
                  "barrier", "supercooling", "verbose", "on_progress")


# ------------------------------------------------------------------ helpers


def _straight_path(start, direction, count: int = 25, spacing: float = 0.1):
    """Equidistant points on a straight line and the unit tangent along it."""
    tangent = np.asarray(direction, dtype=float)
    tangent = tangent / np.linalg.norm(tangent)
    points = np.asarray(start, dtype=float) + np.arange(count)[:, None] * spacing * tangent
    return points, tangent


class raises:
    """Minimal ``raises`` context manager (pytest is not installed)."""

    def __init__(self, exception_type):
        self.exception_type = exception_type
        self.value: Exception | None = None

    def __enter__(self):
        return self

    def __exit__(self, kind, value, trace):
        if kind is None:
            raise AssertionError(f"{self.exception_type.__name__} was not raised")
        if not issubclass(kind, self.exception_type):
            return False
        self.value = value
        return True


def _quadratics():
    """Quadratic V and Z with their exact gradients (central differences are exact for them)."""

    def V(point):
        x, y = point
        return 0.5 * (1.3 * x * x + 0.7 * y * y) + 0.2 * x * y

    def Z(point):
        x, y = point
        return 1.0 + 0.1 * x - 0.05 * y + 0.02 * x * y

    def grad_V(point):
        x, y = point
        return np.array([1.3 * x + 0.2 * y, 0.7 * y + 0.2 * x])

    def grad_Z(point):
        x, y = point
        return np.array([0.1 + 0.02 * y, -0.05 + 0.02 * x])

    return V, Z, grad_V, grad_Z


class _FakeSolver:
    """Deterministic 1-D solver standing in through the public ``solver`` argument.

    The bounce is a fixed quartic profile from ``true_vacuum`` to 0, the action
    the integral of the 1-D potential, so that every call is recognisable.
    """

    def __init__(self, converged: bool = True):
        self.converged = converged
        self.calls: list[dict] = []

    def __call__(self, V1, Z1, true_vacuum, false_vacuum, **options):
        assert set(options) == set(SOLVER_OPTIONS), sorted(options)
        assert false_vacuum == 0.0
        radius = 0.1 * math.sqrt(float(true_vacuum))
        r = np.linspace(0.0, radius, 400)
        profile = CubicSpline(r, float(true_vacuum) * (1.0 - (r / radius) ** 2) ** 2)
        values = [float(V1(x)) for x in r]  # V1 is a scalar callable of the arc length
        self.calls.append(dict(V1=V1, Z1=Z1, true_vacuum=float(true_vacuum), r_max=radius,
                               action=float(np.trapezoid(values, r)), options=options))
        return BounceResult(bounce=profile, r_max=radius, action=self.calls[-1]["action"],
                            converged=self.converged)


def _readme_example():
    """README two-field example with Z = 1.

    As in the README (``fv2`` from the start ``{0, 10}``, ``tv2`` from ``{22.4, 0}``):
    (sqrt(500), 0) has V = -25000 and is the true vacuum, (0, 10) has V = -3000
    and is the false vacuum.
    """

    def V(point):
        h, s = point
        return 0.1 * h ** 4 - 100.0 * h ** 2 + 0.3 * s ** 4 - 60.0 * s ** 2 + 3.0 * h ** 2 * s ** 2

    true_vacuum, false_vacuum = np.array([math.sqrt(500.0), 0.0]), np.array([0.0, 10.0])
    return V, (lambda point: 1.0), true_vacuum, false_vacuum


def _single_field_solver():
    """The real 1-D solver; skips the test while that module does not exist yet."""
    for attempt in range(4):
        try:
            from vacuumtunneling.single_field import solve_single_field
            return solve_single_field
        except ImportError as error:
            if attempt == 3:
                raise unittest.SkipTest(f"vacuumtunneling.single_field is not available: {error}")
            print(f"  single_field not importable yet ({error}); waiting 120 s ...", flush=True)
            time.sleep(120)


# ----------------------------------------------------- forces, step, defom


def test_force_straight_path():
    """On a straight path the force is the part of fg perpendicular to the path (WL 928-961)."""
    points, tangent = _straight_path([0.3, -0.2], [3.0, 1.0])
    normal = np.array([-tangent[1], tangent[0]])
    count = len(points)
    tp2, tpp = np.linspace(0.0, 0.8, count), -np.linspace(0.0, 0.5, count)
    V, Z, grad_V, grad_Z = _quadratics()
    fn, gvmax = mf.force(points, tp2, tpp, Z, grad_V, grad_Z)

    # Independent reference: explicit loop, projection on the unit normal.
    expected, expected_gvmax = np.zeros_like(points), 0.0
    for i, point in enumerate(points):
        g = grad_V(point)
        expected_gvmax = max(expected_gvmax, abs(g[0]), abs(g[1]))
        f = tp2[i] * grad_Z(point) / (2.0 * Z(point)) - Z(point) * g
        expected[i] = np.dot(f, normal) * normal
    scale = float(np.max(np.abs(expected)))
    error = float(np.max(np.abs(fn - expected))) / scale
    assert error < 1e-12, error
    assert abs(gvmax - expected_gvmax) < 1e-14
    assert float(np.max(np.abs(fn @ tangent))) < 1e-12 * scale, "force along the path"

    # Z = 1: the force is minus the perpendicular part of grad V.
    fn_unit, _ = mf.force(points, tp2, tpp, lambda point: 1.0, grad_V, lambda point: np.zeros(2))
    gv = np.array([grad_V(point) for point in points])
    assert np.allclose(fn_unit, -(gv - (gv @ tangent)[:, None] * tangent), rtol=1e-12, atol=1e-13)
    return f"max|force|={scale:.6g}, relative error={error:.2e}, gvmax={gvmax:.6g}"


def test_nforce_finite_differences():
    """nforce reproduces force for quadratics; its step is dov / npoints (WL 968-1020)."""
    points, _ = _straight_path([0.3, -0.2], [3.0, 1.0])
    tp2, tpp = np.linspace(0.0, 0.8, len(points)), np.zeros(len(points))
    V, Z, grad_V, grad_Z = _quadratics()
    fn, gvmax = mf.nforce(points, tp2, tpp, V, Z, dov=2.5)
    fn_ref, gvmax_ref = mf.force(points, tp2, tpp, Z, grad_V, grad_Z)
    error = float(np.max(np.abs(fn - fn_ref))) / float(np.max(np.abs(fn_ref)))
    assert error < 1e-10, error
    assert abs(gvmax - gvmax_ref) < 1e-11 * gvmax_ref

    # x^3: the central difference with step delta gives 3x^2 + delta^2 exactly.
    dov = 2.5
    delta = dov / len(points)
    gradient = mf.fd_point_gradients(lambda point: point[0] ** 3, points, dov)
    assert np.allclose(gradient[:, 0] - 3.0 * points[:, 0] ** 2, delta ** 2, rtol=1e-9, atol=1e-18)
    assert np.all(gradient[:, 1] == 0.0)
    return f"nforce/force relative error={error:.2e}, deltaphi={delta:.4g}"


def test_step_reduces_residual():
    """One midpoint step moves the path towards smaller perpendicular force (WL 1027-1045)."""
    points, _ = _straight_path([-1.0, 0.3], [1.0, 0.0], count=21)
    tp2, tpp = np.full(len(points), 0.3), np.zeros(len(points))

    def V(point):
        x, y = point
        return 0.5 * (x * x + 4.0 * y * y)

    def grad_V(point):
        x, y = point
        return np.array([x, 4.0 * y])

    eval_force = _unit_z_force(grad_V)
    before = float(np.max(np.abs(eval_force(points, tp2, tpp)[0])))
    assert abs(before - 1.2) < 1e-14

    # Force (0, -4y): with step s the height becomes y (1 - 2s)^2.
    new_points, stepsize, fratio = mf.step(points, tp2, tpp, 0.01, eval_force)
    after = float(np.max(np.abs(eval_force(new_points, tp2, tpp)[0])))
    assert stepsize == 0.01 and abs(fratio - 1.0) < 1e-14
    assert np.allclose(new_points[:, 1], 0.3 * 0.98 ** 2, rtol=0, atol=1e-15)
    assert np.array_equal(new_points[:, 0], points[:, 0])
    assert abs(after - 1.2 * 0.98 ** 2) < 1e-14 and after < before

    # A large step is halved until the force changes by less than 10%: 0.5 -> 0.03125.
    _, stepsize, _ = mf.step(points, tp2, tpp, 0.5, eval_force)
    assert stepsize == 0.03125, stepsize
    # At or below the minimum step the step is pinned to 1e-6.
    pinned, stepsize, _ = mf.step(points, tp2, tpp, 1e-7, eval_force)
    assert stepsize == 1e-6 and np.allclose(pinned[:, 1], 0.3 * (1.0 - 2e-6) ** 2, atol=1e-17)
    return f"residual {before:.6g} -> {after:.6g}, halved step 0.03125, min step 1e-6"


def test_dbdr_known_spline():
    """dbdr gives phi'(r), phi''(r) at the radii where phi(r) = ts (WL 912-921)."""
    length, radius = 4.0, 2.0
    r = np.linspace(0.0, radius, 401)
    ts = np.linspace(0.0, length, 21)

    decreasing = CubicSpline(r, length - r * r)  # phi = 4 - r^2 from the true vacuum to the false one
    dtdr, ddtdr = mf.dbdr(decreasing, ts, radius)
    roots = np.sqrt(length - ts)
    assert dtdr.shape == ts.shape and ddtdr.shape == ts.shape
    assert np.allclose(dtdr, -2.0 * roots, rtol=0, atol=1e-8)
    assert np.allclose(ddtdr, -2.0, rtol=0, atol=1e-8)

    increasing = CubicSpline(r, r * r)  # the opposite orientation
    dtdr, ddtdr = mf.dbdr(increasing, ts, radius)
    assert np.allclose(dtdr, 2.0 * np.sqrt(ts), rtol=0, atol=1e-8)
    assert np.allclose(ddtdr, 2.0, rtol=0, atol=1e-8)

    # Values outside the range of the bounce give (0, 0).
    dtdr, ddtdr = mf.dbdr(decreasing, [-0.5, 4.5, length + 1e-9], radius)
    assert np.all(dtdr == 0.0) and np.all(ddtdr == 0.0)
    with raises(ValueError):
        mf.dbdr(decreasing, ts, 0.0)
    return "phi=4-r^2 recovered to <1e-8 on 21 arc lengths, out-of-range -> (0, 0)"


def _unit_z_force(grad_V):
    """``force`` with Z = 1 in the form ``step`` and ``defom`` expect."""
    zero = lambda point: np.zeros(2)
    return lambda pts, dtdr2, ddtdr: mf.force(pts, dtdr2, ddtdr, lambda point: 1.0, grad_V, zero)


def test_defom_stay_flag():
    """defom stays when the force vanishes and otherwise relaxes below the 2% level (WL 1073-1101)."""
    tpp = np.zeros(25)

    # Linear potential along the path: grad V is parallel to it, the force is exactly zero.
    points, _ = _straight_path([0.0, 0.5], [1.0, 0.0])
    constant = lambda point: np.array([2.0, 0.0])
    eval_force = _unit_z_force(constant)
    eval_grad = lambda pts: np.array([constant(point) for point in pts])
    new_points, stay = mf.defom(points, np.linspace(0.0, 1.0, 25), tpp, eval_force, eval_grad, dov=2.4)
    assert stay is True and np.array_equal(new_points, points)

    # A path above the valley of V = (x^2 + 4 y^2)/2 needs many steps.
    points, _ = _straight_path([-1.0, 0.3], [1.0, 0.0], count=21)
    tp2 = np.linspace(0.0, 1.0, len(points))

    def grad_V(point):
        x, y = point
        return np.array([x, 4.0 * y])

    eval_force = _unit_z_force(grad_V)
    eval_grad = lambda pts: np.array([grad_V(point) for point in pts])
    new_points, stay = mf.defom(points, tp2, tpp[: len(points)], eval_force, eval_grad, dov=2.0)
    fn, gvmax = eval_force(new_points, tp2, tpp[: len(points)])
    fratio = float(np.max(np.abs(fn))) / gvmax
    assert stay is False and fratio < 0.02
    assert float(np.max(np.abs(new_points[:, 1]))) < 0.3
    assert np.array_equal(new_points[:, 0], points[:, 0])

    # A vanishing gradient leaves the step size undefined: clear error instead of NaN.
    with raises(ValueError):
        mf.defom(points, tp2, tpp[: len(points)], eval_force, lambda pts: np.zeros((len(pts), 2)), dov=2.0)
    return f"stay on a force-free path; valley path relaxed to fratio={fratio:.2e}"


# --------------------------------------------------- driver (fake solver)


def test_driver_plumbing():
    """Vacuum ordering, pass-through options, re-splining and the extra test (WL 205-361)."""
    V, Z, true_vacuum, false_vacuum = _readme_example()
    assert V(true_vacuum) == -25000.0 and V(false_vacuum) == -3000.0

    solver = _FakeSolver()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # fully converged: no warning allowed
        result = mf.tunneling_multi_field(V, Z, true_vacuum, false_vacuum, solver=solver,
                                          points_number=12, times_to_deform=4)
    info = result.diagnostics
    assert isinstance(result.bounce, mf.VectorSpline)
    # Initial solve + (q - 1) re-solves (the last iteration breaks first) + 2 of the extra test.
    assert len(solver.calls) == info["deformations"] + 2
    assert solver.calls[-1]["options"] == dict(dimension=4, times_to_find=50, relative_accuracy=0.01,
                                               step_scale=1.0, barrier=None, supercooling=None,
                                               verbose=False, on_progress=None)
    # The action is the one of the shifted path, the bounce that of the final path.
    assert result.action == solver.calls[-1]["action"]
    assert result.r_max == solver.calls[-2]["r_max"]
    assert info["action_unshifted"] == solver.calls[-2]["action"]
    assert info["r_max_shifted"] == solver.calls[-1]["r_max"]
    assert info["path_points"].shape == (13, 2) and info["path_arc_lengths"].shape == (13,)
    assert info["path_converged"] is True and info["deformations"] >= 2
    assert info["action_converged"] is True and info["always_converged"] is True
    assert info["extra_test_converged"] is True and result.converged is True
    assert info["truncated"] is False and 0.0 < info["barrier_1d"] < math.hypot(*false_vacuum - true_vacuum)

    # Bounce ends: true vacuum at r = 0, false vacuum at r_max (the fake profile is exact);
    # the path itself runs from the false vacuum (index 0) to the true vacuum (index -1).
    assert np.allclose(result.bounce(0.0), info["path_points"][-1], rtol=0, atol=1e-12)
    assert np.allclose(result.bounce(result.r_max), info["path_points"][0], rtol=0, atol=1e-12)
    assert np.allclose(result.bounce(0.0), true_vacuum, rtol=0, atol=1e-8)
    assert np.allclose(result.bounce(result.r_max), false_vacuum, rtol=0, atol=1e-8)
    assert result.bounce(0.3 * result.r_max).shape == (2,)

    # V is re-splined along the final path: V1(tls[k]) = V(path_points[k]) (WL 278-281).
    V1 = solver.calls[-2]["V1"]
    assert np.allclose(V1(info["path_arc_lengths"]), [V(point) for point in info["path_points"]],
                       rtol=1e-12, atol=1e-9)
    assert solver.calls[-2]["true_vacuum"] == info["path_arc_lengths"][-1]
    assert solver.calls[0]["true_vacuum"] == math.hypot(*false_vacuum - true_vacuum)

    # The order of the arguments does not matter: the vacua are ordered by V.
    reversed_solver = _FakeSolver()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mirrored = mf.tunneling_multi_field(V, Z, false_vacuum, true_vacuum, solver=reversed_solver,
                                            points_number=12, times_to_deform=4)
    assert mirrored.action == result.action and mirrored.r_max == result.r_max

    # Options reach the 1-D solver.
    custom = _FakeSolver()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mf.tunneling_multi_field(V, Z, true_vacuum, false_vacuum, solver=custom, points_number=12,
                                 times_to_deform=4, dimension=3, times_to_find=7, relative_accuracy=0.05,
                                 step_scale=2.0, barrier=5.0)
    assert all(call["options"]["dimension"] == 3 and call["options"]["times_to_find"] == 7 for call in custom.calls)
    assert all(call["options"]["relative_accuracy"] == 0.05 and call["options"]["step_scale"] == 2.0
               for call in custom.calls)
    assert all(call["options"]["barrier"] == 5.0 for call in custom.calls)
    return (f"deformations={info['deformations']}, solver calls={len(solver.calls)}, "
            f"action={result.action:.6g}, unshifted={info['action_unshifted']:.6g}, r_max={result.r_max:.4g}")


def test_driver_truncation_and_warnings():
    """Truncation at ten times the barrier distance (WL 223) and the warnings (WL 351-359)."""

    def V(point):
        # f' = 12 x (x - 1) (x - 12): false vacuum at x = 0, barrier at x = 1, well at x = 12.
        x, y = point
        return 3.0 * x ** 4 - 52.0 * x ** 3 + 72.0 * x ** 2 + y * y

    Z = lambda point: 1.0
    solver = _FakeSolver()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = mf.tunneling_multi_field(V, Z, [12.0, 0.0], [0.0, 0.0], solver=solver, points_number=12)
    info = result.diagnostics
    assert info["truncated"] is True and abs(info["barrier_1d"] - 1.0) < 1e-6
    assert abs(solver.calls[0]["true_vacuum"] - 10.0) < 1e-9, solver.calls[0]["true_vacuum"]
    assert np.allclose(info["path_points"][-1], [10.0, 0.0]) and np.allclose(info["path_points"][0], [0.0, 0.0])
    assert info["deformations"] == 2 and info["path_converged"] is True   # grad V is parallel to the path
    assert len(solver.calls) == 4 and result.converged is True

    # Not converged 1-D solves: warning, converged False.
    V2, Z2, true_vacuum, false_vacuum = _readme_example()
    failing = _FakeSolver(converged=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = mf.tunneling_multi_field(V2, Z2, true_vacuum, false_vacuum, solver=failing,
                                          points_number=12, times_to_deform=3)
    messages = [str(entry.message) for entry in caught]
    assert result.converged is False
    assert any(message.startswith("Reach max steps in 1d tunneling") for message in messages), messages
    assert result.diagnostics["action_converged"] is False and result.diagnostics["always_converged"] is False

    # Deformation budget exhausted: warning.
    late = _FakeSolver()

    def solving_late(V1, Z1, true_vacuum, false_vacuum, **options):
        answer = late(V1, Z1, true_vacuum, false_vacuum, **options)
        answer.converged = len(late.calls) > 1   # only the first (straight-line) solve fails
        return answer

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = mf.tunneling_multi_field(V2, Z2, true_vacuum, false_vacuum, solver=solving_late,
                                          points_number=12, times_to_deform=2)
    messages = [str(entry.message) for entry in caught]
    assert result.diagnostics["deformations"] == 2
    assert any(message.startswith("Path deformation can not complete") for message in messages), messages
    assert any(message.startswith("Reach accuracy in final step, but did not") for message in messages), messages
    return f"truncated true vacuum at x=10 (barrier at {info['barrier_1d']:.6f}); warnings: {len(set(messages))}"


def test_input_validation():
    """Clear errors for inconsistent input."""
    V, Z, true_vacuum, false_vacuum = _readme_example()
    solver = _FakeSolver()
    with raises(ValueError) as raised:
        mf.tunneling_multi_field(V, Z, true_vacuum, false_vacuum, solver=solver, times_to_deform=1)
    assert "second deformation" in str(raised.value) and solver.calls == []
    with raises(ValueError):
        mf.tunneling_multi_field(V, Z, true_vacuum, false_vacuum, solver=solver, points_number=3)
    with raises(ValueError):
        mf.tunneling_multi_field(V, Z, true_vacuum, [1.0, 2.0, 3.0], solver=solver)
    with raises(ValueError):
        mf.tunneling_multi_field(V, Z, true_vacuum, true_vacuum, solver=solver)
    with raises(ValueError):
        mf.tunneling_multi_field(lambda point: float("nan"), Z, true_vacuum, false_vacuum, solver=solver)
    assert solver.calls == []
    return "times_to_deform < 2, points_number < 4, mismatched / identical / non-finite vacua rejected"


# -------------------------------------------------------- end to end


def test_readme_two_field():
    """README example with Z = 1 and default options (needs the single-field solver)."""
    _single_field_solver()
    V, Z, true_vacuum, false_vacuum = _readme_example()
    assert V(true_vacuum) == -25000.0 and V(false_vacuum) == -3000.0
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = mf.tunneling_multi_field(V, Z, true_vacuum, false_vacuum)
    info = result.diagnostics
    assert result.action > 0.0 and math.isfinite(result.action)
    assert 0.4 < result.r_max < 0.9, result.r_max
    separation = float(np.linalg.norm(true_vacuum - false_vacuum))
    end_error = float(np.max(np.abs(result.bounce(0.0) - true_vacuum))) / separation
    far_error = float(np.max(np.abs(result.bounce(result.r_max) - false_vacuum))) / separation
    # WL behaviour (WL 1348-1390, 265-270): the 1-D shooting starts at phi0 between
    # barrier and true vacuum and stops within `accuracy` of the false vacuum, so
    # bounce(0) = sp(phi0) is short of the true vacuum (measured 0.096 of the
    # separation here; WL shows the same offset) and bounce(r_max) sits within the
    # shooting accuracy of the false vacuum.
    assert end_error < 0.15, end_error
    assert far_error < 0.02, far_error
    assert info["path_converged"] is True and info["action_converged"] is True
    assert info["always_converged"] is True and info["extra_test_converged"] is True
    assert result.converged is True
    assert [str(entry.message) for entry in caught] == [], [str(entry.message) for entry in caught]
    bounce, action = result  # BounceResult unpacks like the Mathematica output
    assert bounce is result.bounce and action == result.action
    radius = np.linspace(0.0, result.r_max, 400)
    profile = result.bounce(radius)
    assert profile.shape == (400, 2) and np.all(np.isfinite(profile))
    return (f"r_max={result.r_max:.6f}, action={result.action:.6f}, unshifted action={info['action_unshifted']:.6f}, "
            f"r_max_shifted={info['r_max_shifted']:.6f}, deformations={info['deformations']}, "
            f"|bounce(0)-tv|/d={end_error:.2e}, |bounce(r_max)-fv|/d={far_error:.2e}, "
            f"{time.perf_counter() - start:.1f} s")


def test_readme_two_field_numerical():
    """Finite-difference gradients (numerical=True) agree to a few percent."""
    _single_field_solver()
    V, Z, true_vacuum, false_vacuum = _readme_example()
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        accurate = mf.tunneling_multi_field(V, Z, true_vacuum, false_vacuum)
        numerical = mf.tunneling_multi_field(V, Z, true_vacuum, false_vacuum, numerical=True)
    assert numerical.converged and accurate.converged
    assert [str(entry.message) for entry in caught] == [], [str(entry.message) for entry in caught]
    action_gap = abs(numerical.action - accurate.action) / accurate.action
    radius_gap = abs(numerical.r_max - accurate.r_max) / accurate.r_max
    path_gap = float(np.max(np.abs(numerical.diagnostics["path_points"] - accurate.diagnostics["path_points"])))
    # The action is the invariant (measured 0.02 %); r_max depends on where the
    # path deformation stopped (WL staynumber >= 2), so only a loose range holds.
    assert action_gap < 0.01, action_gap
    assert radius_gap < 0.25, radius_gap
    return (f"action {accurate.action:.6f} vs {numerical.action:.6f} ({action_gap:.2%}), "
            f"r_max {accurate.r_max:.6f} vs {numerical.r_max:.6f} ({radius_gap:.2%}), "
            f"max path difference {path_gap:.3g}, deformations {accurate.diagnostics['deformations']} vs "
            f"{numerical.diagnostics['deformations']}, {time.perf_counter() - start:.1f} s")


TESTS = [
    test_force_straight_path,
    test_nforce_finite_differences,
    test_step_reduces_residual,
    test_dbdr_known_spline,
    test_defom_stay_flag,
    test_driver_plumbing,
    test_driver_truncation_and_warnings,
    test_input_validation,
    test_readme_two_field,
    test_readme_two_field_numerical,
]


def _main(names: "list[str]") -> int:
    """Run the selected tests (all by default); exit status 1 if one of them fails."""
    tests = [test for test in TESTS if not names or test.__name__ in names]
    failures = 0
    for test in tests:
        started = time.perf_counter()
        try:
            message = test()
        except unittest.SkipTest as reason:
            print(f"SKIP {test.__name__}: {reason}", flush=True)
            continue
        except Exception:
            failures += 1
            print(f"FAIL {test.__name__} ({time.perf_counter() - started:.1f} s)", flush=True)
            traceback.print_exc()
            continue
        print(f"PASS {test.__name__} ({time.perf_counter() - started:.1f} s): {message}", flush=True)
    print(f"{len(tests) - failures} passed, {failures} failed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
