"""Tests for vacuumtunneling.two_field (Tunneling2 branch).

Run with:
    cd <project root> && PYTHONPATH=. /d/python-env/Scripts/python tests/test_two_field.py
"""
from __future__ import annotations

import math
import sys
import traceback
import warnings

import numpy as np

from vacuumtunneling.two_field import _Model, _force2, _path_terms, tunneling_two_field


# ---------------------------------------------------------- README model
def V2(p):
    h, s = p
    return 0.1 * h ** 4 - 100.0 * h ** 2 + 0.3 * s ** 4 - 60.0 * s ** 2 + 3.0 * h ** 2 * s ** 2


def grad_V2(p):
    h, s = p
    return np.array([0.4 * h ** 3 - 200.0 * h + 6.0 * h * s ** 2,
                     1.2 * s ** 3 - 120.0 * s + 6.0 * h ** 2 * s])


def Zh(p):
    h, s = p
    return -0.01 * (h ** 2 + 2.3 * s ** 2) + 7.0


def Zs(p):
    h, s = p
    return -0.015 * (h ** 2 + 2.3 * s ** 2) + 11.0


def grad_Zh(p):
    h, s = p
    return np.array([-0.02 * h, -0.046 * s])


def grad_Zs(p):
    h, s = p
    return np.array([-0.03 * h, -0.069 * s])


def Z_one(_p):
    return 1.0


def grad_zero(_p):
    return np.zeros(2)


# Note: V2(0, 10) = -3000 (false vacuum), V2(sqrt(500), 0) = -25000 (true vacuum).
VACUUM_A = np.array([0.0, 10.0])
VACUUM_B = np.array([math.sqrt(500.0), 0.0])


# ---------------------------------------------------------- literal WL 842-843
def _force2_literal_wl(points, dtdr2, dvd1, dvd2, z1, z2, dz1d1, dz1d2, dz2d1, dz2d2):
    """Line-by-line transcription of WL 823-846 (reference for the unit test)."""
    n = len(points)
    dphis = points[1:] - points[:-1]
    dts = np.sqrt(np.sum(dphis * dphis, axis=1))
    dphidt = dphis / dts[:, None]
    adphidt = (np.vstack((dphidt, dphidt[-1])) + np.vstack((dphidt[0], dphidt))) / 2.0
    ddphis = adphidt[1:] - adphidt[:-1]
    ddphidt = ddphis / dts[:, None]
    addphidt = (np.vstack((ddphidt, ddphidt[-1])) + np.vstack((ddphidt[0], ddphidt))) / 2.0
    gv1 = np.array([dvd1(p) for p in points])
    gv2 = np.array([dvd2(p) for p in points])
    gvmax = float(np.max(np.abs(np.concatenate((gv1, gv2)))))

    fn = np.empty((n, 2))
    for i in range(n):
        p = points[i]
        a1, a2 = adphidt[i, 0], adphidt[i, 1]
        u1, u2 = addphidt[i, 0], addphidt[i, 1]
        z1v, z2v = z1(p), z2(p)
        dz11, dz12 = dz1d1(p), dz1d2(p)
        dz21, dz22 = dz2d1(p), dz2d2(p)
        dv1v, dv2v = dvd1(p), dvd2(p)
        d2 = dtdr2[i]

        # WL 842
        fn1 = (
            (
                u1
                - (dz11 * a1 + dz12 * a2) / z1v * a1
                + ((dz11 * a1 + dz12 * a2) / z1v * a1 ** 2 + (dz21 * a1 + dz22 * a2) / z2v * a2 ** 2) * a1
                + 0.5 * ((z1v * dz11) / z1v ** 2 * a1 ** 2 + (z1v * dz21) / z2v ** 2 * a2 ** 2)
                - 0.5 * (
                    (z1v * dz11 * a1) / z1v ** 2 * a1 ** 2
                    + (z2v * dz12 * a2) / z1v ** 2 * a1 ** 2
                    + (z1v * dz21 * a1) / z2v ** 2 * a2 ** 2
                    + (z2v * dz22 * a2) / z2v ** 2 * a2 ** 2
                ) * a1
            ) * d2
            - z1v * dv1v
            + (z1v * a1 * dv1v + z2v * a2 * dv2v) * a1
        )
        # WL 843
        fn2 = (
            (
                u2
                - (dz21 * a1 + dz22 * a2) / z2v * a2
                + ((dz11 * a1 + dz12 * a2) / z1v * a1 ** 2 + (dz21 * a1 + dz22 * a2) / z2v * a2 ** 2) * a2
                + 0.5 * ((z2v * dz12) / z1v ** 2 * a1 ** 2 + (z2v * dz22) / z2v ** 2 * a2 ** 2)
                - 0.5 * (
                    (z1v * dz11 * a1) / z1v ** 2 * a1 ** 2
                    + (z2v * dz12 * a2) / z1v ** 2 * a1 ** 2
                    + (z1v * dz21 * a1) / z2v ** 2 * a2 ** 2
                    + (z2v * dz22 * a2) / z2v ** 2 * a2 ** 2
                ) * a2
            ) * d2
            - z2v * dv2v
            + (z1v * a1 * dv1v + z2v * a2 * dv2v) * a2
        )
        fn[i] = (fn1, fn2)
    return fn, gvmax


# ------------------------------------------------------------------ tests
def test_force2_matches_literal_wl():
    rng = np.random.default_rng(2026)
    t = np.linspace(0.0, 1.0, 25)
    points = np.column_stack((
        1.0 + 18.0 * t + 1.5 * np.sin(3.0 * t) + 0.05 * rng.standard_normal(t.size),
        10.0 * (1.0 - t) + 0.8 * np.cos(4.0 * t) + 0.05 * rng.standard_normal(t.size),
    ))
    dtdr2 = rng.uniform(0.0, 5.0, size=t.size)
    model = _Model(V2, Zh, Zs, grad_V2, grad_Zh, grad_Zs)
    model.rescale(VACUUM_A, VACUUM_B)

    fn, gvmax = _force2(model, points, dtdr2)
    fn_ref, gvmax_ref = _force2_literal_wl(
        points, dtdr2,
        lambda p: float(model.grad_vscaled(p)[0]),
        lambda p: float(model.grad_vscaled(p)[1]),
        Zh, Zs,
        lambda p: float(grad_Zh(p)[0]), lambda p: float(grad_Zh(p)[1]),
        lambda p: float(grad_Zs(p)[0]), lambda p: float(grad_Zs(p)[1]),
    )
    rel_fn = float(np.max(np.abs(fn - fn_ref)) / np.max(np.abs(fn_ref)))
    rel_gv = abs(gvmax - gvmax_ref) / abs(gvmax_ref)
    assert rel_fn < 1e-12, f"force2 mismatch: rel={rel_fn}"
    assert rel_gv < 1e-12, f"gvmax mismatch: rel={rel_gv}"
    return f"rel_fn={rel_fn:.2e}, rel_gv={rel_gv:.2e}"


def test_readme_unit_z():
    res = tunneling_two_field(V2, Z_one, Z_one, VACUUM_A, VACUUM_B,
                              grad_V=grad_V2, grad_Z1=grad_zero, grad_Z2=grad_zero)
    bounce, action = res
    assert res.converged, "Z=(1,1) did not converge"
    assert math.isfinite(action) and action > 0.0, f"bad action {action}"
    assert abs(res.r_max - 0.582) / 0.582 < 0.02, f"r_max={res.r_max} far from 0.582"
    end = bounce(res.r_max)
    start = bounce(0.0)
    assert np.linalg.norm(end - VACUUM_A) < 0.5, f"end={end} far from false vacuum {VACUUM_A}"
    assert np.linalg.norm(start - VACUUM_B) < 5.0, f"start={start} far from true vacuum {VACUUM_B}"
    for key in ("path_points", "deformations", "dr", "fieldinfo", "alpha", "bigv"):
        assert key in res.diagnostics, f"missing diagnostic {key}"
    return f"r_max={res.r_max:.4f} (ref 0.582), action={action:.4f}, deformations={res.diagnostics['deformations']}"


def test_readme_zh_zs():
    res = tunneling_two_field(V2, Zh, Zs, VACUUM_A, VACUUM_B,
                              grad_V=grad_V2, grad_Z1=grad_Zh, grad_Z2=grad_Zs)
    bounce, action = res
    assert res.converged, "Z=(Zh,Zs) did not converge"
    assert math.isfinite(action) and action > 0.0, f"bad action {action}"
    assert abs(res.r_max - 0.228) / 0.228 < 0.02, f"r_max={res.r_max} far from 0.228"
    end = bounce(res.r_max)
    start = bounce(0.0)
    assert np.linalg.norm(end - VACUUM_A) < 0.5, f"end={end} far from false vacuum {VACUUM_A}"
    assert np.linalg.norm(start - VACUUM_B) < 6.0, f"start={start} far from true vacuum {VACUUM_B}"
    return f"r_max={res.r_max:.4f} (ref 0.228), action={action:.4f}, deformations={res.diagnostics['deformations']}"


def test_original_bug_comparison():
    fixed = tunneling_two_field(V2, Zh, Zs, VACUUM_A, VACUUM_B,
                                grad_V=grad_V2, grad_Z1=grad_Zh, grad_Z2=grad_Zs,
                                original_bug=False)
    buggy = tunneling_two_field(V2, Zh, Zs, VACUUM_A, VACUUM_B,
                                grad_V=grad_V2, grad_Z1=grad_Zh, grad_Z2=grad_Zs,
                                original_bug=True)
    assert buggy.converged and math.isfinite(buggy.action) and buggy.action > 0.0
    return (f"fixed=(r_max={fixed.r_max:.4f}, S={fixed.action:.4f}), "
            f"buggy=(r_max={buggy.r_max:.4f}, S={buggy.action:.4f})")


def test_initial_path_div_mechanics():
    # WL 508-519: the "div" path puts every point on the root of dV/ds = 0, found
    # by Newton from the midpoint between the vacua.  On a separable potential with
    # a single clean root the whole path must stay on that root.
    def V(p):
        h, s = p
        return (h**2 - 4.0) ** 2 + (s - 3.0) ** 4 + 0.1 * h

    def grad_v(p):
        h, s = p
        return np.array([4.0 * h * (h**2 - 4.0) + 0.1, 4.0 * (s - 3.0) ** 3])

    false_vacuum, true_vacuum = np.array([2.0, 3.0]), np.array([-2.0, 3.0])
    res = tunneling_two_field(V, Z_one, Z_one, false_vacuum, true_vacuum,
                              initial_path="div", grad_V=grad_v,
                              grad_Z1=grad_zero, grad_Z2=grad_zero)
    assert math.isfinite(res.action)
    points = res.diagnostics["path_points"]
    offset = float(np.max(np.abs(points[:, 1] - 3.0)))
    assert offset < 1e-2, offset
    return f"div path stays on s=3: max|s-3|={offset:.1e}, action={res.action:.4f}"


def test_initial_path_div_readme_warns():
    # On the README potential Newton from the midpoint (WL FindRoot start) jumps to
    # the mirrored s < 0 branch, so the path points at the mirror vacuum and the
    # solve cannot converge -- WL 508-519 is fragile by construction and the port
    # reports that with a RuntimeWarning instead of a wrong success.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = tunneling_two_field(V2, Zh, Zs, VACUUM_A, VACUUM_B,
                                  initial_path="div",
                                  grad_V=grad_V2, grad_Z1=grad_Zh, grad_Z2=grad_Zs)
    messages = [str(item.message) for item in caught if item.category is RuntimeWarning]
    assert messages, "expected a RuntimeWarning for the mirrored div path"
    assert not res.converged
    assert math.isfinite(res.action)
    return f"action={res.action:.4f}, {len(messages)} RuntimeWarning(s)"


def test_path_bounce_ode_consistency():
    # The Euler loop of WL 772-773 is a lagged-acceleration scheme: the new ddxdr
    # is evaluated at the previous point *after* the step, so the recorded states
    # satisfy exactly
    #   x[k+1] - x[k]      = dr * dxdr[k],
    #   dxdr[k+1] - dxdr[k] = dr * (-termr - termz1 - termz2 - termv)(point k-1).
    res = tunneling_two_field(V2, Zh, Zs, VACUUM_A, VACUUM_B,
                              grad_V=grad_V2, grad_Z1=grad_Zh, grad_Z2=grad_Zs)
    diag = res.diagnostics
    fieldinfo = diag["fieldinfo"]
    dr = diag["dr"]
    model = _Model(V2, Zh, Zs, grad_V2, grad_Zh, grad_Zs)
    model.rescale(diag["false_vacuum"], diag["true_vacuum"])
    from vacuumtunneling.two_field import _SplinePath
    path = _SplinePath(diag["xlist"], diag["path_points"])

    rho = fieldinfo[:, 0]
    x = fieldinfo[:, 1]
    dxdr = fieldinfo[:, 2]
    err_x = float(np.max(np.abs(x[1:] - x[:-1] - dr * dxdr[:-1])))
    k = np.arange(1, min(len(rho) - 1, 400))
    acc_prev = np.array([
        -sum(_path_terms(model, path, 4.0, float(rho[i - 1]), float(x[i - 1]), float(dxdr[i - 1])))
        for i in k
    ])
    scale = float(np.max(np.abs(acc_prev)))
    err_dx = float(np.max(np.abs(dxdr[k + 1] - dxdr[k] - dr * acc_prev)))
    assert err_x < 1e-12, err_x
    assert err_dx < 1e-12 * scale, f"{err_dx / scale}"
    return (f"lagged Euler identity: max err = {err_dx:.1e} on scale {scale:.3g}, "
            f"x identity err = {err_x:.1e}")


def test_input_validation():
    # Non-numeric V at vacua
    try:
        tunneling_two_field(lambda p: float("nan"), Z_one, Z_one, VACUUM_A, VACUUM_B)
        raise AssertionError("expected ValueError for NaN V")
    except ValueError:
        pass
    # Too few path points
    try:
        tunneling_two_field(V2, Z_one, Z_one, VACUUM_A, VACUUM_B, points_number=3)
        raise AssertionError("expected ValueError for points_number=3")
    except ValueError:
        pass
    # Invalid initial_path
    try:
        tunneling_two_field(V2, Z_one, Z_one, VACUUM_A, VACUUM_B, initial_path="bogus")
        raise AssertionError("expected ValueError for invalid initial_path")
    except ValueError:
        pass
    return "all 3 validation checks raised ValueError"


TESTS = [
    test_force2_matches_literal_wl,
    test_readme_unit_z,
    test_readme_zh_zs,
    test_original_bug_comparison,
    test_initial_path_div_mechanics,
    test_initial_path_div_readme_warns,
    test_path_bounce_ode_consistency,
    test_input_validation,
]


def main() -> int:
    failed = 0
    for fn in TESTS:
        try:
            info = fn()
            print(f"PASS {fn.__name__}: {info}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}:")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
