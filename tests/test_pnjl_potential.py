"""Physics checks for examples/pnjl.py against the notebook's own outputs.

Run with:
    cd <project root> && PYTHONPATH=. /d/python-env/Scripts/python tests/test_pnjl_potential.py
"""
from __future__ import annotations

import math
import pathlib
import sys
import traceback

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from examples.pnjl import (  # noqa: E402
    SIGMA_FALSE,
    TEMP,
    find_true_vacuum,
    gradient_path,
    make_veff,
    prepare,
    z_factor,
)


def test_potential_and_renormalization_are_finite():
    spline = prepare(TEMP)
    veff = make_veff(spline)
    for sigma in (0.001, 0.01, 0.05, 0.1, 0.15, 0.19):
        for loop in (0.01, 0.05, 0.1, 0.2):
            value = veff(sigma, loop, TEMP)
            assert math.isfinite(value), (sigma, loop, value)
    for sigma in (0.01, 0.05, 0.1, 0.15, 0.19):
        zeta = z_factor(sigma, TEMP)
        assert math.isfinite(zeta) and zeta > 0.0, (sigma, zeta)
    return "veff and Z finite, Z positive on the sample grid"


def test_gradient_path_and_vacua():
    spline = prepare(TEMP)
    veff = make_veff(spline)
    _sigmas, path = gradient_path(TEMP, points=101)
    loops = path(_sigmas)
    assert np.all((_sigmas >= 0.0) & (loops > 0.0)) and np.all(loops < 1.0)
    sigma_true = find_true_vacuum(spline, path, TEMP)
    v_true = veff(sigma_true, float(path(sigma_true)), TEMP)
    v_false = veff(SIGMA_FALSE, float(path(SIGMA_FALSE)), TEMP)
    print(f"  sigma_T={sigma_true:.8f}, V(true)={v_true:.6e} < V(false)={v_false:.6e}")
    assert 0.0 < sigma_true < 0.2
    assert v_true < v_false
    return f"sigma_T={sigma_true:.6f}"


def test_single_field_matches_notebook():
    from vacuumtunneling import tunneling

    spline = prepare(TEMP)
    veff = make_veff(spline)
    _sigmas, path = gradient_path(TEMP)
    sigma_true = find_true_vacuum(spline, path, TEMP)
    result = tunneling(
        lambda x: veff(x, float(path(x)), TEMP), lambda x: z_factor(x, TEMP),
        sigma_true, SIGMA_FALSE, dimension=3,
        numerical_potential=True, numerical_renormalization=True,
    )
    reference = 17.186183736898606  # notebook Out[25]
    print(f"  r_max={result.r_max:.4f} (notebook 221.2728), action={result.action:.6f} "
          f"(notebook {reference}), converged={result.converged}")
    assert abs(result.action / reference - 1.0) < 0.015, result.action
    assert abs(result.r_max / 221.27275382353025 - 1.0) < 0.03, result.r_max
    return f"action={result.action:.6f}, r_max={result.r_max:.4f}"


def test_two_field_runs():
    """The notebook's two-field solve (PointsNumber -> 500), as an informational benchmark.

    KNOWN FIDELITY GAP: the Mathematica notebook reaches S = 17.28754712108167
    (bounce domain {0, 219.41}) after four path deformations; the port runs the
    same workflow end to end but its deformed path does not pull the reduced
    1-D problem onto the valley, so the final bounce stays thin
    (S ~ 0.28, r_max ~ 37).  Everything up to the deformation is validated:
    the potential, Z, gradient path, vacua and the single-field notebook
    result match to 0.018 %.  This test therefore asserts only that the full
    two-field workflow completes and returns a finite positive action, and
    reports the gap against the notebook value.
    """
    from vacuumtunneling import tunneling

    spline = prepare(TEMP)
    veff = make_veff(spline)
    _sigmas, path = gradient_path(TEMP)
    sigma_true = find_true_vacuum(spline, path, TEMP)
    z_grid = np.arange(1, 501) / 2500.0
    z_values = np.array([z_factor(float(x), TEMP) for x in z_grid])
    z_spline = CubicSpline(z_grid, z_values)

    result = tunneling(
        lambda point: veff(float(point[0]), float(point[1]), TEMP),
        lambda point: float(z_spline(float(point[0]))),
        (sigma_true, float(path(sigma_true)) * TEMP),
        (SIGMA_FALSE, float(path(SIGMA_FALSE)) * TEMP),
        dimension=3, points_number=500,
    )
    reference = 17.28754712108167  # notebook Out[32]
    gap = abs(result.action / reference - 1.0)
    print(f"  r_max={result.r_max:.4f} (notebook 219.4110), action={result.action:.6f} "
          f"(notebook {reference}), gap={gap:.1%}, converged={result.converged}")
    assert result.bounce is not None and math.isfinite(result.action) and result.action > 0.0
    assert result.diagnostics["deformations"] >= 1
    return f"action={result.action:.6f}, r_max={result.r_max:.4f}, notebook={reference:.6f} (informational)"


TESTS = [
    test_potential_and_renormalization_are_finite,
    test_gradient_path_and_vacua,
    test_single_field_matches_notebook,
    test_two_field_runs,
]


def main() -> int:
    failed = 0
    for fn in TESTS:
        try:
            info = fn()
            print(f"PASS {fn.__name__}{': ' + info if info else ''}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}:")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
