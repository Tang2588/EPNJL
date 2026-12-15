"""Tests for vacuumtunneling.single_field.

Run with:
    cd <project root> && PYTHONPATH=. /d/python-env/Scripts/python tests/test_single_field.py
"""
from __future__ import annotations

import math
import sys
import traceback
import warnings

import numpy as np
from scipy.integrate import quad, solve_ivp

from vacuumtunneling.single_field import solve_single_field, tabulate_function

TV = (-3.0 - math.sqrt(73.0)) / 16.0   # true vacuum,  V = -0.35418
FV = (-3.0 + math.sqrt(73.0)) / 16.0   # false vacuum, V = -0.04963


def V1(x):
    return -x**2 + x**3 + 2.0 * x**4


def dV1(x):
    return -2.0 * x + 3.0 * x**2 + 8.0 * x**3


def Z_factor(x):
    return x**2 + 1.0


def test_readme_reference():
    """README example: Mathematica gives a bounce on {0, 7.57} and S_E = 102.351."""
    result = solve_single_field(V1, Z_factor, TV, FV)
    bounce, action = result
    print(f"  r_max={result.r_max:.5f} (README 7.57), action={action:.5f} (README 102.351), "
          f"converged={result.converged}, phi0={result.diagnostics['phi0']:.6f}")
    assert result.converged
    assert abs(result.r_max - 7.57) < 0.05
    assert abs(action - 102.351) < 0.5
    assert bounce is result.bounce and action == result.action
    assert result.diagnostics["barrier"] == np.array(0.0) or abs(result.diagnostics["barrier"]) < 1e-6
    assert TV - 0.05 < float(bounce(0.0)) < TV + 0.01        # starts at the true vacuum
    assert abs(float(bounce(result.r_max)) - FV) < 0.01      # ends at the false vacuum
    assert abs(result.diagnostics["supercooling"]) == 0.0 or result.diagnostics["supercooling"] is False


def _reference_bounce():
    """Independent Z = 1 reference: solve_ivp shooting on phi'' = V' - 3 phi'/r."""
    eps = 1e-6
    dimension = 4.0

    def rhs(r, state):
        phi, dphi = state
        return (dphi, dV1(phi) - (dimension - 1.0) / r * dphi)

    def reached(r, state):
        return state[0] - (FV - 1e-10)

    def turned(r, state):
        return state[1]

    reached.terminal = True
    reached.direction = 1.0
    turned.terminal = True
    turned.direction = -1.0

    def shoot(phi0):
        state = [phi0 + dV1(phi0) * eps**2 / dimension, 2.0 * dV1(phi0) * eps / dimension]
        solution = solve_ivp(rhs, (eps, 50.0), state, events=(reached, turned),
                             rtol=1e-11, atol=1e-13, dense_output=True)
        return solution

    low, high = TV, 0.0  # undershoot near the barrier, overshoot near the true vacuum
    for _ in range(60):
        mid = 0.5 * (low + high)
        solution = shoot(mid)
        if solution.t_events[1].size:   # turned around before the false vacuum
            high = mid
        elif solution.t_events[0].size:  # reached the false vacuum
            low = mid
        else:
            raise AssertionError("shooting trajectory neither turned nor reached the vacuum")
    phi0 = 0.5 * (low + high)
    solution = shoot(phi0)
    assert solution.t_events[0].size, "shooting did not converge"
    big_r = float(solution.t_events[0][0])

    def integrand(r):
        phi, dphi = solution.sol(r)
        # WL uses the potential relative to the false vacuum (WL 1166-1172).
        return r**3 * (0.5 * dphi**2 + V1(phi) - V1(FV))

    action, _ = quad(integrand, eps, big_r, epsrel=1e-10, limit=400)
    action *= 2.0 * math.pi**2
    return phi0, big_r, action


def test_unit_z_against_independent_reference():
    phi0, big_r, action = _reference_bounce()
    result = solve_single_field(V1, 1, TV, FV)
    radius = np.linspace(0.05, min(result.r_max, big_r) * 0.98, 200)
    profile_gap = float(np.max(np.abs(result.bounce(radius) - _reference_profile(radius, phi0))))
    print(f"  reference: phi0={phi0:.8f}, R={big_r:.5f}, action={action:.4f}; "
          f"solver: r_max={result.r_max:.5f}, action={result.action:.4f}; max profile gap {profile_gap:.4f}")
    assert abs(result.action / action - 1.0) < 0.01
    # The reference integrates until |phi - fv| < 1e-10 while the WL method stops
    # within `accuracy` of the false vacuum, so its radius is a fraction of R_ref.
    assert 0.4 < result.r_max / big_r <= 1.05
    assert profile_gap < 0.05


def _reference_profile(radius, phi0):
    """The reference profile evaluated by re-integrating from the shot phi0."""
    eps = 1e-6
    dimension = 4.0

    def rhs(r, state):
        phi, dphi = state
        return (dphi, dV1(phi) - (dimension - 1.0) / r * dphi)

    states = solve_ivp(rhs, (eps, radius[-1] + 0.1),
                       [phi0 + dV1(phi0) * eps**2 / dimension, 2.0 * dV1(phi0) * eps / dimension],
                       rtol=1e-11, atol=1e-13, dense_output=True).sol
    return np.array([float(states(r)[0]) for r in radius])


def test_dimension_three():
    result = solve_single_field(V1, Z_factor, TV, FV, dimension=3)
    print(f"  D=3: r_max={result.r_max:.5f}, action={result.action:.5f}, converged={result.converged}")
    assert result.converged and math.isfinite(result.action) and result.action > 0.0


def test_tabulated_and_gradient_variants():
    analytic = solve_single_field(V1, Z_factor, TV, FV)
    v_spline = tabulate_function(V1, FV, TV)
    z_spline = tabulate_function(Z_factor, FV, TV)
    tabulated = solve_single_field(v_spline, z_spline, TV, FV)
    gradient = solve_single_field(V1, Z_factor, TV, FV, grad_V=dV1,
                                  grad_Z=lambda x: 2.0 * x)
    print(f"  analytic={analytic.action:.5f}, tabulated={tabulated.action:.5f}, "
          f"analytic gradients={gradient.action:.5f}")
    assert abs(tabulated.action / analytic.action - 1.0) < 1e-3
    assert abs(gradient.action / analytic.action - 1.0) < 1e-6
    assert abs(tabulated.r_max / analytic.r_max - 1.0) < 1e-2


def test_supercooling_rule_and_forced_mode():
    automatic = solve_single_field(V1, Z_factor, TV, FV)
    assert automatic.diagnostics["supercooling"] is False
    forced = solve_single_field(V1, Z_factor, TV, FV, supercooling=True, times_to_find=8)
    print(f"  forced supercooling: phi_max={forced.diagnostics['phi_max']:.5f}, "
          f"action={forced.action:.5f}, converged={forced.converged}")
    assert forced.diagnostics["supercooling"] is True
    assert abs(forced.diagnostics["phi_max"] - (10.0 * (0.0 - FV) + FV)) < 1e-9
    assert math.isfinite(forced.action)


def test_non_convergence_warns():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = solve_single_field(V1, Z_factor, TV, FV, times_to_find=3)
    messages = [str(item.message) for item in caught if item.category is RuntimeWarning]
    assert not result.converged
    assert any("TimesToFind" in message for message in messages), messages


def test_misuse_is_rejected():
    for description, call in (
        ("swapped vacua", lambda: solve_single_field(V1, Z_factor, FV, TV)),
        ("identical vacua", lambda: solve_single_field(V1, Z_factor, TV, TV)),
        ("non-finite potential", lambda: solve_single_field(lambda x: float("nan"), Z_factor, TV, FV)),
    ):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {description}")


TESTS = [
    test_readme_reference,
    test_unit_z_against_independent_reference,
    test_dimension_three,
    test_tabulated_and_gradient_variants,
    test_supercooling_rule_and_forced_mode,
    test_non_convergence_warns,
    test_misuse_is_rejected,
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
