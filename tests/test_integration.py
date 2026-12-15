"""End-to-end checks of the assembled package against the Mathematica README."""
import warnings

import numpy as np

from vacuumtunneling import BounceResult, tunneling


def V1(x):
    return -x**2 + x**3 + 2.0 * x**4


def Z1(x):
    return x**2 + 1.0


TV1, FV1 = (-3.0 - np.sqrt(73.0)) / 16.0, (-3.0 + np.sqrt(73.0)) / 16.0


def V2(point):
    h, s = point
    return 0.1 * h**4 - 100.0 * h**2 + 0.3 * s**4 - 60.0 * s**2 + 3.0 * h**2 * s**2


TV2, FV2 = np.array([0.0, 10.0]), np.array([np.sqrt(500.0), 0.0])


def Zh(point):
    return -0.01 * (point[0] ** 2 + 2.3 * point[1] ** 2) + 7.0


def Zs(point):
    return -0.015 * (point[0] ** 2 + 2.3 * point[1] ** 2) + 11.0


def test_readme_single_field():
    result = tunneling(V1, Z1, TV1, FV1)
    print(f"  r_max = {result.r_max:.5f} (README 7.57), action = {result.action:.5f} (README 102.351)")
    assert isinstance(result, BounceResult)
    assert result.converged
    assert abs(result.r_max - 7.57) < 0.05
    assert abs(result.action - 102.351) < 0.5


def test_vacuum_order_and_unpacking():
    reference = tunneling(V1, Z1, TV1, FV1)
    swapped = tunneling(V1, Z1, FV1, TV1)
    bounce, action = swapped
    assert abs(action - reference.action) < 1e-9 * reference.action
    assert abs(bounce(reference.r_max * 0.5) - reference.bounce(reference.r_max * 0.5)) < 1e-9
    number = tunneling(V1, 1, TV1, FV1)
    assert number.converged and number.action > 0.0


def test_numerical_flags_single_field():
    analytic = tunneling(V1, Z1, TV1, FV1)
    numerical = tunneling(V1, Z1, TV1, FV1, numerical_potential=True, numerical_renormalization=True)
    print(f"  analytic action = {analytic.action:.5f}, tabulated action = {numerical.action:.5f}, "
          f"r_max = {analytic.r_max:.5f} vs {numerical.r_max:.5f}")
    assert abs(numerical.action - analytic.action) < 1e-3 * analytic.action


def test_two_field_branches_agree_for_unit_z():
    shared = tunneling(V2, 1, FV2, TV2)
    shared_fd = tunneling(V2, 1, FV2, TV2, numerical_potential=True)
    separate = tunneling(V2, [1, 1], FV2, TV2)
    print(f"  shared Z: r_max = {shared.r_max:.5f}, action = {shared.action:.3f}, deformations = "
          f"{shared.diagnostics.get('deformations')}")
    print(f"  shared Z (finite differences): r_max = {shared_fd.r_max:.5f}, action = {shared_fd.action:.3f}")
    print(f"  separate Z: r_max = {separate.r_max:.5f}, action = {separate.action:.3f}, deformations = "
          f"{separate.diagnostics.get('deformations')}")
    # WL stops the path deformation after two unchanged iterations, so r_max is
    # path-dependent (measured 0.636 shared vs 0.583 separate); the action agrees
    # to better than 1 % across all branches.
    assert 0.45 < shared.r_max < 0.9
    assert abs(separate.r_max - 0.582) < 0.02 * 0.582
    assert abs(shared.action - separate.action) < 0.01 * separate.action
    assert abs(shared_fd.action - shared.action) < 0.01 * shared.action


def test_readme_two_field_with_factors():
    result = tunneling(V2, [Zh, Zs], FV2, TV2)
    print(f"  Zh, Zs: r_max = {result.r_max:.5f} (README 0.228), action = {result.action:.3f}")
    assert abs(result.r_max - 0.228) < 0.02 * 0.228
    endpoint = result.bounce(result.r_max)
    # The bounce ends at the FALSE vacuum; note TV2/FV2 carry the README's
    # variable names, so the false vacuum (0, 10) is TV2 here.
    assert np.linalg.norm(endpoint - TV2) < 0.05 * np.linalg.norm(FV2 - TV2)


def test_bad_arguments():
    for call in (
        lambda: tunneling(V2, 1, [0.0, 1.0], [1.0]),
        lambda: tunneling(V2, [1, 1, 1], FV2, TV2),
        lambda: tunneling(V1, 1, TV1, FV1, unknown_option=1),
    ):
        try:
            call()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("expected TypeError or ValueError")


def test_non_convergence_warns():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tunneling(V1, Z1, TV1, FV1, times_to_find=3)
    assert any("TimesToFind" in str(item.message) for item in caught)


def test_gravity_runs():
    from vacuumtunneling import gravity_tunneling

    result = gravity_tunneling(V1, TV1, FV1, 1e30, times_to_find=60)
    print(f"  gravity: action = {result.action:.6g}, thin wall = {result.thin_wall_action:.6g}, "
          f"converged = {result.converged}")
    assert np.isfinite(result.action) and np.isfinite(result.thin_wall_action)


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    failed = 0
    for test in tests:
        try:
            test()
        except Exception as error:  # noqa: BLE001 - report and continue
            failed += 1
            print(f"FAIL {test.__name__}: {type(error).__name__}: {error}")
        else:
            print(f"PASS {test.__name__}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
