"""Behaviour tests for ``vacuumtunneling.gravity`` (WL ``GravityTunneling`` branch).

No reference numbers exist for this branch, so the solver is checked on a smooth
toy potential with a false and a true vacuum,

    V(phi) = SCALE phi^2 (phi^2 - 16 phi / 3 + 6),   V'(phi) = 4 SCALE phi (phi - 1)(phi - 3),

whose false vacuum is phi = 0 (V = 0), barrier phi = 1 (V = 5 SCALE / 3) and true
vacuum phi = 3 (V = -9 SCALE).  ``SCALE = 1e4`` makes the profile vary on a scale
of a few 1e-3, so the default step 1e-5 of the forward Euler scheme resolves it
in a few thousand steps.
"""
import io
import math
import time
import warnings

import numpy as np
from scipy.interpolate import CubicSpline

import vacuumtunneling.gravity as gravity
from vacuumtunneling.common import make_spline
from vacuumtunneling.gravity import M_PLANCK, GravityResult, gravity_tunneling

SCALE = 1e4
TRUE_VACUUM, FALSE_VACUUM, BARRIER = 3.0, 0.0, 1.0
TOL = 1e-3
G_DEFAULT = 1.0 / (8.0 * math.pi * M_PLANCK**2)
RH = 1e-3  # horizon radius of the reference run
MU_MINUS = RH / (2.0 * G_DEFAULT)
COUPLING = 1e-3  # second configuration: noticeable gravitational backreaction
MU_COUPLED = RH / (2.0 * COUPLING)


def potential(phi):
    return SCALE * (phi**4 - 16.0 / 3.0 * phi**3 + 6.0 * phi**2)


def slope(phi):
    return 4.0 * SCALE * phi * (phi - 1.0) * (phi - 3.0)


def mirrored(phi):
    """Potential with the vacua exchanged: true vacuum 0, false vacuum 3, barrier 2."""
    return potential(TRUE_VACUUM - phi)


def mirrored_slope(phi):
    return -slope(TRUE_VACUUM - phi)


def run(V=potential, true_vacuum=TRUE_VACUUM, false_vacuum=FALSE_VACUUM, mu_minus=MU_MINUS,
        grad_V=slope, **options):
    """``gravity_tunneling`` with the toy defaults; returns the result and the warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = gravity_tunneling(V, true_vacuum, false_vacuum, mu_minus, grad_V=grad_V, **options)
    return result, caught


def test_reference_bounce():
    result, caught = run()
    data, info = result.data, result.diagnostics
    print(f"  converged={result.converged}, phi0={info['phi0']:.9f}, n_steps={info['n_steps']}, "
          f"r_max={info['r_max']:.6f}, rh={info['rh']:.3e}, barrier={info['barrier']:.12f}")
    print(f"  action={result.action:.10e}, thin_wall_action={result.thin_wall_action:.10e}, "
          f"dM={data['dM'][-1]:.8f}, phi[-1]={data['phi'][-1]:.3e}, f[-1]={data['f'][-1]:.6f}")
    assert isinstance(result, GravityResult)
    assert result.converged and not caught
    assert math.isfinite(result.action) and result.action > 0.0
    assert math.isfinite(result.thin_wall_action) and result.thin_wall_action > 0.0
    # The profile rolls from phi0 to the false vacuum.
    assert data["phi"][0] == info["phi0"]
    assert abs(data["phi"][-1] - FALSE_VACUUM) < TOL
    assert np.all(np.diff(data["phi"]) < 0.0)
    # Recorded radii and diagnostics.
    r = data["r"]
    assert r[0] == info["rh"] == RH and r[-1] == info["r_max"]
    assert abs(info["barrier"] - BARRIER) < 1e-9 and info["G"] == G_DEFAULT
    assert sorted(data) == ["dM", "delta", "dphi", "f", "mu", "phi", "r"]
    # WL 1412: regular slope at the horizon.
    expected = RH * slope(info["phi0"]) / (1.0 - 8.0 * math.pi * G_DEFAULT * RH**2 * potential(info["phi0"]))
    assert abs(data["dphi"][0] / expected - 1.0) < 1e-15
    # WL 1562-1563: mass difference and metric function at the recorded radii.
    assert np.max(np.abs(data["f"] - (1.0 - 2.0 * G_DEFAULT * (MU_MINUS + data["mu"]) / r))) < 1e-15
    dM = data["mu"] - 4.0 * math.pi / 3.0 * np.array([potential(p) for p in data["phi"]]) * r**3
    assert np.max(np.abs(data["dM"] - dM)) < 1e-12
    # The metric function vanishes at the horizon and stays finite and positive outside.
    assert data["f"][0] == 0.0
    assert np.all(np.isfinite(data["f"])) and np.all(data["f"][1:] > 0.0)
    # WL 139 and 1594: thin-wall action from the last mass difference.
    expected = 8.0 * math.pi * G_DEFAULT * (MU_MINUS + dM[-1] / 2.0) * dM[-1]
    assert abs(result.thin_wall_action / expected - 1.0) < 1e-14


def relative_residuals(result, G, mu_minus, slope_function, skip):
    """Residual of the WL 1437 equation and of its Klein-Gordon form on the recorded data."""
    data = result.data
    r_all = data["r"]
    r = r_all[skip:]
    phi_spline = make_spline(r_all, data["phi"])
    phi, dphi, ddphi = phi_spline(r), phi_spline.derivative()(r), phi_spline.derivative(2)(r)
    mu_spline, delta_spline, f_spline = (make_spline(r_all, data[key]) for key in ("mu", "delta", "f"))
    mu, dmu = mu_spline(r), mu_spline.derivative()(r)
    ddelta = delta_spline.derivative()(r)
    two_g = 2.0 * G
    f = 1.0 - two_g * (mu_minus + mu) / r
    slope_term = np.array([slope_function(float(p)) for p in phi]) / f
    # WL 1437: phi'' = (V' - (2G(mu^- + mu) - 2G r mu')/r^2 phi' - 2/r f phi' - Delta' f phi') / f.
    friction = -((two_g * (mu_minus + mu) - two_g * r * dmu) / r**2 * dphi
                 + 2.0 / r * f * dphi + ddelta * f * dphi) / f
    wl = np.abs(ddphi - slope_term - friction) / np.maximum(np.abs(slope_term), np.abs(friction))
    # The same equation for the metric, phi'' = V'/f - (2/r + f'/f + Delta') phi'.
    friction_kg = -(2.0 / r + f_spline.derivative()(r) / f_spline(r) + ddelta) * dphi
    kg = np.abs(ddphi - slope_term - friction_kg) / np.maximum(np.abs(slope_term), np.abs(friction_kg))
    return wl, kg


def test_equation_residual():
    for label, G, mu_minus in (("default G", G_DEFAULT, MU_MINUS), (f"G = {COUPLING:g}", COUPLING, MU_COUPLED)):
        result, caught = run(G=G, mu_minus=mu_minus)
        assert result.converged and not caught
        wl, kg = relative_residuals(result, G, mu_minus, slope, skip=len(result.data["r"]) // 20)
        print(f"  {label}: relative residual away from the first 5%: max = {wl.max():.2e}, "
              f"median = {np.median(wl):.2e}; Klein-Gordon form: max = {kg.max():.2e}; "
              f"action = {result.action:.6e}, thin wall = {result.thin_wall_action:.6e}, "
              f"Delta[-1] = {result.data['delta'][-1]:.4f}")
        assert wl.max() < 0.05 and np.median(wl) < 0.01
        assert kg.max() < 0.05


def test_step_size_convergence():
    thin, action = {}, {}
    for step in (4e-5, 2e-5, 1e-5, 5e-6):
        result, caught = run(step_size=step)
        assert result.converged and not caught
        thin[step], action[step] = result.thin_wall_action, result.action
    thin_steps = [thin[step] - thin[step / 2.0] for step in (4e-5, 2e-5, 1e-5)]
    action_steps = [action[step] - action[step / 2.0] for step in (4e-5, 2e-5, 1e-5)]
    print("  thin-wall action:", ", ".join(f"{step:g}: {value:.10e}" for step, value in thin.items()))
    print(f"  successive differences {thin_steps[0]:.3e}, {thin_steps[1]:.3e}, {thin_steps[2]:.3e} "
          f"(ratios {thin_steps[1] / thin_steps[0]:.3f}, {thin_steps[2] / thin_steps[1]:.3f}); "
          f"action differences {action_steps[0]:.3e}, {action_steps[1]:.3e}, {action_steps[2]:.3e}")
    # Forward Euler is first order: halving the step halves the change of the result.
    for ratio in (thin_steps[1] / thin_steps[0], thin_steps[2] / thin_steps[1]):
        assert 0.4 < ratio < 0.6


def test_weak_coupling_is_smooth():
    reference, _ = run()
    for G in (1e-30, 2e-30):
        mu_minus = RH / (2.0 * G)  # same horizon as the reference run
        result, caught = run(G=G, mu_minus=mu_minus)
        dM = result.data["dM"][-1]
        expected = 8.0 * math.pi * G * (mu_minus + dM / 2.0) * dM
        print(f"  G = {G:g} at rh = {RH:g}: action = {result.action:.10e} (default G: {reference.action:.10e}), "
              f"thin wall = {result.thin_wall_action:.10e}, |thin wall / (8 pi G (mu^- + dM/2) dM) - 1| = "
              f"{abs(result.thin_wall_action / expected - 1.0):.1e}, dM = {dM:.8f}")
        assert result.converged and not caught
        assert all(np.all(np.isfinite(values)) for values in result.data.values())
        assert abs(result.action / reference.action - 1.0) < 1e-9
        assert abs(result.thin_wall_action / reference.thin_wall_action - 1.0) < 1e-9
        assert abs(result.thin_wall_action / expected - 1.0) < 1e-14
    # Doubling the horizon moves the action smoothly.
    doubled, caught = run(G=1e-30, mu_minus=RH / 1e-30)
    print(f"  rh = {2.0 * RH:g}: action/rh = {doubled.action / (2.0 * RH):.6f} "
          f"(rh = {RH:g}: {reference.action / RH:.6f})")
    assert doubled.converged and not caught
    assert abs(doubled.action / (2.0 * RH) / (reference.action / RH) - 1.0) < 0.05
    # Far below the step the horizon leaves the usual bounce.  Its virial relation
    # (integral of r^2 V = -1/6 the integral of r^2 phi'^2) gives BE = 6 pi rh S_E with S_E ~ dM.
    flat, caught = run(mu_minus=1e-8 / (2.0 * G_DEFAULT))
    ratio = flat.action / (1e-8 * flat.data["dM"][-1])
    print(f"  rh = 1e-8 (flat limit): action/(rh dM) = {ratio:.6f}, 6 pi = {6.0 * math.pi:.6f}")
    assert flat.converged and not caught
    assert abs(ratio / (6.0 * math.pi) - 1.0) < 0.02


def test_derivative_variants():
    reference, _ = run()
    finite_difference, caught_fd = run(grad_V=None)
    grid = np.linspace(-0.5, TRUE_VACUUM + 0.5, 401)
    spline, caught_spline = run(V=CubicSpline(grid, potential(grid)), grad_V=None)
    print(f"  phi0: exact {reference.diagnostics['phi0']:.10f}, finite differences "
          f"{finite_difference.diagnostics['phi0']:.10f}, spline potential "
          f"{spline.diagnostics['phi0']:.10f}; relative action difference "
          f"{abs(finite_difference.action / reference.action - 1.0):.1e}, "
          f"{abs(spline.action / reference.action - 1.0):.1e}")
    assert finite_difference.converged and spline.converged and not caught_fd and not caught_spline
    assert abs(finite_difference.diagnostics["phi0"] - reference.diagnostics["phi0"]) < 1e-9
    # The central-difference slope carries an O(h^2) error that propagates to
    # ~1.4e-9 in the action; keep an order of magnitude of headroom.
    assert abs(finite_difference.action / reference.action - 1.0) < 1e-7
    assert abs(spline.action / reference.action - 1.0) < 1e-6


def test_true_vacuum_below_false_vacuum():
    reference, _ = run()
    exchanged, caught = run(V=mirrored, true_vacuum=0.0, false_vacuum=TRUE_VACUUM, grad_V=mirrored_slope)
    print(f"  barrier={exchanged.diagnostics['barrier']:.12f}, phi0={exchanged.diagnostics['phi0']:.9f} "
          f"(mirror of {TRUE_VACUUM - reference.diagnostics['phi0']:.9f}), action={exchanged.action:.10e} "
          f"(mirror of {reference.action:.10e}), thin wall={exchanged.thin_wall_action:.10e}")
    assert exchanged.converged and not caught
    assert abs(exchanged.diagnostics["barrier"] - (TRUE_VACUUM - BARRIER)) < 1e-9
    assert abs(exchanged.action / reference.action - 1.0) < 1e-9
    assert abs(exchanged.thin_wall_action / reference.thin_wall_action - 1.0) < 1e-9
    assert abs((TRUE_VACUUM - exchanged.diagnostics["phi0"]) - reference.diagnostics["phi0"]) < 1e-9
    assert np.max(np.abs(exchanged.data["phi"] + reference.data["phi"] - TRUE_VACUUM)) < 1e-9


def test_small_times_to_find_warns():
    stages = []
    result, caught = run(times_to_find=3, on_progress=lambda stage, info: stages.append(stage))
    messages = [str(item.message) for item in caught if item.category is RuntimeWarning]
    print(f"  converged={result.converged}, {len(messages)} RuntimeWarning, {stages.count('shoot')} shooting "
          f"attempts, action={result.action:.6e}, phi[-1]={result.data['phi'][-1]:.4f}")
    assert not result.converged
    assert len(messages) == 1 and "cannot converge within the maximum number of steps" in messages[0]
    assert stages == ["barrier", "shoot", "shoot", "shoot", "initial_point", "action"]
    assert math.isfinite(result.action) and math.isfinite(result.thin_wall_action)


def test_wl_style_access_and_plots():
    from matplotlib.figure import Figure

    result, _ = run()
    assert result("Action") == result["Action"] == result.action
    assert result("ThinAction") == result["ThinAction"] == result.thin_wall_action
    scalar = result("ScalarBounce")
    panel = result["GravityBounce"]
    assert isinstance(scalar, Figure) and isinstance(panel, Figure)
    assert np.array_equal(scalar.axes[0].lines[0].get_ydata(), result.data["phi"])
    assert [axis.get_ylabel() for axis in panel.axes] == ["μ", "f", "dM", "Δ"]
    for axis, key in zip(panel.axes, ("mu", "f", "dM", "delta")):
        assert np.array_equal(axis.lines[0].get_ydata(), result.data[key])
    buffer = io.BytesIO()
    panel.savefig(buffer, format="png")
    print(f"  ScalarBounce: {len(scalar.axes)} axis; GravityBounce: {len(panel.axes)} axes, rendered to "
          f"{len(buffer.getvalue())} bytes of PNG")
    for access in (result, result.__getitem__):
        try:
            access("ThinActions")
        except KeyError:
            pass
        else:
            raise AssertionError("an unknown key must raise KeyError")


def test_frozen_trajectory_terminates():
    """A trajectory that cannot leave the true vacuum at machine precision must not loop forever."""
    limit = gravity._FROZEN_LIMIT
    gravity._FROZEN_LIMIT = 1000
    try:
        phi, dphi, steps = gravity._evolve(
            lambda x: float(potential(x)), lambda x: float(slope(x)),
            TRUE_VACUUM, 1.0, FALSE_VACUUM, BARRIER, 1e-5, MU_MINUS, G_DEFAULT, RH)
    finally:
        gravity._FROZEN_LIMIT = limit
    print(f"  phi0 = true vacuum exactly: stopped after {steps} steps with phi = {phi}, dphi = {dphi}")
    assert steps == 1000 and phi == TRUE_VACUUM and dphi == 0.0


def expect_value_error(label, **options):
    try:
        run(**options)
    except ValueError as error:
        print(f"  {label}: ValueError: {error}")
        return str(error)
    raise AssertionError(f"{label} should raise ValueError")


def test_misuse_is_rejected():
    expect_value_error("mu_minus = 0", mu_minus=0.0)
    expect_value_error("mu_minus = -1", mu_minus=-1.0)
    expect_value_error("mu_minus = nan", mu_minus=float("nan"))
    expect_value_error("step_size = 0", step_size=0.0)
    expect_value_error("G = 0", G=0.0)
    expect_value_error("horizon radius underflows", mu_minus=1e-200, G=1e-200)
    expect_value_error("identical vacua", false_vacuum=TRUE_VACUUM)
    expect_value_error("vacua swapped", true_vacuum=FALSE_VACUUM, false_vacuum=TRUE_VACUUM)
    expect_value_error("V = nan at a vacuum", V=lambda phi: float("nan") if phi == 0.0 else potential(phi))
    expect_value_error("V = inf between the vacua",
                       V=lambda phi: float("inf") if abs(phi - 1.5) < 0.2 else potential(phi))
    expect_value_error("step far too large", step_size=1.0, mu_minus=1e35)
    message = expect_value_error("grad_V not finite during the shooting",
                                 grad_V=lambda phi: float("nan") if phi < 0.9 else slope(phi))
    assert "not finite at phi" in message


def main():
    tests = [value for name, value in globals().items() if name.startswith("test_") and callable(value)]
    failed = 0
    for test in tests:
        start = time.time()
        try:
            test()
        except Exception as error:  # noqa: BLE001 - report and continue
            failed += 1
            print(f"FAIL {test.__name__} ({time.time() - start:.1f}s): {type(error).__name__}: {error}")
        else:
            print(f"PASS {test.__name__} ({time.time() - start:.1f}s)")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
