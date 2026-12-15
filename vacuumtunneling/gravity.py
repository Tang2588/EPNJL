"""Vacuum tunnelling with gravity: a true-vacuum bubble nucleating around a black hole.

Port of the ``GravityTunneling`` branch of the Mathematica package
(VacuumTunneling.wl 72-77, 130-167, 1400-1449, 1509-1572, 1594).  The geometry
is of Schwarzschild-de Sitter type,

    ds^2 = f(r) e^{2 Delta(r)} dt^2 - dr^2 / f(r) - r^2 dOmega^2,
    f(r) = 1 - 2 G (mu_minus + mu(r)) / r,

and the bubble profile is integrated outwards from the horizon ``rh = 2 G mu_minus``
with ``mu' = 4 pi r^2 (f phi'^2 / 2 + V)`` and ``Delta' = 4 pi G r phi'^2``.
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from typing import Callable

import numpy as np
from scipy.integrate import quad

from .common import maximize_scalar, make_spline, report, scalar_derivative

__all__ = ["GravityResult", "M_PLANCK", "gravity_tunneling"]

#: Reduced Planck mass in GeV (WL 75).
M_PLANCK = 2.434e18

#: Consecutive steps with the field exactly unchanged after which a trajectory is
#: given up.  WL 1429-1441 has no such limit: a trajectory frozen at machine
#: precision next to the true vacuum would loop forever.
_FROZEN_LIMIT = 10**6


def _scalar(func: Callable) -> Callable[[float], float]:
    """``func`` with float output."""
    return lambda x: float(func(x))


# ------------------------------------------------------------------ evolution


def _evolve(v, dv, phi0, sign, phi_fv, phi_bar, dr, mu_minus, G, rh, record=None):
    """Integrate the profile away from the horizon by forward Euler.

    Mirrors WL 1410-1441 (``FindInitialPoint``) and WL 1516-1558 (``RecordBounce``).
    Returns the final ``(phi, dphi, steps)``; ``steps`` counts the loop iterations
    (WL ``j``).  When ``record`` is a list of four lists, the current
    ``phi, dphi, mu, delta`` are appended before every step (WL 1529-1530, 1544-1550).
    """
    two_g, four_pi, isfinite = 2.0 * G, 4.0 * math.pi, math.isfinite
    phi = phi0
    # WL 1412: regular slope at the horizon.
    dphi = rh * dv(phi0) / (1.0 - 8.0 * math.pi * G * rh * rh * v(phi0))
    mu = delta = 0.0  # WL 1413-1414
    if record is not None:
        # WL 1530 leaves the slope at the horizon unrecorded; it is dphi by construction.
        record[0].append(phi)
        record[1].append(dphi)
        record[2].append(mu)
        record[3].append(delta)
    # WL 1421-1427: first step with ddphi = 0.
    mu = four_pi * rh * rh * v(phi) * dr
    delta = four_pi * G * rh * dphi * dphi * dr
    phi = phi + dphi * dr
    steps = 0
    frozen = 0
    try:
        # WL 1429 / 1538: roll on until the field turns around, comes back to the
        # barrier or passes the false vacuum.
        while (sign * dphi <= 0.0 or sign * (phi - phi_bar) >= 0.0) and sign * (phi - phi_fv) >= 0.0:
            steps += 1
            r = rh + steps * dr  # WL 1435
            cphi, cdphi, cmu = phi, dphi, mu
            f = 1.0 - two_g * (mu_minus + cmu) / r
            vc, dvc = v(cphi), dv(cphi)
            if not (isfinite(vc) and isfinite(dvc)):
                raise ValueError(f"V or grad_V is not finite at phi = {cphi:.6g} (reached by the shooting).")
            dmu = four_pi * r * r * (0.5 * f * cdphi * cdphi + vc)  # WL 1435
            ddelta = four_pi * G * r * cdphi * cdphi  # WL 1436
            # WL 1437 / 1553.
            ddphi = (
                dvc
                - (
                    (two_g * (mu_minus + cmu) - two_g * r * dmu) / (r * r) * cdphi
                    + 2.0 / r * f * cdphi
                    + ddelta * f * cdphi
                )
            ) / f
            if record is not None:
                record[0].append(phi)
                record[1].append(dphi)
                record[2].append(mu)
                record[3].append(delta)
            mu = cmu + dmu * dr
            delta += ddelta * dr
            dphi = cdphi + ddphi * dr
            phi = cphi + cdphi * dr  # WL 1438-1441
            if not (isfinite(dphi) and isfinite(mu) and isfinite(phi)):
                raise RuntimeError(
                    f"The evolution became non-finite at r = {r:.6g} (f = {f:.6g}): f(r) vanished "
                    "or the step is too large.  Check that the horizon is regular "
                    "(1 - 4 pi rh^2 V(phi0) > 0) and decrease step_size."
                )
            frozen = frozen + 1 if phi == cphi else 0
            if frozen >= _FROZEN_LIMIT:
                break
    except ZeroDivisionError:
        raise RuntimeError(
            f"f(r) = 0 at r = {rh + steps * dr:.6g}: the integration reached a horizon.  "
            "Check that the horizon is regular (1 - 4 pi rh^2 V(phi0) > 0) and decrease step_size."
        ) from None
    return phi, dphi, steps


def _find_initial_point(v, dv, phi_tv, phi_fv, phi_bar, dr, tol, times, mu_minus, G, rh,
                        on_progress, verbose):
    """Shooting search for the field value ``phi0`` at the horizon (WL 1400-1449).

    Returns ``(phi0, steps, converged)``; ``steps`` is the number of integration
    steps of the last trajectory (WL ``j``).
    """
    sign = 1.0 if phi_tv > phi_fv else -1.0  # WL 1402
    dphi = 1.0  # WL 1404
    weib = weit = 1  # WL 1405
    weight = weib / (weib + weit)
    phi = phi_tv + weight * (phi_bar - phi_tv)  # WL 1406
    phi0, steps, iteration = phi, 0, 0
    # WL 1408: repeat until the trajectory stops at the false vacuum within tol.
    while (abs(phi - phi_fv) >= tol or abs(dphi) >= tol) and math.log2(weib + weit) <= times:
        weight = weib / (weib + weit)
        phi0 = phi_tv + weight * (phi_bar - phi_tv)  # WL 1410
        phi, dphi, steps = _evolve(v, dv, phi0, sign, phi_fv, phi_bar, dr, mu_minus, G, rh)
        iteration += 1
        # WL 1444, with the ``sign`` factor of WL 1385-1386: overshooting moves phi0
        # towards the barrier, undershooting towards the true vacuum.
        # WL 1444 reads ``dphi < 0``: overshooting moves phi0 towards the barrier,
        # undershooting towards the true vacuum.  That only works for phi_tv > phi_fv;
        # the ``sign`` factor of WL 1385-1386 (the scheme of the scalar branch) keeps
        # the search direction right for phi_tv < phi_fv as well.
        if dphi * sign < 0.0:
            weib, weit = 2 * weib + 1, 2 * weit - 1
        else:
            weib, weit = 2 * weib - 1, 2 * weit + 1
        report(on_progress, verbose, "shoot", iteration=iteration, phi0=phi0, steps=steps,
               phi=phi, dphi=dphi)
    # WL 1445 tests the hard-coded 100, not ``times``.
    reached = abs(phi - phi_fv) < tol and abs(dphi) < tol
    return phi0, steps, reached and math.log2(weib + weit) <= 100


def _record_bounce(v, dv, sign, phi_fv, phi_bar, dr, phi0, steps, mu_minus, G, rh):
    """Re-integrate from ``phi0`` and record the profile (WL 1509-1572).

    Returns the arrays ``r, phi, dphi, mu, delta, dM, f`` of :class:`GravityResult`.
    """
    columns = [], [], [], []
    _, _, recorded = _evolve(v, dv, phi0, sign, phi_fv, phi_bar, dr, mu_minus, G, rh, columns)
    if recorded != steps:
        raise RuntimeError("The number of integration steps changed between the two integrations; V must be deterministic.")
    count = steps - 2  # WL 1559-1563: the first j - 2 recorded points
    if count < 4:
        raise ValueError(f"The trajectory stopped after only {steps} steps; decrease step_size")
    r = rh + dr * np.arange(count)
    phi, dphi, mu, delta = (np.array(column[:count]) for column in columns)
    return {
        "r": r,
        "phi": phi,
        "dphi": dphi,
        "mu": mu,
        "delta": delta,
        "dM": mu - (4.0 * math.pi / 3.0) * np.array([v(x) for x in phi]) * r**3,  # WL 1562
        "f": 1.0 - 2.0 * G * (mu_minus + mu) / r,  # WL 1563
    }


# -------------------------------------------------------------------- actions


def _thin_wall_action(dM: float, mu_minus: float, G: float) -> float:
    """Tunnelling action in the thin-wall limit, ``(A_fv - A_tv) / (4 G)`` (WL 1594)."""
    return 8.0 * math.pi * G * (mu_minus + dM / 2.0) * dM


def _gravity_action(v, v_fv, data, G: float, mu_minus: float, rh: float) -> float:
    """``BE`` of WL 148-151 and 162 on splines of the recorded profile.

    ``sqrt(det g) = r^2 sin(theta) e^{Delta(r)}`` (WL 153-160), so the angle
    integrals give ``4 pi``.
    """
    r = data["r"]
    phi_spline = make_spline(r, data["phi"])
    slope = phi_spline.derivative()
    mu_spline = make_spline(r, data["mu"])
    delta_spline = make_spline(r, data["delta"])
    two_g = 2.0 * G

    def integrand(x: float) -> float:
        # WL 150: Gravityf[r] = 1 - 2 G mu[r] / r.
        metric = 1.0 - two_g * float(mu_spline(x)) / x
        dphi = float(slope(x))
        return x * x * math.exp(float(delta_spline(x))) * (
            metric * dphi * dphi + 3.0 * (v(float(phi_spline(x))) - v_fv)
        )

    integral = quad(integrand, rh, float(r[-1]), epsabs=0.0, epsrel=1e-8, limit=200)[0]
    return 8.0 * math.pi * G * mu_minus * 4.0 * math.pi * integral


# ---------------------------------------------------------------------- result


def _new_figure():
    """New matplotlib figure that does not need pyplot or a GUI backend."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as error:
        raise ImportError(
            "The plot keys need matplotlib (pip install matplotlib); "
            "the profiles are available in result.data."
        ) from error
    figure = Figure()
    FigureCanvasAgg(figure)
    return figure


@dataclasses.dataclass
class GravityResult:
    """Result of :func:`gravity_tunneling`, the Mathematica ``resultfunction`` (WL 163-167).

    Attributes:
        action: Euclidean action ``BE`` (WL 162).
        thin_wall_action: Thin-wall action ``B`` (WL 1594).
        converged: Whether the shooting reached ``tol`` at the false vacuum.
        data: Recorded profiles, one 1-D array per key, all sampled at ``data["r"]``
            (WL 1559-1563): ``r``, ``phi``, ``dphi``, ``mu``, ``delta``, ``dM``, ``f``.
        diagnostics: ``phi0`` (field at the horizon), ``n_steps`` (integration steps),
            ``barrier``, ``rh``, ``G`` and ``r_max`` (last recorded radius).
    """

    action: float
    thin_wall_action: float
    converged: bool
    data: dict[str, np.ndarray] = dataclasses.field(repr=False)
    diagnostics: dict = dataclasses.field(repr=False)

    def __call__(self, key: str):
        """``result("Action")``: Mathematica style access, see :meth:`__getitem__`."""
        return self[key]

    def __getitem__(self, key: str):
        """``result[key]`` for "Action", "ThinAction", "ScalarBounce", "GravityBounce".

        The two plot keys build a matplotlib figure: ``"ScalarBounce"`` shows
        ``phi(r)``, ``"GravityBounce"`` a 2x2 panel of ``mu(r)``, ``f(r)``,
        ``dM(r)`` and ``Delta(r)`` (WL 140-146).
        """
        if key == "Action":
            return self.action
        if key == "ThinAction":
            return self.thin_wall_action
        if key == "ScalarBounce":
            figure = _new_figure()
            axis = figure.subplots()
            axis.plot(self.data["r"], self.data["phi"])
            axis.set_xlabel("r")
            axis.set_ylabel("φ")
            return figure
        if key == "GravityBounce":
            figure = _new_figure()
            axes = figure.subplots(2, 2)
            # WL 146: GraphicsGrid[{{P2 (mu), P5 (f)}, {P4 (dM), P3 (Delta)}}].
            for axis, name, label in zip(axes.flat, ("mu", "f", "dM", "delta"), ("μ", "f", "dM", "Δ")):
                axis.plot(self.data["r"], self.data[name])
                axis.set_xlabel("r")
                axis.set_ylabel(label)
            figure.tight_layout()
            return figure
        raise KeyError(
            f"Unknown key {key!r}; use 'Action', 'ThinAction', 'ScalarBounce' or 'GravityBounce'."
        )


# ----------------------------------------------------------------------- main


def gravity_tunneling(V, true_vacuum, false_vacuum, mu_minus, *, barrier=None, times_to_find=100,
                      tol=1e-3, step_size=1e-5, G=None, m_planck=M_PLANCK, grad_V=None,
                      verbose=False, on_progress=None) -> GravityResult:
    """Bounce profile and action of a true-vacuum bubble around a black hole.

    Mirrors ``GravityTunneling`` (WL 130-167): the profile is shot from the
    horizon ``rh = 2 G mu_minus`` of a Schwarzschild-de Sitter like geometry.

    Args:
        V: Potential ``V(phi)`` of one field.  Its derivative is ``grad_V`` if given,
            the exact spline derivative if ``V`` is a scipy ``PPoly`` and a central
            finite difference otherwise.
        true_vacuum: Field value of the true vacuum (the deeper minimum of V).
        false_vacuum: Field value of the false vacuum.
        mu_minus: Black hole mass parameter; the horizon is at ``rh = 2 G mu_minus``.
        barrier: Field value of the top of the barrier; None takes the maximum of V
            between the vacua.
        times_to_find: Maximum number of shooting iterations (WL ``TimesToFind``).
        tol: Requested accuracy of the field and of its slope at the false vacuum (WL ``Tol``).
        step_size: Integration step in r (WL ``StepSize``); the forward Euler scheme
            needs it well below the variation scale of the profile.
        G: Newton constant; None uses ``1 / (8 pi m_planck**2)`` (WL 74).
        m_planck: Reduced Planck mass in GeV (WL 75).
        grad_V: Optional ``dV / dphi``.
        verbose: Print progress information.
        on_progress: Optional callback ``on_progress(stage, info)``.

    Returns:
        GravityResult: ``action``, ``thin_wall_action``, ``converged``, the recorded
        ``data`` and ``diagnostics``; ``result("Action")`` etc. gives Mathematica
        style access, including the plot keys.

    Raises:
        ValueError: Inconsistent arguments: ``V`` not finite at the vacua, the true
            vacuum not below the false one, ``mu_minus`` or ``step_size`` not
            positive, too few recorded points.
        RuntimeWarning: The shooting did not reach ``tol`` within ``times_to_find``
            iterations; ``converged`` is then False and the result may be incorrect.
        RuntimeError: The integration broke down (non-finite state or ``f(r) = 0``).
    """
    phi_tv, phi_fv = float(true_vacuum), float(false_vacuum)
    mu_minus, step, tol = float(mu_minus), float(step_size), float(tol)
    if not mu_minus > 0.0:
        raise ValueError("mu_minus must be positive")
    if not step > 0.0:
        raise ValueError("step_size must be positive")
    if not tol > 0.0:
        raise ValueError("tol must be positive")
    if phi_tv == phi_fv:
        raise ValueError("true_vacuum and false_vacuum must differ")
    if G is None:
        G = 1.0 / (8.0 * math.pi * float(m_planck) ** 2)  # WL 74
    G = float(G)
    if not G > 0.0:
        raise ValueError("G must be positive: the integration starts at the horizon rh = 2 G mu_minus")
    rh = 2.0 * G * mu_minus  # WL 77
    if not rh > 0.0:
        raise ValueError("G * mu_minus underflows; increase G or mu_minus")

    v = _scalar(V)
    v_tv, v_fv = v(phi_tv), v(phi_fv)
    if not (math.isfinite(v_tv) and math.isfinite(v_fv)):
        raise ValueError("V is not finite at the vacua")
    if v_tv >= v_fv:
        raise ValueError("V(true_vacuum) must be smaller than V(false_vacuum)")
    dv = _scalar(scalar_derivative(V, grad_V))

    left, right = min(phi_tv, phi_fv), max(phi_tv, phi_fv)  # WL 133-134
    if barrier is None:
        phi_bar = maximize_scalar(v, left, right)[0]  # WL 135
    else:
        phi_bar = float(barrier)
        if not math.isfinite(phi_bar):
            raise ValueError("barrier must be finite")
    report(on_progress, verbose, "barrier", barrier=phi_bar, rh=rh)

    phi0, steps, converged = _find_initial_point(  # WL 137
        v, dv, phi_tv, phi_fv, phi_bar, step, tol, times_to_find, mu_minus, G, rh, on_progress, verbose
    )
    if converged:  # WL 1447
        report(on_progress, verbose, "initial_point", converged=True, phi0=phi0, n_steps=steps)
    else:
        warnings.warn(
            "The loop cannot converge within the maximum number of steps.  Please increase the "
            "number of steps, decrease the step size and lower the convergence condition "
            "(times_to_find, step_size, tol).  The result may be incorrect.",
            RuntimeWarning, stacklevel=2,
        )
        report(on_progress, verbose, "initial_point", converged=False, phi0=phi0, n_steps=steps)

    data = _record_bounce(v, dv, 1.0 if phi_tv > phi_fv else -1.0, phi_fv, phi_bar, step, phi0,
                          steps, mu_minus, G, rh)  # WL 138
    dM = float(data["dM"][-1])  # WL 139
    thin_wall = _thin_wall_action(dM, mu_minus, G)  # WL 147
    action = _gravity_action(v, v_fv, data, G, mu_minus, rh)  # WL 162
    report(on_progress, verbose, "action", action=action, thin_wall_action=thin_wall, dM=dM)
    return GravityResult(action, thin_wall, converged, data, {
        "phi0": phi0, "n_steps": steps, "barrier": phi_bar, "rh": rh, "G": G,
        "r_max": float(data["r"][-1]),
    })
