"""PNJL-model example: Python port of the Mathematica notebook ``ExampleOfPNJL.nb``.

The notebook is the appendix code of arXiv:2501.15236: the chiral phase
transition of the Polyakov-loop extended Nambu--Jona-Lasinio model at the
supercooling temperature ``temp = 0.12182``, tunnelling between the chirally
broken true vacuum and the restored false vacuum.

Notebook reference outputs (Out[25] / Out[32]):
    single field along the gradient path: bounce domain {0, 221.27275382353025},
        action 17.186183736898606
    two fields: bounce domain {0, 219.4110468130925}, action 17.28754712108167

Run from the project root:
    PYTHONPATH=. python examples/pnjl.py
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import brentq, newton

# ---------------------------------------------------------------- parameters
# Notebook cell "Parameter setting" (lines 35-50).
LAMBDA = 0.93
GS = 3.84
GD = -90.65
A0, A1, A2, B3 = 3.51, -2.47, 15.2, -1.75
TC = 0.178
TEMP = 0.12182  # notebook In[19]

SIGMA_FALSE = 1e-6  # notebook \[Sigma]F


def a_of_t(t: float) -> float:
    return A0 + A1 * (TC / t) + A2 * (TC / t) ** 2


def b_of_t(t: float) -> float:
    return B3 * (TC / t) ** 3


def m_sigma(x: float) -> float:
    """Notebook M[x] = x - GD x^2 / (8 GS^2)."""
    return x - GD / (8.0 * GS**2) * x**2


# ------------------------------------------------------------- potential
def v_polyakov(loop: float, t: float) -> float:
    """Notebook Vp: T^4 (-a l^2 / 2 + b log(1 - 6 l^2 - 3 l^4 + 8 l^3))."""
    argument = 1.0 - 6.0 * loop**2 - 3.0 * loop**4 + 8.0 * loop**3
    return t**4 * (-a_of_t(t) * loop**2 / 2.0 + b_of_t(t) * math.log(argument))


def v_sigma(x: float) -> float:
    return 3.0 / (8.0 * GS) * x**2 - GD / (16.0 * GS**3) * x**3


def v_cw(x: float) -> float:
    """Notebook Vcw: the Coleman-Weinberg term of the fermion determinant."""
    mass = m_sigma(x)
    return -9.0 / (16.0 * math.pi**2) * (
        LAMBDA**4 * math.log1p(mass**2 / LAMBDA**2)
        - mass**4 * math.log1p(LAMBDA**2 / mass**2)
        + LAMBDA**2 * mass**2
    )


def _fermion_log(r: float, mass: float, loop: float, t: float) -> float:
    """Notebook f: log(1 + e^{-3E} + 3 l e^{-E} + 3 l e^{-2E}), E = sqrt(r^2+(M/T)^2)."""
    energy = math.hypot(r, mass / t)
    return math.log1p(math.exp(-3.0 * energy) + 3.0 * loop * math.exp(-energy)
                      + 3.0 * loop * math.exp(-2.0 * energy))


def _vm_integral(mass: float, loop: float, t: float) -> float:
    value, _ = quad(lambda r: r**2 * _fermion_log(r, mass, loop, t),
                    0.0, np.inf, epsrel=1e-9, limit=300)
    return value


def build_vm_spline(m_max: float = 0.22, loop_max: float = 0.26,
                    n_m: int = 81, n_loop: int = 105, t: float = TEMP) -> RectBivariateSpline:
    """Spline of the thermal fermion integral I(M, l) on a (M, l) grid.

    The notebook evaluates the integral inside every Veff call and additionally
    tabulates Veff itself on a 451 x 450 grid (its dataVi); the spline plays the
    same role at a fraction of the cost.
    """
    mass_grid = np.linspace(1e-8, m_max, n_m)
    loop_grid = np.linspace(0.0, loop_max, n_loop)
    values = np.array([[_vm_integral(mass, loop, t) for loop in loop_grid] for mass in mass_grid])
    return RectBivariateSpline(mass_grid, loop_grid, values, kx=3, ky=3)


def _spline_at(spline: RectBivariateSpline, mass: float, loop: float,
               dx: int = 0, dy: int = 0) -> float:
    """Scalar value of a RectBivariateSpline at a point (it returns a (1, 1) array)."""
    return float(spline(mass, loop, dx=dx, dy=dy)[0, 0])


def make_veff(spline: RectBivariateSpline):
    """Veff(x, l, T) using the thermal-integral spline (notebook Veff)."""

    def veff(x: float, loop: float, t: float) -> float:
        return v_sigma(x) + v_cw(x) + v_polyakov(loop, t) \
            - 6.0 * t**4 / math.pi**2 * _spline_at(spline, m_sigma(x), loop)

    return veff


# ---------------------------------------------------------------- gradients
def _dm_dx(x: float) -> float:
    return 1.0 - GD / (4.0 * GS**2) * x


def dv_sigma(x: float) -> float:
    return 3.0 * x / (4.0 * GS) - 3.0 * GD / (16.0 * GS**3) * x**2


def dv_cw(x: float) -> float:
    mass = m_sigma(x)
    mass_p = _dm_dx(x)
    log2 = math.log1p(LAMBDA**2 / mass**2)
    term_l1 = LAMBDA**4 * (2.0 * mass * mass_p / LAMBDA**2) / (1.0 + mass**2 / LAMBDA**2)
    # d(M^4 L2)/dx with dL2/dM = -2 Lambda^2 / (M (M^2 + Lambda^2)).
    term_l2 = 4.0 * mass**3 * mass_p * log2 - 2.0 * mass**3 * LAMBDA**2 * mass_p / (mass**2 + LAMBDA**2)
    return -9.0 / (16.0 * math.pi**2) * (term_l1 - term_l2 + 2.0 * LAMBDA**2 * mass * mass_p)


def _dvm_dloop(mass: float, loop: float, t: float) -> float:
    """d/dl of the thermal integral: -6 T^4/pi^2 * J with the notebook kernel."""
    ratio = mass / t

    def kernel(r: float) -> float:
        energy = math.hypot(r, ratio)
        Fermi_b, Fermi_c = math.exp(-energy), math.exp(-2.0 * energy)
        numerator = 3.0 * (Fermi_b + Fermi_c)
        return r**2 * numerator / (1.0 + math.exp(-3.0 * energy) + 3.0 * loop * (Fermi_b + Fermi_c))

    value, _ = quad(kernel, 0.0, np.inf, epsrel=1e-9, limit=300)
    return -6.0 * t**4 / math.pi**2 * value


def make_dveff(spline: RectBivariateSpline):
    """Return (dVeff/dx, dVeff/dl) callables matching the notebook D[Veff, x] / D[Veff, l]."""

    def dveff_dx(x: float, loop: float, t: float) -> float:
        mass = m_sigma(x)
        thermal = -6.0 * t**4 / math.pi**2 * _spline_at(spline, mass, loop, dx=1, dy=0) * _dm_dx(x)
        return dv_sigma(x) + dv_cw(x) + thermal

    def dveff_dloop(x: float, loop: float, t: float) -> float:
        a_t, b_t = a_of_t(t), b_of_t(t)
        argument = 1.0 - 6.0 * loop**2 - 3.0 * loop**4 + 8.0 * loop**3
        d_argument = -12.0 * loop - 12.0 * loop**3 + 24.0 * loop**2
        thermal = _dvm_dloop(m_sigma(x), loop, t)
        return t**4 * (-a_t * loop + b_t * d_argument / argument) + thermal

    return dveff_dx, dveff_dloop


# ------------------------------------------------- loop functions and Z
def _fermi(energy: float) -> float:
    """Notebook ``1/(1 + Exp[E])``: the Fermi factor with the large-E limit
    Exp[-E] spelled out so the huge quad sample points cannot overflow."""
    if energy < 700.0:
        return 1.0 / (1.0 + math.exp(energy))
    return math.exp(-energy) if energy < 1400.0 else 0.0


def _inv_cosh_plus1(energy: float) -> float:
    """Notebook ``1/(1 + Cosh[E])`` with the large-E limit 2 Exp[-E]."""
    if energy < 350.0:
        return 1.0 / (1.0 + math.cosh(energy))
    return 2.0 * math.exp(-energy) if energy < 1400.0 else 0.0


def _inv_cosh_plus1_sq(energy: float) -> float:
    """Notebook ``1/(1 + Cosh[E])^2`` with the large-E limit 4 Exp[-2E]."""
    if energy < 350.0:
        return 1.0 / (1.0 + math.cosh(energy)) ** 2
    return 4.0 * math.exp(-2.0 * energy) if energy < 700.0 else 0.0


def _l_a(x: float, t: float) -> float:
    ratio = m_sigma(x) / t

    def kernel(y: float) -> float:
        energy = math.hypot(y, ratio)
        # The notebook weights are 1/(1 + Exp[E]) and 1/(1 + Cosh[E]) throughout;
        # multiply instead of dividing so the extreme sample points stay finite.
        return y**2 / energy**3 * _fermi(energy) \
            + 0.5 * y**2 / energy**2 * _inv_cosh_plus1(energy)

    value, _ = quad(kernel, 0.0, np.inf, epsrel=1e-9, limit=300)
    return -value / (4.0 * math.pi**2)


def _l_b(x: float, t: float) -> float:
    mass, ratio = m_sigma(x), m_sigma(x) / t

    def kernel(y: float) -> float:
        energy = math.hypot(y, ratio)
        denominator = _inv_cosh_plus1(energy)
        return 3.0 * y**2 / energy**5 * _fermi(energy) \
            + 1.5 * y**2 / energy**4 * denominator + 0.5 * y**2 / energy**5 * denominator

    value, _ = quad(kernel, 0.0, np.inf, epsrel=1e-9, limit=300)
    return mass**2 / (16.0 * math.pi**2 * t**2) * value


def _l_c(x: float, t: float) -> float:
    mass, ratio = m_sigma(x), m_sigma(x) / t

    def kernel(y: float) -> float:
        energy = math.hypot(y, ratio)
        denominator = _inv_cosh_plus1(energy)
        return 15.0 * y**2 / energy**7 * _fermi(energy) \
            + 7.5 * y**2 / energy**6 * denominator \
            + 3.0 * y**2 / energy**5 * math.tanh(energy / 2.0) * denominator \
            + 0.5 * y**2 / energy**4 * denominator \
            - 1.5 * y**2 / energy**4 * _inv_cosh_plus1_sq(energy)

    value, _ = quad(kernel, 0.0, np.inf, epsrel=1e-9, limit=300)
    return -mass**4 / (96.0 * math.pi**2 * t**4) * value


def _a0(x: float) -> float:
    mass = m_sigma(x)
    return (math.log1p(LAMBDA**2 / mass**2) - LAMBDA**2 / (LAMBDA**2 + mass**2)) / (16.0 * math.pi**2)


def _b0(x: float) -> float:
    mass = m_sigma(x)
    return -LAMBDA**4 / (32.0 * math.pi**2 * (LAMBDA**2 + mass**2) ** 2)


def _c0(x: float) -> float:
    mass = m_sigma(x)
    return (3.0 * mass**2 * LAMBDA**4 + LAMBDA**6) / (96.0 * math.pi**2 * (LAMBDA**2 + mass**2) ** 3)


def z_factor(x: float, t: float) -> float:
    """Notebook Z: the wave-function renormalization of the sigma field."""
    loop_a, loop_b, loop_c = _l_a(x, t), _l_b(x, t), _l_c(x, t)
    combination = -2.0 * _a0(x) + 2.0 * _b0(x) + 8.0 * _c0(x) \
        - 2.0 * loop_a + 2.0 * loop_b + 8.0 * loop_c
    coefficient = 1.0 - GD / (4.0 * GS**2) * x
    return 1.0 / (-9.0 * coefficient**2 * combination)


# ------------------------------------------------------- notebook workflow
def gradient_path(t: float = TEMP, points: int = 501, sigma_max: float = 0.2):
    """Notebook datal\\[Sigma] / l\\[Sigma]: solve dVeff/dl = 0 for l(sigma).

    Returns ``(sigmas, CubicSpline)``; the spline plays the role of the
    notebook's ``Interpolation[datal\\[Sigma]]``.
    """
    sigmas = np.linspace(0.0, sigma_max, points)
    loops = []
    for sigma in sigmas:
        mass = m_sigma(float(sigma))

        def equation(loop: float, mass: float = mass) -> float:
            a_t, b_t = a_of_t(t), b_of_t(t)
            argument = 1.0 - 6.0 * loop**2 - 3.0 * loop**4 + 8.0 * loop**3
            d_argument = -12.0 * loop - 12.0 * loop**3 + 24.0 * loop**2
            return t**4 * (-a_t * loop + b_t * d_argument / argument) \
                + _dvm_dloop(mass, loop, t)

        # FindRoot[..., {l, 0}]: Newton from zero; bracket around the root instead.
        step = 0.02
        bracket = None
        low = 0.0
        f_low = equation(low)
        while step <= 1.0:
            high = step
            f_high = equation(high)
            if f_low * f_high < 0.0:
                bracket = (low, high)
                break
            low, f_low = high, f_high
            step += 0.02
        if bracket is None:
            raise RuntimeError(f"dVeff/dl has no root in (0, 1) at sigma = {sigma:.6g}")
        loops.append(brentq(equation, *bracket, xtol=1e-12))
    spline = CubicSpline(sigmas, loops)
    return sigmas, spline


def find_true_vacuum(spline: RectBivariateSpline, path: CubicSpline, t: float = TEMP) -> float:
    """Notebook In[23]: ``FindRoot[dVeff/dsigma == 0, {sigma, 0.2}]``.

    WL starts Newton from ``0.2``, which converges to the nontrivial (true
    vacuum) minimum; a bracketing root find would pick the sigma -> 0 minimum
    instead, so the same start is replicated with a secant search.
    """
    dveff_dx, dveff_dloop = make_dveff(spline)

    def equation(x: float) -> float:
        # WL D[Veff[x, l\[Sigma][x], t], x] is the TOTAL derivative along the
        # gradient path, including the l\[Sigma]'(x) chain term.
        loop = float(path(x))
        return dveff_dx(x, loop, t) + dveff_dloop(x, loop, t) * float(path(x, 1))

    try:
        root = float(newton(equation, 0.2, tol=1e-13, maxiter=200))
    except RuntimeError as error:
        raise RuntimeError("the sigma search from 0.2 did not converge; check the "
                           "potential and the gradient path") from error
    if not 1e-6 < root < 0.2:
        raise RuntimeError(f"the sigma search converged outside the path domain: {root!r}")
    return root


# Module-level caches so the tests and run() share one build.
_SPLINE: list[RectBivariateSpline] = []


def prepare(t: float = TEMP) -> RectBivariateSpline:
    if not _SPLINE:
        _SPLINE.append(build_vm_spline(t=t))
    return _SPLINE[0]


def run(t: float = TEMP) -> dict:
    """Execute the notebook's workflow and print the comparison with its outputs."""
    spline = prepare(t)
    veff = make_veff(spline)

    # Single point solution following the gradient path (notebook In[19]-In[25]).
    _sigmas, path = gradient_path(t)
    sigma_true = find_true_vacuum(spline, path, t)
    v_true = veff(sigma_true, float(path(sigma_true)), t)
    v_false = veff(SIGMA_FALSE, float(path(SIGMA_FALSE)), t)
    print(f"sigma_T = {sigma_true:.8f}   V(true) = {v_true:.8e}   V(false) = {v_false:.8e}")

    from vacuumtunneling import tunneling

    single = tunneling(
        lambda x: veff(x, float(path(x)), t), lambda x: z_factor(x, t),
        sigma_true, SIGMA_FALSE, dimension=3,
        numerical_potential=True, numerical_renormalization=True,
    )
    print(f"single field: r_max = {single.r_max:.6f} (notebook 221.27275382353025), "
          f"S = {single.action:.9f} (notebook 17.186183736898606)")

    # One point two-field tunneling solution (notebook In[26]-In[32]).
    loop_true = float(path(sigma_true)) * t
    loop_false = float(path(SIGMA_FALSE)) * t
    z_grid = np.arange(1, 501) / 2500.0  # notebook dataZi: i/2500, i = 1..500
    z_spline = CubicSpline(z_grid, [z_factor(float(x), t) for x in z_grid])

    two_field = tunneling(
        lambda point: veff(float(point[0]), float(point[1]), t),
        lambda point: float(z_spline(float(point[0]))),
        (sigma_true, loop_true), (SIGMA_FALSE, loop_false),
        dimension=3, points_number=500,
    )
    print(f"two fields:   r_max = {two_field.r_max:.6f} (notebook 219.4110468130925), "
          f"S = {two_field.action:.9f} (notebook 17.28754712108167)")
    return {"sigma_true": sigma_true, "single": single, "two_field": two_field}


if __name__ == "__main__":
    run()
