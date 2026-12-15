"""Super-cooling example of the Mathematica README (numerical potential), in Python.

The model is a classical-scale-invariant scalar coupled to another scalar:
    L = 1/2 (d phi)^2 + 1/2 (d X)^2 - lambda/4 phi^4 - g/2 X^2 phi^2.

Run from the project root:
    PYTHONPATH=. python examples/readme_supercooling.py [--plot] [--scan]

``--scan`` adds the S_3/T(T) table from T = 0.5 to 29 GeV (58 solves, a few minutes).
"""
import sys

import numpy as np
from scipy.integrate import quad

from vacuumtunneling import tunneling

lam = 1.0 / (16.0 * np.pi**2)
g = 1.0
mu = 100.0  # GeV
true_vacuum = mu
false_vacuum = 0.0


def _thermal_integrand(x: float, y: float) -> float:
    if x == 0.0:
        return 0.0
    return x**2 * np.log1p(-np.exp(-np.sqrt(x**2 + y)))


def thermal_term(y: float) -> float:
    """T^4 / (2 pi^2) * integral of x^2 log(1 - exp(-sqrt(x^2 + y))) dx."""
    value, _ = quad(_thermal_integrand, 0.0, np.inf, args=(y,), epsabs=0.0, epsrel=1e-10, limit=200)
    return value / (2.0 * np.pi**2)


def V3(phi: float, T: float) -> float:
    """README ``V3``: tree-level + loop potential plus the thermal term."""
    if phi == 0.0:
        return T**4 * thermal_term(0.0)
    loop = lam / 4.0 * phi**4 + g**2 * phi**4 / (64.0 * np.pi**2) * (np.log(g * phi**2 / mu**2) - 1.5)
    return loop + T**4 * thermal_term(g * phi**2 / T**2)


def M(phi: float, T: float) -> float:
    return (g * phi**2) ** 2 + g * T**2 / 6.0


def Z3(phi: float, T: float) -> float:
    return 1.0 - g**2 * phi**2 / (16.0 * np.pi**2 * M(phi, T) ** 2)


def main(show_plot: bool = False, scan: bool = False) -> None:
    # Bounce at T = 1 GeV in three dimensions with the numerical renormalization factor.
    temperature = 1.0
    result = tunneling(
        lambda phi: V3(phi, temperature), lambda phi: Z3(phi, temperature),
        true_vacuum, false_vacuum, dimension=3, numerical_potential=True,
    )
    print(f"T = {temperature} GeV: r_max = {result.r_max:.6g}, S_3 = {result.action:.6g}, "
          f"converged = {result.converged}")

    ratio = None
    if scan:
        # README: S_3 / T for T = 0.5, 1.0, ..., 29 GeV, without renormalization factor.
        print("\n   T (GeV)      S_3 / T")
        ratio = []
        for i in range(1, 59):
            temperature = i / 2.0
            step = tunneling(lambda phi, t=temperature: V3(phi, t), 1, true_vacuum, false_vacuum,
                             dimension=3, numerical_potential=True)
            ratio.append((temperature, step.action / temperature))
            print(f"  {temperature:7.2f}  {ratio[-1][1]:12.6g}")

    if show_plot:
        import matplotlib.pyplot as plt

        figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
        radius = np.linspace(0.0, result.r_max, 400)
        left.plot(radius, result.bounce(radius))
        left.set_xlabel("r")
        left.set_ylabel(r"$\phi$")
        left.set_title(r"bounce at $T = 1$ GeV")
        left.grid(True)
        if ratio is not None:
            temperatures, values = zip(*ratio)
            right.plot(temperatures, values, "o-", ms=3)
            right.set_xscale("log")
            right.set_yscale("log")
            right.set_xlabel("T")
            right.set_ylabel(r"$S_3/T$")
            right.grid(True, which="both")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main("--plot" in sys.argv, "--scan" in sys.argv)
