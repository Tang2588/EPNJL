"""Single-field example of the Mathematica README, in Python.

Run from the project root:
    PYTHONPATH=. python examples/readme_single_field.py [--plot]
"""
import sys

from vacuumtunneling import find_minima_1d, tunneling


def V(x):
    return -x**2 + x**3 + 2.0 * x**4


def Z(x):
    return x**2 + 1.0


def main(show_plot: bool = False) -> None:
    # README: tv and fv are the two roots of V'(x) = 0 other than the barrier at x = 0.
    minima = find_minima_1d(V, -1.5, 1.0)
    tv = min(minima, key=lambda minimum: minimum[1])[0]
    fv = next(point for point, _ in minima if point != tv)

    result = tunneling(V, Z, tv, fv)
    print(f"true vacuum  = {tv:.6f}")
    print(f"false vacuum = {fv:.6f}")
    print(f"r_max = {result.r_max:.4f}   (README: 7.57)")
    print(f"S_E   = {result.action:.4f}   (README: 102.351)")

    if show_plot:
        import matplotlib.pyplot as plt
        import numpy as np

        radius = np.linspace(0.0, result.r_max, 400)
        plt.plot(radius, result.bounce(radius))
        plt.xlabel("r")
        plt.ylabel(r"$\phi$")
        plt.grid(True)
        plt.show()


if __name__ == "__main__":
    main("--plot" in sys.argv)
