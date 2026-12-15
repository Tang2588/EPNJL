"""Two-field example of the Mathematica README, in Python.

Run from the project root:
    PYTHONPATH=. python examples/readme_two_field.py [--plot]
"""
import sys

from scipy.optimize import minimize

from vacuumtunneling import tunneling


def V2(h, s):
    return 0.1 * h**4 - 100.0 * h**2 + 0.3 * s**4 - 60.0 * s**2 + 3.0 * h**2 * s**2


def Zh(h, s):
    return -0.01 * (h**2 + 2.3 * s**2) + 7.0


def Zs(h, s):
    return -0.015 * (h**2 + 2.3 * s**2) + 11.0


def potential(point):
    return V2(point[0], point[1])


def main(show_plot: bool = False) -> None:
    # README: FindMinimum from {22.4, 0} and {0, 10}.
    fv2 = minimize(potential, [22.4, 0.0], method="BFGS", tol=1e-12).x
    tv2 = minimize(potential, [0.0, 10.0], method="BFGS", tol=1e-12).x
    print(f"false vacuum = {fv2}")
    print(f"true vacuum  = {tv2}")

    # Z = 1, then one renormalization factor per field.
    b1 = tunneling(potential, 1, fv2, tv2)
    b2 = tunneling(potential, [lambda p: Zh(p[0], p[1]), lambda p: Zs(p[0], p[1])], fv2, tv2)
    print(f"Z = 1:    r_max = {b1.r_max:.4f} (README plot range: 0.582), S_E = {b1.action:.4f}")
    print(f"Z = Zh,Zs: r_max = {b2.r_max:.4f} (README plot range: 0.228), S_E = {b2.action:.4f}")

    if show_plot:
        import matplotlib.pyplot as plt
        import numpy as np

        figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))

        radius = np.linspace(0.0, b2.r_max, 400)
        fields = b2.bounce(radius)
        left.plot(radius, fields[:, 0], label="h")
        left.plot(radius, fields[:, 1], label="s")
        left.set_xlabel("r")
        left.set_ylabel("field")
        left.legend()
        left.grid(True)

        h, s = np.linspace(-1.0, 24.0, 300), np.linspace(-1.0, 12.0, 300)
        grid_h, grid_s = np.meshgrid(h, s)
        right.contour(grid_h, grid_s, V2(grid_h, grid_s), levels=50, colors="k", linewidths=0.4)
        radius = np.linspace(0.0, b1.r_max, 400)
        path1 = b1.bounce(radius)
        right.plot(path1[:, 0], path1[:, 1], label="Z = 1")
        radius = np.linspace(0.0, b2.r_max, 400)
        path2 = b2.bounce(radius)
        right.plot(path2[:, 0], path2[:, 1], color="orange", linestyle="--", label="Z = Zh, Zs")
        right.scatter([tv2[0], fv2[0]], [tv2[1], fv2[1]], color="red", s=40, zorder=3)
        right.set_xlabel("h")
        right.set_ylabel("s")
        right.legend()
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main("--plot" in sys.argv)
