"""VacuumTunneling: bounce solutions with a field-dependent renormalization factor.

Python port of the Mathematica package https://github.com/bhhua/VacuumTunneling
(arXiv:2501.15236).

    from vacuumtunneling import tunneling
    result = tunneling(V, Z, false_vacuum, true_vacuum)
    bounce, action = result          # or result.bounce, result.action, result.r_max
"""
from .api import Options, tunneling
from .common import BounceResult, find_minima_1d, maximize_scalar, tabulate

__all__ = [
    "BounceResult",
    "Options",
    "find_minima_1d",
    "gravity_tunneling",
    "maximize_scalar",
    "tabulate",
    "tunneling",
]


def __getattr__(name):
    if name == "gravity_tunneling":
        from .gravity import gravity_tunneling

        return gravity_tunneling
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
