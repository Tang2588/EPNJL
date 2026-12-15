"""Top-level entry point mirroring the Mathematica ``Tunneling`` function (WL 90-123)."""
from __future__ import annotations

import dataclasses
import warnings
from typing import Callable

import numpy as np

from .common import BounceResult, maximize_scalar, tabulate


@dataclasses.dataclass
class Options:
    """Options of :func:`tunneling`: same names and defaults as the Mathematica ones (WL 28-38).

    Attributes:
        dimension: Dimension D of spacetime.
        times_to_find: Maximum number of shooting iterations (each is a bisection step).
        times_to_deform: Maximum number of path deformations (several fields).
        relative_accuracy: Requested accuracy of the bounce at the false vacuum.
        numerical_potential: V is only known numerically.  One field: V is tabulated on
            1000 intervals and splined (WL ``InterpolationInArea``).  Several fields with
            a shared Z: the finite-difference variant of the path deformation is used.
        numerical_renormalization: Same as ``numerical_potential`` for Z.
        points_number: Number of points on the path (several fields).
        barrier_between_vacuums: Barrier position; None finds it automatically.
        step_scale: Multiplier of the integration step.
        initial_path: Initial path for two fields with separate Z: "line" or "div".
        verbose: Print progress information.
        on_progress: Optional callback ``on_progress(stage, info)``.
    """

    dimension: int = 4
    times_to_find: int = 50
    times_to_deform: int = 20
    relative_accuracy: float = 1.0 / 100.0
    numerical_potential: bool = False
    numerical_renormalization: bool = False
    points_number: int = 100
    barrier_between_vacuums: float | None = None
    step_scale: float = 1.0
    initial_path: str = "line"
    verbose: bool = False
    on_progress: Callable | None = None


def _constant(value) -> Callable:
    value = float(value)
    return lambda point: value


def _make_options(options: dict) -> Options:
    try:
        return Options(**options)
    except TypeError as error:
        names = ", ".join(field.name for field in dataclasses.fields(Options))
        raise TypeError(f"{error}. Valid options are: {names}") from None


def _is_vector(value) -> bool:
    return np.ndim(value) == 1


def _solve_single_field(V, Z, vacuum1, vacuum2, opts: Options) -> BounceResult:
    """One field: order the vacua, tabulate V / Z if requested, shoot (WL 93-98)."""
    from .single_field import solve_single_field

    values = (float(V(vacuum1)), float(V(vacuum2)))
    if not all(np.isfinite(values)):
        raise ValueError("V is not finite at the vacua")
    if values[0] == values[1]:
        raise ValueError("The two vacua have the same potential value")
    tv, fv = (vacuum1, vacuum2) if values[0] < values[1] else (vacuum2, vacuum1)
    tv, fv = float(tv), float(fv)

    # WL 1164-1165: barrier and the supercooling rule fix the tabulation range.
    barrier = opts.barrier_between_vacuums
    if barrier is None:
        barrier, _ = maximize_scalar(V, min(tv, fv), max(tv, fv))
    if abs(tv - barrier) > 10.0 * abs(barrier - fv):
        phi_max = 10.0 * (barrier - fv) + fv
    else:
        phi_max = tv

    Z_func = Z if callable(Z) else _constant(Z)
    V_used = tabulate(V, fv, phi_max) if opts.numerical_potential else V
    Z_used = tabulate(Z_func, fv, phi_max) if opts.numerical_renormalization else Z_func

    result = solve_single_field(
        V_used, Z_used, tv, fv,
        dimension=opts.dimension, times_to_find=opts.times_to_find,
        relative_accuracy=opts.relative_accuracy, step_scale=opts.step_scale,
        barrier=float(barrier), verbose=opts.verbose, on_progress=opts.on_progress,
    )
    if not result.converged:
        warnings.warn(
            "Fail to find within given times. The result may be incorrect. "
            "Please increase option 'TimesToFind' or reduce 'RelativeAccuracy'.",
            RuntimeWarning, stacklevel=3,
        )
    return result


def tunneling(V, Z, vacuum1, vacuum2, **options) -> BounceResult:
    """Bounce solution and Euclidean action for tunnelling between two vacua.

    Args:
        V: Potential.  Scalar callable ``V(phi)`` for one field, or ``V(point)``
            with ``point`` a length-n vector for n fields.
        Z: Renormalization factor.  One field: a scalar callable or a number.
            Several fields: a number or one callable ``Z(point)`` shared by all
            fields, or a list of two per-field callables ``[Z1, Z2]``.
        vacuum1, vacuum2: The vacua: two floats, or two sequences of length n.
            They are ordered by potential value (the deeper one is the true vacuum).
        **options: See :class:`Options`.

    Returns:
        :class:`~vacuumtunneling.common.BounceResult`: ``result.bounce`` maps the
        radius to the field value(s) and ``result.action`` is S_E, both in the
        units of ``V``.  ``bounce, action = result`` also works.

    Raises:
        ValueError: The vacua are inconsistent with V, or the number of fields
            does not match the vacua.
        NotImplementedError: More than two fields with separate Z factors.
    """
    opts = _make_options(options)

    if not _is_vector(vacuum1) and not _is_vector(vacuum2):
        return _solve_single_field(V, Z, vacuum1, vacuum2, opts)

    if not (_is_vector(vacuum1) and _is_vector(vacuum2)) or len(vacuum1) != len(vacuum2):
        raise ValueError("Number of fields has to be same as dimension of vacuums.")
    nfields = len(vacuum1)
    if nfields < 2:
        raise ValueError("Give the vacua as scalars for a single field.")

    common_kwargs = dict(
        dimension=opts.dimension, times_to_find=opts.times_to_find,
        times_to_deform=opts.times_to_deform, relative_accuracy=opts.relative_accuracy,
        step_scale=opts.step_scale, points_number=opts.points_number,
        verbose=opts.verbose, on_progress=opts.on_progress,
    )

    if isinstance(Z, (list, tuple)) or (isinstance(Z, np.ndarray) and Z.ndim > 0):
        # WL 115-122: one renormalization factor per field.
        if len(Z) != nfields:
            raise ValueError("Number of fields has to be same as dimension of vacuums.")
        if nfields != 2:
            raise NotImplementedError("Separate Z factors are only supported for two fields.")
        from .two_field import tunneling_two_field

        factors = [factor if callable(factor) else _constant(factor) for factor in Z]
        return tunneling_two_field(V, factors[0], factors[1], vacuum1, vacuum2,
                                   initial_path=opts.initial_path, **common_kwargs)

    # WL 99-114: one Z shared by all fields; either numerical flag selects the
    # finite-difference variant (nT2) in the Mathematica package.
    from .multi_field import tunneling_multi_field

    Z_func = Z if callable(Z) else _constant(Z)
    return tunneling_multi_field(
        V, Z_func, vacuum1, vacuum2,
        barrier=opts.barrier_between_vacuums,
        numerical=opts.numerical_potential or opts.numerical_renormalization,
        **common_kwargs,
    )


__all__ = ["Options", "tunneling"]
