# VacuumTunneling (Python port)

Bounce solutions and Euclidean actions for vacuum tunnelling with a
field-dependent renormalization factor Z — a Python port of the Mathematica
package [bhhua/VacuumTunneling](https://github.com/bhhua/VacuumTunneling)
(arXiv:2501.15236).

The package evaluates

    S_E = (2 pi^(D/2) / Gamma(D/2)) * ∫ dr r^(D-1) [ Σ_i (dφ_i/dr)^2 / (2 Z_i) + V(φ) ]

together with the bounce equation that follows from it, for one field
(shooting), several fields with a shared Z (path deformation), two fields with
separate Z factors, and the gravity case (bubble around a black hole).

## Installation

No install step: keep the repository layout and run with the project root on
`PYTHONPATH`. Requires Python 3.11+ with `numpy` and `scipy` only
(`matplotlib` optionally, for the gravity plots and the example plots).

## Usage

```python
from vacuumtunneling import tunneling, find_minima_1d

def V(x): return -x**2 + x**3 + 2*x**4
def Z(x): return x**2 + 1

tv, fv = ...  # e.g. with find_minima_1d(V, -1.5, 1.0)
result = tunneling(V, Z, tv, fv)          # Mathematica: Tunneling[V[x], Z[x], x, tv, fv]
bounce, action = result                   # same two-element structure as Mathematica
result.r_max                              # radius where the bounce reaches the false vacuum
result.converged, result.diagnostics      # solver state and details
```

`Z` may be a number (`1` for no renormalization), a scalar callable, one
callable shared by all fields, or a list of two per-field callables. Options
carry the Mathematica names in snake case: `dimension`, `times_to_find`,
`times_to_deform`, `relative_accuracy`, `numerical_potential`,
`numerical_renormalization`, `points_number`, `barrier_between_vacuums`,
`step_scale`, `initial_path` (`"line"` / `"div"`).

Gravity (Mathematica `GravityTunneling`):

```python
from vacuumtunneling import gravity_tunneling

result = gravity_tunneling(V, phi_tv, phi_fv, mu_minus)
result.action, result.thin_wall_action, result.data   # and result("GravityBounce") plots
```

Examples: `examples/readme_single_field.py`, `examples/readme_two_field.py`,
`examples/readme_supercooling.py` (README of the original package) and
`examples/pnjl.py` (the PNJL appendix example of the paper).

## Tests

    cd <project root> && PYTHONPATH=. python tests/test_single_field.py    # and the other suites

| suite | covers |
|---|---|
| `test_single_field.py` | README reference, independent `solve_ivp` shooting cross-check, D=3, tabulated V/Z, supercooling rule, non-convergence warning |
| `test_multi_field.py` | force/step/deform units, driver plumbing with a fake solver, README two-field example, finite-difference gradients |
| `test_two_field.py` | literal-WL `force2` transcription (1e-16), README examples, lagged-Euler identity, WL-536 bug comparison |
| `test_gravity.py` | reference bounce, ODE residual, step-size convergence, mirrored vacua, misuse |
| `test_pnjl_potential.py` | PNJL potential, gradient path, single-field notebook output (acceptance), two-field workflow (informational) |
| `test_integration.py` | top-level `tunneling()` dispatch, cross-branch consistency, numerical flags |

## Validation against the original

| case | Mathematica | Python port |
|---|---|---|
| README single field, r_max | 7.57 | 7.5728 |
| README single field, S_E | 102.351 | 102.3506 |
| README two fields, Z=1, plot range | 0.582 | 0.5832 |
| README two fields, Zh/Zs, plot range | 0.228 | 0.2284 |
| PNJL single field, S | 17.186183736898606 | 17.189302 (0.018 %) |
| PNJL two fields, S | 17.28754712108167 | known gap, see below |

**Known fidelity gap (PNJL two-field benchmark).** The notebook reaches
S = 17.2875 after four path deformations on a potential whose vacua are
degenerate to 0.13 %.  The port runs the identical workflow (potential, Z,
gradient path, vacua, `PointsNumber -> 500`) end to end, but its deformed
path does not pull the reduced 1-D problem onto the valley, so the final
bounce stays thin (S ~ 0.28).  Everything feeding the deformation is
validated separately — the potential, Z, gradient path, vacua and the
single-field notebook result (0.018 %) — and the same multi-field solver
reproduces the README two-field benchmarks.  The divergence is suspected in
second-order deformation dynamics (WL `Interpolation` details of the paper's
451x450 potential grid) that cannot be pinned down without a Mathematica
session to compare intermediate states.  `tests/test_pnjl_potential.py`
reports the gap as an informational benchmark.

## Deviations from the Mathematica code

1. **WL 536 gradient typo** (`dvscaled1` used twice where the second term must
   be `dvscaled2`): fixed by default; `original_bug=True` in
   `tunneling_two_field` reproduces the original. On the README example both
   versions agree, so the typo is innocuous there.
2. **Runaway shooting trials** (possible with forced supercooling): WL's inner
   loop (WL 1373) has no step cap and would spin forever; the port stops the
   trial, applies the overshoot branch of WL 1385-1386 and keeps bisecting.
3. **Symbolic differentiation** is replaced by callable gradients: exact spline
   derivatives where possible, user-supplied analytic gradients if given,
   central finite differences otherwise (accurate to ~1e-10 in the action).
4. The options `NumericalPotential` / `NumericalRenormalization` tabulate V/Z
   on 1001 points and solve on splines (WL `InterpolationInArea`), as in WL.
5. WL's global `Off[...]` of three messages on package load is not ported: the
   Python package never silences warnings globally.
6. Known WL quirks kept for fidelity: the 1-D shooting starts between barrier
   and true vacuum, so `bounce(0)` is short of the true vacuum by the shooting
   accuracy; the Euler scheme records a one-step-lagged acceleration (WL
   772-773); `initial_path="div"` relies on a Newton run from the midpoint and
   fails on mirror-symmetric potentials exactly as WL does; WL `GravityTunneling`
   tests a hard-coded 100 iterations instead of `TimesToFind` (WL 1445).

`testversion/VacuumTunneling.wl` (debug build of the original) is not ported.

## Layout

    vacuumtunneling/
        api.py           top-level tunneling() dispatch (WL Tunneling)
        common.py        shared helpers (splines, derivatives, extrema)
        single_field.py  shooting solver (WL T1 branch)
        multi_field.py   path deformation, shared Z (WL T2/nT2)
        two_field.py     path deformation, separate Z (WL Tunneling2)
        gravity.py       black-hole case (WL GravityTunneling)
    examples/            README and PNJL examples
    tools/nb_to_text.py  Mathematica notebook -> text extractor used for the port

## License

The original package is GPL-3.0 (stated in its README, no LICENSE file
upstream); this port is distributed under GPL-3.0 as well.
