"""Solver-comparison harness.

Runs one carbonate-system input point through every registered `Solver`
backend and returns a tidy, long-form table of their outputs. `run_sweep`
does this across many points at once, each with a distinct `point_id`;
`grid_points`/`random_points` build the point list for it, as a Cartesian
grid or a random sample over named parameter ranges.

The output schema is `point_id, backend, quantity, value, uncertainty,
error` (plus one column per swept parameter, from `run_sweep`).
`uncertainty` is the backend's standard uncertainty in `value` (1 sigma,
same units), NaN where it doesn't propagate one. `error` is None except on
an error row.
"""

from __future__ import annotations

import itertools
from dataclasses import fields
from functools import cache, partial
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from .chemistry.base import PH_HI, PH_LO, CarbonateState, Solver, SolverConvergenceError


def default_backends(uncertainty: bool = False) -> dict[str, Callable[[], Solver]]:
    """The Solver registry: name -> constructor, not an already-built instance.

    `uncertainty=True` turns on PyCO2SYS's propagation of the Orr et al.
    (2018) constant uncertainties (`pyco2sys_backend.OEDG18`); it's off by
    default because it makes PyCO2SYS ~10x slower. MarChemSpec always
    reports its own.

    Returning constructors lets `compare_solvers`'s per-backend try/except
    catch a construction failure (e.g. `KeiCO2FortranSolver`'s compiled
    extension not being built, or the optional `pytzer` package not being
    installed, or MarChemSpec not configured) and degrade that one backend
    to an error row instead of raising and losing every other backend's
    result too.
    """
    from .chemistry.kei_co2_fortran import KeiCO2FortranSolver
    from .chemistry.kei_co2_python import KeiCO2PythonSolver
    from .chemistry.marchemspec_backend import MarChemSpecSolver
    from .chemistry.phreeqc_backend import PhreeqcSolver
    from .chemistry.pyco2sys_backend import OEDG18, PyCO2SYSSolver
    from .chemistry.pytzer_backend import PytzerSolver

    return {
        "kei_co2_fortran": KeiCO2FortranSolver,
        "kei_co2_python": KeiCO2PythonSolver,
        "phreeqc": PhreeqcSolver,
        "pyco2sys": partial(PyCO2SYSSolver, uncertainty_from=OEDG18) if uncertainty else PyCO2SYSSolver,
        "pytzer": PytzerSolver,
        "marchemspec": MarChemSpecSolver,
    }


def compare_solvers(
    dic: float,
    alk: float,
    temp: float,
    sal: float,
    po4: float = 0.0,
    sio3: float = 0.0,
    atm_co2: float = 420.0,
    atm_pressure: float = 1.0,
    ph_lo: float = PH_LO,
    ph_hi: float = PH_HI,
    mg: float | None = None,
    ca: float | None = None,
    b: float | None = None,
    backends: dict[str, Callable[[], Solver]] | None = None,
    point_id: int = 0,
) -> pd.DataFrame:
    """Run one input point through every backend in `backends` (default:
    `default_backends()`) and return their outputs as a long-form
    DataFrame: one row per (backend, quantity) pair, columns
    `point_id, backend, quantity, value, uncertainty, error`.

    `backends` maps name -> a zero-argument constructor, not an
    already-built instance -- construction happens here, inside the
    per-backend try/except.

    `mg`/`ca`/`b` (mol/kg seawater) are forwarded to every backend's `co2calc`;
    see `Solver.co2calc` for which backends actually use each.

    A backend that fails, either to construct (ImportError) or to solve
    (SolverConvergenceError), contributes a single `quantity="error"` row
    (value=NaN, error=the exception message) instead of
    aborting the whole comparison.

    A quantity a backend doesn't compute at all (None on `CarbonateState`)
    is omitted entirely, not reported as NaN -- NaN means "attempted and
    failed", not "not applicable".
    """
    if backends is None:
        backends = default_backends()

    rows = []
    for name, make_solver in backends.items():
        try:
            solver = make_solver()
            state = solver.co2calc(
                dic=dic, alk=alk, temp=temp, sal=sal, po4=po4, sio3=sio3,
                atm_co2=atm_co2, atm_pressure=atm_pressure,
                ph_lo=ph_lo, ph_hi=ph_hi, mg=mg, ca=ca, b=b,
            )
        except (ImportError, SolverConvergenceError) as exc:
            rows.append({
                "point_id": point_id, "backend": name, "quantity": "error",
                "value": float("nan"), "uncertainty": float("nan"), "error": str(exc),
            })
            continue

        uncertainty = state.uncertainty or {}
        for field in fields(CarbonateState):
            value = getattr(state, field.name)
            if value is None or field.name == "uncertainty":
                continue
            rows.append({
                "point_id": point_id, "backend": name, "quantity": field.name, "value": value,
                "uncertainty": uncertainty.get(field.name, float("nan")), "error": None,
            })

    return pd.DataFrame(rows)


def grid_points(**ranges: Iterable[float]) -> list[dict[str, float]]:
    """Cartesian product of named parameter ranges, as a list of
    `compare_solvers`-kwarg dicts ready for `run_sweep`.

    Any `compare_solvers` parameter name works as a keyword here -- `dic`,
    `alk`, `temp`, `sal`, `po4`, `sio3`, `atm_co2`, `atm_pressure`, `mg`,
    `ca`, `b`, `ph_lo`, `ph_hi` -- this isn't specific to any one of them.
    `grid_points(temp=[0.0, 20.0], sal=[30.0, 35.0])` gives the 4
    combinations of those two swept parameters; swap in whichever
    parameters your study actually varies.
    """
    keys = list(ranges)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(ranges[key] for key in keys))]


def random_points(n: int, seed: int | None = None, **ranges: tuple[float, float]) -> list[dict[str, float]]:
    """`n` random points, each parameter drawn uniformly from its `(lo, hi)`
    range, as a list of `compare_solvers`-kwarg dicts ready for `run_sweep`.

    Any `compare_solvers` parameter name works here, same as `grid_points`.
    `random_points(200, seed=0, dic=(1800, 2200), temp=(0.0, 30.0))` draws
    200 independent (dic, temp) pairs, each uniform within its own range.
    """
    rng = np.random.default_rng(seed)
    keys = list(ranges)
    return [{key: rng.uniform(*ranges[key]) for key in keys} for _ in range(n)]


def run_sweep(
    points: Iterable[dict[str, float]],
    backends: dict[str, Callable[[], Solver]] | None = None,
    **fixed: float,
) -> pd.DataFrame:
    """Run `compare_solvers` once per point in `points` (each a dict of
    `compare_solvers` kwargs -- from `grid_points`/`random_points`, or built
    by hand), concatenating results with a distinct `point_id` per point.

    `fixed` supplies kwargs held constant across every point (e.g.
    `temp=20.0, sal=35.0`); a point's own keys win over `fixed` if both set
    the same one. Every swept key -- from `fixed` and from each point,
    whatever parameters those happen to be -- is also kept as its own
    column in the result, so grouping/plotting by one of them doesn't
    require re-deriving it from `point_id`.

    Each backend is constructed once and reused for every point (a failed
    construction is retried, and reported, per point).
    """
    backends = {name: cache(make) for name, make in (backends or default_backends()).items()}
    rows = []
    for i, point in enumerate(points):
        call_kwargs = {**fixed, **point}
        df = compare_solvers(backends=backends, point_id=i, **call_kwargs)
        for key, value in call_kwargs.items():
            df[key] = value
        rows.append(df)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
