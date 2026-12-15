"""A lookup table that lets a slow chemistry engine (MarChemSpec, ~6 s per solve) drive a long
precipitation run: solve once on a grid of TA, DIC and total Ca at fixed temperature and salinity,
in parallel, then interpolate. The table is saved in examples/ringham2024/data/cache/ and checked
against direct solves at random points.

Only Ca2+ varies in the grid: Mg2+, Na+ and the rest stay at the seawater composition (an NaOH
dose's extra Na+ is not seen, unlike a direct MarChemSpec dose).
"""

from __future__ import annotations

import time
import warnings
from multiprocessing import get_context

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from carbonate_process_model.comparison import default_backends
from carbonate_process_model.chemistry.base import (
    MMOL_M3_PER_MOL_KG, RHO_SW, CarbonateState, Solver, SolverConvergenceError, Water, gas_fields,
    omega_fields, seawater_mol_kg,
)

GRID = dict(  # default grid (the pH = 10.3 tank): TA and DIC in µmol/kg (DIC on a log scale), total Ca2+ in mol/kg
    alk=np.linspace(700.0, 5600.0, 75),  # down to 700: with respiration the tank's TA falls below 1000
    dic=np.geomspace(20.0, 2400.0, 60),
    ca=np.linspace(6.0e-3, 8.6e-3, 6),
)
FIELDS = ("ph", "co2star", "pco2", "co3", "oh")  # pH, then mol/kg (pco2: dry, atm); all but pH interpolated in log
_SOLVER = None


def _init(engine):
    global _SOLVER
    warnings.filterwarnings("ignore")
    _SOLVER = default_backends()[engine]()


def _solve(args):
    temp, sal, b, alk, dic, ca = args
    try:
        st = _SOLVER.co2calc(dic=dic * RHO_SW, alk=alk * RHO_SW, temp=temp, sal=sal, ca=ca, b=b)
    except Exception:
        return (np.nan,) * len(FIELDS)
    return (st.ph, st.co2star / MMOL_M3_PER_MOL_KG, st.pco2surf * 1e-6, st.co3 / MMOL_M3_PER_MOL_KG,
            st.oh / MMOL_M3_PER_MOL_KG)


def build(engine: str, temp: float, sal: float, b: float, path, workers: int, grid: dict = GRID, n_check: int = 40) -> dict:
    """Solve `grid` (and `n_check` random points inside it, for the accuracy check) in parallel; save to `path`."""
    points = [(temp, sal, b, alk, dic, ca) for alk in grid["alk"] for dic in grid["dic"] for ca in grid["ca"]]
    rng = np.random.default_rng(0)
    inner = {k: (v[1], v[-2]) for k, v in grid.items()}  # keep check points off the grid's edges
    checks = [(temp, sal, b, rng.uniform(*inner["alk"]), float(np.exp(rng.uniform(*np.log(inner["dic"])))),
               rng.uniform(*inner["ca"])) for _ in range(n_check)]
    start = time.time()
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(engine,)) as pool:
        values = np.array(pool.map(_solve, points + checks, chunksize=1))
    shape = tuple(len(grid[k]) for k in ("alk", "dic", "ca"))
    table = {name: values[: len(points), i].reshape(shape) for i, name in enumerate(FIELDS)}
    table.update({f"check_{name}": values[len(points):, i] for i, name in enumerate(FIELDS)},
                 check_points=np.array([c[3:] for c in checks]), temp=temp, sal=sal, b=b,
                 seconds=time.time() - start, **{f"grid_{k}": v for k, v in grid.items()})
    np.savez(path, **table)
    return table


class LookupSolver(Solver):
    """co2calc by interpolation in a table from `build` (same temperature, salinity and borate)."""

    def __init__(self, path):
        t = np.load(path)
        self.temp, self.sal, self.b = float(t["temp"]), float(t["sal"]), float(t["b"])
        axes = (t["grid_alk"], np.log(t["grid_dic"]), t["grid_ca"])
        self._interp = {name: RegularGridInterpolator(axes, t[name] if name == "ph" else np.log(t[name]), bounds_error=False, method="cubic")
                        for name in FIELDS}
        self._check = t

    def _lookup(self, alk_umol, dic_umol, ca):
        point = np.array([[alk_umol, np.log(dic_umol), ca]])
        values = {name: float(self._interp[name](point)[0]) for name in FIELDS}
        if not all(np.isfinite(v) for v in values.values()):
            raise SolverConvergenceError(f"outside the lookup table: TA {alk_umol:.0f}, DIC {dic_umol:.0f}, Ca {ca:.5f}")
        return {name: v if name == "ph" else np.exp(v) for name, v in values.items()}

    def _solve(self, water: Water, ph_lo: float, ph_hi: float) -> CarbonateState:
        w = water
        if abs(w.temp - self.temp) > 1e-6 or abs(w.sal - self.sal) > 1e-6:
            raise ValueError(f"this table is for T {self.temp}, S {self.sal}, not T {w.temp}, S {w.sal}.")
        seawater = seawater_mol_kg(w.sal, mg=w.mg, ca=w.ca)
        v = self._lookup(w.alk / RHO_SW, w.dic / RHO_SW, seawater["Ca"])
        return CarbonateState(
            ph=v["ph"], co3=v["co3"] * MMOL_M3_PER_MOL_KG, oh=v["oh"] * MMOL_M3_PER_MOL_KG,
            **gas_fields(v["co2star"], v["pco2"], w.atm_co2, w.atm_pressure),
            **omega_fields(seawater["Ca"], v["co3"], seawater["Mg"], v["oh"], w.temp, w.sal),
        )

    def accuracy(self) -> dict:
        """Largest table-vs-direct differences at the random check points."""
        t = self._check
        ok = np.isfinite(t["check_ph"])
        interp = np.array([[self._lookup(a, d, c)[name] for name in FIELDS] for a, d, c in t["check_points"][ok]])
        return {"points": int(ok.sum()),
                "max |ΔpH|": float(np.max(np.abs(interp[:, 0] - t["check_ph"][ok]))),
                **{f"max relative Δ{name}": float(np.max(np.abs(interp[:, i] / t[f"check_{name}"][ok] - 1)))
                   for i, name in enumerate(FIELDS) if name != "ph"}}
