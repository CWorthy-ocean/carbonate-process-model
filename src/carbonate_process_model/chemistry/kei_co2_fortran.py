"""f2py-wrapped carbonate chemistry solver, backed by compiled Fortran.

Calls `co2calc_row` in reference_fortran/kei_CO2.f90 through a compiled
extension. Build it with `make -C src/carbonate_process_model/chemistry f2py` (requires a
Fortran compiler plus meson/ninja).
"""

from __future__ import annotations

import numpy as np

from .base import CarbonateState, Solver, SolverConvergenceError, Water

try:
    from . import _kei_co2_ext as _ext
except ImportError as exc:  # pragma: no cover - depends on local build step
    _ext = None
    _IMPORT_ERROR = exc

# Bound below which a solved pH is treated as "pinned" at ph_lo/ph_hi
# rather than a genuine converged root -- co2calc_row doesn't check that
# its bracket actually contains a root before iterating, so a pH landing
# this close to either bound signals a bracket that missed the true root.
_BOUND_PIN_TOL = 1e-3


class KeiCO2FortranSolver(Solver):
    """Fast-path solver: calls the compiled kei_CO2.f90 module via f2py."""

    default_ph_hi = 10.0  # see docs/validation_cases.md, Case 4

    def __init__(self) -> None:
        if _ext is None:
            raise ImportError(
                "carbonate_process_model.chemistry._kei_co2_ext is not built. Run "
                "`make -C src/carbonate_process_model/chemistry f2py` (requires a Fortran "
                "compiler plus meson/ninja) and try again."
            ) from _IMPORT_ERROR

    def _solve(self, water: Water, ph_lo: float, ph_hi: float) -> CarbonateState:
        # mg/ca/b are ignored (see Solver.co2calc).
        args = (
            water.temp, water.sal, water.dic, water.alk, water.po4, water.sio3, ph_lo, ph_hi,
            water.atm_co2, water.atm_pressure,
        )
        ph, co2star, dco2star, pco2surf, dpco2 = _ext.kei_co2.co2calc_row(
            np.array([True]), *(np.array([v], dtype=np.float32) for v in args),
        )

        solved_ph = float(ph[0])
        if (
            abs(solved_ph - ph_lo) < _BOUND_PIN_TOL
            or abs(solved_ph - ph_hi) < _BOUND_PIN_TOL
        ):
            raise SolverConvergenceError(
                f"co2calc_row returned pH={solved_ph!r}, pinned at the "
                f"[ph_lo={ph_lo}, ph_hi={ph_hi}] bracket edge instead of "
                "converging to an interior root. The true pH for this "
                "dic/alk/temp/sal is most likely outside [ph_lo, ph_hi]; "
                "widen the bracket and retry."
            )

        # [CO3--] = co2star * k1*k2/[H+]^2, reusing the already-solved
        # co2star/htotal rather than recomputing DIC's speciation.
        htotal = 10.0**-solved_ph
        k1k2 = float(_ext.kei_co2.k1[0]) * float(_ext.kei_co2.k2[0])
        co2star_val = float(co2star[0])
        co3 = co2star_val * k1k2 / (htotal * htotal)

        return CarbonateState(
            ph=solved_ph,
            co2star=co2star_val,
            dco2star=float(dco2star[0]),
            pco2surf=float(pco2surf[0]),
            dpco2=float(dpco2[0]),
            co3=co3,
        )
