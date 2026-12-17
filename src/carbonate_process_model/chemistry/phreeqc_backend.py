"""Carbonate system solver backed by PHREEQC (via phreeqpython/IPhreeqc),
using pitzer.dat by default (a Pitzer ion-interaction database, appropriate
for seawater ionic strength). docs/phreeqc_reconciliation.md has the full
reconciliation against the other backends; this is the short version.

PHREEQC has no "give me DIC and ALK, get back pH" call, so `co2calc`
bisects on pH in Python, using PHREEQC's fixed-pH SOLUTION (full
salinity-scaled major-ion recipe, Cl charge-balanced) as the ALK(pH)
function. `dose()` instead reacts the solved solution with a real reagent
via a PHREEQC REACTION and reports whatever ALK/pH result.

Concentrations cross the boundary on the other backends' basis:
  - Units: this backend takes and returns mol per kg seawater, like every
    other backend (reagent doses included); PHREEQC works in mol per kg
    water. `_evaluate` is the only place that converts: it divides every
    input amount by the water mass fraction (`kg_water_per_kg`) and
    multiplies every returned molality by it.
  - pH: PHREEQC works on the free H+ scale; `CarbonateState.ph` reports the
    total scale, [H+]_total = [H+]_free + [HSO4-].
  - [CO3--]: PHREEQC's free CO3-2 is only about half the operational total
    the other backends report, so `co3` adds the MgCO3 and CaCO3 ion pairs
    (pitzer.dat has no discrete CaCO3(aq), so that term is ~0 and the sum
    still runs a few percent low).

Two IPhreeqc behaviors this works around:
  - SELECTED_OUTPUT isn't written to a file by default when driven as a
    library; results are read from the in-memory buffer instead
    (get_selected_output_array).
  - A USER_PUNCH row isn't reliably readable right after the simulation
    that produced it; a trailing zero-mole REACTION makes it available.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import replace

from .base import (
    MMOL_M3_PER_MOL_KG, CarbonateState, Solver,
    SolverConvergenceError, Water, check_bracket, dry_pco2, gas_fields, kg_water_per_kg,
    omega_fields, seawater_mol_kg,
)

# Seawater components PHREEQC is given (base.seawater_mol_kg name ->
# PHREEQC master species). pitzer.dat has no F.
_PHREEQC_NAMES = {
    "Na": "Na", "Mg": "Mg", "Ca": "Ca", "K": "K", "Sr": "Sr",
    "Cl": "Cl", "SO4": "S(6)", "B": "B", "Br": "Br",
}

_XACC = 1e-6  # relative ALK convergence tolerance
_MAXIT = 40
_PH_HI_STEP = 0.5  # pH units

_PUNCH_HEADINGS = (
    "ph_free", "sr_arag", "sr_calc", "alk", "mol_co2", "mol_co3_free",
    "si_co2g", "mol_hfree", "mol_hso4", "mol_mgco3", "mol_caco3", "tot_ca", "tot_c4",
    "tot_mg", "sr_bruc", "mol_oh", "mol_mgoh",
)
# The punched quantities that are concentrations, converted back to
# mol/kg seawater on the way out.
_MOLAL_HEADINGS = frozenset(_PUNCH_HEADINGS) - {"ph_free", "sr_arag", "sr_calc", "sr_bruc", "si_co2g"}


class PhreeqcSolver(Solver):
    """Solver backend that delegates the carbonate system solve to PHREEQC."""

    reacts_any_reagent = True  # any REACTION reactant its database has

    def __init__(self, database: str = "pitzer.dat") -> None:
        try:
            from phreeqpython import PhreeqPython
        except ImportError as err:
            raise ImportError("the phreeqc engine (PhreeqcSolver) needs phreeqpython: "
                              "pip install 'carbonate-process-model[phreeqc]'") from err

        self._pp = PhreeqPython(database=database)
        dll = self._pp.ip.dll
        dll.SetCurrentSelectedOutputUserNumber.argtypes = [ctypes.c_int, ctypes.c_int]
        dll.SetCurrentSelectedOutputUserNumber.restype = ctypes.c_int
        dll.SetCurrentSelectedOutputUserNumber(self._pp.ip.id_, 1)
        # Deliberately NOT calling set_selected_output_file_on(): without an
        # explicit `-file`, IPhreeqc would write auto-numbered
        # `selected_N.M.out` files into the current directory.
        self._react_counter = 0

    def _evaluate(
        self, ph: float, water: Water, reagent: str = "NaCl", reagent_moles: float = 0.0,
    ) -> dict[str, float]:
        """Run PHREEQC at a candidate pH and return the punched columns.

        `water` is converted from this project's mmol/m^3 to mol/kg seawater
        here. Every amount in and out, `reagent_moles` included, is per kg
        seawater; conversion to and from PHREEQC's per kg water happens
        here only.

        The first REACTION is a zero-mole no-op by default; `dose()` passes
        a real reagent and amount to actually react the solution. The
        second is the zero-mole flush that makes the first one's punch row
        readable (see module docstring). Cl is charge-balanced, so it
        absorbs any imbalance from the mg/ca/b overrides.
        """
        temp, sal, dic_mol_kg = water.temp, water.sal, water.dic / MMOL_M3_PER_MOL_KG
        sio3_mol_kg = water.sio3 / MMOL_M3_PER_MOL_KG  # PO4 is ignored: pitzer.dat has no P
        seawater = seawater_mol_kg(sal, mg=water.mg, ca=water.ca, b=water.b)
        ions = {phreeqc: seawater[name] for name, phreeqc in _PHREEQC_NAMES.items()}
        ions["C(4)"] = dic_mol_kg
        if sio3_mol_kg > 0:
            ions["Si"] = sio3_mol_kg
        kg_water = kg_water_per_kg(sal)
        ion_lines = "\n".join(
            f"    {name:<9} {value / kg_water}" + ("   charge" if name == "Cl" else "")
            for name, value in ions.items()
        )

        n = self._react_counter
        self._react_counter += 2
        script = f"""
SOLUTION 1
    units     mol/kgw
    temp      {temp}
    pressure  1.0
    pH        {ph}
{ion_lines}
    -water    1.0
END

SELECTED_OUTPUT 1
    -reset            true
    -high_precision   true

USER_PUNCH 1
    -headings  {" ".join(_PUNCH_HEADINGS)}
-start
10 PUNCH -LA("H+")
20 PUNCH SR("Aragonite")
30 PUNCH SR("Calcite")
40 PUNCH ALK
50 PUNCH MOL("CO2")
60 PUNCH MOL("CO3-2")
70 PUNCH SI("CO2(g)")
80 PUNCH MOL("H+")
90 PUNCH MOL("HSO4-")
100 PUNCH MOL("MgCO3")
110 PUNCH MOL("CaCO3")
120 PUNCH TOT("Ca")
130 PUNCH TOT("C(4)")
140 PUNCH TOT("Mg")
150 PUNCH SR("Brucite")
160 PUNCH MOL("OH-")
170 PUNCH MOL("MgOH+")
-end

USE solution 1
END

USE solution 1
REACTION {n + 1}
    {reagent} 1.0
    {reagent_moles / kg_water} moles
END

USE solution 1
REACTION {n + 2}
    NaCl 1.0
    0.0 moles
END
"""
        try:
            self._pp.ip.run_string(script)
        except Exception as exc:
            raise SolverConvergenceError(
                f"PHREEQC rejected dic={dic_mol_kg}, temp={temp}, sal={sal} "
                f"at candidate pH={ph}: {exc}"
            ) from exc

        # [-2]: the `REACTION {reagent}` block's own row, one before the
        # trailing no-op flush that makes it reliably readable.
        row = self._pp.ip.get_selected_output_array()[-2]
        values = row[-len(_PUNCH_HEADINGS):]
        return {
            name: value * kg_water if name in _MOLAL_HEADINGS else value
            for name, value in zip(_PUNCH_HEADINGS, values)
        }

    def _bisect(self, water: Water, ph_lo: float, ph_hi: float) -> tuple[float, dict[str, float]]:
        """Bisect for the free-scale pH that reproduces `alk`. Returns
        (free-scale pH, the punched result dict at that pH)."""
        alk_mol_kg = water.alk / MMOL_M3_PER_MOL_KG

        def alk_residual(ph: float) -> tuple[float, dict[str, float]]:
            result = self._evaluate(ph, water)
            return result["alk"] - alk_mol_kg, result

        flo, _ = alk_residual(ph_lo)
        # PHREEQC can fail to converge at high pH: lower the top until it runs.
        fhi = None
        while fhi is None:
            try:
                fhi, _ = alk_residual(ph_hi)
            except SolverConvergenceError:
                ph_hi -= _PH_HI_STEP
                if ph_hi <= ph_lo:
                    raise
        check_bracket(flo, fhi, ph_lo, ph_hi)

        lo, hi = (ph_lo, ph_hi) if flo < 0.0 else (ph_hi, ph_lo)
        for _ in range(_MAXIT):
            mid = 0.5 * (lo + hi)
            f, result = alk_residual(mid)
            if abs(f) < _XACC * abs(alk_mol_kg) or abs(hi - lo) < 1e-8:
                return mid, result
            if f < 0.0:
                lo = mid
            else:
                hi = mid

        raise SolverConvergenceError(
            f"PHREEQC pH bisection did not converge within maxit={_MAXIT} "
            f"iterations for dic={water.dic}, alk={water.alk}, temp={water.temp}, sal={water.sal}."
        )

    def _solve(self, water: Water, ph_lo: float, ph_hi: float) -> CarbonateState:
        _, result = self._bisect(water, ph_lo, ph_hi)
        return self._state_from_result(result, water.atm_co2, water.atm_pressure, water.temp, water.sal)

    @staticmethod
    def _state_from_result(
        result: dict[str, float], atm_co2: float, atm_pressure: float, temp: float, sal: float,
    ) -> CarbonateState:
        ph_total = -math.log10(result["mol_hfree"] + result["mol_hso4"])
        fco2 = 10.0 ** result["si_co2g"]  # CO2(g)'s activity: its fugacity, atm
        co3_total = result["mol_co3_free"] + result["mol_mgco3"] + result["mol_caco3"]
        oh_total = result["mol_oh"] + result["mol_mgoh"]

        return CarbonateState(
            ph=ph_total,
            co3=co3_total * MMOL_M3_PER_MOL_KG,
            **gas_fields(result["mol_co2"], dry_pco2(fco2, temp, sal), atm_co2, atm_pressure),
            pco2_native=fco2 * 1e6,
            si_aragonite=result["sr_arag"],
            si_calcite=result["sr_calc"],
            si_brucite=result["sr_bruc"],
            oh=oh_total * MMOL_M3_PER_MOL_KG,
            # TOT("Ca") includes pairs such as CaB(OH)4+, as Mucci's Ksp* assumes.
            **omega_fields(result["tot_ca"], co3_total, result["tot_mg"], oh_total, temp, sal),
        )

    def _dose(
        self, water: Water, reagent: str, moles_per_kg: float, alk_equiv: float | None, dic_equiv: float,
        ph_lo: float, ph_hi: float,
    ) -> CarbonateState:
        """Solve (dic, alk, ...) like co2calc, then react that solution with
        `moles_per_kg` mol/kg seawater of `reagent` via a real PHREEQC
        REACTION.

        PHREEQC's own chemistry determines the resulting ALK/DIC/pH/saturation
        state; the returned `alk`/`dic` are those computed results. `alk`/`dic`
        here are only the pre-reaction baseline, and `alk_equiv`/`dic_equiv`
        are ignored.
        `reagent` must be a REACTION reactant pitzer.dat recognizes (e.g.
        "NaOH", "CaCO3", "Ca(OH)2").
        """
        baseline_ph_free, _ = self._bisect(water, ph_lo, ph_hi)
        result = self._evaluate(baseline_ph_free, water, reagent=reagent, reagent_moles=moles_per_kg)
        state = self._state_from_result(result, water.atm_co2, water.atm_pressure, water.temp, water.sal)
        return replace(
            state, alk=result["alk"] * MMOL_M3_PER_MOL_KG, dic=result["tot_c4"] * MMOL_M3_PER_MOL_KG,
            ca=result["tot_ca"] * MMOL_M3_PER_MOL_KG, mg=result["tot_mg"] * MMOL_M3_PER_MOL_KG,
        )
