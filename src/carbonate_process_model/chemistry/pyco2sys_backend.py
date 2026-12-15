"""Carbonate system solver backed by the PyCO2SYS package.

Maps this project's (dic, alk, temp, sal, ...) inputs onto
`PyCO2SYS.sys(...)`'s API and maps its outputs back onto `CarbonateState`.
No carbonate chemistry is reimplemented here. `pco2surf` is the standard dry
pCO2 (`base.dry_pco2`) from PyCO2SYS's fCO2; `pco2_native` is its own
(moist-air) pCO2.
"""

from __future__ import annotations

import math

import PyCO2SYS as pyco2

from .base import (
    RHO_SW, CarbonateState, Solver, SolverConvergenceError, Water, dry_pco2, gas_fields, omega_brucite,
    seawater_mol_kg,
)

# PyCO2SYS parameter-type codes for par1/par2 (its own numbering, not ours).
_PAR_TYPE_ALKALINITY = 1
_PAR_TYPE_DIC = 2

# Orr et al. (2018) standard uncertainties: pK1, pK2, pK0, pKB, pKW and the
# aragonite/calcite pKsp, plus 2% in total borate. A ready `uncertainty_from`.
OEDG18 = pyco2.uncertainty.all_OEDG18

# CarbonateState field -> (PyCO2SYS output, factor to the field's units;
# None: fCO2's own factor to the dry pCO2). dpco2 is pCO2 less a fixed
# atmosphere. omega_brucite is left out: its Ksp* has no uncertainty estimate.
_UNCERTAIN_FIELDS = {
    "ph": ("pH_total", 1.0), "pco2surf": ("fCO2", None), "dpco2": ("fCO2", None),
    "co2star": ("aqueous_CO2", RHO_SW),
    "co3": ("CO3", RHO_SW), "oh": ("OH", RHO_SW),
    "omega_aragonite": ("saturation_aragonite", 1.0), "omega_calcite": ("saturation_calcite", 1.0),
}


class PyCO2SYSSolver(Solver):
    """Solver backend that delegates the carbonate system solve to PyCO2SYS."""

    def __init__(self, opt_k_carbonic: int = 10, uncertainty_from: dict[str, float] | None = None) -> None:
        """`opt_k_carbonic` selects PyCO2SYS's K1/K2 parameterization (see
        PyCO2SYS's docs for the option list); it defaults to PyCO2SYS's own
        default, Lueker et al. (2000). Total borate/sulfate/fluoride/calcium
        are always passed from `base.seawater_mol_kg`, so PyCO2SYS's own
        `opt_total_borate` choice doesn't apply.

        `uncertainty_from` (PyCO2SYS's own keys, e.g. `OEDG18`, plus "par1"
        for ALK and "par2" for DIC in umol/kg) turns on PyCO2SYS's
        uncertainty propagation into `CarbonateState.uncertainty`. It makes
        each solve ~10x slower, so it's off by default.
        """
        self.opt_k_carbonic = opt_k_carbonic
        self.uncertainty_from = uncertainty_from

    def _solve(self, water: Water, ph_lo: float, ph_hi: float) -> CarbonateState:
        # ph_lo/ph_hi are unused (PyCO2SYS solves pH directly); mg only
        # enters omega_brucite (see Solver.co2calc). PyCO2SYS takes umol/kg: this
        # project's mmol/m^3 inputs are divided by RHO_SW, while the
        # seawater totals are already mol/kg, so they're only scaled by 1e6.
        # They're always passed, so the defaults match every other backend's
        # (base.seawater_mol_kg) rather than PyCO2SYS's own.
        dic, alk, temp, sal = water.dic, water.alk, water.temp, water.sal
        seawater = seawater_mol_kg(sal, mg=water.mg, ca=water.ca, b=water.b)
        uncertainty_args = {} if self.uncertainty_from is None else dict(
            uncertainty_into=sorted({key for key, _ in _UNCERTAIN_FIELDS.values()}),
            uncertainty_from=self.uncertainty_from,
        )
        try:
            result = pyco2.sys(
                par1=alk / RHO_SW,
                par1_type=_PAR_TYPE_ALKALINITY,
                par2=dic / RHO_SW,
                par2_type=_PAR_TYPE_DIC,
                salinity=sal,
                temperature=temp,
                pressure=0.0,  # surface only, no depth/pressure correction
                total_phosphate=water.po4 / RHO_SW,
                total_silicate=water.sio3 / RHO_SW,
                total_borate=seawater["B"] * 1e6,
                total_calcium=seawater["Ca"] * 1e6,
                total_sulfate=seawater["SO4"] * 1e6,
                total_fluoride=seawater["F"] * 1e6,
                opt_k_carbonic=self.opt_k_carbonic,
                **uncertainty_args,
            )
        except AssertionError as exc:
            # PyCO2SYS's own input sanity checks (e.g. negative DIC) raise
            # AssertionError rather than returning NaN. Normalize both
            # failure modes to SolverConvergenceError so callers only need
            # to catch one exception type across every backend.
            raise SolverConvergenceError(
                f"PyCO2SYS rejected dic={dic}, alk={alk}, temp={temp}, "
                f"sal={sal}: {exc}"
            ) from exc

        solved_ph = result["pH_total"]
        if math.isnan(solved_ph):
            raise SolverConvergenceError(
                f"PyCO2SYS returned NaN pH for dic={dic}, alk={alk}, "
                f"temp={temp}, sal={sal} -- no solution found for this input."
            )

        # The standard dry pCO2 from PyCO2SYS's fCO2, and the air-sea terms
        # from it as in every other backend.
        to_dry = dry_pco2(1.0, temp, sal)  # dry pCO2 per unit fCO2
        fco2_atm = result["fCO2"] * 1e-6

        return CarbonateState(
            ph=solved_ph,
            **gas_fields(result["aqueous_CO2"] * 1e-6, fco2_atm * to_dry, water.atm_co2, water.atm_pressure),
            pco2_native=result["pCO2"],
            co3=result["CO3"] * RHO_SW,
            oh=result["OH"] * RHO_SW,
            omega_aragonite=result["saturation_aragonite"],
            omega_calcite=result["saturation_calcite"],
            omega_brucite=omega_brucite(seawater["Mg"], result["OH"] * 1e-6, temp, sal),
            uncertainty=None if self.uncertainty_from is None else {
                name: float(result["u_" + key]) * (to_dry if factor is None else factor)
                for name, (key, factor) in _UNCERTAIN_FIELDS.items()
            },
        )
