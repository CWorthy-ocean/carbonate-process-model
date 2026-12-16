"""Carbonate system solver backed by Pytzer (Humphreys et al.), a JAX
implementation of the Pitzer model, using its default CWTD23 parameter
library (Clegg, Waters, Turner & Dickson 2023: artificial seawater including
the carbonate system).

Pytzer takes the total molality of every component and solves for
equilibrium; ALK isn't an input but follows from the charge balance of the
conservative ions (Pytzer's "explicit alkalinity"). `co2calc` therefore sets
total Cl so that the explicit alkalinity equals the target ALK -- the role
Cl's `charge` keyword plays in PhreeqcSolver -- and gets pH from a single
solve, with no pH bracket.

Outputs follow PhreeqcSolver's conventions:
  - Units: per kg seawater in and out; Pytzer works in mol per kg water,
    converted here only (`kg_water_per_kg`).
  - pH: total scale, [H+]_total = [H+]_free + [HSO4-].
  - [CO3--]: operational total, free CO3-2 plus its MgCO3, CaCO3 and SrCO3
    ion pairs.
  - pCO2: its fCO2 is CO2's activity over Plummer & Busenberg (1982)'s K0
    (`pco2_native`); `pco2surf` is the standard dry pCO2 from it (`base.dry_pco2`).
  - omega_aragonite/omega_calcite: total Ca2+ x [CO3--] over Mucci (1983)'s
    Ksp*. CWTD23 has no mineral solubility products, so no si_*.

`dose()` adds the reagent's cations (and carbon) to the totals and
re-solves, so post-dose ALK/DIC are exact and the cations' Pitzer
interactions are included. Silicate reagents (forsterite/olivine) are
refused, since CWTD23 has no silica.

CWTD23 has no phosphate or silicate, so `po4`/`sio3` are ignored.

JAX computes in 32-bit by default, which leaves Pytzer's solver oscillating
at ~5e-7 and warning on every call; the constructor switches JAX to 64-bit
for the whole process. The first solve in a process takes ~10 s while JAX
compiles; later solves take ~30 ms.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace

from .base import (
    CO3_ION_PAIR_SPECIES, MMOL_M3_PER_MOL_KG, T0_KELVIN, CarbonateState, Solver, SolverConvergenceError, Water,
    dry_pco2, gas_fields, kg_water_per_kg, omega_fields, reagent_changes, refuse_silica, seawater_mol_kg,
)

_PRESSURE_DBAR = 10.1325  # 1 atm: surface

# Seawater components Pytzer is given (base.seawater_mol_kg name -> Pytzer
# total). Cl is recomputed from the target ALK in `co2calc`.
_PYTZER_NAMES = {
    "Na": "Na", "Mg": "Mg", "Ca": "Ca", "K": "K", "Sr": "Sr",
    "SO4": "SO4", "Br": "Br", "F": "F", "B": "BOH3",
}

# base.reagent_changes component -> Pytzer total, for dose().
_REAGENT_TOTALS = {"Na": "Na", "Ca": "Ca", "Mg": "Mg", "DIC": "CO2"}


class PytzerSolver(Solver):
    """Solver backend that delegates the carbonate system solve to Pytzer."""

    def __init__(self) -> None:
        try:
            import jax
        except RuntimeError as err:  # jaxlib refuses to load: an Intel Python on an Apple-silicon Mac
            raise ImportError(
                "Pytzer needs JAX, and this JAX can't run on this computer. On an Apple-silicon Mac that "
                "means Python is the Intel (x86_64) build: make the environment with "
                "scripts/create_env.sh, which picks the right build.") from err

        jax.config.update("jax_enable_x64", True)
        import pytzer

        self._pz = pytzer

    def _alkalinity(self, totals: dict[str, float]) -> float:
        """Pytzer's explicit alkalinity (charge balance of the conservative
        ions) of `totals`, mol/kg water."""
        return float(self._pz.library.get_alkalinity_explicit(self._pz.get_totals(**totals)))

    def _totals(self, water: Water) -> dict[str, float]:
        """Pytzer totals (mol/kg water) for this seawater, with Cl set so the
        explicit alkalinity equals `alk`."""
        kg_water = kg_water_per_kg(water.sal)
        seawater = seawater_mol_kg(water.sal, mg=water.mg, ca=water.ca, b=water.b)
        totals = {pytzer: seawater[name] / kg_water for name, pytzer in _PYTZER_NAMES.items()}
        totals["CO2"] = water.dic / MMOL_M3_PER_MOL_KG / kg_water
        totals["Cl"] = 0.0
        totals["Cl"] = self._alkalinity(totals) - water.alk / MMOL_M3_PER_MOL_KG / kg_water
        return totals

    def _speciate(self, totals, temp, sal, atm_co2, atm_pressure) -> CarbonateState:
        pz = self._pz
        water = kg_water_per_kg(sal)
        temp_k = temp + T0_KELVIN
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            solutes = pz.solve(pz.get_totals(**totals), temp_k, _PRESSURE_DBAR).solutes
        molal = {name: float(value) for name, value in solutes.items()}  # mol/kg water
        if caught or not all(math.isfinite(v) for v in molal.values()):
            raise SolverConvergenceError(
                f"Pytzer did not converge at temp={temp}, sal={sal}, totals={totals}"
                + (f": {caught[0].message}" if caught else ".")
            )

        gamma_co2 = float(pz.activity_coefficients(solutes, temp_k, _PRESSURE_DBAR)["CO2"])
        k0 = math.exp(float(pz.dissociation.CO2_PB82(temp_k)))  # mol/kg water/atm
        co3_total = sum(molal[name] for name in CO3_ION_PAIR_SPECIES) * water
        oh_total = (molal["OH"] + molal["MgOH"]) * water  # free OH- plus the MgOH+ pair
        fco2 = gamma_co2 * molal["CO2"] / k0  # CO2's activity over K0: its fugacity, atm

        return CarbonateState(
            ph=-math.log10((molal["H"] + molal["HSO4"]) * water),
            co3=co3_total * MMOL_M3_PER_MOL_KG,
            oh=oh_total * MMOL_M3_PER_MOL_KG,
            **omega_fields(totals["Ca"] * water, co3_total, totals["Mg"] * water, oh_total, temp, sal),
            **gas_fields(molal["CO2"] * water, dry_pco2(fco2, temp, sal), atm_co2, atm_pressure),
            pco2_native=fco2 * 1e6,
        )

    def _solve(self, water: Water, ph_lo: float, ph_hi: float) -> CarbonateState:
        # ph_lo/ph_hi are unused (no bracket); po4/sio3 aren't in CWTD23.
        return self._speciate(self._totals(water), water.temp, water.sal, water.atm_co2, water.atm_pressure)

    def _dose(
        self, water: Water, reagent: str, moles_per_kg: float, alk_equiv: float | None, dic_equiv: float,
        ph_lo: float, ph_hi: float,
    ) -> CarbonateState:
        """Add `moles_per_kg` mol/kg seawater of `reagent` to the
        (dic, alk, ...) water's totals and re-solve.

        The reagent's cations and carbon (`base.REAGENTS`) are added to the
        totals, so the post-dose ALK (the new explicit alkalinity), DIC,
        Ca2+ and Mg2+ are exact, and its cations' Pitzer interactions are
        included -- the same kind of composition-aware dose as
        PhreeqcSolver's REACTION. `alk_equiv`/`dic_equiv` are ignored.
        """
        changes = reagent_changes(reagent, moles_per_kg)
        refuse_silica("PytzerSolver", "CWTD23", reagent, changes)
        kg_water = kg_water_per_kg(water.sal)
        totals = self._totals(water)
        for name, pytzer in _REAGENT_TOTALS.items():
            totals[pytzer] += changes[name] / kg_water
        state = self._speciate(totals, water.temp, water.sal, water.atm_co2, water.atm_pressure)
        to_mmol_m3 = kg_water * MMOL_M3_PER_MOL_KG
        return replace(
            state, alk=self._alkalinity(totals) * to_mmol_m3, dic=totals["CO2"] * to_mmol_m3,
            ca=totals["Ca"] * to_mmol_m3, mg=totals["Mg"] * to_mmol_m3,
        )
