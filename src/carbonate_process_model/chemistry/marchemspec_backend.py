"""Carbonate system solver backed by MarChemSpec (SCOR/IAPSO WG145; Clegg,
Turner, Humphreys, Waters & Dickson), the reference Pitzer seawater model
with uncertainty propagation, through its own Python wrapper.

MarChemSpec isn't on PyPI: `python scripts/install_marchemspec.py` downloads
the Linux release from Zenodo (https://zenodo.org/records/8373046, CC-BY
4.0) into the environment (`DEFAULT_ROOT`). `MARCHEMSPEC_DIR` (or the
constructor's `root`) points elsewhere instead: an `__MCS_Python` directory
holding `libMarChemSpec.so`, `Pitzer.par`, the `seawater/` covariance files
and `examples/MarChemSpec.py`.

Its "user-defined composition" calculation (iCalc 5) takes amount contents
(mol/kg seawater, this project's basis) with H+ set to zero, OH- as the
alkalinity and CO2 as DIC, so `co2calc` is a single call with no pH
bracket. The input must be charge balanced: Cl closes it at the target ALK,
as in PytzerSolver.

Outputs follow PytzerSolver's conventions (its CWTD23 library is the same
parameter set, and the two agree to ~1e-4 in pH):
  - pH: total scale, amount-content basis.
  - [CO3--]: operational total, free CO3-2 plus its MgCO3, CaCO3 and SrCO3
    ion pairs; `oh`: free OH- plus MgOH+.
  - pCO2: `pco2surf` is the standard dry pCO2 (`base.dry_pco2`) from its
    fCO2; `pco2_native` keeps its own reported pCO2.
  - omega_aragonite/omega_calcite: total Ca2+ x [CO3--] over Mucci (1983)'s
    Ksp*. No mineral solubility products, so no si_*.

`uncertainty` comes from MarChemSpec's propagation of its Pitzer-parameter
and equilibrium-constant covariances: pH and pCO2 directly; `co3` and the
CaCO3 omegas from its Ca x CO3 product, the omegas adding Mucci's Ksp*
uncertainty (`base.MUCCI_PKSP_UNCERTAINTY`). The propagation always runs,
so each call takes ~5 s: fine for comparisons, too slow for time-stepping.

Pressure is fixed at 1 atm, temperature -5 to 45 degC, and there is no
phosphate or silicate, so `po4`/`sio3` are ignored.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path

from .base import (
    CO3_ION_PAIR_SPECIES, MMOL_M3_PER_MOL_KG, MUCCI_PKSP_UNCERTAINTY, CarbonateState, Solver,
    SolverConvergenceError, Water, dry_pco2, gas_fields, omega_fields, reagent_changes, refuse_silica,
    seawater_mol_kg,
)

# Where scripts/install_marchemspec.py unpacks the release: inside the
# active environment, like the other backends' packages.
DEFAULT_ROOT = Path(sys.prefix) / "share" / "marchemspec" / "__MCS_Python"

_ICALC_USER_COMPOSITION = 5
_N_OUTPUTS = 54
_N_SPECIES = 9
_MISSING = 99.0  # MarChemSpec's missing-value code

# Charge of each component in the input composition (OH- carries the ALK).
_CHARGE = {
    "Na": 1, "Mg": 2, "Ca": 2, "K": 1, "Sr": 2,
    "Cl": -1, "SO4": -2, "OH": -1, "Br": -1, "F": -1,
}

# base.reagent_changes component -> MarChemSpec input total, for dose().
_REAGENT_TOTALS = {"Na": "Na", "Ca": "Ca", "Mg": "Mg", "DIC": "C", "ALK": "OH"}


class MarChemSpecSolver(Solver):
    """Solver backend that delegates the carbonate system solve to MarChemSpec."""

    def __init__(self, root: str | os.PathLike | None = None) -> None:
        """`root`: the unpacked `__MCS_Python` directory (default
        `$MARCHEMSPEC_DIR`, else `DEFAULT_ROOT`). Raises ImportError if it
        isn't there, so the comparison harness reports this backend as
        unavailable."""
        self._root = Path(root or os.environ.get("MARCHEMSPEC_DIR") or DEFAULT_ROOT)
        self._library = self._root / "libMarChemSpec.so"
        wrapper = self._root / "examples" / "MarChemSpec.py"
        if not (self._library.is_file() and wrapper.is_file()):
            raise ImportError(
                f"no MarChemSpec at {self._root}: run `python scripts/install_marchemspec.py`, "
                "or set MARCHEMSPEC_DIR to an unpacked __MCS_Python directory."
            )
        spec = importlib.util.spec_from_file_location("_marchemspec_wrapper", wrapper)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._marchemspec = module.MarChemSpec

    def _totals(self, water: Water) -> dict[str, float]:
        """Input amount contents (mol/kg seawater), Cl closing the charge
        balance with OH- = `alk`."""
        seawater = seawater_mol_kg(water.sal, mg=water.mg, ca=water.ca, b=water.b)
        totals = {name: seawater[name] for name in ("Na", "Mg", "Ca", "K", "Sr", "SO4", "Br", "F", "B")}
        totals["C"] = water.dic / MMOL_M3_PER_MOL_KG
        totals["OH"] = water.alk / MMOL_M3_PER_MOL_KG
        totals["Cl"] = sum(charge * totals[name] for name, charge in _CHARGE.items() if name != "Cl")
        return totals

    def _speciate(self, totals, temp, sal, atm_co2, atm_pressure) -> CarbonateState:
        t = totals
        species_in = [
            [0.0, t["Na"], t["Mg"], t["Ca"], t["K"], t["Sr"]],
            [t["Cl"], t["SO4"], t["OH"], t["Br"], 0.0, 0.0, 0.0, t["F"]],
            [t["B"], t["C"], 0.0],
        ]
        root = f"{self._root}/"
        ret = self._marchemspec(
            _ICALC_USER_COMPOSITION, float(temp), 1.0, _N_OUTPUTS, root, root,
            iConc=2, nSpecies=_N_SPECIES, Species_in=species_in,
            iFix=0, ValuesFixed=[[0.0, 0.0], [0.0, 0.0]], dll=str(self._library),
        )
        if ret["iFail"] != 0:
            raise SolverConvergenceError(f"MarChemSpec failed (iFail={ret['iFail']}) at temp={temp}, sal={sal}, totals={totals}")

        # Amount-content outputs: the later of each duplicated name.
        outputs = dict(zip(ret["NamesOutputs"], ret["Outputs"]))
        species = {
            name: value
            for names, values in zip(ret["NamesSpecies"], ret["cSpecies_out"])
            for name, value in zip(names, values) if name
        }
        co3_total = sum(species[name] for name in CO3_ION_PAIR_SPECIES)
        oh_total = species["OH"] + species["MgOH"]
        ph, u_ph = outputs["pH(T)"]
        pco2, u_pco2 = outputs["pCO2"]
        fco2, _ = outputs["fCO2"]
        standard = dry_pco2(fco2, temp, sal)
        u_standard = u_pco2 * standard / pco2  # same relative uncertainty
        _, u_pcaco3 = outputs["p[Ca.CO3]"]

        state = CarbonateState(
            ph=ph,
            co3=co3_total * MMOL_M3_PER_MOL_KG,
            oh=oh_total * MMOL_M3_PER_MOL_KG,
            **omega_fields(t["Ca"], co3_total, t["Mg"], oh_total, temp, sal),
            **gas_fields(species["CO2*"], standard, atm_co2, atm_pressure),
            pco2_native=pco2 * 1e6,
        )
        ln10 = math.log(10.0)
        uncertainty = {"ph": u_ph, "pco2surf": u_standard * 1e6, "dpco2": u_standard * 1e6}
        if u_pcaco3 != _MISSING:
            uncertainty["co3"] = state.co3 * ln10 * u_pcaco3
            omega_rel = ln10 * math.hypot(u_pcaco3, MUCCI_PKSP_UNCERTAINTY)
            uncertainty["omega_aragonite"] = state.omega_aragonite * omega_rel
            uncertainty["omega_calcite"] = state.omega_calcite * omega_rel
        state.uncertainty = {name: u for name, u in uncertainty.items() if u != _MISSING}
        return state

    def _solve(self, water: Water, ph_lo: float, ph_hi: float) -> CarbonateState:
        # ph_lo/ph_hi are unused (no bracket); po4/sio3 aren't in the model.
        return self._speciate(self._totals(water), water.temp, water.sal, water.atm_co2, water.atm_pressure)

    def _dose(
        self, water: Water, reagent: str, moles_per_kg: float, alk_equiv: float | None, dic_equiv: float,
        ph_lo: float, ph_hi: float,
    ) -> CarbonateState:
        """Add `moles_per_kg` mol/kg seawater of `reagent`'s cations, carbon
        and alkalinity (`base.REAGENTS`) to the totals and re-solve, as
        PytzerSolver does; the charge balance is kept. Silicates are refused.
        `alk_equiv`/`dic_equiv` are ignored."""
        changes = reagent_changes(reagent, moles_per_kg)
        refuse_silica("MarChemSpecSolver", "MarChemSpec", reagent, changes)
        totals = self._totals(water)
        for name, total in _REAGENT_TOTALS.items():
            totals[total] += changes[name]
        state = self._speciate(totals, water.temp, water.sal, water.atm_co2, water.atm_pressure)
        state.alk, state.dic, state.ca, state.mg = (
            totals[name] * MMOL_M3_PER_MOL_KG for name in ("OH", "C", "Ca", "Mg")
        )
        return state
