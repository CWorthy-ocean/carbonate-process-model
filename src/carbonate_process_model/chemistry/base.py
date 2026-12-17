"""Solver interface and the small pieces every backend shares.

Defines the common `Solver` interface every backend implements, so
the box and column models and the comparison harness can swap between them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, replace
from functools import lru_cache, partial

import numpy as np

# g/cm^3, approximate seawater density, used to convert between volumetric
# (mmol/m^3) and mass-basis (mol/kg) tracer units. Not
# temperature/salinity-dependent.
RHO_SW = 4.1 / 3.996
# mmol/m^3 per mol/kg: multiply mol/kg by this to get this project's
# volumetric units, divide to go back.
MMOL_M3_PER_MOL_KG = 1e6 * RHO_SW

T0_KELVIN = 273.15

# Seawater major-ion composition at S=35, mol/kg seawater: Millero et al.
# (2008) Reference Composition (their Table 4; "B" is total borate). The
# Pitzer backends build their solutions from it, and every backend takes its
# default total Ca2+ from it, via `seawater_mol_kg`.
_SEAWATER_SAL = 35.0
_SEAWATER_MOL_KG = {
    "Na": 0.4689674, "Mg": 0.0528171, "Ca": 0.0102821, "K": 0.0102077, "Sr": 0.0000907,
    "Cl": 0.5458696, "SO4": 0.0282352, "Br": 0.0008421, "F": 0.0000683, "B": 0.0004152,
}

# Default pH search bracket; 13 covers OAE-range alkalinity (pH well above 10).
PH_LO, PH_HI = 4.0, 13.0

# The carbonate ion and its ion pairs, summed into the operational [CO3--] by
# the Pitzer backends that report speciation.
CO3_ION_PAIR_SPECIES = ("CO3", "MgCO3", "CaCO3", "SrCO3")


# Reagents dose() understands without help from the caller: moles of each
# component added per mole of reagent. "DIC" is carbon, "Si" silicate. ALK
# follows from the cations' charge (`reagent_changes`).
REAGENTS = {
    "NaOH": {"Na": 1.0},
    "Ca(OH)2": {"Ca": 1.0}, "Portlandite": {"Ca": 1.0},
    "Mg(OH)2": {"Mg": 1.0}, "Brucite": {"Mg": 1.0},
    "CaCO3": {"Ca": 1.0, "DIC": 1.0}, "Calcite": {"Ca": 1.0, "DIC": 1.0},
    "Aragonite": {"Ca": 1.0, "DIC": 1.0},
    "Na2CO3": {"Na": 2.0, "DIC": 1.0}, "NaHCO3": {"Na": 1.0, "DIC": 1.0},
    "Mg2SiO4": {"Mg": 2.0, "Si": 1.0}, "Forsterite": {"Mg": 2.0, "Si": 1.0},
}
_CATION_CHARGE = {"Na": 1.0, "Ca": 2.0, "Mg": 2.0}


def reagent_changes(reagent: str, moles_per_kg: float) -> dict[str, float]:
    """What adding `moles_per_kg` (mol/kg seawater) of `reagent` adds, mol/kg
    seawater: "ALK" (equivalents, from the cations' charge), "DIC", "Ca",
    "Mg", "Na", "Si". Raises ValueError for a reagent not in `REAGENTS`."""
    if reagent not in REAGENTS:
        raise ValueError(f"unknown reagent {reagent!r}; known reagents are {sorted(REAGENTS)}.")
    changes = dict.fromkeys(("ALK", "DIC", "Ca", "Mg", "Na", "Si"), 0.0)
    for name, per_mole in REAGENTS[reagent].items():
        changes[name] += per_mole * moles_per_kg
        changes["ALK"] += _CATION_CHARGE.get(name, 0.0) * per_mole * moles_per_kg
    return changes


def refuse_silica(backend_name: str, model: str, reagent: str, changes: dict[str, float]) -> None:
    """Raise ValueError if dosing `reagent` (its `reagent_changes`) releases
    silica, for a backend whose chemistry (`model`) has none."""
    if changes["Si"]:
        raise ValueError(
            f"{backend_name} can't dose {reagent!r}: it releases silica, which "
            f"{model} doesn't model (use PhreeqcSolver)."
        )


def kg_water_per_kg(sal: float) -> float:
    """Water mass fraction of seawater, ~(1 - S_A/1000) with absolute
    salinity S_A ~ 1.005 S. The Pitzer backends divide per-kg-seawater
    amounts by this to get the per-kg-water molalities they work in, and
    multiply their results by it on the way back."""
    return 1.0 - 0.001005 * sal


def seawater_mol_kg(
    sal: float, mg: float | None = None, ca: float | None = None, b: float | None = None,
) -> dict[str, float]:
    """Major-ion totals at salinity `sal`, mol/kg seawater: the S=35
    reference composition scaled by sal/35, with `mg`/`ca`/`b` (if given)
    replacing that one component instead."""
    ions = {name: value * sal / _SEAWATER_SAL for name, value in _SEAWATER_MOL_KG.items()}
    for name, override in (("Mg", mg), ("Ca", ca), ("B", b)):
        if override is not None:
            ions[name] = override
    return ions


def water_vapour_pressure(temp: float, sal: float) -> float:
    """Seawater vapour pressure, atm: Weiss & Price (1980)."""
    tk = temp + T0_KELVIN
    return float(np.exp(24.4543 - 67.4509 * (100.0 / tk) - 4.8489 * np.log(tk / 100.0) - 0.000544 * sal))


def co2_fugacity_coefficient(temp: float) -> float:
    """CO2's fugacity coefficient in air at 1 atm: Weiss (1974) virial."""
    tk = temp + T0_KELVIN
    b = -1636.75 + 12.0408 * tk - 3.27957e-2 * tk**2 + 3.16528e-5 * tk**3  # cm^3/mol
    delta = 57.7 - 0.118 * tk
    return float(np.exp((b + 2.0 * delta) / (82.05736 * tk)))


def dry_pco2(fco2_atm: float, temp: float, sal: float) -> float:
    """The standard `pco2surf` basis (atm): the dry-air CO2 mole fraction,
    at 1 atm, of air in equilibrium with fCO2 `fco2_atm`, i.e. fCO2 over
    the fugacity coefficient and the vapour-pressure factor. The same
    quantity as `atm_co2` and as kei_CO2.f90's (and MARBL's) CO2*/ff."""
    return fco2_atm / (co2_fugacity_coefficient(temp) * (1.0 - water_vapour_pressure(temp, sal)))


def gas_fields(co2star: float, pco2_atm: float, atm_co2: float, atm_pressure: float) -> dict[str, float]:
    """`CarbonateState`'s co2star/dco2star/pco2surf/dpco2 from a solved
    CO2* (mol/kg seawater) and the standard dry pCO2 (atm, `dry_pco2`), for
    backends with no seawater Henry's-law constant of their own: the state's
    own CO2*/pCO2 ratio stands in for it when computing the CO2* in
    equilibrium with the atmosphere."""
    pco2surf = pco2_atm * 1e6  # atm -> ppmv
    return dict(
        co2star=co2star * MMOL_M3_PER_MOL_KG,
        dco2star=co2star * (atm_co2 * atm_pressure / pco2surf - 1.0) * MMOL_M3_PER_MOL_KG,
        pco2surf=pco2surf,
        dpco2=pco2surf - atm_co2 * atm_pressure,
    )


class SolverConvergenceError(RuntimeError):
    """Raised when a solver fails to find a valid pH solution.

    Covers both a search bracket that doesn't contain the true root and a
    root finder that exceeds its iteration limit.
    """


def check_bracket(flo: float, fhi: float, ph_lo: float, ph_hi: float) -> None:
    """Raise `SolverConvergenceError` unless the alkalinity residual changes
    sign between `ph_lo` (residual `flo`) and `ph_hi` (residual `fhi`)."""
    if (flo < 0.0) == (fhi < 0.0):
        raise SolverConvergenceError(
            f"[ph_lo={ph_lo}, ph_hi={ph_hi}] does not bracket a root: "
            f"the alkalinity residual has the same sign at both ends "
            f"(fn(ph_lo)={flo:.3g}, fn(ph_hi)={fhi:.3g}). The true pH for "
            "this dic/alk/temp/sal is outside this bracket; widen "
            "ph_lo/ph_hi and retry."
        )


def _scalar_or_layers(x):
    """`x` as a float, or unchanged if it is an array (one value per layer)."""
    return x if np.ndim(x) else float(x)


def _cached_if_scalar(func, *args):
    """Call the `lru_cache`d `func`, bypassing its cache for arrays, which can't be hashed."""
    return (func.__wrapped__ if any(np.ndim(a) for a in args) else func)(*args)


@lru_cache(maxsize=8)
def mucci_ksp(temp: float, sal: float) -> tuple[float, float]:
    """Stoichiometric (aragonite, calcite) solubility products Ksp*,
    (mol/kg-SW)^2, at the surface, from Mucci (1983).

    Identical to PyCO2SYS's `k_aragonite_M83`/`k_calcite_M83` at zero
    pressure, where their pressure correction (and gas constant) drops out.
    """
    tk = temp + T0_KELVIN
    sqrts = np.sqrt(sal)
    log_tk = np.log10(tk)
    log_arag = (
        -171.945 - 0.077993 * tk + 2903.293 / tk + 71.595 * log_tk
        + (-0.068393 + 0.0017276 * tk + 88.135 / tk) * sqrts
        - 0.10018 * sal + 0.0059415 * sqrts * sal
    )
    log_calc = (
        -171.9065 - 0.077993 * tk + 2839.319 / tk + 71.595 * log_tk
        + (-0.77712 + 0.0028426 * tk + 178.34 / tk) * sqrts
        - 0.07711 * sal + 0.0041249 * sqrts * sal
    )
    return _scalar_or_layers(10.0**log_arag), _scalar_or_layers(10.0**log_calc)


# Standard uncertainty in Mucci's pKsp* (aragonite and calcite), Orr et al. (2018).
MUCCI_PKSP_UNCERTAINTY = 0.02


# ln Ksp*(brucite) = c0 + c1/T + c2 ln T + (c3 + c4/T) sqrt(S) + c5 S (T in K),
# fitted by scripts/calibrate_brucite_ksp.py.
_BRUCITE_KSP_COEFFS = (
    -193.40493899870523, 4889.032158650502, 26.865242579844107,
    0.8884919610163706, -81.44342383226298, -0.018880884408645215,
)


@lru_cache(maxsize=8)
def brucite_ksp_star(temp: float, sal: float) -> float:
    """Stoichiometric Ksp* of brucite, Mg(OH)2, in seawater, (mol/kg)^3:
    calibrated so Mg_T x OH_T^2 / Ksp* matches PHREEQC's (pitzer.dat)
    SR("Brucite"); no published seawater value exists."""
    c0, c1, c2, c3, c4, c5 = _BRUCITE_KSP_COEFFS
    tk = temp + T0_KELVIN
    return _scalar_or_layers(np.exp(c0 + c1 / tk + c2 * np.log(tk) + (c3 + c4 / tk) * np.sqrt(sal) + c5 * sal))


def omega_brucite(mg_total: float, oh: float, temp: float, sal: float) -> float:
    """Brucite saturation: Mg_T x OH_T^2 / `brucite_ksp_star` (mol/kg seawater)."""
    return mg_total * oh**2 / _cached_if_scalar(brucite_ksp_star, temp, sal)


def omega_fields(ca_total: float, co3: float, mg_total: float, oh: float, temp: float, sal: float) -> dict[str, float]:
    """Stoichiometric omegas (inputs mol/kg seawater): Ca_T x CO3_T / Mucci
    Ksp* for aragonite and calcite, and `omega_brucite`."""
    ksp_arag, ksp_calc = _cached_if_scalar(mucci_ksp, temp, sal)
    return dict(
        omega_aragonite=ca_total * co3 / ksp_arag,
        omega_calcite=ca_total * co3 / ksp_calc,
        omega_brucite=omega_brucite(mg_total, oh, temp, sal),
    )


@dataclass
class CarbonateState:
    """Output of a carbonate system solve.

    Two different saturation-state quantities, never conflated:

    - omega_*: stoichiometric saturation (`omega_fields`), from each
      backend's own totals, so it inherits each backend's [CO3--]
      (PHREEQC's runs ~4% low). None from the Fortran solver.
    - si_*: PHREEQC's thermodynamic saturation ratio (activities over its
      Ksp), a different quantity. PHREEQC only.

    alk/dic/ca/mg are None from `co2calc` (the caller supplied them). `dose`
    sets them to the post-dose ALK, DIC, total Ca2+ and total Mg2+, since the
    caller supplied a reagent amount rather than target values.

    `uncertainty` maps a field name to its standard uncertainty (1 sigma, in
    that field's units), for the backends that propagate one: PyCO2SYS
    (opt-in) and MarChemSpec. None elsewhere.

    `pco2surf` is the same quantity in every backend: dry-air CO2 at 1 atm
    (`dry_pco2`), comparable with `atm_co2`. `pco2_native` keeps the
    engine's own figure (moist pCO2 or fCO2, µatm) where that differs; None
    for KeiCO2Python, whose own figure is the standard one.
    """

    ph: float  # total hydrogen-ion scale
    co2star: float  # mmol/m^3
    dco2star: float  # mmol/m^3
    pco2surf: float  # dry-air CO2 at 1 atm, ppmv (see above)
    dpco2: float  # ppmv
    co3: float  # carbonate ion [CO3--], mmol/m^3
    oh: float | None = None  # total OH- (free + MgOH+), mmol/m^3
    omega_aragonite: float | None = None
    omega_calcite: float | None = None
    omega_brucite: float | None = None
    si_aragonite: float | None = None
    si_calcite: float | None = None
    si_brucite: float | None = None
    alk: float | None = None  # mmol/m^3, set by dose() only
    dic: float | None = None  # mmol/m^3, set by dose() only
    ca: float | None = None  # total Ca2+, mmol/m^3, set by dose() only
    mg: float | None = None  # total Mg2+, mmol/m^3, set by dose() only
    uncertainty: dict[str, float] | None = None  # field name -> 1-sigma uncertainty
    pco2_native: float | None = None  # the engine's own pCO2/fCO2, µatm


@dataclass(frozen=True)
class Water:
    """Inputs to one carbonate-system solve. Tracers are volumetric
    (mmol/m^3); `mg`/`ca`/`b` are mol/kg seawater."""

    dic: float  # mmol/m^3
    alk: float  # mmol/m^3
    temp: float  # degC
    sal: float
    po4: float = 0.0  # mmol/m^3
    sio3: float = 0.0  # mmol/m^3
    atm_co2: float = 420.0  # ppm
    atm_pressure: float = 1.0  # atm
    mg: float | None = None  # total Mg2+ override, mol/kg seawater
    ca: float | None = None  # total Ca2+ override, mol/kg seawater
    b: float | None = None  # total borate override, mol/kg seawater


# Once a previous solution exists, `solve_near` first tries a pH bracket of it +/- this window.
PH_WINDOW = 0.25


def solve_near(solve, ph_prev, inputs):
    """Call `solve(**inputs)` in a narrow pH bracket around `ph_prev` (None: no
    previous solution), retrying with the full default bracket if the root has
    moved outside it (a forced jump, a dose, ...)."""
    if ph_prev is not None:
        try:
            return solve(ph_lo=ph_prev - PH_WINDOW, ph_hi=ph_prev + PH_WINDOW, **inputs)
        except SolverConvergenceError:
            pass
    return solve(ph_lo=PH_LO, ph_hi=PH_HI, **inputs)


class Solver(ABC):
    """Abstract interface for a carbonate chemistry solver backend.

    Subclasses implement `_solve` (and may override `_dose`); the public
    `co2calc` and `dose` build a `Water` and resolve the pH bracket.
    """

    # Upper pH bound when the caller gives no `ph_hi`.
    default_ph_hi: float = PH_HI
    # Whether `dose` reacts a reagent outside `REAGENTS` given without `alk_equiv` (see `dose`).
    reacts_any_reagent: bool = False

    def co2calc(
        self,
        dic: float,
        alk: float,
        temp: float,
        sal: float,
        po4: float = 0.0,
        sio3: float = 0.0,
        atm_co2: float = 420.0,
        atm_pressure: float = 1.0,
        ph_lo: float = PH_LO,
        ph_hi: float | None = None,
        mg: float | None = None,
        ca: float | None = None,
        b: float | None = None,
    ) -> CarbonateState:
        """Solve the carbonate system for the given tracer/forcing state.

        `ph_lo`/`ph_hi` bound the pH search (`ph_hi` defaults to the
        backend's `default_ph_hi`): a solver raises `SolverConvergenceError`
        if the true solution falls outside that range (PyCO2SYS and Pytzer
        solve directly and ignore them).

        `mg`/`ca`/`b` (mol/kg seawater) override the backend's salinity-derived
        Mg2+, Ca2+, and total borate, where it has a slot for them. Every
        backend accepts all three; which ones actually take effect:

        - PhreeqcSolver, PytzerSolver, MarChemSpecSolver: all three (real
          multi-ion speciation).
        - KeiCO2PythonSolver, PyCO2SYSSolver: `b` (pH solve); `ca` and `mg`
          enter only the omegas (CaCO3 and brucite), never the pH solve.
        - KeiCO2FortranSolver: none -- the compiled interface has no slot.

        `po4`/`sio3` are ignored where the chemistry has no phosphate or
        silicate: PhreeqcSolver ignores `po4` (pitzer.dat has no P), and
        PytzerSolver ignores both (its CWTD23 library has neither).
        """
        water = Water(dic, alk, temp, sal, po4, sio3, atm_co2, atm_pressure, mg, ca, b)
        return self._solve(water, ph_lo, ph_hi if ph_hi is not None else self.default_ph_hi)

    def co2calc_layers(self, ph_prev=None, **inputs) -> CarbonateState:
        """`co2calc` for every layer of a column at once. Each input is an array,
        one value per layer, or a scalar for all; `ph_prev` is the layers' previous
        pH, if any, to start from. Returns a `CarbonateState` whose fields are
        arrays (None where the backend gives None; no `uncertainty`).

        This default solves the layers one by one; a backend that can solve
        them together overrides it."""
        arrays = {name: np.asarray(v, dtype=float) for name, v in inputs.items() if v is not None}
        n = max([a.size for a in arrays.values()])
        arrays = {name: np.broadcast_to(a, (n,)) for name, a in arrays.items()}
        states = [solve_near(self.co2calc, None if ph_prev is None else float(ph_prev[k]),
                             {name: float(a[k]) for name, a in arrays.items()}) for k in range(n)]
        return CarbonateState(**{
            f.name: None if getattr(states[0], f.name) is None else np.array([getattr(s, f.name) for s in states])
            for f in fields(CarbonateState) if f.name != "uncertainty"})

    @abstractmethod
    def _solve(self, water: Water, ph_lo: float, ph_hi: float) -> CarbonateState:
        """Solve `water` with the pH search bounded by `ph_lo`/`ph_hi`."""

    def dose(
        self,
        dic: float,
        alk: float,
        temp: float,
        sal: float,
        reagent: str,
        moles_per_kg: float,
        alk_equiv: float | None = None,
        dic_equiv: float = 0.0,
        po4: float = 0.0,
        sio3: float = 0.0,
        atm_co2: float = 420.0,
        atm_pressure: float = 1.0,
        ph_lo: float = PH_LO,
        ph_hi: float | None = None,
        mg: float | None = None,
        ca: float | None = None,
        b: float | None = None,
    ) -> CarbonateState:
        """Add `moles_per_kg` (mol/kg seawater) of `reagent` to the
        (dic, alk, ...) water and return the resulting state, with `alk`,
        `dic`, `ca` and `mg` set to the post-dose values.

        This default applies the reagent's stoichiometry from `REAGENTS`
        (ALK, DIC, Ca2+, Mg2+, and silicate via `sio3`) and solves like
        `co2calc`. A reagent not in `REAGENTS` needs `alk_equiv` (and, if it
        adds carbon, `dic_equiv`), in mmol/m^3, and leaves Ca2+/Mg2+
        unchanged; given those, every backend adds it this way (e.g. a
        carbon source standing in for respiration). The Pitzer backends react
        `REAGENTS`, and PHREEQC any reactant it knows that comes without
        `alk_equiv`, with their own chemistry. The other arguments are as for
        `co2calc`.
        """
        water = Water(dic, alk, temp, sal, po4, sio3, atm_co2, atm_pressure, mg, ca, b)
        by_equivalents = reagent not in REAGENTS and alk_equiv is not None
        dose = partial(Solver._dose, self) if by_equivalents else self._dose
        return dose(
            water, reagent, moles_per_kg, alk_equiv, dic_equiv, ph_lo,
            ph_hi if ph_hi is not None else self.default_ph_hi,
        )

    def _dose(
        self, water: Water, reagent: str, moles_per_kg: float, alk_equiv: float | None, dic_equiv: float,
        ph_lo: float, ph_hi: float,
    ) -> CarbonateState:
        seawater = seawater_mol_kg(water.sal, mg=water.mg, ca=water.ca)
        sio3 = water.sio3
        if reagent in REAGENTS:
            changes = reagent_changes(reagent, moles_per_kg)
            alk_add, dic_add = changes["ALK"] * MMOL_M3_PER_MOL_KG, changes["DIC"] * MMOL_M3_PER_MOL_KG
            sio3 += changes["Si"] * MMOL_M3_PER_MOL_KG
        elif alk_equiv is None:
            raise ValueError(
                f"alk_equiv is required to dose {reagent!r}: it isn't in "
                f"REAGENTS ({sorted(REAGENTS)}), so its ALK can't be derived."
            )
        else:
            changes = dict(Ca=0.0, Mg=0.0)
            alk_add, dic_add = alk_equiv, dic_equiv
        dosed_ca, dosed_mg = seawater["Ca"] + changes["Ca"], seawater["Mg"] + changes["Mg"]
        dosed = replace(
            water, dic=water.dic + dic_add, alk=water.alk + alk_add, sio3=sio3, ca=dosed_ca, mg=dosed_mg,
        )
        state = self._solve(dosed, ph_lo, ph_hi)
        return replace(
            state, alk=dosed.alk, dic=dosed.dic,
            ca=dosed_ca * MMOL_M3_PER_MOL_KG, mg=dosed_mg * MMOL_M3_PER_MOL_KG,
        )
