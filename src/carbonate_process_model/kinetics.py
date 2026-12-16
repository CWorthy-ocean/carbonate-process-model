"""Mineral precipitation and dissolution: MineralKinetics, the `minerals=`
option of `CarbonateBoxModel` (single-size particles; for size-resolved
size-resolved particles see particles.py).

Instant removal (`prescribed_removal`, `precipitate_to_omega`) is the
long-time limit kinetic runs must reproduce. Removal is a negative `dose()`,
so each backend applies its own stoichiometry (`base.REAGENTS`, or PHREEQC's
REACTION).

Kinetics: `RateLaw` grows or dissolves solid already present (parameters from
`data/rate_parameters.csv`, via `rate_law`); a `NucleationLaw` forms new
solid; `MineralKinetics` pairs them; `integrate` steps them in time.

Aragonite's onset and growth in `data/rate_parameters.csv` are TUNED, not
measured. They were chosen so that this model reproduces the NaOH experiments
of Ringham et al. (2024, Biogeosciences 21, 3551; 18-20 degC, S 28-31; see
examples/ringham2024/), and they are the default everywhere:

  omega_c = 29     tuned: onset takes tau_ref at this omega. Together with
                   `steepness` it keeps the pH 9.3-9.7 aquaria clear and
                   precipitates the pH 10.0-10.3 ones. Their pH 9.9 aquarium
                   is not reproduced: the model forms far too much.
  steepness = 1000 chosen: any value above about 200 acts as a switch
  tau_ref = 1 h    convention: trades off against omega_c
  k_p25 = 4.93e-9  tuned, given the next three
  n_p = 2          assumed: orders 1 to 3 fit equally well
  n_seed, r_seed   assumed: 1e10 per kg of 0.1 um; trade off against k_p25
  roughness = 1    assumed: multiplies k_p25
  e_p = 0          no temperature dependence: the data span only 18-20 degC
  loss = 0         the fit used 4.62 per day in the 15 cm aquaria, a property
                   of those tanks, so it is not a default

Other data, or other water, may need other values. To try some without
changing the defaults, pass them: `mineral_kinetics("Aragonite", omega_c=25.0)`
for `minerals=`; or for `particles=`, `ParticlePopulation("Aragonite",
nucleation=replace(induction_nucleation("Aragonite"), omega_c=25.0))`. To change the defaults,
edit the csv and this list. examples/ringham2024/ringham2024_refit.py does the fitting.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from importlib.resources import files
from typing import Protocol

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .chemistry.base import MMOL_M3_PER_MOL_KG, CarbonateState, Solver, reagent_changes, seawater_mol_kg

# scale -> mineral -> CarbonateState field.
_SATURATION_FIELDS = {
    "omega": {"Aragonite": "omega_aragonite", "Calcite": "omega_calcite", "Brucite": "omega_brucite"},
    "SR": {"Aragonite": "si_aragonite", "Calcite": "si_calcite", "Brucite": "si_brucite"},
}


def saturation(state: CarbonateState, mineral: str, scale: str = "omega") -> float:
    """`mineral`'s saturation in `state`: stoichiometric omega (`scale="omega"`)
    or PHREEQC's thermodynamic SR (`scale="SR"`). The two aren't
    interchangeable (docs/phreeqc_reconciliation.md section 3)."""
    if scale not in _SATURATION_FIELDS:
        raise ValueError(f"scale must be 'omega' or 'SR', not {scale!r}.")
    if mineral not in _SATURATION_FIELDS[scale]:
        raise ValueError(f"no saturation for {mineral!r}; known minerals are {sorted(_SATURATION_FIELDS[scale])}.")
    value = getattr(state, _SATURATION_FIELDS[scale][mineral])
    if value is None:
        raise ValueError(f"this backend doesn't report {mineral} saturation on the {scale!r} scale.")
    return value


def prescribed_removal(solver: Solver, mineral: str, moles_per_kg: float, **water) -> CarbonateState:
    """Precipitate `moles_per_kg` (mol/kg seawater) of `mineral` from `water`
    (`co2calc` arguments) instantly; returns the post-removal state."""
    return solver.dose(reagent=mineral, moles_per_kg=-moles_per_kg, **water)


def precipitate_to_omega(
    solver: Solver, mineral: str, target: float = 1.0, scale: str = "omega", xtol: float = 1e-12, **water,
) -> tuple[float, CarbonateState]:
    """Precipitate `mineral` until its saturation falls to `target`. Returns
    (mol/kg seawater precipitated, post-removal state); zero if already at or
    below `target`."""
    states = {}

    def remove(moles: float) -> CarbonateState:
        if moles not in states:
            states[moles] = prescribed_removal(solver, mineral, moles, **water)
        return states[moles]

    def excess(moles: float) -> float:
        return saturation(remove(moles), mineral, scale) - target

    if excess(0.0) <= 0.0:
        return 0.0, states[0.0]

    # Bracket the crossing by doubling from a small removal, capped where a
    # consumed component runs out.
    limit = _removal_limit(mineral, water["dic"], water["alk"], water["sal"], water.get("mg"), water.get("ca"))
    lo, hi = 0.0, limit / 1024
    while excess(hi) > 0.0 and hi < limit:
        lo, hi = hi, min(2.0 * hi, limit)
    moles = brentq(excess, lo, hi, xtol=xtol)
    return moles, remove(moles)


def _removal_limit(mineral: str, dic: float, alk: float, sal: float, mg: float | None, ca: float | None) -> float:
    """Most `mineral` removable (mol/kg seawater): 0.999 x the point where the
    first component it consumes runs out."""
    seawater = seawater_mol_kg(sal, mg=mg, ca=ca)
    available = {
        "Ca": seawater["Ca"], "Mg": seawater["Mg"],
        "DIC": dic / MMOL_M3_PER_MOL_KG, "ALK": alk / MMOL_M3_PER_MOL_KG,
    }
    per_mole = reagent_changes(mineral, 1.0)
    return 0.999 * min(available[name] / per_mole[name] for name in available if per_mole[name] > 0)


_R_GAS = 8.314462618  # J/mol/K
_T25_KELVIN = 298.15


@dataclass(frozen=True)
class RateLaw:
    """Rate of dissolution (R > 0) or precipitation (R < 0) of one mineral,
    mol per kg seawater per s:

        R = -k_p A (omega - 1)^n_p   omega > 1, solid present (m > 0)
            +k_d A (1 - omega)       omega < 1, solid present
            0                        otherwise

    with k_d = k_a a_H+^acid_order + k_n, each k Arrhenius from its 25 degC
    value, and A the area of n equal spheres holding m mol:
    A = roughness (36 pi)^(1/3) n^(1/3) V^(2/3). Unknown parameters are NaN;
    `rate` raises if it needs one.
    """

    mineral: str
    molar_mass: float  # g/mol
    density: float  # g/cm^3
    roughness: float  # reactive / geometric area
    k_p25: float  # precipitation, mol/m^2/s
    e_p: float  # J/mol
    n_p: float  # precipitation order
    k_a25: float  # acid dissolution, mol/m^2/s
    e_a: float  # J/mol
    acid_order: float
    k_n25: float  # neutral dissolution, mol/m^2/s
    e_n: float  # J/mol
    source: str = ""

    def area(self, n: float, m: float) -> float:
        """Reactive area, m^2 per kg, of `n` particles per kg holding `m` mol per kg."""
        if n <= 0.0 or m <= 0.0:
            return 0.0
        (roughness,) = _require(self, "roughness")
        volume = m * self.molar_mass / self.density * 1e-6  # m^3 per kg
        return roughness * (36.0 * math.pi) ** (1 / 3) * n ** (1 / 3) * volume ** (2 / 3)

    def particle_mass(self, radius: float) -> float:
        """mol in one sphere of `radius` (m)."""
        return 4.0 / 3.0 * math.pi * radius**3 * self.density * 1e6 / self.molar_mass

    def rate(self, omega: float, a_h: float, n: float, m: float, temp_k: float) -> float:
        """R (mol/kg/s) at saturation `omega`, H+ activity `a_h`, `n`
        particles and `m` mol of solid per kg, temperature `temp_k` (K)."""
        if m <= 0.0 or omega == 1.0:
            return 0.0
        area = self.area(n, m)
        if omega > 1.0:
            k_p25, e_p, n_p = _require(self, "k_p25", "e_p", "n_p")
            return -_arrhenius(k_p25, e_p, temp_k) * area * (omega - 1.0) ** n_p
        k_a25, e_a, acid_order, k_n25, e_n = _require(self, "k_a25", "e_a", "acid_order", "k_n25", "e_n")
        k_d = _arrhenius(k_a25, e_a, temp_k) * a_h**acid_order + _arrhenius(k_n25, e_n, temp_k)
        return k_d * area * (1.0 - omega)


def _parameters(mineral: str) -> pd.Series:
    """`mineral`'s row of `data/rate_parameters.csv`."""
    table = pd.read_csv(files("carbonate_process_model").joinpath("data/rate_parameters.csv")).set_index("mineral")
    if mineral not in table.index:
        raise ValueError(f"no rate parameters for {mineral!r}; tabulated minerals are {sorted(table.index)}.")
    return table.loc[mineral]


def rate_law(mineral: str, **overrides) -> RateLaw:
    """`mineral`'s `RateLaw` from `data/rate_parameters.csv`, with any
    `overrides` (e.g. a trial `k_p25`) replacing its tabulated values."""
    row = _parameters(mineral)
    values = {f.name: float(row[f.name]) for f in fields(RateLaw) if f.name not in ("mineral", "source")}
    return RateLaw(mineral=mineral, source=str(row["source"]), **{**values, **overrides})


_NUCLEATION_FIELDS = ("omega_c", "steepness", "tau_ref", "n_seed", "r_seed")


def induction_nucleation(mineral: str) -> InductionTimeAccumulator | None:
    """`mineral`'s induction-time nucleation from `data/rate_parameters.csv`, or
    None if any of its omega_c, steepness, tau_ref, n_seed, r_seed is blank."""
    row = _parameters(mineral)
    if any(pd.isna(row[name]) for name in _NUCLEATION_FIELDS):
        return None
    return InductionTimeAccumulator(**{name: float(row[name]) for name in _NUCLEATION_FIELDS})


def mineral_kinetics(mineral: str, *, solubility_factor: float = 1.0, **overrides) -> MineralKinetics:
    """`mineral`'s `MineralKinetics` from `data/rate_parameters.csv`: its
    `RateLaw`, an `InductionTimeAccumulator` (`omega_c`, `steepness`,
    `tau_ref` in s, `n_seed` per kg, `r_seed` in m), `loss` (per day) and
    `solubility_factor`. `overrides` replace any tabulated value; a value
    still blank raises."""
    row = {**_parameters(mineral).to_dict(), **overrides}
    own = (*_NUCLEATION_FIELDS, "loss")
    missing = [name for name in own if pd.isna(row[name])]
    if missing:
        raise ValueError(f"{mineral}'s {', '.join(missing)} unknown (blank); pass them to mineral_kinetics(...).")
    law = rate_law(mineral, **{k: v for k, v in overrides.items() if k not in own})
    nucleation = InductionTimeAccumulator(**{name: float(row[name]) for name in _NUCLEATION_FIELDS})
    return MineralKinetics(law, nucleation, loss=float(row["loss"]), solubility_factor=solubility_factor)


def _arrhenius(k25: float, activation_energy: float, temp_k: float) -> float:
    """`k25` (its value at 25 degC) at `temp_k`, K, for `activation_energy`, J/mol."""
    return k25 * math.exp(-activation_energy / _R_GAS * (1.0 / temp_k - 1.0 / _T25_KELVIN))


def _require(law: RateLaw, *names: str) -> tuple[float, ...]:
    """`law`'s values of `names`, raising if any is unknown (NaN)."""
    values = tuple(getattr(law, name) for name in names)
    missing = [name for name, value in zip(names, values) if math.isnan(value)]
    if missing:
        raise ValueError(f"{law.mineral}'s {', '.join(missing)} unknown (NaN); pass them to rate_law(...).")
    return values


class NucleationLaw(Protocol):
    """How new solid forms. `rates(omega, m)` gives (d progress/dt, new
    particles per kg per s, new solid mol per kg per s); when progress
    reaches 1, `seed(law)` gives the (particles, mol) per kg added at once
    and progress restarts from 0."""

    def rates(self, omega: float, m: float) -> tuple[float, float, float]: ...

    def seed(self, law: RateLaw) -> tuple[float, float]: ...


@dataclass(frozen=True)
class InductionTimeAccumulator:
    """While no solid is present, progress grows at 1/tau(omega), with

        tau(omega) = tau_ref exp[B (1/ln^2 omega - 1/ln^2 omega_c)],

    infinite at omega <= 1, so onset takes `tau_ref` at `omega_c` and B
    (`steepness`) sets how fast tau falls above it. Seeds `n_seed` spheres of
    radius `r_seed` (m) per kg."""

    omega_c: float
    steepness: float
    n_seed: float  # particles per kg
    r_seed: float  # m
    tau_ref: float = 86400.0  # s

    def onset_rate(self, omega: float) -> float:
        """1/tau, per s, capped at 1 per s (onset no faster than a second); 0 at omega <= 1."""
        if omega <= 1.0:
            return 0.0
        exponent = -self.steepness * (1.0 / math.log(omega) ** 2 - 1.0 / math.log(self.omega_c) ** 2)
        return min(math.exp(min(exponent, 700.0)) / self.tau_ref, 1.0)

    def tau(self, omega: float) -> float:
        """Induction time, s, at `omega`: 1 / `onset_rate`, infinite at omega <= 1."""
        rate = self.onset_rate(omega)
        return 1.0 / rate if rate > 0.0 else math.inf

    def rates(self, omega: float, m: float) -> tuple[float, float, float]:
        """`NucleationLaw.rates`: progress grows only while there is no solid (`m` = 0)."""
        return (0.0 if m > 0.0 else self.onset_rate(omega)), 0.0, 0.0

    def seed(self, law: RateLaw) -> tuple[float, float]:
        """`NucleationLaw.seed`: `n_seed` spheres of radius `r_seed` of `law`'s mineral."""
        return self.n_seed, self.n_seed * law.particle_mass(self.r_seed)


@dataclass(frozen=True)
class MineralKinetics:
    """One mineral's growth/dissolution and nucleation laws, driven by its
    saturation on `scale` ("omega" or "SR"), with n0 particles and m0 mol of
    solid per kg at the start. `loss` is a first-order rate (per day) at
    which particles and their solid leave the reacting population without
    dissolving. It can represent settling, aggregation or surface poisoning.
    `solubility_factor` multiplies the solubility product the kinetics see,
    for a fresh precipitate more soluble than the crystalline mineral: they
    are driven by saturation / `solubility_factor`, while the solver's
    reported saturation stays against the crystalline Ksp."""

    rate_law: RateLaw
    nucleation: NucleationLaw
    scale: str = "omega"
    n0: float = 0.0
    m0: float = 0.0
    loss: float = 0.0  # per day: settling, aggregation or surface poisoning
    solubility_factor: float = 1.0  # Ksp multiplier for the precipitating phase

    def __post_init__(self):
        if (self.n0 > 0.0) != (self.m0 > 0.0):
            raise ValueError("n0 and m0 must both be zero or both positive.")
        if self.loss < 0.0:
            raise ValueError(f"loss is a rate and must be >= 0, not {self.loss}.")
        if self.solubility_factor <= 0.0:
            raise ValueError(f"solubility_factor must be > 0, not {self.solubility_factor}.")

    @property
    def mineral(self) -> str:
        """The mineral's name, as in rate_parameters.csv and `base.REAGENTS`."""
        return self.rate_law.mineral

    def saturation(self, state: CarbonateState) -> float:
        """The saturation driving this mineral's kinetics in `state`."""
        return saturation(state, self.mineral, self.scale) / self.solubility_factor


def integrate(
    minerals: Sequence[MineralKinetics], carbonate: Callable[[np.ndarray], CarbonateState],
    chem: Sequence[float], solids: np.ndarray, temp_k: float, duration: float, track_cations: bool = True,
    dilution: float = 0.0, background: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0), exchange: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Precipitate, dissolve, nucleate, dilute and exchange CO2 for `duration` s.

    `chem` is [DIC, ALK, Ca excess, Mg excess, Si excess] (mmol/m^3); `solids` has one
    row [particles per kg, solid mol per kg, progress] per mineral;
    `carbonate(chem)` returns the solved `CarbonateState`. Solid formed or
    dissolved changes `chem` by `base.REAGENTS` stoichiometry, Ca/Mg only
    if `track_cations`. `dilution` (1/s) relaxes `chem` toward `background`
    and particles toward zero; each mineral's `loss` removes particles too. `exchange` (1/s, gas-transfer velocity over
    depth) adds `exchange * dco2star` to DIC. Returns the new (chem, solids)
    and the CO2 taken up (mmol/m^3).
    """
    background = np.asarray(background, dtype=float)
    m_tol = 1e-15  # mol/kg: solid below this is integration noise, treated as none
    # mmol/m^3 of [DIC, ALK, Ca, Mg, Si] released per mol/kg of each mineral dissolved.
    tracked = 1.0 if track_cations else 0.0
    release = MMOL_M3_PER_MOL_KG * np.array([
        [c["DIC"], c["ALK"], tracked * c["Ca"], tracked * c["Mg"], c["Si"]]
        for c in (reagent_changes(mk.mineral, 1.0) for mk in minerals)
    ]).reshape(-1, 5)
    n_chem = 5
    # y = [DIC, ALK, Ca excess, Mg excess, Si excess, CO2 taken up, then (n, m, progress) per mineral].
    first = n_chem + 1  # index of the first mineral's n
    # Particles leave by dilution, and by each mineral's loss (settling, aggregation, poisoning), 1/s.
    removal = dilution + np.array([[mk.loss / 86400.0] for mk in minerals]).reshape(-1, 1)

    def rates(y):
        chem, solid = y[:n_chem], y[first:].reshape(-1, 3)
        state = carbonate(chem)
        reaction = np.empty((len(minerals), 3))  # d(particles, solid, progress)/dt from chemistry
        for k, (mk, (n, m, _)) in enumerate(zip(minerals, solid)):
            m = m if m > m_tol else 0.0
            omega = mk.saturation(state)
            r = mk.rate_law.rate(omega, 10.0 ** -state.ph, n, m, temp_k)  # mol/kg/s, + dissolving
            d_progress, d_n, d_m = mk.nucleation.rates(omega, m)
            reaction[k] = (d_n, d_m - r, d_progress)
        uptake = exchange * state.dco2star
        d_chem = -reaction[:, 1] @ release - dilution * (chem - background)
        d_chem[0] += uptake
        d_solid = reaction - removal * solid * (1.0, 1.0, 0.0)
        return np.concatenate([d_chem, [uptake], d_solid.ravel()])

    def seed(y, k):
        n, m = minerals[k].nucleation.seed(minerals[k].rate_law)
        solid = y[first:].reshape(-1, 3)
        solid[k] += (n, m, -solid[k, 2])
        y[:n_chem] -= m * release[k]

    def crossing(index, level, direction):
        def fn(t, y):
            return y[index] - level
        fn.terminal, fn.direction = True, direction
        return fn

    def solve(fn, span, y0, atol, **kwargs):
        # Stiff solve, retried with LSODA if BDF fails or breaks down.
        try:
            sol = solve_ivp(fn, span, y0, method="BDF", rtol=1e-6, atol=atol, **kwargs)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            sol = None
        if sol is None or not sol.success:
            sol = solve_ivp(fn, span, y0, method="LSODA", rtol=1e-6, atol=atol, **kwargs)
        if not sol.success:
            raise RuntimeError(f"precipitation kinetics failed: {sol.message}")
        return sol

    def onset_speeds(chem):
        # d(progress)/dt of each mineral, with no solid present.
        state = carbonate(chem)
        return np.array([mk.nucleation.rates(mk.saturation(state), 0.0)[0] for mk in minerals])

    def onset_only(y):
        # True when no mineral has solid and nucleation only advances progress (adds no particles).
        solid = y[first:].reshape(-1, 3)
        if (solid[:, 1] > 0.0).any():
            return False
        state = carbonate(y[:n_chem])
        return all(mk.nucleation.rates(mk.saturation(state), 0.0)[1:] == (0.0, 0.0) for mk in minerals)

    y = np.concatenate([np.asarray(chem, dtype=float), [0.0], np.asarray(solids, dtype=float).ravel()])
    atol = np.concatenate([[1e-9] * first, np.tile([1.0, m_tol, 1e-9], len(minerals))])
    t = 0.0
    while t < duration:
        solid = y[first:].reshape(-1, 3)
        dy = rates(y)
        if (solid[:, 1] <= 0.0).all() and not dy[:first].any():
            # Nothing forms or exchanges: chemistry is fixed and progress grows linearly.
            speed = dy[first:].reshape(-1, 3)[:, 2]
            wait = np.divide(1.0 - solid[:, 2], speed, out=np.full_like(speed, np.inf), where=speed > 0)
            step = min(wait.min(), duration - t)
            solid[:, 2] += speed * step
            t += step
            if step == wait.min():
                seed(y, int(wait.argmin()))
            continue
        if minerals and onset_only(y):
            # No solid yet: solve the chemistry alone, then integrate progress along it
            # (a quadrature, kept out of the stiff solve), and seed where it reaches 1.
            sol = solve(lambda t, z: rates(np.concatenate([z, y[first:]]))[:first], (t, duration), y[:first], atol[:first],
                        dense_output=True)
            times = np.unique(np.concatenate([np.linspace(a, b, 6) for a, b in zip(sol.t[:-1], sol.t[1:])] or [sol.t]))
            speeds = np.array([onset_speeds(sol.sol(ti)[:n_chem]) for ti in times])  # (time, mineral)
            gained = np.cumsum(0.5 * (speeds[1:] + speeds[:-1]) * np.diff(times)[:, None], axis=0)  # trapezoid rule
            progress = solid[:, 2] + np.concatenate([np.zeros((1, len(minerals))), gained])
            reached = np.argwhere(progress >= 1.0)
            if reached.size:
                i, k = reached[0]  # first time index (and its mineral) where progress reaches 1
                frac = (1.0 - progress[i - 1, k]) / (progress[i, k] - progress[i - 1, k])
                t = times[i - 1] + frac * (times[i] - times[i - 1])
                y[:first] = sol.sol(t)
                solid[:, 2] = progress[i - 1] + frac * (progress[i] - progress[i - 1])
                seed(y, int(k))
            else:
                y[:first], t = sol.y[:, -1], duration
                solid[:, 2] = progress[-1]
            continue
        # Stop when a mineral without solid reaches progress 1 (seed it), or one
        # with solid dissolves to 0 (remove its particles).
        events = [(k, "seed", crossing(first + 3 * k + 2, 1.0, 1.0)) if m <= 0.0
                  else (k, "gone", crossing(first + 3 * k + 1, 0.0, -1.0))
                  for k, m in enumerate(solid[:, 1])]
        sol = solve(lambda t, y: rates(y), (t, duration), y, atol, events=[fn for _, _, fn in events])
        y, t = sol.y[:, -1].copy(), sol.t[-1]
        solid = y[first:].reshape(-1, 3)
        for (k, kind, _), times in zip(events, sol.t_events):
            if times.size and kind == "seed":
                seed(y, k)
            elif times.size:
                solid[k, :2] = 0.0
        solid[solid[:, 1] < m_tol, :2] = 0.0
    return y[:n_chem], y[first:].reshape(-1, 3), float(y[n_chem])
