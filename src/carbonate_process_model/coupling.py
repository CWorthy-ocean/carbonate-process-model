"""The coupler: the box and column models drive the particles model (size-resolved particles).

`SizeResolvedParticles` carries one or more particle populations (brucite,
calcite, aragonite) in a `particles.ParticleColumn`: a single layer as deep as
the box, or the column model's layers. Each step, after the carbonate system
is solved, the particles grow, dissolve, nucleate, fragment, aggregate and
sink for `dt` with the saturation states held fixed; what they release or take
up goes back into each layer's DIC, ALK, Ca and Mg. Particles that sink out of
the bottom layer leave the model (export). This is operator splitting, as ROMS
drives MARBL, and the particles model is meant to be driven the same way there.

This module translates between the two: the host's chemistry, units
(mmol/m^3, mol/kg) and mineral data in, the particles model's results out.
The particles model itself never imports the rest of the package.

Rate constants come from `kinetics.rate_law` (data/rate_parameters.csv) and
stoichiometry from `chemistry.base.REAGENTS`, so there is one source for both.

A population's saturation is `kinetics.saturation(state, mineral, scale) /
solubility_factor`, as for `MineralKinetics`. The same mineral may appear in
`CarbonateBoxModel(minerals=...)` and here; the two populations then compete
for the same saturation and the same Mg/ALK, and if both nucleate, nucleation
is counted twice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from . import particles
from .chemistry.base import MMOL_M3_PER_MOL_KG, CarbonateState, reagent_changes
from .kinetics import InductionTimeAccumulator, RateLaw, induction_nucleation, rate_law, saturation

# Reagent names a solid dose may use, and the mineral each one is.
SOLID_REAGENTS = {
    "Brucite": "Brucite", "Mg(OH)2": "Brucite",
    "Calcite": "Calcite", "CaCO3": "Calcite",
    "Aragonite": "Aragonite",
}
# mol/m^3 per mol/kg seawater.
MOL_M3_PER_MOL_KG = MMOL_M3_PER_MOL_KG / 1e3
KG_PER_M3 = MOL_M3_PER_MOL_KG  # seawater density, kg/m^3 (base.RHO_SW)


@dataclass(frozen=True)
class SizeDistribution:
    """Sizes of dosed particles: a lognormal in radius by number (`median_radius`
    in um, geometric standard deviation `gsd` >= 1; gsd = 1 is monodisperse),
    or `number`, the relative number of particles in each size bin."""

    median_radius: float | None = None
    gsd: float | None = None
    number: tuple | None = None

    def __post_init__(self):
        lognormal = self.median_radius is not None and self.gsd is not None
        if lognormal == (self.number is not None):
            raise ValueError("give either median_radius and gsd, or number")


@dataclass(frozen=True)
class ParticlePopulation:
    """One particle population.

    `mineral`: "Brucite", "Calcite" or "Aragonite" (its saturation field and
    rate parameters). `name`: output and dose label, default the mineral in
    lower case; two populations of one mineral need different names.
    `rate`: a `kinetics.RateLaw`, default `rate_law(mineral, **overrides)`.
    Blank (NaN) parameters must be supplied: roughness, the dissolution
    terms, and the growth terms unless `allow_growth=False`.
    `nucleation`: how new particles form. Default (None): the induction-time
    law (`kinetics.InductionTimeAccumulator`) with the mineral's omega_c,
    steepness, tau_ref, n_seed and r_seed from rate_parameters.csv (for
    aragonite, tuned to the Ringham et al. 2024 data: see `kinetics`), or no
    nucleation if those are blank. `r_seed` must lie within the size bins.
    Or pass an `InductionTimeAccumulator` (converted to the particles model's
    units), or a `particles.Nucleation` to use one of the particles model's
    continuous laws instead.
    """

    mineral: str
    name: str | None = None
    rate: RateLaw | None = None
    overrides: dict = field(default_factory=dict)
    nucleation: object = None
    allow_growth: bool = True
    scale: str = "omega"
    solubility_factor: float = 1.0

    @property
    def label(self) -> str:
        """`name`, or the mineral in lower case: the output-column and dose label."""
        return self.name or self.mineral.lower()

    def law(self) -> RateLaw:
        """The population's `RateLaw`: `rate`, or the tabulated one with `overrides`."""
        return self.rate if self.rate is not None else rate_law(self.mineral, **self.overrides)


def _particle_nucleation(pop: ParticlePopulation):
    """The population's nucleation as a `particles.Nucleation` (see ParticlePopulation)."""
    nuc = pop.nucleation if pop.nucleation is not None else induction_nucleation(pop.mineral)
    if nuc is None:
        return particles.Nucleation()  # blank in rate_parameters.csv: no nucleation
    if isinstance(nuc, InductionTimeAccumulator):
        return particles.Nucleation(
            law=particles.NUC_INDUCTION, omega_c=nuc.omega_c, steepness=nuc.steepness, tau_ref=nuc.tau_ref,
            n_seed=nuc.n_seed * KG_PER_M3,  # per kg -> per m^3
            r_seed=round(nuc.r_seed * 1e6, 12))  # m -> um; rounded so that 1e-7 m is 0.1, not 0.0999..., um
    return nuc


def particle_mineral(pop: ParticlePopulation):
    """The `particles.Mineral` for a population. Every value comes from the box model's
    mineral data: molar mass, density and rate constants from `kinetics.rate_law`
    (rate_parameters.csv plus the population's overrides), stoichiometry from
    `REAGENTS`, nucleation as described in `ParticlePopulation`."""
    law = pop.law()
    needed = ["roughness", "k_a25", "e_a", "acid_order", "k_n25", "e_n"]
    if pop.allow_growth:
        needed += ["k_p25", "e_p", "n_p"]
    missing = [n for n in needed if math.isnan(getattr(law, n))]
    if missing:
        raise ValueError(f"{pop.label}: rate parameters {missing} are blank for {law.mineral}; "
                         f"pass them in overrides= (or allow_growth=False if only the growth "
                         f"terms are missing).")
    grow = pop.allow_growth
    surface_rate = particles.RateLaw(
        k_p25=law.k_p25 if grow else 0.0, e_p=law.e_p if grow else 0.0, n_p=law.n_p if grow else 1.0,
        k_a25=law.k_a25, e_a=law.e_a, acid_order=law.acid_order, k_n25=law.k_n25, e_n=law.e_n,
        roughness=law.roughness, allow_growth=grow)
    changes = reagent_changes(law.mineral, 1.0)
    stoich = {k: v for k, v in changes.items() if k in ("ALK", "DIC", "Ca", "Mg") and v != 0.0}
    return particles.Mineral(pop.label, law.molar_mass, law.density, stoich, surface_rate, _particle_nucleation(pop))


class SizeResolvedParticles:
    """Particle populations for `CarbonateBoxModel` or `CarbonateColumnModel` (`particles=...`).

    `r_min`, `r_max` (um) and `n_bins` set the size bins. `settling=False`
    stops particles sinking. `params` (a `particles.Params`)
    sets the shared physics: turbulence, fragmentation, aggregation.

    Both models call `reset` once per run, then each step `dose` (solid
    doses) and `dilute`. After the carbonate solve the box calls `step`, which
    returns its solute changes, and `record` for its output row; the column
    calls `step_layers` and keeps its own totals and output. An instance holds the particles of the run in progress, so
    give each model its own; don't share one between models run in parallel.
    """

    def __init__(self, populations, *, r_min=1.0, r_max=100.0, n_bins=8, settling=True, params=None):
        self.populations = tuple(populations)
        labels = [p.label for p in self.populations]
        if not labels or len(set(labels)) != len(labels):
            raise ValueError(f"need populations with distinct names, got {labels}")
        self.r_min, self.r_max, self.n_bins = r_min, r_max, n_bins
        self.settling = settling
        self.params = params
        self.minerals = [particle_mineral(p) for p in self.populations]
        # Set by `reset` at the start of each run: the particle column,
        # its particle state (N, M per population, layer and bin) and cumulative totals.
        self.column = None
        self.state = None
        self.totals = {}

    # ------------------------------------------------ setup

    def reset(self, dz) -> None:
        """Start a run with no particles, in a box `dz` m deep or a column of layers `dz` m thick."""
        p = self.params if self.params is not None else particles.default_params()
        if not self.settling:
            p = replace(p, cw=0.0)
        self.column = particles.ParticleColumn(self.minerals, np.atleast_1d(dz), self.r_min, self.r_max,
                                               self.n_bins, params=p)
        self.state = self.column.new_state()
        n = len(self.populations)
        self.totals = {k: np.zeros(n) for k in ("export", "dissolved", "nucleated", "dosed")}

    def population(self, name_or_reagent: str) -> int:
        """Index of the population named `name_or_reagent`, or of the only one
        whose mineral that reagent is."""
        for i, p in enumerate(self.populations):
            if p.label == name_or_reagent:
                return i
        mineral = SOLID_REAGENTS.get(name_or_reagent)
        matches = [i for i, p in enumerate(self.populations) if p.mineral == mineral]
        if len(matches) != 1:
            raise ValueError(f"no single particle population for {name_or_reagent!r} "
                             f"(populations: {[p.label for p in self.populations]}); "
                             "name the population in the dose")
        return matches[0]

    # ------------------------------------------------------------ coupling

    def dose(self, population: int, moles_per_kg: float, sizes: SizeDistribution, layer: int = 0) -> None:
        """Add solid: `moles_per_kg` mol per kg seawater to population index
        `population` (see `population()`) in `layer`, spread over the bins as `sizes`."""
        moles = moles_per_kg * MOL_M3_PER_MOL_KG
        if sizes.number is not None:
            self.column.add_particles(self.state, population, layer, moles, number=sizes.number)
        else:
            self.column.add_particles(self.state, population, layer, moles,
                                      median_radius=sizes.median_radius, gsd=sizes.gsd)
        self.totals["dosed"][population] += moles * 1e3

    def step_layers(self, state: CarbonateState, temp, sal, dt: float) -> particles.ParticleStepResult:
        """Advance the particles of every layer `dt` s under `state`'s chemistry (fields
        one value per layer) and return what the particles model reports. Unlike
        `step`, leaves `totals` alone: the column model keeps its own."""
        omega = {p.label: saturation(state, p.mineral, p.scale) / p.solubility_factor for p in self.populations}
        return self.column.step(self.state, particles.ParticleChemistry(omega, state.ph, temp, salt=sal), dt)

    def step(self, state: CarbonateState, temp: float, sal: float, dt: float) -> dict[str, float]:
        """Advance the particles `dt` s under `state`'s chemistry, in water of
        temperature `temp` (degC) and salinity `sal`; return the solute changes,
        mmol/m^3: {"DIC", "ALK", "Ca", "Mg"}."""
        res = self.step_layers(state, temp, sal, dt)
        d = res.diagnostics
        for i, p in enumerate(self.populations):
            self.totals["export"][i] += res.export[p.label] * 1e3  # mmol/m^2
            self.totals["dissolved"][i] += (d[p.label]["dissolved_mol"][0]
                                            - d[p.label]["clipped_mol"][0]) * 1e3
            self.totals["nucleated"][i] += d[p.label]["nucleated_mol"][0] * 1e3
        return {k: float(res.solute_change.get(k, [0.0])[0]) * 1e3 for k in ("DIC", "ALK", "Ca", "Mg")}

    def dilute(self, fraction: float) -> None:
        """Mix out `fraction` of the particles (box dilution)."""
        if fraction > 0.0:
            self.state.N *= 1.0 - fraction
            self.state.M *= 1.0 - fraction

    # -------------------------------------------------------------- output

    def record(self) -> dict[str, float]:
        """Columns for the results row, named particles_<population>_<field> (so a
        population "brucite_dosed" gives e.g. particles_brucite_dosed_dosed): particulate `mol`
        (mmol/m^3), particle number `N` (per m^3), mass-weighted mean radius
        `r_mean` (um), and cumulative `export` (mmol/m^2), `dissolved` (net of
        growth), `nucleated` and `dosed` (mmol/m^3)."""
        out = {}
        moles = self.column.moles(self.state)
        for i, (p, m) in enumerate(zip(self.populations, self.minerals)):
            pre = f"particles_{p.label}_"
            N = self.state.N[i, 0]
            M = self.state.M[i, 0]
            out[pre + "mol"] = float(moles[p.label][0]) * 1e3
            out[pre + "N"] = float(N.sum())
            with np.errstate(all="ignore"):
                r = np.where(N > 0, ((M / np.where(N > 0, N, 1.0)) / m.cm) ** (1 / 3), 0.0)
            out[pre + "r_mean"] = float((M * r).sum() / M.sum()) if M.sum() > 0 else 0.0
            for k, v in self.totals.items():
                out[pre + k] = float(v[i])
        return out
