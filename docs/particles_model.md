# The particles model

`carbonate_process_model.particles`: a size-spectrum model of mineral particles (brucite, calcite,
aragonite) in a water column. It is host-agnostic: it imports nothing from the rest of the package
(`tests/coupling/test_boundary.py` checks), takes each layer's chemistry from a host and returns the
dissolved species it exchanged. In this package the host is the box model, through
`carbonate_process_model.coupling`; the same interface (`particles/column.py`) is meant for MARBL in
ROMS (`docs/marbl_coupling.md`). The formulation follows the size-spectrum framework of NASA EXPORTS
(Sec. 3.4).

## What the model does

The column is divided into depth layers, and particles into size bins that
are evenly spaced on a log scale (by default 8 bins from 1 to 100 µm radius).
In each layer and bin the model carries two quantities that an ocean model
can transport: particle **number N** and particle **mass M**. Each time step it:

1. converts (N, M) into a power-law size distribution n(r) = n₀ (r/r₀)^(−β);
2. computes how fast N and M are changing because of sinking, fragmentation,
   aggregation and nucleation;
3. steps N and M forward in time, in substeps short enough for sinking and
   size changes to stay stable (Courant number ≤ 0.5), halving a substep
   if it would make anything negative. Dissolution and growth shift the
   fitted size distribution exactly over each substep, moving the slice
   that crosses a bin edge into the neighbouring bin.

Every process moves number and mass together, so mass is conserved to
round-off. Particle mass only leaves through dissolution (including
particles that shrink below the smallest bin) and sinking out of the
bottom of the column, and only enters through growth and nucleation.
Each step reports these exchanges (`ParticleStepResult.solute_change` for a host
model, see [below](#using-it-from-a-host-model)), which is what a chemistry
model needs in order to return the dissolved Mg and alkalinity to the water.

| Process | What it represents | Formulation |
|---|---|---|
| **Sinking** | Particles settle, larger ones faster, and faster in warm water | Stokes settling (Moras et al. 2024) at each layer's seawater density and viscosity, from its temperature and salinity: density from the one-atmosphere equation of state (UNESCO 1981; Millero & Poisson 1981), viscosity from Sharqawy, Lienhard & Zubair (2010). A 1 µm brucite particle sinks about 1 cm/h at μ = 10⁻³ Pa s, 0.82 cm/h at 15 °C and S 35 |
| **Dissolution / growth** | Particles shrink in undersaturated water and grow in supersaturated water | Saturation Ω from the host model (or, standalone, brucite Ω from Mg, temperature, salinity and pH); surface rate law per mineral, by default Pokrovsky & Schott (2004) for brucite |
| **Fragmentation** | Turbulence breaks particles into two equal halves | Breakup rate increases with size and with the layer's shear rate G |
| **Aggregation** | Particles collide and stick | Brownian, turbulent-shear, and differential-settling collision kernels, each from the layer's water: Brownian ∝ T/μ, shear rate G = √(ε/ν) with ν = μ/ρ, and the layer's settling speeds |
| **Nucleation** | New particles form in supersaturated water | Power-law or classical-nucleation-theory (CNT) rate into the bin holding `r_nuc`; or, under the host API, the induction-time law: a burst of seeds once a layer free of the mineral has been supersaturated long enough |

Each process can be switched off independently (for example by setting its
rate constant to zero), which is how the tests isolate them.

## Using it from a host

A host (this package's box model, through `coupling.py`; MARBL in ROMS later) owns the
chemistry and calls the particles model once per time step. It supplies each mineral's
saturation state Ω, and pH, temperature and salinity, per layer; the particles model returns the dissolved
species released or taken up, in mol/m³ per layer, and what sank out:

```python
from carbonate_process_model.particles import ParticleChemistry, RateLaw, ParticleColumn, brucite, calcite

col = ParticleColumn([brucite(), calcite(rate_law=RateLaw(k_p25=1e-8, k_n25=1e-8))],
                     dz=[10.0] * 5, r_min=1.0, r_max=100.0, n_bins=8)
state = col.new_state()                       # N, M: (n_minerals, n_layers, n_bins)
col.add_particles(state, "brucite", layer=0, moles=0.5,   # mol/m^3 of solid
                  median_radius=5.0, gsd=1.5)              # lognormal by number, um

chem = ParticleChemistry(omega={"brucite": om_b, "calcite": om_c},  # (n_layers,) each
                       ph=ph, temp_c=temp_c, salt=salt)       # salt defaults to 35
res = col.step(state, chem, dt=3600.0)        # Ω held fixed over the step
res.solute_change["ALK"]                      # mol/m^3 per layer (Mg, Ca, DIC, ALK)
res.export["brucite"]                         # mol/m^2 out of the bottom
res.diagnostics["brucite"]["dissolved_mol"]   # per layer, net of growth
```

- **Minerals.** `brucite()`, `calcite(rate_law=...)` and `aragonite(rate_law=...)`
  are built in. A `Mineral` holds its molar mass, density, stoichiometry
  (brucite releases 1 Mg + 2 ALK per mol; CaCO3 1 Ca + 1 DIC + 2 ALK),
  rate law and nucleation law. The calcium carbonates have no default rate
  constants. Two populations of one mineral (say, dosed and precipitated)
  need different names: `brucite().with_(name="brucite_dosed")`.
- **Rate law.** Per unit particle surface, the same form as `kinetics.RateLaw`:
  growth `k_p (Ω − 1)^n_p` and dissolution `(k_a a_H^order + k_n)(1 − Ω)`, each
  constant temperature-dependent (Arrhenius), times a roughness factor. The
  default brucite is `k_diss (1 − Ω)` with the default `Params.k_diss`.
- **Water properties.** Each step, every layer's density, viscosity and
  temperature come from `temp_c` and `salt` (`particles.seawater.fluid_from_ts`)
  and set its settling speeds, shear rate and collision kernels. `Params.cw`
  is the settling prefactor at the reference viscosity `Params.mu_w`
  (10⁻³ Pa s): a layer of viscosity μ uses `cw · mu_w / μ`, so the default is
  exactly Stokes, and `cw = 0` still switches sinking off.
- **Induction-time nucleation.** `Nucleation(law=NUC_INDUCTION, omega_c=...,
  steepness=..., tau_ref=..., n_seed=..., r_seed=...)` is the induction-time law of
  `kinetics.InductionTimeAccumulator`. In each layer holding none of the
  mineral, a progress `state.progress[mineral, layer]` (shape
  (n_minerals, n_layers), zeros in `new_state()`) grows at 1/τ(Ω), with
  τ(Ω) = `tau_ref`·exp[`steepness`·(1/ln²Ω − 1/ln²`omega_c`)], infinite at
  Ω ≤ 1, the rate capped at 1 per s. When it reaches 1, `n_seed` particles
  per m³ (`InductionTimeAccumulator`'s is per kg: multiply by the water's density) of radius
  `r_seed` µm go into the bin holding `r_seed`, and progress restarts from 0;
  while the layer holds the mineral (more than 10⁻¹² mol/m³), progress is held.
  This is done at the start of `step()` with that step's Ω (at most one
  seeding per layer per step); the seeds' mass is taken from the solution
  and reported in `nucleated_mol` and `seeded_mol`. `solve_column` does not
  support this law.
- **Conservation.** Mass that dissolves, grows, nucleates or is clipped
  shows up in `solute_change`, so dissolved + particulate + exported is
  constant for every element.
- **Dilution or mixing** is the host's job: scale `state.N` and `state.M`.
- **Errors.** A step that fails raises `ParticleError` and leaves the state
  unchanged; bad input raises `ValueError`.
- **Parameters.** Shared physics (sinking prefactor, turbulence,
  fragmentation, aggregation) comes from `params=Params(...)`; see the
  `Params` docstring for the fields each `Mineral` overrides.
- **Standalone chemistry.** Without a host, `particles.chemistry.brucite_omega_seawater`
  gives brucite Ω from Mg, T, S and pH with the seawater Ksp*
  calibrated to PHREEQC (as `chemistry.base.brucite_ksp_star`). It is the particles model's
  only built-in chemistry.

Under `ParticleColumn`, each mineral is advanced by
`particles.solver.advance_column(params, grid, bins, state, tend, budget, dt, omega, drdt, fluid)`,
the engine's single entry point: per-layer Ω, dr/dt and water properties
(`Fluid(rho_w, mu_w, temp_k)`) go in, and nothing else about the chemistry
reaches the engine.

Without a host, a single-mineral path with the built-in brucite chemistry
drives the namelist scripts and most of the tests:

```python
from carbonate_process_model.particles import solve_column
from carbonate_process_model.particles.namelist import read_input
from carbonate_process_model.particles.types import State, Tendency

import os
os.chdir("examples/particles_namelist")  # the namelist names its data files relative to this folder
params, grid, env, bins = read_input("input/sspec.in")
params.n_steps = 24
state, tend = State(), Tendency()
budget = solve_column(params, grid, env, bins, state, tend)
print(budget.dissolved_M)       # g/m^3 per layer returned to solution (< 0: growth)
print(budget.export_M)          # g/m^2 sunk out of the column bottom
```

`solve_column` computes brucite Ω from each layer's Mg, temperature,
salinity and pH with the calibrated seawater Ksp*, dr/dt from
`params.k_diss`, and the water's density and viscosity from temperature and
salinity, then calls `advance_column`. The namelist's `rho_w`, `mu_w` and
`T_kelvin` are therefore not the water the particles see: `mu_w` is
the reference viscosity of `cw`, `rho_w` converts Mg to mol/kg in the
brucite chemistry, and `T_kelvin` applies only to a direct
`advance_column` call made without a `fluid`. Calling it again continues
from the current state; a fresh `State()` starts cold from `n0_init` and
`beta_init`.

## Namelist runs

Without a host, `examples/particles_namelist/` runs the model from Fortran-style namelists with its
built-in brucite chemistry: `run_column.py` (a basic column), `run_ph_gradient.py` (a pH-gradient
column with a nucleation pulse, under a minute) and `run_steady_track.py` (60 days of continuous
nucleation with number and mass budgets, 15–20 minutes). Each runs from anywhere and writes to an
`output/` folder beside it.

## Namelist runs: inputs

Each run is set up by a Fortran-style namelist (`&sspec ... /`) and two
text files:

| File | Contents |
|---|---|
| `sspec.in` | Size bins (`r_min`, `r_max`, `n_bins`), mass–size law (`alpha`, `cm`), time step (`dt`, `n_steps`), initial spectrum (`n0_init`, `beta_init`), particle and fluid properties (`rho_p`, `rho_w`, `eps_turb`, `mu_w`, `T_kelvin`), process parameters (`cw`, `k_diss`, `allow_growth`, `b0_frag`, `xi_frag`, `rstar_frag`, `alpha_stick`, `J0_nuc`, `nuc_law`, `gamma_nuc`, `B_cnt`, `r_nuc`), and the paths to the two files below. Anything left out takes its default from `Params()`. `cm` defaults to solid spheres, (4/3)π`rho_p`, so that M is the true particle mass; setting `rho_p` alone updates it |
| `dz.txt` | Layer thicknesses [m], one per line, top to bottom |
| `chem.txt` | One row per layer: depth [m], Mg [mol/m³], temperature [°C], salinity, pH |

Lines starting with `#` are comments. Brucite Ω is computed from Mg, pH,
temperature and salinity (`particles/chemistry.py`), so you don't supply it.
A missing file or a bad namelist entry raises an error that names the file
and what is wrong.

## Namelist runs: output

State files have one row per (layer, bin):

```
# k  z_mid(m)  bin  r(um)  N(#/m3)  M(g/m3)  n0  beta  n(r)
```

## Relation to the Fortran version

The particles model has a Fortran counterpart in ucla-roms, from which this Python version was first
translated line for line. The two have since diverged on purpose (mass conservation, the geometric
mass law, time-step control, budget reporting, host-supplied chemistry, several minerals);
`docs/particles_fortran_divergences.md` lists every change and the Fortran routine it affects, as
the to-do list for bringing the Fortran up to date before it is coupled with MARBL.
