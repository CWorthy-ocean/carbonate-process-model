# Coupling the particles model with MARBL in ROMS

Design note for running the particles model beside MARBL inside ROMS. The Python
interface (`carbonate_process_model.particles.column.ParticleColumn`) is shaped like that coupling;
this package's box and column models already drive it the same way (`carbonate_process_model.coupling`). The
Fortran port starts from [particles_fortran_divergences.md](particles_fortran_divergences.md), which
lists every change since the Fortran version.

Items marked **check** need confirming against the ucla-roms and MARBL
sources, which were not to hand when this was written.

## The contract

Each baroclinic step, for each water column, after MARBL has computed the
carbonate system:

```
ROMS/MARBL ──► ParticleChemistry(Ω per mineral, pH, T, S) per layer ──► the particles model step(dt)
           ◄── solute changes per layer: ALK, DIC, Ca, Mg (mol/m³ over dt)
           ◄── export through the bottom (mol/m² per mineral)
```

- The particles model holds Ω fixed over the step and substeps internally, for sinking
  and size-change stability. ROMS's step does not need to shrink.
- Inside, `ParticleColumn.step` turns each mineral's Ω into dr/dt with the
  mineral's rate law and calls `particles.solver.advance_column(..., omega, drdt)`,
  the engine's single entry point. The Fortran component should keep that
  split: chemistry and rate laws outside, an engine that takes per-layer Ω
  and dr/dt.
- Solute changes are built from dissolution, growth, nucleation and clipping
  only, never by differencing the particle mass. So sinking, aggregation and
  fragmentation cannot leak into the chemistry, and elements are conserved
  exactly: dissolved + particulate + exported is constant.
- A failed step raises (in Fortran: returns an error code) and leaves the
  column's particles unchanged.

## What MARBL provides, and what it doesn't

| `ParticleChemistry` field | Source in ROMS/MARBL |
|---|---|
| Ω calcite, Ω aragonite | MARBL's carbonate diagnostics: CO₃ over its calcite and aragonite saturation CO₃ (**check** the exact diagnostic names and whether they are available to the driver each step) |
| Ω brucite | Not in MARBL. Compute it from pH, T, S and Mg, as `omega_brucite` and `brucite_ksp_star` in this package's `chemistry/base.py` do: OH from Kw(T, S) and pH, and Ksp*(T, S) calibrated to PHREEQC. The Fortran component needs its own copy |
| pH (total scale) | MARBL's pH (**check** the scale) |
| T | ROMS temperature |
| S (`salt`) | ROMS salinity. With T it sets the water's density and viscosity, hence settling and collision rates |
| Mg, Ca | MARBL has no Mg or Ca tracers. Either derive them from salinity (as the box model's `track_cations=False` does, and as MARBL's Ω calculation assumes for Ca), or add two excess tracers for dosed Mg and Ca. The first is simpler and loses only the cation change from dissolved or grown solid |

## Tracers ROMS must carry

N and M for every size bin and mineral: 2 × n_bins × n_minerals 3-D
tracers. With 8 bins and three minerals that is 48, compared with MARBL's
roughly 30. Advection and horizontal diffusion of these dominate the added
cost, not the particles model's own arithmetic. A mineral with the induction-time
nucleation law also needs its progress (`ParticleState.progress`), one more
3-D field per mineral; whether it should be advected like a tracer or kept
in place is open. Ways to reduce it:

- Fewer bins (6–8 are enough for the budgets; the tests use 6).
- Only the minerals a run needs (a brucite dosing run needs brucite, plus
  calcite if precipitation matters).
- Sinking is done inside the particles model (it substeps for the settling CFL), so
  ROMS should not also sink these tracers.

## Where the results go

- `solute_change["ALK"]` and `["DIC"]` (mol/m³) × 1000 → MARBL's ALK and DIC
  tracers (mmol/m³), and the ALT_CO2 copies if the run uses them (**check**
  which of those a dose should affect).
- `solute_change["Mg"]` and `["Ca"]` → the excess tracers, if added.
- `export` (mol/m² per mineral) at the seafloor: in a 3-D model the column
  bottom is the seafloor, so this is a sediment flux. Decide whether it is
  buried (lost) or returned by a sediment model; the box model treats it as
  lost below its mixed layer.
- Diagnostics worth writing: dissolved, nucleated and clipped mol per
  layer; the Ω used; substep counts.

## Open items

1. **Rate parameters.** Brucite's roughness (reactive over geometric area)
   decides how fast a slurry dissolves, and is unknown: at 1, brucite at
   pH 8.1 shrinks by about 0.008 µm a day; examples use an illustrative
   1000. Calcite and aragonite need literature rate constants.
2. **Nucleation.** The particles model has the box model's induction-time law
   (`NUC_INDUCTION`) as well as continuous power-law and CNT rates; whichever
   is used, its parameters have to be fitted (the box model's
   `examples/ringham2024/ringham2024_particles.py` fits the CNT law).
3. **Splitting error.** Ω is held fixed over a ROMS step; fast precipitation
   after a large dose can overshoot. The box model's
   `test_operator_splitting_converges_with_dt` measures this for its step
   lengths; repeat it at ROMS's step lengths.
4. **Particles' own transport.** Turbulent mixing of particles is ROMS's job
   (vertical diffusion of the N and M tracers); the particles model does sinking only.
