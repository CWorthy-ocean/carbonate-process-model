# Divergences from the Fortran

The particles model began as a line-for-line Python translation of its Fortran
counterpart in ucla-roms, and the two matched bit for bit. This file lists every
deliberate change since then and the Fortran routine each one affects (in the
Fortran model's `src/`), so the Fortran can be brought up to date before the
particles model is coupled with MARBL in ROMS. Add an entry whenever a change
alters results.

Python names below are the current ones; "Code organization" at the end
maps them to the Fortran files and routines. The Python no longer runs
without a host: `solve_column`, its brucite chemistry and the namelist runs
were removed (see "Removed from the Python"), and rows that mention them
describe what the Fortran still has.

## Mass law

| Change | Why | Fortran |
|---|---|---|
| `cm` defaults to solid spheres, (4/3)·π·ρ_p, from the new `geometric_cm(rho_p)` (9.634e-12 g/µm³ for brucite), instead of 1e-12 | With 1e-12, M was about 9.6× smaller than the particles' real mass, so the mass lost by shrinking did not equal rate × area × molar mass, and M could not be converted to moles | `ss_constants.F90` (`cm_default`), `ss_types.F90` default; remove `cm` from the example `sspec.in` files |
| The namelist reader derives the molar volume `vm` from `rho_p`, `cm` from `rho_p` when `rho_p` is given without `cm`, and the Stokes prefactor `cw` from `mu_w` when `mu_w` is given without `cw` | Keeps M as the true mass when the particle density changes, and sinking consistent with the viscosity | `ss_io.F90` |

## Mass-conserving transfers

Each process now computes a number tendency and a mass tendency together,
moving the same mass out of one cell and into another. Before, dM/dt was
derived from Bn as `Bn·m(r_centre)·dr` per bin, which gave the two sides of a
transfer different masses and leaked mass.

| Process | Before | Now | Fortran |
|---|---|---|---|
| Sinking | Number flux `n(r_centre)·ws·dr` | Finite-volume flux of the tracers: `ws·N` and `ws·M` | `compute_vertical_flux_divergence` |
| Size advection (dissolution / growth) | Edge flux from the upwind bin's centre value `n(r_centre)`; mass change `Bn·m(r_centre)·dr + N·dm/dt(r_centre)` | Exact shift of the fitted size distribution by δ = (dr/dt)·h each substep (`remap_size_advection`). The slice that crosses a bin edge moves to the neighbouring bin with its shifted mass (Gauss–Legendre integrals of n(r)·m(r+δ)), and the rest stays. Every packet lands inside its destination bin's range, so a bin's mean particle size stays in the bin. Number is conserved exactly, and dissolved mass is the drop in total particle mass. Cells with no usable fit move as one packet at their mean radius. An earlier edge-flux version of this change let mean sizes drift out of their bins, and mass then grew without bound | `compute_size_flux_divergence`, `map_Bn_to_NM_tendencies` (replaced) |
| Shrinking below `r_min` | Particles and their mass deleted | Mass counted as dissolved, number as `dissolved_N` | same |
| Growing past `r_max` | Particles and their mass deleted | No outflow: particles stay in the largest bin and keep growing (as one packet once the bin's mean size passes `r_max`). They still sink at that bin's centre speed, which underestimates sinking for particles far past `r_max`; choose `r_max` to cover the sizes reached | same |
| Fragmentation | Breakup `b·n(r_centre)·dr`; bin 0 lost its particles (no daughter bin) | Breakup `b·N`; the parent's mean mass `b·M` moves to the daughter bin; bin 0 does not fragment | `compute_fragmentation` |
| Aggregation | Collision rate from `n(r_centre)·dr`; mass from bin-centre masses | Collision rate `α·β_ij·N_i·N_j`; each parent loses its bin's mean mass and the product bin gains both | `compute_aggregation` |
| Nucleation | Mass of the nucleation bin's centre particle | Mass of a particle of radius `r_nuc` | `compute_nucleation` |

`compute_Bn_terms` and `map_Bn_to_NM_tendencies` are replaced by
`compute_tendencies` (sinking, fragmentation, aggregation and nucleation,
stepped by forward Euler) and `apply_size_advection` (the remap above). The `Bn_*` arrays are still filled (number tendency per
µm) as diagnostics. New per-process mass tendencies `dM_*` sit beside them,
along with per-layer exchange rates with the solution (`diss_M_rate`,
`diss_N_rate`, `nuc_M_rate`, `nuc_N_rate`) and the column export rates
(`export_M_rate`, `export_N_rate`) (`ss_types.F90`, `SSTendency`; Python `Tendency`).

## Time stepping

| Change | Why | Fortran |
|---|---|---|
| Each `dt` is split into equal substeps so the sinking Courant number and the size shift per substep (relative to the narrowest bin) stay ≤ 0.5 (`CFL_MAX`). Each substep: Euler for sinking, fragmentation, aggregation and nucleation, then the size-advection remap over the same h | At dt = 3600 s on 10 m layers the 75 µm bin had a Courant number near 5.6, which is unstable | `particles_step`, `particles_solve_column` |
| A substep that would make any N or M negative (beyond a relative 1e-9) is halved and retried, up to 40 times (`MAX_HALVINGS`); otherwise the step fails with the new code 6 (`SS_ERR_STEP` in Fortran; Python raises `ParticleError`) | Before, negatives were silently clipped to zero (`fortran_max0`), destroying mass | same; `ss_constants.F90` |
| Remaining round-off negatives are zeroed and the mass added is reported (`clipped_M`, `clipped_N`) | So the budget still closes | same |
| Overshoot below zero that is smaller than 1e-12 of the layer's total N or M (`_DUST_TOL`) is zeroed and reported as clipped, without halving | Nearly empty bins next to a dense population lose their few particles to aggregation at several per second. Halving the whole column's substep for them made one 72-hour stress case take 18.6 hours; with the tolerance it takes minutes, and the clipped amount stays below about 1e-10 of the column | same |

## Reporting

| Change | Fortran |
|---|---|
| `solve_column` takes an optional `Budget` (returned) and fills it with what the call exchanged: `dissolved_M/N`, `nucleated_M/N`, `clipped_M/N` per layer; `export_M/N` for the column; `n_substeps`; `fit_failures` | `ss_core.F90`, `ss_types.F90` (new type) |
| `update_spectrum_from_nm` records `state.fit_failed`: cells with N > 0 and M > 0 whose mean mass no power law in the bin can reproduce, whether the fit failed or fell back to `beta_init` (`n0_beta_from_nm_array(..., return_fallback=True)` exposes the fallback). Size advection moves those cells as one packet | `ss_spectrum.F90`, `ss_types.F90` |
| `run_steady_track` drives `solve_column` hourly and reports number and mass budgets from `Budget`; the `L_rmax` column is gone | `run_steady_track.F90` |

## Input

| Change | Fortran |
|---|---|
| The namelist now also accepts `rho_p`, `rho_w`, `eps_turb`, `mu_w`, `T_kelvin`, `xi_frag`, `rstar_frag`, `r_nuc` (real) and `allow_growth` (logical). Unset values take their `Params()` defaults. | `ss_io.F90` |

## Numerics

| Change | Fortran |
|---|---|
| The bracket test in `n0_beta_from_nm` compares signs instead of multiplying `f_lo·f_hi`, which overflowed when one side was the HUGE sentinel (same result) | `ss_spectrum.F90` |

## Water properties per layer

| Change | Why | Fortran |
|---|---|---|
| Settling, the collision kernel and the shear rate use each layer's own seawater, built from its temperature and salinity (`seawater.fluid_from_ts` → `types.Fluid(rho_w, mu_w, temp_k)`, arrays of n_layers). Density: the one-atmosphere equation of state, UNESCO (1981) / Millero & Poisson (1981). Dynamic viscosity: Sharqawy, Lienhard & Zubair (2010), eqs. 22–23. Before, every layer used `rho_w` = 1025.8 kg/m³, `mu_w` = 10⁻³ Pa s (fresh water near 20 °C) and `T_kelvin` = 293.15 K | Seawater viscosity varies by a factor of about 1.6 between 2 and 28 °C. At 15 °C and S 35 (μ = 1.22·10⁻³ Pa s) a 1 µm brucite particle now sinks at 0.82 cm/h instead of 1.00 (−18%) | `ss_physics.F90`: `settling_velocity`, `shear_rate`, `breakup_frequency`, `collision_kernel`, `compute_vertical_flux_divergence`, `compute_fragmentation`, `compute_aggregation` take per-layer ρ, μ, T; new density and viscosity functions; `ss_types.F90` (`SSEnv` T and S feed them) |
| Settling in layer k: `ws = cw · (mu_w / μ_k) · (ρ_p − ρ_k) · r²`. `Params.cw` stays the prefactor at the reference viscosity `Params.mu_w`, so the default cw = (2/9)·g·10⁻¹²/mu_w becomes exactly (2/9)·g·10⁻¹²/μ_k, and `cw = 0` still switches sinking off | Keeps the namelist's `cw` meaningful and the tests' and hosts' switch | `settling_velocity` |
| Brownian kernel `(2 k T_k / 3 μ_k)(r_i + r_j)(1/r_i + 1/r_j)`; turbulent shear `G_k = √(ε ρ_k / μ_k)` (ε stays one `Params.eps_turb`), which also sets the breakup frequency; differential settling from each layer's settling speeds. Kernels are computed per layer, as (n_layers,) arrays for each pair of bins | Collision rates follow the water | `collision_kernel`, `compute_aggregation`, `breakup_frequency`, `compute_fragmentation` |
| `cfl_substeps` uses the fastest settling speed over all layers | The substep must be stable in the warmest (least viscous) layer | `particles_step` |
| `advance_column(..., drdt, fluid=None)`: `solve_column` builds the fluid from `env.temp_c` and `env.salt`; `ParticleColumn.step` from `ParticleChemistry.temp_c` and the new `ParticleChemistry.salt` (per layer, default 35). (The fluid is now required.) The namelist's `rho_w`, `mu_w`, `T_kelvin` therefore no longer set the water `solve_column` sees: `mu_w` is the reference viscosity of `cw`, and `rho_w` still converts Mg to mol/kg in the brucite chemistry | Sinking uses the water the host already describes | `ss_core.F90` (`particles_step`, `particles_solve_column`), `ss_io.F90` docs |

## Host coupling and multiple minerals

These add an interface rather than change existing results: with the
default brucite and the same Ω, `ParticleColumn` reproduced `solve_column`
exactly.

| Change | Fortran |
|---|---|
| The engine takes per-layer Ω and dr/dt as arguments: `advance_column(params, grid, bins, state, tend, budget, dt, omega, drdt, fluid)` is its single entry point, and `cfl_substeps`, `compute_tendencies`/`compute_nucleation` and the size-advection remap receive them from it. `ParticleColumn` passes the host's values; `solve_column` computes brucite Ω from Mg, T, S, pH and dr/dt from `k_diss` once per call (`builtin_omega_drdt`) and passes them in. Nothing in the engine reads chemistry from the environment any more | `ss_core.F90` (`particles_step` becomes this routine), `ss_physics.F90` (pass Ω and dr/dt down instead of computing them from `SSEnv`) |
| New `minerals.py`: `Mineral` (molar mass, density, stoichiometry, rate law, nucleation), with `brucite`, `calcite` and `aragonite`. The surface rate law takes the box model's form, growth `k_p (Ω − 1)^n_p` and dissolution `(k_a a_H^order + k_n)(1 − Ω)`, each Arrhenius in temperature, times roughness. The default brucite is the original `k_diss (1 − Ω)` | new module |
| New `column.py`: `ParticleColumn` carries several minerals (no mixed aggregates), takes `ParticleChemistry` (Ω per mineral, pH, temperature) from the host, and returns `ParticleStepResult` (solute changes in mol/m³ per species, export, diagnostics). Clipped mass is taken from the solution so elements are conserved. `add_particles` adds a dose of solid with a lognormal or per-bin size distribution. Errors raise `ParticleError` | replaces `ss_roms.F90`; the coupling to MARBL in ROMS should follow this interface |
| `particles_roms.py` (module-level state) is removed; `column.py` replaces it | `ss_roms.F90` |
| `SSEnv` no longer stores hydroxide (`oh`): nothing read it once Ω came from Ksp* | `ss_types.F90`, `ss_core.F90` (`particles_setup_env`) |
| Brucite Ω without a host now uses the box model's seawater Ksp*(T, S), calibrated to PHREEQC (the package's `chemistry.base.brucite_ksp_star`), computed once per `solve_column` call from the layer's Mg, T, S and pH (which are fixed within a call). The fixed Ksp = 10^-10.4 (a thermodynamic constant applied to total concentrations, which gave an Ω about 14× too large) is removed, with `params.ksp`, its namelist key and `brucite_omega(params, mg, oh)` | `ss_physics.F90` (`brucite_omega`), `ss_constants.F90`, `ss_io.F90` |
| The steady-track experiment's pH profile is raised by 0.53 (now 10.08 at the surface to 8.03 at the bottom), so that with the calibrated Ksp* its surface is again supersaturated (peak Ω 3.7, 56 layers; before, 3.8 and 57). Unchanged, it would be undersaturated everywhere and nothing would nucleate | `input/steady_ph/chem.txt` |

## Induction-time nucleation

| Change | Fortran |
|---|---|
| A third nucleation law, `Nucleation(law=NUC_INDUCTION)` (`nuc_law = 2`), the box model's induction time (`kinetics.InductionTimeAccumulator`): fields `omega_c`, `steepness`, `tau_ref` [s], `n_seed` [per m³], `r_seed` [µm]. Per (mineral, layer), while the layer holds none of the mineral (≤ 10⁻¹² mol/m³, `column.INDUCTION_SOLID_TOL`), a progress grows at 1/τ(Ω) = exp[−B(1/ln²Ω − 1/ln²Ω_c)]/τ_ref (0 at Ω ≤ 1, exponent capped at 700, rate at 1 per s); when it reaches 1, `n_seed` particles of radius `r_seed` are added to the bin holding `r_seed` and progress restarts from 0. Held (not reset) while solid is present | `ss_physics.F90` (`compute_nucleation`: a burst source, not a rate), `ss_constants.F90` (new law code), `ss_types.F90` (`SSParams` fields; per-layer progress in the state) |
| Done in `ParticleColumn.step`, operator-split at the start of the step with that step's Ω, at most one seeding per layer per step; the engine's continuous rate is zero for this law and `solve_column` rejects it. The seeds' mass is taken from the solution (`solute_change`) and reported as nucleated (`nucleated_mol`, `nucleated_N`) and in the new `seeded_mol`, `seeded_N`, `progress` diagnostics. `ParticleState` gains `progress` (n_minerals, n_layers), zeros by default; `step()` stays all-or-nothing including progress | the MARBL coupling (`ss_roms.F90` successor) must carry progress as a 2-D field per mineral |

## Code organization

These change no numbers; they make the Python easier to read and use. The
Fortran keeps its own conventions, but its port should follow the
interface.

| Change | Fortran |
|---|---|
| Status codes are replaced by exceptions. `ParticleError` (`errors.py`) is raised when a step fails (the new `SS_ERR_STEP` = 6); bad arguments raise `ValueError`. The spectrum fit returns a boolean `ok` mask instead of per-cell codes | `ierr` arguments throughout; `ss_constants.F90` codes |
| The bit-level trace (`particles_trace.py`, `SS_TRACE_FILE`), Fortran number formatting (`fortran_format.py`), and the Fortran intrinsic emulators (`fortran_sum`, `fortran_nint`, `stop`, `HUGE`, `TINY`, `particles_free_*`) are removed. State files and printed output use Python formatting: the same numbers, but `1.234500E+00` rather than `0.1235E+01`, and three-digit exponents keep the `E` | `ss_trace.F90`; output formats in `ss_io.F90` and the drivers |
| `Params()` holds the defaults; `default_params()` returns it | `particles_default_params` |

### Removed from the Python

The Python runs only under a host (`ParticleColumn`), so these have no Python
counterpart any more. They are in the repository's history up to commit `fe25aeb`.

| Removed | Fortran |
|---|---|
| `solve_column`, `builtin_omega_drdt`, `setup_env`, `setup_uniform_grid`, `init_state_from_spectrum`, `Env`, and the `Params` fields `dt`, `n_steps`, `n0_init`, `k_diss`, `allow_growth` (each mineral's rate law sets growth and dissolution) | `particles_solve_column`, `SSEnv`, `SSParams` |
| `particles/chemistry.py`: $K_W$, hydroxide and brucite Ω. The same Ω formula is `omega_brucite` and `brucite_ksp_star` in the package's `chemistry/base.py` | `ss_physics.F90` |
| `particles/namelist.py` and `examples/particles_namelist/` (the column, pH-gradient and steady-track runs) | `ss_io.F90`, `ss_main.F90`, `run_ph_gradient.F90`, `run_steady_track.F90` |
| The one-cell spectrum functions (`nm_from_n0_beta`, `n0_beta_from_nm`, `integrate_N`, `integrate_M`, `spectrum_n`, `particle_mass`) and `dissolution_rate`, `radius_tendency` (now `Mineral.radius_tendency`) | `ss_spectrum.F90`, `ss_physics.F90` |

Python modules and their Fortran counterparts (in `ucla-roms/the particles model/src`):

| Python | Fortran | Names that changed (Python ← Fortran) |
|---|---|---|
| `solver.py` | `ss_core.F90` | `advance_column` ← `particles_step` (now takes Ω and dr/dt); `default_params`, `init_bins`, `alloc_state`, `alloc_tendency` ← the same with `ss_`; `cfl_substeps` is new |
| `processes.py` | `ss_physics.F90` | point functions unchanged (`settling_velocity`, `shear_rate`, `breakup_frequency`, `collision_kernel` now take an optional per-layer `fluid`; `nucleation_rate`, `find_bin`); `layer_settling` is new; `compute_tendencies` + `apply_size_advection`/`remap_size_advection` ← `compute_Bn_terms`, `compute_size_flux_divergence`, `map_Bn_to_NM_tendencies`; `compute_sinking` ← `compute_vertical_flux_divergence`; `compute_fragmentation`, `compute_aggregation`, `compute_nucleation` unchanged |
| `seawater.py` | — (new; belongs in `ss_physics.F90`) | `seawater_density`, `seawater_viscosity`, `fluid_from_ts` |
| `spectrum.py` | `ss_spectrum.F90` | `n0_beta_from_nm_array` ← `n0_beta_from_nm`; `update_spectrum_from_nm` unchanged |
| `types.py` | `ss_types.F90` | `Params`, `Grid`, `Bins`, `State`, `Tendency` ← `SSParams` … `SSTendency`; `Budget` and `Fluid` are new; `build_vertical_grid` ← `particles_build_vertical_grid`; `alloc_budget` is new; `particles_free_*` removed |
| `constants.py` | `ss_constants.F90` | status codes moved to `errors.py` |
| `errors.py` | `ss_constants.F90` (`SS_OK`, `SS_ERR_*`) | `ParticleError` |
| `column.py`, `minerals.py` | — (replace `ss_roms.F90`) | new: the host coupling |
| `tests/particles/test_point_functions.py`, `test_engine_smoke.py`, `test_processes.py` | `tests/test_spectrum.F90`, `test_column.F90`, `test_sanity_Bn.F90` (with `ss_test_utils.F90`) | each check is now its own pytest test |
