# Examples

Notebooks and scripts that use `carbonate_process_model`, in the `cpm` environment. Each folder
is self-contained: run a notebook from its own folder, and a script from anywhere.

| Folder | What's in it |
|---|---|
| `tour/` | Learning the model: the guided tour (`model_demo.ipynb`, start here), sensitivity explorers, engine comparisons, sweeps |
| `summary_figures/` | The summary figures of the work to date, and the script that makes them |
| `slurry/` | Size-resolved particles (`particles=`): how slurry particle size and mixed-layer depth decide the alkalinity delivered |
| `column_movie/` | Movies of brucite slurry and NaOH doses in a water column (`CarbonateColumnModel`), each with a document of its values and results |
| `water_column/` | A synthetic water column in the layout of ROMS-MARBL output, and the script that makes it |
| `blueprint/` | A column run described by one YAML file, in the style of a C-Star blueprint |
| `ringham2024/` | Fitting precipitation to the Ringham et al. (2024) NaOH experiments, with `MineralKinetics` and with size-resolved particles |
| `particles_namelist/` | The particles model run on its own from Fortran-style namelists, with its built-in brucite chemistry |

## tour/

- `model_demo.ipynb` — start here: a guided tour adding one capability per section, with the
  governing equations. It covers equilibrium chemistry across a set of base states (surface
  regimes, upwelled, estuarine and dosed water) with which engines suit each, saturation states,
  the five engines with their uncertainties and the standard pCO2, reagent dosing, tracked vs
  ALK-only cations, the box model (air-sea exchange, dilution), the no-dose counterfactual and
  uptake efficiency, instant precipitation, and precipitation kinetics with nucleation. It takes
  about 2 minutes with MarChemSpec installed.
- `prescribed_removal_baseline.ipynb` — instant precipitation of aragonite and brucite
  (`kinetics.precipitate_to_omega`) across backends: the long-time limits kinetic runs must
  reach.
- `carbonate_sensitivity_explorer.ipynb` — sweeps `KeiCO2PythonSolver.co2calc`'s inputs one
  (or two) at a time to build intuition for how temperature, salinity, nutrients, the
  atmospheric boundary condition, and gas-transfer parameterizations each affect the
  carbonate system, closing with a saturation-state (Omega) section cross-checked against
  `PyCO2SYSSolver`'s Omega. `temp_sal_forcing.csv` is generated/read back in by
  its closing box-model section.
- `solver_comparison_harness_demo.ipynb` — demonstrates `carbonate_process_model.comparison.compare_solvers`:
  a single input point run through `KeiCO2PythonSolver`, `PyCO2SYSSolver`, `PhreeqcSolver` and
  (if installed) `PytzerSolver` (see the notebook for why `KeiCO2FortranSolver` is excluded),
  ALK and temperature sweeps showing where the backends diverge (in pH *and* pCO2/CO3), a
  structural "what's simplified between them" comparison and capability matrix, a measured
  speed comparison, and -- via `CarbonateBoxModel`, which records every `CarbonateState` field
  each step -- a wind event and an OAE NaOH dose (reacted natively by PHREEQC and Pytzer, an
  ALK bump for the others), showing Omega evolving through the dose.
  `wind_event_forcing.csv` is the forcing file the notebook generates and reads back in --
  also a concrete example of the CSV format `forcing.load_forcing` expects.
- `mg_ca_sensitivity_sweep.py` — a standalone script demonstrating
  `comparison.grid_points`/`random_points`/`run_sweep`: a grid and a random sample varying
  ALK/Mg2+/Ca2+, run through the Python, PyCO2SYS, and PHREEQC backends (the Fortran one is
  left out). Of these, only `PhreeqcSolver`'s pH responds to `mg`/`ca` (see `Solver.co2calc`'s
  docstring); the other backends are included to show that explicitly. Run with
  `python examples/tour/mg_ca_sensitivity_sweep.py`; writes two result CSVs alongside the script
  (not checked in -- regenerate by running it).
- `composition_sweep_oae_demo.ipynb` — the sweep utility applied to an OAE-relevant study: a
  grid sweep (ALK dose x Mg2+) and a random sample (DIC/ALK/temp/Mg2+/Ca2+ at once) showing how
  precipitation risk (Mucci-basis `omega_aragonite` for every backend, plus PHREEQC's
  thermodynamic `si_aragonite`) depends on seawater composition, not just dose size; and a
  reagent-choice comparison (NaOH/olivine/lime/brucite) reacted natively by both Pitzer models
  (`PhreeqcSolver.dose()`, and `PytzerSolver.dose()` for everything but silica-bearing olivine)
  quantifying how much the "any reagent is just an alkalinity bump" approximation breaks down
  depending on the cation released, and how much the two Pitzer models disagree.

## slurry/

- `brucite_slurry.py` — an Mg(OH)2 slurry dosed as size-resolved particles (`particles=`): how
  median particle size and mixed-layer depth decide how much of the dose's alkalinity the box
  receives before particles sink out, against the instant dose. About 5 minutes. Writes
  `figures/brucite_slurry.png` and its data.

## column_movie/

Example movies: they illustrate what the model can show, and are not validation tests. `movies/` is arranged by
experiment, each in a simple column (uniform water, two-step mixing) and a realistic one:

```
movies/
  brucite_slurry/       brucite_slurry_simple, brucite_slurry_realistic        (.mp4, .gif, and a .md for each)
  runaway_aragonite/    runaway_aragonite_simple, runaway_aragonite_realistic
  realistic_water_column.png    the realistic column's starting profiles
```

- `brucite_slurry_movie.py` — two brucite slurry doses into a 120 m column with a 20 m mixed layer,
  sinking and dissolving; no CaCO₃ can form. Writes `movies/brucite_slurry/brucite_slurry_simple.mp4`, the same
  movie as a looping `.gif`, and, beside them, `movies/brucite_slurry/brucite_slurry_simple.md`: every parameterization, value and source, the placeholders, and the
  run's results. About 3 minutes.
- `runaway_aragonite_movie.py` — secondary precipitation: two NaOH doses into a 12 m mixed layer. The
  first stays in solution; the second forms brucite (placeholder growth rate), then aragonite
  (the package's onset and growth, tuned in `ringham2024/`), in water like those experiments', which removes more alkalinity than the
  doses added. Writes
  `movies/runaway_aragonite/runaway_aragonite_simple.mp4`, `.gif` and `.md`.
- `realistic_column_movies.py` — both experiments in a more realistic column: smooth profiles of mixing,
  temperature, salinity, DIC and ALK, read from `water_column/synthetic_roms_marbl.nc`, with aragonite as the CaCO₃ that can form
  in both. The slurry forms none. For the NaOH run the DIC and ALK are shifted to the Ringham experiments' water; in the
  file's own water that run forms no aragonite. Writes the `_realistic` movies. About 5 minutes each.

## water_column/

- `make_synthetic_roms.py` — writes `synthetic_roms_marbl.nc`: formulas, not model output, with ucla-roms's
  variable names, dimensions, units and depths, in one file. `load_roms_column` reads it as it would real output.

## blueprint/

- `brucite_slurry_column.yaml` — reproduces the run in `column_movie/movies/brucite_slurry/brucite_slurry_realistic.mp4`:
  `python -m carbonate_process_model.blueprint examples/blueprint/brucite_slurry_column.yaml`. About a minute and a half; writes
  `output/brucite_slurry_column.nc`.

## particles_namelist/

- `run_column.py`, `run_ph_gradient.py`, `run_steady_track.py` — the particles model on its own,
  configured by the namelists and profiles in `input/`, with its built-in brucite chemistry: a basic
  column; a pH-gradient column with a nucleation pulse (under a minute); 60 days of continuous
  nucleation with number and mass budgets (15–20 minutes). Each writes to `output/` beside it.

## summary_figures/

- `summary_figures.py` — writes the summary figures in `figures/` (data cached in
  `figures/data/`; `--recompute` redoes the solves).

## ringham2024/: precipitation after NaOH additions

`ringham2024_precipitation_demo.ipynb` fits and tests the precipitation kinetics against the
aquarium and tank NaOH-addition experiments of Ringham et al. (2024, Biogeosciences 21, 3551). Its
slow results are cached in `data/cache/`, so the notebook runs as committed; the
pipeline below regenerates them. Files:

"Main model" in these files is the notebook's fitted `MineralKinetics` configuration: aragonite
only, nucleating at Ω_c = 29, growing with n_p = 2 and k_p25 = 4.93e-9 mol m⁻² s⁻¹, and lost at
4.62 per day in the aquaria (none in the tank). It is fitted in the notebook's section 7 and set in
`ringham2024_kinetic_runs.py` (`ARAGONITE`, `AQUARIUM_LOSS`, `minerals_for`); the brucite tests
and the size-resolved particle fit are scored against it.

- `data/`: the paper's supplementary data (`supplementary_data.csv`, the PDFs), the
  experiment setups (`setups.csv`) and the aquaria's end points (`aquaria_endpoints.csv`).
- `ringham2024_data.py`: loads them, in µmol/kg, removing the aquaria's evaporation.
- `ringham2024_refit.py`: least-squares fits of the kinetics; writes the `refit_*.json` and
  `growth_by_option.json` caches.
- `ringham2024_kinetic_runs.py`: runs the precipitating experiments with each engine; writes the
  `kinetic_runs_*.csv` caches.
- `ringham2024_lookup.py`: a MarChemSpec lookup table (`lookup_marchemspec_*.npz`), so the slow
  engine can drive a 12-day run.
- `ringham2024_build_demo.py`: writes the notebook. Edit the notebook there, not in the `.ipynb`.
- `ringham2024_particles.py`: the same experiments with the aragonite as size-resolved particles
  (continuous nucleation, growth, Stokes settling instead of a fitted loss), fitted to the same
  targets and compared with `MineralKinetics` (`figures/ringham2024_particles.png`). It fits the
  pH 10.0-10.3 cases better and the held-back pH 9.5-9.9 aquaria worse: continuous nucleation
  can't switch on as sharply as `MineralKinetics`'s threshold. Kept as a comparison; the package's default
  is the threshold. `--fit` refits (~25 min).

To regenerate, in order (each step reads the previous one's caches):

```bash
cd examples/ringham2024
python ringham2024_refit.py --mode growth             # aragonite growth per gas-exchange option
python ringham2024_refit.py --mode main               # the main model's scores
for mode in three ksp bloss; do                       # the brucite tests, from four starting points
  for start in 0 1 2 3; do python ringham2024_refit.py --mode $mode --start $start; done
done
python ringham2024_kinetic_runs.py kei_co2_python pyco2sys pytzer phreeqc marchemspec_lookup
python ringham2024_kinetic_runs.py kei_co2_python pyco2sys pytzer phreeqc marchemspec_lookup --option B  # and C
python ringham2024_build_demo.py ringham2024_precipitation_demo.ipynb
jupyter nbconvert --to notebook --execute --inplace ringham2024_precipitation_demo.ipynb
```

The fits and the PHREEQC and MarChemSpec runs take hours and use many processes (`--workers`).
The notebook computes its remaining caches (`engines_at_states.csv`, `gas_exchange_*.csv`,
`kp_response_421.csv`, `kw_grid_*.csv`) on first run.

## Scripts

- `../scripts/install_marchemspec.py`: installs the optional MarChemSpec engine (Linux).
- `../scripts/calibrate_brucite_ksp.py`: fits brucite's seawater Ksp* to PHREEQC (pitzer.dat) and
  prints the coefficients for `base._BRUCITE_KSP_COEFFS`.
