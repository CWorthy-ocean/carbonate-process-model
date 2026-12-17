# carbonate-process-model

Seawater carbonate chemistry, a box model, a water-column model, and mineral particles that precipitate, dissolve and
sink: `carbonate_process_model` (import as `cpm`).

- **Chemistry.** Six interchangeable carbonate-chemistry engines, from MARBL-style constants to full
  Pitzer speciation: pH, CO₂*, pCO₂ and saturation states from DIC, ALK, temperature and salinity.
- **The box model.** A well-mixed box of seawater stepped through time: doses of reagents, air-sea
  CO₂ exchange, dilution toward background water, hourly forcing.
- **The water-column model.** The box with depth: layers mixed vertically, with particles sinking through them,
  starting from uniform water, profiles, or a column of ROMS-MARBL output.
- **Mineral particles**, two ways: a single-size population per mineral (`MineralKinetics`), or the
  **particles model**, a size spectrum per mineral in a water column that nucleates, grows,
  dissolves, fragments, aggregates and sinks.

It was built for ocean alkalinity enhancement (OAE) studies (doses of NaOH, Mg(OH)₂ slurries,
CaCO₃ precipitation), but nothing in it is specific to OAE.

## What's where

```
src/carbonate_process_model/
  box.py          the box and its time step: CarbonateBoxModel                  ← start here
  column.py       the water column and its time step: CarbonateColumnModel
  water_column.py starting water and mixing for the column, from ROMS-MARBL output and other files
  doses.py        doses of reagents (Dose), for the box and the column
  blueprint.py    runs the box or the column model from one YAML file
  chemistry/      the carbonate-chemistry engines (Solver, CarbonateState, six backends)
  kinetics.py     MineralKinetics (single-size particles, `minerals=`) and the mineral data
                  (data/rate_parameters.csv) that both particle options use
  particles/      the particles model (size-resolved, host-agnostic; column.py is its interface)
  coupling.py     the coupler: drives the particles model from the box and the column (`particles=`)
  viz/            movies of a particles run (the water-column view)
  gas_transfer.py, forcing.py, comparison.py    air-sea transfer velocity, hourly forcing, engine comparison
tests/            chemistry/, box/, column/, kinetics/, particles/, coupling/
examples/         tour/ (start here), slurry/, column_movie/, water_column/, blueprint/, ringham2024/, summary_figures/
                  (see examples/README.md)
docs/             box_model.md and particles_model.md (the reference for each), engine validation and
                  deviations, the MARBL coupling design, the particles model's Fortran-port notes
scripts/          environment setup, the MarChemSpec installer, the brucite Ksp* calibration, the Fortran comparison
reference_fortran/  KEI kei_CO2.f90, which the Python chemistry was ported from and is tested against
```

## How the pieces fit

Each step of `CarbonateBoxModel.run` (`box.py`): forcing → doses → carbonate solve → particles →
air-sea exchange and dilution → record. Minerals can form or dissolve in the box in one of two
ways (or both):

| | `minerals=` (`kinetics.MineralKinetics`) | `particles=` (`coupling.SizeResolvedParticles`, the particles model) |
|---|---|---|
| Particles | One population of equal spheres per mineral | A size spectrum per mineral (number and mass in each size bin) |
| Forming | Induction time: nothing until Ω passes a threshold, then a seed of n spheres | The same induction-time law and parameters, seeding the size bins; or a continuous rate J(Ω) |
| Growth and dissolution | Rate law × surface area | Same rate law, per particle size |
| Leaving the box | A fitted first-order `loss` rate | Stokes settling below `cell_depth`, by size, in water of the box's temperature and salinity; fragmentation and aggregation change sizes |
| Solid doses | No | Yes: `Dose(..., particles=SizeDistribution(...))` |
| Coupling | Integrated with exchange and dilution in one stiff solve within each step | Operator split: one particles-model step after each carbonate solve |
| Use it for | Fitting onset and drawdown in well-mixed tanks quickly | Slurry doses, particle size, and particles sinking out of a mixed layer |

**Where the coupling is.** The box and the column drive the same particles model, through the same adapter. The
particles model (`particles/`) never imports the rest of the package
(`tests/coupling/test_boundary.py` checks), so the same interface can be driven by MARBL in ROMS
later (`docs/marbl_coupling.md`). Three files make the connection:

1. `particles/column.py` — the particles model's interface: `ParticleColumn.step(state, chemistry, dt)`
   takes each layer's Ω, pH, temperature and salinity and returns the ALK, DIC, Mg and Ca it
   released or took up, and what sank out of the bottom.
2. `coupling.py` — the adapter: turns the host's chemistry, units and mineral data into the
   particles model's inputs, and its results back into the host's tracers.
3. `box.py` — calls the adapter at four marked points of each step (solid doses, the particle step,
   dilution, output columns). `column.py` does the same for every layer, in shorter sub-steps when
   minerals form fast.

Both particle options take molar masses, densities, rate constants and nucleation parameters from
`src/carbonate_process_model/data/rate_parameters.csv`; values left blank there (brucite's surface
roughness and growth terms; calcite's kinetics; aragonite's dissolution) must be passed in. Aragonite's onset
(Ω = 29) and growth rate are **tuned to the Ringham et al. (2024) experiments**, not measured: `kinetics.py`
lists what was tuned and how to use other values.

## Install

```bash
bash scripts/create_env.sh                 # env `cpm`: the package (editable) with tests, viz, notebooks, Pytzer
conda activate cpm
make -C src/carbonate_process_model/chemistry f2py   # optional: the compiled Fortran engine
python scripts/install_marchemspec.py      # optional, Linux only: the MarChemSpec engine
```

`create_env.sh` runs `conda env create -f environment.yaml` with the packages that suit the computer, and checks
that Pytzer works. On an Apple-silicon Mac an Intel conda would otherwise install an Intel Python, under which
Pytzer's JAX can't run. On Windows, run the `conda env create` command itself.

Or `pip install -e ".[test,viz,phreeqc]"` into an environment of your own (Python ≥ 3.10); `phreeqc` adds the PHREEQC
engine, which the default engine doesn't need.

## Quick start

**The box, with a NaOH dose:**

```python
from carbonate_process_model.box import CarbonateBoxModel, Dose, additional_uptake
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver

model = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=10.0)  # 10 m mixed layer, 15-min steps
run = dict(days=30, dic0=2100.0, alk=2400.0, temp=15.0, sal=35.0, wind=7.0,  # dic0/alk in mmol/m^3
           doses=[Dose(start_hour=0, reagent="NaOH", moles_per_kg=100e-6)])
df = model.run(**run)                       # one row per step: pH, pCO2, omegas, flux, uptake, ...
eff = additional_uptake(model, **run)       # against the no-dose run: extra CO2 per ALK added
```

**Air-sea gas transfer** is set by `piston_model` in `run`, and recorded in the output's `gas_transfer` column:
`"wanninkhof2014"` (default, as MARBL), `"wanninkhof1992"`, `"ho2011"` or `"liss_merlivat1986"`. All are defined
in `gas_transfer.GAS_TRANSFER_MODELS`. A model with a fixed `transfer_velocity` records `"fixed"`.

**The box, with a brucite slurry as size-resolved particles:**

```python
from carbonate_process_model.coupling import ParticlePopulation, SizeDistribution, SizeResolvedParticles

brucite = ParticlePopulation("Brucite", overrides=dict(roughness=1000.0), allow_growth=False)
model = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=10.0,
                          particles=SizeResolvedParticles([brucite], r_min=0.5, r_max=100.0, n_bins=12))
df = model.run(days=5, dic0=2100.0, alk=2400.0, temp=15.0, sal=35.0, wind=7.0,
               doses=[Dose(0, "Mg(OH)2", 200e-6, particles=SizeDistribution(median_radius=3.0, gsd=1.6))])
df[["alk", "particles_brucite_mol", "particles_brucite_export"]]   # mmol/m^3, mmol/m^3, mmol/m^2
```

Brucite's roughness (reactive over geometric surface area) is blank in the mineral data and set
here to an illustrative 1000; it decides how fast a slurry dissolves (at 1, brucite at pH 8.1
shrinks only about 0.008 µm a day). For a slurry, `additional_uptake` gives `efficiency` against the ALK of the whole
dose and `efficiency_released` against the ALK dissolved so far.

**Which model to use for sinking particles.** For anything with depth, use the water column
(`CarbonateColumnModel`, below). The box above is the one-layer case: particles sink out of its
bottom and are counted as export. Both use the same particles and the same settling law.

**Connecting the particles model to another host**, such as an ocean model, which supplies the chemistry
(the box and the column do this for you):

```python
from carbonate_process_model.particles import ParticleChemistry, ParticleColumn, brucite

col = ParticleColumn([brucite()], dz=[10.0] * 5, r_min=1.0, r_max=100.0, n_bins=8)
state = col.new_state()
col.add_particles(state, "brucite", layer=0, moles=0.5, median_radius=5.0, gsd=1.5)
res = col.step(state, ParticleChemistry(omega={"brucite": [0.01] * 5}, ph=[8.1] * 5, temp_c=[15.0] * 5), dt=3600.0)
res.solute_change["ALK"]          # mol/m^3 per layer released to the water
```

More: `examples/tour/model_demo.ipynb` (the guided tour), `docs/box_model.md` (equations, time step,
engines), `docs/particles_model.md` (the particles model in full).

## Tests

```bash
pytest                      # tests of optional engines that aren't installed skip
```

Grouped by part: `tests/chemistry`, `tests/box`, `tests/column`, `tests/kinetics`, `tests/particles` and
`tests/coupling` (including mass and element conservation across the coupling, agreement with
`MineralKinetics` for single-size particles, and the boundary test). Three Pytzer-parametrized tests
need a working JAX install. GitHub runs the tests on every pull request (`.github/workflows/tests.yml`).

## A water column

```python
from carbonate_process_model.box import Dose
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.column import CarbonateColumnModel
from carbonate_process_model.water_column import load_roms_column

water = load_roms_column("examples/water_column/synthetic_roms_marbl.nc", xi=1, eta=1, max_depth=80.0)
model = CarbonateColumnModel(KeiCO2PythonSolver(), water_column=water)
ds = model.run(days=1, wind=7.0, doses=[Dose(0, "NaOH", 1e-4, depth_range=(0, 10))])  # an xarray Dataset
ds.to_netcdf("run.nc")
```

The extra CO2 taken up because of the dose, against the same run without it, is
`column.column_additional_uptake(model, days=1, wind=7.0, doses=[...])`.

Without a file, give the layers, the mixing and the water: `CarbonateColumnModel(solver, dz=4.0, n_layers=30,
mixed_layer_depth=20.0)` and `run(dic0=..., alk=..., temp=..., sal=..., ...)`. The step and its assumptions are in
`column.py`'s docstring; what a ROMS file must hold is in `load_roms_column`'s.

## A run from one YAML file

A blueprint describes a whole run, of the box (a `box` section) or of the column (a `column` section), and
writes NetCDF. The annotated examples:

```bash
python -m carbonate_process_model.blueprint examples/blueprint/brucite_slurry_box.yaml
python -m carbonate_process_model.blueprint examples/blueprint/brucite_slurry_column.yaml
```

It checks the whole blueprint first and lists every problem with the key it is at; from Python, `check_blueprint` does the
same without running anything. C-Star, the CWorthy workflow tool, runs the same files.

## Examples

`examples/README.md` describes each folder: `tour/` (learning the model), `slurry/` (particle size
against mixed-layer depth), `column_movie/` (movies of slurry and NaOH doses in a water column, each with a
document of its values), `water_column/` (a synthetic file in the layout of ROMS-MARBL output), `blueprint/` (a box run and a
column run, each as one YAML file), `ringham2024/` (fitting precipitation to the Ringham et al.
2024 NaOH experiments) and `summary_figures/`.

## Relation to Fortran

- The chemistry started as a Python port of Ben Saenz's KEI `kei_CO2.f90` (`reference_fortran/`),
  changed only in K1/K2 (Lueker et al. 2000, as MARBL); the Python engine is tested against it
  (`docs/validation_cases.md`).
- The particles model has a Fortran counterpart in ucla-roms. The two have diverged on purpose;
  `docs/particles_fortran_divergences.md` lists every change, as the to-do list for porting them to
  the Fortran before coupling with MARBL in ROMS (`docs/marbl_coupling.md`).

## License

Apache-2.0: see [LICENSE](LICENSE). The exception is the published data in
`examples/ringham2024/data/`, which comes from Ringham et al. (2024) and its supplement under
CC BY 4.0; that folder's README lists which files they are.
