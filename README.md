# carbonate-process-model

Seawater carbonate chemistry, a box model, and mineral particles that precipitate, dissolve and
sink: `carbonate_process_model` (import as `cpm`).

- **Chemistry.** Six interchangeable carbonate-chemistry engines, from MARBL-style constants to full
  Pitzer speciation: pH, CO₂*, pCO₂ and saturation states from DIC, ALK, temperature and salinity.
- **The box model.** A well-mixed box of seawater stepped through time: doses of reagents, air-sea
  CO₂ exchange, dilution toward background water, hourly forcing.
- **Mineral particles**, two ways: a single-size population per mineral (`MineralKinetics`), or the
  **particles model**, a size spectrum per mineral in a water column that nucleates, grows,
  dissolves, fragments, aggregates and sinks.

It was built for ocean alkalinity enhancement (OAE) studies (doses of NaOH, Mg(OH)₂ slurries,
CaCO₃ precipitation), but nothing in it is specific to OAE.

## What's where

```
src/carbonate_process_model/
  box.py          the box and its time step: CarbonateBoxModel, Dose            ← start here
  chemistry/      the carbonate-chemistry engines (Solver, CarbonateState, six backends)
  kinetics.py     MineralKinetics (single-size particles, `minerals=`) and the mineral data
                  (data/rate_parameters.csv) that both particle options use
  particles/      the particles model (size-resolved, host-agnostic; column.py is its interface)
  coupling.py     the coupler: drives the particles model from the box (`particles=`)
  viz/            movies of a particles run (Recorder, the water-column view)
  gas_transfer.py, forcing.py, comparison.py    air-sea transfer velocity, hourly forcing, engine comparison
tests/            chemistry/, box/, kinetics/, particles/, coupling/
examples/         tour/ (start here), slurry/, column_movie/, ringham2024/, summary_figures/,
                  particles_namelist/   (see examples/README.md)
docs/             box_model.md and particles_model.md (the reference for each), engine validation and
                  deviations, the MARBL coupling design, the particles model's Fortran-port notes
scripts/          the MarChemSpec installer and the brucite Ksp* calibration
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

**Where the coupling is.** The particles model (`particles/`) never imports the rest of the package
(`tests/coupling/test_boundary.py` checks), so the same interface can be driven by MARBL in ROMS
later (`docs/marbl_coupling.md`). Three files make the connection:

1. `particles/column.py` — the particles model's interface: `ParticleColumn.step(state, chemistry, dt)`
   takes each layer's Ω, pH, temperature and salinity and returns the ALK, DIC, Mg and Ca it
   released or took up, and what sank out of the bottom.
2. `coupling.py` — the adapter: turns the box's chemistry, units and mineral data into the
   particles model's inputs, and its results back into the box's tracers.
3. `box.py` — calls the adapter at four marked points of each step (solid doses, the particle step,
   dilution, output columns).

Both particle options take molar masses, densities, rate constants and nucleation parameters from
`src/carbonate_process_model/data/rate_parameters.csv`; values left blank there (brucite's surface
roughness and growth terms; calcite's and aragonite's kinetics) must be passed in.

## Install

```bash
conda env create -f environment.yaml       # env `cpm`: the package (editable) with tests, viz, notebooks, Pytzer
conda activate cpm
make -C src/carbonate_process_model/chemistry f2py   # optional: the compiled Fortran engine
python scripts/install_marchemspec.py      # optional, Linux only: the MarChemSpec engine
```

Or `pip install -e ".[test,viz]"` into an environment of your own (Python ≥ 3.10).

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
shrinks only about 0.008 µm a day).

**The particles model on its own**, with chemistry you supply (any host does this):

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

Grouped by part: `tests/chemistry`, `tests/box`, `tests/kinetics`, `tests/particles` and
`tests/coupling` (including mass and element conservation across the coupling, agreement with
`MineralKinetics` for single-size particles, and the boundary test). Three Pytzer-parametrized tests
need a working JAX install.

## Examples

`examples/README.md` describes each folder: `tour/` (learning the model), `slurry/` (particle size
against mixed-layer depth), `column_movie/` (a movie of slurry doses in a 120 m water column, with a
document of every value and its source), `ringham2024/` (fitting precipitation to the Ringham et al.
2024 NaOH experiments), `summary_figures/`, and `particles_namelist/` (the particles model run from
namelists, with its own built-in brucite chemistry).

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
