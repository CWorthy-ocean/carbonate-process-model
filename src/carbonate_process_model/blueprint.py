"""Run the column model from a blueprint: one YAML file that says everything about a run.

    python -m carbonate_process_model.blueprint my_run.yaml

or, from Python, `ds = run_blueprint("my_run.yaml")`. An annotated example is
examples/blueprint/brucite_slurry_column.yaml. Each section goes to one model object, with
that object's own argument names and units, so a misspelled entry stops the run:

  engine         the chemistry solver: `name` (see ENGINES) and its arguments
  column         CarbonateColumnModel
  water_column   load_roms_column: `location`, `file_hash`, and its arguments (optional)
  forcing        load_forcing: `location`, `file_hash` (optional)
  doses          label -> Dose, with `particles` a SizeDistribution (optional)
  particles      SizeResolvedParticles, with `populations` name -> ParticlePopulation (optional);
                 a population's `nucleation` is an InductionTimeAccumulator
  run            CarbonateColumnModel.run
  output         `location`: the NetCDF file to write

`application`, `name`, `description` and `code` are for C-Star. This module runs
the model that is installed, and warns if `code.commit` isn't set; it does not
fetch that commit or check that it is the one installed. Paths are relative to
the blueprint. `file_hash` (sha256, optional) stops the run if an input file
isn't the one the blueprint was written with. The output keeps the blueprint's
text in its attribute `blueprint`.

Only the column model is covered, not the box.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import warnings
from pathlib import Path

import xarray as xr
import yaml

from .column import CarbonateColumnModel
from .coupling import ParticlePopulation, SizeDistribution, SizeResolvedParticles
from .doses import Dose
from .forcing import load_forcing
from .kinetics import InductionTimeAccumulator
from .water_column import load_roms_column

APPLICATION = "carbonate_process_model"

#: engine name -> (module in chemistry/, class); imported only when used, as some need extra packages
ENGINES = {
    "kei_co2_python": ("kei_co2_python", "KeiCO2PythonSolver"), "kei_co2_fortran": ("kei_co2_fortran", "KeiCO2FortranSolver"),
    "pyco2sys": ("pyco2sys_backend", "PyCO2SYSSolver"), "phreeqc": ("phreeqc_backend", "PhreeqcSolver"),
    "pytzer": ("pytzer_backend", "PytzerSolver"), "marchemspec": ("marchemspec_backend", "MarChemSpecSolver"),
}
_REQUIRED = ("application", "engine", "column", "run", "output")
_OPTIONAL = ("name", "description", "code", "water_column", "forcing", "doses", "particles")


def read_blueprint(path: str | Path) -> dict:
    """The blueprint's contents, with its sections checked."""
    blueprint = yaml.safe_load(Path(path).read_text())
    if not isinstance(blueprint, dict):
        raise ValueError(f"{path!s} is not a blueprint.")
    unknown, missing = set(blueprint) - {*_REQUIRED, *_OPTIONAL}, set(_REQUIRED) - set(blueprint)
    if unknown or missing:
        raise ValueError(f"blueprint sections unknown: {sorted(unknown)}; missing: {sorted(missing)}.")
    if blueprint["application"] != APPLICATION:
        raise ValueError(f"application is {blueprint['application']!r}, not {APPLICATION!r}.")
    return blueprint


def _input(section: dict, folder: Path) -> Path:
    """Take `location` and `file_hash` out of `section`; returns the path, its contents checked."""
    path, expected = folder / section.pop("location"), section.pop("file_hash", None)
    if expected is not None:
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != expected:
            raise ValueError(f"{path!s} is not the file this blueprint was written with: its sha256 is {found}.")
    return path


def build(blueprint: dict, folder: str | Path) -> tuple[CarbonateColumnModel, dict]:
    """The model, and the arguments for its `run`. `folder`: where the blueprint's paths start."""
    folder = Path(folder)
    sections = ("engine", "column", "water_column", "forcing", "doses", "particles", "run")
    b = {name: dict(blueprint.get(name) or {}) for name in sections}  # copies: entries are taken out below

    name = b["engine"].pop("name")
    if name not in ENGINES:
        raise ValueError(f"unknown engine {name!r}; known: {sorted(ENGINES)}.")
    module, solver = ENGINES[name]
    engine = getattr(importlib.import_module(f".chemistry.{module}", __package__), solver)(**b["engine"])

    parts = {}
    if b["particles"]:
        populations = []
        for label, p in b["particles"].pop("populations").items():
            p = dict(p)
            if p.get("nucleation") is not None:
                p["nucleation"] = InductionTimeAccumulator(**p["nucleation"])
            populations.append(ParticlePopulation(name=label, **p))
        parts["particles"] = SizeResolvedParticles(populations, **b["particles"])
    if b["forcing"]:
        parts["forcing"] = load_forcing(_input(b["forcing"], folder), **b["forcing"])
    if b["water_column"]:
        parts["water_column"] = load_roms_column(_input(b["water_column"], folder), **b["water_column"])

    doses = []
    for d in b["doses"].values():
        d = dict(d)
        if d.get("particles") is not None:
            d["particles"] = SizeDistribution(**d["particles"])
        if d.get("depth_range") is not None:
            d["depth_range"] = tuple(d["depth_range"])
        doses.append(Dose(**d))
    return CarbonateColumnModel(engine, **b["column"], **parts), dict(b["run"], doses=doses)


def run_blueprint(path: str | Path, write: bool = True) -> xr.Dataset:
    """Run the blueprint at `path`; returns its output, and writes it to `output.location` unless `write` is False."""
    path = Path(path)
    blueprint = read_blueprint(path)
    if not (blueprint.get("code") or {}).get("commit"):
        warnings.warn("the blueprint has no code.commit, so it doesn't say which version of the model it needs.", stacklevel=2)
    model, arguments = build(blueprint, path.parent)
    ds = model.run(**arguments)
    ds.attrs.update(blueprint=path.read_text(), name=str(blueprint.get("name", "")))
    if write:
        output = path.parent / blueprint["output"]["location"]
        output.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(output)
    return ds


def main():
    parser = argparse.ArgumentParser(description="Run the column model from a blueprint.")
    parser.add_argument("blueprint", type=Path)
    path = parser.parse_args().blueprint
    ds = run_blueprint(path)
    print(f"ran {float(ds.time[-1]):g} days; wrote {path.parent / read_blueprint(path)['output']['location']}")


if __name__ == "__main__":
    main()
