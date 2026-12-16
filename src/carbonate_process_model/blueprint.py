"""Run the box or the column model from a blueprint: one YAML file that says everything about a run.

    python -m carbonate_process_model.blueprint my_run.yaml

or, from Python, `ds = run_blueprint("my_run.yaml")`. Annotated examples are
examples/blueprint/brucite_slurry_box.yaml and brucite_slurry_column.yaml. Each section goes to one model object, with
that object's own argument names and units, so a misspelled entry stops the run:

  engine         the chemistry solver: `name` (see ENGINES) and its arguments
  box or column  CarbonateBoxModel or CarbonateColumnModel: which one is there picks the model
  water_column   load_roms_column: `location`, `file_hash`, and its arguments (optional; column only)
  forcing        load_forcing: `location`, `file_hash` (optional)
  doses          label -> Dose, with `particles` a SizeDistribution (optional)
  particles      SizeResolvedParticles, with `populations` name -> ParticlePopulation (optional);
                 a population's `nucleation` is an InductionTimeAccumulator
  minerals       mineral name -> values replacing those in its `kinetics.mineral_kinetics`:
                 single-size precipitation, which doesn't sink (optional; box only)
  run            the model's `run`
  output         `location`: the NetCDF file to write

`application`, `name`, `description` and `code` are for C-Star. This module runs
the model that is installed, and warns if `code.commit` isn't set; it does not
fetch that commit or check that it is the one installed. Paths are relative to
the blueprint. `file_hash` (sha256, optional) stops the run if an input file
isn't the one the blueprint was written with. The output keeps the blueprint's
text in its attribute `blueprint`. A box's output has the columns of
`CarbonateBoxModel.run` as variables along `time`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import warnings
from pathlib import Path

import pandas as pd
import xarray as xr
import yaml

from . import __version__
from .box import CarbonateBoxModel
from .column import CarbonateColumnModel
from .coupling import ParticlePopulation, SizeDistribution, SizeResolvedParticles
from .doses import Dose
from .forcing import load_forcing
from .kinetics import InductionTimeAccumulator, mineral_kinetics
from .water_column import load_roms_column

APPLICATION = "carbonate_process_model"

#: engine name -> (module in chemistry/, class); imported only when used, as some need extra packages
ENGINES = {
    "kei_co2_python": ("kei_co2_python", "KeiCO2PythonSolver"), "kei_co2_fortran": ("kei_co2_fortran", "KeiCO2FortranSolver"),
    "pyco2sys": ("pyco2sys_backend", "PyCO2SYSSolver"), "phreeqc": ("phreeqc_backend", "PhreeqcSolver"),
    "pytzer": ("pytzer_backend", "PytzerSolver"), "marchemspec": ("marchemspec_backend", "MarChemSpecSolver"),
}
_REQUIRED = ("application", "engine", "run", "output")
_OPTIONAL = ("name", "description", "code", "box", "column", "water_column", "forcing", "doses", "particles", "minerals")

#: units of the box's output; `_box_dataset` adds those of each mineral and particle population
_BOX_UNITS = {
    "hour": "hours", "wind": "m s-1", "temp": "degC", "sal": "1", "ph": "1", "pco2surf": "ppm", "dpco2": "ppm",
    "pco2_native": "uatm", "flux": "mmol m-2 s-1",
    **dict.fromkeys(("dic", "alk", "ca", "mg", "sio3", "co2star", "dco2star", "co3", "oh", "alk_dose", "uptake"), "mmol m-3"),
    **{f"{kind}_{mineral}": "1" for kind in ("omega", "si") for mineral in ("aragonite", "calcite", "brucite")},
}
_BOX_MINERAL_UNITS = {"n": "kg-1", "m": "mmol m-3", "progress": "1"}
_BOX_PARTICLE_UNITS = {"mol": "mmol m-3", "N": "m-3", "r_mean": "um", "export": "mmol m-2", "dissolved": "mmol m-3",
                       "nucleated": "mmol m-3", "dosed": "mmol m-3"}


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
    _model_section(blueprint)
    return blueprint


def _model_section(blueprint: dict) -> str:
    """"box" or "column": the one the blueprint has, with no section that belongs to the other."""
    found = [name for name in ("box", "column") if name in blueprint]
    if len(found) != 1:
        raise ValueError(f"a blueprint needs either a box or a column section; this one has {' and '.join(found) or 'neither'}.")
    other = {"box": "water_column", "column": "minerals"}[found[0]]
    if blueprint.get(other):
        raise ValueError(f"a {found[0]} can't use the section {other}.")
    return found[0]


def _input(section: dict, folder: Path) -> Path:
    """Take `location` and `file_hash` out of `section`; returns the path, its contents checked."""
    path, expected = folder / section.pop("location"), section.pop("file_hash", None)
    if expected is not None:
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != expected:
            raise ValueError(f"{path!s} is not the file this blueprint was written with: its sha256 is {found}.")
    return path


def build(blueprint: dict, folder: str | Path) -> tuple[CarbonateBoxModel | CarbonateColumnModel, dict]:
    """The model, and the arguments for its `run`. `folder`: where the blueprint's paths start."""
    folder = Path(folder)
    kind = _model_section(blueprint)
    sections = ("engine", kind, "water_column", "forcing", "doses", "particles", "minerals", "run")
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
    if b["minerals"]:
        parts["minerals"] = [mineral_kinetics(mineral, **(values or {})) for mineral, values in b["minerals"].items()]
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
    model = {"box": CarbonateBoxModel, "column": CarbonateColumnModel}[kind]
    return model(engine, **b[kind], **parts), dict(b["run"], doses=doses)


def _box_dataset(df: pd.DataFrame, model: CarbonateBoxModel) -> xr.Dataset:
    """The box's results table as a Dataset along `time` (days, as the column's), with
    units; what the engine doesn't report is left out."""
    units = dict(_BOX_UNITS)
    for mk in model.minerals:
        units.update({f"{mk.mineral.lower()}_{name}": unit for name, unit in _BOX_MINERAL_UNITS.items()})
    for p in model.particles.populations if model.particles is not None else ():
        units.update({f"particles_{p.label}_{name}": unit for name, unit in _BOX_PARTICLE_UNITS.items()})
    ds = xr.Dataset(coords={"time": ("time", df["time"].to_numpy() / 86400.0,
                                     dict(long_name="time since the start", units="days"))})
    for name in df.columns.drop(["time", "gas_transfer"]):
        if df[name].notna().any():
            ds[name] = ("time", df[name].to_numpy(dtype=float), dict(units=units[name.removeprefix("u_")]))
    ds.attrs = dict(title="carbonate_process_model box", model_version=__version__, engine=type(model.solver).__name__,
                    gas_transfer=df["gas_transfer"].iloc[0], dt=model.dt, cell_depth=model.cell_depth)
    return ds


def run_blueprint(path: str | Path, write: bool = True) -> xr.Dataset:
    """Run the blueprint at `path`; returns its output, and writes it to `output.location` unless `write` is False."""
    path = Path(path)
    blueprint = read_blueprint(path)
    if not (blueprint.get("code") or {}).get("commit"):
        warnings.warn("the blueprint has no code.commit, so it doesn't say which version of the model it needs.", stacklevel=2)
    model, arguments = build(blueprint, path.parent)
    ds = model.run(**arguments)
    if isinstance(model, CarbonateBoxModel):
        ds = _box_dataset(ds, model)
    ds.attrs.update(blueprint=path.read_text(), name=str(blueprint.get("name", "")))
    if write:
        output = path.parent / blueprint["output"]["location"]
        output.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(output)
    return ds


def main():
    parser = argparse.ArgumentParser(description="Run the box or the column model from a blueprint.")
    parser.add_argument("blueprint", type=Path)
    path = parser.parse_args().blueprint
    run_blueprint(path)
    blueprint = read_blueprint(path)
    print(f"ran {blueprint['run']['days']:g} days; wrote {path.parent / blueprint['output']['location']}")


if __name__ == "__main__":
    main()
