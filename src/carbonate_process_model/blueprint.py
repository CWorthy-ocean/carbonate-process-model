"""Run the box or the column model from a blueprint: one YAML file that says everything about a run.

    python -m carbonate_process_model.blueprint my_run.yaml

or, from Python, `ds = run_blueprint("my_run.yaml")`. Annotated examples are
examples/blueprint/brucite_slurry_box.yaml and brucite_slurry_column.yaml. Each section goes to one model object, with
that object's own argument names and units:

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
  output         `location`: the NetCDF file to write (optional: by default `<name>.nc` beside the
                 blueprint, or the blueprint file's own name with .nc if it has no `name`)

Paths are relative to the blueprint, and every one sits under a `location` key. `file_hash`
(sha256, optional) stops the run if an input file isn't the one the blueprint was written with.
An empty section or mapping (`overrides:` with nothing under it) counts as empty; any other entry
left empty is refused unless None is what its argument takes by default.

Before anything runs, `check_blueprint` lists every problem it finds, each naming its key: an
entry the model doesn't take (`run.windd`), a dose off the time step or outside the column, an
unknown reagent, `days` (or a column's `output_every`) not a whole number of steps, a mineral
constant left blank, an input file that changed, an engine whose package isn't installed, and a
number YAML reads as text (it reads `975e-6` as text: write 9.75e-4). It builds the model to do so,
but never steps it or writes a file, so what only a run shows (a solve that doesn't converge, say)
can still stop one. `simulate`, `run_blueprint` and the command line stop with that list if it
isn't empty. The output keeps the blueprint's text in its attribute `blueprint`. A box's output
has the columns of `CarbonateBoxModel.run` as variables along `time`.

C-Star, the CWorthy workflow tool, is to run blueprints too, with one more set of top-level keys.
`application`, `name`, `description` and `code` are common to both; the keys in `C_STAR_KEYS` are
C-Star's alone, and this module ignores them, as it does `code`: it runs the model that is installed,
and warns if `code.commit` isn't set, but doesn't fetch that commit or check that it is the one
installed. C-Star clones the model at `code.commit`, calls `check_blueprint` before a job queues
and `simulate` in the job, and writes the Dataset itself, so it ignores `output`. It refuses a
commit whose `API_VERSION` it doesn't know.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib
import inspect
import math
import re
import sys
import warnings
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pandas as pd
import xarray as xr
import yaml

from . import __version__
from .box import CarbonateBoxModel
from .chemistry.base import REAGENTS
from .column import CarbonateColumnModel
from .coupling import ParticlePopulation, SizeDistribution, SizeResolvedParticles, particle_mineral
from .doses import Dose, divides, schedule_doses
from .forcing import load_forcing
from .gas_transfer import gas_transfer_name
from .kinetics import InductionTimeAccumulator, mineral_kinetics
from .water_column import load_roms_column

APPLICATION = "carbonate_process_model"

#: The version of what C-Star calls here (check_blueprint, simulate, C_STAR_KEYS). C-Star refuses a
#: commit whose API_VERSION it doesn't know: raise it when one of those changes in a way C-Star must follow.
API_VERSION: int = 1

#: Top-level keys that are C-Star's alone. This module ignores them, as it does `code`, and `output` outside the CLI.
C_STAR_KEYS = frozenset({"schema_version", "state", "working_dir", "provenance", "baseline", "$schema"})

#: engine name -> (module in chemistry/, class); imported only when used, as some need extra packages
ENGINES = {
    "kei_co2_python": ("kei_co2_python", "KeiCO2PythonSolver"), "kei_co2_fortran": ("kei_co2_fortran", "KeiCO2FortranSolver"),
    "pyco2sys": ("pyco2sys_backend", "PyCO2SYSSolver"), "phreeqc": ("phreeqc_backend", "PhreeqcSolver"),
    "pytzer": ("pytzer_backend", "PytzerSolver"), "marchemspec": ("marchemspec_backend", "MarChemSpecSolver"),
}
_MODELS = {"box": CarbonateBoxModel, "column": CarbonateColumnModel}
#: model -> the section only the other model has
_NOT_FOR = {"box": "water_column", "column": "minerals"}
#: the model's sections, in the order they are built; then the other top-level keys a blueprint may have
_SECTIONS = ("engine", "box", "column", "particles", "minerals", "forcing", "water_column", "doses", "run")
_OTHER_KEYS = ("application", "name", "description", "code", "output")
_SECONDS_PER_DAY = 86400.0
#: a number as text, as YAML leaves `975e-6` (no decimal point) or `2.0e4` (no sign on the exponent)
_NUMBER = re.compile(r"[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?")
#: entries whose values are text even when they look like numbers
_TEXT_ENTRIES = frozenset({"location", "file_hash", "name", "reagent", "mineral", "population"})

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


class BlueprintError(ValueError):
    """A blueprint that can't run. `problems`: every problem found, each naming its key."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("\n  ".join(["the blueprint can't run:", *self.problems]))


class _Problems:
    """Where the problems found while building a blueprint go: raised at the first (`collect=False`,
    for `build`), or listed in `found` (for `check_blueprint`)."""

    def __init__(self, collect: bool):
        self.collect = collect
        self.found: list[str] = []

    def add(self, key: str | None, message: str, error: type[Exception] = ValueError) -> None:
        """A problem at blueprint key `key` (None: the blueprint as a whole)."""
        text = message if key is None else f"{key}: {message}"
        if not self.collect:
            raise error(text)
        self.found.append(text)

    def attempt(self, key: str, make, *args, **kwargs):
        """`make(*args, **kwargs)`; when listing, None after recording why it failed."""
        if not self.collect:
            return make(*args, **kwargs)
        try:
            return make(*args, **kwargs)
        except Exception as error:  # whatever a part refuses is a problem with the blueprint
            reason = str(error)
            if not reason or not isinstance(error, (ValueError, TypeError, OSError, ImportError)):
                reason = f"{type(error).__name__}: {reason}"
            self.found.append(f"{key}: {reason}")
            return None


def read_blueprint(path: str | Path) -> dict:
    """The blueprint's contents, with its top level checked: its sections, `application`, and the
    file its output goes to. C-Star's keys (`C_STAR_KEYS`) are let through and not used."""
    blueprint = _load(path)
    problems = _Problems(collect=True)
    _model_section(blueprint, problems)
    _check_file(blueprint, problems)
    if problems.found:
        raise BlueprintError(problems.found)
    return blueprint


def _load(path: str | Path) -> dict:
    """The YAML file at `path`, which must hold a mapping."""
    blueprint = yaml.safe_load(Path(path).read_text())
    if not isinstance(blueprint, dict):
        raise ValueError(f"{path!s} is not a blueprint.")
    return blueprint


def _model_section(blueprint: Mapping, problems: _Problems) -> str | None:
    """"box" or "column": the one the blueprint has (None if it hasn't exactly one), its other top-level keys checked."""
    known = (*_SECTIONS, *_OTHER_KEYS)
    for key in blueprint:
        if key not in known and key not in C_STAR_KEYS:
            close = difflib.get_close_matches(str(key), known, n=1)
            problems.add(str(key), "not a section of a blueprint" + (f"; did you mean {close[0]!r}?" if close else ""))
    for key in ("engine", "run"):
        if key not in blueprint:
            problems.add(key, "missing")
    if "application" in blueprint and blueprint["application"] != APPLICATION:
        problems.add("application", f"{blueprint['application']!r}, not {APPLICATION!r}")
    found = [name for name in ("box", "column") if name in blueprint]
    if len(found) != 1:
        problems.add(None, f"a blueprint needs either a box or a column section; this one has {' and '.join(found) or 'neither'}.")
        return None
    other = _NOT_FOR[found[0]]
    if blueprint.get(other):
        problems.add(other, f"a {found[0]} can't use this section.")
    return found[0]


def _check_file(blueprint: Mapping, problems: _Problems) -> None:
    """What only a blueprint run from its file needs: `application`, and where the command line
    writes the output: `output.location`, or, without it, a file named after `name`."""
    if "application" not in blueprint:
        problems.add("application", f"missing: it should be {APPLICATION!r}")
    output, name = _output(blueprint), blueprint.get("name")
    if output is not None:
        if not isinstance(output, Mapping) or not isinstance(output.get("location"), str):
            problems.add("output", "should have a location: the NetCDF file to write")
        elif set(output) != {"location"}:
            problems.add("output", f"has only a location, not {sorted(set(output) - {'location'})}")
    elif name is not None and (str(name) in ("", ".", "..") or Path(str(name)).name != str(name)):
        problems.add("name", f"{name!r} can't name the output file; give output.location")


def _output(blueprint: Mapping):
    """The blueprint's `output` section; None if it has none, or it is empty."""
    output = blueprint.get("output")
    return None if output is None or output == {} else output


def _output_path(blueprint: Mapping, path: Path) -> Path:
    """Where the command line writes the output of the blueprint at `path`."""
    output, name = _output(blueprint), blueprint.get("name")
    if output is not None:
        return path.parent / output["location"]
    return path.parent / f"{path.stem if name is None else name}.nc"


def _sha256(path: Path) -> str:
    """The file's sha256, read 1 MiB at a time, so that a large file needn't fit in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input(section: dict, key: str, folder: Path, problems: _Problems) -> Path | None:
    """Take `location` and `file_hash` out of `section` (blueprint key `key`); returns the file, its
    contents checked, or None if there isn't one."""
    location, expected = section.pop("location", None), section.pop("file_hash", None)
    if location is None:
        problems.add(f"{key}.location", "missing: the file to read")
        return None
    path = folder / str(location)
    if not path.is_file():
        problems.add(f"{key}.location", f"no file {path}", FileNotFoundError)
        return None
    if expected is not None:
        found = _sha256(path)
        if found != expected:
            problems.add(f"{key}.file_hash", f"{path} is not the file this blueprint was written with: its sha256 is {found}.")
    return path


def _mapping(value, key: str, problems: _Problems) -> dict | None:
    """A copy of `value`, a mapping, with nothing (YAML's empty entry) as an empty one; None if it isn't one."""
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    problems.add(key, f"should be names and values, not {value!r}", TypeError)
    return None


def _yaml_number(text: str) -> str | None:
    """The number `text` written so that YAML reads it as one: a decimal point, and a sign on any
    exponent (9.75e-4, 2.0e+4); None if it is too large for a float."""
    if re.fullmatch(r"[-+]?\d+", text):
        return str(int(text))
    number = float(text)
    if not math.isfinite(number):
        return None
    if "e" not in text.lower() and "e" not in repr(number):  # written plainly, and YAML reads repr's form
        return repr(number)
    mantissa, exponent = f"{number:.15e}".split("e")
    mantissa = mantissa.rstrip("0")
    return f"{mantissa}{'0' if mantissa.endswith('.') else ''}e{int(exponent):+d}"


def _numbers_from_text(value, key: str, problems: _Problems):
    """A copy of `value` (a section's contents) with each number that YAML read as text recorded,
    then made a number so that the checks after this one can go on."""
    if isinstance(value, Mapping):
        return {k: v if k in _TEXT_ENTRIES else _numbers_from_text(v, f"{key}.{k}", problems) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_numbers_from_text(v, f"{key}[{i}]", problems) for i, v in enumerate(value)]
    if isinstance(value, str) and _NUMBER.fullmatch(value.strip()):
        number = _yaml_number(value.strip())
        if number is None:
            problems.add(key, f"{value} is text to YAML, and too large for a number", TypeError)
            return value
        problems.add(key, f"{value} is text to YAML, not a number; write {number}", TypeError)
        return yaml.safe_load(number)
    return value


def _check_arguments(target, arguments: Mapping, key: str, problems: _Problems, supplied: Mapping | None = None) -> bool:
    """Whether `arguments`, the entries under blueprint key `key`, fit `target`'s signature: each it
    doesn't take, and each it needs that isn't there, is recorded. `supplied`: argument name -> where
    in the blueprint it comes from, for the arguments this module fills in."""
    supplied = supplied or {}
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):  # no signature to check against; calling it will tell
        return True
    named = [n for n, p in parameters.items() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    takes_any = any(p.kind is p.VAR_KEYWORD for p in parameters.values())
    owner = getattr(target, "__qualname__", repr(target))
    before = len(problems.found)
    for name, value in arguments.items():
        if name in supplied and name in named:
            problems.add(f"{key}.{name}", f"comes from {supplied[name]}; don't set it here", TypeError)
        elif name in named and value is None and parameters[name].default is not None:
            problems.add(f"{key}.{name}", "empty: give a value" +
                         ("" if parameters[name].default is inspect.Parameter.empty else ", or leave it out for the default"),
                         TypeError)
        elif name not in named and not takes_any:
            close = difflib.get_close_matches(str(name), [n for n in named if n not in supplied], n=1)
            problems.add(f"{key}.{name}", f"not an argument of {owner}" + (f"; did you mean {close[0]!r}?" if close else ""),
                         TypeError)
    for name in named:
        if parameters[name].default is inspect.Parameter.empty and name not in arguments and name not in supplied:
            problems.add(f"{key}.{name}", f"missing: {owner} needs it", TypeError)
    return len(problems.found) == before


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _default(target, name: str):
    """The default of `target`'s argument `name`."""
    return inspect.signature(target).parameters[name].default


def _population(label, spec, key: str, problems: _Problems) -> ParticlePopulation | None:
    """The ParticlePopulation under blueprint key `key`, or None if it can't be made."""
    spec = _mapping(spec, key, problems)
    if spec is None:
        return None
    ok = True
    if "overrides" in spec:
        spec["overrides"] = _mapping(spec["overrides"], f"{key}.overrides", problems)
        ok = spec["overrides"] is not None
    if spec.get("nucleation") is not None:
        values = _mapping(spec["nucleation"], f"{key}.nucleation", problems)
        spec["nucleation"] = None
        if values is not None and _check_arguments(InductionTimeAccumulator, values, f"{key}.nucleation", problems):
            spec["nucleation"] = problems.attempt(f"{key}.nucleation", InductionTimeAccumulator, **values)
        ok = ok and spec["nucleation"] is not None
    if not (_check_arguments(ParticlePopulation, spec, key, problems, {"name": "the population's label"}) and ok):
        return None
    population = problems.attempt(key, ParticlePopulation, name=label, **spec)
    if population is None or problems.attempt(key, particle_mineral, population) is None:
        return None  # particle_mineral: the population's rate constants, so that a blank one is named here
    return population


def _dose(spec, key: str, kind: str, problems: _Problems) -> Dose | None:
    """The Dose under blueprint key `key`, or None if it can't be made."""
    spec = _mapping(spec, key, problems)
    if spec is None:
        return None
    ok = True
    if spec.get("particles") is not None:
        sizes = _mapping(spec["particles"], f"{key}.particles", problems)
        spec["particles"] = None
        if sizes is not None and _check_arguments(SizeDistribution, sizes, f"{key}.particles", problems):
            spec["particles"] = problems.attempt(f"{key}.particles", SizeDistribution, **sizes)
        ok = spec["particles"] is not None
    if spec.get("depth_range") is not None:
        if kind == "box":
            problems.add(f"{key}.depth_range", "places a dose in a water column (a column section); the box has no depth")
        if isinstance(spec["depth_range"], (list, tuple)) and len(spec["depth_range"]) == 2:
            spec["depth_range"] = tuple(spec["depth_range"])
        else:
            problems.add(f"{key}.depth_range", f"should be [top, bottom] in m, not {spec['depth_range']!r}", TypeError)
            ok = False
    if not (_check_arguments(Dose, spec, key, problems) and ok):
        return None
    return problems.attempt(key, Dose, **spec)


def _assemble(blueprint: Mapping, folder: str | Path, problems: _Problems):
    """The model and the arguments for its `run`, with each problem found given to `problems`;
    (None, None) if there were any. Builds every part, and checks what `run` would refuse at
    its start, but steps nothing and writes nothing."""
    kind = _model_section(blueprint, problems)
    if kind is None:
        return None, None
    folder = Path(folder)
    b = {}
    for name in _SECTIONS:
        if name in _MODELS and name != kind or name == _NOT_FOR[kind]:
            continue
        b[name] = _mapping(_numbers_from_text(blueprint.get(name), name, problems), name, problems) or {}
    parts, ok = {}, True  # ok: every part was made, so the model can be

    solver, solver_class = None, None
    engine = b["engine"].pop("name", None)
    if engine not in ENGINES:
        problems.add("engine.name", ("missing" if engine is None else f"unknown engine {engine!r}") + f"; known: {sorted(ENGINES)}.")
    else:
        module, solver_class = ENGINES[engine]
        solver_class = problems.attempt("engine", lambda: getattr(importlib.import_module(f".chemistry.{module}", __package__),
                                                                  solver_class))
        if solver_class is not None and _check_arguments(solver_class, b["engine"], "engine", problems):
            solver = problems.attempt("engine", solver_class, **b["engine"])
    if solver is None:  # only when listing problems: check the rest with the default engine
        from .chemistry.kei_co2_python import KeiCO2PythonSolver
        solver = KeiCO2PythonSolver()

    particles = None
    if b["particles"]:
        populations = []
        listed = _mapping(b["particles"].pop("populations", None), "particles.populations", problems)
        if listed == {}:
            problems.add("particles.populations", "missing: name at least one population")
        for label, spec in (listed or {}).items():
            populations.append(_population(label, spec, f"particles.populations.{label}", problems))
        if (_check_arguments(SizeResolvedParticles, b["particles"], "particles", problems, {"populations": "populations"})
                and listed and None not in populations):
            particles = problems.attempt("particles", SizeResolvedParticles, populations, **b["particles"])
        parts["particles"] = particles
        ok = ok and particles is not None
    if b.get("minerals"):
        minerals = []
        for mineral, values in b["minerals"].items():
            values = _mapping(values, f"minerals.{mineral}", problems)
            minerals.append(None if values is None else problems.attempt(f"minerals.{mineral}", mineral_kinetics, mineral, **values))
        parts["minerals"] = minerals
        ok = ok and None not in minerals
    for section, load in (("forcing", load_forcing), ("water_column", load_roms_column)):
        if b.get(section):
            path = _input(b[section], section, folder, problems)
            if _check_arguments(load, b[section], section, problems, {"path": f"{section}.location"}) and path is not None:
                parts[section] = problems.attempt(section, load, path, **b[section])
            ok = ok and parts.get(section) is not None
    doses = {label: _dose(spec, f"doses.{label}", kind, problems) for label, spec in b["doses"].items()}
    for label, dose in doses.items():  # what the engine's dose needs to know the reagent (see Solver.dose)
        if (dose is not None and dose.particles is None and dose.reagent not in REAGENTS and dose.alk_equiv is None
                and solver_class is not None and not solver_class.reacts_any_reagent):
            problems.add(f"doses.{label}.reagent", f"unknown reagent {dose.reagent!r}; known reagents are "
                         f"{sorted(REAGENTS)}. Another needs alk_equiv (and dic_equiv if it adds carbon)")

    model_class, model = _MODELS[kind], None
    sections = {"solver": "the engine section", **{part: f"the {part} section" for part in ("particles", "minerals", "forcing", "water_column")}}
    if _check_arguments(model_class, b[kind], kind, problems, sections) and ok:
        model = problems.attempt(kind, model_class, solver, **b[kind], **parts)
    if model is not None and particles is not None:  # what each run starts with: the particles' size bins checked
        problems.attempt("particles", particles.reset, model.cell_depth if kind == "box" else model.dz)
    if model is not None and kind == "column":  # the column refuses a dose outside it when the dose comes
        for label, dose in doses.items():
            if dose is not None and dose.depth_range is not None:
                problems.attempt(f"doses.{label}.depth_range", model.dose_range, dose, model.mixed_layer_depth)

    # What `run` refuses before its first step: its arguments, the number of steps, the doses' steps,
    # the gas exchange and, for a column, the starting water (CarbonateColumnModel.run calls `_given`).
    run = b["run"]
    _check_arguments(model_class.run, run, "run", problems, {"self": "the model", "doses": "the doses section"})
    given = {entry: value for entry, value in run.items() if value is not None}  # an empty one is refused above
    dt = model.dt if model is not None else b[kind].get("dt", _default(model_class, "dt"))
    if _is_number(dt) and dt > 0.0:
        days = given.get("days")
        if _is_number(days) and days <= 0.0:
            problems.add("run.days", f"{days:g} days: a run needs more than 0")
        elif _is_number(days) and not divides(dt, days * _SECONDS_PER_DAY):
            problems.add("run.days", f"{days:g} days is not a whole number of steps of dt={dt:g} s")
        elif days is not None and not _is_number(days):
            problems.add("run.days", f"should be a number of days, not {days!r}", TypeError)
        if kind == "column":
            every = given.get("output_every", _default(model_class.run, "output_every"))
            if not (_is_number(every) and every > 0.0 and divides(dt, every)):
                problems.add("run.output_every", f"{every!r} s is not a whole number of steps of dt={dt:g} s")
        for label, dose in doses.items():
            if dose is not None:  # a solid dose's population is checked only if the particles were made
                dose = dose if particles is not None or not b["particles"] else replace(dose, particles=None)
                problems.attempt(f"doses.{label}", schedule_doses, [dose], dt, particles)
    if model is not None:
        if model.transfer_velocity is None:
            problems.attempt("run.piston_model", gas_transfer_name, given.get("piston_model", _default(model_class.run, "piston_model")))
        if kind == "column":
            starting = dict(dic="dic0", alk="alk", temp="temp", sal="sal", po4="po4", sio3="sio3", wind="wind",
                            atm_co2="atm_co2", atm_pressure="atm_pressure")
            problems.attempt("run", model._given, {name: run.get(entry) for name, entry in starting.items()})

    if problems.found or model is None:
        return None, None
    return model, dict(run, doses=list(doses.values()))


def _prepared(blueprint: Mapping, folder: str | Path, from_file: bool = False):
    """The model and the arguments for its `run`. Raises BlueprintError with every problem
    `check_blueprint` finds and, `from_file`, those of the entries the command line needs."""
    problems = _Problems(collect=True)
    if from_file:
        _check_file(blueprint, problems)
    model, arguments = _assemble(blueprint, folder, problems)
    if problems.found:
        raise BlueprintError(problems.found)
    return model, arguments


def check_blueprint(blueprint: Mapping, folder: str | Path) -> list[str]:
    """Every problem with `blueprint` (its contents, as `read_blueprint` returns them) that would stop
    it running and can be found without running it, each message naming its key, such as `run.windd`
    or `doses.slurry.moles_per_kg`; [] if there are none. `folder`: where its paths start. Builds the
    model to check it, but never steps it or writes a file. C-Star's keys (`C_STAR_KEYS`), `code` and
    `output` are not checked, and `application` may be left out, though not set to another."""
    problems = _Problems(collect=True)
    _assemble(blueprint, folder, problems)
    return problems.found


def build(blueprint: Mapping, folder: str | Path) -> tuple[CarbonateBoxModel | CarbonateColumnModel, dict]:
    """The model, and the arguments for its `run`. `folder`: where the blueprint's paths start.
    Raises at the first problem `check_blueprint` would list, with the error of the part that refused."""
    return _assemble(blueprint, folder, _Problems(collect=False))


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


def _results(model, arguments: dict, blueprint: Mapping) -> xr.Dataset:
    """The model's run: a box's as a Dataset along `time`, with the blueprint's `name` in the attributes."""
    ds = model.run(**arguments)
    if isinstance(model, CarbonateBoxModel):
        ds = _box_dataset(ds, model)
    ds.attrs["name"] = str(blueprint.get("name", ""))
    return ds


def simulate(blueprint: Mapping, folder: str | Path) -> xr.Dataset:
    """Run `blueprint`; returns its output, a box's as a Dataset along `time`, with the blueprint's
    `name` in the attributes. Raises BlueprintError with every problem `check_blueprint` finds before
    it runs anything. Reads the input files and writes nothing: callers add the blueprint's text
    (attribute `blueprint`) and write the file."""
    return _results(*_prepared(blueprint, folder), blueprint)


def run_blueprint(path: str | Path, write: bool = True) -> xr.Dataset:
    """Run the blueprint at `path`; returns its output, and writes it to `output.location` (by
    default `<name>.nc` beside the blueprint) unless `write` is False. Before running anything,
    raises BlueprintError with every problem: those `read_blueprint` and `check_blueprint` find.
    Its checks and run are `simulate`'s, so the input files are read and hashed once."""
    path = Path(path)
    blueprint = _load(path)
    if not (blueprint.get("code") or {}).get("commit"):
        warnings.warn("the blueprint has no code.commit, so it doesn't say which version of the model it needs.", stacklevel=2)
    ds = _results(*_prepared(blueprint, path.parent, from_file=True), blueprint)  # read_blueprint's checks too
    ds.attrs["blueprint"] = path.read_text()
    if write:
        output = _output_path(blueprint, path)
        output.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(output)
    return ds


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Run the box or the column model from a blueprint.")
    parser.add_argument("blueprint", type=Path)
    path = parser.parse_args(argv).blueprint
    try:
        run_blueprint(path)
    except BlueprintError as error:
        sys.exit(f"{path}: {error}")
    blueprint = _load(path)
    print(f"ran {blueprint['run']['days']:g} days; wrote {_output_path(blueprint, path)}")


if __name__ == "__main__":
    main()
