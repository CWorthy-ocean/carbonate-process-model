"""A blueprint runs the column or the box model, and the examples reproduce the runs they describe;
check_blueprint finds what would stop a run, without running it."""

import functools
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from carbonate_process_model.blueprint import (
    API_VERSION, C_STAR_KEYS, BlueprintError, build, check_blueprint, main, read_blueprint, run_blueprint, simulate,
)
from carbonate_process_model.box import CarbonateBoxModel, Dose
from carbonate_process_model.chemistry.base import REAGENTS
from carbonate_process_model.column import CarbonateColumnModel
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.coupling import ParticlePopulation, SizeDistribution, SizeResolvedParticles
from carbonate_process_model.kinetics import mineral_kinetics

EXAMPLES = Path(__file__).parents[2] / "examples"
EXAMPLE = EXAMPLES / "blueprint" / "brucite_slurry_column.yaml"
BOX_EXAMPLE = EXAMPLES / "blueprint" / "brucite_slurry_box.yaml"
WATER = (EXAMPLES / "water_column" / "synthetic_roms_marbl.nc").resolve()


@pytest.fixture
def blueprint():
    return read_blueprint(EXAMPLE)


def test_the_example_is_the_realistic_brucite_movies_run(blueprint, monkeypatch):
    """Same doses, settings and results as the script that made the movie (its first hours)."""
    pytest.importorskip("matplotlib")
    monkeypatch.syspath_prepend(str(EXAMPLES / "column_movie"))
    import realistic_column_movies as movie

    scenario = movie.SCENARIOS["brucite_slurry"]
    model, arguments = build(blueprint, EXAMPLE.parent)
    assert arguments["days"] == scenario["days"]
    assert [(d.start_hour / 24, d.reagent, d.depth_range) for d in arguments["doses"]] == [
        (day, reagent, (top, bottom)) for day, reagent, _, top, bottom in scenario["doses"]]
    # both doses early, so that a short run has them
    arguments["doses"][1] = type(arguments["doses"][1])(**{**vars(arguments["doses"][1]), "start_hour": 1.0})
    day, reagent, amount, top, bottom = scenario["doses"][1]
    ours = model.run(**{**arguments, "days": 3 / 24})
    theirs = movie.run({**scenario, "days": 3 / 24, "doses": [scenario["doses"][0], (1 / 24, reagent, amount, top, bottom)]})
    assert set(ours) == set(theirs)
    for name in ours:
        if ours[name].dtype.kind == "f":
            np.testing.assert_allclose(ours[name], theirs[name], rtol=1e-12, err_msg=name)
    sys.modules.pop("realistic_column_movies")


def test_run_blueprint_writes_its_output(blueprint, tmp_path):
    blueprint["run"]["days"] = 1 / 24
    blueprint["code"]["commit"] = None  # warns
    blueprint["water_column"]["location"] = str((EXAMPLE.parent / blueprint["water_column"]["location"]).resolve())
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(blueprint))
    with pytest.warns(UserWarning, match="commit"):
        run_blueprint(tmp_path / "b.yaml")
    import xarray as xr
    with xr.open_dataset(tmp_path / blueprint["output"]["location"]) as ds:
        assert yaml.safe_load(ds.attrs["blueprint"]) == blueprint


@pytest.mark.parametrize("section", ["engine", "column", "run", "water_column", "particles"])
def test_unknown_entries_are_refused(blueprint, section):
    blueprint[section]["no_such_thing"] = 1
    with pytest.raises(TypeError, match=f"{section}.no_such_thing"):
        build(blueprint, EXAMPLE.parent)


def test_unknown_sections_and_changed_inputs_are_refused(blueprint, tmp_path):
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({**blueprint, "dosing": {}}))
    with pytest.raises(ValueError, match="dosing"):
        read_blueprint(tmp_path / "b.yaml")
    blueprint["water_column"]["file_hash"] = "0" * 64
    with pytest.raises(ValueError, match="sha256"):
        build(blueprint, EXAMPLE.parent)


def test_a_blueprint_needs_no_water_column_file(tmp_path):
    """Uniform water and two-step mixing, all in the blueprint."""
    model, arguments = build({
        "engine": {"name": "kei_co2_python"}, "column": {"dz": 4.0, "n_layers": 5, "mixed_layer_depth": 8.0},
        "run": {"days": 1 / 24, "dic0": 2050.0, "alk": 2300.0, "temp": 15.0, "sal": 35.0, "wind": 7.0},
        "doses": {"naoh": {"start_hour": 0, "reagent": "NaOH", "moles_per_kg": 1e-4}}}, tmp_path)
    ds = model.run(**arguments)
    assert ds.alk[-1, 0] > 2300.0 and ds.alk[0, -1] == 2300.0


def _run_box(blueprint, tmp_path):
    """`blueprint` run from a file, and its output read back."""
    import xarray as xr
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(blueprint))
    run_blueprint(tmp_path / "b.yaml")
    with xr.open_dataset(tmp_path / blueprint["output"]["location"]) as ds:
        return ds.load()


def _assert_same(ds, df):
    """Every column of the box's table that has values is in `ds`, unchanged and with units."""
    np.testing.assert_allclose(ds.time, df.time / 86400.0)
    names = [name for name in df if name not in ("time", "gas_transfer") and df[name].notna().any()]
    assert set(ds.data_vars) == set(names)
    for name in names:
        np.testing.assert_array_equal(ds[name], df[name].astype(float), err_msg=name)
        assert ds[name].attrs["units"], name


def test_the_box_example_is_the_readmes_slurry_run(tmp_path):
    blueprint = read_blueprint(BOX_EXAMPLE)
    blueprint["run"]["days"] = 0.25
    ds = _run_box(blueprint, tmp_path)
    brucite = ParticlePopulation("Brucite", name="brucite", allow_growth=False, overrides={"roughness": 1000.0})
    model = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=10.0,
                              particles=SizeResolvedParticles([brucite], r_min=0.5, r_max=100.0, n_bins=12))
    df = model.run(days=0.25, dic0=2100.0, alk=2400.0, temp=15.0, sal=35.0, wind=7.0,
                   doses=[Dose(0, "Mg(OH)2", 200e-6, particles=SizeDistribution(median_radius=3.0, gsd=1.6))])
    _assert_same(ds, df)
    assert ds.particles_brucite_export[-1] > 0.0  # it sinks out of the bottom
    assert yaml.safe_load(ds.attrs["blueprint"]) == blueprint


def test_a_box_with_single_size_minerals_and_forcing(tmp_path):
    (tmp_path / "wind.csv").write_text("hour,wind\n0,3.0\n1,9.0\n")
    blueprint = read_blueprint(BOX_EXAMPLE)
    del blueprint["particles"]
    blueprint.update(minerals={"Aragonite": {"loss": 0.5}}, forcing={"location": "wind.csv"},
                     doses={"naoh": {"start_hour": 0, "reagent": "NaOH", "moles_per_kg": 0.0005}})
    blueprint["run"]["days"] = 2 / 24
    ds = _run_box(blueprint, tmp_path)
    from carbonate_process_model.forcing import load_forcing
    df = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=10.0, minerals=[mineral_kinetics("Aragonite", loss=0.5)],
                           forcing=load_forcing(tmp_path / "wind.csv")).run(
        days=2 / 24, dic0=2100.0, alk=2400.0, temp=15.0, sal=35.0, wind=7.0, doses=[Dose(0, "NaOH", 5e-4)])
    _assert_same(ds, df)
    assert set(ds.wind.values) == {3.0, 9.0}


def test_a_blueprint_is_for_one_model(blueprint, tmp_path):
    box = read_blueprint(BOX_EXAMPLE)
    for bad, match in (({**blueprint, "box": {}}, "box and column"),
                       ({k: v for k, v in box.items() if k != "box"}, "neither"),
                       ({**box, "water_column": {"location": "x.nc"}}, "water_column"),
                       ({**blueprint, "minerals": {"Aragonite": {}}}, "minerals")):
        (tmp_path / "b.yaml").write_text(yaml.safe_dump(bad))
        with pytest.raises(ValueError, match=match):
            read_blueprint(tmp_path / "b.yaml")


def _write(blueprint, folder):
    """`blueprint` written to `folder`/b.yaml, its water-column file found from there; returns the path."""
    if "water_column" in blueprint:
        blueprint["water_column"]["location"] = str(WATER)
    (folder / "b.yaml").write_text(yaml.safe_dump(blueprint, sort_keys=False))  # in order, as populations are
    return folder / "b.yaml"


def _files(*folders):
    """Every file under `folders`, with its size and modification time."""
    return {(p, p.stat().st_size, p.stat().st_mtime_ns) for folder in folders for p in folder.rglob("*")}


def _never_run(monkeypatch):
    """Make stepping either model fail the test (keeping `run`'s signature, which the check reads)."""
    for model in (CarbonateBoxModel, CarbonateColumnModel):
        @functools.wraps(model.run)
        def run(*args, **kwargs):
            raise AssertionError("check_blueprint stepped the model")
        monkeypatch.setattr(model, "run", run)


def _set(entry, value):
    """A change to a blueprint: `entry` ("doses.second.start_hour") set to `value`, or removed if value is ...."""
    *path, last = entry.split(".")

    def change(blueprint, monkeypatch):
        section = functools.reduce(lambda mapping, key: mapping[key], path, blueprint)
        if value is ...:
            del section[last]
        else:
            section[last] = value
    return change


def _no_phreeqpython(blueprint, monkeypatch):
    monkeypatch.setitem(sys.modules, "phreeqpython", None)  # as if not installed, even where it is
    blueprint["engine"]["name"] = "phreeqc"


def _rename_n_layers(blueprint, monkeypatch):
    blueprint["column"]["n_layer"] = blueprint["column"].pop("n_layers")


#: mistake -> (change to the column example, the key the problem names, what it says)
MISTAKES = {
    "run.windd": (_set("run.windd", 7.0), "run.windd", "did you mean 'wind'"),
    "start_hour: 36.1": (_set("doses.second.start_hour", 36.1), "doses.second", "dt=900"),
    "days: 3.01": (_set("run.days", 3.01), "run.days", "not a whole number of steps"),
    "moles_per_kg: 975e-6": (_set("doses.second.moles_per_kg", yaml.safe_load("x: 975e-6")["x"]),
                             "doses.second.moles_per_kg", "write 9.75e-4"),
    "n_layer": (_rename_n_layers, "column.n_layer", "did you mean 'n_layers'"),
    "no roughness": (_set("particles.populations.brucite.overrides.roughness", ...),
                     "particles.populations.brucite", "['roughness'] are blank"),
    "empty overrides": (_set("particles.populations.brucite.overrides", yaml.safe_load("overrides:")["overrides"]),
                        "particles.populations.brucite", "['roughness'] are blank"),  # empty: none, so roughness is blank
    "xi: 99": (_set("water_column.xi", 99), "water_column", "has xi_rho 3, eta_rho 3, time 1"),
    "wrong file_hash": (_set("water_column.file_hash", "0" * 64), "water_column.file_hash",
                        "is not the file this blueprint was written with"),
    "missing engine package": (_no_phreeqpython, "engine", "pip install 'carbonate-process-model[phreeqc]'"),
}


@pytest.mark.parametrize("mistake", MISTAKES)
def test_check_finds_each_mistake_without_running_or_writing(mistake, blueprint, tmp_path, monkeypatch):
    change, key, says = MISTAKES[mistake]
    blueprint["water_column"]["location"] = str(WATER)
    change(blueprint, monkeypatch)
    monkeypatch.chdir(tmp_path)
    _never_run(monkeypatch)
    before = _files(tmp_path, EXAMPLES / "blueprint", WATER.parent)
    problems = check_blueprint(blueprint, tmp_path)
    assert len(problems) == 1 and problems[0].startswith(f"{key}: ") and says in problems[0], problems
    assert _files(tmp_path, EXAMPLES / "blueprint", WATER.parent) == before


@pytest.mark.parametrize("example", [BOX_EXAMPLE, EXAMPLE])
def test_the_examples_have_no_problems(example):
    assert check_blueprint(read_blueprint(example), example.parent) == []


def test_check_lists_every_problem(blueprint):
    for mistake in ("run.windd", "days: 3.01", "no roughness", "moles_per_kg: 975e-6"):
        MISTAKES[mistake][0](blueprint, None)
    problems = check_blueprint(blueprint, EXAMPLE.parent)
    assert sorted(p.split(":")[0] for p in problems) == [
        "doses.second.moles_per_kg", "particles.populations.brucite", "run.days", "run.windd"]


#: mistakes that `run` refuses at its start
@pytest.mark.parametrize("example, change, key, says", [
    (BOX_EXAMPLE, _set("doses.slurry.depth_range", [0.0, 4.0]), "doses.slurry.depth_range", "the box has no depth"),
    (BOX_EXAMPLE, _set("run.piston_model", "wanninkhof"), "run.piston_model", "unknown piston_model"),
    (BOX_EXAMPLE, _set("particles", ...), "doses.slurry", "the model has no particles"),
    (BOX_EXAMPLE, _set("doses.slurry.population", "calcite"), "doses.slurry", "no single particle population"),
    (BOX_EXAMPLE, _set("particles.populations.brucite.nucleation",  # a seed radius outside the size bins
                       {"omega_c": 2.0, "steepness": 1.0, "n_seed": 1e6, "r_seed": 1e-3}), "particles", "seed radius"),
    (BOX_EXAMPLE, _set("box.forcing", {"location": "wind.csv"}), "box.forcing", "comes from the forcing section"),
    (EXAMPLE, _set("water_column", ...), "run", "run() needs ['dic0', 'alk', 'temp', 'sal']"),
    (EXAMPLE, _set("run.output_every", 1000.0), "run.output_every", "not a whole number of steps"),
    # and mistakes the run would meet only when a dose comes, or at its first step
    (EXAMPLE, _set("doses.second.depth_range", [0.0, 90.0]), "doses.second.depth_range", "must lie within the column, 0 to 80 m"),
    (BOX_EXAMPLE, _set("doses.slurry", {"start_hour": 1, "reagent": "MgOH2", "moles_per_kg": 1e-4}),
     "doses.slurry.reagent", "unknown reagent 'MgOH2'"),
    (BOX_EXAMPLE, _set("doses.slurry.particles.gsd", 0.8), "doses.slurry.particles", "gsd >= 1"),
    (BOX_EXAMPLE, _set("run.atm_co2", yaml.safe_load("atm_co2:")["atm_co2"]), "run.atm_co2", "empty"),
    (BOX_EXAMPLE, _set("run.days", 0), "run.days", "a run needs more than 0"),
    (BOX_EXAMPLE, _set("run.piston_model", None), "run.piston_model", "empty: give a value, or leave it out"),
])
def test_check_finds_what_run_refuses_at_its_start(example, change, key, says):
    blueprint = read_blueprint(example)
    change(blueprint, None)
    problems = check_blueprint(blueprint, example.parent)
    assert len(problems) == 1 and problems[0].startswith(f"{key}: ") and says in problems[0], problems


def test_an_unknown_engine_leaves_reagents_unjudged():
    blueprint = read_blueprint(BOX_EXAMPLE)
    blueprint["engine"]["name"] = "phreeq"
    blueprint["doses"]["slurry"] = {"start_hour": 1, "reagent": "KOH", "moles_per_kg": 1e-4}
    assert [p.split(":")[0] for p in check_blueprint(blueprint, BOX_EXAMPLE.parent)] == ["engine.name"]


def test_a_reagent_phreeqc_knows_needs_no_alk_equiv():
    pytest.importorskip("phreeqpython")
    blueprint = read_blueprint(BOX_EXAMPLE)
    blueprint["engine"]["name"] = "phreeqc"
    blueprint["doses"]["slurry"] = {"start_hour": 1, "reagent": "KOH", "moles_per_kg": 1e-4}
    assert "KOH" not in REAGENTS
    assert check_blueprint(blueprint, BOX_EXAMPLE.parent) == []


@pytest.mark.parametrize("text, write", [("975e-6", "9.75e-4"), ("2.0e4", "2.0e+4"), ("1e3", "1.0e+3"), ("7", "7"),
                                         ("0.0000002", "2.0e-7"), ("36.1", "36.1")])
def test_numbers_yaml_reads_as_text_are_refused_with_one_it_reads(text, write):
    blueprint = read_blueprint(BOX_EXAMPLE)
    blueprint["run"]["wind"] = text
    assert check_blueprint(blueprint, BOX_EXAMPLE.parent) == [f"run.wind: {text} is text to YAML, not a number; write {write}"]
    assert yaml.safe_load(f"wind: {write}")["wind"] == float(text)
    blueprint["run"]["wind"] = "1e400"
    assert check_blueprint(blueprint, BOX_EXAMPLE.parent)[0] == "run.wind: 1e400 is text to YAML, and too large for a number"


def test_names_that_look_like_numbers_are_names():
    blueprint = read_blueprint(BOX_EXAMPLE)
    blueprint["particles"]["populations"] = {"2": blueprint["particles"]["populations"]["brucite"]}
    blueprint["doses"]["slurry"]["population"] = "2"
    assert check_blueprint(blueprint, BOX_EXAMPLE.parent) == []


def test_c_stars_keys_are_ignored(tmp_path):
    assert API_VERSION == 1
    assert C_STAR_KEYS == {"schema_version", "state", "working_dir", "provenance", "baseline", "$schema"}
    blueprint = read_blueprint(BOX_EXAMPLE)
    blueprint["run"]["days"] = 1 / 24
    blueprint.update({"schema_version": "1.0.0", "state": "draft", "baseline": True,
                      "$schema": "https://example.org/carbonate_process_model.schema.json"})
    assert check_blueprint(blueprint, BOX_EXAMPLE.parent) == []
    ds = run_blueprint(_write(blueprint, tmp_path))
    assert ds.sizes["time"] == 4


@pytest.mark.parametrize("example, days", [(BOX_EXAMPLE, 0.25), (EXAMPLE, 1 / 24)])
def test_simulate_gives_what_run_blueprint_writes(example, days, tmp_path):
    blueprint = read_blueprint(example)
    blueprint["run"]["days"] = days
    run_blueprint(_write(blueprint, tmp_path))
    with xr.open_dataset(tmp_path / blueprint["output"]["location"]) as written:
        written = written.load()
    assert yaml.safe_load(written.attrs.pop("blueprint")) == blueprint
    ds = simulate(blueprint, tmp_path)
    assert "blueprint" not in ds.attrs and ds.attrs["name"] == blueprint["name"]
    xr.testing.assert_identical(ds, written)
    assert {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")} == {  # simulate wrote nothing
        "b.yaml", "output", blueprint["output"]["location"]}


def test_simulate_lists_every_problem_and_runs_nothing(blueprint, monkeypatch):
    blueprint["water_column"]["location"] = str(WATER)
    for mistake in ("run.windd", "days: 3.01"):
        MISTAKES[mistake][0](blueprint, None)
    _never_run(monkeypatch)
    with pytest.raises(BlueprintError) as stopped:
        simulate(blueprint, EXAMPLE.parent)
    assert [p.split(":")[0] for p in stopped.value.problems] == ["run.windd", "run.days"]


def test_output_is_optional(tmp_path):
    blueprint = read_blueprint(BOX_EXAMPLE)
    blueprint["run"]["days"] = 1 / 24
    del blueprint["output"]
    run_blueprint(_write(blueprint, tmp_path))
    assert (tmp_path / f"{blueprint['name']}.nc").is_file()  # beside the blueprint, named after it
    del blueprint["name"]
    run_blueprint(_write(blueprint, tmp_path))
    assert (tmp_path / "b.nc").is_file()  # without a name, the blueprint file's
    blueprint["output"] = {}  # left empty: as if left out
    run_blueprint(_write(blueprint, tmp_path))
    assert (tmp_path / "b.nc").stat().st_mtime_ns > (tmp_path / f"{read_blueprint(BOX_EXAMPLE)['name']}.nc").stat().st_mtime_ns
    blueprint["output"] = ""
    with pytest.raises(ValueError, match="output: should have a location"):
        run_blueprint(_write(blueprint, tmp_path))
    blueprint["output"] = None
    blueprint["name"] = "../elsewhere"
    with pytest.raises(ValueError, match="name: '../elsewhere' can't name the output file"):
        run_blueprint(_write(blueprint, tmp_path))


def test_the_command_line_lists_every_problem_and_runs_nothing(tmp_path, monkeypatch):
    blueprint = read_blueprint(BOX_EXAMPLE)
    blueprint["run"].update(windd=7.0, days=0.001)
    blueprint.update(dosing={}, output={"file": "x.nc"})
    _never_run(monkeypatch)
    with pytest.raises(SystemExit) as stopped:
        main([str(_write(blueprint, tmp_path))])
    for problem in ("output: should have a location", "dosing: not a section", "run.windd: not an argument", "run.days: 0.001 days"):
        assert problem in str(stopped.value.code)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b.yaml"]
