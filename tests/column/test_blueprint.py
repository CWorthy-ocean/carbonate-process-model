"""A blueprint runs the column or the box model, and the examples reproduce the runs they describe."""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from carbonate_process_model.blueprint import build, read_blueprint, run_blueprint
from carbonate_process_model.box import CarbonateBoxModel, Dose
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.coupling import ParticlePopulation, SizeDistribution, SizeResolvedParticles
from carbonate_process_model.kinetics import mineral_kinetics

EXAMPLES = Path(__file__).parents[2] / "examples"
EXAMPLE = EXAMPLES / "blueprint" / "brucite_slurry_column.yaml"
BOX_EXAMPLE = EXAMPLES / "blueprint" / "brucite_slurry_box.yaml"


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
    with pytest.raises(TypeError):
        model, arguments = build(blueprint, EXAMPLE.parent)
        model.run(**arguments)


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
