"""Water columns from files: ROMS-MARBL output, other models' output, and their use in the column model."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from carbonate_process_model.box import Dose
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.column import CarbonateColumnModel
from carbonate_process_model.water_column import WaterColumnOnGrid, load_profiles, load_roms_column, load_water_column

EXAMPLE = Path(__file__).parents[2] / "examples" / "water_column"
spec = importlib.util.spec_from_file_location("make_synthetic_roms", EXAMPLE / "make_synthetic_roms.py")
synthetic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(synthetic)


@pytest.fixture
def roms():
    return synthetic.make()


# ---------------------------------------------------------------------- ROMS

def test_roms_layers_run_from_the_surface_down(roms):
    wc = load_roms_column(roms, xi=1, eta=1)
    assert wc.depth_interface[0] == pytest.approx(0.0, abs=1e-9)
    assert wc.depth_interface[-1] == pytest.approx(synthetic.H)
    assert wc.layer_thickness.sum() == pytest.approx(synthetic.H)
    assert np.all(np.diff(wc.depth) > 0) and np.all(wc.layer_thickness > 0)
    edges = wc.depth_interface.values
    assert np.all((edges[:-1] < wc.depth.values) & (wc.depth.values < edges[1:]))
    # the profiles are functions of depth, so they check the depths and the order
    np.testing.assert_allclose(wc.temp[0], synthetic.down(wc.depth.values, 16.0, 8.5), rtol=1e-6)
    np.testing.assert_allclose(wc.kz[0], synthetic.diffusivity(edges), rtol=1e-6, atol=1e-12)
    assert wc.mixed_layer_depth[0] == synthetic.HBL


def test_roms_depths_follow_the_free_surface(roms):
    roms["zeta"] = roms.zeta + 2.0
    wc = load_roms_column(roms, xi=1, eta=1)
    assert wc.layer_thickness.sum() == pytest.approx(synthetic.H + 2.0)


def test_roms_reads_the_column_and_record_asked_for(roms):
    two = xr.concat([roms, roms.assign(temp=roms.temp + 1.0)], dim="time", data_vars="minimal", coords="minimal", compat="override")
    two["temp"] = two.temp + 10.0 * xr.DataArray(np.arange(3), dims="xi_rho")
    surface = load_roms_column(roms, xi=1, eta=1).temp[0, 0]
    assert load_roms_column(two, xi=2, eta=1, record=1).temp[0, 0] == pytest.approx(float(surface) + 21.0, rel=1e-6)


def test_roms_prefers_the_diffusivity_tracers_use(roms):
    both = roms.assign(Akt=roms.Aks * 2.0)
    assert load_roms_column(both, 1, 1).kz.attrs["roms_name"] == "Aks"
    assert load_roms_column(both.drop_vars("Aks"), 1, 1).kz.attrs["roms_name"] == "Akt"


def test_roms_optional_variables(roms):
    wc = load_roms_column(roms.drop_vars(["Aks", "hbls", "PO4", "SiO3", "zeta", "mask_rho"]), 1, 1)
    assert not {"kz", "mixed_layer_depth", "po4", "sio3"} & set(wc)
    ds = CarbonateColumnModel(KeiCO2PythonSolver(), water_column=wc, mixed_layer_depth=10.0).run(days=1 / 24, wind=7.0)
    assert ds.kz[0, 0] == 5e-3


def test_roms_max_depth_keeps_whole_layers(roms):
    full, cut = load_roms_column(roms, 1, 1), load_roms_column(roms, 1, 1, max_depth=50.0)
    n = cut.sizes["depth"]
    assert full.depth_interface[n - 1] < 50.0 <= full.depth_interface[n]
    np.testing.assert_array_equal(cut.depth, full.depth[:n])


def test_roms_names_what_is_missing(roms):
    del roms.attrs["hc"]
    with pytest.raises(ValueError, match="DIC.*'h'.*hc"):
        load_roms_column(roms.drop_vars(["DIC", "h"]), 1, 1)


def test_roms_refuses_land(roms):
    with pytest.raises(ValueError, match="land"):
        load_roms_column(roms, xi=0, eta=0)
    with pytest.raises(ValueError, match="land"):
        load_roms_column(roms.drop_vars("mask_rho").where(roms.mask_rho > 0), xi=0, eta=0)


def test_the_example_file_is_what_its_script_makes(roms):
    xr.testing.assert_allclose(xr.load_dataset(EXAMPLE / "synthetic_roms_marbl.nc", decode_times=False), roms)


def test_column_starts_from_roms(roms):
    """On ROMS's layers the column starts as the file is, and the file's values can't be given twice."""
    wc = load_roms_column(roms, 1, 1, max_depth=60.0)
    model = CarbonateColumnModel(KeiCO2PythonSolver(), water_column=wc)
    ds = model.run(days=1 / 24, wind=7.0, doses=[Dose(0, "NaOH", 1e-5, depth_range=(50.0, 55.0))])
    np.testing.assert_allclose(ds.dic[0], wc.dic[0])
    np.testing.assert_allclose(ds.temp[-1], wc.temp[0])
    np.testing.assert_allclose(ds.kz[0, :-1], wc.kz[0, 1:wc.sizes["depth"]])
    with pytest.raises(ValueError, match="water_column"):
        model.run(days=1 / 24, wind=7.0, temp=15.0)
    with pytest.raises(ValueError, match="mixed_layer_depth"):
        CarbonateColumnModel(KeiCO2PythonSolver(), water_column=wc, mixed_layer_depth=10.0)


# --------------------------------------------------------------- other files

def cesm_like():
    """cm, cgs units, two times, blank below the sea floor."""
    t = xr.DataArray(np.array(["2020-01-01", "2020-01-03"], dtype="datetime64[ns]"), dims="time")
    z = np.array([500.0, 1500.0, 2500.0, 3500.0])  # cm
    temp = np.array([[15.0, 14.0, 12.0, np.nan], [17.0, 16.0, 14.0, np.nan]])
    return xr.Dataset({"TEMP": (("time", "z_t"), temp), "VDC": (("time", "z_w"), np.full((2, 3), 50.0)),
                       "HMXL": ("time", [1000.0, 2000.0])},
                      coords={"time": t, "z_t": z, "z_w": [1000.0, 2000.0, 3000.0], "dz": ("z_t", np.full(4, 1000.0))})


def load(ds, **kw):
    return load_water_column(ds, depth="z_t", layer_thickness="dz", time="time", kz_depth="z_w",
                             variables={"temp": "TEMP", "kz": "VDC", "mixed_layer_depth": "HMXL"},
                             scale={"depth": 0.01, "layer_thickness": 0.01, "kz": 1e-4, "mixed_layer_depth": 0.01}, **kw)


def test_units_blanks_and_times_of_other_files():
    wc = load(cesm_like())
    np.testing.assert_allclose(wc.depth, [5.0, 15.0, 25.0])  # the blank layer is dropped
    np.testing.assert_allclose(wc.time, [0.0, 2.0])
    assert float(wc.kz[0, 0]) == pytest.approx(5e-3)
    on_grid = WaterColumnOnGrid(wc, np.array([2.0, 10.0]), np.array([6.0]))
    now = on_grid.at(1.0)
    np.testing.assert_allclose(now["temp"], [16.0, 15.5])  # halfway in time; constant above the first depth
    assert now["mixed_layer_depth"] == pytest.approx(15.0)
    np.testing.assert_allclose(on_grid.at(99.0)["temp"], [17.0, 16.5])


def test_start_within_a_file():
    wc = load(cesm_like(), start="2020-01-02")
    np.testing.assert_allclose(wc.time, [-1.0, 1.0])
    assert WaterColumnOnGrid(wc, np.array([5.0]), np.array([])).at(0.0)["temp"][0] == pytest.approx(16.0)


def test_bottom_up_negative_depths():
    ds = xr.Dataset({"T": ("z", [1.0, 2.0, 3.0])}, coords={"z": [-30.0, -20.0, -10.0]})
    wc = load_water_column(ds, {"temp": "T"}, depth="z")
    np.testing.assert_array_equal(wc.temp[0], [3.0, 2.0, 1.0])


def test_profiles_from_csv(tmp_path):
    (tmp_path / "p.csv").write_text("depth,dic,temp\n0,2000,20\n10,2100,10\n")
    got = load_profiles(tmp_path / "p.csv", np.array([5.0, 20.0]))
    np.testing.assert_allclose(got["dic0"], [2050.0, 2100.0])
    np.testing.assert_allclose(got["temp"], [15.0, 10.0])
