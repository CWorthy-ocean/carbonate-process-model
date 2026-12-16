"""CarbonateColumnModel: against the box, conservation, sub-steps, doses, forcing and output."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from carbonate_process_model.box import CarbonateBoxModel, Dose
from carbonate_process_model.chemistry.base import MMOL_M3_PER_MOL_KG, Solver
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.column import CarbonateColumnModel, column_additional_uptake, mix
from carbonate_process_model.coupling import ParticlePopulation, SizeDistribution, SizeResolvedParticles
from carbonate_process_model.viz import History

WATER = dict(dic0=2050.0, alk=2300.0, temp=15.0, sal=35.0)
RINGHAM = dict(dic0=2346.0, alk=2597.0, temp=18.0, sal=31.0)
SLURRY = SizeDistribution(median_radius=3.0, gsd=1.6)
KZ = dict(mixed_layer_depth=8.0, kz_mixed=5e-3, kz_deep=1e-5)
NO_DISSOLUTION = dict(k_a25=0.0, e_a=0.0, acid_order=0.5, k_n25=0.0, e_n=0.0)


def brucite():
    return SizeResolvedParticles([ParticlePopulation("Brucite", overrides=dict(roughness=1000.0), allow_growth=False)],
                                 r_min=0.5, r_max=100.0, n_bins=12)


def column(dz=4.0, n_layers=5, particles=None, **kw):
    return CarbonateColumnModel(KeiCO2PythonSolver(), dz=dz, n_layers=n_layers, particles=particles, **{**KZ, **kw})


def total(ds, name):
    """Amount in the whole column at each output, per m^2."""
    return (ds[name] * ds.layer_thickness).sum("depth").values


# ------------------------------------------------------------------- the box

def test_one_layer_is_the_box():
    run = dict(days=1, wind=7.0, **WATER,
               doses=[Dose(0, "Mg(OH)2", 2e-4, particles=SLURRY), Dose(3, "NaOH", 1e-4)])
    df = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=10.0, particles=brucite()).run(**run)
    ds = CarbonateColumnModel(KeiCO2PythonSolver(), dz=10.0, n_layers=1, particles=brucite()).run(**run, output_every=900.0)
    for name in ("dic", "alk", "mg", "ph", "omega_aragonite"):
        np.testing.assert_allclose(ds[name].values[:-1, 0], df[name].values, rtol=1e-8)
    np.testing.assert_allclose(ds.particle_export.values[:-1, 0], df.particles_brucite_export.values, rtol=1e-8, atol=1e-9)


# -------------------------------------------------------------------- mixing

def test_mixing_conserves_and_evens_out():
    dz = np.array([1.0, 2.0, 4.0, 3.0])
    c = np.array([[10.0, 0.0], [0.0, 0.0], [0.0, 5.0], [1.0, 0.0]])
    kz = np.array([1e-2, 1e-3, 1e-4])
    for dt in (10.0, 1e5):
        new = mix(c, dz, kz, dt)
        np.testing.assert_allclose(dz @ new, dz @ c, rtol=1e-12)
        assert new.min() >= 0.0
    np.testing.assert_allclose(mix(c, dz, kz, 1e12), np.broadcast_to(dz @ c / dz.sum(), (4, 2)), rtol=1e-5)
    np.testing.assert_array_equal(mix(c, dz, 0.0 * kz, 1e5), c)


def test_mixing_matches_the_diffusion_solution():
    """A cosine of one half-wave decays at kz (pi / H)^2."""
    n, depth, kz, dt = 100, 20.0, 1e-3, 100.0
    z = (np.arange(n) + 0.5) * depth / n
    c = 1.0 + np.cos(np.pi * z / depth)
    for _ in range(200):
        c = mix(c, np.full(n, depth / n), np.full(n - 1, kz), dt)
    expected = 1.0 + np.cos(np.pi * z / depth) * np.exp(-kz * (np.pi / depth) ** 2 * 200 * dt)
    np.testing.assert_allclose(c, expected, atol=2e-3)


# ------------------------------------------------------------------- budgets

def test_slurry_budgets_close():
    """Mg in the water, in the particles and sunk out add to the dose; ALK rises twice the Mg; DIC only by the uptake."""
    ds = column(particles=brucite()).run(days=1, wind=7.0, **WATER,
                                         doses=[Dose(0, "Mg(OH)2", 5e-4, particles=SLURRY, depth_range=(0, 4))])
    dosed = 5e-4 * MMOL_M3_PER_MOL_KG * 4.0
    np.testing.assert_allclose(ds.particle_dosed.values[:, 0], dosed, rtol=1e-12)
    mg = total(ds, "mg") - total(ds, "mg")[0]
    solid = (ds.particle_amount.sum("radius") * ds.layer_thickness).sum("depth").values[:, 0]
    np.testing.assert_allclose(mg + solid + ds.particle_export.values[:, 0], dosed, rtol=1e-8)
    np.testing.assert_allclose(total(ds, "alk") - total(ds, "alk")[0], 2.0 * mg, atol=1e-5)
    np.testing.assert_allclose(total(ds, "dic") - total(ds, "dic")[0], ds.uptake, atol=1e-5)
    assert ds.alk[-1, 0] > ds.alk[-1, -1]  # the dose stays mostly in the mixed layer


def naoh(dt):
    arag = ParticlePopulation("Aragonite", overrides=NO_DISSOLUTION)
    particles = SizeResolvedParticles([arag], r_min=0.1, r_max=30.0, n_bins=14)
    return column(dz=4.0, n_layers=4, particles=particles, dt=dt).run(
        days=1, wind=0.0, **RINGHAM, doses=[Dose(0, "NaOH", 3000.0 / MMOL_M3_PER_MOL_KG)])


def test_runaway_precipitation_is_followed_in_substeps():
    """A dose far past aragonite's onset: takes out no more than there is, conserves, and hardly depends on dt."""
    formed = []
    for dt in (900.0, 300.0):
        ds = naoh(dt)
        solid = (ds.particle_amount.sum("radius") * ds.layer_thickness).sum("depth").values[:, 0]
        out = solid + ds.particle_export.values[:, 0]
        assert ds.dic.min() > 0.0
        np.testing.assert_allclose(total(ds, "dic") + out, total(ds, "dic")[0] + out[0] + ds.uptake, rtol=1e-9)
        np.testing.assert_allclose(total(ds, "alk") + 2.0 * out, total(ds, "alk")[0] + 2.0 * out[0], rtol=1e-9)
        formed.append(out[-1])
    assert formed[0] > 5000.0
    assert formed[0] == pytest.approx(formed[1], rel=0.03)


# --------------------------------------------------------------------- doses

def test_a_doses_amount_does_not_depend_on_the_layers():
    for dz in (1.0, 3.0, 5.0):
        ds = column(dz=dz, n_layers=round(15 / dz), kz_mixed=0.0, kz_deep=0.0).run(
            days=1 / 24, wind=0.0, **WATER, doses=[Dose(0, "NaOH", 1e-4, depth_range=(2.0, 6.0))])
        assert ds.alk_dosed[-1] == pytest.approx(1e-4 * MMOL_M3_PER_MOL_KG * 4.0, rel=1e-9)
        assert float(ds.dose_amount[0]) == pytest.approx(float(ds.alk_dosed[-1]), rel=1e-9)


def test_a_dose_goes_to_the_mixed_layer_by_default():
    ds = column(kz_mixed=0.0, kz_deep=0.0).run(days=1 / 24, wind=0.0, **WATER, doses=[Dose(0, "NaOH", 1e-4)])
    rise = (ds.alk[-1] - WATER["alk"]).values
    np.testing.assert_allclose(rise, [1e-4 * MMOL_M3_PER_MOL_KG] * 2 + [0.0] * 3, atol=1e-9)


@pytest.mark.parametrize("depth_range", [(5.0, 5.0), (-1.0, 4.0), (0.0, 21.0)])
def test_dose_outside_the_column_is_refused(depth_range):
    with pytest.raises(ValueError, match="depth_range"):
        column().run(days=1 / 24, wind=0.0, **WATER, doses=[Dose(0, "NaOH", 1e-4, depth_range=depth_range)])


def test_the_box_refuses_depth_range():
    with pytest.raises(ValueError, match="depth_range"):
        CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=10.0).run(
            days=1, wind=0.0, **WATER, doses=[Dose(0, "NaOH", 1e-4, depth_range=(0, 4))])


# ---------------------------------------------------------- forcing, dilution

def test_forcing_changes_wind_and_mixed_layer():
    forcing = pd.DataFrame(dict(wind=[5.0, 20.0], mixed_layer_depth=[4.0, 12.0]), index=[0, 1])
    ds = column(forcing=forcing).run(days=3 / 24, wind=7.0, **WATER, output_every=3600.0)
    np.testing.assert_array_equal(ds.wind, [5.0, 20.0, 7.0, 7.0])
    np.testing.assert_array_equal(ds.mixed_layer_depth, [4.0, 12.0, 8.0, 8.0])
    assert ds.kz[1, 1] == KZ["kz_mixed"] and ds.kz[0, 1] == KZ["kz_deep"]


def test_forcing_it_cannot_use_is_refused():
    with pytest.raises(ValueError, match="dic"):
        column(forcing=pd.DataFrame(dict(dic=[2000.0]), index=[0]))


def test_dilution_returns_the_water_to_its_start():
    ds = column(dilution=2.0).run(days=1, wind=0.0, **WATER, doses=[Dose(0, "NaOH", 1e-4)])
    extra = total(ds, "alk") - 5 * 4.0 * WATER["alk"]
    assert extra[-1] / extra[0] == pytest.approx(np.exp(-2.0), rel=1e-6)


@pytest.mark.parametrize("kw, match", [(dict(dt=700.0), "dt"), (dict(dz=-1.0), "dz"), (dict(kz_deep=-1.0), "kz"),
                                       (dict(mixed_layer_depth=0.0), "mixed_layer_depth"), (dict(omega_tolerance=0.0), "omega")])
def test_bad_settings_are_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        column(**kw)


def test_missing_water_is_named():
    with pytest.raises(ValueError, match="dic0.*wind"):
        column().run(days=1, alk=2300.0, temp=15.0, sal=35.0)


# ----------------------------------------------------------- uptake, output

def test_additional_uptake():
    out = column_additional_uptake(column(particles=brucite()), days=1, wind=7.0, **WATER,
                                   doses=[Dose(0, "Mg(OH)2", 2e-4, particles=SLURRY, depth_range=(0, 4))])
    assert out.alk_added[-1] == pytest.approx(2 * 2e-4 * MMOL_M3_PER_MOL_KG * 4.0)
    assert 0.0 < out.alk_released[-1] <= out.alk_added[-1]
    np.testing.assert_allclose(out.alk_released, out.alk_retained, atol=1e-5)
    assert out.efficiency_released[-1] >= out.efficiency[-1] > 0.0


def test_netcdf_round_trip_and_history(tmp_path):
    ds = column(particles=brucite()).run(days=2 / 24, wind=7.0, **WATER,
                                         doses=[Dose(0, "Mg(OH)2", 5e-4, particles=SLURRY, depth_range=(0, 4))])
    ds.to_netcdf(tmp_path / "run.nc")
    back = xr.load_dataset(tmp_path / "run.nc")
    xr.testing.assert_allclose(back, ds)
    assert back.attrs["engine"] == "KeiCO2PythonSolver" and back.attrs["gas_transfer"] == "wanninkhof2014"
    h = History.from_dataset(back)
    np.testing.assert_allclose(h.particulate_moles()[:, 0] * 1e3, ds.particle_amount.sum("radius").values[:, 0])
    (t, name, layer, moles), = h.doses
    assert (t, name) == (0.0, "brucite")
    assert moles * h.dz[layer] == pytest.approx(5e-4 * MMOL_M3_PER_MOL_KG * 4.0 / 1e3)


# ---------------------------------------------------------------- chemistry

def test_layers_solve_as_single_waters_do():
    """The array solve, and the default layer-by-layer one, give what co2calc gives."""
    rng = np.random.default_rng(0)
    n = 40
    water = dict(dic=rng.uniform(1900, 2400, n), alk=rng.uniform(2200, 4000, n), temp=rng.uniform(0, 30, n),
                 sal=rng.uniform(28, 37, n), po4=rng.uniform(0, 3, n), sio3=rng.uniform(0, 50, n))
    solver = KeiCO2PythonSolver()
    start = np.full(n, 9.0)
    fast = solver.co2calc_layers(ph_prev=start, **water, atm_co2=420.0, atm_pressure=1.0)
    plain = Solver.co2calc_layers(solver, ph_prev=start, **water, atm_co2=420.0, atm_pressure=1.0)
    for name in ("ph", "co2star", "dco2star", "co3", "omega_aragonite", "omega_brucite"):
        np.testing.assert_allclose(getattr(fast, name), getattr(plain, name), rtol=1e-7, atol=1e-12)
