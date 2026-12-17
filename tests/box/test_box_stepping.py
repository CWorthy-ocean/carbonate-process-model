"""The box's time step: dilution, gas transfer, step length, solver inputs."""

import importlib.util
import math

import pandas as pd
import pytest

from carbonate_process_model.box import CarbonateBoxModel, Dose
from carbonate_process_model.chemistry.base import seawater_mol_kg
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.chemistry.phreeqc_backend import PhreeqcSolver

needs_phreeqc = pytest.mark.skipif(
    importlib.util.find_spec("phreeqpython") is None,
    reason="needs phreeqpython: pip install 'carbonate-process-model[phreeqc]'",
)

_SW35 = seawater_mol_kg(35.0)  # S=35 reference composition, mol/kg seawater

_RHO_SW = 4.1 / 3.996


def _hourly(solver, **kwargs):
    """A box model stepping hourly unless `dt` is given: these tests index rows by hour."""
    return CarbonateBoxModel(solver, **{"dt": 3600.0, **kwargs})


_SEAWATER_KWARGS = dict(dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0)


@needs_phreeqc
def test_run_passes_composition_overrides_to_solver():
    """mg/ca/b reach every hour's solve: b moves KeiCO2PythonSolver's pH,
    ca moves only its omega, and the PHREEQC dose hour honors mg."""
    kwargs = dict(days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=5.0)
    model = _hourly(KeiCO2PythonSolver())
    baseline = model.run(**kwargs)
    more_b = model.run(**kwargs, b=2 * _SW35["B"])
    more_ca = model.run(**kwargs, ca=2 * _SW35["Ca"])

    assert (more_b["ph"] < baseline["ph"]).all()
    pd.testing.assert_series_equal(more_ca["ph"], baseline["ph"])
    assert (more_ca["omega_aragonite"] > baseline["omega_aragonite"]).all()

    phreeqc = _hourly(PhreeqcSolver())
    dose = dict(days=1, doses=[Dose(0, "NaOH", 1000e-6)])
    dosed = phreeqc.run(**{**kwargs, **dose})
    dosed_mg = phreeqc.run(**{**kwargs, **dose}, mg=2 * _SW35["Mg"])
    assert dosed_mg.loc[0, "ph"] != pytest.approx(dosed.loc[0, "ph"], abs=1e-4)


def test_dilution_is_exact_for_any_step():
    """With no air-sea flux, a dose's excess ALK decays as exp(-rate * t)
    whatever dt is, including a rate above 1 per day."""
    added = 500.0 * _RHO_SW
    for dt in (3600.0, 600.0, 7200.0):
        df = _hourly(KeiCO2PythonSolver(), dilution=2.4, dt=dt).run(
            days=1, wind=0.0, doses=[Dose(0, "NaOH", 500e-6)], **_SEAWATER_KWARGS,
        )
        hour_12 = df.index[df.hour == 12.0][0]
        excess = df.loc[hour_12, "alk"] - 2300.0
        assert excess == pytest.approx(added * math.exp(-2.4 * 12.0 / 24.0), rel=1e-9)


def test_dilution_end_member_defaults_to_the_initial_state():
    """Undosed water with no air-sea flux is its own end-member: dilution
    leaves it unchanged, rather than pulling DIC toward ALK."""
    df = _hourly(KeiCO2PythonSolver(), dilution=2.0).run(days=1, wind=0.0, **_SEAWATER_KWARGS)
    assert df["dic"].to_numpy() == pytest.approx(2000.0, rel=1e-12)
    assert df["alk"].to_numpy() == pytest.approx(2300.0, rel=1e-12)


def test_dilution_end_member_from_arguments_and_forcing():
    """DIC relaxes exactly toward `dic_background`; a forcing column of the
    same name overrides it for its hours."""
    model = _hourly(KeiCO2PythonSolver(), dilution=2.4)
    df = model.run(days=1, wind=0.0, dic_background=1900.0, **_SEAWATER_KWARGS)
    expected = 1900.0 + 100.0 * math.exp(-2.4 * 12.0 / 24.0)
    assert df.loc[12, "dic"] == pytest.approx(expected, rel=1e-12)  # start of hour 12 = 12 h of mixing

    forcing = pd.DataFrame({"alk_background": [2400.0] * 24}, index=range(24))
    forced = _hourly(KeiCO2PythonSolver(), forcing=forcing, dilution=2.4).run(
        days=1, wind=0.0, **_SEAWATER_KWARGS)
    assert forced.loc[12, "alk"] == pytest.approx(2400.0 - 100.0 * math.exp(-2.4 * 12.0 / 24.0), rel=1e-12)


def test_fixed_transfer_velocity_replaces_the_wind():
    """A fixed transfer velocity sets the flux directly, whatever the wind."""
    k = 2e-5  # m/s
    calm, windy = (_hourly(KeiCO2PythonSolver(), transfer_velocity=k, cell_depth=0.15).run(
        days=1, wind=w, **_SEAWATER_KWARGS) for w in (0.0, 15.0))
    assert calm.loc[0, "flux"] == pytest.approx(k * calm.loc[0, "dco2star"], rel=1e-12)
    pd.testing.assert_frame_equal(calm.drop(columns="wind"), windy.drop(columns="wind"))


def test_shorter_steps_converge_to_the_hourly_trajectory():
    """Gas exchange is slow, so halving dt barely changes the result."""
    kwargs = dict(days=2, wind=10.0, **_SEAWATER_KWARGS)
    hourly = _hourly(KeiCO2PythonSolver(), dilution=0.2).run(**kwargs)
    fine = _hourly(KeiCO2PythonSolver(), dilution=0.2, dt=900.0).run(**kwargs)
    assert len(fine) == 4 * len(hourly)
    on_the_hour = fine[fine.hour == fine.hour.round()].reset_index(drop=True)
    assert on_the_hour["ph"].to_numpy() == pytest.approx(hourly["ph"].to_numpy(), abs=1e-3)


@pytest.mark.parametrize("model_kwargs, run_kwargs, match", [
    (dict(dt=7.0), {}, "divide an hour"),
    (dict(dt=5400.0), {}, "divide an hour"),
    (dict(dilution=-0.1), {}, "rate"),
    (dict(dt=900.0), dict(doses=[Dose(1.1, "NaOH", 1e-4)]), "fall on steps"),
])
def test_bad_step_settings_are_refused(model_kwargs, run_kwargs, match):
    with pytest.raises(ValueError, match=match):
        _hourly(KeiCO2PythonSolver(), **model_kwargs).run(days=1, wind=5.0, **_SEAWATER_KWARGS, **run_kwargs)
