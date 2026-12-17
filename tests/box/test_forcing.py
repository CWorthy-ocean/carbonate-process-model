"""Hourly forcing files, and DIC/ALK forced from them."""

import pandas as pd
import pytest

from carbonate_process_model.forcing import load_forcing
from carbonate_process_model.box import CarbonateBoxModel
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver

_RUN_KWARGS = dict(
    days=1, dic0=2000, alk=2000, temp=24.0, sal=0.05, wind=2.0, po4=0.005, sio3=0.05,
)


def _hourly(solver, **kwargs):
    """A box model stepping hourly unless `dt` is given: these tests index rows by hour."""
    return CarbonateBoxModel(solver, **{"dt": 3600.0, **kwargs})


_SEAWATER_KWARGS = dict(dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0)


def test_load_forcing_indexes_by_hour(tmp_path):
    csv = tmp_path / "forcing.csv"
    csv.write_text("hour,wind,dic\n0,2.0,\n2,15.0,2500\n")
    forcing = load_forcing(csv)
    assert list(forcing.index) == [0, 2]
    assert forcing.loc[2, "dic"] == 2500


def test_load_forcing_requires_hour_column(tmp_path):
    csv = tmp_path / "forcing.csv"
    csv.write_text("wind\n2.0\n")
    with pytest.raises(ValueError):
        load_forcing(csv)


def test_load_forcing_refuses_an_hour_given_twice(tmp_path):
    csv = tmp_path / "forcing.csv"
    csv.write_text("hour,wind\n0,2.0\n1,3.0\n1,4.0\n")
    with pytest.raises(ValueError, match=r"hours \[1\] more than once"):
        load_forcing(csv)


def test_forcing_with_no_matching_hours_matches_no_forcing():
    """A forcing table that never has a row for the current hour should
    behave exactly like forcing=None -- it never overrides anything."""
    solver = KeiCO2PythonSolver()
    baseline = _hourly(solver, forcing=None).run(**_RUN_KWARGS)

    empty_forcing = pd.DataFrame(columns=["wind"]).astype({"wind": float})
    empty_forcing.index.name = "hour"
    forced = _hourly(solver, forcing=empty_forcing).run(**_RUN_KWARGS)

    pd.testing.assert_series_equal(baseline["ph"], forced["ph"])
    pd.testing.assert_series_equal(baseline["dic"], forced["dic"])


def test_forced_dic_overrides_and_widens_bracket():
    """A forced DIC value is used directly (not flux/dilution-evolved),
    and doesn't inherit the previous hour's narrow pH bracket."""
    solver = KeiCO2PythonSolver()
    forcing = pd.DataFrame({"dic": [None, 2500.0]}, index=[0, 1])
    forcing.index.name = "hour"

    model = _hourly(solver, forcing=forcing, dilution=0.0)
    df = model.run(**_RUN_KWARGS)

    assert df.loc[1, "dic"] == 2500.0
    # A large DIC jump at fixed alk should push pH down substantially --
    # confirms the solve wasn't constrained to a +/-0.25 window around
    # hour 0's (much higher) pH.
    assert df.loc[1, "ph"] < df.loc[0, "ph"] - 0.5


def test_forced_alk_jumping_back_does_not_break_the_bracket():
    """A forced one-hour ALK jump (an OAE-like DIC+ALK bump) that the
    forcing then sets back is just as discontinuous as the jump itself,
    and must also solve rather than inheriting the jump hour's narrow
    +/-0.25 window."""
    solver = KeiCO2PythonSolver()
    forcing = pd.DataFrame({"dic": [None, 2150.0, None], "alk": [None, 2600.0, 2300.0]}, index=[0, 1, 2])
    forcing.index.name = "hour"

    model = _hourly(solver, forcing=forcing, dilution=0.0)
    df = model.run(days=1, dic0=2000, alk=2300, temp=20.0, sal=35.0, wind=5.0, po4=0.0, sio3=35.0)

    assert df.loc[2, "alk"] == 2300.0
    assert df["ph"].notna().all()


def test_forced_alk_persists_like_forced_dic():
    """A forced alk sets the state: later hours carry on from it."""
    forcing = pd.DataFrame({"alk": [2600.0]}, index=[3])
    forcing.index.name = "hour"
    df = _hourly(KeiCO2PythonSolver(), forcing=forcing).run(
        days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=5.0,
    )
    assert (df.loc[:2, "alk"] == 2300.0).all()
    assert (df.loc[3:, "alk"] == 2600.0).all()


def test_forcing_is_held_through_the_hour():
    forcing = pd.DataFrame({"wind": [0.0, 20.0]}, index=[0, 1])
    forcing.index.name = "hour"
    df = _hourly(KeiCO2PythonSolver(), forcing=forcing, dt=900.0).run(days=1, wind=5.0, **_SEAWATER_KWARGS)
    assert (df.loc[df.hour < 1.0, "wind"] == 0.0).all()
    assert (df.loc[(df.hour >= 1.0) & (df.hour < 2.0), "wind"] == 20.0).all()
    assert (df.loc[df.hour >= 2.0, "wind"] == 5.0).all()
