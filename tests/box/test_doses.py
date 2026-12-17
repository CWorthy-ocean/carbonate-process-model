"""Doses: reagents, ramps, cations (tracked or not), silicate, and the no-dose counterfactual."""

import importlib.util
import math

import pandas as pd
import pytest

from carbonate_process_model.box import CarbonateBoxModel, Dose, additional_uptake
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.chemistry.phreeqc_backend import PhreeqcSolver

needs_phreeqc = pytest.mark.skipif(
    importlib.util.find_spec("phreeqpython") is None,
    reason="needs phreeqpython: pip install 'carbonate-process-model[phreeqc]'",
)

_RHO_SW = 4.1 / 3.996


def _hourly(solver, **kwargs):
    """A box model stepping hourly unless `dt` is given: these tests index rows by hour."""
    return CarbonateBoxModel(solver, **{"dt": 3600.0, **kwargs})


_SEAWATER_KWARGS = dict(dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0)


def test_dose_derives_alk_from_reagent_for_backend_without_dose_method():
    """KeiCO2PythonSolver uses Solver's default `dose`, which takes NaOH's
    ALK (1 eq/mol) from base.REAGENTS -- no alk_equiv needed."""
    solver = KeiCO2PythonSolver()
    model = _hourly(solver, dilution=0.0)
    kwargs = dict(days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=5.0)

    dosed = model.run(**kwargs, doses=[Dose(5, "NaOH", 1000e-6)])
    baseline = model.run(**kwargs)

    dosed_alk = 2300.0 + 1000.0 * _RHO_SW  # 1000 umol/kg in mmol/m^3
    assert dosed.loc[5, "alk"] == pytest.approx(dosed_alk, rel=1e-12)
    assert baseline.loc[5, "alk"] == 2300.0
    assert dosed.loc[5, "ph"] > baseline.loc[5, "ph"]
    # The dose persists (no dilution here), rather than reverting.
    assert dosed.loc[5:, "alk"].to_numpy() == pytest.approx(dosed_alk, rel=1e-12)


@needs_phreeqc
def test_dose_reacts_via_solver_dose_for_phreeqc():
    """PhreeqcSolver has `dose`, so a dose event calls it for a real
    PHREEQC REACTION instead of bumping alk and re-solving."""
    solver = PhreeqcSolver()
    model = _hourly(solver, dilution=0.0)
    kwargs = dict(days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=5.0)

    dosed = model.run(
        **kwargs, doses=[Dose(5, "NaOH", 1000e-6, alk_equiv=1000.0)],
    )
    baseline = model.run(**kwargs)

    # dose() reports the real, PHREEQC-computed pH, not necessarily the
    # same value KeiCO2PythonSolver's simple ALK-bump approximation gets.
    # Cross-check against calling dose() directly at that same hour's
    # pre-dose DIC (which has evolved slightly from dic0 by hour 5, via
    # flux/dilution).
    predose_dic = baseline.loc[5, "dic"]  # rows hold the state at the start of each step
    expected = solver.dose(
        dic=predose_dic, alk=2300.0, temp=20.0, sal=35.0,
        reagent="NaOH", moles_per_kg=1000e-6,
    )
    # Tolerances match PHREEQC's bisection (1e-6 relative ALK): the model's
    # baseline solve starts from a narrower pH bracket than this direct
    # call, so it stops at a slightly different point within tolerance.
    assert dosed.loc[5, "ph"] == pytest.approx(expected.ph, abs=1e-5)
    assert dosed.loc[5, "ph"] > baseline.loc[5, "ph"] + 0.5
    # The output row reports the real, PHREEQC-computed ALK (CarbonateState.alk),
    # not the alk_equiv guess passed in -- the two are close but not
    # identical, since dose() doesn't target alk_equiv at all.
    assert dosed.loc[5, "alk"] == pytest.approx(expected.alk, rel=1e-5)
    assert dosed.loc[5, "alk"] != pytest.approx(3300.0, abs=1.0)


@needs_phreeqc
def test_dose_without_alk_equiv_works_for_native_dose_backend():
    """alk_equiv is optional for a backend with a native dose() method
    (PhreeqcSolver): the solve itself doesn't need it, PhreeqcSolver.dose()
    reports the real resulting ALK regardless, and the hour after the dose
    must still get a wide pH bracket (the solved pH jumps even though
    `applied_alk` before the solve doesn't move without alk_equiv)."""
    solver = PhreeqcSolver()
    model = _hourly(solver, dilution=0.0)
    kwargs = dict(days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=5.0)

    dosed = model.run(
        **kwargs, doses=[Dose(5, "NaOH", 1000e-6)],
    )

    assert dosed.loc[5, "alk"] > 2300.0  # the real post-reaction ALK, not the pre-dose baseline
    assert dosed.loc[5, "ph"] > dosed.loc[4, "ph"] + 0.5  # the real reaction still fires
    assert dosed["ph"].notna().all()  # hour 6 doesn't fail to bracket a root


def test_unknown_reagent_without_alk_equiv_raises_clear_error():
    """A reagent not in base.REAGENTS gives the default dose() no way to
    derive its ALK, so alk_equiv is required -- this must raise a clear
    error, not a bare TypeError from `None` leaking into the ALK sum."""
    solver = KeiCO2PythonSolver()
    model = _hourly(solver, dilution=0.0)
    kwargs = dict(days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=5.0)

    with pytest.raises(ValueError, match="alk_equiv is required"):
        model.run(**kwargs, doses=[Dose(5, "Unobtainium", 1000e-6)])


@pytest.mark.parametrize("solver_cls", [KeiCO2PythonSolver, pytest.param(PhreeqcSolver, marks=needs_phreeqc)])
def test_custom_reagent_dose_adds_its_equivalents_in_every_backend(solver_cls):
    """A reagent not in base.REAGENTS (here a carbon source with no
    alkalinity) has no composition to react, so every backend, PHREEQC
    included, adds exactly its alk_equiv/dic_equiv."""
    state = solver_cls().dose(dic=2000.0, alk=2300.0, temp=20.0, sal=35.0, reagent="respiration",
                              moles_per_kg=0.0, alk_equiv=0.0, dic_equiv=10.0)
    assert state.dic == pytest.approx(2010.0)
    assert state.alk == pytest.approx(2300.0)
    assert state.ph < KeiCO2PythonSolver().co2calc(dic=2000.0, alk=2300.0, temp=20.0, sal=35.0).ph


def test_carbonate_dose_dic_and_ca_persist_and_dilute_back():
    """CaCO3's DIC (1 mol/mol), ALK (2 eq/mol) and Ca2+ (1 mol/mol) come
    from base.REAGENTS and carry into later hours; dilution relaxes DIC/ALK
    toward the initial state and the excess Ca2+ toward zero."""
    kwargs = dict(days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=0.0)
    dose = dict(doses=[Dose(2, "CaCO3", 500e-6)])
    added = 500.0 * _RHO_SW  # 500 umol/kg in mmol/m^3
    model = _hourly(KeiCO2PythonSolver())
    baseline, dosed = model.run(**kwargs), model.run(**kwargs, **dose)
    # wind=0: no air-sea flux, so DIC changes only by the dose.
    assert (dosed.loc[2:, "dic"] - baseline.loc[2:, "dic"]).to_numpy() == pytest.approx(added, rel=1e-9)
    assert dosed.loc[3:, "alk"].to_numpy() == pytest.approx(2300.0 + 2 * added, rel=1e-12)
    assert (dosed.loc[2:, "ca"] - baseline.loc[2:, "ca"]).to_numpy() == pytest.approx(added, rel=1e-9)
    assert (dosed["mg"] == baseline["mg"]).all()

    diluted = _hourly(KeiCO2PythonSolver(), dilution=2.4).run(**kwargs, **dose)
    assert diluted.loc[3, "alk"] < diluted.loc[2, "alk"]
    excess_ca = diluted["ca"] - baseline["ca"]
    assert 0.0 < excess_ca.iloc[-1] < excess_ca.loc[2]


def test_dosed_calcium_raises_omega_in_later_hours():
    """Ca(OH)2 and NaOH at the same ALK give KeiCO2PythonSolver the same pH
    (its pH has no Ca term), but Ca(OH)2's Ca2+ persists, so every later
    hour's omega is higher by exactly the Ca2+ ratio."""
    kwargs = dict(days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=5.0)
    model = _hourly(KeiCO2PythonSolver())
    naoh = model.run(**kwargs, doses=[Dose(2, "NaOH", 1000e-6)])
    lime = model.run(**kwargs, doses=[Dose(2, "Ca(OH)2", 500e-6)])

    assert lime["ph"].to_numpy() == pytest.approx(naoh["ph"].to_numpy(), abs=1e-12)
    ratio = (lime["omega_aragonite"] / naoh["omega_aragonite"]).loc[2:]
    assert ratio.to_numpy() == pytest.approx((lime["ca"] / naoh["ca"]).loc[2:].to_numpy(), rel=1e-9)
    assert (ratio > 1.04).all()


def test_untracked_cations_keep_alk_dic_but_background_ca():
    """track_cations=False (MARBL-like): the same ALK/DIC trajectory and
    KeiCO2Python pH, but Ca2+ stays at the background, so omega is lower by
    exactly the Ca2+ ratio. NaOH, with no tracked cation, is unaffected."""
    kwargs = dict(days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=5.0)
    lime = dict(doses=[Dose(2, "Ca(OH)2", 500e-6)])
    tracked = _hourly(KeiCO2PythonSolver(), dilution=1.0).run(**kwargs, **lime)
    marbl = _hourly(KeiCO2PythonSolver(), dilution=1.0, track_cations=False).run(**kwargs, **lime)

    for column in ("alk", "dic", "ph"):
        assert marbl[column].to_numpy() == pytest.approx(tracked[column].to_numpy(), rel=1e-12)
    assert marbl["ca"].to_numpy() == pytest.approx(tracked.loc[0, "ca"], rel=1e-12)
    ratio = (tracked["omega_aragonite"] / marbl["omega_aragonite"]).to_numpy()
    assert ratio == pytest.approx((tracked["ca"] / marbl["ca"]).to_numpy(), rel=1e-9)
    assert ratio[2] > 1.04

    naoh = dict(doses=[Dose(2, "NaOH", 1000e-6)])
    pd.testing.assert_frame_equal(
        _hourly(KeiCO2PythonSolver(), track_cations=False).run(**kwargs, **naoh),
        _hourly(KeiCO2PythonSolver()).run(**kwargs, **naoh),
    )


@needs_phreeqc
def test_untracked_cations_with_phreeqc_keep_the_reaction_alk():
    """A real REACTION's ALK/DIC carry over; only Ca2+ reverts to background."""
    kwargs = dict(days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=0.0,
                  doses=[Dose(2, "Ca(OH)2", 300e-6)])
    tracked = _hourly(PhreeqcSolver()).run(**kwargs)
    marbl = _hourly(PhreeqcSolver(), track_cations=False).run(**kwargs)
    assert marbl.loc[2:, "alk"].to_numpy() == pytest.approx(tracked.loc[2:, "alk"].to_numpy(), rel=1e-12)
    assert marbl.loc[3, "ca"] == pytest.approx(marbl.loc[0, "ca"], rel=1e-12)
    assert tracked.loc[3, "ca"] > marbl.loc[3, "ca"]
    assert tracked.loc[3, "omega_aragonite"] > marbl.loc[3, "omega_aragonite"]


def test_excess_ca_persists_while_background_follows_salinity():
    """Ca2+ = salinity-scaled background + dosed excess: forcing salinity
    down rescales the background but keeps the excess."""
    forcing = pd.DataFrame({"sal": [34.0]}, index=[4])
    forcing.index.name = "hour"
    kwargs = dict(days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=0.0)
    model = _hourly(KeiCO2PythonSolver(), forcing=forcing)
    baseline = model.run(**kwargs)
    dosed = model.run(**kwargs, doses=[Dose(2, "Ca(OH)2", 500e-6)])

    assert baseline.loc[4, "ca"] == pytest.approx(baseline.loc[3, "ca"] * 34.0 / 35.0, rel=1e-12)
    assert (dosed["ca"] - baseline["ca"]).loc[2:].to_numpy() == pytest.approx(500.0 * _RHO_SW, rel=1e-9)


@needs_phreeqc
def test_phreeqc_carbonate_dose_adds_dic_and_persists():
    """A real CaCO3 REACTION adds ~1 mol DIC and ~2 eq ALK per mol, and
    both carry into later hours instead of reverting."""
    R = 4.1 / 3.996
    kwargs = dict(days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=0.0)
    df = _hourly(PhreeqcSolver()).run(
        **kwargs, doses=[Dose(2, "CaCO3", 200e-6)],
    )
    added_mmol_m3 = 200.0 * R
    assert df.loc[2, "dic"] - df.loc[1, "dic"] == pytest.approx(added_mmol_m3, rel=1e-3)
    assert df.loc[2, "alk"] - 2300.0 == pytest.approx(2 * added_mmol_m3, rel=1e-3)
    assert df.loc[5, "dic"] == pytest.approx(df.loc[2, "dic"], rel=1e-6)
    assert df.loc[5, "alk"] == pytest.approx(df.loc[2, "alk"], rel=1e-6)
    assert df.loc[2, "ca"] - df.loc[1, "ca"] == pytest.approx(added_mmol_m3, rel=1e-3)
    assert df.loc[5, "ca"] == pytest.approx(df.loc[2, "ca"], rel=1e-9)


# Step length (dt) and exact dilution.

@pytest.mark.parametrize("track_cations", [True, False])
def test_dosed_silicate_is_carried_and_diluted(track_cations):
    """Forsterite's Si stays in the box after the dose hour, in both cation
    modes (MARBL carries SiO3), and dilutes toward the forced background."""
    model = _hourly(KeiCO2PythonSolver(), dilution=2.4, track_cations=track_cations)
    df = model.run(days=1, wind=0.0, sio3=5.0, doses=[Dose(2, "Forsterite", 100e-6)], **_SEAWATER_KWARGS)
    added = 100.0 * _RHO_SW
    assert (df.loc[:1, "sio3"] == 5.0).all()
    assert df.loc[2, "sio3"] == pytest.approx(5.0 + added, rel=1e-12)
    assert df.loc[14, "sio3"] == pytest.approx(5.0 + added * math.exp(-2.4 * 12.0 / 24.0), rel=1e-12)


def test_ramped_dose_adds_the_same_alkalinity_as_one_dose():
    """A dose split over 6 h ends at the same ALK as one dose (no air-sea
    flux), arriving in steps; `alk_dose` records each step's share."""
    kwargs = dict(days=1, wind=0.0, **_SEAWATER_KWARGS)
    model = _hourly(KeiCO2PythonSolver(), dt=900.0)
    one = model.run(**kwargs, doses=[Dose(start_hour=0.0, reagent="NaOH", moles_per_kg=600e-6)])
    ramp = model.run(**kwargs, doses=[Dose(start_hour=0.0, reagent="NaOH", moles_per_kg=600e-6, duration_hours=6.0)])
    added = 600.0 * _RHO_SW
    assert ramp["alk_dose"].sum() == pytest.approx(added, rel=1e-12)
    # The 3 h row is solved after its own dose: 13 of the 24 doses.
    assert ramp.loc[ramp.hour == 3.0, "alk"].iloc[0] == pytest.approx(2300.0 + added * 13 / 24, rel=1e-12)
    assert ramp["alk"].iloc[-1] == pytest.approx(one["alk"].iloc[-1], rel=1e-12)


def test_counterfactual_counts_every_scheduled_dose():
    e = additional_uptake(_hourly(KeiCO2PythonSolver()), days=2, wind=7.0,
                          doses=[Dose(start_hour=0.0, reagent="NaOH", moles_per_kg=500e-6, duration_hours=6.0)], **_SEAWATER_KWARGS)
    assert e.alk_added.iloc[0] == pytest.approx(500.0 * _RHO_SW, rel=1e-12)
    assert 0.0 < e.efficiency.iloc[-1] < 1.0


def test_fractional_dose_start_lands_on_its_step():
    df = _hourly(KeiCO2PythonSolver(), dt=900.0).run(
        days=1, wind=0.0, doses=[Dose(1.25, "NaOH", 100e-6)], **_SEAWATER_KWARGS,
    )
    assert df.loc[df.hour < 1.25, "alk"].eq(2300.0).all()
    assert df.loc[df.hour >= 1.25, "alk"].to_numpy() == pytest.approx(2300.0 + 100.0 * _RHO_SW, rel=1e-12)
