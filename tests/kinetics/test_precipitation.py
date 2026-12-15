"""Precipitation kinetics in the box model: nucleation law, mass balance,
long-time limit, step-size independence, and tracked vs MARBL-like runs."""

import math

import numpy as np
import pytest

from carbonate_process_model.kinetics import InductionTimeAccumulator, MineralKinetics, precipitate_to_omega, rate_law
from carbonate_process_model.box import CarbonateBoxModel, Dose, additional_uptake
from carbonate_process_model.chemistry.base import MMOL_M3_PER_MOL_KG, RHO_SW
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver

# Placeholder parameters chosen to precipitate within hours: not fitted values.
_ARAGONITE = rate_law("Aragonite", roughness=1.0, k_p25=1e-6, e_p=0.0, n_p=2.0,
                      k_a25=0.0, e_a=0.0, acid_order=0.5, k_n25=0.0, e_n=0.0)


def _nucleation(omega_c=20.0, steepness=5.0, tau_ref=6 * 3600.0):
    return InductionTimeAccumulator(omega_c=omega_c, steepness=steepness, n_seed=1e10, r_seed=1e-7, tau_ref=tau_ref)


def _aragonite(**nucleation):
    return MineralKinetics(_ARAGONITE, _nucleation(**nucleation))


# NaOH-dosed to Omega_aragonite ~ 21; no air-sea exchange, so only the kinetics move it.
_RUN = dict(days=2, dic0=2000 * RHO_SW, alk=2300 * RHO_SW, temp=20.0, sal=35.0, wind=0.0,
            doses=[Dose(0, "NaOH", 1500e-6)])


def _run(track_cations=True, dt=3600.0, **nucleation):
    return CarbonateBoxModel(KeiCO2PythonSolver(), minerals=[_aragonite(**nucleation)],
                             track_cations=track_cations, dt=dt).run(**_RUN)


# The nucleation law itself.

def test_induction_time_shape():
    law = _nucleation()
    assert law.tau(20.0) == pytest.approx(6 * 3600.0, rel=1e-12)
    assert math.isinf(law.tau(1.0)) and math.isinf(law.tau(0.5))
    assert law.tau(25.0) < law.tau(20.0) < law.tau(15.0)
    assert law.rates(25.0, m=0.0)[0] == pytest.approx(1.0 / law.tau(25.0))
    assert law.rates(25.0, m=1e-6) == (0.0, 0.0, 0.0)  # solid present: no further nucleation


def test_onset_far_above_omega_c_is_capped_not_overflowing():
    """Far above omega_c with a steep law, onset is immediate (tau = 1 s), not an OverflowError."""
    law = _nucleation(omega_c=2.5, steepness=1000.0, tau_ref=600.0)
    assert law.tau(26.0) == pytest.approx(1.0)


def test_bubbled_aquarium_runs_to_air_sea_equilibrium():
    """A long run that reaches air-sea equilibrium with no solid formed (nucleation progress
    stays far below 1) completes rather than stalling the stiff solver."""
    run = dict(_RUN, days=19, wind=10.0, doses=[Dose(0, "NaOH", 1400e-6)])
    df = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=0.15, dt=3600.0, minerals=[_aragonite(omega_c=29.0, steepness=1000.0)]).run(**run)
    assert (df.aragonite_m == 0.0).all()
    assert abs(df.dco2star.iloc[-1]) < 0.05 * abs(df.dco2star.iloc[1])  # equilibrated with the air


def test_seed_is_n_spheres():
    n, m = _nucleation().seed(_ARAGONITE)
    assert n == 1e10
    assert m == 1e10 * _ARAGONITE.particle_mass(1e-7)


def test_initial_solid_needs_particles_and_mass():
    with pytest.raises(ValueError, match="both"):
        MineralKinetics(_ARAGONITE, _nucleation(), n0=1e10)


# In the box model.

def test_onset_follows_the_induction_time():
    df = _run()
    tau_hours = _nucleation().tau(df.loc[0, "omega_aragonite"]) / 3600.0
    before = df[df.hour < tau_hours]  # rows hold the state at the start of each step
    assert before.aragonite_progress.to_numpy() == pytest.approx(before.hour.to_numpy() / tau_hours, rel=1e-6)
    assert (before.aragonite_m == 0.0).all()
    onset = df.index[df.aragonite_m > 0.0][0]
    assert df.loc[onset, "hour"] - 1.0 < tau_hours <= df.loc[onset, "hour"]


def test_no_onset_far_below_the_threshold():
    df = _run(omega_c=40.0, steepness=200.0)  # tau(21) ~ 1000 days
    assert (df.aragonite_m == 0.0).all() and df.aragonite_progress.iloc[-1] < 1.0


@pytest.mark.parametrize("track", [True, False])
def test_mass_balance(track):
    """Each mol precipitated removes 2 ALK and 1 DIC, and 1 Ca only when
    tracked. Rows hold chemistry and solid at the start of each step."""
    df = _run(track_cations=track)
    alk, ca, m = df.alk.to_numpy(), df.ca.to_numpy(), df.aragonite_m.to_numpy()
    assert alk + 2 * m == pytest.approx(alk[0], rel=1e-9)
    assert df.dic.to_numpy() + m == pytest.approx(df.dic[0], rel=1e-9)
    if track:
        assert ca + m == pytest.approx(ca[0], rel=1e-9)
    else:
        assert ca == pytest.approx(ca[0], rel=1e-12)


def test_runs_to_the_equilibrium_limit():
    """Late in the run the solid matches instant precipitation of the dosed
    water down to the same saturation (precipitate_to_omega)."""
    df = _run()
    dosed = KeiCO2PythonSolver().dose(dic=_RUN["dic0"], alk=_RUN["alk"], temp=20.0, sal=35.0,
                                      reagent="NaOH", moles_per_kg=1500e-6)
    moles, _ = precipitate_to_omega(KeiCO2PythonSolver(), "Aragonite", df.omega_aragonite.iloc[-1],
                                    dic=dosed.dic, alk=dosed.alk, temp=20.0, sal=35.0)
    assert df.omega_aragonite.iloc[-1] < 1.02
    assert df.aragonite_m.iloc[-1] / MMOL_M3_PER_MOL_KG == pytest.approx(moles, rel=1e-4)


def test_step_length_does_not_change_the_kinetics():
    hourly, fine = _run(dt=3600.0), _run(dt=900.0)
    on_the_hour = fine[np.isclose(fine.hour % 1.0, 0.0)].reset_index(drop=True)  # start of each hour
    assert on_the_hour.aragonite_m.to_numpy() == pytest.approx(hourly.aragonite_m.to_numpy(), rel=1e-5, abs=1e-6)


def test_tracking_calcium_retains_more_alkalinity():
    """Precipitation removes Ca2+: tracked, omega falls faster and
    precipitation stops sooner than in the MARBL-like run, which keeps
    Ca2+ at the background."""
    tracked, marbl = _run(track_cations=True), _run(track_cations=False)
    assert tracked.alk.iloc[-1] > marbl.alk.iloc[-1] + 10 * RHO_SW
    assert tracked.aragonite_m.iloc[-1] < marbl.aragonite_m.iloc[-1]


# Dilution inside the kinetics solve, and the no-dose counterfactual.

def test_dilution_inside_the_solve_matches_exact_dilution():
    """With minerals present but no solid ever forming, diluting inside the
    kinetics solve gives the same trajectory as the exact step dilution."""
    never = MineralKinetics(_ARAGONITE, _nucleation(omega_c=60.0, steepness=500.0))
    run = dict(_RUN, days=1, wind=5.0, doses=[Dose(0, "NaOH", 500e-6)])
    plain = CarbonateBoxModel(KeiCO2PythonSolver(), dilution=0.5).run(**run)
    inside = CarbonateBoxModel(KeiCO2PythonSolver(), dilution=0.5, minerals=[never]).run(**run)
    assert inside.alk.to_numpy() == pytest.approx(plain.alk.to_numpy(), rel=1e-5)  # the integrator's tolerance
    # Air-sea exchange is continuous here and explicit per step in the plain run.
    assert inside.dic.to_numpy() == pytest.approx(plain.dic.to_numpy(), rel=1e-4)


def test_dosed_silicate_is_carried_inside_the_solve():
    """The kinetics solve carries and dilutes dosed Si like the explicit step."""
    never = MineralKinetics(_ARAGONITE, _nucleation(omega_c=60.0, steepness=500.0))
    run = dict(_RUN, days=1, wind=5.0, doses=[Dose(0, "Forsterite", 100e-6)])
    plain = CarbonateBoxModel(KeiCO2PythonSolver(), dilution=0.5).run(**run)
    inside = CarbonateBoxModel(KeiCO2PythonSolver(), dilution=0.5, minerals=[never]).run(**run)
    assert inside.sio3.iloc[1] > 0.5 * plain.sio3.iloc[0]
    assert inside.sio3.to_numpy() == pytest.approx(plain.sio3.to_numpy(), rel=1e-5)


def test_loss_removes_reacting_solid_and_slows_precipitation():
    """Solid lost (settled, aggregated or poisoned) stops reacting, so less
    precipitates and more ALK is retained; it isn't returned to solution."""
    lossy = MineralKinetics(_ARAGONITE, _nucleation(), loss=20.0)
    base = CarbonateBoxModel(KeiCO2PythonSolver(), minerals=[_aragonite()]).run(**_RUN)
    lost = CarbonateBoxModel(KeiCO2PythonSolver(), minerals=[lossy]).run(**_RUN)
    assert lost.alk.iloc[-1] > base.alk.iloc[-1] + 10 * RHO_SW
    assert lost.aragonite_m.iloc[-1] < base.aragonite_m.iloc[-1]
    with pytest.raises(ValueError, match="loss"):
        MineralKinetics(_ARAGONITE, _nucleation(), loss=-1.0)


def test_step_length_does_not_change_exchange_dilution_and_kinetics_together():
    """Air-sea exchange, dilution and precipitation are integrated in one
    solve, so 1 h and 15 min steps agree with all three active."""
    run = dict(_RUN, wind=10.0)
    hourly, fine = (CarbonateBoxModel(KeiCO2PythonSolver(), dilution=0.5, dt=dt, minerals=[_aragonite()]).run(**run)
                    for dt in (3600.0, 900.0))
    same_time = fine[np.isclose(fine.hour, hourly.hour.iloc[-1])].iloc[0]  # the start of the last hour
    for column in ("uptake", "aragonite_m", "dic"):
        assert hourly[column].iloc[-1] == pytest.approx(same_time[column], rel=1e-4)


def test_dilution_removes_particles_with_the_water():
    df = CarbonateBoxModel(KeiCO2PythonSolver(), dilution=2.0, minerals=[_aragonite()]).run(**_RUN)
    assert df.aragonite_m.iloc[-1] < df.aragonite_m.max()


def test_counterfactual_uptake_and_efficiency():
    """Without precipitation all the added ALK stays, and the extra CO2
    taken up grows toward (but stays below) one mol C per mol ALK."""
    run = dict(_RUN, days=5, wind=10.0, doses=[Dose(0, "NaOH", 500e-6)])
    out = additional_uptake(CarbonateBoxModel(KeiCO2PythonSolver()), **run)
    assert out.alk_added.iloc[0] == pytest.approx(500.0 * RHO_SW, rel=1e-9)
    assert out.alk_retained.to_numpy() == pytest.approx(out.alk_added.to_numpy(), rel=1e-9)
    assert (np.diff(out.efficiency) > 0).all()
    assert 0.0 < out.efficiency.iloc[-1] < 1.0
