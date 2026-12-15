"""Carbon budget of the box: with no dilution, the change in DIC is the
cumulative air-sea uptake less the carbon in any solid formed."""

import pandas as pd
import pytest

from carbonate_process_model.kinetics import InductionTimeAccumulator, MineralKinetics, rate_law
from carbonate_process_model.box import CarbonateBoxModel, Dose
from carbonate_process_model.chemistry.base import RHO_SW
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver

# Placeholder kinetics chosen to precipitate within hours: not fitted values.
_ARAGONITE = rate_law("Aragonite", roughness=1.0, k_p25=1e-6, e_p=0.0, n_p=2.0,
                      k_a25=0.0, e_a=0.0, acid_order=0.5, k_n25=0.0, e_n=0.0)


def _aragonite(omega_c=20.0, steepness=5.0, **kwargs):
    nucleation = InductionTimeAccumulator(omega_c=omega_c, steepness=steepness, n_seed=1e10, r_seed=1e-7,
                                          tau_ref=6 * 3600.0)
    return MineralKinetics(_ARAGONITE, nucleation, **kwargs)


# NaOH-dosed, so the box takes up CO2 (and, with minerals, precipitates aragonite).
_RUN = dict(days=2, dic0=2000 * RHO_SW, alk=2300 * RHO_SW, temp=20.0, sal=35.0, wind=10.0,
            doses=[Dose(0, "NaOH", 1500e-6)])


def test_explicit_step_closes_the_budget():
    df = CarbonateBoxModel(KeiCO2PythonSolver(), dt=3600.0).run(**_RUN)
    assert df.uptake.iloc[-1] > 10.0
    assert (df.dic - df.uptake).to_numpy() == pytest.approx(df.dic[0], rel=1e-12)


def test_kinetic_step_closes_the_budget():
    df = CarbonateBoxModel(KeiCO2PythonSolver(), dt=3600.0, minerals=[_aragonite()]).run(**_RUN)
    assert df.aragonite_m.iloc[-1] > 10.0 and df.uptake.iloc[-1] > 10.0
    assert (df.dic + df.aragonite_m - df.uptake).to_numpy() == pytest.approx(df.dic[0], rel=1e-9)


@pytest.mark.parametrize("minerals", [(), (_aragonite(omega_c=40.0, steepness=200.0),)])  # the latter never forms
def test_forced_dic_reports_flux_but_takes_up_nothing(minerals):
    """In a forced-DIC hour `flux` is diagnostic: reported, but not added to
    DIC or `uptake`, with or without minerals."""
    forcing = pd.DataFrame({"dic": [None, 2100.0 * RHO_SW]}, index=[0, 1])
    df = CarbonateBoxModel(KeiCO2PythonSolver(), dt=3600.0, forcing=forcing, minerals=minerals).run(**_RUN)
    assert df.flux[1] > 0.0
    assert df.uptake[2] == df.uptake[1]
    assert df.dic[2] == pytest.approx(2100.0 * RHO_SW, rel=1e-12)


def test_forced_dic_flux_is_the_same_with_and_without_minerals():
    forcing = pd.DataFrame({"dic": [None, 2100.0 * RHO_SW]}, index=[0, 1])
    plain = CarbonateBoxModel(KeiCO2PythonSolver(), dt=3600.0, forcing=forcing).run(**_RUN)
    kinetic = CarbonateBoxModel(KeiCO2PythonSolver(), dt=3600.0, forcing=forcing,
                                minerals=[_aragonite(omega_c=40.0, steepness=200.0)]).run(**_RUN)
    assert kinetic.flux[1] == pytest.approx(plain.flux[1], rel=1e-12)


def test_solubility_factor_scales_the_driving_saturation():
    """A fresh precipitate f times as soluble sees saturation / f: with f
    above the peak omega nothing forms, and the reported omega is unchanged."""
    plain = CarbonateBoxModel(KeiCO2PythonSolver(), dt=3600.0, minerals=[_aragonite()]).run(**_RUN)
    soluble = CarbonateBoxModel(KeiCO2PythonSolver(), dt=3600.0,
                                minerals=[_aragonite(solubility_factor=100.0)]).run(**_RUN)
    assert plain.aragonite_m.iloc[-1] > 0.0
    assert (soluble.aragonite_m == 0.0).all()
    assert soluble.omega_aragonite[0] == pytest.approx(plain.omega_aragonite[0], rel=1e-12)
    with pytest.raises(ValueError):
        _aragonite(solubility_factor=0.0)
