"""pco2surf is one quantity in every backend: dry-air CO2 at 1 atm."""

import importlib.util
import pytest
import PyCO2SYS as pyco2

from carbonate_process_model.chemistry.base import (
    RHO_SW, co2_fugacity_coefficient, dry_pco2, seawater_mol_kg, water_vapour_pressure,
)
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.chemistry.phreeqc_backend import PhreeqcSolver
from carbonate_process_model.chemistry.pyco2sys_backend import PyCO2SYSSolver

needs_phreeqc = pytest.mark.skipif(
    importlib.util.find_spec("phreeqpython") is None,
    reason="needs phreeqpython: pip install 'carbonate-process-model[phreeqc]'",
)


def _water(temp):
    return dict(dic=2000 * RHO_SW, alk=2300 * RHO_SW, temp=temp, sal=35.0)


def _pyco2(temp, sal=35.0):
    s = seawater_mol_kg(sal)
    return pyco2.sys(par1=2300, par1_type=1, par2=2000, par2_type=2, salinity=sal, temperature=temp, pressure=0,
                     total_borate=s["B"] * 1e6, total_calcium=s["Ca"] * 1e6, total_sulfate=s["SO4"] * 1e6,
                     total_fluoride=s["F"] * 1e6)


@pytest.mark.parametrize("temp, sal", [(0.0, 20.0), (20.0, 35.0), (35.0, 35.0)])
def test_helpers_match_pyco2sys(temp, sal):
    r = _pyco2(temp, sal)
    assert 1.0 - water_vapour_pressure(temp, sal) == pytest.approx(r["vp_factor"], rel=1e-9)
    assert co2_fugacity_coefficient(temp) == pytest.approx(r["fugacity_factor"], rel=1e-9)
    assert dry_pco2(r["fCO2"], temp, sal) == pytest.approx(r["xCO2"], rel=1e-9)


@pytest.mark.parametrize("temp", [0.0, 20.0, 30.0])
def test_empirical_backends_report_the_same_pco2(temp):
    """Same K1/K2 and K0: KeiCO2Python's CO2*/ff and PyCO2SYS's fCO2 made
    dry give the same pco2surf and air-sea gradient."""
    kei = KeiCO2PythonSolver().co2calc(**_water(temp))
    py = PyCO2SYSSolver().co2calc(**_water(temp))
    assert py.pco2surf == pytest.approx(kei.pco2surf, rel=1e-3)
    assert py.dco2star == pytest.approx(kei.dco2star, rel=5e-3)
    assert py.dpco2 == pytest.approx(py.pco2surf - 420.0, rel=1e-12)


@needs_phreeqc
def test_native_pco2_is_kept():
    assert KeiCO2PythonSolver().co2calc(**_water(20.0)).pco2_native is None
    py = PyCO2SYSSolver().co2calc(**_water(20.0))
    assert py.pco2_native == pytest.approx(_pyco2(20.0)["pCO2"], rel=1e-9)
    assert py.pco2surf / py.pco2_native > 1.02  # moist -> dry at 20 degC
    phreeqc = PhreeqcSolver().co2calc(**_water(20.0))  # native: fCO2
    assert phreeqc.pco2surf == pytest.approx(dry_pco2(phreeqc.pco2_native, 20.0, 35.0), rel=1e-12)
