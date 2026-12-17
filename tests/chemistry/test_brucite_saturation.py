"""Brucite (Mg(OH)2) saturation: total OH- and omega_brucite from every backend."""

import importlib.util
import itertools

import pytest

from carbonate_process_model.chemistry.base import RHO_SW, brucite_ksp_star, seawater_mol_kg
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.chemistry.phreeqc_backend import PhreeqcSolver
from carbonate_process_model.chemistry.pyco2sys_backend import PyCO2SYSSolver

needs_phreeqc = pytest.mark.skipif(
    importlib.util.find_spec("phreeqpython") is None,
    reason="needs phreeqpython: pip install 'carbonate-process-model[phreeqc]'",
)


def _water(alk_umol_kg, temp=20.0, sal=35.0):
    return dict(dic=2000 * RHO_SW, alk=alk_umol_kg * RHO_SW, temp=temp, sal=sal)


def _pytzer():
    pytest.importorskip("pytzer")
    from carbonate_process_model.chemistry.pytzer_backend import PytzerSolver

    return PytzerSolver()


@pytest.mark.parametrize("temp, sal, alk", list(itertools.product((2.0, 25.0), (25.0, 38.0), (3300.0, 4300.0))))
@needs_phreeqc
def test_phreeqc_omega_brucite_matches_its_own_saturation_ratio(temp, sal, alk):
    """brucite_ksp_star is calibrated to PHREEQC's SR("Brucite")."""
    state = PhreeqcSolver().co2calc(**_water(alk, temp, sal))
    assert state.omega_brucite == pytest.approx(state.si_brucite, rel=0.01)


@pytest.mark.parametrize("make_solver", [KeiCO2PythonSolver, PyCO2SYSSolver, _pytzer])
@needs_phreeqc
def test_backends_agree_with_phreeqc_on_oh_and_omega_brucite(make_solver):
    """Same stoichiometric basis everywhere; differences come only from pH
    (OH- enters squared)."""
    reference = PhreeqcSolver().co2calc(**_water(4300.0))
    state = make_solver().co2calc(**_water(4300.0))
    assert reference.omega_brucite > 1.0  # supersaturated at pH ~9.8
    assert state.oh == pytest.approx(reference.oh, rel=0.03)
    assert state.omega_brucite == pytest.approx(reference.omega_brucite, rel=0.08)


@pytest.mark.parametrize("make_solver", [KeiCO2PythonSolver, PyCO2SYSSolver])
def test_mg_moves_omega_brucite_not_ph_in_empirical_backends(make_solver):
    solver = make_solver()
    base = solver.co2calc(**_water(4300.0))
    doubled = solver.co2calc(**_water(4300.0), mg=2 * seawater_mol_kg(35.0)["Mg"])
    assert doubled.ph == pytest.approx(base.ph, abs=1e-12)
    assert doubled.omega_brucite == pytest.approx(2 * base.omega_brucite, rel=1e-6)


def test_brucite_ksp_star_over_the_calibration_range():
    values = [brucite_ksp_star(t, s) for t in range(0, 36, 5) for s in range(20, 41, 5)]
    assert all(1e-11 < v < 1e-8 for v in values)
    # pitzer.dat's positive dissolution enthalpy: more soluble when warmer.
    assert brucite_ksp_star(30.0, 35.0) > brucite_ksp_star(5.0, 35.0)
