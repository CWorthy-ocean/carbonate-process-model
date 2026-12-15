"""Uncertainty propagation: PyCO2SYS (opt-in) and the comparison table's column."""

import math

import pytest

from carbonate_process_model.comparison import compare_solvers
from carbonate_process_model.chemistry.base import RHO_SW
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.chemistry.pyco2sys_backend import OEDG18, PyCO2SYSSolver

_WATER = dict(dic=2000 * RHO_SW, alk=2300 * RHO_SW, temp=20.0, sal=35.0)


def test_pyco2sys_uncertainty_is_opt_in_and_leaves_values_unchanged():
    plain = PyCO2SYSSolver().co2calc(**_WATER)
    assert plain.uncertainty is None
    state = PyCO2SYSSolver(uncertainty_from=OEDG18).co2calc(**_WATER)
    assert state.ph == plain.ph and state.omega_aragonite == plain.omega_aragonite
    assert set(state.uncertainty) == {
        "ph", "pco2surf", "dpco2", "co2star", "co3", "oh", "omega_aragonite", "omega_calcite",
    }
    assert all(u > 0.0 for u in state.uncertainty.values())
    assert 0.005 < state.uncertainty["ph"] < 0.03  # Orr et al. (2018) constants: ~0.01
    assert state.uncertainty["co3"] / state.co3 < 0.05


def test_pyco2sys_input_uncertainty_adds_to_constant_uncertainty():
    constants = PyCO2SYSSolver(uncertainty_from=OEDG18).co2calc(**_WATER)
    both = PyCO2SYSSolver(uncertainty_from={**OEDG18, "par1": 2.0, "par2": 2.0}).co2calc(**_WATER)
    assert both.uncertainty["ph"] > constants.uncertainty["ph"]


def test_compare_solvers_uncertainty_column():
    df = compare_solvers(**_WATER, backends={
        "kei": KeiCO2PythonSolver,
        "pyco2sys": lambda: PyCO2SYSSolver(uncertainty_from=OEDG18),
        "broken": lambda: (_ for _ in ()).throw(ImportError("not installed")),
    })
    assert "uncertainty" not in set(df.quantity)
    by_backend = df.set_index(["backend", "quantity"]).uncertainty
    assert math.isnan(by_backend["kei", "ph"])
    assert by_backend["pyco2sys", "ph"] == pytest.approx(0.01, rel=0.5)
    assert math.isnan(by_backend["pyco2sys", "omega_brucite"])  # a value, but no uncertainty estimate
    assert math.isnan(by_backend["broken", "error"])
