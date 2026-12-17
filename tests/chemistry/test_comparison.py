"""comparison.compare_solvers: running engines side by side, isolating their failures."""

import importlib.util
import pytest

from carbonate_process_model.comparison import compare_solvers
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.chemistry.phreeqc_backend import PhreeqcSolver
from carbonate_process_model.chemistry.pyco2sys_backend import PyCO2SYSSolver

needs_phreeqc = pytest.mark.skipif(
    importlib.util.find_spec("phreeqpython") is None,
    reason="needs phreeqpython: pip install 'carbonate-process-model[phreeqc]'",
)

_RHO_SW = 4.1 / 3.996  # kei_CO2.f90's hardcoded seawater density; see docs/validation_cases.md


class _BrokenSolver:
    """Simulates a backend whose constructor fails, e.g. KeiCO2FortranSolver
    when its compiled f2py extension hasn't been built."""

    def __init__(self):
        raise ImportError("pretend this backend's compiled extension isn't built")


def test_compare_solvers_isolates_construction_failure():
    """A backend that fails to *construct* (e.g. a compiled extension not
    built) degrades to a single error row, not the whole comparison: this is
    why default_backends() returns constructors, not instances."""
    backends = {
        "broken": _BrokenSolver,
        "kei_co2_python": KeiCO2PythonSolver,
        "pyco2sys": PyCO2SYSSolver,
    }
    df = compare_solvers(
        dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0, backends=backends,
    )

    broken_rows = df[df["backend"] == "broken"]
    assert len(broken_rows) == 1
    assert broken_rows.iloc[0]["quantity"] == "error"
    assert "isn't built" in broken_rows.iloc[0]["error"]

    for name in ("kei_co2_python", "pyco2sys"):
        ph_values = df[(df["backend"] == name) & (df["quantity"] == "ph")]["value"]
        assert ph_values.notna().all() and len(ph_values) == 1


def test_compare_solvers_isolates_convergence_error():
    """A backend that constructs fine but fails to *solve* (out-of-bracket
    ALK=6000 against an explicitly narrowed ph_hi=10.0) must also degrade to
    a single error row without affecting the other backend's result.
    pyco2sys ignores ph_hi (no bracket), so it still solves this fine."""
    backends = {"kei_co2_python": KeiCO2PythonSolver, "pyco2sys": PyCO2SYSSolver}
    df = compare_solvers(
        dic=2000 * _RHO_SW, alk=6000 * _RHO_SW, temp=20.0, sal=35.0, ph_hi=10.0, backends=backends,
    )

    kei_rows = df[df["backend"] == "kei_co2_python"]
    assert len(kei_rows) == 1
    assert kei_rows.iloc[0]["quantity"] == "error"

    pyco2_ph = df[(df["backend"] == "pyco2sys") & (df["quantity"] == "ph")]["value"].iloc[0]
    assert pyco2_ph == pytest.approx(10.63, abs=0.01)


def test_compare_solvers_value_and_error_columns_are_mutually_exclusive():
    """Schema check: a row reports either a value or an error, never a
    confusing mix of the two (see comparison.py's module docstring)."""
    backends = {"kei_co2_python": KeiCO2PythonSolver, "pyco2sys": PyCO2SYSSolver}
    df = compare_solvers(
        dic=2000 * _RHO_SW, alk=6000 * _RHO_SW, temp=20.0, sal=35.0, backends=backends,
    )

    error_rows = df[df["quantity"] == "error"]
    value_rows = df[df["quantity"] != "error"]

    assert error_rows["value"].isna().all()
    assert error_rows["error"].notna().all()
    assert value_rows["value"].notna().all()
    assert value_rows["error"].isna().all()


@needs_phreeqc
def test_compare_solvers_forwards_mg_ca_override():
    """compare_solvers passes mg/ca through to every backend -- only
    phreeqc actually responds, the same as calling co2calc() directly."""
    backends = {"kei_co2_python": KeiCO2PythonSolver, "phreeqc": PhreeqcSolver}
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0, backends=backends)

    baseline = compare_solvers(**kwargs)
    doubled_mg = compare_solvers(mg=0.10564, **kwargs)

    def ph(df, backend):
        return df[(df["backend"] == backend) & (df["quantity"] == "ph")]["value"].iloc[0]

    assert ph(doubled_mg, "kei_co2_python") == pytest.approx(ph(baseline, "kei_co2_python"), abs=1e-9)
    assert ph(doubled_mg, "phreeqc") != pytest.approx(ph(baseline, "phreeqc"), abs=1e-4)


@needs_phreeqc
def test_compare_solvers_omits_si_aragonite_for_backends_without_it():
    """si_aragonite (PHREEQC's own thermodynamic Ksp) is phreeqc-only --
    unlike omega_aragonite, which kei_co2_python computes too."""
    backends = {"kei_co2_python": KeiCO2PythonSolver, "phreeqc": PhreeqcSolver}
    df = compare_solvers(
        dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0, backends=backends,
    )

    kei_quantities = set(df[df["backend"] == "kei_co2_python"]["quantity"])
    phreeqc_quantities = set(df[df["backend"] == "phreeqc"]["quantity"])

    assert "si_aragonite" not in kei_quantities
    assert "si_aragonite" in phreeqc_quantities
    assert "omega_aragonite" in kei_quantities


@needs_phreeqc
def test_compare_solvers_forwards_b_override():
    """compare_solvers passes b through to every backend -- kei_co2_python
    and phreeqc both actually respond (unlike mg/ca, where only phreeqc
    does)."""
    backends = {"kei_co2_python": KeiCO2PythonSolver, "phreeqc": PhreeqcSolver}
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0, backends=backends)

    baseline = compare_solvers(**kwargs)
    quadrupled_b = compare_solvers(b=0.001664, **kwargs)

    def ph(df, backend):
        return df[(df["backend"] == backend) & (df["quantity"] == "ph")]["value"].iloc[0]

    assert ph(quadrupled_b, "kei_co2_python") != pytest.approx(ph(baseline, "kei_co2_python"), abs=1e-3)
    assert ph(quadrupled_b, "phreeqc") != pytest.approx(ph(baseline, "phreeqc"), abs=1e-3)


@needs_phreeqc
def test_compare_solvers_si_is_phreeqc_only():
    backends = {"phreeqc": PhreeqcSolver, "pyco2sys": PyCO2SYSSolver}
    df = compare_solvers(
        dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0, backends=backends,
    )

    phreeqc_quantities = set(df[df["backend"] == "phreeqc"]["quantity"])
    pyco2_quantities = set(df[df["backend"] == "pyco2sys"]["quantity"])

    assert {"si_aragonite", "omega_aragonite"} <= phreeqc_quantities
    assert "omega_aragonite" in pyco2_quantities and "si_aragonite" not in pyco2_quantities
