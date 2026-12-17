"""Tests for PytzerSolver (skipped when the optional `pytzer` extra isn't installed)."""

import importlib.util

import pytest

pytest.importorskip("pytzer")

from carbonate_process_model.comparison import compare_solvers
from carbonate_process_model.box import CarbonateBoxModel, Dose
from carbonate_process_model.chemistry.base import seawater_mol_kg
from carbonate_process_model.chemistry.phreeqc_backend import PhreeqcSolver
from carbonate_process_model.chemistry.pyco2sys_backend import PyCO2SYSSolver
from carbonate_process_model.chemistry.pytzer_backend import PytzerSolver

needs_phreeqc = pytest.mark.skipif(
    importlib.util.find_spec("phreeqpython") is None,
    reason="needs phreeqpython: pip install 'carbonate-process-model[phreeqc]'",
)

_RHO_SW = 4.1 / 3.996
_SW35 = seawater_mol_kg(35.0)  # S=35 reference composition, mol/kg seawater
_BASELINE = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)


def _hourly(solver, **kwargs):
    """A box model stepping hourly unless `dt` is given: these tests index rows by hour."""
    return CarbonateBoxModel(solver, **{"dt": 3600.0, **kwargs})


@pytest.fixture(scope="module")
def pytzer_solver():
    # One instance for the module: the first solve compiles JAX (~10 s).
    return PytzerSolver()


@pytest.mark.parametrize("alk_umol_kg, temp", [(2300, 20.0), (2300, 5.0), (4000, 20.0), (6000, 20.0)])
def test_pytzer_agrees_with_pyco2sys(pytzer_solver, alk_umol_kg, temp):
    """CWTD23 Pitzer chemistry and PyCO2SYS's empirical constants describe
    the same seawater: pH within ~0.03 (0.029 at 5 C), [CO3--] and Omega
    within ~1%. ALK 6000 also checks the bracket-free solve reaches
    OAE-range pH."""
    kwargs = {**_BASELINE, "alk": alk_umol_kg * _RHO_SW, "temp": temp}
    pytzer, pyco2sys = pytzer_solver.co2calc(**kwargs), PyCO2SYSSolver().co2calc(**kwargs)
    assert pytzer.ph == pytest.approx(pyco2sys.ph, abs=0.04)
    assert pytzer.co3 == pytest.approx(pyco2sys.co3, rel=0.01)
    assert pytzer.omega_aragonite == pytest.approx(pyco2sys.omega_aragonite, rel=0.01)


def test_pytzer_responds_to_every_composition_override(pytzer_solver):
    """mg/ca/b are all real Pitzer totals: each moves pH, and ca also scales
    omega (total Ca2+ x [CO3--] / Ksp*)."""
    base = pytzer_solver.co2calc(**_BASELINE)
    for override in (dict(mg=2 * _SW35["Mg"]), dict(ca=2 * _SW35["Ca"]), dict(b=2 * _SW35["B"])):
        assert pytzer_solver.co2calc(**_BASELINE, **override).ph < base.ph - 0.01
    more_ca = pytzer_solver.co2calc(**_BASELINE, ca=2 * _SW35["Ca"])
    assert more_ca.omega_aragonite / more_ca.co3 == pytest.approx(2 * base.omega_aragonite / base.co3, rel=1e-9)


def test_pytzer_is_registered_and_runs_in_the_box_model(pytzer_solver):
    df = compare_solvers(**_BASELINE, backends={"pytzer": lambda: pytzer_solver})
    assert df[df["quantity"] == "ph"]["value"].iloc[0] == pytest.approx(8.13, abs=0.01)
    assert set(df["quantity"]).isdisjoint({"error", "si_aragonite"})

    # Native dose: no alk_equiv needed, and the added ALK persists.
    run = _hourly(pytzer_solver).run(
        days=1, dic0=2000.0, alk=2300.0, temp=20.0, sal=35.0, wind=5.0,
        doses=[Dose(2, "NaOH", 1000e-6)],
    )
    assert run.loc[2:, "alk"].to_numpy() == pytest.approx(2300.0 + 1000.0 * _RHO_SW, rel=1e-9)
    assert run.loc[2, "ph"] > run.loc[1, "ph"] + 0.5


@pytest.mark.parametrize("reagent, alk_eq, dic_mol", [
    ("NaOH", 1, 0), ("Portlandite", 2, 0), ("Brucite", 2, 0), ("CaCO3", 2, 1), ("NaHCO3", 1, 1),
])
@needs_phreeqc
def test_pytzer_dose_matches_phreeqc_reaction(pytzer_solver, reagent, alk_eq, dic_mol):
    """Adding a reagent to Pytzer's totals gives exact post-dose ALK/DIC and
    lands within ~0.01 pH of PHREEQC's REACTION -- two independent Pitzer
    implementations of the same dose."""
    moles = 1000e-6 / alk_eq
    pytzer = pytzer_solver.dose(**_BASELINE, reagent=reagent, moles_per_kg=moles)
    phreeqc = PhreeqcSolver().dose(**_BASELINE, reagent=reagent, moles_per_kg=moles)
    assert pytzer.alk == pytest.approx(_BASELINE["alk"] + 1000.0 * _RHO_SW, rel=1e-12)
    assert pytzer.dic == pytest.approx(_BASELINE["dic"] + dic_mol * moles * 1e6 * _RHO_SW, rel=1e-12)
    assert pytzer.ph == pytest.approx(phreeqc.ph, abs=0.01)
    # Post-dose Ca2+/Mg2+ agree between the two Pitzer backends.
    assert pytzer.ca == pytest.approx(phreeqc.ca, rel=1e-4)
    assert pytzer.mg == pytest.approx(phreeqc.mg, rel=1e-4)


def test_pytzer_refuses_silicate_reagents(pytzer_solver):
    with pytest.raises(ValueError, match="silica"):
        pytzer_solver.dose(**_BASELINE, reagent="Forsterite", moles_per_kg=1e-4)
    with pytest.raises(ValueError, match="known reagents"):
        pytzer_solver.dose(**_BASELINE, reagent="Unobtainium", moles_per_kg=1e-4)
