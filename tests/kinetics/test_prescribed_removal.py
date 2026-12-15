"""Prescribed removal: instant precipitation, the long-time limit of kinetic runs."""

import pytest

from carbonate_process_model.kinetics import precipitate_to_omega, prescribed_removal, saturation
from carbonate_process_model.chemistry.base import MMOL_M3_PER_MOL_KG, RHO_SW
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.chemistry.phreeqc_backend import PhreeqcSolver
from carbonate_process_model.chemistry.pyco2sys_backend import PyCO2SYSSolver

# NaOH-dosed water: supersaturated in aragonite (~27) and brucite (~9).
_WATER = dict(dic=2000 * RHO_SW, alk=4500 * RHO_SW, temp=20.0, sal=35.0)


def _pytzer():
    pytest.importorskip("pytzer")
    from carbonate_process_model.chemistry.pytzer_backend import PytzerSolver

    return PytzerSolver()


# (solver factory, relative tolerance): exact for explicit stoichiometry;
# PHREEQC's REACTION also changes water mass and its pH comes from bisection.
_SOLVERS = [(KeiCO2PythonSolver, 1e-9), (PyCO2SYSSolver, 1e-9), (PhreeqcSolver, 1e-4)]


@pytest.mark.parametrize("make_solver, rel", _SOLVERS + [(_pytzer, 1e-9)])
@pytest.mark.parametrize("mineral, moles", [("Aragonite", 300e-6), ("Brucite", 100e-6)])
def test_negative_dose_inverts_positive(make_solver, rel, mineral, moles):
    """Removal is exactly a negative dose: adding it back restores the water."""
    solver = make_solver()
    start = solver.co2calc(**_WATER)
    removed = prescribed_removal(solver, mineral, moles, **_WATER)
    restored = solver.dose(
        dic=removed.dic, alk=removed.alk, temp=_WATER["temp"], sal=_WATER["sal"],
        ca=removed.ca / MMOL_M3_PER_MOL_KG, mg=removed.mg / MMOL_M3_PER_MOL_KG,
        reagent=mineral, moles_per_kg=moles,
    )
    assert restored.ph == pytest.approx(start.ph, abs=max(rel, 1e-12))
    assert restored.alk == pytest.approx(_WATER["alk"], rel=rel)
    assert restored.dic == pytest.approx(_WATER["dic"], rel=rel)


@pytest.mark.parametrize("make_solver, rel", _SOLVERS)
def test_removal_follows_stoichiometry(make_solver, rel):
    """Aragonite removes 1 Ca, 1 DIC, 2 ALK per mole; brucite 1 Mg, 2 ALK.
    PHREEQC's REACTION also changes water mass, so its tolerance is relative
    to each component's total."""
    solver = make_solver()
    x = 200e-6 * MMOL_M3_PER_MOL_KG  # 200 umol/kg in mmol/m^3
    start = prescribed_removal(solver, "Aragonite", 0.0, **_WATER)

    def change(after, before, expected):
        assert after - before == pytest.approx(expected, abs=rel * abs(before) + 1e-12 * x)

    aragonite = prescribed_removal(solver, "Aragonite", 200e-6, **_WATER)
    change(aragonite.alk, start.alk, -2 * x)
    change(aragonite.dic, start.dic, -x)
    change(aragonite.ca, start.ca, -x)
    change(aragonite.mg, start.mg, 0.0)

    brucite = prescribed_removal(solver, "Brucite", 200e-6, **_WATER)
    change(brucite.alk, start.alk, -2 * x)
    change(brucite.mg, start.mg, -x)
    change(brucite.dic, start.dic, 0.0)


@pytest.mark.parametrize("mineral, target", [("Aragonite", 5.0), ("Aragonite", 1.0), ("Brucite", 1.0)])
def test_precipitate_to_omega_reaches_target(mineral, target):
    solver = KeiCO2PythonSolver()
    moles, state = precipitate_to_omega(solver, mineral, target, **_WATER)
    assert moles > 0.0
    assert saturation(state, mineral) == pytest.approx(target, rel=1e-8)

    # Already at or below the target: nothing precipitates.
    undersaturated = {**_WATER, "alk": 2300 * RHO_SW}
    if saturation(solver.co2calc(**undersaturated), mineral) <= target:
        none, unchanged = precipitate_to_omega(solver, mineral, target, **undersaturated)
        assert none == 0.0
        assert unchanged.alk == pytest.approx(undersaturated["alk"], rel=1e-12)


def test_backends_agree_on_long_time_limits():
    """The equilibrium end state is nearly backend-independent: the same
    aragonite removal to Omega=1 within 1%, brucite within 5%."""
    limits = {
        name: (precipitate_to_omega(make(), "Aragonite", 1.0, **_WATER)[0],
               precipitate_to_omega(make(), "Brucite", 1.0, **_WATER)[0])
        for name, make in (("kei", KeiCO2PythonSolver), ("pyco2sys", PyCO2SYSSolver), ("phreeqc", PhreeqcSolver))
    }
    aragonite, brucite = zip(*limits.values())
    assert max(aragonite) / min(aragonite) < 1.01
    assert max(brucite) / min(brucite) < 1.05


def test_saturation_scale_must_exist():
    state = KeiCO2PythonSolver().co2calc(**_WATER)
    with pytest.raises(ValueError, match="SR"):
        saturation(state, "Aragonite", scale="SR")
    with pytest.raises(ValueError, match="known minerals"):
        saturation(state, "Gypsum")
    phreeqc_state = PhreeqcSolver().co2calc(**_WATER)
    assert saturation(phreeqc_state, "Brucite", scale="SR") == phreeqc_state.si_brucite
