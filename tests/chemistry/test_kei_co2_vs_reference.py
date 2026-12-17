"""Validate chemistry engines against reference_fortran/kei_CO2.f90 and
against each other (pH, [CO3--], omega, composition overrides, PHREEQC dosing).

Expected pH values are the single-shot cases recorded in
docs/validation_cases.md (Cases 1-4), derived by running the compiled
Fortran reference (via KeiCO2FortranSolver, a thin f2py wrapper around it).
The hourly time-stepping comparison in that doc is made by
scripts/compare_fortran_hourly.py, outside of pytest.
"""

import importlib.util
import pytest

from carbonate_process_model.chemistry.base import SolverConvergenceError, Water, seawater_mol_kg
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.chemistry.phreeqc_backend import PhreeqcSolver
from carbonate_process_model.chemistry.pyco2sys_backend import PyCO2SYSSolver

needs_phreeqc = pytest.mark.skipif(
    importlib.util.find_spec("phreeqpython") is None,
    reason="needs phreeqpython: pip install 'carbonate-process-model[phreeqc]'",
)

_RHO_SW = 4.1 / 3.996  # kei_CO2.f90's hardcoded seawater density; see docs/validation_cases.md
_SW35 = seawater_mol_kg(35.0)  # S=35 reference composition, mol/kg seawater

# (dic, alk) in umol/kg, at T=20C, S=35 -- docs/validation_cases.md Cases 1-3.
# Expected pH is co2calc_row's (KeiCO2FortranSolver's) own value. kei_co2_python,
# kei_CO2.f90 and PyCO2SYSSolver's default all use Lueker/Dickson/Keeling (2000)
# K1/K2 and agree to ~3e-3 pH at most; the tolerances below cover the small
# remaining gaps documented in docs/validation_cases.md.
_CASES = [
    (2000, 2300, 8.1217),
    (2000, 2600, 8.4802),
    (2000, 4000, 9.5317),
]


@pytest.mark.parametrize("dic_umol_kg,alk_umol_kg,expected_ph", _CASES)
def test_kei_co2_python_matches_documented_cases(dic_umol_kg, alk_umol_kg, expected_ph):
    solver = KeiCO2PythonSolver()
    state = solver.co2calc(
        dic=dic_umol_kg * _RHO_SW, alk=alk_umol_kg * _RHO_SW, temp=20.0, sal=35.0,
    )
    assert state.ph == pytest.approx(expected_ph, abs=5e-3)


def test_kei_co2_python_solves_case_4_at_default_bracket():
    """Case 4 (docs/validation_cases.md): true pH is ~10.63, inside the
    default [4, 13] bracket (wide enough for OAE-range alkalinity)."""
    solver = KeiCO2PythonSolver()
    state = solver.co2calc(dic=2000 * _RHO_SW, alk=6000 * _RHO_SW, temp=20.0, sal=35.0)
    assert state.ph == pytest.approx(10.63, abs=0.01)


def test_kei_co2_python_raises_on_out_of_bracket_case():
    """Case 4 (docs/validation_cases.md): the true pH (~10.63) is outside
    an explicitly narrowed [4, 10] bracket, so co2calc must raise rather
    than silently return a value pinned at one bound."""
    solver = KeiCO2PythonSolver()
    with pytest.raises(SolverConvergenceError):
        solver.co2calc(dic=2000 * _RHO_SW, alk=6000 * _RHO_SW, temp=20.0, sal=35.0, ph_hi=10.0)


@pytest.mark.parametrize("dic_umol_kg,alk_umol_kg,expected_ph", _CASES)
def test_kei_co2_fortran_matches_documented_cases(dic_umol_kg, alk_umol_kg, expected_ph):
    pytest.importorskip(
        "carbonate_process_model.chemistry._kei_co2_ext",
        reason="f2py extension not built; run `make -C src/carbonate_process_model/chemistry f2py`",
    )
    from carbonate_process_model.chemistry.kei_co2_fortran import KeiCO2FortranSolver

    solver = KeiCO2FortranSolver()
    state = solver.co2calc(
        dic=dic_umol_kg * _RHO_SW, alk=alk_umol_kg * _RHO_SW, temp=20.0, sal=35.0,
    )
    assert state.ph == pytest.approx(expected_ph, abs=1e-3)


@pytest.mark.parametrize("dic_umol_kg,alk_umol_kg,expected_ph", _CASES)
def test_co3_agrees_across_backends(dic_umol_kg, alk_umol_kg, expected_ph):
    pytest.importorskip(
        "carbonate_process_model.chemistry._kei_co2_ext",
        reason="f2py extension not built; run `make -C src/carbonate_process_model/chemistry f2py`",
    )
    from carbonate_process_model.chemistry.kei_co2_fortran import KeiCO2FortranSolver

    kwargs = dict(dic=dic_umol_kg * _RHO_SW, alk=alk_umol_kg * _RHO_SW, temp=20.0, sal=35.0)
    python_state = KeiCO2PythonSolver().co2calc(**kwargs)
    fortran_state = KeiCO2FortranSolver().co2calc(**kwargs)

    for state in (python_state, fortran_state):
        assert state.co3 > 0

    # Same ~1e-3-relative gap as pH between the two backends (see
    # docs/validation_cases.md); co3 inherits it since it's derived from
    # the same root.
    assert python_state.co3 == pytest.approx(fortran_state.co3, rel=5e-3)


@pytest.mark.parametrize("dic_umol_kg,alk_umol_kg,expected_ph", _CASES)
def test_pyco2sys_matches_documented_cases(dic_umol_kg, alk_umol_kg, expected_ph):
    solver = PyCO2SYSSolver()
    state = solver.co2calc(
        dic=dic_umol_kg * _RHO_SW, alk=alk_umol_kg * _RHO_SW, temp=20.0, sal=35.0,
    )
    # Looser than the Fortran/numpy tolerance: PyCO2SYS shares Lueker K1/K2 but
    # not every other constant (see docs/validation_cases.md).
    assert state.ph == pytest.approx(expected_ph, abs=0.01)


def test_pyco2sys_solves_case_4():
    """The ALK=6000 case (docs/validation_cases.md's Case 4, pH ~10.63):
    PyCO2SYS solves pH directly, with no bracket."""
    solver = PyCO2SYSSolver()
    state = solver.co2calc(dic=2000 * _RHO_SW, alk=6000 * _RHO_SW, temp=20.0, sal=35.0)
    assert state.ph == pytest.approx(10.63, abs=0.01)


def test_pyco2sys_raises_on_invalid_input():
    """Negative DIC trips PyCO2SYS's own input sanity check (an AssertionError),
    which co2calc must normalize to SolverConvergenceError like every other
    failure mode, not let escape as a raw AssertionError."""
    solver = PyCO2SYSSolver()
    with pytest.raises(SolverConvergenceError):
        solver.co2calc(dic=-5000.0, alk=-5000.0, temp=20.0, sal=35.0)


def test_kei_python_omega_matches_pyco2sys():
    """kei_co2_python computes a genuine omega_aragonite/omega_calcite, on
    the same Mucci (1983) Ksp* basis pyco2sys's own uses (same Millero 2008
    salinity-scaled Ca2+ default, same k_aragonite_M83/k_calcite_M83) --
    not a hybrid diagnostic, just this solver's own saturation state, which
    should land close to pyco2sys's own given how closely their K1/K2 (both
    LDK00) and other equilibrium constants agree."""
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)
    pyco2_state = PyCO2SYSSolver().co2calc(**kwargs)
    kei_state = KeiCO2PythonSolver().co2calc(**kwargs)

    assert pyco2_state.omega_aragonite is not None
    assert kei_state.omega_aragonite is not None
    assert kei_state.omega_aragonite == pytest.approx(pyco2_state.omega_aragonite, rel=0.01)
    assert kei_state.omega_calcite == pytest.approx(pyco2_state.omega_calcite, rel=0.01)


def test_kei_python_ca_override_moves_omega_not_ph():
    """ca has no term in kei_co2_python's pH solve (unlike phreeqc), but it
    does move omega_aragonite/omega_calcite, linearly (omega = ca * co3 /
    Ksp*), which use it directly."""
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)
    solver = KeiCO2PythonSolver()
    state_a = solver.co2calc(ca=0.01, **kwargs)
    state_b = solver.co2calc(ca=0.02, **kwargs)

    assert state_a.ph == pytest.approx(state_b.ph, abs=1e-12)
    assert state_b.omega_aragonite == pytest.approx(2 * state_a.omega_aragonite, rel=1e-9)


def test_pyco2sys_opt_k_carbonic_changes_result():
    """PyCO2SYSSolver's opt_k_carbonic reaches PyCO2SYS: two solvers with
    different K1/K2 options solve differently, rather than both silently
    using PyCO2SYS's default."""
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)
    default_ph = PyCO2SYSSolver().co2calc(**kwargs).ph
    lueker_ph = PyCO2SYSSolver(opt_k_carbonic=10).co2calc(**kwargs).ph  # PyCO2SYS's default
    millero_ph = PyCO2SYSSolver(opt_k_carbonic=14).co2calc(**kwargs).ph  # Millero 1995

    assert default_ph == pytest.approx(lueker_ph, abs=1e-9)
    assert millero_ph != pytest.approx(default_ph, abs=1e-6)


@needs_phreeqc
def test_phreeqc_alkalinity_bisection_converges():
    solver = PhreeqcSolver()
    alk_umol_kg = 2300.0

    # _bisect() returns the free-scale pH PHREEQC actually bisected on --
    # re-evaluate ALK there directly and confirm it matches the target,
    # the actual thing the bisection is supposed to guarantee.
    water = Water(dic=2000 * _RHO_SW, alk=alk_umol_kg * _RHO_SW, temp=20.0, sal=35.0)
    ph_free, _ = solver._bisect(water, ph_lo=4.0, ph_hi=13.0)
    alk_mol_kg = alk_umol_kg * _RHO_SW / (_RHO_SW * 1e6)
    result = solver._evaluate(ph_free, water)
    assert result["alk"] == pytest.approx(alk_mol_kg, abs=1e-8)


@needs_phreeqc
def test_phreeqc_ph_increases_monotonically_with_alk():
    solver = PhreeqcSolver()
    phs = [
        solver.co2calc(dic=2000 * _RHO_SW, alk=alk * _RHO_SW, temp=20.0, sal=35.0).ph
        for alk in (2300, 2600, 4000)
    ]
    assert phs == sorted(phs)


@needs_phreeqc
def test_phreeqc_mg_ca_override_changes_the_solve():
    """mg/ca (mol/kg seawater) replace the salinity-derived default for that ion --
    only PhreeqcSolver has a mechanism to respond to them at all."""
    solver = PhreeqcSolver()
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)

    baseline = solver.co2calc(**kwargs)
    doubled_mg = solver.co2calc(mg=2 * _SW35["Mg"], **kwargs)

    assert doubled_mg.ph != pytest.approx(baseline.ph, abs=1e-4)


@pytest.mark.parametrize("solver_cls", [KeiCO2PythonSolver, PyCO2SYSSolver])
def test_mg_ca_are_ignored_by_backends_without_a_mechanism_for_them(solver_cls):
    solver = solver_cls()
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)

    baseline = solver.co2calc(**kwargs)
    with_mg_ca = solver.co2calc(mg=0.10564, ca=0.02056, **kwargs)

    assert with_mg_ca.ph == pytest.approx(baseline.ph, abs=1e-12)


def test_mg_ca_are_ignored_by_kei_co2_fortran():
    pytest.importorskip(
        "carbonate_process_model.chemistry._kei_co2_ext",
        reason="f2py extension not built; run `make -C src/carbonate_process_model/chemistry f2py`",
    )
    from carbonate_process_model.chemistry.kei_co2_fortran import KeiCO2FortranSolver

    solver = KeiCO2FortranSolver()
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)

    baseline = solver.co2calc(**kwargs)
    with_mg_ca = solver.co2calc(mg=0.10564, ca=0.02056, **kwargs)

    assert with_mg_ca.ph == pytest.approx(baseline.ph, abs=1e-12)


@pytest.mark.parametrize("solver_cls", [KeiCO2PythonSolver, PyCO2SYSSolver, pytest.param(PhreeqcSolver, marks=needs_phreeqc)])
def test_b_override_moves_ph_in_every_real_backend(solver_cls):
    """Unlike mg/ca, every backend except KeiCO2FortranSolver has a real
    boron-alkalinity term (each computes its own KB/total-borate
    independently), so b genuinely moves the solve everywhere."""
    solver = solver_cls()
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)

    baseline = solver.co2calc(**kwargs)
    quadrupled_b = solver.co2calc(b=4 * _SW35["B"], **kwargs)

    assert quadrupled_b.ph != pytest.approx(baseline.ph, abs=1e-3)


def test_b_is_ignored_by_kei_co2_fortran():
    pytest.importorskip(
        "carbonate_process_model.chemistry._kei_co2_ext",
        reason="f2py extension not built; run `make -C src/carbonate_process_model/chemistry f2py`",
    )
    from carbonate_process_model.chemistry.kei_co2_fortran import KeiCO2FortranSolver

    solver = KeiCO2FortranSolver()
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)

    baseline = solver.co2calc(**kwargs)
    with_b = solver.co2calc(b=0.001664, **kwargs)

    assert with_b.ph == pytest.approx(baseline.ph, abs=1e-12)


@needs_phreeqc
def test_phreeqc_raises_on_out_of_bracket_case():
    """ALK=6000 is out of bracket for kei_co2_python (docs/validation_cases.md's
    dropped Case 4) at an explicitly narrowed ph_hi=10.0; PHREEQC's own
    equilibrium pH here also exceeds that same narrowed bracket, for its
    own, unrelated reason (a much higher pH at a given ALK than the other
    backends -- see docs/validation_cases.md)."""
    solver = PhreeqcSolver()
    with pytest.raises(SolverConvergenceError):
        solver.co2calc(dic=2000 * _RHO_SW, alk=6000 * _RHO_SW, temp=20.0, sal=35.0, ph_hi=10.0)


@needs_phreeqc
def test_phreeqc_populates_both_si_and_omega():
    """PHREEQC reports its own thermodynamic saturation ratio (si_*) and the
    standard Mucci-basis omega_* -- two different quantities."""
    solver = PhreeqcSolver()
    state = solver.co2calc(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)

    assert state.si_aragonite is not None and state.si_aragonite > 0
    assert state.omega_aragonite is not None and state.omega_aragonite != state.si_aragonite


@needs_phreeqc
def test_phreeqc_co3_is_operational_total_not_free_ion_alone():
    """co3 must include MgCO3 (and CaCO3, always ~0 under pitzer.dat) on
    top of the free CO3-2 species -- otherwise it under-reports by about
    half relative to kei_co2_python/pyco2sys's operational-total [CO3--]
    (see module docstring)."""
    solver = PhreeqcSolver()
    state = solver.co2calc(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)
    kei_co3 = KeiCO2PythonSolver().co2calc(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0).co3

    assert state.co3 == pytest.approx(kei_co3, rel=0.06)  # within ~5%, not the free-ion-only ~2x gap


@needs_phreeqc
def test_phreeqc_omega_differs_from_pyco2sys_only_by_co3():
    """PHREEQC's omega uses the same Mucci Ksp* and (to 0.04%) the same
    total Ca2+ as pyco2sys's, so its ratio to pyco2sys must equal the
    [CO3--] ratio -- any extra gap is a units error (e.g. converting
    PHREEQC's per-kg-water molalities to per kg seawater twice, which
    showed up as ~7%)."""
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)
    phreeqc_state = PhreeqcSolver().co2calc(**kwargs)
    pyco2sys_state = PyCO2SYSSolver().co2calc(**kwargs)

    co3_ratio = phreeqc_state.co3 / pyco2sys_state.co3
    for field in ("omega_aragonite", "omega_calcite"):
        omega_ratio = getattr(phreeqc_state, field) / getattr(pyco2sys_state, field)
        assert omega_ratio == pytest.approx(co3_ratio, rel=0.01)


@needs_phreeqc
def test_phreeqc_dose_reacts_the_solution_not_targets_alk():
    """dose() actually reacts NaOH with the solved baseline solution via a
    real PHREEQC REACTION -- it must not just return the baseline state
    unchanged (the bug this guards against: reading the pre-reaction row
    instead of the REACTION block's own result)."""
    solver = PhreeqcSolver()
    baseline = solver.co2calc(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)
    dosed = solver.dose(
        dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0,
        reagent="NaOH", moles_per_kg=1000e-6,
    )

    assert dosed.ph > baseline.ph + 0.5  # a real reaction shift, not a rounding difference
    assert dosed.ph == pytest.approx(9.0306, abs=1e-3)


@needs_phreeqc
def test_phreeqc_dose_reports_real_alk_not_the_pre_dose_value():
    """dose()'s returned state.alk is PHREEQC's own post-reaction ALK, not
    None (like co2calc()'s) and not the pre-reaction baseline it was given."""
    solver = PhreeqcSolver()
    dosed = solver.dose(
        dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0,
        reagent="NaOH", moles_per_kg=1000e-6,
    )
    baseline = solver.co2calc(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)

    assert baseline.alk is None  # co2calc()'s caller already knows the ALK they asked for
    assert dosed.alk is not None
    assert dosed.alk > 2300 * _RHO_SW + 500 * _RHO_SW  # roughly the NaOH dose worth of ALK


@needs_phreeqc
def test_every_omega_uses_the_same_default_calcium():
    """Every backend's omega is total Ca2+ x [CO3--] / Mucci Ksp*, with the
    default Ca2+ taken from base.seawater_mol_kg (Millero 2008), so
    omega/[CO3--] is identical across backends; a `ca` override moves
    PyCO2SYS's omega but not its pH, like KeiCO2PythonSolver's."""
    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)
    pyco2 = PyCO2SYSSolver()
    states = [pyco2.co2calc(**kwargs), KeiCO2PythonSolver().co2calc(**kwargs), PhreeqcSolver().co2calc(**kwargs)]
    ratios = [s.omega_aragonite / s.co3 for s in states]
    assert ratios == pytest.approx([ratios[0]] * len(ratios), rel=1e-6)

    more_ca = pyco2.co2calc(**kwargs, ca=2 * _SW35["Ca"])
    assert more_ca.ph == pytest.approx(states[0].ph, abs=1e-12)
    assert more_ca.omega_aragonite == pytest.approx(2 * states[0].omega_aragonite, rel=1e-6)


def test_empirical_backends_use_the_shared_borate_sulfate_fluoride():
    """KeiCO2PythonSolver's bt/st/ft and PyCO2SYSSolver's totals come from
    base.seawater_mol_kg (Millero 2008), the same composition the Pitzer
    backends use -- passing the default `b` explicitly changes nothing."""
    from carbonate_process_model.chemistry.kei_co2_python import _equilibrium_constants

    seawater = seawater_mol_kg(35.0)
    k = _equilibrium_constants(20.0, 35.0)
    assert (k.bt, k.st, k.ft) == (seawater["B"], seawater["SO4"], seawater["F"])

    kwargs = dict(dic=2000 * _RHO_SW, alk=2300 * _RHO_SW, temp=20.0, sal=35.0)
    for solver in (KeiCO2PythonSolver(), PyCO2SYSSolver()):
        assert solver.co2calc(**kwargs, b=seawater["B"]).ph == pytest.approx(solver.co2calc(**kwargs).ph, abs=1e-12)


def test_reagent_changes_derive_alk_from_cation_charge():
    from carbonate_process_model.chemistry.base import reagent_changes

    assert reagent_changes("NaOH", 1.0)["ALK"] == 1.0
    caco3 = reagent_changes("CaCO3", 1.0)
    assert (caco3["ALK"], caco3["DIC"], caco3["Ca"]) == (2.0, 1.0, 1.0)
    forsterite = reagent_changes("Forsterite", 1.0)
    assert (forsterite["ALK"], forsterite["Mg"], forsterite["Si"]) == (4.0, 2.0, 1.0)
    with pytest.raises(ValueError, match="known reagents"):
        reagent_changes("Unobtainium", 1.0)


@needs_phreeqc
def test_phreeqc_lowers_ph_hi_when_phreeqc_cannot_converge_there():
    """PHREEQC fails to converge at pH 13 in warm, low-salinity water
    (35 C, S=20); the default bracket must still solve by stepping its top
    end down, and agree with KeiCO2Python as usual."""
    kwargs = dict(dic=2000 * 20 / 35 * _RHO_SW, alk=2300 * 20 / 35 * _RHO_SW, temp=35.0, sal=20.0)
    phreeqc_ph = PhreeqcSolver().co2calc(**kwargs).ph
    assert phreeqc_ph == pytest.approx(KeiCO2PythonSolver().co2calc(**kwargs).ph, abs=0.1)
