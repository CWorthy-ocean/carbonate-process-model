"""MarChemSpec backend. Skipped unless MARCHEMSPEC_DIR points at an unpacked
release; each solve takes ~5 s."""

import pytest

from carbonate_process_model.kinetics import prescribed_removal
from carbonate_process_model.chemistry.base import MMOL_M3_PER_MOL_KG, RHO_SW
from carbonate_process_model.chemistry.marchemspec_backend import MarChemSpecSolver

# MarChemSpec's S=35 reference seawater (manual section 4.2): ALK and DIC.
_REFERENCE = dict(dic=1966.3336 * RHO_SW, alk=2304.4118 * RHO_SW, temp=25.0, sal=35.0)


@pytest.fixture(scope="module")
def solver():
    try:
        return MarChemSpecSolver()
    except ImportError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def reference(solver):
    return solver.co2calc(**_REFERENCE)


def test_missing_install_raises_import_error(tmp_path):
    with pytest.raises(ImportError, match="no MarChemSpec"):
        MarChemSpecSolver(root=tmp_path)


def test_reproduces_marchemspec_reference_seawater(reference):
    """Built from base.seawater_mol_kg, the input matches MarChemSpec's own
    S=35 reference seawater (pH(T) 8.117832 +/- 0.0138) to the rounding of
    our 7-figure composition."""
    assert reference.ph == pytest.approx(8.117832, abs=1e-4)
    assert reference.uncertainty["ph"] == pytest.approx(0.0138, abs=1e-4)


def test_uncertainties_cover_ph_pco2_co3_and_caco3_omega(reference):
    assert set(reference.uncertainty) == {"ph", "pco2surf", "dpco2", "co3", "omega_aragonite", "omega_calcite"}
    assert all(u > 0.0 for u in reference.uncertainty.values())
    # The omegas add Mucci's Ksp* uncertainty to the Ca x CO3 product's.
    assert reference.uncertainty["omega_aragonite"] / reference.omega_aragonite > reference.uncertainty["co3"] / reference.co3


def test_agrees_with_pytzer_cwtd23(reference):
    """Pytzer's CWTD23 library is the same parameter set."""
    pytest.importorskip("pytzer")
    from carbonate_process_model.chemistry.pytzer_backend import PytzerSolver

    pytzer = PytzerSolver().co2calc(**_REFERENCE)
    assert reference.ph == pytest.approx(pytzer.ph, abs=1e-3)
    for field in ("co3", "oh", "omega_aragonite", "omega_brucite", "pco2surf"):
        assert getattr(reference, field) == pytest.approx(getattr(pytzer, field), rel=1e-3)


def test_dose_follows_stoichiometry_and_inverts(solver):
    x = 200e-6 * MMOL_M3_PER_MOL_KG
    start = prescribed_removal(solver, "Aragonite", 0.0, **_REFERENCE)
    removed = prescribed_removal(solver, "Aragonite", 200e-6, **_REFERENCE)
    assert removed.alk - start.alk == pytest.approx(-2 * x, rel=1e-9)
    assert removed.dic - start.dic == pytest.approx(-x, rel=1e-9)
    assert removed.ca - start.ca == pytest.approx(-x, rel=1e-9)
    assert removed.mg == pytest.approx(start.mg, rel=1e-12)
    assert removed.omega_aragonite < start.omega_aragonite

    restored = solver.dose(
        dic=removed.dic, alk=removed.alk, temp=25.0, sal=35.0,
        ca=removed.ca / MMOL_M3_PER_MOL_KG, mg=removed.mg / MMOL_M3_PER_MOL_KG,
        reagent="Aragonite", moles_per_kg=200e-6,
    )
    assert restored.ph == pytest.approx(start.ph, abs=1e-9)


def test_silicate_dose_is_refused(solver):
    with pytest.raises(ValueError, match="silica"):
        solver.dose(**_REFERENCE, reagent="Forsterite", moles_per_kg=1e-4)
