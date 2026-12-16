"""RateLaw: the precipitation/dissolution rate of one mineral."""

import math

import pytest

from carbonate_process_model.kinetics import rate_law, mineral_kinetics

_T25 = 298.15


def _brucite(**overrides):
    return rate_law("Brucite", **{"roughness": 1.0, **overrides})


def test_brucite_dissolution_parameters_match_palandri_and_kharaka():
    law = rate_law("Brucite")
    assert law.k_a25 == pytest.approx(10**-4.73, rel=1e-3)
    assert law.k_n25 == pytest.approx(10**-8.24, rel=1e-3)
    assert (law.e_a, law.e_n, law.n_p, law.acid_order) == (59000.0, 42000.0, 2.0, 0.5)
    assert math.isnan(law.k_p25) and math.isnan(law.roughness)


def test_area_of_one_sphere_is_its_surface():
    law = _brucite()
    m = 1e-3  # mol
    volume = m * law.molar_mass / law.density * 1e-6
    radius = (3.0 * volume / (4.0 * math.pi)) ** (1 / 3)
    assert law.area(1.0, m) == pytest.approx(4.0 * math.pi * radius**2, rel=1e-12)
    # The same mass split into 8 particles has twice the area.
    assert law.area(8.0, m) == pytest.approx(2.0 * law.area(1.0, m), rel=1e-12)


def test_rate_sign_and_zeros():
    law = _brucite(k_p25=1e-9, e_p=50000.0)
    args = dict(a_h=1e-8, n=1e12, m=1e-4, temp_k=_T25)
    assert law.rate(omega=0.5, **args) > 0.0  # dissolution
    assert law.rate(omega=3.0, **args) < 0.0  # precipitation
    assert law.rate(omega=1.0, **args) == 0.0
    assert law.rate(omega=3.0, a_h=1e-8, n=1e12, m=0.0, temp_k=_T25) == 0.0  # no solid, no area


def test_precipitation_is_second_order_in_omega_minus_one():
    law = _brucite(k_p25=1e-9, e_p=50000.0)
    args = dict(a_h=1e-8, n=1e12, m=1e-4, temp_k=_T25)
    assert law.rate(omega=5.0, **args) == pytest.approx(4.0 * law.rate(omega=3.0, **args), rel=1e-12)


def test_dissolution_combines_acid_and_neutral_terms():
    law = _brucite()
    a_h, n, m = 1e-8, 1e12, 1e-4
    expected = (law.k_a25 * a_h**0.5 + law.k_n25) * law.area(n, m) * (1.0 - 0.25)
    assert law.rate(omega=0.25, a_h=a_h, n=n, m=m, temp_k=_T25) == pytest.approx(expected, rel=1e-12)


def test_arrhenius_temperature_dependence():
    law = _brucite()
    args = dict(omega=0.5, a_h=0.0, n=1e12, m=1e-4)  # neutral term only
    ratio = law.rate(temp_k=308.15, **args) / law.rate(temp_k=_T25, **args)
    assert ratio == pytest.approx(math.exp(-42000.0 / 8.314462618 * (1 / 308.15 - 1 / _T25)), rel=1e-12)


def test_unknown_parameters_must_be_supplied():
    law = rate_law("Brucite")
    with pytest.raises(ValueError, match="roughness"):
        law.rate(omega=0.5, a_h=1e-8, n=1e12, m=1e-4, temp_k=_T25)
    with pytest.raises(ValueError, match="k_p25"):
        _brucite().rate(omega=2.0, a_h=1e-8, n=1e12, m=1e-4, temp_k=_T25)
    with pytest.raises(ValueError, match="tabulated minerals"):
        rate_law("Gypsum")


def test_particle_mass_is_a_sphere():
    law = _brucite()
    radius = 1e-6
    assert law.particle_mass(radius) == pytest.approx(
        4 / 3 * math.pi * radius**3 * 2.39e6 / law.molar_mass, rel=1e-12)
    assert law.area(1.0, law.particle_mass(radius)) == pytest.approx(4 * math.pi * radius**2, rel=1e-9)


_ARAGONITE_KINETICS = dict(roughness=1.0, k_p25=1e-6, e_p=0.0, n_p=2.0, k_a25=0.0, e_a=0.0, acid_order=0.5,
                           k_n25=0.0, e_n=0.0, omega_c=29.0, steepness=200.0, tau_ref=3600.0,
                           n_seed=1e10, r_seed=1e-7, loss=0.1)


def test_mineral_kinetics_builds_rate_law_nucleation_and_loss():
    mk = mineral_kinetics("Aragonite", **_ARAGONITE_KINETICS)
    assert mk.rate_law.k_p25 == 1e-6 and mk.rate_law.molar_mass == pytest.approx(100.0869)
    assert mk.nucleation.omega_c == 29.0 and mk.nucleation.tau_ref == 3600.0
    assert mk.loss == 0.1


def test_mineral_kinetics_refuses_blank_nucleation_values():
    partial = {k: v for k, v in _ARAGONITE_KINETICS.items() if k not in ("omega_c", "loss")}
    with pytest.raises(ValueError, match="omega_c, loss unknown"):
        mineral_kinetics("Calcite", **partial)


def test_aragonite_defaults_are_the_ringham_tuned_values_and_can_be_overridden():
    """The waiting-time onset and growth tuned in examples/ringham2024 (its `ARAGONITE`)."""
    mk = mineral_kinetics("Aragonite")
    nuc = mk.nucleation
    assert (nuc.omega_c, nuc.steepness, nuc.tau_ref, nuc.n_seed, nuc.r_seed) == (29.0, 1000.0, 3600.0, 1e10, 1e-7)
    assert (mk.rate_law.k_p25, mk.rate_law.n_p, mk.rate_law.roughness, mk.loss) == (4.93e-9, 2.0, 1.0, 0.0)
    assert "TUNED" in mk.rate_law.source and "Ringham" in mk.rate_law.source
    retuned = mineral_kinetics("Aragonite", omega_c=25.0)
    assert retuned.nucleation.omega_c == 25.0 and retuned.rate_law.k_p25 == mk.rate_law.k_p25
    with pytest.raises(ValueError, match="k_a25"):  # its dissolution is still unknown
        mk.rate_law.rate(omega=0.5, a_h=1e-8, n=1e10, m=1e-6, temp_k=_T25)
