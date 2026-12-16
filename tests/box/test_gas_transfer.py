"""Gas-transfer velocity: each option against its published form."""

import pytest

from carbonate_process_model.box import CarbonateBoxModel
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.gas_transfer import GAS_TRANSFER_MODELS, gas_transfer_name, piston_velocity, schmidt_number

_CM_PER_H = 1.0 / 3.6e5  # m/s


def _temp_at(sc_target, sal=35.0, model=2):
    """Temperature (degC) at which CO2's Schmidt number is `sc_target`, by bisection."""
    lo, hi = 0.0, 38.0  # Sc falls with temperature
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if schmidt_number(mid, sal, model) > sc_target else (lo, mid)
    return 0.5 * (lo + hi)


def test_schmidt_number_wanninkhof_1992_seawater():
    assert schmidt_number(20.0, model=0) == pytest.approx(666.0, abs=0.1)  # W92's polynomial, CO2 at 20 degC
    assert schmidt_number(20.0, 35.0, model=2) == pytest.approx(schmidt_number(20.0, model=0))
    assert schmidt_number(20.0, 0.0, model=2) == pytest.approx(0.9 * schmidt_number(20.0, model=0))


@pytest.mark.parametrize("model, a, sc_ref", [(1, 0.31, 660.0), (2, 0.251, 660.0), (3, 0.26, 600.0)])
@pytest.mark.parametrize("wind", [1.0, 2.5, 8.0, 15.0])
def test_quadratic_laws_at_their_reference_schmidt_number(model, a, sc_ref, wind):
    """At Sc = Sc_ref the Schmidt factor is 1, so k = a U10^2 cm/h at any wind."""
    temp = _temp_at(sc_ref)
    assert piston_velocity(wind, temp, 35.0, piston_model=model) == pytest.approx(a * wind**2 * _CM_PER_H, rel=1e-9)


def test_wanninkhof_1992_has_one_schmidt_exponent():
    """W92 scales by (Sc/660)^-1/2 at every wind: no step at low wind."""
    temp = _temp_at(1000.0)
    ratio = (1000.0 / 660.0) ** -0.5
    for wind in (2.0, 2.99, 3.01, 8.0):
        assert piston_velocity(wind, temp, 35.0, piston_model="wanninkhof1992") == pytest.approx(0.31 * wind**2 * ratio * _CM_PER_H, rel=1e-9)


def test_liss_merlivat_1986():
    temp = _temp_at(600.0)
    assert piston_velocity(3.0, temp, 35.0, piston_model=9) == pytest.approx(0.17 * 3.0 * _CM_PER_H, rel=1e-9)
    assert piston_velocity(10.0, temp, 35.0, piston_model=9) == pytest.approx((2.85 * 10 - 9.65) * _CM_PER_H, rel=1e-9)
    assert piston_velocity(15.0, temp, 35.0, piston_model=9) == pytest.approx((5.9 * 15 - 49.3) * _CM_PER_H, rel=1e-9)
    # Smooth surface: (Sc/600)^-2/3 below 3.6 m/s, wavy: ^-1/2 above.
    cold = _temp_at(1200.0)
    assert piston_velocity(3.0, cold, 35.0, piston_model=9) == pytest.approx(
        0.17 * 3.0 * 2.0 ** (-2 / 3) * _CM_PER_H, rel=1e-9)
    assert piston_velocity(10.0, cold, 35.0, piston_model=9) == pytest.approx(
        (2.85 * 10 - 9.65) * 2.0**-0.5 * _CM_PER_H, rel=1e-9)


def test_wind_height_correction():
    """A wind measured above 10 m is scaled down to U10 (log profile)."""
    assert piston_velocity(8.0, 20.0, 35.0, wshgt=10.0) > piston_velocity(8.0, 20.0, 35.0, wshgt=20.0)


@pytest.mark.parametrize("kwargs", [dict(piston_model=4), dict(schmidt_model=1)])
def test_unknown_options_raise(kwargs):
    with pytest.raises(ValueError):
        piston_velocity(8.0, 20.0, 35.0, **kwargs)


def test_default_is_wanninkhof_2014():
    assert piston_velocity(7.0, 15.0, 35.0) == piston_velocity(7.0, 15.0, 35.0, piston_model="wanninkhof2014")


def test_options_are_selected_by_name_or_kei_number():
    for name, model in GAS_TRANSFER_MODELS.items():
        assert gas_transfer_name(name) == gas_transfer_name(model.kei_number) == name
        assert piston_velocity(7.0, 15.0, 35.0, piston_model=name) == piston_velocity(
            7.0, 15.0, 35.0, piston_model=model.kei_number)
    with pytest.raises(ValueError, match="wanninkhof2014"):  # the message lists the options
        gas_transfer_name("wanninkhof")


def test_a_run_records_the_gas_transfer_it_used():
    run = dict(days=1, dic0=2100.0, alk=2400.0, temp=15.0, sal=35.0, wind=7.0)
    solver = KeiCO2PythonSolver()
    assert set(CarbonateBoxModel(solver, dt=3600.0).run(**run).gas_transfer) == {"wanninkhof2014"}
    assert set(CarbonateBoxModel(solver, dt=3600.0).run(**run, piston_model="ho2011").gas_transfer) == {"ho2011"}
    tank = CarbonateBoxModel(solver, dt=3600.0, transfer_velocity=1e-5)
    assert set(tank.run(**run).gas_transfer) == {"fixed"}
