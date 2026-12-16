"""Point functions: the spectrum fit (spectrum.py, Eqs. 5-7), Stokes settling and the nucleation rate."""

import pytest

from particle_setup import spectrum_nm
from carbonate_process_model.particles.processes import nucleation_rate, settling_velocity
from carbonate_process_model.particles import Params
from carbonate_process_model.particles.spectrum import n0_beta_from_nm_array


def test_spectrum_round_trip():
    params = Params()
    N, M = spectrum_nm(params, 2.0, 10.0, n0=2.5e6, beta=3.5)
    assert N > 0.0 and M > 0.0
    n0, beta, ok = n0_beta_from_nm_array(params, 2.0, 10.0, N, M)
    assert ok
    assert float(beta) == pytest.approx(3.5, abs=1.0e-4)
    assert float(n0) == pytest.approx(2.5e6, rel=1.0e-3)


def test_no_spectrum_fits_mass_without_particles():
    *_, ok = n0_beta_from_nm_array(Params(), 2.0, 10.0, 0.0, 1.0)
    assert not ok


def test_stokes_settling():
    """Moras et al.: 1 um radius brucite (2.3 g/cm^3) sinks at ~1 cm/h in water of 1e-3 Pa s."""
    params = Params(rho_p=2300.0)
    ws = settling_velocity(params, 1.0, 1025.8, 1.0e-3)
    assert ws * 100.0 * 3600.0 == pytest.approx(1.0, abs=0.02)
    assert settling_velocity(params, 10.0, 1025.8, 1.0e-3) / ws == pytest.approx(100.0), 'ws scales as r^2'


def test_nucleation_needs_supersaturation():
    params = Params()
    assert nucleation_rate(params, 0.5) == 0.0
    assert nucleation_rate(params, 5.0) > 0.0
