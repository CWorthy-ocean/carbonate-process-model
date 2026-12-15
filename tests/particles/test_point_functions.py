"""Point functions: the spectrum transforms (Eqs. 5-7), Stokes settling,
seawater chemistry, and the dissolution, growth and nucleation rates."""

from carbonate_process_model.particles.solver import default_params
from carbonate_process_model.particles.chemistry import brucite_omega_seawater, kw_seawater, hydroxide_from_ph
from carbonate_process_model.particles.spectrum import (nm_from_n0_beta, n0_beta_from_nm, spectrum_n,
                                  particle_mass, integrate_N, integrate_M)
from carbonate_process_model.particles.processes import settling_velocity, dissolution_rate, radius_tendency, nucleation_rate


def spectrum_params():
    params = default_params()
    params.alpha = 3.0
    params.cm = 1.0e-12
    params.r0 = 1.0
    return params


def test_spectrum_round_trip():
    params = spectrum_params()
    n0 = 2.5e6
    beta = 3.5
    N, M = nm_from_n0_beta(params, 2.0, 10.0, n0, beta)
    assert N > 0.0, 'N positive'
    assert M > 0.0, 'M positive'

    n0b, betab = n0_beta_from_nm(params, 2.0, 10.0, N, M)  # raises ParticleError if the inversion fails
    assert abs(betab - beta) <= 1.0e-4, 'beta round-trip'
    assert abs(n0b - n0) <= 1.0e-3 * n0, 'n0 round-trip'

    n_val = spectrum_n(n0, 5.0, params.r0, beta)
    assert abs(n_val - n0 * 5.0 ** (-beta)) <= 1.0e-8 * n_val, 'Eq.5 n(r)'
    assert abs(particle_mass(params.cm, 2.0, params.alpha) - params.cm * 8.0) <= 1.0e-20, \
        'm = cm r^alpha'
    assert abs(N - integrate_N(n0, beta, params.r0, 2.0, 10.0)) <= 1.0e-8 * N, \
        'integrate_N matches'
    assert abs(M - integrate_M(n0, beta, params.r0, params.cm, params.alpha, 2.0, 10.0)) <= \
        1.0e-8 * M, 'integrate_M matches'


def test_stokes_settling():
    """Moras et al.: 1 um radius brucite sinks at ~1 cm/h."""
    params = spectrum_params()
    ws = settling_velocity(params, 1.0)
    ws_cm_h = ws * 100.0 * 3600.0
    assert abs(ws_cm_h - 1.0) <= 0.02, 'Moras: ws(1 um) ~ 1 cm/h'
    assert abs(settling_velocity(params, 10.0) / ws - 100.0) <= 1.0e-6, 'ws scales as r^2'


def test_seawater_kw_and_hydroxide():
    """Seawater Kw(T,S) and OH from pH (Dickson / DOE)."""
    params = spectrum_params()
    Kw = kw_seawater(25.0, 35.0)
    assert Kw > 0.0 and Kw < 1.0e-12, 'Kw seawater in expected range'
    oh = hydroxide_from_ph(25.0, 35.0, 8.1, params.rho_w)
    assert abs(oh - 7.9493e-3) <= 5.0e-5, 'OH from pH 8.1 at 25C, S=35'


def test_undersaturated_rates():
    params = spectrum_params()
    omega = brucite_omega_seawater(53.0, 25.0, 35.0, 8.1, params.rho_w)
    assert omega < 1.0, 'pH 8.1 seawater undersaturated vs brucite'
    assert dissolution_rate(params, omega) > 0.0, 'R > 0 when Omega<1'
    assert radius_tendency(params, omega) < 0.0, 'dr/dt < 0 when dissolving'
    assert abs(dissolution_rate(params, 1.0)) <= 1.0e-30, 'R=0 at Omega=1'
    assert abs(radius_tendency(params, 1.0)) <= 1.0e-30, 'dr/dt=0 at Omega=1'
    assert abs(nucleation_rate(params, 0.5)) <= 1.0e-30, 'J=0 when Omega<1'


def test_supersaturated_rates():
    """High pH -> supersaturated: accretion and nucleation."""
    params = spectrum_params()
    omega = brucite_omega_seawater(53.0, 25.0, 35.0, 11.0, params.rho_w)
    assert omega > 1.0, 'pH 11 supersaturated'
    assert dissolution_rate(params, omega) < 0.0, 'R < 0 when growing'
    assert radius_tendency(params, omega) > 0.0, 'dr/dt > 0 when Omega>1'
    assert nucleation_rate(params, omega) > 0.0, 'J > 0 when Omega>1'
    # With allow_growth off, clamp R to dissolution-only
    params.allow_growth = False
    assert abs(dissolution_rate(params, omega)) <= 1.0e-30, 'no dissolve when Omega>1 if growth off'
