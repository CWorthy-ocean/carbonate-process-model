"""Behavioural checks of each process on its own (not scientific tuning).

Sinking, dissolution, growth, fragmentation, aggregation and nucleation each
move N and M in the expected direction; thresholds and non-negativity hold.
"""

import math

import numpy as np

from particle_setup import make_column, physics_off
from carbonate_process_model.particles.types import State, Tendency
from carbonate_process_model.particles.solver import builtin_omega_drdt, default_params, alloc_state, solve_column
from carbonate_process_model.particles.processes import settling_velocity, breakup_frequency, radius_tendency, nucleation_rate
from carbonate_process_model.particles.chemistry import brucite_omega_seawater
from carbonate_process_model.particles.minerals import NUC_CNT
from carbonate_process_model.particles.seawater import fluid_from_ts

T_BOX = 25.0
PH_UNDER, PH_OVER = 8.1, 11.0


def box(ph, n_layers=1):
    """A 10 m box (or column of n_layers) at 25 C, 6 bins over 1-50 um."""
    return make_column(ph, n_layers=n_layers, temp_c=T_BOX)


def mean_radius(b, s, k):
    """Number-weighted mean radius in layer k (0-based)."""
    num = 0.0
    den = 0.0
    for j in range(b.n_bins):
        num = num + float(s.N[k, j]) * float(b.r[j])
        den = den + float(s.N[k, j])
    return num / den if den > 0.0 else 0.0


def assert_nonneg(s):
    assert np.all(s.N >= 0.0), 'N non-negative'
    assert np.all(s.M >= 0.0), 'M non-negative'
    if s.nr is not None:
        assert np.all(s.nr >= 0.0), 'n(r) non-negative'


def test_larger_particles_sink_faster():
    """Larger particles sink faster; surface skewed small."""
    nz = 8
    _, grid, env, bins = box(PH_UNDER, n_layers=nz)
    nb = bins.n_bins
    params = default_params()
    physics_off(params)
    tmp = default_params()
    params.cw = tmp.cw
    params.rho_p = tmp.rho_p
    params.rho_w = tmp.rho_w
    params.n_steps = 10
    params.dt = 3600.0
    state, tend = State(), Tendency()

    solve_column(params, grid, env, bins, state, tend)
    ws_lo = settling_velocity(params, bins.r[0])
    ws_hi = settling_velocity(params, bins.r[nb - 1])
    assert ws_hi > ws_lo, 'ws increases with r'
    mean_top = mean_radius(bins, state, 0)
    mean_bot = mean_radius(bins, state, nz - 1)
    assert mean_top < mean_bot, 'mean r smaller at surface than at depth'
    assert_nonneg(state)


def test_dissolution_loses_mass():
    """Dissolution (Omega<1): mass loss; larger |dm/dt|."""
    _, grid, env, bins = box(PH_UNDER)
    nb = bins.n_bins
    params = default_params()
    physics_off(params)
    tmp = default_params()
    params.k_diss = tmp.k_diss
    params.vm = tmp.vm
    params.allow_growth = True
    params.n_steps = 5
    params.dt = 3600.0
    state, tend = State(), Tendency()

    solve_column(params, grid, env, bins, state, tend)
    M0 = np.sum(state.M)
    N_large0 = state.N[0, nb - 1]
    solve_column(params, grid, env, bins, state, tend)
    M1 = np.sum(state.M)
    assert M1 < M0, 'column particulate M decreases'
    # Smallest particles can shrink out of the resolved range, so mean r is not
    # a reliable diagnostic; require the largest bin to lose number.
    assert state.N[0, nb - 1] < N_large0, 'largest-bin N decreases under dissolution'
    omega = builtin_omega_drdt(params, env)[0][0]
    drdt = radius_tendency(params, omega)
    assert drdt < 0.0, 'dr/dt < 0 when undersaturated'
    r1, rn = float(bins.r[0]), float(bins.r[nb - 1])
    dmdt_lo = abs(params.cm * params.alpha * r1 ** (params.alpha - 1.0) * drdt)
    dmdt_hi = abs(params.cm * params.alpha * rn ** (params.alpha - 1.0) * drdt)
    assert dmdt_hi > dmdt_lo, 'larger particles lose mass faster per particle'
    assert_nonneg(state)


def test_accretion_gains_mass():
    """Accretion (Omega>1): mass gain; larger dm/dt."""
    _, grid, env, bins = box(PH_OVER)
    nb = bins.n_bins
    params = default_params()
    physics_off(params)
    tmp = default_params()
    params.k_diss = tmp.k_diss
    params.vm = tmp.vm
    params.allow_growth = True
    params.J0_nuc = 0.0
    params.n_steps = 5
    params.dt = 3600.0
    state, tend = State(), Tendency()

    solve_column(params, grid, env, bins, state, tend)
    M0 = np.sum(state.M)
    solve_column(params, grid, env, bins, state, tend)
    M1 = np.sum(state.M)
    assert M1 > M0, 'column particulate M increases'
    omega = builtin_omega_drdt(params, env)[0][0]
    drdt = radius_tendency(params, omega)
    assert drdt > 0.0, 'dr/dt > 0 when supersaturated'
    assert omega > 1.0, 'Omega>1 at high pH'
    r1, rn = float(bins.r[0]), float(bins.r[nb - 1])
    dmdt_lo = params.cm * params.alpha * r1 ** (params.alpha - 1.0) * drdt
    dmdt_hi = params.cm * params.alpha * rn ** (params.alpha - 1.0) * drdt
    assert dmdt_hi > dmdt_lo, 'larger particles gain mass faster per particle'
    assert_nonneg(state)


def test_fragmentation_limits_large_particles():
    """Fragmentation size dependence; limits large particles."""
    _, grid, env, bins = box(PH_UNDER)
    nb = bins.n_bins
    params = default_params()
    physics_off(params)
    params.n_steps = 1
    params.dt = 3600.0
    state, tend = State(), Tendency()

    # Cold start with no physics, then enable fragmentation
    solve_column(params, grid, env, bins, state, tend)
    N_large0 = state.N[0, nb - 1]
    mean_top = mean_radius(bins, state, 0)

    params.b0_frag = 1.0e-2
    params.n_steps = 10
    b_lo = breakup_frequency(params, bins.r[0])
    b_hi = breakup_frequency(params, bins.r[nb - 1])
    assert b_hi > b_lo, 'breakup frequency increases with r'

    solve_column(params, grid, env, bins, state, tend)
    N_large1 = state.N[0, nb - 1]
    assert N_large1 < N_large0, 'large-bin N decreases under fragmentation'
    assert mean_radius(bins, state, 0) < mean_top, \
        'number-weighted mean r decreases under fragmentation'

    # Control without fragmentation, same length of run from a cold start
    params = default_params()
    physics_off(params)
    params.n_steps = 11
    state, tend = State(), Tendency()
    solve_column(params, grid, env, bins, state, tend)
    assert N_large1 < state.N[0, nb - 1], 'fragmentation limits large particles vs a control without it'
    assert_nonneg(state)


def test_aggregation_opposes_fragmentation():
    """Aggregation opposes fragmentation."""
    _, grid, env, bins = box(PH_UNDER)

    def mean_r_after(b0_frag, alpha_stick):
        params = default_params()
        physics_off(params)
        params.n0_init = 1.0e9
        params.b0_frag = b0_frag
        params.alpha_stick = alpha_stick
        params.n_steps = 20
        params.dt = 3600.0
        state = State()
        solve_column(params, grid, env, bins, state, Tendency())
        return mean_radius(bins, state, 0), state

    mean_F, _ = mean_r_after(5.0e-3, 0.0)
    mean_C, _ = mean_r_after(0.0, 1.0)
    assert mean_C > mean_F, 'aggregation mean r > fragmentation mean r'
    mean_both, state = mean_r_after(5.0e-3, 1.0)
    assert mean_both > mean_F and mean_both < mean_C, \
        'combined mean r lies between pure F and pure C'
    assert_nonneg(state)


def test_nucleation_forms_small_particles():
    """Nucleation forms small particles from empty state."""
    _, grid, env, bins = box(PH_OVER)
    nb = bins.n_bins
    params = default_params()
    physics_off(params)
    params.J0_nuc = 1.0e4
    params.n_steps = 5
    params.dt = 3600.0
    state, tend = State(), Tendency()
    alloc_state(state, grid.n_layers, bins.n_bins)
    solve_column(params, grid, env, bins, state, tend)
    assert np.sum(state.N[0, :]) > 0.0, 'particles appear from empty IC'
    assert state.N[0, 0] > 0.0, 'nucleation fills smallest bin'
    assert state.N[0, nb - 1] == 0.0, 'no spontaneous large particles'
    assert_nonneg(state)


def test_null_step_changes_nothing():
    """Null step: all physics off leaves N,M unchanged."""
    _, grid, env, bins = box(PH_UNDER)
    params = default_params()
    physics_off(params)
    params.n_steps = 5
    state, tend = State(), Tendency()
    solve_column(params, grid, env, bins, state, tend)
    N_snap = state.N.copy()
    M_snap = state.M.copy()
    solve_column(params, grid, env, bins, state, tend)
    assert np.max(np.abs(state.N - N_snap)) <= 1.0e-6 * max(1.0, np.max(N_snap)), \
        'N unchanged when physics off'
    assert np.max(np.abs(state.M - M_snap)) <= 1.0e-6 * max(1.0, np.max(M_snap)), \
        'M unchanged when physics off'


def test_thresholds():
    """Thresholds: J=0 for Omega<=1; dr/dt=0 at Omega=1."""
    params = default_params()
    assert abs(nucleation_rate(params, 0.5)) <= 1.0e-30, 'J=0 when Omega<1'
    assert abs(nucleation_rate(params, 1.0)) <= 1.0e-30, 'J=0 when Omega=1'
    assert abs(radius_tendency(params, 1.0)) <= 1.0e-30, 'dr/dt=0 at Omega=1'
    assert nucleation_rate(params, 2.0) > 0.0, 'power J>0 when Omega>1'
    # CNT-like law: negligible at mild Omega, much larger near Omega~10 (OAE guidance)
    params.nuc_law = NUC_CNT
    params.J0_nuc = 1.0e6
    params.B_cnt = 20.0
    assert abs(nucleation_rate(params, 1.0)) <= 1.0e-30, 'CNT J=0 at Omega=1'
    assert nucleation_rate(params, 3.0) < 1.0, 'CNT J tiny at Omega=3'
    assert nucleation_rate(params, 10.0) > 1.0e3, 'CNT J large at Omega=10'
    assert nucleation_rate(params, 10.0) > 1.0e4 * nucleation_rate(params, 3.0), 'CNT J(10)>>J(3)'
    # Omega ~ OH^2 ~ 10^(2 pH): the pH where brucite is exactly saturated
    om_ref = brucite_omega_seawater(53.0, 15.0, 35.0, 8.1)
    ph_eq = 8.1 - 0.5 * math.log10(om_ref)
    assert abs(brucite_omega_seawater(53.0, 15.0, 35.0, ph_eq) - 1.0) <= 1.0e-6, \
        'constructed pH yields Omega≈1'


def test_fragmentation_adds_number_aggregation_removes_it():
    """Fragmentation increases N; aggregation decreases N and roughly conserves M."""
    _, grid, env, bins = box(PH_UNDER)
    params = default_params()
    physics_off(params)
    params.n_steps = 1
    state, tend = State(), Tendency()
    solve_column(params, grid, env, bins, state, tend)
    N0 = np.sum(state.N)
    M0 = np.sum(state.M)
    params.b0_frag = 1.0e-2
    params.n_steps = 5
    solve_column(params, grid, env, bins, state, tend)
    N1 = np.sum(state.N)
    M1 = np.sum(state.M)
    assert N1 > N0, 'fragmentation increases number'
    # Require that breakup does not create mass.
    assert M1 <= M0 * 1.01, 'fragmentation does not create mass'

    params = default_params()
    physics_off(params)
    params.alpha_stick = 1.0
    params.n0_init = 1.0e9
    params.n_steps = 10
    state, tend = State(), Tendency()
    solve_column(params, grid, env, bins, state, tend)
    N0 = np.sum(state.N)
    M0 = np.sum(state.M)
    solve_column(params, grid, env, bins, state, tend)
    N1 = np.sum(state.N)
    M1 = np.sum(state.M)
    assert N1 < N0, 'aggregation decreases number'
    assert abs(M1 - M0) <= 0.35 * max(M0, 1.0e-30), 'aggregation roughly conserves mass'


def test_default_physics_stays_non_negative():
    """Non-negativity after mixed default physics."""
    params, grid, env, bins = box(PH_UNDER)
    params.n_steps = 5
    state = State()
    solve_column(params, grid, env, bins, state, Tendency())
    assert_nonneg(state)


def test_sinking_number_budget():
    """Sinking number budget: column N lost ≈ bottom flux."""
    nz = 5
    _, grid, env, bins = box(PH_UNDER, n_layers=nz)
    nb = bins.n_bins
    params = default_params()
    physics_off(params)
    tmp = default_params()
    params.cw = tmp.cw
    params.rho_p = tmp.rho_p
    params.rho_w = tmp.rho_w
    params.n_steps = 1
    params.dt = 600.0
    state, tend = State(), Tendency()

    solve_column(params, grid, env, bins, state, tend)
    colN0 = 0.0
    for k in range(nz):
        colN0 = colN0 + np.sum(state.N[k, :]) * float(grid.dz[k])
    bottom = fluid_from_ts(env.temp_c[-1], env.salt[-1])  # the bottom layer's water
    leave = 0.0
    for i in range(nb):
        leave = leave + float(state.nr[nz - 1, i]) * settling_velocity(params, bins.r[i], bottom) * \
            float(bins.r_hi[i] - bins.r_lo[i])
    solve_column(params, grid, env, bins, state, tend)
    colN1 = 0.0
    for k in range(nz):
        colN1 = colN1 + np.sum(state.N[k, :]) * float(grid.dz[k])
    dt_tot = params.dt
    assert colN1 < colN0, 'column-integrated N decreases with open bottom'
    assert abs((colN0 - colN1) - leave * dt_tot) <= 0.25 * max(leave * dt_tot, 1.0), \
        'Delta column N ≈ bottom number flux * dt'


def test_undersaturated_empty_column_stays_empty():
    """Undersaturated empty IC stays empty."""
    _, grid, env, bins = box(PH_UNDER)
    params = default_params()
    physics_off(params)
    params.J0_nuc = 1.0e4
    params.n_steps = 5
    state = State()
    alloc_state(state, grid.n_layers, bins.n_bins)
    solve_column(params, grid, env, bins, state, Tendency())
    assert np.sum(state.N) == 0.0, 'empty stays empty when Omega<1'
    assert np.sum(state.M) == 0.0, 'no mass created when Omega<1'
