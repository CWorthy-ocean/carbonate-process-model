"""Mass conservation and budget closure.

These are the guarantees a chemistry host relies on: every gram that leaves
the particle pool is reported as dissolved or exported, and every gram that
enters it is reported as grown or nucleated.
"""

import math

import numpy as np
import pytest

from particle_setup import make_column, physics_off
from carbonate_process_model.particles import constants as C
from carbonate_process_model.particles.seawater import fluid_from_ts
from carbonate_process_model.particles.solver import builtin_omega_drdt, cfl_substeps, alloc_state, default_params, solve_column
from carbonate_process_model.particles.processes import dissolution_rate, radius_tendency
from carbonate_process_model.particles.spectrum import init_state_from_spectrum
from carbonate_process_model.particles.types import Budget, State, Tendency

PH_UNDER = 8.1  # brucite Omega ~ 0.001 at Mg 53 mol/m^3, 15 C, S 35
PH_OVER = 10.0  # Omega ~ 6


def run(params, grid, env, bins, state=None):
    state = state or State()
    tend, budget = Tendency(), Budget()
    if state.N is None:
        alloc_state(state, grid.n_layers, bins.n_bins)
        init_state_from_spectrum(params, bins, state)
    M0 = state.M.sum(axis=1).copy()
    solve_column(params, grid, env, bins, state, tend, budget)
    assert np.all(state.N >= 0.0) and np.all(state.M >= 0.0)
    return state, budget, M0


def assert_mass_closes(grid, state, budget, M0, rtol=1e-10):
    """Column mass change = nucleated - dissolved + clipped - exported.

    The tolerance is relative to the largest mass involved, since growth can
    raise the column mass by orders of magnitude.
    """
    dz = grid.dz
    lhs = float(((state.M.sum(axis=1) - M0) * dz).sum())
    rhs = float(((budget.nucleated_M - budget.dissolved_M + budget.clipped_M) * dz).sum()
                - budget.export_M)
    scale = max(float((M0 * dz).sum()), float((state.M.sum(axis=1) * dz).sum()),
                float((np.abs(budget.dissolved_M) * dz).sum()), budget.export_M)
    assert abs(lhs - rhs) <= rtol * scale, (lhs, rhs, scale)


def assert_means_in_bins(params, bins, state, top_extra=0.0):
    """Every occupied bin's mean particle radius lies inside the bin.

    The largest bin keeps particles that grow past r_max, so its limit is
    r_max + top_extra (the most any particle can have grown).
    """
    occ = (state.N > 1e-30) & (state.M > 0.0)
    with np.errstate(all="ignore"):
        r_mean = ((state.M / state.N) / params.cm) ** (1.0 / params.alpha)
    hi = np.broadcast_to(bins.r_hi, state.N.shape).copy()
    hi[:, -1] += top_extra
    lo = np.broadcast_to(bins.r_lo, state.N.shape)
    out = occ & ((r_mean < lo * (1 - 1e-9)) | (r_mean > hi * (1 + 1e-9)))
    assert not out.any(), (np.argwhere(out), r_mean[out])


# --------------------------------------------------------------- mass law

def test_geometric_mass_matches_surface_rate():
    """Mass lost per particle from dr/dt equals rate x area x molar mass."""
    params = default_params()
    assert params.cm == pytest.approx(4.0 / 3.0 * math.pi * 2.30e-12, rel=1e-12)
    omega = 0.3
    r_um = 7.0
    drdt = radius_tendency(params, omega)  # um/s
    dmdt = params.cm * 3.0 * r_um ** 2 * drdt  # g/s per particle
    area = 4.0 * math.pi * (r_um * 1e-6) ** 2  # m^2
    expected = -dissolution_rate(params, omega) * area * C.mw_brucite * 1e3  # g/s
    assert dmdt == pytest.approx(expected, rel=1e-12)


# --------------------------------------------------------- single processes

@pytest.mark.parametrize("process", ["frag", "agg"])
def test_internal_processes_conserve_mass(process):
    params, grid, env, bins = make_column(PH_UNDER)
    physics_off(params)
    if process == "frag":
        params.b0_frag = 1.0
    else:
        params.alpha_stick = 1.0
        params.eps_turb = 1e-4
        params.n0_init = 1e9  # dense enough to aggregate within a day
    params.dt, params.n_steps = 3600.0, 24
    state = State()
    alloc_state(state, 1, bins.n_bins)
    init_state_from_spectrum(params, bins, state)
    M_bins0 = state.M.copy()
    state, budget, M0 = run(params, grid, env, bins, state)
    # Exact apart from the reported clipping of near-empty bins, which is tiny.
    np.testing.assert_allclose(state.M.sum(axis=1), M0 + budget.clipped_M, rtol=1e-12)
    assert budget.clipped_M.sum() <= 1e-10 * M0.sum()
    # The process must actually have moved mass between bins.
    assert np.abs(state.M - M_bins0).max() > 1e-3 * M0.sum()


def test_complete_dissolution_returns_all_mass():
    """Particles dissolving through r_min hand their mass to the solution."""
    params, grid, env, bins = make_column(PH_UNDER)
    physics_off(params)
    params.k_diss = 1e-5  # dr/dt ~ -0.9 um/h: a 50 um particle lasts ~2.3 days
    params.dt, params.n_steps = 3600.0, 24 * 10
    state, budget, M0 = run(params, grid, env, bins)
    assert state.M.sum() < 1e-6 * M0.sum()
    np.testing.assert_allclose(budget.dissolved_M + state.M.sum(axis=1), M0, rtol=1e-10)
    assert budget.dissolved_N[0] > 0.0


@pytest.mark.parametrize("k_diss", [1e-8, 1e-7])
def test_growth_is_physically_bounded(k_diss):
    """Growth moves particles up the bins and keeps them in the top bin, and the
    mass gained is no more than every particle growing by (dr/dt) T.

    Regression: an earlier scheme let a bin's mean size drift out of the bin
    and its mass grow without limit (k_diss = 1e-7 reached 1e29 g/m^3).
    """
    params, grid, env, bins = make_column(PH_OVER)
    physics_off(params)
    params.k_diss = k_diss
    hours = 72
    params.dt, params.n_steps = 3600.0, hours
    state = State()
    alloc_state(state, 1, bins.n_bins)
    init_state_from_spectrum(params, bins, state)
    N0 = state.N.copy()
    grown = float(radius_tendency(params, builtin_omega_drdt(params, env)[0][0])) * hours * 3600.0
    M_max = float((N0 * params.cm * (bins.r_hi[None, :] + grown) ** 3).sum())
    state, budget, M0 = run(params, grid, env, bins, state)
    assert state.N.sum() == pytest.approx(N0.sum(), rel=1e-12)
    assert M0.sum() < state.M.sum() <= M_max
    assert state.N[0, -1] > N0[0, -1]  # particles reached the top bin and stayed
    assert budget.dissolved_M[0] < 0.0  # growth draws on the solution
    assert_mass_closes(grid, state, budget, M0)
    assert_means_in_bins(params, bins, state, top_extra=grown)


# ----------------------------------------------------------- full physics

@pytest.mark.parametrize("ph", [PH_UNDER, PH_OVER])
@pytest.mark.parametrize("n_layers", [1, 6])
def test_full_physics_budget_closes(ph, n_layers):
    params, grid, env, bins = make_column(ph, n_layers=n_layers)
    params.dt, params.n_steps = 3600.0, 12
    params.k_diss = 1e-7
    params.b0_frag = 1e-2
    params.alpha_stick = 0.5
    state, budget, M0 = run(params, grid, env, bins)
    assert_mass_closes(grid, state, budget, M0)
    assert budget.export_M > 0.0
    if ph == PH_OVER:
        assert budget.nucleated_M.sum() > 0.0


@pytest.mark.parametrize("k_diss", [1e-8, 1e-5])
def test_dissolution_with_mixing_processes_is_robust(k_diss):
    """Dissolution alongside fragmentation and aggregation on 20 narrow bins.

    Regression: an earlier scheme let a bin's mean size fall below the bin,
    after which step-halving could not converge (ParticleError STEP at hour 59).
    """
    params, grid, env, bins = make_column(PH_UNDER, n_layers=5, n_bins=20)
    params.k_diss = k_diss
    params.b0_frag = 1e-2
    params.alpha_stick = 0.5
    params.dt, params.n_steps = 3600.0, 72
    state, budget, M0 = run(params, grid, env, bins)
    assert_mass_closes(grid, state, budget, M0)
    assert_means_in_bins(params, bins, state)
    assert budget.dissolved_M.sum() > 0.0


def test_hourly_step_is_substepped_for_sinking():
    """dt = 3600 s on 10 m layers exceeds the sinking CFL for the largest bins."""
    params, grid, env, bins = make_column(PH_UNDER, n_layers=4)
    drdt = builtin_omega_drdt(params, env)[1]
    fluid = fluid_from_ts(env.temp_c, env.salt)
    assert cfl_substeps(params, grid, bins, 3600.0, drdt, fluid) > 1
    params.dt, params.n_steps = 3600.0, 6
    state, budget, M0 = run(params, grid, env, bins)
    assert budget.n_substeps >= 6 * cfl_substeps(params, grid, bins, 3600.0, drdt, fluid)
    assert_mass_closes(grid, state, budget, M0)


def test_single_layer_sinking_is_export():
    """In a one-layer (0-D) box, everything that sinks out is reported as export."""
    params, grid, env, bins = make_column(PH_UNDER)
    physics_off(params)
    params.cw = default_params().cw
    params.dt, params.n_steps = 600.0, 36
    state, budget, M0 = run(params, grid, env, bins)
    assert budget.export_M == pytest.approx((M0.sum() - state.M.sum()) * grid.dz[0], rel=1e-10)


def test_omega_helper_consistency():
    """Sanity: the chosen pH values straddle saturation."""
    params, grid, env, bins = make_column([PH_UNDER, PH_OVER], n_layers=2)
    om = builtin_omega_drdt(params, env)[0]
    assert om[0] < 1.0 < om[1]
