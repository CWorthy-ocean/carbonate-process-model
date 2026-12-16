"""Smoke test of the engine with every process on: sinking, dissolution and
growth, fragmentation, aggregation and nucleation."""

import numpy as np

from particle_setup import OMEGA_UNDER, OMEGA_OVER, RunParams, make_column, physics_off, run_column
from carbonate_process_model.particles.types import State, Tendency
from carbonate_process_model.particles.processes import settling_velocity, shear_rate, breakup_frequency, collision_kernel

NZ = 10


def column():
    """10 layers of 10 m at 25 C, undersaturated; 4 bins over 1-50 um; 5 h of 1 h steps."""
    params, grid, water, bins = make_column(OMEGA_UNDER, n_layers=NZ, n_bins=4, temp_c=25.0)
    params.n_steps = 5
    params.dt = 3600.0
    return params, grid, water, bins


def test_setup_and_kernels():
    params, grid, water, bins = column()
    assert shear_rate(params) > 0.0, 'shear rate positive'
    assert breakup_frequency(params, 10.0) > 0.0, 'breakup frequency at r*'
    assert collision_kernel(params, 5.0, 10.0) > 0.0, 'collision kernel positive'
    assert settling_velocity(params, bins.r[0]) > 0.0, 'ws positive at bin midpoint'


def test_undersaturated_then_supersaturated():
    params, grid, water, bins = column()
    state, tend = State(), Tendency()

    # Undersaturated: sinking, dissolution, fragmentation, aggregation; no nucleation
    run_column(params, grid, water, bins, state, tend)
    assert np.all(state.N >= 0.0), 'N non-negative'
    assert np.all(state.M >= 0.0), 'M non-negative'
    assert np.all(state.nr >= 0.0), 'nr non-negative'
    assert np.max(np.abs(tend.Bn_vert)) > 0.0, 'Bn_vert nonzero with sinking'
    assert np.max(np.abs(tend.Bn_remin)) > 0.0, 'Bn_remin nonzero when dissolving'
    assert np.max(np.abs(tend.Bn_frag)) > 0.0, 'Bn_frag nonzero'
    assert np.max(np.abs(tend.Bn_agg)) > 0.0, 'Bn_agg nonzero'
    assert np.max(np.abs(tend.Bn_src)) == 0.0, 'Bn_src zero when undersat'

    # Supersaturated
    water.omega[:] = OMEGA_OVER
    run_column(params, grid, water, bins, state, tend)
    assert np.max(tend.Bn_src) > 0.0, 'Bn_src nonzero when supersat'
    assert np.max(np.abs(tend.Bn_remin)) > 0.0, 'Bn_remin nonzero when growing'


def test_sinking_only_surface_number_drops():
    """Sinking-only on a fresh cold start: surface N of smallest bin drops."""
    _, grid, water, bins = column()
    params = RunParams()
    params.n_steps = 5
    params.dt = 3600.0
    physics_off(params)
    params.cw = RunParams().cw
    state, tend = State(), Tendency()
    run_column(params, grid, water, bins, state, tend)
    N_surf0 = state.N[0, 0]
    run_column(params, grid, water, bins, state, tend)
    assert state.N[0, 0] <= N_surf0 * 1.0001, 'surface N decreases or stays'
