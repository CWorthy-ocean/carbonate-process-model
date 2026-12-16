"""The engine with every process on: sinking, dissolution and growth, fragmentation,
aggregation and nucleation each act when they should."""

import numpy as np

from particle_setup import OMEGA_OVER, OMEGA_UNDER, make_column, run_column
from carbonate_process_model.particles.types import State, Tendency


def test_undersaturated_then_supersaturated():
    params, grid, water, bins = make_column(OMEGA_UNDER, n_layers=10, n_bins=4, temp_c=25.0)
    params.n_steps = 5
    state, tend = State(), Tendency()

    budget = run_column(params, grid, water, bins, state, tend)
    assert np.all(state.N >= 0.0) and np.all(state.M >= 0.0)
    assert np.all(budget.dissolved_M > 0.0)
    assert np.all(budget.nucleated_M == 0.0)
    assert budget.export_M > 0.0
    for name in ("dM_vert", "dM_frag", "dM_agg"):
        assert np.max(np.abs(getattr(tend, name))) > 0.0, name

    water.omega[:] = OMEGA_OVER
    budget = run_column(params, grid, water, bins, state, tend)
    assert np.all(budget.dissolved_M < 0.0), "growth takes mass from solution"
    assert np.all(budget.nucleated_M > 0.0)
