"""Errors: bad input raises ValueError saying what is wrong; a failed step raises ParticleError."""

import numpy as np
import pytest

from particle_setup import OMEGA_UNDER, make_column
from carbonate_process_model.particles import Params, ParticleError, default_params
from carbonate_process_model.particles.seawater import fluid_from_ts
from carbonate_process_model.particles.solver import advance_column, alloc_state, alloc_tendency, init_bins
from carbonate_process_model.particles.types import Bins, Budget, State, Tendency, alloc_budget


def test_params_defaults():
    assert default_params() == Params()
    p = Params()
    assert p.cw > 0.0 and p.vm > 0.0 and p.mu_w > 0.0


def test_setup_rejects_bad_input():
    with pytest.raises(ValueError, match="r_min"):
        init_bins(Bins(), 1.0, 1.0, 4)


def test_failed_step_raises():
    params, grid, _, bins = make_column(OMEGA_UNDER)
    state, tend, budget = State(), Tendency(), Budget()
    alloc_state(state, 1, bins.n_bins)
    alloc_tendency(tend, 1, bins.n_bins)
    alloc_budget(budget, 1)
    state.N[0, 0], state.M[0, 0] = 1.0, 1e-12
    with pytest.raises(ParticleError, match="not finite"):
        advance_column(params, grid, bins, state, tend, budget, 60.0, np.inf, 0.0, fluid_from_ts(15.0, 35.0))
