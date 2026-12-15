"""Shared setup for the tests: switching physics off and building columns.

Test modules import these helpers directly (`from conftest import ...`);
tests/ is on the pytest pythonpath.
"""

import numpy as np

from carbonate_process_model.particles.solver import default_params, init_bins, setup_env, setup_uniform_grid
from carbonate_process_model.particles.types import Bins, Env, Grid

MG = 53.0  # mol/m^3, seawater Mg
SALT = 35.0


def physics_off(p):
    """Switch off sinking, dissolution/growth, fragmentation, aggregation, nucleation."""
    p.cw = 0.0
    p.k_diss = 0.0
    p.b0_frag = 0.0
    p.alpha_stick = 0.0
    p.J0_nuc = 0.0


def make_column(ph, n_layers=1, dz=10.0, n_bins=6, temp_c=15.0, r_min=1.0, r_max=50.0):
    """(params, grid, env, bins) for a uniform column of Mg-53 seawater.

    ph is a scalar or one value per layer; default params; bins log-spaced
    over [r_min, r_max] um.
    """
    grid, env, bins = Grid(), Env(), Bins()
    init_bins(bins, r_min, r_max, n_bins)
    setup_uniform_grid(grid, n_layers, dz)
    params = default_params()
    phs = np.atleast_1d(np.asarray(ph, dtype=np.float64)) * np.ones(n_layers)
    setup_env(env, n_layers, [MG] * n_layers, [temp_c] * n_layers,
              [SALT] * n_layers, phs)
    return params, grid, env, bins
