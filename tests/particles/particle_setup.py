"""Shared setup for the tests: run the engine (solver.advance_column) on one mineral.

A run starts from the same power-law spectrum in every layer and holds the
saturation state fixed. Growth and dissolution follow brucite's rate law with
one constant, `RunParams.k_diss`.
"""

from dataclasses import dataclass

import numpy as np

from carbonate_process_model.particles import RateLaw, brucite
from carbonate_process_model.particles import constants as C
from carbonate_process_model.particles.seawater import fluid_from_ts
from carbonate_process_model.particles.solver import advance_column, alloc_state, alloc_tendency, init_bins
from carbonate_process_model.particles.spectrum import _integrate_power, update_spectrum_from_nm
from carbonate_process_model.particles.types import (Bins, Budget, Grid, Params, alloc_budget,
                                                     build_vertical_grid)

# Brucite saturation of seawater (Mg 53 mol/m^3, S 35) at 15 C
OMEGA_UNDER = 9.0e-4  # pH 8.1
OMEGA_OVER = 5.7  # pH 10


@dataclass
class RunParams(Params):
    """The engine's parameters, plus what a test run needs."""

    k_diss: float = C.k_diss_default  # growth and dissolution rate constant [mol/m^2/s]
    dt: float = 3600.0  # [s]
    n_steps: int = 1  # steps per run_column call
    n0_init: float = 1.0e6  # starting spectrum at r0 [#/m^3/um]; its slope is beta_init


@dataclass
class Water:
    """Saturation state, temperature [C] and salinity, (n_layers,) each."""

    omega: np.ndarray
    temp_c: np.ndarray
    salt: np.ndarray


def physics_off(p):
    """Switch off sinking, dissolution/growth, fragmentation, aggregation, nucleation."""
    p.cw = 0.0
    p.b0_frag = 0.0
    p.alpha_stick = 0.0
    p.J0_nuc = 0.0
    if isinstance(p, RunParams):
        p.k_diss = 0.0


def make_column(omega, n_layers=1, dz=10.0, n_bins=6, temp_c=15.0, r_min=1.0, r_max=50.0):
    """(params, grid, water, bins) for a uniform column; omega is a scalar or one value per layer."""
    grid, bins = Grid(n_layers=n_layers, dz=np.full(n_layers, dz)), Bins()
    build_vertical_grid(grid)
    init_bins(bins, r_min, r_max, n_bins)
    water = Water(*(np.ones(n_layers) * a for a in (omega, temp_c, 35.0)))
    return RunParams(), grid, water, bins


def radius_tendency(params, omega):
    """dr/dt [um/s] of brucite with the rate constant params.k_diss."""
    law = RateLaw(k_p25=params.k_diss, k_n25=params.k_diss)
    return brucite(rate_law=law).radius_tendency(omega, 8.1, 15.0)


def spectrum_nm(params, ri, rf, n0, beta):
    """(N, M) in the bin [ri, rf] of n(r) = n0 (r/r0)^-beta."""
    N = n0 * params.r0 ** beta * _integrate_power(ri, rf, -beta)
    M = n0 * params.cm * params.r0 ** (beta - params.alpha) * _integrate_power(ri, rf, params.alpha - beta)
    return N, M


def start_from_spectrum(params, bins, state, n_layers):
    """Fill `state` with the starting spectrum in every layer."""
    alloc_state(state, n_layers, bins.n_bins)
    state.N[:], state.M[:] = spectrum_nm(params, bins.r_lo, bins.r_hi, params.n0_init, params.beta_init)


def run_column(params, grid, water, bins, state, tend):
    """Advance `state` (started from the spectrum if empty) by params.n_steps steps; returns the Budget."""
    if state.N is None:
        start_from_spectrum(params, bins, state, grid.n_layers)
    alloc_tendency(tend, grid.n_layers, bins.n_bins)
    budget = Budget()
    alloc_budget(budget, grid.n_layers)
    drdt = radius_tendency(params, water.omega)
    fluid = fluid_from_ts(water.temp_c, water.salt)
    for _ in range(params.n_steps):
        advance_column(params, grid, bins, state, tend, budget, params.dt, water.omega, drdt, fluid)
    update_spectrum_from_nm(params, bins, state)
    return budget
