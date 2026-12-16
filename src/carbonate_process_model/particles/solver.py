"""The engine: set up a column and step it forward in time.

advance_column is the single entry point that moves N and M forward. It
takes the per-layer saturation state omega and radius tendency dr/dt as
arguments; that is where chemistry enters. ParticleColumn (column.py) calls
it with a host model's values.

Each time step dt is split into forward-Euler substeps short enough for the
upwind sinking and size-advection schemes (Courant number <= CFL_MAX).
Sinking and aggregation use each layer's water (a types.Fluid: density,
viscosity, temperature from T and S). Each substep:
  1. per-process (dN/dt, dM/dt) for sinking, fragmentation, aggregation
     and nucleation, each a conservative transfer
  2. forward-Euler update of N, M; a substep that would drive any N or M
     negative is halved and retried, so nothing is clipped beyond round-off
  3. (N,M) -> (n0, beta, n), then dissolution/growth as an exact shift of
     the fitted size distribution over the same substep

Containers (types.py) are modified in place.

Fortran counterpart: ss_core.F90.
"""

import math

import numpy as np

from . import constants as C
from .errors import ParticleError
from .processes import apply_size_advection, compute_tendencies, layer_settling
from .spectrum import update_spectrum_from_nm
from .types import Fluid, Params

CFL_MAX = 0.5  # largest Courant number for sinking and size advection
MAX_HALVINGS = 40  # positivity retries per substep before giving up
_NEG_TOL = 1.0e-9  # relative overshoot below zero treated as round-off
# Overshoot below zero smaller than this fraction of the layer's total N or M
# is zeroed (and reported as clipped) instead of halving the substep. Nearly
# empty bins next to a dense population can lose their few particles to
# aggregation at several per second, and halving the whole column's substep
# for them would make long runs impractically slow.
_DUST_TOL = 1.0e-12


def default_params():
    """The default parameters (brucite in seawater); same as Params()."""
    return Params()


def init_bins(bins, r_min=None, r_max=None, n_bins=None):
    """Log-spaced size bins in equivalent spherical radius [um]; ValueError if invalid."""
    rmin = C.r_min_default if r_min is None else float(r_min)
    rmax = C.r_max_default if r_max is None else float(r_max)
    nb = C.n_bins_default if n_bins is None else int(n_bins)

    if nb < 1 or not (0.0 < rmin < rmax):
        raise ValueError(f"need n_bins >= 1 and 0 < r_min < r_max, got "
                         f"n_bins={nb}, r_min={rmin}, r_max={rmax}")

    bins.n_bins = nb
    bins.r_lo = np.zeros(nb)
    bins.r_hi = np.zeros(nb)
    bins.r = np.zeros(nb)

    log_lo = math.log(rmin)
    log_hi = math.log(rmax)
    dlog = (log_hi - log_lo) / float(nb)
    for i in range(1, nb + 1):
        r_lo = math.exp(log_lo + float(i - 1) * dlog)
        r_hi = math.exp(log_lo + float(i) * dlog)
        bins.r_lo[i - 1] = r_lo
        bins.r_hi[i - 1] = r_hi
        bins.r[i - 1] = math.sqrt(r_lo * r_hi)
    # The outer edges are exactly the requested r_min and r_max, not their
    # exp(log()) round trip (exp(log(0.1)) = 0.10000000000000002).
    bins.r_lo[0] = rmin
    bins.r_hi[nb - 1] = rmax
    bins.r[0] = math.sqrt(bins.r_lo[0] * bins.r_hi[0])
    bins.r[nb - 1] = math.sqrt(bins.r_lo[nb - 1] * bins.r_hi[nb - 1])

    bins.initialized = True


def alloc_state(state, n_layers, n_bins):
    """Give state zeroed (n_layers, n_bins) arrays."""
    state.n_layers = n_layers
    state.n_bins = n_bins
    shape = (n_layers, n_bins)
    state.N = np.zeros(shape)
    state.M = np.zeros(shape)
    state.n0 = np.zeros(shape)
    state.beta = np.zeros(shape)
    state.nr = np.zeros(shape)
    state.fit_failed = np.zeros(shape, dtype=bool)


def alloc_tendency(tend, n_layers, n_bins):
    """Give tend zeroed rate arrays for n_layers layers and n_bins bins."""
    tend.n_layers = n_layers
    tend.n_bins = n_bins
    shape = (n_layers, n_bins)
    tend.Bn = np.zeros(shape)
    tend.Bn_vert = np.zeros(shape)
    tend.Bn_remin = np.zeros(shape)
    tend.Bn_frag = np.zeros(shape)
    tend.Bn_agg = np.zeros(shape)
    tend.Bn_src = np.zeros(shape)
    tend.dNdt = np.zeros(shape)
    tend.dMdt = np.zeros(shape)
    tend.dM_vert = np.zeros(shape)
    tend.dM_remin = np.zeros(shape)
    tend.dM_frag = np.zeros(shape)
    tend.dM_agg = np.zeros(shape)
    tend.dM_src = np.zeros(shape)
    tend.diss_M_rate = np.zeros(n_layers)
    tend.diss_N_rate = np.zeros(n_layers)
    tend.nuc_N_rate = np.zeros(n_layers)
    tend.nuc_M_rate = np.zeros(n_layers)
    tend.export_N_rate = 0.0
    tend.export_M_rate = 0.0


def cfl_substeps(params, grid, bins, dt, drdt, fluid):
    """Number of equal substeps keeping sinking and size-advection Courant numbers <= CFL_MAX.

    drdt is the per-layer radius tendency [um/s]; fluid the per-layer water.
    The sinking limit uses the fastest
    settling speed in any layer over the thinnest layer.
    """
    ws_max = float(np.max(layer_settling(params, bins, fluid)))
    cfl_sink = ws_max * dt / float(np.min(grid.dz))
    drdt = np.abs(drdt)
    cfl_size = float(np.max(drdt)) * dt / float(np.min(bins.r_hi - bins.r_lo))
    return max(1, int(math.ceil(max(cfl_sink, cfl_size) / CFL_MAX)))


def _layer_fluid(fluid, nl):
    """fluid broadcast to (nl,) arrays and checked."""
    fields = [np.broadcast_to(np.asarray(a, dtype=np.float64), (nl,))
              for a in (fluid.rho_w, fluid.mu_w, fluid.temp_k)]
    if not all(np.all(np.isfinite(a)) and np.all(a > 0.0) for a in fields):
        raise ValueError("fluid rho_w, mu_w and temp_k must be finite and > 0")
    return Fluid(*fields)


def advance_column(params, grid, bins, state, tend, budget, dt, omega, drdt, fluid):
    """The engine's single entry point: advance one column by dt [s].

    omega (saturation state) and drdt (radius tendency [um/s]) are per-layer
    arrays, (n_layers,) or broadcastable to it, held fixed over dt. They are
    the coupling point: ParticleColumn passes the host's values. fluid (a
    types.Fluid, per layer) is the water the particles sink and collide in,
    from each layer's T and S (seawater.fluid_from_ts). state.N and state.M are
    advanced in place; tend holds the last substep's rates; budget (a
    Budget, already allocated) accumulates what was exchanged.

    dt is split into CFL-limited substeps h. Each substep: forward Euler for
    sinking, fragmentation, aggregation and nucleation (halving h until no N
    or M would go negative), then the exact size-advection remap over the
    same h. Raises ParticleError if a substep cannot be made to keep
    N and M finite and non-negative (state is then partly advanced).
    """
    nl = grid.n_layers
    omega = np.broadcast_to(np.asarray(omega, dtype=np.float64), (nl,))
    drdt = np.broadcast_to(np.asarray(drdt, dtype=np.float64), (nl,))
    fluid = _layer_fluid(fluid, nl)
    h_nom = dt / cfl_substeps(params, grid, bins, dt, drdt, fluid)
    t = 0.0
    while dt - t > 1.0e-12 * dt:
        h = min(h_nom, dt - t)
        compute_tendencies(params, grid, bins, state, tend, omega, fluid)
        N_layer = state.N.sum(axis=1, keepdims=True)
        M_layer = state.M.sum(axis=1, keepdims=True)
        for _ in range(MAX_HALVINGS):
            N_new = state.N + h * tend.dNdt
            M_new = state.M + h * tend.dMdt
            if not (np.all(np.isfinite(N_new)) and np.all(np.isfinite(M_new))):
                raise ParticleError("N or M not finite")
            bad = ((N_new < -(_NEG_TOL * state.N + _DUST_TOL * N_layer)) |
                   (M_new < -(_NEG_TOL * state.M + _DUST_TOL * M_layer)))
            if not bad.any():
                break
            h *= 0.5
        else:
            raise ParticleError(f"still negative after {MAX_HALVINGS} halvings")

        # Zero what is left below zero (round-off only) and account for it.
        clip_N = np.where(N_new < 0.0, -N_new, 0.0)
        clip_M = np.where(M_new < 0.0, -M_new, 0.0)
        state.N = N_new + clip_N
        state.M = M_new + clip_M
        budget.clipped_N += clip_N.sum(axis=1)
        budget.clipped_M += clip_M.sum(axis=1)
        budget.nucleated_M += h * tend.nuc_M_rate
        budget.nucleated_N += h * tend.nuc_N_rate
        budget.export_M += h * tend.export_M_rate
        budget.export_N += h * tend.export_N_rate

        update_spectrum_from_nm(params, bins, state)
        diss_M, diss_N = apply_size_advection(params, bins, state, tend, h, drdt)
        if not (np.all(np.isfinite(state.N)) and np.all(np.isfinite(state.M))):
            raise ParticleError("size advection gave non-finite N or M")
        budget.dissolved_M += diss_M
        budget.dissolved_N += diss_N
        budget.n_substeps += 1
        t += h
