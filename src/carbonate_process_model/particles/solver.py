"""The engine: set up a column and step it forward in time.

advance_column is the single entry point that moves N and M forward. It
takes the per-layer saturation state omega and radius tendency dr/dt as
arguments; that is where chemistry enters. ParticleColumn (column.py) calls
it with a host model's values; solve_column calls it with the built-in
brucite chemistry, for the namelist scripts and the tests.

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
from .chemistry import brucite_omega_seawater
from .errors import ParticleError
from .processes import apply_size_advection, compute_tendencies, layer_settling, radius_tendency
from .seawater import fluid_from_params, fluid_from_ts
from .spectrum import init_state_from_spectrum, update_spectrum_from_nm
from .types import Budget, Fluid, Params, alloc_budget, build_vertical_grid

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


def setup_uniform_grid(grid, n_layers, dz_val):
    """n_layers layers of thickness dz_val [m]; ValueError if invalid."""
    if n_layers < 1 or not dz_val > 0.0:
        raise ValueError(f"need n_layers >= 1 and dz > 0, got {n_layers}, {dz_val}")
    grid.n_layers = n_layers
    grid.dz = np.full(n_layers, float(dz_val))
    build_vertical_grid(grid)


def setup_env(env, n_layers, mg, temp_c, salt, ph):
    """Copy the first n_layers values of the Mg, T, S and pH profiles into env.

    ValueError if a profile is too short.
    """
    if (n_layers < 1 or len(mg) < n_layers or len(temp_c) < n_layers or
            len(salt) < n_layers or len(ph) < n_layers):
        raise ValueError(f"need n_layers >= 1 values of mg, temp_c, salt and ph, "
                         f"n_layers={n_layers}")
    env.n_layers = n_layers
    env.mg = np.array(mg[:n_layers], dtype=np.float64)
    env.temp_c = np.array(temp_c[:n_layers], dtype=np.float64)
    env.salt = np.array(salt[:n_layers], dtype=np.float64)
    env.ph = np.array(ph[:n_layers], dtype=np.float64)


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


def cfl_substeps(params, grid, bins, dt, drdt, fluid=None):
    """Number of equal substeps keeping sinking and size-advection Courant numbers <= CFL_MAX.

    drdt is the per-layer radius tendency [um/s]; fluid the per-layer water
    (default: Params' constant values). The sinking limit uses the fastest
    settling speed in any layer over the thinnest layer.
    """
    if fluid is None:
        fluid = fluid_from_params(params, grid.n_layers)
    ws_max = float(np.max(layer_settling(params, bins, fluid)))
    cfl_sink = ws_max * dt / float(np.min(grid.dz))
    drdt = np.abs(drdt)
    cfl_size = float(np.max(drdt)) * dt / float(np.min(bins.r_hi - bins.r_lo))
    return max(1, int(math.ceil(max(cfl_sink, cfl_size) / CFL_MAX)))


def builtin_omega_drdt(params, env):
    """Brucite saturation state and radius tendency [um/s] per layer, without a host.

    omega from the layer's Mg, T, S and pH with the calibrated seawater Ksp*
    (chemistry.brucite_omega_seawater); dr/dt from omega and params.k_diss
    (processes.radius_tendency). This is solve_column's chemistry; a host
    supplies its own omega and dr/dt to advance_column instead.
    """
    omega = brucite_omega_seawater(env.mg, env.temp_c, env.salt, env.ph, params.rho_w)
    drdt = np.broadcast_to(np.asarray(radius_tendency(params, omega), dtype=np.float64),
                           np.shape(omega))
    return omega, drdt


def _layer_fluid(params, fluid, nl):
    """fluid broadcast to (nl,) arrays and checked, or Params' constant water if None."""
    if fluid is None:
        return fluid_from_params(params, nl)
    fields = [np.broadcast_to(np.asarray(a, dtype=np.float64), (nl,))
              for a in (fluid.rho_w, fluid.mu_w, fluid.temp_k)]
    if not all(np.all(np.isfinite(a)) and np.all(a > 0.0) for a in fields):
        raise ValueError("fluid rho_w, mu_w and temp_k must be finite and > 0")
    return Fluid(*fields)


def advance_column(params, grid, bins, state, tend, budget, dt, omega, drdt, fluid=None):
    """The engine's single entry point: advance one column by dt [s].

    omega (saturation state) and drdt (radius tendency [um/s]) are per-layer
    arrays, (n_layers,) or broadcastable to it, held fixed over dt. They are
    the coupling point: ParticleColumn passes the host's values, solve_column
    passes builtin_omega_drdt. fluid (a types.Fluid, per layer) is the water
    the particles sink and collide in; both callers build it from each
    layer's T and S (seawater.fluid_from_ts). None uses Params' constant
    rho_w, mu_w and T_kelvin in every layer. state.N and state.M are
    advanced in place; tend holds the last substep's rates; budget (a
    Budget, already allocated) accumulates what was exchanged.

    dt is split into CFL-limited substeps h. Each substep: forward Euler for
    sinking, fragmentation, aggregation and nucleation (halving h until no N
    or M would go negative), then the exact size-advection remap over the
    same h. Raises ParticleError(STEP) if a substep cannot be made to keep
    N and M finite and non-negative (state is then partly advanced).
    """
    nl = grid.n_layers
    omega = np.broadcast_to(np.asarray(omega, dtype=np.float64), (nl,))
    drdt = np.broadcast_to(np.asarray(drdt, dtype=np.float64), (nl,))
    fluid = _layer_fluid(params, fluid, nl)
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
                raise ParticleError(ParticleError.STEP, "N or M not finite")
            bad = ((N_new < -(_NEG_TOL * state.N + _DUST_TOL * N_layer)) |
                   (M_new < -(_NEG_TOL * state.M + _DUST_TOL * M_layer)))
            if not bad.any():
                break
            h *= 0.5
        else:
            raise ParticleError(ParticleError.STEP, f"still negative after {MAX_HALVINGS} halvings")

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
            raise ParticleError(ParticleError.STEP, "size advection gave non-finite N or M")
        budget.dissolved_M += diss_M
        budget.dissolved_N += diss_N
        budget.n_substeps += 1
        t += h


def solve_column(params, grid, env, bins, state, tend, budget=None):
    """Integrate params.n_steps steps of params.dt with the built-in brucite chemistry.

    The single-mineral path used by the namelist scripts and the tests; a
    host model uses ParticleColumn instead. omega and dr/dt come from env
    and params.k_diss (builtin_omega_drdt), computed once and held fixed;
    the water's density, viscosity and temperature from env.temp_c and
    env.salt (seawater.fluid_from_ts).

    Cold-starts from (n0_init, beta_init) if state is unallocated or the
    wrong shape. budget (a Budget) is reset and filled with what this call
    exchanged with the solution and exported; it is returned. Raises
    ParticleError if the inputs are not set up or a step fails.
    """
    if not bins.initialized:
        raise ParticleError(ParticleError.UNINITIALIZED, "bins")
    if grid.n_layers <= 0 or grid.dz is None:
        raise ParticleError(ParticleError.GRID, "no layers")
    if env.n_layers != grid.n_layers or env.mg is None:
        raise ParticleError(ParticleError.ENV,
                            f"env has {env.n_layers} layers, grid has {grid.n_layers}")
    if params.nuc_law == C.nuc_law_induction:
        raise ValueError("the induction-time nucleation law (nuc_law = 2) needs per-layer "
                         "progress; use ParticleColumn")

    cold_start = (state.N is None or state.n_layers != grid.n_layers or
                  state.n_bins != bins.n_bins)
    if cold_start:
        alloc_state(state, grid.n_layers, bins.n_bins)
        init_state_from_spectrum(params, bins, state)

    if (tend.Bn is None or tend.n_layers != grid.n_layers or
            tend.n_bins != bins.n_bins):
        alloc_tendency(tend, grid.n_layers, bins.n_bins)

    if budget is None:
        budget = Budget()
    alloc_budget(budget, grid.n_layers)

    omega, drdt = builtin_omega_drdt(params, env)
    fluid = fluid_from_ts(env.temp_c, env.salt)
    for _ in range(params.n_steps):
        advance_column(params, grid, bins, state, tend, budget, params.dt, omega, drdt, fluid)

    # Fit the spectrum to the final N, M (state.n0, beta, nr, fit_failed).
    update_spectrum_from_nm(params, bins, state)
    budget.fit_failures = int(np.count_nonzero(state.fit_failed))
    return budget
