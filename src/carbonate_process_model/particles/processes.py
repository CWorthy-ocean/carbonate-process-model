"""What happens to the particles: the rate of each process, and the size remap.

Point functions give the physics at one size or saturation state: Stokes
settling velocity, turbulent shear rate, breakup frequency, collision
kernel and nucleation rate (the surface rate laws are in minerals.py). The tendency routines turn them
into transfers of (N, M) between (layer, bin) cells:

  sinking        upwind settling, open bottom (export) - Stokes (Moras et al. 2024),
                 at each layer's density and viscosity (seawater.py)
  fragmentation  shear breakup into two equal daughters
  aggregation    Smoluchowski coagulation, Brownian + shear + differential-settling
                 kernel, each layer's own (temperature, viscosity, shear, settling)
  nucleation     J(omega) new particles at r_nuc
  size change    dissolution and growth at dr/dt, an exact shift of the fitted
                 spectrum (remap_size_advection) - shrinking core, Pokrovsky & Schott (2004)

Every process conserves mass to round-off (see docs/particles_fortran_divergences.md).

Fortran counterpart: ss_physics.F90.
"""

import math

import numpy as np

from .constants import k_boltzmann, nuc_law_cnt, nuc_law_induction


# ------------------------------------------------------------ point functions
#
# Settling, shear, breakup and the collision kernel depend on each layer's
# water: its density rho_w, viscosity mu_w and temperature. Arrays broadcast.

def settling_velocity(params, r_um, rho_w, mu_w):
    """Stokes settling ws [m/s] = cw (mu_w_ref / mu_w) (rho_p - rho_w) r_um^2.

    The reference viscosity is params.mu_w, so the default cw gives exactly
    (2/9) g (rho_p - rho_w) r^2 / mu_w.
    """
    r_um = np.asarray(r_um, dtype=np.float64)
    rho_w = np.asarray(rho_w, dtype=np.float64)
    mu_w = np.asarray(mu_w, dtype=np.float64)
    drho = params.rho_p - rho_w
    with np.errstate(all="ignore"):
        cw = params.cw * (params.mu_w / mu_w)
        ws = cw * drho * r_um * r_um
    return np.where((r_um > 0.0) & (drho > 0.0) & (mu_w > 0.0), ws, 0.0)


def shear_rate(params, rho_w, mu_w):
    """G = sqrt(eps/nu) [1/s], nu = mu_w/rho_w"""
    rho_w = np.asarray(rho_w, dtype=np.float64)
    mu_w = np.asarray(mu_w, dtype=np.float64)
    ok = (rho_w > 0.0) & (mu_w > 0.0) & (params.eps_turb > 0.0)
    with np.errstate(all="ignore"):
        G = np.sqrt(params.eps_turb / (mu_w / rho_w))
    return np.where(ok, G, 0.0)


def _brownian_coef(temp_k, mu_w):
    """2 kT / (3 mu) [m^3/s]; 0 where T or mu is not positive."""
    temp_k = np.asarray(temp_k, dtype=np.float64)
    mu_w = np.asarray(mu_w, dtype=np.float64)
    with np.errstate(all="ignore"):
        c = 2.0 * k_boltzmann * temp_k / (3.0 * mu_w)
    return np.where((mu_w > 0.0) & (temp_k > 0.0), c, 0.0)


def collision_kernel(ri_um, rj_um, br_coef, G, wsi, wsj):
    """Rectilinear beta = Brownian + turbulent shear + differential settling [m^3/s].

    br_coef is _brownian_coef, G the shear rate, wsi and wsj the two settling speeds.
    """
    ri = ri_um * 1.0e-6
    rj = rj_um * 1.0e-6
    s = ri + rj
    beta_br = br_coef * s * (1.0 / ri + 1.0 / rj)  # (2kT/3mu)(ri+rj)(1/ri+1/rj)
    beta_sh = (4.0 / 3.0) * G * (s * s * s)  # Saffman-Turner
    beta_ds = math.pi * (s * s) * np.abs(wsi - wsj)
    return beta_br + beta_sh + beta_ds


def breakup_frequency(params, r_um, rho_w, mu_w):
    """b(r) = b0 * G * (r/r*)^xi  [1/s]"""
    r_um = np.asarray(r_um, dtype=np.float64)
    G = shear_rate(params, rho_w, mu_w)
    if params.b0_frag <= 0.0 or params.rstar_frag <= 0.0:
        return np.zeros(np.broadcast(r_um, G).shape)
    with np.errstate(all="ignore"):
        b = params.b0_frag * G * np.power(r_um / params.rstar_frag, params.xi_frag)
    return np.where(r_um > 0.0, b, 0.0)


def nucleation_rate(params, omega):
    """Number nucleation rate [#/m^3/s] (power or CNT law; 0 for the induction law)."""
    omega = np.asarray(omega, dtype=np.float64)
    J = np.zeros(omega.shape)
    if params.J0_nuc <= 0.0 or params.nuc_law == nuc_law_induction:
        return J  # the induction law seeds in bursts (ParticleColumn), not at a rate
    on = omega > 1.0
    with np.errstate(all="ignore"):
        if params.nuc_law == nuc_law_cnt:
            ln_om = np.log(omega)
            denom = ln_om * ln_om
            if params.B_cnt < 0.0:
                return J
            # Guard underflow for Omega only slightly above 1
            on = on & ~(denom <= 0.0) & ~(params.B_cnt / denom > 700.0)
            val = params.J0_nuc * np.exp(-params.B_cnt / denom)
        else:
            drive = omega - 1.0
            val = params.J0_nuc * np.power(drive, params.gamma_nuc)
    return np.where(on, val, J)


def find_bin(bins, r_um):
    """0-based index of the bin containing radius r_um [um], clamped to [0, n_bins-1].

    Returns -1 when there are no bins.
    """
    nb = bins.n_bins
    if nb < 1:
        return -1
    if r_um < bins.r_lo[0]:
        return 0
    if r_um >= bins.r_hi[nb - 1]:
        return nb - 1
    for i in range(nb):
        if bins.r_lo[i] <= r_um < bins.r_hi[i]:
            return i
    return nb - 1


# ------------------------------------------------------------ tendencies
#
# Every process is written as transfers of (number, mass) between cells, so
# what leaves one (layer, bin) arrives in another and mass is conserved to
# round-off. Mass leaves the particle pool only by dissolution (including
# particles shrinking through r_min), enters it only by growth and
# nucleation, and leaves the column only by sinking out of the bottom.
#
# Sinking, fragmentation, aggregation and nucleation are rates, stepped by
# forward Euler (compute_tendencies). Dissolution and growth are applied as
# an exact shift of the fitted size distribution over each substep
# (remap_size_advection), which keeps every bin's mean particle size inside
# the bin.

def compute_tendencies(params, grid, bins, state, tend, omega, fluid):
    """Rates of the Euler-stepped processes: totals dNdt/dMdt and exchange rates.

    Uses only state.N and state.M (no spectrum fit), the per-layer
    saturation state omega (n_layers,) for nucleation, and the per-layer
    water (fluid, a types.Fluid of (n_layers,) arrays) for sinking,
    fragmentation and aggregation. Size advection is not included; see
    remap_size_advection.
    """
    for name in ("dM_vert", "dM_frag", "dM_agg", "dM_src"):
        getattr(tend, name)[...] = 0.0

    dN_vert = compute_sinking(params, grid, bins, state, tend, fluid)
    dN_frag = compute_fragmentation(params, bins, state, tend, fluid)
    dN_agg = compute_aggregation(params, bins, state, tend, fluid)
    dN_src = compute_nucleation(params, bins, state, tend, omega)

    tend.dNdt[...] = dN_vert + dN_frag + dN_agg + dN_src
    tend.dMdt[...] = tend.dM_vert + tend.dM_frag + tend.dM_agg + tend.dM_src


def layer_settling(params, bins, fluid):
    """Settling speed [m/s] of each bin's centre radius in each layer, (n_layers, n_bins)."""
    return settling_velocity(params, bins.r[None, :], fluid.rho_w[:, None], fluid.mu_w[:, None])


def compute_sinking(params, grid, bins, state, tend, fluid):
    """Upwind finite-volume settling of N and M at each layer's speeds; open bottom (export).

    Each layer's flux out of its bottom (at that layer's settling speed)
    enters the layer below, so the transfer conserves N and M whatever the
    speeds in the two layers.
    """
    ws = layer_settling(params, bins, fluid)
    FN = state.N * ws  # out through the bottom of each layer [#/m^2/s]
    FM = state.M * ws  # [g/m^2/s]
    inN = np.zeros_like(FN)
    inM = np.zeros_like(FM)
    inN[1:, :] = FN[:-1, :]
    inM[1:, :] = FM[:-1, :]
    dz = grid.dz[:, None]
    tend.dM_vert[...] = (inM - FM) / dz
    tend.export_M_rate = float(FM[-1, :].sum())
    return (inN - FN) / dz


_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)


def _gl_integral(f, a, b):
    """Gauss-Legendre integral of f(r) over [a, b]; a, b arrays, f vectorized.

    f receives r with a trailing quadrature axis.
    """
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    r = mid[..., None] + half[..., None] * _GL_X
    return half * np.sum(f(r) * _GL_W, axis=-1)


def remap_size_advection(params, bins, state, h, drdt):
    """Grow or shrink every particle by delta = drdt h, exactly, for one substep.

    drdt is the per-layer radius tendency [um/s], (n_layers,).

    For a bin whose (N, M) fit a power law n(r), the fitted distribution is
    shifted by delta: the slice that crosses a bin edge moves to the
    neighbouring bin carrying its shifted mass, and the rest stays. Every
    packet lands inside its destination bin's size range, so a bin's mean
    particle size cannot drift out of the bin. Number is conserved exactly
    (the staying number is N minus the moving number) and the staying mass is
    M plus the bin's mass change minus the moving mass.

    Cells whose fit failed (or fell back to beta_init) are moved as a single
    packet at their mean radius. Particles shrinking below r_min dissolve;
    particles growing past r_max stay in the largest bin. Needs delta no
    larger than the narrowest bin (cfl_substeps ensures half of it).

    Returns the mass returned to the solution, (n_layers,) [g/m^3] (negative
    for net growth).
    """
    nl, nb = state.N.shape
    delta = np.broadcast_to(drdt, (nl,)) * h  # (nl,) um
    N, M = state.N, state.M
    if not np.any(delta != 0.0):
        return np.zeros(nl)
    M_before = M.sum(axis=1)
    cm, alpha = params.cm, params.alpha
    lo = np.broadcast_to(bins.r_lo[None, :], (nl, nb))
    hi = np.broadcast_to(bins.r_hi[None, :], (nl, nb))
    d = np.broadcast_to(delta[:, None], (nl, nb))
    grow = d > 0.0

    def mass_of(r):
        return cm * np.power(np.maximum(r, 0.0), alpha)

    n0 = state.n0[..., None]
    beta = state.beta[..., None]

    def n_fit(r):
        return n0 * np.power(r / params.r0, -beta)

    dd = d[..., None]
    occupied = (N > 0.0) & (M > 0.0)
    fit = occupied & ~state.fit_failed & (state.n0 > 0.0)

    # Interval that crosses an edge: [hi - d, hi] when growing (none for the
    # largest bin), [lo, lo + |d|] when shrinking.
    a_mv = np.where(grow, hi - d, lo)
    b_mv = np.where(grow, hi, lo - d)
    with np.errstate(all="ignore"):
        N_mv = _gl_integral(n_fit, a_mv, b_mv)
        M_mv = _gl_integral(lambda r: n_fit(r) * mass_of(r + dd), a_mv, b_mv)
        dM_all = _gl_integral(lambda r: n_fit(r) * (mass_of(r + dd) - mass_of(r)), lo, hi)
    top = np.zeros((nl, nb), dtype=bool)
    top[:, -1] = True
    no_move = grow & top
    N_mv = np.where(no_move, 0.0, N_mv)
    M_mv = np.where(no_move, 0.0, M_mv)
    N_st = N - N_mv
    M_st = M + dM_all - M_mv
    # A fit that cannot support the shift is handled as a single packet.
    fit = fit & np.isfinite(M_st) & np.isfinite(M_mv) & (N_st >= 0.0) & (M_st >= 0.0)

    # Single-packet cells: every particle at the mean radius, shifted.
    # (M / N) / cm, not M / (N cm): N cm underflows for denormal N.
    with np.errstate(all="ignore"):
        r_new = np.power((M / N) / cm, 1.0 / alpha) + d
    pkt = occupied & ~fit & np.isfinite(r_new)
    occupied = occupied & (fit | pkt)  # anything else is left as it is
    r_new = np.where(pkt, r_new, 0.0)
    edges = np.concatenate([bins.r_lo, bins.r_hi[-1:]])
    dest = np.clip(np.searchsorted(edges, r_new, side="right") - 1, 0, nb - 1)

    N_new = np.zeros((nl, nb))
    M_new = np.zeros((nl, nb))
    # Fitted cells: what stays, and what moves up or down a bin.
    N_new += np.where(fit, N_st, 0.0)
    M_new += np.where(fit, M_st, 0.0)
    N_up = np.where(fit & grow, N_mv, 0.0)
    M_up = np.where(fit & grow, M_mv, 0.0)
    N_dn = np.where(fit & ~grow, N_mv, 0.0)
    M_dn = np.where(fit & ~grow, M_mv, 0.0)
    N_new[:, 1:] += N_up[:, :-1]
    M_new[:, 1:] += M_up[:, :-1]
    N_new[:, :-1] += N_dn[:, 1:]
    M_new[:, :-1] += M_dn[:, 1:]
    # What shrank below r_min (column 0 of N_dn and M_dn) has dissolved.
    # Single-packet cells.
    gone = pkt & (d < 0.0) & (r_new < bins.r_lo[0])  # only shrinking particles dissolve
    keep = pkt & ~gone
    M_pkt = np.where(keep, N * mass_of(r_new), 0.0)
    for k in range(nl):
        cols = np.nonzero(keep[k])[0]
        if cols.size:
            np.add.at(N_new[k], dest[k, cols], N[k, cols])
            np.add.at(M_new[k], dest[k, cols], M_pkt[k, cols])
    # Empty or degenerate cells (N or M zero) are left as they are.
    idle = ~occupied
    N_new += np.where(idle, N, 0.0)
    M_new += np.where(idle, M, 0.0)

    state.N = N_new
    state.M = M_new
    return M_before - M_new.sum(axis=1)


def compute_fragmentation(params, bins, state, tend, fluid):
    """Binary equal-split breakup of bin j into two daughters at least one bin down.

    Breakup rate b_j N_j [#/m^3/s], b_j per layer from the layer's shear
    rate; each breakup removes one parent of the bin's mean mass and adds two
    daughters carrying that mass. Bin 0 has no smaller bin and does not fragment.
    """
    nl, nb = state.N.shape
    dN = np.zeros((nl, nb))
    if params.b0_frag <= 0.0:
        return dN
    two_cbrt = 2.0 ** (1.0 / 3.0)
    for j in range(nb):
        bj = np.broadcast_to(breakup_frequency(params, bins.r[j], fluid.rho_w, fluid.mu_w), (nl,))
        if not np.any(bj > 0.0):
            continue
        idx = find_bin(bins, float(bins.r[j]) / two_cbrt)
        if idx >= j:
            idx = j - 1
        if idx < 0:
            continue
        rate = bj * state.N[:, j]
        mass = bj * state.M[:, j]
        dN[:, j] -= rate
        dN[:, idx] += 2.0 * rate
        tend.dM_frag[:, j] -= mass
        tend.dM_frag[:, idx] += mass
    return dN


def compute_aggregation(params, bins, state, tend, fluid):
    """Smoluchowski coagulation with the rectilinear kernel and stickiness.

    Collisions between bins i <= j occur at alpha*beta_ij*N_i*N_j (halved for
    i == j), beta_ij per layer from the layer's water (temperature and
    viscosity for Brownian motion, shear rate, settling speeds). Each
    removes one particle (of the bin's mean mass) from each parent bin and
    adds one product, carrying both masses, to the bin of radius (r_i^3 + r_j^3)^(1/3).
    """
    nl, nb = state.N.shape
    dN = np.zeros((nl, nb))
    a = params.alpha_stick
    if a <= 0.0 or nb < 1:
        return dN
    N, M = state.N, state.M
    dM = tend.dM_agg
    br = _brownian_coef(fluid.temp_k, fluid.mu_w)  # (nl,)
    G = shear_rate(params, fluid.rho_w, fluid.mu_w)  # (nl,)
    ws = layer_settling(params, bins, fluid)  # (nl, nb)
    for i in range(nb):
        ri = float(bins.r[i])
        for j in range(i, nb):
            k = a * collision_kernel(ri, float(bins.r[j]), br, G, ws[:, i], ws[:, j])  # (nl,)
            if not np.any(k > 0.0):
                continue
            rj = float(bins.r[j])
            ib = find_bin(bins, (ri * ri * ri + rj * rj * rj) ** (1.0 / 3.0))
            if i == j:
                rate = 0.5 * k * N[:, i] * N[:, i]
                dN[:, i] -= 2.0 * rate
                m_lost_i = k * N[:, i] * M[:, i]  # 2 * rate * mean mass
                dM[:, i] -= m_lost_i
                dN[:, ib] += rate
                dM[:, ib] += m_lost_i
            else:
                rate = k * N[:, i] * N[:, j]
                m_i = k * M[:, i] * N[:, j]  # rate * mean mass of bin i
                m_j = k * N[:, i] * M[:, j]
                dN[:, i] -= rate
                dN[:, j] -= rate
                dM[:, i] -= m_i
                dM[:, j] -= m_j
                dN[:, ib] += rate
                dM[:, ib] += m_i + m_j
    return dN


def compute_nucleation(params, bins, state, tend, omega):
    """J(omega) new particles of radius r_nuc into the bin containing r_nuc; omega is (n_layers,)."""
    nl, nb = state.N.shape
    dN = np.zeros((nl, nb))
    tend.nuc_M_rate = np.zeros(nl)
    if params.J0_nuc <= 0.0 or nb < 1:
        return dN
    inuc = find_bin(bins, params.r_nuc)
    J = np.broadcast_to(nucleation_rate(params, omega), (nl,)).copy()
    m_nuc = params.cm * params.r_nuc ** params.alpha
    dN[:, inuc] = J
    tend.dM_src[:, inuc] = J * m_nuc
    tend.nuc_M_rate = J * m_nuc
    return dN
