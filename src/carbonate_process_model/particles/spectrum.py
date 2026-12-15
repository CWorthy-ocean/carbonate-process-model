"""The power-law size spectrum in each bin, and its fit to (N, M).

Within a bin the number density is n(r) = n0 (r/r0)^-beta. The model's
tracers are the bin's particle number N and mass M (additive, so they can
be transported); the spectrum (n0, beta) is fitted to them each substep and
drives the size-advection remap (NASA EXPORTS Sec. 3.4, Eqs. 5-7):

  n(r) = n0 * (r/r0)^(-beta)                          (5)
  N    = int_ri^rf n(r) dr                            (6)
  M    = int_ri^rf n(r) m(r) dr ,  m(r) = cm * r^alpha (7)

Fortran counterpart: ss_spectrum.F90.
"""

import sys

import numpy as np

from .errors import ParticleError

_MAX_ITER = 60


def _f(x):
    """0-d / size-1 array -> Python float."""
    return float(np.asarray(x).reshape(-1)[0])


# ---------------------------------------------------------------- elementwise

def _integrate_power(ri, rf, p):
    # int_ri^rf r^p dr
    p1 = p + 1.0
    with np.errstate(all="ignore"):
        s_log = np.log(rf / ri)
        s_pow = (np.power(rf, p1) - np.power(ri, p1)) / p1
    return np.where(np.abs(p1) < 1.0e-12, s_log, s_pow)


def _mass_number_ratio(params, ri, rf, beta):
    I_N = _integrate_power(ri, rf, -beta)
    I_M = _integrate_power(ri, rf, params.alpha - beta)
    with np.errstate(all="ignore"):
        ratio = params.cm * params.r0 ** (-params.alpha) * I_M / I_N
    return np.where(np.abs(I_N) < 1.0e-30, sys.float_info.max, ratio)


def _spectrum_n(n0, r, r0, beta):
    # Eq. (5)
    with np.errstate(all="ignore"):
        n = n0 * np.power(r / r0, -beta)
    return np.where((r <= 0.0) | (r0 <= 0.0), 0.0, n)


def _integrate_N(n0, beta, r0, ri, rf):
    # Eq. (6)
    return n0 * np.power(r0, beta) * _integrate_power(ri, rf, -beta)


def _integrate_M(n0, beta, r0, cm, alpha, ri, rf):
    # Eq. (7)
    return n0 * cm * np.power(r0, beta - alpha) * _integrate_power(ri, rf, alpha - beta)


def n0_beta_from_nm_array(params, ri, rf, N, M, return_fallback=False):
    """Invert Eqs. (6)-(7) elementwise: M/N fixes beta; then N fixes n0.

    Returns (n0, beta, ok) arrays with the broadcast shape of the inputs (ok
    is False where no fit was possible, including empty cells), plus, with
    return_fallback, a mask of cells where no slope reproduces M/N and
    beta_init was used with n0 from N alone (ok is still True there, but the
    fitted mass does not match M).
    """
    ri, rf, N, M = np.broadcast_arrays(
        *(np.asarray(a, dtype=np.float64) for a in (ri, rf, N, M)))
    shape = N.shape
    r0 = params.r0

    ok = np.ones(shape, dtype=bool)
    n0 = np.zeros(shape)
    beta = np.full(shape, params.beta_init)

    bad = (N <= 0.0) | (M <= 0.0) | (ri <= 0.0) | (rf <= ri)
    ok[bad] = False
    act = ~bad
    fallback = np.zeros(shape, dtype=bool)
    if not act.any():
        return (n0, beta, ok, fallback) if return_fallback else (n0, beta, ok)

    with np.errstate(all="ignore"):
        target = M / N

    # M/N = cm * r0^(-alpha) * I(alpha-beta) / I(-beta)
    lo = np.full(shape, 0.1)
    hi = np.full(shape, 8.0)
    f_lo = _mass_number_ratio(params, ri, rf, lo) - target
    f_hi = _mass_number_ratio(params, ri, rf, hi) - target

    # Expand bracket if needed
    expand = act & (np.sign(f_lo) * np.sign(f_hi) > 0.0)
    if expand.any():
        lo = np.where(expand, -1.0, lo)
        hi = np.where(expand, 12.0, hi)
        f_lo = np.where(expand, _mass_number_ratio(params, ri, rf, lo) - target, f_lo)
        f_hi = np.where(expand, _mass_number_ratio(params, ri, rf, hi) - target, f_hi)

    # Fall back: use beta_init and solve n0 from N only
    fallback = act & (np.sign(f_lo) * np.sign(f_hi) > 0.0)
    if fallback.any():
        b = params.beta_init
        I_N = _integrate_power(ri, rf, -b)
        fb_err = fallback & (I_N <= 0.0)
        fb_ok = fallback & ~(I_N <= 0.0)
        ok[fb_err] = False
        with np.errstate(all="ignore"):
            n0_fb = N / (r0 ** b * I_N)
        n0 = np.where(fb_ok, n0_fb, n0)

    bis = act & ~fallback
    if not bis.any():
        return (n0, beta, ok, fallback) if return_fallback else (n0, beta, ok)

    running = bis.copy()
    mid = np.zeros(shape)
    tiny_floor = np.fmax(np.abs(target), sys.float_info.min)
    for _ in range(_MAX_ITER):
        if not running.any():
            break
        m = 0.5 * (lo + hi)
        mid = np.where(running, m, mid)
        f_mid = _mass_number_ratio(params, ri, rf, m) - target
        stop = (np.abs(f_mid) <= 1.0e-10 * tiny_floor) | (np.abs(hi - lo) < 1.0e-10)
        running = running & ~stop
        take_hi = running & (f_lo * f_mid <= 0.0)
        take_lo = running & ~(f_lo * f_mid <= 0.0)
        hi = np.where(take_hi, m, hi)
        f_hi = np.where(take_hi, f_mid, f_hi)
        lo = np.where(take_lo, m, lo)
        f_lo = np.where(take_lo, f_mid, f_lo)

    beta = np.where(bis, mid, beta)
    I_N = _integrate_power(ri, rf, -mid)
    with np.errstate(all="ignore"):
        n0_b = N / (np.power(r0, mid) * I_N)
    in_err = bis & (I_N <= 0.0)
    fit = bis & ~(I_N <= 0.0)
    ok[in_err] = False
    n0 = np.where(fit, n0_b, n0)

    ratio_mid = _mass_number_ratio(params, ri, rf, mid)
    ratio_err = fit & (np.abs(ratio_mid - target) > 1.0e-4 * np.abs(target))
    ok[ratio_err] = False
    return (n0, beta, ok, fallback) if return_fallback else (n0, beta, ok)


# ----------------------------------------------------------- scalar API

def particle_mass(cm, r, alpha):
    """m(r) = cm r^alpha [g], r in um."""
    return cm * r ** alpha


def spectrum_n(n0, r, r0, beta):
    """n(r) = n0 (r/r0)^-beta, Eq. (5)."""
    return _f(_spectrum_n(np.float64(n0), np.float64(r), np.float64(r0), np.float64(beta)))


def integrate_N(n0, beta, r0, ri, rf):
    """N over [ri, rf], Eq. (6)."""
    return _f(_integrate_N(np.float64(n0), np.float64(beta), np.float64(r0),
                           np.float64(ri), np.float64(rf)))


def integrate_M(n0, beta, r0, cm, alpha, ri, rf):
    """M over [ri, rf], Eq. (7)."""
    return _f(_integrate_M(np.float64(n0), np.float64(beta), np.float64(r0),
                           np.float64(cm), np.float64(alpha),
                           np.float64(ri), np.float64(rf)))


def nm_from_n0_beta(params, ri, rf, n0, beta):
    """(N, M) in the bin [ri, rf] for the spectrum (n0, beta)."""
    N = integrate_N(n0, beta, params.r0, ri, rf)
    M = integrate_M(n0, beta, params.r0, params.cm, params.alpha, ri, rf)
    return N, M


def n0_beta_from_nm(params, ri, rf, N, M):
    """(n0, beta) fitted to one bin's (N, M); ParticleError(SPECTRUM) if no fit is possible."""
    n0, beta, ok = n0_beta_from_nm_array(params, ri, rf, N, M)
    if not ok.reshape(-1)[0]:
        raise ParticleError(ParticleError.SPECTRUM, f"N={N}, M={M} in [{ri}, {rf}]")
    return _f(n0), _f(beta)


# ----------------------------------------------------------- state routines

def update_spectrum_from_nm(params, bins, state):
    """For every (layer, bin): (N,M) -> (n0, beta, n) and the fit_failed flags."""
    n0, beta, ok, fallback = n0_beta_from_nm_array(
        params, bins.r_lo[None, :], bins.r_hi[None, :], state.N, state.M,
        return_fallback=True)
    bad = ~ok
    nr = _spectrum_n(n0, bins.r[None, :], params.r0, beta)
    state.n0 = np.where(bad, 0.0, n0)
    state.beta = np.where(bad, params.beta_init, beta)
    state.nr = np.where(bad, 0.0, nr)
    # Empty cells (N or M zero) are expected. A cell holding particles whose
    # mean mass no power law in the bin can reproduce (failed or fell back
    # to beta_init) is flagged; size advection moves it as one packet.
    state.fit_failed = (bad | fallback) & (state.N > 0.0) & (state.M > 0.0)


def init_state_from_spectrum(params, bins, state):
    """Cold start: uniform (n0_init, beta_init) in all layers -> N, M, n."""
    shape = (state.n_layers, state.n_bins)
    state.n0 = np.full(shape, params.n0_init)
    state.beta = np.full(shape, params.beta_init)
    ri = bins.r_lo[None, :]
    rf = bins.r_hi[None, :]
    state.N = np.broadcast_to(
        _integrate_N(state.n0, state.beta, params.r0, ri, rf), shape).copy()
    state.M = np.broadcast_to(
        _integrate_M(state.n0, state.beta, params.r0, params.cm, params.alpha, ri, rf),
        shape).copy()
    state.nr = _spectrum_n(state.n0, bins.r[None, :], params.r0, state.beta)
