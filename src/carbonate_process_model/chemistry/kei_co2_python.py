"""Pure-numpy carbonate chemistry solver.

Solves the marine carbonate system for pH given DIC, alkalinity,
temperature, and salinity (plus phosphate/silicate), using the
equilibrium constants of kei_CO2.f90 (K1/K2 from Lueker et al. 2000, as in
MARBL) and a Newton-bisection root finder for the alkalinity residual
TA(H+) = 0.

The root finder solves for pH directly rather than for [H+]. A fixed
convergence tolerance on pH stays meaningful across the whole pH range;
the same fixed tolerance applied directly to [H+] would be far too loose
at the very low H+ concentrations found at high pH, and could report
convergence well before the true root is reached.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .base import (
    MMOL_M3_PER_MOL_KG, PH_HI, PH_LO, PH_WINDOW, T0_KELVIN, CarbonateState, Solver, SolverConvergenceError, Water,
    check_bracket, omega_fields, seawater_mol_kg,
)

_LN10 = np.log(10.0)
_XACC = 1e-10  # convergence tolerance, in pH units
_MAXIT = 100


@dataclass(frozen=True)
class _EquilibriumConstants:
    """Equilibrium constants for one temperature/salinity point (K0, K1,
    K2, KB, ... in standard carbonate-chemistry notation), plus a few
    products of them used repeatedly by the alkalinity residual below."""

    ff: float
    k1: float
    k2: float
    kb: float
    k1p: float
    k2p: float
    k3p: float
    ksi: float
    kw: float
    ks: float
    kf: float
    bt: float
    st: float
    ft: float
    # Hoisted here since they don't depend on pH and would otherwise be
    # recomputed on every root-finder iteration.
    k12: float
    k12p: float
    k123p: float
    c: float


@lru_cache(maxsize=8)
def _equilibrium_constants(temp: float, sal: float) -> _EquilibriumConstants:
    """Equilibrium constants for one temperature/salinity pair.

    Cached: temp/sal are typically constant across an entire
    CarbonateBoxModel.run() (at least one solve per step), so this avoids
    ~15 exp/log/sqrt/pow evaluations per solve that don't depend on
    DIC/ALK at all.
    """
    tk = T0_KELVIN + temp
    tk100 = tk * 1e-2
    tk1002 = tk100 * tk100
    invtk = 1.0 / tk
    dlogtk = np.log(tk)

    ionic_strength = 19.924 * sal / (1000.0 - 1.005 * sal)
    is2 = ionic_strength * ionic_strength
    sqrtis = np.sqrt(ionic_strength)
    sqrts = np.sqrt(sal)
    s15 = sal**1.5
    s2 = sal**2
    scl = sal / 1.80655

    # ff = k0*(1-pH2O)*correction term for non-ideality.
    # Weiss & Price (1980, Mar. Chem., 8, 347-359; Eq 13 with table 6 values).
    ff = np.exp(
        -162.8301 + 218.2968 / tk100 + 90.9241 * np.log(tk100)
        - 1.47696 * tk1002
        + sal * (0.025695 - 0.025225 * tk100 + 0.0049867 * tk1002)
    )

    # k1 = [H][HCO3]/[H2CO3], k2 = [H][CO3]/[HCO3].
    # Lueker, Dickson & Keeling (2000), total pH scale -- set to match MARBL
    # (marbl_co2calc_mod.F90); also PyCO2SYS's default (opt_k_carbonic=10).
    # See docs/validation_cases.md for why it replaced Dickson & Millero (1987).
    k1 = 10 ** (-1 * (3633.86 * invtk - 61.2172 + 9.6777 * dlogtk - 0.011555 * sal + 0.0001152 * s2))

    k2 = 10 ** (-1 * (471.78 * invtk + 25.929 - 3.16967 * dlogtk - 0.01781 * sal + 0.0001122 * s2))

    # kb = [H][BO2]/[HBO2]. Millero p.669 (1995) using data from Dickson (1990).
    kb = np.exp(
        (-8966.90 - 2890.53 * sqrts - 77.942 * sal + 1.728 * s15 - 0.0996 * s2) * invtk
        + (148.0248 + 137.1942 * sqrts + 1.62142 * sal)
        + (-24.4344 - 25.085 * sqrts - 0.2474 * sal) * dlogtk
        + 0.053105 * sqrts * tk
    )

    # k1p = [H][H2PO4]/[H3PO4].
    # DOE (1994) eq 7.2.20 with footnote using data from Millero (1974).
    k1p = np.exp(
        -4576.752 * invtk + 115.525 - 18.453 * dlogtk
        + (-106.736 * invtk + 0.69171) * sqrts
        + (-0.65643 * invtk - 0.01844) * sal
    )

    # k2p = [H][HPO4]/[H2PO4].
    # DOE (1994) eq 7.2.23 with footnote using data from Millero (1974).
    k2p = np.exp(
        -8814.715 * invtk + 172.0883 - 27.927 * dlogtk
        + (-160.340 * invtk + 1.3566) * sqrts
        + (0.37335 * invtk - 0.05778) * sal
    )

    # k3p = [H][PO4]/[HPO4].
    # DOE (1994) eq 7.2.26 with footnote using data from Millero (1974).
    k3p = np.exp(
        -3070.75 * invtk - 18.141
        + (17.27039 * invtk + 2.81197) * sqrts
        + (-44.99486 * invtk - 0.09984) * sal
    )

    # ksi = [H][SiO(OH)3]/[Si(OH)4]. Millero p.671 (1995) using data from Yao and Millero (1995).
    ksi = np.exp(
        -8904.2 * invtk + 117.385 - 19.334 * dlogtk
        + (-458.79 * invtk + 3.5913) * sqrtis
        + (188.74 * invtk - 1.5998) * ionic_strength
        + (-12.1652 * invtk + 0.07871) * is2
        + np.log(1.0 - 0.001005 * sal)
    )

    # kw = [H][OH]. Millero p.670 (1995) using composite data; 148.9652 is his 148.9802
    # less 0.015, a fixed conversion from the seawater to the total pH scale.
    kw = np.exp(
        -13847.26 * invtk + 148.9652 - 23.6521 * dlogtk
        + (118.67 * invtk - 5.977 + 1.0495 * dlogtk) * sqrts
        - 0.01615 * sal
    )

    # ks = [H][SO4]/[HSO4]. Dickson (1990, J. chem. Thermodynamics 22, 113).
    ks = np.exp(
        -4276.1 * invtk + 141.328 - 23.093 * dlogtk
        + (-13856 * invtk + 324.57 - 47.986 * dlogtk) * sqrtis
        + (35474 * invtk - 771.54 + 114.723 * dlogtk) * ionic_strength
        - 2698 * invtk * ionic_strength**1.5
        + 1776 * invtk * is2
        + np.log(1.0 - 0.001005 * sal)
    )

    # kf = [H][F]/[HF]. Dickson and Riley (1979) -- change pH scale to total.
    kf = np.exp(
        1590.2 * invtk - 12.641 + 1.525 * sqrtis
        + np.log(1.0 - 0.001005 * sal)
        + np.log(1.0 + (0.1400 / 96.062) * scl / ks)
    )

    # Total borate, sulfate and fluoride: the shared Millero et al. (2008)
    # composition every backend uses. kei_CO2.f90 uses Uppstrom (1974) borate
    # (0.12% higher) and Morris & Riley (1966)/Riley (1965) sulfate/fluoride
    # (equal to Millero's to ~0.002%).
    seawater = seawater_mol_kg(sal)
    bt, st, ft = seawater["B"], seawater["SO4"], seawater["F"]

    k12p = k1p * k2p
    return _EquilibriumConstants(
        ff=ff, k1=k1, k2=k2, kb=kb, k1p=k1p, k2p=k2p, k3p=k3p, ksi=ksi,
        kw=kw, ks=ks, kf=kf, bt=bt, st=st, ft=ft,
        k12=k1 * k2, k12p=k12p, k123p=k12p * k3p, c=1.0 + st / ks,
    )


def _talk(x: float, k: _EquilibriumConstants, dic: float, ta: float, pt: float, sit: float) -> tuple[float, float]:
    """Total alkalinity as a function of [H+] (`x`), and its derivative,
    for the given DIC/TA/PO4/SiO3. The root finder drives this to zero."""
    x2 = x * x
    x3 = x2 * x
    a = x3 + k.k1p * x2 + k.k12p * x + k.k123p
    a2 = a * a
    da = 3.0 * x2 + 2.0 * k.k1p * x + k.k12p
    b = x2 + k.k1 * x + k.k12
    b2 = b * b
    db = 2.0 * x + k.k1

    # fn = hco3 + co3 + borate + oh + hpo4 + 2*po4 + silicate - hfree - hso4 - hf - h3po4 - ta
    fn = (
        k.k1 * x * dic / b
        + 2.0 * dic * k.k12 / b
        + k.bt / (1.0 + x / k.kb)
        + k.kw / x
        + pt * k.k12p * x / a
        + 2.0 * pt * k.k123p / a
        + sit / (1.0 + x / k.ksi)
        - x / k.c
        - k.st / (1.0 + k.ks / x / k.c)
        - k.ft / (1.0 + k.kf / x)
        - pt * x3 / a
        - ta
    )

    df = (
        ((k.k1 * dic * b) - k.k1 * x * dic * db) / b2
        - 2.0 * dic * k.k12 * db / b2
        - k.bt / k.kb / (1.0 + x / k.kb) ** 2
        - k.kw / x2
        + (pt * k.k12p * (a - x * da)) / a2
        - 2.0 * pt * k.k123p * da / a2
        - sit / k.ksi / (1.0 + x / k.ksi) ** 2
        - 1.0 / k.c
        + k.st * (1.0 + k.ks / x / k.c) ** (-2) * (k.ks / k.c / x2)
        + k.ft * (1.0 + k.kf / x) ** (-2) * k.kf / x2
        - pt * x2 * (3.0 * a - x * da) / a2
    )

    return fn, df


def _talk_dph(ph: float, k: _EquilibriumConstants, dic: float, ta: float, pt: float, sit: float) -> tuple[float, float]:
    """The alkalinity residual and its derivative w.r.t. pH (chain rule through H+ = 10**-pH)."""
    h = 10.0**-ph
    fn, dfdh = _talk(h, k, dic, ta, pt, sit)
    return fn, dfdh * (-_LN10 * h)


def _drtsafe(ph_lo: float, ph_hi: float, k: _EquilibriumConstants, dic: float, ta: float, pt: float, sit: float) -> float:
    """Newton-bisection hybrid root finder solving for pH directly (see module docstring for why)."""
    flo, _ = _talk_dph(ph_lo, k, dic, ta, pt, sit)
    fhi, _ = _talk_dph(ph_hi, k, dic, ta, pt, sit)
    check_bracket(flo, fhi, ph_lo, ph_hi)
    plo, phi = (ph_lo, ph_hi) if flo < 0.0 else (ph_hi, ph_lo)

    soln = 0.5 * (plo + phi)
    dp = abs(plo - phi)

    f, df = _talk_dph(soln, k, dic, ta, pt, sit)

    for _ in range(_MAXIT):
        leave_bracket = ((soln - phi) * df - f) * ((soln - plo) * df - f) >= 0.0
        dp_decrease = abs(2.0 * f) <= abs(dp * df)

        if leave_bracket or not dp_decrease:
            dp = 0.5 * (phi - plo)
            new_soln = plo + dp
            stalled = plo == new_soln
        else:
            dp = -f / df
            new_soln = soln + dp
            stalled = soln == new_soln
        soln = new_soln

        if stalled or abs(dp) < _XACC:
            return soln

        f, df = _talk_dph(soln, k, dic, ta, pt, sit)
        if f < 0.0:
            plo = soln
        else:
            phi = soln

    raise SolverConvergenceError(
        f"root finder did not converge within maxit={_MAXIT} iterations."
    )


def _drtsafe_layers(ph_lo, ph_hi, k: _EquilibriumConstants, dic, ta, pt, sit) -> np.ndarray:
    """`_drtsafe` for arrays: Newton-bisection in every layer at once, to the same tolerance."""
    lo, hi = np.array(ph_lo, dtype=float), np.array(ph_hi, dtype=float)
    flo, fhi = _talk_dph(lo, k, dic, ta, pt, sit)[0], _talk_dph(hi, k, dic, ta, pt, sit)[0]
    # Where the root has left a narrow bracket, use the full one (as `base.solve_near` does).
    outside = flo * fhi > 0.0
    if outside.any():
        lo, hi = np.where(outside, PH_LO, lo), np.where(outside, PH_HI, hi)
        flo, fhi = _talk_dph(lo, k, dic, ta, pt, sit)[0], _talk_dph(hi, k, dic, ta, pt, sit)[0]
        for i in np.flatnonzero(~(flo * fhi <= 0.0)):
            check_bracket(flo[i], fhi[i], lo[i], hi[i])
            raise SolverConvergenceError(f"the alkalinity residual is not finite in layer {i}.")
    below, above = np.where(flo < 0.0, lo, hi), np.where(flo < 0.0, hi, lo)  # residual < 0, >= 0
    ph = 0.5 * (below + above)
    for _ in range(_MAXIT):
        f, df = _talk_dph(ph, k, dic, ta, pt, sit)
        below, above = np.where(f < 0.0, ph, below), np.where(f < 0.0, above, ph)
        newton = ph - f / df
        inside = (newton - below) * (newton - above) <= 0.0
        new = np.where(inside, newton, 0.5 * (below + above))
        if np.all(np.abs(new - ph) < _XACC):
            return new
        ph = new
    raise SolverConvergenceError(f"root finder did not converge within maxit={_MAXIT} iterations.")


class KeiCO2PythonSolver(Solver):
    """Portable carbonate chemistry solver: pure numpy, no compiled extension required."""

    def co2calc_layers(self, ph_prev=None, **inputs) -> CarbonateState:
        """`Solver.co2calc_layers`, solving all the layers together (about 4 times faster for 30)."""
        given = {name: np.atleast_1d(np.asarray(v, dtype=float)) for name, v in inputs.items() if v is not None}
        n = max(a.size for a in given.values())
        water = Water(**{name: np.broadcast_to(a, (n,)) for name, a in given.items()})
        if ph_prev is None:
            lo, hi = np.full(n, PH_LO), np.full(n, PH_HI)
        else:
            lo, hi = ph_prev - PH_WINDOW, ph_prev + PH_WINDOW
        return self._solve(water, lo, hi)

    def _solve(self, water: Water, ph_lo: float, ph_hi: float) -> CarbonateState:
        # ca and mg only affect the omegas (see Solver.co2calc).
        temp, sal = water.temp, water.sal
        dic_mass = water.dic / MMOL_M3_PER_MOL_KG
        ta_mass = water.alk / MMOL_M3_PER_MOL_KG
        pt_mass = water.po4 / MMOL_M3_PER_MOL_KG
        sit_mass = water.sio3 / MMOL_M3_PER_MOL_KG
        xco2 = water.atm_co2 * 1e-6
        atm_pressure = water.atm_pressure

        # Arrays (co2calc_layers) can't be cached.
        k = (_equilibrium_constants.__wrapped__ if np.ndim(temp) else _equilibrium_constants)(temp, sal)
        if water.b is not None:
            # Override bt here, not inside _equilibrium_constants, so its
            # cache stays keyed on (temp, sal) alone.
            k = replace(k, bt=water.b)

        root = _drtsafe_layers if np.ndim(temp) else _drtsafe
        solved_ph = root(ph_lo, ph_hi, k, dic_mass, ta_mass, pt_mass, sit_mass)

        seawater = seawater_mol_kg(sal, mg=water.mg, ca=water.ca)
        htotal = 10.0**-solved_ph
        htotal2 = htotal * htotal
        denom = htotal2 + k.k1 * htotal + k.k12
        co2star_mass = dic_mass * htotal2 / denom
        co3_mass = dic_mass * k.k12 / denom
        co2starair_mass = xco2 * k.ff * atm_pressure
        dco2star_mass = co2starair_mass - co2star_mass
        pco2surf_atm = co2star_mass / k.ff
        dpco2_atm = pco2surf_atm - xco2 * atm_pressure
        oh_mass = k.kw / htotal

        return CarbonateState(
            ph=solved_ph,
            co2star=co2star_mass * MMOL_M3_PER_MOL_KG,
            dco2star=dco2star_mass * MMOL_M3_PER_MOL_KG,
            pco2surf=pco2surf_atm * 1e6,
            dpco2=dpco2_atm * 1e6,
            co3=co3_mass * MMOL_M3_PER_MOL_KG,
            oh=oh_mass * MMOL_M3_PER_MOL_KG,
            **omega_fields(seawater["Ca"], co3_mass, seawater["Mg"], oh_mass, temp, sal),
        )
