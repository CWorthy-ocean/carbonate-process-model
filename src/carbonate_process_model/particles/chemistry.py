"""Built-in seawater chemistry: Kw, hydroxide and brucite saturation state.

A host (this package's box model, or MARBL in ROMS) normally supplies the
saturation state of every mineral. This module is the particles model's own
brucite chemistry, used by solve_column, the namelist examples and the tests
when no host does. Ksp* is the same seawater calibration against PHREEQC as
chemistry.base.brucite_ksp_star (repeated here so the particles model stays
self-contained; keep the coefficients in step).
"""

import numpy as np

from . import constants as C

# ln Ksp* = c0 + c1/T + c2 ln T + (c3 + c4/T) sqrt(S) + c5 S, T in K, (mol/kg)^3.
BRUCITE_KSP_COEFFS = (
    -193.40493899870523, 4889.032158650502, 26.865242579844107,
    0.8884919610163706, -81.44342383226298, -0.018880884408645215,
)


def _kw_seawater(temp_c, salt):
    # Works on floats or arrays. Dickson & Riley / DOE Best Practices.
    TK = temp_c + 273.15
    with np.errstate(all="ignore"):
        logTK = np.log(TK)
        lnKw = (148.9802 - 13847.26 / TK - 23.6521 * logTK +
                (-5.977 + 118.67 / TK + 1.0495 * logTK) * np.sqrt(salt) -
                0.01615 * salt)
        Kw = np.exp(lnKw)
    return np.where((TK <= 0.0) | (salt < 0.0), 0.0, Kw)


def kw_seawater(temp_c, salt):
    """Seawater ion product Kw = [H+][OH-] [(mol/kg-SW)^2]."""
    return float(_kw_seawater(np.float64(temp_c), np.float64(salt)))


def _hydroxide_from_ph(temp_c, salt, ph, rho_w):
    Kw = _kw_seawater(temp_c, salt)
    h_molkg = np.power(10.0, -ph)
    with np.errstate(all="ignore"):
        oh = (Kw / h_molkg) * rho_w
    bad = (Kw <= 0.0) | (rho_w <= 0.0) | (h_molkg <= 0.0)
    return np.where(bad, 0.0, oh)


def hydroxide_from_ph(temp_c, salt, ph, rho_w):
    """[OH-] (mol/m^3) = (Kw / 10^(-pH)) * rho_w"""
    return float(_hydroxide_from_ph(np.float64(temp_c), np.float64(salt),
                                    np.float64(ph), np.float64(rho_w)))


def brucite_ksp_star(temp_c, salt):
    """Stoichiometric Ksp* of brucite in seawater [(mol/kg)^3]."""
    c0, c1, c2, c3, c4, c5 = BRUCITE_KSP_COEFFS
    tk = np.asarray(temp_c, dtype=np.float64) + 273.15
    s = np.asarray(salt, dtype=np.float64)
    return np.exp(c0 + c1 / tk + c2 * np.log(tk) + (c3 + c4 / tk) * np.sqrt(s) + c5 * s)


def brucite_omega_seawater(mg, temp_c, salt, ph, rho_w=C.rho_seawater_si):
    """Omega = Mg_T OH^2 / Ksp*, from Mg [mol/m^3], T [C], S and pH.

    OH [mol/kg] = Kw(T, S) / 10^-pH.
    """
    rho = float(rho_w)
    mg_kg = np.asarray(mg, dtype=np.float64) / rho
    oh_kg = _kw_seawater(np.asarray(temp_c, dtype=np.float64), np.asarray(salt, dtype=np.float64)) / np.power(10.0, -np.asarray(ph, dtype=np.float64))
    return mg_kg * oh_kg * oh_kg / brucite_ksp_star(temp_c, salt)
