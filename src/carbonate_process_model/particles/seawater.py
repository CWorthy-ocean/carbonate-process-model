"""Seawater as a fluid: density and viscosity from temperature and salinity.

Sinking and aggregation see the water through three per-layer properties,
held in a `types.Fluid`: density rho_w [kg/m^3], dynamic viscosity mu_w
[Pa s] and temperature [K]. `fluid_from_ts` builds them from each layer's
temperature and salinity; `fluid_from_params` gives the old constant
values (Params.rho_w, mu_w, T_kelvin) in every layer.

Both functions take floats or arrays (broadcast) and return arrays.
"""

import numpy as np

from .types import Fluid


def seawater_viscosity(temp_c, salt):
    """Dynamic viscosity of seawater [Pa s] at 1 atm, T [deg C], S [g/kg].

    Sharqawy, Lienhard & Zubair (2010), Desalination and Water Treatment 16,
    354-380, eqs. 22-23:
        mu_w  = 4.2844e-5 + 1 / (0.157 (T + 64.993)^2 - 91.296)
        mu_sw = mu_w (1 + A s + B s^2),  s = S / 1000 [kg/kg]
        A = 1.541 + 1.998e-2 T - 9.52e-5 T^2
        B = 7.974 - 7.561e-2 T + 4.724e-4 T^2
    Valid 0-180 deg C, 0-150 g/kg (accuracy about 1.5%). Practical salinity
    is used for S (the two differ by under 0.5% in the open ocean).
    15 deg C, S 35: 1.22e-3 Pa s; pure water at 15 deg C: 1.138e-3.
    """
    t = np.asarray(temp_c, dtype=np.float64)
    s = np.asarray(salt, dtype=np.float64) * 1.0e-3
    mu_w = 4.2844e-5 + 1.0 / (0.157 * (t + 64.993) ** 2 - 91.296)
    a = 1.541 + 1.998e-2 * t - 9.52e-5 * t * t
    b = 7.974 - 7.561e-2 * t + 4.724e-4 * t * t
    return mu_w * (1.0 + a * s + b * s * s)


def seawater_density(temp_c, salt):
    """Density of seawater [kg/m^3] at 1 atm, T [deg C], practical salinity S.

    The international one-atmosphere equation of state, UNESCO (1981),
    Tenth report of the joint panel on oceanographic tables and standards,
    UNESCO Tech. Pap. Mar. Sci. 36; Millero & Poisson (1981), Deep-Sea
    Research 28A, 625-629:
        rho = rho_w(T) + S (0.824493 - 4.0899e-3 T + 7.6438e-5 T^2
                            - 8.2467e-7 T^3 + 5.3875e-9 T^4)
              + S^1.5 (-5.72466e-3 + 1.0227e-4 T - 1.6546e-6 T^2)
              + 4.8314e-4 S^2
    with rho_w(T) the SMOW density. 15 deg C, S 35: 1025.97; 0 deg C, S 0: 999.8426.
    """
    t = np.asarray(temp_c, dtype=np.float64)
    s = np.asarray(salt, dtype=np.float64)
    rho_w = (999.842594 + 6.793952e-2 * t - 9.095290e-3 * t ** 2 + 1.001685e-4 * t ** 3
             - 1.120083e-6 * t ** 4 + 6.536332e-9 * t ** 5)
    b = 0.824493 - 4.0899e-3 * t + 7.6438e-5 * t ** 2 - 8.2467e-7 * t ** 3 + 5.3875e-9 * t ** 4
    c = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * t ** 2
    return rho_w + b * s + c * s ** 1.5 + 4.8314e-4 * s * s


def fluid_from_ts(temp_c, salt):
    """Fluid(rho_w, mu_w, temp_k) from temperature [deg C] and salinity, per layer.

    temp_c and salt broadcast against each other; each field has their
    broadcast shape. ValueError if either is not finite, S < 0 or T <= -273.15.
    """
    t, s = np.broadcast_arrays(np.asarray(temp_c, dtype=np.float64),
                               np.asarray(salt, dtype=np.float64))
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(s))):
        raise ValueError("temperature and salinity must be finite")
    if np.any(s < 0.0) or np.any(t <= -273.15):
        raise ValueError("need salinity >= 0 and temperature above absolute zero")
    return Fluid(rho_w=seawater_density(t, s), mu_w=seawater_viscosity(t, s),
                 temp_k=t + 273.15)


def fluid_from_params(params, n_layers):
    """The constant fluid of Params (rho_w, mu_w, T_kelvin) in each of n_layers."""
    return Fluid(rho_w=np.full(n_layers, float(params.rho_w)),
                 mu_w=np.full(n_layers, float(params.mu_w)),
                 temp_k=np.full(n_layers, float(params.T_kelvin)))
