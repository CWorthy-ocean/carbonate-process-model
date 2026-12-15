"""Air-sea CO2 gas-transfer (piston) velocity.

    k = k_ref(U10) * (Sc / Sc_ref)^(-n)

where k_ref(U10) is a published wind-speed relation (cm/h) for a reference
Schmidt number Sc_ref (600 or 660), Sc is CO2's Schmidt number at the
water's temperature and salinity, and n = 1/2 for a wavy surface (2/3 for a
smooth one, used only by Liss & Merlivat below 3.6 m/s).

`schmidt_model` (CO2's Schmidt number):
    0  Wanninkhof (1992) seawater (S = 35) polynomial in temperature
    2  the same, scaled by (0.9 + S/350): x0.9 fresh to x1.0 at S = 35 (KEI default)

`piston_model` (wind relation, U10 in m/s, k in cm/h):
    1  Wanninkhof (1992):  0.31 U10^2 (Sc/660)^-1/2 (KEI default)
    2  Wanninkhof (2014):  0.251 U10^2 (Sc/660)^-1/2 (MARBL's)
    3  Ho et al. (2011):   0.26 U10^2 (Sc/600)^-1/2
    9  Liss & Merlivat (1986), piecewise linear in U10; (Sc/600)^-2/3 below 3.6 m/s

Ported from KEI's `aed_gas_piston_velocity` (reference_fortran/kei_CO2.f90),
keeping its option numbers. Changes from it: options for other gases and
for rivers/estuaries are dropped, Wanninkhof (1992) uses n = 1/2 at every
wind speed (KEI switched to 0.66 below 3 m/s, which W92 does not), and Liss &
Merlivat use their published 3.6 m/s break and 2/3 exponent.
"""

from __future__ import annotations

import math

_ROUGH_LENGTH = 0.000114  # m, momentum roughness length for the wind-height correction
_CM_PER_H = 1.0 / 3.6e5  # m/s per cm/h


def schmidt_number(temp: float, sal: float = 35.0, model: int = 2) -> float:
    """CO2's Schmidt number at `temp` (degC, 0-38) and `sal` (0-75)."""
    seawater = 2073.1 - 125.62 * temp + 3.6276 * temp**2 - 0.043219 * temp**3  # Wanninkhof (1992)
    if model == 0:
        return seawater
    if model == 2:
        return (0.9 + sal / 350.0) * seawater
    raise ValueError(f"unknown schmidt_model {model!r} (expected 0 or 2)")


def piston_velocity(
    wind: float, temp: float, sal: float, wshgt: float = 10.0, schmidt_model: int = 2, piston_model: int = 1,
) -> float:
    """CO2 transfer velocity, m/s, for wind speed `wind` (m/s) measured at
    height `wshgt` (m), at `temp` (degC) and `sal`. Temperature and salinity
    are clamped to the Schmidt fit's range, 0-38 degC and 0-75."""
    temp = min(max(temp, 0.0), 38.0)
    sal = min(max(sal, 0.0), 75.0)
    u10 = wind * math.log(10.0 / _ROUGH_LENGTH) / math.log(wshgt / _ROUGH_LENGTH)  # log-profile to 10 m
    sc = schmidt_number(temp, sal, model=schmidt_model)

    if piston_model == 1:
        k = 0.31 * u10**2 * (sc / 660.0) ** -0.5
    elif piston_model == 2:
        k = 0.251 * u10**2 * (sc / 660.0) ** -0.5
    elif piston_model == 3:
        k = 0.26 * u10**2 * (sc / 600.0) ** -0.5
    elif piston_model == 9:
        if u10 <= 3.6:
            k = 0.17 * u10 * (sc / 600.0) ** (-2.0 / 3.0)
        elif u10 <= 13.0:
            k = (2.85 * u10 - 9.65) * (sc / 600.0) ** -0.5
        else:
            k = (5.9 * u10 - 49.3) * (sc / 600.0) ** -0.5
    else:
        raise ValueError(f"unknown piston_model {piston_model!r} (expected 1, 2, 3 or 9)")
    return k * _CM_PER_H
