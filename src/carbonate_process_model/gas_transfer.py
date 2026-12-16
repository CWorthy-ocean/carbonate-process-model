"""Air-sea CO2 gas-transfer (piston) velocity.

    k = k_ref(U10) * (Sc / Sc_ref)^(-n)

where k_ref(U10) is a published wind-speed relation (cm/h) for a reference
Schmidt number Sc_ref (600 or 660), Sc is CO2's Schmidt number at the
water's temperature and salinity, and n = 1/2 for a wavy surface (2/3 for a
smooth one, used only by Liss & Merlivat below 3.6 m/s).

`schmidt_model` (CO2's Schmidt number):
    0  Wanninkhof (1992) seawater (S = 35) polynomial in temperature
    2  the same, scaled by (0.9 + S/350): x0.9 fresh to x1.0 at S = 35 (KEI default)

`piston_model` (the wind relation) is chosen by name from `GAS_TRANSFER_MODELS`
below, the one list of every option. The default is `DEFAULT_GAS_TRANSFER`,
Wanninkhof (2014), as MARBL uses. KEI's option numbers work too. A run
records the one it used: the box in its `gas_transfer` output column, the
water column in its output's attributes.

Ported from KEI's `aed_gas_piston_velocity` (reference_fortran/kei_CO2.f90),
keeping its option numbers. Changes from it: the default is Wanninkhof (2014),
where KEI's is Wanninkhof (1992); options for other gases and
for rivers/estuaries are dropped, Wanninkhof (1992) uses n = 1/2 at every
wind speed (KEI switched to 0.66 below 3 m/s, which W92 does not), and Liss &
Merlivat use their published 3.6 m/s break and 2/3 exponent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Callable

_ROUGH_LENGTH = 0.000114  # m, momentum roughness length for the wind-height correction
_CM_PER_H = 1.0 / 3.6e5  # m/s per cm/h


@dataclass(frozen=True)
class GasTransferModel:
    """One wind relation: `k_cm_h(u10, sc)` is k in cm/h for the 10 m wind
    (m/s) and CO2's Schmidt number; `kei_number` is its KEI option number."""

    kei_number: int
    reference: str
    formula: str
    k_cm_h: Callable[[float, float], float]


def _liss_merlivat(u10: float, sc: float) -> float:
    if u10 <= 3.6:
        return 0.17 * u10 * (sc / 600.0) ** (-2.0 / 3.0)
    if u10 <= 13.0:
        return (2.85 * u10 - 9.65) * (sc / 600.0) ** -0.5
    return (5.9 * u10 - 49.3) * (sc / 600.0) ** -0.5


# Every gas-transfer option. To add one, add it here.
GAS_TRANSFER_MODELS = {
    "wanninkhof2014": GasTransferModel(
        2, "Wanninkhof (2014), as MARBL", "0.251 U10^2 (Sc/660)^-1/2",
        lambda u10, sc: 0.251 * u10**2 * (sc / 660.0) ** -0.5),
    "wanninkhof1992": GasTransferModel(
        1, "Wanninkhof (1992), KEI's default", "0.31 U10^2 (Sc/660)^-1/2",
        lambda u10, sc: 0.31 * u10**2 * (sc / 660.0) ** -0.5),
    "ho2011": GasTransferModel(
        3, "Ho et al. (2011)", "0.26 U10^2 (Sc/600)^-1/2",
        lambda u10, sc: 0.26 * u10**2 * (sc / 600.0) ** -0.5),
    "liss_merlivat1986": GasTransferModel(
        9, "Liss & Merlivat (1986)", "piecewise linear in U10; (Sc/600)^-2/3 below 3.6 m/s, else ^-1/2",
        _liss_merlivat),
}
DEFAULT_GAS_TRANSFER = "wanninkhof2014"


def gas_transfer_name(piston_model: str | int) -> str:
    """The `GAS_TRANSFER_MODELS` name for `piston_model`, a name or a KEI number."""
    for name, model in GAS_TRANSFER_MODELS.items():
        if piston_model == name or piston_model == model.kei_number:
            return name
    options = ", ".join(f"{name!r} ({m.kei_number})" for name, m in GAS_TRANSFER_MODELS.items())
    raise ValueError(f"unknown piston_model {piston_model!r}; the options are {options}")


def schmidt_number(temp: float, sal: float = 35.0, model: int = 2) -> float:
    """CO2's Schmidt number at `temp` (degC, 0-38) and `sal` (0-75)."""
    seawater = 2073.1 - 125.62 * temp + 3.6276 * temp**2 - 0.043219 * temp**3  # Wanninkhof (1992)
    if model == 0:
        return seawater
    if model == 2:
        return (0.9 + sal / 350.0) * seawater
    raise ValueError(f"unknown schmidt_model {model!r} (expected 0 or 2)")


def piston_velocity(
    wind: float, temp: float, sal: float, wshgt: float = 10.0, schmidt_model: int = 2,
    piston_model: str | int = DEFAULT_GAS_TRANSFER,
) -> float:
    """CO2 transfer velocity, m/s, for wind speed `wind` (m/s) measured at
    height `wshgt` (m), at `temp` (degC) and `sal`. `piston_model`: a name (or
    KEI number) from `GAS_TRANSFER_MODELS`. Temperature and salinity are
    clamped to the Schmidt fit's range, 0-38 degC and 0-75."""
    temp = min(max(temp, 0.0), 38.0)
    sal = min(max(sal, 0.0), 75.0)
    u10 = wind * math.log(10.0 / _ROUGH_LENGTH) / math.log(wshgt / _ROUGH_LENGTH)  # log-profile to 10 m
    sc = schmidt_number(temp, sal, model=schmidt_model)

    k = GAS_TRANSFER_MODELS[gas_transfer_name(piston_model)].k_cm_h(u10, sc)
    return k * _CM_PER_H
