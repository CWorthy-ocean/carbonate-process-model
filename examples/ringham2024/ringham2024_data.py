"""Ringham et al. (2024, Biogeosciences 21, 3551) NaOH-addition experiments, for the example notebooks.

Loaded from the paper's supplementary data (`examples/ringham2024/data/`), in
µmol/kg. Tanks: hourly series (interpolated by the authors) plus discrete
samples, with TA and DIC normalized to salinity, so evaporation and rain are
already removed. Aquaria: discrete pH and TA (DIC is the authors' CO2SYS
value from those two), not salinity-corrected, so evaporation is removed
here from the control's TA trend (`evaporation_rate`).

Their carbonate conventions: CO2SYS with Lueker et al. (2000) K1/K2, Dickson
(1990) KSO4, Lee et al. (2010) total borate (`LEE_BORATE`), total pH scale.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

_DIR = Path(__file__).parent / "data"

_TANK_COLUMNS = {
    "Days since NaOHh addition": "day", "Tank (Control = 1, Experiment = 2)": "tank",
    "Atm pCO2 (+/- 1.5%)": "atm_co2", "SW temp (degC)": "temp", "Sal": "sal", "DO %sat": "do_sat",
    "interpolated pHT": "ph", "interpolated nTA (umol/kg)": "nta", "interpolated nDIC (umol/kg)": "ndic",
    "CO2sys-calculated pCO2SW (uatm)": "pco2_sw", "CO2sys-calculated Omega_aragonite": "omega",
    # The two PMEL headings are swapped in the supplement: "nDIC" holds TA, "nTA" holds DIC
    # (as its column notes say, and as the values show).
    "Discrete nDIC (umol/kg), NOAA PMEL": "pmel_nta", "Discrete nTA (umol/kg), NOAA PMEL": "pmel_ndic",
    "Discrete nTASBU (umol/kg), Stony Brook University": "sbu_nta",
}
_AQUARIA_COLUMNS = {
    "Experiment": "experiment", "Days since NaOHh addition": "day", "SW Temp (degC)": "temp",
    "Salinity": "sal", "pHT": "ph", "Discrete TA (umol/kg)": "ta", "CO2sys-calculated DIC (umol/kg)": "dic",
    "CO2sys-calculated Omega_aragonite": "omega",
}


def lee_borate(sal: float) -> float:
    """Lee et al. (2010) total borate, mol/kg, for `Solver.co2calc`'s `b`."""
    return 432.6e-6 * sal / 35.0


def setups() -> pd.DataFrame:
    """One row per experiment: kind, surface, NaOH dose (µmol/kg TA), box
    depth (m), salinity and mean atmospheric CO2 (ppm) where reported."""
    return pd.read_csv(_DIR / "setups.csv", dtype={"experiment": str}).set_index("experiment")


def _sections() -> tuple[list[str], list[int], int]:
    lines = (_DIR / "supplementary_data.csv").read_text(encoding="latin-1").splitlines()
    tanks = [i for i, line in enumerate(lines) if line.startswith('"Date, Time"')]
    aquaria = next(i for i, line in enumerate(lines) if line.startswith("Experiment,"))
    return lines, tanks, aquaria


def load_tanks() -> pd.DataFrame:
    """Tank experiments, one row per hour per tank: `experiment`, `tank`
    ("control" or "dosed"), `day` since the dose, and the columns in
    `_TANK_COLUMNS` (normalized TA/DIC as `nta`/`ndic`, oxygen as `do_sat`, % saturation, the authors'
    water pCO2 as `pco2_sw`; discrete samples
    are NaN between samples)."""
    lines, starts, end = _sections()
    frames = []
    for a, b in zip(starts, starts[1:] + [end]):
        raw = pd.read_csv(io.StringIO("\n".join(lines[a:b])), na_values=["NaN"]).dropna(how="all")
        name = " ".join(part for part in str(raw["Experiment"].dropna().iloc[0]).replace(",", " ").split())
        frame = raw[list(_TANK_COLUMNS)].rename(columns=_TANK_COLUMNS).apply(pd.to_numeric, errors="coerce")
        # Each section lists the control's rows, then the dosed tank's. 39 rows inside the 9.5 FA B dosed
        # block (days 38.25-39.83) are coded 1 in the supplement; the running maximum restores them.
        frame["tank"] = frame["tank"].cummax().map({1: "control", 2: "dosed"})
        frames.append(frame.dropna(subset=["day"]).assign(experiment=name))
    return pd.concat(frames, ignore_index=True)[["experiment", *dict.fromkeys(["tank", *_TANK_COLUMNS.values()])]]


def load_aquaria() -> pd.DataFrame:
    """Aquaria discrete samples: `experiment`, `day`, `temp`, `sal`, `ph`,
    `ta` (as measured), the authors' `dic` and `omega`."""
    lines, _, start = _sections()
    raw = pd.read_csv(io.StringIO("\n".join(lines[start:])), na_values=["NaN"], dtype={"Experiment": str})
    frame = raw[list(_AQUARIA_COLUMNS)].rename(columns=_AQUARIA_COLUMNS).dropna(subset=["day"])
    frame["experiment"] = frame.experiment.str.replace(",", "")  # "8.5, still" -> "8.5 still", as in setups()
    return frame.reset_index(drop=True)


def load_aquaria_endpoints() -> pd.DataFrame:
    """Table S2 start, peak and end values for the 10.0-10.3 aquaria, which
    aren't in the time series."""
    return pd.read_csv(_DIR / "aquaria_endpoints.csv", dtype={"experiment": str}).set_index("experiment")


def evaporation_rate(aquaria: pd.DataFrame) -> float:
    """Fractional concentration per day from the control aquarium's TA:
    the slope of TA/TA(0) against time."""
    control = aquaria[aquaria.experiment == "Control"]
    return float(np.polyfit(control.day, control.ta / control.ta.iloc[0], 1)[0])


def remove_evaporation(aquaria: pd.DataFrame, rate: float) -> pd.DataFrame:
    """`aquaria` with `ta` divided by the concentration factor 1 + rate * day."""
    return aquaria.assign(ta=aquaria.ta / (1.0 + rate * aquaria.day))
