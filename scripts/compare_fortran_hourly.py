"""Remake the hourly tables in docs/validation_cases.md: the box model against the original Fortran.

Builds `reference_fortran/kei_CO2_test.f90` in a temporary folder, runs each case with it and with
`CarbonateBoxModel`, and prints the largest pH difference at any hour. Needs gfortran, and the
compiled engine (`make -C src/carbonate_process_model/chemistry f2py`) for its column:

    python scripts/compare_fortran_hourly.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from carbonate_process_model.box import CarbonateBoxModel
from carbonate_process_model.chemistry.kei_co2_fortran import KeiCO2FortranSolver
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver

FORTRAN = Path(__file__).parents[1] / "reference_fortran"
FRESH, SEA = (24.0, 0.05), (20.0, 35.0)  # degC, salinity; the driver's own is FRESH
# case: (water, schmidt_model, piston_model, wind m/s, DIC, ALK mmol/m^3, days, the driver's dilution per day)
CASES = {
    5: (FRESH, 2, 1, 4.0, 2500.0, 2000.0, 2, 0.05), 6: (FRESH, 2, 9, 15.0, 2200.0, 2200.0, 1, 0.0),
    7: (FRESH, 0, 2, 10.0, 1800.0, 2400.0, 2, 0.2),
    8: (SEA, 2, 1, 4.0, 2500.0, 2000.0, 2, 0.05), 9: (SEA, 2, 9, 15.0, 2200.0, 2200.0, 1, 0.0),
    10: (SEA, 0, 2, 10.0, 1800.0, 2400.0, 2, 0.2),
}


def build(folder: Path, temp: float, sal: float) -> Path:
    """The test driver, compiled for water of `temp` and `sal` (it has no arguments for them)."""
    driver = (FORTRAN / "kei_CO2_test.f90").read_text()
    for old, new in (("temp = 24. ", f"temp = {temp} "), ("salinity = 0.05 ", f"salinity = {sal} ")):
        if driver.count(old) != 1:
            raise ValueError(f"kei_CO2_test.f90 no longer has {old!r} once.")
        driver = driver.replace(old, new)
    folder.mkdir()
    (folder / "driver.f90").write_text(driver)
    subprocess.run(["gfortran", "-O0", "-o", "driver", FORTRAN / "kei_CO2.f90", "driver.f90"], cwd=folder, check=True)
    return folder / "driver"


def fortran_ph(driver: Path, *arguments) -> np.ndarray:
    """The driver's pH, one value per hour."""
    out = subprocess.run([driver, *map(str, arguments)], capture_output=True, text=True, check=True).stdout
    return np.array([float(line.split(",")[-1]) for line in out.splitlines()])


def box_ph(solver, water, schmidt, piston, wind, dic, alk, days, d) -> np.ndarray:
    """The box model's pH, set up as the driver is: hourly steps, its rounded dilution, DIC mixed toward ALK."""
    temp, sal = water
    model = CarbonateBoxModel(solver, cell_depth=5.0, dt=3600.0, dilution=-24.0 * math.log(1.0 - round(d / 24.0, 3)))
    return model.run(days=days, dic0=dic, alk=alk, temp=temp, sal=sal, wind=wind, po4=0.005, sio3=sal, atm_co2=420.0,
                     schmidt_model=schmidt, piston_model=piston, dic_background=alk)["ph"].to_numpy()


def main():
    print("| Case | T (°C), S | schmidt/piston model | wind (m/s) | DIC₀ | ALK | days | dilution/day "
          "| max \\|Δ pH\\|, Fortran engine | max \\|Δ pH\\|, Python engine |\n" + "|---" * 10 + "|")
    with tempfile.TemporaryDirectory() as tmp:
        drivers = {water: build(Path(tmp) / name, *water) for name, water in (("fresh", FRESH), ("sea", SEA))}
        for case, (water, schmidt, piston, wind, dic, alk, days, d) in CASES.items():
            theirs = fortran_ph(drivers[water], schmidt, piston, wind, dic, alk, days, d)
            gaps = [np.abs(box_ph(solver, water, schmidt, piston, wind, dic, alk, days, d) - theirs).max()
                    for solver in (KeiCO2FortranSolver(), KeiCO2PythonSolver())]
            print(f"| {case} | {water[0]:g}, {water[1]:g} | {schmidt} / {piston} | {wind:g} | {dic:g} | {alk:g} "
                  f"| {days} | {d:g} | {gaps[0]:.1e} | {gaps[1]:.1e} |")


if __name__ == "__main__":
    main()
