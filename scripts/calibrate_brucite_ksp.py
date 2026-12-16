"""Calibrate base.brucite_ksp_star against PHREEQC (pitzer.dat).

At each (T, S, ALK, DIC) grid point, PHREEQC gives total Mg2+, total OH- (free
OH- plus MgOH+) and its thermodynamic saturation ratio SR("Brucite"). The
stoichiometric Ksp* that makes total Mg2+ x total OH-^2 / Ksp* equal SR there
is Mg x OH^2 / SR. This fits

    ln Ksp* = c0 + c1/T + c2 ln T + (c3 + c4/T) sqrt(S) + c5 S      (T in K)

and prints the coefficients for base._BRUCITE_KSP_COEFFS, plus the fit error
and how much Ksp* varies with pH at fixed T and S.

Run: python scripts/calibrate_brucite_ksp.py
"""

import itertools

import numpy as np

from carbonate_process_model.chemistry.base import MMOL_M3_PER_MOL_KG, T0_KELVIN
from carbonate_process_model.chemistry.phreeqc_backend import PhreeqcSolver

TEMPS = np.arange(0.0, 36.0, 5.0)
SALS = np.arange(20.0, 41.0, 5.0)
# (ALK, DIC) pairs, µmol/kg at S 35: pH ~8.1 to ~10.8, including the low-DIC water left after
# alkalinity addition and CaCO3 precipitation.
ALK_DIC_UMOL_KG = ((2300.0, 2000.0), (2800.0, 2000.0), (3300.0, 2000.0), (4300.0, 2000.0), (5300.0, 2000.0),
                   (6000.0, 2000.0), (2000.0, 800.0), (1600.0, 300.0), (1500.0, 100.0))


def ksp_points():
    """(temp, sal, alk, pH, ln Ksp*) at every grid point."""
    solver = PhreeqcSolver()
    rows = []
    for temp, sal, (alk, dic) in itertools.product(TEMPS, SALS, ALK_DIC_UMOL_KG):
        scale = sal / 35.0  # keep DIC/ALK in proportion to salinity
        # A zero dose reports PHREEQC's own total Mg (state.mg), the same
        # basis as its omega_brucite.
        state = solver.dose(
            dic=dic * scale * MMOL_M3_PER_MOL_KG * 1e-6,
            alk=alk * scale * MMOL_M3_PER_MOL_KG * 1e-6,
            temp=float(temp), sal=float(sal), ph_lo=6.0, ph_hi=12.0,
            reagent="NaOH", moles_per_kg=0.0,
        )
        mg = state.mg / MMOL_M3_PER_MOL_KG
        oh = state.oh / MMOL_M3_PER_MOL_KG
        rows.append((temp, sal, alk, state.ph, np.log(mg * oh**2 / state.si_brucite)))
    return np.array(rows)


def design_matrix(temp, sal):
    tk = temp + T0_KELVIN
    sqrts = np.sqrt(sal)
    return np.column_stack([np.ones_like(tk), 1.0 / tk, np.log(tk), sqrts, sqrts / tk, sal])


def main():
    points = ksp_points()
    temp, sal, alk, ph, ln_ksp = points.T
    coeffs, *_ = np.linalg.lstsq(design_matrix(temp, sal), ln_ksp, rcond=None)
    residual = ln_ksp - design_matrix(temp, sal) @ coeffs

    print("_BRUCITE_KSP_COEFFS = (")
    print("    " + ", ".join(f"{float(c)!r}" for c in coeffs) + ",")
    print(")")
    print(f"points: {len(ln_ksp)}, pH {ph.min():.2f}-{ph.max():.2f}")
    print(f"fit error in Ksp*: rms {100 * np.sqrt(np.mean(residual**2)):.2f}%, "
          f"max {100 * np.max(np.abs(residual)):.2f}%")
    spread = [
        np.ptp(ln_ksp[(temp == t) & (sal == s)])
        for t, s in itertools.product(TEMPS, SALS)
    ]
    print(f"Ksp* variation with pH at fixed T, S: max {100 * max(spread):.2f}%")
    for lo, hi in ((8.0, 9.6), (9.6, 11.0)):
        band = (ph >= lo) & (ph < hi)
        rms, worst = np.sqrt(np.mean(residual[band] ** 2)), np.max(np.abs(residual[band]))
        print(f"  fit error at pH {lo}-{hi}: rms {100 * rms:.2f}%, max {100 * worst:.2f}%")
    print(f"Ksp* at 25 C, S 35: {np.exp(design_matrix(np.array([25.0]), np.array([35.0])) @ coeffs)[0]:.4e}")


if __name__ == "__main__":
    main()
