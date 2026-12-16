# Solver validation cases

Single-shot carbonate chemistry cases used to check
`carbonate_process_model` solver backends against expected behavior. Each case calls
`co2calc_row` directly (via `KeiCO2FortranSolver`) for one point in
DIC/ALK/temp/sal space — no time-stepping or air-sea flux involved.

## Units

Case values below are given in µmol/kg (the standard oceanographic
convention). `co2calc_row` itself takes DIC/ALK as volumetric
mmol/m³ (`dic_in`, `ta_in`) and converts internally to mass-basis mol/kg
using a *hardcoded* density constant, `rho_sw = 4.1/3.996 ≈ 1.026`
(not a real temperature/salinity-dependent density). To get a case's
intended mol/kg values into the solver correctly, multiply by that same
constant before calling: `dic_in = dic_umol_per_kg * rho_sw` (and likewise
for `ta_in`).

## Forcing common to all cases

- PO4 = 0, SiO3 = 0
- atm CO2 = 420 ppm, atm pressure = 1.0 atm
- pH search bracket: `ph_lo=4.0, ph_hi=10.0` (`KeiCO2FortranSolver`'s defaults; every case
  below is compared against it, so this doc uses its bracket throughout even though
  `Solver.co2calc`'s own default `ph_hi` is now 13.0 -- see Case 4 below for why
  `KeiCO2FortranSolver` keeps the narrower one)

## Cases

| Case | T (°C) | S (PSU) | DIC (µmol/kg) | ALK (µmol/kg) | `co2calc_row` pH | `KeiCO2PythonSolver` pH | PyCO2SYS pH | PyCO2SYS Ω(arag) |
|---|---|---|---|---|---|---|---|---|
| 1 | 20 | 35 | 2000 | 2300 | 8.121709 | 8.121882 | 8.1219 | 3.29 |
| 2 | 20 | 35 | 2000 | 2600 | 8.480223 | 8.480426 | 8.4805 | 6.63 |
| 3 | 20 | 35 | 2000 | 4000 | 9.531705 | 9.528741 | 9.5294 | 23.4 |

`KeiCO2PythonSolver` (`src/carbonate_process_model/chemistry/kei_co2_python.py`) is a
pure-numpy implementation of the same carbonate chemistry, with its own
root finder. As of the Lueker/Dickson/Keeling (2000) K1/K2 switch (see
below), both `KeiCO2PythonSolver` and `co2calc_row` (via
`KeiCO2FortranSolver`) share the same equilibrium-constant formulas as
`PyCO2SYSSolver`'s own default (`opt_k_carbonic=10`), so all three now
agree far more tightly than the ~0.01 pH gap a genuine equilibrium-constant
choice difference would produce. Cases 1 and 2 differ from `co2calc_row`
by ~2e-4, almost all of it total borate: `KeiCO2PythonSolver` uses the
Millero et al. (2008) composition every backend shares (0.0004152 mol/kg
at S=35), while the compiled Fortran keeps Uppstrom (1974) (0.0004157) and
has no borate input to override (before that change the two agreed to
~2e-5, float32 vs. float64 roundoff). Case 3 differs by ~3e-3:
`KeiCO2PythonSolver` converges to the true root, while `co2calc_row`'s
absolute, linear-[H+] convergence tolerance stops just short of it. Still agreement
at the ~1e-3 pH level or better, just not bit-for-bit with `co2calc_row`'s
own partially-converged answer — see Case 4 below, where this same
distinction is much larger and easier to see.

Agreement with PyCO2SYS is now within ~2e-5 to 7e-4 pH across all three
cases (down from ~0.01 before the K1/K2 switch), since `kei_co2_python`
and PyCO2SYS now use the identical carbonic-acid dissociation formula and
the same seawater totals (borate, sulfate, fluoride, calcium) -- the small
residual left is from the handful of other equilibrium constants (KB, KW,
...) not being bit-identical between the two implementations, not a
parameterization choice. Case 1's
Ω(aragonite) = 3.29 falls inside the expected 3–3.5 band.

### Why Lueker/Dickson/Keeling (2000), not Mehrbach refit by Dickson & Millero (1987)

`kei_co2_python.py`/`kei_CO2.f90` originally used the Mehrbach et al.
(1973) data as refit by Dickson & Millero (1987), on the *seawater* pH
scale (`PyCO2SYS`'s `opt_k_carbonic=4`) -- see `examples/tour/composition_sweep_oae_demo.ipynb`
Section 1 for the fuller K1/K2 comparison this is drawn from. Two reasons
this changed to Lueker, Dickson & Keeling (2000) (`opt_k_carbonic=10`,
fit directly on the *total* pH scale):

1. It's CWorthy's own MARBL's choice (`marbl_co2calc_mod.F90`), and MARBL's
   other equilibrium constants (KB, KW, K1P/K2P/K3P, KSi, KS, KF) are the
   same Millero (1995)/DOE(1994)/Dickson(1990) formulas `kei_co2_python`
   already used -- switching K1/K2 to match makes this solver's carbonate
   chemistry match what CWorthy's ocean model actually runs, not just a
   generic literature choice.
2. Those same auxiliary constants (KB, KW, KF) are total-scale by
   construction (KW's formula has an SWS-to-total correction
   baked in, as a fixed −0.015 in ln KW; KF's is computed), so pairing them with the old K1/K2 (native
   seawater scale) was a latent internal scale mismatch. Lueker/Dickson/
   Keeling (2000) is native total-scale, matching the rest of the set --
   confirmed by `KeiCO2PythonSolver` now reproducing
   `PyCO2SYSSolver(opt_k_carbonic=10)` to ~0.0001 pH across a 0-30°C sweep,
   versus a real, temperature-dependent ~0.005-0.0075 pH gap against that
   same PyCO2SYS configuration beforehand.

## `[CO3--]` output

`CarbonateState` also carries `co3` (carbonate ion, mmol/m³), needed by
anything downstream that computes saturation state (Ω) or particle
dissolution. It's derived from the same equilibrium constants and root as
pH, so it inherits the same cross-backend gap (Cases 1-2: the borate
difference above; Case 3: the Fortran's early stop):

| Case | `KeiCO2PythonSolver` CO3 (mmol/m³) | `KeiCO2FortranSolver` CO3 (mmol/m³) | relative gap |
|---|---|---|---|
| 1 | 216.99 | 216.91 | 0.036% |
| 2 | 437.37 | 437.21 | 0.037% |
| 3 | 1543.43 | 1546.04 | 0.169% |

`KeiCO2FortranSolver` computes `co3` from `co2calc_row`'s own K1/K2
(exposed as module-level outputs in `_kei_co2.pyf`, alongside `co2calc_row`
itself), not a Python reimplementation of the equilibrium constants --
it stays a pure Fortran wrapper, with no carbonate-chemistry math of its
own in Python.

## Case 4: ALK = 6000 µmol/kg

DIC=2000, ALK=6000 (same T/S as above) is dropped from the main table
because its true pH (≈10.63, per PyCO2SYS) sits outside the default
`[ph_lo, ph_hi] = [4, 10]` bracket — both ends of the bracket land on the
same side of zero, so there's no sign change for a root finder to bracket.
`co2calc_row`'s root finder doesn't check for this before iterating, so it
silently converges to a value pinned at one bound (pH≈4.0) instead of
failing loudly. `KeiCO2FortranSolver.co2calc` catches this after the
fact, by checking whether the *returned* pH lands suspiciously close to
`ph_lo` or `ph_hi` (the compiled Fortran gives it no other way to tell),
and raises `SolverConvergenceError` instead of returning it.
`KeiCO2PythonSolver` checks the actual bracketing condition directly
instead — the alkalinity residual has the same sign at both ends — and
raises before iterating at all. Either way: any case whose true pH may
sit outside `[4, 10]` should pass a wider bracket explicitly, and expect
this exception if the true root is still out of range.

**Widening the bracket only resolves it for `KeiCO2PythonSolver`.** With
`co2calc_row`'s own root finder, widening to `ph_hi=12` gets into the
right neighborhood (pH≈10.02) but doesn't reach the true root (10.63) —
and this isn't a float32-precision issue. The cause: its convergence
tolerance (`xacc`) is an absolute bound on the *step size in [H+]*
(mol/kg). That's fine resolution at ordinary ocean pH (H+ ~ 1e-8), but at
pH≈10.6, H+ ≈ 2e-11 is already smaller than `xacc=1e-10` itself — the
linear step in [H+] falls below `xacc`, falsely signaling convergence
while the bracket is still ~4x away from the true root.

`KeiCO2PythonSolver` avoids this by solving for pH directly instead of
for [H+]: a fixed tolerance in pH stays meaningful at any pH. With
`ph_hi=14`, it converges to pH=10.6304, matching PyCO2SYS. (At the
default `[4, 10]` bracket it still correctly raises
`SolverConvergenceError`, since the true root really is outside that
range.)

This is also why Cases 2 and 3 above don't bit-match `co2calc_row`:
`co2calc_row` has this same early-stop behavior at ordinary pH too, just
to a much smaller degree (3e-4 to 3e-3 pH vs. the ~0.6 pH gap here).
`KeiCO2FortranSolver` — the compiled wrapper around the Fortran binary —
is unaffected either way, since it runs `co2calc_row` directly.

## Hourly time-stepping validation

These cases check the box model's whole trajectory, hour by hour, against the original Fortran's own
test program (`reference_fortran/kei_CO2_test.f90`). Remake the table at any time with

```bash
python scripts/compare_fortran_hourly.py
```

which builds the program (it needs `gfortran` and the compiled Fortran engine) and runs both. Last run
December 2026:

| Case | T (°C), S | schmidt/piston model | wind (m/s) | DIC₀ | ALK | days | dilution/day | max \|Δ pH\|, Fortran engine | max \|Δ pH\|, Python engine |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 24, 0.05 | 2 / 1 | 4 | 2500 | 2000 | 2 | 0.05 | 2.4e-06 | 2.6e-06 |
| 6 | 24, 0.05 | 2 / 9 | 15 | 2200 | 2200 | 1 | 0 | 1.9e-06 | 4.0e-06 |
| 7 | 24, 0.05 | 0 / 2 | 10 | 1800 | 2400 | 2 | 0.2 | 6.9e-04 | 3.3e-04 |
| 8 | 20, 35 | 2 / 1 | 4 | 2500 | 2000 | 2 | 0.05 | 3.3e-06 | 8.5e-06 |
| 9 | 20, 35 | 2 / 9 | 15 | 2200 | 2200 | 1 | 0 | 5.2e-06 | 8.6e-05 |
| 10 | 20, 35 | 0 / 2 | 10 | 1800 | 2400 | 2 | 0.2 | 4.2e-05 | 1.9e-04 |

"Fortran engine" is the box model with `KeiCO2FortranSolver`, and "Python engine" with
`KeiCO2PythonSolver`. Every case has PO4 = 0.005 mmol/m³, SiO3 equal to the salinity (mmol/m³), 420 ppm
CO₂, 1 atm and a 5 m deep box, as in the test program. That program's water is fixed at 24 °C and
S = 0.05; for cases 8-10 the script changes it to seawater.

Differences near 1e-6 are 32-bit against 64-bit rounding. The larger ones have two causes:

- **Where the pH solve stops** (cases 7 and 10, which reach high pH). The Fortran stops just short of the
  root, as in Cases 2-4 above, so its answer depends on the pH bracket it starts from. The box model's
  first solve uses 4-13 to cover OAE-range alkalinity, where the program uses 4-10. The Python engine
  finds the true root.
- **Total borate** (cases 8-10 with the Python engine). The package uses Millero et al. (2008), 0.12%
  below the Fortran's Uppström (1974).

With the program's bracket and borate instead, the Fortran engine is within 1.1e-5 in every case. The Python
engine is within 1e-5 except in cases 7 and 10 (3.4e-4 and 1.4e-4), where it finds the true root.

Three settings make the box model behave as the program does:

- **Hourly steps:** `dt=3600`; the default is 15 minutes.
- **Mixing toward ALK:** the program mixes DIC toward a background with DIC = ALK, so
  `dic_background=alk`. The default is the initial DIC.
- **Its rounded dilution:** the program turns its per-day value `d` into an hourly fraction, `d/24`
  rounded to three decimals. The box model's `dilution` is a rate, exact for any step, so
  `dilution = −24·ln(1 − round(d/24, 3))`.

**Wanninkhof (1992) below 3 m/s differs on purpose.** There the Fortran changes the Schmidt-number
exponent from 0.5 to 0.66, which Wanninkhof (1992) does not, so `gas_transfer.py` doesn't either. Cases 5
and 8 use 4 m/s for that reason. At 2 m/s the pH differs by up to 2.6e-3 in fresh water and 7e-5 in seawater.
