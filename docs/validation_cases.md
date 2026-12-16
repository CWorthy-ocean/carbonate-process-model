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
   construction (KW's formula has an explicit SWS-to-total correction
   baked in; KF's likewise), so pairing them with the old K1/K2 (native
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

`CarbonateBoxModel.run` (`src/carbonate_process_model/box.py`) steps the model
hourly in these cases (`dt=3600`; the default is 15 min): each hour it solves the carbonate system (narrowing the pH search
bracket to the previous hour's solution ± 0.25, matching the reference's
own behavior — only the first hour uses the wide `[4, 10]` bracket),
computes air-sea CO2 flux via `gas_transfer.piston_velocity`, updates DIC
from that flux, then applies dilution mixing. `gas_transfer.py`
implemented all 7 `schmidt_model` cases and all 9 `piston_model` cases
from the reference when these were run; it now has 2 and 4, and its default is Wanninkhof (2014),
`piston_model` 2. The cases name theirs.

Dilution differs in two deliberate ways. First, the reference driver mixes DIC toward ALK
(its end-member has DIC = ALK); `CarbonateBoxModel` mixes toward `dic_background`, by default
the initial DIC, so pass `dic_background=alk` to reproduce the driver. Second, the driver converts its
per-day argument `d` to an hourly fraction `d/24` rounded to the nearest
thousandth. `CarbonateBoxModel` treats `dilution` as a rate and mixes in
`1 − exp(−dilution·dt/1 day)` per step, exact for any `dt`. To reproduce the
driver's trajectory, pass `dilution = −24·ln(1 − round(d/24, 3))`: 0.04804
for `d = 0.05` and 0.19277 for `d = 0.2`. The cases below were checked that
way, with `dic_background=alk`; passing `d` itself changes pH by up to 1.6e-3 (case 5) and 9e-3
(case 7) over two days.

Common forcing for all cases below (matching the reference test driver's
hardcoded values): T=24°C, S=0.05 PSU (fresh water), PO4=0.005, SiO3=0.05,
atm CO2=420 ppm, atm pressure=1.0 atm, current velocity=0.5 m/s, cell
depth=5 m, wind sensor height=10 m.

Each case is checked against the actual compiled `kei_CO2_test.exe`
(`reference_fortran/Makefile`) run with the same arguments, hour-by-hour,
not just at a final timestep — the whole trajectory has to track, not just
land in the same place.

| Case | schmidt/piston model | wind (m/s) | DIC₀ | ALK | days | dilution/day | max \|Δ pH\| (f2py backend) | max \|Δ pH\| (pure-numpy backend) |
|---|---|---|---|---|---|---|---|---|
| 5 | 2 / 1 | 2.0 | 2500 | 2000 | 2 | 0.05 | 2.9e-6 | 2.1e-6 |
| 6 | 2 / 9 | 15.0 | 2200 | 2200 | 1 | 0.0 | 4.3e-6 | 4.3e-6 |
| 7 | 0 / 2 | 10.0 | 1800 | 2400 | 2 | 0.2 | 4.8e-6 | 3.8e-4 |

`KeiCO2FortranSolver` agrees with the Fortran reference to ~1e-6
throughout, consistent with float32 vs. float64 roundoff accumulated
hourly, not a real discrepancy. `KeiCO2PythonSolver` runs the same
`CarbonateBoxModel.run` loop, backed by its pure-numpy solver: cases 5
and 6 land in the same ~1e-6 range, but case 7 (which runs up near pH
8.8) picks up the same early-stop gap as single-shot Cases 2/3 above,
accumulated hourly to 3.8e-4 — still small in absolute pH terms, and
reflecting `KeiCO2PythonSolver` tracking the true root rather than
`co2calc_row`'s partially-converged answer (see Case 4 above).

Cases are chosen to exercise the following: 5's low wind hits `piston_model=1`'s
`windsp<3` branch (`x=0.66` instead of `0.50`), 6's high wind hits
`piston_model=9`'s `windsp>=13` branch (plus zero dilution), and 7 uses
`schmidt_model=0` (pure Wanninkhof 1992 CO2, no salinity term) paired with
`piston_model=2`.

## Hourly time-stepping validation, seawater T/S

Cases 5-7 above all run at T=24°C, S=0.05 PSU (fresh water) because
that's what the reference test driver hardcodes — its own smoke-test
setup, not a CLI argument, and not chosen to represent any particular
ocean scenario. At S=0.05, `schmidt_model=2`'s salinity term
(`0.9 + sal/350`) is negligible (`sal/350 ≈ 0.00014`), so those cases
barely exercise the salinity dependence in `gas_transfer.schmidt_number`.

Cases 8-10 below rerun the exact same schmidt/piston/wind/DIC/ALK/days/
dilution configurations as 5-7, but at T=20°C, S=35 PSU (matching case
2's T/S from the single-shot section above), to confirm the port also
holds at realistic ocean salinity. The Fortran reference values here come
from rebuilding the test driver with its hardcoded temp/salinity (and
SIO3, which it ties to salinity) changed to 20/35; the committed source
still has the original 24/0.05 values.

| Case | schmidt/piston model | wind (m/s) | DIC₀ | ALK | days | dilution/day | max \|Δ pH\| (f2py backend) | max \|Δ pH\| (pure-numpy backend) |
|---|---|---|---|---|---|---|---|---|
| 8 | 2 / 1 | 2.0 | 2500 | 2000 | 2 | 0.05 | 2.4e-6 | 2.3e-6 |
| 9 | 2 / 9 | 15.0 | 2200 | 2200 | 1 | 0.0 | 1.9e-6 | 7.7e-6 |
| 10 | 0 / 2 | 10.0 | 1800 | 2400 | 2 | 0.2 | 4.8e-6 | 1.4e-4 |

As with case 7, case 10 (same schmidt/piston/wind/DIC/ALK as 7, just at
ocean T/S) picks up the same early-stop gap between `KeiCO2PythonSolver`'s
true root and `co2calc_row`'s partially-converged answer, at a similar
magnitude (1.4e-4 vs. 3.8e-4 — both small in absolute pH terms). Cases 8
and 9 stay at ~1e-6, same as their freshwater counterparts —
`KeiCO2FortranSolver` agrees with the Fortran reference to ~1e-6 across
all three, confirming the earlier freshwater agreement wasn't an
artifact of the degenerate salinity term.

## Hourly cases under the current defaults

The tables above were produced with the Fortran driver's own settings. Two current defaults
differ from that driver on purpose, and each moves some cases:

- **First-hour pH bracket 4–13, not the driver's 4–10** (`base.PH_HI`), so the first solve
  covers OAE-range alkalinity (pH above 10). Where `co2calc_row`'s Newton–bisection stops short
  of the root, a different bracket lands on a slightly different answer, and later hours carry
  it forward. This accounts for all of `KeiCO2FortranSolver`'s change in cases 7 and 10.
- **Millero et al. (2008) total borate, 0.12% above the driver's Uppström (1974) value** (the
  shared seawater composition; see `docs/solver_deviations.md`). It matters only at S=35, and
  accounts for `KeiCO2PythonSolver`'s change in cases 8–10.

Restoring both (`PH_HI = 10` for the first solve, `b = 0.000232/10.811 × 35/1.80655` mol/kg)
reproduces every value in the tables above. Under the current defaults, against a driver built
from the current `kei_CO2.f90`, with `dilution` set to reproduce its hourly fraction (see above):

| Case | max \|Δ pH\| (f2py backend) | max \|Δ pH\| (pure-numpy backend) |
|---|---|---|
| 5 | 2.4e-6 | 1.9e-6 |
| 6 | 2.9e-6 | 4.0e-6 |
| 7 | 6.9e-4 | 3.3e-4 |
| 8 | 3.3e-6 | 7.6e-6 |
| 9 | 1.9e-6 | 8.6e-5 |
| 10 | 3.6e-5 | 1.9e-4 |

The Fortran comparison is a record of the port's fidelity, not a gate: `kei_CO2_test.exe` in
`reference_fortran/` predates the switch to Lueker K1/K2 and must be rebuilt (`make`) before
comparing against it.
