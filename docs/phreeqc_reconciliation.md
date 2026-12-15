# PHREEQC vs. other backends: pH / [CO3--] / Ω reconciliation

`PhreeqcSolver` disagreed with `KeiCO2PythonSolver`/`PyCO2SYSSolver` by more than the ordinary
equilibrium-constant spread those two show between themselves, on three outputs: pH (~0.19
units), `co3` (~2x), and saturation state (`omega_aragonite`/`omega_calcite` vs
`si_aragonite`/`si_calcite`, never on the same scale at all). This doc records what each gap
actually was, which are now fixed in `phreeqc_backend.py`, and which remain a genuine,
unreconciled difference between the two chemistry treatments. Section 4 covers a fourth,
units-level fix (per kg water vs. per kg seawater) that all the numbers below include.

All example values below are at the baseline point (DIC=2000, ALK=2300 µmol/kg, T=20°C,
S=35 psu; `docs/validation_cases.md` Case 1).

## 1. pH: a scale mismatch, now fixed

PHREEQC's `pH` keyword and `-LA("H+")` are both on the **free hydrogen-ion scale** -- the
activity of just the uncomplexed H+ ion. `KeiCO2PythonSolver`/`PyCO2SYSSolver` both report the
**total hydrogen-ion scale**, which folds H+ bound in HSO4- into the total proton pool:

```
[H+]_total = [H+]_free + [HSO4-]
```

Reading PHREEQC's raw free-scale pH straight into `CarbonateState.ph` produced a pH that was
too high by roughly `log10(1 + [HSO4-]/[H+]_free)` -- about 0.19 units at the baseline point.
Verified by pulling PHREEQC's own `MOL("H+")`/`MOL("HSO4-")` and reconstructing total-scale pH
directly, at four points spanning DIC/ALK/T/S:

| Point | phreeqc (free, raw) | phreeqc (converted to total) | kei_co2_python | pyco2sys |
|---|---|---|---|---|
| baseline | 8.2928 | 8.1212 | 8.1219 | 8.1219 |
| ALK=4000 | 9.7138 | 9.5414 | 9.5287 | 9.5294 |
| T=5°C | 8.4340 | 8.3045 | 8.3587 | 8.3587 |
| S=20 | 8.5184 | 8.3396 | 8.3478 | 8.3478 |

The raw gap (~0.08-0.18 pH) collapses to ~0.001-0.05 once both sides are on the same scale.
**Fix**: `PhreeqcSolver._state_from_result` now computes `ph_total` this way and
returns it as `CarbonateState.ph`; the bisection and `dose()`'s reagent step still use the
free scale internally, since that's what PHREEQC's `pH` keyword actually expects.

Residual, unexplained by scale: `phreeqc`'s relative pH divergence from `kei_co2_python` across
the ALK sweep (1500-6500 µmol/kg, T=20°C, S=35) ranges -0.01% to +0.86%, far larger than
`pyco2sys`'s (within +0.03%, since the two now share the same K1/K2). It varies strongly with
ALK and with temperature (the T=5°C row above) rather than sitting at a constant offset, so it
isn't a leftover scale conversion -- it's the genuine difference between Pitzer activities and
the empirical stoichiometric constants.

## 2. [CO3--]: free ion vs. operational total, mostly fixed

`PhreeqcSolver`'s `co3` came from `MOL("CO3-2")` alone -- PHREEQC's **free, uncomplexed**
carbonate ion. `kei_co2_python`/`pyco2sys` report the standard carbonate-system [CO3--], which
is an **operational total**: it implicitly includes whatever fraction of dissolved carbonate is
tied up in ion pairs (MgCO3(aq), CaCO3(aq), ...), since that's what the simple two-pK carbonate
model (and any titration-based measurement) actually captures. At seawater's Mg concentration,
that fraction is large -- `phreeqc`'s free-ion-only `co3` under-reports by essentially 2x
(105.7 vs. 211.5 µmol/kg at the baseline point).

`pitzer.dat`'s `SOLUTION_SPECIES` block defines `Mg+2 + CO3-2 = MgCO3` but has
`Ca+2 + CO3-2 = CaCO3` commented out. It has no Ca–CO₃ Pitzer interaction parameter either:
carbonate's only cation–anion terms (B0, B1, C0) are with Na⁺ and K⁺, plus mixing terms (θ)
with Cl⁻, OH⁻ and SO₄²⁻. So in PHREEQC, Ca²⁺ and CO₃²⁻ don't interact at all. The best
operational total `pitzer.dat` allows is `MOL("CO3-2") + MOL("MgCO3") + MOL("CaCO3")`, where
the last term is always 0.

At the baseline point, compared with Pytzer (CWTD23, which does carry CaCO₃⁰), per kg seawater:
PHREEQC lacks CaCO₃⁰ (−25.4 µmol/kg) and SrCO₃⁰ (−0.2), but holds more free CO₃²⁻ (+12.3) and
MgCO₃⁰ (+3.5). The net is −9.8 µmol/kg. ALK and DIC are fixed, so the carbonate that would be
paired is partly redistributed rather than lost. Activities shift the other way. PHREEQC's free
CO₃²⁻ activity coefficient is lower than Pytzer's (0.083 against 0.102), so its CO₃²⁻ activity
is about 8% lower despite the higher concentration. Its Ca²⁺ activity coefficient is about 21%
higher (0.232 against 0.191). The ion activity product a_Ca × a_CO₃ behind PHREEQC's SR
therefore comes out about 12% *above* Pytzer's, while its stoichiometric Ω is 4.3% below. That's
one more reason SR and Ω can't be converted with a constant (section 3).

**Fix**: `co3` now sums those three species. At the baseline point this brings `phreeqc` from
105.7 to 202.4 µmol/kg, against 211.5 for both `kei_co2_python` and `pyco2sys` -- within about
4%, not 2x. Across the ALK sweep, the remaining gap ranges -4.3% to +8.4%.

**Databases tried, for comparison** (diagnostic only -- not a recommendation to switch; measured
before the section 4 units fix and summing `phreeqc.dat`'s extra ion pairs, not re-run since):
`phreeqc.dat` (Debye-Hückel/WATEQ-style, includes `CaCO3`/`NaCO3-`/etc. as discrete species)
gives an operational total of 232.9 µmol/kg at the same point -- *overshooting* the target by
about as much as `pitzer.dat` undershoots it, and for a different reason: `phreeqc.dat`'s
activity model isn't parameterized for seawater ionic strength at all (the reason `pitzer.dat`
was chosen as the default in the first place). Switching databases trades one systematic error
for another, not a clean fix. `wateq4f_PWN.dat` failed to load in this environment
(`RunString: No database is loaded` on first use, despite `PhreeqPython(database=...)`
reporting success) -- not investigated further, since `phreeqc.dat`'s result already answers
the question the comparison was for.

## 3. Ω vs. SI: still not the same scale, and unlikely to fully reconcile

`omega_aragonite`/`omega_calcite` (Mucci 1983) and `si_aragonite`/`si_calcite`
(`SR("Aragonite")`/`SR("Calcite")`) are built on genuinely different solubility-product
conventions, not just different inputs:

- **Mucci's Ksp\*** is a *stoichiometric* (conditional) constant: `Ω = [Ca2+]_T [CO3--]_T / Ksp*`,
  using total/operational concentrations, empirically fit against real seawater at a given
  T/S so that it already absorbs both activity-coefficient and ion-pairing effects for that
  composition. At the baseline point, PyCO2SYS's own `k_aragonite` is 6.616e-7 (mol/kg)^2.
- **PHREEQC's Ksp** (from `pitzer.dat`'s `PHASES` block) is a *thermodynamic* constant on the
  true single-ion activity basis: `Aragonite: CaCO3 = CO3-2 + Ca+2`, `log_k -8.336`
  (`Ksp ~ 4.6e-9` at the database's reference temperature, further corrected by PHREEQC for
  temperature). `SR = (a_Ca * a_CO3) / Ksp`, using PHREEQC's own Pitzer-derived activities.

These aren't related by a simple activity-coefficient conversion the way pH's HSO4- term was.
Tested directly at the baseline point: PHREEQC's own activity coefficients there are
`gamma_Ca = 0.2321`, `gamma_CO3 = 0.0831` (`gamma = activity / free-ion molality`; ionic
strength 0.722), and PHREEQC's own effective `Ksp(aragonite)` at T=20°C works out to
`6.47e-9`. Multiplying Mucci's Ksp\* by `gamma_Ca * gamma_CO3` gives `1.28e-8` -- off from PHREEQC's own thermodynamic Ksp by
about 2x, not 1:1. Mucci's Ksp\* is an independently-fit empirical constant, not literally
`Ksp_thermodynamic / (gamma_Ca * gamma_CO3)` at every composition, so there's no clean
correction to apply the way there was for pH or `co3`.

**Status: not fixed, and not expected to be reconcilable to a single number.** `si_aragonite`/
`si_calcite` and `omega_aragonite`/`omega_calcite` should keep being treated as different
quantities for trend comparison only (rising/falling together, not equal), as the notebook's
"Known limitations" section already says. At the baseline point they happen to be close
(`si_aragonite=3.48` vs. `omega_aragonite=3.29`) -- that's coincidence at this particular
composition, not a validated relationship; don't rely on it holding elsewhere in the sweep.

`PhreeqcSolver` reports both. Its `omega_aragonite`/`omega_calcite` put PHREEQC's total Ca2+
(`TOT("Ca")`, which includes pairs such as CaB(OH)4+) and total [CO3--] through Mucci's Ksp\*,
the same definition every other backend uses. Its ratio to `pyco2sys`'s `omega_aragonite` is
exactly the [CO3--] ratio from section 2 (3.15 vs. 3.29 at the baseline point, 0.9572 for
both), since every backend now takes its default total Ca2+ from the same Millero et al. (2008)
composition (`base.seawater_mol_kg`; previously PyCO2SYS's Riley & Tongudai 1967 default
differed by 0.04%).

## 4. Per kg water vs. per kg seawater: fixed

PHREEQC's `units mol/kgw` means mol per kg of *water*. Every other backend, and every input
here -- DIC/ALK, PO4/SiO3, the `mg`/`ca`/`b` overrides, and the major-ion recipe
(Millero et al. 2008 Reference Composition) -- is per kg of *seawater*. These were passed to
PHREEQC unconverted, so PHREEQC solved a solution ~3.5% too dilute at S=35 (ionic strength low
by the same fraction, which matters for Pitzer activities). Its Mucci-basis omega (then a
separate `omega_aragonite_phreeqc` field) converted its two outputs to per kg seawater anyway, applying the factor where the inputs never
had it: it came out ~7% low (squared, since it's Ca x CO3).

**Fix**: `PhreeqcSolver._evaluate` is now the only place units are converted. It divides
every input amount -- the ion recipe (`_NOMINAL_IONS_MOL_KGSW`), DIC, PO4/SiO3, the `mg`/`ca`/`b`
overrides, and the `dose()` reagent amount -- by the water mass fraction (1 - 0.001005 S), and
multiplies every returned molality (ALK, CO2, CO3 species, H+, HSO4-, Ca2+) by it, so everything
outside `_evaluate` is per kg seawater. This moved PHREEQC's total-scale pH by about +0.005 to
+0.01 (part of it the output conversion of [H+]_total, part the corrected ionic strength). A
1000 µmol/kg NaOH `dose()` now raises ALK by 999.95 µmol/kg; the last 5e-5 is real mass
bookkeeping (the reaction adds reagent mass and produces water), not a units leak.

## 5. Temperature: PHREEQC's gap is temperature-dependent

Everything above is at 20°C, where PHREEQC happens to agree best. Across 0-35°C (S=35, DIC=2000,
ALK=2300 µmol/kg) its departure from the empirical backends changes almost linearly with
temperature:

| T (°C) | KeiCO2Python pH | PHREEQC pH | Pytzer pH | PHREEQC − KeiCO2Python pH | PHREEQC/KeiCO2Python `co3` and Ω | PHREEQC SR(aragonite) | PHREEQC/KeiCO2Python pCO₂ |
|---|---|---|---|---|---|---|---|
| 0 | 8.4416 | 8.3691 | 8.4817 | −0.0725 | 0.832 | 2.81 | 1.381 |
| 5 | 8.3587 | 8.3045 | 8.3881 | −0.0542 | 0.873 | 2.98 | 1.281 |
| 10 | 8.2780 | 8.2418 | 8.2996 | −0.0362 | 0.907 | 3.14 | 1.197 |
| 15 | 8.1991 | 8.1808 | 8.2152 | −0.0184 | 0.935 | 3.31 | 1.126 |
| 20 | 8.1219 | 8.1212 | 8.1342 | −0.0007 | 0.957 | 3.48 | 1.062 |
| 25 | 8.0460 | 8.0627 | 8.0559 | +0.0167 | 0.975 | 3.65 | 1.005 |
| 30 | 7.9712 | 8.0052 | 7.9798 | +0.0340 | 0.988 | 3.83 | 0.951 |
| 35 | 7.8974 | 7.9481 | 7.9054 | +0.0507 | 0.997 | 4.01 | 0.901 |

PyCO2SYS matches KeiCO2Python to within 1e-4 pH at every temperature (same K1/K2 and
composition), so it isn't shown separately.

- **pH:** PHREEQC's offset runs about 0.0035 pH per °C, from −0.07 at 0°C to +0.05 at 35°C,
  crossing zero near 20°C.
- **[CO₃²⁻] and Ω:** 17% low at 0°C, within 0.3% at 35°C. The ~4% gap at 20°C (section 2) is
  this curve at one temperature, not a constant.
- **pCO₂:** 38% high at 0°C, 10% low at 35°C, closest near 25°C.
- **Not Pitzer in general:** Pytzer, also a Pitzer model (CWTD23), stays within +0.04 to
  +0.008 pH of KeiCO2Python over the same range. The drift belongs to `pitzer.dat`'s carbonate
  temperature functions, not to the Pitzer approach.

**For kinetics:** rate laws driven by PHREEQC's SR inherit this bias. Calibrate them near
20-25°C, and treat PHREEQC below 10°C as biased low in [CO₃²⁻] and Ω.

## 6. CO₂ and equilibrium DIC: PHREEQC's implied K0\* and K1\*

At the same DIC and ALK, PHREEQC's CO₂(aq) is higher than the empirical engines'. At the same
atmosphere, its equilibrium DIC is lower. Both come from the stoichiometric constants that
`pitzer.dat`'s activity model implies at seawater composition (K0\* = CO₂/fCO₂,
K1\* = [H⁺]_T[HCO₃⁻]_T/[CO₂], K2\* = [H⁺]_T[CO₃²⁻]_T/[HCO₃⁻]_T, per kg seawater). Those implied
constants were swapped into PyCO2SYS (Lueker K1/K2, Weiss K0) one at a time to attribute each
difference. S=35, ALK=2300 µmol/kg, the same composition in both:

| T (°C) | K0\* PHREEQC/empirical | K1\* | K2\* | CO₂ at DIC 2000, PHREEQC/empirical | Equilibrium DIC at 420 ppm, PHREEQC − empirical (µmol/kg) |
|---|---|---|---|---|---|
| 5 | 1.070 | 0.827 | 0.976 | 1.388 | −38.3 |
| 20 | 1.049 | 0.880 | 0.955 | 1.144 | −16.7 |
| 30 | 1.030 | 0.903 | 0.913 | 1.025 | +0.9 |

- **CO₂ at fixed DIC and ALK** depends on K1\* and pH, not K0\*. At 20°C, PHREEQC's 12% lower
  K1\* alone raises CO₂ by 12.9%, and its lower K2\* takes back 2.9%. The remaining 4.3% isn't
  from the carbonate constants: it's the rest of the alkalinity (borate, water, ion pairs),
  which sets a slightly different pH. This remainder wasn't broken down further.
- **Equilibrium DIC at 420 ppm** depends on all three constants. At 20°C:
  - the 5% higher K0\* (more CO₂ dissolves at the same fCO₂) adds 9.1 µmol/kg;
  - the lower K1\* removes 23.2;
  - K2\* adds 5.7;
  - the rest of the alkalinity removes 8.3.
  The net is −16.7.
- **Temperature:** both differences are largest in cold water and nearly vanish near 30°C, as
  in section 5. K0\* differs from Weiss (1974) through `pitzer.dat`'s CO₂ activity coefficient
  (its CO₂–ion interaction terms), and K1\* through the CO₂, HCO₃⁻ and H⁺ activity coefficients
  and the first dissociation's log K. This decomposition doesn't separate those parts further.

**For the box model:** a PHREEQC-driven run starts with a different air–sea gradient for the
same DIC, and settles at a different equilibrium DIC: lower by about 40 µmol/kg in cold water.
Uptake efficiency comparisons should use one engine for the dosed and no-dose runs, as
`additional_uptake` does.
