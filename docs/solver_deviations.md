# Solver deviations from out-of-the-box behavior

How each backend in `src/carbonate_process_model/chemistry/` differs from its underlying engine as shipped:

| Backend | Class | Engine it's compared against |
|---|---|---|
| KeiCO2Python | `KeiCO2PythonSolver` | `co2calc_row` in the original `kei_CO2.f90` |
| PyCO2SYS | `PyCO2SYSSolver` | PyCO2SYS with default options |
| PHREEQC | `PhreeqcSolver` | PHREEQC with `pitzer.dat` |
| Pytzer | `PytzerSolver` | Pytzer with its default CWTD23 library |
| MarChemSpec | `MarChemSpecSolver` | MarChemSpec v1.01 (Linux), user-defined composition (iCalc 5) |

**KeiCO2Python** is a Python port of `kei_CO2.f90`'s carbonate solver. With Lueker (2000)
K1/K2 it uses the same equilibrium constants as MARBL's carbonate chemistry
(`marbl_co2calc_mod`), solved for a single 0D point. So it's effectively a simplified version
of MARBL's carbonate chemistry.

In the tables, **\*** marks a value or behavior that differs from that engine's own default,
and **—** means the backend's chemistry has no such term. Reasons follow each table.

## What is standardized, and what isn't

**The same in every backend:**
- **Inputs:** T, S, ALK and DIC, and the full seawater composition (Millero et al. 2008, below).
- **Units:** mol/kg seawater in and out.
- **Output definitions:**
  - pH on the total scale;
  - `co3` as the operational total;
  - `oh` as free OH⁻ plus MgOH⁺;
  - `pco2surf` as dry-air CO₂ at 1 atm;
  - Ω from one formula, with the same Mucci (1983) K\*sp for aragonite and calcite and the same
    calibrated brucite K\*sp.

**Each engine's own, on purpose:** the chemistry itself. That's the equilibrium constants (or,
for the Pitzer engines, the interaction parameters they're built from), the CO₂ solubility, and
which ion pairs exist. These are the only sources of difference between backends, and they're
what the comparison is for. Standardizing them would make the backends the same model.

## Seawater composition

Values used at S=35, mol/kg seawater, scaled by S/35 for other salinities. `po4`/`sio3` are
always caller inputs.

| Backend | Na | Mg | Ca | K | Sr | Cl | SO₄ | Br | F | B (total) | PO₄ | SiO₃ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KeiCO2Python | — | — | 0.0102821\* | — | — | — | 0.0282352\* | — | 0.0000683 | 0.0004152\* | input | input |
| PyCO2SYS | — | — | 0.0102821\* | — | — | — | 0.0282352\* | — | 0.0000683 | 0.0004152\* | input | input |
| PHREEQC | 0.4689674 | 0.0528171 | 0.0102821 | 0.0102077 | 0.0000907 | charge balance | 0.0282352 | 0.0008421 | — | 0.0004152 | ignored | input |
| Pytzer | 0.4689674 | 0.0528171 | 0.0102821 | 0.0102077 | 0.0000907 | from ALK\* | 0.0282352 | 0.0008421 | 0.0000683 | 0.0004152 | ignored | ignored |
| MarChemSpec | 0.4689674 | 0.0528171 | 0.0102821 | 0.0102077 | 0.0000907 | from ALK\* | 0.0282352 | 0.0008421 | 0.0000683 | 0.0004152 | ignored | ignored |

The engine defaults these replace:
- **`kei_CO2.f90`:** Uppström (1974) borate 0.0004158; Morris & Riley (1966) sulfate
  0.0282354; Riley (1965) fluoride; no Ca (no omega).
- **PyCO2SYS:** borate 0.0004157 (Uppström), Ca 0.0102846 (Riley & Tongudai 1967), sulfate
  0.0282354, fluoride 0.0000683.
- **PHREEQC:** no built-in seawater; every value is supplied by this package.
- **Pytzer:** its built-in Millero et al. (2008) composition (`salinity_to_totals_MFWM08`),
  identical to ours except Cl.
- **MarChemSpec:** its reference seawater (iCalc 4) is the same Millero et al. (2008)
  composition at 8 significant figures; at its own ALK it gives the same pH within 1.1e-5.

Why:
- **Millero et al. (2008) Reference Composition for every backend:** it's the modern standard
  composition (the TEOS-10 basis). Using one set of inputs means differences between backends
  reflect their chemistry, not their assumptions about the water.
- **PHREEQC Cl by charge balance:** Cl, the largest anion, closes the solution's charge without
  disturbing the other ions.
- **Pytzer Cl from ALK:** Pytzer takes totals rather than ALK, so Cl is set so that its explicit
  alkalinity equals the target ALK. At ALK 2300 µmol/kg that's 0.5458741.
- **MarChemSpec Cl from ALK:** it takes OH⁻ as the alkalinity (with H⁺ zero) and needs a
  charge-balanced input, so Cl closes the balance, as for Pytzer.
- **Ignored or missing components:** `pitzer.dat` has no P or F; CWTD23 and MarChemSpec have no
  phosphate or silicate.

## Composition overrides (`mg`, `ca`, `b`, mol/kg seawater)

Ca²⁺ and Mg²⁺ are explicit solutes, with their own activities and ion pairs, in the three Pitzer
engines (PHREEQC, Pytzer, MarChemSpec). In KeiCO2Python and PyCO2SYS they're numbers in the
omega formula only.

| Backend | `mg` | `ca` | `b` |
|---|---|---|---|
| KeiCO2Python | brucite omega only | CaCO₃ omega only | pH and omega |
| PyCO2SYS | brucite omega only | CaCO₃ omega only | pH and omega |
| PHREEQC | pH and omega | pH and omega | pH and omega |
| Pytzer | pH and omega | pH and omega | pH and omega |
| MarChemSpec | pH and omega | pH and omega | pH and omega |

Why:
- **KeiCO2Python and PyCO2SYS:** their empirical equilibrium constants have no Mg or Ca term, so
  Ca²⁺ and Mg²⁺ enter only the omega products.

## Equilibrium constants and pH solve

| Backend | Carbonate chemistry | pH solve | Tolerance | Default pH bracket | Precision |
|---|---|---|---|---|---|
| KeiCO2Python | Lueker (2000) K1/K2\*; other constants as `kei_CO2.f90` | Newton–bisection in pH\* | 1e-10 pH\* | 4–13\* | 64-bit\* |
| PyCO2SYS | `opt_k_carbonic=10` (Lueker 2000); other options default | PyCO2SYS's own | PyCO2SYS's own | none | 64-bit |
| PHREEQC | `pitzer.dat` Pitzer model | bisection on PHREEQC's fixed-pH solution\* | 1e-6 relative ALK\* | 4–13\* | 64-bit |
| Pytzer | CWTD23 Pitzer model | one Pytzer solve, no bracket\* | Pytzer's own | none | 64-bit\* |
| MarChemSpec | MarChemSpec Pitzer model (CWTD23's parameters) | one call, ALK and DIC as inputs | MarChemSpec's own | none | 64-bit |

Where each backend's constants come from:

| Backend | K0 (CO₂ solubility) | K1, K2 | K_B | K_W | K_S, K_F | K_Si, K_P | Ion pairs |
|---|---|---|---|---|---|---|---|
| KeiCO2Python | Weiss & Price (1980) `ff` (includes water vapour and fugacity) | Lueker (2000)\* | Dickson (1990) via Millero (1995) | Millero (1995), on the total scale by a fixed −0.015 in ln K | Dickson (1990); Dickson & Riley (1979) | Millero (1995); DOE (1994) | implicit in the constants |
| PyCO2SYS | Weiss (1974) | Lueker (2000) (`opt_k_carbonic=10`) | Dickson (1990) | Millero (1995), on the total scale by the exact ratio | Dickson (1990); Dickson & Riley (1979) | Yao & Millero (1995) | implicit in the constants |
| PHREEQC | `pitzer.dat` CO₂(g) | from `pitzer.dat` log K and Pitzer parameters | same | same | same | same | MgCO₃⁰, MgOH⁺, CaB(OH)₄⁺, MgB(OH)₄⁺, HSO₄⁻; **no CaCO₃⁰ and no Ca–CO₃ interaction** |
| Pytzer | Plummer & Busenberg (1982), with Pitzer γ_CO₂\* | from CWTD23's parameters | same | same | same | — | MgCO₃⁰, CaCO₃⁰, SrCO₃⁰, MgOH⁺, MgF⁺, CaF⁺, … |
| MarChemSpec | its own, giving the same fCO₂ as Pytzer | CWTD23 (it reports the resulting K\*) | same | same | same | — | as Pytzer |

At S35, 20 °C, the empirical pair share every constant except K_W and K_Si (KeiCO2Python's pK
is 0.0027 lower) and K_F (0.09 lower, negligible at seawater pH). CWTD23's stoichiometric pK2 is
0.011 and pK_B 0.020 above Lueker's and Dickson's. These explain the pH differences between the
two families: KeiCO2Python's pH matches PyCO2SYS's once PyCO2SYS is given its K_W and K_Si, and
PyCO2SYS matches MarChemSpec's once given MarChemSpec's constants (both to better than 10⁻⁵ pH).

`kei_CO2.f90` uses the same Lueker (2000) K1/K2 (the original used Mehrbach et al. as refit by
Dickson & Millero 1987, on the seawater scale). It solves by Newton–bisection in [H⁺] with a 1e-10 tolerance and a 4–10
bracket, in 32-bit.

Why:
- **Lueker K1/K2:** it matches MARBL, and is on the same total scale as the other constants.
- **Each engine keeps its other constants:** they define the engine. Millero (1995) gives K_W
  on the seawater scale. KeiCO2Python converts it to the total scale by subtracting a fixed 0.015 from
  ln K_W (and K_Si likewise), as `kei_CO2.f90` and MARBL do. PyCO2SYS uses the exact ratio, which varies
  with temperature and salinity. At S 35 KeiCO2Python's K_W is 0.1% (0 °C) to 0.8% (30 °C) higher; this
  moves pH by at most 0.0014 at ALK 4300, about 0.1σ.
- **Solving in pH:** a fixed [H⁺] tolerance is too loose at high pH, where [H⁺] is below the
  tolerance itself, so an [H⁺]-space solve stops short of the true root at OAE-range pH. A
  tolerance in pH works at any pH.
- **4–13 bracket:** it covers OAE-range alkalinity, where pH exceeds 10.
- **PHREEQC bisection:** PHREEQC has no calculation that takes DIC and ALK and returns pH.
- **Pytzer 64-bit:** JAX defaults to 32-bit, in which Pytzer's solver can't converge to its own
  tolerance. The switch applies to the whole Python process.

## Units

| Backend | Engine's working units | Conversion from the interface (mmol/m³) |
|---|---|---|
| KeiCO2Python | mol/kg seawater | ÷ (1e6·`RHO_SW`) |
| PyCO2SYS | µmol/kg seawater | ÷ `RHO_SW` |
| PHREEQC | mol/kg water | ÷ (1e6·`RHO_SW`), then ÷ (1 − 0.001005·S)\* |
| Pytzer | mol/kg water | ÷ (1e6·`RHO_SW`), then ÷ (1 − 0.001005·S)\* |
| MarChemSpec | mol/kg seawater (amount content) in and out | ÷ (1e6·`RHO_SW`) |

`RHO_SW = 4.1/3.996`, a fixed density. Outputs are converted back the same way.

Why:
- **`RHO_SW`:** it's the conversion `kei_CO2.f90` uses, and one fixed factor keeps every
  backend's conversion identical.
- **Per-kg-water step:** PHREEQC's and Pytzer's molalities are per kg of water. Without it the
  solution is about 3.5% too dilute at S=35, which matters for Pitzer activities.

## Outputs

| Backend | pH scale | `co3` | `oh` (total OH⁻) | omega Ca²⁺ / Mg²⁺ | `si_*` | `pco2surf` (standard) | `pco2_native` |
|---|---|---|---|---|---|---|---|
| KeiCO2Python | total | from its K1/K2\* | K_W ÷ [H⁺]\* | default or `ca`/`mg`\* | — | CO₂\* ÷ `ff` | — (already standard) |
| PyCO2SYS | total | PyCO2SYS `CO3` | PyCO2SYS `OH` | default or `ca`/`mg`\* | — | its `fCO2`, made dry\* | its `pCO2` (moist air) |
| PHREEQC | free → total\* | CO₃²⁻ + MgCO₃ + CaCO₃\* | OH⁻ + MgOH⁺\* | `TOT("Ca")` / `TOT("Mg")`\* | PHREEQC `SR` (aragonite, calcite, brucite) | 10^`SI("CO2(g)")`, made dry\* | 10^`SI("CO2(g)")` (fCO₂) |
| Pytzer | total\* | CO₃²⁻ + MgCO₃ + CaCO₃ + SrCO₃\* | OH⁻ + MgOH⁺\* | input totals\* | — | γ·m_CO₂ ÷ K0, made dry\* | γ·m_CO₂ ÷ K0 (fCO₂) |
| MarChemSpec | total (amount content) | CO₃²⁻ + MgCO₃ + CaCO₃ + SrCO₃\* | OH⁻ + MgOH⁺\* | input totals\* | — | its `fCO2`, made dry\* | its `pCO2` |

Omega for aragonite and calcite = Ca²⁺ × `co3` ÷ Mucci (1983) Ksp\*; omega for brucite = Mg²⁺ ×
`oh`² ÷ `base.brucite_ksp_star`. These are the same formulas for every backend
(`base.omega_fields`), so the K\*sp is the same in every backend. "Made dry" is
`base.dry_pco2`: fCO₂ ÷ (Weiss 1974 fugacity coefficient × (1 − Weiss & Price 1980 vapour
pressure)). `dco2star`/`dpco2` are xCO₂·P·(CO₂\*/`pco2surf`) − CO₂\* and `pco2surf` − xCO₂·P in
every backend. `kei_CO2.f90` reports neither `co3` nor omega.

Why:
- **Total pH scale:** the empirical constants are total-scale, and backends can only be
  compared on one scale. PHREEQC works on the free scale, so it's converted
  ([H⁺]_total = [H⁺]_free + [HSO₄⁻]).
- **`co3` as the operational total (free ion plus ion pairs):** that's the quantity the
  empirical constants describe. PHREEQC's free CO₃²⁻ alone is about half of it. PHREEQC's total
  still runs about 4% low at 20 °C: `pitzer.dat` has neither a CaCO₃⁰ pair nor any Ca–CO₃
  interaction parameter, so the ~25 µmol/kg that Pytzer holds as CaCO₃⁰ isn't counted. About
  half reappears as extra free CO₃²⁻ (`docs/phreeqc_reconciliation.md` §2).
- **One omega formula:** it's the standard stoichiometric definition, so differences between
  backends' omega come only from their speciation. KeiCO2Python adds it because precipitation
  risk is a core output for OAE. PHREEQC's uses `TOT("Ca")` because Mucci's Ksp* is defined on
  total Ca²⁺, including pairs such as CaB(OH)₄⁺.
- **Brucite Ksp\* (`base.brucite_ksp_star`):** there is no published stoichiometric seawater
  value, so it's calibrated (`scripts/calibrate_brucite_ksp.py`) so that PHREEQC's Mg²⁺ × OH⁻²
  ÷ Ksp\* reproduces its own SR("Brucite") (`pitzer.dat`, log K −10.88). Fit error: 0.19% rms,
  0.61% max over 0–35 °C, S 20–40, pH 7.9–11.5 (including the low-DIC, high-pH water left after
  alkalinity addition and CaCO₃ precipitation). Every backend's brucite omega therefore rests
  on `pitzer.dat`'s brucite thermodynamics, so the spread between backends in brucite omega
  reflects only their OH⁻ (pH) and Mg²⁺, not any uncertainty in brucite solubility: don't count
  it as structural uncertainty. An independent check isn't possible within these engines (CWTD23
  has no solubility products). A possible sensitivity test, not yet done: recalibrate Ksp\*
  against the Brucite log K of PHREEQC's other databases (`phreeqc.dat`, `llnl.dat`).
- **`oh` as total OH⁻ (free plus MgOH⁺):** that's what the empirical K_W describes, and what
  the brucite Ksp\* is defined on.
- **`si_*` (PHREEQC only):** PHREEQC's native, activity-based saturation ratio. It's a different
  quantity from omega, reported alongside it. CWTD23 has no mineral solubility products.
- **`pco2surf` as dry-air CO₂:** `atm_co2` is a dry-air mole fraction, and the air–sea gradient
  needs the water's CO₂ on the same basis. It's also MARBL's convention (`kei_CO2.f90`'s
  CO₂\* ÷ `ff`). The engines' own figures are moist partial pressures or fugacities, 0.6% (0 °C)
  to 4.3% (30 °C) lower. Comparing those with dry `atm_co2` biased the air–sea gradient by that
  much, so each is converted with one shared formula, and kept as `pco2_native`. KeiCO2Python's
  `ff` and the shared formula agree to 0.06%.
- **Pytzer fCO₂:** CWTD23 has no seawater CO₂ solubility, so the thermodynamic K0 (Plummer &
  Busenberg 1982) is used with Pitzer's own CO₂ activity coefficient. It gives exactly
  MarChemSpec's fCO₂. MarChemSpec's own *p*CO₂ is about 0.8% above its fCO₂, more than the Weiss
  (1974) fugacity correction (0.34%), so their `pco2_native` values differ; their `pco2surf`
  values match.
- **`dco2star`/`dpco2`:** PyCO2SYS and the Pitzer engines don't report the air–sea gradient the
  box model's flux needs. These are the same definitions `kei_CO2.f90` uses.

## Reagent dosing (`dose()`)

| Backend | Method | Post-dose ALK, DIC, Ca²⁺, Mg²⁺ | Reagents |
|---|---|---|---|
| KeiCO2Python, PyCO2SYS | stoichiometry from `base.REAGENTS`, then solve | from the stoichiometry | NaOH, Ca(OH)₂, Mg(OH)₂, CaCO₃, Na₂CO₃, NaHCO₃, Mg₂SiO₄ (its Si added to `sio3`); any other with caller-supplied `alk_equiv`/`dic_equiv` |
| PHREEQC | PHREEQC REACTION | PHREEQC's result (`TOT`) | any reactant `pitzer.dat` defines |
| Pytzer | `base.REAGENTS` cations and carbon added to the totals | exact | as KeiCO2Python, except silicates (refused) |
| MarChemSpec | `base.REAGENTS` cations, carbon and ALK added to the totals | exact | as Pytzer |

`base.REAGENTS` gives each reagent's moles of Na, Ca, Mg, carbon and Si per mole. ALK follows
from the cations' charge (e.g. CaCO₃: +2 ALK, +1 DIC, +1 Ca²⁺). A reagent outside `base.REAGENTS` given with
`alk_equiv` (and `dic_equiv`) is added by those equivalents in every backend, PHREEQC included; the
notebook's respiration source is dosed this way.

Why:
- **One reagent table:** every backend without a reaction engine applies the same
  stoichiometry, so their doses differ only in chemistry. It also reports the added Ca²⁺ and
  Mg²⁺, which a pure alkalinity bump loses.
- **Native doses (PHREEQC, Pytzer):** they capture the reagent's real chemistry, including its
  cations' interactions, rather than treating it as a change in ALK and DIC alone.
- **Silicates refused by Pytzer and MarChemSpec:** neither model has silica.

## Uncertainty (`CarbonateState.uncertainty`, the comparison table's `uncertainty` column)

Standard uncertainties (1σ). Values at S=35, 25 °C, ALK 2304 and DIC 1966 µmol/kg.

| Backend | Source | pH | pCO₂ (µatm) | `co3` | omega aragonite | Default |
|---|---|---|---|---|---|---|
| KeiCO2Python | — | — | — | — | — | — |
| PyCO2SYS | Orr et al. (2018) constants (`OEDG18`: pK0, pK1, pK2, pKB, pKW, pKsp; 2% total borate), optional ALK/DIC input errors | 0.011 | 10 | 1.2% | 0.18 | off |
| PHREEQC | — | — | — | — | — | — |
| Pytzer | — | — | — | — | — | — |
| MarChemSpec | its Pitzer-parameter and equilibrium-constant covariances; omega adds Mucci's pKsp ± 0.02 | 0.014 | 13 | 1.2% | 0.18 | always on |

Neither backend gives an uncertainty for `oh` (MarChemSpec), `co2star` (MarChemSpec),
`dco2star`, or brucite omega.

Why:
- **Two sources, not one:** PyCO2SYS propagates the uncertainty in the empirical equilibrium
  constants; MarChemSpec propagates the uncertainty in the Pitzer model behind them. They
  answer different questions, and they're similar in size.
- **PyCO2SYS off by default:** propagation makes each solve about 10× slower (about 1 s).
  `default_backends(uncertainty=True)` turns it on for comparisons.
- **MarChemSpec always on:** its library always propagates, so each call takes about 5 s:
  fine for comparison tables, too slow for time-stepping.
- **CaCO₃ omega includes Mucci's Ksp\*:** PyCO2SYS includes it through `OEDG18`, so MarChemSpec's
  Ca × CO₃ product uncertainty is combined with the same ±0.02 in pKsp (`base.MUCCI_PKSP_UNCERTAINTY`)
  to keep the two comparable.
- **No brucite uncertainty:** the calibrated brucite Ksp\* has no uncertainty estimate (its fit
  error, 0.16%, is far smaller than the unknown uncertainty in `pitzer.dat`'s log K).
- **No uncertainty from KeiCO2Python, PHREEQC or Pytzer:** none of them propagates one.
