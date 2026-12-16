# The box model

`carbonate_process_model.box.CarbonateBoxModel`: a well-mixed box of seawater stepped through time,
with the carbonate-chemistry engines of `carbonate_process_model.chemistry`. The README has the
overview and quick start; this is the reference: the equations, the time step and the engines.

## Governing equations

**State.** DIC, ALK and the Ca2+, Mg2+ and silicate added by doses ("excess" Ca_x, Mg_x, Si_x), all
in mmol/m^3; and, for each mineral i, particles n_i (per kg), solid m_i (mol/kg) and a nucleation
progress p_i. Total Ca2+ and Mg2+ are the salinity-scaled seawater values plus the excess.
`track_cations=False` drops Ca_x and Mg_x, as MARBL does: a dose changes ALK and DIC only.

**Box equations** (D: dilution rate, 1/s; G_i: growth of mineral i, mol/kg/s; ν: moles of each
component per mole of mineral, from `chemistry.base.REAGENTS`; c = 10^6 ρ converts mol/kg to mmol/m^3, see Units):

    dDIC/dt  =  F / h  − c Σ_i ν_C,i G_i    − D (DIC − DIC_bg)
    dALK/dt  =         − c Σ_i ν_ALK,i G_i  − D (ALK − ALK_bg)
    dX_x/dt  =         − c Σ_i ν_X,i G_i    − D X_x                 X = Ca, Mg, Si
    dm_i/dt  =  G_i − (D + λ_i) m_i
    dn_i/dt  =      − (D + λ_i) n_i
    dp_i/dt  =  1 / τ_i(Ω_i)       while m_i = 0; at p_i = 1, seed n_seed spheres of radius r_seed

h is the box depth (`cell_depth`), λ_i the particle loss rate (settling, aggregation, poisoning),
and DIC_bg/ALK_bg the dilution end-member (by default the initial state).

**Air-sea flux** (mmol/m^2/s, positive into the water):

    F = k_w ΔCO2*,     ΔCO2* = CO2*_sat − CO2*,     CO2*_sat = CO2* · (xCO2_atm P_atm / pCO2)

k_w is a published wind-speed relation, chosen by name with `piston_model` from
`gas_transfer.GAS_TRANSFER_MODELS` (Wanninkhof 2014 by default, as MARBL; Wanninkhof 1992, Ho et al.
2011, Liss & Merlivat 1986) and recorded in the `gas_transfer` output column, or a fixed `transfer_velocity` for tanks and aquaria.
pCO2 is the dry-air mole fraction at 1 atm in equilibrium with the water (`chemistry.base.dry_pco2`), the
same quantity as `atm_co2` in every engine.

**Doses** add a reagent in one step or in equal parts over `duration_hours`. A dissolved dose
adds its cations' charge to ALK, its carbon to DIC and its cations to the excess tracers at once
(`chemistry.base.reagent_changes`); the Pitzer engines react it in their own chemistry instead
(`Solver.dose`). A solid dose (`Dose.particles`, needs `particles=`) enters the particles model's size bins
and changes the chemistry only as it dissolves.

**Chemistry** solves for pH from DIC and ALK each time the state changes. KEI and PyCO2SYS use

    ALK = [HCO3-] + 2[CO3--] + [B(OH)4-] + [OH-] + [HPO4--] + 2[PO4---] + [SiO(OH)3-]
          − [H+]_free − [HSO4-] − [HF] − [H3PO4]

with Lueker et al. (2000) K1/K2 (as MARBL) on the total pH scale. The Pitzer engines get ALK from
the charge balance of their full ion recipe. Saturation states:

    Ω_aragonite, Ω_calcite = Ca_T [CO3--]_T / Ksp*(Mucci 1983)
    Ω_brucite              = Mg_T [OH-]_T^2 / Ksp*  (calibrated to PHREEQC; no published seawater value)

**Mineral kinetics** (`kinetics.py`, rates per kg seawater; the `minerals=` option):

    G = k_p A (Ω/f − 1)^n_p                        Ω/f > 1, solid present (precipitation)
    G = −(k_a a_H+^acid_order + k_n) A (1 − Ω/f)   Ω/f < 1, solid present (dissolution)
    A = roughness (36π)^(1/3) n^(1/3) V^(2/3),     V = m · molar mass / density
    τ(Ω) = τ_ref exp[B (1/ln²(Ω/f) − 1/ln²Ω_c)]    induction time; infinite at Ω/f ≤ 1

with each k Arrhenius in temperature from its 25 °C value, a_H+ approximated by 10^−pH(total), and
f (`solubility_factor`, default 1) for a fresh precipitate more soluble than the crystal.
Parameters are in `src/carbonate_process_model/data/rate_parameters.csv`; most are blank (unknown) and must
be passed in, e.g. as fitted in the Ringham et al. (2024) example.

**Time stepping.** Steps of `dt` (15 min default), with forcing held through each hour. Each step
(`CarbonateBoxModel.run`): forcing; doses; the carbonate solve; with `particles=`, one particles-model step
under that chemistry, whose solute changes are added to the state (operator splitting, first
order in `dt`: `test_operator_splitting_converges_with_dt`); then exchange and dilution. Without
minerals these are explicit: exchange from the step's start, then exact dilution (fraction
1 − exp(−D dt)). With `minerals=`, the equations above are integrated within the step by a stiff
solver (BDF, LSODA fallback), with nucleation onsets located as events. A DIC or ALK value in the
forcing file overrides the state for that hour; a forced DIC takes no exchange (its `flux` is
reported as a diagnostic only).

**Units.** The state is in mmol/m^3, as in MARBL; the chemistry works in mol/kg seawater. They
convert with a fixed density ρ = 4.1/3.996 = 1.026 g/cm^3 (`chemistry.base.RHO_SW`, MARBL's and
kei_CO2.f90's), not a temperature- or salinity-dependent one.

## Engines

All implement `chemistry.base.Solver` (`co2calc`, `dose`); `comparison.compare_solvers` runs them
side by side. `docs/solver_deviations.md` lists every way each departs from its engine's defaults.

| Engine | Chemistry | Responds to Mg/Ca in pH | Notes |
|---|---|---|---|
| `KeiCO2PythonSolver` | kei_CO2.f90's constants, numpy | no (omegas only) | default; fast |
| `KeiCO2FortranSolver` | kei_CO2.f90 via f2py | no | single precision; needs `make ... f2py` |
| `PyCO2SYSSolver` | PyCO2SYS | no (omegas only) | optional uncertainty propagation (Orr et al. 2018) |
| `PhreeqcSolver` | PHREEQC, pitzer.dat | yes | reacts reagents natively; also PHREEQC's SI |
| `PytzerSolver` | Pytzer, CWTD23 Pitzer | yes | no PO4/Si; first solve ~10 s (JAX) |
| `MarChemSpecSolver` | MarChemSpec (SCOR WG145) | yes | propagates its uncertainties; ~5 s per solve; Linux |

## MarChemSpec (optional)

MarChemSpec isn't on PyPI or conda-forge. `python scripts/install_marchemspec.py` downloads its
Linux Python release from Zenodo (<https://zenodo.org/records/8373046>, v1.01, CC-BY 4.0), checks
its md5 and unpacks it to `$CONDA_PREFIX/share/marchemspec/`, where `MarChemSpecSolver` finds it
(`MARCHEMSPEC_DIR` points elsewhere). Without it, `MarChemSpecSolver` raises ImportError, the
comparison table shows an error row for it, and its tests skip.
