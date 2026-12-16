# Example: brucite slurry doses in a water column

**This is an example of what the model can show, not a validated prediction or a test of it.**

Movie: [`brucite_column.mp4`](brucite_column.mp4), or as a looping GIF,
[`brucite_column.gif`](brucite_column.gif). Made by `examples/column_movie/brucite_column_movie.py`,
which writes this file in the same run from the values it used.

## What the movie shows

- **Left:** pH (solid black) and the saturation states Ω of brucite and calcite (dashed, log
  scale on the top axis; dotted line Ω = 1) against depth.
- **Centre:** the water column, coloured by the change in alkalinity since the start. Each dot
  is the particles of one size (x-axis, radius) in one layer; its area grows with the log of
  their mineral content, from 0.022 to 222 mmol/m³ (smaller amounts are not drawn). Orange is brucite, purple calcite. The dashed line is the base of
  the mixed layer.
- **Right:** particulate mineral per layer, one line per mineral (log scale; amounts below 0.01 mmol/m³ are
  off the plot).
- **Wide, faint lines** (left and right): the profiles at the start of the run, just after the
  first dose went into the top layer.
- **Top:** the cumulative CO₂ taken up from the air (mmol/m²), with the current time marked.
- **Bottom:** the change in the whole column's alkalinity since the start (line, mol/m²) and the
  brucite doses (bars, mol of brucite per m²; each mol can add 2 mol of alkalinity).

## The experiment

A 120 m column of 30 layers (4 m each) at 15 °C and
salinity 35, starting at ALK 2300 and DIC 2050 mmol/m³ (pH 8.10). A
20 m mixed layer sits on weakly mixed water. Brucite slurry is dosed into the top layer:

- day 0: 0.25 mol/m³ into layer 0 (1 mol/m² of column)
- day 1.5: 1 mol/m³ into layer 0 (4 mol/m² of column)

each with particle radii lognormal by number (median 3 µm, geometric standard
deviation 1.8). The run lasts 3 days, exchanging CO₂ with the air at the surface.

**Who does what** (modules of `carbonate_process_model`).
- **`particles`**, the particles model, carries the particles: size bins, sinking, dissolution and
  growth, fragmentation, aggregation, nucleation, and the budget that turns each mol of mineral
  dissolved or grown into ALK, DIC, Mg and Ca.
- **`chemistry`** solves the carbonate system in every layer, every step (pH, CO₂*, Ω;
  `KeiCO2PythonSolver`) and gives the seawater composition; **`gas_transfer`** the air-sea transfer
  velocity.
- **The mineral data** (`data/rate_parameters.csv`, read by `kinetics`) gives **every mineral value**:
  molar mass, density, the rate law's form and constants, the nucleation law; stoichiometry comes
  from `chemistry.base.REAGENTS`. `coupling.particle_mineral` hands them to the particles model.
- **This script** is the host: column geometry, vertical mixing, the doses, air-sea exchange into
  the top layer, the coupling loop, and the placeholders marked below.

Each 600 s step: the particles model advances the particles with that step's Ω held fixed
(substepping internally for stability) and returns the solute changes, which are added to each
layer; CO₂ is exchanged at the surface; everything, particles included, is mixed vertically; the
chemistry is solved again.

## Results

| | |
|---|---|
| Brucite dosed | 5,000 mmol/m² (ALK potential 10,000 mmol/m²) |
| ALK added to the column by day 3 | 9,971 mmol/m², of which 8,802 in the mixed layer |
| Brucite left as particles | 0.0388 mmol/m² |
| Calcite formed | 14.2 mmol/m² (first nucleated: day 1.91) |
| Surface pH, peak | 8.627 |
| Surface calcite Ω, peak | 11.39 |
| CO₂ taken up from the air | 89.6 mmol/m² (0.009 mol C per mol ALK added; far from equilibrium after 3 days) |

## Parameterizations

**Carbonate chemistry** (`chemistry`, `KeiCO2PythonSolver`): pH from DIC and ALK on the total
scale. K₀: Weiss & Price (1980); K₁, K₂: Lueker, Dickson & Keeling (2000), as in MARBL; K_B:
Millero (1995) from Dickson (1990); K_W: Millero (1995); K_SO₄: Dickson (1990); K_F: Dickson &
Riley (1979); phosphate and silicate: DOE (1994) with Millero (1974), Millero (1995). Total
borate, sulfate, fluoride and the seawater composition (Mg 0.05282, Ca
0.01028 mol/kg at S 35): Millero et al. (2008). Mg and Ca enter the
saturation states only, not the pH solve.

**Saturation states** (`chemistry.base`). Ω_calcite = Ca_T [CO₃²⁻]_T / K*sp, K*sp from Mucci (1983).
Ω_brucite = Mg_T [OH⁻]_T² / K*sp, with K*sp(T, S) fitted to PHREEQC's pitzer.dat
database (`scripts/calibrate_brucite_ksp.py`); no measured seawater value exists.

**Air-sea CO₂ exchange** (`gas_transfer.piston_velocity`, applied by this script to
the top layer): F = k_w (CO₂*_sat − CO₂*), k_w = 0.31 u₁₀² (Sc/660)^−½ (Wanninkhof 1992), with the
Schmidt number Sc for seawater from Wanninkhof (1992) scaled by (0.9 + S/350). u₁₀ = 7 m/s,
atmosphere 420 ppm, so k_w = 13.3 cm/h.

**Dissolution and growth** (the rate law's form and constants from `kinetics` and the mineral data,
applied to each particle size by `particles`). Per unit mineral surface, in mol/m²/s:

    R = roughness × (k_a a_H^n + k_n)(1 − Ω)      Ω < 1 (dissolution)
    R = −roughness × k_p (Ω − 1)^n_p               Ω > 1 (growth)
    k(T) = k₂₅ exp[−(Eₐ/R)(1/T − 1/298.15 K)],     a_H = 10^−pH

A particle's radius then changes as dr/dt = −R × V_m (molar volume). The constants are per unit of
the surface area measured in the source experiments (for powders, usually by gas adsorption, which
exceeds a smooth sphere's area). `roughness` stands for that ratio when the rate is applied to the
particles model's spherical particles. **No source in the mineral data gives it a value** (see Flags).

**Nucleation** (the induction-time law, `kinetics.InductionTimeAccumulator`, run in each layer by
`particles`): while a layer holds none of the mineral, a progress p grows at 1/τ(Ω), with
τ(Ω) = τ_ref exp[B (1/ln²Ω − 1/ln²Ω_c)] (no progress at Ω ≤ 1). When p reaches 1, n_seed spheres of
radius r_seed are added and p restarts. Checked at the start of each step.

**Sinking** (`particles`): Stokes, w = (2/9)(ρ_p − ρ_sw) g r²/μ_sw, with each layer's seawater viscosity
μ_sw(T, S) (Sharqawy, Lienhard & Zubair 2010) and density ρ_sw(T, S) (UNESCO 1981; Millero & Poisson
1981). Particles leave through the bottom of the column.

**Fragmentation** (`particles`): binary splitting at the rate b = b₀ G (r/r*)^ξ, with G = (ε/ν)^½.

**Aggregation** (`particles`): collision kernel β = Brownian 2kT(rᵢ+rⱼ)(1/rᵢ+1/rⱼ)/(3μ) + turbulent shear
(4/3) G (rᵢ+rⱼ)³ (Saffman & Turner 1956) + differential settling π(rᵢ+rⱼ)²|wᵢ−wⱼ|, times a
stickiness α; T and μ are each layer's. Particles aggregate only with their own mineral.

**Particle sizes** (`particles`): 16 log-spaced bins from 0.5 to 100 µm radius. Each bin
holds a number N and a mass M, with a power law n(r) ∝ r^−β fitted to them; dissolution and growth
shift that distribution exactly over each substep.

**Vertical mixing** (this script): explicit diffusion of ALK, DIC, Mg, Ca and the particles with Kz
0.005 m²/s above 20 m and 1e-05 m²/s below; no flux through the top or bottom.

## Values and sources

*Where it lives*: **mineral data** is `src/carbonate_process_model/data/rate_parameters.csv`;
**this script** is `examples/column_movie/brucite_column_movie.py`; **particles default** is
`particles.Params`.

| Quantity | Value | Where it lives | Source |
|---|---|---|---|
| Brucite molar mass | 58.3197 g/mol | mineral data | formula weight of Mg(OH)₂ |
| Brucite density | 2.39 g/cm³ | mineral data | given there without a citation |
| Brucite acid dissolution | k_a 1.862e-05 mol/m²/s, order 0.5 in a_H, Eₐ 59 kJ/mol | mineral data | Palandri & Kharaka (2004), USGS Open-File Report 2004-1068; Pokrovsky & Schott (2004), GCA 68, 31-45 (as cited in `rate_parameters.csv`) |
| Brucite neutral dissolution | k_n 5.754e-09 mol/m²/s, Eₐ 42 kJ/mol | mineral data | Palandri & Kharaka (2004), USGS Open-File Report 2004-1068; Pokrovsky & Schott (2004), GCA 68, 31-45 (as cited in `rate_parameters.csv`) |
| Brucite roughness | 1000 | this script | **placeholder**; blank in the mineral data |
| Brucite growth | not used (Ω ≤ 0.01 throughout) | — | blank in the mineral data |
| Brucite nucleation | none (dosed only) | mineral data | blank there |
| Calcite molar mass, density | 100.087 g/mol, 2.71 g/cm³ | mineral data | standard values; given there without a citation |
| Calcite growth | k_p 2e-10 mol/m²/s, order 2, no T dependence, roughness 1 | this script | **placeholder**; blank in the mineral data |
| Calcite dissolution | k_n 1e-09 mol/m²/s (unused: Ω > 1 throughout) | this script | **placeholder** |
| Calcite nucleation | Ω_c 10, B 50, τ_ref 6 h, n_seed 1e+08 per kg, r_seed 0.6 µm | this script | **placeholder**; blank in the mineral data |
| Stoichiometry | brucite → Mg + 2 ALK; calcite → Ca + DIC + 2 ALK | `chemistry.base.REAGENTS` | charge balance |
| Seawater viscosity, density | from each layer's T, S | `particles.seawater` | Sharqawy et al. (2010); UNESCO (1981) |
| Turbulent dissipation ε | 1e-08 m²/s³ | particles default | not tied to the mixing |
| Fragmentation b₀, ξ, r* | 0.001, 1, 10 µm | particles default | not constrained by data |
| Stickiness α | 0.1 | particles default | not constrained by data |
| Size bins | 16 bins, 0.5–100 µm | this script | chosen |
| Column, mixing | 30 × 4 m; Kz 0.005 / 1e-05 m²/s; MLD 20 m | this script | chosen |
| Water | 15 °C, S 35, ALK 2300, DIC 2050 mmol/m³ | this script | chosen (typical surface seawater) |
| Doses | as above; median radius 3 µm, GSD 1.8 | this script | chosen |
| Wind, atmospheric CO₂ | 7 m/s, 420 ppm | this script | chosen |
| Time step | 600 s (the particles model substeps for stability) | this script | chosen |

## Flags: what needs more work

1. **Brucite roughness (1000) has no source.** It sets how fast the slurry dissolves: at 1
   (smooth spheres) brucite at pH 8.1 and 15 °C shrinks about 0.008 µm a day and a dose would
   last about a year; at 1000, about 8.3 µm a day. Whether to keep a roughness at all, or
   use an effective dissolution rate measured on slurries in seawater, is open.
2. **All calcite kinetics are placeholders** (growth, dissolution, nucleation), chosen so that
   calcite forms only where the doses push Ω well above its ambient value. The mineral data has no
   calcite rate data.
3. **The slurry's size distribution is assumed.** It decides how much sinks below the mixed layer
   before dissolving.
4. **Fragmentation and aggregation parameters are the particles model's defaults**, with no data
   behind them, and ε is a constant, not tied to the mixing.
5. **The doses are large** (several mol/m²) compared with field OAE, so the changes are visible.
6. **The scenario is simple:** a constant mixed layer, no currents or horizontal dilution, and one
   gas-exchange rate at the surface.
