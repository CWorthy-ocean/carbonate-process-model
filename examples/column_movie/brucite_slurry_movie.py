"""Example movie of brucite slurry doses in a water column, with a document of every value used.

Run with the package's column model, `carbonate_process_model.column.CarbonateColumnModel`:
brucite dosed as a slurry, sinking and dissolving. No CaCO3 can form here: the
mineral data has no calcite rates, and aragonite's onset is far above this
run's saturation (realistic_column_movies.py allows it, and none forms). Every mineral value (molar mass, density,
stoichiometry, rate law, nucleation) comes from the package's mineral data;
values that data leaves blank are set below as clearly marked placeholders.

Writes movies/brucite_slurry/brucite_slurry_simple.mp4 (the movie), the same as a looping .gif, and
movies/brucite_slurry/brucite_slurry_simple.md beside them (every parameterization and value, with its source, and the run's
results), and output/brucite_slurry_simple.nc (the run's output), all in this folder. Needs the
`viz` extra (matplotlib, ffmpeg). Takes about a minute and a half;
--redraw redraws from the saved output.

    python examples/column_movie/brucite_slurry_movie.py [--redraw]
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

from carbonate_process_model.box import Dose
from carbonate_process_model.chemistry.base import seawater_mol_kg
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.column import CarbonateColumnModel
from carbonate_process_model.coupling import KG_PER_M3, ParticlePopulation, SizeDistribution, SizeResolvedParticles
from carbonate_process_model.gas_transfer import DEFAULT_GAS_TRANSFER, GAS_TRANSFER_MODELS, piston_velocity
from carbonate_process_model.particles import default_params
from carbonate_process_model.viz import History, render_column_movie
from carbonate_process_model.viz.column_view import DOT_DECADES

HERE = Path(__file__).parent
MOVIE = HERE / "movies" / "brucite_slurry" / "brucite_slurry_simple.mp4"
CARD = MOVIE.with_suffix(".md")
RECORD = HERE / "output" / "brucite_slurry_simple.nc"

# ---------------------------------------------------------------- scenario (chosen)
SCENARIO = dict(
    days=3.0, dt=600.0, frame_every=1800.0,  # s
    n_layers=30, layer_dz=4.0,  # m
    mld=20.0, kz_mixed=5e-3, kz_deep=1e-5,  # m, m^2/s
    temp=15.0, sal=35.0, alk=2300.0, dic=2050.0,  # degC, -, mmol/m^3
    wind=7.0, atm_co2=420.0, gas_transfer=DEFAULT_GAS_TRANSFER,  # m/s at 10 m, ppm, a GAS_TRANSFER_MODELS name
    r_min=0.5, r_max=100.0, n_bins=16,  # um
    dose_median_radius=3.0, dose_gsd=1.8,  # um, -
)
DOSES = [(0.0, 0, 0.25), (1.5, 0, 1.0)]  # (day, layer, mol/m^3 of brucite into that layer)

# ------------------------------------ minerals: the package's mineral data, plus placeholders
# Brucite: its dissolution constants from data/rate_parameters.csv. Its
# roughness is blank there and set here; it never becomes supersaturated in
# this run, so its blank growth constants are not needed (allow_growth=False).
BRUCITE = ParticlePopulation("Brucite", overrides=dict(roughness=1000.0), allow_growth=False)
PK2004 = ("Palandri & Kharaka (2004), USGS Open-File Report 2004-1068; Pokrovsky & Schott (2004), "
          "GCA 68, 31-45 (as cited in `rate_parameters.csv`)")


def run(s=SCENARIO, doses=DOSES):
    """Run the column; returns its output Dataset."""
    particles = SizeResolvedParticles([BRUCITE], r_min=s["r_min"], r_max=s["r_max"], n_bins=s["n_bins"])
    model = CarbonateColumnModel(KeiCO2PythonSolver(), dz=s["layer_dz"], n_layers=s["n_layers"], mixed_layer_depth=s["mld"],
                                 kz_mixed=s["kz_mixed"], kz_deep=s["kz_deep"], particles=particles, dt=s["dt"])
    sizes = SizeDistribution(median_radius=s["dose_median_radius"], gsd=s["dose_gsd"])
    return model.run(days=s["days"], dic0=s["dic"], alk=s["alk"], temp=s["temp"], sal=s["sal"], wind=s["wind"],
                     atm_co2=s["atm_co2"], piston_model=s["gas_transfer"], output_every=s["frame_every"],
                     doses=[Dose(day * 24.0, "Mg(OH)2", moles / KG_PER_M3, particles=sizes,
                                 depth_range=(layer * s["layer_dz"], (layer + 1) * s["layer_dz"]))
                            for day, layer, moles in doses])


# ------------------------------------------------------------------ the document

def write_card(ds, s=SCENARIO, doses=DOSES):
    """Write the document that goes with the movie, from the values this run used."""
    h = History.from_dataset(ds)
    p = default_params()
    gas = GAS_TRANSFER_MODELS[s["gas_transfer"]]
    b = BRUCITE.law()
    dz = h.dz
    mol = h.particulate_moles() * 1e3  # mmol/m^3
    dot_max = (h.M / h.molar_mass[None, :, None, None]).max() * 1e3  # mmol/m^3, the largest dot
    alk = h.profiles["alk"]
    added = (alk[-1] - alk[0]) * dz  # mmol/m^2 per layer
    dosed = sum(m * dz[layer] for _, layer, m in doses) * 1e3  # mmol/m^2 of brucite
    uptake = float(ds.uptake[-1])
    seawater = seawater_mol_kg(s["sal"])
    k_w = piston_velocity(s["wind"], s["temp"], s["sal"], piston_model=s["gas_transfer"])  # m/s
    rough = b.roughness
    shrink = 0.00827 * rough  # um/day at pH 8.1, 15 degC (rate x molar volume)
    dose_lines = "".join(f"\n- day {d:g}: {m:g} mol/m³ into layer {layer} ({m * dz[layer]:g} mol/m² of column)"
                         for d, layer, m in doses)
    text = f"""# Example: brucite slurry doses in a water column

**This is an example of what the model can show, not a validated prediction or a test of it.**

Movie: [`brucite_slurry_simple.mp4`](brucite_slurry_simple.mp4), or as a looping GIF,
[`brucite_slurry_simple.gif`](brucite_slurry_simple.gif). Made by `examples/column_movie/brucite_slurry_movie.py`,
which writes this file in the same run from the values it used.

## What the movie shows

- **Left:** pH (solid black) and the saturation state Ω of brucite (dashed, log
  scale on the top axis; dotted line Ω = 1) against depth.
- **Centre:** the water column, coloured by the change in alkalinity since the start. Each dot
  is the particles of one size (x-axis, radius) in one layer; its area grows with the log of
  their mineral content, from {dot_max * 10.0 ** -DOT_DECADES:.2g} to {dot_max:.3g} mmol/m³ (smaller amounts are not drawn). The dots are brucite. The dashed line is the base of
  the mixed layer.
- **Right:** particulate brucite per layer (log scale; amounts below 0.01 mmol/m³ are
  off the plot).
- **Wide, faint lines** (left and right): the profiles at the start of the run, just after the
  first dose went into the top layer.
- **Top:** the cumulative CO₂ taken up from the air (mmol/m²), with the current time marked.
- **Bottom:** the change in the whole column's alkalinity since the start (line, mol/m²) and the
  brucite doses (bars, mol of brucite per m²; each mol can add 2 mol of alkalinity).

## The experiment

A {s['n_layers'] * s['layer_dz']:g} m column of {s['n_layers']} layers ({s['layer_dz']:g} m each) at {s['temp']:g} °C and
salinity {s['sal']:g}, starting at ALK {s['alk']:g} and DIC {s['dic']:g} mmol/m³ (pH {h.profiles['ph'][0, 0]:.2f}). A
{s['mld']:g} m mixed layer sits on weakly mixed water. Brucite slurry is dosed into the top layer:
{dose_lines}

each with particle radii lognormal by number (median {s['dose_median_radius']:g} µm, geometric standard
deviation {s['dose_gsd']:g}). The run lasts {s['days']:g} days, exchanging CO₂ with the air at the surface.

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
- **`column`**, the column model, runs them together: layers, doses, vertical mixing, and air-sea
  exchange into the top layer. This script only describes the experiment, with the placeholders
  marked below.

Each {s['dt']:g} s step (`column`'s module docstring has the details): doses are added; the
chemistry is solved; the particles advance with Ω held fixed, in shorter sub-steps while a mineral
changes its own Ω fast, and what they release or take up is added to each layer; CO₂ is exchanged
at the surface; everything, particles included, is mixed vertically.

## Results

| | |
|---|---|
| Brucite dosed | {dosed:,.0f} mmol/m² (ALK potential {2 * dosed:,.0f} mmol/m²) |
| ALK added to the column by day {s['days']:g} | {added.sum():,.0f} mmol/m², of which {added[np.cumsum(dz) <= s['mld']].sum():,.0f} in the mixed layer |
| Brucite left as particles | {(mol[-1, 0] * dz).sum():.3g} mmol/m² |
| Surface pH, peak | {h.profiles['ph'][:, 0].max():.3f} |
| Surface Ω of aragonite / calcite, peak | {h.profiles['omega_aragonite'][:, 0].max():.1f} / {h.profiles['omega_calcite'][:, 0].max():.1f} |
| CO₂ taken up from the air | {uptake:,.1f} mmol/m² ({uptake / max(added.sum(), 1e-30):.3f} mol C per mol ALK added; far from equilibrium after {s['days']:g} days) |

## Parameterizations

**Carbonate chemistry** (`chemistry`, `KeiCO2PythonSolver`): pH from DIC and ALK on the total
scale. K₀: Weiss & Price (1980); K₁, K₂: Lueker, Dickson & Keeling (2000), as in MARBL; K_B:
Millero (1995) from Dickson (1990); K_W: Millero (1995); K_SO₄: Dickson (1990); K_F: Dickson &
Riley (1979); phosphate and silicate: DOE (1994) with Millero (1974), Millero (1995). Total
borate, sulfate, fluoride and the seawater composition (Mg {seawater['Mg']:.5f}, Ca
{seawater['Ca']:.5f} mol/kg at S {s['sal']:g}): Millero et al. (2008). Mg and Ca enter the
saturation states only, not the pH solve.

**Saturation states** (`chemistry.base`). Ω_calcite = Ca_T [CO₃²⁻]_T / K*sp, K*sp from Mucci (1983).
Ω_brucite = Mg_T [OH⁻]_T² / K*sp, with K*sp(T, S) fitted to PHREEQC's pitzer.dat
database (`scripts/calibrate_brucite_ksp.py`); no measured seawater value exists.

**Air-sea CO₂ exchange** (`gas_transfer.piston_velocity`, applied by `column` to
the top layer): F = k_w (CO₂*_sat − CO₂*), k_w = {gas.formula} in cm/h ({gas.reference}), with the
Schmidt number Sc for seawater from Wanninkhof (1992) scaled by (0.9 + S/350). u₁₀ = {s['wind']:g} m/s,
atmosphere {s['atm_co2']:g} ppm, so k_w = {k_w * 3.6e5:.1f} cm/h.

**Dissolution and growth** (the rate law's form and constants from `kinetics` and the mineral data,
applied to each particle size by `particles`). Per unit mineral surface, in mol/m²/s:

    R = roughness × (k_a a_H^n + k_n)(1 − Ω)      Ω < 1 (dissolution)
    R = −roughness × k_p (Ω − 1)^n_p               Ω > 1 (growth)
    k(T) = k₂₅ exp[−(Eₐ/R)(1/T − 1/298.15 K)],     a_H = 10^−pH

A particle's radius then changes as dr/dt = −R × V_m (molar volume). The constants are per unit of
the surface area measured in the source experiments (for powders, usually by gas adsorption, which
exceeds a smooth sphere's area). `roughness` stands for that ratio when the rate is applied to the
particles model's spherical particles. **No source in the mineral data gives it a value** (see Flags).

**Sinking** (`particles`): Stokes, w = (2/9)(ρ_p − ρ_sw) g r²/μ_sw, with each layer's seawater viscosity
μ_sw(T, S) (Sharqawy, Lienhard & Zubair 2010) and density ρ_sw(T, S) (UNESCO 1981; Millero & Poisson
1981). Particles leave through the bottom of the column.

**Fragmentation** (`particles`): binary splitting at the rate b = b₀ G (r/r*)^ξ, with G = (ε/ν)^½.

**Aggregation** (`particles`): collision kernel β = Brownian 2kT(rᵢ+rⱼ)(1/rᵢ+1/rⱼ)/(3μ) + turbulent shear
(4/3) G (rᵢ+rⱼ)³ (Saffman & Turner 1956) + differential settling π(rᵢ+rⱼ)²|wᵢ−wⱼ|, times a
stickiness α; T and μ are each layer's. Particles aggregate only with their own mineral.

**Particle sizes** (`particles`): {s['n_bins']} log-spaced bins from {s['r_min']:g} to {s['r_max']:g} µm radius. Each bin
holds a number N and a mass M, with a power law n(r) ∝ r^−β fitted to them; dissolution and growth
shift that distribution exactly over each substep.

**Vertical mixing** (`column.mix`): implicit diffusion of ALK, DIC, Mg, Ca and the particles with Kz
{s['kz_mixed']:g} m²/s above {s['mld']:g} m and {s['kz_deep']:g} m²/s below; no flux through the top or bottom.

## Values and sources

*Where it lives*: **mineral data** is `src/carbonate_process_model/data/rate_parameters.csv`;
**this script** is `examples/column_movie/brucite_slurry_movie.py`; **particles default** is
`particles.Params`.

| Quantity | Value | Where it lives | Source |
|---|---|---|---|
| Brucite molar mass | {b.molar_mass:g} g/mol | mineral data | formula weight of Mg(OH)₂ |
| Brucite density | {b.density:g} g/cm³ | mineral data | given there without a citation |
| Brucite acid dissolution | k_a {b.k_a25:g} mol/m²/s, order {b.acid_order:g} in a_H, Eₐ {b.e_a / 1e3:g} kJ/mol | mineral data | {PK2004} |
| Brucite neutral dissolution | k_n {b.k_n25:g} mol/m²/s, Eₐ {b.e_n / 1e3:g} kJ/mol | mineral data | {PK2004} |
| Brucite roughness | {rough:g} | this script | **placeholder**; blank in the mineral data |
| Brucite growth | not used (Ω ≤ {h.profiles['omega_brucite'].max():.2g} throughout) | — | blank in the mineral data |
| Brucite nucleation | none (dosed only) | mineral data | blank there |
| Stoichiometry | brucite → Mg + 2 ALK | `chemistry.base.REAGENTS` | charge balance |
| Seawater viscosity, density | from each layer's T, S | `particles.seawater` | Sharqawy et al. (2010); UNESCO (1981) |
| Turbulent dissipation ε | {p.eps_turb:g} m²/s³ | particles default | not tied to the mixing |
| Fragmentation b₀, ξ, r* | {p.b0_frag:g}, {p.xi_frag:g}, {p.rstar_frag:g} µm | particles default | not constrained by data |
| Stickiness α | {p.alpha_stick:g} | particles default | not constrained by data |
| Size bins | {s['n_bins']} bins, {s['r_min']:g}–{s['r_max']:g} µm | this script | chosen |
| Column, mixing | {s['n_layers']} × {s['layer_dz']:g} m; Kz {s['kz_mixed']:g} / {s['kz_deep']:g} m²/s; MLD {s['mld']:g} m | this script | chosen |
| Water | {s['temp']:g} °C, S {s['sal']:g}, ALK {s['alk']:g}, DIC {s['dic']:g} mmol/m³ | this script | chosen (typical surface seawater) |
| Doses | as above; median radius {s['dose_median_radius']:g} µm, GSD {s['dose_gsd']:g} | this script | chosen |
| Wind, atmospheric CO₂ | {s['wind']:g} m/s, {s['atm_co2']:g} ppm | this script | chosen |
| Time step | {s['dt']:g} s, shorter while minerals form fast | this script | chosen |

## Flags: what needs more work

1. **Brucite roughness ({rough:g}) has no source.** It sets how fast the slurry dissolves: at 1
   (smooth spheres) brucite at pH 8.1 and 15 °C shrinks about 0.008 µm a day and a dose would
   last about a year; at {rough:g}, about {shrink:.2g} µm a day. Whether to keep a roughness at all, or
   use an effective dissolution rate measured on slurries in seawater, is open.
2. **CaCO₃ is left out.** The water is oversaturated with aragonite and calcite throughout, but Ω stays far below the
   aragonite onset tuned to Ringham et al. (2024), 29, and in seawater Mg hinders new calcite crystals. CaCO₃ growing on
   surfaces already present, such as shells or the slurry itself, is not in the model.
3. **The slurry's size distribution is assumed.** It decides how much sinks below the mixed layer
   before dissolving.
4. **Fragmentation and aggregation parameters are the particles model's defaults**, with no data
   behind them, and ε is a constant, not tied to the mixing.
5. **The doses are large** (several mol/m²) compared with field OAE, so the changes are visible.
6. **The scenario is simple:** a constant mixed layer, no currents or horizontal dilution, and one
   gas-exchange rate at the surface.
"""
    CARD.write_text(text)
    return CARD


def main():
    if "--redraw" in sys.argv[1:]:
        ds = xr.load_dataset(RECORD)
    else:
        ds = run()
        RECORD.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(RECORD)
    MOVIE.parent.mkdir(parents=True, exist_ok=True)
    print("wrote", write_card(ds))
    for path in (MOVIE, MOVIE.with_suffix(".gif")):
        print("wrote", render_column_movie(History.from_dataset(ds), path,
                                           title="Example: brucite slurry doses in a water column"))


if __name__ == "__main__":
    main()
