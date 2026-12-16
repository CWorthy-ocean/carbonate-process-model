"""Example movie of secondary precipitation: NaOH doses in a water column that form aragonite.

Two NaOH doses go into the mixed layer of a 1-D column. The first stays in
solution. The second starts brucite and, within minutes, aragonite, which takes
alkalinity out of the water for good (2 mol ALK per mol CaCO3) as it grows and
sinks, while the brucite dissolves again. Run with the package's column model,
`carbonate_process_model.column.CarbonateColumnModel`.

The aragonite onset (a waiting time, omega_c = 29) and growth are the package's
defaults, tuned to the NaOH experiments of Ringham et al. (2024): see
`carbonate_process_model.kinetics`. The water starts as in their aquaria. Brucite's
growth rate is a placeholder.

Writes movies/runaway_aragonite/runaway_aragonite_simple.mp4, the same as a looping .gif, and
movies/runaway_aragonite/runaway_aragonite_simple.md beside them (what it shows, values, results,
limits), and output/runaway_aragonite_simple.nc (the recorded run). Needs the `viz`
extra. `--redraw` draws the recorded run again without rerunning it.

    python examples/column_movie/runaway_aragonite_movie.py [--redraw]
"""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from carbonate_process_model.box import Dose
from carbonate_process_model.chemistry.base import MMOL_M3_PER_MOL_KG
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.column import CarbonateColumnModel
from carbonate_process_model.coupling import ParticlePopulation, SizeResolvedParticles
from carbonate_process_model.gas_transfer import DEFAULT_GAS_TRANSFER, GAS_TRANSFER_MODELS
from carbonate_process_model.kinetics import InductionTimeAccumulator, induction_nucleation
from carbonate_process_model.viz import History, render_column_movie

HERE = Path(__file__).parent
MOVIE = HERE / "movies" / "runaway_aragonite" / "runaway_aragonite_simple.mp4"
CARD = MOVIE.with_suffix(".md")
TITLE = "Example: NaOH doses and runaway aragonite"
RECORD = HERE / "output" / "runaway_aragonite_simple.nc"

SCENARIO = dict(
    days=5.0, dt=900.0, frame_every=2700.0,  # s; both doses fall on a frame
    n_layers=30, layer_dz=2.0,  # m
    mld=12.0, kz_mixed=5e-3, kz_deep=1e-5,  # m, m^2/s
    # Ringham et al.'s aquarium water: ALK 2531 and DIC 2287 umol/kg. Their extra DIC matters: omega can't pass
    # the value with all the DIC as carbonate, about 31 in water of DIC 2050 at S 35, barely above the onset at 29.
    temp=18.0, sal=31.0, alk=2597.0, dic=2346.0,  # degC, -, mmol/m^3
    wind=7.0, atm_co2=420.0, gas_transfer=DEFAULT_GAS_TRANSFER,  # m/s at 10 m, ppm, a GAS_TRANSFER_MODELS name
    r_min=0.1, r_max=30.0, n_bins=14,  # um
)
# (day, mmol/m^3 of NaOH added through the mixed layer). The first comes after the start, so
# that the first frame, which the movie measures changes from, is the undosed water.
DOSES = [(0.25, 1000.0), (1.5, 1400.0)]

ARAGONITE = ParticlePopulation(
    "Aragonite",
    # Onset and growth: the package's defaults. Dissolution is blank there; off here, as omega stays > 1.
    overrides=dict(k_a25=0.0, e_a=0.0, acid_order=0.5, k_n25=0.0, e_n=0.0))
# Brucite: dissolution from the mineral data. Its onset and growth order are the assumptions of the
# brucite tests in the Ringham notebook (section 10); k_p25 and roughness are placeholders.
BRUCITE = ParticlePopulation(
    "Brucite",
    overrides=dict(roughness=1000.0, k_p25=1e-9, e_p=0.0, n_p=2.0),
    nucleation=InductionTimeAccumulator(omega_c=3.0, steepness=1000.0, tau_ref=600.0, n_seed=1e10, r_seed=1.2e-7))


def run(s=SCENARIO, doses=DOSES, brucite=BRUCITE):
    """Run the column; returns its output Dataset."""
    particles = SizeResolvedParticles([brucite, ARAGONITE], r_min=s["r_min"], r_max=s["r_max"], n_bins=s["n_bins"])
    model = CarbonateColumnModel(KeiCO2PythonSolver(), dz=s["layer_dz"], n_layers=s["n_layers"], mixed_layer_depth=s["mld"],
                                 kz_mixed=s["kz_mixed"], kz_deep=s["kz_deep"], particles=particles, dt=s["dt"])
    return model.run(days=s["days"], dic0=s["dic"], alk=s["alk"], temp=s["temp"], sal=s["sal"], wind=s["wind"],
                     atm_co2=s["atm_co2"], piston_model=s["gas_transfer"], output_every=s["frame_every"],
                     doses=[Dose(day * 24.0, "NaOH", m / MMOL_M3_PER_MOL_KG) for day, m in doses])


def write_card(ds, s=SCENARIO, doses=DOSES):
    """Write the document that goes with the movie, from the values this run used."""
    h = History.from_dataset(ds)
    dalk = ((h.profiles["alk"] - h.profiles["alk"][0]) @ h.dz) / 1e3  # mol/m^2
    inventory = np.einsum("fml,l->fm", h.particulate_moles(), h.dz)  # mol/m^2, brucite and aragonite
    exported = float(ds.particle_export.sel(population="aragonite")[-1]) / 1e3
    formed = inventory[-1, 1] + exported
    peak = inventory[:, 0].argmax()
    law = BRUCITE.law()
    nuc = BRUCITE.nucleation
    arag, onset = ARAGONITE.law(), induction_nucleation("Aragonite")
    gas = GAS_TRANSFER_MODELS[s["gas_transfer"]]
    overtakes = (h.t[np.argmax(inventory[:, 1] > inventory[:, 0])] / 86400.0 - doses[1][0]) * 24.0  # h
    added = sum(m for _, m in doses) * s["mld"] / 1e3
    om, ph, om_b = (h.profiles[k] for k in ("omega_aragonite", "ph", "omega_brucite"))
    before = h.t < doses[1][0] * 86400.0
    dose_lines = "".join(f"\n- day {d:g}: {m:g} mmol/m³ through the mixed layer ({m * s['mld'] / 1e3:g} mol/m² of column)"
                         for d, m in doses)
    CARD.write_text(f"""# Example: NaOH doses and runaway aragonite

**This is an example of what the model can show, not a validated prediction or a test of it.**

Movie: [`runaway_aragonite_simple.mp4`](runaway_aragonite_simple.mp4), or as a looping GIF,
[`runaway_aragonite_simple.gif`](runaway_aragonite_simple.gif). Made by `examples/column_movie/runaway_aragonite_movie.py`,
which writes this file from the values it used.

## What the movie shows

The first dose raises alkalinity and it stays raised. The second takes Ω aragonite past its onset, {onset.omega_c:g}.
Brucite and aragonite both start within minutes. Brucite is ahead at first and pulls the pH down; aragonite
overtakes it within about {np.ceil(overtakes):.0f} hours, removing 2 mol of alkalinity per mol of CaCO₃, and the brucite
dissolves again and feeds it. The aragonite sinks out.

- **Top:** cumulative CO₂ taken up from the air (mmol/m²).
- **Left:** pH (solid) and the saturation states Ω of brucite and aragonite (dashed, log scale on the top axis).
- **Centre:** the water column, coloured by the change in alkalinity since the start. Water *below* its
  starting alkalinity is drawn in the same darkest blue as no change. Each dot is the particles of
  one size in one layer (red brucite, yellow aragonite); its area grows with the log of the amount. The dashed line is the base
  of the mixed layer.
- **Right:** particulate mineral per layer (log scale; amounts below 0.01 mmol/m³ are off the plot).
  Under it, the total of each mineral that has sunk out of the bottom of the column so far.
- **Bottom:** change in the whole column's alkalinity (line) and the NaOH doses (bars), both mol/m²;
  each mol of NaOH adds 1 mol of alkalinity.
- **Wide, faint lines** (left): the profiles before any dose.

## The experiment

A {s['n_layers'] * s['layer_dz']:g} m column ({s['n_layers']} layers) at {s['temp']:g} °C and salinity {s['sal']:g}, starting at ALK {s['alk']:g} and DIC
{s['dic']:g} mmol/m³, with a {s['mld']:g} m mixed layer (Kz {s['kz_mixed']:g} m²/s; {s['kz_deep']:g} below), wind {s['wind']:g} m/s and
{s['atm_co2']:g} ppm CO₂ (gas transfer: {gas.reference}). It runs {s['days']:g} days in {s['dt']:g} s steps, shorter while minerals form fast. NaOH doses:
{dose_lines}

The salinity, temperature, ALK and DIC are those of the aquaria in Ringham et al. (2024), and the two doses together
are close to their pH 10.0 aquarium's. **The starting DIC matters.** Ω aragonite can't pass its value with all
the DIC as carbonate, about 31 in water of DIC 2050 mmol/m³ and salinity 35. With the onset at {onset.omega_c:g}, the
same doses in that water form no aragonite.

## Results

| | |
|---|---|
| Ω aragonite, peak after the first dose / overall | {om[before].max():.1f} / {om.max():.1f} |
| pH, peak after the first dose / overall | {ph[before].max():.2f} / {ph.max():.2f} |
| ALK added by the doses | {added:.1f} mol/m² |
| Brucite, most present | {inventory[peak, 0]:.1f} mol/m², on day {h.t[peak] / 86400:.1f}; {inventory[-1, 0]:.2f} left at the end |
| Aragonite formed | {formed:.1f} mol/m² ({exported:.1f} of it sunk out of the bottom) |
| ALK removed by the aragonite | {2 * formed:.1f} mol/m² |
| Column ALK at the end, against the start | {dalk[-1]:+.1f} mol/m² |

## Aragonite kinetics

The package's defaults (`data/rate_parameters.csv`; `kinetics.py` says how to change them). **The onset and growth
rate are tuned, not measured**: they were chosen to reproduce the NaOH experiments of Ringham et al. (2024,
Biogeosciences 21, 3551), and other data could give other values.

| | Value | Basis |
|---|---|---|
| Onset | waits {onset.tau_ref / 3600:g} h at Ω {onset.omega_c:g}, minutes just above it, and {onset.tau(24.0) / (365.25 * 86400):.0f} years at Ω 24 (B {onset.steepness:g}) | **tuned** to Ringham et al. |
| Seeds | {onset.n_seed:g} per kg, {onset.r_seed * 1e6:g} µm | assumed |
| Growth | {arag.k_p25:.3g} (Ω − 1)^{arag.n_p:g} mol/m²/s | **tuned** to Ringham et al.; order assumed |
| Dissolution | none | not needed: Ω aragonite is never below {om.min():.1f} here |

## Brucite kinetics

| | Value | Basis |
|---|---|---|
| Growth | {law.k_p25:g} (Ω − 1)^{law.n_p:g} mol/m²/s × roughness | **placeholder rate**; order 2 assumed |
| Roughness | {law.roughness:g} | **placeholder**, as in the brucite slurry example; also multiplies dissolution |
| Onset | Ω {nuc.omega_c:g}, within {nuc.tau_ref / 60:g} min | assumed, as in section 10 of the Ringham notebook |
| Seeds | {nuc.n_seed:g} per kg, {nuc.r_seed * 1e6:g} µm | assumed, about as in the notebook |
| Dissolution | the mineral data's rates | Palandri & Kharaka (2004) |

Brucite first, then aragonite, is the order seen by X-ray diffraction in the duplicate pH 10.3 aquaria of
Ringham et al. (2024), where the brucite was gone within about a day.

## Limits

1. **The doses are far larger than field OAE**, chosen to cross the onset.
2. **The onset acts as a switch** at Ω {onset.omega_c:g}: just below it nothing forms, just above it precipitation runs away.
   Real onset is less sharp: the tuned law forms far too much in the pH 9.9 aquarium.
3. **How fast brucite forms is not known**, so neither is how much it holds back the aragonite.
   Its Ω peaks at {om_b.max():.1f} in this run.
4. **Nucleation is in clear water only**: no seeding by dosed or natural particles, which could start it at
   lower Ω.
5. **The CO₂ uptake does not show the precipitation's effect.** At this pH the surface water holds almost
   no CO₂ either way, so uptake runs at the rate gas exchange allows; the loss of alkalinity limits it
   only over months.
6. The aragonite rates have no temperature dependence, and were tuned at 18–20 °C and salinity 28–31.
7. The growth rate was tuned with one particle size and a fitted loss of particles; here the particles have
   sizes, and sink instead.
""")
    return CARD


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--redraw", action="store_true", help="draw the recorded run again")
    if parser.parse_args().redraw:
        ds = xr.load_dataset(RECORD)
    else:
        ds = run()
        RECORD.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(RECORD)
    MOVIE.parent.mkdir(parents=True, exist_ok=True)
    print("wrote", write_card(ds))
    for path in (MOVIE, MOVIE.with_suffix(".gif")):
        print("wrote", render_column_movie(History.from_dataset(ds), path, title=TITLE))


if __name__ == "__main__":
    main()
