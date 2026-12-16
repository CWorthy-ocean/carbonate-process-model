# Example: NaOH doses and runaway aragonite

**This is an example of what the model can show, not a validated prediction or a test of it.**

Movie: [`runaway_aragonite_simple.mp4`](runaway_aragonite_simple.mp4), or as a looping GIF,
[`runaway_aragonite_simple.gif`](runaway_aragonite_simple.gif). Made by `examples/column_movie/runaway_aragonite_movie.py`,
which writes this file from the values it used.

## What the movie shows

The first dose raises alkalinity and it stays raised. The second takes Ω aragonite past its onset, 29.
Brucite and aragonite both start within minutes. Brucite is ahead at first and pulls the pH down; aragonite
overtakes it within about 2 hours, removing 2 mol of alkalinity per mol of CaCO₃, and the brucite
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

A 60 m column (30 layers) at 18 °C and salinity 31, starting at ALK 2597 and DIC
2346 mmol/m³, with a 12 m mixed layer (Kz 0.005 m²/s; 1e-05 below), wind 7 m/s and
420 ppm CO₂ (gas transfer: Wanninkhof (2014), as MARBL). It runs 5 days in 900 s steps, shorter while minerals form fast. NaOH doses:

- day 0.25: 1000 mmol/m³ through the mixed layer (12 mol/m² of column)
- day 1.5: 1400 mmol/m³ through the mixed layer (16.8 mol/m² of column)

The salinity, temperature, ALK and DIC are those of the aquaria in Ringham et al. (2024), and the two doses together
are close to their pH 10.0 aquarium's. **The starting DIC matters.** Ω aragonite can't pass its value with all
the DIC as carbonate, about 31 in water of DIC 2050 mmol/m³ and salinity 35. With the onset at 29, the
same doses in that water form no aragonite.

## Results

| | |
|---|---|
| Ω aragonite, peak after the first dose / overall | 15.0 / 30.9 |
| pH, peak after the first dose / overall | 8.98 / 9.90 |
| ALK added by the doses | 28.8 mol/m² |
| Brucite, most present | 1.8 mol/m², on day 1.6; 0.00 left at the end |
| Aragonite formed | 25.8 mol/m² (11.2 of it sunk out of the bottom) |
| ALK removed by the aragonite | 51.6 mol/m² |
| Column ALK at the end, against the start | -22.8 mol/m² |

## Aragonite kinetics

The package's defaults (`data/rate_parameters.csv`; `kinetics.py` says how to change them). **The onset and growth
rate are tuned, not measured**: they were chosen to reproduce the NaOH experiments of Ringham et al. (2024,
Biogeosciences 21, 3551), and other data could give other values.

| | Value | Basis |
|---|---|---|
| Onset | waits 1 h at Ω 29, minutes just above it, and 6 years at Ω 24 (B 1000) | **tuned** to Ringham et al. |
| Seeds | 1e+10 per kg, 0.1 µm | assumed |
| Growth | 4.93e-09 (Ω − 1)^2 mol/m²/s | **tuned** to Ringham et al.; order assumed |
| Dissolution | none | not needed: Ω aragonite is never below 2.7 here |

## Brucite kinetics

| | Value | Basis |
|---|---|---|
| Growth | 1e-09 (Ω − 1)^2 mol/m²/s × roughness | **placeholder rate**; order 2 assumed |
| Roughness | 1000 | **placeholder**, as in the brucite slurry example; also multiplies dissolution |
| Onset | Ω 3, within 10 min | assumed, as in section 10 of the Ringham notebook |
| Seeds | 1e+10 per kg, 0.12 µm | assumed, about as in the notebook |
| Dissolution | the mineral data's rates | Palandri & Kharaka (2004) |

Brucite first, then aragonite, is the order seen by X-ray diffraction in the duplicate pH 10.3 aquaria of
Ringham et al. (2024), where the brucite was gone within about a day.

## Limits

1. **The doses are far larger than field OAE**, chosen to cross the onset.
2. **The onset acts as a switch** at Ω 29: just below it nothing forms, just above it precipitation runs away.
   Real onset is less sharp: the tuned law forms far too much in the pH 9.9 aquarium.
3. **How fast brucite forms is not known**, so neither is how much it holds back the aragonite.
   Its Ω peaks at 5.0 in this run.
4. **Nucleation is in clear water only**: no seeding by dosed or natural particles, which could start it at
   lower Ω.
5. **The CO₂ uptake does not show the precipitation's effect.** At this pH the surface water holds almost
   no CO₂ either way, so uptake runs at the rate gas exchange allows; the loss of alkalinity limits it
   only over months.
6. The aragonite rates have no temperature dependence, and were tuned at 18–20 °C and salinity 28–31.
7. The growth rate was tuned with one particle size and a fitted loss of particles; here the particles have
   sizes, and sink instead.
