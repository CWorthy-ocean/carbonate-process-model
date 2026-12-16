# Example: NaOH doses and secondary precipitation (brucite, then aragonite)

**This is an example of what the model can show, not a validated prediction or a test of it.**

Movie: [`aragonite_column.mp4`](aragonite_column.mp4), or as a looping GIF,
[`aragonite_column.gif`](aragonite_column.gif). Made by `examples/column_movie/aragonite_column_movie.py`,
which writes this file from the values it used.

## What the movie shows

The first dose raises alkalinity and it stays raised. After the second, brucite forms within the hour and
holds the pH down. Aragonite follows more slowly, removing 2 mol of alkalinity per mol of CaCO₃; as it
does, the brucite dissolves again and feeds it. The aragonite sinks out.

- **Top:** cumulative CO₂ taken up from the air (mmol/m²).
- **Left:** pH (solid) and the saturation states Ω of brucite and aragonite (dashed, log scale on the top axis).
- **Centre:** the water column, coloured by the change in alkalinity since the start. Water *below* its
  starting alkalinity is drawn in the same darkest blue as no change. Each dot is the particles of
  one size in one layer (orange brucite, yellow aragonite); its area grows with the log of the amount. The dashed line is the base
  of the mixed layer.
- **Right:** particulate mineral per layer (log scale; amounts below 0.01 mmol/m³ are off the plot).
- **Bottom:** change in the whole column's alkalinity (line) and the NaOH doses (bars), both mol/m²;
  each mol of NaOH adds 1 mol of alkalinity.
- **Wide, faint lines** (left): the profiles before any dose.

## The experiment

A 60 m column (30 layers) at 18 °C and salinity 35, starting at ALK 2300 and DIC
2050 mmol/m³, with a 12 m mixed layer (Kz 0.005 m²/s; 1e-05 below), wind 7 m/s and
420 ppm CO₂. It runs 5 days in 100 s steps. NaOH doses:

- day 0.25: 1000 mmol/m³ through the mixed layer (12 mol/m² of column)
- day 1.5: 1400 mmol/m³ through the mixed layer (16.8 mol/m² of column)

## Results

| | |
|---|---|
| Ω aragonite, peak after the first dose / overall | 14.0 / 24.2 |
| pH, peak after the first dose / overall | 9.00 / 9.64 |
| ALK added by the doses | 28.8 mol/m² |
| Brucite, most present | 3.4 mol/m², on day 1.7; 0.13 left at the end |
| Aragonite formed | 18.9 mol/m² (3.8 of it sunk out of the bottom) |
| ALK removed by the aragonite | 37.7 mol/m² |
| Column ALK at the end, against the start | -9.2 mol/m² |

## Aragonite kinetics

The size-resolved fit to the NaOH experiments of Ringham et al. (2024, Biogeosciences 21, 3551), from
`examples/ringham2024/ringham2024_particles.py`: nucleation J = J₀ exp(−B/ln²Ω) with J₀ 2.42e+21 /m³/s and
B 316, into particles of 0.1 µm radius; growth 2.38e-09 (Ω − 1)² mol/m²/s. No dissolution
(Ω aragonite is never below 2.6 here).

## Brucite kinetics

| | Value | Basis |
|---|---|---|
| Growth | 1e-09 (Ω − 1)^2 mol/m²/s × roughness | **placeholder rate**; order 2 assumed |
| Roughness | 1000 | **placeholder**, as in the brucite slurry example; also multiplies dissolution |
| Onset | Ω 3, within 10 min | assumed, as in section 10 of the Ringham notebook |
| Seeds | 1e+10 per kg, 0.12 µm | assumed, about as in the notebook |
| Dissolution | the mineral data's rates | Palandri & Kharaka (2004) |

Brucite first, then aragonite, is the order seen by X-ray diffraction in the duplicate pH 10.3 aquaria of
Ringham et al. (2024), where the brucite was gone within about a day. Here it lasts longer. The rate
decides how much it matters: with growth 100 times slower, at most 0.9 mol/m² of brucite forms and
aragonite grows almost as if it were absent.

## Limits

1. **The doses are far larger than field OAE**, chosen to cross the onset.
2. **The fit precipitates too readily near pH 9.5–9.9**: it forms aragonite in the held-back aquaria where
   the experiments show little. The timing and amount here are illustrative.
3. **How fast brucite forms is not known**, so neither is how long it delays the aragonite (see above).
   Its Ω peaks at 1.7 in this run.
4. **Nucleation is in clear water only**: no seeding by dosed or natural particles, which could start it at
   lower Ω.
5. **The CO₂ uptake does not show the precipitation's effect.** At this pH the surface water holds almost
   no CO₂ either way, so uptake runs at the rate gas exchange allows; the loss of alkalinity limits it
   only over months.
6. The aragonite rates have no temperature dependence, and were fitted at 18–20 °C and salinity 28–31.
