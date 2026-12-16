# Example: NaOH and runaway aragonite in a realistic water column

**This is an example of what the model can show, not a validated prediction or a test of it. The water column is
synthetic**: smooth formulas laid out like ROMS-MARBL output, not model output or observations.

Movie: [`runaway_aragonite_realistic.mp4`](runaway_aragonite_realistic.mp4), or as a looping GIF, [`runaway_aragonite_realistic.gif`](runaway_aragonite_realistic.gif). Made by
`examples/column_movie/realistic_column_movies.py`, which writes this file from the values it used. The panels are those of
the [simple version](../brucite_slurry/brucite_slurry_simple.md#what-the-movie-shows); the dashed line is the surface boundary layer.

## The experiment

![starting profiles](../realistic_water_column.png)

Mixing is strongest in the middle of an 18 m surface boundary layer and fades smoothly into a weakly mixed interior, with
a thermocline below. The file's DIC and ALK profiles are shifted to start from Ringham et al.'s (2024) aquarium water at the surface (DIC 2346, ALK 2597 mmol/m³). Its mixing, temperature and salinity are the file's. The column is 40 layers of 2 m, under a 7 m/s wind and 420 ppm CO₂
(wanninkhof2014 gas transfer). It runs 5 days. Doses:

- day 0.25: 1000 mmol/m³ of NaOH over 0–18 m (18 mol/m²)
- day 1.5: 1800 mmol/m³ of NaOH over 0–18 m (32.4 mol/m²)


## Results

| | |
|---|---|
| pH, peak | 10.15 |
| Ω aragonite, peak | 32.4 |
| Brucite, most present | 4.8 mol/m² on day 1.6; 0 left at the end, 0 sunk out of the bottom |
| Aragonite formed | 42.7 mol/m² (20.8 of it sunk out of the bottom) |
| Column ALK at the end, against the start | -34.9 mol/m², of which -8.4 below 18 m |
| CO₂ taken up from the air | 189 mmol/m² |

**The shift in DIC matters.** In the file's own water (surface DIC 2081 mmol/m³) the same experiment forms no aragonite,
even with a second dose of 3000 mmol/m³: brucite forms first and takes the alkalinity back down before
aragonite's onset (Ω 29) has been held long enough. That depends on how fast brucite forms, which is a placeholder here.

## Limits

1. Aragonite's onset and growth are **tuned** to the NaOH experiments of Ringham et al. (2024), not measured.
2. The doses are far larger than field OAE.
3. The water and mixing stay as they are at the start: no day and night, storms, currents or biology. The mixing does not
   respond to the doses or the wind.
4. The bottom of the column, at 80 m, is a cut through deeper water; particles that reach it are counted as sunk.
5. DIC and ALK are not in balance with the mixing, so they drift a little even without a dose.
