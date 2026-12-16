# Example: brucite slurry in a realistic water column

**This is an example of what the model can show, not a validated prediction or a test of it. The water column is
synthetic**: smooth formulas laid out like ROMS-MARBL output, not model output or observations.

Movie: [`brucite_slurry_realistic.mp4`](brucite_slurry_realistic.mp4), or as a looping GIF, [`brucite_slurry_realistic.gif`](brucite_slurry_realistic.gif). Made by
`examples/column_movie/realistic_column_movies.py`, which writes this file from the values it used. The panels are those of
the [simple version](../brucite_slurry/brucite_slurry_simple.md#what-the-movie-shows); the dashed line is the surface boundary layer.

## The experiment

![starting profiles](../realistic_water_column.png)

Mixing is strongest in the middle of an 18 m surface boundary layer and fades smoothly into a weakly mixed interior, with
a thermocline below. The water is the file's own. The column is 40 layers of 2 m, under a 7 m/s wind and 420 ppm CO₂
(wanninkhof2014 gas transfer). It runs 3 days. Doses:

- day 0: 250 mmol/m³ of Mg(OH)2 over 0–4 m (1 mol/m²)
- day 1.5: 1000 mmol/m³ of Mg(OH)2 over 0–4 m (4 mol/m²)

The slurry's particle radii are lognormal by number (median 3 µm, geometric standard
deviation 1.8; assumed). Brucite's roughness (1000) is a placeholder, and sets how fast it dissolves.

## Results

| | |
|---|---|
| pH, peak | 8.59 |
| Ω aragonite, peak | 7.1 |
| Brucite, most present | 4 mol/m² on day 1.5; 0.00011 left at the end, 0.0013 sunk out of the bottom |
| Aragonite formed | 0 mol/m² (0 of it sunk out of the bottom) |
| Column ALK at the end, against the start | +10.0 mol/m², of which +2.2 below 18 m |
| CO₂ taken up from the air | 63 mmol/m² |

**No aragonite forms.** Its Ω peaks at 7.1, far below the onset at 29. Calcite isn't allowed to
form: the mineral data has no rates for it, and in seawater dissolved Mg hinders new calcite crystals.

## Limits

1. Aragonite's onset and growth are **tuned** to the NaOH experiments of Ringham et al. (2024), not measured.
2. The doses are far larger than field OAE.
3. The water and mixing stay as they are at the start: no day and night, storms, currents or biology. The mixing does not
   respond to the doses or the wind.
4. The bottom of the column, at 80 m, is a cut through deeper water; particles that reach it are counted as sunk.
5. DIC and ALK are not in balance with the mixing, so they drift a little even without a dose.
