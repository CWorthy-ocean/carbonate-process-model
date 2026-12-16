"""Example movies in a more realistic water column: a brucite slurry, and runaway aragonite.

The same two experiments as brucite_slurry_movie.py and runaway_aragonite_movie.py,
in place of their uniform water and two-step mixing a column with smooth
profiles of mixing, temperature, salinity, DIC and ALK, read as ROMS-MARBL output would
be (`water_column.load_roms_column`). The file read here is synthetic
(../water_column/make_synthetic_roms.py); point WATER at a real one to use it.

In both, aragonite is the CaCO3 that can form, with the package's default
(tuned) onset and growth. Writes movies/<name>/<name>_realistic.mp4, .gif and
.md, movies/realistic_water_column.png (the starting profiles), and the runs to
output/. Needs the `viz` extra. `--redraw` draws the saved runs again.

    python examples/column_movie/realistic_column_movies.py [brucite_slurry] [runaway_aragonite] [--redraw]
"""

import argparse
from pathlib import Path

import xarray as xr

from runaway_aragonite_movie import ARAGONITE, BRUCITE as BRUCITE_THAT_FORMS
from brucite_slurry_movie import BRUCITE as BRUCITE_DOSED
from carbonate_process_model.box import Dose
from carbonate_process_model.chemistry.base import MMOL_M3_PER_MOL_KG
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.column import CarbonateColumnModel
from carbonate_process_model.coupling import SizeDistribution, SizeResolvedParticles
from carbonate_process_model.kinetics import induction_nucleation
from carbonate_process_model.viz import History, render_column_movie
from carbonate_process_model.water_column import load_roms_column

HERE = Path(__file__).parent
WATER = HERE.parent / "water_column" / "synthetic_roms_marbl.nc"
XI, ETA = 1, 1
LAYER_DZ, N_LAYERS = 2.0, 40  # m; the file's own thinner surface layers are too fine to draw
WIND, ATM_CO2, DT = 7.0, 420.0, 900.0  # m/s, ppm, s

# Ringham et al.'s aquarium water has more DIC and ALK than the file's. Aragonite's omega can't pass the value
# with all the DIC as carbonate, so in the file's own water brucite forms first and holds it below the onset.
RINGHAM_SURFACE = dict(dic=2346.0, alk=2597.0)  # mmol/m^3, as in runaway_aragonite_movie.py

SCENARIOS = {
    "brucite_slurry": dict(
        title="Example: brucite slurry in a realistic water column", days=3.0, frame_every=1800.0, surface=None,
        populations=[BRUCITE_DOSED, ARAGONITE], sizes=dict(r_min=0.1, r_max=100.0, n_bins=18),
        # (day, reagent, mmol/m^3, top m, bottom m)
        doses=[(0.0, "Mg(OH)2", 250.0, 0.0, 4.0), (1.5, "Mg(OH)2", 1000.0, 0.0, 4.0)],
        slurry=SizeDistribution(median_radius=3.0, gsd=1.8)),
    "runaway_aragonite": dict(
        title="Example: NaOH and runaway aragonite in a realistic water column", days=5.0, frame_every=2700.0,
        surface=RINGHAM_SURFACE, populations=[BRUCITE_THAT_FORMS, ARAGONITE], sizes=dict(r_min=0.1, r_max=30.0, n_bins=14),
        doses=[(0.25, "NaOH", 1000.0, 0.0, 18.0), (1.5, "NaOH", 1800.0, 0.0, 18.0)], slurry=None),
}


def water(surface=None):
    """The file's column; with `surface`, its DIC and ALK profiles shifted to these surface values."""
    wc = load_roms_column(WATER, xi=XI, eta=ETA)
    return wc if surface is None else wc.assign({n: wc[n] + v - float(wc[n][0, 0]) for n, v in surface.items()})


def run(s):
    """Run one scenario; returns its output Dataset."""
    model = CarbonateColumnModel(KeiCO2PythonSolver(), dz=LAYER_DZ, n_layers=N_LAYERS, water_column=water(s["surface"]),
                                 particles=SizeResolvedParticles(s["populations"], **s["sizes"]), dt=DT)
    return model.run(days=s["days"], wind=WIND, atm_co2=ATM_CO2, output_every=s["frame_every"],
                     doses=[Dose(day * 24.0, reagent, amount / MMOL_M3_PER_MOL_KG, particles=s["slurry"], depth_range=(top, bottom))
                            for day, reagent, amount, top, bottom in s["doses"]])


def draw_water(path):
    """The starting profiles, and the two-step mixing of the simple movies for comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wc = water().isel(time=0)
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.6), sharey=True, layout="constrained")
    for ax, name, text, color in zip(axes, ("temp", "dic", "alk"), ("temperature (°C)", "DIC (mmol/m³)", "ALK (mmol/m³)"),
                                     ("#b5482a", "#33658a", "#2f7f5f")):
        ax.plot(wc[name], wc.depth, color=color, lw=2)
        ax.set_xlabel(text)
    ax = axes[3]
    ax.plot(wc.kz, wc.depth_interface, color="black", lw=2, label="this column")
    ax.step([5e-3, 5e-3, 1e-5, 1e-5], [0.0, 20.0, 20.0, 80.0], color="0.6", lw=1.5, ls="--", label="simple brucite slurry movie")
    ax.set_xscale("log")
    ax.set_xlabel("vertical diffusivity (m²/s)")
    ax.legend(fontsize=8, loc="lower right")
    for ax in axes:
        ax.axhline(float(wc.mixed_layer_depth), color="0.5", lw=0.8, ls="--")
        ax.grid(alpha=0.25)
    axes[0].set_ylim(LAYER_DZ * N_LAYERS, 0.0)
    axes[0].set_ylabel("depth (m)")
    fig.suptitle("Starting water column (synthetic, in the layout of ROMS-MARBL output)", x=0.01, ha="left", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_card(name, s, ds, path):
    """Write the document that goes with the movie, from the values this run used."""
    end = ds.isel(time=-1)
    inventory = (ds.particle_amount.sum("radius") * ds.layer_thickness).sum("depth") / 1e3  # mol/m^2
    inventory = inventory.where(inventory > 1e-6, 0.0)
    of = {}
    for p in ("brucite", "aragonite"):
        there = inventory.sel(population=p).values
        sunk = float(end.particle_export.sel(population=p)) / 1e3
        of[p] = dict(peak=there.max(), peak_day=float(ds.time[int(there.argmax())]), left=there[-1],
                     sunk=sunk if sunk > 1e-6 else 0.0)
    dalk = float(((ds.alk[-1] - ds.alk[0]) * ds.layer_thickness).sum()) / 1e3
    mld = float(ds.mixed_layer_depth[0])
    below = float(((ds.alk[-1] - ds.alk[0]) * ds.layer_thickness).where(ds.depth > mld).sum()) / 1e3
    onset = induction_nucleation("Aragonite")
    formed = of["aragonite"]["left"] + of["aragonite"]["sunk"]
    movie = f"{name}_realistic"
    doses = "\n".join(f"- day {d:g}: {m:g} mmol/m³ of {reagent} over {a:g}–{b:g} m ({m * (b - a) / 1e3:g} mol/m²)"
                      for d, reagent, m, a, b in s["doses"])
    if name == "brucite_slurry":
        chemistry = "The water is the file's own."
        says = f"""**No aragonite forms.** Its Ω peaks at {float(ds.omega_aragonite.max()):.1f}, far below the onset at {onset.omega_c:g}. Calcite isn't allowed to
form: the mineral data has no rates for it, and in seawater dissolved Mg hinders new calcite crystals."""
        slurry = f"""
The slurry's particle radii are lognormal by number (median {s['slurry'].median_radius:g} µm, geometric standard
deviation {s['slurry'].gsd:g}; assumed). Brucite's roughness ({BRUCITE_DOSED.law().roughness:g}) is a placeholder, and sets how fast it dissolves."""
    else:
        chemistry = (f"The file's DIC and ALK profiles are shifted to start from Ringham et al.'s (2024) aquarium water at the surface "
                     f"(DIC {s['surface']['dic']:g}, ALK {s['surface']['alk']:g} mmol/m³). Its mixing, temperature and salinity are the file's.")
        says = f"""**The shift in DIC matters.** In the file's own water (surface DIC 2081 mmol/m³) the same experiment forms no aragonite,
even with a second dose of 3000 mmol/m³: brucite forms first and takes the alkalinity back down before
aragonite's onset (Ω {onset.omega_c:g}) has been held long enough. That depends on how fast brucite forms, which is a placeholder here."""
        slurry = ""
    path.write_text(f"""# {s['title']}

**This is an example of what the model can show, not a validated prediction or a test of it. The water column is
synthetic**: smooth formulas laid out like ROMS-MARBL output, not model output or observations.

Movie: [`{movie}.mp4`]({movie}.mp4), or as a looping GIF, [`{movie}.gif`]({movie}.gif). Made by
`examples/column_movie/realistic_column_movies.py`, which writes this file from the values it used. The panels are those of
the [simple version](../brucite_slurry/brucite_slurry_simple.md#what-the-movie-shows); the dashed line is the surface boundary layer.

## The experiment

![starting profiles](../realistic_water_column.png)

Mixing is strongest in the middle of an {mld:g} m surface boundary layer and fades smoothly into a weakly mixed interior, with
a thermocline below. {chemistry} The column is {N_LAYERS} layers of {LAYER_DZ:g} m, under a {WIND:g} m/s wind and {ATM_CO2:g} ppm CO₂
({ds.attrs['gas_transfer']} gas transfer). It runs {s['days']:g} days. Doses:

{doses}
{slurry}

## Results

| | |
|---|---|
| pH, peak | {float(ds.ph.max()):.2f} |
| Ω aragonite, peak | {float(ds.omega_aragonite.max()):.1f} |
| Brucite, most present | {of['brucite']['peak']:.2g} mol/m² on day {of['brucite']['peak_day']:.1f}; {of['brucite']['left']:.2g} left at the end, {of['brucite']['sunk']:.2g} sunk out of the bottom |
| Aragonite formed | {formed:.3g} mol/m² ({of['aragonite']['sunk']:.3g} of it sunk out of the bottom) |
| Column ALK at the end, against the start | {dalk:+.1f} mol/m², of which {below:+.1f} below {mld:g} m |
| CO₂ taken up from the air | {float(end.uptake):.0f} mmol/m² |

{says}

## Limits

1. Aragonite's onset and growth are **tuned** to the NaOH experiments of Ringham et al. (2024), not measured.
2. The doses are far larger than field OAE.
3. The water and mixing stay as they are at the start: no day and night, storms, currents or biology. The mixing does not
   respond to the doses or the wind.
4. The bottom of the column, at {LAYER_DZ * N_LAYERS:g} m, is a cut through deeper water; particles that reach it are counted as sunk.
5. DIC and ALK are not in balance with the mixing, so they drift a little even without a dose.
""")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("which", nargs="*", choices=[[], *SCENARIOS], help="default: both")
    parser.add_argument("--redraw", action="store_true", help="draw the saved runs again")
    args = parser.parse_args()
    movies, output = HERE / "movies", HERE / "output"
    for folder in (movies, output):
        folder.mkdir(parents=True, exist_ok=True)
    draw_water(movies / "realistic_water_column.png")
    for name in args.which or SCENARIOS:
        s, record = SCENARIOS[name], output / f"{name}_realistic.nc"
        base = movies / name / f"{name}_realistic"
        base.parent.mkdir(exist_ok=True)
        if args.redraw:
            ds = xr.load_dataset(record)
        else:
            ds = run(s)
            ds.to_netcdf(record)
        print("wrote", write_card(name, s, ds, base.with_suffix(".md")))
        for suffix in (".mp4", ".gif"):
            print("wrote", render_column_movie(History.from_dataset(ds), base.with_suffix(suffix), title=s["title"]))


if __name__ == "__main__":
    main()
