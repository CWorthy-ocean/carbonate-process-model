"""How particle size and mixed-layer depth decide how much alkalinity a slurry delivers.

An Mg(OH)2 slurry is dosed as solid particles (the particles model, `particles=`) into
boxes of different depth. Particles dissolve and release 2 ALK per mol, but
large ones sink below the mixed layer first and take their alkalinity with
them. For each median radius and depth the script reports the fraction of the
dose's alkalinity delivered after 3 days, against the instant dose that
`Dose` without `particles` assumes.

Brucite's roughness (reactive over geometric surface area) is blank in
data/rate_parameters.csv and is set here to an illustrative 1000. The
delivered fraction depends on it strongly: rougher particles dissolve before
they sink.

Needs matplotlib. Run with
`python examples/slurry/brucite_slurry.py`; writes
figures/brucite_slurry.png and figures/data/brucite_slurry.csv.
"""

from pathlib import Path

import pandas as pd

from carbonate_process_model.box import CarbonateBoxModel, Dose
from carbonate_process_model.coupling import ParticlePopulation, SizeDistribution, SizeResolvedParticles
from carbonate_process_model.chemistry.base import MMOL_M3_PER_MOL_KG
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver

DOSE = 200e-6  # mol/kg Mg(OH)2
RADII = [1.0, 3.0, 10.0, 30.0]  # median radius, um (gsd 1.6)
DEPTHS = [5.0, 20.0, 50.0]  # mixed-layer depth, m
DAYS = 3
WATER = dict(dic0=2100.0, alk=2400.0, temp=15.0, sal=35.0, wind=7.0)
ROUGHNESS = 1000.0  # illustrative; see the module docstring


def run(radius, depth):
    pop = ParticlePopulation("Brucite", overrides=dict(roughness=ROUGHNESS), allow_growth=False)
    parts = SizeResolvedParticles([pop], r_min=0.3, r_max=200.0, n_bins=16)
    model = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=depth, particles=parts)
    sizes = SizeDistribution(median_radius=radius, gsd=1.6)
    return model.run(days=DAYS, doses=[Dose(0, "Mg(OH)2", DOSE, particles=sizes)], **WATER)


def main() -> None:
    out = Path(__file__).parent / "figures"
    (out / "data").mkdir(parents=True, exist_ok=True)
    alk_max = 2 * DOSE * MMOL_M3_PER_MOL_KG  # mmol/m^3 if every mol dissolves in the box
    rows, series = [], {}
    for depth in DEPTHS:
        for radius in RADII:
            df = run(radius, depth)
            delivered = (df.alk.iloc[-1] - WATER["alk"]) / alk_max
            exported = df.particles_brucite_export.iloc[-1] / depth / (alk_max / 2)
            rows.append(dict(depth_m=depth, median_radius_um=radius, alk_delivered=delivered,
                             solid_exported=exported, solid_left=df.particles_brucite_mol.iloc[-1] / (alk_max / 2)))
            series[(depth, radius)] = df
            print(f"depth {depth:4.0f} m  r {radius:4.0f} um  ALK delivered {delivered:6.1%}  "
                  f"solid exported {exported:6.1%}")
    table = pd.DataFrame(rows)
    table.to_csv(out / "data" / "brucite_slurry.csv", index=False)

    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for depth in DEPTHS:
        t = table[table.depth_m == depth]
        a.plot(t.median_radius_um, 100 * t.alk_delivered, marker="o", label=f"{depth:.0f} m mixed layer")
    a.axhline(100, color="0.5", ls=":", lw=1)
    a.text(RADII[0], 101, "instant dose", color="0.4", fontsize=8, va="bottom")
    a.set_xscale("log")
    a.set_xlabel("median particle radius (µm)")
    a.set_ylabel(f"ALK delivered after {DAYS} days (% of dose)")
    a.set_ylim(0, 108)
    a.legend(frameon=False)
    a.set_title("Large particles sink before they dissolve", loc="left", fontsize=11)

    depth = 20.0
    for radius in RADII:
        df = series[(depth, radius)]
        b.plot(df.hour / 24, df.alk - WATER["alk"], label=f"r = {radius:g} µm")
    b.axhline(alk_max, color="0.5", ls=":", lw=1)
    b.set_xlabel("days after dose")
    b.set_ylabel("ΔALK (mmol/m³)")
    b.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.41))  # between the lines
    b.set_title(f"ALK in a {depth:.0f} m mixed layer", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "brucite_slurry.png", dpi=200)
    print("wrote", out / "brucite_slurry.png")


if __name__ == "__main__":
    main()
