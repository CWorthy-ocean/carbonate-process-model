"""Example movie of secondary precipitation: NaOH doses in a water column that form aragonite.

Two NaOH doses go into the mixed layer of a 1-D column. The first stays in
solution. The second forms brucite at once, then aragonite, which takes
alkalinity out of the water for good (2 mol ALK per mol CaCO3) as it grows and
sinks, while the brucite dissolves again. The host is the one in
brucite_column_movie.py: vertical mixing, air-sea CO2 exchange and the
package's carbonate chemistry in every layer, with the particles model
carrying the brucite and aragonite.

The aragonite nucleation and growth constants are the size-resolved fit to
the NaOH experiments of Ringham et al. (2024), read from
examples/ringham2024/data/cache/ringham2024_particles.json. Brucite's growth rate is a placeholder.

Writes movies/aragonite_column.mp4, the same as a looping .gif, and
movies/aragonite_column.md beside them (what it shows, values, results,
limits), and output/aragonite_column.npz (the recorded run). Needs the `viz`
extra. `--redraw` draws the recorded run again without rerunning it.

    python examples/column_movie/aragonite_column_movie.py [--redraw]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from brucite_column_movie import diffuse
from carbonate_process_model.chemistry.base import seawater_mol_kg
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.coupling import KG_PER_M3, ParticlePopulation, particle_mineral
from carbonate_process_model.gas_transfer import piston_velocity
from carbonate_process_model.kinetics import InductionTimeAccumulator
from carbonate_process_model.particles import Nucleation, ParticleChemistry, ParticleColumn, default_params
from carbonate_process_model.particles.minerals import NUC_CNT
from carbonate_process_model.viz import History, Recorder, render_column_movie

HERE = Path(__file__).parent
MOVIE = HERE / "movies" / "aragonite_column.mp4"
CARD = MOVIE.with_suffix(".md")
TITLE = "Example: NaOH doses and secondary precipitation"
RECORD = HERE / "output" / "aragonite_column.npz"
FIT = json.loads((HERE.parent / "ringham2024" / "data" / "cache" / "ringham2024_particles.json").read_text())

SCENARIO = dict(
    days=5.0, dt=100.0, frame_every=3000.0,  # s
    n_layers=30, layer_dz=2.0,  # m
    mld=12.0, kz_mixed=5e-3, kz_deep=1e-5,  # m, m^2/s
    temp=18.0, sal=35.0, alk=2300.0, dic=2050.0,  # degC, -, mmol/m^3
    wind=7.0, atm_co2=420.0,  # m/s at 10 m, ppm
    r_min=FIT["bins"]["r_min"], r_max=FIT["bins"]["r_max"], n_bins=FIT["bins"]["n_bins"],  # um, as fitted
)
# (day, mmol/m^3 of NaOH added through the mixed layer). The first comes after the start, so
# that the first frame, which the movie measures changes from, is the undosed water.
DOSES = [(0.25, 1000.0), (1.5, 1400.0)]

ARAGONITE = ParticlePopulation(
    "Aragonite",
    overrides=dict(roughness=1.0, k_p25=FIT["k_p25"], e_p=0.0, n_p=2.0,
                   k_a25=0.0, e_a=0.0, acid_order=0.5, k_n25=0.0, e_n=0.0),  # no dissolution: omega stays > 1
    nucleation=Nucleation(J0=FIT["J0"], law=NUC_CNT, B_cnt=FIT["params"]["B_cnt"], r_nuc=FIT["bins"]["r_min"]))
# Brucite: dissolution from the mineral data. Its onset and growth order are the assumptions of the
# brucite tests in the Ringham notebook (section 10); k_p25 and roughness are placeholders.
BRUCITE = ParticlePopulation(
    "Brucite",
    overrides=dict(roughness=1000.0, k_p25=1e-9, e_p=0.0, n_p=2.0),
    nucleation=InductionTimeAccumulator(omega_c=3.0, steepness=1000.0, tau_ref=600.0, n_seed=1e10, r_seed=1.2e-7))


def run(s=SCENARIO, doses=DOSES, brucite=BRUCITE):
    """Run the column; returns its Recorder."""
    nl = s["n_layers"]
    col = ParticleColumn([particle_mineral(brucite), particle_mineral(ARAGONITE)], [s["layer_dz"]] * nl,
                         r_min=s["r_min"], r_max=s["r_max"], n_bins=s["n_bins"], params=default_params())
    state = col.new_state()
    dz = col.grid.dz
    temp, sal = np.full(nl, s["temp"]), np.full(nl, s["sal"])
    seawater = seawater_mol_kg(s["sal"])
    alk, dic = np.full(nl, s["alk"]), np.full(nl, s["dic"])  # mmol/m^3
    ca, mg = np.full(nl, seawater["Ca"]), np.full(nl, seawater["Mg"])  # mol/kg
    mixed = np.cumsum(dz) <= s["mld"]
    kz = np.where(np.cumsum(dz)[:-1] < s["mld"], s["kz_mixed"], s["kz_deep"])
    k_w = piston_velocity(s["wind"], s["temp"], s["sal"])  # m/s
    solver = KeiCO2PythonSolver()

    def chemistry():
        out = [solver.co2calc(dic=dic[k], alk=alk[k], temp=temp[k], sal=sal[k], mg=mg[k], ca=ca[k],
                              atm_co2=s["atm_co2"]) for k in range(nl)]
        return (np.array([o.ph for o in out]), np.array([o.dco2star for o in out]),
                {"brucite": np.array([o.omega_brucite for o in out]),
                 "aragonite": np.array([o.omega_aragonite for o in out])})

    rec = Recorder(col)
    pending = sorted(doses)
    uptake = 0.0  # mmol/m^2
    exported = {"brucite": 0.0, "aragonite": 0.0}  # mmol/m^2, sunk out of the bottom
    every = int(round(s["frame_every"] / s["dt"]))
    n_steps = int(round(s["days"] * 86400.0 / s["dt"]))
    start = time.time()
    for step in range(n_steps + 1):
        t = step * s["dt"]
        while pending and pending[0][0] * 86400.0 <= t + 1e-9:
            moles = pending.pop(0)[1]
            alk[mixed] += moles
            # the record holds one layer per dose: the whole dose, as if in the top one
            rec.mark_dose(t, "NaOH", 0, moles * dz[mixed].sum() / dz[0] / 1e3)
        ph, dco2, omega = chemistry()
        if step % every == 0:
            rec.snapshot(t, state, series={"co2_uptake": uptake, **{f"exported_{k}": v for k, v in exported.items()}},
                         alk=alk, dic=dic, ph=ph, kz=np.append(kz, kz[-1]),
                         **{f"omega_{k}": v for k, v in omega.items()})
        if step == n_steps:
            break
        res = col.step(state, ParticleChemistry(omega, ph, temp, salt=sal), s["dt"])
        alk += 1e3 * res.solute_change["ALK"]
        dic += 1e3 * res.solute_change["DIC"]
        ca += res.solute_change["Ca"] / KG_PER_M3
        mg += res.solute_change["Mg"] / KG_PER_M3
        for name in exported:
            exported[name] += 1e3 * res.export[name]
        flux = k_w * dco2[0]  # mmol/m^2/s, into the water
        dic[0] += flux * s["dt"] / dz[0]
        uptake += flux * s["dt"]
        alk, dic, ca, mg = (diffuse(v, dz, kz, s["dt"]) for v in (alk, dic, ca, mg))
        state.N[...] = np.moveaxis(diffuse(np.moveaxis(state.N, 1, 0), dz, kz, s["dt"]), 0, 1)
        state.M[...] = np.moveaxis(diffuse(np.moveaxis(state.M, 1, 0), dz, kz, s["dt"]), 0, 1)
    print(f"ran {n_steps} steps in {time.time() - start:.0f} s")
    return rec


def write_card(h, s=SCENARIO, doses=DOSES):
    """Write the document that goes with the movie, from the values this run used."""
    dalk = ((h.profiles["alk"] - h.profiles["alk"][0]) @ h.dz) / 1e3  # mol/m^2
    inventory = np.einsum("fml,l->fm", h.particulate_moles(), h.dz)  # mol/m^2, brucite and aragonite
    exported = h.series["exported_aragonite"][-1] / 1e3
    formed = inventory[-1, 1] + exported
    peak = inventory[:, 0].argmax()
    law = BRUCITE.law()
    nuc = BRUCITE.nucleation
    added = sum(m for _, m in doses) * s["mld"] / 1e3
    om, ph, om_b = (h.profiles[k] for k in ("omega_aragonite", "ph", "omega_brucite"))
    before = h.t < doses[1][0] * 86400.0
    dose_lines = "".join(f"\n- day {d:g}: {m:g} mmol/m³ through the mixed layer ({m * s['mld'] / 1e3:g} mol/m² of column)"
                         for d, m in doses)
    CARD.write_text(f"""# Example: NaOH doses and secondary precipitation (brucite, then aragonite)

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

A {s['n_layers'] * s['layer_dz']:g} m column ({s['n_layers']} layers) at {s['temp']:g} °C and salinity {s['sal']:g}, starting at ALK {s['alk']:g} and DIC
{s['dic']:g} mmol/m³, with a {s['mld']:g} m mixed layer (Kz {s['kz_mixed']:g} m²/s; {s['kz_deep']:g} below), wind {s['wind']:g} m/s and
{s['atm_co2']:g} ppm CO₂. It runs {s['days']:g} days in {s['dt']:g} s steps. NaOH doses:
{dose_lines}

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

The size-resolved fit to the NaOH experiments of Ringham et al. (2024, Biogeosciences 21, 3551), from
`examples/ringham2024/ringham2024_particles.py`: nucleation J = J₀ exp(−B/ln²Ω) with J₀ {FIT['J0']:.3g} /m³/s and
B {FIT['params']['B_cnt']:.0f}, into particles of {FIT['bins']['r_min']:g} µm radius; growth {FIT['k_p25']:.3g} (Ω − 1)² mol/m²/s. No dissolution
(Ω aragonite is never below {om.min():.1f} here).

## Brucite kinetics

| | Value | Basis |
|---|---|---|
| Growth | {law.k_p25:g} (Ω − 1)^{law.n_p:g} mol/m²/s × roughness | **placeholder rate**; order 2 assumed |
| Roughness | {law.roughness:g} | **placeholder**, as in the brucite slurry example; also multiplies dissolution |
| Onset | Ω {nuc.omega_c:g}, within {nuc.tau_ref / 60:g} min | assumed, as in section 10 of the Ringham notebook |
| Seeds | {nuc.n_seed:g} per kg, {nuc.r_seed * 1e6:g} µm | assumed, about as in the notebook |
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
   Its Ω peaks at {om_b.max():.1f} in this run.
4. **Nucleation is in clear water only**: no seeding by dosed or natural particles, which could start it at
   lower Ω.
5. **The CO₂ uptake does not show the precipitation's effect.** At this pH the surface water holds almost
   no CO₂ either way, so uptake runs at the rate gas exchange allows; the loss of alkalinity limits it
   only over months.
6. The aragonite rates have no temperature dependence, and were fitted at 18–20 °C and salinity 28–31.
""")
    return CARD


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--redraw", action="store_true", help="draw the recorded run again")
    if parser.parse_args().redraw:
        h = History.load(RECORD)
    else:
        h = run().history()
        RECORD.parent.mkdir(parents=True, exist_ok=True)
        h.save(RECORD)
    MOVIE.parent.mkdir(parents=True, exist_ok=True)
    print("wrote", write_card(h))
    for path in (MOVIE, MOVIE.with_suffix(".gif")):
        print("wrote", render_column_movie(h, path, fps=10, title=TITLE))


if __name__ == "__main__":
    main()
