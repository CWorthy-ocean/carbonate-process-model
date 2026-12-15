"""Build examples/ringham2024/ringham2024_precipitation_demo.ipynb: simulating precipitation after the Ringham et al. (2024) NaOH additions.

Edit the notebook here, not in the .ipynb. From examples/ringham2024/:

    python ringham2024_build_demo.py ringham2024_precipitation_demo.ipynb
    jupyter nbconvert --to notebook --execute --inplace ringham2024_precipitation_demo.ipynb

Slow results are loaded from data/cache/; they come from ringham2024_refit.py (fits) and
ringham2024_kinetic_runs.py (engine runs), or are computed and saved on first run.
"""

import sys

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Simulating precipitation after alkalinity addition: the Ringham et al. (2024) experiments

Ringham et al. (2024, *Biogeosciences* 21, 3551) added sodium hydroxide (NaOH) to seawater in
15 L aquaria and 6185 L tanks, a laboratory stand-in for ocean alkalinity enhancement (OAE). Small
doses raised alkalinity and the water then took up CO₂ from the air. Large doses made calcium
carbonate (aragonite) precipitate, removing much of the added alkalinity within a day.

This notebook uses `carbonate_process_model` to simulate those experiments: a well-mixed box with air–sea CO₂
exchange, a choice of five chemistry engines, and mineral nucleation and growth. It shows how
closely the model reproduces the measurements, how much the chemistry engines differ, and where
the largest uncertainties are.

1. The experiments
2. Reproducing the paper's carbonate chemistry
3. Gas exchange after the dose
4. The five chemistry engines at these conditions
5. The precipitation model
6. When precipitation starts
7. How much precipitates
8. Uncertainty in the kinetic parameters
9. The pH = 10.3 tank: precipitation and the carbon budget
10. Brucite: sensitivity tests
11. Precipitation runs with every engine
12. Summary

The data and their loader are in `examples/ringham2024/data/` and `examples/ringham2024/ringham2024_data.py`.
The slowest calculations (runs with the slower engines) are saved in
`examples/ringham2024/data/cache/` and loaded from there; set `RECOMPUTE = True` below to redo them.
The fitted values in this notebook are specific to these experiments; they are not the package's
defaults.
""")

code(r"""
import math
import os
import warnings
from multiprocessing import get_context

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PyCO2SYS as pyco2
from scipy.optimize import least_squares

import ringham2024_data as rd
import ringham2024_kinetic_runs as kinetic_runs
from carbonate_process_model.comparison import default_backends
from carbonate_process_model.kinetics import mineral_kinetics
from carbonate_process_model.box import CarbonateBoxModel, Dose
from carbonate_process_model.chemistry.base import MMOL_M3_PER_MOL_KG, RHO_SW, seawater_mol_kg
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver

warnings.filterwarnings("ignore")
pd.set_option("display.precision", 3)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "0.92", "lines.linewidth": 1.8, "lines.markersize": 6})
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # fixed order
CM_PER_H = 0.01 / 3600.0  # 1 cm/h in m/s
RECOMPUTE = False  # True: redo the saved slow calculations
WORKERS = min(16, os.cpu_count() or 1)
CACHE = kinetic_runs.CACHE


def pmap(fn, items):
    # fn over items in parallel worker processes (forked, so functions defined here work in them).
    items = list(items)
    with get_context("fork").Pool(min(WORKERS, len(items))) as pool:
        return pool.map(fn, items)


def cached(name, compute):
    # A slow result from the cache, computed and saved if absent (or if RECOMPUTE).
    path = CACHE / f"{name}.csv"
    if path.exists() and not RECOMPUTE:
        return pd.read_csv(path)
    df = compute()
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


kei = KeiCO2PythonSolver()
setups = rd.setups()
aquaria_raw = rd.load_aquaria()
EVAPORATION = rd.evaporation_rate(aquaria_raw)
aquaria = rd.remove_evaporation(aquaria_raw, EVAPORATION)
endpoints = rd.load_aquaria_endpoints()
tanks = rd.load_tanks()
T_AQ, S_AQ = 18.0, 31.0  # aquarium temperature and salinity


def umol(mmol_m3):
    # The model's mmol/m3 to µmol/kg.
    return mmol_m3 / RHO_SW


def dic_from_ta_ph(ta, ph, temp=T_AQ, sal=S_AQ):
    # DIC (µmol/kg) from TA and pH with the paper's conventions.
    return float(pyco2.sys(par1=ta, par1_type=1, par2=ph, par2_type=3, salinity=sal, temperature=temp,
                           opt_k_carbonic=10, opt_total_borate=2)["dic"])


def aquarium_start(name):
    # (TA, DIC) before the dose: the first sample, or Table S2 for the pH = 10.0-10.3 aquaria.
    if name in endpoints.index:
        e = endpoints.loc[name]
        return e.ta_initial, e.dic_initial
    first = aquaria[aquaria.experiment == name].sort_values("day").iloc[0]
    return first.ta, dic_from_ta_ph(first.ta, first.ph)


def run_aquarium(name, k_w, lab_co2, days, minerals=(), dt=900.0, solver=kei, track_cations=True):
    # One aquarium: its starting water, its NaOH dose at time 0, gas exchange at k_w (cm/h).
    ta0, dic0 = aquarium_start(name)
    doses = [Dose(0, "NaOH", setups.loc[name, "dose_ta"] * 1e-6)] if setups.loc[name, "dose_ta"] > 0 else []
    model = CarbonateBoxModel(solver, track_cations=track_cations, cell_depth=setups.loc[name, "depth_m"], dt=dt,
                              transfer_velocity=k_w * CM_PER_H, minerals=minerals)
    return model.run(days=days, dic0=dic0 * RHO_SW, alk=ta0 * RHO_SW, temp=T_AQ, sal=S_AQ, wind=0.0,
                     atm_co2=lab_co2, b=rd.lee_borate(S_AQ), doses=doses)


SURFACES = {"": "", "still": " (still)", "S": " (still)", "FA": " (forced air)", "FA B": " (forced air + bubbles)"}


def run_label(name):
    # Runs are labelled by their target pH.
    if name == "Control":
        return "control"
    target, _, surface = name.partition(" ")
    return f"pH = {target}{SURFACES[surface]}"


def at_hours(df, column, hours):
    # A model column at given times (each row holds the state at the start of its step).
    return np.interp(hours, df.hour, df[column])


def paper_omega(df, sal):
    # Ω aragonite with Ca2+ from salinity, as the paper computes it, from a run that tracks Ca2+.
    return df.omega_aragonite * seawater_mol_kg(sal)["Ca"] * MMOL_M3_PER_MOL_KG / df.ca
""")

# ---------------------------------------------------------------- 1
md(r"""
## Terms and equations

| Term | Meaning |
|---|---|
| TA | total alkalinity: the excess of proton acceptors over donors, ≈ [HCO₃⁻] + 2[CO₃²⁻] + [B(OH)₄⁻] + [OH⁻] − [H⁺] (µmol/kg). Adding NaOH raises TA by the dose. |
| DIC | dissolved inorganic carbon: [CO₂\*] + [HCO₃⁻] + [CO₃²⁻] (µmol/kg). |
| CO₂\* | dissolved CO₂ (including H₂CO₃). In equilibrium with air at pCO₂, CO₂\*<sub>air</sub> = K₀ pCO₂ (K₀: CO₂ solubility). |
| pH | on the total scale throughout. |
| Ω aragonite | saturation state, [Ca²⁺][CO₃²⁻] / K\*sp (K\*sp: aragonite's stoichiometric solubility product in seawater, Mucci 1983). Above 1 the water is supersaturated. "Ca²⁺ from salinity" (the paper's basis) uses the seawater Ca²⁺ for the salinity rather than the Ca²⁺ left after precipitation. |
| Ω brucite | [Mg²⁺][OH⁻]² / K\*sp,brucite for brucite, Mg(OH)₂. |
| K1, K2, KSO₄, borate | carbonic acid dissociation constants (Lueker et al. 2000), bisulfate constant (Dickson 1990) and total borate (Lee et al. 2010) used by the empirical engines. |
| engine | the chemistry solver that turns TA, DIC, temperature and salinity into pH, CO₂\*, CO₃²⁻ and Ω (section 4). "Pitzer" engines compute ion activities from ion-interaction parameters instead of empirical constants. |
| nTA, nDIC | tank TA and DIC normalized to a fixed salinity, removing dilution and evaporation. SBU and PMEL are the two laboratories that measured tank TA and bottle TA/DIC. |
| $k_w$ | gas transfer velocity (cm/h): how fast CO₂ crosses the air–water surface. |
| aquaria, tanks | 15 L indoor aquaria (0.15 m deep, bubbled or still) and 6 m³ outdoor tanks (1.34 m deep). |

**The model.** One well-mixed box of depth $h$. Its state is TA, DIC, Ca²⁺ and Mg²⁺ (mol/kg), and for
each mineral the particle number $N$, the solid $M$ and a nucleation progress $P$. At every instant
an engine computes CO₂\*, CO₃²⁻ and Ω from TA, DIC, temperature and salinity. Then

$$\frac{d\,\mathrm{DIC}}{dt} = \frac{k_w}{h}\left(\mathrm{CO_2^*}_{\text{air}} - \mathrm{CO_2^*}\right) - R_{\text{arag}},\qquad
\frac{d\,\mathrm{TA}}{dt} = -2R_{\text{arag}} - 2R_{\text{bru}},$$

$$\frac{d\,\mathrm{Ca^{2+}}}{dt} = -R_{\text{arag}},\qquad \frac{d\,\mathrm{Mg^{2+}}}{dt} = -R_{\text{bru}},\qquad
\frac{dM}{dt} = R - \lambda M,\qquad \frac{dN}{dt} = -\lambda N,$$

plus the dose, which raises TA (by its moles of NaOH) over the dosing period. $R$ is each mineral's
growth rate and $\lambda$ its particle loss rate (section 5); brucite appears only in section 10. In
an "ALK-only" run Ca²⁺ stays at its salinity value. The model works in mmol/m³; results are shown in
µmol/kg.
""")

md(r"""
## 1. The experiments

Each run is named by its **target pH**, the bulk pH the NaOH dose aimed for, and labelled
"pH = …" in the figures. Some target pHs were run in both setups.

- **Aquaria** (15 L, 18 °C, S 31, bubbled with room air): one NaOH dose at time 0, then discrete
  pH (glass electrode) and TA samples. A control aquarium had no dose. Its TA rose 0.06% a day
  from evaporation, which is removed from every aquarium's TA here.
- **Tanks** (6185 L, outdoors): hourly pH, TA and DIC interpolated by the authors between samples,
  plus bottle samples analysed for TA and DIC. TA and DIC are normalized to salinity, so
  evaporation and rain are already removed. The surface was still, had a fan blowing air across
  it (*forced air*, 4–5 km/h), or had the fan plus air bubbled through the water (*forced air +
  bubbles*). The dose went in over 6–8 hours.
""")

code(r"""
PRECIPITATED = {"9.9", "10.0", "10.1", "10.2", "10.3", "10.3 S"}
pd.DataFrame({
    "setup": setups.kind.map({"aquarium": "aquarium (15 L)", "tank": "tank (6185 L)"}),
    "target pH": [name.split()[0] if name != "Control" else "control" for name in setups.index],
    "surface": setups.surface,
    "NaOH dose (µmol/kg TA)": setups.dose_ta,
    "data": np.where(setups.in_csv == "yes", "time series", "start and end only"),
    "CaCO₃ precipitated": ["yes" if name in PRECIPITATED else "no" for name in setups.index],
})
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), constrained_layout=True)
for color, name in zip(COLORS, ["9.3", "9.5", "9.7", "9.9"]):
    d = aquaria[aquaria.experiment == name]
    axes[0].plot(d.day, d.ta, "o-", color=color, label=f"{run_label(name)} (+{setups.loc[name, 'dose_ta']:.0f} TA)")
    axes[1].plot(d.day, d.ph, "o-", color=color, label=run_label(name))
axes[0].set(title="Aquaria: TA, evaporation removed", xlabel="days after the dose", ylabel="TA (µmol/kg)")
axes[1].set(title="Aquaria: pH", xlabel="days after the dose", ylabel="pH (total scale)")
axes[0].legend(title="target (dose)", fontsize=8)
plt.show()
endpoints
""")

md(r"""
The pH = 9.3–9.7 aquaria keep their TA: no precipitation. The pH = 9.9 aquarium loses about 290
µmol/kg by day 1.1. The pH = 10.0–10.3 aquaria (table) are reported only as start and end
values; each lost over 3000 µmol/kg of TA.
""")

# ---------------------------------------------------------------- 2
md(r"""
## 2. Reproducing the paper's carbonate chemistry

The paper computed DIC, pCO₂ and Ω with CO2SYS using Lueker et al. (2000) K1/K2, Dickson (1990)
KSO₄ and Lee et al. (2010) total borate. The model's KeiCO2Python engine uses the same K1/K2 and
KSO₄, and takes Lee borate through its `b=` argument. Each aquarium's peak Ω aragonite, as
reported and as computed by the model from the measured peak TA and the pre-dose DIC:
""")

code(r"""
rows = {}
for name in ["9.3", "9.5", "9.7", "9.9"]:
    peak = aquaria[aquaria.experiment == name].sort_values("day").iloc[1]
    _, dic0 = aquarium_start(name)
    st = kei.co2calc(dic=dic0 * RHO_SW, alk=peak.ta * RHO_SW, temp=T_AQ, sal=S_AQ, b=rd.lee_borate(S_AQ))
    rows[run_label(name)] = {"peak TA": peak.ta, "reported Ω": peak.omega, "model Ω": st.omega_aragonite}
pd.DataFrame(rows).T.round(2)
""")

md(r"""
The model reproduces the reported saturation states to within 1%.
""")

# ---------------------------------------------------------------- 3
md(r"""
## 3. Gas exchange after the dose

After the dose, CO₂ enters from the air, raising DIC and lowering pH and Ω. That Ω history is what
nucleation and growth respond to, so gas exchange is set first, from the runs without precipitation.
The flux is $F = k_w\,(\mathrm{CO_2^*}_{\text{air}} - \mathrm{CO_2^*})$, with a fixed transfer
velocity $k_w$ for each setup (`transfer_velocity`), since there is no wind to compute it from.
The box depth is volume over surface area: 0.15 m for the aquaria, 1.34 m for the tanks.

**Aquaria.** The room air is taken at the paper's measured 421 ppm of CO₂, and two transfer
velocities are fitted to the measured pH: one for the bubbled aquaria, one for the still aquarium
(TA doesn't change without precipitation). Model lines are KeiCO2Python. As a sensitivity, the
room CO₂ is also fitted freely.
""")

code(r"""
AQ_FIT = ["Control", "8.3", "8.5", "8.7", "9.3", "8.5 still"]


def gas_run_residuals(args):
    name, k_bubbled, k_still, lab_co2 = args
    obs = aquaria[(aquaria.experiment == name) & (aquaria.day > 0)]
    df = run_aquarium(name, k_still if name == "8.5 still" else k_bubbled, lab_co2, int(obs.day.max()) + 1)
    return (at_hours(df, "ph", obs.day * 24) - obs.ph.to_numpy()) / 0.1


def gas_residuals(p, lab_co2=None):
    # p: log k_w bubbled, log k_w still, and (if lab_co2 is None) the room CO2.
    k_bubbled, k_still = math.exp(p[0]), math.exp(p[1])
    co2 = p[2] if lab_co2 is None else lab_co2
    return np.concatenate(pmap(gas_run_residuals, [(name, k_bubbled, k_still, co2) for name in AQ_FIT]))


ROOM_CO2 = 421.0  # ppm, measured (Ringham et al. 2024)
gas = least_squares(lambda p: gas_residuals(p, ROOM_CO2), [math.log(35.0), math.log(1.2)], diff_step=1e-3)
gas_free = least_squares(gas_residuals, [math.log(30.0), math.log(1.2), 475.0], x_scale=[1, 1, 50], diff_step=1e-3)
K_BUBBLED, K_STILL_AQ, LAB_CO2 = math.exp(gas.x[0]), math.exp(gas.x[1]), ROOM_CO2
display(pd.DataFrame({
    "room CO2 421 ppm (used)": {"room CO2 (ppm)": ROOM_CO2, "k_w bubbled (cm/h)": K_BUBBLED, "k_w still (cm/h)": K_STILL_AQ,
                                "pH misfit, rms": 0.1 * np.sqrt(np.mean(gas.fun ** 2)), "mean pH misfit": 0.1 * np.mean(gas.fun)},
    "room CO2 fitted (sensitivity)": {"room CO2 (ppm)": gas_free.x[2], "k_w bubbled (cm/h)": math.exp(gas_free.x[0]),
                                      "k_w still (cm/h)": math.exp(gas_free.x[1]), "pH misfit, rms": 0.1 * np.sqrt(np.mean(gas_free.fun ** 2)),
                                      "mean pH misfit": 0.1 * np.mean(gas_free.fun)},
}).T.round(3))

panels = (("Bubbled aquaria, small doses", ["8.3", "8.5", "8.7"], K_BUBBLED),
          ("Bubbled aquaria: pH = 9.3 and the control", ["9.3", "Control"], K_BUBBLED),
          ("Still aquarium", ["8.5 still"], K_STILL_AQ))
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
for ax, (title, names, k_w) in zip(axes, panels):
    for color, name in zip(COLORS, names):
        obs = aquaria[(aquaria.experiment == name) & (aquaria.day > 0)]  # after the dose
        df = run_aquarium(name, k_w, LAB_CO2, int(obs.day.max()) + 1)
        ax.plot(df.hour / 24, df.ph, color=color, label=f"{run_label(name)} model")
        ax.plot(obs.day, obs.ph, "o", color=color, label=f"{run_label(name)} data")
    ax.set(title=title, xlabel="days after the dose", ylabel="pH")
    ax.set_title(f"{title}\nk_w = {k_w:.1f} cm/h, room CO₂ {LAB_CO2:.0f} ppm (measured)", fontsize=10)
    ax.legend(fontsize=8)
plt.show()
""")

md(r"""
**Every engine with the same gas exchange.** $k_w$ and the room CO₂ are properties of the
experiment, so every engine gets the values fitted above. The differences between the lines below
are the engines' chemistry: mainly the pCO₂ each computes for a given DIC and TA (section 4).
MarChemSpec is left out of these long runs because it solves slowly (about 6 s per solve); it
agrees with Pytzer to three decimals at these conditions (section 4). The still aquarium uses
6-hour steps, enough for its slow exchange.
""")

code(r"""
ENGINE_NAMES = ["kei_co2_python", "pyco2sys", "phreeqc", "pytzer", "marchemspec"]
ENGINE_COLORS = dict(zip(ENGINE_NAMES + ["marchemspec_lookup"], COLORS))
GAS_ENGINES = ENGINE_NAMES[:4]
comparisons = (("9.3", "Bubbled aquarium, pH = 9.3", K_BUBBLED, 5, 3600.0),
               ("8.5 still", "Still aquarium, pH = 8.5", K_STILL_AQ, 40, 6 * 3600.0))


def aquarium_engine_runs():
    frames = []
    for name, _, k_w, days, dt in comparisons:
        for engine in GAS_ENGINES:
            df = run_aquarium(name, k_w, LAB_CO2, days, dt=dt, solver=default_backends()[engine]())
            frames.append(df[["hour", "ph", "dic"]].assign(run=name, engine=engine))
    return pd.concat(frames, ignore_index=True)


aquarium_engines = cached("gas_exchange_aquaria_421", aquarium_engine_runs)
fig, axes = plt.subplots(2, 2, figsize=(13, 6.5), constrained_layout=True, sharex="col")
for col, (name, title, k_w, days, dt) in enumerate(comparisons):
    obs = aquaria[(aquaria.experiment == name) & (aquaria.day <= days)]
    runs = {engine: df.reset_index(drop=True) for engine, df in aquarium_engines[aquarium_engines.run == name].groupby("engine")}
    for engine, df in runs.items():
        axes[0, col].plot(df.hour / 24, df.ph, color=ENGINE_COLORS[engine], label=engine,
                          zorder=3 if engine == "kei_co2_python" else 2, lw=2.4 if engine == "kei_co2_python" else 1.6)
        axes[1, col].plot(df.hour / 24, df.ph - runs["kei_co2_python"].ph, color=ENGINE_COLORS[engine], label=engine)
    axes[0, col].plot(obs.day, obs.ph, "o", color="0.2", label="data")
    axes[0, col].set(title=title, ylabel="pH")
    axes[1, col].set(title=f"{title}: engine − KeiCO2Python", xlabel="days after the dose", ylabel="ΔpH")
axes[0, 0].legend(fontsize=8)
plt.show()
""")

md(r"""
The engines start from the same TA and DIC, so their pH differs from the first step, and they
then settle toward different equilibria with the same air. PHREEQC computes a higher pCO₂ for a
given DIC, so less CO₂ enters before the water matches the air and it ends about 0.03 higher in
pH. Pytzer does the opposite, more weakly.

**Tanks.** One $k_w$ for each tank, fitted with KeiCO2Python to the bottle DIC (±1–2 µmol/kg), or
to the authors' daily interpolated DIC for the pH = 9.5 tank, which has only two bottles. Each fit
starts after the dose had finished going in; water temperature and atmospheric CO₂ are the measured
hourly values. In the pH = 8.5 forced-air tank only bottles up to day 34 are fitted: after that its
TA and DIC rise for no known reason; the run itself continues to the end of the record. The figure
then runs every engine with each tank's $k_w$; the first four tanks share each row's y-axis, and the
pH = 9.5 tank, with its much larger dose, has its own.
""")

code(r"""
def tank_setup(name, tank="dosed", start_day=None, force_ta=False):
    # Starting water, forcing and observations for one tank of a pair, and a runner for its gas exchange.
    # The dosed tank starts at its first bottle after the dose had gone in; the control at `start_day`.
    # force_ta: TA follows the measured hourly nTA instead of staying at its starting value.
    d = tanks[(tanks.experiment == name) & (tanks.tank == tank)].sort_values("day")
    if start_day is None:
        pre = d[(d.day > -1.5) & (d.day < -0.5)].nta.mean()
        peak = d[(d.day > 0.5) & (d.day < 2)].nta.mean()
        start_day = d[(d.day > -1) & (d.nta > pre + 0.95 * (peak - pre))].day.min()
    bottles = d.dropna(subset=["pmel_ndic"])
    if name == "8.5 FA":
        bottles = bottles[bottles.day <= 34]
    source, sigma = "bottles", 2.0
    if len(bottles[bottles.day > start_day]) < 5:  # too few bottles: the daily interpolated DIC
        bottles = d[np.isclose(d.day % 1, 0, atol=1e-3)].assign(pmel_ndic=lambda f: f.ndic, pmel_nta=lambda f: f.nta)
        source, sigma = "interpolated", 5.0
    if tank == "dosed":
        start = bottles[bottles.day >= start_day].iloc[0]
        dic0, ta0 = start.pmel_ndic, start.pmel_nta
    else:  # the control's interpolated water at the dosed tank's start
        start = d[d.day >= start_day - 1e-6].iloc[0]
        dic0, ta0 = start.ndic, start.nta
    hour = lambda f: np.round((f.day - start.day) * 24).astype(int)
    after = d[d.day >= start.day].assign(hour=hour)
    # The air was sampled above one tank at a time: hours missing for this tank take the pair's.
    pair_air = tanks[(tanks.experiment == name) & (tanks.day >= start.day)].assign(hour=hour).groupby("hour").atm_co2.mean()
    atm = pair_air[pair_air > 300].median()
    forcing = after.groupby("hour")[["temp", "atm_co2", "nta"]].mean()
    forcing["atm_co2"] = forcing.atm_co2.where(forcing.atm_co2 > 300).fillna(pair_air.where(pair_air > 300)).fillna(atm)
    nta = forcing.pop("nta")
    if force_ta:
        forcing["alk"] = nta * RHO_SW
    obs = bottles[bottles.day > start.day].assign(hour=hour)
    days = int(after.day.max() - start.day)
    obs = obs[obs.hour < days * 24]
    sal = setups.loc[name, "sal"]

    def run(k_w, solver=kei, dt=3600.0, respiration=0.0):
        # respiration: a constant DIC source (µmol/kg/day), added as a dose of carbon with no alkalinity.
        doses = [Dose(0, "respiration", 0.0, duration_hours=days * 24, alk_equiv=0.0,
                      dic_equiv=respiration * days * RHO_SW)] if respiration else []
        return CarbonateBoxModel(solver, forcing=forcing, cell_depth=setups.loc[name, "depth_m"], dt=dt,
                                 transfer_velocity=k_w * CM_PER_H).run(
            days=days, dic0=dic0 * RHO_SW, alk=ta0 * RHO_SW, temp=start.temp, sal=sal,
            wind=0.0, atm_co2=atm, b=rd.lee_borate(sal), doses=doses)

    return dict(run=run, obs=obs, start=start, after=after, source=source, sigma=sigma)


def fit_tank_k_w(name):
    t = tank_setup(name)
    fit = least_squares(lambda p: (umol(t["run"](math.exp(p[0])).dic.to_numpy()[t["obs"].hour]) - t["obs"].pmel_ndic) / t["sigma"],
                        [math.log(8.0)], diff_step=1e-3)
    resid = fit.fun * t["sigma"]
    return dict(surface=setups.loc[name, "surface"], k_w=math.exp(fit.x[0]), data=t["source"], n=len(resid),
                rms=np.sqrt(np.mean(resid ** 2)), bias=resid.mean())


TANK_NAMES = ["8.5 S", "8.5 FA", "8.5 FA B", "8.7 S", "9.5 FA B"]  # low to high target pH
tank_fits = {}
for name, summary in zip(TANK_NAMES, pmap(fit_tank_k_w, TANK_NAMES)):
    t = tank_setup(name)
    tank_fits[name] = (summary, t["run"], t["obs"], t["start"], t["after"])
display(pd.DataFrame({run_label(name): f[0] for name, f in tank_fits.items()}).T.rename(
    columns={"k_w": "k_w (cm/h)", "rms": "DIC misfit rms (µmol/kg)", "bias": "mean misfit"}).round(2))


def tank_engine_runs():
    frames = []
    for name, (summary, run, obs, start, after) in tank_fits.items():
        for engine in GAS_ENGINES:
            df = run(summary["k_w"], solver=default_backends()[engine](), dt=6 * 3600.0)
            frames.append(df[["hour", "ph", "dic"]].assign(run=name, engine=engine))
    return pd.concat(frames, ignore_index=True)


tank_engines = cached("gas_exchange_tanks", tank_engine_runs)
fig, axes = plt.subplots(2, 5, figsize=(20, 7), constrained_layout=True, sharex="col")
for row in range(2):  # one y-axis per row for the first four tanks; the pH = 9.5 tank keeps its own
    for col in (1, 2, 3):
        axes[row, col].sharey(axes[row, 0])
for col, (name, (summary, run, obs, start, after)) in enumerate(tank_fits.items()):
    for engine, df in tank_engines[tank_engines.run == name].groupby("engine", sort=False):
        days = start.day + df.hour / 24
        top = dict(zorder=3, lw=2.4) if engine == "kei_co2_python" else dict(zorder=2, lw=1.6)
        axes[0, col].plot(days, df.ph, color=ENGINE_COLORS[engine], label=engine, **top)
        axes[1, col].plot(days, umol(df.dic), color=ENGINE_COLORS[engine], label=engine, **top)
    daily = after[np.isclose(after.day % 1, 0, atol=1e-3)]
    axes[0, col].plot(daily.day, daily.ph, "o", color="0.2", ms=4, label="data (daily)")
    axes[1, col].plot(obs.day, obs.pmel_ndic, "o", color="0.2", ms=4,
                      label="bottles" if summary["data"] == "bottles" else "data (daily)")
    axes[0, col].set(title=f"Tank, {run_label(name)}")
    axes[1, col].set(xlabel="days after the dose")
    axes[1, col].text(0.97, 0.05, f"k_w = {summary['k_w']:.1f} cm/h", transform=axes[1, col].transAxes,
                      ha="right", va="bottom", fontsize=8, color="0.3")
for col in (0, 4):
    axes[0, col].set_ylabel("pH")
    axes[1, col].set_ylabel("DIC (µmol/kg)")
axes[0, 0].legend(fontsize=7)
plt.show()
""")

md(r"""
With the measured room CO₂ the aquaria fit to about 0.05 in pH, within the electrode's nominal
±0.1, but the model sits consistently above the data (by 0.02–0.05). Fitting the room CO₂ as well
removes that bias (about 477 ppm, rms 0.025). Both are carried forward (options A and B, section 7).

The tanks: a single $k_w$ matches the pH = 8.7 tank closely. In the pH = 8.5 tanks the model
settles 50–70 µmol/kg low in DIC and 0.1 high in pH once the water has come close to the air, and
stays there for weeks. No $k_w$ removes a steady offset like this, and the fits absorb part of it,
so these $k_w$ are unreliable: the forced-air tank (7.7 cm/h) comes out below the still tank
(9.9 cm/h), which forced air shouldn't do.

**What the basic fit leaves out: respiration and measured TA.** The basic fit relaxes each tank
toward the measured air with TA held at its starting value. The tanks did neither:

- The undosed control tanks were never in equilibrium with the air. Their water pCO₂ (the authors'
  CO2SYS value, below) stayed well above the air's, which the authors put down to respiration and
  decomposition of organic material. Dissolved oxygen agrees: every tank, control and dosed, sat
  below saturation for the whole record, with almost no daily cycle, so respiration outweighed
  photosynthesis.
- Measured TA rises in the pH = 8.5 tanks, by up to 140 µmol/kg in the forced-air one.

So the tanks are refitted with the measured hourly TA forced and a constant DIC source $R$ for
respiration: a dose of carbon with no alkalinity, spread evenly over the run. $k_w$ and $R$ are
fitted together to the dosed tank's DIC and to its control's, which shares its water and air (one
$k_w$ and one $R$ per pair). The pH = 8.7 tank is fitted alone, since its control was not
cross-pumped with it (supplement S4); $R$ is kept ≥ 0. Neither change works alone: forcing TA
without respiration raises pH further (more TA, same carbon), and respiration without the TA
rise overshoots, leaving pH too low. Two checks change nothing that matters here: PyCO2SYS gives
the same $k_w$ as KeiCO2Python to 0.03%, and forcing salinity (evaporation) changes the fits by
less than their spread.
""")

code(r"""
PAIRED = [n for n in TANK_NAMES if n != "8.7 S"]  # the pH = 8.7 control was not cross-pumped (supplement S4)


def fit_with_respiration(name):
    # k_w and respiration R (µmol/kg/day), measured TA forced, fitted to the dosed tank's DIC and its control's.
    dosed = tank_setup(name, force_ta=True)
    fitted = [dosed] + ([tank_setup(name, "control", dosed["start"].day, force_ta=True)] if name in PAIRED else [])

    def residuals(p):
        return np.concatenate([(umol(t["run"](math.exp(p[0]), respiration=p[1]).dic.to_numpy()[t["obs"].hour])
                                - t["obs"].pmel_ndic) / t["sigma"] for t in fitted])

    fit = least_squares(residuals, [math.log(4.0), 3.0], x_scale=[1.0, 3.0], diff_step=1e-3,
                        bounds=([math.log(0.5), 0.0], [math.log(50.0), 50.0]))
    k_w, r = math.exp(fit.x[0]), fit.x[1]
    resid = umol(dosed["run"](k_w, respiration=r).dic.to_numpy()[dosed["obs"].hour]) - dosed["obs"].pmel_ndic
    return dict(k_w=k_w, respiration=r, rms=float(np.sqrt(np.mean(resid ** 2))))


def ph_misfit(after, df, start):
    # Mean and rms of model − measured daily pH.
    daily = after[np.isclose(after.day % 1, 0, atol=1e-3)].dropna(subset=["ph"])
    e = at_hours(df, "ph", (daily.day - start.day) * 24) - daily.ph.to_numpy()
    return e.mean(), np.sqrt(np.mean(e ** 2))


respiration_fits = dict(zip(TANK_NAMES, pmap(fit_with_respiration, TANK_NAMES)))
rows, tank_runs_compared = {}, {}
for name in TANK_NAMES:
    summary, run, obs, start, after = tank_fits[name]
    f = respiration_fits[name]
    basic, new = run(summary["k_w"]), tank_setup(name, force_ta=True)["run"](f["k_w"], respiration=f["respiration"])
    tank_runs_compared[name] = (basic, new)
    window = tanks[(tanks.experiment == name) & (tanks.day >= start.day) & (tanks.day <= start.day + new.hour.max() / 24)]
    (b_bias, b_rms), (n_bias, n_rms) = ph_misfit(after, basic, start), ph_misfit(after, new, start)
    control = window[window.tank == "control"]
    rows[run_label(name)] = {
        "k_w basic": summary["k_w"], "k_w new": f["k_w"], "R (µmol/kg/day)": f["respiration"],
        "DIC rms basic": summary["rms"], "DIC rms new": f["rms"], "pH bias basic": b_bias, "pH bias new": n_bias,
        "pH rms basic": b_rms, "pH rms new": n_rms,
        "control water pCO2 (µatm)": control.pco2_sw.mean(), "air CO2 (ppm)": window.atm_co2[window.atm_co2 > 300].mean(),
        "O2 % sat, control": control.do_sat.mean(), "O2 % sat, dosed": window[window.tank == "dosed"].do_sat.mean()}
display(pd.DataFrame(rows).T.round({"k_w basic": 2, "k_w new": 2, "R (µmol/kg/day)": 1, "DIC rms basic": 1, "DIC rms new": 1,
                                     "pH bias basic": 3, "pH bias new": 3, "pH rms basic": 3, "pH rms new": 3,
                                     "control water pCO2 (µatm)": 0, "air CO2 (ppm)": 0, "O2 % sat, control": 1,
                                     "O2 % sat, dosed": 1}))

fig, axes = plt.subplots(2, 5, figsize=(20, 7), constrained_layout=True, sharex="col")
for col, name in enumerate(TANK_NAMES):
    summary, run, obs, start, after = tank_fits[name]
    basic, new = tank_runs_compared[name]
    f = respiration_fits[name]
    for df, style, color, label in ((basic, "--", COLORS[0], f"basic: k_w {summary['k_w']:.1f} cm/h"),
                                    (new, "-", COLORS[1], f"respiration + TA: k_w {f['k_w']:.1f} cm/h, R {f['respiration']:.1f}")):
        days = start.day + df.hour / 24
        axes[0, col].plot(days, df.ph, style, color=color, lw=2, label=label)
        axes[1, col].plot(days, umol(df.dic), style, color=color, lw=2, label=label)
    daily = after[np.isclose(after.day % 1, 0, atol=1e-3)]
    axes[0, col].plot(daily.day, daily.ph, "o", color="0.2", ms=3.5, label="data (daily)")
    axes[1, col].plot(obs.day, obs.pmel_ndic, "o", color="0.2", ms=3.5, label="bottles" if summary["data"] == "bottles" else "data (daily)")
    axes[0, col].set(title=f"Tank, {run_label(name)}")
    axes[1, col].set(xlabel="days after the dose")
    axes[1, col].legend(fontsize=7)
axes[0, 0].set_ylabel("pH")
axes[1, 0].set_ylabel("DIC (µmol/kg)")
axes[0, 0].legend(fontsize=7)
plt.show()
""")

md(r"""
**With respiration and measured TA the late offsets go.** pH rms halves in the pH = 8.5 still and
bubbled tanks and the pH = 9.5 tank (to 0.025–0.029), and DIC rms falls from 20–43 to 3–17 µmol/kg.
The pH = 8.5 forced-air tank improves least: its fit stops at day 34, before its unexplained TA and
DIC rise, which the forced TA then carries into pH. The control tanks sat at 460–690 µatm against
380–420 ppm of air, and at 87–95% oxygen saturation, consistent with the fitted respiration of
4–6 µmol/kg/day.

$k_w$ drops by up to two-thirds once respiration supplies part of the carbon, and the pair data only
partly separate the two: the forced-air tank still comes out below the still one. The pH = 8.7
tank, fitted alone, needs no respiration ($R$ at its bound of 0) and keeps $k_w$ = 6.0 cm/h. Its
dosed tank alone can't tell a little respiration from a slower exchange, so the pH = 8.5 still
pair's 4.5 cm/h bounds it from below. The 8.7 value is the still-tank $k_w$ used from here on
(section 9), with 4.5 cm/h as a sensitivity.
""")

# ---------------------------------------------------------------- 4
md(r"""
## 4. The five chemistry engines at these conditions

| Engine | Kind |
|---|---|
| KeiCO2Python | empirical stoichiometric constants (Lueker K1/K2); the chemistry of a typical ocean biogeochemistry model |
| PyCO2SYS | the same constants, in the standard carbonate-system package |
| PHREEQC | ion-interaction (Pitzer) model, `pitzer.dat` database |
| Pytzer | ion-interaction model with a seawater-specific parameter set |
| MarChemSpec | the reference implementation of that same seawater parameter set |

Every engine at the aquarium conditions (18 °C, S 31, Lee borate), before the dose and at three
post-dose peaks:
""")

code(r"""
states = {"pre-dose": (2393, 2198), "pH = 9.7 peak": (4430, 2198), "pH = 9.9 peak": (4748, 2289), "pH = 10.2 peak": (5327, 2287)}


def engines_at_states():
    rows = []
    for engine in ENGINE_NAMES:
        solver = default_backends()[engine]()
        for label, (ta, dic) in states.items():
            st = solver.co2calc(dic=dic * RHO_SW, alk=ta * RHO_SW, temp=T_AQ, sal=S_AQ, b=rd.lee_borate(S_AQ), atm_co2=LAB_CO2)
            rows.append(dict(engine=engine, state=label, pH=st.ph, pCO2=st.pco2surf, omega_aragonite=st.omega_aragonite,
                             omega_brucite=st.omega_brucite))
    return pd.DataFrame(rows)


engines = cached("engines_at_states", engines_at_states)
for quantity in ("omega_aragonite", "pCO2", "pH"):
    print(quantity)
    display(engines.pivot(index="state", columns="engine", values=quantity).reindex(list(states)).round(3))
""")

md(r"""
- **Ω aragonite agrees to 0.5% at the peaks.** At these pH values most DIC (80–90%) is carbonate
  ion, so Ω is set mostly by Ca²⁺ and DIC, which every engine shares; each engine's Ω is reported on
  the same total-ion basis, so the engines agree on when and how fast precipitation runs.
- **Before the dose, PHREEQC's Ω is about 4% low.** Its `pitzer.dat` lacks the CaCO₃⁰ ion pair and
  uses its own activity coefficients; the two partly cancel (see `docs/phreeqc_reconciliation.md`).
- **pCO₂ differs most:** PHREEQC's is about 10% higher and the Pitzer seawater engines' (Pytzer,
  MarChemSpec) about 5% lower, from their different CO₂ solubility and first dissociation constant.
  That sets how fast CO₂ enters after the dose.
- **Speed** (measured outside this notebook, per solve): KeiCO2Python about a millisecond, Pytzer
  0.03 s, PHREEQC 0.06 s, PyCO2SYS 0.1 s, MarChemSpec about 6 s. A precipitation run needs thousands
  of solves, so fitting uses KeiCO2Python.
""")

# ---------------------------------------------------------------- 5
md(r"""
## 5. The precipitation model

Each mineral is a population of $N$ equal spheres per kg holding $M$ mol of solid per kg.

**Growth** (`RateLaw`) on the particles' surface area:

$$R = k_p\,A\,(\Omega - 1)^{n_p}\quad(\Omega > 1),\qquad A = f\,(36\pi)^{1/3}\,N^{1/3}\,V^{2/3},\quad V = \frac{M\,\mathcal{M}}{\rho}$$

with $\mathcal{M}$ the molar mass, $\rho$ the density and $f$ a roughness factor (1 here). Area
grows as $M^{2/3}$, so precipitation accelerates once it starts. $k_{p25}$ is $k_p$ at 25 °C; its
temperature dependence is switched off here ($E_p$ = 0). Because $A \propto f\,N^{1/3}$, a fitted
$k_p$ holds only for the assumed seeds and roughness: it trades off with them, and is not
comparable with growth constants measured on known surfaces. Aragonite stays supersaturated in
every run here, so dissolution plays no part.

**Nucleation** (`InductionTimeAccumulator`): while no solid exists, a progress variable grows and
seed particles appear when it reaches 1:

$$\frac{dP}{dt} = \frac{1}{\tau(\Omega)},\qquad \tau(\Omega) = \tau_{\text{ref}}\exp\left[B\left(\frac{1}{\ln^2\Omega} - \frac{1}{\ln^2\Omega_c}\right)\right]$$

$B$ sets how sharply onset speeds up above $\Omega_c$. $\tau_{\text{ref}}$ and $\Omega_c$ can't be
determined separately (only their combination sets when onset happens), so $\tau_{\text{ref}}$ is
fixed at 1 hour, the timescale of the observations: $\Omega_c$ is then the saturation at which
onset takes one hour. A different $\tau_{\text{ref}}$ would shift $\Omega_c$ without changing any
prediction. Seeds: $10^{10}$ spheres of 100 nm radius per kg.

**Particle loss** (`MineralKinetics.loss`): a first-order rate at which particles leave the
reacting population without dissolving. It represents settling, aggregation or surface poisoning.

**Coupling.** Within each step, precipitation, nucleation, loss and air–sea exchange are integrated
together by an adaptive stiff solver; precipitating aragonite removes 2 TA, 1 DIC and 1 Ca²⁺ per
mole. With Ca²⁺ tracked (the default here), its drawdown lowers Ω.
""")

md(r"""
**Not represented.** Processes a precipitation model for alkalinity addition might need, left out
here:

| Process | Here | Why it could matter |
|---|---|---|
| nucleation in the dosing plume | onset from the bulk Ω only | local pH near the NaOH inlet is far higher than the bulk |
| repeated or secondary nucleation | one nucleation event; $N$ then only decreases | sets how the particle number, and so the area, grows |
| nucleation on walls, bubbles or other particles (e.g. brucite) | not distinguished from bulk nucleation | could explain onsets below the bulk threshold |
| amorphous CaCO₃, calcite | aragonite only (as identified by X-ray diffraction) | precursors can change onset and rates |
| Mg²⁺ or organic inhibition of growth | not included; the loss term may stand in for it | could explain growth stalling at Ω 6–7 |
| settling physics | a free first-order loss rate | settling speed depends on particle size and box depth |
| redissolution of removed solid | removed particles never redissolve | matters once Ω falls below 1 |
| temperature dependence of growth | off ($E_p$ = 0) | 18 °C aquaria vs 20 °C tank: about 20% in $k_p$ |
| faster CO₂ uptake at high pH (chemical enhancement) | constant $k_w$ | strongest in still water above pH 10 (section 9) |
| biology in the tanks | a constant respiration rate, fitted to each tank pair (sections 3, 9) | the controls sat 80–270 µatm above the air and below 100% oxygen |
""")

# ---------------------------------------------------------------- 6
md(r"""
## 6. When precipitation starts

Each aquarium's Ω history with precipitation switched off, from gas exchange alone: the saturation
it would have followed before any solid formed. Solid lines are the aquaria where precipitation was
observed. Circles are the paper's Ω at each sample (computed the same way, until precipitation
starts); diamonds are the reported peaks of the pH = 10.0–10.2 aquaria, whose sampling time isn't
given (drawn at 0). The pH = 9.9 sample at 27 h was taken after precipitation began. The shaded
band is the range of the nucleation threshold Ω_c consistent with every outcome (computed in this
cell, explained below the next figure).
Brucite, Mg(OH)₂, is shown because it also becomes supersaturated at these doses; the paper
doesn't report it.
""")

code(r"""
OUTCOME = {"9.3": "no", "9.5": "no", "9.7": "no", "9.9": "yes", "10.0": "yes", "10.1": "yes", "10.2": "yes"}
trajectories = {name: run_aquarium(name, K_BUBBLED, LAB_CO2, 2, dt=300.0) for name in OUTCOME}


def hours_until_undersaturated(df):
    # First time after the peak that Ω brucite falls below 1 (NaN if it never exceeds 1).
    after_peak = df.iloc[df.omega_brucite.argmax():]
    below = after_peak[after_peak.omega_brucite < 1]
    return below.hour.iloc[0] if df.omega_brucite.max() > 1 and len(below) else np.nan


BRUCITE_BELOW_1 = {name: hours_until_undersaturated(df) for name, df in trajectories.items()}


def onset_hour(name, omega_c, steepness, tau_ref_h=1.0):
    # Hours until nucleation progress reaches 1 along the precipitation-off trajectory (inf if never).
    df = trajectories[name]
    omega = df.omega_aragonite.to_numpy()
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        x = np.where(omega > 1, steepness * (1 / np.log(omega) ** 2 - 1 / np.log(omega_c) ** 2), np.inf)
        rate = np.exp(-np.clip(x, -700, 700)) / tau_ref_h
    progress = np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(df.hour))])
    return np.interp(1.0, progress, df.hour) if progress[-1] >= 1 else np.inf


omega_cs = np.arange(25.0, 40.01, 0.1)
steepnesses = np.geomspace(10, 5000, 80)
feasible = np.array([[all(onset_hour(n, oc, b) == np.inf for n in ("9.3", "9.5", "9.7"))
                      and onset_hour("9.9", oc, b) <= 27.3
                      and all(onset_hour(n, oc, b) <= 24 for n in ("10.0", "10.1", "10.2"))
                      for oc in omega_cs] for b in steepnesses])
steep = feasible[steepnesses >= 2000].any(axis=0)
OMEGA_C_STEEP = (omega_cs[steep].min(), omega_cs[steep].max())
OMEGA_C_ANY = (omega_cs[feasible.any(axis=0)].min(), omega_cs[feasible.any(axis=0)].max())
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), constrained_layout=True)
for color, (name, df) in zip(COLORS, trajectories.items()):
    style = "-" if OUTCOME[name] == "yes" else "--"
    axes[0].plot(df.hour, df.omega_aragonite, style, color=color, label=run_label(name) + (" (precipitated)" if OUTCOME[name] == "yes" else ""))
    if name in endpoints.index:
        axes[0].plot(0.0, endpoints.loc[name, "omega_peak"], "D", color=color, mfc="white")
    else:
        samples = aquaria[(aquaria.experiment == name) & (aquaria.day > 0) & (aquaria.day * 24 <= 30)]
        axes[0].plot(samples.day * 24, samples.omega, "o", color=color, mfc="white")
    axes[1].plot(df.hour, df.omega_brucite, style, color=color)
    if df.omega_brucite.max() > 1:
        axes[1].plot(BRUCITE_BELOW_1[name], 1.0, "v", color=color, ms=8)
axes[0].axhspan(*OMEGA_C_ANY, color="#2a78d6", alpha=0.07, lw=0, label="Ω_c consistent with outcomes, any B")
axes[0].axhspan(*OMEGA_C_STEEP, color="#2a78d6", alpha=0.18, lw=0, label="Ω_c consistent with outcomes, B ≥ 2000")
axes[0].axhline(29.0, color="0.3", ls=":", lw=1.2, label="Ω_c used here (29)")
axes[0].set(title="Ω aragonite, precipitation off", xlabel="hours after the dose", ylabel="Ω aragonite", xlim=(0, 30))
axes[1].set(title="Ω brucite, precipitation off (▼ falls below 1)", xlabel="hours after the dose", ylabel="Ω brucite",
            xlim=(0, 30), ylim=(0, None))
axes[1].axhline(1, color="0.5", lw=1)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=8, frameon=False)
plt.show()
pd.DataFrame({run_label(name): {"peak Ω aragonite": round(df.omega_aragonite.max(), 2), "peak Ω brucite": round(df.omega_brucite.max(), 2),
                                "Ω brucite < 1 after (h)": round(BRUCITE_BELOW_1[name], 1), "precipitated": OUTCOME[name]}
              for name, df in trajectories.items()}).T
""")

md(r"""
Peak Ω aragonite rises only from 27.3 (pH = 9.7, no precipitation) to 30.0 (pH = 9.9,
precipitation) and then levels off near 30–34, because DIC caps it. Peak Ω brucite rises tenfold
over the same runs. Since the dose is the only thing varied, either could be the trigger.

**Which threshold parameters fit the outcomes.** Every $(\Omega_c, B)$, with $\tau_{\text{ref}}$ = 1 h,
for which pH = 9.3–9.7 never nucleate, pH = 9.9 nucleates within 27 h (its second sample), and
pH = 10.0–10.2 nucleate within 24 h (their day-1 sample shows TA already lost). The grid spans
Ω_c 25–40:
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
ax.pcolormesh(omega_cs, steepnesses, feasible, cmap=plt.matplotlib.colors.ListedColormap(["#f3f3f1", "#2a78d6"]), shading="auto")
ax.set(yscale="log", xlabel="Ω_c", ylabel="B (steepness)", title="Consistent with every outcome (blue), τ_ref = 1 h")
ax.grid(False)
plt.show()
print(f"Ω_c consistent with every outcome: {OMEGA_C_ANY[0]:.1f}–{OMEGA_C_ANY[1]:.1f} for some B; "
      f"{OMEGA_C_STEEP[0]:.1f}–{OMEGA_C_STEEP[1]:.1f} with B ≥ 2000")
""")

md(r"""
The outcomes need a near-switch: $B$ above about 200. With a steep onset, $\Omega_c$ lies between
the peaks of pH = 9.7 and 9.9; gentler onsets allow higher thresholds (printed above). This notebook
uses **Ω_c = 29, B = 1000**, inside both ranges. These bounds are set by the same outcomes the
threshold is then said to reproduce: separating the aquaria that precipitated from those that didn't
is a consistency check, not a prediction. **Caveat:** the paper classifies the pH = 9.9 aquarium
as *not* precipitated (Table S2), although it lost about 290 µmol/kg of TA by 27 h. Taken as "no",
the window narrows to Ω_c ≈ 30.0–30.5 (between the pH = 9.9 and 10.0 peaks), which excludes 29 and
removes the conflict below; this is not rerun here.

**One outcome no single threshold reproduces.** The pH = 9.9 and 10.0 aquaria started from the
same water, peaking at Ω 30.0 and 30.5. pH = 9.9 lost about 290 µmol/kg of TA by 27 h; pH = 10.0
lost 3100 in 24 h. With the main model's growth (section 7):
""")

code(r"""
GROW = dict(roughness=1.0, e_p=0.0, k_a25=0.0, e_a=0.0, acid_order=0.5, k_n25=0.0, e_n=0.0, n_seed=1e10, r_seed=1e-7)


def aragonite(omega_c, k_p25, n_p, loss, steepness=1000.0):
    return mineral_kinetics("Aragonite", omega_c=omega_c, steepness=steepness, tau_ref=3600.0,
                            k_p25=k_p25, n_p=n_p, loss=loss, **GROW)


GROWTH = kinetic_runs.ARAGONITE  # n_p = 2 and its fitted k_p25 (section 8), rounded
AQUARIUM_LOSS = kinetic_runs.EXPERIMENTS["aquarium"]["loss"]
d99 = aquaria[aquaria.experiment == "9.9"]
rows = {}
for omega_c in (29.0, 29.75, 30.25):
    for name in ("9.9", "10.0"):
        df = run_aquarium(name, K_BUBBLED, LAB_CO2, 2, minerals=[aragonite(omega_c, GROWTH["k_p25"], GROWTH["n_p"], AQUARIUM_LOSS)])
        onset = df.hour[df.aragonite_n > 0].min() if (df.aragonite_n > 0).any() else np.nan
        rows[(omega_c, run_label(name))] = {"onset (h)": onset, "TA at 24 h": umol(at_hours(df, "alk", 24)),
                                            "TA at 27.3 h": umol(at_hours(df, "alk", 27.3))}
table = pd.DataFrame(rows).T
table.index.names = ["Ω_c", "run"]
display(table.round(1))
print(f"Observed: pH = 9.9 TA {d99.ta.iloc[-1]:.0f} at {24 * d99.day.iloc[-1]:.1f} h; "
      f"pH = 10.0 TA {endpoints.loc['10.0', 'ta_final']:.0f} at 24 h.")
""")

md(r"""
Any threshold that nucleates pH = 10.0 also nucleates pH = 9.9 within about two hours, and the
model then loses about 2800 µmol/kg from it. Near a threshold, nucleation timing is partly random,
and the paper brackets pH = 9.9's onset only between 30 min and 27 h; a deterministic model can't
capture that.

**Ω with precipitation on.** For each aquarium that precipitated: Ω with precipitation off (grey),
Ω with precipitation on (coloured), and the reported Ω. Filled markers were sampled before
precipitation; hollow markers after it. Ω after precipitation is shown with Ca²⁺ from salinity, as
the paper computes it, although precipitation has removed some Ca²⁺; the post-precipitation values
are computed from an electrode pH taken in particle-laden water (section 7).
""")

code(r"""
fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), constrained_layout=True, sharey=True)
for ax, color, name in zip(axes, COLORS[3:], ("9.9", "10.0", "10.1", "10.2")):
    off = trajectories[name]
    on = run_aquarium(name, K_BUBBLED, LAB_CO2, 2, minerals=[aragonite(29.0, GROWTH["k_p25"], GROWTH["n_p"], AQUARIUM_LOSS)])
    ax.plot(off.hour, off.omega_aragonite, color="0.65", lw=1.2, label="model, precipitation off")
    ax.plot(on.hour, paper_omega(on, S_AQ), color=color, label="model, precipitation on")
    ax.axhline(29.0, color="0.3", ls=":", lw=1.0, label="Ω_c (29)")
    if name in endpoints.index:
        e = endpoints.loc[name]
        ax.plot(0.0, e.omega_peak, "D", color=color, label="reported peak (time not given)")
        ax.plot(24.0, e.omega_final, "o", color=color, mfc="white", label="reported, day 1 (after precipitation)")
    else:
        samples = aquaria[(aquaria.experiment == name) & (aquaria.day > 0)]
        before, after = samples[samples.day < 0.5], samples[samples.day >= 0.5]
        ax.plot(before.day * 24, before.omega, "o", color=color, label="reported, before precipitation")
        ax.plot(after.day * 24, after.omega, "o", color=color, mfc="white", label="reported, after precipitation")
    ax.set(title=f"Aquarium, {run_label(name)}", xlabel="hours after the dose", xlim=(0, 30))
    ax.legend(fontsize=7)
axes[0].set_ylabel("Ω aragonite (Ca²⁺ from salinity)")
plt.show()
""")

md(r"""
With precipitation on, Ω falls from about 30 to 3–4 within a day as aragonite forms and draws
down carbonate ion. The reported day-1 values (6–7) sit above the model; section 7 returns to that.
In the pH = 9.9 aquarium the model precipitates far more than observed, the onset problem above.
""")

# ---------------------------------------------------------------- 7
md(r"""
## 7. How much precipitates

Growth is fitted to the pH = 10.0–10.2 aquaria's TA and Ω one day after the dose, with
nucleation at Ω_c = 29 and the gas exchange of section 3 (option A below). **The main model fixes
$n_p$ = 2**, a conventional order for crystal growth, because these data can't determine it
(section 8); $k_p$ and particle loss are then fitted: $k_{p25}$ = 4.93×10⁻⁹ mol m⁻² s⁻¹ and loss
4.62 per day (section 8, row "n_p fixed 2.0"). The paper's Ω takes Ca²⁺ from salinity, while the
model tracks the 1500–1900 µmol/kg of Ca²⁺ removed by precipitation, so the model's Ω is converted
to the paper's basis before comparing.
""")

code(r"""
GROWTH_RUNS = ("10.0", "10.1", "10.2")


def growth_run(args):
    # One aquarium's TA, Ω (paper basis) and DIC after a day.
    name, k_p25, n_p, loss = args
    df = run_aquarium(name, K_BUBBLED, LAB_CO2, 1, minerals=[aragonite(29.0, k_p25, n_p, loss)])
    return umol(df.alk.iloc[-1]), paper_omega(df, S_AQ).iloc[-1], umol(df.dic.iloc[-1])


def growth_misfit(results):
    out = []
    for name, (ta, om, dic) in zip(GROWTH_RUNS, results):
        e = endpoints.loc[name]
        out += [(ta - e.ta_final) / 20.0, (math.log(om) - math.log(e.omega_final)) / 0.15]
    return np.array(out)


def growth_residuals(p):
    return growth_misfit(pmap(growth_run, [(name, math.exp(p[0]), p[1], math.exp(p[2])) for name in GROWTH_RUNS]))


results = pmap(growth_run, [(name, GROWTH["k_p25"], GROWTH["n_p"], AQUARIUM_LOSS) for name in GROWTH_RUNS])
print(f"Main model: n_p {GROWTH['n_p']:g}, k_p25 {GROWTH['k_p25']:.3g} mol/m2/s, loss {AQUARIUM_LOSS:g}/day; "
      f"misfit {0.5 * np.sum(growth_misfit(results) ** 2):.1f}")
pd.DataFrame({run_label(name): {"TA model": ta, "TA observed": endpoints.loc[name, "ta_final"],
                                "Ω model (paper basis)": om, "Ω reported": endpoints.loc[name, "omega_final"],
                                "DIC model": dic, "DIC reported": endpoints.loc[name, "dic_final"]}
              for name, (ta, om, dic) in zip(GROWTH_RUNS, results)}).T.round(1)
""")

md(r"""
**TA after a day is reproduced to within about 150 µmol/kg** of a 3000 µmol/kg loss. Sections 6–11
all use these values. **The reported end Ω (6–7) and DIC are not reproduced**: the model ends near
Ω 3. Those values are computed from TA and a glass-electrode pH (±0.1) taken in particle-laden
water, so they are less certain than TA, but taken at face value they imply little CO₂ uptake that
day:
""")

code(r"""
e = endpoints.loc["10.0"]
caco3 = (e.ta_initial + setups.loc["10.0", "dose_ta"] - e.ta_final) / 2  # µmol/kg precipitated (2 TA each)
uptake_implied = e.dic_final - e.dic_initial + caco3
d93 = aquaria[aquaria.experiment == "9.3"].sort_values("day")
dic93 = [dic_from_ta_ph(r.ta, r.ph) for r in d93.itertuples()]
print(f"pH = 10.0: CaCO3 precipitated ≈ {caco3:.0f} µmol/kg; CO2 uptake implied by the reported DIC ≈ {uptake_implied:.0f} µmol/kg in a day")
print(f"pH = 9.3:  DIC rose {dic93[2] - dic93[1]:.0f} µmol/kg in the first day")
""")

md(r"""
### Gas exchange while precipitating

The precipitating aquaria took up much less CO₂ on their first day than the gas exchange of
section 3 gives. Below, the same growth runs with the transfer velocity $k_w$ varied, at the
measured room CO₂ (421 ppm, solid) and at section 3's fitted room CO₂ (477 ppm, dotted). The left
panel is section 3's test: the pH misfit of the bubbled aquaria without precipitation. The other
panels are the pH = 10.0–10.2 aquaria one day after the dose (dashed: observed; the observed DIC is
computed from TA and pH). The vertical lines mark the three gas-exchange options carried forward:

| Option | Room CO₂ | $k_w$ (bubbled) | Basis |
|---|---|---|---|
| A | 421 ppm (measured) | 37.9 cm/h | fitted to the aquaria without precipitation (section 3) |
| B | 477 ppm (fitted) | 31.3 cm/h | room CO₂ and $k_w$ both fitted to the same aquaria (section 3) |
| C | 421 ppm (measured) | fitted, ~16 cm/h | fitted with growth to the precipitating aquaria's day-1 TA and pH |

Each option has its own growth: $k_p$ and loss are refitted at its gas exchange ($n_p$ = 2), so all
three are self-consistent (`examples/ringham2024/ringham2024_refit.py --mode growth`). A is the main model.
Option C takes the reported day-1 pH at face value; it bounds how slow CO₂ uptake during
precipitation could be. The scan below uses the main model's growth at every $k_w$.
""")

code(r"""
from matplotlib.lines import Line2D

K_W_GRID = (6.0, 9.0, 12.0, 16.0, 20.0, 25.0, 31.3, 37.9, 45.0)
OPTIONS = {o: kinetic_runs.option(o) for o in "ABC"}  # gas exchange and growth of each option
GAS_OPTIONS = {o: (v["k_w"], v["room_co2"]) for o, v in OPTIONS.items()}  # (k_w cm/h, room CO2 ppm)
print(f"section 3's fits: {K_BUBBLED:.1f} cm/h at 421 ppm; {math.exp(gas_free.x[0]):.1f} cm/h at {gas_free.x[2]:.0f} ppm")
NO_PRECIPITATION = [n for n in AQ_FIT if n != "8.5 still"]


def kw_option(args):
    # Section 3's pH misfit at k_w, and the pH = 10.0-10.2 aquaria after a day with section 7's growth.
    k_w, co2 = args
    misfit = np.concatenate([gas_run_residuals((n, k_w, K_STILL_AQ, co2)) for n in NO_PRECIPITATION])
    row = {"k_w": k_w, "pH rms": 0.1 * np.sqrt(np.mean(misfit ** 2)), "mean pH misfit": 0.1 * np.mean(misfit)}
    for name in GROWTH_RUNS:
        df = run_aquarium(name, k_w, co2, 1, minerals=[aragonite(29.0, GROWTH["k_p25"], GROWTH["n_p"], AQUARIUM_LOSS)])
        row.update({f"{name} TA": umol(df.alk.iloc[-1]), f"{name} pH": df.ph.iloc[-1], f"{name} DIC": umol(df.dic.iloc[-1])})
    return row


kw_options = {co2: cached(f"kw_grid_np2_{co2:.0f}", lambda co2=co2: pd.DataFrame(pmap(kw_option, [(k, co2) for k in K_W_GRID])))
              for co2 in (421.0, 477.0)}
observed = {"TA": "ta_final", "pH": "ph_final", "DIC": "dic_final"}
LINES = {421.0: "-", 477.0: ":"}
fig, axes = plt.subplots(1, 4, figsize=(18, 4.0), constrained_layout=True)
for co2, table in kw_options.items():
    axes[0].plot(table.k_w, table["pH rms"], "o", ls=LINES[co2], color="0.3", label=f"room CO₂ {co2:.0f} ppm")
    for ax, var in zip(axes[1:], ("TA", "pH", "DIC")):
        for color, name in zip(COLORS, GROWTH_RUNS):
            ax.plot(table.k_w, table[f"{name} {var}"], "o", ls=LINES[co2], ms=4, color=color,
                    label=run_label(name) if co2 == 421.0 else None)
axes[0].set(title="aquaria without precipitation:\npH misfit (rms)", xlabel="k_w (cm/h)", ylabel="pH")
for ax, var in zip(axes[1:], ("TA", "pH", "DIC")):
    for color, name in zip(COLORS, GROWTH_RUNS):
        ax.axhline(endpoints.loc[name, observed[var]], color=color, ls="--", lw=1.2)
    ax.set(title=f"precipitating aquaria:\n{var} after 1 day" + (" (µmol/kg)" if var != "pH" else ""), xlabel="k_w (cm/h)")
for ax in axes:
    for option, (k_w, co2) in GAS_OPTIONS.items():
        ax.axvline(k_w, color="0.2", lw=0.8, ls=LINES[co2])
        ax.text(k_w, 1.0, f" {option}", transform=ax.get_xaxis_transform(), va="top", fontsize=9, fontweight="bold")
axes[0].legend(fontsize=8)
handles = axes[1].get_legend_handles_labels()[0] + [Line2D([], [], color="0.3", ls="--", label="observed (dashed)")]
axes[1].legend(handles=handles, fontsize=8)
plt.show()
display(pd.DataFrame({o: {"room CO2 (ppm)": v["room_co2"], "k_w (cm/h)": round(v["k_w"], 1), "k_p25 (mol/m2/s)": f"{v['k_p25']:.3g}",
                          "loss (/day)": v["loss"], "fitted": ", ".join(v["fitted"]), "misfit": v["cost"]}
                      for o, v in OPTIONS.items()}).T)
""")

md(r"""
**Three options, all kept.** A and B reproduce the aquaria without precipitation; B removes A's
pH bias (rms 0.025 against 0.050) but differs little for the precipitating ones. C reproduces the
pH = 10.0 and 10.2 aquaria's day-1 pH and DIC much better, at the cost of a pH misfit about twice
A's in the aquaria without precipitation. The pH = 10.1 aquarium matches under none: it lost less TA
than the model. Within this model, the precipitating aquaria behave as if CO₂ entered two to three
times more slowly. Possible reasons, not separated by these data: precipitation that ran away
faster than modelled (pH falls before much CO₂ enters), or particles slowing exchange at the surface
and on the bubbles. **The tank points the other way** (section 9): there the model takes up too
little CO₂. So no single constant $k_w$ fixes both; the precipitation chemistry, in
particular brucite (section 10) and aragonite forming on brucite particles (not modelled), remains
the open question. Section 11 runs all three options.

**Each option against the data.** Top: the bubbled aquaria without precipitation (pH; the pH =
9.5 and 9.7 aquaria were not used to fit $k_w$). Bottom: the precipitating aquaria over their first
day, each option with its own growth. Filled markers are measured; hollow markers are computed
(from pH after precipitation began, or, for TA at time 0, the pre-dose TA plus the dose).
""")

code(r"""
OPTION_COLORS = dict(zip(GAS_OPTIONS, COLORS))
NO_PRECIPITATION_SHOWN = ["8.3", "8.7", "9.3", "9.5", "9.7"]


def option_run(job):
    # One aquarium under one gas-exchange option: without minerals if it didn't precipitate.
    option, name = job
    k_w, co2 = GAS_OPTIONS[option]
    if name in GROWTH_RUNS:
        o = OPTIONS[option]
        return run_aquarium(name, k_w, co2, 1, minerals=[aragonite(29.0, o["k_p25"], o["n_p"], o["loss"])])
    obs = aquaria[aquaria.experiment == name]
    return run_aquarium(name, k_w, co2, int(obs.day.max()) + 1)


jobs = [(option, name) for option in GAS_OPTIONS for name in NO_PRECIPITATION_SHOWN + list(GROWTH_RUNS)]
option_runs = dict(zip(jobs, pmap(option_run, jobs)))
option_handles = [Line2D([], [], color=OPTION_COLORS[o], lw=2, label=f"{o}: {co2:.0f} ppm, {k:.1f} cm/h")
                  for o, (k, co2) in GAS_OPTIONS.items()]
obs_handles = [Line2D([], [], color="0.15", marker="o", ls="", label="observed"),
               Line2D([], [], color="0.15", marker="o", mfc="white", ls="", label="computed from pH after precipitation")]

fig, axes = plt.subplots(1, len(NO_PRECIPITATION_SHOWN), figsize=(19, 3.6), constrained_layout=True, sharey=True)
for ax, name in zip(axes, NO_PRECIPITATION_SHOWN):
    for option in GAS_OPTIONS:
        df = option_runs[(option, name)]
        ax.plot(df.hour / 24, df.ph, color=OPTION_COLORS[option])
    obs = aquaria[(aquaria.experiment == name) & (aquaria.day > 0)]
    ax.plot(obs.day, obs.ph, "o", color="0.15")
    ax.set(title=f"{run_label(name)}{'' if name in AQ_FIT else ' (not fitted)'}", xlabel="days after the dose")
axes[0].set_ylabel("pH")
fig.legend(handles=option_handles + obs_handles[:1], loc="outside lower center", ncol=4, fontsize=9, frameon=False)
fig.suptitle("Aquaria without precipitation", fontsize=12, fontweight="bold")
plt.show()

fig, axes = plt.subplots(4, len(GROWTH_RUNS), figsize=(15, 12), constrained_layout=True)
for col, name in enumerate(GROWTH_RUNS):
    e = endpoints.loc[name]
    points = {"TA": [(0, e.ta_initial + setups.loc[name, "dose_ta"], False), (24, e.ta_final, True)],
              "pH": [(0, e.ph_peak, True), (24, e.ph_final, True)],
              "Ω": [(0, e.omega_peak, True), (24, e.omega_final, False)],
              "DIC": [(24, e.dic_final, False)]}
    for option in GAS_OPTIONS:
        df = option_runs[(option, name)]
        for row, values in enumerate((umol(df.alk), df.ph, paper_omega(df, S_AQ), umol(df.dic))):
            axes[row, col].plot(df.hour, values, color=OPTION_COLORS[option])
    for row, var in enumerate(("TA", "pH", "Ω", "DIC")):
        for xo, yo, filled in points[var]:
            axes[row, col].plot(xo, yo, "o", color="0.15", mfc="0.15" if filled else "white", ms=7, zorder=5)
        axes[row, col].set(title=f"{run_label(name)}: {var}", xlabel="hours after the dose")
for row, label in enumerate(("TA (µmol/kg)", "pH", "Ω aragonite\n(Ca²⁺ from salinity)", "DIC (µmol/kg)")):
    axes[row, 0].set_ylabel(label)
fig.legend(handles=option_handles + obs_handles, loc="outside lower center", ncol=5, fontsize=9, frameon=False)
fig.suptitle("Precipitating aquaria, first day", fontsize=12, fontweight="bold")
plt.show()
""")

# ---------------------------------------------------------------- 8
md(r"""
## 8. Uncertainty in the kinetic parameters

**Which values are used.** Fitted here, assumed, or tabulated:

| Parameter | Value | Source |
|---|---|---|
| Ω_c, B, τ_ref | 29, 1000, 1 h | chosen inside the range consistent with the outcomes (section 6) |
| k_p25 | 4.93×10⁻⁹ mol m⁻² s⁻¹ | fitted to the pH = 10.0–10.2 aquaria with $n_p$ = 2 (below); option A |
| n_p | 2 | fixed: the data can't determine it (below); a conventional order for crystal growth |
| loss | 4.62 per day in the aquaria; 0 in the tank | aquaria: fitted with $k_{p25}$ (below); tank: chosen, since the aquaria's rate stops the tank's precipitation far too early (section 9) |
| seeds | 10¹⁰ per kg, 100 nm radius | assumed; $k_p$ trades off with them (section 5), so no separate sensitivity |
| roughness f | 1 | assumed |
| molar mass, density | 100.09 g/mol, 2.93 g/cm³ | aragonite |

**How well are $n_p$ and $k_p$ determined?** First all three fitted together; then $n_p$ fixed at
several values with $k_p$ and loss refitted each time; then loss fixed at zero with $k_p$ and $n_p$
fitted.
""")

code(r"""
def growth_residuals(p):
    return growth_misfit(pmap(growth_run, [(name, math.exp(p[0]), p[1], math.exp(p[2])) for name in GROWTH_RUNS]))


growth = least_squares(growth_residuals, [math.log(2.7e-8), 1.34, math.log(5.0)],
                       bounds=([math.log(1e-12), 1.0, math.log(1e-3)], [math.log(1e-4), 4.0, math.log(1e3)]),
                       diff_step=1e-2, max_nfev=40)
sd = np.sqrt(np.diag(np.linalg.pinv(growth.jac.T @ growth.jac)) * max(1.0, 2 * growth.cost / 3))
K_P, N_P, LOSS = math.exp(growth.x[0]), growth.x[1], math.exp(growth.x[2])
print(f"All three free: k_p25 {K_P:.3g} mol/m2/s (×/÷ {math.exp(sd[0]):.1f}), n_p {N_P:.2f} ± {sd[1]:.2f}, "
      f"loss {LOSS:.2f}/day (×/÷ {math.exp(sd[2]):.1f}), misfit {growth.cost:.1f}")


def fit_with_fixed(case):
    # Refit growth with n_p fixed (k_p, loss free), or with no loss (k_p, n_p free). Runs one at a time.
    kind, value = case
    run_all = lambda k_p, n_p, loss: growth_misfit([growth_run((name, k_p, n_p, loss)) for name in GROWTH_RUNS])
    if kind == "n_p fixed":
        f = least_squares(lambda p: run_all(math.exp(p[0]), value, math.exp(p[1])),
                          [math.log(K_P * 29 ** (N_P - value)), math.log(max(LOSS, 0.5))],
                          bounds=([math.log(1e-14), math.log(1e-3)], [math.log(1e-3), math.log(1e3)]), diff_step=1e-2, max_nfev=40)
        k_p, n_p, loss = math.exp(f.x[0]), value, math.exp(f.x[1])
    else:
        f = least_squares(lambda p: run_all(math.exp(p[0]), p[1], 0.0), [math.log(K_P), 2.0],
                          bounds=([math.log(1e-14), 1.0], [math.log(1e-3), 5.0]), diff_step=1e-2, max_nfev=40)
        k_p, n_p, loss = math.exp(f.x[0]), f.x[1], 0.0
    tas = [growth_run((name, k_p, n_p, loss))[0] for name in GROWTH_RUNS]
    return dict(case=f"{kind} {'' if value is None else value}".strip(), misfit=f.cost, k_p25=k_p, n_p=n_p, loss=loss,
                **{f"TA {run_label(name)}": ta for name, ta in zip(GROWTH_RUNS, tas)})


sensitivity = cached("growth_sensitivity_421", lambda: pd.DataFrame(
    pmap(fit_with_fixed, [("n_p fixed", v) for v in (1.0, 1.5, 2.0, 2.5, 3.0)] + [("no loss", None)])))
print("Observed TA after a day:", {run_label(n): endpoints.loc[n, "ta_final"] for n in GROWTH_RUNS})
sensitivity.set_index("case").round({"misfit": 1, "n_p": 2, "loss": 2, **{c: 0 for c in sensitivity if c.startswith("TA")}})
""")

md(r"""
**$n_p$ is not determined by these data.** Every $n_p$ from 1 to 3 fits equally well: $k_p$ shifts
by a factor of about 300 to compensate, and a higher $n_p$ needs less particle loss, because both
make precipitation slow down sooner as Ω falls. Without particle loss the fit is only slightly
worse, at $n_p$ ≈ 1.9. The data are a start and an end value one day apart; they constrain how
much precipitates, not the shape of the rate law. Pinning $n_p$ would need samples during the
hours of fast precipitation.

**How much does $k_p$ matter?** The fitted $k_p$ scaled by 0.3 and 3:
""")

code(r"""
def kp_response(factor):
    k_p = GROWTH["k_p25"] * factor
    aq = [growth_run((name, k_p, GROWTH["n_p"], AQUARIUM_LOSS))[0] for name in GROWTH_RUNS]
    e = kinetic_runs.EXPERIMENTS["tank"]
    df = CarbonateBoxModel(kei, cell_depth=e["depth"], dt=3600.0, transfer_velocity=e["k_w"] * CM_PER_H,
                           minerals=[aragonite(29.0, k_p, GROWTH["n_p"], 0.0)]).run(
        **dict(e["run"], dic0=e["run"]["dic0"] * RHO_SW, alk=e["run"]["alk"] * RHO_SW, wind=0.0, b=rd.lee_borate(e["run"]["sal"])))
    hours_after_start = (np.array([2.875, 10.833]) + 0.2083) * 24  # tank samples, from the start of dosing
    tank = np.interp(hours_after_start, df.hour, umol(df.alk))
    return {"k_p factor": factor, **{f"aquarium {run_label(n)}, TA day 1": ta for n, ta in zip(GROWTH_RUNS, aq)},
            "tank, TA day 2.9": tank[0], "tank, TA day 10.8": tank[1]}


kp_table = cached("kp_response_421", lambda: pd.DataFrame(pmap(kp_response, (0.3, 1.0, 3.0))))
print("Observed: aquaria", [endpoints.loc[n, "ta_final"] for n in GROWTH_RUNS], "; tank 1583 (day 2.9), 1378 (day 10.8)")
kp_table.set_index("k_p factor").round(0)
""")

md(r"""
**The aquaria are very sensitive to $k_p$**: a day is short compared with the precipitation, so a
factor of 3 changes the TA lost by hundreds to thousands of µmol/kg. **The tank barely responds**:
over 11 days precipitation runs to completion whatever $k_p$ is, so its later state is set by gas
exchange and chemistry, not growth speed.
""")

# ---------------------------------------------------------------- 9
md(r"""
## 9. The pH = 10.3 tank: precipitation and the carbon budget

Still surface, 1.34 m deep, 3305 µmol/kg of NaOH added over about 6 hours. TA was first sampled
at day 2.9, already below the pre-dose value; precipitation was visible after about 3 hours. The
starting water is the last bottle sample before dosing began (TA 2025, DIC 1938, day −0.21; dosing
began a few hours before the data file's day 0). Temperature (20.4 °C) and atmospheric CO₂
(418 ppm) are held at their means.

Gas exchange can't be fitted on this tank, where precipitation began within hours of the dose, so
it takes the still-tank $k_w$ of the pH = 8.7 tank fitted with respiration and measured TA
(section 3). Its own undosed control gives the respiration: with that $k_w$, the $R$ that holds the
control's DIC where it was measured. The control fixes only $R/k_w$ (its DIC barely changes), so a
lower $k_w$ comes with a lower $R$; the pH = 8.5 still pair's $k_w$ (section 3) is run as a
sensitivity. The main model's growth, with the aquaria's particle loss and without it:
""")

code(r"""
d = tanks[(tanks.experiment == "10.3 S") & (tanks.tank == "dosed")]
tank_obs = d.dropna(subset=["sbu_nta"]).query("day > 0")
pre = d.dropna(subset=["pmel_nta"]).query("day < 0 and pmel_nta < 2100").iloc[-1]  # last bottle before dosing
bottle = d.dropna(subset=["pmel_ndic"]).query("day > 0").iloc[-1]
control_10 = tanks[(tanks.experiment == "10.3 S") & (tanks.tank == "control") & (tanks.day >= pre.day)]
control_daily = control_10[np.isclose(control_10.day % 1, 0, atol=1e-3)].dropna(subset=["ndic"])
control_start = control_10.iloc[0]
K_STILL_TANK = respiration_fits["8.7 S"]["k_w"]
K_STILL_LOW = respiration_fits["8.5 S"]["k_w"]


def run_tank_with(minerals, k_w=K_STILL_TANK, respiration=None, dosed=True):
    # The pH = 10.3 tank (or, dosed=False, its control) for 12 days from the last bottle before dosing;
    # respiration (µmol/kg/day) defaults to the control's at this k_w.
    respiration = respiration_at(k_w) if respiration is None else respiration
    doses = [Dose(0, "respiration", 0.0, duration_hours=12 * 24, alk_equiv=0.0, dic_equiv=respiration * 12 * RHO_SW)]
    ta0, dic0 = (pre.pmel_nta, pre.pmel_ndic) if dosed else (control_start.nta, control_start.ndic)
    model = CarbonateBoxModel(kei, cell_depth=1.34, dt=3600.0, transfer_velocity=k_w * CM_PER_H,
                              minerals=minerals)
    return model.run(days=12, dic0=dic0 * RHO_SW, alk=ta0 * RHO_SW, temp=20.4, sal=28.4, wind=0.0, atm_co2=418.0,
                     b=rd.lee_borate(28.4), doses=doses + ([Dose(0, "NaOH", 3305e-6, duration_hours=6)] if dosed else []))


def control_respiration(k_w):
    # R (µmol/kg/day) that keeps the control's DIC on its measured daily values at this k_w.
    hours = (control_daily.day - pre.day).to_numpy() * 24
    fit = least_squares(lambda p: at_hours(run_tank_with([], k_w, p[0], dosed=False), "dic", hours) / RHO_SW
                        - control_daily.ndic.to_numpy(), [10.0])
    return fit.x[0]


tank_respiration = {}


def respiration_at(k_w):
    if k_w not in tank_respiration:
        tank_respiration[k_w] = control_respiration(k_w)
    return tank_respiration[k_w]


e = kinetic_runs.EXPERIMENTS["tank"]
saved_r = sum(dose.dic_equiv for dose in e["run"]["doses"] if dose.reagent == "respiration") / (12 * RHO_SW)
print(f"Still-tank k_w {K_STILL_TANK:.2f} cm/h, R {respiration_at(K_STILL_TANK):.1f} µmol/kg/day "
      f"(ringham2024_kinetic_runs.py: {e['k_w']:.2f}, {saved_r:.1f}); sensitivity k_w {K_STILL_LOW:.2f}, "
      f"R {respiration_at(K_STILL_LOW):.1f}")
assert abs(e["k_w"] - K_STILL_TANK) < 0.01 and abs(saved_r - respiration_at(K_STILL_TANK)) < 0.1, \
    "update the tank's k_w and respiration in ringham2024_kinetic_runs.py"

tank_runs = {f"loss {AQUARIUM_LOSS:.2f}/day (aquaria)": run_tank_with([aragonite(29.0, GROWTH["k_p25"], GROWTH["n_p"], AQUARIUM_LOSS)]),
             "no loss": run_tank_with([aragonite(29.0, GROWTH["k_p25"], GROWTH["n_p"], 0.0)]),
             f"no loss, k_w {K_STILL_LOW:.1f} cm/h (8.5 still)": run_tank_with([aragonite(29.0, GROWTH["k_p25"], GROWTH["n_p"], 0.0)],
                                                                             K_STILL_LOW)}
daily_ph = d[(d.day > 0.5) & np.isclose(d.day % 1, 0, atol=1e-3)]
fig, axes = plt.subplots(1, 4, figsize=(20, 3.8), constrained_layout=True)
for color, (label, df) in zip(COLORS, tank_runs.items()):
    days = pre.day + df.hour / 24  # on the data file's time axis
    for ax, values in zip(axes, (umol(df.alk), df.ph, umol(df.dic), paper_omega(df, 28.4))):
        ax.plot(days, values, color=color, label=f"model, {label}")
axes[0].plot(tank_obs.day, tank_obs.sbu_nta, "o", color="0.2", label="measured (SBU)")
axes[0].plot(bottle.day, bottle.pmel_nta, "s", color="0.2", label="bottle (PMEL)")
axes[1].plot(daily_ph.day, daily_ph.ph, "o", color="0.2", label="measured")
axes[2].plot(bottle.day, bottle.pmel_ndic, "s", color="0.2", label="bottle (PMEL)")
axes[3].plot(tank_obs.day, tank_obs.omega, "o", color="0.2", mfc="white", label="computed from pH")
for ax, title in zip(axes, ("TA (µmol/kg)", "pH", "DIC (µmol/kg)", "Ω aragonite (Ca²⁺ from salinity)")):
    ax.set(title=title, xlabel="days")
    ax.legend(fontsize=8)
plt.show()
""")

md(r"""
**Only TA is reproduced, and only without particle loss** (from day 2.9 to 10.8; with the aquaria's
loss rate precipitation stops far too early). **pH, DIC and Ω are not:** the model's pH stays near
10.4 while the measured pH falls from 10.6 to 9.5; the bottle holds 720 µmol/kg of DIC at day 10.8,
the model about 100; Ω computed from the measured pH is 4–6, the model's about 2. The two labs' TA
(SBU circles, PMEL square) differ by about 125 µmol/kg at day 10.8. The carbon budget:
""")

code(r"""
df = tank_runs["no loss"]
bottle_hour = (bottle.day - pre.day) * 24
ta_drop, dic_drop = pre.pmel_nta + 3305 - bottle.pmel_nta, pre.pmel_ndic - bottle.pmel_ndic
print(f"Since dosing began: TA fell {ta_drop:.0f} µmol/kg (dose included), DIC fell {dic_drop:.0f}: {ta_drop / dic_drop:.1f} TA per DIC.")
print(f"Aragonite removes 2 TA per DIC, so it needs {ta_drop / 2 - dic_drop:.0f} µmol/kg of carbon to have entered; "
      f"in the model, gas exchange brings in {np.interp(bottle_hour, df.hour, umol(df.uptake)):.0f} and respiration "
      f"{respiration_at(K_STILL_TANK) * bottle_hour / 24:.0f}.")
""")

md(r"""
**In this model the tank needs far more CO₂ to have entered than gas exchange supplies**, or an
alkalinity sink that takes no carbon. Two candidates remain: brucite that forms during dosing and is
then removed (section 10), and faster CO₂ uptake at high pH (CO₂ reacting with OH⁻ in the surface
film). That enhancement grows as $k_w$ shrinks, so it should be several-fold in this still tank but
small in the bubbled aquaria, which fall below pH 9 within hours; it is not tested here.
""")

# ---------------------------------------------------------------- 10
md(r"""
## 10. Brucite: sensitivity tests

Brucite, Mg(OH)₂, formed in these experiments: X-ray diffraction of duplicate pH = 10.3 aquarium
experiments found it as the main solid at first, disappearing within about a day as aragonite
appeared (supplement S5). Its kinetics in seawater are poorly constrained (no
published seawater solubility, no growth rates), so brucite is tested here rather than added to the
main model. The assumptions:

| | Value | Basis |
|---|---|---|
| solubility (K*sp) | fitted to PHREEQC's pitzer.dat (crystalline brucite) | no seawater value published |
| onset | Ω brucite 3, near-instant above | pH = 9.7 aquarium reached Ω ~2 with no TA loss |
| growth | $k_p A (\Omega - 1)^2$, $k_p$ fitted | order 2 assumed |
| seeds, loss | as aragonite | |
| dissolution | tabulated rate (Palandri & Kharaka 2004) | |

Each test fits a few values to TA, pH and DIC of the pH = 10.0–10.2 aquaria (day 1) and the tank
(`examples/ringham2024/ringham2024_refit.py`), with aragonite as in the main model (Ω_c 29, $n_p$ 2, the
aquaria's loss) and gas exchange option A. Each is fitted from four starting points and the best is
kept. **The pH = 9.3–9.9 aquaria are not used in these fits**, though Ω_c and $k_w$ were set from
them (sections 3 and 6), so they test only what brucite adds. The main model is scored on the same
data for comparison.

**The four versions compared.** $m$ is the reacting solid (mol/kg), $A$ its surface area, $\lambda$
the particle loss rate. Each mol of aragonite removes 2 TA, 1 DIC and 1 Ca²⁺; each mol of brucite
removes 2 TA and 1 Mg²⁺ but no DIC. Onset (nucleation) works as in section 5 for both minerals.

*Main model* (sections 6–8; aragonite only):

$$\frac{dm_a}{dt} = k_{p,a}\,A_a\,(\Omega_a - 1)^{n_p} - \lambda\,m_a,
\qquad \Omega_a = \frac{[\mathrm{Ca^{2+}}][\mathrm{CO_3^{2-}}]}{K^*_{sp,a}},
\qquad n_p = 2,\ \lambda_{\text{aquaria}} = 4.62\ \mathrm{d^{-1}},\ \lambda_{\text{tank}} = 0$$

*Brucite* adds a second solid; aragonite is as in the main model:

$$\frac{dm_b}{dt} = k_{p,b}\,A_b\,(\Omega_b - 1)^{2} - \lambda\,m_b,
\qquad \Omega_b = \frac{[\mathrm{Mg^{2+}}][\mathrm{OH^-}]^2}{K^*_{sp,b}}$$

Fitted: $k_{p,a}$, $k_{p,b}$ and $\lambda_{\text{tank}}$.

*+ fresh-precipitate solubility*: as *brucite*, but freshly formed Mg(OH)₂ may be more soluble than
crystalline brucite, so its solubility product is multiplied by a fitted factor $f \ge 1$:

$$\Omega_b = \frac{[\mathrm{Mg^{2+}}][\mathrm{OH^-}]^2}{f\,K^*_{sp,b}}$$

Fitted: $k_{p,a}$, $k_{p,b}$, $\lambda_{\text{tank}}$ and $f$.

*+ brucite loss*: as *brucite*, but brucite has its own loss rate $\lambda_b$ (its surface can be
poisoned or its particles aggregate independently of aragonite):

$$\frac{dm_b}{dt} = k_{p,b}\,A_b\,(\Omega_b - 1)^{2} - \lambda_b\,m_b$$

Fitted: $k_{p,a}$, $k_{p,b}$, $\lambda_{\text{tank}}$ and $\lambda_b$.
""")

code(r"""
import json

TESTS = {"brucite": "refit_brucite.json", "+ fresh-precipitate solubility": "refit_brucite_ksp.json",
         "+ brucite loss": "refit_brucite_loss.json"}
NAMES = {"omega_c_aragonite": "aragonite Ω_c", "log_kp_aragonite": "aragonite k_p25", "log_kp_brucite": "brucite k_p25",
         "log_loss_tank": "λ tank (/d)", "log_ksp_brucite": "f", "log_loss_brucite": "λ_b (/d)"}
def best_start(file):
    # The lowest-cost fit among the starting points (file, file_s1, file_s2, ...), and every start's cost.
    paths = [CACHE / file] + sorted(CACHE.glob(file.replace(".json", "_s*.json")))
    found = [json.loads(p.read_text()) for p in paths if p.exists()]
    return min(found, key=lambda f: f["cost"]), [round(f["cost"], 1) for f in found]


fits, rows = {}, {}
main_scores = json.loads((CACHE / "refit_main_scores.json").read_text())
for label, file in [("main model (aragonite only)", None)] + list(TESTS.items()):
    if file is None:
        fit, costs = main_scores, [round(main_scores["cost"], 1)]
    elif (CACHE / file).exists():
        fit, costs = best_start(file)
        fits[label] = fit
    else:
        continue
    fitted, held = np.array(list(fit["residuals_scaled"].values())), np.array(list(fit["held_back_residuals_scaled"].values()))
    values = {NAMES[k]: (fit["params"][k] if k.startswith("omega") else math.exp(fit["params"][k])) for k in fit["fitted"]}
    rows[label] = {"fitted values": ", ".join(f"{k} {v:.3g}" for k, v in values.items()) or "none (section 7)",
                   "cost by start": costs,
                   "rms misfit, fitted data": np.sqrt(np.mean(fitted ** 2)), "rms misfit, held back": np.sqrt(np.mean(held ** 2)),
                   "tank TA, day 11 (model − obs)": 10 * fit["residuals_scaled"]["tank 10.3: alk at 11.04 d"],
                   "pH = 9.9 TA, 27 h (model − obs)": 20 * fit["held_back_residuals_scaled"]["aquarium 9.9: alk at 1.14 d"]}
print("Misfits in units of each data scale (TA: 20 aquaria, 10 tank; pH 0.05; DIC 10); TA differences in µmol/kg.")
with pd.option_context("display.max_colwidth", None):
    display(pd.DataFrame(rows).T.round(1))
""")

code(r"""
def run_key(key, minerals):
    # One of the runner's experiments with KeiCO2Python and the given minerals.
    e = kinetic_runs.EXPERIMENTS[key]
    run = dict(e["run"], dic0=e["run"]["dic0"] * RHO_SW, alk=e["run"]["alk"] * RHO_SW, wind=0.0, b=rd.lee_borate(e["run"]["sal"]))
    return CarbonateBoxModel(kei, cell_depth=e["depth"], dt=e["dt"], transfer_velocity=e["k_w"] * CM_PER_H,
                             minerals=minerals).run(**run)


three = kinetic_runs.refit_minerals(CACHE / TESTS["brucite"], "aquarium")  # brucite active (first start)
rows = {}
for name, key in (("10.0", "aquarium"), ("10.2", "aquarium_10.2")):
    for label, minerals in (("none", []), ("aragonite", three[1:]), ("brucite", three[:1]), ("both", three)):
        df = run_key(key, minerals)
        rows[(run_label(name), label)] = {"TA": umol(df.alk.iloc[-1]), "pH": df.ph.iloc[-1], "DIC": umol(df.dic.iloc[-1])}
    e = endpoints.loc[name]
    rows[(run_label(name), "observed")] = {"TA": e.ta_final, "pH": e.ph_final, "DIC": e.dic_final}
print("One day after the dose, each mineral on or off (brucite active, first start; option A):")
pd.DataFrame(rows).T.round(2)
""")

md(r"""
**Brucite doesn't cause the low pH of the precipitating aquaria**: with brucite alone pH stays near
8.9, and with aragonite the model's pH is far below the observed whether or not brucite forms. That
gap is the CO₂ uptake of section 7.
""")

code(r"""
def observations(key):
    # Observed points per panel: {column: [(x, y, filled), ...]}; x in hours (aquaria) or days (others).
    obs = {col: [] for col in ("TA", "pH", "Ω", "DIC")}
    if key.startswith("aquarium_9."):
        name = key.split("_")[1]
        for r in aquaria[(aquaria.experiment == name) & (aquaria.day > 0) & (aquaria.day <= 4)].itertuples():
            filled = name != "9.9" or r.day < 0.5  # pH = 9.9's 27 h sample came after precipitation began
            obs["TA"].append((r.day * 24, r.ta, True))
            obs["pH"].append((r.day * 24, r.ph, True))
            obs["Ω"].append((r.day * 24, r.omega, filled))
            obs["DIC"].append((r.day * 24, r.dic, filled))
    elif key == "tank":
        obs["TA"] = [(r.day, r.sbu_nta, True) for r in tank_obs.itertuples()] + [(bottle.day, bottle.pmel_nta, True)]
        daily = d[(d.day > 0.5) & np.isclose(d.day % 1, 0, atol=1e-3)]
        obs["pH"] = [(r.day, r.ph, True) for r in daily.itertuples()]
        obs["Ω"] = [(r.day, r.omega, False) for r in tank_obs.itertuples()]
        obs["DIC"] = [(bottle.day, bottle.pmel_ndic, True)]
    else:
        name = key.split("_")[1] if "_" in key else "10.0"
        e, end_x = endpoints.loc[name], (16.0 if name == "10.3" else 24.0)
        peak_ta = e.ta_peak if pd.notna(e.ta_peak) else e.ta_initial + setups.loc[name, "dose_ta"]
        obs["TA"] = [(0.0, peak_ta, True), (end_x, e.ta_final, True)]
        obs["pH"] = [(0.0, e.ph_peak, True), (end_x, e.ph_final, True)]
        obs["Ω"] = [(0.0, e.omega_peak, True), (end_x, e.omega_final, False)]
        obs["DIC"] = [(end_x, e.dic_final, False)]
    return obs


KEYS = ("aquarium_9.9", "aquarium", "tank")
# The main model; the brucite test from its first start, where brucite stays active; and each test's best fit.
variants = {"main model (aragonite only)": None,
            "brucite, active (first start)": json.loads((CACHE / TESTS["brucite"]).read_text()),
            **{f"{label} (best fit)": fit for label, fit in fits.items()}}


def variant_run(job):
    label, key = job
    setup = kinetic_runs.EXPERIMENTS[key]["setup"]
    fit = variants[label]
    if fit is None:
        return run_key(key, kinetic_runs.minerals_for(setup))
    return run_key(key, kinetic_runs.refit_minerals_from(fit, setup))


jobs = [(label, key) for label in variants for key in KEYS]
results = dict(zip(jobs, pmap(variant_run, jobs)))
fig, axes = plt.subplots(len(KEYS), 5, figsize=(22, 3.3 * len(KEYS)), constrained_layout=True)
for row, key in enumerate(KEYS):
    tank = key == "tank"
    sal = kinetic_runs.EXPERIMENTS[key]["run"]["sal"]
    for color, ls, label in zip(COLORS, ("-", "-", "--", "-.", ":"), variants):  # dashes: best fits often overlap
        df = results[(label, key)]
        x = pre.day + df.hour / 24 if tank else df.hour
        for col, values in enumerate((umol(df.alk), df.ph, paper_omega(df, sal), umol(df.dic))):
            axes[row, col].plot(x, values, color=color, ls=ls, lw=2)
        axes[row, 4].plot(x, umol(df.aragonite_m), color=color)
        if "brucite_m" in df:
            axes[row, 4].plot(x, umol(df.brucite_m), color=color, ls=":")
    for col, name in enumerate(("TA", "pH", "Ω", "DIC")):
        for xo, yo, filled in observations(key).get(name, []):
            axes[row, col].plot(xo, yo, "o", color="0.15", mfc="0.15" if filled else "white", zorder=5)
    for col, title in enumerate(("TA (µmol/kg)", "pH", "Ω aragonite (Ca²⁺ from salinity)", "DIC (µmol/kg)",
                                 "reacting solid (µmol/kg)")):
        axes[row, col].set(title=title, xlabel="days" if tank else "hours after the dose")
    axes[row, 0].set_ylabel(kinetic_runs.EXPERIMENTS[key]["label"] + ("\n(held back)" if key == "aquarium_9.9" else ""),
                            fontsize=10, fontweight="bold")
handles = ([Line2D([], [], color=color, ls=ls, lw=2, label=label) for color, ls, label in zip(COLORS, ("-", "-", "--", "-.", ":"), variants)]
           + [Line2D([], [], color="0.3", ls="-", label="aragonite (solid panel)"),
              Line2D([], [], color="0.3", ls=":", label="brucite (solid panel)"),
              Line2D([], [], color="0.15", marker="o", ls="", label="observed"),
              Line2D([], [], color="0.15", marker="o", mfc="white", ls="", label="computed from pH after precipitation")])
fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
plt.show()
""")

md(r"""
Filled markers are measured (or sampled before precipitation); hollow markers are computed from pH
after precipitation began.

**Brucite either blocks aragonite or is removed early.** The fits land in two places depending on
where they start (costs in the table):

- **Brucite keeps growing** (cost ~2×10⁵): it holds Ω aragonite down. That keeps the pH = 9.9
  aquarium from precipitating but also stops aragonite in the tank, whose TA and DIC stay far too
  high.
- **Brucite forms during dosing and is then removed** (cost ~10³, every test's best): a few hundred
  µmol/kg forms while the dose goes in, then the tank's particle loss removes it. Removed solid never
  redissolves here, so it is a permanent TA sink that takes no carbon, which is what the tank's
  carbon budget (section 9) needs. These fits follow the tank's pH and DIC far better than the main
  model (table and figure), consistent with brucite appearing first and then disappearing.

Two caveats: these fits also fit a tank loss rate that the main model doesn't have (the main model
with a fitted tank loss and no brucite hasn't been tested yet), and they assume removed brucite
never redissolves. The main model leaves brucite out for now; brucite formed and removed during
dosing is a leading candidate for the tank, alongside enhanced CO₂ uptake (section 9).
""")

# ---------------------------------------------------------------- 10b
# ---------------------------------------------------------------- 10b
md(r"""
## 11. Precipitation runs with every engine

Every experiment that precipitated: the pH = 9.9–10.3 aquaria and the pH = 10.3 tank, each run with
every engine and the main model (aragonite, sections 6–8). The aquaria run with each gas-exchange
option of section 7, one figure each (A, B, C). The tank keeps its own $k_w$, so its row is the same
in all three. Note that the pH = 10.3 *aquarium* (endpoints only) and the pH = 10.3 *tank* (sampled
for 11 days) are different experiments. Each runs twice:

- **Ca²⁺ tracked** (solid): the Ca²⁺ removed by precipitation is subtracted, lowering Ω.
- **ALK-only** (dashed): Ca²⁺ stays at its salinity value, as in ocean models that carry only TA
  and DIC.

Observations: filled markers are measured or sampled before precipitation; hollow markers are
values computed from pH after precipitation began. For the pH = 10.0–10.2 aquaria only the start
(pre-dose TA plus the dose), the peak (time not given, drawn at 0) and day 1 are reported. The
pH = 10.3 aquarium's reported peak TA (4608) is well below its pre-dose TA plus the dose (6079),
and its duration is given as both 16 days and 164 hours; it is shown with its end values at 16 days.

PHREEQC and MarChemSpec use hourly steps (the kinetics are still integrated adaptively within each
step). Direct MarChemSpec runs would take hours to a day, so MarChemSpec is solved in parallel on a
grid of TA, DIC and total Ca²⁺, once for the aquaria and once for the tank, and interpolated
(`marchemspec_lookup`). The grids hold Na⁺ at seawater values, so they don't see the dose's extra
Na⁺, and their interpolation error (printed below: up to 3% in CO₃²⁻, 0.01 in pH) is larger than the
engines' differences in Ω (0.5%, section 4); `marchemspec_lookup` shows MarChemSpec's behaviour, not
its precise values. Runs are produced by `examples/ringham2024/ringham2024_kinetic_runs.py` and loaded from the
cache; engines whose runs haven't finished are left out, and each row's label lists the engines
shown. The kinetics were fitted with Ca²⁺ tracked and are reused unchanged for the ALK-only runs.
""")

code(r"""
from matplotlib.lines import Line2D

FAST_ENGINES = ("kei_co2_python",)  # computed here if missing; the other engines' runs are loaded once saved
frames = []
for option in GAS_OPTIONS:
    for engine in kinetic_runs.ENGINES:
        for experiment in kinetic_runs.EXPERIMENTS:
            path = kinetic_runs.cache_path(engine, experiment, option)
            if engine in FAST_ENGINES:
                df = kinetic_runs.load_or_compute(engine, experiment, RECOMPUTE, option)
            elif path.exists():
                df = pd.read_csv(path)
            else:
                continue
            frames.append(df.assign(option=option))
kinetic_all = pd.concat(frames, ignore_index=True)
for (option, experiment), engines_run in kinetic_all.groupby(["option", "experiment"], sort=False).engine.unique().items():
    print(f"{option}: {experiment}: {', '.join(engines_run)}")
for table in ("aquaria", "tank"):
    path = kinetic_runs.CACHE / f"lookup_marchemspec_{table}.npz"
    if path.exists():
        accuracy = kinetic_runs.lookup.LookupSolver(path).accuracy()
        print(f"MarChemSpec grid ({table}) vs direct solves:", {k: round(v, 4) for k, v in accuracy.items()})


columns = ("TA", "pH", "Ω", "precipitated", "DIC")
SHORT = {"kei_co2_python": "Kei", "pyco2sys": "PyCO2SYS", "pytzer": "Pytzer", "phreeqc": "PHREEQC",
         "marchemspec": "MCS", "marchemspec_lookup": "MCS lookup"}


def engine_figure(kinetic, title):
    titles = {"TA": "TA (µmol/kg)", "pH": "pH", "Ω": "Ω aragonite (Ca²⁺ from salinity)",
              "precipitated": "aragonite precipitated (µmol/kg)", "DIC": "DIC (µmol/kg)"}
    experiments_run = [k for k in kinetic_runs.EXPERIMENTS if kinetic_runs.EXPERIMENTS[k]["label"] in set(kinetic.experiment)]
    fig, axes = plt.subplots(len(experiments_run), 5, figsize=(21, 3.3 * len(experiments_run)), constrained_layout=True, squeeze=False)
    for row, key in enumerate(experiments_run):
        e = kinetic_runs.EXPERIMENTS[key]
        in_days = e["run"]["days"] > 2
        runs = kinetic[kinetic.experiment == e["label"]]
        for (engine, cations), df in runs.groupby(["engine", "cations"], sort=False):
            x = (pre.day + df.hour / 24 if key == "tank" else df.hour / 24) if in_days else df.hour
            style = dict(color=ENGINE_COLORS[engine], ls="-" if cations == "tracked" else "--",
                         lw=2.4 if engine == "kei_co2_python" else 1.6, zorder=3 if engine == "kei_co2_python" else 2)
            added = df.alk.iloc[0] - df.alk_dose.iloc[0] + df.alk_dose.cumsum()  # TA before precipitation
            values = {"TA": umol(df.alk), "pH": df.ph, "Ω": paper_omega(df, e["run"]["sal"]),
                      "precipitated": umol(added - df.alk) / 2, "DIC": umol(df.dic)}
            for col, name in enumerate(columns):
                axes[row, col].plot(x, values[name], **style)
        for col, name in enumerate(columns):
            for xo, yo, filled in observations(key).get(name, []):
                axes[row, col].plot(xo, yo, "o", color="0.15", mfc="0.15" if filled else "white", ms=6, zorder=5)
            axes[row, col].set(title=titles[name], xlabel="days" if in_days else "hours after the dose")
        shown = ", ".join(SHORT[en] for en in runs.engine.unique())
        axes[row, 0].set_ylabel(e["label"] + ("\n(own k_w; same in A–C)" if key == "tank" else "") + f"\n[{shown}]",
                                fontsize=10, fontweight="bold")
    handles = ([Line2D([], [], color=ENGINE_COLORS[en], lw=2, label=en) for en in kinetic.engine.unique()]
               + [Line2D([], [], color="0.3", ls="-", label="Ca²⁺ tracked"), Line2D([], [], color="0.3", ls="--", label="ALK-only"),
                  Line2D([], [], color="0.15", marker="o", ls="", label="observed"),
                  Line2D([], [], color="0.15", marker="o", mfc="white", ls="", label="computed from pH after precipitation")])
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.show()


TITLES = {o: f"{o}: aquaria at room CO₂ {v['room_co2']:.0f} ppm, k_w {v['k_w']:.1f} cm/h, k_p25 {v['k_p25']:.2g}, "
             f"loss {v['loss']:.2f}/day (tank: its own k_w, k_p25 {GROWTH['k_p25']:.2g}, no loss)"
          for o, v in OPTIONS.items()}
for option in GAS_OPTIONS:
    if (kinetic_all.option == option).any():
        engine_figure(kinetic_all[kinetic_all.option == option], TITLES[option])

end = kinetic_all.groupby(["option", "experiment", "engine", "cations"], sort=False).alk.last().map(umol).unstack("cations").round(0)
end["tracked − ALK-only"] = end["tracked"] - end["ALK-only"]
print("TA at the end of each run (µmol/kg):")
end
""")

md(r"""
**Why the Ω curves change shape between A, B and C.** Ω aragonite is proportional to
[Ca²⁺][CO₃²⁻]. Precipitation removes CO₃²⁻; CO₂ entering from the air either removes or adds it,
depending on pH. Below pH ~10, incoming CO₂ converts CO₃²⁻ to HCO₃⁻
($\mathrm{CO_2 + CO_3^{2-} + H_2O \to 2\,HCO_3^-}$), so Ω falls. Above it, spare OH⁻ turns incoming CO₂
into new CO₃²⁻ ($\mathrm{CO_2 + 2\,OH^- \to CO_3^{2-} + H_2O}$), so Ω rises: the second hump in the
pH = 10.3 aquarium. Faster exchange (A, B) compresses that hump into hours; slower exchange (C)
spreads it over days. After the runaway, growth slows as the loss term removes the reacting
particles, so Ω declines slowly rather than dropping to 1: about 3 after a day under A and B, near
the reported 6–7 under C.

**The engines shown nearly coincide**, but largely by construction: every engine computes Ω from
total Ca²⁺ and CO₃²⁻ with the same K\*sp, and most rows show only KeiCO2Python and the MarChemSpec
lookup (whose interpolation error exceeds the differences). Comparing the engines' own
thermodynamic saturation would be the real test. Their differences in pCO₂ show up later, in how fast CO₂ re-enters.

**Ca²⁺ tracking matters more than the choice of engine.** With Ca²⁺ tracked, precipitation draws
it down, Ω falls faster and precipitation stops sooner, so more TA remains (last column of the
table). The same kinetic parameters therefore give different results in an alkalinity-only model:
parameters fitted with Ca²⁺ tracked don't transfer. (An ALK-only model fitted on its own would match
day-1 TA too; that comparison is left for later.)

The tank row repeats section 9: TA matches, pH, DIC and Ω don't, in every engine.
""")

# ---------------------------------------------------------------- 11
md(r"""
## 12. Summary

**What the model reproduces.**
- The paper's carbonate chemistry (Ω to within 1% before precipitation for pH = 9.3–9.9).
- The pH recovery of the aquaria without precipitation, and the DIC and pH of the tanks without
  precipitation once respiration and the measured TA are included (section 3).
- A nucleation threshold can be chosen that separates the aquaria that precipitated from those that
  didn't (a consistency check: the threshold is set from those outcomes), though not how much
  precipitated at pH = 9.9.
- With aragonite alone, TA in the precipitating aquaria after a day, and with gas exchange option C
  also their pH and DIC (section 7).
- The pH = 10.3 tank's TA, but **not its pH, DIC or Ω** (section 9).

**Largest uncertainties.**
1. **Growth kinetics.** $n_p$ can't be determined from these data: $k_p$, $n_p$ and particle
   loss trade off (section 8), so $n_p$ is fixed at 2. $k_p$ also trades off with the assumed seeds.
   Pinning $n_p$ needs samples during the first hours of precipitation.
2. **Nucleation.** The threshold is bounded by the outcomes (section 6), not pinned, and a
   deterministic threshold can't reproduce the late, partial onset in the pH = 9.9 aquarium.
3. **CO₂ uptake while precipitating.** The aquaria without precipitation give $k_w$ 37.9 cm/h at
   the measured room CO₂ (A), or 31.3 cm/h at a fitted 477 ppm (B); the precipitating ones behave
   as if it were about 16 cm/h (C), while the tank needs more CO₂ than either supplies. The choice of
   room CO₂ matters much less than $k_w$ (section 7).
4. **Brucite and the tank's carbon.** Brucite formed during dosing and then removed fits the tank's
   pH and DIC far better than the main model (section 10), but that test also adds a tank loss rate;
   enhanced CO₂ uptake at high pH is the untested alternative. Brucite is left out of the main
   model.
5. **Reported end-of-run Ω and DIC** rest on electrode pH in particle-laden water.
6. **The chemistry engine** matters least for precipitation (Ω agrees to 0.5% near the peak) but
   changes pCO₂ by 5–10%.

**Next.**
- A control: the main model with a fitted tank loss and no brucite; then brucite removal against
  enhanced CO₂ uptake (computed from pH, temperature and $k_w$), scored on the tank's daily pH.
- The nucleation window with the paper's classification of pH = 9.9 (not precipitated).
- A continuous nucleation rate J(Ω) and repeated nucleation (here particles nucleate once, in a fixed
  number); aragonite onset on brucite particles; nucleation in the dosing plume.
- Settling ($\lambda = v_s(r)/h$) in place of the free particle-loss rate.
- Not represented: amorphous CaCO₃ or calcite, Mg²⁺ inhibition of growth, redissolution of removed
  solid, temperature dependence of growth.
- Kinetics fitted for an ALK-only model, to compare with the Ca²⁺-tracked fit.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1])
