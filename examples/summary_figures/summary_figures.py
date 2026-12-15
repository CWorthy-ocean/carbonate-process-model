"""Summary figures for the work to date.

1. backends_oae_range: pH, pCO2 and aragonite omega across NaOH-dosed
   alkalinity, every backend, and their differences against PyCO2SYS's
   constant-uncertainty band.
2. model_spread_vs_uncertainty: where the spread between backends exceeds
   the constants' uncertainty, over temperature x alkalinity.
3. magnesium_sensitivity: what ALK-only chemistry misses when Mg2+ changes.
4. precipitation_ceilings: the ALK left once aragonite or brucite has
   precipitated to omega = 1 (the long-time limit of kinetic runs).
5. brucite_threshold: how much NaOH alkalinity can be added before brucite
   saturates, against temperature.
6. reagent_identity: Ca(OH)2 and Mg(OH)2 against NaOH at the same added ALK.
7. marbl_like_error_by_reagent: every engine tracking the dosed cations,
   against KeiCO2Python on ALK alone (the MARBL-like model); 7b
   (alk_only_error_same_engine) is the same comparison within each engine.
8. dose_budget_by_reagent: the ALK addable before aragonite omega 10 or
   brucite saturation, with the cations tracked and ALK-only.

Run `python examples/summary_figures/summary_figures.py` (add `--recompute` to redo the
solves); data are cached under examples/summary_figures/figures/data/, figures written to
examples/summary_figures/figures/ as PNG and PDF. PHREEQC and Pytzer make the first run take a
few minutes.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from carbonate_process_model.kinetics import precipitate_to_omega
from carbonate_process_model.chemistry.base import RHO_SW, reagent_changes, seawater_mol_kg
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.chemistry.phreeqc_backend import PhreeqcSolver
from carbonate_process_model.chemistry.pyco2sys_backend import OEDG18, PyCO2SYSSolver
from carbonate_process_model.chemistry.pytzer_backend import PytzerSolver

OUT = Path(__file__).parent / "figures"
DATA = OUT / "data"

# Starting water: S35, 20 degC, DIC 2000 and ALK 2300 umol/kg; closed system.
SAL, TEMP, DIC0, ALK0 = 35.0, 20.0, 2000.0, 2300.0
ADDED = np.linspace(0.0, 2000.0, 21)  # umol/kg ALK added

# Categorical order from the reference palette (blue, orange, aqua, yellow);
# colour follows the backend in every figure.
BACKENDS = {
    "KeiCO2Python": ("#2a78d6", KeiCO2PythonSolver),
    "PyCO2SYS": ("#eb6834", PyCO2SYSSolver),
    "PHREEQC": ("#1baf7a", PhreeqcSolver),
    "Pytzer": ("#eda100", PytzerSolver),
}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2.0, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})


def water(alk=ALK0, temp=TEMP, dic=DIC0):
    return dict(dic=dic * RHO_SW, alk=alk * RHO_SW, temp=temp, sal=SAL)


def cached(name, compute, recompute):
    path = DATA / f"{name}.csv"
    if path.exists() and not recompute:
        return pd.read_csv(path)
    df = compute()
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}.png/.pdf")


# 1 ---------------------------------------------------------------------------

def compute_oae_range():
    rows = []
    for name, (_, make) in BACKENDS.items():
        solver = PyCO2SYSSolver(uncertainty_from=OEDG18) if name == "PyCO2SYS" else make()
        for added in ADDED:
            s = solver.dose(**water(), reagent="NaOH", moles_per_kg=added * 1e-6)
            u = s.uncertainty or {}
            rows.append(dict(
                backend=name, added=added, ph=s.ph, pco2=s.pco2surf, omega_ar=s.omega_aragonite,
                omega_bru=s.omega_brucite, u_ph=u.get("ph"), u_pco2=u.get("pco2surf"),
                u_omega_ar=u.get("omega_aragonite"),
            ))
    return pd.DataFrame(rows)


def figure_oae_range(df):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), constrained_layout=True, sharex=True)
    ref = df[df.backend == "PyCO2SYS"].set_index("added")
    panels = [  # column, uncertainty column, title, difference as % (else absolute)
        ("ph", "u_ph", "pH (total scale)", False),
        ("pco2", "u_pco2", "pCO$_2$ (µatm)", True),
        ("omega_ar", "u_omega_ar", "Ω aragonite", True),
    ]
    for j, (col, ucol, title, relative) in enumerate(panels):
        top, bottom = axes[0, j], axes[1, j]
        scale = 100 / ref[col] if relative else 1.0
        band = ref[ucol] * scale
        bottom.fill_between(ref.index, -band, band, color=GRID, lw=0, label="PyCO2SYS ±1σ (constants)")
        bottom.axhline(0.0, color=INK_2, lw=1)
        for name, (color, _) in BACKENDS.items():
            d = df[df.backend == name].set_index("added")
            top.plot(d.index, d[col], color=color, label=name)
            if name != "PyCO2SYS":
                bottom.plot(d.index, (d[col] - ref[col]) * scale, color=color, label=name)
        top.set_title(title)
        bottom.set_title("difference from PyCO2SYS" + (" (%)" if relative else ""))
        bottom.set_xlabel("ALK added as NaOH (µmol/kg)")
    for ax in axes[0, 1:]:
        ax.set_yscale("log")
    axes[0, 0].legend(loc="upper left")
    axes[1, 0].legend(loc="lower left", fontsize=8.5)
    fig.suptitle(
        "Four chemistry engines across the OAE range: pH and Ω aragonite agree to about the uncertainty of the "
        "equilibrium constants; pCO2 differs between the empirical and Pitzer engines\n"
        "(S 35, 20 °C, DIC 2000, starting ALK 2300 µmol/kg; closed system)",
        x=0.01, ha="left", fontsize=11, color=INK,
    )
    save(fig, "1_backends_oae_range")


# 2 ---------------------------------------------------------------------------

TEMPS = np.arange(0.0, 36.0, 5.0)
ALKS = np.arange(2300.0, 4400.0, 250.0)


def compute_spread():
    solvers = {name: make() for name, (_, make) in BACKENDS.items()}
    with_u = PyCO2SYSSolver(uncertainty_from=OEDG18)
    rows = []
    for temp, alk in itertools.product(TEMPS, ALKS):
        w = water(alk=alk, temp=temp)
        states = {name: s.co2calc(**w) for name, s in solvers.items()}
        u = with_u.co2calc(**w).uncertainty
        ph = [s.ph for s in states.values()]
        om = [s.omega_aragonite for s in states.values()]
        rows.append(dict(
            temp=temp, alk=alk, ph_spread=max(ph) - min(ph), u_ph=u["ph"],
            omega_spread=max(om) - min(om), u_omega=u["omega_aragonite"],
            **{f"ph_{n}": s.ph for n, s in states.items()},
        ))
    return pd.DataFrame(rows)


def figure_spread(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for ax, (spread, u, label) in zip(axes, [("ph_spread", "u_ph", "pH"), ("omega_spread", "u_omega", "Ω aragonite")]):
        ratio = (df[spread] / df[u]).to_numpy().reshape(len(TEMPS), len(ALKS))
        mesh = ax.pcolormesh(ALKS, TEMPS, ratio, cmap="Blues", vmin=0, vmax=max(3.0, np.nanmax(ratio)), shading="nearest")
        cs = ax.contour(ALKS, TEMPS, ratio, levels=[1.0, 2.0], colors=[INK_2], linewidths=[1.2], linestyles=["--", "-"])
        ax.clabel(cs, fmt={1.0: "1σ", 2.0: "2σ"}, fontsize=8.5)
        ax.set_xlabel("ALK (µmol/kg), DIC 2000")
        ax.set_ylabel("Temperature (°C)")
        ax.set_title(f"{label}: spread between backends ÷ 1σ from the constants")
        ax.grid(False)
        fig.colorbar(mesh, ax=ax, label="spread / σ", shrink=0.9)
    fig.suptitle(
        "Where the choice of chemistry model matters more than the uncertainty in its constants "
        "(KeiCO2Python, PyCO2SYS, PHREEQC, Pytzer)",
        x=0.01, ha="left", fontsize=11, color=INK,
    )
    save(fig, "2_model_spread_vs_uncertainty")


# 3 ---------------------------------------------------------------------------

MG_FACTORS = np.linspace(0.5, 1.5, 11)


def compute_magnesium():
    mg0 = seawater_mol_kg(SAL)["Mg"]
    rows = []
    for name, (_, make) in BACKENDS.items():
        solver = make()
        for alk, factor in itertools.product((2300.0, 3600.0), MG_FACTORS):
            s = solver.co2calc(**water(alk=alk), mg=mg0 * factor)
            rows.append(dict(backend=name, alk=alk, mg_factor=factor, ph=s.ph,
                             omega_ar=s.omega_aragonite, omega_bru=s.omega_brucite))
    return pd.DataFrame(rows)


def figure_magnesium(df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    d = df[df.alk == 3600.0]
    for name, (color, _) in BACKENDS.items():
        b = d[d.backend == name].sort_values("mg_factor")
        ref = b[np.isclose(b.mg_factor, 1.0)].iloc[0]
        x = b.mg_factor.to_numpy()
        axes[0].plot(x, b.ph - ref.ph, color=color, label=name)
        axes[1].plot(x, 100 * (b.omega_ar / ref.omega_ar - 1), color=color, label=name)
        axes[2].plot(x, b.omega_bru, color=color, label=name)
    axes[0].set_title("Change in pH")
    axes[1].set_title("Change in Ω aragonite (%)")
    axes[2].set_title("Ω brucite")
    axes[2].axhline(1.0, color=INK_2, lw=1, ls="--")
    for ax in axes:
        ax.set_xlabel("Mg$^{2+}$ ÷ seawater Mg$^{2+}$")
        ax.axvline(1.0, color=GRID, lw=1)
    axes[0].legend(loc="lower left")
    fig.suptitle(
        "What ALK-only chemistry can't see: the same ALK and DIC (3600 / 2000 µmol/kg) with Mg$^{2+}$ changed. "
        "Ion pairing in the Pitzer models moves pH and Ω; the empirical models only scale Ω brucite.",
        x=0.01, ha="left", fontsize=10.5, color=INK, wrap=True,
    )
    save(fig, "3_magnesium_sensitivity")


# 4 ---------------------------------------------------------------------------

def compute_ceilings():
    """ALK left after instant precipitation of the NaOH-dosed water: aragonite
    back to the undosed water's own omega (removing only the dose's
    supersaturation) and to omega = 1 (the extreme); brucite to omega = 1
    (seawater starts far below brucite saturation)."""
    rows = []
    for name, (_, make) in BACKENDS.items():
        solver = make()
        pre_dose = solver.co2calc(**water()).omega_aragonite
        targets = (("Aragonite", "pre-dose Ω", pre_dose), ("Aragonite", "Ω = 1", 1.0), ("Brucite", "Ω = 1", 1.0))
        for added in ADDED[::2]:
            dosed = solver.dose(**water(), reagent="NaOH", moles_per_kg=added * 1e-6)
            dosed_water = dict(dic=dosed.dic, alk=dosed.alk, temp=TEMP, sal=SAL,
                               ca=dosed.ca / (1e6 * RHO_SW), mg=dosed.mg / (1e6 * RHO_SW))
            for mineral, target_name, target in targets:
                moles, state = precipitate_to_omega(solver, mineral, target, **dosed_water)
                rows.append(dict(backend=name, added=added, mineral=mineral, target=target_name,
                                 alk_dosed=dosed.alk / RHO_SW, alk_after=state.alk / RHO_SW,
                                 removed=moles * 1e6))
    return pd.DataFrame(rows)


def figure_ceilings(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True, sharey=True)
    for ax, mineral in zip(axes, ("Brucite", "Aragonite")):
        d = df[df.mineral == mineral]
        ax.plot([ALK0, ALK0 + ADDED[-1]], [ALK0, ALK0 + ADDED[-1]], color=INK_2, lw=1, ls=":")
        ax.annotate("no precipitation", (ALK0 + 1500, ALK0 + 1500), xytext=(-8, 6), textcoords="offset points",
                    rotation=33, fontsize=8.5, color=INK_2, ha="right")
        ax.axhline(ALK0, color=GRID, lw=1)
        for name, (color, _) in BACKENDS.items():
            b = d[d.backend == name]
            ceiling = b[b.target != "Ω = 1"] if mineral == "Aragonite" else b
            ax.plot(ceiling.alk_dosed, ceiling.alk_after, color=color, marker="o", ms=4, label=name)
            if mineral == "Aragonite":
                extreme = b[b.target == "Ω = 1"]
                ax.plot(extreme.alk_dosed, extreme.alk_after, color=color, lw=1, ls="--")
        ax.set_xlabel("ALK after the NaOH dose (µmol/kg)")
        ax.set_title("Brucite back to Ω = 1" if mineral == "Brucite" else "Aragonite back to its pre-dose Ω")
    axes[0].set_ylabel("ALK left (µmol/kg)")
    axes[0].legend(loc="upper left")
    axes[1].annotate("starting ALK", (ALK0, ALK0), xytext=(4, -12), textcoords="offset points", fontsize=8.5, color=INK_2)
    axes[1].annotate("dashed: to Ω = 1, the extreme\n(also strips natural alkalinity)", (0.98, 0.55),
                     xycoords="axes fraction", ha="right", fontsize=8.5, color=INK_2)
    fig.suptitle(
        "Long-time limits: how much added alkalinity survives if the dose's supersaturation precipitates out "
        "(S 35, 20 °C, DIC 2000, starting ALK 2300 µmol/kg)",
        x=0.01, ha="left", fontsize=11, color=INK,
    )
    save(fig, "4_precipitation_ceilings")


# 5 ---------------------------------------------------------------------------

THRESHOLD_TEMPS = np.arange(0.0, 36.0, 5.0)


def compute_brucite_threshold():
    rows = []
    for name, (_, make) in BACKENDS.items():
        solver = make()
        for temp in THRESHOLD_TEMPS:
            def excess(added):
                return solver.dose(**water(temp=temp), reagent="NaOH", moles_per_kg=added * 1e-6).omega_brucite - 1.0

            added = brentq(excess, 0.0, 4000.0, xtol=0.5)
            omega_ar = solver.dose(**water(temp=temp), reagent="NaOH", moles_per_kg=added * 1e-6).omega_aragonite
            rows.append(dict(backend=name, temp=temp, added=added, omega_ar=omega_ar))
    return pd.DataFrame(rows)


def figure_brucite_threshold(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for name, (color, _) in BACKENDS.items():
        d = df[df.backend == name]
        axes[0].plot(d.temp, d.added, color=color, marker="o", ms=4, label=name)
        axes[1].plot(d.temp, d.omega_ar, color=color, marker="o", ms=4, label=name)
    axes[0].set_title("NaOH alkalinity addable before brucite saturates")
    axes[0].set_ylabel("ALK added (µmol/kg)")
    axes[1].set_title("Ω aragonite at that point")
    for ax in axes:
        ax.set_xlabel("Temperature (°C)")
    axes[0].legend(loc="upper left")
    fig.suptitle(
        "A temperature-dependent ceiling for NaOH dosing: colder water takes more alkalinity before "
        "brucite saturates, and is more supersaturated in aragonite when it does\n"
        "(S 35, DIC 2000, starting ALK 2300 µmol/kg; brucite Ω from the Ksp* calibrated to PHREEQC)",
        x=0.01, ha="left", fontsize=11, color=INK,
    )
    save(fig, "5_brucite_threshold")


# 6 ---------------------------------------------------------------------------

# Moles of reagent per mole of ALK added.
REAGENTS = {"NaOH": 1.0, "Ca(OH)2": 0.5, "Mg(OH)2": 0.5}


def compute_reagents():
    rows = []
    for name, (_, make) in BACKENDS.items():
        solver = make()
        for reagent, per_alk in REAGENTS.items():
            for added in ADDED:
                s = solver.dose(**water(), reagent=reagent, moles_per_kg=added * per_alk * 1e-6)
                rows.append(dict(backend=name, reagent=reagent, added=added, ph=s.ph,
                                 omega_ar=s.omega_aragonite, omega_bru=s.omega_brucite))
    return pd.DataFrame(rows)


def figure_reagents(df):
    """Each reagent against NaOH at the same added ALK: what the dosed
    cation itself does, beyond the alkalinity."""
    quantities = [("ph", "pH", False), ("omega_ar", "Ω aragonite", True), ("omega_bru", "Ω brucite", True)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), constrained_layout=True, sharex=True)
    for i, reagent in enumerate(("Ca(OH)2", "Mg(OH)2")):
        for j, (col, label, relative) in enumerate(quantities):
            ax = axes[i, j]
            ax.axhline(0.0, color=INK_2, lw=1)
            for name, (color, _) in BACKENDS.items():
                naoh = df[(df.backend == name) & (df.reagent == "NaOH")].set_index("added")[col]
                dosed = df[(df.backend == name) & (df.reagent == reagent)].set_index("added")[col]
                diff = 100 * (dosed / naoh - 1) if relative else dosed - naoh
                ax.plot(diff.index, diff, color=color, label=name)
            ax.set_title(f"{reagent}: {label}" + (" (% vs NaOH)" if relative else " (vs NaOH)"))
        for ax in axes[1]:
            ax.set_xlabel("ALK added (µmol/kg)")
    axes[0, 0].legend(loc="lower left")
    fig.suptitle(
        "Same alkalinity, different reagent: the dosed Ca$^{2+}$ or Mg$^{2+}$ changes saturation beyond what "
        "the alkalinity does, and only the Pitzer models (PHREEQC, Pytzer) also see its effect on pH\n"
        "(S 35, 20 °C, DIC 2000, starting ALK 2300 µmol/kg; each reagent compared with NaOH at equal ALK added)",
        x=0.01, ha="left", fontsize=11, color=INK,
    )
    save(fig, "6_reagent_identity")


# 7, 7b, 8 --------------------------------------------------------------------
# The ALK-only question by reagent: each engine's cation-tracking dose against
# its own ALK-only state (the same ALK, DIC and silicate, background Ca2+/Mg2+:
# what a MARBL-like model carries).

# Reagent -> (base.REAGENTS name, eq ALK per mole).
REAGENT_EQ = {
    "NaOH": ("NaOH", 1.0), "Lime, Ca(OH)$_2$": ("Ca(OH)2", 2.0),
    "Brucite, Mg(OH)$_2$": ("Mg(OH)2", 2.0), "Forsterite, Mg$_2$SiO$_4$": ("Forsterite", 4.0),
}
ALK_ONLY_DOSES = np.linspace(0.0, 3000.0, 16)  # umol/kg ALK-equivalent


def tracked_and_alk_only(solver, reagent, dose, temp=TEMP):
    """(cation-tracking dose, ALK-only state at the same ALK, DIC and silicate)."""
    name, eq = REAGENT_EQ[reagent]
    moles = dose / eq * 1e-6
    tracked = solver.dose(**water(temp=temp), reagent=name, moles_per_kg=moles)
    sio3 = reagent_changes(name, moles)["Si"] * 1e6 * RHO_SW
    alk_only = solver.co2calc(dic=tracked.dic, alk=tracked.alk, temp=temp, sal=SAL, sio3=sio3)
    return tracked, alk_only


def compute_alk_only():
    rows = []
    for name, (_, make) in BACKENDS.items():
        solver = make()
        for reagent, dose in itertools.product(REAGENT_EQ, ALK_ONLY_DOSES):
            try:
                tracked, alk_only = tracked_and_alk_only(solver, reagent, dose)
            except ValueError:  # Pytzer: no silica
                continue
            rows.append(dict(
                backend=name, reagent=reagent, dose=dose,
                ph=alk_only.ph - tracked.ph,
                omega_ar=100 * (alk_only.omega_aragonite / tracked.omega_aragonite - 1),
                omega_bru=100 * (alk_only.omega_brucite / tracked.omega_brucite - 1),
            ))
    return pd.DataFrame(rows)


def figure_alk_only(df):
    quantities = [
        ("ph", "pH error\n(ALK-only − tracked)"),
        ("omega_ar", "Ω aragonite error\n(% of tracked)"),
        ("omega_bru", "Ω brucite error\n(% of tracked)"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(15, 8.6), constrained_layout=True, sharex=True, sharey="row")
    for j, reagent in enumerate(REAGENT_EQ):
        axes[0, j].set_title(reagent)
        for i, (col, label) in enumerate(quantities):
            ax = axes[i, j]
            ax.axhline(0.0, color=INK_2, lw=1)
            for name, (color, _) in BACKENDS.items():
                d = df[(df.backend == name) & (df.reagent == reagent)]
                if len(d):
                    ax.plot(d.dose, d[col], color=color, label=name)
            if j == 0:
                ax.set_ylabel(label)
        axes[2, j].set_xlabel("ALK added (µmol/kg-eq)")
    axes[0, 3].annotate("Pytzer: no silica", (0.03, 0.06), xycoords="axes fraction", fontsize=8.5, color=INK_2)
    axes[0, 0].legend(loc="upper left")
    fig.text(
        0.01, -0.02,
        "KeiCO2Python and PyCO2SYS use Ca$^{2+}$/Mg$^{2+}$ only in Ω's numerator (their pH error is zero by "
        "construction); PHREEQC and Pytzer also include ion pairing. Negative: the ALK-only model underestimates.",
        fontsize=9, color=INK_2,
    )
    fig.suptitle(
        "Does tracking alkalinity alone suffice? Each engine's ALK-only (MARBL-like) state against its own "
        "state with the dosed cations tracked (same ALK, DIC, silicate)\n"
        "pH: yes, within 0.006 in every engine. Ω of the mineral whose cation is dosed: no (lime: aragonite "
        "-13%; brucite, forsterite: brucite -3%) (S 35, 20 °C, DIC 2000, starting ALK 2300 µmol/kg)",
        x=0.01, ha="left", fontsize=11, color=INK,
    )
    save(fig, "7b_alk_only_error_same_engine")


def compute_marbl_error():
    """Every engine tracking the dosed cations, minus KeiCO2Python on ALK alone
    (the MARBL-like model), plus PyCO2SYS's constant uncertainty there."""
    marbl_solver = KeiCO2PythonSolver()
    references = {name: make() for name, (_, make) in BACKENDS.items()}
    with_u = PyCO2SYSSolver(uncertainty_from=OEDG18)
    rows = []
    for reagent, dose in itertools.product(REAGENT_EQ, ALK_ONLY_DOSES):
        name, eq = REAGENT_EQ[reagent]
        moles = dose / eq * 1e-6
        _, marbl = tracked_and_alk_only(marbl_solver, reagent, dose)
        u = with_u.dose(**water(), reagent=name, moles_per_kg=moles)
        for ref_name, solver in references.items():
            try:
                ref = solver.dose(**water(), reagent=name, moles_per_kg=moles)
            except ValueError:  # Pytzer: no silica
                continue
            rows.append(dict(
                reference=ref_name, reagent=reagent, dose=dose,
                ph=ref.ph - marbl.ph,
                omega_ar=100 * (ref.omega_aragonite / marbl.omega_aragonite - 1),
                omega_bru=100 * (ref.omega_brucite / marbl.omega_brucite - 1),
                u_ph=u.uncertainty["ph"],
                u_omega_ar=100 * u.uncertainty["omega_aragonite"] / u.omega_aragonite,
            ))
    return pd.DataFrame(rows)


def figure_marbl_error(df):
    quantities = [
        ("ph", "u_ph", "pH difference\n(engine − MARBL-like)"),
        ("omega_ar", "u_omega_ar", "Ω aragonite difference\n(% of MARBL-like)"),
        ("omega_bru", None, "Ω brucite difference\n(% of MARBL-like)"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(15, 8.6), constrained_layout=True, sharex=True, sharey="row")
    for j, reagent in enumerate(REAGENT_EQ):
        axes[0, j].set_title(reagent)
        for i, (col, ucol, label) in enumerate(quantities):
            ax = axes[i, j]
            if ucol:
                band = df[(df.reagent == reagent) & (df.reference == "PyCO2SYS")]
                ax.fill_between(band.dose, -band[ucol], band[ucol], color=GRID, lw=0,
                                label="±1σ, equilibrium constants (PyCO2SYS)")
            ax.axhline(0.0, color=INK_2, lw=1)
            for name, (color, _) in BACKENDS.items():
                d = df[(df.reference == name) & (df.reagent == reagent)]
                if len(d):
                    line_label = "KeiCO2Python + dosed Ca/Mg" if name == "KeiCO2Python" else name
                    ax.plot(d.dose, d[col], color=color, label=line_label)
            if j == 0:
                ax.set_ylabel(label)
        axes[2, j].set_xlabel("ALK added (µmol/kg-eq)")
    axes[0, 3].annotate("Pytzer: no silica", (0.03, 0.06), xycoords="axes fraction", fontsize=8.5, color=INK_2)
    axes[1, 1].legend(loc="upper left", fontsize=8.5)
    fig.text(
        0.01, -0.07,
        "MARBL-like: KeiCO2Python with ALK, DIC and silicate only (background Ca$^{2+}$/Mg$^{2+}$). Each line: an "
        "engine dosing the reagent with its cations tracked.\n\"KeiCO2Python + dosed Ca/Mg\": the MARBL-like engine "
        "with the dosed cations added, i.e. the cation effect alone.\n"
        "Positive: the engine gives a higher value than the MARBL-like model. The NaOH column is each engine's "
        "baseline offset.",
        fontsize=9, color=INK_2,
    )
    fig.suptitle(
        "How each engine compares with a MARBL-like (ALK-only) model, by reagent: engine with the dosed cations "
        "tracked, minus KeiCO2Python on ALK alone\n"
        "(S 35, 20 °C, DIC 2000, starting ALK 2300 µmol/kg)",
        x=0.01, ha="left", fontsize=11, color=INK,
    )
    save(fig, "7_marbl_like_error_by_reagent")


# Thresholds for "precipitation risk": aragonite omega (a common OAE
# operating limit) and brucite saturation.
BUDGET_THRESHOLDS = {"omega_aragonite": 10.0, "omega_brucite": 1.0}


def compute_budget():
    rows = []
    for name, (_, make) in BACKENDS.items():
        solver = make()
        for reagent, (field, threshold) in itertools.product(REAGENT_EQ, BUDGET_THRESHOLDS.items()):
            for mode in ("tracked", "alk_only"):
                def excess(dose):
                    states = tracked_and_alk_only(solver, reagent, dose)
                    return getattr(states[mode == "alk_only"], field) - threshold

                try:
                    budget = brentq(excess, 0.0, 4000.0, xtol=1.0)
                except (ValueError, RuntimeError):  # no silica, or no crossing below 4000
                    budget = np.nan
                rows.append(dict(backend=name, reagent=reagent, field=field, mode=mode, budget=budget))
    return pd.DataFrame(rows)


def figure_budget(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    titles = {"omega_aragonite": "ALK addable before Ω aragonite = 10",
              "omega_brucite": "ALK addable before brucite saturates"}
    x = np.arange(len(REAGENT_EQ))
    offsets = np.linspace(-0.27, 0.27, len(BACKENDS))
    for ax, field in zip(axes, BUDGET_THRESHOLDS):
        for offset, (name, (color, _)) in zip(offsets, BACKENDS.items()):
            d = df[(df.backend == name) & (df.field == field)].set_index(["reagent", "mode"]).budget
            tracked = [d.get((r, "tracked"), np.nan) for r in REAGENT_EQ]
            alk_only = [d.get((r, "alk_only"), np.nan) for r in REAGENT_EQ]
            for xi, t, a in zip(x + offset, tracked, alk_only):
                ax.plot([xi, xi], [t, a], color=color, lw=1.5)
            ax.plot(x + offset, tracked, "o", ms=8, color=color, label=f"{name}, cations tracked")
            ax.plot(x + offset, alk_only, "o", ms=8, mfc=SURFACE, mec=color, mew=2, label=f"{name}, ALK only")
        ax.set_xticks(x, [r.replace(", ", "\n") for r in REAGENT_EQ])
        ax.set_title(titles[field])
        ax.set_ylabel("ALK added (µmol/kg-eq)")
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center", fontsize=8.5)
    fig.suptitle(
        "The dosing budget an ALK-only model would allow (open) against the one it has when the reagent's "
        "cations are tracked (filled)\n(S 35, 20 °C, DIC 2000, starting ALK 2300 µmol/kg)",
        x=0.01, ha="left", fontsize=11, color=INK,
    )
    save(fig, "8_dose_budget_by_reagent")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recompute", action="store_true", help="redo the solves instead of using cached data")
    recompute = parser.parse_args().recompute
    figure_oae_range(cached("oae_range", compute_oae_range, recompute))
    figure_spread(cached("spread", compute_spread, recompute))
    figure_magnesium(cached("magnesium", compute_magnesium, recompute))
    figure_ceilings(cached("ceilings_by_target", compute_ceilings, recompute))
    figure_brucite_threshold(cached("brucite_threshold", compute_brucite_threshold, recompute))
    figure_reagents(cached("reagents_all", compute_reagents, recompute))
    figure_alk_only(cached("alk_only_with_silicate", compute_alk_only, recompute))
    figure_marbl_error(cached("marbl_difference", compute_marbl_error, recompute))
    figure_budget(cached("budget_with_silicate", compute_budget, recompute))


if __name__ == "__main__":
    main()
