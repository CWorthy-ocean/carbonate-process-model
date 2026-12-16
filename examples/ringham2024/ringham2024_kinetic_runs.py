"""Precipitation runs of the Ringham et al. (2024) experiments that precipitated (the pH = 9.9-10.3
aquaria and the pH = 10.3 tank) with each chemistry engine, Ca2+ tracked and ALK-only. Slow engines
take minutes to hours, so ringham2024_precipitation_demo.ipynb loads saved results
(`examples/ringham2024/data/cache/`, one file per engine and experiment) unless asked to recompute.

Parameters are those fitted in ringham2024_precipitation_demo.ipynb, rounded. PHREEQC and
MarChemSpec use hourly steps: the kinetics are integrated adaptively within each step, so this
changes when results are recorded, not the results.

    python examples/ringham2024/ringham2024_kinetic_runs.py ENGINE [ENGINE ...] [--experiment NAME ...] [--option A|B|C]

--option picks the aquaria's gas exchange and the aragonite growth fitted with it
(ringham2024_refit.py --mode growth, cache/growth_by_option.json): A, room CO2 421 ppm (measured) and
k_w fitted to the aquaria without precipitation; B, room CO2 and k_w both fitted to them; C, k_w fitted
with the growth to the precipitating aquaria. The tank keeps its own gas exchange and growth.

"marchemspec_lookup" interpolates in a MarChemSpec table (ringham2024_lookup), one for the aquaria
and one for the tank, built in parallel on first use: a direct 12-day tank run would need ~24 h of
solves.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

import ringham2024_data as rd
import ringham2024_lookup as lookup
from carbonate_process_model.comparison import default_backends
from carbonate_process_model.kinetics import mineral_kinetics
from carbonate_process_model.box import CarbonateBoxModel, Dose
from carbonate_process_model.chemistry.base import RHO_SW


CACHE = Path(__file__).parent / "data" / "cache"
CM_PER_H = 0.01 / 3600.0  # 1 cm/h in m/s
ENGINES = ("kei_co2_python", "pyco2sys", "pytzer", "phreeqc", "marchemspec", "marchemspec_lookup")
SLOW_ENGINES = ("phreeqc", "marchemspec")

# Threshold nucleation and growth, tuned here to the Ringham data (sections 7-8); dissolution off (omega stays
# above 1). The package's default aragonite (data/rate_parameters.csv) is these values: if a refit changes them,
# change them there too. Written out so that the cached runs stay reproducible whatever the package's default.
ARAGONITE = dict(omega_c=29.0, steepness=1000.0, tau_ref=3600.0, n_seed=1e10, r_seed=1e-7, roughness=1.0,
                 k_p25=4.93e-9, n_p=2.0, e_p=0.0, k_a25=0.0, e_a=0.0, acid_order=0.5, k_n25=0.0, e_n=0.0)
AQUARIUM_LOSS = 4.62  # per day, fitted to the aquaria with n_p = 2 (notebook section 8); the tank needs none


def _aquarium(target, days, ta0, dic0, dose):
    # Bubbled aquarium dosed at time 0: the paper's room CO2 (421 ppm) and k_w fitted to it.
    return dict(label=f"aquarium, pH = {target}", setup="aquarium", table="aquaria", depth=0.15, k_w=37.9, loss=AQUARIUM_LOSS, dt=900.0,
                run=dict(days=days, dic0=dic0, alk=ta0, temp=18.0, sal=31.0, atm_co2=421.0, doses=[Dose(0, "NaOH", dose * 1e-6)]))


EXPERIMENTS = {
    "aquarium_9.9": _aquarium("9.9", 2, 2531.9, 2289.0, 2216),  # start: first sample
    "aquarium": _aquarium("10.0", 1, 2531.0, 2287.0, 2276),  # starts: Table S2
    "aquarium_10.1": _aquarium("10.1", 1, 2531.0, 2287.0, 2504),
    "aquarium_10.2": _aquarium("10.2", 1, 2531.0, 2287.0, 2796),
    "aquarium_10.3": _aquarium("10.3", 16, 2250.0, 2067.0, 3829),
    # pH = 10.3 tank: the still-tank k_w (the pH = 8.7 tank, fitted with respiration and measured TA) and
    # respiration fitted to its own control at that k_w (notebook sections 3 and 9); no particle loss.
    "tank": dict(
        label="tank, pH = 10.3", setup="tank", table="tank", depth=1.34, k_w=5.97, loss=0.0, dt=3600.0,
        run=dict(days=12, dic0=1938.3, alk=2024.8, temp=20.4, sal=28.4, atm_co2=418.0,
                 doses=[Dose(0, "NaOH", 3305e-6, duration_hours=6),
                        Dose(0, "respiration", 0.0, duration_hours=12 * 24, alk_equiv=0.0, dic_equiv=18.33 * 12 * RHO_SW)])),
}
TABLE_GRIDS = {  # MarChemSpec lookup grids: TA and DIC (µmol/kg), total Ca2+ (mol/kg)
    "tank": lookup.GRID,
    "aquaria": dict(alk=np.linspace(1000.0, 6300.0, 80), dic=np.geomspace(20.0, 4200.0, 64), ca=np.linspace(6.6e-3, 9.3e-3, 6)),
}


def option(name: str) -> dict:
    """Gas exchange and aragonite growth of option A, B or C: k_w (cm/h), room_co2 (ppm), k_p25, loss (/day)."""
    return json.loads((CACHE / "growth_by_option.json").read_text())[name]


def minerals_for(setup: str, option_name: str = "A") -> list:
    """Aragonite (n_p = 2): the option's fitted k_p25 and loss in an aquarium; the tank uses A's k_p25 and no loss."""
    if setup == "aquarium" and option_name != "A":
        o = option(option_name)
        return [mineral_kinetics("Aragonite", **{**ARAGONITE, "k_p25": o["k_p25"]}, loss=o["loss"])]
    return [mineral_kinetics("Aragonite", **ARAGONITE, loss=AQUARIUM_LOSS if setup == "aquarium" else 0.0)]


def refit_minerals(path: Path, setup: str) -> list:
    """Brucite and aragonite from a ringham2024_refit.py result file (notebook section 10's sensitivity tests)."""
    return refit_minerals_from(json.loads(path.read_text()), setup)


def refit_minerals_from(fit: dict, setup: str) -> list:
    """Brucite and aragonite from a loaded ringham2024_refit.py result."""
    p = fit["params"]
    loss = math.exp(p["log_loss_aquaria"] if setup == "aquarium" else p["log_loss_tank"])
    aragonite = mineral_kinetics("Aragonite", **{**ARAGONITE, "omega_c": p["omega_c_aragonite"],
                                                 "k_p25": math.exp(p["log_kp_aragonite"]), "n_p": p["n_p"]}, loss=loss)
    brucite = mineral_kinetics("Brucite", omega_c=p["omega_c_brucite"], steepness=1000.0, tau_ref=600.0, n_seed=1e10,
                               r_seed=1e-7, k_p25=math.exp(p["log_kp_brucite"]), e_p=0.0, roughness=1.0,
                               loss=loss if p.get("log_loss_brucite") is None else math.exp(p["log_loss_brucite"]),
                               solubility_factor=math.exp(p.get("log_ksp_brucite", 0.0)))  # fresh precipitate's f
    return [brucite, aragonite]


def gas_exchange(experiment: str, option_name: str) -> tuple[float, float]:
    """(k_w cm/h, room CO2 ppm): the option's for an aquarium (A: the fitted 37.9 at 421), the tank's own otherwise."""
    e = EXPERIMENTS[experiment]
    if e["setup"] == "aquarium" and option_name != "A":
        o = option(option_name)
        return o["k_w"], o["room_co2"]
    return e["k_w"], e["run"]["atm_co2"]


def run_one(job: tuple) -> pd.DataFrame:
    """One experiment with one engine; returns its rows tagged with experiment, engine, cations and option."""
    warnings.filterwarnings("ignore")
    experiment, engine, track, option_name = job
    e = EXPERIMENTS[experiment]
    k_w, room_co2 = gas_exchange(experiment, option_name)
    run = dict(e["run"], atm_co2=room_co2, dic0=e["run"]["dic0"] * RHO_SW, alk=e["run"]["alk"] * RHO_SW, wind=0.0,
               b=rd.lee_borate(e["run"]["sal"]))
    dt = max(e["dt"], 3600.0) if engine in SLOW_ENGINES else e["dt"]
    solver = lookup.LookupSolver(table_path(experiment)) if engine.endswith("_lookup") else default_backends()[engine]()
    model = CarbonateBoxModel(solver, cell_depth=e["depth"], dt=dt,
                              transfer_velocity=k_w * CM_PER_H, minerals=minerals_for(e["setup"], option_name), track_cations=track)
    start = time.time()
    df = model.run(**run)
    print(f"{e['label']}, {engine}, {'Ca tracked' if track else 'ALK-only'}, option {option_name}: {time.time() - start:.0f} s", flush=True)
    return df.assign(experiment=e["label"], engine=engine, cations="tracked" if track else "ALK-only", option=option_name)


def table_path(experiment: str) -> Path:
    return CACHE / f"lookup_marchemspec_{EXPERIMENTS[experiment]['table']}.npz"


def build_table(experiment: str, workers: int) -> None:
    """MarChemSpec's lookup table at the experiment's temperature, salinity and borate."""
    run, name = EXPERIMENTS[experiment]["run"], EXPERIMENTS[experiment]["table"]
    CACHE.mkdir(parents=True, exist_ok=True)
    table = lookup.build("marchemspec", run["temp"], run["sal"], rd.lee_borate(run["sal"]), table_path(experiment), workers,
                         grid=TABLE_GRIDS[name])
    print(f"table for {name}: {table['seconds']:.0f} s; accuracy {lookup.LookupSolver(table_path(experiment)).accuracy()}",
          flush=True)


def cache_path(engine: str, experiment: str, option_name: str = "A") -> Path:
    # The tank is the same under every option.
    tag = "A" if EXPERIMENTS[experiment]["setup"] == "tank" else option_name
    return CACHE / f"kinetic_runs_np2_{engine}_{experiment}_{tag}.csv"


def load_or_compute(engine: str, experiment: str, recompute: bool = False, option_name: str = "A") -> pd.DataFrame:
    """One engine's runs of one experiment under an option (tracked and ALK-only, in parallel processes),
    from the cache or computed and saved."""
    path = cache_path(engine, experiment, option_name)
    if path.exists() and not recompute:
        return pd.read_csv(path)
    with get_context("spawn").Pool(2) as pool:  # spawn: JAX (Pytzer) doesn't survive fork
        df = pd.concat(pool.map(run_one, [(experiment, engine, True, option_name), (experiment, engine, False, option_name)]),
                       ignore_index=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engines", nargs="+", choices=ENGINES)
    parser.add_argument("--experiment", choices=list(EXPERIMENTS), action="append")
    parser.add_argument("--workers", type=int, default=100, help="processes for building a lookup table")
    parser.add_argument("--option", choices=("A", "B", "C"), default="A", help="aquaria's gas exchange and growth")
    args = parser.parse_args()
    for engine in args.engines:
        for experiment in args.experiment or EXPERIMENTS:
            if engine.endswith("_lookup") and not table_path(experiment).exists():
                build_table(experiment, args.workers)
            load_or_compute(engine, experiment, recompute=True, option_name=args.option)
