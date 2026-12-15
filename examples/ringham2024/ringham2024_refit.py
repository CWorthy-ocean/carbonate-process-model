"""Fit aragonite and brucite kinetics to the Ringham et al. (2024) NaOH experiments, using TA, pH and
measured DIC together, across the aquarium trajectories and the pH = 10.3 tank.

Fitted: aragonite nucleation threshold Ω_c (20-32), growth k_p25 and order n_p (bounded to the
literature range 1.7-2.8), brucite
growth k_p25 and nucleation threshold Ω_c (between 2 and 4: the pH = 9.7 aquarium reached
Ω brucite ~2 without losing TA), and particle loss separately for the aquaria and the tank.
Brucite dissolves at its tabulated rate (Palandri & Kharaka 2004) once undersaturated.
Fixed: aragonite nucleation steepness (B 1000, τ_ref 1 h), seeds (10^10 per kg, 100 nm), gas
exchange (bubbled aquaria k_w 31.3 cm/h and room CO2 477 ppm; still tank k_w 5.97 cm/h, with the
respiration of ringham2024_kinetic_runs.EXPERIMENTS["tank"]).

Targets and scales: TA (aquaria 20, tank 10 µmol/kg), pH (0.05) and the tank's PMEL bottle DIC
(10 µmol/kg). The aquaria's DIC is computed from TA and pH, so it is not a separate target; the
tank's hourly DIC is interpolated, so it is not used either.

    python examples/ringham2024/ringham2024_refit.py [--mode full|three|four|ksp|bloss|main|growth] [--start N] [--workers N]

--mode full (above) writes cache/refit.json. --mode three is the reduced fit used by the demo
notebook: only aragonite k_p25, brucite k_p25 and the tank's particle loss are fitted; aragonite
n_p = 2, Ω_c = 29 and the aquaria's particle loss (as in the main model) and brucite Ω_c = 3 are fixed; the aquaria use
the paper's room CO2 (421 ppm) with k_w = 37.9 cm/h fitted to it. It is fitted to the pH = 10.0-10.2
aquaria and the tank only, and the pH = 9.3-9.9 aquaria are held back to test it. Writes
cache/refit_brucite.json with parameters, their uncertainties and correlations, and the residuals of
the fitted and the held-back data. --mode four is the same plus the aragonite Ω_c (15-32) and writes
cache/refit_brucite_onset.json. --mode ksp and --mode bloss are the sensitivity tests of notebook
section 10 (refit_brucite_ksp.json, refit_brucite_loss.json); --mode growth fits each gas-exchange
option's aragonite growth (growth_by_option.json); --mode main scores the main model.

"The main model" is the notebook's fitted MineralKinetics configuration: aragonite only, Ω_c 29,
n_p 2, k_p25 4.93e-9 mol/m2/s and the aquaria's loss 4.62/day (ringham2024_kinetic_runs.minerals_for;
see examples/README.md).
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from multiprocessing import get_context

import numpy as np
from scipy.optimize import least_squares

import ringham2024_data as rd
import ringham2024_kinetic_runs as kr
from carbonate_process_model.kinetics import mineral_kinetics
from carbonate_process_model.box import CarbonateBoxModel, Dose
from carbonate_process_model.chemistry.base import MMOL_M3_PER_MOL_KG, RHO_SW, seawater_mol_kg
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver

OUT = {"full": kr.CACHE / "refit.json", "three": kr.CACHE / "refit_brucite.json", "four": kr.CACHE / "refit_brucite_onset.json"}
GAS = {"full": (31.3, 477.0), "three": (37.9, 421.0), "four": (37.9, 421.0)}  # aquaria k_w (cm/h), room CO2 (ppm)
# Reduced fits: name -> (start, lower, upper). "four" also fits the aragonite onset threshold.
REDUCED = {"three": {"log_kp_aragonite": (math.log(8e-9), math.log(1e-13), math.log(1e-5)),
                     "log_kp_brucite": (math.log(1e-8), math.log(1e-14), math.log(1e-4)),
                     "log_loss_tank": (math.log(0.3), math.log(1e-4), math.log(50.0))}}
REDUCED["four"] = {"omega_c_aragonite": (22.0, 15.0, 32.0), **REDUCED["three"]}
# (i) the fresh precipitate is more soluble than crystalline brucite: Ksp* x exp(log_ksp_brucite).
REDUCED["ksp"] = {"log_ksp_brucite": (math.log(3.0), 0.0, math.log(30.0)), **REDUCED["three"]}
# (ii) brucite has its own loss (settling, aggregation or surface poisoning), in both setups.
REDUCED["bloss"] = {"log_loss_brucite": (math.log(1.0), math.log(1e-4), math.log(50.0)), **REDUCED["three"]}
OUT.update(ksp=kr.CACHE / "refit_brucite_ksp.json", bloss=kr.CACHE / "refit_brucite_loss.json")
GAS.update(ksp=GAS["three"], bloss=GAS["three"])
# Starting points for --start N: shifts (natural-log units) of the aragonite and brucite k_p25 starts.
START_SHIFTS = ((0.0, 0.0), (2.3, -2.3), (-2.3, 2.3), (2.3, 2.3))
# Aragonite as in the main model (n_p 2, the aquaria's loss), so each test differs from it only by brucite.
FIXED3 = {"omega_c_aragonite": 29.0, "n_p": 2.0, "omega_c_brucite": 3.0, "log_loss_aquaria": math.log(kr.AQUARIUM_LOSS),
          "log_ksp_brucite": 0.0, "log_loss_brucite": None}  # None: brucite shares the setup's loss
FIT3, HELD_BACK3 = ("aquarium 10.0", "aquarium 10.1", "aquarium 10.2", "tank 10.3"), ("aquarium 9.3", "aquarium 9.5", "aquarium 9.7", "aquarium 9.9")


def expand3(q, names):
    """The full parameter vector from the fitted ones (names) and FIXED3."""
    values = {**FIXED3, **dict(zip(names, q))}
    return tuple(values[name] for name in PARAMS)
PARAMS = ("omega_c_aragonite", "log_kp_aragonite", "n_p", "log_kp_brucite", "omega_c_brucite", "log_loss_aquaria", "log_loss_tank",
          "log_ksp_brucite", "log_loss_brucite")  # the last two only in the reduced fits
START = (29.0, math.log(8e-9), 2.0, math.log(1e-8), 3.0, math.log(0.3), math.log(0.3))
LOWER = (20.0, math.log(1e-13), 1.7, math.log(1e-14), 2.0, math.log(1e-4), math.log(1e-4))
UPPER = (32.0, math.log(1e-5), 2.8, math.log(1e-4), 4.0, math.log(50.0), math.log(50.0))
SIGMA = {"TA_aquaria": 20.0, "TA_tank": 10.0, "pH": 0.05, "DIC": 10.0}


def minerals(p, setup):
    """MineralKinetics for parameter vector `p` (PARAMS order; the reduced fits' last two may be
    absent) in `setup` ("aquarium" or "tank"): brucite and aragonite, or the main model if p is None."""
    if p is None:  # the main model: aragonite only
        return kr.minerals_for(setup)
    omega_c_a, log_kp_a, n_p, log_kp_b, omega_c_b, log_loss_aq, log_loss_tank, log_ksp_b, log_loss_b = (*p, 0.0, None)[:9]
    loss = math.exp(log_loss_aq if setup == "aquarium" else log_loss_tank)
    aragonite = mineral_kinetics("Aragonite", **{**kr.ARAGONITE, "omega_c": omega_c_a, "k_p25": math.exp(log_kp_a), "n_p": n_p},
                                 loss=loss)
    brucite = mineral_kinetics("Brucite", omega_c=omega_c_b, steepness=1000.0, tau_ref=600.0, n_seed=1e10, r_seed=1e-7,
                               k_p25=math.exp(log_kp_b), e_p=0.0, roughness=1.0,
                               loss=loss if log_loss_b is None else math.exp(log_loss_b),
                               solubility_factor=math.exp(log_ksp_b))  # fresh precipitate's f
    return [brucite, aragonite]


def cases():
    """(name, setup, run kwargs, targets [(hour, column, observed, scale)])."""
    aq = rd.remove_evaporation(rd.load_aquaria(), rd.evaporation_rate(rd.load_aquaria()))
    ends = rd.load_aquaria_endpoints()
    out = []
    for name in ("9.3", "9.5", "9.7", "9.9"):  # time series: TA and pH while precipitation could act (4 days)
        d = aq[aq.experiment == name].sort_values("day")
        first = d.iloc[0]
        dic0 = rd_dic(first.ta, first.ph)
        targets = [(r.day * 24, col, val, SIGMA[key]) for r in d[(d.day > 0) & (d.day <= 4)].itertuples()
                   for col, val, key in (("alk", r.ta, "TA_aquaria"), ("ph", r.ph, "pH"))]
        out.append((f"aquarium {name}", "aquarium", aquarium_run(first.ta, dic0, rd.setups().dose_ta[name], 4), targets))
    for name in ("10.0", "10.1", "10.2"):  # start and day-1 values only
        e = ends.loc[name]
        targets = [(24.0, "alk", e.ta_final, SIGMA["TA_aquaria"]), (24.0, "ph", e.ph_final, SIGMA["pH"])]
        out.append((f"aquarium {name}", "aquarium", aquarium_run(e.ta_initial, e.dic_initial, rd.setups().dose_ta[name], 1), targets))
    t = rd.load_tanks()
    d = t[(t.experiment == "10.3 S") & (t.tank == "dosed")]
    pre = d.dropna(subset=["pmel_nta"]).query("day < 0 and pmel_nta < 2100").iloc[-1]
    to_hour = lambda day: (day - pre.day) * 24
    sbu = d.dropna(subset=["sbu_nta"]).query("day > 0")
    bottle = d.dropna(subset=["pmel_ndic"]).query("day > 0").iloc[-1]
    targets = ([(to_hour(r.day), "alk", r.sbu_nta, SIGMA["TA_tank"]) for r in sbu.itertuples()]
               + [(to_hour(r.day), "ph", r.ph, SIGMA["pH"]) for r in sbu.itertuples()]
               + [(to_hour(bottle.day), "alk", bottle.pmel_nta, SIGMA["TA_tank"]), (to_hour(bottle.day), "dic", bottle.pmel_ndic, SIGMA["DIC"])])
    e = kr.EXPERIMENTS["tank"]
    run = dict(e["run"], dic0=pre.pmel_ndic * RHO_SW, alk=pre.pmel_nta * RHO_SW, wind=0.0, b=rd.lee_borate(e["run"]["sal"]),
               model=dict(cell_depth=e["depth"], dt=3600.0, transfer_velocity=e["k_w"] * kr.CM_PER_H))
    out.append(("tank 10.3", "tank", run, targets))
    return out


def rd_dic(ta, ph):
    """DIC (µmol/kg) from TA and pH with the paper's conventions, at the aquaria's T and S."""
    import PyCO2SYS as pyco2
    return float(pyco2.sys(par1=ta, par1_type=1, par2=ph, par2_type=3, salinity=31.0, temperature=18.0,
                           opt_k_carbonic=10, opt_total_borate=2)["dic"])


def aquarium_run(ta0, dic0, dose, days):
    """run() kwargs (plus the CarbonateBoxModel kwargs under "model") for an aquarium starting at
    TA `ta0` and DIC `dic0` (µmol/kg), dosed with `dose` µmol/kg NaOH. Gas exchange (k_w, room CO2)
    is set per fit mode in case_setup."""
    return dict(days=days, dic0=dic0 * RHO_SW, alk=ta0 * RHO_SW, temp=18.0, sal=31.0, wind=0.0,
                b=rd.lee_borate(31.0), doses=[Dose(0, "NaOH", dose * 1e-6)], model=dict(cell_depth=0.15, dt=900.0))


# Main-model growth (aragonite, n_p = 2) refitted for each gas-exchange option to the pH = 10.0-10.2
# aquaria one day after the dose. A is the main model (n_p = 2 fit of notebook section 8, not refitted);
# B: k_p25 and loss to TA and Omega (paper basis) at its gas exchange; C: k_w, k_p25 and loss to TA and pH.
GAS_OPTIONS = {"A": (37.9, 421.0), "B": (31.3, 477.0), "C": (12.0, 421.0)}  # k_w (cm/h; C's is a start), room CO2
GROWTH_OUT = kr.CACHE / "growth_by_option.json"
GROWTH_AQUARIA = ("10.0", "10.1", "10.2")


def growth_one(job):
    """Day-1 TA, pH and Omega (Ca2+ from salinity) of one aquarium with aragonite at k_p25 and loss."""
    warnings.filterwarnings("ignore")
    name, k_w, co2, k_p, loss = job
    e = rd.load_aquaria_endpoints().loc[name]
    run = aquarium_run(e.ta_initial, e.dic_initial, rd.setups().dose_ta[name], 1)
    model_kwargs = dict(run.pop("model"), transfer_velocity=k_w * kr.CM_PER_H)
    aragonite = mineral_kinetics("Aragonite", **{**kr.ARAGONITE, "k_p25": k_p}, loss=loss)
    last = CarbonateBoxModel(KeiCO2PythonSolver(), minerals=[aragonite], **model_kwargs).run(**dict(run, atm_co2=co2)).iloc[-1]
    omega = last.omega_aragonite * seawater_mol_kg(31.0)["Ca"] * MMOL_M3_PER_MOL_KG / last.ca
    return float(last.alk / RHO_SW), float(last.ph), float(omega)


def fit_growth(workers):
    """Fit each option's growth; write GROWTH_OUT."""
    ends = rd.load_aquaria_endpoints()
    out = {}
    with get_context("spawn").Pool(workers) as pool:
        for option, (k_w0, co2) in GAS_OPTIONS.items():
            free_k_w = option == "C"

            def unpack(q):
                return (math.exp(q[0]), *map(math.exp, q[1:])) if free_k_w else (k_w0, *map(math.exp, q))

            def residuals(values):
                r = []
                for name, (ta, ph, om) in zip(GROWTH_AQUARIA, values):
                    e = ends.loc[name]
                    r.append((ta - e.ta_final) / 20.0)
                    r.append((ph - e.ph_final) / 0.05 if free_k_w else (math.log(om) - math.log(e.omega_final)) / 0.15)
                return np.array(r)

            def evaluate(points):
                jobs = [(name, *unpack(q)[:1], co2, *unpack(q)[1:]) for q in points for name in GROWTH_AQUARIA]
                parts = pool.map(growth_one, jobs)
                n = len(GROWTH_AQUARIA)
                return [residuals(parts[k * n:(k + 1) * n]) for k in range(len(points))]

            def jac(q):
                points = [np.array(q)] + [np.array(q) + 1e-2 * np.eye(len(q))[i] for i in range(len(q))]
                values = evaluate(points)
                return np.column_stack([(values[i + 1] - values[0]) / 1e-2 for i in range(len(q))])

            start = [math.log(4.93e-9), math.log(4.62)]
            lower, upper = [math.log(1e-13), math.log(1e-3)], [math.log(1e-5), math.log(1e3)]
            if free_k_w:
                start, lower, upper = [math.log(k_w0)] + start, [math.log(2.0)] + lower, [math.log(60.0)] + upper
            if option == "A":  # the main model's growth (notebook section 8), not refitted
                k_w, k_p, loss = k_w0, kr.ARAGONITE["k_p25"], kr.AQUARIUM_LOSS
                fit = type("Fit", (), {"cost": 0.5 * float(np.sum(evaluate([[math.log(k_p), math.log(loss)]])[0] ** 2))})
            else:
                fit = least_squares(lambda q: evaluate([q])[0], start, jac=jac, bounds=(lower, upper), max_nfev=40)
                k_w, k_p, loss = unpack(fit.x)
            values = pool.map(growth_one, [(name, k_w, co2, k_p, loss) for name in GROWTH_AQUARIA])
            out[option] = {"k_w": k_w, "room_co2": co2, "k_p25": k_p, "loss": loss, "n_p": kr.ARAGONITE["n_p"],
                           "cost": float(fit.cost), "fitted": ["k_w", "k_p25", "loss"] if free_k_w else ["k_p25", "loss"],
                           "day1": {name: dict(zip(("TA", "pH", "omega"), v)) for name, v in zip(GROWTH_AQUARIA, values)}}
            print(option, {k: round(v, 4) if isinstance(v, float) else v for k, v in out[option].items() if k != "day1"}, flush=True)
    GROWTH_OUT.write_text(json.dumps(out, indent=1))


CASES = None


def case_setup(index, gas):
    """Case `index` ready to run: (setup, run kwargs, CarbonateBoxModel kwargs, targets),
    with the aquaria's gas exchange `gas` = (k_w cm/h, room CO2 ppm); the tank keeps its own."""
    global CASES
    if CASES is None:
        CASES = cases()
    name, setup, run, targets = CASES[index]
    run, model_kwargs = dict(run), dict(run["model"])
    run.pop("model")
    if setup == "aquarium":
        k_w, room_co2 = gas
        run["atm_co2"], model_kwargs["transfer_velocity"] = room_co2, k_w * kr.CM_PER_H
    return setup, run, model_kwargs, targets


def scaled_residuals(df, targets):
    """(model - observed) / scale at each target (hour, column, observed, scale); TA and DIC in µmol/kg."""
    out = []
    for hour, col, observed, scale in targets:
        value = np.interp(hour, df.hour, df[col])
        out.append(((value / RHO_SW if col in ("alk", "dic") else value) - observed) / scale)
    return np.array(out)


def residual_one(job):
    """Scaled residuals of one case for parameters p (failed runs score 50 per target)."""
    warnings.filterwarnings("ignore")
    index, p, gas = job
    setup, run, model_kwargs, targets = case_setup(index, gas)
    model = CarbonateBoxModel(KeiCO2PythonSolver(), minerals=minerals(p, setup), **model_kwargs)
    try:
        df = model.run(**run)
    except Exception:
        return np.full(len(targets), 50.0)
    return scaled_residuals(df, targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--mode", choices=("full", "main", "growth", *REDUCED), default="full")
    parser.add_argument("--start", type=int, default=0, help="starting point (index into START_SHIFTS)")
    args = parser.parse_args()
    if args.mode == "main":
        return score_main(args.workers)
    if args.mode == "growth":
        return fit_growth(args.workers)
    if args.mode in REDUCED:
        return main_reduced(args.mode, args.workers, args.start)
    n_cases = len(cases())
    gas = GAS["full"]
    with get_context("spawn").Pool(args.workers) as pool:
        def evaluate(points):  # many parameter vectors at once, every case in parallel
            jobs = [(i, tuple(p), gas) for p in points for i in range(n_cases)]
            parts = pool.map(residual_one, jobs)
            return [np.concatenate(parts[k * n_cases:(k + 1) * n_cases]) for k in range(len(points))]

        def fun(p):
            return evaluate([p])[0]

        def jac(p):
            steps = 1e-2 * np.maximum(1.0, np.abs(p))
            points = [np.array(p)]
            for i, h in enumerate(steps):
                q = np.array(p, dtype=float)
                q[i] = q[i] + h if q[i] + h <= UPPER[i] else q[i] - h
                points.append(q)
            values = evaluate(points)
            return np.column_stack([(values[i + 1] - values[0]) / (points[i + 1][i] - p[i]) for i in range(len(p))])

        start = time.time()
        fit = least_squares(fun, START, jac=jac, bounds=(LOWER, UPPER), max_nfev=40)
        resid = fun(fit.x)
    labels = [f"{name}: {col} at {hour / 24:.2f} d" for name, _, _, targets in cases() for hour, col, _, _ in targets]
    result = {"params": dict(zip(PARAMS, map(float, fit.x))), "cost": float(fit.cost), "seconds": time.time() - start,
              "status": int(fit.status), "residuals_scaled": dict(zip(labels, map(float, resid)))}
    OUT["full"].parent.mkdir(parents=True, exist_ok=True)
    OUT["full"].write_text(json.dumps(result, indent=1))
    p = result["params"]
    print(f"done in {result['seconds']:.0f} s, cost {fit.cost:.1f}: aragonite Ω_c {p['omega_c_aragonite']:.2f}, "
          f"k_p25 {math.exp(p['log_kp_aragonite']):.3g}, "
          f"n_p {p['n_p']:.2f}; brucite k_p25 {math.exp(p['log_kp_brucite']):.3g}, Ω_c {p['omega_c_brucite']:.2f}; "
          f"loss aquaria {math.exp(p['log_loss_aquaria']):.3g}/d, tank {math.exp(p['log_loss_tank']):.3g}/d")


def score_main(workers):
    """The main model's (aragonite only) scaled residuals on the same data, at the same gas exchange."""
    all_cases = cases()
    case_names = [c[0] for c in all_cases]
    groups = {"residuals_scaled": [case_names.index(n) for n in FIT3],
              "held_back_residuals_scaled": [case_names.index(n) for n in HELD_BACK3]}
    result = {"params": {}, "fitted": [], "cost": None}
    with get_context("spawn").Pool(workers) as pool:
        for key, idx in groups.items():
            parts = pool.map(residual_one, [(i, None, GAS["three"]) for i in idx])
            labels = [f"{all_cases[i][0]}: {col} at {hour / 24:.2f} d" for i in idx for hour, col, _, _ in all_cases[i][3]]
            result[key] = dict(zip(labels, map(float, np.concatenate(parts))))
    result["cost"] = 0.5 * float(np.sum(np.square(list(result["residuals_scaled"].values()))))
    (kr.CACHE / "refit_main_scores.json").write_text(json.dumps(result, indent=1))
    print(f"main model: cost {result['cost']:.1f}")


def main_reduced(mode, workers, start_index=0):
    """A reduced fit (REDUCED[mode]), fitted on FIT3 and tested on HELD_BACK3, from starting point start_index."""
    names = list(REDUCED[mode])
    start3, lower3, upper3 = (np.array(v) for v in zip(*REDUCED[mode].values()))
    shift = dict(zip(("log_kp_aragonite", "log_kp_brucite"), START_SHIFTS[start_index]))
    start3 = np.clip(start3 + np.array([shift.get(n, 0.0) for n in names]), lower3, upper3)
    steps = np.array([0.1 if n.startswith("omega") else 1e-2 for n in names])
    all_cases = cases()
    case_names = [c[0] for c in all_cases]
    fit_idx = [case_names.index(n) for n in FIT3]
    held_idx = [case_names.index(n) for n in HELD_BACK3]
    gas = GAS[mode]
    with get_context("spawn").Pool(workers) as pool:
        def evaluate(points, indices):
            jobs = [(i, expand3(q, names), gas) for q in points for i in indices]
            parts = pool.map(residual_one, jobs)
            return [np.concatenate(parts[k * len(indices):(k + 1) * len(indices)]) for k in range(len(points))]

        def jac(q):
            points = [np.array(q)] + [np.array(q) + steps[i] * np.eye(len(q))[i] for i in range(len(q))]
            values = evaluate(points, fit_idx)
            return np.column_stack([(values[i + 1] - values[0]) / steps[i] for i in range(len(q))])

        start = time.time()
        fit = least_squares(lambda q: evaluate([q], fit_idx)[0], start3, jac=jac, bounds=(lower3, upper3), max_nfev=40)
        fitted, held = evaluate([fit.x], fit_idx)[0], evaluate([fit.x], held_idx)[0]
    dof = max(1, len(fitted) - len(fit.x))
    cov = np.linalg.pinv(fit.jac.T @ fit.jac) * max(1.0, 2 * fit.cost / dof)
    sd = np.sqrt(np.diag(cov))
    labels = lambda idx: [f"{all_cases[i][0]}: {col} at {hour / 24:.2f} d" for i in idx for hour, col, _, _ in all_cases[i][3]]
    result = {"params": {k: None if v is None else float(v) for k, v in zip(PARAMS, expand3(fit.x, names))}, "fitted": names,
              "fixed": {k: v for k, v in FIXED3.items() if k not in names},
              "sd": dict(zip(names, map(float, sd))),  # log units for log_ parameters
              "correlation": np.round(cov / np.outer(sd, sd), 3).tolist(),
              "gas_exchange_aquaria": {"k_w_cm_h": gas[0], "room_co2_ppm": gas[1]},
              "cost": float(fit.cost), "seconds": time.time() - start, "status": int(fit.status),
              "residuals_scaled": dict(zip(labels(fit_idx), map(float, fitted))),
              "held_back_residuals_scaled": dict(zip(labels(held_idx), map(float, held)))}
    result["start"] = start_index
    out = OUT[mode] if start_index == 0 else OUT[mode].with_name(f"{OUT[mode].stem}_s{start_index}.json")
    out.write_text(json.dumps(result, indent=1))
    shown = [f"{n} {v:.3g} ± {s:.2g}" for n, v, s in zip(names, fit.x, sd)]  # log units: no exp of a huge sd
    print(f"done in {result['seconds']:.0f} s, cost {fit.cost:.1f}: " + ", ".join(shown) +
          f"; held-back rms {np.sqrt(np.mean(held ** 2)):.2f} vs fitted rms {np.sqrt(np.mean(fitted ** 2)):.2f}")


if __name__ == "__main__":
    main()
