"""Ringham et al. (2024) NaOH experiments with size-resolved aragonite particles.

ringham2024_kinetic_runs precipitates aragonite with `MineralKinetics`:
one population of equal spheres, an induction-time onset at Omega ~ 29,
growth k_p (Omega - 1)^2, and a fitted first-order particle loss (4.62 per
day in the 15 cm aquaria) standing in for settling and wall loss. Here the
aragonite is size-resolved particles instead (`particles=`): particles
nucleate continuously, J = J0 exp(-B / ln^2 Omega), grow by the same law,
aggregate and fragment, and sink out of the aquarium or tank by Stokes
settling, so particle loss follows from particle size rather than being
fitted.

Fitted: log10 J0, B and the growth constant k_p25, to the cases of
ringham2024_refit.py --mode three (the pH = 10.0-10.2 aquaria one day after
the dose and the pH = 10.3 tank; same targets and scales). The pH = 9.3-9.9
aquaria are held back to test the fit. Gas exchange as MineralKinetics's
fit: aquaria k_w 37.9 cm/h at 421 ppm; the tank its own, with respiration.

    python examples/ringham2024/ringham2024_particles.py [--fit] [--workers N]

--fit fits and writes data/cache/ringham2024_particles.json
(parameters, and the scaled residuals and costs of size-resolved particles and of
MineralKinetics on the same targets); without it the saved parameters are
used. Either way it draws figures/ringham2024_particles.png. Each 4-day
aquarium run takes about a minute; a fit about 25 minutes on 8 cores.

Result (saved fit): size-resolved particles fit the pH = 10.0-10.2 aquaria and
the tank better than MineralKinetics (cost 2446 against 3202) but the
held-back pH = 9.5-9.9 aquaria worse (12199 against 8400): continuous
nucleation cannot switch on as sharply as MineralKinetics's threshold at
Omega ~ 29, so it precipitates where the data show none.

Kept as a comparison only: the package's default aragonite, and the column
movie, use the waiting-time (induction) onset, which does better on the
held-back cases.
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
from scipy.optimize import least_squares

import ringham2024_kinetic_runs as kr
import ringham2024_refit as rf
from carbonate_process_model.box import CarbonateBoxModel
from carbonate_process_model.coupling import ParticlePopulation, SizeResolvedParticles
from carbonate_process_model.chemistry.base import RHO_SW
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver

OUT = kr.CACHE / "ringham2024_particles.json"
FIGURE = Path(__file__).parent / "figures" / "ringham2024_particles.png"
GAS_AQUARIA = rf.GAS["three"]  # k_w (cm/h), room CO2 (ppm): MineralKinetics's fit
PARAMS = ("log10_J0", "B_cnt", "log_kp")
START = (19.5, 300.0, math.log(4.93e-9))  # onset near Omega 29; MineralKinetics's k_p25
LOWER = (5.0, 10.0, math.log(1e-13))
UPPER = (40.0, 3000.0, math.log(1e-5))
BINS = dict(r_min=0.1, r_max=30.0, n_bins=14)  # um; nuclei at 0.1 um


def particles(p) -> SizeResolvedParticles:
    from carbonate_process_model import particles
    from carbonate_process_model.particles.minerals import NUC_CNT

    log10_j0, b_cnt, log_kp = p
    pop = ParticlePopulation(
        "Aragonite",
        overrides=dict(roughness=1.0, k_p25=math.exp(log_kp), e_p=0.0, n_p=2.0,
                       k_a25=0.0, e_a=0.0, acid_order=0.5, k_n25=0.0, e_n=0.0),  # no dissolution (Omega > 1)
        nucleation=particles.Nucleation(J0=10.0 ** log10_j0, law=NUC_CNT, B_cnt=b_cnt, r_nuc=BINS["r_min"]))
    return SizeResolvedParticles([pop], **BINS)


def run_case(index: int, p):
    """One case's results: size-resolved particles for parameters p, MineralKinetics for p=None."""
    warnings.filterwarnings("ignore")
    setup, run, model_kwargs, _ = rf.case_setup(index, GAS_AQUARIA)
    extra = dict(minerals=kr.minerals_for(setup)) if p is None else dict(particles=particles(p))
    return CarbonateBoxModel(KeiCO2PythonSolver(), **model_kwargs, **extra).run(**run)


def residual_one(job):
    """Scaled residuals of one case (a failed run scores 50 per target)."""
    index, p = job
    targets = rf.case_setup(index, GAS_AQUARIA)[3]
    try:
        df = run_case(index, p)
    except Exception:
        return np.full(len(targets), 50.0)
    return rf.scaled_residuals(df, targets)


def labels(indices):
    cases = rf.cases()
    return [f"{cases[i][0]}: {c} at {h / 24:.2f} d" for i in indices for h, c, _, _ in cases[i][3]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    names = [c[0] for c in rf.cases()]
    fit_idx = [names.index(n) for n in rf.FIT3]
    held_idx = [names.index(n) for n in rf.HELD_BACK3]

    with get_context("spawn").Pool(args.workers) as pool:
        def evaluate(points, indices):
            jobs = [(i, tuple(q)) for q in points for i in indices]
            parts = pool.map(residual_one, jobs)
            n = len(indices)
            return [np.concatenate(parts[k * n:(k + 1) * n]) for k in range(len(points))]

        if args.fit:
            steps = np.array([0.25, 10.0, 0.1])  # finite-difference steps per parameter

            def jac(q):
                points = [np.asarray(q)] + [np.asarray(q) + steps[i] * np.eye(len(q))[i] for i in range(len(q))]
                values = evaluate(points, fit_idx)
                return np.column_stack([(values[i + 1] - values[0]) / steps[i] for i in range(len(q))])

            start = time.time()
            fit = least_squares(lambda q: evaluate([q], fit_idx)[0], START, jac=jac, bounds=(LOWER, UPPER),
                                x_scale=steps, max_nfev=40, verbose=1)
            p = tuple(float(x) for x in fit.x)
            seconds, status = time.time() - start, int(fit.status)
        else:
            saved = json.loads(OUT.read_text())
            p = tuple(saved["params"][k] for k in PARAMS)
            seconds, status = saved.get("seconds"), saved.get("status")

        fitted = evaluate([p], fit_idx)[0]
        held = evaluate([p], held_idx)[0]
        mk_fitted = np.concatenate(pool.map(residual_one, [(i, None) for i in fit_idx]))
        mk_held = np.concatenate(pool.map(residual_one, [(i, None) for i in held_idx]))
        runs = pool.starmap(run_case, [(i, p) for i in fit_idx + held_idx] + [(i, None) for i in fit_idx + held_idx])

    result = dict(
        params=dict(zip(PARAMS, p)), J0=10 ** p[0], k_p25=math.exp(p[2]), bins=BINS,
        gas_exchange_aquaria=dict(k_w_cm_h=GAS_AQUARIA[0], room_co2_ppm=GAS_AQUARIA[1]),
        cost=dict(particles_fitted=0.5 * float(fitted @ fitted), particles_held_back=0.5 * float(held @ held),
                  mineralkinetics_fitted=0.5 * float(mk_fitted @ mk_fitted),
                  mineralkinetics_held_back=0.5 * float(mk_held @ mk_held)),
        residuals_scaled=dict(zip(labels(fit_idx), fitted.tolist())),
        held_back_residuals_scaled=dict(zip(labels(held_idx), held.tolist())),
        mineralkinetics_residuals_scaled=dict(zip(labels(fit_idx + held_idx), np.concatenate([mk_fitted, mk_held]).tolist())),
        seconds=seconds, status=status)
    if args.fit:
        OUT.write_text(json.dumps(result, indent=1))
    c = result["cost"]
    print(f"J0 = {result['J0']:.3g} /m^3/s, B = {p[1]:.1f}, k_p25 = {result['k_p25']:.3g} mol/m^2/s")
    print(f"cost (0.5 sum r^2)  fitted: size-resolved particles {c['particles_fitted']:.1f}, MineralKinetics "
          f"{c['mineralkinetics_fitted']:.1f};  held back: size-resolved particles {c['particles_held_back']:.1f}, "
          f"MineralKinetics {c['mineralkinetics_held_back']:.1f}")
    figure([rf.cases()[i] for i in fit_idx + held_idx], runs)


def figure(cases, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(cases)
    ss, mk = runs[:n], runs[n:]
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.2 * ((n + 1) // 2), 6.4), squeeze=False)
    for ax, (name, setup, run, targets), a, b in zip(axes.ravel(), cases, ss, mk):
        obs = [(h, o) for h, c, o, _ in targets if c == "alk"]
        ax.plot(b.hour / 24, b.alk / RHO_SW, color="0.5", lw=1.5, label="MineralKinetics")
        ax.plot(a.hour / 24, a.alk / RHO_SW, color="#E69F00", lw=1.8, label="size-resolved particles")
        ax.plot([h / 24 for h, _ in obs], [o for _, o in obs], "ko", ms=4, label="measured")
        ax.set_title(name + ("" if name in rf.FIT3 else " (held back)"), fontsize=9, loc="left")
        ax.set_xlabel("days")
    axes[0, 0].set_ylabel("TA (µmol/kg)")
    axes[1, 0].set_ylabel("TA (µmol/kg)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=200)
    print("wrote", FIGURE)


if __name__ == "__main__":
    main()
