"""Long column run with continuous nucleation, tracking the number and mass budgets.

Linear pH profile; tracks the column number and mass budgets, hourly:
  P_nuc     : column nucleation                 [#/m^2/s, mean over the hour]
  L_diss    : dissolution loss through r_min    [#/m^2/s]
  E_bot     : sinking export through the bottom [#/m^2/s]
  M_diss    : net dissolution (- growth)        [g/m^2/s]
  M_nuc     : mass taken by nucleation          [g/m^2/s]
  M_exp     : mass export through the bottom    [g/m^2/s]
Particles growing past r_max stay in the largest bin, so there is no
growth loss term.

Usage (from anywhere; takes 15-20 minutes):
    python examples/particles_namelist/run_steady_track.py

Fortran counterpart: run_steady_track.F90.
"""

import os
from pathlib import Path
import sys

import numpy as np

from carbonate_process_model.particles.constants import k_diss_default
from carbonate_process_model.particles.types import Budget, State, Tendency
from carbonate_process_model.particles.solver import alloc_state, solve_column
from carbonate_process_model.particles.namelist import read_input, write_state
from carbonate_process_model.particles.spectrum import init_state_from_spectrum

HERE = Path(__file__).resolve().parent  # input/ and output/ are beside this script


def _work_here(*subdirs):
    """Run from this folder (the namelists name their data files relative to
    it) and make the output folders."""
    os.chdir(HERE)
    for d in subdirs:
        (HERE / d).mkdir(parents=True, exist_ok=True)


def column(x, dz):
    """Column integral of a per-layer (n_layers,) or (n_layers, n_bins) field."""
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.sum(axis=1)
    return float((x * dz).sum())


def write_ts(fh, *vals):
    fh.write(",".join(f"{v:16.8E}" for v in vals) + "\n")


def main():
    _work_here('output/steady_ph')
    infile = "input/steady_ph/sspec.in"
    out_ts = "output/steady_ph/timeseries.csv"
    out_state = "output/steady_ph/state_final.txt"
    t_end_days = 60.0
    interval = 3600.0  # output and budget interval [s]

    params, grid, env, bins = read_input(infile)

    # Experiment controls: no fragmentation or aggregation, default k_diss.
    # The nucleation law and J0_nuc come from the namelist; its dt is the
    # step length, which solve_column substeps for stability.
    params.b0_frag = 0.0
    params.alpha_stick = 0.0
    params.k_diss = k_diss_default
    params.allow_growth = True
    params.n_steps = max(1, int(round(interval / params.dt)))
    interval = params.n_steps * params.dt
    n_out = int(round(t_end_days * 86400.0 / interval))

    state, tend, budget = State(), Tendency(), Budget()
    alloc_state(state, grid.n_layers, bins.n_bins)
    init_state_from_spectrum(params, bins, state)

    fh = open(out_ts, "w")
    fh.write("t_days,col_N,col_M,P_nuc,L_diss,E_bot,M_diss,M_nuc,M_exp,"
             "cum_P_nuc,cum_L_diss,cum_E_bot,cum_M_diss,cum_M_nuc,cum_M_exp\n")

    dz = grid.dz
    col_N0 = col_N = column(state.N, dz)
    col_M0 = col_M = column(state.M, dz)
    cum = np.zeros(6)  # P_nuc, L_diss, E_bot, M_diss, M_nuc, M_exp
    write_ts(fh, 0.0, col_N, col_M, *np.zeros(6), *cum)

    print("=== Steady-track experiment (pH 10.08 → 8.03, CNT nucleation) ===")
    print(f"Column: {grid.n_layers} layers, depth = {grid.dz.sum():10.1f} m")
    print(f"pH range (min..max) = {env.ph.min():8.3f}{env.ph.max():8.3f}")
    print(f"Integrate {t_end_days:8.1f} days, host dt = {params.dt:8.1f} s, {n_out} hourly outputs")
    print("fragmentation and aggregation off; continuous nucleation; growth on")
    print(f"nuc_law={params.nuc_law}  J0={params.J0_nuc:12.4E}  B_cnt={params.B_cnt:8.2f}")
    print(f"Initial column N = {col_N:12.4E}")
    sys.stdout.flush()

    n_sub = 0
    clipped_N = clipped_M = 0.0  # round-off negatives zeroed (normally 0)
    for out in range(1, n_out + 1):
        solve_column(params, grid, env, bins, state, tend, budget)
        n_sub += budget.n_substeps
        step = np.array([column(budget.nucleated_N, dz), column(budget.dissolved_N, dz),
                         budget.export_N, column(budget.dissolved_M, dz),
                         column(budget.nucleated_M, dz), budget.export_M])
        clipped_N += column(budget.clipped_N, dz)
        clipped_M += column(budget.clipped_M, dz)
        cum += step
        col_N = column(state.N, dz)
        col_M = column(state.M, dz)
        t_days = out * interval / 86400.0
        write_ts(fh, t_days, col_N, col_M, *(step / interval), *cum)
        if out % 24 == 0 or out == n_out:
            P, Ld, Eb = step[:3] / interval
            print(f"t={t_days:8.2f} d  N={col_N:12.4E}  P={P:12.4E}  Ldiss={Ld:12.4E}"
                  f"  Ebot={Eb:12.4E}")
            sys.stdout.flush()

    fh.close()
    write_state(out_state, grid, bins, state)

    print("Wrote " + out_ts)
    print("Wrote " + out_state)
    print(f"Substeps taken = {n_sub}")
    print(f"Final column N = {col_N:12.4E}")
    print(f"Final column M = {col_M:12.4E}")
    print(f"Cumulative P_nuc  = {cum[0]:12.4E}")
    print(f"Cumulative L_diss = {cum[1]:12.4E}")
    print(f"Cumulative E_bot  = {cum[2]:12.4E}")
    print(f"Clipped (added by zeroing round-off) N, M = {clipped_N:12.4E}{clipped_M:12.4E}")
    print("Number budget residual (P - Ldiss - Ebot + clip - Delta N) = "
          f"{(cum[0] - cum[1] - cum[2] + clipped_N) - (col_N - col_N0):12.4E}")
    print("Mass budget residual (Mnuc - Mdiss - Mexp + clip - Delta M) = "
          f"{(cum[4] - cum[3] - cum[5] + clipped_M) - (col_M - col_M0):12.4E}")


if __name__ == "__main__":
    main()
