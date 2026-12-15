"""pH-gradient column experiment.

  - nucleation on for 1 hour, then off
  - integrate 3 days in total (72 h), fragmentation and aggregation off,
    default k_diss

Usage (from anywhere):
    python examples/particles_namelist/run_ph_gradient.py

Fortran counterpart: run_ph_gradient.F90.
"""

import os
from pathlib import Path
import numpy as np

from carbonate_process_model.particles.constants import J0_nuc_default, k_diss_default
from carbonate_process_model.particles.types import State, Tendency
from carbonate_process_model.particles.solver import builtin_omega_drdt, solve_column
from carbonate_process_model.particles.namelist import read_input, write_state

HERE = Path(__file__).resolve().parent  # input/ and output/ are beside this script


def _work_here(*subdirs):
    """Run from this folder (the namelists name their data files relative to
    it) and make the output folders."""
    os.chdir(HERE)
    for d in subdirs:
        (HERE / d).mkdir(parents=True, exist_ok=True)


def column_total(x, dz):
    """Column integral of a (n_layers, n_bins) field."""
    return float((x * dz[:, None]).sum())


def main():
    _work_here('output/ph_gradient')
    infile = "input/ph_gradient/sspec.in"
    out1h = "output/ph_gradient/state_1h.txt"
    out3d = "output/ph_gradient/state_3d.txt"

    params, grid, env, bins = read_input(infile)

    # Experiment controls, whatever the namelist says. dt = 120 s resolves
    # the 1 h nucleation pulse; solve_column also substeps if sinking or
    # growth needs it.
    params.b0_frag = 0.0
    params.alpha_stick = 0.0
    params.k_diss = k_diss_default
    params.dt = 120.0

    omega = builtin_omega_drdt(params, env)[0]
    print("=== pH-gradient experiment ===")
    print(f"Column: {grid.n_layers} layers, depth = {grid.dz.sum():10.1f} m")
    print(f"pH range (min..max) = {env.ph.min():8.3f}{env.ph.max():8.3f}")
    print(f"brucite Omega range = {omega.min():12.4E}{omega.max():12.4E}")
    print("fragmentation and aggregation off; k_diss = default; nucleation pulse = 1 h, then off")
    print("Total integration = 72 h (3 days), dt = 120 s")

    state, tend = State(), Tendency()

    # Phase 1: 1 hour with nucleation on
    params.J0_nuc = J0_nuc_default
    params.n_steps = round(3600.0 / params.dt)
    solve_column(params, grid, env, bins, state, tend)
    write_state(out1h, grid, bins, state)
    print("Wrote " + out1h + " (t = 1 h, nucleation just finished)")
    print(f"  column N = {column_total(state.N, grid.dz):12.4E}")
    print(f"  column M = {column_total(state.M, grid.dz):12.4E}")

    # Phase 2: remaining 71 hours with nucleation off
    params.J0_nuc = 0.0
    params.n_steps = round(71.0 * 3600.0 / params.dt)
    solve_column(params, grid, env, bins, state, tend)
    write_state(out3d, grid, bins, state)
    print("Wrote " + out3d + " (t = 3 days)")
    print(f"  column N = {column_total(state.N, grid.dz):12.4E}")
    print(f"  column M = {column_total(state.M, grid.dz):12.4E}")
    print(f"  max |Bn| = {np.abs(tend.Bn).max():12.4E}")


if __name__ == "__main__":
    main()
