"""Run the column model from a namelist and write the final state.

Usage (from anywhere):
    python examples/particles_namelist/run_column.py [input/sspec.in [output/state.txt]]

Fortran counterpart: ss_main.F90.
"""

import os
from pathlib import Path
import sys

import numpy as np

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


def main(argv):
    # Paths given on the command line are taken from where you run it.
    infile = str(Path(argv[1]).resolve()) if len(argv) >= 2 else "input/sspec.in"
    outfile = str(Path(argv[2]).resolve()) if len(argv) >= 3 else "output/state.txt"
    _work_here("output")

    params, grid, env, bins = read_input(infile)

    omega = builtin_omega_drdt(params, env)[0]
    print(f"particles: {grid.n_layers} layers, total depth = {grid.dz.sum():10.2f} m")
    print(f"particles: {bins.n_bins} size bins ({bins.r_lo[0]:8.2f} - {bins.r_hi[-1]:8.2f} um)")
    print(f"particles: Mg range = {env.mg.min():12.4E}{env.mg.max():12.4E}")
    print(f"particles: pH range = {env.ph.min():8.3f}{env.ph.max():8.3f}")
    print(f"particles: brucite Omega range = {omega.min():12.4E}{omega.max():12.4E}")

    state, tend = State(), Tendency()
    solve_column(params, grid, env, bins, state, tend)

    write_state(outfile, grid, bins, state)
    print("Wrote " + outfile)
    print(f"Max |Bn| = {np.abs(tend.Bn).max():12.4E}")
    print(f"Column total N = {(state.N * grid.dz[:, None]).sum():12.4E}")
    print(f"Column total M = {(state.M * grid.dz[:, None]).sum():12.4E}")


if __name__ == "__main__":
    main(sys.argv)
