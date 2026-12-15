"""Errors: bad input raises ValueError (or FileNotFoundError) saying what is
wrong; a failed computation raises ParticleError with its code."""

import numpy as np
import pytest

from particle_setup import make_column
from carbonate_process_model.particles import Params, ParticleError, default_params, solve_column
from carbonate_process_model.particles.namelist import read_input
from carbonate_process_model.particles.solver import advance_column, alloc_state, alloc_tendency, init_bins
from carbonate_process_model.particles.spectrum import n0_beta_from_nm
from carbonate_process_model.particles.types import Bins, Budget, Env, State, Tendency, alloc_budget


def test_params_defaults():
    assert default_params() == Params()
    p = Params()
    assert p.cw > 0.0 and p.vm > 0.0 and p.k_diss > 0.0 and p.mu_w > 0.0


def write_run(tmp_path, nml_extra="", n_chem=3):
    (tmp_path / "dz.txt").write_text("10.0\n10.0\n10.0\n")
    (tmp_path / "chem.txt").write_text(
        "".join(f"{5 + 10 * k} 53.0 15.0 35.0 8.1\n" for k in range(n_chem)))
    nml = tmp_path / "sspec.in"
    nml.write_text(f"&sspec\n dz_file = '{tmp_path / 'dz.txt'}'\n"
                   f" chem_file = '{tmp_path / 'chem.txt'}'\n{nml_extra}/\n")
    return nml


def test_read_input(tmp_path):
    params, grid, env, bins = read_input(write_run(tmp_path, " n_bins = 4\n"))
    assert grid.n_layers == env.n_layers == 3 and bins.n_bins == 4
    assert params == Params()


def test_read_input_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="namelist file"):
        read_input(tmp_path / "missing.in")
    with pytest.raises(ValueError, match="bogus"):
        read_input(write_run(tmp_path, " bogus = 1\n"))
    with pytest.raises(ValueError, match="n_steps = x"):
        read_input(write_run(tmp_path, " n_steps = x\n"))
    with pytest.raises(ValueError, match="r_min"):
        read_input(write_run(tmp_path, " r_min = 5.0, r_max = 1.0\n"))
    with pytest.raises(ValueError, match="2 rows"):
        read_input(write_run(tmp_path, n_chem=2))
    nml = write_run(tmp_path)
    (tmp_path / "dz.txt").unlink()
    with pytest.raises(FileNotFoundError, match="dz_file"):
        read_input(nml)


def test_setup_rejects_bad_input():
    with pytest.raises(ValueError, match="r_min"):
        init_bins(Bins(), 1.0, 1.0, 4)
    with pytest.raises(ValueError):
        make_column(8.1, n_layers=0)


def test_solve_column_checks_its_inputs():
    params, grid, env, bins = make_column(8.1, n_layers=2)
    with pytest.raises(ParticleError) as e:
        solve_column(params, grid, env, Bins(), State(), Tendency())
    assert e.value.code == ParticleError.UNINITIALIZED
    with pytest.raises(ParticleError) as e:
        solve_column(params, grid, Env(), bins, State(), Tendency())
    assert e.value.code == ParticleError.ENV == 3


def test_failed_step_raises():
    params, grid, env, bins = make_column(8.1)
    state, tend, budget = State(), Tendency(), Budget()
    alloc_state(state, 1, bins.n_bins)
    alloc_tendency(tend, 1, bins.n_bins)
    alloc_budget(budget, 1)
    state.N[0, 0], state.M[0, 0] = 1.0, 1e-12
    with pytest.raises(ParticleError, match="not finite") as e:
        advance_column(params, grid, bins, state, tend, budget, 60.0, np.inf, 0.0)
    assert e.value.code == ParticleError.STEP == 6


def test_failed_fit_raises():
    with pytest.raises(ParticleError) as e:
        n0_beta_from_nm(Params(), 2.0, 10.0, 0.0, 1.0)
    assert e.value.code == ParticleError.SPECTRUM
