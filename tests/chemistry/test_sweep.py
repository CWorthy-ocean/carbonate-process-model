"""Tests for comparison.run_sweep/grid_points/random_points."""

import importlib.util
import pytest

from carbonate_process_model.comparison import grid_points, random_points, run_sweep
from carbonate_process_model.chemistry.base import RHO_SW
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver
from carbonate_process_model.chemistry.phreeqc_backend import PhreeqcSolver

needs_phreeqc = pytest.mark.skipif(
    importlib.util.find_spec("phreeqpython") is None,
    reason="needs phreeqpython: pip install 'carbonate-process-model[phreeqc]'",
)

_BACKENDS = {"kei_co2_python": KeiCO2PythonSolver, "phreeqc": PhreeqcSolver}


def test_grid_points_is_the_cartesian_product():
    points = grid_points(alk=[2200.0, 2300.0], mg=[0.04, 0.05, 0.06])
    assert len(points) == 6
    assert {"alk": 2200.0, "mg": 0.04} in points
    assert {"alk": 2300.0, "mg": 0.06} in points


def test_random_points_count_and_range():
    points = random_points(50, seed=0, dic=(1900.0, 2100.0), mg=(0.03, 0.08))
    assert len(points) == 50
    assert all(1900.0 <= p["dic"] <= 2100.0 for p in points)
    assert all(0.03 <= p["mg"] <= 0.08 for p in points)


def test_random_points_reproducible_with_same_seed():
    a = random_points(20, seed=7, alk=(2000.0, 3000.0))
    b = random_points(20, seed=7, alk=(2000.0, 3000.0))
    assert a == b


def test_run_sweep_assigns_distinct_point_ids_and_keeps_swept_columns():
    points = grid_points(alk=[2200.0 * RHO_SW, 2300.0 * RHO_SW])
    df = run_sweep(points, backends=_BACKENDS, dic=2000.0 * RHO_SW, temp=20.0, sal=35.0)

    assert set(df["point_id"]) == {0, 1}
    assert set(df["alk"]) == {2200.0 * RHO_SW, 2300.0 * RHO_SW}
    assert (df["dic"] == 2000.0 * RHO_SW).all()  # from `fixed`, not `points`


@needs_phreeqc
def test_run_sweep_mg_only_moves_phreeqc():
    points = grid_points(mg=[0.04, 0.06])
    df = run_sweep(
        points, backends=_BACKENDS,
        dic=2000.0 * RHO_SW, alk=2300.0 * RHO_SW, temp=20.0, sal=35.0,
    )
    ph = df[df["quantity"] == "ph"].pivot(index="mg", columns="backend", values="value")

    assert ph["kei_co2_python"].nunique() == 1  # unaffected by mg
    assert ph["phreeqc"].nunique() == 2  # genuinely responds


def test_run_sweep_point_kwargs_override_fixed():
    points = [{"alk": 2600.0 * RHO_SW}]
    df = run_sweep(
        points, backends=_BACKENDS,
        dic=2000.0 * RHO_SW, alk=2300.0 * RHO_SW, temp=20.0, sal=35.0,
    )
    assert (df["alk"] == 2600.0 * RHO_SW).all()


def test_grid_points_and_run_sweep_work_for_any_compare_solvers_parameter():
    """grid_points/random_points/run_sweep aren't mg/ca-specific -- any
    compare_solvers keyword works as a swept parameter, e.g. temp and sal
    here, neither of which has anything to do with the Mg/Ca override."""
    points = grid_points(temp=[0.0, 15.0, 30.0], sal=[30.0, 35.0])
    assert len(points) == 6

    df = run_sweep(points, backends=_BACKENDS, dic=2000.0 * RHO_SW, alk=2300.0 * RHO_SW)
    ph = df[(df["quantity"] == "ph") & (df["backend"] == "kei_co2_python")]

    assert set(ph["temp"]) == {0.0, 15.0, 30.0}
    assert set(ph["sal"]) == {30.0, 35.0}
    assert ph["value"].nunique() == 6  # temp/sal both genuinely move kei_co2_python's pH
