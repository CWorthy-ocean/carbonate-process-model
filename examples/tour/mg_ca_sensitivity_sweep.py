"""Sweep ALK and Mg2+ across a grid and a random sample, comparing backends.

Demonstrates `carbonate_process_model.comparison.grid_points`/`random_points`/`run_sweep` for
studies that need to vary Mg/Ca independently of salinity. Only `PhreeqcSolver` has
a mechanism to respond to `mg`/`ca` (see `Solver.co2calc`'s docstring) -- the other
backends are included here to show that explicitly, not because they're expected
to move.

Run with `python examples/tour/mg_ca_sensitivity_sweep.py`; writes two CSVs alongside
this script.
"""

from pathlib import Path

from carbonate_process_model.comparison import default_backends, grid_points, random_points, run_sweep
from carbonate_process_model.chemistry.base import RHO_SW, seawater_mol_kg

BACKENDS = {name: default_backends()[name] for name in ("kei_co2_python", "pyco2sys", "phreeqc")}

FIXED = dict(dic=2000.0 * RHO_SW, temp=20.0, sal=35.0)


def main() -> None:
    out_dir = Path(__file__).parent

    grid = grid_points(
        alk=[(2000.0 + 100.0 * i) * RHO_SW for i in range(6)],  # 2000-2500 umol/kg
        mg=[0.03, 0.04, seawater_mol_kg(35.0)["Mg"], 0.07, 0.09],  # mol/kg seawater; the middle value is the S=35 default
    )
    grid_df = run_sweep(grid, backends=BACKENDS, **FIXED)
    grid_df.to_csv(out_dir / "mg_ca_grid_sweep.csv", index=False)
    print(f"grid sweep: {len(grid)} points, {len(grid_df)} rows -> mg_ca_grid_sweep.csv")

    random = random_points(
        200, seed=0,
        alk=(1900.0 * RHO_SW, 2600.0 * RHO_SW),
        mg=(0.03, 0.09),
        ca=(0.006, 0.014),
    )
    random_df = run_sweep(random, backends=BACKENDS, **FIXED)
    random_df.to_csv(out_dir / "mg_ca_random_sweep.csv", index=False)
    print(f"random sweep: {len(random)} points, {len(random_df)} rows -> mg_ca_random_sweep.csv")

    ph = grid_df[grid_df["quantity"] == "ph"].pivot_table(index=["alk", "mg"], columns="backend", values="value")
    print("\ngrid sweep pH, by ALK and Mg (kei_co2_python/pyco2sys should be flat across mg):")
    print(ph)


if __name__ == "__main__":
    main()
