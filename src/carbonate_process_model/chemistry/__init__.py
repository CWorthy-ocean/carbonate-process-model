"""Carbonate-chemistry engines, all implementing `base.Solver` (`co2calc`, `dose`).

  base.py                 the Solver interface, CarbonateState, units, seawater
                          composition, reagent stoichiometry (REAGENTS), Ksp*s
  kei_co2_python.py       KeiCO2PythonSolver: kei_CO2.f90's constants in numpy (default)
  kei_co2_fortran.py      KeiCO2FortranSolver: kei_CO2.f90 itself, via f2py (Makefile, _kei_co2.pyf)
  pyco2sys_backend.py     PyCO2SYSSolver
  phreeqc_backend.py      PhreeqcSolver: PHREEQC with pitzer.dat (the `phreeqc` extra: phreeqpython)
  pytzer_backend.py       PytzerSolver: Pytzer, CWTD23 Pitzer model
  marchemspec_backend.py  MarChemSpecSolver: MarChemSpec (SCOR WG145)

docs/solver_deviations.md lists how each departs from its engine's defaults.
"""
