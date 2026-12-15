"""The particles model: a size-spectrum model of mineral particles in a water column.

Particles of one or more minerals (brucite, calcite, aragonite) are held as
number N and mass M per depth layer and size bin. They sink, dissolve or
grow, fragment, aggregate and nucleate; a host model supplies the chemistry
and receives the dissolved species exchanged.

Modules:
  column.py     host coupling: ParticleColumn, ParticleChemistry, ParticleState, ParticleStepResult;
                induction-time nucleation (per-layer progress, seeding)
  minerals.py   Mineral, RateLaw, Nucleation (power, CNT, induction time);
                brucite(), calcite(), aragonite()
  solver.py     the engine: advance_column (one column, one time step, with the
                host's omega, dr/dt and per-layer Fluid); solve_column (built-in brucite chemistry)
  processes.py  rates of sinking, fragmentation, aggregation, nucleation (each
                layer's own water), and the size-advection remap for dissolution
                and growth
  spectrum.py   the power-law spectrum n(r) in each bin and its fit to (N, M)
  chemistry.py  built-in seawater chemistry: Kw, hydroxide, brucite Ksp* and omega
  seawater.py   seawater density and viscosity from T and S: fluid_from_ts -> Fluid
  types.py      data containers: Params, Grid, Env, Fluid, Bins, State, Tendency, Budget
  constants.py  physical constants and default parameter values
  errors.py     ParticleError
  namelist.py   read a run from a namelist (read_input); write_state

This subpackage imports nothing from the rest of carbonate_process_model
(tests/coupling/test_boundary.py checks), so any host can drive it through
column.py. It has a Fortran counterpart in ucla-roms;
docs/particles_fortran_divergences.md lists every deliberate change from it.
"""

from .column import ParticleChemistry, ParticleState, ParticleColumn, ParticleStepResult
from .errors import ParticleError
from .minerals import (NUC_CNT, NUC_INDUCTION, NUC_POWER, Mineral, Nucleation, RateLaw,
                       aragonite, brucite, calcite)
from .solver import default_params, solve_column
from .types import Params

__all__ = [
    "ParticleChemistry", "ParticleState", "ParticleColumn", "ParticleError", "ParticleStepResult",
    "Mineral", "Nucleation", "RateLaw", "NUC_POWER", "NUC_CNT", "NUC_INDUCTION", "aragonite", "brucite", "calcite",
    "Params", "default_params", "solve_column",
]
