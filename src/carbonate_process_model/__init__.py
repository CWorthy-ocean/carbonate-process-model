"""carbonate_process_model: seawater carbonate chemistry, a box model, a water-column
model, and mineral particles that precipitate, dissolve and sink.

Where things are:
  box.py          the box and its time step (CarbonateBoxModel, Dose); start here
  column.py       the water column: the box with depth (CarbonateColumnModel)
  water_column.py its starting water and mixing from files (ROMS-MARBL output and others)
  doses.py        doses of reagents (Dose), for both
  blueprint.py    the box or the column model run from one YAML file
  chemistry/      the carbonate-chemistry engines (pH, CO2*, saturation states)
  kinetics.py     MineralKinetics: single-size precipitation and dissolution (`minerals=`),
                  and the mineral data (data/rate_parameters.csv) both particle options use
  particles/      the particles model: size-resolved particles in a water column; host-agnostic
  coupling.py     the coupler: drives the particles model from the box and the column (`particles=`)
  viz/            movies of a particles run (needs the `viz` extra)
  gas_transfer.py, forcing.py, comparison.py   air-sea exchange, hourly forcing, engine comparisons

The box's carbonate chemistry started as a Python port of Ben Saenz's KEI
kei_CO2.f90 module (see reference_fortran/).
"""

__version__ = "0.1.0"
