"""The water-column model: layers of seawater, mixed vertically, with sinking particles.

`CarbonateColumnModel` is the box model (box.py) with depth. Each layer has its
own carbonate chemistry; the particles model (particles/) carries mineral
particles that dissolve, form and sink through the layers; mixing spreads
everything vertically, and the top layer exchanges CO2 with the air. With one
layer and no mixing it does what the box does (tests/column/).

    model = CarbonateColumnModel(KeiCO2PythonSolver(), dz=4.0, n_layers=30, mixed_layer_depth=20.0,
                                 particles=SizeResolvedParticles([brucite]))
    ds = model.run(days=3, dic0=2050.0, alk=2300.0, temp=15.0, sal=35.0, wind=7.0,
                   doses=[Dose(0, "Mg(OH)2", 2e-4, particles=SizeDistribution(3.0, 1.8), depth_range=(0, 4))])
    ds.to_netcdf("run.nc")

Each step of `dt` seconds, in order:

  1. forcing   take this hour's forcing (wind, mixed-layer depth, ...);
  2. doses     add the doses due: solid ones to the particles, dissolved ones
               through `Solver.dose`, each over its `Dose.depth_range`;
  3. solve     the carbonate system in every layer; record, if output is due;
  4. particles advance them for dt, adding what they released or took up to
               each layer's DIC, ALK, Ca and Mg;
  5. exchange  air-sea CO2 exchange with the top layer, from step 3's CO2;
  6. mix       vertical diffusion of every tracer and of the particles
               (`mix`: implicit, so stable for any dt, and conservative); then
               `dilution` with the water outside, as in the box.

Sub-steps. The particles see a fixed saturation while they advance, so a
mineral that grows or dissolves fast could overshoot, and even take out more
alkalinity than there is. Step 4 therefore solves the chemistry again after
advancing, and where a mineral has moved its own omega by more than
`omega_tolerance` of its distance from equilibrium (|omega - 1|, or 0.2 if
that is larger), it goes back and takes a shorter sub-step.

State, per layer. DIC, ALK, and the Ca2+, Mg2+ and silicate that doses and
particles added ("excess"), mmol/m^3, as in the box. Temperature and salinity
are given, not carried: they set the chemistry and the water's density and
viscosity, but are not mixed. Phosphate and silicate are given too. The bottom
is closed to dissolved tracers; particles sink out through it (export).

From a larger model. `water_column=` (water_column.py) takes the column's
starting DIC and ALK, and temperature, salinity, nutrients, vertical
diffusivity and mixed-layer depth through time, from a file such as MARBL's
output. DIC and ALK then evolve here: the file's later DIC and ALK (its
biology, currents and rivers) enter only as the water that `dilution` mixes in.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import xarray as xr
from scipy.linalg import solve_banded

from . import __version__
from .chemistry.base import (
    MMOL_M3_PER_MOL_KG, REAGENTS, Solver, SolverConvergenceError, reagent_changes, seawater_mol_kg, solve_near,
)
from .doses import Dose, divides, schedule_doses
from .forcing import hourly_value
from .gas_transfer import DEFAULT_GAS_TRANSFER, gas_transfer_name, piston_velocity
from .kinetics import saturation
from .particles.errors import ParticleError
from .water_column import PROFILES, WaterColumnOnGrid

#: Hourly forcing columns the column model uses (see `CarbonateColumnModel`).
COLUMN_FORCING = ("wind", "atm_co2", "atm_pressure", "mixed_layer_depth", "temp", "sal")

_SECONDS_PER_DAY = 86400.0
_TRACERS = ("dic", "alk", "ca", "mg", "si")  # rows of the solute array; ca, mg, si are excesses
_DIC, _ALK, _CA, _MG, _SI = range(5)
_RELEASED = {"DIC": _DIC, "ALK": _ALK, "Ca": _CA, "Mg": _MG}
_MIN_SUBSTEP = 0.01  # s

# name -> (units, description) of the output. Per layer:
_PROFILES = {
    "dic": ("mmol m-3", "dissolved inorganic carbon"), "alk": ("mmol m-3", "alkalinity"),
    "ca": ("mmol m-3", "total dissolved Ca"), "mg": ("mmol m-3", "total dissolved Mg"),
    "sio3": ("mmol m-3", "silicate"), "temp": ("degC", "temperature"), "sal": ("1", "salinity"),
    "kz": ("m2 s-1", "vertical diffusivity at the bottom of the layer (0 at the column's)"),
    "ph": ("1", "pH, total scale"), "pco2": ("ppm", "dry-air CO2 in equilibrium with the water, at 1 atm"),
    "co2star": ("mmol m-3", "CO2*"), "co3": ("mmol m-3", "carbonate ion"),
    "omega_aragonite": ("1", "saturation state of aragonite"), "omega_calcite": ("1", "saturation state of calcite"),
    "omega_brucite": ("1", "saturation state of brucite"),
}
# For the whole column:
_SERIES = {
    "wind": ("m s-1", "wind speed"), "atm_co2": ("ppm", "atmospheric CO2"),
    "mixed_layer_depth": ("m", "mixed-layer depth"),
    "flux": ("mmol m-2 s-1", "air-sea CO2 flux, positive into the water"),
    "uptake": ("mmol m-2", "cumulative CO2 taken up from the air"),
    "alk_dosed": ("mmol m-2", "cumulative ALK of the dissolved doses"),
}
_POPULATION_SERIES = {
    "dosed": "cumulative solid dosed", "dissolved": "cumulative solid dissolved, net of growth",
    "nucleated": "cumulative solid nucleated", "export": "cumulative solid sunk out of the bottom",
}


def layer_thicknesses(dz: float | Sequence[float], n_layers: int | None = None) -> np.ndarray:
    """Layer thicknesses (m), top to bottom: `n_layers` of thickness `dz`, or the sequence `dz`."""
    dz = np.asarray(dz, dtype=float)
    if dz.ndim == 0:
        if n_layers is None or n_layers < 1:
            raise ValueError("a single dz needs n_layers >= 1.")
        dz = np.full(n_layers, float(dz))
    elif n_layers is not None and n_layers != dz.size:
        raise ValueError(f"dz has {dz.size} layers, not n_layers={n_layers}.")
    if dz.ndim != 1 or dz.size < 1 or not np.all(dz > 0.0):
        raise ValueError("dz must be positive layer thicknesses, top to bottom.")
    return dz


def mix(values: np.ndarray, dz: np.ndarray, kz: np.ndarray, dt: float) -> np.ndarray:
    """`values` (n_layers, ...) after `dt` s of vertical diffusion, with no flux
    through the top or bottom. `kz`: m^2/s at the n_layers - 1 interfaces.
    Backward Euler: stable and non-negative for any dt, and conserves sum(values * dz)."""
    n = dz.size
    if n == 1:
        return values.copy()
    exchange = dt * kz / (0.5 * (dz[1:] + dz[:-1]))  # m
    matrix = np.zeros((3, n))
    matrix[0, 1:] = -exchange / dz[:-1]
    matrix[2, :-1] = -exchange / dz[1:]
    matrix[1] = 1.0
    matrix[1, :-1] += exchange / dz[:-1]
    matrix[1, 1:] += exchange / dz[1:]
    return solve_banded((1, 1), matrix, values.reshape(n, -1)).reshape(values.shape)


class CarbonateColumnModel:
    """A column of seawater; `run` steps it through time (see the module docstring)."""

    def __init__(
        self, solver: Solver, dz: float | Sequence[float] | None = None, n_layers: int | None = None,
        mixed_layer_depth: float | None = None, kz_mixed: float = 5e-3, kz_deep: float = 1e-5,
        particles=None, forcing=None, water_column: xr.Dataset | None = None, dilution: float = 0.0,
        dt: float = 900.0, track_cations: bool = True, transfer_velocity: float | None = None, omega_tolerance: float = 0.25,
    ):
        """`solver`: the carbonate-chemistry engine (a `chemistry.base.Solver`).
        `dz`: layer thicknesses, m, top to bottom; or one thickness, for
        `n_layers` equal layers; or None, for the layers of `water_column`.
        `mixed_layer_depth`: m (default: the whole column). `kz_mixed`, `kz_deep`: vertical diffusivity at the layer
        interfaces above it, and at and below it, m^2/s.
        `particles`: a `coupling.SizeResolvedParticles`, or None. `dt`, `track_cations`
        and `transfer_velocity`: as for `CarbonateBoxModel`. `omega_tolerance`: see
        "Sub-steps" in the module docstring.

        `forcing`: hourly forcing (`forcing.load_forcing`), or None. Any of
        `COLUMN_FORCING`, each in place of the constant of that name while it
        is given; `temp` and `sal` apply to the mixed layer only.

        `water_column`: the water and physics from a file
        (`water_column.load_roms_column` or `load_water_column`), interpolated
        to these layers and to each hour. What it has takes the place of
        `run`'s argument of that name, and its `kz` that of `kz_mixed` and
        `kz_deep`. Where `forcing` has a value too, `forcing` is used.

        `dilution`: per day, the rate of mixing with the water outside the
        column: `water_column`'s DIC and ALK at the time if it has them, else
        the starting water; no particles or excess."""
        own_layers = dz is None
        if own_layers:
            if water_column is None or "layer_thickness" not in water_column:
                raise ValueError("give dz, or a water_column with layer_thickness.")
            dz = water_column["layer_thickness"].values
        self.dz = layer_thicknesses(dz, n_layers)
        self.depth_edges = np.concatenate([[0.0], np.cumsum(self.dz)])
        self.depth = 0.5 * (self.depth_edges[1:] + self.depth_edges[:-1])  # layer centres, m
        if dt <= 0.0 or not (divides(dt, 3600.0) or divides(3600.0, dt)):
            raise ValueError(f"dt must divide an hour or be a whole number of hours, not {dt} s.")
        if kz_mixed < 0.0 or kz_deep < 0.0:
            raise ValueError("kz_mixed and kz_deep must be >= 0.")
        if dilution < 0.0:
            raise ValueError(f"dilution is a rate and must be >= 0, not {dilution}.")
        if not omega_tolerance > 0.0:
            raise ValueError(f"omega_tolerance must be > 0, not {omega_tolerance}.")
        if forcing is not None:
            refused = [c for c in ("dic", "alk", "po4", "sio3", "dic_background", "alk_background") if c in forcing]
            if refused:
                raise ValueError(f"the column model can't be forced with {refused}; it takes {list(COLUMN_FORCING)}.")
        self.solver = solver
        self.mixed_layer_depth = float(self.depth_edges[-1]) if mixed_layer_depth is None else mixed_layer_depth
        if not self.mixed_layer_depth > 0.0:
            raise ValueError(f"mixed_layer_depth must be > 0, not {mixed_layer_depth}.")
        if mixed_layer_depth is not None and water_column is not None and "mixed_layer_depth" in water_column:
            raise ValueError("the water_column has a mixed_layer_depth; don't give another.")
        self.kz_mixed, self.kz_deep = kz_mixed, kz_deep
        # On the file's own layers its values are each layer's, wherever in the layer it puts them.
        self.water_column = None if water_column is None else WaterColumnOnGrid(
            water_column, water_column["depth"].values if own_layers else self.depth, self.depth_edges[1:-1])
        self.dilution_fraction = 1.0 - math.exp(-dilution * dt / _SECONDS_PER_DAY)  # per step: exact for any dt
        self.particles = particles
        self.forcing = forcing
        self.dt = dt
        self.track_cations = track_cations
        self.transfer_velocity = transfer_velocity
        self.omega_tolerance = omega_tolerance

    def run(
        self, days: float, dic0=None, alk=None, temp=None, sal=None, wind: float | None = None, po4=None, sio3=None,
        atm_co2: float | None = None, atm_pressure: float | None = None, wshgt: float = 10.0, schmidt_model: int = 2,
        piston_model: str | int = DEFAULT_GAS_TRANSFER, doses: Sequence[Dose] = (), output_every: float = 3600.0,
    ) -> xr.Dataset:
        """Run for `days` days; returns an xarray Dataset (units in its attributes).

        `dic0`, `alk` (mmol/m^3, the starting water), `temp`, `sal`, `po4` and
        `sio3` are each one value, or one per layer. Each must be left out if the model's
        `water_column` has it, and given if not (defaults: `po4` and `sio3` 0,
        `atm_co2` 420, `atm_pressure` 1). The other arguments are as for
        `CarbonateBoxModel.run`. `output_every`: s between outputs, a whole
        number of steps; the start and the end are always included.

        The Dataset has profiles on (`time`, `depth`), totals for the column on
        `time` (per m^2), and, with particles, number and amount on (`time`,
        `population`, `depth`, `radius`). Each output is the state after any
        doses due then. `flux` is the flux at that time. A dose due exactly at
        the end is not added."""
        dt, nl = self.dt, self.dz.size
        if not divides(dt, days * _SECONDS_PER_DAY):
            raise ValueError(f"dt={dt} s doesn't divide {days} days into whole steps.")
        if output_every <= 0.0 or not divides(dt, output_every):
            raise ValueError(f"output_every={output_every} s is not a whole number of steps of dt={dt} s.")
        n_steps, every = round(days * _SECONDS_PER_DAY / dt), round(output_every / dt)
        doses_by_step = schedule_doses(doses, dt, self.particles)
        given = self._given(dict(dic=dic0, alk=alk, temp=temp, sal=sal, po4=po4, sio3=sio3, wind=wind,
                                 atm_co2=atm_co2, atm_pressure=atm_pressure))
        gas = dict(wshgt=wshgt, schmidt_model=schmidt_model, piston_model=piston_model)
        forcing_by_hour = {} if self.forcing is None else self.forcing.to_dict("index")

        solutes = np.zeros((nl, len(_TRACERS)))
        solutes[:, _DIC], solutes[:, _ALK] = given["dic"], given["alk"]
        if self.particles is not None:
            self.particles.reset(self.dz)
            n_pop = len(self.particles.populations)
            totals = {name: np.zeros(n_pop) for name in _POPULATION_SERIES}  # mmol/m^2
        else:
            totals = {}
        ph, uptake, alk_dosed = None, 0.0, 0.0
        self._substep = dt
        outputs, marks, hour = [], [], None

        for step in range(n_steps + 1):
            time = step * dt
            # 1. forcing
            hour_index = math.floor(time / 3600.0 + 1e-9)
            if hour is None or hour["index"] != hour_index:
                hour = self._conditions(hour_index, forcing_by_hour.get(hour_index), given)

            # 2. doses
            if step < n_steps:
                for d in doses_by_step.get(step, ()):
                    alk_before = solutes[:, _ALK] @ self.dz
                    amount = self._add_dose(d, solutes, hour, ph, totals)
                    alk_dosed += solutes[:, _ALK] @ self.dz - alk_before
                    marks.append((time, d.reagent, amount, d.particles is not None))

            # 3. solve
            state = self._solve(solutes, hour, ph)
            transfer = self.transfer_velocity if self.transfer_velocity is not None else piston_velocity(
                hour["wind"], float(hour["temp"][0]), float(hour["sal"][0]), **gas)
            flux = transfer * float(state.dco2star[0])
            if step % every == 0 or step == n_steps:
                outputs.append(self._record(time, solutes, state, hour, totals,
                                            dict(flux=flux, uptake=uptake, alk_dosed=alk_dosed)))
            if step == n_steps:
                break

            # 4. particles
            if self.particles is not None:
                state = self._advance_particles(solutes, state, hour, totals, time)
            ph = state.ph

            # 5. exchange
            solutes[0, _DIC] += flux * dt / self.dz[0]
            uptake += flux * dt

            # 6. mix
            solutes = mix(solutes, self.dz, hour["kz"], dt)
            if self.particles is not None:
                held = self.particles.state
                for a in (held.N, held.M):  # (population, layer, bin); clip only rounding below zero
                    a[...] = np.maximum(np.moveaxis(mix(np.moveaxis(a, 1, 0), self.dz, hour["kz"], dt), 0, 1), 0.0)
            if self.dilution_fraction > 0.0:
                outside = np.zeros_like(solutes)
                outside[:, _DIC], outside[:, _ALK] = hour["dic"], hour["alk"]
                solutes += self.dilution_fraction * (outside - solutes)
                if self.particles is not None:
                    self.particles.dilute(self.dilution_fraction)

        name = "fixed" if self.transfer_velocity is not None else gas_transfer_name(piston_model)
        return self._dataset(outputs, marks, name)

    # ------------------------------------------------------------------ one step

    def _profile(self, name: str, value) -> np.ndarray:
        """`value` as one number per layer."""
        value = np.asarray(value, dtype=float)
        if value.shape not in ((), (self.dz.size,)):
            raise ValueError(f"{name} must be one value or one per layer ({self.dz.size}), not shape {value.shape}.")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite.")
        return np.broadcast_to(value, (self.dz.size,)).copy()

    def _given(self, arguments: dict) -> dict:
        """The run's starting water and constants: `run`'s `arguments`, and the
        `water_column`'s first values for what it has."""
        column = {} if self.water_column is None else self.water_column.at(0.0)
        twice = [n for n, v in arguments.items() if v is not None and n in column]
        if twice:
            raise ValueError(f"{twice} are in the water_column; don't give them to run() too.")
        defaults = dict(po4=0.0, sio3=0.0, atm_co2=420.0, atm_pressure=1.0)
        given = {**defaults, **{n: v for n, v in arguments.items() if v is not None}, **column}
        given.setdefault("mixed_layer_depth", self.mixed_layer_depth)
        if self.forcing is not None and "wind" in self.forcing:
            given.setdefault("wind", math.nan)  # must then be forced in every hour
        missing = [{"dic": "dic0"}.get(n, n) for n in ("dic", "alk", "temp", "sal", "wind") if n not in given]
        if missing and not (missing == ["wind"] and self.transfer_velocity is not None):
            raise ValueError(f"run() needs {missing}: they are not in a water_column.")
        given.setdefault("wind", math.nan)  # unused with a fixed transfer_velocity
        return {n: self._profile(n, v) if n in PROFILES else v for n, v in given.items()}

    def _conditions(self, index: int, row, given: dict) -> dict:
        """The conditions in hour `index`: `forcing` (its `row`, or None) over the `water_column` over `given`."""
        hour = dict(given, index=index)
        if self.water_column is not None:
            hour.update(self.water_column.at(index / 24.0))
        for name in ("wind", "atm_co2", "atm_pressure", "mixed_layer_depth"):
            hour[name] = float(hourly_value(row, name, hour[name]))
        if math.isnan(hour["wind"]) and self.transfer_velocity is None:
            raise ValueError(f"no wind for hour {index}: give run() a wind, or force it in every hour.")
        mld = hour["mixed_layer_depth"]
        for name in ("temp", "sal"):
            forced = hourly_value(row, name, None)
            if forced is not None:
                hour[name] = np.where(self.depth < mld, float(forced), hour[name])
        if "kz" not in hour:
            hour["kz"] = np.where(self.depth_edges[1:-1] < mld, self.kz_mixed, self.kz_deep)
        background = seawater_mol_kg(hour["sal"])
        hour["ca"], hour["mg"] = (background[c] * MMOL_M3_PER_MOL_KG for c in ("Ca", "Mg"))
        return hour

    def _water(self, solutes: np.ndarray, hour: dict) -> dict:
        """Keyword arguments for the solver: each one value per layer."""
        return dict(dic=solutes[:, _DIC], alk=solutes[:, _ALK], temp=hour["temp"], sal=hour["sal"], po4=hour["po4"],
                    sio3=hour["sio3"] + solutes[:, _SI], ca=(hour["ca"] + solutes[:, _CA]) / MMOL_M3_PER_MOL_KG,
                    mg=(hour["mg"] + solutes[:, _MG]) / MMOL_M3_PER_MOL_KG, atm_co2=hour["atm_co2"],
                    atm_pressure=hour["atm_pressure"])

    def _solve(self, solutes: np.ndarray, hour: dict, ph):
        return self.solver.co2calc_layers(ph_prev=ph, **self._water(solutes, hour))

    def dose_range(self, d: Dose, mixed_layer_depth: float) -> tuple[float, float]:
        """Where dose `d` goes, (top, bottom) in m: its `depth_range`, or the mixed layer. Raises if
        that isn't within the column."""
        bottom_of_column = self.depth_edges[-1]
        top, bottom = d.depth_range if d.depth_range is not None else (0.0, min(mixed_layer_depth, bottom_of_column))
        if not 0.0 <= top < bottom <= bottom_of_column * (1.0 + 1e-12):
            raise ValueError(f"dose depth_range {top, bottom} m must lie within the column, 0 to {bottom_of_column:g} m.")
        return top, bottom

    def _add_dose(self, d: Dose, solutes: np.ndarray, hour: dict, ph, totals: dict) -> float:
        """Add one step's part of dose `d` over its depth range; returns the mmol/m^2 of reagent."""
        top, bottom = self.dose_range(d, hour["mixed_layer_depth"])
        overlap = np.minimum(self.depth_edges[1:], bottom) - np.maximum(self.depth_edges[:-1], top)
        moles = d.moles_per_kg * np.maximum(overlap, 0.0) / self.dz  # mol/kg in each layer
        if d.particles is not None:
            i = self.particles.population(d.population or d.reagent)
            for k in np.flatnonzero(moles):
                self.particles.dose(i, moles[k], d.particles, layer=int(k))
            amount = float(moles @ self.dz) * MMOL_M3_PER_MOL_KG
            totals["dosed"][i] += amount
            return amount
        water = self._water(solutes, hour)
        for k in np.flatnonzero(overlap > 0.0):
            share = overlap[k] / self.dz[k]
            state = solve_near(self.solver.dose, None if ph is None else float(ph[k]), dict(
                {name: float(np.broadcast_to(v, self.dz.shape)[k]) for name, v in water.items()},
                reagent=d.reagent, moles_per_kg=float(moles[k]),
                alk_equiv=None if d.alk_equiv is None else d.alk_equiv * share, dic_equiv=d.dic_equiv * share))
            solutes[k, _DIC], solutes[k, _ALK] = state.dic, state.alk
            if d.reagent in REAGENTS:
                solutes[k, _SI] += reagent_changes(d.reagent, moles[k])["Si"] * MMOL_M3_PER_MOL_KG
            if self.track_cations:
                solutes[k, _CA], solutes[k, _MG] = state.ca - hour["ca"][k], state.mg - hour["mg"][k]
        return float(moles @ self.dz) * MMOL_M3_PER_MOL_KG

    def _advance_particles(self, solutes: np.ndarray, state, hour: dict, totals: dict, time: float):
        """Advance the particles `dt`, in sub-steps (see the module docstring);
        updates `solutes` and `totals` in place and returns the last solved state."""
        held = self.particles.state
        left = self.dt
        while left > 1e-9 * self.dt:
            h = min(self._substep, left)
            before = held.N.copy(), held.M.copy(), held.progress.copy()
            problem = None
            try:
                result = self.particles.step_layers(state, hour["temp"], hour["sal"], h)
                trial = solutes.copy()
                for species, change in result.solute_change.items():
                    if self.track_cations or species in ("DIC", "ALK"):
                        trial[:, _RELEASED[species]] += 1e3 * change
                if np.any(trial[:, _DIC] <= 0.0):
                    raise SolverConvergenceError("the particles took up more DIC than there is.")
                new_state = self._solve(trial, hour, state.ph)
                overshoot = self._overshoot(state, new_state, result)
            except (SolverConvergenceError, ParticleError) as error:
                problem, overshoot = error, 10.0
            if overshoot > 1.0:  # go back and take a shorter sub-step
                held.N[...], held.M[...], held.progress[...] = before
                if h <= _MIN_SUBSTEP:
                    raise RuntimeError(f"a mineral changes the chemistry too fast to follow at {time / 86400.0:.3f} days, "
                                       f"even in {h:g} s sub-steps.") from problem
                self._substep = max(_MIN_SUBSTEP, h * max(0.1, 0.8 / overshoot))
                continue
            solutes[...] = trial
            state = new_state
            for i, p in enumerate(self.particles.populations):
                d = result.diagnostics[p.label]
                totals["export"][i] += 1e3 * result.export[p.label]
                totals["dissolved"][i] += 1e3 * float((d["dissolved_mol"] - d["clipped_mol"]) @ self.dz)
                totals["nucleated"][i] += 1e3 * float(d["nucleated_mol"] @ self.dz)
            left -= h
            if h == self._substep or overshoot > 0.5:
                self._substep = min(self.dt, h * min(2.0, 0.8 / max(overshoot, 1e-9)))
        return state

    def _overshoot(self, old, new, result) -> float:
        """The largest change a mineral made to its own omega, over what `omega_tolerance` allows."""
        worst = 0.0
        for p in self.particles.populations:
            d = result.diagnostics[p.label]
            active = np.abs(d["dissolved_mol"]) + d["nucleated_mol"] > 1e-9  # mol/m^3
            if active.any():
                a, b = (saturation(s, p.mineral)[active] / p.solubility_factor for s in (old, new))
                allowed = self.omega_tolerance * np.maximum(np.abs(a - 1.0), 0.2)
                worst = max(worst, float(np.max(np.abs(b - a) / allowed)))
        return worst

    # -------------------------------------------------------------------- output

    def _record(self, time: float, solutes: np.ndarray, state, hour: dict, totals: dict, series: dict) -> dict:
        out = dict(
            time=time, dic=solutes[:, _DIC], alk=solutes[:, _ALK], ca=hour["ca"] + solutes[:, _CA],
            mg=hour["mg"] + solutes[:, _MG], sio3=hour["sio3"] + solutes[:, _SI], temp=hour["temp"], sal=hour["sal"],
            kz=np.append(hour["kz"], 0.0), ph=state.ph, pco2=state.pco2surf, co2star=state.co2star, co3=state.co3,
            omega_aragonite=state.omega_aragonite, omega_calcite=state.omega_calcite,
            omega_brucite=state.omega_brucite, wind=hour["wind"], atm_co2=hour["atm_co2"],
            mixed_layer_depth=hour["mixed_layer_depth"], **series,
            **{f"particle_{name}": v for name, v in totals.items()})
        if self.particles is not None:
            held = self.particles.state
            mw = np.array([m.molar_mass for m in self.particles.minerals])
            out["particle_number"], out["particle_amount"] = held.N, 1e3 * held.M / mw[:, None, None]
        return {name: np.array(v, dtype=float) for name, v in out.items() if v is not None}

    def _dataset(self, outputs: list[dict], marks: list, gas_transfer: str) -> xr.Dataset:
        def stack(name):
            return np.array([o[name] for o in outputs])

        ds = xr.Dataset(coords={
            "time": ("time", stack("time") / _SECONDS_PER_DAY, dict(long_name="time since the start", units="days")),
            "depth": ("depth", self.depth, dict(long_name="depth of the layer centre", units="m", positive="down")),
            "layer_thickness": ("depth", self.dz, dict(units="m")),
        })
        for name, (units, text) in _PROFILES.items():
            if name in outputs[0]:
                ds[name] = (("time", "depth"), stack(name), dict(units=units, long_name=text))
        for name, (units, text) in _SERIES.items():
            ds[name] = ("time", stack(name), dict(units=units, long_name=text))
        if self.particles is not None:
            column = self.particles.column
            ds = ds.assign_coords(
                population=("population", [p.label for p in self.particles.populations]),
                mineral=("population", [p.mineral for p in self.particles.populations]),
                molar_mass=("population", [m.molar_mass for m in self.particles.minerals], dict(units="g mol-1")),
                radius=("radius", column.bins.r.copy(),
                        dict(long_name="particle radius, centre of the size bin", units="um")),
                radius_lower=("radius", column.r_edges[:-1], dict(units="um")),
                radius_upper=("radius", column.r_edges[1:], dict(units="um")))
            dims = ("time", "population", "depth", "radius")
            ds["particle_number"] = (dims, stack("particle_number"), dict(units="m-3", long_name="particles in the size bin"))
            ds["particle_amount"] = (dims, stack("particle_amount"),
                                     dict(units="mmol m-3", long_name="mineral in the size bin's particles"))
            for name, text in _POPULATION_SERIES.items():
                ds[f"particle_{name}"] = (("time", "population"), stack(f"particle_{name}"),
                                          dict(units="mmol m-2", long_name=text))
        if marks:  # one entry per dose and step it was added in
            t, reagent, amount, solid = zip(*marks)
            ds["dose_time"] = ("dose", np.array(t) / _SECONDS_PER_DAY, dict(units="days"))
            ds["dose_reagent"] = ("dose", list(reagent))
            ds["dose_amount"] = ("dose", np.array(amount), dict(units="mmol m-2", long_name="reagent added"))
            ds["dose_solid"] = ("dose", np.array(solid, dtype="int8"), dict(long_name="1: as particles; 0: dissolved"))
        ds.attrs = dict(title="carbonate_process_model water column", model_version=__version__,
                        engine=type(self.solver).__name__, gas_transfer=gas_transfer, dt=self.dt)
        return ds


def column_additional_uptake(model: CarbonateColumnModel, **run_kwargs) -> xr.Dataset:
    """A dosed column run (`run_kwargs` with doses) against the same run without
    them: `box.additional_uptake` for the column, per m^2. The same names mean
    the same things; `alk_retained` is the ALK in the whole column."""
    dosed = model.run(**run_kwargs)
    baseline = model.run(**{**run_kwargs, "doses": ()})
    released, added = dosed.alk_dosed.copy(), dosed.alk_dosed[-1].item()
    if model.particles is not None:
        for p in model.particles.populations:
            of = dosed.sel(population=p.label)
            solid = of.particle_dosed[-1].item()
            if solid > 0.0:
                alk_per_mol = reagent_changes(p.mineral, 1.0)["ALK"]
                added += alk_per_mol * solid
                released = released + alk_per_mol * of.particle_dissolved.drop_vars(("population", "mineral", "molar_mass"))
    extra = dosed.uptake - baseline.uptake
    out = xr.Dataset({
        "alk_added": xr.full_like(dosed.uptake, added), "alk_released": released,
        "alk_retained": ((dosed.alk - baseline.alk) * dosed.layer_thickness).sum("depth"),
        "additional_uptake": extra, "efficiency": extra / added, "efficiency_released": extra / released.where(released > 0.0),
    })
    for name in out:
        out[name].attrs = dict(units="mol C per mol ALK" if name.startswith("efficiency") else "mmol m-2")
    return out
