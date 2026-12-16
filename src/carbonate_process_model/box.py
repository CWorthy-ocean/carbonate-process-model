"""The carbonate box model: a well-mixed box of seawater stepped through time.

Each step of `dt` seconds (default 15 min), `CarbonateBoxModel.run` does, in order:

  1. forcing   take this hour's forcing (temperature, wind, ...; a forced
               DIC or ALK overwrites the state);
  2. doses     add the doses due this step: solid ones (`Dose.particles`) go
               to the size-resolved particles, dissolved ones through
               `Solver.dose`, which changes ALK, DIC, Ca, Mg and Si at once;
  3. solve     solve the carbonate system (pH, CO2*, saturation states);
  4. particles [with `particles=`] advance the size-resolved
               particles for dt under that chemistry, and add what they
               released or took up to DIC, ALK, Ca and Mg (operator split);
  5. exchange  air-sea CO2 exchange and dilution toward the background
               water; with `minerals=` (`kinetics.MineralKinetics`), these
               are integrated together with precipitation and dissolution
               of a single-size particle population (`kinetics.integrate`);
               without, explicitly. Size-resolved particles are diluted too;
  6. record    one output row: the state at the start of the step.

State. DIC and ALK, and the Ca2+, Mg2+ and silicate added by doses
("excess"), in mmol/m^3. Ca2+ and Mg2+ are each hour's salinity-scaled
seawater value (`chemistry.base.seawater_mol_kg`, or `run()`'s `ca`/`mg`) plus the
excess -- the split a 4D ocean model would use. `track_cations=False` drops
the excess, as MARBL does: doses and particles change ALK and DIC only.
Silicate is always carried (MARBL has an SiO3 tracer).

Dilution. `dilution` is a rate (per day): each step mixes in the fraction
1 - exp(-dilution * dt / 1 day) of the background water (`run()`'s
`dic_background`/`alk_background`, by default the initial values; zero
excess).

Forcing. `forcing` (see forcing.load_forcing) overrides per hour, one column
at a time, held through the hour when `dt` is shorter: wind, temp, sal, po4,
sio3, atm_co2, atm_pressure, dic_background, alk_background. `dic`/`alk` in
forcing set the state directly; that hour skips exchange and dilution for
the forced variable (a forced DIC still reports the `flux` it would take, as
a diagnostic), and the next hour carries on from the forced value.

Particles: two options. `minerals=` (`kinetics.MineralKinetics`) is one
population of equal spheres per mineral, nucleating by an induction time and
lost at a fitted first-order rate. `particles=` (`coupling.SizeResolvedParticles`)
is the particles model: a size spectrum per mineral that nucleates, grows, dissolves,
aggregates, fragments and sinks out of the box; it also takes solid doses.
See the README's "Particles" section for when to use which.

The coupler (`self.particles`, a `coupling.SizeResolvedParticles`) is called
only here: `reset` at the start of `run` (and `population`, to check each solid dose's target),
`dose` in step 2 (`_add_solid_doses`), `step` in step 4 (`_step_particles`),
`dilute` in step 5 (`_exchange_and_dilute`) and `record` in step 6.
Without `particles=` none of these is called.

`additional_uptake` compares a dosed run with its no-dose counterfactual.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Sequence

import numpy as np
import pandas as pd

from .gas_transfer import DEFAULT_GAS_TRANSFER, gas_transfer_name, piston_velocity
from .kinetics import MineralKinetics, integrate
from .chemistry.base import (
    MMOL_M3_PER_MOL_KG, REAGENTS, T0_KELVIN, Solver, reagent_changes, seawater_mol_kg, solve_near,
)

_SECONDS_PER_DAY = 86400.0

def _divides(a: float, b: float) -> bool:
    """Whether `b` is a whole multiple of `a` (to rounding)."""
    ratio = b / a
    return abs(ratio - round(ratio)) < 1e-9 * max(1.0, abs(ratio))


def _hourly(row, name, default):
    """`row[name]` if forcing supplies it for this hour, else `default`."""
    if row is None:
        return default
    value = row.get(name)
    return value if pd.notna(value) else default


@dataclass(frozen=True)
class Dose:
    """`moles_per_kg` (mol per kg seawater) of `reagent` added from
    `start_hour` (hours since the run began) at a constant rate over
    `duration_hours`, in equal parts each step; `duration_hours=0` adds it
    all in one step (see `Solver.dose`). A reagent not in `base.REAGENTS`
    needs `alk_equiv` (and `dic_equiv` if it adds carbon), the whole dose's
    ALK and DIC in mmol/m^3.

    With `particles` (a `particles.SizeDistribution`) the reagent is added as
    solid particles of that size to the model's `particles` populations
    (`population` names one; by default the only one of that mineral). It
    then changes ALK, DIC and the cations only as it dissolves, and is not
    counted in `alk_dose`. Without it, the reagent dissolves at once.

    `depth_range` (top, bottom; m) is for `CarbonateColumnModel` only: where in
    the column the dose goes, mixed evenly at `moles_per_kg` through that
    range. By default, the mixed layer."""

    start_hour: float
    reagent: str
    moles_per_kg: float
    duration_hours: float = 0.0
    alk_equiv: float | None = None
    dic_equiv: float = 0.0
    particles: object = None  # particles.SizeDistribution
    population: str | None = None
    depth_range: tuple[float, float] | None = None


def schedule_doses(doses: Sequence[Dose], dt: float, particles=None) -> dict[int, list[Dose]]:
    """Each dose split into equal parts, one per step of `dt` s it spans, keyed by
    step. `particles`: the model's `SizeResolvedParticles`, which a solid dose needs."""
    doses_by_step: dict[int, list[Dose]] = {}
    for d in doses:
        if d.particles is not None:
            if particles is None:
                raise ValueError(f"dose of {d.reagent} has particles but the model has no particles=.")
            particles.population(d.population or d.reagent)  # raises if there is no match
        if not _divides(dt, d.start_hour * 3600.0) or (
                d.duration_hours and not _divides(dt, d.duration_hours * 3600.0)):
            raise ValueError(f"dose starting at hour {d.start_hour} for {d.duration_hours} h "
                             f"doesn't fall on steps of dt={dt} s.")
        parts = max(1, round(d.duration_hours * 3600.0 / dt))
        first_step = round(d.start_hour * 3600.0 / dt)
        for k in range(parts):
            doses_by_step.setdefault(first_step + k, []).append(
                replace(d, moles_per_kg=d.moles_per_kg / parts,
                        alk_equiv=None if d.alk_equiv is None else d.alk_equiv / parts,
                        dic_equiv=d.dic_equiv / parts))
    return doses_by_step


@dataclass
class _Box:
    """The box's state, mmol/m^3: DIC, ALK and the Ca2+, Mg2+, silicate added by doses."""

    dic: float
    alk: float
    ca_excess: float = 0.0
    mg_excess: float = 0.0
    si_excess: float = 0.0


@dataclass(frozen=True)
class _Hour:
    """One hour's conditions: forcing (or `run()`'s constants) and the background cations."""

    temp: float
    sal: float
    wind: float
    po4: float
    sio3: float
    atm_co2: float
    atm_pressure: float
    b: float | None  # total borate override, mol/kg
    forced_dic: float | None
    forced_alk: float | None
    dic_background: float
    alk_background: float
    ca_background: float  # mmol/m^3
    mg_background: float  # mmol/m^3

    def cations(self, ca_excess, mg_excess) -> dict[str, float]:
        """Total Ca2+ and Mg2+, mol/kg, for the solver."""
        return dict(ca=(self.ca_background + ca_excess) / MMOL_M3_PER_MOL_KG,
                    mg=(self.mg_background + mg_excess) / MMOL_M3_PER_MOL_KG)

    def solver_inputs(self, box: _Box) -> dict:
        """Keyword arguments for `Solver.co2calc`/`dose` for the box in this hour."""
        return dict(dic=box.dic, alk=box.alk, temp=self.temp, sal=self.sal, po4=self.po4,
                    sio3=self.sio3 + box.si_excess, atm_co2=self.atm_co2, atm_pressure=self.atm_pressure,
                    b=self.b, **self.cations(box.ca_excess, box.mg_excess))


class CarbonateBoxModel:
    """A well-mixed box of seawater; `run` steps it through time (see the
    module docstring for the step and its options)."""

    def __init__(
        self, solver: Solver, forcing=None, cell_depth: float = 5.0, dilution: float = 0.0,
        track_cations: bool = True, dt: float = 900.0, minerals: Sequence[MineralKinetics] = (),
        transfer_velocity: float | None = None, particles=None,
    ):
        """`solver`: the carbonate-chemistry engine (a `chemistry.base.Solver`).
        `forcing`: hourly forcing (`forcing.load_forcing`), or None.
        `cell_depth`: box depth, m. `dilution`: mixing rate toward the
        end-member, per day (>= 0).
        `track_cations`: carry the dosed Ca2+/Mg2+ as excess tracers (True),
        or drop them as MARBL does (False). `dt`: step length, seconds; it
        must divide an hour or be a whole number of hours, so steps line up
        with the hourly forcing. `minerals`: precipitation/dissolution
        kinetics, one `MineralKinetics` per mineral. `transfer_velocity`: a
        fixed gas-transfer velocity (m/s) in place of the wind-driven one, for
        tanks and bubbled aquaria. `particles`: a `coupling.SizeResolvedParticles`
        for size-resolved particles (the particles model). See the module docstring."""
        if dilution < 0.0:
            raise ValueError(f"dilution is a rate and must be >= 0, not {dilution}.")
        if dt <= 0.0 or not (_divides(dt, 3600.0) or _divides(3600.0, dt)):
            raise ValueError(f"dt must divide an hour or be a whole number of hours, not {dt} s.")
        self.solver = solver
        self.forcing = forcing
        self.cell_depth = cell_depth
        self.track_cations = track_cations
        self.dt = dt
        self.minerals = tuple(minerals)
        self.transfer_velocity = transfer_velocity
        self.particles = particles
        self.dilution_rate = dilution / _SECONDS_PER_DAY  # 1/s
        # The fraction of background water mixed in per step: exact for any dt.
        self.dilution_fraction = 1.0 - math.exp(-dilution * dt / _SECONDS_PER_DAY)

    def run(
        self,
        days: int,
        dic0: float,
        alk: float,
        temp: float,
        sal: float,
        wind: float,
        po4: float = 0.0,
        sio3: float = 0.0,
        atm_co2: float = 420.0,
        atm_pressure: float = 1.0,
        wshgt: float = 10.0,
        schmidt_model: int = 2,
        piston_model: str | int = DEFAULT_GAS_TRANSFER,
        mg: float | None = None,
        ca: float | None = None,
        b: float | None = None,
        dic_background: float | None = None,
        alk_background: float | None = None,
        doses: Sequence[Dose] = (),
    ) -> pd.DataFrame:
        """Run the model for `days` days in steps of `dt` and return a
        results DataFrame, one row per step.

        `dic0`/`alk` are the initial state. `dic_background`/`alk_background`
        are the dilution end-member, defaulting to `dic0`/`alk`. `mg`/`ca`/`b` (mol/kg
        seawater) replace the salinity-scaled background in every solve; see
        `Solver.co2calc` for which backends use them. `piston_model` picks the
        wind-driven gas transfer by name from `gas_transfer.GAS_TRANSFER_MODELS`
        (default Wanninkhof 2014); the `gas_transfer` column records it, or
        "fixed" where the model has a `transfer_velocity`. Each dose's start and
        duration (may be fractional hours) must fall on steps. Each row has the step's start
        `time` (s) and `hour`; its inputs; and the state at the start of the
        step (post-dose at a dose step): `dic`, `alk`, `ca`, `mg` and `sio3`
        (mmol/m^3), every other `CarbonateState` field, with any uncertainties
        as `u_<field>` columns, and the cumulative CO2 `uptake` so far
        (mmol/m^3). `flux` is the step's mean air-sea flux (mmol/m^2/s, positive
        into the water; at the step's start, and diagnostic only, where DIC is forced) and
        `alk_dose` the ALK added by doses at that step (mmol/m^3).
        With `minerals`, each also has `<mineral>_n` (particles per kg),
        `<mineral>_m` (solid, mmol/m^3) and `<mineral>_progress` at the start
        of the step. With `particles`, each also has the `particles_<population>_*`
        columns of `SizeResolvedParticles.record` at the start of the step.
        """
        if not _divides(self.dt, days * _SECONDS_PER_DAY):
            raise ValueError(f"dt={self.dt} s doesn't divide {days} days into whole steps.")
        if any(d.depth_range is not None for d in doses):
            raise ValueError("depth_range places a dose in a water column (CarbonateColumnModel); the box has no depth.")
        doses_by_step = schedule_doses(doses, self.dt, self.particles)
        constants = dict(temp=temp, sal=sal, wind=wind, po4=po4, sio3=sio3, atm_co2=atm_co2,
                         atm_pressure=atm_pressure, mg=mg, ca=ca, b=b,
                         dic_background=dic0 if dic_background is None else dic_background,
                         alk_background=alk if alk_background is None else alk_background)
        gas = dict(wshgt=wshgt, schmidt_model=schmidt_model, piston_model=piston_model)
        gas_used = gas_transfer_name(piston_model) if self.transfer_velocity is None else "fixed"
        forcing_by_hour = {} if self.forcing is None else self.forcing.to_dict("index")

        box = _Box(dic0, alk)
        # MineralKinetics: one row per mineral of particles per kg, solid mol per kg, nucleation progress.
        solids = np.array([[mk.n0, mk.m0, 0.0] for mk in self.minerals]).reshape(-1, 3)
        if self.particles is not None:
            self.particles.reset(self.cell_depth)  # the particles model: empty particle column, cell_depth deep
        ph_prev = None
        uptake = 0.0  # mmol/m^3
        rows = []

        for step in range(round(days * _SECONDS_PER_DAY / self.dt)):
            time = step * self.dt
            hour_index = time / 3600.0
            hour = self._conditions(forcing_by_hour.get(math.floor(hour_index + 1e-9)), constants)

            # 1. forcing
            if hour.forced_dic is not None:
                box.dic = hour.forced_dic
            if hour.forced_alk is not None:
                box.alk = hour.forced_alk
            alk_before = box.alk

            # 2. doses and 3. solve
            step_doses = doses_by_step.get(step, [])
            self._add_solid_doses(step_doses)
            state = self._dose_and_solve(box, hour, [d for d in step_doses if d.particles is None], ph_prev)
            ph_prev = state.ph
            start = dict(dic=box.dic, alk=box.alk, ca=hour.ca_background + box.ca_excess,
                         mg=hour.mg_background + box.mg_excess, sio3=hour.sio3 + box.si_excess,
                         alk_dose=box.alk - alk_before, uptake=uptake)
            solids_at_start = solids.copy()
            particles_at_start = self.particles.record() if self.particles is not None else {}

            # 4. particles (the particles model)
            self._step_particles(box, state, hour)

            # 5. exchange and dilution (and MineralKinetics)
            flux, absorbed, solids = self._exchange_and_dilute(box, state, hour, solids, gas)
            uptake += absorbed

            # 6. record
            rows.append({**self._record(time, hour_index, hour, state, start, flux, solids_at_start,
                                        particles_at_start), "gas_transfer": gas_used})

        return pd.DataFrame(rows)

    # ------------------------------------------------------------ the step

    def _conditions(self, row, c: dict) -> _Hour:
        """The hour's forcing row (or None) over `run()`'s constants `c`."""
        sal = _hourly(row, "sal", c["sal"])
        background = seawater_mol_kg(sal, mg=c["mg"], ca=c["ca"])
        return _Hour(
            temp=_hourly(row, "temp", c["temp"]), sal=sal, wind=_hourly(row, "wind", c["wind"]),
            po4=_hourly(row, "po4", c["po4"]), sio3=_hourly(row, "sio3", c["sio3"]),
            atm_co2=_hourly(row, "atm_co2", c["atm_co2"]),
            atm_pressure=_hourly(row, "atm_pressure", c["atm_pressure"]), b=c["b"],
            forced_dic=_hourly(row, "dic", None), forced_alk=_hourly(row, "alk", None),
            dic_background=_hourly(row, "dic_background", c["dic_background"]),
            alk_background=_hourly(row, "alk_background", c["alk_background"]),
            ca_background=background["Ca"] * MMOL_M3_PER_MOL_KG,
            mg_background=background["Mg"] * MMOL_M3_PER_MOL_KG)

    def _add_solid_doses(self, step_doses: Sequence[Dose]) -> None:
        """Coupling to the particles model: solid doses go into the particle size bins."""
        for d in step_doses:
            if d.particles is not None:
                self.particles.dose(self.particles.population(d.population or d.reagent),
                                    d.moles_per_kg, d.particles)

    def _dose_and_solve(self, box: _Box, hour: _Hour, chemical: Sequence[Dose], ph_prev):
        """Dissolve this step's `chemical` doses into the box and solve the carbonate system."""
        if not chemical:
            return solve_near(self.solver.co2calc, ph_prev, hour.solver_inputs(box))
        for d in chemical:
            state = solve_near(self.solver.dose, ph_prev, dict(
                hour.solver_inputs(box), reagent=d.reagent, moles_per_kg=d.moles_per_kg,
                alk_equiv=d.alk_equiv, dic_equiv=d.dic_equiv))
            ph_prev = state.ph
            # A dose reports the post-dose ALK/DIC/Ca/Mg, which become the state.
            box.alk, box.dic = state.alk, state.dic
            if d.reagent in REAGENTS:
                box.si_excess += reagent_changes(d.reagent, d.moles_per_kg)["Si"] * MMOL_M3_PER_MOL_KG
            if self.track_cations:  # else MARBL-like: Ca2+/Mg2+ stay at the background
                box.ca_excess = state.ca - hour.ca_background
                box.mg_excess = state.mg - hour.mg_background
        if not self.track_cations:  # the dose's state used the dosed cations; re-solve without them
            state = solve_near(self.solver.co2calc, state.ph, hour.solver_inputs(box))
        return state

    def _step_particles(self, box: _Box, state, hour: _Hour) -> None:
        """Coupling to the particles model: advance the particles dt under `state`, and add
        what they released or took up to the box (operator splitting)."""
        if self.particles is None:
            return
        change = self.particles.step(state, hour.temp, hour.sal, self.dt)  # mmol/m^3
        box.dic += change["DIC"]
        box.alk += change["ALK"]
        if self.track_cations:
            box.ca_excess += change["Ca"]
            box.mg_excess += change["Mg"]

    def _exchange_and_dilute(self, box: _Box, state, hour: _Hour, solids, gas: dict):
        """Air-sea CO2 exchange and dilution for dt; with `minerals`, integrated
        together with their precipitation and dissolution. Returns the step's
        mean flux (mmol/m^2/s), the CO2 absorbed (mmol/m^3) and the new solids."""
        transfer = self.transfer_velocity if self.transfer_velocity is not None else piston_velocity(  # m/s
            hour.wind, hour.temp, hour.sal, **gas)
        if self.minerals:
            ph_last = state.ph

            def carbonate(chem):
                nonlocal ph_last
                solved = solve_near(self.solver.co2calc, ph_last, hour.solver_inputs(_Box(*chem)))
                ph_last = solved.ph
                return solved

            # A forced DIC/ALK relaxes toward its own forced value and takes no air-sea exchange.
            background = [hour.dic_background if hour.forced_dic is None else box.dic,
                          hour.alk_background if hour.forced_alk is None else box.alk, 0.0, 0.0, 0.0]
            exchange = transfer / self.cell_depth if hour.forced_dic is None else 0.0
            chem, solids, absorbed = integrate(
                self.minerals, carbonate, [box.dic, box.alk, box.ca_excess, box.mg_excess, box.si_excess],
                solids, hour.temp + T0_KELVIN, self.dt, self.track_cations, self.dilution_rate, background,
                exchange)
            box.dic, box.alk, box.ca_excess, box.mg_excess, box.si_excess = chem
            # The step's mean flux; diagnostic only (the step's start) where DIC is forced.
            flux = absorbed * self.cell_depth / self.dt if hour.forced_dic is None else transfer * state.dco2star
        else:
            # Explicit: exchange from the step's start, then exact dilution.
            f = self.dilution_fraction
            flux = transfer * state.dco2star  # diagnostic only where DIC is forced
            absorbed = flux * self.dt / self.cell_depth if hour.forced_dic is None else 0.0
            if hour.forced_dic is None:
                box.dic += absorbed
                box.dic = box.dic * (1.0 - f) + hour.dic_background * f
            if hour.forced_alk is None:
                box.alk = box.alk * (1.0 - f) + hour.alk_background * f
            box.ca_excess *= 1.0 - f
            box.mg_excess *= 1.0 - f
            box.si_excess *= 1.0 - f
        if self.particles is not None:
            self.particles.dilute(self.dilution_fraction)  # size-resolved particles mix out with the water
        return flux, absorbed, solids

    def _record(self, time, hour_index, hour: _Hour, state, start, flux, solids_at_start,
                particles_at_start) -> dict:
        """One output row: inputs, the solved state and the start-of-step values."""
        fields = asdict(state)
        uncertainty = fields.pop("uncertainty") or {}
        record = {
            "time": time, "hour": hour_index, "wind": hour.wind, "temp": hour.temp, "sal": hour.sal,
            **fields, **{f"u_{name}": u for name, u in uncertainty.items()},
            **start, "flux": flux,
        }
        for mk, (n, m, progress) in zip(self.minerals, solids_at_start):
            name = mk.mineral.lower()
            record[f"{name}_n"], record[f"{name}_m"], record[f"{name}_progress"] = n, m * MMOL_M3_PER_MOL_KG, progress
        record.update(particles_at_start)
        return record


def additional_uptake(model: CarbonateBoxModel, **run_kwargs) -> pd.DataFrame:
    """A dosed run (`run_kwargs` with a dose) against the same run without
    the dose. Per step (ALK and uptake in mmol/m^3):

    `alk_added`: the ALK of all the doses, as if every solid dose dissolved
    completely (its "presumed" ALK). One value for the whole run.
    `alk_released`: the ALK actually released so far: dissolved doses, plus
    what the dosed solids have dissolved (net of any growth).
    `alk_retained`: the dosed run's ALK above the no-dose run's.
    `additional_uptake`: the extra CO2 taken up so far.
    `efficiency`: additional_uptake / alk_added, mol C per mol ALK. Compares
    doses on what was put in, so solid that sinks out undissolved counts against it.
    `efficiency_released`: additional_uptake / alk_released, NaN until some is
    released. Compares on what dissolved, so lost solid does not count."""
    dosed = model.run(**run_kwargs)
    baseline = model.run(**{**run_kwargs, "doses": ()})
    alk_added = dosed.alk_dose.sum()
    alk_released = dosed.alk_dose.cumsum()
    if model.particles is not None:
        for population in model.particles.populations:
            solid = dosed[f"particles_{population.label}_dosed"].iloc[-1]  # cumulative, mmol/m^3
            if solid > 0.0:
                alk_per_mol = reagent_changes(population.mineral, 1.0)["ALK"]
                alk_added += alk_per_mol * solid
                alk_released = alk_released + alk_per_mol * dosed[f"particles_{population.label}_dissolved"]
    extra = dosed.uptake - baseline.uptake
    return pd.DataFrame({
        "hour": dosed.hour, "alk_added": alk_added, "alk_released": alk_released,
        "alk_retained": dosed.alk - baseline.alk, "additional_uptake": extra,
        "efficiency": extra / alk_added, "efficiency_released": extra / alk_released.where(alk_released > 0.0),
    })
