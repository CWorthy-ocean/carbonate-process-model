"""Doses of reagents, and how they are spread over a model's time steps.

Shared by the box (box.py) and the water column (column.py)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace


def divides(a: float, b: float) -> bool:
    """Whether `b` is a whole multiple of `a` (to rounding)."""
    ratio = b / a
    return abs(ratio - round(ratio)) < 1e-9 * max(1.0, abs(ratio))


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
        if not divides(dt, d.start_hour * 3600.0) or (
                d.duration_hours and not divides(dt, d.duration_hours * 3600.0)):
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
