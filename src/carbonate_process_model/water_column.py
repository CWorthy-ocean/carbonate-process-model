"""Water columns from files: the starting water and physics for `CarbonateColumnModel`.

`load_roms_column` reads one column, at one time, from ROMS-MARBL (ucla-roms)
output, and works out the depths of its layers:

    wc = load_roms_column("roms_column.nc", xi=120, eta=80, max_depth=200.0)
    model = CarbonateColumnModel(solver, water_column=wc)      # ROMS's own layers
    ds = model.run(days=5, wind=7.0, doses=[...])              # dic0, alk, temp, sal from ROMS

`load_water_column` is for any other file, and for conditions that change with
time. It turns one column of a model's output (MARBL in ROMS or
CESM, say) or an observed profile into the Dataset the column model takes as
`water_column=`. Files differ in variable names, units and direction, so the
caller says what is what, in `variables`:

    wc = load_water_column("column.nc", depth="z_t", layer_thickness="dz", time="time",
                           variables={"dic": "DIC", "alk": "ALK", "temp": "TEMP", "sal": "SALT",
                                      "kz": "VDC_S", "mixed_layer_depth": "HMXL"},
                           scale={"depth": 0.01, "layer_thickness": 0.01,       # cm -> m
                                  "kz": 1e-4, "mixed_layer_depth": 0.01},       # cm^2/s -> m^2/s
                           kz_depth="z_w", select={"nlat": 0, "nlon": 0})

The names above are an illustration: check them against your file.

The result ("a water column") has depth in m, positive down, from the top
layer to the bottom one, and time in days from the first record. Any of:

  on (time, depth)            dic, alk, po4, sio3 (mmol/m^3), temp (degC), sal
  on (time, depth_interface)  kz (m^2/s)
  on (time)                   mixed_layer_depth (m), wind (m/s), atm_co2 (ppm), atm_pressure (atm)

and `layer_thickness` (m) on depth, if given. One made by hand works as well.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

PROFILES = ("dic", "alk", "po4", "sio3", "temp", "sal")
SERIES = ("mixed_layer_depth", "wind", "atm_co2", "atm_pressure")

# This model's name -> the ucla-roms output variables it can come from, the first one present; all are in this
# model's units already. ROMS mixes every tracer after temperature, so DIC and ALK, with salinity's diffusivity, Aks.
ROMS_VARIABLES = {"dic": ("DIC",), "alk": ("ALK",), "temp": ("temp",), "sal": ("salt",), "po4": ("PO4",),
                  "sio3": ("SiO3",), "kz": ("Aks", "Akt"), "mixed_layer_depth": ("hbls",)}


def load_roms_column(path: str | Path | xr.Dataset, xi: int = 0, eta: int = 0, record: int = 0,
                     max_depth: float | None = None) -> xr.Dataset:
    """One water column of ucla-roms output with MARBL, at one time: constant in time.

    `path`: a file (or open Dataset) with ucla-roms's names, dimensions and
    units. It must have

      temp, salt, DIC, ALK   the water
      h                      the bottom depth, from the grid file
      hc, Cs_r, Cs_w         global attributes: the layers' depths follow from them

    and is read for these if it has them:

      Aks (or Akt)           the vertical diffusivity; else the column model's kz_mixed and kz_deep
      hbls                   the surface boundary layer, used as the mixed-layer depth
      zeta                   the free surface; else 0
      PO4, SiO3              else 0
      mask_rho               to refuse a column on land

    ROMS itself spreads these over its `_avg` (or `_his`), `_bgc_avg` (or
    `_bgc`) and grid files, so they must first be put in one. It writes Aks and
    hbls to `_avg` files by default, but to `_his` files only if asked
    (wrt_Aks, wrt_Hbls in ocean_vars.opt).

    `xi`, `eta`, `record`: indices, from 0, on xi_rho, eta_rho and time; one
    whose dimension the file lacks is ignored. `max_depth`: leave out the
    layers wholly below this (m); particles then count as exported where the
    column is cut.

    Depths follow ucla-roms's set_depth.F, below the free surface:
    z = zeta + (zeta + h) (hc s + h Cs) / (hc + h)."""
    ds = path if isinstance(path, xr.Dataset) else xr.open_dataset(path, decode_times=False)
    try:
        names = {name: next((v for v in theirs if v in ds), None) for name, theirs in ROMS_VARIABLES.items()}
        missing = [ROMS_VARIABLES[n][0] for n in ("temp", "sal", "dic", "alk") if names[n] is None]
        missing += [] if "h" in ds else ["h"]
        missing += [f"attribute {a}" for a in ("hc", "Cs_r", "Cs_w") if a not in ds.attrs]
        if missing:
            raise ValueError(f"the ROMS file lacks {missing}.")
        times = {d: record for d in ds["temp"].dims if d not in ("xi_rho", "eta_rho", "s_rho")}
        here = ds.isel({"xi_rho": xi, "eta_rho": eta, **times}, missing_dims="ignore")
        if "mask_rho" in here and float(here.mask_rho) == 0.0:
            raise ValueError(f"xi={xi}, eta={eta} is land.")
        h, zeta = float(here.h), float(here.zeta) if "zeta" in here else 0.0
        hc, cs_r, cs_w = float(ds.attrs["hc"]), np.asarray(ds.attrs["Cs_r"]), np.asarray(ds.attrs["Cs_w"])
        n = here.sizes["s_rho"]
        if cs_r.size != n or cs_w.size != n + 1:
            raise ValueError(f"the attributes Cs_r and Cs_w don't match the file's {n} layers.")

        def depth_below_surface(s, cs):
            return -(zeta + h) * (hc * s + h * cs) / (hc + h)

        levels = np.arange(n + 1) - n
        interfaces = depth_below_surface(levels / n, cs_w)[::-1]  # surface first; ROMS counts from the bottom
        centres = depth_below_surface((levels[1:] - 0.5) / n, cs_r)[::-1]
        keep = n if max_depth is None else max(1, int(np.searchsorted(interfaces[:-1], max_depth, side="left")))

        out = xr.Dataset(coords={"time": ("time", np.zeros(1), dict(units="days")),
                                 "depth": ("depth", centres, dict(units="m")),
                                 "depth_interface": ("depth_interface", interfaces, dict(units="m"))})
        out["layer_thickness"] = ("depth", np.diff(interfaces), dict(units="m"))
        for name, theirs in names.items():
            if theirs is None:
                continue
            values = np.atleast_1d(np.asarray(here[theirs].values, dtype=float))[::-1]
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{theirs} has blanks at xi={xi}, eta={eta}: is it land?")
            where = "depth" if name in PROFILES else "depth_interface" if name == "kz" else None
            out[name] = (("time", where), values[None]) if where else ("time", values)
            out[name].attrs["roms_name"] = theirs
        out = out.isel(depth=slice(0, keep))
        out.attrs = dict(source="Dataset" if isinstance(path, xr.Dataset) else str(path), xi=xi, eta=eta, record=record,
                         bottom_depth=h)
        return out.load()
    finally:
        if not isinstance(path, xr.Dataset):
            ds.close()


def _elapsed_days(t: xr.DataArray, start: np.datetime64 | None) -> np.ndarray:
    """The times `t` as days since `start` (default: since the first of them)."""
    elapsed = t.values - (t.values[0] if start is None else start)
    if np.issubdtype(elapsed.dtype, np.timedelta64):
        days = elapsed / np.timedelta64(1, "s") / 86400.0
    elif elapsed.dtype == object:  # cftime: dates in a model calendar
        days = np.array([e.total_seconds() for e in elapsed]) / 86400.0
    else:
        raise ValueError(f"time {t.name!r} has no dates; give it CF units such as 'days since 2000-01-01'.")
    if np.any(np.diff(days) <= 0.0):
        raise ValueError(f"time {t.name!r} must increase.")
    return days


def _without_blank_layers(column: xr.Dataset) -> xr.Dataset:
    """Drop the layers below the sea floor, which are blank in z-level models."""
    profiles = [n for n in PROFILES if n in column]
    if profiles:
        wet = np.all([np.isfinite(column[n].values).all(axis=0) for n in profiles], axis=0)
        n_wet = wet.size if wet.all() else int(np.argmin(wet))
        if n_wet == 0 or wet[n_wet:].any():
            raise ValueError("the column has blanks among its wet layers (or no wet layers).")
        column = column.isel(depth=slice(0, n_wet))
    if "kz" in column:
        column = column.isel(depth_interface=np.isfinite(column.kz.values).all(axis=0))
    return column


def load_water_column(
    path: str | Path | xr.Dataset, variables: Mapping[str, str], depth: str, layer_thickness: str | None = None,
    time: str | None = None, kz_depth: str | None = None, scale: Mapping[str, float] | None = None,
    select: Mapping[str, int] | None = None, start: str | None = None,
) -> xr.Dataset:
    """Read one water column (see the module docstring).

    `path`: a NetCDF file, or an open Dataset. `variables`: this model's name ->
    the file's, for any of the variables listed above. `depth`,
    `layer_thickness`, `time`: the file's variables for the layer centres,
    thicknesses and times (without `time`, one profile, constant in time).
    `kz_depth`: the depths of `kz`'s values, if `kz` is read. Depths may be
    negative (as in ROMS) and layers in either order; they must not change
    with time. `scale`: factors to this model's units, by this model's names (plus
    "depth" and "layer_thickness"; "depth" also applies to `kz_depth`).
    `select`: {dimension: index} that picks out the column. `start`: date to
    start at, for a file with dates (default: the first record); the first
    record used is the last one at or before it."""
    scale = dict(scale or {})
    unknown = set(variables) - {*PROFILES, *SERIES, "kz"}
    if unknown:
        raise ValueError(f"unknown water-column variables {sorted(unknown)}; known: {[*PROFILES, 'kz', *SERIES]}.")
    stray = set(scale) - {*variables, "depth", "layer_thickness"}
    if stray:
        raise ValueError(f"scale names {sorted(stray)}, which are not read.")
    if "kz" in variables and kz_depth is None:
        raise ValueError("kz needs kz_depth, the depths its values are at.")
    ds = path if isinstance(path, xr.Dataset) else xr.open_dataset(path)
    try:
        ds = ds.isel(dict(select or {}))
        days, time_dim = np.zeros(1), None
        if time is not None:
            t = ds[time]
            if t.ndim != 1:
                raise ValueError(f"time {time!r} must be 1-D, not {t.dims}.")
            time_dim = t.dims[0]
            start_date = None if start is None else np.datetime64(start)
            if start_date is not None:
                first = int(np.searchsorted(t.values, start_date, side="right")) - 1
                if first < 0:
                    raise ValueError(f"start {start} is before the file's first record, {t.values[0]}.")
                ds = ds.isel({time_dim: slice(first, None)})
                t = ds[time]
            days = _elapsed_days(t, start_date)

        def read(name, vertical=None):
            """The variable on (time, depth) or (time,), in this model's units."""
            v = ds[variables[name]]
            extra = [d for d in v.dims if d not in (time_dim, vertical)]
            if extra:
                raise ValueError(f"{variables[name]!r} also has dimensions {extra}: pick one index of each in select.")
            values = v.values * scale.get(name, 1.0)
            if time_dim not in v.dims:
                values = np.broadcast_to(values, (days.size, *np.shape(values)))
            elif vertical is not None:
                values = v.transpose(time_dim, vertical).values * scale.get(name, 1.0)
            return np.asarray(values, dtype=float)

        def depths(name):
            """(the dimension, depths in m positive down, order from the top)."""
            z = ds[name]
            if z.ndim != 1:
                raise ValueError(f"depth {name!r} must have one dimension, not {z.dims}: give depths that are fixed in time.")
            values = np.abs(z.values.astype(float)) * scale.get("depth", 1.0)
            order = np.argsort(values)
            return z.dims[0], values[order], order

        z_dim, z, order = depths(depth)
        out = xr.Dataset(coords={"time": ("time", days, dict(units="days")), "depth": ("depth", z, dict(units="m"))})
        for name in variables:
            if name in PROFILES:
                out[name] = (("time", "depth"), read(name, z_dim)[:, order])
            elif name in SERIES:
                out[name] = ("time", read(name))
        if layer_thickness is not None:
            thickness = ds[layer_thickness]
            if thickness.dims != (z_dim,):
                raise ValueError(f"layer_thickness {layer_thickness!r} must be on {z_dim!r} alone, not {thickness.dims}.")
            out["layer_thickness"] = ("depth", thickness.values.astype(float)[order] * scale.get("layer_thickness", 1.0))
        if "kz" in variables:
            w_dim, z_w, w_order = depths(kz_depth)
            out = out.assign_coords(depth_interface=("depth_interface", z_w, dict(units="m")))
            out["kz"] = (("time", "depth_interface"), read("kz", w_dim)[:, w_order])
    finally:
        if not isinstance(path, xr.Dataset):
            ds.close()
    out = _without_blank_layers(out)
    out.attrs["source"] = "Dataset" if isinstance(path, xr.Dataset) else str(path)
    return out


class WaterColumnOnGrid:
    """A water column interpolated to a model's layers; `at(days)` gives it at a time.

    Linear in depth and time, and constant beyond the first and last values of each."""

    def __init__(self, water_column: xr.Dataset, depth: np.ndarray, interfaces: np.ndarray):
        self.days = np.asarray(water_column.time.values, dtype=float)
        self.names = tuple(n for n in (*PROFILES, *SERIES, "kz") if n in water_column)
        self.values = {}
        for name in self.names:
            v = water_column[name]
            if name in SERIES:
                values = v.values
            else:
                given, wanted = ("depth_interface", interfaces) if name == "kz" else ("depth", depth)
                z = water_column[given].values
                values = np.array([np.interp(wanted, z, row) for row in v.transpose("time", given).values])
            if not np.all(np.isfinite(values)):
                raise ValueError(f"the water column's {name} has blanks.")
            self.values[name] = np.asarray(values, dtype=float)
        if "kz" in self.values and np.any(self.values["kz"] < 0.0):
            raise ValueError("the water column's kz must be >= 0.")

    def at(self, days: float) -> dict[str, np.ndarray | float]:
        """Every variable at `days` after the start."""
        i = int(np.clip(np.searchsorted(self.days, days, side="right") - 1, 0, max(self.days.size - 2, 0)))
        if self.days.size == 1:
            return {name: v[0] for name, v in self.values.items()}
        f = float(np.clip((days - self.days[i]) / (self.days[i + 1] - self.days[i]), 0.0, 1.0))
        return {name: (1.0 - f) * v[i] + f * v[i + 1] for name, v in self.values.items()}


def load_profiles(path: str | Path, depth: np.ndarray) -> dict[str, np.ndarray]:
    """Starting profiles from a CSV with a `depth` column (m) and any of dic, alk,
    temp, sal, po4, sio3, interpolated to `depth` (a model's `depth`): keyword
    arguments for `CarbonateColumnModel.run`."""
    table = pd.read_csv(path).sort_values("depth")
    names = [n for n in PROFILES if n in table]
    if not names or table[["depth", *names]].isna().any().any():
        raise ValueError(f"{path!s} must have a depth column and some of {list(PROFILES)}, without blanks.")
    return {"dic0" if n == "dic" else n: np.interp(depth, table["depth"], table[n]) for n in names}
