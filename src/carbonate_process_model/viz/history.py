"""Record a column run frame by frame, independent of how it is drawn."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class History:
    """Frames of a column run.

    t: (n_frames,) s. z: (n_layers,) layer-centre depth, m. dz: (n_layers,) m.
    r_edges: (n_bins + 1,) um. minerals: names; molar_mass: g/mol per mineral.
    N, M: (n_frames, n_minerals, n_layers, n_bins), #/m^3 and g/m^3.
    profiles: {name: (n_frames, n_layers)} host fields such as alk, dic, ph.
    series: {name: (n_frames,)} host time series such as cumulative CO2 uptake.
    doses: list of (t, mineral, layer, moles).
    """

    t: np.ndarray
    z: np.ndarray
    dz: np.ndarray
    r_edges: np.ndarray
    minerals: tuple
    molar_mass: np.ndarray
    N: np.ndarray
    M: np.ndarray
    profiles: dict
    doses: list = field(default_factory=list)
    series: dict = field(default_factory=dict)

    def save(self, path):
        np.savez_compressed(
            path, t=self.t, z=self.z, dz=self.dz, r_edges=self.r_edges,
            minerals=np.array(self.minerals), molar_mass=self.molar_mass, N=self.N, M=self.M,
            profile_names=np.array(list(self.profiles)),
            **{f"profile_{k}": v for k, v in self.profiles.items()},
            series_names=np.array(list(self.series)),
            **{f"series_{k}": v for k, v in self.series.items()},
            dose_t=np.array([d[0] for d in self.doses], float),
            dose_mineral=np.array([d[1] for d in self.doses], str),
            dose_layer=np.array([d[2] for d in self.doses], int),
            dose_moles=np.array([d[3] for d in self.doses], float))

    @classmethod
    def load(cls, path):
        f = np.load(path)
        profiles = {str(k): f[f"profile_{k}"] for k in f["profile_names"]}
        series = {str(k): f[f"series_{k}"] for k in f["series_names"]} if "series_names" in f else {}
        doses = list(zip(f["dose_t"].tolist(), [str(m) for m in f["dose_mineral"]],
                         f["dose_layer"].tolist(), f["dose_moles"].tolist()))
        return cls(f["t"], f["z"], f["dz"], f["r_edges"], tuple(str(m) for m in f["minerals"]),
                   f["molar_mass"], f["N"], f["M"], profiles, doses, series)

    @classmethod
    def from_dataset(cls, ds):
        """The frames of a `CarbonateColumnModel` run with particles (its output Dataset)."""
        mw = ds.molar_mass.values
        dz = ds.layer_thickness.values
        profiles = {n: ds[n].values for n in ds if ds[n].dims == ("time", "depth")}
        series = {"co2_uptake": ds.uptake.values, "mixed_layer_depth": ds.mixed_layer_depth.values}
        doses = []
        if "dose_time" in ds:  # drawn per m^2 of column: as if each were all in the top layer
            names = {m: p for m, p in zip(ds.mineral.values, ds.population.values)}
            for t, reagent, amount, solid in zip(*(ds[f"dose_{k}"].values for k in ("time", "reagent", "amount", "solid"))):
                mineral = {"Mg(OH)2": "Brucite", "CaCO3": "Calcite"}.get(str(reagent), str(reagent))
                doses.append((float(t) * 86400.0, str(names.get(mineral, reagent)) if solid else str(reagent), 0,
                              float(amount) / 1e3 / dz[0]))
        return cls(
            t=ds.time.values * 86400.0, z=ds.depth.values, dz=dz,
            r_edges=np.append(ds.radius_lower.values, ds.radius_upper.values[-1]),
            minerals=tuple(str(p) for p in ds.population.values), molar_mass=mw, N=ds.particle_number.values,
            M=ds.particle_amount.values * mw[:, None, None] / 1e3, profiles=profiles, doses=doses, series=series)

    # ---------------------------------------------------------- derived

    def particulate_moles(self):
        """(n_frames, n_minerals, n_layers) mol/m^3."""
        return self.M.sum(axis=-1) / self.molar_mass[None, :, None]

    def size_pdf(self, frame, weight="number", layers=None):
        """Column (or `layers`) size distribution per mineral, as a PDF over log10 r.

        Returns (n_minerals, n_bins) densities that integrate to 1 over log10 r
        (zeros for a mineral with no particles) and the (n_minerals,) totals
        they were normalised by (#/m^2 or g/m^2).
        """
        X = (self.N if weight == "number" else self.M)[frame]  # (n_min, n_layers, n_bins)
        sel = slice(None) if layers is None else layers
        col = (X[:, sel, :] * np.atleast_1d(self.dz[sel])[None, :, None]).sum(axis=1)
        dlog = np.diff(np.log10(self.r_edges))
        tot = col.sum(axis=1)
        with np.errstate(all="ignore"):
            pdf = np.where(tot[:, None] > 0, col / (tot[:, None] * dlog[None, :]), 0.0)
        return pdf, tot


class Recorder:
    """Collects frames from a ParticleColumn run."""

    def __init__(self, column):
        self.col = column
        self._t, self._N, self._M = [], [], []
        self._profiles = {}
        self._series = {}
        self.doses = []

    def snapshot(self, t, state, series=None, **profiles):
        """Record time `t` [s], the particle state, per-layer host fields
        (`profiles`) and single host values (`series`, a dict)."""
        self._t.append(float(t))
        self._N.append(state.N.copy())
        self._M.append(state.M.copy())
        for k, v in profiles.items():
            self._profiles.setdefault(k, []).append(np.array(v, dtype=float, copy=True))
        for k, v in (series or {}).items():
            self._series.setdefault(k, []).append(float(v))

    def mark_dose(self, t, mineral, layer, moles):
        """Record a dose of `moles` mol/m^3 of `mineral` into `layer` at time `t` [s]."""
        self.doses.append((float(t), str(getattr(mineral, "name", mineral)), int(layer), float(moles)))

    def history(self):
        """The frames recorded so far, as a History."""
        col = self.col
        return History(
            t=np.array(self._t), z=col.grid.z_mid.copy(),
            dz=col.grid.dz.copy(), r_edges=col.r_edges.copy(),
            minerals=tuple(m.name for m in col.minerals),
            molar_mass=np.array([m.molar_mass for m in col.minerals]),
            N=np.array(self._N), M=np.array(self._M),
            profiles={k: np.array(v) for k, v in self._profiles.items()},
            doses=list(self.doses),
            series={k: np.array(v) for k, v in self._series.items()})
