"""The frames of a water-column run, independent of how they are drawn."""

from dataclasses import dataclass, field

import numpy as np

from ..coupling import SOLID_REAGENTS


@dataclass
class History:
    """Frames of a column run.

    t: (n_frames,) s. z: (n_layers,) layer-centre depth, m. dz: (n_layers,) m.
    r_edges: (n_bins + 1,) um. minerals: names; molar_mass: g/mol per mineral.
    N, M: (n_frames, n_minerals, n_layers, n_bins), #/m^3 and g/m^3.
    profiles: {name: (n_frames, n_layers)} fields such as alk, dic, ph.
    series: {name: (n_frames,)} time series such as cumulative CO2 uptake.
    doses: list of (t in s, what was dosed, layer, mol/m^3 in that layer).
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

    @classmethod
    def from_dataset(cls, ds):
        """The frames of a `CarbonateColumnModel` run with particles (its output Dataset)."""
        mw = ds.molar_mass.values
        dz = ds.layer_thickness.values
        profiles = {n: ds[n].values for n in ds if ds[n].dims == ("time", "depth")}
        series = {"co2_uptake": ds.uptake.values, "mixed_layer_depth": ds.mixed_layer_depth.values}
        for p in ds.population.values:  # mol/m^2 that has left through the bottom so far
            series[f"sunk_{p}"] = ds.particle_export.sel(population=p).values / 1e3
        doses = []
        if "dose_time" in ds:
            population_of = dict(zip(ds.mineral.values, ds.population.values))
            for i in range(ds.sizes["dose"]):
                label = str(ds.dose_reagent.values[i])
                if ds.dose_solid.values[i]:  # named as its particles are
                    label = str(population_of.get(SOLID_REAGENTS.get(label, label), label))
                # The movies draw each dose per m^2 of column, so put it all in the top layer.
                in_top_layer = float(ds.dose_amount.values[i]) / 1e3 / dz[0]
                doses.append((float(ds.dose_time.values[i]) * 86400.0, label, 0, in_top_layer))
        return cls(
            t=ds.time.values * 86400.0, z=ds.depth.values, dz=dz,
            r_edges=np.append(ds.radius_lower.values, ds.radius_upper.values[-1]),
            minerals=tuple(str(p) for p in ds.population.values), molar_mass=mw, N=ds.particle_number.values,
            M=ds.particle_amount.values * mw[:, None, None] / 1e3, profiles=profiles, doses=doses, series=series)

    # ---------------------------------------------------------- derived

    def particulate_moles(self):
        """(n_frames, n_minerals, n_layers) mol/m^3."""
        return self.M.sum(axis=-1) / self.molar_mass[None, :, None]
