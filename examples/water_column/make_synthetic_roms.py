"""Make a SYNTHETIC water column laid out like ROMS-MARBL output.

Not model output and not observations: every profile below is a smooth formula,
chosen to look like an eastern-boundary (California-Current-like) shelf
in summer. It is here so the column model's ROMS route can be tried, tested and
shown without a real file. The variable names, dimensions, units, global
attributes and depth formula are those of ucla-roms, with what ROMS spreads
over its _avg, _bgc_avg and grid files put in one, so a real file prepared that
way is read by the same call, `water_column.load_roms_column`.

It holds one record (constant in time) on a 3 x 3 patch of identical columns;
the corner (xi 0, eta 0) is land.

    python examples/water_column/make_synthetic_roms.py
"""

from pathlib import Path

import numpy as np
import xarray as xr

OUTPUT = Path(__file__).parent / "synthetic_roms_marbl.nc"

N = 50  # layers
H = 150.0  # bottom depth, m
HC, THETA_S, THETA_B = 25.0, 5.0, 2.0  # the s-coordinate: thin layers near the surface
HBL = 18.0  # surface boundary layer, m
USTAR = 0.0085  # friction velocity in the water, m/s: about that of a 7 m/s wind
KMMOL = 1.025  # umol/kg -> mmol/m^3


def stretching(s):
    """ucla-roms's Cs(s)."""
    c = (1.0 - np.cosh(THETA_S * s)) / (np.cosh(THETA_S) - 1.0)
    return (np.exp(THETA_B * c) - 1.0) / (1.0 - np.exp(-THETA_B))


def depths(s):
    """Depth below the surface (m, positive) at s, for zeta = 0."""
    return -H * (HC * s + H * stretching(s)) / (HC + H)


def down(z, surface, deep, centre=32.0, width=14.0):
    """From `surface` to `deep` across a pycnocline at `centre` m; uniform in the boundary layer, near enough."""
    step = 1.0 / (1.0 + np.exp(-(z - centre) / (0.5 * width)))
    top = 1.0 / (1.0 + np.exp(centre / (0.5 * width)))
    return surface + (deep - surface) * (step - top) / (1.0 - top) * (0.75 + 0.25 * np.minimum(z / H, 1.0))


def diffusivity(z):
    """Aks (m^2/s): KPP's cubic shape in the boundary layer, over a weak interior that decays from the shear below it."""
    sigma = np.clip(z / HBL, 0.0, 1.0)
    boundary = 0.4 * USTAR * HBL * sigma * (1.0 - sigma) ** 2
    interior = 1e-5 + 1e-4 * np.exp(-np.maximum(z - HBL, 0.0) / 8.0)
    return boundary + interior


def make() -> xr.Dataset:
    s_w = (np.arange(N + 1) - N) / N
    s_rho = (np.arange(1, N + 1) - N - 0.5) / N
    z, z_w = depths(s_rho), depths(s_w)  # bottom layer first, as in ROMS
    profiles = {  # surface, deep (at the bottom)
        "temp": (down(z, 16.0, 8.5), "Celsius", "potential temperature"),
        "salt": (down(z, 33.4, 34.0), "PSU", "salinity"),
        "DIC": (down(z, 2030.0 * KMMOL, 2230.0 * KMMOL), "mmol/m^3", "Dissolved Inorganic Carbon"),
        "ALK": (down(z, 2235.0 * KMMOL, 2270.0 * KMMOL), "meq/m^3", "Alkalinity"),
        "PO4": (down(z, 0.4, 2.2), "mmol/m^3", "Dissolved Inorganic Phosphate"),
        "SiO3": (down(z, 4.0, 35.0), "mmol/m^3", "Dissolved Inorganic Silicate"),
    }
    patch = np.ones((3, 3))
    rho, w, flat = ("time", "s_rho", "eta_rho", "xi_rho"), ("time", "s_w", "eta_rho", "xi_rho"), ("time", "eta_rho", "xi_rho")

    def spread(values):
        return (values[:, None, None] * patch)[None].astype("f4")

    mask = patch.copy()
    mask[0, 0] = 0.0
    ds = xr.Dataset({"ocean_time": ("time", [0.0], dict(units="second", long_name="time since initialization"))})
    for name, (values, units, text) in profiles.items():
        ds[name] = (rho, spread(values), dict(units=units, long_name=text))
    ds["Aks"] = (w, spread(diffusivity(z_w)), dict(units="m^2/s", long_name="vertical diffusivity of salinity and tracers"))
    ds["hbls"] = (flat, HBL * patch[None], dict(units="m", long_name="surface boundary layer depth"))
    ds["zeta"] = (flat, 0.0 * patch[None], dict(units="m", long_name="free surface"))
    ds["h"] = (("eta_rho", "xi_rho"), H * patch, dict(units="m", long_name="bottom depth"))
    ds["mask_rho"] = (("eta_rho", "xi_rho"), mask, dict(long_name="1 water, 0 land"))
    ds.attrs = dict(title="SYNTHETIC water column in the layout of ucla-roms with MARBL; not model output",
                    source="carbonate-process-model/examples/water_column/make_synthetic_roms.py",
                    theta_s=THETA_S, theta_b=THETA_B, hc=HC, Cs_r=stretching(s_rho), Cs_w=stretching(s_w))
    return ds


if __name__ == "__main__":
    make().to_netcdf(OUTPUT)
    print("wrote", OUTPUT)
