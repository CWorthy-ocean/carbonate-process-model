"""The model's data containers: parameters, grid, fluid, bins, state, rates, budget.

Containers are mutable and the solver modifies them in place. Arrays have
shape (n_layers, n_bins), layer 0 at the surface; an array not yet set up
is None.

Fortran counterpart: ss_types.F90.
"""

from dataclasses import dataclass

import numpy as np

from . import constants as C


@dataclass
class Params:
    """Model parameters. Params() gives the defaults: brucite in seawater.

    ParticleColumn overrides the particle fields per mineral: rho_p, cm,
    alpha (= 3) and the nucleation fields (nuc_law, J0_nuc, gamma_nuc,
    B_cnt, r_nuc). Growth and dissolution are not set here: each Mineral has
    its own rate law.

    Sinking and aggregation use each layer's own water (a Fluid: density,
    viscosity and temperature from its T and S; see seawater.py). mu_w is the
    reference viscosity of cw: the settling prefactor in a layer of viscosity
    mu is cw * mu_w / mu, so the default cw = (2/9) g 1e-12 / mu_w becomes
    (2/9) g 1e-12 / mu (and cw = 0 switches sinking off).
    """

    alpha: float = C.alpha_default  # mass fractal dimension (3 = solid sphere)
    cm: float = C.cm_default  # mass scale [g * um^-alpha]; see constants.geometric_cm
    r0: float = C.r0_default  # reference radius [um] for n0
    beta_init: float = 3.0  # spectral slope assumed where no power law fits a bin's (N, M)
    # Stokes settling (Moras et al. 2024): ws = cw*(rho_p - rho_w)*r_um^2 [m/s]
    rho_p: float = C.rho_brucite_si  # particle density [kg/m^3]
    cw: float = C.cw_stokes_default  # Stokes prefactor at viscosity mu_w: (2/9) g 1e-12 / mu_w
    # Shared turbulence / fluid (fragmentation shear + aggregation kernels)
    eps_turb: float = C.eps_turb_default  # TKE dissipation [m^2/s^3]
    mu_w: float = C.mu_seawater_si  # reference dynamic viscosity of cw [Pa s] (see above)
    # Fragmentation: breakup frequency b = b0*G*(r/r*)^xi; binary equal split
    b0_frag: float = C.b0_frag_default  # dimensionless efficiency
    xi_frag: float = C.xi_frag_default
    rstar_frag: float = C.rstar_frag_default  # um
    # Aggregation: stickiness (named alpha_stick because alpha is the mass-size exponent)
    alpha_stick: float = C.alpha_stick_default
    # Nucleation at r_nuc: nuc_law selects the power or CNT law (the induction
    # law, 2, runs only under ParticleColumn; see minerals.Nucleation)
    nuc_law: int = C.nuc_law_default  # 0 = power, 1 = CNT, 2 = induction (see constants)
    J0_nuc: float = C.J0_nuc_default  # #/m^3/s scale / CNT prefactor A
    gamma_nuc: float = C.gamma_nuc_default  # power-law exponent
    B_cnt: float = C.B_cnt_default  # CNT barrier in exp(-B/(ln Omega)^2)
    r_nuc: float = C.r_nuc_default  # um


@dataclass
class Grid:
    """Vertical layers, top to bottom."""

    n_layers: int = 0
    dz: np.ndarray | None = None  # layer thickness [m]


@dataclass
class Fluid:
    """The water each layer's particles sink and collide in, (n_layers,) each.

    Built from temperature and salinity by seawater.fluid_from_ts.
    """

    rho_w: np.ndarray  # density [kg/m^3]
    mu_w: np.ndarray  # dynamic viscosity [Pa s]
    temp_k: np.ndarray  # temperature [K], for Brownian motion


@dataclass
class Bins:
    """Size bins in equivalent spherical radius, log-spaced (solver.init_bins)."""

    n_bins: int = 0
    r_lo: np.ndarray | None = None  # lower radius bound [um]
    r_hi: np.ndarray | None = None  # upper radius bound [um]
    r: np.ndarray | None = None  # representative radius (geometric mid) [um]


@dataclass
class State:
    """One mineral's particles in one column: N and M, and the spectrum fitted to them."""

    N: np.ndarray | None = None  # particle number in bin [#/m^3]
    M: np.ndarray | None = None  # particle mass in bin [g/m^3]
    n0: np.ndarray | None = None  # abundance at r0 [#/m^3/um]
    beta: np.ndarray | None = None  # spectral slope
    fit_failed: np.ndarray | None = None  # N>0, M>0 but no power law fits (failed or fell back)


@dataclass
class Tendency:
    """Rates from the last substep of an advance_column call (compute_tendencies)."""

    dNdt: np.ndarray | None = None  # what forward Euler steps [#/m^3/s]
    dMdt: np.ndarray | None = None  # [g/m^3/s]
    # Mass tendency of each process [g/m^3/s]. Sinking, fragmentation and
    # aggregation move mass between cells and sum to zero over the column
    # apart from export out of the bottom; nucleation takes it from solution.
    dM_vert: np.ndarray | None = None
    dM_frag: np.ndarray | None = None
    dM_agg: np.ndarray | None = None
    dM_src: np.ndarray | None = None
    nuc_M_rate: np.ndarray | None = None  # mass taken by nuclei, (n_layers,) [g/m^3/s]
    export_M_rate: float = 0.0  # out of the bottom layer [g/m^2/s]


@dataclass
class Budget:
    """What advance_column exchanged, accumulated over its substeps.

    Per-layer fields have shape (n_layers,) in per-m^3 units; export is per
    m^2 of column. Mass balance for each layer k over the call:
      d(sum_i M[k,i]) = -dissolved_M[k] + nucleated_M[k] + clipped_M[k]
                        + (sinking in - sinking out)[k]
    and over the column, sinking sums to -export_M.
    """

    dissolved_M: np.ndarray | None = None  # into solution [g/m^3] (<0: growth)
    nucleated_M: np.ndarray | None = None  # taken from solution [g/m^3]
    clipped_M: np.ndarray | None = None  # added by zeroing round-off negatives [g/m^3]
    export_M: float = 0.0  # out of the column bottom [g/m^2]
    n_substeps: int = 0  # substeps taken (CFL and positivity)


def alloc_budget(budget, n_layers):
    """Zero a budget for a column of n_layers."""
    for name in ("dissolved_M", "nucleated_M", "clipped_M"):
        setattr(budget, name, np.zeros(n_layers))
    budget.export_M = 0.0
    budget.n_substeps = 0
