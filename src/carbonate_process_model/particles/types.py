"""The model's data containers: parameters, grid, chemistry, fluid, bins, state, rates, budget.

Containers are mutable and the solver modifies them in place. Arrays have
shape (n_layers, n_bins), layer 0 at the surface; an array not yet set up
is None.

Fortran counterpart: ss_types.F90.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import constants as C


@dataclass
class Params:
    """Model parameters. Params() gives the defaults: brucite in seawater.

    ParticleColumn overrides the particle fields per mineral: rho_p, cm,
    alpha (= 3), vm and the nucleation fields (nuc_law, J0_nuc, gamma_nuc,
    B_cnt, r_nuc). When a host supplies dr/dt (always, with ParticleColumn),
    k_diss and allow_growth do not apply. dt, n_steps, beta_init and n0_init
    are used only by solve_column.

    Sinking and aggregation use each layer's own water (a Fluid: density,
    viscosity and temperature from its T and S; see seawater.py), which
    solve_column and ParticleColumn always supply. rho_w, mu_w and T_kelvin
    are then only the reference: the settling prefactor in a layer of
    viscosity mu is cw * mu_w / mu, so the default cw = (2/9) g 1e-12 / mu_w
    becomes (2/9) g 1e-12 / mu (and cw = 0 still switches sinking off).
    rho_w also converts Mg to mol/kg in the built-in brucite chemistry.
    They are used as they stand only when advance_column is given no Fluid.
    """

    alpha: float = C.alpha_default  # mass fractal dimension (3 = solid sphere)
    cm: float = C.cm_default  # mass scale [g * um^-alpha]; see constants.geometric_cm
    r0: float = C.r0_default  # reference radius [um] for n0
    dt: float = C.dt_default  # time step [s] (solve_column)
    n_steps: int = 1  # time steps per solve_column call
    # Initial spectrum guess (used only for cold start)
    beta_init: float = 3.0
    n0_init: float = 1.0e6  # [# / m^3 / um] at r0
    # Stokes settling (Moras et al. 2024): ws = cw*(rho_p - rho_w)*r_um^2 [m/s]
    rho_p: float = C.rho_brucite_si  # particle density [kg/m^3]
    rho_w: float = C.rho_seawater_si  # seawater density [kg/m^3] (see above)
    cw: float = C.cw_stokes_default  # Stokes prefactor at viscosity mu_w: (2/9) g 1e-12 / mu_w
    # Dissolution / shrinking (Pokrovsky & Schott 2004 + shrinking core)
    vm: float = C.vm_brucite  # molar volume [m^3/mol]
    k_diss: float = C.k_diss_default  # area-normalized rate [mol/m^2/s]
    allow_growth: bool = True  # if True, Omega>1 grows particles (accretion)
    # Shared turbulence / fluid (fragmentation shear + aggregation kernels)
    eps_turb: float = C.eps_turb_default  # TKE dissipation [m^2/s^3]
    mu_w: float = C.mu_seawater_si  # reference dynamic viscosity of cw [Pa s] (see above)
    T_kelvin: float = C.T_kelvin_default  # Brownian temperature [K] when no Fluid is given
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
    """Vertical layers, top to bottom; depths are positive down from the surface."""

    n_layers: int = 0
    dz: Optional[np.ndarray] = None  # layer thickness [m]
    z_iface: Optional[np.ndarray] = None  # depth of each interface [m], (n_layers + 1,)
    z_mid: Optional[np.ndarray] = None  # depth of each layer centre [m]


@dataclass
class Env:
    """Chemistry profiles at layer centers for the built-in brucite chemistry.

    Used by solve_column (see solver.builtin_omega_drdt); a host model
    supplies omega and dr/dt directly instead.
    """

    n_layers: int = 0
    mg: Optional[np.ndarray] = None  # magnesium [mol/m^3]
    temp_c: Optional[np.ndarray] = None  # in-situ temperature [deg C]
    salt: Optional[np.ndarray] = None  # practical salinity
    ph: Optional[np.ndarray] = None  # pH


@dataclass
class Fluid:
    """The water each layer's particles sink and collide in, (n_layers,) each.

    Built from temperature and salinity by seawater.fluid_from_ts (what
    solve_column and ParticleColumn do), or from the constant Params values
    by seawater.fluid_from_params.
    """

    rho_w: np.ndarray  # density [kg/m^3]
    mu_w: np.ndarray  # dynamic viscosity [Pa s]
    temp_k: np.ndarray  # temperature [K], for Brownian motion


@dataclass
class Bins:
    """Size bins in equivalent spherical radius, log-spaced (solver.init_bins)."""

    initialized: bool = False
    n_bins: int = 0
    r_lo: Optional[np.ndarray] = None  # lower radius bound [um]
    r_hi: Optional[np.ndarray] = None  # upper radius bound [um]
    r: Optional[np.ndarray] = None  # representative radius (geometric mid) [um]


@dataclass
class State:
    """One mineral's particles in one column: N and M, and the spectrum fitted to them."""

    n_layers: int = 0
    n_bins: int = 0
    N: Optional[np.ndarray] = None  # particle number in bin [#/m^3]
    M: Optional[np.ndarray] = None  # particle mass in bin [g/m^3]
    n0: Optional[np.ndarray] = None  # abundance at r0 [#/m^3/um]
    beta: Optional[np.ndarray] = None  # spectral slope
    nr: Optional[np.ndarray] = None  # n(r) at the bin's representative radius [#/m^3/um]
    fit_failed: Optional[np.ndarray] = None  # N>0, M>0 but no power law fits (failed or fell back)


@dataclass
class Tendency:
    """Rates from the last substep of an advance_column call.

    Bn_* are diagnostics: each process's number tendency per unit radius
    [#/m^3/um/s]. dNdt and dMdt are what forward Euler steps.
    """

    n_layers: int = 0
    n_bins: int = 0
    Bn: Optional[np.ndarray] = None  # sum of the Bn_* below
    Bn_vert: Optional[np.ndarray] = None  # sinking
    Bn_remin: Optional[np.ndarray] = None  # dissolution and growth (size advection)
    Bn_frag: Optional[np.ndarray] = None  # fragmentation
    Bn_agg: Optional[np.ndarray] = None  # aggregation
    Bn_src: Optional[np.ndarray] = None  # nucleation
    dNdt: Optional[np.ndarray] = None  # [#/m^3/s]
    dMdt: Optional[np.ndarray] = None  # [g/m^3/s]
    # Mass tendency of each process [g/m^3/s]. Sinking, fragmentation and
    # aggregation move mass between cells and sum to zero over the column
    # apart from export out of the bottom; size advection and nucleation
    # exchange mass with the solution (see the rate fields below).
    dM_vert: Optional[np.ndarray] = None
    dM_remin: Optional[np.ndarray] = None
    dM_frag: Optional[np.ndarray] = None
    dM_agg: Optional[np.ndarray] = None
    dM_src: Optional[np.ndarray] = None
    # Exchange with the solution and out of the column, per layer (n_layers,)
    # or per column (scalars). Positive diss_M_rate puts mass into solution.
    diss_M_rate: Optional[np.ndarray] = None  # dissolution - growth [g/m^3/s]
    diss_N_rate: Optional[np.ndarray] = None  # number lost through r_min [#/m^3/s]
    nuc_N_rate: Optional[np.ndarray] = None  # nucleation [#/m^3/s]
    nuc_M_rate: Optional[np.ndarray] = None  # mass taken by nuclei [g/m^3/s]
    export_N_rate: float = 0.0  # out of the bottom layer [#/m^2/s]
    export_M_rate: float = 0.0  # out of the bottom layer [g/m^2/s]


@dataclass
class Budget:
    """What one solve_column or advance_column call exchanged, accumulated over its steps.

    Per-layer fields have shape (n_layers,) in per-m^3 units; export is per
    m^2 of column. Mass balance for each layer k over the call:
      d(sum_i M[k,i]) = -dissolved_M[k] + nucleated_M[k] + clipped_M[k]
                        + (sinking in - sinking out)[k]
    and over the column, sinking sums to -export_M.
    """

    n_layers: int = 0
    dissolved_M: Optional[np.ndarray] = None  # into solution [g/m^3] (<0: growth)
    dissolved_N: Optional[np.ndarray] = None  # lost through r_min [#/m^3]
    nucleated_M: Optional[np.ndarray] = None  # taken from solution [g/m^3]
    nucleated_N: Optional[np.ndarray] = None  # [#/m^3]
    clipped_M: Optional[np.ndarray] = None  # added by zeroing round-off negatives [g/m^3]
    clipped_N: Optional[np.ndarray] = None  # [#/m^3]
    export_M: float = 0.0  # out of the column bottom [g/m^2]
    export_N: float = 0.0  # [#/m^2]
    n_substeps: int = 0  # substeps taken (CFL and positivity)
    fit_failures: int = 0  # (layer, bin) cells holding N>0, M>0 whose
    #                        power-law fit failed at the end of the call


def build_vertical_grid(grid):
    """Fill grid.z_iface and grid.z_mid from grid.dz."""
    if grid.dz is None:
        return
    nl = grid.n_layers
    grid.z_iface = np.zeros(nl + 1)
    grid.z_mid = np.zeros(nl)
    z = 0.0
    for k in range(nl):
        dz = float(grid.dz[k])
        grid.z_mid[k] = z + 0.5 * dz
        z = z + dz
        grid.z_iface[k + 1] = z


def alloc_budget(budget, n_layers):
    """Zero a budget for a column of n_layers."""
    budget.n_layers = n_layers
    for name in ("dissolved_M", "dissolved_N", "nucleated_M", "nucleated_N",
                 "clipped_M", "clipped_N"):
        setattr(budget, name, np.zeros(n_layers))
    budget.export_M = budget.export_N = 0.0
    budget.n_substeps = 0
    budget.fit_failures = 0
