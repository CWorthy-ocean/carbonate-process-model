"""Minerals a size-spectrum column can carry.

A `Mineral` holds what the particles model needs to know about one particle type: its
molar mass and density (which fix the mass of a particle of radius r), the
dissolved species one mole releases when it dissolves, its surface rate law
and its nucleation law (power, CNT, or induction time). The
saturation state is not computed here; the host model supplies it (see
column.ParticleChemistry).

`brucite()` with no arguments matches the default `Params` that
`solve_column` uses. Calcite and aragonite have no default rate constants,
because no agreed values exist yet: pass a `RateLaw`.
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np

from . import constants as C

R_GAS = 8.314462618  # J/mol/K
T25_KELVIN = 298.15

NUC_POWER = C.nuc_law_power
NUC_CNT = C.nuc_law_cnt
NUC_INDUCTION = C.nuc_law_induction


def arrhenius(k25, activation_energy, temp_k):
    """k(T) = k25 exp[-(Ea/R)(1/T - 1/298.15 K)]."""
    return k25 * np.exp(-activation_energy / R_GAS * (1.0 / np.asarray(temp_k) - 1.0 / T25_KELVIN))


@dataclass(frozen=True)
class RateLaw:
    """Surface rate R, mol per m^2 of particle surface per s (R > 0 dissolves):

        R = -k_p (omega - 1)^n_p                          omega > 1
            (k_a a_H^acid_order + k_n) (1 - omega)        omega < 1

    each k Arrhenius from its 25 degC value, times `roughness` (reactive over
    geometric area). Same form as kinetics.RateLaw, per unit area.
    """

    k_p25: float  # precipitation, mol/m^2/s
    k_n25: float  # neutral dissolution, mol/m^2/s
    n_p: float = 1.0  # precipitation order
    e_p: float = 0.0  # J/mol
    e_n: float = 0.0  # J/mol
    k_a25: float = 0.0  # acid dissolution, mol/m^2/s
    e_a: float = 0.0  # J/mol
    acid_order: float = 0.0
    roughness: float = 1.0
    allow_growth: bool = True  # False: no growth when supersaturated

    def __post_init__(self):
        for name in ("k_p25", "k_n25", "k_a25", "roughness", "acid_order", "e_p", "e_n", "e_a"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"RateLaw.{name} must be finite and >= 0, not {value}")
        if not (math.isfinite(self.n_p) and self.n_p > 0.0):
            raise ValueError(f"RateLaw.n_p must be > 0, not {self.n_p}")

    def surface_rate(self, omega, a_h, temp_k):
        """R [mol/m^2/s] per layer; arrays broadcast."""
        omega = np.asarray(omega, dtype=np.float64)
        over = np.maximum(omega - 1.0, 0.0)
        under = np.maximum(1.0 - omega, 0.0)
        k_d = (arrhenius(self.k_a25, self.e_a, temp_k) * np.power(a_h, self.acid_order)
               + arrhenius(self.k_n25, self.e_n, temp_k))
        R = k_d * under
        if self.allow_growth:
            R = R - arrhenius(self.k_p25, self.e_p, temp_k) * np.power(over, self.n_p)
        return self.roughness * R


@dataclass(frozen=True)
class Nucleation:
    """How new particles of a mineral form. Three laws (`law`):

    NUC_POWER (default): J0 (omega - 1)^gamma new particles of radius r_nuc
        [#/m^3/s] while omega > 1.
    NUC_CNT: J0 exp(-B_cnt / (ln omega)^2) [#/m^3/s] while omega > 1.
    NUC_INDUCTION: an induction time (as kinetics.InductionTimeAccumulator).
        While a layer holds none of the
        mineral, a progress p grows at 1/tau(omega),

            tau(omega) = tau_ref exp[steepness (1/ln^2 omega - 1/ln^2 omega_c)],

        infinite (rate 0) at omega <= 1, the rate capped at 1 per s and the
        exponent at 700; onset takes tau_ref at omega_c, and steepness sets
        how fast tau falls above it. When p reaches 1, n_seed particles of
        radius r_seed are added to the layer at once and p restarts from 0.
        While the layer holds the mineral, p does not advance (nor reset).
        n_seed is per m^3 (this model is volumetric; InductionTimeAccumulator's is per kg:
        multiply it by the density of seawater). J0, gamma, B_cnt and r_nuc
        are not used. Seeding happens per layer in ParticleColumn.step; the
        engine (solve_column) does not support this law.
    """

    J0: float = 0.0  # 0 switches the power and CNT laws off
    law: int = NUC_POWER
    gamma: float = C.gamma_nuc_default
    B_cnt: float = C.B_cnt_default
    r_nuc: float = C.r_nuc_default  # um
    # Induction-time law (law = NUC_INDUCTION)
    omega_c: float = 0.0  # saturation at which onset takes tau_ref (> 1)
    steepness: float = 0.0  # B in tau(omega) (>= 0)
    tau_ref: float = 86400.0  # s
    n_seed: float = 0.0  # particles per m^3 added at onset
    r_seed: float = 0.0  # radius of the seeds [um]

    def __post_init__(self):
        if self.law not in (NUC_POWER, NUC_CNT, NUC_INDUCTION):
            raise ValueError(f"Nucleation.law must be NUC_POWER, NUC_CNT or NUC_INDUCTION, "
                             f"not {self.law}")
        if self.law != NUC_INDUCTION:
            return
        checks = {"omega_c": self.omega_c > 1.0, "steepness": self.steepness >= 0.0,
                  "tau_ref": self.tau_ref > 0.0, "n_seed": self.n_seed > 0.0,
                  "r_seed": self.r_seed > 0.0}
        for name, ok in checks.items():
            value = getattr(self, name)
            if not (math.isfinite(value) and ok):
                need = {"omega_c": "> 1", "steepness": ">= 0"}.get(name, "> 0")
                raise ValueError(f"Nucleation.{name} must be finite and {need}, not {value}")

    @property
    def induction(self):
        """True for the induction-time law."""
        return self.law == NUC_INDUCTION

    def induction_rate(self, omega):
        """d progress / dt = 1/tau(omega) [1/s] (arrays broadcast); 0 at omega <= 1."""
        omega = np.asarray(omega, dtype=np.float64)
        ln_c = math.log(self.omega_c)
        with np.errstate(all="ignore"):
            ln = np.log(omega)
            exponent = -self.steepness * (1.0 / (ln * ln) - 1.0 / (ln_c * ln_c))
            rate = np.minimum(np.exp(np.minimum(exponent, 700.0)) / self.tau_ref, 1.0)
        return np.where(omega > 1.0, rate, 0.0)


@dataclass(frozen=True)
class Mineral:
    """One particle type: its name, solid properties, rate law and nucleation.

    The name keys the host's omega and the particles model's results, so two
    populations of one mineral need different names (see `with_`).
    """

    name: str
    molar_mass: float  # g/mol
    density: float  # g/cm^3
    # Dissolved species released per mol dissolved (taken up per mol grown).
    stoichiometry: dict = field(default_factory=dict)
    rate_law: RateLaw = None
    nucleation: Nucleation = field(default_factory=Nucleation)

    def __post_init__(self):
        if not (self.molar_mass > 0.0 and self.density > 0.0):
            raise ValueError(f"{self.name}: molar_mass and density must be > 0")
        if self.rate_law is None:
            raise ValueError(f"{self.name}: a RateLaw is required")

    @property
    def rho_si(self):
        """Density [kg/m^3]."""
        return self.density * 1.0e3

    @property
    def molar_volume(self):
        """[m^3/mol]."""
        return self.molar_mass / (self.density * 1.0e6)

    @property
    def cm(self):
        """Mass of a particle of radius r [um] is cm r^3 [g]."""
        return C.geometric_cm(self.rho_si)

    def radius_tendency(self, omega, ph, temp_c):
        """dr/dt [um/s] per layer from the surface rate (shrinking-core)."""
        R = self.rate_law.surface_rate(omega, np.power(10.0, -np.asarray(ph, dtype=np.float64)),
                                       np.asarray(temp_c, dtype=np.float64) + 273.15)
        return -R * self.molar_volume * 1.0e6

    def with_(self, **changes):
        """Copy with fields replaced, e.g. brucite().with_(density=2.39)."""
        return replace(self, **changes)


def brucite(rate_law=None, nucleation=None, density=C.rho_brucite, **kw):
    """Mg(OH)2. The defaults match Params(): R = k_diss (1 - omega) for both
    signs, no temperature dependence, density 2.30 g/cm^3, power-law
    nucleation with J0 = J0_nuc_default."""
    if rate_law is None:
        rate_law = RateLaw(k_p25=C.k_diss_default, k_n25=C.k_diss_default)
    if nucleation is None:
        nucleation = Nucleation(J0=C.J0_nuc_default)
    return Mineral("brucite", C.mw_brucite * 1.0e3, density, {"Mg": 1.0, "ALK": 2.0},
                   rate_law, nucleation, **kw)


def _caco3(name, density, rate_law, nucleation, **kw):
    if rate_law is None:
        raise ValueError(f"{name}: no default rate constants; pass rate_law=RateLaw(...)")
    return Mineral(name, 100.0869, density, {"Ca": 1.0, "DIC": 1.0, "ALK": 2.0},
                   rate_law, nucleation or Nucleation(), **kw)


def calcite(rate_law=None, nucleation=None, density=2.71, **kw):
    """CaCO3 (calcite). Needs a rate law."""
    return _caco3("calcite", density, rate_law, nucleation, **kw)


def aragonite(rate_law=None, nucleation=None, density=2.93, **kw):
    """CaCO3 (aragonite). Needs a rate law."""
    return _caco3("aragonite", density, rate_law, nucleation, **kw)
