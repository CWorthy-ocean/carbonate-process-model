"""Physical constants and default parameter values (brucite in seawater).

Defaults for the size bins, the Stokes settling law, dissolution kinetics,
turbulence, fragmentation, aggregation and nucleation. Params (types.py)
takes its defaults from here; other minerals are set up in minerals.py.

Fortran counterpart: ss_constants.F90.
"""

# Default size-bin bounds [um] (equivalent spherical radius)
r_min_default = 1.0
r_max_default = 100.0
n_bins_default = 8


# Reference radius for n(r) = n0*(r/r0)^(-beta)
r0_default = 1.0  # um

# Brucite / seawater properties from Moras et al. (2024), Commun. Earth Environ.
# Stokes settling: ws = (2/9)(rho_p - rho_w) g r^2 / mu
rho_brucite_si = 2300.0  # kg/m^3 (particle)
rho_seawater_si = 1025.8  # kg/m^3
mu_seawater_si = 1.0e-3  # Pa s = kg/(m s)
grav_si = 9.81  # m/s^2
mw_brucite = 58.3197e-3  # kg/mol Mg(OH)2
rho_brucite = 2.30  # g/cm^3 (= 2300 kg/m^3)


def geometric_cm(rho_p_si):
    """cm [g/um^3] for solid spheres of density rho_p_si [kg/m^3]: m = (4/3) pi rho r^3.

    1 kg/m^3 = 1e-3 g/cm^3 and 1 um^3 = 1e-12 cm^3, so cm = (4/3) pi rho_si 1e-15.
    """
    return (4.0 / 3.0) * 3.141592653589793 * rho_p_si * 1.0e-15


# Mass-size: m = cm * r^alpha  (r in um, m in g). With alpha = 3 and the
# geometric cm, M is the true particle mass in g, so M / (mw_brucite * 1e3)
# is moles (mw_brucite is in kg/mol).
alpha_default = 3.0  # solid sphere for brucite
cm_default = geometric_cm(rho_brucite_si)

# Practical Stokes prefactor for ws [m/s] = cw * (rho_p - rho_w) * r_um^2
cw_stokes_default = (2.0 / 9.0) * grav_si * 1.0e-12 / mu_seawater_si

# Dissolution kinetics (Pokrovsky & Schott 2004; shrinking-core for dt r)
# Omega = Mg_T OH_T^2 / Ksp*(T,S) (chemistry.py) ; R = k*(1-Omega) [mol/m^2/s] ; dt r = -R*Vm
vm_brucite = mw_brucite / rho_brucite_si  # m^3/mol
# Far-from-equilibrium area-normalized rate near seawater pH (order-of-magnitude;
# Pokrovsky & Schott rates span ~1e-11 to 1e-7 mol/m^2/s over pH 12-3)
k_diss_default = 1.0e-8  # mol/m^2/s

# Turbulence / seawater for shear rate G = sqrt(eps/nu)
eps_turb_default = 1.0e-8  # m^2/s^3
T_kelvin_default = 293.15  # K
k_boltzmann = 1.380649e-23  # J/K

# Fragmentation: b(r) = b0 * G * (r/r*)^xi ; binary equal-split daughters
b0_frag_default = 1.0e-3  # dimensionless
xi_frag_default = 1.0
rstar_frag_default = 10.0  # um

# Aggregation: stickiness alpha_stick times the rectilinear kernel
# beta = Brownian + turbulent shear + differential settling
alpha_stick_default = 0.1

# Nucleation: the law is selected by nuc_law
#   0 = power: J = J0*(Omega-1)_+^gamma
#   1 = CNT-like: J = J0*exp(-B_cnt/(ln Omega)^2) for Omega>1
#   2 = induction time (as kinetics.InductionTimeAccumulator): a burst of seeds once a progress
#       variable reaches 1; handled per layer by ParticleColumn, not by the
#       engine (its continuous rate is zero; see minerals.Nucleation)
nuc_law_power = 0
nuc_law_cnt = 1
nuc_law_induction = 2
nuc_law_default = nuc_law_power
J0_nuc_default = 1.0e4  # #/m^3/s (power) / prefactor A (CNT)
gamma_nuc_default = 2.0
B_cnt_default = 20.0  # CNT barrier parameter
r_nuc_default = 1.0  # um

# Time step default [s]
dt_default = 3600.0
