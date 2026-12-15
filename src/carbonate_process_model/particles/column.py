"""Host coupling: a column of size-resolved particles of one or more minerals.

This is where a host model couples to the particles model.

The host model owns the chemistry and calls this component once per time
step (operator splitting, as ROMS drives MARBL):

    col = ParticleColumn([brucite(), calcite(rate_law=...)], dz=[10.0] * 20)
    state = col.new_state()
    col.add_particles(state, "brucite", layer=0, moles=0.5, median_radius=5.0, gsd=1.5)
    ...
    chem = ParticleChemistry(omega={"brucite": om_b, "calcite": om_c},
                           ph=ph, temp_c=temp_c, salt=salt)
    res = col.step(state, chem, dt)
    alk += res.solute_change["ALK"]          # mol/m^3 over dt, per layer

Saturation states are held fixed over the step; the step is split into
substeps for stability. Each layer's temperature and salinity also set the
water's density and viscosity, hence the particles' settling speed and
collision rates (seawater.py). Minerals interact only through the host's
chemistry (no mixed aggregates).

Nucleation by an induction time (minerals.Nucleation with law
NUC_INDUCTION) is handled here, per (mineral, layer):
step() advances a progress variable (ParticleState.progress) and adds a
burst of seed particles when it reaches 1, before advancing the particles.

Units: N [#/m^3], M [g/m^3] per (layer, bin); solute changes [mol/m^3];
export [mol/m^2]. Bad arguments raise ValueError; a failed step raises
ParticleError. Each mineral is advanced by solver.advance_column with the
host's omega and the mineral's dr/dt.
"""

import math
import warnings
from dataclasses import dataclass, field, replace

import numpy as np

from . import constants as C
from .errors import ParticleError
from .seawater import fluid_from_ts
from .solver import advance_column, alloc_state, alloc_tendency, init_bins
from .spectrum import update_spectrum_from_nm
from .types import Bins, Budget, Grid, Params, State, Tendency, alloc_budget, build_vertical_grid

# A layer holding no more than this many mol/m^3 of a mineral counts as free
# of it for the induction-time law (about kinetics' 1e-15 mol/kg).
INDUCTION_SOLID_TOL = 1.0e-12


@dataclass
class ParticleChemistry:
    """Chemistry the host supplies for one step, per layer (top to bottom).

    omega: saturation state per mineral, {name: (n_layers,)}, already
        divided by any solubility factor the host applies.
    ph: total-scale pH (a_H = 10^-pH in the acid dissolution term).
    temp_c: temperature [C], for the Arrhenius rate constants and, with
        salt, the water's density, viscosity and Brownian temperature.
    salt: salinity (practical, ~ g/kg), for the water's density and
        viscosity (seawater.fluid_from_ts); default 35.

    Each of ph, temp_c and salt is (n_layers,) or a scalar for every layer.
    """

    omega: dict
    ph: np.ndarray
    temp_c: np.ndarray
    salt: np.ndarray = 35.0


@dataclass
class ParticleState:
    """N [#/m^3] and M [g/m^3], shape (n_minerals, n_layers, n_bins), and the
    induction-time nucleation progress, shape (n_minerals, n_layers).

    progress is dimensionless (onset at 1) and used only by minerals with the
    induction law; it is zeros if not given. The host may scale N and M in
    place (e.g. dilution: N *= f; M *= f).
    """

    minerals: tuple
    N: np.ndarray
    M: np.ndarray
    progress: np.ndarray = None

    def __post_init__(self):
        if self.progress is None:
            self.progress = np.zeros(np.shape(self.N)[:2])


@dataclass
class ParticleStepResult:
    """What one step exchanged with the solution and the seafloor.

    solute_change: {species: (n_layers,)} mol/m^3 added to the solution over
        the step (negative: taken up by growth or nucleation).
    export: {mineral: mol/m^2} sunk out of the bottom of the column.
    diagnostics: {mineral: {...}} with, per layer: dissolved_mol (net of
        growth), nucleated_mol (including seeded) and clipped_mol [mol/m^3];
        dissolved_N and nucleated_N [#/m^3]; seeded_mol and seeded_N, what the
        induction law added at the start of the step; progress, the
        induction progress after the step; omega and drdt [um/s], the values
        used. Per column: export_N [#/m^2], n_substeps, and fit_failures
        (cells whose spectrum fit failed at the end of the step).
    """

    solute_change: dict
    export: dict
    diagnostics: dict = field(default_factory=dict)


class ParticleColumn:
    """Size-spectrum particles of `minerals` in a column of layers `dz` [m].

    minerals: Mineral objects with distinct names. dz: layer thicknesses,
    top to bottom. r_min, r_max [um] and n_bins: log-spaced size bins in
    equivalent spherical radius.

    params (a Params, default Params()) sets the physics the minerals share:
    the settling prefactor cw, turbulence, fragmentation and aggregation.
    Each Mineral overrides the particle fields (density, mass law, molar
    volume, nucleation); its rate law replaces k_diss. The water's density,
    viscosity and temperature come from the chemistry's temp_c and salt at
    each step.
    """

    def __init__(self, minerals, dz, r_min=C.r_min_default, r_max=C.r_max_default,
                 n_bins=C.n_bins_default, params=None):
        self.minerals = tuple(minerals)
        names = [m.name for m in self.minerals]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"need one or more minerals with distinct names, got {names}")
        self._index = {n: i for i, n in enumerate(names)}

        dz = np.atleast_1d(np.asarray(dz, dtype=np.float64))
        if dz.ndim != 1 or dz.size < 1 or np.any(dz <= 0.0):
            raise ValueError("dz must be a 1-D array of positive layer thicknesses")
        self.grid = Grid()
        self.grid.n_layers = dz.size
        self.grid.dz = dz.copy()
        build_vertical_grid(self.grid)

        self.bins = Bins()
        init_bins(self.bins, r_min, r_max, n_bins)

        lo, hi = self.bins.r_lo[0], self.bins.r_hi[-1]
        self._seed_bin = []
        for m in self.minerals:
            nuc = m.nucleation
            if nuc.induction:
                if not lo <= nuc.r_seed <= hi:
                    raise ValueError(f"{m.name}: seed radius {nuc.r_seed} um is outside "
                                     f"the bins [{lo:g}, {hi:g}]")
                k = np.searchsorted(self.r_edges, nuc.r_seed, side="right") - 1
                self._seed_bin.append(int(np.clip(k, 0, self.n_bins - 1)))
                continue
            self._seed_bin.append(None)
            if nuc.J0 > 0.0 and not lo <= nuc.r_nuc <= hi:
                raise ValueError(f"{m.name}: nucleation radius {nuc.r_nuc} um is outside "
                                 f"the bins [{lo:g}, {hi:g}]")
        base = params if params is not None else Params()
        self.params = [self._mineral_params(base, m) for m in self.minerals]
        nl, nb = self.n_layers, self.n_bins
        self._ss = []
        self._tend = []
        for _ in self.minerals:
            s, t = State(), Tendency()
            alloc_state(s, nl, nb)
            alloc_tendency(t, nl, nb)
            self._ss.append(s)
            self._tend.append(t)

    @staticmethod
    def _mineral_params(base, mineral):
        p = replace(base)
        p.rho_p = mineral.rho_si
        p.cm = mineral.cm
        p.alpha = 3.0
        p.vm = mineral.molar_volume
        # The induction law seeds in step(); the engine's continuous rate is off.
        p.J0_nuc = 0.0 if mineral.nucleation.induction else mineral.nucleation.J0
        p.nuc_law = mineral.nucleation.law
        p.gamma_nuc = mineral.nucleation.gamma
        p.B_cnt = mineral.nucleation.B_cnt
        p.r_nuc = mineral.nucleation.r_nuc
        return p

    # ------------------------------------------------------------ geometry

    @property
    def n_layers(self):
        """Number of depth layers."""
        return self.grid.n_layers

    @property
    def n_bins(self):
        """Number of size bins."""
        return self.bins.n_bins

    @property
    def r_edges(self):
        """Bin edges [um], (n_bins + 1,)."""
        return np.concatenate([self.bins.r_lo, self.bins.r_hi[-1:]])

    def index(self, mineral):
        """Position of `mineral` (a name, Mineral or index) in the state arrays."""
        if isinstance(mineral, (int, np.integer)):
            if not 0 <= mineral < len(self.minerals):
                raise IndexError(mineral)
            return int(mineral)
        name = getattr(mineral, "name", mineral)
        if name not in self._index:
            raise KeyError(f"{name!r} is not in this column ({list(self._index)})")
        return self._index[name]

    # --------------------------------------------------------------- state

    def new_state(self):
        """An empty ParticleState for this column: no particles, zero progress."""
        shape = (len(self.minerals), self.n_layers, self.n_bins)
        return ParticleState(tuple(m.name for m in self.minerals), np.zeros(shape), np.zeros(shape),
                             np.zeros(shape[:2]))

    def moles(self, state):
        """Particulate mol/m^3 per mineral per layer, {name: (n_layers,)}."""
        return {m.name: state.M[i].sum(axis=1) / m.molar_mass
                for i, m in enumerate(self.minerals)}

    def add_particles(self, state, mineral, layer, moles, *, median_radius=None, gsd=None,
                      number=None):
        """Add `moles` mol/m^3 of solid `mineral` to `layer`.

        Give the size distribution either as a lognormal in radius (by number:
        `median_radius` [um] and geometric standard deviation `gsd` >= 1; gsd = 1
        puts every particle at median_radius) or as `number`, the relative
        number of particles per bin, placed at bin-centre sizes. The result is
        scaled so the added mass is exactly `moles`. Mass of the lognormal that
        falls outside [r_min, r_max] is folded into the end bins (keeping their
        mean particle size); a warning is issued if it exceeds 1%.

        Returns (dN, dM), the (n_bins,) number and mass added.
        """
        i = self.index(mineral)
        m = self.minerals[i]
        if not 0 <= layer < self.n_layers:
            raise IndexError(f"layer {layer} outside 0..{self.n_layers - 1}")
        if moles < 0.0 or not math.isfinite(moles):
            raise ValueError(f"moles must be finite and >= 0, not {moles}")
        if moles == 0.0:
            return np.zeros(self.n_bins), np.zeros(self.n_bins)
        mass = moles * m.molar_mass  # g/m^3
        cm = m.cm
        if number is not None:
            if median_radius is not None or gsd is not None:
                raise ValueError("give either number or (median_radius, gsd), not both")
            w = np.asarray(number, dtype=np.float64)
            if (w.shape != (self.n_bins,) or not np.all(np.isfinite(w)) or np.any(w < 0.0)
                    or not np.any(w > 0.0)):
                raise ValueError(f"number must be (n_bins,) = ({self.n_bins},), finite, >= 0, "
                                 "not all zero")
            m_each = cm * self.bins.r ** 3
        else:
            if median_radius is None or gsd is None:
                raise ValueError("give median_radius and gsd (or number)")
            w, m_each = self._lognormal(cm, float(median_radius), float(gsd), m.name)
        M_add = w * m_each
        M_add *= mass / M_add.sum()
        N_add = np.where(w > 0.0, M_add / np.where(m_each > 0.0, m_each, 1.0), 0.0)
        state.N[i, layer] += N_add
        state.M[i, layer] += M_add
        return N_add, M_add

    def _lognormal(self, cm, r_med, gsd, name):
        """Per-bin number weight and mean particle mass of a number lognormal."""
        if not (math.isfinite(r_med) and math.isfinite(gsd) and r_med > 0.0 and gsd >= 1.0):
            raise ValueError(f"need median_radius > 0 and gsd >= 1, got {r_med}, {gsd}")
        lo, hi = self.bins.r_lo, self.bins.r_hi
        if gsd == 1.0:
            k = int(np.clip(np.searchsorted(self.r_edges, r_med, side="right") - 1,
                            0, self.n_bins - 1))
            if not lo[0] <= r_med <= hi[-1]:
                warnings.warn(f"{name}: median_radius {r_med} um is outside the bins; "
                              f"all mass goes into bin {k}", stacklevel=3)
            w = np.zeros(self.n_bins)
            w[k] = 1.0
            m_each = np.full(self.n_bins, cm * r_med ** 3)
            if not lo[k] <= r_med <= hi[k]:
                m_each[k] = cm * self.bins.r[k] ** 3
            return w, m_each
        mu, sig = math.log(r_med), math.log(gsd)

        def cdf(x, shift):
            z = (np.log(x) - mu - shift) / (sig * math.sqrt(2.0))
            return 0.5 * (1.0 + np.vectorize(math.erf)(z))

        e = self.r_edges.copy()
        e_open = e.copy()
        e_open[0], e_open[-1] = 1e-300, 1e300  # tails fold into the end bins
        f_N = np.diff(cdf(e_open, 0.0))
        f_M = np.diff(cdf(e_open, 3.0 * sig * sig))  # mass-weighted: median r exp(3 sig^2)
        outside = 1.0 - float(np.diff(cdf(e, 3.0 * sig * sig)).sum())
        if outside > 0.01:
            warnings.warn(f"{name}: {100 * outside:.1f}% of the added mass lies outside "
                          f"[{e[0]:g}, {e[-1]:g}] um and is folded into the end bins",
                          stacklevel=3)
        mean_r3 = math.exp(3.0 * mu + 4.5 * sig * sig)  # E[r^3]
        with np.errstate(all="ignore"):
            m_each = np.where(f_N > 0.0, cm * mean_r3 * f_M / f_N, 0.0)
        # Keep every bin's mean particle size inside the bin: the end bins hold
        # the folded tails, and far in a tail the CDF differences lose precision.
        m_each = np.where(f_N > 0.0, np.clip(m_each, cm * lo ** 3, cm * hi ** 3), 0.0)
        w = np.where(m_each > 0.0, f_M / np.where(m_each > 0.0, m_each, 1.0), 0.0)
        return w, m_each

    # ---------------------------------------------------------------- step

    def _check_chem(self, chem):
        nl = self.n_layers
        ph = np.broadcast_to(np.asarray(chem.ph, dtype=np.float64), (nl,))
        temp_c = np.broadcast_to(np.asarray(chem.temp_c, dtype=np.float64), (nl,))
        omegas = []
        for m in self.minerals:
            if m.name not in chem.omega:
                raise ValueError(f"chemistry has no omega for {m.name!r}")
            om = np.broadcast_to(np.asarray(chem.omega[m.name], dtype=np.float64), (nl,))
            if not np.all(np.isfinite(om)) or np.any(om < 0.0):
                raise ValueError(f"omega for {m.name!r} must be finite and >= 0")
            omegas.append(om)
        if not (np.all(np.isfinite(ph)) and np.all(np.isfinite(temp_c))):
            raise ValueError("ph and temp_c must be finite")
        salt = np.broadcast_to(np.asarray(chem.salt, dtype=np.float64), (nl,))
        if not np.all(np.isfinite(salt)) or np.any(salt < 0.0):
            raise ValueError("salt must be finite and >= 0")
        return omegas, ph, temp_c, fluid_from_ts(temp_c, salt)

    def _check_state(self, state):
        names = tuple(m.name for m in self.minerals)
        if tuple(state.minerals) != names:
            raise ValueError(f"state holds {tuple(state.minerals)}, column has {names}")
        shape = (len(names), self.n_layers, self.n_bins)
        for a in (state.N, state.M):
            if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != np.float64:
                raise ValueError(f"state N and M must be float64 arrays of shape {shape}")
            if not np.all(np.isfinite(a)) or np.any(a < 0.0):
                raise ValueError("state N and M must be finite and >= 0")
        pr = state.progress
        if not isinstance(pr, np.ndarray) or pr.shape != shape[:2] or pr.dtype != np.float64:
            raise ValueError(f"state progress must be a float64 array of shape {shape[:2]}")
        if not np.all(np.isfinite(pr)) or np.any(pr < 0.0):
            raise ValueError("state progress must be finite and >= 0")

    def _induction(self, state, omegas, dt, N, M):
        """Advance induction progress and seed, at the start of a step, into N and M.

        Per layer of each induction-law mineral: with no solid present (layer
        moles <= INDUCTION_SOLID_TOL), progress grows by dt / tau(omega) at
        this step's omega; once it reaches 1, n_seed particles of radius
        r_seed go into the bin holding r_seed and progress restarts from 0.
        At most one seeding per layer per step (progress beyond 1 is
        dropped). N and M (copies) are modified; returns the new progress
        and the seeded number and mass [g/m^3], each (n_minerals, n_layers).
        """
        progress = state.progress.copy()
        seed_N = np.zeros(progress.shape)
        seed_M = np.zeros(progress.shape)
        for i, m in enumerate(self.minerals):
            nuc = m.nucleation
            if not nuc.induction:
                continue
            bare = state.M[i].sum(axis=1) / m.molar_mass <= INDUCTION_SOLID_TOL
            p = np.where(bare, progress[i] + dt * nuc.induction_rate(omegas[i]), progress[i])
            fire = bare & (p >= 1.0)
            k = self._seed_bin[i]
            mass = nuc.n_seed * m.cm * nuc.r_seed ** 3
            N[i, fire, k] += nuc.n_seed
            M[i, fire, k] += mass
            seed_N[i] = np.where(fire, nuc.n_seed, 0.0)
            seed_M[i] = np.where(fire, mass, 0.0)
            progress[i] = np.where(fire, 0.0, p)
        return progress, seed_N, seed_M

    def step(self, state, chem, dt):
        """Advance `state` in place by `dt` [s] under fixed chemistry `chem`.

        Minerals with the induction nucleation law are seeded first (operator
        split: progress advanced and seeds added at the start of the step,
        then the step runs; see _induction); the seeds' mass is taken from
        the solution and reported as nucleated.

        All or nothing: if any mineral fails, ParticleError is raised and
        `state` (N, M and progress) is left unchanged.
        """
        if not (dt > 0.0 and math.isfinite(dt)):
            raise ValueError(f"dt must be > 0, not {dt}")
        self._check_state(state)
        omegas, ph, temp_c, fluid = self._check_chem(chem)

        nl = self.n_layers
        solute = {}
        export = {}
        diags = {}
        start_N, start_M = state.N.copy(), state.M.copy()
        progress, seed_N, seed_M = self._induction(state, omegas, float(dt), start_N, start_M)
        new_N, new_M = start_N.copy(), start_M.copy()
        for i, m in enumerate(self.minerals):
            p, ss, tend = self.params[i], self._ss[i], self._tend[i]
            drdt = np.asarray(m.radius_tendency(omegas[i], ph, temp_c), dtype=np.float64)
            ss.N = start_N[i].copy()
            ss.M = start_M[i].copy()
            budget = Budget()
            alloc_budget(budget, nl)
            try:
                advance_column(p, self.grid, self.bins, ss, tend, budget, float(dt),
                               omegas[i], drdt, fluid)
            except ParticleError as e:
                raise ParticleError(e.code, f"{m.name}: {e.detail}") from e
            update_spectrum_from_nm(p, self.bins, ss)
            new_N[i] = ss.N
            new_M[i] = ss.M

            mw = m.molar_mass
            dissolved = budget.dissolved_M / mw
            seeded = seed_M[i] / mw
            nucleated = budget.nucleated_M / mw + seeded
            clipped = budget.clipped_M / mw
            # Clipped mass was added to the particles to keep them
            # non-negative; take it from the solution so elements are conserved.
            released = dissolved - nucleated - clipped
            for species, nu in m.stoichiometry.items():
                solute[species] = solute.get(species, np.zeros(nl)) + nu * released
            export[m.name] = budget.export_M / mw
            diags[m.name] = {
                "dissolved_mol": dissolved,
                "nucleated_mol": nucleated,
                "clipped_mol": clipped,
                "dissolved_N": budget.dissolved_N.copy(),
                "nucleated_N": budget.nucleated_N + seed_N[i],
                "seeded_mol": seeded,
                "seeded_N": seed_N[i].copy(),
                "progress": progress[i].copy(),
                "export_N": budget.export_N,
                "omega": omegas[i].copy(),
                "drdt": np.broadcast_to(drdt, (nl,)).copy(),
                "n_substeps": budget.n_substeps,
                "fit_failures": int(np.count_nonzero(ss.fit_failed)),
            }
        state.N[...] = new_N
        state.M[...] = new_M
        state.progress[...] = progress
        return ParticleStepResult(solute, export, diags)
