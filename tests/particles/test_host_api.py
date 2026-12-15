"""The host-facing API: ParticleColumn, minerals, host-supplied chemistry."""

import math
import warnings

import numpy as np
import pytest

from particle_setup import make_column
from carbonate_process_model.particles import constants as C
from carbonate_process_model.particles.chemistry import brucite_ksp_star, brucite_omega_seawater
from carbonate_process_model.particles import ParticleChemistry, ParticleColumn, ParticleError
from carbonate_process_model.particles.minerals import RateLaw, Nucleation, aragonite, arrhenius, brucite, calcite
from carbonate_process_model.particles.solver import builtin_omega_drdt, alloc_state, default_params, solve_column
from carbonate_process_model.particles.spectrum import init_state_from_spectrum
from carbonate_process_model.particles.types import Budget, State, Tendency

CALCITE_LAW = RateLaw(k_p25=1e-8, k_n25=1e-8, n_p=2.0, e_p=40e3, e_n=20e3)


# ------------------------------------------------------------ equivalence

def test_column_api_reproduces_solve_column():
    """Default brucite with the built-in omega gives solve_column's result exactly,
    in a column whose temperature and salinity (hence water) vary with depth."""
    p, grid, env, bins = make_column([8.1, 10.0, 9.0, 9.5], n_layers=4)
    env.temp_c = np.array([24.0, 15.0, 8.0, 3.0])
    env.salt = np.array([34.0, 35.0, 35.5, 36.0])
    p.b0_frag, p.alpha_stick, p.k_diss = 1e-2, 0.5, 1e-7
    p.dt, p.n_steps = 3600.0, 6
    s0 = State()
    alloc_state(s0, grid.n_layers, bins.n_bins)
    init_state_from_spectrum(p, bins, s0)
    N0, M0 = s0.N.copy(), s0.M.copy()
    solve_column(p, grid, env, bins, s0, Tendency(), Budget())

    law = RateLaw(k_p25=p.k_diss, k_n25=p.k_diss)
    col = ParticleColumn([brucite(rate_law=law)], grid.dz, 1.0, 50.0, 6, params=p)
    st = col.new_state()
    st.N[0], st.M[0] = N0, M0
    chem = ParticleChemistry({"brucite": builtin_omega_drdt(p, env)[0]}, env.ph, env.temp_c,
                           salt=env.salt)
    for _ in range(6):
        col.step(st, chem, 3600.0)
    np.testing.assert_array_equal(st.N[0], s0.N)
    np.testing.assert_array_equal(st.M[0], s0.M)


# ----------------------------------------------------------- conservation

def two_mineral_column(n_layers=4):
    minerals = [brucite(nucleation=Nucleation(J0=1e3)),
                calcite(rate_law=CALCITE_LAW, nucleation=Nucleation(J0=1e2))]
    p = default_params()
    p.b0_frag, p.alpha_stick = 1e-2, 0.5
    col = ParticleColumn(minerals, [10.0] * n_layers, 1.0, 50.0, 8, params=p)
    st = col.new_state()
    for k in range(n_layers):
        col.add_particles(st, "brucite", k, 0.2, median_radius=5.0, gsd=1.6)
        col.add_particles(st, "calcite", k, 0.1, median_radius=10.0, gsd=1.4)
    chem = ParticleChemistry(
        omega={"brucite": np.array([0.3, 5.0, 0.8, 20.0])[:n_layers],
               "calcite": np.array([3.0, 0.5, 1.5, 0.9])[:n_layers]},
        ph=np.full(n_layers, 8.0), temp_c=np.full(n_layers, 15.0))
    return col, st, chem


def element_inventory(col, st, solute, export):
    """mol/m^2 of each species: dissolved change + particulate + exported."""
    dz = col.grid.dz
    out = {}
    mol = col.moles(st)
    for m in col.minerals:
        for sp, nu in m.stoichiometry.items():
            part = nu * (mol[m.name] * dz).sum() + nu * export.get(m.name, 0.0)
            out[sp] = out.get(sp, 0.0) + part
    for sp, v in solute.items():
        out[sp] = out.get(sp, 0.0) + (v * dz).sum()
    return out


def test_elements_are_conserved():
    col, st, chem = two_mineral_column()
    before = element_inventory(col, st, {}, {})
    solute, export = {}, {}
    for _ in range(12):
        res = col.step(st, chem, 3600.0)
        for sp, v in res.solute_change.items():
            solute[sp] = solute.get(sp, 0.0) + v
        for name, e in res.export.items():
            export[name] = export.get(name, 0.0) + e
    after = element_inventory(col, st, solute, export)
    assert set(after) == {"Mg", "Ca", "DIC", "ALK"}
    for sp in after:
        assert after[sp] == pytest.approx(before[sp], rel=1e-10, abs=1e-12), sp
    assert all(e > 0.0 for e in export.values())  # particles did sink out
    assert np.any(solute["ALK"] > 0.0) and np.any(solute["ALK"] < 0.0)  # both directions


def test_stoichiometry_of_solute_changes():
    """Solute changes equal minus the change in particulate moles, per species.

    No sinking (so nothing is exported) and no nucleation: whatever the
    particles lose or gain, the solution gains or loses, times stoichiometry.
    """
    p = default_params()
    p.cw = 0.0
    p.b0_frag, p.alpha_stick = 1e-2, 0.5
    col = ParticleColumn([brucite(nucleation=Nucleation()), calcite(rate_law=CALCITE_LAW)],
                         [10.0, 10.0], 1.0, 50.0, 8, params=p)
    st = col.new_state()
    for k in range(2):
        col.add_particles(st, "brucite", k, 0.2, median_radius=5.0, gsd=1.6)
        col.add_particles(st, "calcite", k, 0.1, median_radius=10.0, gsd=1.4)
    chem = ParticleChemistry({"brucite": [0.3, 5.0], "calcite": [3.0, 0.5]}, 8.0, 15.0)
    before = col.moles(st)
    res = col.step(st, chem, 3600.0)
    after = col.moles(st)
    d_b = after["brucite"] - before["brucite"]
    d_c = after["calcite"] - before["calcite"]
    assert d_b[0] < 0.0 < d_b[1] and d_c[1] < 0.0 < d_c[0]  # each grows in one layer
    np.testing.assert_allclose(res.solute_change["Mg"], -d_b, rtol=1e-10)
    np.testing.assert_allclose(res.solute_change["Ca"], -d_c, rtol=1e-10)
    np.testing.assert_allclose(res.solute_change["DIC"], -d_c, rtol=1e-10)
    np.testing.assert_allclose(res.solute_change["ALK"], -2 * d_b - 2 * d_c, rtol=1e-10)


def test_undersaturated_dose_dissolves_and_returns_alkalinity():
    """A brucite dose in undersaturated water hands its Mg and 2 ALK per mol back."""
    law = RateLaw(k_p25=1e-5, k_n25=1e-5)  # dr/dt ~ -0.9 um/h
    p = default_params()
    p.cw = 0.0  # no sinking: everything dissolves in place
    col = ParticleColumn([brucite(rate_law=law)], [5.0], 1.0, 50.0, 8, params=p)
    st = col.new_state()
    col.add_particles(st, "brucite", 0, 0.1, median_radius=3.0, gsd=1.5)
    chem = ParticleChemistry({"brucite": [0.01]}, [8.1], [15.0])
    alk = 0.0
    for _ in range(48):
        alk += col.step(st, chem, 3600.0).solute_change["ALK"][0]
    left = col.moles(st)["brucite"][0]
    assert left < 1e-6 * 0.1
    assert alk == pytest.approx(2.0 * (0.1 - left), rel=1e-10)


# ------------------------------------------------------------ add_particles

def test_add_particles_lognormal_mass_and_sizes():
    col = ParticleColumn([brucite()], [10.0, 10.0], 1.0, 100.0, 8)
    st = col.new_state()
    dN, dM = col.add_particles(st, "brucite", 1, 0.3, median_radius=8.0, gsd=1.5)
    assert col.moles(st)["brucite"][1] == pytest.approx(0.3, rel=1e-13)
    assert col.moles(st)["brucite"][0] == 0.0
    occ = dN > 0
    r_mean = ((dM[occ] / dN[occ]) / col.minerals[0].cm) ** (1 / 3)
    assert np.all(r_mean >= col.bins.r_lo[occ] * (1 - 1e-12))
    assert np.all(r_mean <= col.bins.r_hi[occ] * (1 + 1e-12))
    # The bin holding the median radius holds the most particles.
    assert np.argmax(dN) == np.searchsorted(col.r_edges, 8.0) - 1


def test_add_particles_monodisperse_and_by_number():
    col = ParticleColumn([brucite()], [10.0], 1.0, 100.0, 8)
    st = col.new_state()
    dN, dM = col.add_particles(st, 0, 0, 0.01, median_radius=20.0, gsd=1.0)
    assert np.count_nonzero(dN) == 1
    assert dM.sum() / dN.sum() == pytest.approx(col.minerals[0].cm * 20.0 ** 3, rel=1e-12)
    w = np.zeros(8)
    w[[2, 5]] = [1.0, 3.0]
    dN, dM = col.add_particles(st, "brucite", 0, 0.02, number=w)
    assert dN[5] / dN[2] == pytest.approx(3.0)
    assert col.moles(st)["brucite"][0] == pytest.approx(0.03, rel=1e-13)


def test_add_particles_keeps_every_mean_in_its_bin():
    """Skewed and far-off lognormals: tails folded into the end bins, and bins far
    out in a tail, still have their mean particle size inside the bin."""
    col = ParticleColumn([brucite()], [10.0], 1.0, 100.0, 8)
    rng = np.random.default_rng(0)
    cases = [(0.8927, 1.2495), (0.01, 3.0), (500.0, 2.0), (1.0, 8.0)]
    cases += list(zip(np.exp(rng.uniform(-3, 6, 300)), 1.0 + np.exp(rng.uniform(-6, 1.5, 300))))
    lo, hi, cm = col.bins.r_lo, col.bins.r_hi, col.minerals[0].cm
    for r_med, gsd in cases:
        st = col.new_state()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dN, dM = col.add_particles(st, "brucite", 0, 0.1, median_radius=r_med, gsd=gsd)
        occ = dN > 0
        r_mean = ((dM[occ] / dN[occ]) / cm) ** (1 / 3)
        assert np.all(r_mean >= lo[occ] * (1 - 1e-12)) and np.all(r_mean <= hi[occ] * (1 + 1e-12)), (r_med, gsd)
        assert col.moles(st)["brucite"][0] == pytest.approx(0.1, rel=1e-12)


def test_add_particles_warns_when_mass_is_outside_the_bins():
    col = ParticleColumn([brucite()], [10.0], 1.0, 50.0, 8)
    st = col.new_state()
    with pytest.warns(UserWarning, match="outside"):
        col.add_particles(st, "brucite", 0, 0.1, median_radius=40.0, gsd=2.0)
    assert col.moles(st)["brucite"][0] == pytest.approx(0.1, rel=1e-13)


# ------------------------------------------------------- minerals, chemistry

def test_arrhenius_factor():
    """Brucite's neutral term (Ea = 42 kJ/mol) runs at ~0.55x its 25 C rate at 15 C."""
    f = arrhenius(1.0, 42e3, 288.15)
    assert f == pytest.approx(math.exp(-42e3 / 8.314462618 * (1 / 288.15 - 1 / 298.15)))
    assert 0.54 < f < 0.56


def test_rate_law_signs_and_acid_term():
    law = RateLaw(k_p25=2e-9, k_n25=1e-9, n_p=2.0, k_a25=1e-5, acid_order=0.5)
    T = 298.15
    assert law.surface_rate(1.0, 1e-8, T) == 0.0
    assert law.surface_rate(3.0, 1e-8, T) == pytest.approx(-2e-9 * 4.0)
    assert law.surface_rate(0.5, 1e-8, T) == pytest.approx((1e-5 * 1e-4 + 1e-9) * 0.5)
    no_growth = RateLaw(k_p25=2e-9, k_n25=1e-9, allow_growth=False)
    assert no_growth.surface_rate(3.0, 1e-8, T) == 0.0


def test_mineral_definitions():
    b, c, a = brucite(), calcite(rate_law=CALCITE_LAW), aragonite(rate_law=CALCITE_LAW)
    assert b.cm == pytest.approx(C.cm_default)
    assert b.stoichiometry == {"Mg": 1.0, "ALK": 2.0}
    assert c.stoichiometry == a.stoichiometry == {"Ca": 1.0, "DIC": 1.0, "ALK": 2.0}
    assert a.density > c.density
    with pytest.raises(ValueError, match="rate_law"):
        calcite()
    # A second population of the same mineral gets its own name.
    dosed = b.with_(name="brucite_dosed")
    col = ParticleColumn([b, dosed], [10.0])
    assert col.index("brucite_dosed") == 1
    with pytest.raises(ValueError, match="distinct"):
        ParticleColumn([b, b], [10.0])


def test_bad_inputs_are_rejected():
    col = ParticleColumn([brucite(), calcite(rate_law=CALCITE_LAW)], [10.0])
    st = col.new_state()
    for kw in [dict(median_radius=np.nan, gsd=1.5), dict(median_radius=np.inf, gsd=1.5),
               dict(median_radius=5.0, gsd=np.nan), dict(median_radius=5.0, gsd=np.inf),
               dict(median_radius=5.0, gsd=0.9),
               dict(number=[np.nan] + [1.0] * 7), dict(number=[np.inf] + [0.0] * 7)]:
        with pytest.raises(ValueError):
            col.add_particles(st, "brucite", 0, 0.1, **kw)
    assert not st.N.any() and not st.M.any()
    chem = ParticleChemistry({"brucite": 0.5, "calcite": 0.5}, 8.0, 15.0)
    bad = col.new_state()
    bad.N[0, 0, 0] = -1.0
    with pytest.raises(ValueError, match=">= 0"):
        col.step(bad, chem, 60.0)
    swapped = ParticleColumn([calcite(rate_law=CALCITE_LAW), brucite()], [10.0])
    with pytest.raises(ValueError, match="state holds"):
        swapped.step(st, chem, 60.0)
    f32 = col.new_state()
    f32.N = f32.N.astype(np.float32)
    with pytest.raises(ValueError, match="float64"):
        col.step(f32, chem, 60.0)
    with pytest.raises(ValueError, match="n_p"):
        RateLaw(k_p25=1e-8, k_n25=1e-8, n_p=0.0)
    with pytest.raises(ValueError, match="nucleation radius"):
        ParticleColumn([brucite(nucleation=Nucleation(J0=1.0, r_nuc=0.1))], [10.0], r_min=1.0)
    # A nucleation radius exactly at r_min is inside (no round-off at the edges).
    col = ParticleColumn([brucite(nucleation=Nucleation(J0=1.0, r_nuc=0.1))], [10.0], r_min=0.1, r_max=30.0)
    assert col.bins.r_lo[0] == 0.1 and col.bins.r_hi[-1] == 30.0


def test_failed_step_leaves_state_unchanged(monkeypatch):
    """If the second mineral fails, the first must not have advanced."""
    import carbonate_process_model.particles.column as column
    col, st, chem = two_mineral_column()
    N0, M0 = st.N.copy(), st.M.copy()
    calls = []
    real = column.advance_column

    def fail_second(*args):
        calls.append(1)
        if len(calls) == 2:
            raise ParticleError(ParticleError.STEP, "test")
        return real(*args)

    monkeypatch.setattr(column, "advance_column", fail_second)
    with pytest.raises(ParticleError, match="calcite"):
        col.step(st, chem, 3600.0)
    np.testing.assert_array_equal(st.N, N0)
    np.testing.assert_array_equal(st.M, M0)


def test_chemistry_is_validated():
    col = ParticleColumn([brucite(), calcite(rate_law=CALCITE_LAW)], [10.0, 10.0])
    st = col.new_state()
    with pytest.raises(ValueError, match="calcite"):
        col.step(st, ParticleChemistry({"brucite": [1.0, 1.0]}, 8.0, 15.0), 60.0)
    with pytest.raises(ValueError, match="finite"):
        col.step(st, ParticleChemistry({"brucite": [1.0, np.nan], "calcite": 1.0}, 8.0, 15.0), 60.0)
    with pytest.raises(ValueError, match="dt"):
        col.step(st, ParticleChemistry({"brucite": 1.0, "calcite": 1.0}, 8.0, 15.0), 0.0)
    with pytest.raises(ValueError, match="salt"):
        col.step(st, ParticleChemistry({"brucite": 1.0, "calcite": 1.0}, 8.0, 15.0, salt=-1.0), 60.0)


def test_standalone_brucite_ksp_matches_the_box_model():
    """Same calibration as carbonate_process_model.chemistry.base.brucite_ksp_star."""
    assert brucite_ksp_star(15.0, 35.0) == pytest.approx(5.270366031851568e-10, rel=1e-14)
    try:
        from carbonate_process_model.chemistry.base import brucite_ksp_star as ref
    except ImportError:
        return
    for T, S in [(2.0, 33.0), (15.0, 35.0), (28.0, 37.0)]:
        assert brucite_ksp_star(T, S) == pytest.approx(ref(T, S), rel=1e-14)
    om = brucite_omega_seawater(np.array([53.0, 53.0]), 15.0, 35.0, np.array([9.0, 10.0]))
    assert om[1] == pytest.approx(100.0 * om[0], rel=1e-12)  # Omega ~ OH^2 ~ 10^(2 pH)
