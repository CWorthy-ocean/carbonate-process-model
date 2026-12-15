"""Induction-time nucleation (the box model's law) under the host API."""

import math

import numpy as np
import pytest

from particle_setup import make_column
from carbonate_process_model.particles import ParticleChemistry, ParticleState, ParticleColumn, ParticleError
from carbonate_process_model.particles.minerals import NUC_INDUCTION, Nucleation, RateLaw, brucite
from carbonate_process_model.particles.solver import default_params, solve_column
from carbonate_process_model.particles.types import State, Tendency

INERT = RateLaw(k_p25=0.0, k_n25=0.0)  # no growth or dissolution


def induction(**kw):
    args = dict(law=NUC_INDUCTION, omega_c=5.0, steepness=10.0, tau_ref=3600.0,
                n_seed=1e6, r_seed=2.0)
    args.update(kw)
    return Nucleation(**args)


def column(n_layers=1, nucleation=None, rate_law=INERT, sinking=False):
    p = default_params()
    if not sinking:
        p.cw = 0.0
    p.b0_frag, p.alpha_stick = 0.0, 0.0
    return ParticleColumn([brucite(rate_law=rate_law, nucleation=nucleation or induction())],
                          [10.0] * n_layers, 1.0, 50.0, 8, params=p)


def test_rate_is_the_box_models_law():
    nuc = induction(omega_c=3.0, steepness=2.0)
    om = np.array([0.5, 1.0, 1.0 + 1e-9, 3.0, 30.0])
    expect = [0.0, 0.0, 0.0, 1.0 / 3600.0,
              math.exp(-2.0 * (1 / math.log(30.0) ** 2 - 1 / math.log(3.0) ** 2)) / 3600.0]
    np.testing.assert_allclose(nuc.induction_rate(om), expect, rtol=1e-14, atol=0.0)
    assert induction(tau_ref=1e-3).induction_rate(10.0) == 1.0  # capped at 1 per s
    try:
        from carbonate_process_model.kinetics import InductionTimeAccumulator
    except ImportError:
        return
    ref = InductionTimeAccumulator(omega_c=3.0, steepness=2.0, n_seed=1.0, r_seed=1e-6,
                                   tau_ref=3600.0)
    for w in om:
        assert nuc.induction_rate(w) == pytest.approx(ref.onset_rate(float(w)), rel=1e-14)


def test_onset_after_tau_at_omega_c():
    """tau_ref = 3600 s at omega = omega_c: seeded after 1 h, within one step."""
    col = column()
    st = col.new_state()
    chem = ParticleChemistry({"brucite": 5.0}, 8.1, 15.0)
    dt, t, t_seed = 600.0, 0.0, None
    for _ in range(12):
        res = col.step(st, chem, dt)
        if res.diagnostics["brucite"]["seeded_N"][0] > 0.0:
            t_seed = t  # seeds go in at the start of the step
            break
        assert st.N.sum() == 0.0
        t += dt
    assert t_seed is not None and 3600.0 - dt <= t_seed <= 3600.0
    k = np.searchsorted(col.r_edges, 2.0) - 1
    assert st.N[0, 0, k] == pytest.approx(1e6) and st.N.sum() == pytest.approx(1e6)
    assert st.M[0, 0, k] == pytest.approx(1e6 * col.minerals[0].cm * 8.0, rel=1e-14)
    assert st.progress[0, 0] == 0.0
    # Solid is now present: no further seeding or progress.
    for _ in range(12):
        res = col.step(st, chem, dt)
        assert res.diagnostics["brucite"]["seeded_N"][0] == 0.0
    assert st.progress[0, 0] == 0.0 and st.N.sum() == pytest.approx(1e6)


def test_faster_onset_above_omega_c():
    col = column()
    st = col.new_state()
    col.step(st, ParticleChemistry({"brucite": 5.5}, 8.1, 15.0), 600.0)
    tau = 1.0 / col.minerals[0].nucleation.induction_rate(5.5)
    assert 600.0 < tau < 3600.0
    assert st.progress[0, 0] == pytest.approx(600.0 / tau, rel=1e-12)


@pytest.mark.parametrize("omega", [1.0, 0.5])
def test_no_onset_at_or_below_saturation(omega):
    col = column()
    st = col.new_state()
    for _ in range(100):
        col.step(st, ParticleChemistry({"brucite": omega}, 8.1, 15.0), 3600.0)
    assert st.progress.sum() == 0.0 and st.N.sum() == 0.0


def test_no_progress_while_solid_is_present():
    col = column(n_layers=2)
    st = col.new_state()
    col.add_particles(st, "brucite", 0, 1e-3, median_radius=5.0, gsd=1.3)
    st.progress[0] = [0.4, 0.4]
    col.step(st, ParticleChemistry({"brucite": 50.0}, 8.1, 15.0), 60.0)
    assert st.progress[0, 0] == 0.4  # solid present: held, not reset
    assert st.progress[0, 1] > 0.4  # bare layer advances


def test_seeding_conserves_elements():
    """At the seeding step, the solution loses stoich x seeded moles, layer by layer."""
    col = column(n_layers=2, nucleation=induction(tau_ref=600.0))
    st = col.new_state()
    chem = ParticleChemistry({"brucite": [5.0, 0.8]}, 8.1, 15.0)
    res = col.step(st, chem, 600.0)
    seeded = res.diagnostics["brucite"]["seeded_mol"]
    assert seeded[0] > 0.0 and seeded[1] == 0.0
    assert seeded[0] == pytest.approx(col.moles(st)["brucite"][0], rel=1e-14)
    np.testing.assert_array_equal(res.diagnostics["brucite"]["nucleated_mol"], seeded)
    np.testing.assert_allclose(res.solute_change["Mg"], -seeded, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(res.solute_change["ALK"], -2.0 * seeded, rtol=1e-14, atol=0.0)


def test_elements_conserved_with_seeding_and_full_physics():
    """Dissolved + particulate + exported stays constant through seeding, growth,
    dissolution, sinking, fragmentation and aggregation."""
    p = default_params()
    p.b0_frag, p.alpha_stick = 1e-2, 0.5
    law = RateLaw(k_p25=1e-9, k_n25=1e-9)
    col = ParticleColumn([brucite(rate_law=law, nucleation=induction(tau_ref=1800.0))],
                         [10.0] * 3, 1.0, 50.0, 8, params=p)
    st = col.new_state()
    chem = ParticleChemistry({"brucite": [8.0, 6.0, 0.7]}, 8.1, [20.0, 12.0, 4.0], salt=35.0)
    dz = col.grid.dz
    mg = alk = export = n_seeded = 0.0
    for _ in range(24):
        res = col.step(st, chem, 900.0)
        mg += (res.solute_change["Mg"] * dz).sum()
        alk += (res.solute_change["ALK"] * dz).sum()
        export += res.export["brucite"]
        n_seeded += res.diagnostics["brucite"]["seeded_N"].sum()
    particulate = (col.moles(st)["brucite"] * dz).sum()
    assert n_seeded > 0.0 and export > 0.0 and particulate > 0.0
    assert mg + particulate + export == pytest.approx(0.0, abs=1e-12 * particulate)
    assert alk + 2.0 * (particulate + export) == pytest.approx(0.0, abs=1e-12 * particulate)


def test_particle_state_progress_is_validated():
    col = column(n_layers=2)
    chem = ParticleChemistry({"brucite": 2.0}, 8.1, 15.0)
    st = col.new_state()
    assert st.progress.shape == (1, 2) and not st.progress.any()
    # Built without progress, it gets zeros and steps.
    bare = ParticleState(st.minerals, st.N.copy(), st.M.copy())
    np.testing.assert_array_equal(bare.progress, np.zeros((1, 2)))
    col.step(bare, chem, 60.0)
    for bad in (np.zeros((1, 3)), np.full((1, 2), -0.1), np.full((1, 2), np.nan),
                np.zeros((1, 2), dtype=np.float32)):
        st.progress = bad
        with pytest.raises(ValueError, match="progress"):
            col.step(st, chem, 60.0)


def test_induction_parameters_are_validated():
    for kw in [dict(omega_c=1.0), dict(omega_c=np.inf), dict(steepness=-1.0),
               dict(tau_ref=0.0), dict(n_seed=0.0), dict(n_seed=np.nan), dict(r_seed=0.0)]:
        with pytest.raises(ValueError):
            induction(**kw)
    with pytest.raises(ValueError, match="law"):
        Nucleation(law=7)
    with pytest.raises(ValueError, match="seed radius"):
        column(nucleation=induction(r_seed=60.0))
    col = column(nucleation=induction(r_seed=50.0))  # at r_max: inside
    assert col._seed_bin[0] == col.n_bins - 1
    params, grid, env, bins = make_column(8.1)
    params.nuc_law = NUC_INDUCTION
    with pytest.raises(ValueError, match="ParticleColumn"):
        solve_column(params, grid, env, bins, State(), Tendency())


def test_failed_step_leaves_progress_unchanged(monkeypatch):
    import carbonate_process_model.particles.column as column_mod
    col = column(n_layers=2, nucleation=induction(tau_ref=600.0))
    st = col.new_state()
    st.progress[0] = [0.5, 0.2]

    def fail(*args):
        raise ParticleError(ParticleError.STEP, "test")

    monkeypatch.setattr(column_mod, "advance_column", fail)
    with pytest.raises(ParticleError):
        col.step(st, ParticleChemistry({"brucite": 5.0}, 8.1, 15.0), 600.0)
    np.testing.assert_array_equal(st.progress[0], [0.5, 0.2])
    assert st.N.sum() == 0.0 and st.M.sum() == 0.0
