"""The water's density and viscosity from T and S, and what they change:
settling speed, shear rate and the collision kernel, layer by layer."""

import numpy as np
import pytest

from carbonate_process_model.particles import ParticleChemistry, ParticleColumn, brucite
from carbonate_process_model.particles.minerals import Nucleation, RateLaw
from carbonate_process_model.particles.processes import collision_kernel, compute_sinking, settling_velocity, shear_rate
from carbonate_process_model.particles.seawater import fluid_from_ts, seawater_density, seawater_viscosity
from carbonate_process_model.particles.solver import alloc_state, alloc_tendency, default_params, init_bins
from carbonate_process_model.particles.types import Bins, Fluid, Grid, State, Tendency, build_vertical_grid

from particle_setup import physics_off


def test_viscosity_check_values():
    """Sharqawy et al. (2010) eqs. 22-23."""
    assert seawater_viscosity(15.0, 35.0) == pytest.approx(1.22e-3, rel=2e-3)
    assert seawater_viscosity(15.0, 0.0) == pytest.approx(1.138e-3, rel=1e-3)
    assert seawater_viscosity(5.0, 35.0) > seawater_viscosity(25.0, 35.0)  # colder is thicker
    np.testing.assert_allclose(seawater_viscosity(np.array([15.0, 15.0]), 35.0),
                               seawater_viscosity(15.0, 35.0))


def test_density_check_values():
    """UNESCO (1981) / Millero & Poisson (1981) one-atmosphere equation of state."""
    assert seawater_density(15.0, 35.0) == pytest.approx(1025.97, abs=0.01)
    assert seawater_density(0.0, 0.0) == pytest.approx(999.842594, abs=1e-9)
    assert seawater_density(5.0, 35.0) > seawater_density(25.0, 35.0)


def test_fluid_from_ts_and_validation():
    f = fluid_from_ts([5.0, 25.0], 35.0)
    assert f.rho_w.shape == f.mu_w.shape == f.temp_k.shape == (2,)
    np.testing.assert_allclose(f.temp_k, [278.15, 298.15])
    with pytest.raises(ValueError):
        fluid_from_ts(15.0, -1.0)
    with pytest.raises(ValueError):
        fluid_from_ts(np.nan, 35.0)


def test_settling_slower_in_cold_water_by_the_viscosity_ratio():
    p = default_params()
    cold, warm = fluid_from_ts(5.0, 35.0), fluid_from_ts(25.0, 35.0)
    ws_c, ws_w = settling_velocity(p, 1.0, cold), settling_velocity(p, 1.0, warm)
    drho = (p.rho_p - cold.rho_w) / (p.rho_p - warm.rho_w)
    assert ws_c / ws_w == pytest.approx(float(warm.mu_w / cold.mu_w) * float(drho), rel=1e-12)
    # At equal density, exactly the viscosity ratio.
    same_rho = Fluid(warm.rho_w, cold.mu_w, cold.temp_k)
    assert settling_velocity(p, 1.0, same_rho) / ws_w == pytest.approx(
        float(warm.mu_w / cold.mu_w), rel=1e-12)
    assert ws_c < ws_w
    # The default cw is (2/9) g 1e-12 / mu_w, so it becomes Stokes at the layer's mu.
    stokes = (2.0 / 9.0) * 9.81 * (p.rho_p - cold.rho_w) * 1e-12 / cold.mu_w
    assert ws_c == pytest.approx(float(stokes), rel=1e-12)
    # cw = 0 still switches sinking off.
    p.cw = 0.0
    assert settling_velocity(p, 1.0, cold) == 0.0


def test_shear_rate_uses_the_kinematic_viscosity():
    p = default_params()
    f = fluid_from_ts(10.0, 35.0)
    assert shear_rate(p, f) == pytest.approx(float(np.sqrt(p.eps_turb * f.rho_w / f.mu_w)))


def test_brownian_kernel_scales_with_t_over_mu():
    p = default_params()
    p.cw = 0.0  # no differential settling
    p.eps_turb = 0.0  # no shear: Brownian only
    cold, warm = fluid_from_ts(2.0, 35.0), fluid_from_ts(28.0, 35.0)
    k_c, k_w = collision_kernel(p, 2.0, 5.0, cold), collision_kernel(p, 2.0, 5.0, warm)
    expect = float((warm.temp_k / warm.mu_w) / (cold.temp_k / cold.mu_w))
    assert k_w / k_c == pytest.approx(expect, rel=1e-12)
    # Per-layer arrays give each layer's kernel.
    both = collision_kernel(p, 2.0, 5.0, fluid_from_ts([2.0, 28.0], 35.0))
    np.testing.assert_allclose(both, [k_c, k_w], rtol=1e-14)


def test_warm_layer_sinks_faster():
    """With the same particles in both layers, the warm layer's outflow is larger."""
    p = default_params()
    bins, grid = Bins(), Grid()
    init_bins(bins, 1.0, 50.0, 6)
    grid.n_layers, grid.dz = 2, np.array([10.0, 10.0])
    build_vertical_grid(grid)
    st, tend = State(), Tendency()
    alloc_state(st, 2, 6)
    alloc_tendency(tend, 2, 6)
    st.N[:] = 1e6
    st.M[:] = 1e6 * p.cm * bins.r ** 3
    for temps in ([25.0, 5.0], [5.0, 25.0]):
        compute_sinking(p, grid, bins, st, tend, fluid_from_ts(temps, 35.0))
        out_top = -tend.dM_vert[0].sum() * grid.dz[0]  # g/m^2/s leaving layer 0
        out_bottom = tend.export_M_rate
        assert (out_top > out_bottom) == (temps[0] > temps[1])


def test_column_exports_more_from_a_warm_bottom_layer():
    """Host API: the same dose in the bottom layer sinks out faster when it is warm."""
    p = default_params()
    physics_off(p)
    p.cw = default_params().cw
    exports = []
    for temps in ([20.0, 4.0], [20.0, 28.0]):
        col = ParticleColumn([brucite(rate_law=RateLaw(k_p25=0.0, k_n25=0.0),
                                      nucleation=Nucleation())], [10.0, 10.0], 1.0, 50.0, 6,
                             params=p)
        st = col.new_state()
        col.add_particles(st, "brucite", 1, 0.1, median_radius=10.0, gsd=1.5)
        res = col.step(st, ParticleChemistry({"brucite": 1.0}, 8.1, temps, salt=35.0), 600.0)
        exports.append(res.export["brucite"])
    assert exports[1] > exports[0] > 0.0
