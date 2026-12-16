"""CarbonateBoxModel coupled to size-resolved particles (operator splitting)."""

import numpy as np
import pytest

from carbonate_process_model import particles

from carbonate_process_model.kinetics import RateLaw
from carbonate_process_model.particles import Params
from carbonate_process_model.box import CarbonateBoxModel, Dose, additional_uptake
from carbonate_process_model.coupling import ParticlePopulation, SizeDistribution, SizeResolvedParticles
from carbonate_process_model.chemistry.base import MMOL_M3_PER_MOL_KG
from carbonate_process_model.chemistry.kei_co2_python import KeiCO2PythonSolver

WATER = dict(dic0=2050.0, alk=2300.0, temp=15.0, sal=35.0, wind=0.0)
# Brucite's roughness (and growth constants) are blank in rate_parameters.csv.
BRUCITE = dict(mineral="Brucite", overrides=dict(roughness=1000.0), allow_growth=False)
CALCITE_LAW = RateLaw(mineral="Calcite", molar_mass=100.0869, density=2.71, roughness=1.0,
                      k_p25=1e-9, e_p=0.0, n_p=2.0, k_a25=0.0, e_a=0.0, acid_order=0.0,
                      k_n25=1e-9, e_n=0.0)
SLURRY = SizeDistribution(median_radius=3.0, gsd=1.6)


def model(populations, settling=True, dt=900.0, **kw):
    parts = SizeResolvedParticles(populations, r_min=0.5, r_max=100.0, n_bins=12,
                                  params=None if settling else Params(cw=0.0))
    return CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=5.0, dt=dt, transfer_velocity=0.0,
                             particles=parts, **kw)


def last(df, col):
    return float(df[col].iloc[-1])


# ------------------------------------------------------------- conservation

def test_brucite_dose_conserves_mg_and_alk():
    """Dissolved + particulate + exported Mg stays equal to the dose; ALK rises 2:1."""
    m = model([ParticlePopulation(**BRUCITE)])
    dose = 2e-4  # mol/kg
    df = m.run(days=2, doses=[Dose(0.0, "Mg(OH)2", dose, particles=SLURRY)], **WATER)
    dosed = dose * MMOL_M3_PER_MOL_KG
    assert df.particles_brucite_dosed.iloc[1] == pytest.approx(dosed, rel=1e-12)
    mg_excess = df.mg - df.mg.iloc[0]
    total = mg_excess + df.particles_brucite_mol + df.particles_brucite_export / 5.0
    np.testing.assert_allclose(total.iloc[1:], dosed, rtol=1e-10)
    np.testing.assert_allclose(df.alk - 2300.0, 2.0 * mg_excess, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(df.dic, 2050.0, rtol=1e-12)  # no gas exchange
    assert last(df, "particles_brucite_mol") < 0.05 * dosed  # mostly dissolved
    assert last(df, "particles_brucite_export") > 0.0  # some sank out first
    assert df.alk_dose.sum() == 0.0  # a solid dose adds no ALK at once


def test_calcite_growth_conserves_ca_dic_alk():
    """Calcite grows in supersaturated seawater, drawing down Ca, DIC and 2 ALK per mol."""
    m = model([ParticlePopulation("Calcite", rate=CALCITE_LAW)])
    df = m.run(days=1, doses=[Dose(0.0, "Calcite", 1e-4, particles=SLURRY)], **WATER)
    dosed = 1e-4 * MMOL_M3_PER_MOL_KG
    ca_excess = df.ca - df.ca.iloc[0]
    total = ca_excess + df.particles_calcite_mol + df.particles_calcite_export / 5.0
    np.testing.assert_allclose(total.iloc[1:], dosed, rtol=1e-10)
    assert last(df, "particles_calcite_dissolved") < 0.0  # net growth
    np.testing.assert_allclose(df.alk - 2300.0, 2.0 * ca_excess, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(df.dic - 2050.0, ca_excess, rtol=1e-10, atol=1e-9)


def test_track_cations_false_drops_ca_and_mg():
    m = model([ParticlePopulation(**BRUCITE)], track_cations=False)
    df = m.run(days=1, doses=[Dose(0.0, "Brucite", 2e-4, particles=SLURRY)], **WATER)
    assert (df.mg == df.mg.iloc[0]).all()
    assert last(df, "alk") > 2300.0


# --------------------------------------------------------------- doses

def test_fast_dissolution_approaches_instant_dose():
    """Small particles that dissolve quickly and do not sink give the instant-dose ALK."""
    instant = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=5.0, transfer_velocity=0.0).run(
        days=1, doses=[Dose(0.0, "Mg(OH)2", 2e-4)], **WATER)
    m = model([ParticlePopulation(**BRUCITE)], settling=False)
    solid = m.run(days=1, doses=[Dose(0.0, "Mg(OH)2", 2e-4,
                                      particles=SizeDistribution(median_radius=1.0, gsd=1.2))], **WATER)
    assert last(solid, "alk") == pytest.approx(last(instant, "alk"), rel=1e-6)
    assert solid.alk.iloc[0] == 2300.0 < instant.alk.iloc[0]  # but not at once


def test_larger_particles_sink_out_and_deliver_less_alkalinity():
    out = {}
    for r in (2.0, 20.0):
        m = model([ParticlePopulation(**BRUCITE)])
        df = m.run(days=2, doses=[Dose(0.0, "Brucite", 2e-4,
                                       particles=SizeDistribution(median_radius=r, gsd=1.3))], **WATER)
        out[r] = (last(df, "alk") - 2300.0, last(df, "particles_brucite_export"))
    assert out[20.0][1] > out[2.0][1]
    assert out[20.0][0] < out[2.0][0]


def test_dose_spread_over_hours_adds_equal_parts():
    m = model([ParticlePopulation(**BRUCITE)], settling=False)
    df = m.run(days=1, doses=[Dose(1.0, "Brucite", 2e-4, duration_hours=2.0, particles=SLURRY)], **WATER)
    dosed = df.set_index("hour").particles_brucite_dosed
    total = 2e-4 * MMOL_M3_PER_MOL_KG
    # Rows are the state at the start of each step, after that step's dose
    # (as for dissolved doses): 8 parts of 15 min from hour 1.
    assert dosed.loc[0.75] == 0.0
    assert dosed.loc[1.0] == pytest.approx(total / 8, rel=1e-12)
    assert dosed.loc[2.0] == pytest.approx(5 * total / 8, rel=1e-12)
    assert dosed.loc[2.75] == dosed.loc[3.0] == pytest.approx(total, rel=1e-12)


def test_two_populations_of_one_mineral():
    """A dosed and a precipitated brucite population, addressed by name."""
    pops = [ParticlePopulation(**BRUCITE, name="brucite_dosed"),
            ParticlePopulation(**BRUCITE, name="brucite_formed")]
    m = model(pops)
    df = m.run(days=1, doses=[Dose(0.0, "Brucite", 1e-4, particles=SLURRY, population="brucite_dosed")],
               **WATER)
    assert last(df, "particles_brucite_dosed_dosed") > 0.0
    assert (df.particles_brucite_formed_mol == 0.0).all()
    with pytest.raises(ValueError, match="no single"):
        m.run(days=1, doses=[Dose(0.0, "Brucite", 1e-4, particles=SLURRY)], **WATER)


# ----------------------------------------------- against MineralKinetics

def test_monodisperse_dissolution_matches_mineral_kinetics():
    """One size, dissolution only: the particles model agrees with the monodisperse
    MineralKinetics integration (same rate law) to within 0.5% (12 bins;
    1.6% with 4, 0.2% with 40)."""
    from carbonate_process_model.kinetics import InductionTimeAccumulator, MineralKinetics, rate_law

    law = rate_law("Brucite", roughness=1000.0)
    m0 = 2e-4
    never = InductionTimeAccumulator(omega_c=50.0, steepness=1.0, tau_ref=1.0, n_seed=1.0, r_seed=1e-6)
    mk = MineralKinetics(law, never, n0=m0 / law.particle_mass(5e-6), m0=m0)
    ref = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=5.0, transfer_velocity=0.0,
                            minerals=[mk]).run(days=1, **WATER)
    p = Params()
    p.cw = p.b0_frag = p.alpha_stick = 0.0
    parts = SizeResolvedParticles([ParticlePopulation(**BRUCITE)], r_min=0.5, r_max=10.0, n_bins=12,
                              params=p)
    ss = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=5.0, transfer_velocity=0.0,
                           particles=parts).run(
        days=1, doses=[Dose(0.0, "Brucite", m0, particles=SizeDistribution(median_radius=5.0, gsd=1.0))],
        **WATER)
    np.testing.assert_allclose(ss.alk.iloc[4:] - 2300.0, ref.alk.iloc[4:] - 2300.0, rtol=5e-3)


# ------------------------------------------------- splitting and dilution

def test_operator_splitting_converges_with_dt():
    """Halving dt changes the ALK trajectory less and less (first order)."""
    finals = []
    for dt in (1800.0, 900.0, 450.0):
        m = model([ParticlePopulation(**BRUCITE)], dt=dt)
        df = m.run(days=1, doses=[Dose(0.0, "Brucite", 3e-4, particles=SLURRY)], **WATER)
        finals.append(float(df.set_index("time").alk.loc[6 * 3600.0]))
    d1, d2 = abs(finals[0] - finals[1]), abs(finals[1] - finals[2])
    assert d2 < 0.7 * d1
    assert d2 < 1e-3 * (finals[2] - 2300.0)


def test_dilution_removes_particles():
    m = model([ParticlePopulation(**BRUCITE)], settling=False, dilution=1.0)
    df = m.run(days=1, doses=[Dose(0.0, "Brucite", 2e-4,
                                   particles=SizeDistribution(median_radius=40.0, gsd=1.1))], **WATER)
    no_dil = model([ParticlePopulation(**BRUCITE)], settling=False).run(
        days=1, doses=[Dose(0.0, "Brucite", 2e-4, particles=SizeDistribution(median_radius=40.0, gsd=1.1))],
        **WATER)
    assert last(df, "particles_brucite_mol") < 0.5 * last(no_dil, "particles_brucite_mol")


# -------------------------------------------------------------- errors

def test_blank_rate_parameters_are_reported():
    with pytest.raises(ValueError, match="roughness"):
        SizeResolvedParticles([ParticlePopulation("Brucite", allow_growth=False)])
    with pytest.raises(ValueError, match="k_p25"):
        SizeResolvedParticles([ParticlePopulation("Brucite", overrides=dict(roughness=1.0))])


def test_particle_dose_needs_particles():
    m = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=5.0, transfer_velocity=0.0)
    with pytest.raises(ValueError, match="particles="):
        m.run(days=1, doses=[Dose(0.0, "Brucite", 1e-4, particles=SLURRY)], **WATER)
    m = model([ParticlePopulation(**BRUCITE)])
    with pytest.raises(ValueError, match="NaOH"):
        m.run(days=1, doses=[Dose(0.0, "NaOH", 1e-4, particles=SLURRY)], **WATER)


def test_mineral_kinetics_and_size_resolved_particles_together():
    """MineralKinetics aragonite growing on seeds while size-resolved brucite dissolves:
    both draw on the same box, and every element still balances."""
    from carbonate_process_model.kinetics import InductionTimeAccumulator, MineralKinetics, rate_law

    arag_law = rate_law("Aragonite", roughness=1.0, k_p25=5e-9, e_p=0.0, n_p=2.0, k_a25=0.0, e_a=0.0,
                        acid_order=0.5, k_n25=0.0, e_n=0.0)
    m0 = 5e-5  # mol/kg of aragonite seeds
    never = InductionTimeAccumulator(omega_c=50.0, steepness=1.0, tau_ref=1.0, n_seed=1.0, r_seed=1e-6)
    aragonite = MineralKinetics(arag_law, never, n0=m0 / arag_law.particle_mass(2e-6), m0=m0)
    m = model([ParticlePopulation(**BRUCITE)], minerals=[aragonite])
    df = m.run(days=1, doses=[Dose(0.0, "Brucite", 2e-4, particles=SLURRY)], **WATER)
    dosed = 2e-4 * MMOL_M3_PER_MOL_KG
    mg_x = df.mg - df.mg.iloc[0]
    ca_x = df.ca - df.ca.iloc[0]
    arag_grown = df.aragonite_m - m0 * MMOL_M3_PER_MOL_KG  # mmol/m^3
    assert last(df, "aragonite_m") > m0 * MMOL_M3_PER_MOL_KG  # aragonite grew
    assert last(df, "particles_brucite_mol") < 0.1 * dosed  # brucite dissolved
    np.testing.assert_allclose((mg_x + df.particles_brucite_mol + df.particles_brucite_export / 5.0).iloc[1:], dosed, rtol=1e-9)
    np.testing.assert_allclose(ca_x + arag_grown, 0.0, atol=1e-6)
    np.testing.assert_allclose(df.dic - 2050.0, ca_x, atol=1e-6)
    np.testing.assert_allclose(df.alk - 2300.0, 2.0 * mg_x + 2.0 * ca_x, atol=1e-6)


def test_nucleation_comes_from_the_box_model():
    """A population's default nucleation is the box model's induction-time law, in
    The particles model's units; with the CSV fields blank there is none."""
    from carbonate_process_model.kinetics import InductionTimeAccumulator
    from carbonate_process_model.coupling import KG_PER_M3, particle_mineral

    assert particle_mineral(ParticlePopulation(**BRUCITE)).nucleation.J0 == 0.0  # CSV blank: none
    onset = InductionTimeAccumulator(omega_c=8.0, steepness=10.0, n_seed=1e6, r_seed=1e-6, tau_ref=3600.0)
    nuc = particle_mineral(ParticlePopulation("Calcite", rate=CALCITE_LAW, nucleation=onset)).nucleation
    assert nuc.law == particles.NUC_INDUCTION
    assert nuc.n_seed == pytest.approx(1e6 * KG_PER_M3) and nuc.r_seed == pytest.approx(1.0)
    for omega in (1.0, 5.0, 8.0, 12.0):
        assert nuc.induction_rate(omega) == pytest.approx(onset.onset_rate(omega), rel=1e-12)


def test_induction_nucleation_seeds_calcite_in_the_box():
    """Calcite at Omega above its threshold nucleates after about tau, drawing down
    Ca, DIC and 2 ALK per mol; every element balances."""
    from carbonate_process_model.kinetics import InductionTimeAccumulator

    onset = InductionTimeAccumulator(omega_c=4.0, steepness=1.0, n_seed=1e7, r_seed=1e-6, tau_ref=4 * 3600.0)
    m = model([ParticlePopulation("Calcite", rate=CALCITE_LAW, nucleation=onset)], settling=False)
    df = m.run(days=1, **WATER)  # surface seawater: calcite Omega ~4.1
    first = df[df.particles_calcite_N > 0].hour.min()
    assert 2.0 < first < 6.0
    ca_x = df.ca - df.ca.iloc[0]
    np.testing.assert_allclose(ca_x + df.particles_calcite_mol, 0.0, atol=1e-9)
    np.testing.assert_allclose(df.alk - 2300.0, 2.0 * ca_x, atol=1e-9)
    np.testing.assert_allclose(df.dic - 2050.0, ca_x, atol=1e-9)


def test_slurry_uptake_efficiency_counts_its_potential_and_released_alkalinity():
    """A slurry's efficiency is finite: against the ALK it would give if it all dissolved
    (`efficiency`), and against what it has released so far (`efficiency_released`)."""
    brucite = ParticlePopulation("Brucite", overrides=dict(roughness=1000.0), allow_growth=False)
    model = CarbonateBoxModel(KeiCO2PythonSolver(), cell_depth=10.0,
                              particles=SizeResolvedParticles([brucite], r_min=0.5, r_max=100.0, n_bins=8))
    doses = [Dose(0.0, "Mg(OH)2", 100e-6), Dose(0.0, "Mg(OH)2", 200e-6, particles=SLURRY)]  # dissolved, and slurry
    out = additional_uptake(model, days=2, doses=doses, wind=7.0, **{k: v for k, v in WATER.items() if k != "wind"})
    assert out.alk_added.to_numpy() == pytest.approx(2 * 300e-6 * MMOL_M3_PER_MOL_KG, rel=1e-6)
    assert out.alk_released.iloc[0] == pytest.approx(2 * 100e-6 * MMOL_M3_PER_MOL_KG, rel=1e-6)
    # Nothing precipitates and nothing is diluted, so the ALK released is the ALK retained.
    assert out.alk_released.to_numpy() == pytest.approx(out.alk_retained.to_numpy(), rel=1e-6)
    end = out.iloc[-1]
    assert end.alk_released < end.alk_added  # some sank out or is still solid
    assert 0.0 < end.efficiency < end.efficiency_released < 1.0


def test_default_aragonite_seeds_the_smallest_bin():
    """Its tuned 0.1 um seeds fit bins that start at 0.1 um."""
    law = dict(k_a25=0.0, e_a=0.0, acid_order=0.5, k_n25=0.0, e_n=0.0)
    particles_ = SizeResolvedParticles([ParticlePopulation("Aragonite", overrides=law)], r_min=0.1, r_max=30.0)
    particles_.reset(10.0)
    assert particles_.minerals[0].nucleation.omega_c == 29.0
