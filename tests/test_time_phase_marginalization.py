"""Tests for the time and phase marginalisation of precessing higher-mode
waveforms (bilby_xG.time_phase_marginalization) and its phase-harmonic
source (bilby_xG.source.lal_binary_black_hole_phase_harmonics)."""
import copy
import pickle

import numpy as np
import pytest
from scipy.special import logsumexp

import bilby
from bilby.gw.utils import ln_i0

from bilby_xG import time_phase_marginalization as tpm
from bilby_xG.source import lal_binary_black_hole_phase_harmonics

pytest.importorskip("lalsimulation")

T0 = 1126259462.4
DURATION = 4.0
FS = 2048.0
WINDOW = 0.1
#: precessing, high spins, inclined: every harmonic matters
INJECTION = dict(
    mass_1=36.0, mass_2=29.0, a_1=0.9, a_2=0.8, tilt_1=1.2, tilt_2=2.0, phi_12=0.7,
    phi_jl=1.0, theta_jn=1.1, luminosity_distance=500.0, psi=0.4, ra=1.4, dec=-1.2,
    geocent_time=T0, phase=1.3)
#: XPHM's modes but the (3, 2), whose phase dependence carries LAL's rounding
#: noise (lal_binary_black_hole_phase_harmonics): the others are exact
EXACT_MODES = [[2, 2], [2, -2], [2, 1], [2, -1], [3, 3], [3, -3], [4, 4], [4, -4]]


def _calibration(ifos):
    parameters = {}
    for ifo in ifos:
        ifo.calibration_model = bilby.gw.calibration.CubicSpline(
            prefix=f"recalib_{ifo.name}_", minimum_frequency=20.0,
            maximum_frequency=1024.0, n_points=5)
        for i in range(5):
            parameters[f"recalib_{ifo.name}_amplitude_{i}"] = 0.03 * np.sin(i + 1)
            parameters[f"recalib_{ifo.name}_phase_{i}"] = 0.02 * np.cos(i + 2)
    return parameters


def _generator(source, approximant, mode_array=None):
    arguments = dict(waveform_approximant=approximant, reference_frequency=20.0,
                     minimum_frequency=20.0)
    if mode_array is not None:
        arguments["mode_array"] = mode_array
    return bilby.gw.WaveformGenerator(
        duration=DURATION, sampling_frequency=FS, start_time=T0 + 1 - DURATION,
        frequency_domain_source_model=source,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=arguments)


def _priors(time_key="geocent_time", t_mid=T0):
    priors = bilby.gw.prior.BBHPriorDict()
    priors[time_key] = bilby.core.prior.Uniform(t_mid - WINDOW, t_mid + WINDOW)
    return priors


def _setup(approximant="IMRPhenomXPHM", injection=INJECTION, time_reference="geocenter",
           noise=True, mode_array=EXACT_MODES):
    ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
    if noise:
        ifos.set_strain_data_from_power_spectral_densities(
            sampling_frequency=FS, duration=DURATION, start_time=T0 + 1 - DURATION)
    else:
        ifos.set_strain_data_from_zero_noise(
            sampling_frequency=FS, duration=DURATION, start_time=T0 + 1 - DURATION)
    injection = dict(injection, **_calibration(ifos))
    if approximant != "IMRPhenomXPHM":
        mode_array = None
    full = _generator(bilby.gw.source.lal_binary_black_hole, approximant, mode_array)
    ifos.inject_signal(waveform_generator=full, parameters=injection, raise_error=False)
    harmonics = _generator(lal_binary_black_hole_phase_harmonics, approximant, mode_array)
    if time_reference == "geocenter":
        priors = _priors()
    else:
        t_ref = T0 + ifos[[i.name for i in ifos].index(time_reference)].time_delay_from_geocenter(
            injection["ra"], injection["dec"], T0)
        priors = _priors(f"{time_reference}_time", t_ref)
        injection[f"{time_reference}_time"] = t_ref
    marginal = tpm.TimePhaseMarginalizedGravitationalWaveTransient(
        ifos, harmonics, priors=priors, time_reference=time_reference,
        check_harmonics=injection)
    explicit = bilby.gw.likelihood.GravitationalWaveTransient(ifos, full)
    return marginal, explicit, injection, priors


@pytest.fixture(scope="module")
def setup():
    bilby.core.utils.random.seed(3)
    return _setup()


def test_harmonics_sum_to_the_waveform_and_go_as_exp_i_m_phase(setup):
    marginal, explicit, injection, _ = setup
    harmonics = copy.deepcopy(marginal.waveform_generator.frequency_domain_strain(injection))
    assert sorted(harmonics) == ["1", "2", "3", "4"]  # (2, 1); (2, 2); (3, 3); (4, 4)
    full = explicit.waveform_generator.frequency_domain_strain(injection)
    summed = tpm.sum_harmonics(harmonics)
    for key in ("plus", "cross"):
        scale = np.max(np.abs(full[key]))
        assert np.max(np.abs(summed[key] - full[key])) < 1e-12 * scale
    at_zero = copy.deepcopy(marginal.waveform_generator.frequency_domain_strain(
        dict(injection, phase=0.0)))
    for m, h in harmonics.items():
        for key in ("plus", "cross"):
            predicted = np.exp(1j * int(m) * injection["phase"]) * at_zero[m][key]
            assert np.max(np.abs(h[key] - predicted)) < 1e-10 * np.max(np.abs(full[key]))
    assert marginal._harmonic_sign == 1


def test_mode_32_noise_bounded():
    """With XPHM's (3, 2) mode, ln L from the harmonics departs from bilby's
    by LAL's rounding noise (lal_binary_black_hole_phase_harmonics): bound it."""
    bilby.core.utils.random.seed(3)
    marginal, explicit, injection, _ = _setup(mode_array=None)
    assert sorted(marginal.waveform_generator.frequency_domain_strain(injection)) == \
        ["1", "2", "3", "4"]
    phases = np.linspace(0, 2 * np.pi, 13)
    ours = marginal.log_likelihood_ratio_at(injection, np.zeros_like(phases), phases,
                                            t_centre=T0)
    theirs = np.array([explicit.log_likelihood_ratio(dict(injection, phase=p)) for p in phases])
    assert np.max(np.abs(ours - theirs)) < 0.15
    assert np.sqrt(np.mean((ours - theirs) ** 2)) < 0.05


def test_explicit_likelihood_at_the_projection_time(setup):
    """ln L(tau = 0, phase) from the harmonics is bilby's, calibration
    included, at any phase."""
    marginal, explicit, injection, _ = setup
    phases = np.linspace(0, 2 * np.pi, 11)
    ours = marginal.log_likelihood_ratio_at(injection, np.zeros_like(phases), phases,
                                            t_centre=T0)
    theirs = [explicit.log_likelihood_ratio(dict(injection, phase=p)) for p in phases]
    np.testing.assert_allclose(ours, theirs, rtol=1e-10, atol=1e-8)


def test_explicit_likelihood_time_shifted(setup):
    """Off the projection time, against bilby's ln L at geocent_time = T0 +
    tau. The shift is the one a float64 GPS time holds, (T0 + tau) - T0
    (2.4e-7 s steps near 1.1e9 s; off the peak ln L moves ~1e6 /s). bilby's
    ln L also follows the Earth's rotation (the delays drift ~1.5 us/s, 1.5
    ns over 1 ms); within that."""
    marginal, explicit, injection, _ = setup
    rng = np.random.default_rng(0)
    taus = np.concatenate([rng.uniform(-3e-4, 3e-4, 10), [-1e-3, 1e-3]])
    times = T0 + taus
    taus = times - T0
    phases = rng.uniform(0, 2 * np.pi, len(taus))
    ours = marginal.log_likelihood_ratio_at(injection, taus, phases, t_centre=T0)
    theirs = np.array([explicit.log_likelihood_ratio(
        dict(injection, geocent_time=t, phase=p)) for t, p in zip(times, phases)])
    assert np.max(np.abs(ours - theirs)) < 5e-3


def test_chirp_z_matches_direct_sums(setup):
    marginal, _, injection, _ = setup
    data, _, _ = marginal.harmonic_data(injection)
    taus = -0.01 + 7.3e-6 * np.arange(300)
    np.testing.assert_allclose(data.z_on_grid(taus[0], taus[1] - taus[0], len(taus)),
                               data.z_at(taus), rtol=0, atol=1e-9 * np.abs(data.z_at([0.0])).max())


def test_marginal_converges(setup):
    marginal, _, injection, _ = setup
    base = marginal.log_likelihood_ratio(injection)
    fine = copy.copy(marginal)
    fine.oversample_time, fine.oversample_phase, fine.threshold = 4.0, 4.0, 60.0
    assert fine.log_likelihood_ratio(injection) == pytest.approx(base, abs=1e-6)


def test_marginal_matches_brute_force_quadrature(setup):
    """Against a direct-sum (tau, phase) grid 4x finer, over the whole peak."""
    marginal, _, injection, _ = setup
    grid, _ = marginal._grid(injection)
    data = grid.data
    taus = np.arange(grid.taus[grid.keep[0]] - 4 * grid.step,
                     grid.taus[grid.keep[-1]] + 4 * grid.step, grid.step / 4)
    n_phase = 4 * len(grid.phases)
    phases = 2 * np.pi * np.arange(n_phase) / n_phase
    factors = data.phase_factors(phases)
    lnl = np.real(data.z_at(taus).T @ factors) - data.h_inner_h(factors) / 2
    ln_prior = grid.ln_time_prior(taus)
    brute = logsumexp(lnl + ln_prior[:, None]) + np.log(grid.step / 4) - np.log(n_phase)
    assert marginal.log_likelihood_ratio(injection) == pytest.approx(brute, abs=1e-6)


def test_single_harmonic_reduces_to_bessel_marginal():
    """Aligned spins, (2, 2) only: the phase marginal is bilby's ln I0, here
    integrated over a fine time grid."""
    aligned = dict(INJECTION, a_1=0.5, a_2=0.3, tilt_1=0.0, tilt_2=np.pi)
    marginal, _, injection, _ = _setup("IMRPhenomXAS", aligned)
    data, _, _ = marginal.harmonic_data(injection)
    assert list(data.ms) == [2.0]
    taus = np.linspace(-WINDOW, WINDOW, 400001)
    hh = data.H[0, 0].real
    integrand = ln_i0(np.abs(data.z_on_grid(taus[0], taus[1] - taus[0], len(taus))[0])) - hh / 2
    trapezoid = np.ones(len(taus))
    trapezoid[[0, -1]] = 0.5
    expected = logsumexp(integrand, b=trapezoid) + np.log((taus[1] - taus[0]) / (2 * WINDOW))
    assert marginal.log_likelihood_ratio(injection) == pytest.approx(expected, abs=1e-6)


def test_time_reference_detector(setup):
    """The window on L1's time, centred on the signal: same marginal."""
    geocentric = setup[0].log_likelihood_ratio(setup[2])
    bilby.core.utils.random.seed(3)
    marginal, _, injection, priors = _setup(time_reference="L1")
    assert isinstance(priors["L1_time"], float)
    assert marginal.log_likelihood_ratio(injection) == pytest.approx(geocentric, abs=1e-3)


def test_priors_fixed_and_samples_drawn(setup):
    marginal, _, injection, priors = setup
    assert isinstance(priors["geocent_time"], float) and priors["phase"] == 0.0
    assert {"geocent_time", "phase"} <= set(marginal._marginalized_parameters)
    bilby.core.utils.random.seed(5)
    sample = marginal.generate_posterior_sample_from_marginalized_likelihood(
        dict(injection, geocent_time=priors["geocent_time"], phase=0.0))
    assert abs(sample["geocent_time"] - T0) < 2e-3
    assert 0 <= sample["phase"] < 2 * np.pi


def test_samples_follow_the_conditional(setup):
    """Kolmogorov-Smirnov distance of 2000 draws (tau, phase) against the
    marginals of the dense conditional."""
    marginal, _, injection, _ = setup
    grid, _ = marginal._grid(injection)
    data = grid.data
    rng = np.random.default_rng(7)
    draws = np.array([grid.sample(rng)[:2] for _ in range(2000)])
    taus = np.linspace(grid.taus[grid.keep[0]] - grid.step, grid.taus[grid.keep[-1]] + grid.step,
                       8 * len(grid.keep))
    phases = np.linspace(0, 2 * np.pi, 8 * len(grid.phases), endpoint=False)
    factors = data.phase_factors(phases)
    lnl = np.real(data.z_at(taus).T @ factors) - data.h_inner_h(factors) / 2
    p = np.exp(lnl - lnl.max())
    for values, axis_values, weights in (
            (draws[:, 0], taus, p.sum(axis=1)),
            (draws[:, 1], phases, p.sum(axis=0))):
        cdf = np.cumsum(weights) / weights.sum()
        model = np.interp(np.sort(values), axis_values, cdf)
        empirical = np.arange(1, len(values) + 1) / len(values)
        ks = max(np.abs(model - empirical).max(), np.abs(model - empirical + 1 / len(values)).max())
        assert ks < 1.63 / np.sqrt(len(values))


def test_pickle_round_trip(setup):
    marginal, _, injection, _ = setup
    copy_ = pickle.loads(pickle.dumps(marginal))
    assert copy_.log_likelihood_ratio(injection) == marginal.log_likelihood_ratio(injection)


def test_rejects_non_uniform_phase_prior():
    ifos = bilby.gw.detector.InterferometerList(["H1"])
    ifos.set_strain_data_from_zero_noise(sampling_frequency=FS, duration=DURATION,
                                         start_time=T0 + 1 - DURATION)
    priors = _priors()
    priors["phase"] = bilby.core.prior.Uniform(0, np.pi)
    with pytest.raises(ValueError, match="phase"):
        tpm.TimePhaseMarginalizedGravitationalWaveTransient(
            ifos, _generator(lal_binary_black_hole_phase_harmonics, "IMRPhenomXPHM", EXACT_MODES),
            priors=priors)


def test_off_centre_signal_recentres():
    """The signal 30 ms from the window's centre: the harmonics are projected
    again at the peak; the marginal still matches the brute-force grid, and
    the drawn times land on the signal."""
    bilby.core.utils.random.seed(11)
    marginal, explicit, injection, priors = _setup(
        injection=dict(INJECTION, geocent_time=T0 + 0.03))
    grid, reference = marginal._grid(injection)
    assert abs(grid.data.offset - 0.03) < 1e-3
    data = grid.data
    taus = np.arange(grid.taus[grid.keep[0]] - 4 * grid.step,
                     grid.taus[grid.keep[-1]] + 4 * grid.step, grid.step / 4)
    n_phase = 4 * len(grid.phases)
    phases = 2 * np.pi * np.arange(n_phase) / n_phase
    factors = data.phase_factors(phases)
    lnl = np.real(data.z_at(taus).T @ factors) - data.h_inner_h(factors) / 2
    brute = (logsumexp(lnl + grid.ln_time_prior(taus)[:, None]) + np.log(grid.step / 4)
             - np.log(n_phase))
    assert marginal.log_likelihood_ratio(injection) == pytest.approx(brute, abs=1e-6)
    # the explicit ln L at the window's centre + tau, from the recentred projection
    times = T0 + np.array([0.0299, 0.03, 0.0301])
    ours = data.log_likelihood_ratio(times - T0, np.full(3, injection["phase"]))
    theirs = [explicit.log_likelihood_ratio(dict(injection, geocent_time=t)) for t in times]
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-4)
    sample = marginal.generate_posterior_sample_from_marginalized_likelihood(
        dict(injection, geocent_time=priors["geocent_time"], phase=0.0))
    assert abs(sample["geocent_time"] - (T0 + 0.03)) < 1e-3


# --- distance marginalisation ------------------------------------------------

#: a smooth distance prior (bilby's cosmological ones are interpolated, with
#: kinks: their quadratures agree to ~1e-6 only)
DISTANCE_PRIOR = bilby.core.prior.PowerLaw(2.0, 100.0, 5000.0, name="luminosity_distance")


@pytest.fixture(scope="module")
def distance_setup(setup):
    """The setup's data, with the distance marginalised too, and the time-
    and phase-marginalised ln L over u = d_ref / d about its peak (a uniform
    grid of 161 points over +-10 conditional widths)."""
    marginal, explicit, injection, _ = setup
    priors = _priors()
    priors["luminosity_distance"] = DISTANCE_PRIOR
    distance = tpm.TimePhaseMarginalizedGravitationalWaveTransient(
        marginal.interferometers, marginal.waveform_generator, priors=priors,
        distance_marginalization=True)
    d_ref = distance._distance.d_ref
    grid, _ = distance._grid(dict(injection, luminosity_distance=d_ref))
    i = np.argmax(grid.cell_ln_mass)
    b = grid.hh[grid.cell_col[i]]
    u_peak, sigma = grid.cell_a[i] / b, 1 / np.sqrt(b)
    u = np.linspace(u_peak - 10 * sigma, u_peak + 10 * sigma, 161)
    ln_l = np.array([marginal.log_likelihood_ratio(dict(injection, luminosity_distance=d_ref / v))
                     for v in u])
    curve = ln_l + distance._distance.ln_prior_u(u)
    return distance, priors, injection, explicit, u, curve


def test_distance_priors_fixed_and_grid_rebuilt(distance_setup):
    distance, priors, injection, _, _, _ = distance_setup
    d_ref = DISTANCE_PRIOR.rescale(0.5)
    assert priors["luminosity_distance"] == pytest.approx(d_ref)
    assert "luminosity_distance" in distance._marginalized_parameters
    assert distance.marginalizes_distance
    # the injection is ~8 times closer than d_ref: the grid follows its SNR
    grid, _ = distance._grid(dict(injection, luminosity_distance=d_ref))
    tau, phase, u = grid.best()[:3]
    assert u == pytest.approx(d_ref / injection["luminosity_distance"], rel=0.15)
    assert grid.rho_scale > tpm.RHO_REBUILD ** -1 * u


def test_distance_explicit_likelihood(distance_setup):
    """ln L at a distance, from the harmonics at d_ref scaled by u."""
    distance, _, injection, explicit, _, _ = distance_setup
    phases = np.linspace(0, 2 * np.pi, 5)
    for d in (300.0, 500.0, 2000.0):
        point = dict(injection, luminosity_distance=d)
        ours = distance.log_likelihood_ratio_at(point, np.zeros_like(phases), phases,
                                                t_centre=T0)
        theirs = [explicit.log_likelihood_ratio(dict(point, phase=p)) for p in phases]
        np.testing.assert_allclose(ours, theirs, rtol=1e-10, atol=1e-8)


def test_distance_nodes_match_exact_quadrature(distance_setup):
    """The cells' masses on the shared nodes in u against the per-cell
    distance quadrature (distance_marginalization.log_marginal)."""
    distance, _, injection, _, _, _ = distance_setup
    grid, _ = distance._grid(dict(injection, luminosity_distance=distance._distance.d_ref))
    ln_w = grid.ln_w[grid.keep[grid.cell_row]]
    exact = distance._distance.log_marginal(grid.cell_a, grid.hh[grid.cell_col]) + ln_w
    relevant = exact > exact.max() - 30
    assert np.max(np.abs(grid.cell_ln_mass - exact)[relevant]) < 1e-8


def test_distance_marginal_is_the_integral_of_the_time_phase_marginal(distance_setup):
    """Against the time- and phase-marginalised ln L (its own grids at each
    distance) integrated over the distance prior."""
    distance, _, injection, _, u, curve = distance_setup
    expected = logsumexp(curve, b=np.r_[0.5, np.ones(len(u) - 2), 0.5]) + np.log(u[1] - u[0])
    value = distance.log_likelihood_ratio(
        dict(injection, luminosity_distance=distance._distance.d_ref))
    assert value == pytest.approx(expected, abs=1e-5)


def test_distance_marginal_converges(distance_setup):
    distance, _, injection, _, _, _ = distance_setup
    point = dict(injection, luminosity_distance=distance._distance.d_ref)
    base = distance.log_likelihood_ratio(point)
    fine = copy.copy(distance)
    fine.oversample_time, fine.oversample_phase, fine.threshold = 4.0, 4.0, 60.0
    assert fine.log_likelihood_ratio(point) == pytest.approx(base, abs=1e-6)


def test_distance_samples_follow_the_posterior(distance_setup):
    """Kolmogorov-Smirnov distance of 1000 draws of the distance against its
    marginal posterior (the time- and phase-marginalised ln L over u)."""
    distance, _, injection, _, u, curve = distance_setup
    grid, _ = distance._grid(dict(injection, luminosity_distance=distance._distance.d_ref))
    rng = np.random.default_rng(13)
    draws = np.array([grid.sample(rng)[2] for _ in range(1000)])
    values = np.sort(distance._distance.d_ref / draws)  # u
    p = np.exp(curve - curve.max())
    cdf = np.concatenate([[0], np.cumsum((p[1:] + p[:-1]) / 2)])
    model = np.interp(values, u, cdf / cdf[-1])
    empirical = np.arange(1, len(values) + 1) / len(values)
    ks = max(np.abs(model - empirical).max(), np.abs(model - empirical + 1 / len(values)).max())
    assert ks < 1.63 / np.sqrt(len(values))


def test_distance_posterior_sample_and_pickle(distance_setup):
    distance, priors, injection, _, _, _ = distance_setup
    point = dict(injection, luminosity_distance=priors["luminosity_distance"],
                 geocent_time=priors["geocent_time"], phase=0.0)
    bilby.core.utils.random.seed(5)
    sample = distance.generate_posterior_sample_from_marginalized_likelihood(point)
    assert 300 < sample["luminosity_distance"] < 800
    assert abs(sample["geocent_time"] - T0) < 2e-3
    copy_ = pickle.loads(pickle.dumps(distance))
    assert copy_.log_likelihood_ratio(point) == distance.log_likelihood_ratio(point)


def test_distance_tables_on_noise(monkeypatch):
    """Points the data do not favour keep most of the grid: the cells'
    masses then come from per-phase tables in a (cubic Hermite), against the
    sums on the shared nodes (the cells, ~8e5, held for the comparison)."""
    monkeypatch.setattr(tpm, "DISTANCE_CACHE_CELLS", 2 ** 21)
    bilby.core.utils.random.seed(3)
    marginal, _, injection, _ = _setup(injection=dict(INJECTION, luminosity_distance=1e5))
    priors = _priors()
    priors["luminosity_distance"] = DISTANCE_PRIOR
    distance = tpm.TimePhaseMarginalizedGravitationalWaveTransient(
        marginal.interferometers, marginal.waveform_generator, priors=priors,
        distance_marginalization=True)
    point = dict(injection, mass_1=80.0, mass_2=70.0, ra=0.3, dec=0.5,
                 luminosity_distance=distance._distance.d_ref)
    grid, _ = distance._grid(point)
    tabulated = grid.cell_ln_mass - grid.ln_w[grid.keep[grid.cell_row]]
    b = grid.hh[grid.cell_col]
    sigma = 1 / np.sqrt(b)
    _, ln_q = grid.distance.nodes(np.min(grid.cell_u - tpm.K_SIGMA * sigma),
                                  np.max(grid.cell_u + tpm.K_SIGMA * sigma), sigma.min())
    assert grid._tabulated_masses(ln_q) is not None
    direct = grid._node_sums(grid.cell_a, b, ln_q)[0]
    assert np.max(np.abs(tabulated - direct)) < 1e-8
    exact = distance._distance.log_marginal(grid.cell_a[::997], b[::997])
    # two quadratures (shared nodes in u; per cell in ln d): ~1e-7 at the prior's edge
    assert np.max(np.abs(tabulated[::997] - exact)) < 1e-6


def test_projection_time_and_distance_reference():
    """An off-centre signal: projected at its time and normalised at its
    distance, the marginal neither recentres nor rebuilds, and matches the
    default one (which does both)."""
    bilby.core.utils.random.seed(11)
    marginal, _, injection, _ = _setup(injection=dict(INJECTION, geocent_time=T0 + 0.03))
    marginals = []
    for kwargs in (dict(), dict(projection_time=T0 + 0.03,
                                distance_reference=injection["luminosity_distance"])):
        priors = _priors()
        priors["luminosity_distance"] = DISTANCE_PRIOR
        marginals.append(tpm.TimePhaseMarginalizedGravitationalWaveTransient(
            marginal.interferometers, marginal.waveform_generator, priors=priors,
            distance_marginalization=True, **kwargs))
    default, placed = marginals
    point = dict(injection, luminosity_distance=default._distance.d_ref)
    grid, _ = default._grid(point)
    assert abs(grid.data.offset - 0.03) < 1e-3 and grid.data.offset != 0.03
    assert grid.rho_scale > 2
    point = dict(injection, luminosity_distance=placed._distance.d_ref)
    grid, _ = placed._grid(point)
    assert grid.data.offset == pytest.approx(0.03, abs=1e-6)   # GPS rounding
    assert grid.rho_scale == 1.0
    assert placed.log_likelihood_ratio(point) == pytest.approx(
        default.log_likelihood_ratio(dict(injection, luminosity_distance=default._distance.d_ref)),
        abs=2e-6)
    with pytest.raises(ValueError):
        tpm.TimePhaseMarginalizedGravitationalWaveTransient(
            marginal.interferometers, marginal.waveform_generator, priors=_priors(),
            projection_time=T0 + 1)


def _ring_point(ifos, injection, d_ra=1.0):
    """A sky position with the injection's H1-L1 delay (on its ring) and
    the geocentre time shift delta that keeps both arrival times."""
    from scipy.optimize import brentq
    h1, l1 = ifos

    def lag(ra, dec):
        return (h1.time_delay_from_geocenter(ra, dec, T0)
                - l1.time_delay_from_geocenter(ra, dec, T0))

    ra = injection["ra"] + d_ra
    target = lag(injection["ra"], injection["dec"])
    decs = np.linspace(-np.pi / 2 + 1e-6, np.pi / 2 - 1e-6, 721)
    values = np.array([lag(ra, d) - target for d in decs])
    i = int(np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:]))[0])
    dec = brentq(lambda d: lag(ra, d) - target, decs[i], decs[i + 1], xtol=1e-14)
    delta = (h1.time_delay_from_geocenter(injection["ra"], injection["dec"], T0)
             - h1.time_delay_from_geocenter(ra, dec, T0))
    return dict(injection, ra=ra, dec=dec), delta


def test_projection_point_follows_the_sky(setup):
    """With a projection point, a point on the injection's delay ring is
    projected where its arrival times are the injection's (T0 + delta) and
    is not projected again; projected at T0 it is; the marginal is the same."""
    marginal, _, injection, _ = setup
    point, delta = _ring_point(marginal.interferometers, injection)
    assert abs(delta) > 2 * tpm.RECENTRE
    fixed, placed = (tpm.TimePhaseMarginalizedGravitationalWaveTransient(
        marginal.interferometers, marginal.waveform_generator, priors=_priors(), **kwargs)
        for kwargs in (dict(projection_time=T0), dict(projection_point=injection)))
    assert placed._t_project == fixed._t_project == T0
    np.testing.assert_allclose(placed._timing_weights.sum(), 1.0)
    assert np.all(placed._timing_weights > 0)
    assert placed.projection_centre(injection) == pytest.approx(T0, abs=3e-7)
    # both detectors' delays move by delta, the weights do not matter (to a
    # float64 GPS time's 2.4e-7 s step)
    assert placed.projection_centre(point) - T0 == pytest.approx(delta, abs=3e-7)
    assert fixed.projection_centre(point) == T0
    grid, _ = fixed._grid(point)
    assert grid.peak[3] > tpm.RECENTRE_LNL
    assert grid.data.offset == pytest.approx(delta, abs=5e-4)
    assert abs(grid.data.offset - delta) > 1e-9          # recentred on its best cell
    grid, _ = placed._grid(point)
    assert grid.data.offset == pytest.approx(delta, abs=2e-7)   # GPS rounding only
    assert placed.log_likelihood_ratio(point) == pytest.approx(
        fixed.log_likelihood_ratio(point), abs=1e-5)


def test_projection_point_with_a_detector_time_reference():
    """With time_reference = H1 the H1 time is the one marginalised: a point
    on the ring keeps it, so its projection time is the projection point's."""
    bilby.core.utils.random.seed(5)
    marginal, _, injection, priors = _setup(time_reference="H1")
    point, delta = _ring_point(marginal.interferometers, injection)
    placed = tpm.TimePhaseMarginalizedGravitationalWaveTransient(
        marginal.interferometers, marginal.waveform_generator,
        priors=_priors("H1_time", injection["H1_time"]), time_reference="H1",
        projection_point=injection)
    assert placed._t_project == injection["H1_time"]
    assert placed.projection_centre(point) == pytest.approx(injection["H1_time"], abs=3e-7)
    with pytest.raises(ValueError):
        tpm.TimePhaseMarginalizedGravitationalWaveTransient(
            marginal.interferometers, marginal.waveform_generator,
            priors=_priors("H1_time", injection["H1_time"]), time_reference="H1",
            projection_point={k: v for k, v in injection.items() if k != "H1_time"})


def _scaled(data, k):
    return tpm.HarmonicData(data.ms, data.sign, k * data.x, data.first, data.delta_f,
                            k ** 2 * data.H, data.f_rms, data.offset, dd=data.dd,
                            shifted=data.shifted)


def test_absurdly_loud_template_is_negligible(setup, distance_setup):
    """A template 1e12 times too loud (a waveform's numerical blow-up): no
    grid, its ln L is the Cauchy-Schwarz bound, hugely negative; quickly."""
    marginal, _, injection, _ = setup
    loud = _scaled(marginal.harmonic_data(injection)[0], 1e12)
    with pytest.raises(tpm.Negligible) as point:
        marginal.time_phase_grid(loud)
    assert -np.inf < point.value.bound < -1e20
    distance, _, injection, _, _, _ = distance_setup
    point = dict(injection, luminosity_distance=distance._distance.d_ref)
    loud = _scaled(distance.harmonic_data(point)[0], 1e12)
    with pytest.raises(tpm.Negligible) as point:
        distance.time_phase_grid(loud)
    assert -np.inf < point.value.bound < -1e20


@pytest.mark.parametrize("k", [0.3, 1.0, 3.0])
def test_upper_bound_bounds_the_marginal(setup, distance_setup, k):
    """The Cauchy-Schwarz bound is above the marginal (with and without the
    distance), for templates quieter and louder than the signal."""
    marginal, _, injection, _ = setup
    data = _scaled(marginal.harmonic_data(injection)[0], k)
    assert np.isfinite(data.dd) and data.dd > 0
    assert data.upper_bound() >= marginal.time_phase_grid(data).log_marginal()
    distance, _, injection, _, _, _ = distance_setup
    data = _scaled(distance.harmonic_data(
        dict(injection, luminosity_distance=distance._distance.d_ref))[0], k)
    assert data.upper_bound(distance._distance) >= \
        distance.time_phase_grid(data, rho_scale=1.0).log_marginal()


@pytest.mark.parametrize("version", [310, 320, 321, 330])
def test_spin_taylor_angles_split_exactly(version):
    """With SpinTaylor angles (PhenomXPrecVersion 310-330) the angles depend
    on the modes in the call (a (2, 1)-only call fails in LAL): the groups,
    each anchored on the (4, 4) group, still sum to the full strain and go
    as exp(i m phase)."""
    frequencies = np.arange(0, 448 + 1e-9, 1 / 8.0)
    arguments = dict(waveform_approximant="IMRPhenomXPHM", reference_frequency=20.0,
                     minimum_frequency=20.0, maximum_frequency=448.0,
                     lal_options={"PhenomXPrecVersion": version})
    point = {k: v for k, v in INJECTION.items()
             if k not in ("psi", "ra", "dec", "geocent_time")}
    harmonics = lal_binary_black_hole_phase_harmonics(
        frequencies, **point, mode_array=EXACT_MODES, **arguments)
    assert sorted(harmonics) == ["1", "2", "3", "4"]
    from bilby.gw.source import _base_lal_cbc_fd_waveform
    import lal
    import lalsimulation as lalsim
    d = lal.CreateDict()
    lalsim.SimInspiralWaveformParamsInsertPhenomXPrecVersion(d, version)
    full = _base_lal_cbc_fd_waveform(
        frequency_array=frequencies, **point, mode_array=EXACT_MODES,
        lal_waveform_dictionary=d, waveform_approximant="IMRPhenomXPHM",
        reference_frequency=20.0, minimum_frequency=20.0, maximum_frequency=448.0,
        catch_waveform_errors=False, pn_spin_order=-1, pn_tidal_order=-1,
        pn_phase_order=-1, pn_amplitude_order=0)
    summed = tpm.sum_harmonics(harmonics)
    at_zero = lal_binary_black_hole_phase_harmonics(
        frequencies, **dict(point, phase=0.0), mode_array=EXACT_MODES, **arguments)
    for key in ("plus", "cross"):
        scale = np.max(np.abs(full[key]))
        assert np.max(np.abs(summed[key] - full[key])) < 1e-12 * scale
        for m, h in harmonics.items():
            predicted = np.exp(1j * int(m) * point["phase"]) * at_zero[m][key]
            assert np.max(np.abs(h[key] - predicted)) < 1e-8 * scale


@pytest.mark.parametrize("version", [320, 300])
def test_lal_options_as_waveform_arguments(version):
    """LAL options as plain waveform arguments (as bilby_pipe's
    waveform-arguments-dict gives them) give the same harmonics as a
    ``lal_options`` dict, SpinTaylor angles included."""
    frequencies = np.arange(0, 448 + 1e-9, 1 / 8.0)
    arguments = dict(waveform_approximant="IMRPhenomXPHM", reference_frequency=20.0,
                     minimum_frequency=20.0, maximum_frequency=448.0)
    point = {k: v for k, v in INJECTION.items()
             if k not in ("psi", "ra", "dec", "geocent_time")}
    nested = lal_binary_black_hole_phase_harmonics(
        frequencies, **point, mode_array=EXACT_MODES, **arguments,
        lal_options={"PhenomXPrecVersion": version, "PhenomXHMReleaseVersion": 122019})
    flat = lal_binary_black_hole_phase_harmonics(
        frequencies, **point, mode_array=EXACT_MODES, **arguments,
        PhenomXPrecVersion=version, PhenomXHMReleaseVersion=122019)
    assert sorted(flat) == sorted(nested)
    for m in nested:
        for key in ("plus", "cross"):
            assert np.array_equal(flat[m][key], nested[m][key])


def test_distance_window_clipped_at_the_prior_edge():
    """A peak beyond the prior's nearest distance clips the window at
    u_max = d_ref / d_min, where log(d_ref / u_max) can round below
    log(d_min): an empty piece, of a rounding error's negative width,
    once gave a NaN weight (GW191204 marg run)."""
    from bilby_xG import distance_marginalization as dm
    prior = bilby.core.prior.PowerLaw(alpha=2, minimum=100, maximum=10000)
    a, b, d_ref = 31.27185347515256, 9.20746746038342, 411.40941435940795
    value = dm.log_marginal(np.array([a]), np.array([b]), d_ref, 100.0, 10000.0, prior.ln_prob)[0]
    d = np.geomspace(100, 10000, 400001)
    u = d_ref / d
    f = prior.ln_prob(d) + a * u - b * u ** 2 / 2
    brute = logsumexp(f + np.log(np.gradient(d)))
    assert np.isfinite(value)
    assert abs(value - brute) < 1e-5  # the brute force's own error ~1e-6
    distance = dm.sample_distance(a, b, d_ref, 100.0, 10000.0, prior.ln_prob,
                                  rng=np.random.default_rng(1))
    assert 100 <= distance <= 10000


# --- memory ------------------------------------------------------------------

def _traced(f, *args):
    """f(*args) and the peak memory traced while it runs (numpy's arrays
    included), in bytes above what was held before."""
    import tracemalloc
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        value = f(*args)
        return value, tracemalloc.get_traced_memory()[1] - before
    finally:
        if not tracing:
            tracemalloc.stop()


def test_chirp_z_in_chunks(setup, monkeypatch):
    """z_m on the tau grid in chunks (each chunk's start a phase on x) is
    the transform of the whole grid, with and without a projection offset."""
    marginal, _, injection, _ = setup
    for t_centre in (None, T0 + 0.013):
        data, _, _ = marginal.harmonic_data(injection, t_centre=t_centre)
        tau_0, step, n = -0.01, 7.3e-6, 300
        whole = data.z_on_grid(tau_0, step, n)
        with monkeypatch.context() as patch:
            patch.setattr(tpm, "TIME_CHUNK", 64)
            chunked = data.z_on_grid(tau_0, step, n)
        np.testing.assert_allclose(chunked, whole, rtol=0, atol=1e-10 * np.abs(whole).max())


@pytest.mark.parametrize("with_distance", [False, True])
def test_cells_streamed_as_held(setup, distance_setup, monkeypatch, with_distance):
    """With the cells not held (tiny caches, small blocks), the marginal,
    the best cell and the cells drawn are those of the held cells."""
    if with_distance:
        likelihood, _, injection, _, _, _ = distance_setup
        point = dict(injection, luminosity_distance=likelihood._distance.d_ref)
    else:
        likelihood, _, point, _ = setup
    held, _ = likelihood._grid(point)
    assert held._fits()
    row, col, mass = held._all_cells()
    n_phase = len(held.phases)
    dense = np.full(len(held.keep) * n_phase, -np.inf)
    dense[row * n_phase + col] = mass - logsumexp(mass)
    monkeypatch.setattr(tpm, "BLOCK", n_phase)
    monkeypatch.setattr(tpm, "CACHE_CELLS", 10)
    monkeypatch.setattr(tpm, "DISTANCE_CACHE_CELLS", 10)
    streamed = likelihood.time_phase_grid(held.data, held.rho_scale)
    assert not streamed._fits()
    assert len(list(streamed._mass_blocks())) > 10
    if with_distance:
        with pytest.raises(MemoryError):
            streamed.cell_ln_mass
    assert streamed.log_marginal() == pytest.approx(held.log_marginal(), abs=1e-10)
    np.testing.assert_allclose(streamed.best(), held.best(), rtol=1e-12, atol=1e-12)
    rows, cols, ln_p = streamed._draw_cells(np.random.default_rng(1), 20000)
    np.testing.assert_allclose(ln_p, dense[rows * n_phase + cols], rtol=0, atol=1e-9)
    # the rows drawn (taus) against the held cells' masses summed over phase
    p_row = np.exp(logsumexp(dense.reshape(-1, n_phase), axis=1))
    model = np.cumsum(p_row) / p_row.sum()
    empirical = np.cumsum(np.bincount(rows, minlength=len(p_row))) / len(rows)
    assert np.abs(model - empirical).max() < 1.63 / np.sqrt(len(rows))
    tau, phase, distance = streamed.sample(np.random.default_rng(2))
    assert held.taus[held.keep[0]] - held.step <= tau <= held.taus[held.keep[-1]] + held.step
    assert (distance is not None) == with_distance


def test_template_loud_at_d_ref_rebuilt_coarser(distance_setup):
    """The reference distance at the prior's nearest, 5 times nearer than
    the signal: the template is that much louder at d_ref than the data
    allow (best u ~0.2). The grid is rebuilt coarser, for the SNR at its u,
    and the marginal is that with d_ref at the prior's median."""
    distance, _, injection, _, _, _ = distance_setup
    priors = _priors()
    priors["luminosity_distance"] = DISTANCE_PRIOR
    near = tpm.TimePhaseMarginalizedGravitationalWaveTransient(
        distance.interferometers, distance.waveform_generator, priors=priors,
        distance_marginalization=True, distance_reference=DISTANCE_PRIOR.minimum)
    point = dict(injection, luminosity_distance=near._distance.d_ref)
    grid, _ = near._grid(point)
    u = grid.best()[2]
    assert u == pytest.approx(DISTANCE_PRIOR.minimum / injection["luminosity_distance"], rel=0.15)
    assert grid.rho_scale < 2 * tpm.RHO_MARGIN * u
    fine = near.time_phase_grid(grid.data, 1.0)
    assert len(fine.taus) * len(fine.phases) > 10 * len(grid.taus) * len(grid.phases)
    expected = distance.log_likelihood_ratio(
        dict(injection, luminosity_distance=distance._distance.d_ref))
    assert near.log_likelihood_ratio(point) == pytest.approx(expected, abs=1e-5)


def test_weak_loud_point_in_bounded_memory():
    """Noise only, and a template of SNR ~50 at d_ref (its best u at the
    prior's edge, ~0.2): no cell falls below the cut, so the grid for d_ref's
    SNR keeps nearly all of its ~1e7 cells (~1.5 GB held, as in the GWTC
    runs' workers that the kernel killed). The likelihood rebuilds it for
    the SNR at its u (~10 times fewer cells), and even the fine grid's
    marginal, streamed, needs tens of MB and agrees."""
    bilby.core.utils.random.seed(3)
    marginal, _, injection, _ = _setup(injection=dict(INJECTION, luminosity_distance=1e5))
    point = dict(injection, mass_1=80.0, mass_2=70.0, ra=0.3, dec=0.5)
    median = DISTANCE_PRIOR.rescale(0.5)
    rho = marginal.harmonic_data(dict(point, luminosity_distance=median))[0].rho
    d_ref = median * rho / 50
    priors = _priors()
    priors["luminosity_distance"] = DISTANCE_PRIOR
    loud = tpm.TimePhaseMarginalizedGravitationalWaveTransient(
        marginal.interferometers, marginal.waveform_generator, priors=priors,
        distance_marginalization=True, distance_reference=d_ref)
    point["luminosity_distance"] = d_ref
    value, peak = _traced(loud.log_likelihood_ratio, point)
    assert np.isfinite(value) and peak < 64e6
    grid, _ = loud._grid(point)
    assert grid.rho_scale < 0.5
    data = grid.data
    fine = loud.time_phase_grid(data, 1.0)
    n_cells = len(fine.taus) * len(fine.phases)
    assert n_cells > 5e6
    fine_value, peak = _traced(fine.log_marginal)
    assert fine._distance_stats()["n"] > 0.9 * n_cells and not fine._fits()
    assert peak < 64e6 < 5 * 64e6 < 50 * n_cells
    assert fine_value == pytest.approx(grid.log_marginal(), abs=1e-6)
