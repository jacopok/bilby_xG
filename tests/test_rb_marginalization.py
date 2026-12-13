"""Time, phase and distance marginalisation of the mode-by-mode
relative-binning likelihood (bilby_xG.rb_marginalization)."""
import numpy as np
import pytest

from bilby_xG.conversion import TIME_OFFSET, TIME_ORIGIN

pytest.importorskip("mlgw_bns")

ORIGIN = 1187008882.4


def _priors():
    import bilby
    return bilby.core.prior.PriorDict(dict(
        luminosity_distance=bilby.core.prior.PowerLaw(alpha=2, minimum=10, maximum=2000),
        phase=bilby.core.prior.Uniform(0, 2 * np.pi, boundary="periodic"),
        **{TIME_OFFSET: bilby.core.prior.Uniform(-0.1, 0.1),
           TIME_ORIGIN: bilby.core.prior.DeltaFunction(ORIGIN)}))


def _likelihood(precessing=False, precessing_scheme="ratio", wfg=None):
    from bilby_xG.injection import SummaryDataInjection
    from bilby_xG.likelihood import (
        RelativeBinningGravitationalWaveTransientNextGenerationModebyMode as Likelihood,
    )
    from bilby_xG.networks import InterferometerList
    from bilby_xG.source import (MLGW_BNS_MODES, convert_to_mlgw_bns_parameters,
                                 convert_to_mlgw_bns_precessing_parameters,
                                 mlgw_bns_individual_modes, mlgw_bns_precessing_individual_modes)
    from bilby_xG.waveform_generator import WaveformGenerator

    fmin, fmax, duration = 30.0, 2048.0, 128
    injection = dict(
        chirp_mass=1.1975, mass_ratio=0.9, lambda_1=400.0, lambda_2=600.0,
        luminosity_distance=300.0, theta_jn=0.4, psi=1.0, phase=1.3, ra=3.4, dec=-0.4,
        fiducial=0, **{TIME_ORIGIN: ORIGIN, TIME_OFFSET: 0.0})
    if precessing:
        injection.update(a_1=0.3, a_2=0.1, tilt_1=1.2, tilt_2=2.0, phi_12=1.0, phi_jl=0.7)
    else:
        injection.update(chi_1=0.01, chi_2=0.0)
    modes = [list(mode) for mode in MLGW_BNS_MODES]
    if wfg is None:
        wfg = WaveformGenerator(
            duration=duration, sampling_frequency=4096,
            frequency_domain_source_model=(mlgw_bns_precessing_individual_modes if precessing
                                           else mlgw_bns_individual_modes),
            parameter_conversion=(convert_to_mlgw_bns_precessing_parameters if precessing
                                  else convert_to_mlgw_bns_parameters),
            waveform_arguments=dict(minimum_frequency=fmin, maximum_frequency=fmax,
                                    reference_frequency=fmin, mode_array=modes))
    data = SummaryDataInjection(wfg, injection, ORIGIN + 2 - duration, fmin, fmax,
                                noise=True, seed=4)
    likelihood = Likelihood(
        interferometers=InterferometerList(["ET-EMR"]), waveform_generator=wfg,
        fiducial_parameters=injection, epsilon=0.03, time_reference="geocent",
        mode_array=modes, injection=data, precessing_scheme=precessing_scheme)
    return injection, likelihood, _priors()


@pytest.fixture(scope="module")
def setup():
    return _likelihood()


@pytest.fixture(scope="module")
def precessing():
    return _likelihood(precessing=True)


@pytest.fixture(scope="module")
def split(precessing):
    import copy
    wfg = copy.deepcopy(precessing[1].waveform_generator)
    return _likelihood(precessing=True, precessing_scheme="split", wfg=wfg)


def _marginal(setup, **kwargs):
    from bilby_xG.rb_marginalization import RelativeBinningMarginalization
    _, likelihood, priors = setup
    return RelativeBinningMarginalization(likelihood, priors, **kwargs)


def _off(injection):
    """A point off the injection (other intrinsics and sky)."""
    point = dict(injection, chirp_mass=injection["chirp_mass"] + 2e-6, theta_jn=0.5, psi=1.05,
                 ra=3.401)
    if "chi_1" in point:
        point["chi_1"] = 0.015
    else:
        point["a_1"], point["phi_jl"] = 0.32, 0.9
    return point


def _check_representation(marginal, point):
    data = marginal.point_data(point)
    for tau, phase, distance in [(0.0, 0.3, 300.0), (3e-5, 2.0, 250.0), (-4e-4, 5.9, 410.0),
                                 (2e-3, 1.0, 300.0)]:
        explicit = marginal.explicit_log_likelihood_ratio(dict(
            point, phase=phase, luminosity_distance=distance,
            **{TIME_OFFSET: data.t_project + tau}))
        represented = data.log_likelihood_ratio([tau], [phase], u=marginal.d_ref / distance)[0]
        # the response's own change over tau is left out: the delay's drift
        # with the Earth's rotation (~1.5e-6 s/s) stretches the time axis by
        # ~1.5e-6, ~1e-6 nats per microsecond at these points off the peak
        # (it moves the marginal itself by ~1e-6 nats)
        assert represented == pytest.approx(explicit, abs=1e-6 + 2.0 * abs(tau))


def test_representation_is_the_explicit_likelihood(setup):
    _check_representation(_marginal(setup), _off(setup[0]))


def test_representation_precessing(precessing):
    _check_representation(_marginal(precessing), _off(precessing[0]))


def test_representation_split_scheme(split):
    _check_representation(_marginal(split), _off(split[0]))


def test_projection_delay_is_bilbys(setup):
    marginal = _marginal(setup)
    ifo = setup[1].interferometers[0]
    for ra, dec in [(3.4, -0.4), (0.3, 1.1), (5.0, 0.2)]:
        assert float(marginal.delays(ra, dec)) == pytest.approx(
            ifo.time_delay_from_geocenter(ra, dec, ORIGIN), abs=1e-9)


def test_harmonic_sign_measured(setup):
    injection, _, _ = setup
    marginal = _marginal(setup)
    point = _off(injection)
    assert marginal.measure_sign(point) == marginal.sign
    data = marginal.point_data(point)
    explicit = marginal.explicit_log_likelihood_ratio(dict(
        point, phase=0.7, luminosity_distance=marginal.d_ref,
        **{TIME_OFFSET: data.t_project}))
    data.sign = -marginal.sign
    assert abs(data.log_likelihood_ratio([0.0], [0.7])[0] - explicit) > 1


def _box(marginal, point, n_tau=121, half=12.0, phase_step=1 / 3, half_phase=14.0):
    """An independent dense quadrature: rows over +-half sigma_tau about the
    best peak, phases at phase_step widths about each of its M images."""
    from bilby_xG.rb_marginalization import Grid
    from scipy.special import logsumexp
    data = marginal.point_data(point)
    peak, _ = marginal.peaks(data)[0]
    s_tau, s_phase, slope = peak.widths()
    taus = peak.tau + np.linspace(-half, half, n_tau) * s_tau
    h_t = taus[1] - taus[0]
    M = int(data.ms[data.dominant])
    offsets = np.arange(-half_phase / phase_step, half_phase / phase_step + 1) * phase_step
    masses = []
    for k in range(M):
        phases = (peak.phase + slope * (taus - peak.tau) + 2 * np.pi * k / M)[:, None] \
            + offsets[None, :] * s_phase
        a, b = data.row_terms(taus, phases)
        ln_w = (marginal.time_prior.ln_prob(data.t_project + taus)
                + np.log(h_t * phase_step * s_phase) - np.log(2 * np.pi))
        grid = Grid(np.repeat(taus, phases.shape[1]), phases.ravel(), a.ravel(), b.ravel(),
                    np.repeat(ln_w, phases.shape[1]))
        masses.append(marginal.cell_masses(grid))
    return float(logsumexp(np.concatenate(masses)))


@pytest.mark.parametrize("rule", ["gauss-hermite", "trapezoid"])
@pytest.mark.parametrize("distance", [False, True])
def test_marginal_matches_dense_quadrature(setup, distance, rule):
    injection, _, _ = setup
    marginal = _marginal(setup, distance_marginalization=distance, quadrature=rule)
    for point in (injection, _off(injection)):
        assert marginal.log_likelihood_ratio(point) == pytest.approx(
            _box(marginal, point), abs=1e-6)


def test_marginal_converges(setup):
    injection, _, _ = setup
    point = _off(injection)
    values = [_marginal(setup, n_gh=n).log_likelihood_ratio(point) for n in (6, 10, 14)]
    values += [_marginal(setup, quadrature="trapezoid", oversample=o, n_sigma=k
                         ).log_likelihood_ratio(point) for o, k in ((2, 8), (4, 12))]
    assert np.ptp(values) < 1e-6


def test_distance_marginal_is_the_integral_over_distance(setup):
    from scipy.integrate import quad
    injection, _, priors = setup
    point = _off(injection)
    with_d = _marginal(setup, distance_marginalization=True).log_likelihood_ratio(point)
    without = _marginal(setup, distance_marginalization=False)
    best = without.log_likelihood_ratio(dict(point, luminosity_distance=300.0))

    # the (tau, phase) marginal at each distance, integrated against its prior
    def integrand(d):
        return np.exp(without.log_likelihood_ratio(dict(point, luminosity_distance=d)) - best) \
            * priors["luminosity_distance"].prob(d)
    total = quad(integrand, 150, 600, points=[300.0], limit=200, epsabs=0, epsrel=1e-8)[0]
    assert with_d == pytest.approx(best + np.log(total), abs=1e-4)


def test_samples_follow_the_conditional(setup):
    injection, _, _ = setup
    marginal = _marginal(setup, distance_marginalization=True)
    point = _off(injection)
    _, grid, data, masses = marginal.evaluate(point, rule="trapezoid")
    w = np.exp(masses - masses.max())
    w /= w.sum()
    mean_tau = np.sum(w * grid.taus)
    sd_tau = np.sqrt(np.sum(w * (grid.taus - mean_tau) ** 2))
    rng = np.random.default_rng(3)
    draws = [marginal.sample(point, rng) for _ in range(400)]
    taus = np.array([d[TIME_OFFSET] for d in draws]) - data.t_project
    assert abs(np.mean(taus) - mean_tau) < 5 * sd_tau / np.sqrt(len(taus))
    assert np.std(taus) == pytest.approx(sd_tau, rel=0.2)
    c2 = np.sum(w * np.cos(2 * grid.phases))
    assert np.mean([np.cos(2 * d["phase"]) for d in draws]) == pytest.approx(c2, abs=0.05)
    c1 = np.sum(w * np.cos(grid.phases))
    assert np.mean([np.cos(d["phase"]) for d in draws]) == pytest.approx(c1, abs=0.1)
    distances = np.array([d["luminosity_distance"] for d in draws])
    assert np.all((distances > 10) & (distances < 2000))
    a, b = data.terms([mean_tau], [grid.phases[np.argmax(masses)]])
    u_star = a[0] / b[0]
    assert np.median(marginal.d_ref / distances) == pytest.approx(u_star, abs=5 / np.sqrt(b[0]))


def test_rejects_a_non_uniform_phase_prior(setup):
    import bilby
    from bilby_xG.rb_marginalization import RelativeBinningMarginalization
    _, likelihood, priors = setup
    priors = bilby.core.prior.PriorDict(dict(priors))
    priors["phase"] = bilby.core.prior.Uniform(0, np.pi)
    with pytest.raises(ValueError):
        RelativeBinningMarginalization(likelihood, priors)


# -- the batched (JAX) marginal ---------------------------------------------


def _points(injection, n, seed):
    rng = np.random.default_rng(seed)
    points = [dict(injection)]
    for _ in range(n - 1):
        p = dict(injection)
        p["chirp_mass"] *= 1 + 2e-6 * rng.normal()
        p["lambda_1"] += 50 * rng.normal()
        p["theta_jn"] += 0.05 * rng.normal()
        p["ra"] += 1e-2 * rng.normal()
        if "a_1" in p:
            p["a_1"] += 0.02 * rng.normal()
            p["phi_jl"] += 0.3 * rng.normal()
        points.append(p)
    return points


def _arrays(points):
    return {key: np.array([p[key] for p in points]) for key in points[0]}


def _check_batched(setup):
    pytest.importorskip("jax")
    from bilby_xG.batched import BatchedRelativeBinningLikelihood
    from bilby_xG.rb_marginalization import BatchedRelativeBinningMarginalization
    from scipy.special import logsumexp
    injection, likelihood, priors = setup
    batched = BatchedRelativeBinningMarginalization(likelihood, priors, batch_size=4)
    explicit = BatchedRelativeBinningLikelihood(likelihood, batch_size=4)
    points = _points(injection, 5, seed=2)
    datas = batched.harmonics(_arrays(points))
    m = batched.marginal
    for p, data in zip(points, datas):
        # the JAX harmonics are the numpy ones, to the rounding of the
        # mlgw_bns surrogate's regressors in a JAX batch (~1e-7 in G)
        reference = m.point_data(p)
        assert data.t_project == pytest.approx(reference.t_project, abs=1e-12)
        for name in ("G", "H0", "Cp", "Cm"):
            got, want = getattr(data, name), getattr(reference, name)
            assert np.max(np.abs(got - want)) <= 1e-5 * np.max(np.abs(want))
        # and the batched likelihood at every (tau, phase, d), to that
        # rounding (~1e-3 nats here: the JAX surrogate's own noise, which
        # differs between calls; cf. test_batched_likelihood) and, without a
        # comoving frame, the orbit's delay moved by ~(v / c) tau ~ 1e-4 tau
        # (a stretch of the time axis; a Jacobian of 1 + 1e-4 in the marginal)
        for tau, phase, distance in [(0.0, 0.3, 300.0), (3e-5, 2.0, 250.0)]:
            q = dict(p, phase=phase, luminosity_distance=distance,
                     **{TIME_OFFSET: data.t_project + tau})
            expected = explicit.log_likelihood_ratio(q)
            assert data.log_likelihood_ratio([tau], [phase], u=m.d_ref / distance
                                             )[0] == pytest.approx(
                expected, abs=1e-2 + 20.0 * abs(tau))
    # the JAX marginal is the numpy quadrature of the same harmonics, but for
    # <h, h> taken at the search's point (relative binning's own tau
    # dependence of it: ~1e-5 nats here)
    got = batched.log_likelihood_ratio(_arrays(points))
    for value, data in zip(got, datas):
        grid, _ = m.grid(data)
        assert value == pytest.approx(float(logsumexp(m.cell_masses(grid))), abs=1e-4)
    assert isinstance(batched.log_likelihood_ratio(dict(injection)), float)


def test_batched_marginal(setup):
    _check_batched(setup)


def test_batched_marginal_precessing(precessing):
    _check_batched(precessing)


def test_batched_marginal_split_scheme(split):
    _check_batched(split)
