"""Tests for injections as relative-binning summary data."""
import os
import pickle

import numpy as np
import pytest

import bilby
from bilby.gw.utils import noise_weighted_inner_product
from bilby_xG.injection import SummaryDataInjection, inject_zero_noise_chunked
from bilby_xG.likelihood import (
    RelativeBinningGravitationalWaveTransientNextGenerationModebyMode as Likelihood,
)
from bilby_xG.networks import InterferometerList
from bilby_xG.source import lal_binary_black_hole_relative_binning_individual_modes
from bilby_xG.waveform_generator import WaveformGenerator

pytest.importorskip("lalsimulation")

DURATION, SAMPLING_FREQUENCY, FMIN, FMAX = 8, 1024, 20.0, 512.0
INJECTION = dict(
    mass_1=36.0, mass_2=29.0, a_1=0.3, a_2=0.1, tilt_1=0.5, tilt_2=1.0, phi_12=0.3,
    phi_jl=0.7, chi_1=0.1, chi_2=0.05, luminosity_distance=20000.0, theta_jn=0.8,
    psi=1.0, phase=1.3, geocent_time=1187008882.4, ra=3.4, dec=-0.4, fiducial=0)
# off the fiducial point, so the a1 terms matter
OTHER = dict(INJECTION, mass_1=36.0144, phase=1.6, ra=3.402)
START_TIME = INJECTION["geocent_time"] + 2 - DURATION


def _waveform_generator():
    return WaveformGenerator(
        duration=DURATION, sampling_frequency=SAMPLING_FREQUENCY,
        frequency_domain_source_model=lal_binary_black_hole_relative_binning_individual_modes,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=dict(
            waveform_approximant="IMRPhenomXPHM", reference_frequency=20.0,
            minimum_frequency=FMIN, maximum_frequency=FMAX,
            mode_array=[[2, 2], [2, 1], [3, 3]]))


def _likelihood(noise=True, seed=1, chunk_size=2 ** 20, **kwargs):
    wfg = _waveform_generator()
    injection = SummaryDataInjection(wfg, INJECTION, START_TIME, FMIN, FMAX,
                                     noise=noise, seed=seed)
    return Likelihood(
        interferometers=InterferometerList(["ET-EMR"]), waveform_generator=wfg,
        fiducial_parameters=INJECTION, epsilon=0.05, time_reference="geocent",
        summary_data_chunk_size=chunk_size, injection=injection, **kwargs)


def _log_likelihood_ratio(likelihood, parameters):
    likelihood.parameters.update(parameters)
    return likelihood.log_likelihood_ratio()


def test_zero_noise_matches_the_full_strain():
    ifos, wfg = InterferometerList(["ET-EMR"]), _waveform_generator()
    inject_zero_noise_chunked(ifos, wfg, INJECTION, START_TIME, FMIN, FMAX, progress=False)
    full = Likelihood(interferometers=ifos, waveform_generator=wfg,
                      fiducial_parameters=INJECTION, epsilon=0.05, time_reference="geocent")
    summary = _likelihood(noise=False)
    assert np.array_equal(full.bin_freqs, summary.bin_freqs)
    for ifo, summary_ifo in zip(ifos, summary.interferometers):
        assert summary_ifo.strain_data._frequency_domain_strain is None
        for kind in ("a0", "a1"):
            for mode, expected in full.summary_data[ifo.name][kind].items():
                np.testing.assert_allclose(
                    summary.summary_data[ifo.name][kind][mode], expected,
                    rtol=0, atol=1e-10 * np.abs(expected).max())
    np.testing.assert_allclose(summary.noise_log_likelihood(),
                               full.noise_log_likelihood(), rtol=1e-8)
    for parameters in (INJECTION, OTHER):
        np.testing.assert_allclose(_log_likelihood_ratio(summary, parameters),
                                   _log_likelihood_ratio(full, parameters), rtol=1e-8)


def test_noise_realisation_is_fixed_by_the_seed_alone():
    a, b = _likelihood(seed=3), _likelihood(seed=3, chunk_size=1000)
    c = _likelihood(seed=4)
    for ifo in a.interferometers:
        for mode, expected in a.summary_data[ifo.name]["a0"].items():
            # equal up to rounding amplified by the per-bin eigendecomposition
            # of the noise covariance, which is singular here (the injection is
            # the fiducial, so the signal is a combination of the basis
            # functions): ~1e-9 of a bin in some bins
            np.testing.assert_allclose(b.summary_data[ifo.name]["a0"][mode], expected,
                                       rtol=1e-7, atol=1e-8 * np.abs(expected).max())
            assert not np.allclose(c.summary_data[ifo.name]["a0"][mode], expected)


def test_noise_statistics(monkeypatch):
    """Over noise realisations, ln L(x) = <x|s> - <x|x>/2 + Re<x|n> with
    Re<x|n> ~ N(0, <x|x>) and Cov(Re<x|n>, Re<y|n>) = Re<x|y>; and
    ln L(s) + ln L_noise = -<n|n>/2, which the noise ln L leaves out. The
    modes over the whole band (no drop-off: above it a mode is left out of
    ln L, not of the noise ln L, and the identity is off by ~1e-3 <s|s>)."""
    import bilby_xG.likelihood
    monkeypatch.setattr(bilby_xG.likelihood, "FIDUCIAL_DROP_OFF", 0.0)
    monkeypatch.setattr(bilby_xG.likelihood, "FIDUCIAL_BIN_FALL", 0.0)
    likelihood = _likelihood()
    exact = SummaryDataInjection(_waveform_generator(), INJECTION, START_TIME, FMIN, FMAX,
                                 noise=False)
    other = SummaryDataInjection(_waveform_generator(), OTHER, START_TIME, FMIN, FMAX,
                                 noise=False)
    freqs = likelihood.waveform_generator.frequency_array
    freqs = freqs[(freqs >= FMIN) & (freqs <= FMAX)]
    ss = hh = hs = 0.0
    for ifo in likelihood.interferometers:
        psd = ifo.power_spectral_density.get_power_spectral_density_array(freqs)
        s, h = exact.signal(ifo, freqs), other.signal(ifo, freqs)
        ss += noise_weighted_inner_product(s, s, psd, DURATION).real
        hh += noise_weighted_inner_product(h, h, psd, DURATION).real
        hs += noise_weighted_inner_product(h, s, psd, DURATION).real

    draws = []
    for seed in range(100):
        likelihood.injection.seed = seed
        likelihood.compute_summary_data()
        draws.append([_log_likelihood_ratio(likelihood, INJECTION),
                      _log_likelihood_ratio(likelihood, OTHER),
                      likelihood.noise_log_likelihood()])
    truth, off, noise = np.array(draws).T
    n = len(truth)
    # 4 sigma: means have standard error sqrt(var/n), variances about var sqrt(2/n)
    assert abs(truth.mean() - ss / 2) < 4 * np.sqrt(ss / n)
    assert abs(off.mean() - (hs - hh / 2)) < 4 * np.sqrt(hh / n)
    assert abs(truth.var() / ss - 1) < 4 * np.sqrt(2 / n)
    assert abs(off.var() / hh - 1) < 4 * np.sqrt(2 / n)
    assert abs(np.cov(truth, off)[0, 1] / hs - 1) < 4 * np.sqrt(2 / n)
    np.testing.assert_allclose(truth + noise, 0, atol=1e-6 * ss)


def test_refuses_what_needs_the_full_data():
    wfg = _waveform_generator()
    injection = SummaryDataInjection(wfg, INJECTION, START_TIME, FMIN, FMAX)
    with pytest.raises(ValueError, match="time marginalization"):
        Likelihood(interferometers=InterferometerList(["ET-EMR"]), waveform_generator=wfg,
                   fiducial_parameters=INJECTION, time_marginalization=True,
                   priors=bilby.gw.prior.BBHPriorDict(), injection=injection)


def test_likelihood_pickled_before_the_motion():
    """A likelihood pickled, after an evaluation, before orbital_motion and
    center existed evaluates as one without the orbital motion; the
    per-evaluation response cache is not pickled."""
    import pickle

    wfg = _waveform_generator()
    injection = SummaryDataInjection(wfg, INJECTION, START_TIME, FMIN, FMAX, noise=False,
                                     orbital_motion=False)
    likelihood = Likelihood(
        interferometers=InterferometerList(["ET-EMR"]), waveform_generator=wfg,
        fiducial_parameters=INJECTION, epsilon=0.05, time_reference="geocent",
        injection=injection, orbital_motion=False)
    expected = [_log_likelihood_ratio(likelihood, p) for p in (OTHER, INJECTION)]
    assert likelihood._shared_response_cache is not None
    old = pickle.loads(pickle.dumps(likelihood))
    assert "_shared_response_cache" not in vars(old)
    del old.orbital_motion, old.center
    old = pickle.loads(pickle.dumps(old))
    assert [_log_likelihood_ratio(old, p) for p in (INJECTION, OTHER)] == expected[::-1]


def test_summary_data_centred_on_the_bins():
    """a1 and b1 take f - f_c about the bin centre the ratios refer to, the
    midpoint of the bin edges, not about the midpoint of the samples in the
    bin (which differs by up to a sample spacing)."""
    likelihood = _likelihood(noise=False)
    ifo = likelihood.interferometers[0]
    frequencies = ifo.frequency_array[ifo.frequency_mask]
    bin_inds = np.searchsorted(frequencies, likelihood.bin_freqs)
    strain = likelihood.injection.signal(ifo, frequencies)
    psd = ifo.power_spectral_density.get_power_spectral_density_array(frequencies)
    key = "2,2"
    h0 = likelihood._reference_mode(ifo, key, frequencies)
    offsets = []
    for i in range(0, likelihood.number_of_bins, 7):
        idxs = slice(bin_inds[i], bin_inds[i + 1])
        delta = frequencies[idxs] - likelihood.bin_centers[i]
        offsets.append(abs(likelihood.bin_centers[i]
                           - (frequencies[idxs][0] + frequencies[idxs][-1]) / 2))
        expected_a1 = noise_weighted_inner_product(
            h0[idxs], strain[idxs] * delta, psd[idxs], DURATION)
        expected_b1 = noise_weighted_inner_product(
            h0[idxs], h0[idxs] * delta, psd[idxs], DURATION)
        np.testing.assert_allclose(likelihood.summary_data[ifo.name]["a1"][key][i],
                                   expected_a1, rtol=1e-8)
        np.testing.assert_allclose(likelihood.summary_data[ifo.name]["b1"][key][key][i],
                                   expected_b1, rtol=1e-8)
    # the two centres do differ for these bins
    assert max(offsets) > 0.1 / DURATION


def test_inner_product_is_the_norm_of_the_reconstruction():
    """With b2, <h|h> is the exact norm of the reconstructed waveform
    h0 (r0 + r1 (f - f_c)), so never negative and ln L <= <d|d> / 2, even
    for a template far from the fiducial; without it, it is not."""
    likelihood = _likelihood(noise=False)
    ifo = likelihood.interferometers[0]
    far = dict(INJECTION, mass_1=20.0, mass_2=12.0, theta_jn=2.5)
    likelihood.parameters.update(far)
    polarizations = likelihood.waveform_generator.frequency_domain_strain(likelihood.parameters)
    r0, r1 = likelihood.compute_waveform_ratio_per_interferometer(
        polarizations, ifo, parameters=dict(likelihood.parameters))
    frequencies = ifo.frequency_array[ifo.frequency_mask]
    bin_inds = np.searchsorted(frequencies, likelihood.bin_freqs)
    psd = ifo.power_spectral_density.get_power_spectral_density_array(frequencies)
    reconstruction = np.zeros(len(frequencies), dtype=complex)
    for key in r0:
        h0 = likelihood._reference_mode(ifo, key, frequencies)
        for i in range(likelihood.number_of_bins):
            idxs = slice(bin_inds[i], bin_inds[i + 1])
            delta = frequencies[idxs] - likelihood.bin_centers[i]
            reconstruction[idxs] += h0[idxs] * (r0[key][i] + r1[key][i] * delta)
    expected = noise_weighted_inner_product(reconstruction, reconstruction, psd, DURATION).real
    optimal = likelihood.calculate_snrs(polarizations, ifo, parameters=dict(likelihood.parameters))
    np.testing.assert_allclose(optimal.optimal_snr_squared.real, expected, rtol=1e-8)
    assert _log_likelihood_ratio(likelihood, far) <= _log_likelihood_ratio(likelihood, INJECTION)
    likelihood.second_order = False
    first_order = likelihood.calculate_snrs(polarizations, ifo,
                                            parameters=dict(likelihood.parameters))
    assert not np.isclose(first_order.optimal_snr_squared.real, expected, rtol=1e-6)


class _Interrupted(Exception):
    pass


def _assert_same_summary_data(a, b):
    for ifo in a.interferometers:
        for kind, modes in a.summary_data[ifo.name].items():
            for mode, values in modes.items():
                other = b.summary_data[ifo.name][kind][mode]
                if isinstance(values, dict):
                    for modep, v in values.items():
                        np.testing.assert_array_equal(other[modep], v)
                else:
                    np.testing.assert_array_equal(other, values)
    assert a.noise_log_likelihood() == b.noise_log_likelihood()


@pytest.mark.parametrize("when", ["middle", "last"])  # mid-pieces; all done
def test_summary_data_resume_from_a_checkpoint(tmp_path, monkeypatch, when):
    """A computation stopped after some checkpoints and started again gives
    the same summary data as one that ran through, and removes its file."""
    path = str(tmp_path / "summary_data.pkl")
    save = Likelihood._save_summary_data_checkpoint
    count = dict(n=0, stop=None)

    def counting_save(self, state):
        save(self, state)
        count["n"] += 1
        if count["n"] == count["stop"]:
            raise _Interrupted

    monkeypatch.setattr(Likelihood, "_save_summary_data_checkpoint", counting_save)
    reference = _likelihood(seed=5, chunk_size=1000, summary_data_checkpoint=path,
                            summary_data_checkpoint_interval=0)
    assert not os.path.exists(path)
    saves, count["n"] = count["n"], 0
    count["stop"] = saves // 2 if when == "middle" else saves
    with pytest.raises(_Interrupted):
        _likelihood(seed=5, chunk_size=1000, summary_data_checkpoint=path,
                    summary_data_checkpoint_interval=0)
    monkeypatch.setattr(Likelihood, "_save_summary_data_checkpoint", save)
    with open(path, "rb") as f:
        state = pickle.load(f)
    assert state["done"] or state["current"]["next_piece"] > 0
    resumed = _likelihood(seed=5, chunk_size=1000, summary_data_checkpoint=path)
    _assert_same_summary_data(reference, resumed)
    _assert_same_summary_data(_likelihood(seed=5, chunk_size=1000), resumed)
    assert not os.path.exists(path)


def test_summary_data_checkpoint_of_other_data_is_ignored(tmp_path, monkeypatch):
    path = str(tmp_path / "summary_data.pkl")
    save = Likelihood._save_summary_data_checkpoint

    def interrupted_save(self, state):
        save(self, state)
        raise _Interrupted

    monkeypatch.setattr(Likelihood, "_save_summary_data_checkpoint", interrupted_save)
    with pytest.raises(_Interrupted):
        _likelihood(seed=5, chunk_size=1000, summary_data_checkpoint=path,
                    summary_data_checkpoint_interval=0)
    monkeypatch.setattr(Likelihood, "_save_summary_data_checkpoint", save)
    other = _likelihood(seed=6, chunk_size=1000, summary_data_checkpoint=path)
    _assert_same_summary_data(_likelihood(seed=6, chunk_size=1000), other)


@pytest.mark.parametrize("scan", [2 ** 14, 64])  # the whole (test) grid; a coarse one
@pytest.mark.parametrize("total_mass", [65.0, 180.0, 400.0])  # cut-off above, in, below the band
def test_fiducial_cutoff_as_the_full_grid_scan(total_mass, scan, monkeypatch):
    """The bracketed scan for the fiducial's last non-zero sample finds the
    one a walk of the whole grid does."""
    import bilby_xG.likelihood
    from bilby_xG.grid import FrequencyGrid
    likelihood = _likelihood(noise=False)
    monkeypatch.setattr(bilby_xG.likelihood, "FIDUCIAL_CUTOFF_SCAN", scan)
    converted = dict(likelihood._fiducial_converted_parameters)
    scale = total_mass / (converted["mass_1"] + converted["mass_2"])
    for key in ("mass_1", "mass_2"):
        converted[key] *= scale
    converted.update(bilby.gw.conversion.generate_mass_parameters(
        dict(mass_1=converted["mass_1"], mass_2=converted["mass_2"])))
    grid = FrequencyGrid.of(likelihood.waveform_generator)
    first = int(grid.searchsorted(FMIN - grid.step, side="right"))
    maxima = []
    for ell, emm in likelihood.mode_array:
        frequencies = grid.frequencies(first, grid.size)
        plus = likelihood._fiducial_mode_polarizations(
            converted, f"{ell},{emm}", frequencies)["plus"]
        if np.any(plus):
            maxima.append(frequencies[np.flatnonzero(plus)[-1]])
    expected = min(maxima) if maxima else FMAX
    assert likelihood._fiducial_maximum_frequency(converted) == expected


@pytest.mark.parametrize("times", ["source", "newtonian"])
def test_quadrature_summary_data_match_the_sums(times, monkeypatch):
    """summary_data_quadrature: a BNS inspiral's summary data by quadrature
    in its wide bins give the log-likelihood ratio and <s|s> of the sums
    over the grid (zero noise), from fewer evaluations; with the source's
    times to merger, or (a source without them) the 0PN ones."""
    pytest.importorskip("mlgw_bns")
    if times == "newtonian":
        import bilby_xG.likelihood
        monkeypatch.setattr(bilby_xG.likelihood, "TIME_TO_MERGER_KEY", "no such key")
    from test_bounded_memory import FMAX as BNS_FMAX, FMIN as BNS_FMIN, INJECTION as BNS, TC
    from test_bounded_memory import _waveform_generator as bns_waveform_generator

    modes = [[2, 2], [2, 1], [3, 3], [4, 4]]
    duration = 256

    def likelihood(quadrature):
        wfg = bns_waveform_generator(duration)
        wfg.waveform_arguments["mode_array"] = modes
        ifos = InterferometerList(["ET-EMR"])
        injection = SummaryDataInjection(wfg, BNS, TC + 2 - duration, BNS_FMIN, BNS_FMAX,
                                         noise=False)
        injection.setup_interferometers(ifos)
        return Likelihood(
            interferometers=ifos, waveform_generator=wfg, fiducial_parameters=BNS,
            epsilon=0.1, time_reference="geocent", mode_array=modes, injection=injection,
            summary_data_quadrature=quadrature)

    sums, quadrature = likelihood(False), likelihood(True)
    d = quadrature._summary_data_detector(quadrature.interferometers[0])
    assert any(piece[0] == "quadrature" for piece in d.pieces)
    np.testing.assert_allclose(quadrature.noise_log_likelihood(),
                               sums.noise_log_likelihood(), rtol=1e-9)
    rng = np.random.default_rng(1)
    for k in range(4):
        parameters = dict(BNS)
        if k:
            parameters.update(chirp_mass=BNS["chirp_mass"] * (1 + 2e-6 * rng.normal()),
                              mass_ratio=BNS["mass_ratio"] + 0.01 * rng.normal(),
                              phase=BNS["phase"] + 0.3 * rng.normal(),
                              lambda_1=BNS["lambda_1"] + 100 * rng.normal())
        np.testing.assert_allclose(_log_likelihood_ratio(quadrature, parameters),
                                   _log_likelihood_ratio(sums, parameters), rtol=0, atol=1e-4)


def test_quadrature_needs_an_injection():
    ifos, wfg = InterferometerList(["ET-EMR"]), _waveform_generator()
    inject_zero_noise_chunked(ifos, wfg, INJECTION, START_TIME, FMIN, FMAX, progress=False)
    with pytest.raises(ValueError, match="summary_data_quadrature"):
        Likelihood(interferometers=ifos, waveform_generator=wfg, fiducial_parameters=INJECTION,
                   epsilon=0.05, time_reference="geocent", summary_data_quadrature=True)


def test_fiducial_drop_off_index():
    """The last frequency where the amplitude is at least FIDUCIAL_DROP_OFF of
    its maximum over the octave below: none before the end for an inspiral,
    in the taper for a tapered one."""
    from bilby_xG.likelihood import FIDUCIAL_DROP_OFF, fiducial_drop_off_index
    f = np.linspace(20.0, 1000.0, 4000)
    inspiral = f ** (-7 / 6)
    assert fiducial_drop_off_index(f, inspiral) == len(f) - 1
    tapered = inspiral * np.clip((900 - f) / 100, 0, 1) ** 4  # to zero over 800-900 Hz
    i = fiducial_drop_off_index(f, tapered)
    assert 800 < f[i] < 900

    def octave_max(j):
        return tapered[np.searchsorted(f, f[j] / 2):j + 1].max()
    assert tapered[i] >= FIDUCIAL_DROP_OFF * octave_max(i)
    assert tapered[i + 1] < FIDUCIAL_DROP_OFF * octave_max(i + 1)
    assert fiducial_drop_off_index(f, np.zeros_like(f)) is None


def _tapered_bns_likelihood(fiducial, **kwargs):
    """IMRPhenomPv2_NRTidal from 300 Hz (a short signal): its taper after merger
    switches the waveform off inside the band, the earlier the larger the tides."""
    from bilby_xG.source import lal_binary_neutron_star_relative_binning_individual_modes
    duration, sampling_frequency, fmin, fmax = 4, 8192, 300.0, 4096.0
    wfg = WaveformGenerator(
        duration=duration, sampling_frequency=sampling_frequency,
        frequency_domain_source_model=lal_binary_neutron_star_relative_binning_individual_modes,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_neutron_star_parameters,
        waveform_arguments=dict(
            waveform_approximant="IMRPhenomPv2_NRTidal", reference_frequency=fmin,
            minimum_frequency=fmin, maximum_frequency=fmax, mode_array=[[2, 2]]))
    injection = SummaryDataInjection(wfg, fiducial, fiducial["geocent_time"] + 2 - duration,
                                     fmin, fmax, noise=False)
    return Likelihood(
        interferometers=InterferometerList(["ET-EMR"]), waveform_generator=wfg,
        fiducial_parameters=fiducial, epsilon=0.05, time_reference="geocent",
        injection=injection, **kwargs)


BNS_FIDUCIAL = dict(
    mass_1=1.5, mass_2=1.2, chi_1=0.0, chi_2=0.0, lambda_1=0.5, lambda_2=1700.0,
    luminosity_distance=40.0, theta_jn=0.4, psi=0.3, phase=1.0,
    geocent_time=1187008882.4, ra=3.4, dec=-0.4, fiducial=0)
# small tides: merges, and is switched off, later than the fiducial
BNS_TEMPLATE = dict(BNS_FIDUCIAL, lambda_1=200.0, lambda_2=400.0)


def test_fiducial_drop_off_edges_and_bin_check(monkeypatch):
    """A fiducial switched off in the band (IMRPhenomPv2_NRTidal's taper, large
    tides): a bin edge at its drop-off and its fiducial infinite above it (the
    ratio zero), so every bin passes check_fiducial_bins and ln L of a template
    switched off later is the exact one over the band below the drop-off.
    Without the drop-off the check fails at the taper; unchecked, ln L is off by
    thousands here (by 1e9 in the GW170817 run of IMRPhenomPv2_NRTidal with the
    sky fixed)."""
    import bilby_xG.likelihood
    likelihood = _tapered_bns_likelihood(BNS_FIDUCIAL)
    (frequency,) = likelihood.fiducial_drop_off_frequencies.values()
    edges = likelihood.bin_freqs
    assert frequency in edges
    for points in likelihood.per_detector_per_mode_fiducial_waveform_points.values():
        assert np.isinf(points["2,2"][edges > frequency]).all()
        assert np.isfinite(points["2,2"][edges <= frequency]).all()
    fiducial_log_l = _log_likelihood_ratio(likelihood, BNS_FIDUCIAL)  # <s|s> / 2
    log_l = _log_likelihood_ratio(likelihood, BNS_TEMPLATE)
    # the exact ln L over the band below the drop-off, from the full grid
    wfg = likelihood.waveform_generator
    freqs = wfg.frequency_array
    freqs = freqs[(freqs >= 300.0) & (freqs <= frequency)]
    signal = SummaryDataInjection(wfg, BNS_FIDUCIAL, START_TIME, 300.0, 4096.0, noise=False)
    template = SummaryDataInjection(wfg, BNS_TEMPLATE, START_TIME, 300.0, 4096.0, noise=False)
    exact = 0.0
    for ifo in likelihood.interferometers:
        psd = ifo.power_spectral_density.get_power_spectral_density_array(freqs)
        s, h = signal.signal(ifo, freqs), template.signal(ifo, freqs)
        exact += (noise_weighted_inner_product(h, s, psd, wfg.duration).real
                  - noise_weighted_inner_product(h, h, psd, wfg.duration).real / 2)
    assert abs(log_l - exact) < 1e-3 * fiducial_log_l
    monkeypatch.setattr(bilby_xG.likelihood, "FIDUCIAL_DROP_OFF", 0.0)
    with pytest.raises(ValueError, match="falls by more than"):
        _tapered_bns_likelihood(BNS_FIDUCIAL)
    monkeypatch.setattr(bilby_xG.likelihood, "FIDUCIAL_BIN_FALL", 0.0)
    unchecked = _tapered_bns_likelihood(BNS_FIDUCIAL)
    assert abs(_log_likelihood_ratio(unchecked, BNS_TEMPLATE) - exact) > 0.5 * fiducial_log_l


def test_check_fiducial_bins_catches_a_fall_in_a_bin():
    """A fiducial point at an inner edge a thousand times below its neighbours
    fails the check."""
    likelihood = _likelihood(noise=False)
    likelihood.check_fiducial_bins()
    points = likelihood.per_detector_per_mode_fiducial_waveform_points["ET-EMR1"]["2,2"]
    points[len(points) // 2] *= 1e-3
    with pytest.raises(ValueError, match="falls by more than"):
        likelihood.check_fiducial_bins()
