# Licensed under an MIT style license -- see LICENSE

"""Gravitational-wave transient likelihoods for next-generation detectors.

All likelihoods project the waveform through
:meth:`bilby_xG.interferometer.Interferometer.get_detector_response_for_frequency_dependent_antenna_response`,
the frequency-dependent, finite-size, Earth-rotation-aware antenna response
needed for next-generation detectors (Cosmic Explorer, Einstein Telescope).
The interferometers must therefore be
:class:`bilby_xG.interferometer.Interferometer` instances, e.g. built with
:class:`bilby_xG.networks.InterferometerList`. The beyond-GR propagation
model (general relativity, speed of gravity ``vG``, or modified dispersion
``a, A``) is selected automatically from the sampled parameters.

Provides:

* :class:`GravitationalWaveTransientNextGeneration` -- the standard transient
  likelihood with the frequency-dependent response,
* :class:`MBGravitationalWaveTransientNextGeneration` -- its multi-banded
  variant (S. Morisaki 2021, arXiv:2104.07813),
* :class:`RelativeBinningGravitationalWaveTransientNextGeneration` -- relative
  binning (Zackay et al. 2018, arXiv:1806.08792), summing modes onto a single
  waveform, and
* :class:`RelativeBinningGravitationalWaveTransientNextGenerationModebyMode` --
  a relative-binning variant that keeps the per-mode decomposition through the
  binning summary data (Leslie, Dai & Pratten 2021, arXiv:2109.09872), with
  bins chosen either by the closed-form arXiv:1806.08792 prescription or,
  optionally, that paper's adaptive bin-selection algorithm.

Time and phase marginalisation exact for precessing higher-mode waveforms
(the strain split into its harmonics in the phase, one per coprecessing |m|)
is in :mod:`bilby_xG.time_phase_marginalization`:
:class:`~bilby_xG.time_phase_marginalization.TimePhaseMarginalizedGravitationalWaveTransient`
(bilby's detectors) and
:class:`~bilby_xG.time_phase_marginalization.TimePhaseMarginalizedGravitationalWaveTransientNextGeneration`.
"""
import hashlib
import inspect
import os
import pickle
import tempfile
import time
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.optimize import differential_evolution

from bilby.core.utils import logger
from bilby.core.prior import Constraint, DeltaFunction
from bilby.gw.likelihood import (
    GravitationalWaveTransient,
    MBGravitationalWaveTransient,
    RelativeBinningGravitationalWaveTransient,
)
from bilby.gw.utils import noise_weighted_inner_product

from .conversion import TIME_OFFSET, TIME_ORIGIN, geocent_time
from .distance_marginalization import QuadratureDistanceMarginalization
from .grid import FrequencyGrid
from .waveform_generator import source_frequency_array
from .interferometer import TIME_TO_MERGER_KEY
from .injection import complex_gaussian
from .motion import resolve_center

# samples of the coarse scan for the fiducial's cut-off (_fiducial_maximum_frequency)
FIDUCIAL_CUTOFF_SCAN = 2 ** 14
# a fiducial mode's drop-off (_fiducial_maximum_frequency): the last frequency where its
# amplitude is at least this fraction of its maximum over the octave below (a taper or a
# ringdown); a bin edge there, the mode's ratio zero above it. 0.1 would catch the
# fall of mlgw_bns' (2,1) and (3,1) modes in a BNS's band
FIDUCIAL_DROP_OFF = 1e-2
# check_fiducial_bins: a bin whose fiducial at an edge is below this fraction of its
# largest value at the bin's edges and centre fails (the ratio h / h0 is then not linear
# in the bin, and blows up for a template which does not fall off with it)
FIDUCIAL_BIN_FALL = 1e-2
# summary_data_quadrature: Gauss-Legendre nodes per radian of the integrands'
# largest phase span in a bin (about 1/2 resolves it), at least the minimum;
# a bin is integrated so only with this many times fewer nodes than samples
QUADRATURE_NODES_PER_RADIAN = 1.0
QUADRATURE_MIN_NODES = 48
QUADRATURE_MIN_GAIN = 4
# the spread of the modes' times to merger over a bin, times the safety, plus
# the margin (s): the signal's differs from the fiducial's
QUADRATURE_TIME_SAFETY = 1.25
QUADRATURE_TIME_MARGIN = 0.5


QUADRATURE_MIN_PIECE_NODES = 8
QUADRATURE_ORDER = 64
#: G Msun / c^3 (s)
_SUN_SECONDS = 4.925490947641267e-06


def _chirp_mass(parameters):
    """The (detector-frame) chirp mass of converted parameters (Msun)."""
    if "chirp_mass" in parameters:
        return float(parameters["chirp_mass"])
    m1, m2 = float(parameters["mass_1"]), float(parameters["mass_2"])
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def _newtonian_time_to_merger(chirp_mass, frequencies):
    """The (2,2)'s 0PN time to merger (s) at ``frequencies`` (Hz)."""
    return 5 / 256 * (chirp_mass * _SUN_SECONDS) ** (-5 / 3) * (
        np.pi * np.asarray(frequencies, dtype=float)) ** (-8 / 3)


@lru_cache(maxsize=None)
def _gauss_legendre(n):
    return np.polynomial.legendre.leggauss(n)


def _split_breaks(lo, hi, n, knots):
    """The pieces of [lo, hi] for about ``n`` nodes: split at the ``knots``
    inside it and into enough equal parts for at most
    ``QUADRATURE_ORDER`` nodes a piece."""
    parts = np.linspace(lo, hi, -(-n // QUADRATURE_ORDER) + 1)
    return np.union1d(parts, knots[(knots > lo) & (knots < hi)])


def _split_count(lo, hi, n, knots):
    """The number of nodes of ``_split_rule(lo, hi, n, knots)``."""
    breaks = _split_breaks(lo, hi, n, knots)
    return int(np.sum(np.maximum(QUADRATURE_MIN_PIECE_NODES,
                                 np.ceil(n * np.diff(breaks) / (hi - lo)))))


def _split_rule(lo, hi, n, knots):
    """Composite Gauss-Legendre nodes and weights on [lo, hi]: about ``n``
    nodes, shared by length between the pieces of :func:`_split_breaks`
    (smooth, as the PSD's interpolation is between its knots), at least
    ``QUADRATURE_MIN_PIECE_NODES`` and at most ``QUADRATURE_ORDER`` each."""
    breaks = _split_breaks(lo, hi, n, knots)
    x, w = [], []
    for a, b in zip(breaks[:-1], breaks[1:]):
        m = max(QUADRATURE_MIN_PIECE_NODES, int(np.ceil(n * (b - a) / (hi - lo))))
        t, v = _gauss_legendre(m)
        x.append((a + b) / 2 + (b - a) / 2 * t)
        w.append((b - a) / 2 * v)
    return np.concatenate(x), np.concatenate(w)

# bilby >= 2.8 passes ``parameters`` explicitly through log_likelihood_ratio
# and calculate_snrs, and warns (FutureWarning) on every read of the
# deprecated ``likelihood.parameters`` state. Older bilby only has the state.
_PARAMETERS_AS_ARGUMENT = "parameters" in inspect.signature(
    GravitationalWaveTransient.log_likelihood_ratio).parameters


def _resolve_parameters(likelihood, parameters):
    """Use the explicitly passed ``parameters``; fall back to the legacy
    ``likelihood.parameters`` state only when none were given (bilby < 2.8
    callers)."""
    if parameters is None:
        return likelihood.parameters
    return parameters


def _select_frequencies(polarizations, index):
    """The polarisation dict (``{"plus", "cross", ...}`` or per mode
    ``{mode_key: {"plus", "cross", ...}}``) at the frequencies ``index``,
    keeping every per-frequency entry, such as the waveform's own
    ``"time_to_merger"``."""
    return {key: (_select_frequencies(value, index) if isinstance(value, dict)
                  else value[index])
            for key, value in polarizations.items()}


def _log_likelihood_ratio_at(likelihood, parameters):
    """Evaluate ``likelihood.log_likelihood_ratio`` at ``parameters``
    without touching the deprecated parameter state when bilby supports it."""
    if _PARAMETERS_AS_ARGUMENT:
        return likelihood.log_likelihood_ratio(parameters=dict(parameters))
    likelihood.parameters.update(parameters)
    return likelihood.log_likelihood_ratio()

__author__ = [
    "Pratyusava Baral <pbaral@uwm.edu>",
    "Soichiro Morisaki",
    "Ish Gupta",
]

_DEFAULT_GAMMA = np.array([-5 / 3, -2 / 3, 1, 5 / 3, 7 / 3])

#: the |m| of the modes in the bilby-x-g fork's injections (its
#: lal_binary_black_hole_individual_modes, keyed by |m| in 2, 3, 4)
LEGACY_INJECTION_M = (2, 3, 4)


#: The parameters the detector-independent part of the response depends on
#: (sky position, time, polarisation, the time-to-coalescence masses and spins,
#: and the propagation model's parameters).
_SHARED_RESPONSE_KEYS = (
    "ra", "dec", "geocent_time", TIME_ORIGIN, TIME_OFFSET, "psi", "mass_1", "mass_2",
    "chi_1", "chi_2", "vG", "a", "A", "luminosity_distance", "H0")


def _clear_waveform_cache(waveform_generator):
    """Forget the generator's last waveform: bilby's cache is keyed by the
    parameters alone, so after a change of its waveform arguments (bin edges,
    return_twist) it would return the waveform made with the old ones."""
    if hasattr(waveform_generator, "_cache"):
        waveform_generator._cache = dict(parameters=None, waveform=None, model=None)


def _mode_amplitude(polarizations):
    return np.sqrt(np.abs(polarizations["plus"]) ** 2 + np.abs(polarizations["cross"]) ** 2)


def fiducial_drop_off_index(frequencies, amplitude, fraction=None):
    """The last index (up to the last non-zero sample) where ``amplitude`` is at
    least ``fraction`` (default ``FIDUCIAL_DROP_OFF``) of its maximum over the octave
    below: where a taper or a ringdown has not yet brought it down; ``None`` if
    it is zero throughout. ``frequencies`` increasing."""
    fraction = FIDUCIAL_DROP_OFF if fraction is None else fraction
    nonzero = np.flatnonzero(amplitude)
    if not len(nonzero):
        return None
    octave = np.searchsorted(frequencies, np.asarray(frequencies) / 2)
    for i in range(nonzero[-1], -1, -1):
        if amplitude[i] > 0 and amplitude[i] >= fraction * amplitude[octave[i]:i + 1].max():
            return i
    return int(nonzero[-1])


def split_scheme_coefficients(ratio, slow, bin_widths):
    """The per-bin coefficients of scheme 1 of Leslie, Dai & Pratten 2021
    (arXiv:2109.09872): ``ratio`` and ``slow`` given at the bin edges (last
    axis) are each linearised in every bin, as ``r0 + r1 (f - f_c)`` and
    ``c0 + c1 (f - f_c)``, and their product is kept to first order,
    ``r0 c0 + (r0 c1 + r1 c0) (f - f_c)``. Returns its two coefficients, which
    take the place of the ratio's in the summary-data sums. Works on numpy
    and JAX arrays."""
    r0 = 0.5 * (ratio[..., 1:] + ratio[..., :-1])
    r1 = (ratio[..., 1:] - ratio[..., :-1]) / bin_widths
    c0 = 0.5 * (slow[..., 1:] + slow[..., :-1])
    c1 = (slow[..., 1:] - slow[..., :-1]) / bin_widths
    return r0 * c0, r0 * c1 + r1 * c0


def relative_binning_bin_freqs(frequency_array, minimum_frequency, maximum_frequency,
                                chi=1, epsilon=0.5, gamma=None):
    """Relative-binning frequency bin edges (Zackay et al. 2018, arXiv:1806.08792).

    A pure function of the candidate frequency grid and the search band --
    no waveform generator, interferometer or likelihood needed.
    ``d_phi`` below is a closed-form function of frequency (evaluated
    pointwise at each ``frequency_array`` entry, not an integral or
    cumulative sum over it), so ``frequency_array`` only has to be dense
    enough to place the returned bin edges accurately; it need not be a
    real data segment's true (uniform-``df``) frequency resolution -- e.g. a
    log-spaced grid works fine for exploring how ``epsilon``/``chi`` affect
    the bin count and placement.

    Returns
    -------
    bin_freqs: ndarray
        The bin-edge frequencies (``len(bin_freqs) - 1`` bins).
    """
    if gamma is None:
        gamma = _DEFAULT_GAMMA
    gamma = gamma[:, np.newaxis]

    frequency_array_useful = frequency_array[
        (frequency_array >= minimum_frequency)
        & (frequency_array <= maximum_frequency)
    ]

    d_alpha = chi * 2 * np.pi / np.abs(
        (minimum_frequency ** gamma) * np.heaviside(-gamma, 1)
        - (maximum_frequency ** gamma) * np.heaviside(gamma, 1)
    )
    d_phi = np.sum(
        np.sign(gamma) * d_alpha * frequency_array_useful ** gamma,
        axis=0
    )
    d_phi_from_start = d_phi - d_phi[0]
    number_of_bins = int(d_phi_from_start[-1] // epsilon)

    bin_edges = np.linspace(0, d_phi_from_start[-1], num=number_of_bins + 1)
    bin_indices = np.searchsorted(d_phi_from_start, bin_edges)
    unique_bin_indices = np.unique(bin_indices)

    return frequency_array_useful[unique_bin_indices]


def relative_binning_bin_freqs_on_grid(grid, minimum_frequency, maximum_frequency,
                                       chi=1, epsilon=0.5, gamma=None, chunk_size=2 ** 20):
    """:func:`relative_binning_bin_freqs` on the data's frequency grid
    (a :class:`~bilby_xG.grid.FrequencyGrid`), identically, a chunk of
    ``chunk_size`` frequencies at a time: d_phi increases with frequency, so
    each bin edge is placed within the chunk where d_phi passes it."""
    if gamma is None:
        gamma = _DEFAULT_GAMMA
    gamma = gamma[:, np.newaxis]
    start, stop = grid.band(minimum_frequency, maximum_frequency)
    d_alpha = chi * 2 * np.pi / np.abs(
        (minimum_frequency ** gamma) * np.heaviside(-gamma, 1)
        - (maximum_frequency ** gamma) * np.heaviside(gamma, 1)
    )

    def d_phi(frequencies):
        return np.sum(np.sign(gamma) * d_alpha * frequencies ** gamma, axis=0)

    first = d_phi(grid.frequencies(start, start + 1))[0]
    total = d_phi(grid.frequencies(stop - 1, stop))[0] - first
    number_of_bins = int(total // epsilon)
    bin_edges = np.linspace(0, total, num=number_of_bins + 1)
    bin_indices = np.full(len(bin_edges), stop - start - 1)
    resolved = 0
    for a, b in grid.chunks(start, stop, chunk_size):
        d_phi_from_start = d_phi(grid.frequencies(a, b)) - first
        # the edges at or below this chunk's last d_phi (and above the
        # previous chunk's) are first reached in this chunk
        upto = int(np.searchsorted(bin_edges, d_phi_from_start[-1], side="right"))
        if upto > resolved:
            bin_indices[resolved:upto] = a - start + np.searchsorted(
                d_phi_from_start, bin_edges[resolved:upto])
            resolved = upto
        if resolved == len(bin_edges):
            break
    return grid.at(start + np.unique(bin_indices))


class _TimeOffset:
    """Accepts the coalescence time as ``geocent_time_offset`` from a fixed
    ``time_origin`` (a fixed parameter), which keeps the phase of
    the response exact (see :func:`bilby_xG.conversion.time_after`), as
    well as ``geocent_time``. The offset needs the sky frame, the geocentre
    time (a :class:`~bilby_xG.motion.Center` included) and no time
    marginalisation."""

    def get_sky_frame_parameters(self, parameters=None):
        parameters = _resolve_parameters(self, parameters)
        if TIME_OFFSET not in parameters:
            return super().get_sky_frame_parameters(parameters=parameters)
        if (self.reference_frame != "sky" or "geocent" not in self.time_reference
                or self.time_marginalization):
            raise NotImplementedError(
                f"{TIME_OFFSET} needs reference_frame='sky', the geocentre time "
                "reference and no time marginalisation")
        return dict(ra=parameters["ra"], dec=parameters["dec"],
                    geocent_time=geocent_time(parameters))


class GravitationalWaveTransientNextGeneration(
        _TimeOffset, QuadratureDistanceMarginalization, GravitationalWaveTransient):
    """Transient likelihood using the frequency-dependent antenna response.

    Identical to :class:`bilby.gw.likelihood.GravitationalWaveTransient` except
    that the waveform is projected onto each detector through the
    frequency-dependent, finite-size, Earth-rotation-aware antenna response
    required for next-generation detectors (Cosmic Explorer / Einstein
    Telescope). The beyond-GR propagation model (general relativity, speed of
    gravity, or modified dispersion) is selected automatically from the sampled
    parameters by the interferometer response method.

    Parameters
    ==========
    interferometers, waveform_generator, time_marginalization,
    distance_marginalization, phase_marginalization, calibration_marginalization,
    priors, distance_marginalization_lookup_table, calibration_lookup_table,
    number_of_response_curves, starting_index, jitter_time, reference_frame,
    time_reference:
        As in :class:`bilby.gw.likelihood.GravitationalWaveTransient`.
    earth_rotation_beam_patterns: bool, optional
        Include the Earth-rotation modulation of the beam patterns. Default True.
    earth_rotation_time_delay: bool, optional
        Include the Earth-rotation modulation of the propagation time delay.
        Default True.
    finite_size: bool, optional
        Include finite-size detector effects. Default True.
    orbital_motion: bool, optional
        Include the Earth's orbit in the motion of the detectors (masses are
        then in the Solar-System-barycentre frame, see
        :mod:`bilby_xG.motion`). Default True.
    center: str, array_like or bilby_xG.motion.Center, optional
        The point the time parameter refers to: ``"geocenter"`` (default),
        an interferometer name, a fixed barycentric position or a
        :class:`~bilby_xG.motion.Center` (e.g. an SNR-weighted average of
        the detectors). See :func:`bilby_xG.motion.resolve_center`.
    """

    # Fallbacks for instances pickled before the detector motion was added:
    # their data were built without the orbital motion, about the geocentre.
    orbital_motion = False
    center = None

    def __init__(self, interferometers, waveform_generator, time_marginalization=False,
                 distance_marginalization=False, phase_marginalization=False,
                 calibration_marginalization=False, priors=None,
                 distance_marginalization_lookup_table=None, calibration_lookup_table=None,
                 number_of_response_curves=1000, starting_index=0, jitter_time=True,
                 reference_frame="sky", time_reference="geocenter",
                 earth_rotation_beam_patterns=True, earth_rotation_time_delay=True,
                 finite_size=True, orbital_motion=True, center=None):

        super().__init__(
            interferometers, waveform_generator, time_marginalization,
            distance_marginalization, phase_marginalization,
            calibration_marginalization, priors,
            distance_marginalization_lookup_table, calibration_lookup_table,
            number_of_response_curves, starting_index, jitter_time, reference_frame,
            time_reference)

        self.earth_rotation_beam_patterns = earth_rotation_beam_patterns
        self.earth_rotation_time_delay = earth_rotation_time_delay
        self.finite_size = finite_size
        self.orbital_motion = orbital_motion
        self.center = resolve_center(center, interferometers)

    def _compute_full_waveform(self, signal_polarizations, interferometer, parameters=None):
        """Project the waveform onto the frequency-dependent detector response.

        Parameters
        ==========
        signal_polarizations: dict
            Waveform evaluated at ``interferometer.frequency_array``. Either a
            ``{"plus", "cross"}`` dict or a per-mode nested dict.
        interferometer: bilby.gw.detector.Interferometer
            Interferometer to compute the response with respect to.
        parameters: dict, optional
            Parameters to project with; current bilby core's
            GravitationalWaveTransient.calculate_snrs passes this explicitly
            (its own ``_compute_full_waveform`` takes the same kwarg). Falls
            back to ``self.parameters`` when not given, as before.
        """
        frequencies = interferometer.frequency_array
        idxs_above_minimum_frequency = frequencies > \
            (interferometer.minimum_frequency - (frequencies[1] - frequencies[0]))
        freqs = frequencies[idxs_above_minimum_frequency]
        waveform_polarizations_red = _select_frequencies(
            signal_polarizations, idxs_above_minimum_frequency)
        h = np.zeros_like(frequencies, dtype=complex)
        parameters = _resolve_parameters(self, parameters)
        parameters, _ = self.waveform_generator.parameter_conversion(parameters)
        h[idxs_above_minimum_frequency] = \
            interferometer.get_detector_response_for_frequency_dependent_antenna_response(
                waveform_polarizations=waveform_polarizations_red,
                parameters=parameters,
                start_time=interferometer.strain_data.start_time,
                frequencies=freqs,
                earth_rotation_time_delay=self.earth_rotation_time_delay,
                earth_rotation_beam_patterns=self.earth_rotation_beam_patterns,
                finite_size=self.finite_size,
                orbital_motion=self.orbital_motion,
                center=self.center)

        return h


class MBGravitationalWaveTransientNextGeneration(
        _TimeOffset, QuadratureDistanceMarginalization, MBGravitationalWaveTransient):
    """Multi-banded likelihood with a frequency-dependent antenna response.

    Combines the multi-banding of S. Morisaki (2021), arXiv:2104.07813 with the
    frequency-dependent, finite-size antenna response for next-generation
    detectors. All multi-banding arguments are as in
    :class:`bilby.gw.likelihood.MBGravitationalWaveTransient`; the additional
    arguments below control the response.

    Parameters
    ==========
    earth_rotation_beam_patterns: bool, optional
        Apply the Earth-rotation modulation to the beam patterns. Default True.
    earth_rotation_time_delay: bool, optional
        Apply the Earth-rotation modulation to the propagation delay. Default True.
    finite_size: bool, optional
        Apply finite-size detector effects. Default True.
    orbital_motion: bool, optional
        Include the Earth's orbit in the motion of the detectors (see
        :mod:`bilby_xG.motion`). Default True.
    center: str, array_like or bilby_xG.motion.Center, optional
        The point the time parameter refers to, see
        :func:`bilby_xG.motion.resolve_center`. Default the geocentre.
    response_update: float, optional
        Time interval for updating the detector response. **Not implemented** in
        this release: only the default (``None``, update at every evaluation) is
        supported. Passing a value raises :class:`NotImplementedError`.
    """

    # Fallbacks for instances pickled before the detector motion was added:
    # their data were built without the orbital motion, about the geocentre.
    orbital_motion = False
    center = None

    def __init__(
        self, interferometers, waveform_generator, reference_chirp_mass, highest_mode=2,
        linear_interpolation=True, accuracy_factor=5, time_offset=None, delta_f_end=None,
        maximum_banding_frequency=None, minimum_banding_duration=0.,
        distance_marginalization=False, phase_marginalization=False, priors=None,
        distance_marginalization_lookup_table=None, reference_frame="sky",
        time_reference="geocenter", earth_rotation_beam_patterns=True,
        earth_rotation_time_delay=True, finite_size=True, response_update=None,
        orbital_motion=True, center=None
    ):
        super().__init__(
            interferometers=interferometers, waveform_generator=waveform_generator,
            reference_chirp_mass=reference_chirp_mass, highest_mode=highest_mode,
            linear_interpolation=linear_interpolation, accuracy_factor=accuracy_factor,
            time_offset=time_offset, delta_f_end=delta_f_end,
            maximum_banding_frequency=maximum_banding_frequency,
            minimum_banding_duration=minimum_banding_duration,
            distance_marginalization=distance_marginalization,
            phase_marginalization=phase_marginalization,
            priors=priors,
            distance_marginalization_lookup_table=distance_marginalization_lookup_table,
            reference_frame=reference_frame, time_reference=time_reference
        )
        self.earth_rotation_beam_patterns = earth_rotation_beam_patterns
        self.earth_rotation_time_delay = earth_rotation_time_delay
        self.finite_size = finite_size
        self.orbital_motion = orbital_motion
        self.center = resolve_center(center, interferometers)
        if response_update is not None:
            raise NotImplementedError(
                "response_update is not supported; the detector response is "
                "updated at every waveform evaluation (response_update=None)."
            )
        self.response_update = response_update

    def calculate_snrs(self, waveform_polarizations, interferometer, parameters=None):
        """Compute the SNRs for multi-banding with the frequency-dependent response.

        Parameters
        ==========
        waveform_polarizations: dict
            Waveform at the banded frequency points (plus/cross or per-mode).
        interferometer: bilby.gw.detector.Interferometer

        Returns
        =======
        snrs: named tuple of SNRs
        """
        parameters = _resolve_parameters(self, parameters)
        converted_parameters, _ = self.waveform_generator.parameter_conversion(parameters)
        waveform_polarizations_red = _select_frequencies(
            waveform_polarizations, self.unique_to_original_frequencies)
        h = interferometer.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations=waveform_polarizations_red,
            parameters=converted_parameters,
            start_time=interferometer.strain_data.start_time,
            frequencies=self.banded_frequency_points,
            earth_rotation_time_delay=self.earth_rotation_time_delay,
            earth_rotation_beam_patterns=self.earth_rotation_beam_patterns,
            finite_size=self.finite_size,
            orbital_motion=self.orbital_motion,
            center=self.center)

        d_inner_h = np.dot(h, self.linear_coeffs[interferometer.name])

        if self.linear_interpolation:
            optimal_snr_squared = np.vdot(
                np.real(h * np.conjugate(h)), self.quadratic_coeffs[interferometer.name])
        else:
            optimal_snr_squared = 0.
            for b in range(len(self.fb_dfb) - 1):
                Ks, Ke = self.Ks_Ke[b]
                start_idx, end_idx = self.start_end_idxs[b]
                Mb = self.Mbs[b]
                if b == 0:
                    optimal_snr_squared += (4. / self.interferometers.duration) * np.vdot(
                        np.real(h[start_idx:end_idx + 1] * np.conjugate(h[start_idx:end_idx + 1])),
                        interferometer.frequency_mask[Ks:Ke + 1] * self.windows[start_idx:end_idx + 1]
                        / interferometer.power_spectral_density_array[Ks:Ke + 1])
                else:
                    self.wths[interferometer.name][b][Ks:Ke + 1] = \
                        self.square_root_windows[start_idx:end_idx + 1] * h[start_idx:end_idx + 1]
                    self.hbcs[interferometer.name][b][-Mb:] = np.fft.irfft(self.wths[interferometer.name][b])
                    thbc = np.fft.rfft(self.hbcs[interferometer.name][b])
                    optimal_snr_squared += (4. / self.Tbhats[b]) * np.vdot(
                        np.real(thbc * np.conjugate(thbc)), self.Ibcs[interferometer.name][b])

        complex_matched_filter_snr = d_inner_h / (optimal_snr_squared ** 0.5)

        return self._CalculatedSNRs(
            d_inner_h=d_inner_h, optimal_snr_squared=optimal_snr_squared,
            complex_matched_filter_snr=complex_matched_filter_snr,
            d_inner_h_array=None,
            optimal_snr_squared_array=None)


class RelativeBinningGravitationalWaveTransientNextGeneration(
        _TimeOffset, QuadratureDistanceMarginalization, RelativeBinningGravitationalWaveTransient):
    """A gravitational-wave transient likelihood object capaple of handling
    frequency-dependent antenna responses which uses the relative
    binning procedure to calculate a fast likelihood. See Zackay et al.
    arXiv1806.08792

    Parameters
    ----------
    interferometers: list, bilby.gw.detector.InterferometerList
        A list of `bilby.detector.Interferometer` instances - contains the
        detector data and power spectral densities
    waveform_generator: `bilby.waveform_generator.WaveformGenerator`
        An object which computes the frequency-domain strain of the signal,
        given some set of parameters
    fiducial_parameters: dict, optional
        A starting guess for initial parameters of the event for finding the
        maximum likelihood (fiducial) waveform. These should be specified in
        the same parameter basis as the one that sampling is carried out in.
        For example, if sampling in `mass_1` and `mass_2`, the fiducial
        parameters should also be provided in `mass_1` and `mass_2.`
    parameter_bounds: dict, optional
        Dictionary of bounds (lists) for the initial parameters when finding
        the initial maximum likelihood (fiducial) waveform.
    distance_marginalization: bool, optional
        If true, marginalize over distance in the likelihood.
        This uses a look up table calculated at run time.
        The distance prior is set to be a delta function at the minimum
        distance allowed in the prior being marginalised over.
    time_marginalization: bool, optional
        If true, marginalize over time in the likelihood.
        This uses a FFT to calculate the likelihood over a regularly spaced
        grid.
        In order to cover the whole space the prior is set to be uniform over
        the spacing of the array of times.
        If using time marginalisation and jitter_time is True a "jitter"
        parameter is added to the prior which modifies the position of the
        grid of times.
    phase_marginalization: bool, optional
        If true, marginalize over phase in the likelihood.
        This is done analytically using a Bessel function.
        The phase prior is set to be a delta function at phase=0.
    priors: dict, optional
        If given, used in the distance and phase marginalization.
    distance_marginalization_lookup_table: (dict, str), optional
        If a dict, dictionary containing the lookup_table, distance_array,
        (distance) prior_array, and reference_distance used to construct
        the table.
        If a string the name of a file containing these quantities.
        The lookup table is stored after construction in either the
        provided string or a default location:
        '.distance_marginalization_lookup_dmin{}_dmax{}_n{}.npz'
    jitter_time: bool, optional
        Whether to introduce a `time_jitter` parameter. This avoids either
        missing the likelihood peak, or introducing biases in the
        reconstructed time posterior due to an insufficient sampling frequency.
        Default is False, however using this parameter is strongly encouraged.
    reference_frame: (str, bilby.gw.detector.InterferometerList, list), optional
        Definition of the reference frame for the sky location.
        - "sky": sample in RA/dec, this is the default
        - e.g., "H1L1", ["H1", "L1"], InterferometerList(["H1", "L1"]):
          sample in azimuth and zenith, `azimuth` and `zenith` defined in the
          frame where the z-axis is aligned the the vector connecting H1
          and L1.
    time_reference: str, optional
        Name of the reference for the sampled time parameter.
        - "geocent"/"geocenter": sample in the time at the Earth's center,
            this is the default
        - e.g., "H1": sample in the time of arrival at H1
    chi: float, optional
        Tunable parameter which limits the perturbation of alpha when setting
        up the bin range. See https://arxiv.org/abs/1806.08792.
    epsilon: float, optional
        Tunable parameter which limits the differential phase change in each
        bin when setting up the bin range. See https://arxiv.org/abs/1806.08792.
    earth_rotation_beam_patterns: bool, optional
        If true, the beam patterns are rotated with the Earth. Default is True.
    earth_rotation_time_delay: bool, optional
        If true, the time delay is rotated with the Earth. Default is True.
    finite_size: bool, optional
        If true, the finite size effect is included. Default is True.
    orbital_motion: bool, optional
        If true, the Earth's orbit is included in the motion of the detectors
        (see :mod:`bilby_xG.motion`). Default is True.
    center: str, array_like or bilby_xG.motion.Center, optional
        The point the time parameter refers to, see
        :func:`bilby_xG.motion.resolve_center`. Default the geocentre.

    Returns
    -------
    Likelihood: `bilby.core.likelihood.Likelihood`
        A likelihood object, able to compute the likelihood of the data given
        some model parameters.

    Notes
    -----
    The relative binning likelihood does not currently support calibration marginalization.
    """

    # Fallbacks for instances pickled before the detector motion was added:
    # their data were built without the orbital motion, about the geocentre.
    orbital_motion = False
    center = None

    def __init__(
            self, interferometers,
            waveform_generator,
            fiducial_parameters=None,
            parameter_bounds=None,
            maximization_kwargs=None,
            update_fiducial_parameters=False,
            distance_marginalization=False,
            time_marginalization=False,
            phase_marginalization=False,
            priors=None,
            distance_marginalization_lookup_table=None,
            jitter_time=True,
            reference_frame="sky",
            time_reference="geocenter",
            chi=1,
            epsilon=0.5,
            earth_rotation_beam_patterns=True,
            earth_rotation_time_delay=True,
            finite_size=True,
            orbital_motion=True,
            center=None):

        self.earth_rotation_beam_patterns = earth_rotation_beam_patterns
        self.earth_rotation_time_delay = earth_rotation_time_delay
        self.finite_size = finite_size
        self.orbital_motion = orbital_motion
        self.center = resolve_center(center, interferometers)

        super(RelativeBinningGravitationalWaveTransientNextGeneration, self).__init__(
            interferometers=interferometers,
            waveform_generator=waveform_generator,
            fiducial_parameters=fiducial_parameters,
            parameter_bounds=parameter_bounds,
            maximization_kwargs=maximization_kwargs,
            update_fiducial_parameters=update_fiducial_parameters,
            distance_marginalization=distance_marginalization,
            time_marginalization=time_marginalization,
            phase_marginalization=phase_marginalization,
            priors=priors,
            distance_marginalization_lookup_table=distance_marginalization_lookup_table,
            jitter_time=jitter_time,
            reference_frame=reference_frame,
            time_reference=time_reference,
            chi=chi,
            epsilon=epsilon)

    def set_fiducial_waveforms(self, parameters):
        parameters = parameters.copy()
        parameters["fiducial"] = 1
        parameters.update(self.get_sky_frame_parameters(parameters=parameters))
        self.fiducial_polarizations = self.waveform_generator.frequency_domain_strain(parameters)
        maximum_nonzero_index = np.where(self.fiducial_polarizations["plus"] != 0j)[0][-1]
        logger.debug(f"Maximum Nonzero Index is {maximum_nonzero_index}")
        maximum_nonzero_frequency = self.waveform_generator.frequency_array[maximum_nonzero_index]
        logger.debug(f"Maximum Nonzero Frequency is {maximum_nonzero_frequency}")
        self.maximum_frequency = maximum_nonzero_frequency

        if self.fiducial_polarizations is None:
            raise ValueError(f"Cannot compute fiducial waveforms for {parameters}")

        for interferometer in self.interferometers:
            logger.debug(f"Maximum Frequency is {interferometer.maximum_frequency}")
            converted_parameters, _ = self.waveform_generator.parameter_conversion(parameters)

            frequencies = interferometer.frequency_array
            idxs_above_minimum_frequency = frequencies > \
                (interferometer.minimum_frequency - (frequencies[1] - frequencies[0]))
            freqs = frequencies[idxs_above_minimum_frequency]

            waveform_polarizations_reduced = _select_frequencies(
                self.fiducial_polarizations, idxs_above_minimum_frequency)

            wf = np.zeros_like(interferometer.frequency_array, dtype=complex)
            wf[idxs_above_minimum_frequency] = \
                interferometer.get_detector_response_for_frequency_dependent_antenna_response(
                waveform_polarizations=waveform_polarizations_reduced,
                parameters=converted_parameters,
                start_time=interferometer.strain_data.start_time,
                frequencies=freqs,
                earth_rotation_time_delay=self.earth_rotation_time_delay,
                earth_rotation_beam_patterns=self.earth_rotation_beam_patterns,
                finite_size=self.finite_size,
                orbital_motion=self.orbital_motion,
                center=self.center)

            wf[frequencies > self.maximum_frequency] = 0
            self.per_detector_fiducial_waveforms[interferometer.name] = wf

    def compute_waveform_ratio_per_interferometer(self, waveform_polarizations, interferometer, parameters=None):
        name = interferometer.name
        parameters = _resolve_parameters(self, parameters)
        converted_parameters, _ = self.waveform_generator.parameter_conversion(parameters)
        strain = interferometer.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations=waveform_polarizations,
            parameters=converted_parameters,
            start_time=interferometer.strain_data.start_time,
            frequencies=self.bin_freqs,
            earth_rotation_time_delay=self.earth_rotation_time_delay,
            earth_rotation_beam_patterns=self.earth_rotation_beam_patterns,
            finite_size=self.finite_size,
            orbital_motion=self.orbital_motion,
            center=self.center)

        reference_strain = self.per_detector_fiducial_waveform_points[name]
        waveform_ratio = strain / reference_strain
        r0 = (waveform_ratio[1:] + waveform_ratio[:-1]) / 2
        r1 = (waveform_ratio[1:] - waveform_ratio[:-1]) / self.bin_widths

        return [r0, r1]


class RelativeBinningGravitationalWaveTransientNextGenerationModebyMode(
        _TimeOffset, QuadratureDistanceMarginalization, GravitationalWaveTransient):
    """
    This modifies code written by Ish Gupta and others to implement the
    relative binning likelihood for the HM precessing model.
    """

    """A gravitational-wave transient likelihood object which uses the relative
    binning procedure to calculate a fast likelihood. See Zackay et al.
    arXiv1806.08792

    Parameters
    ----------
    interferometers: list, bilby.gw.detector.InterferometerList
        A list of `bilby.detector.Interferometer` instances - contains the
        detector data and power spectral densities
    waveform_generator: `bilby.waveform_generator.WaveformGenerator`
        An object which computes the frequency-domain strain of the signal,
        given some set of parameters
    fiducial_parameters: dict, optional
        A starting guess for initial parameters of the event for finding the
        maximum likelihood (fiducial) waveform. These should be specified in
        the same parameter basis as the one that sampling is carried out in.
        For example, if sampling in `mass_1` and `mass_2`, the fiducial
        parameters should also be provided in `mass_1` and `mass_2.`
    parameter_bounds: dict, optional
        Dictionary of bounds (lists) for the initial parameters when finding
        the initial maximum likelihood (fiducial) waveform.
    distance_marginalization: bool, optional
        If true, marginalize over distance in the likelihood.
        This uses a look up table calculated at run time.
        The distance prior is set to be a delta function at the minimum
        distance allowed in the prior being marginalised over.
    time_marginalization: bool, optional
        If true, marginalize over time in the likelihood.
        This uses a FFT to calculate the likelihood over a regularly spaced
        grid.
        In order to cover the whole space the prior is set to be uniform over
        the spacing of the array of times.
        If using time marginalisation and jitter_time is True a "jitter"
        parameter is added to the prior which modifies the position of the
        grid of times.
    phase_marginalization: bool, optional
        If true, marginalize over phase in the likelihood.
        This is done analytically using a Bessel function.
        The phase prior is set to be a delta function at phase=0.
    priors: dict, optional
        If given, used in the distance and phase marginalization.
    distance_marginalization_lookup_table: (dict, str), optional
        If a dict, dictionary containing the lookup_table, distance_array,
        (distance) prior_array, and reference_distance used to construct
        the table.
        If a string the name of a file containing these quantities.
        The lookup table is stored after construction in either the
        provided string or a default location:
        '.distance_marginalization_lookup_dmin{}_dmax{}_n{}.npz'
    jitter_time: bool, optional
        Whether to introduce a `time_jitter` parameter. This avoids either
        missing the likelihood peak, or introducing biases in the
        reconstructed time posterior due to an insufficient sampling frequency.
        Default is False, however using this parameter is strongly encouraged.
    reference_frame: (str, bilby.gw.detector.InterferometerList, list), optional
        Definition of the reference frame for the sky location.
        - "sky": sample in RA/dec, this is the default
        - e.g., "H1L1", ["H1", "L1"], InterferometerList(["H1", "L1"]):
          sample in azimuth and zenith, `azimuth` and `zenith` defined in the
          frame where the z-axis is aligned the the vector connecting H1
          and L1.
    time_reference: str, optional
        Name of the reference for the sampled time parameter.
        - "geocent"/"geocenter": sample in the time at the Earth's center,
          this is the default
        - e.g., "H1": sample in the time of arrival at H1
    chi: float, optional
        Tunable parameter which limits the perturbation of alpha when setting
        up the bin range. See https://arxiv.org/abs/1806.08792.
    epsilon: float, optional
        Tunable parameter which limits the differential phase change in each
        bin when setting up the bin range. See https://arxiv.org/abs/1806.08792.
    bin_freqs: array_like, optional
        Precomputed bin-edge frequencies, e.g. from
        :func:`bilby_xG.bin_selection.select_relative_binning_bins`. They are
        snapped to the data's frequency grid and clipped to the band, whose
        edges are always included. Takes precedence over
        ``chi``/``epsilon``.
    injection: bilby_xG.injection.SummaryDataInjection, optional
        Simulated data: the summary data are built from this injection's
        signal and a Gaussian-noise draw (or zero noise), and the
        interferometers get the data grid but no strain. Without it the
        summary data come from the interferometers' strain.
    precessing_scheme: str, optional
        How the modes of a precessing source (keyed by co-precessing
        multipole, see
        :func:`bilby_xG.source.mlgw_bns_precessing_individual_modes`) are
        linearised in each bin, in the terms of Leslie, Dai & Pratten 2021
        (arXiv:2109.09872). ``"ratio"`` (the default, their scheme 2, the
        only one for other sources): the ratio of each mode's detector
        response to the fiducial's. ``"split"`` (their scheme 1): the
        response of each mode is ``fast * slow`` (see ``split`` in
        :meth:`~bilby_xG.interferometer.Interferometer.get_detector_response_for_frequency_dependent_antenna_response`);
        the ratio of ``fast`` to the fiducial's and ``slow`` itself are
        linearised separately, the summary data are those of the fiducial
        ``fast``, and their product is kept to first order in the
        frequency offset from the bin centre. Its reference does not vanish
        where the fiducial's twist and beam patterns do. The bins are
        chosen with scheme 2 either way.
    second_order: bool, optional
        Keep the r1 r1^* term of <h|h> (summary data b2), so that <h|h> is
        the exact norm of the reconstructed waveform h0 (r0 + r1 (f - f_c)),
        never negative, and ln L never exceeds <d|d> / 2. Without it (the
        form of Zackay, Dai & Venumadhav 2018, which drops it as of second
        order in the bin width) the quadratic form is indefinite, and ln L
        can be absurdly large where a bin's ratio varies by orders of
        magnitude.
    legacy: bool, optional
        Reproduce the likelihood of the bilby-x-g fork's
        ``RelativeBinningGravitationalWaveTransientNextGenerationModebyMode``
        (Baral et al.; the BNSs_with_ETs runs), quirks included, for
        replications that must match those runs exactly:

        * the fiducial modes evaluated on the full uniform frequency grid
          (for IMRPhenomX, with LAL's multibanding), not as frequency
          sequences, and held in memory until the summary data are built;
        * the maximum frequency of the fiducial off by the index of the
          minimum frequency (the last non-zero index of the band above it,
          read as an index of the full grid), so the bins stop
          ``minimum_frequency`` short of the waveform's end;
        * the ``a1``/``b1`` summary data about the midpoint of each bin's
          first and last samples, not of its edges;
        * with ``injection``, the data of the fork's
          ``lal_binary_black_hole_individual_modes``, which keeps only the
          modes with ``|m|`` of 2, 3 or 4 (no (2, 1)): the fiducial modes at
          the injection, which must then be the fiducial parameters, in
          zero noise.

        Needs ``second_order=False`` (the fork had no b2), no time
        marginalisation and no fiducial update. Bins without ``bin_freqs``
        follow ``chi``/``epsilon`` as the fork's (it used ``epsilon=0.05``).

    Returns
    -------
    Likelihood: `bilby.core.likelihood.Likelihood`
        A likelihood object, able to compute the likelihood of the data given
        some model parameters.

    Notes
    -----
    Calibration uncertainty: an interferometer with bilby's ``CubicSpline``
    calibration model (``interferometer.calibration_model``) has its response
    multiplied by the spline's factor at the bin edges, with the node values
    as sampled parameters (:mod:`bilby_xG.calibration`); parameters without
    them are at the nominal calibration. Calibration marginalization is not
    supported.
    """

    # Fallbacks for instances pickled before the detector motion was added:
    # their data were built without the orbital motion, about the geocentre.
    orbital_motion = False
    center = None
    precessing_scheme = "ratio"
    second_order = True
    legacy = False

    def __init__(self, interferometers,
                 waveform_generator,
                 fiducial_parameters=None,
                 parameter_bounds=None,
                 maximization_kwargs=None,
                 update_fiducial_parameters=False,
                 distance_marginalization=False,
                 time_marginalization=False,
                 phase_marginalization=False,
                 priors=None,
                 distance_marginalization_lookup_table=None,
                 jitter_time=True,
                 reference_frame="sky",
                 time_reference="geocenter",
                 mode_array=[[2, 2], [3, 3], [4, 4], [2, 1], [3, 2]],  # FIXME
                 chi=1,
                 epsilon=0.5,
                 bin_freqs=None,
                 earth_rotation_time_delay=True,
                 earth_rotation_beam_patterns=True,
                 finite_size=True,
                 orbital_motion=True,
                 center=None,
                 summary_data_chunk_size=2 ** 20,
                 array_cache_dir=None,
                 injection=None,
                 summary_data_checkpoint=None,
                 summary_data_checkpoint_interval=600.0,
                 summary_data_quadrature=False,
                 precessing_scheme="ratio",
                 second_order=True,
                 legacy=False):

        if legacy:
            if second_order:
                raise ValueError("legacy needs second_order=False: the fork had no b2")
            if time_marginalization or update_fiducial_parameters:
                raise ValueError("legacy supports neither time marginalization nor "
                                 "a fiducial update")
            if precessing_scheme != "ratio":
                raise ValueError("legacy needs precessing_scheme='ratio'")
            if injection is not None:
                # the data are made of the fiducial modes
                if injection.noise:
                    raise ValueError("legacy injections are in zero noise")
                differ = sorted(
                    key for key, value in injection.parameters.items()
                    if fiducial_parameters is None or key not in fiducial_parameters
                    or not np.all(fiducial_parameters[key] == value)) + sorted(
                    name for name, value in [
                        ("earth_rotation_time_delay", earth_rotation_time_delay),
                        ("earth_rotation_beam_patterns", earth_rotation_beam_patterns),
                        ("finite_size", finite_size), ("orbital_motion", orbital_motion)]
                    if bool(value) != getattr(injection, name))
                if differ:
                    raise ValueError("legacy: the injection must be the fiducial, with this "
                                     f"likelihood's response; they differ in {differ}")
        self.legacy = legacy
        self.second_order = second_order
        if precessing_scheme not in ("ratio", "split"):
            raise ValueError(f"unknown precessing_scheme {precessing_scheme!r}")
        self.precessing_scheme = precessing_scheme
        if precessing_scheme == "split":
            # the source gives each mode's co-precessing part and twist
            waveform_generator.waveform_arguments["return_twist"] = True
            _clear_waveform_cache(waveform_generator)
        if injection is not None:
            if time_marginalization:
                raise ValueError(
                    "time marginalization needs the full data, which an "
                    "injection as summary data does not have")
            if update_fiducial_parameters and injection.noise:
                raise ValueError(
                    "the noise realisation is drawn for fixed fiducial "
                    "waveforms and bins, so they cannot be updated")
            injection.setup_interferometers(interferometers)
        self.injection = injection

        super(RelativeBinningGravitationalWaveTransientNextGenerationModebyMode, self).__init__(
            interferometers=interferometers,
            waveform_generator=waveform_generator,
            distance_marginalization=distance_marginalization,
            phase_marginalization=phase_marginalization,
            time_marginalization=time_marginalization,
            priors=priors,
            distance_marginalization_lookup_table=distance_marginalization_lookup_table,
            jitter_time=jitter_time,
            reference_frame=reference_frame,
            time_reference=time_reference)

        if fiducial_parameters is None:
            logger.info("Drawing fiducial parameters from prior.")
            fiducial_parameters = priors.sample()
        self.fiducial_parameters = fiducial_parameters.copy()
        self.fiducial_parameters["fiducial"] = 0
        if self.time_marginalization:
            self.fiducial_parameters["geocent_time"] = interferometers.start_time
        if self.distance_marginalization:
            self.fiducial_parameters["luminosity_distance"] = self._ref_dist
        if self.phase_marginalization:
            self.fiducial_parameters["phase"] = 0.0
        if "mode_array" in waveform_generator.waveform_arguments.keys():
            self.mode_array = waveform_generator.waveform_arguments["mode_array"]
        else:
            self.mode_array = mode_array
        self.fiducial_likelihood = 0.
        self.chi = chi
        self.epsilon = epsilon
        self.gamma = np.array([-5 / 3, -2 / 3, 1, 5 / 3, 7 / 3])
        self.precomputed_bin_freqs = None if bin_freqs is None else np.asarray(bin_freqs)
        self.maximum_frequency = FrequencyGrid.of(waveform_generator).maximum
        self.fiducial_waveform_obtained = False
        self.check_if_bins_are_setup = False
        self.earth_rotation_time_delay = earth_rotation_time_delay
        self.earth_rotation_beam_patterns = earth_rotation_beam_patterns
        self.finite_size = finite_size
        self.orbital_motion = orbital_motion
        self.center = resolve_center(center, interferometers)
        # Frequency samples processed at once when building the summary data.
        # Keeping this well below the full band means the full-resolution
        # fiducial waveform never has to be held in memory at once.
        self.summary_data_chunk_size = summary_data_chunk_size
        # where compute_summary_data saves its partial sums (None: nowhere),
        # at most every interval seconds and after each interferometer, and
        # resumes from them: a job that runs out of time loses at most that
        self.summary_data_checkpoint = summary_data_checkpoint
        self.summary_data_checkpoint_interval = summary_data_checkpoint_interval
        # an injection's summary data by quadrature in wide bins (an
        # approximation of the sums over the grid; see _summary_data_plan)
        self.summary_data_quadrature = bool(summary_data_quadrature)
        if array_cache_dir is None and injection is None:
            array_cache_dir = tempfile.mkdtemp(prefix="bilby_xG_array_cache_")
        self.array_cache_dir = array_cache_dir
        if injection is None:
            logger.info(
                f"Disk-backed full-band array cache: {self.array_cache_dir} "
                "(must remain until this likelihood is no longer used).")
        self._fiducial_converted_parameters = None
        # self.per_detector_fiducial_waveforms = dict()
        # self.per_detector_fiducial_waveform_points = dict()
        # Only the fiducial waveform sampled at the bin edges is kept; the
        # full-resolution fiducial waveform is re-projected in chunks on demand.
        self.per_detector_per_mode_fiducial_waveform_points = dict()
        self.bin_freqs = dict()
        self.bin_inds = dict()
        self.bin_widths = dict()
        self.bin_centers = dict()
        self.set_fiducial_waveforms(self.fiducial_parameters)
        logger.info("Initial fiducial waveforms set up")
        self.setup_bins()
        self.compute_summary_data()
        logger.info("Summary Data Obtained")
        # the full-grid fiducial modes are only needed for the summary data
        self._legacy_fiducial = None

        if update_fiducial_parameters:
            # write a check to make sure prior is not None
            logger.info("Using scipy optimization to find maximum likelihood parameters.")
            self.parameters_to_be_updated = [key for key in priors if not isinstance(
                priors[key], (DeltaFunction, Constraint, float, int))]
            logger.info(f"Parameters over which likelihood is maximized: {self.parameters_to_be_updated}")
            if parameter_bounds is None:
                logger.info("No parameter bounds were given. Using priors instead.")
                self.parameter_bounds = self.get_bounds_from_priors(priors)
            else:
                self.parameter_bounds = self.get_parameter_list_from_dictionary(parameter_bounds)
            self.fiducial_parameters = self.find_maximum_likelihood_parameters(
                self.parameter_bounds, maximization_kwargs=maximization_kwargs)
        self.fiducial_likelihood = _log_likelihood_ratio_at(self, self.fiducial_parameters)
        logger.info(f"Fiducial likelihood: {self.fiducial_likelihood:.2f}")
        # Legacy parameter state for bilby < 2.8, where the sampler updates
        # ``self.parameters`` in place rather than passing parameters.
        if _PARAMETERS_AS_ARGUMENT:
            self._parameters = dict(fiducial=0)
        else:
            self.parameters = dict(fiducial=0)

    def __repr__(self):
        return self.__class__.__name__ + '(interferometers={},\n\twaveform_generator={},\n\fiducial_parameters={},' \
            .format(self.interferometers, self.waveform_generator, self.fiducial_parameters)

    def setup_bins(self):
        """
        Setup the frequency bins.

        Unless precomputed bin edges were given, bins follow the closed-form post-Newtonian-phase
        prescription of https://arxiv.org/abs/1806.08792. If :code:`epsilon`
        is too small, the naive bins can be smaller than the frequency
        spacing of the data. We require that bins are at least as wide as
        this spacing.
        """
        # the data's frequency grid, by index (never the full-band array)
        grid = FrequencyGrid.of(self.waveform_generator)
        # Bin over the intersection of the interferometer frequency ranges,
        # matching bilby's RelativeBinningGravitationalWaveTransient.setup_bins.
        minimum_frequency = np.maximum.reduce(
            [ifo.minimum_frequency for ifo in self.interferometers], initial=0)
        maximum_frequency = np.minimum.reduce(
            [ifo.maximum_frequency for ifo in self.interferometers], initial=grid.maximum)
        maximum_frequency = min(maximum_frequency, self.maximum_frequency)

        if self.precomputed_bin_freqs is not None:
            # ref_freqs, the in-band grid, is grid.frequencies(start, stop)
            start, stop = grid.band(minimum_frequency, maximum_frequency)

            def ref_freqs(indices):
                return grid.at(start + np.asarray(indices))

            inner = self.precomputed_bin_freqs[
                (self.precomputed_bin_freqs > ref_freqs(0))
                & (self.precomputed_bin_freqs < ref_freqs(stop - start - 1))]
            indices = np.unique(np.concatenate(
                [[0], grid.searchsorted(inner) - start, [stop - start - 1]]))
            # an inner edge right at the band's end (the given edges may end
            # slightly below this likelihood's maximum frequency) would leave
            # a sliver bin: merge it into its neighbour
            if len(indices) > 2 and ref_freqs(indices[-1]) - ref_freqs(indices[-2]) < 0.01 * (
                    ref_freqs(indices[-2]) - ref_freqs(indices[-3])):
                indices = np.delete(indices, -2)
            if len(indices) > 2 and ref_freqs(indices[1]) - ref_freqs(indices[0]) < 0.01 * (
                    ref_freqs(indices[2]) - ref_freqs(indices[1])):
                indices = np.delete(indices, 1)
            bin_freqs = ref_freqs(indices)
            selection_description = (
                f"precomputed, {len(self.precomputed_bin_freqs) - 1} bins given")
        else:
            bin_freqs = relative_binning_bin_freqs_on_grid(
                grid, minimum_frequency, maximum_frequency,
                chi=self.chi, epsilon=self.epsilon, gamma=self.gamma,
                chunk_size=self.summary_data_chunk_size)
            selection_description = (
                f"epsilon={self.epsilon}, chi={self.chi}, "
                f"gamma={self.gamma.tolist()}")

        # a bin edge at each fiducial mode's drop-off (grid samples, in the band)
        drop_offs = [f for f in getattr(self, "fiducial_drop_off_frequencies", {}).values()
                     if bin_freqs[0] < f < bin_freqs[-1]]
        if drop_offs:
            bin_freqs = np.unique(np.concatenate([bin_freqs, drop_offs]))
            selection_description += f", edges at the fiducial's drop-offs {np.round(drop_offs, 2).tolist()}"

        bin_inds = grid.searchsorted(bin_freqs)
        self.bin_inds = bin_inds
        self.bin_freqs = bin_freqs
        self.number_of_bins = len(bin_inds) - 1

        logger.info(
            f"Constructed {self.number_of_bins} relative-binning bins over "
            f"[{minimum_frequency:.3g}, {maximum_frequency:.3g}] Hz "
            f"({selection_description}).")

        self.waveform_generator.waveform_arguments["frequency_bin_edges"] = self.bin_freqs
        _clear_waveform_cache(self.waveform_generator)
        self.bin_widths = self.bin_freqs[1:] - self.bin_freqs[:-1]
        self.bin_centers = (self.bin_freqs[1:] + self.bin_freqs[:-1]) / 2

        for interferometer in self.interferometers:
            name = interferometer.name
            self.per_detector_per_mode_fiducial_waveform_points[name] = {}
            for mode in self.mode_array:
                mode_key = f"{mode[0]},{mode[1]}"
                self.per_detector_per_mode_fiducial_waveform_points[name][mode_key] = \
                    self._reference_mode(interferometer, mode_key, self.bin_freqs)
        self._cut_fiducial_drop_offs()
        self.check_fiducial_bins()

    def _cut_fiducial_drop_offs(self):
        """Each fiducial mode infinite at the bin edges above its drop-off
        (``fiducial_drop_off_frequencies``), so that its ratio h / h0 is zero
        there (in every likelihood: numpy, split scheme, batched, re-binned): the
        mode is left out where the fiducial no longer resolves it, rather than
        blowing up. The bin above the drop-off edge ramps the ratio to zero."""
        for mode_key, frequency in getattr(self, "fiducial_drop_off_frequencies", {}).items():
            above = self.bin_freqs > frequency
            if not above.any():
                continue
            for points in self.per_detector_per_mode_fiducial_waveform_points.values():
                if mode_key in points:
                    points[mode_key] = np.where(above, np.inf, points[mode_key])

    def check_fiducial_bins(self, fall=None):
        """Raise if in some bin the fiducial at an edge is below ``fall``
        (default ``FIDUCIAL_BIN_FALL``) of its largest value at the bin's edges
        and centre, for any detector and mode: there h / h0 is not linear in the
        bin and, for a template which does not fall off with the fiducial, blows
        up (ln L ~ -1e9 at the band's top for IMRPhenomPv2_NRTidal on GW170817
        before the drop-off edges). Bins above a mode's drop-off are not checked."""
        fall = FIDUCIAL_BIN_FALL if fall is None else fall
        if self.legacy:
            return
        centers = 0.5 * (self.bin_freqs[1:] + self.bin_freqs[:-1])
        failures = []
        for interferometer in self.interferometers:
            name = interferometer.name
            for mode_key, points in self.per_detector_per_mode_fiducial_waveform_points[name].items():
                edges = np.abs(points)
                checked = np.isfinite(edges[1:]) & np.isfinite(edges[:-1])
                if not checked.any():
                    continue
                middle = np.zeros(len(centers))
                middle[checked] = np.abs(self._reference_mode(
                    interferometer, mode_key, centers[checked]))
                low = np.minimum(edges[1:], edges[:-1])
                high = np.maximum.reduce([np.where(checked, edges[1:], 0),
                                          np.where(checked, edges[:-1], 0), middle])
                with np.errstate(invalid="ignore", divide="ignore"):
                    ratio = np.where(checked & (high > 0), low / high, 1.0)
                for i in np.flatnonzero(ratio < fall):
                    failures.append((ratio[i], name, mode_key, self.bin_freqs[i], self.bin_freqs[i + 1]))
        if failures:
            failures.sort()
            listing = "; ".join(f"{name} {mode} [{lo:.6g}, {hi:.6g}] Hz: {r:.2e}"
                                for r, name, mode, lo, hi in failures[:8])
            raise ValueError(
                f"The fiducial falls by more than {fall:g} within {len(failures)} bin(s) "
                f"(edge / largest of edges and centre; the worst: {listing}). The "
                "relative-binning ratio h / h0 is not linear there and ln L can be wrong "
                "by orders of magnitude: choose another fiducial, a lower maximum "
                "frequency or other bins.")

    def set_fiducial_waveforms(self, parameters):
        """Set fiducial waveforms based on the given parameters.

        No full-resolution waveform is built or stored here: only the sky-frame
        converted parameters (re-used to re-project the fiducial modes in
        chunks) and ``self.maximum_frequency`` are computed.

        Parameters
        ----------
        parameters: dict
            The parameter set for which to compute the fiducial waveforms.
        """
        parameters = parameters.copy()
        parameters["fiducial"] = 1
        parameters.update(self.get_sky_frame_parameters(parameters=parameters))

        converted_parameters, _ = self.waveform_generator.parameter_conversion(parameters)
        # Stashed so the fiducial detector waveforms can be re-projected in
        # chunks later (setup_bins, compute_summary_data, _compute_full_waveform)
        # instead of storing them at full resolution here.
        self._fiducial_converted_parameters = converted_parameters
        if self.legacy:
            self._legacy_fiducial = self._legacy_fiducial_modes(converted_parameters)
            self.maximum_frequency = self._legacy_maximum_frequency()
            logger.debug(f"Maximum fiducial frequency (legacy): {self.maximum_frequency}")
            return
        self.maximum_frequency = self._fiducial_maximum_frequency(converted_parameters)
        logger.debug(f"Maximum fiducial frequency: {self.maximum_frequency}")

    def _fiducial_mode_polarizations(self, converted_parameters, mode_key, frequencies):
        """Evaluate one fiducial mode's plus/cross polarizations at ``frequencies``.

        Uses the waveform generator's frequency-sequence evaluation path
        directly (mirroring how :class:`~bilby.gw.WaveformGenerator` filters and
        forwards parameters), so an arbitrary sub-band can be produced without
        building the full-resolution frequency-domain waveform and without
        disturbing the generator's parameter cache.
        """
        ell, emm = (int(part) for part in mode_key.split(","))
        wfg = self.waveform_generator
        source_parameters = {
            key: value for key, value in converted_parameters.items()
            if key in wfg.source_parameter_keys
        }
        source_parameters["fiducial"] = 0
        waveform_arguments = dict(wfg.waveform_arguments)
        waveform_arguments["mode_array"] = [[ell, emm]]
        waveform_arguments["frequency_bin_edges"] = np.asarray(frequencies)
        source_parameters.update(waveform_arguments)
        polarizations = wfg.frequency_domain_source_model(
            source_frequency_array(wfg, frequencies), **source_parameters)
        return polarizations[mode_key]

    def _legacy_fiducial_modes(self, converted_parameters):
        """With ``legacy``: each fiducial mode's plus/cross polarizations on
        the full frequency grid, as the fork's ``fiducial=1`` source call
        gives them (``{mode_key: (plus, cross)}``)."""
        wfg = self.waveform_generator
        source_parameters = {
            key: value for key, value in converted_parameters.items()
            if key in wfg.source_parameter_keys
        }
        source_parameters["fiducial"] = 1
        modes = dict()
        for ell, emm in self.mode_array:
            mode_key = f"{ell},{emm}"
            waveform_arguments = dict(wfg.waveform_arguments, mode_array=[[ell, emm]])
            waveform_arguments.pop("frequency_bin_edges", None)
            polarizations = wfg.frequency_domain_source_model(
                wfg.frequency_array, **source_parameters, **waveform_arguments)[mode_key]
            modes[mode_key] = (polarizations["plus"], polarizations["cross"])
            logger.info(f"Legacy fiducial mode {mode_key} on the full grid "
                        f"({len(wfg.frequency_array)} frequencies)")
        return modes

    def _legacy_maximum_frequency(self):
        """With ``legacy``: the fork's maximum fiducial frequency. Its last
        non-zero index of each mode above an interferometer's minimum
        frequency (less one sample) is read as an index of the full grid, so
        the frequency is that many samples short; the minimum over the modes
        and interferometers."""
        frequency_array = self.waveform_generator.frequency_array
        maxima = []
        for interferometer in self.interferometers:
            frequencies = interferometer.frequency_array
            above = frequencies > (interferometer.minimum_frequency
                                   - (frequencies[1] - frequencies[0]))
            for plus, _ in self._legacy_fiducial.values():
                nonzero = np.flatnonzero(plus[above] != 0j)
                if len(nonzero):
                    maxima.append(frequency_array[nonzero[-1]])
        if maxima:
            return min(maxima)
        return self.interferometers[-1].maximum_frequency

    def _fiducial_maximum_frequency(self, converted_parameters):
        """Largest frequency at which any fiducial mode is non-zero.

        Also each mode's drop-off (``fiducial_drop_off_frequencies``): where its
        amplitude has fallen below ``FIDUCIAL_DROP_OFF`` of its maximum over the
        octave below (a taper, as IMRPhenomPv2_NRTidal's after merger, or a
        ringdown) before it ends. Above it the ratio h / h0 of a template which
        falls off later than the fiducial blows up (h0 -> 0 towards the last edge),
        and so does ln L: ``setup_bins`` puts a bin edge there and the mode's
        ratio is zero above it.

        A mode's support ends at its model's hard high-frequency cut-off, so
        a coarse scan (``FIDUCIAL_CUTOFF_SCAN`` geometrically spaced samples
        of the data grid, all modes) brackets its last non-zero sample
        between two of them, and only that stretch of the grid is evaluated
        in full (in ``summary_data_chunk_size`` chunks): the full-grid
        ``!= 0`` criterion without walking the whole grid (2.7e8 samples for
        a 3 Hz binary neutron star, hours of surrogate calls).
        """
        self.fiducial_drop_off_frequencies = dict()
        grid = FrequencyGrid.of(self.waveform_generator)
        minimum_frequency = min(ifo.minimum_frequency for ifo in self.interferometers)
        # the grid above minimum_frequency - df
        first = int(grid.searchsorted(minimum_frequency - grid.step, side="right"))
        if first >= grid.size:
            return min(ifo.maximum_frequency for ifo in self.interferometers)
        coarse = np.unique(np.concatenate([[first], np.round(np.geomspace(
            max(first, 1), grid.size - 1, FIDUCIAL_CUTOFF_SCAN)).astype(np.int64)]))
        coarse_frequencies = grid.at(coarse)

        per_mode_maxima = []
        for ell, emm in self.mode_array:
            mode_key = f"{ell},{emm}"
            polarizations = self._fiducial_mode_polarizations(
                converted_parameters, mode_key, coarse_frequencies)
            plus = polarizations["plus"]
            nonzero = np.flatnonzero(plus)
            if not len(nonzero):
                continue
            # the last non-zero sample is in [coarse[k], coarse[k + 1])
            k = nonzero[-1]
            amplitude = _mode_amplitude(polarizations)
            drop = fiducial_drop_off_index(coarse_frequencies, amplitude)
            if drop is not None and drop < k:
                # the mode falls off (a taper, a ringdown) before its last non-zero
                # sample: its drop-off is its last grid sample above the threshold,
                # in [coarse[drop], coarse[drop + 1])
                octave = int(np.searchsorted(coarse_frequencies, coarse_frequencies[drop] / 2))
                threshold = FIDUCIAL_DROP_OFF * amplitude[octave:drop + 1].max()
                chunk = grid.frequencies(int(coarse[drop]), int(coarse[drop + 1]))
                above = np.flatnonzero(_mode_amplitude(self._fiducial_mode_polarizations(
                    converted_parameters, mode_key, chunk)) >= threshold)
                drop_frequency = chunk[above[-1]] if len(above) else coarse_frequencies[drop]
                self.fiducial_drop_off_frequencies[mode_key] = drop_frequency
                logger.info(
                    f"Fiducial mode {mode_key} falls below {FIDUCIAL_DROP_OFF:g} of its "
                    f"amplitude above {drop_frequency:.6g} Hz (non-zero up to about "
                    f"{coarse_frequencies[k]:.6g} Hz): a bin edge there, the mode's ratio "
                    "zero above it")
            stop = int(coarse[k + 1]) if k + 1 < len(coarse) else grid.size
            last_nonzero_frequency = None
            for start, end in grid.chunks(int(coarse[k]), stop, self.summary_data_chunk_size):
                chunk = grid.frequencies(start, end)
                plus = self._fiducial_mode_polarizations(
                    converted_parameters, mode_key, chunk)["plus"]
                nonzero = np.flatnonzero(plus)
                if len(nonzero):
                    last_nonzero_frequency = chunk[nonzero[-1]]
            per_mode_maxima.append(last_nonzero_frequency)

        if per_mode_maxima:
            return min(per_mode_maxima)
        return min(ifo.maximum_frequency for ifo in self.interferometers)

    def find_maximum_likelihood_parameters(self, parameter_bounds,
                                           iterations=5, maximization_kwargs=None):
        """Find the maximum likelihood parameters using scipy optimization.

        Parameters
        ----------
        parameter_bounds: dict
            Dictionary of bounds (lists) for the initial parameters.
        iterations: int, optional
            Number of optimization iterations.
        maximization_kwargs: dict, optional
            Additional keyword arguments for the optimization.

        Returns
        -------
        updated_parameters: dict
            The updated parameter set based on the maximum likelihood optimization.
        """

        if maximization_kwargs is None:
            maximization_kwargs = dict()
        current_parameters = dict(self.fiducial_parameters, fiducial=0)
        updated_parameters_list = self.get_parameter_list_from_dictionary(self.fiducial_parameters)
        old_fiducial_ln_likelihood = _log_likelihood_ratio_at(self, current_parameters)
        logger.info(f"Fiducial ln likelihood ratio: {old_fiducial_ln_likelihood:.2f}")
        for it in range(iterations):
            logger.info(f"Optimizing fiducial parameters. Iteration : {it + 1}")
            output = differential_evolution(
                self.lnlike_scipy_maximize,
                bounds=parameter_bounds,
                x0=updated_parameters_list,
                **maximization_kwargs,
            )
            updated_parameters_list = output['x']
            updated_parameters = self.get_parameter_dictionary_from_list(updated_parameters_list)
            current_parameters.update(updated_parameters)
            self.set_fiducial_waveforms(updated_parameters)
            self.setup_bins()
            self.compute_summary_data()
            new_fiducial_ln_likelihood = _log_likelihood_ratio_at(self, current_parameters)
            logger.info(f"Fiducial ln likelihood ratio: {new_fiducial_ln_likelihood:.2f}")
            if new_fiducial_ln_likelihood - old_fiducial_ln_likelihood < 0.1:
                break
            old_fiducial_ln_likelihood = new_fiducial_ln_likelihood

        logger.info("Fiducial waveforms updated")
        logger.info("Summary Data updated")
        return updated_parameters

    def lnlike_scipy_maximize(self, parameter_list):
        """Compute the log likelihood for the given parameter list using scipy maximize.

        Parameters
        ----------
        parameter_list: list
            List of parameters for which to compute the log likelihood.

        Returns
        -------
        log_likelihood: float
            The log likelihood value.
        """
        parameters = dict(self.get_parameter_dictionary_from_list(parameter_list), fiducial=0)
        return -_log_likelihood_ratio_at(self, parameters)

    def get_parameter_dictionary_from_list(self, parameter_list):
        parameter_dictionary = dict(zip(self.parameters_to_be_updated, parameter_list))
        excluded_parameter_keys = set(self.fiducial_parameters) - set(self.parameters_to_be_updated)
        for key in excluded_parameter_keys:
            parameter_dictionary[key] = self.fiducial_parameters[key]
        return parameter_dictionary

    def get_parameter_list_from_dictionary(self, parameter_dict):
        return [parameter_dict[k] for k in self.parameters_to_be_updated]

    def get_bounds_from_priors(self, priors):
        bounds = []
        for key in self.parameters_to_be_updated:
            bounds.append([priors[key].minimum, priors[key].maximum])
        return bounds

    def _reference_mode(self, interferometer, mode_key, frequencies):
        """The fiducial waveform the ratios and the summary data of one mode
        refer to: its detector response, or with ``precessing_scheme="split"``
        its ``fast`` factor."""
        return self._project_fiducial_mode(
            interferometer, self._fiducial_converted_parameters, mode_key, frequencies,
            part="fast" if self.precessing_scheme == "split" else "strain")

    def _project_fiducial_mode(self, interferometer, converted_parameters, mode_key, frequencies,
                               part="strain"):
        """Project one mode's fiducial polarizations onto ``interferometer``.

        The fiducial polarizations for the requested ``frequencies`` are
        evaluated on demand through the waveform generator's frequency-sequence
        path, so callers can walk the band in chunks rather than building and
        storing a full-resolution detector waveform for every detector and mode.
        ``part="fast"`` gives the ``fast`` factor of the response instead
        (see ``precessing_scheme``).
        """
        frequencies = np.asarray(frequencies)
        # the grid's spacing, without building the (full-band) grid
        df = 1 / interferometer.duration
        above_minimum_frequency = frequencies > (interferometer.minimum_frequency - df)
        freqs = frequencies[above_minimum_frequency]

        if self.legacy:
            if getattr(self, "_legacy_fiducial", None) is None:
                raise RuntimeError("legacy: the full-grid fiducial modes are only kept "
                                   "until the summary data are built")
            grid = self.waveform_generator.frequency_array
            index = np.searchsorted(grid, freqs)
            if not np.array_equal(grid[index], freqs):
                raise ValueError("legacy: fiducial frequencies off the data grid")
            plus, cross = self._legacy_fiducial[mode_key]
            mode_polarizations = dict(plus=plus[index], cross=cross[index])
        else:
            mode_polarizations = self._fiducial_mode_polarizations(
                converted_parameters, mode_key, freqs)
        if part == "fast":
            keys = ('coprecessing', 'c_plus', 'c_cross')
        else:
            keys = ('plus', 'cross')
        # the waveform's own time to merger, when it gives one, rides along
        waveform_polarizations_reduced = {
            mode_key: {key: mode_polarizations[key] for key in keys + (TIME_TO_MERGER_KEY,)
                       if key in mode_polarizations}}

        wf = np.zeros(len(frequencies), dtype=complex)
        response = interferometer.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations=waveform_polarizations_reduced,
            parameters=converted_parameters,
            start_time=interferometer.strain_data.start_time,
            frequencies=freqs,
            earth_rotation_time_delay=self.earth_rotation_time_delay,
            earth_rotation_beam_patterns=self.earth_rotation_beam_patterns,
            finite_size=self.finite_size,
            orbital_motion=self.orbital_motion,
            center=self.center,
            split=part == "fast")
        wf[above_minimum_frequency] = response[mode_key][0] if part == "fast" else response
        wf[frequencies > self.maximum_frequency] = 0
        return wf

    def _bin_chunks(self, masked_bin_inds, first=0, last=None):
        """Yield ``(start_bin, end_bin)`` ranges of consecutive bins (of
        bins ``[first, last)``, all by default) whose combined frequency
        span stays within ``summary_data_chunk_size`` samples (always at
        least one bin per chunk)."""
        number_of_bins = self.number_of_bins if last is None else last
        start = first
        while start < number_of_bins:
            end = start + 1
            while (end < number_of_bins and
                   masked_bin_inds[end + 1] - masked_bin_inds[start]
                   <= self.summary_data_chunk_size):
                end += 1
            yield start, end
            start = end

    def _summary_data_pieces(self, masked_bin_inds, first=0, last=None):
        """Yield ``(start_bin, end_bin, lo, hi)``: the bins of each
        :meth:`_bin_chunks` group and the in-band index range ``[lo, hi)``
        to evaluate them on at once, at most ``summary_data_chunk_size``
        samples, except that a group of one bin wider than that comes as
        several pieces of it (consecutive, in order), whose contributions
        the summary data add up: memory stays bounded however long the
        signal, and a bin within a chunk is computed as before."""
        size = self.summary_data_chunk_size
        for start, end in self._bin_chunks(masked_bin_inds, first, last):
            lo, hi = int(masked_bin_inds[start]), int(masked_bin_inds[end])
            if end - start > 1 or hi - lo <= size:
                yield start, end, lo, hi
                continue
            for piece_lo in range(lo, hi, size):
                yield start, end, piece_lo, min(piece_lo + size, hi)

    def _summary_data_fingerprint(self):
        """What the summary data depend on (besides real strain data, which
        a run directory does not change): the interferometers, bins, modes,
        chunking, response, fiducial and injection. A checkpoint with another
        fingerprint is not resumed."""
        injection = self.injection

        def items(d):  # floats to 12 digits, as the bin edges below
            return sorted((str(k), f"{v:.12g}" if isinstance(v, (float, np.floating))
                           else repr(v)) for k, v in d.items())

        parts = (
            "checkpoint format 2", bool(getattr(self, "summary_data_quadrature", False)),
            [ifo.name for ifo in self.interferometers], [list(m) for m in self.mode_array],
            self.summary_data_chunk_size, bool(self.legacy),
            (self.earth_rotation_time_delay, self.earth_rotation_beam_patterns,
             self.finite_size, self.orbital_motion),
            items(self.fiducial_parameters),
            # real strain (xg_pe.strain.StrainData) has no simulation to identify
            None if getattr(injection, "seed", None) is None else (
                injection.seed, injection.noise, items(injection.converted_parameters),
                injection.waveform_generator.frequency_domain_source_model.__name__,
                items(injection.waveform_generator.waveform_arguments)))
        # the bins by their samples (grid indices) and their edges to 12
        # digits: bins recomputed on another CPU, equal but for rounding,
        # still resume
        edges = np.asarray(self.bin_freqs, dtype=float)
        digest = hashlib.sha256(repr(parts).encode())
        digest.update(FrequencyGrid.of(self.waveform_generator).searchsorted(edges).tobytes())
        digest.update(repr([float(f"{x:.12g}") for x in edges]).encode())
        return digest.hexdigest()

    def _load_summary_data_checkpoint(self, fingerprint):
        """The saved state of :meth:`compute_summary_data`, if there is one
        for these summary data, else a fresh one."""
        fresh = dict(fingerprint=fingerprint, done=dict(), current=None)
        path = getattr(self, "summary_data_checkpoint", None)
        if path is None or not os.path.exists(path):
            return fresh
        try:
            with open(path, "rb") as f:
                state = pickle.load(f)
        except Exception as error:  # a damaged file: start afresh
            logger.warning(f"Summary data checkpoint {path} unreadable ({error}): starting afresh")
            return fresh
        if state.get("fingerprint") != fingerprint:
            logger.warning(f"Summary data checkpoint {path} is for other bins, modes, "
                           "fiducial or injection: starting afresh")
            return fresh
        current = state["current"]
        logger.info(f"Summary data resumed from {path}: done {list(state['done']) or 'none'}"
                    + (f", {', '.join(current['names'])} from piece {current['next_piece']}"
                       if current else ""))
        return state

    def _save_summary_data_checkpoint(self, state):
        path = getattr(self, "summary_data_checkpoint", None)
        if path is None:
            return
        # write-then-rename: a job killed mid-write keeps the last checkpoint
        with open(path + ".tmp", "wb") as f:
            pickle.dump(state, f)
        os.replace(path + ".tmp", path)

    def _summary_data_detector(self, interferometer):
        """What :meth:`compute_summary_data` keeps for one interferometer:
        its in-band grid, strain, PSD, bins by index, pieces and running
        sums (a namespace)."""
        injection = self.injection
        n_modes = len(self.mode_array)
        if injection is None:
            interferometer.offload_frequency_domain_strain(self.array_cache_dir)
        interferometer.discard_regenerable_frequency_caches()
        d = SimpleNamespace(interferometer=interferometer, name=interferometer.name)
        # the in-band frequencies, bilby's frequency_mask: without
        # notches, the grid's [minimum_frequency, maximum_frequency]
        # index range, walked a chunk at a time (no full-band array, so
        # memory does not grow with the duration); with notches, the
        # mask itself (full band)
        grid = FrequencyGrid.of(interferometer.strain_data)
        if interferometer.strain_data.notch_list:
            mask = interferometer.frequency_mask
            d.in_band_indices = np.flatnonzero(mask)
            masked_frequency_array = grid.at(d.in_band_indices)
            d.raw_offset = None

            def in_band(lo, hi):
                return masked_frequency_array[lo:hi]

            d.masked_bin_inds = np.searchsorted(masked_frequency_array, self.bin_freqs)
            # its own pieces: not shared with other interferometers
            d.group_key = ("notches", interferometer.name)
        else:
            d.raw_offset, _ = grid.band(interferometer.minimum_frequency,
                                        interferometer.maximum_frequency)
            d.in_band_indices = None

            def in_band(lo, hi):
                return grid.frequencies(d.raw_offset + lo, d.raw_offset + hi)

            d.masked_bin_inds = grid.searchsorted(self.bin_freqs) - d.raw_offset
            psd_table = getattr(interferometer.power_spectral_density, "frequency_array", None)
            # (the quadrature's nodes depend on the PSD's table too)
            d.group_key = (int(d.raw_offset), d.masked_bin_inds.tobytes(),
                           None if psd_table is None else np.asarray(psd_table).tobytes())
        d.in_band = in_band
        d.duration = interferometer.duration
        d.raw_strain = (None if injection is not None
                        else interferometer.strain_data._frequency_domain_strain)
        d.psd_model = interferometer.power_spectral_density
        d.window_power_correction = interferometer._window_power_correction
        d.s_inner_s, d.s_inner_n = 0.0, 0j
        d.z = None
        if injection is not None and injection.noise:
            # standard circular complex normals, one per basis function
            # (h0_k, h0_k (f - f_m) for every mode k, and the signal) per
            # bin, drawn up front so the realisation does not depend on
            # the chunking
            rng = injection.noise_generator(interferometer)
            d.z = (rng.standard_normal((self.number_of_bins, 2 * n_modes + 1))
                   + 1j * rng.standard_normal((self.number_of_bins, 2 * n_modes + 1))
                   ) / np.sqrt(2)
        d.a0, d.b0, d.a1, d.b1, d.b2 = dict(), dict(), dict(), dict(), dict()
        for j, (ell, emm) in enumerate(self.mode_array):
            key = f'{ell},{emm}'
            d.b0[key], d.b1[key], d.b2[key] = dict(), dict(), dict()
            d.a0[key], d.a1[key] = np.zeros((2, self.number_of_bins), dtype=complex)
            for ellp, emmp in self.mode_array[j::]:
                (d.b0[key][f'{ellp},{emmp}'], d.b1[key][f'{ellp},{emmp}'],
                 d.b2[key][f'{ellp},{emmp}']) = np.zeros((3, self.number_of_bins), dtype=complex)
        d.gram = dict()
        d.pieces = self._summary_data_plan(d, grid)
        return d

    _SUMS = ("a0", "a1", "b0", "b1", "b2", "s_inner_s", "s_inner_n", "gram")

    def _summary_data_plan(self, d, grid):
        """The pieces the summary data of ``d`` are computed in, in bin
        order: ``("exact", start_bin, end_bin, lo, hi)``, the in-band
        samples ``[lo, hi)`` (:meth:`_summary_data_pieces`), and, with
        ``summary_data_quadrature``, ``("quadrature", start_bin, end_bin,
        frequencies, weights, offsets)``: bins integrated with Gauss-Legendre
        nodes (bin k's are ``offsets[k]:offsets[k + 1]``) where that takes
        far fewer evaluations than their samples."""
        inds = d.masked_bin_inds
        if not getattr(self, "summary_data_quadrature", False):
            return [("exact",) + piece for piece in self._summary_data_pieces(inds)]
        edges = grid.at(d.raw_offset + inds)
        half = 0.5 / d.duration
        # the PSD is interpolated between the points of its table: its kinks
        # there would slow the quadrature's convergence, so a bin's rule is
        # split at them (smooth pieces)
        table = getattr(d.psd_model, "frequency_array", None)
        knots = np.empty(0) if table is None else np.asarray(table, dtype=float)
        wanted = self._quadrature_nodes(inds, d.duration)
        samples = np.diff(inds)
        # (counted first: a rule is only built where it is used)
        nodes = np.array([
            _split_count(edges[i] - half, edges[i + 1] - half, int(wanted[i]), knots)
            if wanted[i] * QUADRATURE_MIN_GAIN <= samples[i] else samples[i]
            for i in range(self.number_of_bins)])
        quadrature = nodes * QUADRATURE_MIN_GAIN <= samples
        rules = {i: _split_rule(edges[i] - half, edges[i + 1] - half, int(wanted[i]), knots)
                 for i in np.flatnonzero(quadrature)}
        pieces, start = [], 0
        while start < self.number_of_bins:
            end = start + 1
            while end < self.number_of_bins and quadrature[end] == quadrature[start]:
                end += 1
            if not quadrature[start]:
                pieces += [("exact",) + piece for piece in self._summary_data_pieces(
                    inds, start, end)]
            else:
                bin_start = start
                while bin_start < end:
                    bin_end, total = bin_start, 0
                    while bin_end < end and (bin_end == bin_start or total + nodes[bin_end]
                                             <= self.summary_data_chunk_size):
                        total += nodes[bin_end]
                        bin_end += 1
                    frequencies, weights, offsets = [], [], [0]
                    for i in range(bin_start, bin_end):
                        # the samples of bin i are those of [f_lo, f_hi) on
                        # the grid: their sum is duration x the integral over
                        # [f_lo - df / 2, f_hi - df / 2] (midpoint rule)
                        x, w = rules[i]
                        frequencies.append(x)
                        weights.append(w * d.duration)
                        offsets.append(offsets[-1] + len(x))
                    pieces.append(("quadrature", bin_start, bin_end, np.concatenate(frequencies),
                                   np.concatenate(weights), offsets))
                    bin_start = bin_end
            start = end
        n_exact = int(np.sum(samples[~quadrature]))
        n_nodes = int(np.sum(nodes[quadrature]))
        logger.info(f"{d.name}: summary data by quadrature in {int(quadrature.sum())} of "
                    f"{self.number_of_bins} bins ({n_nodes:.3g} nodes for "
                    f"{int(np.sum(samples[quadrature])):.3g} samples), {n_exact:.3g} samples "
                    "summed exactly")
        return pieces

    def _quadrature_nodes(self, masked_bin_inds, duration):
        """Gauss-Legendre nodes per bin for the summary data's integrands:
        products of the fiducial modes (and the signal), whose phases differ
        by at most 2 pi dt per Hz, dt the spread of the modes' times to
        merger over the bin; ``QUADRATURE_NODES_PER_RADIAN`` per radian of
        that, at least ``QUADRATURE_MIN_NODES``."""
        frequencies = np.asarray(self.bin_freqs, dtype=float)
        converted = self._fiducial_converted_parameters
        times = []
        for ell, emm in self.mode_array:
            mode = self._fiducial_mode_polarizations(converted, f"{ell},{emm}", frequencies)
            if TIME_TO_MERGER_KEY in mode:
                times.append(np.asarray(mode[TIME_TO_MERGER_KEY], dtype=float))
            else:  # the 0PN time of the mode's (2,2) frequency, 2 f / m
                times.append(_newtonian_time_to_merger(
                    _chirp_mass(converted), 2 * frequencies / abs(emm)))
        times = np.array(times)
        # over the modes and both edges of each bin
        latest = np.maximum(times[:, :-1], times[:, 1:]).max(axis=0)
        earliest = np.minimum(times[:, :-1], times[:, 1:]).min(axis=0)
        spread = QUADRATURE_TIME_SAFETY * (latest - earliest) + QUADRATURE_TIME_MARGIN
        width = np.diff(frequencies)
        nodes = np.ceil(QUADRATURE_NODES_PER_RADIAN * 2 * np.pi * spread * width)
        return (nodes + QUADRATURE_MIN_NODES).astype(np.int64)

    def _summary_data_piece(self, d, piece):
        """Add one piece's contributions to the summary data of ``d``."""
        injection = self.injection
        n_modes = len(self.mode_array)
        kind, chunk_start, chunk_end = piece[:3]
        inds = d.masked_bin_inds
        if kind == "exact":
            chunk_lo, chunk_hi = piece[3:]
            chunk_frequencies = d.in_band(chunk_lo, chunk_hi)
            weights = None
            # the part of bin i in this piece (all of it, unless the bin is
            # wider than a chunk and split into pieces)
            bins = [(i, slice(max(inds[i], chunk_lo) - chunk_lo,
                              min(inds[i + 1], chunk_hi) - chunk_lo), inds[i + 1] <= chunk_hi)
                    for i in range(chunk_start, chunk_end)]
        else:
            chunk_frequencies, weights, offsets = piece[3:]
            bins = [(i, slice(offsets[k], offsets[k + 1]), True)
                    for k, i in enumerate(range(chunk_start, chunk_end))]
        chunk_psd = (d.psd_model.get_power_spectral_density_array(chunk_frequencies)
                     * d.window_power_correction)
        if weights is not None:
            # sum w g / S over the nodes: the inner products with S / w
            chunk_psd = chunk_psd / weights
        chunk_h0 = {
            f'{ell},{emm}': self._reference_mode(
                d.interferometer, f'{ell},{emm}', chunk_frequencies)
            for ell, emm in self.mode_array
        }
        if d.raw_strain is None and self.legacy:
            # the fork's injection: its fiducial modes with |m| of
            # 2, 3 or 4 (the bins end below the fiducial's zeroing)
            chunk_strain = sum(chunk_h0[f'{ell},{emm}'] for ell, emm in self.mode_array
                               if abs(emm) in LEGACY_INJECTION_M)
        elif d.raw_strain is None:
            chunk_strain = injection.signal(d.interferometer, chunk_frequencies)
        elif d.in_band_indices is None:
            chunk_strain = d.raw_strain[d.raw_offset + chunk_lo:d.raw_offset + chunk_hi]
        else:
            chunk_strain = d.raw_strain[d.in_band_indices[chunk_lo:chunk_hi]]

        logger.info(
            f"{d.name}: summary data bins "
            f"{chunk_start}-{chunk_end}/{self.number_of_bins} "
            f"({chunk_end / self.number_of_bins:.0%}), "
            f"frequencies [{chunk_frequencies[0]:.3g}, "
            f"{chunk_frequencies[-1]:.3g}] Hz"
            + (f", {len(chunk_frequencies)} quadrature nodes." if weights is not None else "."))

        duration = d.duration
        a0, a1, b0, b1, b2 = d.a0, d.a1, d.b0, d.b1, d.b2
        for i, idxs, bin_complete in bins:
            frequencies = chunk_frequencies[idxs]
            # the centre the ratios' r0 refer to (the midpoint of the
            # bin edges), not that of the samples in the bin: they
            # differ by up to a sample spacing, an error of r1 times
            # it which more bins do not reduce (legacy: the fork's,
            # the samples' midpoint)
            if self.legacy:
                bin_lo, bin_hi = inds[i], inds[i + 1]
                delta_frequency = frequencies - (
                    d.in_band(bin_lo, bin_lo + 1)[0] + d.in_band(bin_hi - 1, bin_hi)[0]) / 2
            else:
                delta_frequency = frequencies - self.bin_centers[i]

            strain = chunk_strain[idxs]
            psd = chunk_psd[idxs]

            for j, (ell, emm) in enumerate(self.mode_array):
                key = f'{ell},{emm}'
                h0 = chunk_h0[key][idxs]
                a0[key][i] += noise_weighted_inner_product(h0, strain, psd, duration)
                a1[key][i] += noise_weighted_inner_product(h0, strain * delta_frequency, psd, duration)

                for ellp, emmp in self.mode_array[j::]:
                    keyp = f'{ellp},{emmp}'
                    h0_p = chunk_h0[keyp][idxs]
                    b0[key][keyp][i] += noise_weighted_inner_product(h0_p, h0, psd, duration)
                    b1[key][keyp][i] += noise_weighted_inner_product(h0_p, h0 * delta_frequency, psd, duration)
                    b2[key][keyp][i] += noise_weighted_inner_product(
                        h0_p * delta_frequency, h0 * delta_frequency, psd, duration)

            if injection is None:
                continue
            d.s_inner_s += noise_weighted_inner_product(strain, strain, psd, duration).real
            if not injection.noise:
                continue
            h0s = np.array([chunk_h0[f'{ell},{emm}'][idxs]
                            for ell, emm in self.mode_array])
            basis = np.concatenate([h0s, h0s * delta_frequency, strain[None]])
            # gram[i, j] = <g_i | g_j>; the noise terms <g_i | n> have
            # E[x_i x_j^*] = 2 gram[i, j] for bilby's noise normalisation
            piece_gram = 4 / duration * (basis.conj() / psd) @ basis.T
            d.gram[i] = piece_gram if i not in d.gram else d.gram[i] + piece_gram
            if not bin_complete:
                continue
            noise = complex_gaussian(2 * d.gram.pop(i), d.z[i])
            for j, (ell, emm) in enumerate(self.mode_array):
                a0[f'{ell},{emm}'][i] += noise[j]
                a1[f'{ell},{emm}'][i] += noise[n_modes + j]
            d.s_inner_n += noise[-1]

    def _summary_data_result(self, d):
        """The summary data of ``d`` once all its pieces are in."""
        result = {'a0': dict(), 'a1': dict(), 'b0': dict(), 'b1': dict(), 'b2': dict()}
        for i, (ell, emm) in enumerate(self.mode_array):
            key = f'{ell},{emm}'
            result['a0'][key] = d.a0[key]
            result['a1'][key] = d.a1[key]
            for kind in ('b0', 'b1', 'b2'):
                result[kind].setdefault(key, dict())
            for ellp, emmp in self.mode_array[i::]:
                keyp = f'{ellp},{emmp}'
                for kind in ('b0', 'b1', 'b2'):
                    result[kind].setdefault(keyp, dict())
                    values = getattr(d, kind)[key][keyp]
                    result[kind][key][keyp] = values
                    result[kind][keyp][key] = np.conj(values)
        return result

    def compute_summary_data(self):
        """Compute summary data for the likelihood.

        The per-mode fiducial detector waveforms are projected in frequency
        chunks of ``summary_data_chunk_size`` samples rather than all at once,
        so the full-resolution waveform never has to sit in memory. The result
        is identical to an unchunked computation. Interferometers with the
        same band (and no notches) walk the chunks together, so that each
        chunk's source evaluations serve all of them.

        The actual (injected/real) strain data is also read in chunks,
        straight off a disk-backed memory-mapped copy
        (:meth:`bilby_xG.interferometer.Interferometer.offload_frequency_domain_strain`)
        rather than through the ``frequency_domain_strain``/
        ``power_spectral_density_array`` properties -- those recompute and
        boolean-mask a full-band array (O(1e8) bins) on every access, which
        is expensive both in itself and because it is done on top of the
        persistent full-band arrays already held per detector. The PSD is
        cheap to regenerate from the PSD file, so it is simply recomputed at
        each chunk's (small) frequency sub-array instead of being cached at
        full band.

        With ``self.injection`` (an injection as summary data) the strain is
        instead the injected signal, evaluated per chunk, and each bin's
        a0/a1 get a draw of their noise terms, sampled together with the
        noise term of <s|d>, which gives :meth:`noise_log_likelihood`. See
        :class:`bilby_xG.injection.SummaryDataInjection`. With
        ``summary_data_quadrature`` (such an injection only) wide bins are
        integrated by Gauss-Legendre quadrature rather than summed over
        their samples (:meth:`_summary_data_plan`).

        With ``summary_data_checkpoint`` the partial sums are saved there
        (every ``summary_data_checkpoint_interval`` seconds and after each
        group of interferometers) and a later call for the same summary data
        resumes from them, with the same result; the file is removed once
        done.
        """
        injection = self.injection
        if getattr(self, "summary_data_quadrature", False):
            if injection is None or getattr(injection, "data", False) or self.legacy:
                raise ValueError("summary_data_quadrature needs an injection as summary data "
                                 "(its signal at any frequency), not data on the grid or legacy")
            if any(ifo.strain_data.notch_list for ifo in self.interferometers):
                raise ValueError("summary_data_quadrature does not support notches")
        summary_data = dict()
        network_s_inner_s, network_s_inner_n = 0.0, 0.0
        state = self._load_summary_data_checkpoint(self._summary_data_fingerprint())
        interval = getattr(self, "summary_data_checkpoint_interval", 600.0)
        last_save = time.monotonic()

        groups = dict()
        for interferometer in self.interferometers:
            if interferometer.name in state["done"]:
                summary_data[interferometer.name], s_inner_s, s_inner_n = \
                    state["done"][interferometer.name]
                network_s_inner_s += s_inner_s
                network_s_inner_n += np.real(s_inner_n)
                continue
            d = self._summary_data_detector(interferometer)
            groups.setdefault(d.group_key, []).append(d)

        for group in groups.values():
            names = [d.name for d in group]
            logger.info(f"Computing summary data for {', '.join(names)} "
                        f"({self.number_of_bins} bins, {len(group[0].pieces)} pieces).")
            resume = state["current"]
            next_piece = 0
            if resume is not None and resume["names"] == names:
                for d in group:
                    for key in self._SUMS:
                        setattr(d, key, resume["detectors"][d.name][key])
                next_piece = resume["next_piece"]
            for piece_index, piece in enumerate(group[0].pieces):
                if piece_index < next_piece:  # done before the checkpoint
                    continue
                for d in group:
                    self._summary_data_piece(d, piece)
                if time.monotonic() - last_save >= interval:
                    state["current"] = dict(
                        names=names, next_piece=piece_index + 1,
                        detectors={d.name: {key: getattr(d, key) for key in self._SUMS}
                                   for d in group})
                    self._save_summary_data_checkpoint(state)
                    last_save = time.monotonic()

            for d in group:
                if injection is not None:
                    snr = np.sqrt(d.s_inner_s)
                    message = (f"{d.name}: <d|d>^(1/2) {snr:.2f}"
                               if getattr(injection, "data", False)
                               else f"{d.name}: injected optimal SNR {snr:.2f}")
                    if injection.noise:
                        message += (f", matched-filter SNR "
                                    f"{(d.s_inner_s + d.s_inner_n.real) / snr:.2f}")
                    logger.info(message)
                    network_s_inner_s += d.s_inner_s
                    network_s_inner_n += d.s_inner_n.real
                summary_data[d.name] = self._summary_data_result(d)
                state["done"][d.name] = (summary_data[d.name], d.s_inner_s, d.s_inner_n)
                # Free this detector's full-band frequency array/mask/PSD
                # cache (repopulated by the frequency_mask/frequency_array
                # accesses): otherwise they stay attached to the
                # interferometer (held for the likelihood's lifetime)
                d.interferometer.discard_regenerable_frequency_caches()
            state["current"] = None
            self._save_summary_data_checkpoint(state)
            last_save = time.monotonic()
            del group

        # in the interferometers' order
        self.summary_data = {ifo.name: summary_data[ifo.name] for ifo in self.interferometers}
        path = getattr(self, "summary_data_checkpoint", None)
        if path is not None and os.path.exists(path):
            os.remove(path)
        if injection is not None:
            snr = np.sqrt(network_s_inner_s)
            message = f"Network injected optimal SNR {snr:.2f}"
            if injection.noise:
                message += f", matched-filter SNR {(network_s_inner_s + network_s_inner_n) / snr:.2f}"
            logger.info(message)
            # -<d|d>/2 without the parameter-independent -<n|n>/2
            self._noise_log_likelihood_value = -network_s_inner_s / 2 - network_s_inner_n

    def _shared_response(self, converted_parameters):
        """The detector-independent part of the response at the bin edges
        (see ``shared`` in
        :meth:`~bilby_xG.interferometer.Interferometer.get_detector_response_for_frequency_dependent_antenna_response`),
        computed for the first interferometer of a likelihood evaluation
        and reused for the others."""
        key = tuple(converted_parameters.get(name) for name in _SHARED_RESPONSE_KEYS)
        cache = getattr(self, "_shared_response_cache", None)
        if cache is None or cache[0] != key or cache[1] is not self.bin_freqs:
            cache = (key, self.bin_freqs, {})
            self._shared_response_cache = cache
        return cache[2]

    def _second_order_summary_data(self, name):
        """The b2 summary data of detector ``name``, sum h0_k^* h0_k' (f - f_c)^2 / S.

        With it <h|h> is the exact norm of the reconstructed waveform
        h0 (r0 + r1 (f - f_c)), so it is never negative and ln L never exceeds
        <d|d> / 2. Without it the quadratic form is indefinite: where a bin's
        ratio changes by orders of magnitude (a fiducial mode that has nearly
        died out at a bin edge, as at the waveform model's cut-off), <h|h> can
        be hugely negative and ln L absurdly large. Likelihoods pickled before
        b2 existed lack it: they get zeros, the old (unsafe) form, with a
        warning.
        """
        summary = self.summary_data[name]
        if not self.second_order:
            return {key: {keyp: np.zeros_like(value) for keyp, value in row.items()}
                    for key, row in summary["b1"].items()}
        if "b2" not in summary:
            if not getattr(self, "_warned_missing_b2", False):
                logger.warning(
                    "Summary data without b2 (computed by an older bilby_xG): <h|h> is "
                    "not guaranteed positive and ln L can be grossly wrong; recompute "
                    "the summary data")
                self._warned_missing_b2 = True
            summary["b2"] = {key: {keyp: np.zeros_like(value) for keyp, value in row.items()}
                             for key, row in summary["b1"].items()}
        return summary["b2"]

    def __getstate__(self):
        # the shared-response cache is per evaluation, and its layout may
        # change between versions
        state = self.__dict__.copy()
        state.pop("_shared_response_cache", None)
        state.pop("_legacy_fiducial", None)
        state.pop("_calibration_cache", None)
        return state

    def __setstate__(self, state):
        state.pop("_shared_response_cache", None)
        self.__dict__.update(state)

    def _calibration_factor(self, interferometer, parameters):
        """The interferometer's calibration factor at the bin edges for
        ``parameters`` (:mod:`bilby_xG.calibration`), or None (no calibration
        model, or the nominal calibration)."""
        from .calibration import calibration_at
        cache = self.__dict__.get("_calibration_cache")
        if cache is None or cache[0] is not self.bin_freqs:
            cache = (self.bin_freqs, calibration_at(self.interferometers, self.bin_freqs))
            self._calibration_cache = cache
        calibration = cache[1].get(interferometer.name)
        return None if calibration is None else calibration.factor(parameters)

    def compute_waveform_ratio_per_interferometer(self, waveform_polarizations, interferometer, parameters=None):
        name = interferometer.name
        r0, r1 = {}, {}
        parameters = _resolve_parameters(self, parameters)
        converted_parameters, _ = self.waveform_generator.parameter_conversion(parameters)
        shared = self._shared_response(converted_parameters)
        calibration = self._calibration_factor(interferometer, parameters)
        if self.precessing_scheme == "split":
            return self._split_ratio_per_interferometer(
                waveform_polarizations, interferometer, converted_parameters, shared,
                calibration)

        for ell, emm in self.mode_array:
            mode_key = f"{ell},{emm}"
            waveform_polarizations_reduced = {mode_key: waveform_polarizations[mode_key]}
            strain = interferometer.get_detector_response_for_frequency_dependent_antenna_response(
                waveform_polarizations=waveform_polarizations_reduced,
                parameters=converted_parameters,
                start_time=interferometer.strain_data.start_time,
                frequencies=self.bin_freqs,
                earth_rotation_time_delay=self.earth_rotation_time_delay,
                earth_rotation_beam_patterns=self.earth_rotation_beam_patterns,
                finite_size=self.finite_size,
                orbital_motion=self.orbital_motion,
                center=self.center,
                shared=shared)
            reference_strain = self.per_detector_per_mode_fiducial_waveform_points[name][mode_key]
            waveform_ratio = strain / reference_strain
            if calibration is not None:
                waveform_ratio = waveform_ratio * calibration
            r0[mode_key] = 0.5 * (waveform_ratio[1:] + waveform_ratio[:-1])
            r1[mode_key] = (waveform_ratio[1:] - waveform_ratio[:-1]) / self.bin_widths

        return r0, r1

    def _split_ratio_per_interferometer(self, waveform_polarizations, interferometer,
                                        converted_parameters, shared, calibration=None):
        """``compute_waveform_ratio_per_interferometer`` for
        ``precessing_scheme="split"``: in each bin, the linearised ratio
        ``r = fast / fast_0`` times the linearised ``slow``, to first order
        in the offset from the bin centre; the calibration factor (smooth)
        is part of ``slow``."""
        name = interferometer.name
        r0, r1 = {}, {}
        if any("coprecessing" not in waveform_polarizations[f"{ell},{emm}"]
               for ell, emm in self.mode_array):
            raise ValueError(
                "precessing_scheme='split' needs the twist of each mode: a precessing "
                "source with the return_twist waveform argument (set by this likelihood "
                "on its waveform generator; was it changed or shared?)")
        factors = interferometer.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations={f"{ell},{emm}": waveform_polarizations[f"{ell},{emm}"]
                                    for ell, emm in self.mode_array},
            parameters=converted_parameters,
            start_time=interferometer.strain_data.start_time,
            frequencies=self.bin_freqs,
            earth_rotation_time_delay=self.earth_rotation_time_delay,
            earth_rotation_beam_patterns=self.earth_rotation_beam_patterns,
            finite_size=self.finite_size,
            orbital_motion=self.orbital_motion,
            center=self.center,
            shared=shared,
            split=True)
        for mode_key, (fast, slow) in factors.items():
            if calibration is not None:
                slow = slow * calibration
            ratio = fast / self.per_detector_per_mode_fiducial_waveform_points[name][mode_key]
            r0[mode_key], r1[mode_key] = split_scheme_coefficients(ratio, slow, self.bin_widths)
        return r0, r1

    def _compute_full_waveform(self, signal_polarizations, interferometer, parameters=None):
        """Reconstruct the full-resolution waveform ratio (only needed for
        time marginalisation's FFT, ``calculate_snrs``).

        Everything but the final scatter back to full band is done over
        ``interferometer.frequency_mask`` (the in-band subset) rather than
        the raw ``interferometer.frequency_array`` -- mirrors
        :meth:`compute_summary_data`'s ``masked_bin_inds`` remap, needed so
        ``self.bin_inds`` (built from the full-band array in
        :meth:`setup_bins`) isn't used to index a differently-sized array.
        The FFT downstream still needs a full-band, zero-outside-band array
        aligned with ``interferometer.frequency_domain_strain`` /
        ``power_spectral_density_array``, so that scatter still happens --
        this only avoids holding ``2 + 3 * len(mode_array)`` full-band
        buffers (a real cost once ``minimum_frequency`` is high enough that
        the masked band is meaningfully smaller than the full one; at a low
        ``minimum_frequency`` relative to ``maximum_frequency`` the two are
        close in size and the saving is small, but this is still the
        correct thing to index against).
        """
        r0, r1 = self.compute_waveform_ratio_per_interferometer(
            signal_polarizations, interferometer, parameters=parameters)
        f = interferometer.frequency_array
        mask = interferometer.frequency_mask
        f_masked = f[mask]
        masked_bin_inds = np.searchsorted(f_masked, self.bin_freqs)
        full_waveform_ratio = np.zeros_like(f_masked, dtype=complex)
        full_waveform_masked = np.zeros_like(f_masked, dtype=complex)

        for ell, emm in self.mode_array:
            mode_key = f"{ell},{emm}"
            duplicated_r0, duplicated_r1, duplicated_fm = np.zeros((3, f_masked.shape[0]), dtype=complex)

            for i in range(self.number_of_bins):
                idxs = slice(masked_bin_inds[i], masked_bin_inds[i + 1])
                duplicated_fm[idxs] = self.bin_centers[i]
                duplicated_r0[idxs] = r0[mode_key][i]
                duplicated_r1[idxs] = r1[mode_key][i]

            full_waveform_ratio += duplicated_r0 + duplicated_r1 * (f_masked - duplicated_fm)
            fiducial_waveform = self._reference_mode(interferometer, mode_key, f_masked)
            full_waveform_masked += full_waveform_ratio * fiducial_waveform

        full_waveform = np.zeros_like(f, dtype=complex)
        full_waveform[mask] = full_waveform_masked
        return full_waveform

    def calculate_snrs(self, waveform_polarizations, interferometer, return_array=True, parameters=None):
        """Calculate the SNRs (Signal-to-Noise Ratios).

        Parameters
        ----------
        waveform_polarizations: dict
            The waveform polarizations.
        interferometer: bilby.gw.detector.Interferometer
            The interferometer for which to calculate the SNRs.
        return_array: bool, optional
            If True, return the full waveform.
        parameters: dict, optional
            The parameters to evaluate at (bilby >= 2.8 always passes
            these). Falls back to the deprecated ``self.parameters`` state
            only when not given.

        Returns
        -------
        calculated_snrs: namedtuple
            A named tuple containing calculated SNR values.
        """
        parameters = _resolve_parameters(self, parameters)
        r0, r1 = self.compute_waveform_ratio_per_interferometer(
            waveform_polarizations=waveform_polarizations,
            interferometer=interferometer,
            parameters=parameters,
        )
        a0 = self.summary_data[interferometer.name]['a0'].copy()
        a1 = self.summary_data[interferometer.name]['a1'].copy()
        b0 = self.summary_data[interferometer.name]['b0'].copy()
        b1 = self.summary_data[interferometer.name]['b1'].copy()
        b2 = self._second_order_summary_data(interferometer.name)

        d_inner_h, h_inner_h = np.zeros(2, dtype=complex)
        for ell, emm in self.mode_array:
            key = f"{ell},{emm}"
            d_inner_h += np.sum(a0[key] * np.conj(r0[key]) + a1[key] * np.conj(r1[key]))

            for ellp, emmp in self.mode_array:
                keyp = f"{ellp},{emmp}"
                h_inner_h += np.sum(
                    b0[key][keyp] * r0[key] * np.conj(r0[keyp])
                    + b1[key][keyp] * (r0[key] * np.conj(r1[keyp]) + np.conj(r0[keyp]) * r1[key])
                    + b2[key][keyp] * r1[key] * np.conj(r1[keyp]))

        optimal_snr_squared = h_inner_h
        complex_matched_filter_snr = d_inner_h / (optimal_snr_squared ** 0.5)

        if return_array and self.time_marginalization:
            full_waveform = self._compute_full_waveform(
                signal_polarizations=waveform_polarizations,
                interferometer=interferometer,
                parameters=parameters,
            )
            d_inner_h_array = 4 / self.waveform_generator.duration * np.fft.fft(
                full_waveform[0:-1]
                * interferometer.frequency_domain_strain.conjugate()[0:-1]
                / interferometer.power_spectral_density_array[0:-1])

        else:
            d_inner_h_array = None

        return self._CalculatedSNRs(
            d_inner_h=d_inner_h,
            optimal_snr_squared=optimal_snr_squared.real,
            complex_matched_filter_snr=complex_matched_filter_snr,
            d_inner_h_array=d_inner_h_array
        )
