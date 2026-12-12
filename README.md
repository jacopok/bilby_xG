# bilby_xG

**Gravitational-wave inference with next-generation detectors, built on
[bilby](https://git.ligo.org/lscsoft/bilby).**

`bilby_xG` extends bilby to the regime of next-generation ground-based
gravitational-wave detectors — Cosmic Explorer and the Einstein Telescope —
where the assumptions built into standard parameter estimation break down.
Signals in these detectors last long enough that the Earth rotates
appreciably while they are in band, and the detectors are large enough that
the long-wavelength approximation fails at high frequencies. `bilby_xG`
provides the frequency-dependent, finite-size, Earth-rotation-aware antenna
response (Baral et al. 2023, arXiv:2304.09889), matching likelihoods
(standard, multi-banded and relative-binning, with higher-order-mode
support), individual-mode source models, and the Cosmic Explorer detector
definitions and sensitivity curves needed to use them out of the box.

Beyond general relativity, it also supports two propagation tests through
the same likelihoods: a constant speed of gravity `vG` and a
Lorentz-violating modified dispersion relation `(a, A)`, selected
automatically from the parameters you sample.

The package is a stand-alone layer over an unmodified `bilby` (plus
`bilby.cython`), extending it purely by subclassing: importing `bilby_xG`
never changes the behaviour of an existing bilby analysis.

Historically, these capabilities lived on three separate, mutually-incompatible
branches of a bilby fork (the antenna-response/higher-order-mode branch, the
`SoG` speed-of-gravity branch, and the `dispersion` branch); `bilby_xG`
unifies them behind a single
[`Propagation`](bilby_xG/propagation.py) interface.

## Installation

```bash
pip install bilby bilby.cython   # if not already present
pip install -e .                 # from this repository
```

## Structure

The package mirrors bilby's module layout:

| Module | Contents |
|---|---|
| `bilby_xG.geometry` | `InterferometerGeometry` with the per-arm detector tensors `xx`/`yy` |
| `bilby_xG.interferometer` | `Interferometer` with the frequency-dependent, finite-size, Earth-rotation-aware response and a `vG`-aware `time_delay_from_geocenter` |
| `bilby_xG.networks` | `get_empty_interferometer`, `InterferometerList`, `TriangularInterferometer`, `PowerSpectralDensity` resolving the shipped `CE`/`CE20`/`ET` definitions and noise curves |
| `bilby_xG.likelihood` | `GravitationalWaveTransientNextGeneration` and its multi-banded and relative-binning variants |
| `bilby_xG.source` | CBC source models, including the individual-mode (higher-order-mode) models |
| `bilby_xG.injection` | `SummaryDataInjection`: a signal in Gaussian or zero noise simulated directly as relative-binning summary data, with no full-band data array (pass it as `injection=` to the mode-by-mode relative-binning likelihood); `inject_zero_noise_chunked` for the full noiseless strain |
| `bilby_xG.motion` | Barycentric motion of the detectors (the Earth's orbit, from a lazily-tabulated ephemeris, and rotation), the reference `Center` of the arrival time, and the resulting delays |
| `bilby_xG.propagation` | `Propagation` (GR), `SpeedOfGravity`, `ModifiedDispersion`, `build_propagation` |
| `bilby_xG.conversion` | CBC parameter conversions that also accept `log10_luminosity_distance` |
| `bilby_xG.utils` | time-to-merger estimate and shipped-data lookup helpers |

`bilby` itself is never modified: everything is provided through subclasses, so
existing bilby analyses are completely unaffected by importing `bilby_xG`.

## Usage

Build the detectors through `bilby_xG.networks` (rather than
`bilby.gw.detector`) so they carry the frequency-dependent response; everything
else is standard bilby:

```python
import bilby
from bilby_xG.networks import InterferometerList
from bilby_xG.likelihood import GravitationalWaveTransientNextGeneration
from bilby_xG.source import lal_binary_black_hole_individual_modes

# Next-generation detectors resolve by name; bilby's built-in names
# (H1, L1, V1, ...) also work and return bilby_xG interferometers.
ifos = InterferometerList(["CE", "CE20"])

likelihood = GravitationalWaveTransientNextGeneration(
    interferometers=ifos, waveform_generator=waveform_generator,
)
```

To sample in `log10_luminosity_distance`, pass the bilby_xG converter to the
waveform generator:

```python
import bilby_xG.conversion

waveform_generator = bilby.gw.WaveformGenerator(
    ...,
    parameter_conversion=bilby_xG.conversion.convert_to_lal_binary_black_hole_parameters,
)
```

### Choosing the physics

The propagation model is selected automatically from the sampled parameters:

| Sampled parameters | Model |
|---|---|
| neither `vG` nor `a, A` | general relativity (default) |
| `vG` | constant speed of gravity |
| `a` and `A` | modified dispersion relation |

You can also build a model directly:

```python
from bilby_xG.propagation import SpeedOfGravity, ModifiedDispersion
```

### Detector motion

The arrival time at each detector follows its barycentric position,
`R_d(t) = r_earth(t) + Rot(t) vertex_d`, through the Earth's orbit
(`orbital_motion`) and rotation (`earth_rotation_time_delay`); the rotation
also modulates the beam patterns (`earth_rotation_beam_patterns`), and the
arms have a finite size (`finite_size`). Each can be switched off with the
keyword of the same name on the likelihoods, injections, bin selection and
the response methods (off means held at its value at coalescence); all
default to `True`. See `bilby_xG.motion`.

The time parameter (`geocent_time`) is the arrival time at a reference
point, the `center`: the geocentre at coalescence by default, as in bilby.
Pass `center=` to the likelihoods and injections to use instead

```python
from bilby_xG.motion import Center

center = "CE"                                   # a detector, at coalescence
center = Center.weighted(ifos, snr_squared)     # e.g. SNR^2-weighted vertices
center = Center.geocenter(reference_time=t0)    # the geocentre at a fixed time
center = Center.fixed(barycentric_position)     # any fixed point (ICRS, m)
```

and sample the time with `time_reference="geocenter"`, reading
`geocent_time` as the arrival time at the center. The choice only relabels
the time; use the same center for the injection and the likelihood.

A GPS time `~1e9` s is resolved in double precision only to
`2**-22 s ~ 2.4e-7 s`; at the SNRs of next-generation detectors that is a
sizeable fraction of the width of the time posterior, and through
`geocent_time` the likelihood is a staircase in time (steps of `~0.1` in
`ln L` for an ET BNS at 40 Mpc). Sample instead `geocent_time_offset`, the
time from a fixed `time_origin` given as a fixed parameter, e.g.

```python
priors["geocent_time_offset"] = bilby.core.prior.Uniform(-0.1, 0.1)
priors["time_origin"] = bilby.core.prior.DeltaFunction(trigger_time)
```

The likelihoods, injections and bin selection then take the phase from
`(time_origin - start_time) + geocent_time_offset`, and form the absolute time
only for the Earth's orientation and position (`bilby_xG.conversion.time_after`).
The offset needs the sky frame, the geocentre time reference and no time
marginalisation.

With `orbital_motion=True` the detector-frame masses and distance are those
of the Solar-System-barycentre frame, whatever the center. To first order in
`v/c` they differ from those inferred with `orbital_motion=False` (a frame
comoving with the geocentre at coalescence) by
`bilby_xG.motion.doppler_factor(ra, dec, geocent_time)`, i.e. `1 - n.v/c`,
a ~1e-4 effect: `M(orbital_motion=False) = doppler_factor * M(orbital_motion=True)`.
The departure of the detectors' motion from a uniform one over a
GW170817-like signal is quantified in
`benchmarks/orbital_motion_curvature.py`, and the accuracy of the cached
ephemeris in `benchmarks/orbital_motion_validation.py` (both on the branch
`archive/xg_pe-2026-12-12`).

## Shipped data

`bilby_xG` ships next-generation detector definitions — Cosmic Explorer
(`CE`, `CE20`) and the latest Einstein Telescope configurations: the 10 km
triangle at the Euregio Meuse–Rhine site (`ET-EMR`) and the 15 km L-shaped
detectors in Sardinia (`ET_1L_IT`) and Lusatia (`ET_1L_DE`) — together with
their amplitude/power spectral densities (`CE`/`CE20` ASDs; for ET the
ET2026a release, https://gitlab.et-gw.eu/pub/et-sensitivity-curves at
66177cc: the cryogenic high-and-low-frequency PSDs `ET2026a_10_HFLF_psd.txt` /
`ET2026a_15_HFLF_psd.txt` and the published high-frequency-only PSDs
`ET2026a_10_HF_psd_pub.txt` / `ET2026a_15_HF_psd_pub.txt`), resolved
automatically by `bilby_xG.networks`. `scripts/make_et2026a_psds.py` writes
them from a checkout of that repository.

The published HF PSDs are the default pyGWINC sensitivity of the ET
sensitivity curves, which includes a high-frequency correction: the
finite-size response for a signal 15 degrees off zenith. With the
finite-size response (`finite_size=True`) that suppression is counted twice.
`ET2026a_10_HF_psd_pub_nofsr.txt` / `ET2026a_15_HF_psd_pub_nofsr.txt` are the
same curves without it, the displacement ASD over the arm length squared, as
are the HF and LF curves the HFLF PSDs combine (1 / (1 / S_HF + 1 / S_LF)).

The upstream files `ET_<L>_HFLF_psd.txt` / `ET_<L>_HF_psd_pub.txt` are kept
unchanged. The HF curves are the same as the ET2026a ones; the HFLF ones
predate the release's last revision (the signal-recycling cavity's length):
`ET_15_HFLF_psd.txt` differs from `ET2026a_15_HFLF_psd.txt` by up to 1% above
1.7 kHz, `ET_10_HFLF_psd.txt` from `ET2026a_10_HFLF_psd.txt` by 4e-6.

By default, the `ET-EMR`, `ET_1L_IT` and `ET_1L_DE` definitions use the **HFLF**
sensitivity with `minimum_frequency = 3` Hz. 
To run with the high-frequency-only curve instead, 
which is likely representative of the first few years of detector operation,
swap the PSD and raise the low-frequency
cutoff after loading the interferometer:

```python
from bilby_xG.networks import InterferometerList, PowerSpectralDensity

ifos = InterferometerList(["ET_1L_IT", "ET_1L_DE"])
for ifo in ifos:
    ifo.power_spectral_density = PowerSpectralDensity(
        psd_file=f"ET2026a_{int(ifo.length)}_HF_psd_pub.txt")
    ifo.minimum_frequency = 6
```

> **Note:** `bilby_xG` ships an updated 40 km `CE` definition that **takes
> precedence** over bilby's built-in `CE` when using `bilby_xG.networks`.
> Use `bilby.gw.detector.get_empty_interferometer("CE")` if you need the
> original.

## Status / caveats

- The relative-binning `*NextGeneration` likelihoods are large; validate
  against a general-relativity baseline for your configuration before
  production use.
- `MBGravitationalWaveTransientNextGeneration`'s `response_update` option is
  not implemented (only the default per-evaluation update is supported).
- The modified-dispersion propagation phase is implemented in its correct
  frequency-dependent form (a debugging `f = 100` override present on the
  original branch has been removed).

## License

MIT. See [LICENSE](LICENSE).
