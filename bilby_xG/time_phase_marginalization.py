# Licensed under an MIT style license -- see LICENSE

"""Time and phase marginalisation, exact for precessing higher-mode waveforms.

bilby's phase marginalisation (ln I0) holds for a single harmonic of the
phase, the (2, 2) mode of an aligned-spin waveform; its time marginalisation
sums on the FFT grid (2 / f_s, 488 us at 4096 Hz), coarser than the time
resolution of a loud signal. Here both are done by quadrature on grids fitted
to each point, for any waveform whose strain is a finite sum of harmonics
of the phase,

    h(phase) = sum_m exp(i s m phase) K_m,

as :func:`bilby_xG.source.lal_binary_black_hole_phase_harmonics` returns it
(one entry per coprecessing |m|, s = +1 in bilby's convention for LAL's
models; exact but for LAL's rounding noise in the (3, 2) mode of XHM/XPHM,
which the harmonics freeze at the phase they are evaluated at: see there).
With the harmonics evaluated once, at phase 0 and at the centre t_c of the
time prior's window, and projected on each detector (s_{m,I}),

    z_m(tau) = sum_I (4/T) sum_f conj(d_I) s_{m,I} exp(-2 pi i f tau) / S_I,
    H_mm'    = sum_I (4/T) sum_f s_{m,I} conj(s_{m',I}) / S_I,
    ln L(tau, phase) = Re sum_m exp(i s m phase) z_m(tau)
                       - (1/2) sum_mm' exp(i s (m - m') phase) H_mm'.

The marginal is the trapezoid rule over tau (against the time prior) and the
periodic one over the phase (uniform prior):

* the steps follow from H: the conditional widths at fixed other parameters
  are about sigma_t = 1 / (2 pi f_rms rho) and sigma_phi = 1 / (m_rms rho)
  (rho^2 = tr H, f_rms and m_rms the |s|^2 / S-weighted rms frequency and
  m), and the steps are sigma / ``oversample`` (2 by default: the quadrature
  error of a Gaussian at step sigma / 2 is ~exp(-8 pi^2));
* z_m on the whole tau grid by a chirp-z transform (O((N_f + N_tau) log)),
  on a lattice fixed per likelihood up to its step (TIME_STEPS_PER_OCTAVE
  steps per octave, each step's transform cached);
* only the tau with an upper bound on ln L(tau, .) within ``threshold``
  nats of the best cell found enter the (tau, phase) product; the bound,
  sum_m |z_m(tau)| - min_phase <h, h> / 2 (the minimum lowered by the
  Lipschitz slack of the phase grid), is rigorous, and the mass left out is
  at most N_tau N_phase exp(-threshold) of the total. With the distance
  marginalised, the bound is that profile over u (above the distance
  marginal) and the taus are left out by mass instead: from the lowest
  bound up while the bounds of those left out sum to at most
  MASS_TOLERANCE / 2 of a lower bound on the total (the best cell, or the
  cells of the top taus), and the kept taus' cells under a cut that leaves
  out at most as much again; ln L is then low by at most MASS_TOLERANCE.
  For a weak signal (every tau within ``threshold``) this keeps a few
  percent of the cells at a posterior point.

The time shift enters as exp(-2 pi i f tau) only: the antenna patterns and
the detectors' delays stay those at the projection time. The Earth's
rotation moves the delays by ~1.5 us per s, which would cost up to ~1e-3
nats with the peak 50 ms from the projection time; so when the best cell is
more than RECENTRE s from the projection time, the harmonics (not the
waveform) are projected again at it and the grid is rebuilt about it.
(bilby's time marginalisation projects at the segment's start.) The signal
arrives at the detectors at fixed times, so a point's best time (of the time
reference) moves with its sky position, by up to the detectors' light travel
time: with a ``projection_point`` each point is projected at the time that
puts its arrival times at the projection point's, weighted by the detectors'
timing precision, and is seldom projected twice.

Posterior samples (TimePhaseGrid.sample) use the factorisation
p(tau, phase, u | theta) = p(tau, phase | theta) p(u | tau, phase, theta):

* (tau, phase) jointly, by sampling-importance resampling (SIR). The
  proposal q is piecewise constant on the grid's cells (built with steps of
  the conditional widths over the reconstruction oversampling), each cell c
  carrying its quadrature mass w_c, the terms whose sum is the marginal:
  q = w_c / (h_tau h_phase sum w) inside cell c, zero in pruned cells (at
  most N_tau N_phase exp(-threshold) of the mass). N_CANDIDATES points are
  drawn from q (a cell by mass, a uniform point inside it); the target p
  (time prior times ln L, or times the distance integral) is evaluated
  exactly at each, and one is kept with probability proportional to p / q.
  The kept point tends to p(tau, phase | theta) as N_CANDIDATES grows; at
  finite N the error is O(Var_q(p / q) / N). q differs from p only by the
  variation of ln p inside a cell: with steps sigma / k it has standard
  deviation ~ x0 / (sqrt(12) k sigma) at x0 from the peak, so the weights'
  relative variance over the posterior is ~ 1 / (12 k^2) per dimension
  (0.01 for time and phase at k = 4), and the effective sample size is ~N.
* Time and phase jointly rather than in turn: with higher modes they are
  strongly correlated (a time shift moves harmonic m's phase by 2 pi f tau),
  the joint grid is the one the marginal already uses (q costs nothing),
  and the target at a candidate is one evaluation; a sequential draw would
  need the phase marginal at each continuous tau candidate, a further
  quadrature entering the samples.

With ``distance_marginalization``, the harmonics are at the reference
distance d_ref (the prior's median) and, with u = d_ref / d,

    ln L(tau, phase, u) = u a(tau, phase) - u^2 b(phase) / 2,

a = Re sum_m exp(i s m phase) z_m(tau), b = <h, h>(phase). Each cell's mass
is the integral over the distance prior, on Gauss-Legendre nodes in u shared
by all the cells (the window: K_SIGMA conditional widths about each cell's
best u, the union over the cells; chunks at most DISTANCE_CHUNK widths wide,
or a fraction DISTANCE_RATIO of u at small u). The pruning bounds are
maximised over u in the prior's range, so they stay rigorous. The grids'
steps follow the SNR at the best cell's u (the grid is rebuilt when that is
louder than the one it was built for, or much quieter: a template far louder
at d_ref than the data allow is fitted far away). The distance of a posterior sample
is drawn from its exact conditional at the (time, phase) drawn, whose
sampling-importance resampling uses the distance marginal
(:func:`bilby_xG.distance_marginalization.log_marginal`).

Memory: a call holds z_m on the tau grid and the cells in blocks (BLOCK),
keeping them between the grid's uses only when they are few (CACHE_CELLS,
DISTANCE_CACHE_CELLS); otherwise every pass over them (the marginal, the
posterior draw) recomputes them block by block. So the memory is bounded by
the grid's tau size (MAX_TIMES), whatever the number of cells kept.
"""
import copy
from functools import lru_cache

import numpy as np
from scipy.signal import CZT
from scipy.special import logsumexp, roots_legendre

from bilby.core.prior import Uniform
from bilby.core.utils import logger
from bilby.gw.likelihood import GravitationalWaveTransient
from bilby.gw.likelihood.base import _fallback_to_parameters

from . import distance_marginalization as dm
from .distance_table import DistanceTable, shared_table  # noqa: F401
from .likelihood import GravitationalWaveTransientNextGeneration

#: steps of the grids: the conditional widths over this
OVERSAMPLE_TIME = 2.0
OVERSAMPLE_PHASE = 2.0
#: cells whose bound is this many nats below the best are left out
#: (without distance marginalisation; with it, see MASS_TOLERANCE)
THRESHOLD = 40.0
#: with distance marginalisation, the taus and cells left out hold at most
#: this fraction of the marginal, by their bounds (so ln L is low by at most
#: this): whole taus from the lowest bound up, then the cells of the kept
#: taus under a cut, each half of it. A weak signal's grid (every tau within
#: THRESHOLD of the best) keeps 2-5% of its cells at a posterior point.
MASS_TOLERANCE = 1e-6
#: fewest phases on the grid
MIN_PHASES = 16
#: the grids' largest sizes, reached only by templates far louder than any
#: signal (SNR ~1e3 at the grid's scale, e.g. a waveform's numerical
#: blow-up). Such a point's ln L is bounded by Cauchy-Schwarz
#: (|z_m| <= sqrt(<d, d> H_mm)): below NEGLIGIBLE_LNL the bound is returned as its ln L (no sampler can tell);
#: otherwise the grids are capped (coarser than the conditional widths)
MAX_TIMES = 2 ** 21
MAX_PHASES = 2 ** 13
NEGLIGIBLE_LNL = -1e4
#: candidates per posterior sample (sampling-importance resampling)
N_CANDIDATES = 64
#: memory: a likelihood call holds the grid's z_m(tau) (n_m x n_tau, at most
#: MAX_TIMES), blocks of at most BLOCK (tau, phase) cells (each block's work
#: arrays ~200 bytes a cell with the distance: ~25 MB) and, between the
#: grid's uses, at most CACHE_CELLS cells (8 bytes each; DISTANCE_CACHE_CELLS
#: with the distance, 48 bytes each); beyond these the cells are recomputed
#: block by block, so the memory does not grow with the number of cells kept
BLOCK = 2 ** 17
CACHE_CELLS = 2 ** 20
DISTANCE_CACHE_CELLS = 2 ** 19
#: z_m(tau) is computed in chunks of at most this many taus (the chirp-z
#: transform's work arrays are ~3 n_m (n_f + TIME_CHUNK) complex numbers)
TIME_CHUNK = 2 ** 16
# the detectors' response (delay and calibration) computed directly on the
# band's slices the waveform covers, the projection's offset in its delay,
# for bilby's own Interferometer with no or spline calibration (else, or
# False, through bilby's get_detector_response on the whole array): the
# same to rounding, ~3x quicker over a whole band
FAST_RESPONSE = True
#: project again at the best cell when it is this far (s) from the projection
#: time and its ln L is over RECENTRE_LNL (the delays' drift costs ~1e-3 nats
#: 50 ms away at SNR ~30, nothing for a point the data do not favour, whose
#: best cell is anywhere in the window)
RECENTRE = 1e-3
RECENTRE_LNL = 20.0
#: the tau lattices: their numbers of points, per octave
TIME_STEPS_PER_OCTAVE = 8
#: check_harmonics (relative to the largest harmonic): raise above the
#: tolerance (a wrong sign or a phase dependence that is not harmonic is
#: O(1)), warn above the warning level (XHM's (3, 2) mode: ~2e-5)
HARMONIC_TOLERANCE = 1e-3
HARMONIC_WARNING = 1e-8
#: distance: the window (conditional widths about each cell's best u), the
#: chunks' widths (in the narrowest conditional width, and relative to u),
#: Gauss-Legendre nodes per chunk
K_SIGMA = 10.0
DISTANCE_CHUNK = 3.0
DISTANCE_RATIO = 0.25
DISTANCE_NODES = 8
#: distance: rebuild the grid when the best cell's u is over this times the
#: one it was built for, for this times that u
RHO_REBUILD = 1.1
RHO_MARGIN = 1.25
#: distance: rebuild the grid coarser when it is over RHO_SHRINK times finer
#: than RHO_MARGIN (u + sigma_u) needs, u the best cell's (sigma_u = 1 /
#: sqrt(<h, h>) its conditional width): a template much louder at d_ref than
#: the data allow (the best u far below 1) needs the steps of the SNR at its
#: u, not at d_ref, where a weak point (no cell pruned) would keep
#: ~rho(d_ref)^2 cells
RHO_SHRINK = 2.0
#: rebuilds (recentring, louder or quieter signal) per point
MAX_REBUILDS = 3
#: distance: with many cells (weak signals keep most of the grid), the cells'
#: ln mass F(a) is tabulated per phase (b), with its derivative E[u], and
#: interpolated by cubic Hermite: steps of TABLE_STEP conditional widths in u
#: (the error is ~ (step)^4 / 384 nats), used when the table has fewer than
#: TABLE_FRACTION of the cells' points and at most TABLE_MAX (memory: 16
#: bytes a point)
TABLE_STEP = 0.04
TABLE_FRACTION = 0.25
TABLE_MAX = 2 ** 21

_LEGENDRE = roots_legendre(DISTANCE_NODES)


@lru_cache(maxsize=16)
def _chirp_z(n_in, n_out, w, a):
    return CZT(n_in, n_out, w, a)


def _lattice_size(n):
    """The smallest lattice size >= n: 2^k (1 + j / TIME_STEPS_PER_OCTAVE)."""
    n = max(int(np.ceil(n)), 3)
    k = int(np.floor(np.log2(n)))
    sizes = [int(np.ceil(2 ** k * (1 + j / TIME_STEPS_PER_OCTAVE)))
             for j in range(TIME_STEPS_PER_OCTAVE + 1)]
    return min(size for size in sizes if size >= n)


def _logsumexp(x):
    """ln sum exp(x) over a whole array (scipy's carries an overhead)."""
    peak = np.max(x)
    if not np.isfinite(peak):
        return float(peak)
    return float(peak + np.log(np.sum(np.exp(x - peak))))


def _is_harmonics(polarizations):
    return all(isinstance(v, dict) for v in polarizations.values()) and \
        all(str(k).isdigit() for k in polarizations)


def sum_harmonics(polarizations):
    """The strain at the phase the harmonics were evaluated at: their sum."""
    if not _is_harmonics(polarizations):
        return polarizations
    keys = [k for k in next(iter(polarizations.values())) if k in ("plus", "cross")]
    return {key: sum(h[key] for h in polarizations.values()) for key in keys}


class HarmonicData:
    """The inner products of one point: ``x`` (n_m, n) the integrands of
    z_m on the frequency indices ``first``..``first + n``, ``H``, the
    harmonics ``ms`` with the sign, and the widths' moments. The harmonics
    are projected at ``offset`` (s) from the window's centre; every tau here
    is from the window's centre. ``shifted``: x already holds the offset's
    phase exp(2 pi i f offset) (z_m(tau) is then sum_f x e^{-2 pi i f tau})."""

    def __init__(self, ms, sign, x, first, delta_f, H, f_rms, offset=0.0, dd=np.inf,
                 shifted=False):
        self.ms, self.sign, self.x, self.first, self.delta_f = ms, sign, x, first, delta_f
        self.dd = float(dd)
        self.H, self.f_rms, self.offset = H, f_rms, float(offset)
        self.shifted = bool(shifted)
        self.rho = float(np.sqrt(max(np.trace(H).real, 0.0)))
        power = np.diag(H).real
        self.m_rms = float(np.sqrt(np.sum(ms ** 2 * power) / max(np.sum(power), 1e-300)))

    def z_on_grid(self, tau_0, step, n):
        """z_m(tau_0 + j step), j < n, by chirp-z transforms (cached per
        lattice: the projection's offset goes into x as a phase), on chunks
        of at most TIME_CHUNK taus (a chunk's start goes into x as a phase
        too, so one transform serves every chunk)."""
        x = self.x
        if self.offset and not self.shifted:
            f = (self.first + np.arange(x.shape[1])) * self.delta_f
            x = x * np.exp(2j * np.pi * f * self.offset)
        n = int(n)
        chunk = min(n, TIME_CHUNK)
        transform = _chirp_z(x.shape[1], chunk, complex(np.exp(-2j * np.pi * self.delta_f * step)),
                             complex(np.exp(2j * np.pi * self.delta_f * tau_0)))
        if chunk == n:
            taus = tau_0 + step * np.arange(n)
            return transform(x, axis=-1) * np.exp(-2j * np.pi * self.first * self.delta_f * taus)
        out = np.empty((x.shape[0], n), dtype=complex)
        index = np.arange(x.shape[1])
        for start in range(0, n, chunk):
            size = min(chunk, n - start)
            shifted = x * np.exp(-2j * np.pi * self.delta_f * step * start * index)
            taus = tau_0 + step * (start + np.arange(size))
            out[:, start:start + size] = transform(shifted, axis=-1)[:, :size] * np.exp(
                -2j * np.pi * self.first * self.delta_f * taus)
        return out

    def z_at(self, taus, block=64):
        """z_m(tau) by direct sums (n_m, len(taus))."""
        taus = np.atleast_1d(taus) - (0.0 if self.shifted else self.offset)
        f = (self.first + np.arange(self.x.shape[1])) * self.delta_f
        out = np.empty((len(self.ms), len(taus)), dtype=complex)
        for i in range(0, len(taus), block):
            out[:, i:i + block] = self.x @ np.exp(-2j * np.pi * np.outer(f, taus[i:i + block]))
        return out

    def phase_factors(self, phases):
        return np.exp(1j * self.sign * np.outer(self.ms, phases))

    def h_inner_h(self, factors):
        return np.einsum("ml,mn,nl->l", factors, self.H, factors.conj()).real

    def terms(self, taus, phases):
        """a = Re <d, h> and b = <h, h> at the pairs (taus[i], phases[i])."""
        factors = self.phase_factors(np.atleast_1d(phases))
        z = self.z_at(taus)
        return np.real(np.sum(z * factors, axis=0)), self.h_inner_h(factors)

    def log_likelihood_ratio(self, taus, phases, u=1.0):
        """ln L at the pairs (taus[i], phases[i]), the strain scaled by u."""
        a, b = self.terms(taus, phases)
        return u * a - u ** 2 * b / 2

    def upper_bound(self, distance=None, n_phase=64):
        """An upper bound on ln L over every (tau, phase) (and distance):
        |z_m(tau)| <= sqrt(<d, d> H_mm) by Cauchy-Schwarz, and <h, h>(phase)
        at least the largest of n_m times H's least eigenvalue and its
        minimum over n_phase phases less the trigonometric polynomial's
        largest change within a step."""
        a = float(np.sum(np.sqrt(self.dd * np.maximum(np.diag(self.H).real, 0))))
        phases = 2 * np.pi * np.arange(n_phase) / n_phase
        slack = np.pi / n_phase * np.sum(np.abs(self.ms[:, None] - self.ms[None, :])
                                         * np.abs(self.H))
        b = max(len(self.ms) * float(np.linalg.eigvalsh(self.H).min()),
                float(self.h_inner_h(self.phase_factors(phases)).min()) - slack, 0.0)
        if distance is None:
            return a - b / 2
        return float(distance.profile(np.array([a]), np.array([b]))[1][0])


class Negligible(Exception):
    """A point too loud for the grids whose ln L bound is below
    NEGLIGIBLE_LNL: ``bound`` is returned as its ln L."""

    def __init__(self, bound):
        super().__init__(f"ln L <= {bound:.4g}")
        self.bound = bound


def grid_sizes(data, tau_lo, tau_hi, oversample_time, oversample_phase, rho_scale=1.0):
    """The grids' sizes (unrounded, uncapped) for ``data`` at ``rho_scale``."""
    rho = max(data.rho * rho_scale, 1.0)
    sigma_t = 1 / (2 * np.pi * max(data.f_rms, 1e-3) * rho)
    return ((tau_hi - tau_lo) * oversample_time / sigma_t + 1,
            oversample_phase * 2 * np.pi * max(data.m_rms, 1) * rho)


class DistancePrior:
    """The distance prior of the marginalisation, in u = d_ref / d, and the
    integrals over it of exp(u a - u^2 b / 2)."""

    def __init__(self, prior, d_ref, table=False):
        self.prior = prior
        self.d_ref = float(d_ref)
        self.d_min, self.d_max = float(prior.minimum), float(prior.maximum)
        if not (0 < self.d_min < self.d_max < np.inf):
            raise ValueError("distance marginalisation needs a distance prior on "
                             "0 < d_min < d < d_max < inf")
        self.u_min, self.u_max = self.d_ref / self.d_max, self.d_ref / self.d_min
        self.use_table = bool(table)
        self._table = None

    @property
    def table(self):
        """The run's :class:`bilby_xG.distance_table.DistanceTable` (built
        on first use), or None when ``use_table`` is off."""
        if not self.__dict__.get("use_table", False):
            return None
        if self.__dict__.get("_table") is None:
            self._table = shared_table(self.d_ref, self.prior)
        return self._table

    def ln_prior(self, d):
        return self.prior.ln_prob(d)

    def ln_prior_u(self, u):
        """ln of the prior density of u."""
        with np.errstate(divide="ignore"):
            return self.prior.ln_prob(self.d_ref / u) + np.log(self.d_ref / u ** 2)

    def profile(self, a, b):
        """The u in the prior's range maximising u a - u^2 b / 2, and that
        maximum (elementwise)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        # b = <h, h> > 0; at b = 0 the best u is the prior's edge in a's sign
        u = a / np.maximum(b, 1e-300)
        np.clip(u, self.u_min, self.u_max, out=u)
        return u, u * (a - u * b / 2)

    def log_marginal(self, a, b):
        """ln int p(d) exp(u a - u^2 b / 2) dd (elementwise; ~220 prior
        evaluations each)."""
        return dm.log_marginal(a, b, self.d_ref, self.d_min, self.d_max, self.ln_prior)

    def sample(self, a, b, rng):
        """A distance from p(d) exp(u a - u^2 b / 2)."""
        return dm.sample_distance(float(a), float(b), self.d_ref, self.d_min, self.d_max,
                                  self.ln_prior, rng=rng)

    def nodes(self, lo, hi, sigma):
        """Gauss-Legendre nodes u on [lo, hi] (within the prior's range) and
        ln (weight x prior density of u): chunks at most DISTANCE_CHUNK sigma
        wide, and at most DISTANCE_RATIO u at small u."""
        lo = float(np.clip(lo, self.u_min, self.u_max))
        hi = float(np.clip(hi, self.u_min, self.u_max))
        if not hi > lo:
            hi = min(lo * (1 + DISTANCE_RATIO), self.u_max)
            lo = max(hi / (1 + DISTANCE_RATIO), self.u_min)
        step = DISTANCE_CHUNK * sigma
        switch = min(step / DISTANCE_RATIO, hi)
        edges = [lo]
        if switch > lo:
            n = int(np.ceil(np.log(switch / lo) / np.log1p(DISTANCE_RATIO)))
            edges = list(np.geomspace(lo, switch, n + 1))
        if hi > edges[-1] * (1 + 1e-12):
            n = int(np.ceil((hi - edges[-1]) / step))
            edges.extend(np.linspace(edges[-1], hi, n + 1)[1:])
        edges = np.asarray(edges)
        x, w = _LEGENDRE
        half = np.diff(edges)[:, None] / 2
        u = (edges[:-1, None] + half * (x + 1)).ravel()
        ln_q = (np.log(w) + np.log(half)).ravel() + self.ln_prior_u(u)
        return u, ln_q


class TimePhaseGrid:
    """The (tau, phase) grid of one point and its cells' masses (ln L + ln
    prior, or with ``distance`` (a :class:`DistancePrior`) the distance
    marginal + ln prior). ``rho_scale``: the grids' steps are for the SNR
    rho_scale times that of the data (the harmonics at d_ref).

    Building it computes z_m on the tau grid, the cut and the taus kept, and
    ``peak``, the best cell among those of the few taus with the highest
    bounds: (tau, phase, u, ln L there, <h, h> there), u the profile's
    (1 without the distance), enough to decide a rebuild. The cells
    themselves are computed on first use, in blocks of at most BLOCK, and
    kept only up to CACHE_CELLS (DISTANCE_CACHE_CELLS): the memory does not
    grow with their number."""

    def __init__(self, data, tau_lo, tau_hi, ln_time_prior, oversample_time=OVERSAMPLE_TIME,
                 oversample_phase=OVERSAMPLE_PHASE, threshold=THRESHOLD, distance=None,
                 rho_scale=1.0, mass_tolerance=None):
        self.data = data
        self.ln_time_prior = ln_time_prior
        self.distance = distance
        self.rho_scale = float(rho_scale)
        n_tau, n_phase = grid_sizes(data, tau_lo, tau_hi, oversample_time, oversample_phase,
                                    self.rho_scale)
        self.taus = np.linspace(tau_lo, tau_hi, _lattice_size(min(n_tau, MAX_TIMES)))
        self.step = self.taus[1] - self.taus[0]
        n_phase = max(MIN_PHASES, int(np.ceil(min(n_phase, MAX_PHASES))))
        self.phases = 2 * np.pi * np.arange(n_phase) / n_phase
        self.factors = data.phase_factors(self.phases)
        self.hh = data.h_inner_h(self.factors)

        trapezoid = np.ones(len(self.taus))
        trapezoid[[0, -1]] = 0.5
        with np.errstate(divide="ignore"):
            self.ln_w = ln_time_prior(self.taus) + np.log(self.step * trapezoid)

        z = data.z_on_grid(tau_lo, self.step, len(self.taus))
        ms = data.ms
        slack = np.pi / n_phase * np.sum(np.abs(ms[:, None] - ms[None, :]) * np.abs(data.H))
        hh_bound = max(self.hh.min() - slack, 0.0)
        bound = self._bound(np.sum(np.abs(z), axis=0), hh_bound) + self.ln_w
        top = np.argsort(bound)[-8:]
        a_top = self._a(z[:, top])
        if distance is None:
            u_top = np.ones_like(a_top)
            g = a_top - self.hh / 2 + self.ln_w[top, None]
        else:
            u_top, g = distance.profile(a_top, self.hh)
            g = g + self.ln_w[top, None]
        j, l = np.unravel_index(np.argmax(g), g.shape)
        lnl = float(g[j, l] - self.ln_w[top[j]])
        self.peak = (float(self.taus[top[j]]), float(self.phases[l]), float(u_top[j, l]),
                     lnl, float(self.hh[l]))
        if distance is None:
            best = float(g[j, l])
        else:
            best = self.ln_w[top[j]] + float(distance.log_marginal(a_top[j, l], self.hh[l]))
        self.cut = best - threshold
        if not np.isfinite(self.cut):  # a failed quadrature: keep every cell (exact, slower)
            logger.warning(f"non-finite best cell ({best}): no pruning")
            self.cut = -np.inf
        if mass_tolerance is None:  # the module's, read now (0: THRESHOLD instead)
            mass_tolerance = MASS_TOLERANCE
        if distance is not None and mass_tolerance and np.isfinite(self.cut):
            self.keep, self.cut = self._budget(bound, best, a_top, top, mass_tolerance)
        else:
            self.keep = np.flatnonzero(bound >= self.cut)
        # the kept taus' z: a copy if it is at most half of z, else compacted
        # in place (keep is increasing: a chunk's sources are at or after its
        # destination, and read before written)
        if 2 * len(self.keep) <= len(self.taus):
            z = z[:, self.keep]
        elif len(self.keep) < len(self.taus):
            for i in range(0, len(self.keep), TIME_CHUNK):
                rows = self.keep[i:i + TIME_CHUNK]
                z[:, i:i + len(rows)] = z[:, rows]
            z = z[:, :len(self.keep)]
        self.z = z
        self._stats = None
        self._cache = None

    def _budget(self, bound, best, a_top, top, tolerance):
        """The taus kept and the cells' cut (distance marginalisation): the
        taus left out, from the lowest bound up, hold at most tolerance / 2
        of the cells' sum (a tau's cells each at most exp(its bound)), and
        so do the kept taus' cells under the cut. The sum is bounded below
        by the best cell (``best``) or, with the run's distance table, by
        the cells of the top taus."""
        n_phase = len(self.phases)
        ref = best
        table = self.distance.table
        if table is not None:
            mass, held = table.cells(a_top.ravel(), np.tile(self.hh, len(top)))
            if held.any():
                mass = mass + np.repeat(self.ln_w[top], n_phase)
                ref = max(ref, _logsumexp(mass[held]))
        budget = ref + np.log(tolerance / 2)
        order = np.argsort(bound)
        total = np.logaddexp.accumulate(bound[order]) + np.log(n_phase)
        n_drop = int(np.searchsorted(total, budget, side="right"))
        kept = np.ones(len(bound), dtype=bool)
        kept[order[:n_drop]] = False
        keep = np.flatnonzero(kept)
        return keep, float(budget - np.log(max(len(keep) * n_phase, 1)))

    def _bound(self, a, b):
        """The largest ln L over the distance prior for a, b (ln L itself
        without distance marginalisation)."""
        if self.distance is None:
            return a - b / 2
        return self.distance.profile(a, b)[1]

    def _a(self, z):
        return np.real(z.T @ self.factors)

    def _cells(self, z):
        return self._a(z) - self.hh / 2

    def _rows(self):
        """Slices of keep's rows, at most BLOCK cells each."""
        rows = max(1, BLOCK // len(self.phases))
        return [slice(i, i + rows) for i in range(0, len(self.keep), rows)]

    def blocks(self):
        """(rows of keep, ln L + ln w) in blocks of at most BLOCK cells
        (without distance marginalisation; kept after the first pass if
        there are at most CACHE_CELLS)."""
        cache = self.__dict__.get("_blocks")
        if cache is not None:
            yield from cache
            return
        keep = len(self.keep) * len(self.phases) <= CACHE_CELLS
        out = []
        for s in self._rows():
            block = (s.start, self._cells(self.z[:, s]) + self.ln_w[self.keep[s], None])
            if keep:
                out.append(block)
            yield block
        if keep:
            self._blocks = out

    # --- distance marginalisation: the cells over the cut, in blocks -------

    def _distance_blocks(self):
        """Per block of keep's rows, the cells whose bound over the distance
        passes the cut: rows of keep, columns of phases, a, best u, bound."""
        for s in self._rows():
            a_block = self._a(self.z[:, s])
            u_block, g = self.distance.profile(a_block, self.hh)
            g += self.ln_w[self.keep[s], None]
            r, c = np.nonzero(g >= self.cut)
            yield r + s.start, c, a_block[r, c], u_block[r, c], g[r, c]

    def _distance_stats(self):
        """One pass over the cells: their number, the window in u and the
        narrowest conditional width (the nodes), the range of a (the
        tables), the best cell by the bound; the cells themselves (row,
        col, a, u, bound) if there are at most DISTANCE_CACHE_CELLS."""
        if self._stats is not None:
            return self._stats
        n, lo, hi, sigma_min = 0, np.inf, -np.inf, np.inf
        a_lo, a_hi = np.inf, -np.inf
        best = (-np.inf, 0, 0, 0.0)
        cached = []
        for row, col, a, u, bound in self._distance_blocks():
            if not len(a):
                continue
            n += len(a)
            sigma = 1 / np.sqrt(np.maximum(self.hh[col], 1e-300))
            lo = min(lo, float(np.min(u - K_SIGMA * sigma)))
            hi = max(hi, float(np.max(u + K_SIGMA * sigma)))
            sigma_min = min(sigma_min, float(sigma.min()))
            a_lo, a_hi = min(a_lo, float(a.min())), max(a_hi, float(a.max()))
            i = int(np.argmax(bound))
            if bound[i] > best[0]:
                best = (float(bound[i]), int(row[i]), int(col[i]), float(u[i]))
            if cached is not None:
                cached.append((row, col, a, u, bound))
                if n > DISTANCE_CACHE_CELLS:
                    cached = None
        if cached is not None:
            cached = tuple(np.concatenate([c[k] for c in cached]) if cached
                           else np.empty(0, dtype=int if k < 2 else float) for k in range(5))
        self._stats = dict(n=n, lo=lo, hi=hi, sigma=sigma_min, a_lo=a_lo, a_hi=a_hi, best=best,
                           cells=cached)
        return self._stats

    def _distance_nodes(self):
        """The shared Gauss-Legendre nodes in u (self.u_nodes), ln (weight x
        prior) and the per-phase tables of the cells' ln mass (None when the
        tables would not be much smaller than the cells)."""
        if "_nodes" not in self.__dict__:
            stats = self._distance_stats()
            self.u_nodes, ln_q = self.distance.nodes(stats["lo"], stats["hi"], stats["sigma"])
            table = None if self.distance.table is not None else \
                self._mass_table(ln_q, stats["a_lo"], stats["a_hi"], stats["n"])
            self._nodes = (ln_q, table)
        return self._nodes

    def _mass_table(self, ln_q, lo, hi, n_cells):
        """Per phase (b), the ln mass F(a) and its derivative on a grid in a
        over [lo, hi]; None when it would have more than TABLE_FRACTION of
        the cells' points."""
        b = self.hh
        sigma = 1 / np.sqrt(np.maximum(b.min(), 1e-300))
        n = int(np.ceil((hi - lo) * sigma / TABLE_STEP)) + 2
        if len(b) * n > min(TABLE_FRACTION * n_cells, TABLE_MAX):
            return None
        h = max((hi - lo) / (n - 1), 1e-12)
        f, df = np.empty(len(b) * n), np.empty(len(b) * n)
        rows = max(1, BLOCK // n)
        for i in range(0, len(b), rows):
            phases = b[i:i + rows]
            grid = np.broadcast_to(lo + h * np.arange(n), (len(phases), n))
            s = slice(i * n, (i + len(phases)) * n)
            f[s], df[s] = self._node_sums(grid.ravel(), np.repeat(phases, n), ln_q,
                                          derivative=True)
        return lo, h, n, f, df

    @staticmethod
    def _table_lookup(table, a, col):
        """The cells' (a, col) ln masses from the tables (cubic Hermite)."""
        lo, h, n, f, df = table
        x = (a - lo) / h
        j = np.clip(x.astype(np.int64), 0, n - 2)
        x -= j
        index = col * n + j
        f0, f1 = f[index], f[index + 1]
        d0, d1 = df[index] * h, df[index + 1] * h
        # cubic Hermite: f0 + x (d0 + x (3 (f1 - f0) - 2 d0 - d1 + x (2 (f0 - f1) + d0 + d1)))
        delta = f1 - f0
        out = 2 * (-delta) + d0 + d1
        out *= x
        out += 3 * delta - 2 * d0 - d1
        out *= x
        out += d0
        out *= x
        out += f0
        return out

    def _run_rows(self):
        """The run's distance table interpolated to this grid's phases (None
        without one)."""
        if "_run_rows_cache" not in self.__dict__:
            table = self.distance.table
            if table is None:
                self._run_rows_cache = None
            else:
                stats = self._distance_stats()
                self._run_rows_cache = table.rows(self.hh, stats["a_lo"], stats["a_hi"])
        return self._run_rows_cache

    def _distance_masses(self, row, col, a):
        """The cells' ln masses (+ ln w): from the run's distance table where
        it holds, else on the shared nodes."""
        rows = self._run_rows()
        if rows is not None:
            mass, held = self.distance.table.lookup(rows, a, col)
            if not held.all():
                out = ~held
                self.n_exact = getattr(self, "n_exact", 0) + int(out.sum())
                mass[out] = self._node_sums(a[out], self.hh[col[out]],
                                            self._distance_nodes()[0])[0]
            return mass + self.ln_w[self.keep[row]]
        ln_q, table = self._distance_nodes()
        if table is not None:
            mass = self._table_lookup(table, a, col)
        else:
            mass = self._node_sums(a, self.hh[col], ln_q)[0]
        return mass + self.ln_w[self.keep[row]]

    def _held(self):
        """The cached cells (distance), raising if there are too many."""
        cells = self._distance_stats()["cells"]
        if cells is None:
            raise MemoryError(f"{self._stats['n']} cells, over DISTANCE_CACHE_CELLS = "
                              f"{DISTANCE_CACHE_CELLS}: they are not held")
        return cells

    @property
    def cell_row(self):
        return self._held()[0]

    @property
    def cell_col(self):
        return self._held()[1]

    @property
    def cell_a(self):
        return self._held()[2]

    @property
    def cell_u(self):
        return self._held()[3]

    @property
    def cell_ln_mass(self):
        """The held cells' ln masses (distance marginalisation), on
        Gauss-Legendre nodes in u shared by the cells (computed on first
        use)."""
        if self._cache is None:
            row, col, a = self._held()[:3]
            self._cache = np.empty(len(a))
            for i in range(0, len(a), BLOCK):
                s = slice(i, i + BLOCK)
                self._cache[s] = self._distance_masses(row[s], col[s], a[s])
        return self._cache

    def _node_sums(self, a, b, ln_q, derivative=False):
        """ln sum_k q_k exp(u_k a - u_k^2 b / 2) for the pairs (a, b), and
        with ``derivative`` its derivative in a (the mean of u)."""
        u, u2 = self.u_nodes, self.u_nodes ** 2 / 2
        n = max(1, BLOCK // len(u))
        out = np.empty(len(a))
        mean = np.empty(len(a)) if derivative else None
        for i in range(0, len(a), n):
            s = slice(i, i + n)
            exponent = np.outer(a[s], u)
            exponent -= np.outer(b[s], u2)
            exponent += ln_q
            peak = exponent.max(axis=1)
            exponent -= peak[:, None]
            np.exp(exponent, out=exponent)
            total = exponent.sum(axis=1)
            out[s] = np.log(total) + peak
            if derivative:
                mean[s] = exponent @ u / total
        return out, mean

    def _tabulated_masses(self, ln_q):
        """The held cells' ln masses from per-phase tables in a (cubic
        Hermite); None when the tables would not be much smaller than the
        cells."""
        a, col = self.cell_a, self.cell_col
        table = self._mass_table(ln_q, float(np.min(a)), float(np.max(a)), len(a))
        return None if table is None else self._table_lookup(table, a, col)

    # --- every kept cell ------------------------------------------------------

    def _fits(self):
        """Whether every kept cell is held in memory."""
        if self.distance is not None:
            return self._distance_stats()["cells"] is not None
        return len(self.keep) * len(self.phases) <= CACHE_CELLS

    def _mass_blocks(self):
        """Every kept cell, in blocks: rows of keep, columns of phases, ln
        mass (ln L + ln w, or the distance marginal + ln w)."""
        if self.distance is not None:
            if self._fits():
                yield self.cell_row, self.cell_col, self.cell_ln_mass
                return
            for row, col, a, _, _ in self._distance_blocks():
                if len(a):
                    yield row, col, self._distance_masses(row, col, a)
            return
        n_phase = len(self.phases)
        for i, cells in self.blocks():
            row, col = np.divmod(np.arange(cells.size), n_phase)
            yield row + i, col, cells.ravel()

    def _all_cells(self):
        """Every kept cell: rows of keep, columns of phases, ln mass (only
        when they are held: see _fits)."""
        blocks = list(self._mass_blocks())
        return tuple(np.concatenate([b[k] for b in blocks]) for k in range(3))

    def best(self):
        """The tau and the phase of the best cell, its u (1 without distance
        marginalisation; with it, the best by the bound over u) and its ln L
        (maximised over u)."""
        if self.distance is not None:
            bound, r, c, u = self._distance_stats()["best"]
            row = self.keep[r]
            return (float(self.taus[row]), float(self.phases[c]), u,
                    float(bound - self.ln_w[row]))
        best, tau, phase, lnl = -np.inf, 0.0, 0.0, -np.inf
        for i, cells in self.blocks():
            j = np.unravel_index(np.argmax(cells), cells.shape)
            if cells[j] > best:
                row = self.keep[i + j[0]]
                best, tau, phase = cells[j], self.taus[row], self.phases[j[1]]
                lnl = cells[j] - self.ln_w[row]
        return float(tau), float(phase), 1.0, float(lnl)

    def log_marginal(self):
        if self.distance is None:
            total = _logsumexp(np.array([_logsumexp(cells) for _, cells in self.blocks()]))
        elif self._distance_stats()["n"] == 0:
            return -np.inf
        elif self._fits():
            total = _logsumexp(self.cell_ln_mass)
        else:
            total = _logsumexp(np.array([_logsumexp(mass) for _, _, mass in self._mass_blocks()]))
        return float(total - np.log(len(self.phases)))

    def _draw_cells(self, rng, n):
        """n cells drawn by their masses: rows of keep, columns of phases
        and ln (mass / total). With the cells held, from all of them at
        once; else a block by its total mass, then a cell inside it (the
        same distribution, two passes over the blocks)."""
        if self._fits():
            row, col, cells = self._all_cells()
            p = np.exp(cells - logsumexp(cells))
            chosen = rng.choice(len(cells), size=n, p=p / p.sum())
            with np.errstate(divide="ignore"):
                return row[chosen], col[chosen], np.log(p[chosen])
        totals = np.array([logsumexp(mass) for _, _, mass in self._mass_blocks()])
        total = logsumexp(totals)
        q = np.exp(totals - total)
        which = rng.choice(len(totals), size=n, p=q / q.sum())
        rows, cols, ln_p = np.empty(n, dtype=int), np.empty(n, dtype=int), np.empty(n)
        for k, (row, col, mass) in enumerate(self._mass_blocks()):
            here = np.flatnonzero(which == k)
            if not len(here):
                continue
            p = np.exp(mass - totals[k])
            chosen = rng.choice(len(mass), size=len(here), p=p / p.sum())
            rows[here], cols[here], ln_p[here] = row[chosen], col[chosen], mass[chosen] - total
        return rows, cols, ln_p

    def sample(self, rng, n_candidates=N_CANDIDATES):
        """One (tau, phase) from the conditional, by sampling-importance
        resampling of uniform jitters inside cells drawn from the grid, and
        with distance marginalisation a distance from its conditional there
        (else None)."""
        row, col, ln_p = self._draw_cells(rng, n_candidates)
        n_phase = len(self.phases)
        taus = self.taus[self.keep[row]] + (rng.uniform(size=n_candidates) - 0.5) * self.step
        phases = self.phases[col] + (rng.uniform(size=n_candidates) - 0.5) * 2 * np.pi / n_phase
        a, b = self.data.terms(taus, phases)
        with np.errstate(divide="ignore"):
            if self.distance is None:
                target = a - b / 2 + self.ln_time_prior(taus)
            else:
                target = self.distance.log_marginal(a, b) + self.ln_time_prior(taus)
            log_q = ln_p - np.log(self.step * 2 * np.pi / n_phase)
        log_w = target - log_q
        if not np.any(np.isfinite(log_w)):
            i = 0
        else:
            w = np.exp(log_w - np.max(log_w))
            i = rng.choice(n_candidates, p=w / w.sum())
        distance = None if self.distance is None else self.distance.sample(a[i], b[i], rng)
        return float(taus[i]), float(np.mod(phases[i], 2 * np.pi)), distance


class TimePhaseMarginalization:
    """Mixin for bilby's GravitationalWaveTransient and its subclasses: the
    likelihood marginalised over the coalescence time and the phase (see the
    module's docstring). The waveform generator must return the phase
    harmonics (:func:`bilby_xG.source.lal_binary_black_hole_phase_harmonics`).

    The time prior is ``priors["geocent_time"]``, or ``priors["<ifo>_time"]``
    for ``time_reference="<ifo>"``, with finite support (the window); the
    phase prior must be uniform on [0, 2 pi). Both are fixed in ``priors``
    (the time at the window's centre, the phase at 0), as bilby does, and
    drawn back for the posterior by
    :meth:`generate_posterior_sample_from_marginalized_likelihood`. With
    ``distance_marginalization``, the distance too (its prior on
    ``luminosity_distance``, with finite positive support; fixed in
    ``priors`` at the reference distance, by default its median, as bilby
    does). Not with calibration marginalisation.

    Parameters
    ==========
    interferometers, waveform_generator, priors, reference_frame, time_reference:
        As in :class:`bilby.gw.likelihood.GravitationalWaveTransient`.
    oversample_time, oversample_phase: float
        The grids' steps are the conditional widths over these.
    threshold: float
        Cells whose upper bound is this many nats below the best are left out.
    check_harmonics: dict, optional
        Parameters at which to measure the harmonics' sign and check that
        the strain is a sum of exp(i m phase) harmonics (two waveform
        calls); without it the sign is +1 (bilby's convention, LAL models).
    projection_time: float, optional
        The time (of the time reference) the harmonics are projected at
        (the response's antenna pattern and delay; default the window's
        centre, or the ``projection_point``'s time). A point whose best cell
        is more than RECENTRE from it is projected again there, at the cost
        of a second projection: setting it at the signal's time (e.g. a
        maximum-likelihood point) spares that for the posterior's points
        near that point's sky position. Exact either way.
    projection_point: dict, optional
        A point at the signal (e.g. a maximum-likelihood point): its time
        is the projection time (unless ``projection_time`` is given), and
        each point is projected at the time that moves its arrival times at
        the detectors to the projection point's, averaged with the
        detectors' timing weights (rho^2 f_rms^2 of the harmonics at the
        projection point): the best time of a point at another sky position
        moves by up to the detectors' light travel time, and would cost a
        second projection. Exact either way.
    distance_reference: float, optional
        The reference distance (Mpc), the strain's normalisation (default
        the distance prior's median). The grids' steps are for the SNR
        there and rebuilt when the best cell is louder: a distance about
        the posterior's spares that. Exact either way.
    **kwargs:
        Passed to the base likelihood.
    """

    def __init__(self, interferometers, waveform_generator, priors, reference_frame="sky",
                 time_reference="geocenter", oversample_time=OVERSAMPLE_TIME,
                 oversample_phase=OVERSAMPLE_PHASE, threshold=THRESHOLD,
                 check_harmonics=None, distance_marginalization=False,
                 projection_time=None, distance_reference=None, projection_point=None,
                 distance_table=False, **kwargs):
        for key in ("time_marginalization", "phase_marginalization",
                    "calibration_marginalization", "distance_marginalization_lookup_table"):
            if kwargs.pop(key, None) and key == "calibration_marginalization":
                raise NotImplementedError(f"{type(self).__name__} with {key}")
        if priors is None:
            raise ValueError("time and phase marginalisation need the priors")
        super().__init__(interferometers, waveform_generator, priors=priors,
                         reference_frame=reference_frame, time_reference=time_reference,
                         **kwargs)
        self.oversample_time = oversample_time
        self.oversample_phase = oversample_phase
        self.threshold = threshold
        self._time_key = ("geocent_time" if self.time_reference == "geocent"
                          else f"{self.time_reference}_time")

        time_prior = self.priors.get(self._time_key)
        if time_prior is None or isinstance(time_prior, (int, float)) or time_prior.is_fixed:
            raise ValueError(f"time marginalisation needs a prior on {self._time_key}")
        lo, hi = float(time_prior.minimum), float(time_prior.maximum)
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError(f"the prior on {self._time_key} must have finite support")
        self._time_prior = time_prior
        self._window = (lo, hi)
        self._t_mid = (lo + hi) / 2
        if projection_time is None and projection_point is not None:
            if self._time_key not in projection_point:
                raise ValueError(f"the projection point has no {self._time_key}")
            projection_time = projection_point[self._time_key]
        self._t_project = self._t_mid if projection_time is None else float(projection_time)
        if not lo <= self._t_project <= hi:
            raise ValueError(f"projection_time {self._t_project} is outside the window")
        self._projection_sky = None

        phase_prior = self.priors.get("phase")
        if not (isinstance(phase_prior, Uniform) and np.isclose(phase_prior.minimum, 0)
                and np.isclose(phase_prior.maximum, 2 * np.pi)):
            raise ValueError("phase marginalisation needs a uniform phase prior on [0, 2 pi)")

        self._distance = None
        if distance_marginalization:
            distance_prior = self.priors.get("luminosity_distance")
            if distance_prior is None or isinstance(distance_prior, (int, float)) \
                    or distance_prior.is_fixed:
                raise ValueError("distance marginalisation needs a prior on luminosity_distance")
            d_ref = (float(distance_prior.rescale(0.5)) if distance_reference is None
                     else float(distance_reference))
            self._distance = DistancePrior(distance_prior, d_ref, table=distance_table)

        priors[self._time_key] = self._t_mid
        priors["phase"] = 0.0
        self._marginalized_parameters.extend([self._time_key, "phase"])
        if self._time_key != "geocent_time":
            self._marginalized_parameters.append("geocent_time")
        if self._distance is not None:
            for key in ("redshift", "comoving_distance"):
                priors.pop(key, None)
            priors["luminosity_distance"] = self._distance.d_ref
            self._marginalized_parameters.append("luminosity_distance")

        self._harmonic_sign = 1
        if check_harmonics is not None:
            self._harmonic_sign = self.check_harmonics(check_harmonics)
        frequencies = self.interferometers[0].frequency_array
        self._delta_f = float(frequencies[1] - frequencies[0])
        if not np.allclose(frequencies, self._delta_f * np.arange(len(frequencies)),
                           rtol=0, atol=1e-9 * self._delta_f * len(frequencies)):
            raise ValueError("the frequency array must be k / duration")
        if projection_point is not None:
            self._set_projection_sky(projection_point)
        logger.info(
            f"Time ({self._time_key} {lo:.4f}-{hi:.4f}) and phase marginalised on "
            f"per-point grids (oversampling {oversample_time:g}, {oversample_phase:g}; "
            f"threshold {threshold:g} nats)")
        if self._distance is not None:
            logger.info(
                f"Distance marginalised over {self._distance.d_min:g}-{self._distance.d_max:g} "
                f"Mpc, reference distance {self._distance.d_ref:g} Mpc")

    @property
    def marginalizes_distance(self):
        return self._distance is not None

    #: bilby's per-detector ln L (bilby.gw.conversion) comes before the
    #: marginalised parameters are drawn: at the window's centre, phase 0 and
    #: d_ref it would mean nothing, so it is left out (bilby skips a
    #: non-callable one)
    compute_per_detector_log_likelihood = None

    def __repr__(self):
        return (f"{type(self).__name__}(interferometers={self.interferometers},\n\t"
                f"waveform_generator={self.waveform_generator},\n\t"
                f"time_and_phase_marginalization=True, "
                f"distance_marginalization={self.marginalizes_distance}, priors={self.priors})")

    # --- the point's harmonics and inner products ---------------------------

    def _project_harmonics(self, polarizations, keys, interferometer, parameters, index):
        """The detector's responses to the harmonics (n_m, len(index)), at
        the frequency indices ``index``. bilby's response is (F_+ h_+ + F_x
        h_x) c(f), c the delay and calibration, the same for every harmonic:
        one call, to h_+ = 1 and h_x = +-1 (the sign keeping F_+ +- F_x away
        from 0), gives c."""
        n = len(interferometer.frequency_array)
        f_plus, f_cross = (interferometer.antenna_response(
            parameters["ra"], parameters["dec"], parameters["geocent_time"],
            parameters["psi"], pol) for pol in ("plus", "cross"))
        sign = 1.0 if abs(f_plus + f_cross) >= abs(f_plus - f_cross) else -1.0
        if f_plus + sign * f_cross == 0:
            return np.zeros((len(keys), len(index)), dtype=complex)
        ones = np.ones(n, dtype=complex)
        c = self._compute_full_waveform(
            signal_polarizations=dict(plus=ones, cross=sign * ones),
            interferometer=interferometer, parameters=parameters)[index] / (f_plus + sign * f_cross)
        return np.array([c * (f_plus * polarizations[k]["plus"][index]
                              + f_cross * polarizations[k]["cross"][index]) for k in keys])

    def _fast_terms(self, interferometer):
        """The detector's terms for :meth:`_project_slice` (cached; None
        where bilby's get_detector_response is needed: not bilby's own
        Interferometer, a reference_time, a calibration model other than
        none or the cubic spline, a mask with gaps, or a likelihood that
        changes the projection): the mask's first and last + 1 indices,
        its frequencies, and the spline's interval slices and weights there
        (bilby's CubicSpline.get_calibration_factor, its a, b, c, d per
        frequency, constant node indices on each interval)."""
        cache = self.__dict__.setdefault("_fast_terms_cache", {})
        name = interferometer.name
        if name not in cache:
            cache[name] = self._make_fast_terms(interferometer)
        return cache[name]

    def _make_fast_terms(self, interferometer):
        from bilby.gw.detector import Interferometer
        from bilby.gw.detector.calibration import CubicSpline, Recalibrate
        cls = type(self)
        if not (FAST_RESPONSE
                and cls._project_harmonics is TimePhaseMarginalization._project_harmonics
                and cls._compute_full_waveform is GravitationalWaveTransient._compute_full_waveform
                and type(interferometer) is Interferometer
                and getattr(interferometer, "reference_time", None) is None
                and type(interferometer.calibration_model) in (Recalibrate, CubicSpline)):
            return None
        index = self._data_terms(interferometer)[0]
        if len(index) == 0 or index[-1] - index[0] + 1 != len(index):
            return None
        f = interferometer.frequency_array[index]
        model = interferometer.calibration_model
        spline = None
        if type(model) is CubicSpline:
            x = (np.log10(f) - model.log_spline_points[0]) / model.delta_log_spline_points
            previous = np.clip(np.floor(x).astype(int), a_min=0, a_max=model.n_points - 2)
            b = x - previous
            a = 1 - b
            c = (a ** 3 - a) / 6
            d = (b ** 3 - b) / 6
            edges = np.flatnonzero(np.diff(previous)) + 1
            starts = np.concatenate([[0], edges])
            stops = np.concatenate([edges, [len(f)]])
            spline = (model, [(int(previous[i]), int(i), int(j)) for i, j in zip(starts, stops)],
                      a, b, c, d)
        return int(index[0]), int(index[-1]) + 1, f, spline

    def _project_slice(self, polarizations, keys, interferometer, parameters, lo, hi, shift):
        """:meth:`_project_harmonics` on the frequency indices lo..hi (in the
        detector's mask), with the response computed there directly (see
        :meth:`_fast_terms`) and the phase exp(2 pi i f shift) in it."""
        start, _, f_all, spline = self._fast_terms(interferometer)
        f = f_all[lo - start:hi - start]
        ra, dec, t, psi = (parameters["ra"], parameters["dec"], parameters["geocent_time"],
                           parameters["psi"])
        f_plus = interferometer.antenna_response(ra, dec, t, psi, "plus")
        f_cross = interferometer.antenna_response(ra, dec, t, psi, "cross")
        dt = (t - interferometer.strain_data.start_time
              + interferometer.time_delay_from_geocenter(ra, dec, t))
        c = np.exp(-1j * 2 * np.pi * (dt - shift) * f)
        if spline is not None:
            model, intervals, a, b, cc, d = spline
            model.set_calibration_parameters(**parameters)
            delta = []
            for kind in ("amplitude", "phase"):
                nodes = np.array([model.params[f"{kind}_{i}"] for i in range(model.n_points)])
                coefficients = model.nodes_to_spline_coefficients.dot(nodes)
                out = np.empty(len(f))
                for i, j0, j1 in intervals:
                    j0, j1 = max(j0, lo - start), min(j1, hi - start)
                    if j1 <= j0:
                        continue
                    k = slice(j0, j1)
                    o = slice(j0 - (lo - start), j1 - (lo - start))
                    out[o] = (a[k] * nodes[i] + b[k] * nodes[i + 1]
                              + cc[k] * coefficients[i] + d[k] * coefficients[i + 1])
                delta.append(out)
            c *= (1 + delta[0]) * (2 + 1j * delta[1]) / (2 - 1j * delta[1])
        s = np.empty((len(keys), hi - lo), dtype=complex)
        for i, k in enumerate(keys):
            np.multiply(polarizations[k]["plus"][lo:hi], f_plus, out=s[i])
            s[i] += f_cross * polarizations[k]["cross"][lo:hi]
        s *= c
        return s

    def _reference_parameters(self, parameters, t_centre):
        """``parameters`` at phase 0 and the time ``t_centre`` (of the time
        reference), in the sky frame."""
        parameters = dict(parameters)
        parameters["phase"] = 0.0
        parameters[self._time_key] = t_centre
        if self._distance is not None:
            parameters["luminosity_distance"] = self._distance.d_ref
        parameters.update(self.get_sky_frame_parameters(parameters))
        return parameters

    # --- the projection time --------------------------------------------------

    def _relative_delays(self, ra, dec):
        """The detectors' delays from the time reference (s) for a source at
        (ra, dec), at the projection time (the Earth's rotation over the
        window moves them by < 1 ns)."""
        t = self._t_project
        delays = np.array([ifo.time_delay_from_geocenter(ra, dec, t)
                           for ifo in self.interferometers])
        if self.reference_ifo is not None:
            delays -= self.reference_ifo.time_delay_from_geocenter(ra, dec, t)
        return delays

    def _sky(self, parameters):
        """The point's (ra, dec), its time at the projection time."""
        sky = self.get_sky_frame_parameters(
            dict(parameters, **{self._time_key: self._t_project}))
        return float(sky["ra"]), float(sky["dec"])

    def _set_projection_sky(self, point):
        """The projection point's sky position, its delays and the
        detectors' timing weights there: rho^2 f_rms^2 of the harmonics, the
        inverse variances of the arrival times up to a common factor."""
        parameters = self._reference_parameters(point, self._t_project)
        polarizations = self.waveform_generator.frequency_domain_strain(parameters)
        if polarizations is None or not _is_harmonics(polarizations):
            raise ValueError("no harmonics at the projection point")
        keys = sorted(polarizations, key=int)
        weights = []
        for ifo in self.interferometers:
            index, _, w, f = self._data_terms(ifo)
            s = self._project_harmonics(polarizations, keys, ifo, parameters, index)
            weights.append(float(np.sum(np.abs(s) ** 2 * (w * f ** 2))))
        weights = np.array(weights)
        if not (np.all(np.isfinite(weights)) and weights.sum() > 0):
            raise ValueError(f"no signal at the projection point: timing weights {weights}")
        ra, dec = self._sky(point)
        self._projection_sky = (ra, dec)
        self._timing_weights = weights / weights.sum()
        self._projection_delays = self._relative_delays(ra, dec)
        logger.info(
            "Per-point projection times: timing weights "
            + ", ".join(f"{ifo.name} {w:.3f}"
                        for ifo, w in zip(self.interferometers, self._timing_weights)))

    def projection_centre(self, parameters):
        """The time (of the time reference) the point is projected at: the
        projection time, or with a projection point the time that moves the
        point's arrival times to the projection point's (weighted), within
        the window."""
        if self._projection_sky is None:
            return self._t_project
        shift = self._timing_weights @ (self._projection_delays
                                        - self._relative_delays(*self._sky(parameters)))
        lo, hi = self._window
        return float(np.clip(self._t_project + shift, lo, hi))

    def harmonic_data(self, parameters, polarizations=None, t_centre=None):
        """The point's :class:`HarmonicData`, projected at ``t_centre`` (by
        default :meth:`projection_centre`), the parameters there and the
        harmonics (None, None, None if the waveform failed)."""
        t_centre = self.projection_centre(parameters) if t_centre is None else float(t_centre)
        parameters = self._reference_parameters(parameters, t_centre)
        if polarizations is None:
            polarizations = self.waveform_generator.frequency_domain_strain(parameters)
        if polarizations is None:
            return None, parameters, None
        if not _is_harmonics(polarizations):
            raise TypeError("the waveform generator must return the phase harmonics "
                            "(e.g. bilby_xG.source.lal_binary_black_hole_phase_harmonics)")
        keys = sorted(polarizations, key=int)
        ms = np.array([int(k) for k in keys], dtype=float)
        if all(self._fast_terms(ifo) is not None for ifo in self.interferometers):
            return self._harmonic_data_fast(polarizations, keys, ms, parameters, t_centre)
        nonzero = np.zeros(len(self.interferometers[0].frequency_array), dtype=bool)
        for k in keys:
            for pol in ("plus", "cross"):
                nonzero |= polarizations[k][pol] != 0
        first, last = self._frequency_range
        x = np.zeros((len(keys), last - first), dtype=complex)
        H = np.zeros((len(keys), len(keys)), dtype=complex)
        f2 = norm = 0.0
        for ifo in self.interferometers:
            index, dw, w, f = self._data_terms(ifo)
            keep = nonzero[index]
            index, dw, w, f = index[keep], dw[keep], w[keep], f[keep]
            s = self._project_harmonics(polarizations, keys, ifo, parameters, index)
            x[:, index - first] += dw * s
            sw = s * w
            H += sw @ s.conj().T
            power = np.sum(np.abs(s) * np.abs(sw), axis=0)
            f2 += np.sum(power * f ** 2)
            norm += np.sum(power)
        f_rms = np.sqrt(f2 / norm) if norm > 0 else 1.0
        data = HarmonicData(ms, self._harmonic_sign, x, first, self._delta_f, H, f_rms,
                            offset=t_centre - self._t_mid, dd=self._data_norm)
        return data, parameters, polarizations

    def _harmonic_data_fast(self, polarizations, keys, ms, parameters, t_centre):
        """:meth:`harmonic_data` with the response on slices (every
        detector's :meth:`_fast_terms`): on the waveform's support (first to
        last nonzero frequency; zeros inside it add nothing), x holding the
        offset's phase."""
        first, last = self._frequency_range
        nonzero = np.zeros(last - first, dtype=bool)
        for k in keys:
            for pol in ("plus", "cross"):
                nonzero |= polarizations[k][pol][first:last] != 0
        support = np.flatnonzero(nonzero)
        x = np.zeros((len(keys), last - first), dtype=complex)
        H = np.zeros((len(keys), len(keys)), dtype=complex)
        f2 = norm = 0.0
        offset = t_centre - self._t_mid
        if len(support):
            s_lo, s_hi = first + int(support[0]), first + int(support[-1]) + 1
            for ifo in self.interferometers:
                _, dw, w, f = self._data_terms(ifo)
                start, stop = self._fast_terms(ifo)[:2]
                lo, hi = max(start, s_lo), min(stop, s_hi)
                if hi <= lo:
                    continue
                s = self._project_slice(polarizations, keys, ifo, parameters, lo, hi, offset)
                k = slice(lo - start, hi - start)
                x[:, lo - first:hi - first] += dw[k] * s
                sw = s * w[k]
                H += sw @ s.conj().T
                power = np.sum(s.real ** 2 + s.imag ** 2, axis=0) * w[k]
                f2 += np.dot(power, f[k] ** 2)
                norm += np.sum(power)
        f_rms = np.sqrt(f2 / norm) if norm > 0 else 1.0
        data = HarmonicData(ms, self._harmonic_sign, x, first, self._delta_f, H, f_rms,
                            offset=offset, dd=self._data_norm, shifted=True)
        return data, parameters, polarizations

    def _data_terms(self, interferometer):
        """The detector's frequency indices in its mask, conj(d) w, w (the
        inner product's 4 / (T S)) and the frequencies there (cached)."""
        cache = self.__dict__.setdefault("_data_terms_cache", {})
        if interferometer.name not in cache:
            index = np.flatnonzero(interferometer.frequency_mask)
            w = (4 / self.waveform_generator.duration
                 / interferometer.power_spectral_density_array[index])
            cache[interferometer.name] = (
                index, np.conj(interferometer.frequency_domain_strain[index]) * w, w,
                interferometer.frequency_array[index])
        return cache[interferometer.name]

    @property
    def _data_norm(self):
        """<d, d> over every detector's mask (cached)."""
        if "_data_norm_cache" not in self.__dict__:
            self._data_norm_cache = float(sum(
                np.sum(np.abs(dw) ** 2 / w) for dw, w in
                (self._data_terms(ifo)[1:3] for ifo in self.interferometers)))
        return self._data_norm_cache

    @property
    def _frequency_range(self):
        """The frequency indices of every detector's mask, first and last + 1
        (cached, as are _data_terms: the data, PSDs and masks are taken as
        fixed once the likelihood is used)."""
        if "_frequency_range_cache" not in self.__dict__:
            indices = np.concatenate([np.flatnonzero(ifo.frequency_mask)
                                      for ifo in self.interferometers])
            self._frequency_range_cache = (int(indices.min()), int(indices.max()) + 1)
        return self._frequency_range_cache

    def __getstate__(self):
        parent = getattr(super(), "__getstate__", None)
        state = dict(parent() if parent is not None else self.__dict__)
        for key in ("_data_terms_cache", "_frequency_range_cache", "_data_norm_cache",
                    "_fast_terms_cache"):
            state.pop(key, None)
        return state

    def _ln_time_prior(self, taus):
        return self._time_prior.ln_prob(self._t_mid + np.asarray(taus))

    def time_phase_grid(self, data, rho_scale=1.0):
        """The point's grid; raises :class:`Negligible` for a point too loud
        for the grids whose ln L is bounded below NEGLIGIBLE_LNL."""
        lo, hi = self._window
        n_tau, n_phase = grid_sizes(data, lo - self._t_mid, hi - self._t_mid,
                                    self.oversample_time, self.oversample_phase, rho_scale)
        if n_tau > MAX_TIMES or n_phase > MAX_PHASES:
            bound = data.upper_bound(self._distance)
            if bound < NEGLIGIBLE_LNL:
                raise Negligible(bound)
        return TimePhaseGrid(data, lo - self._t_mid, hi - self._t_mid, self._ln_time_prior,
                             self.oversample_time, self.oversample_phase, self.threshold,
                             distance=self._distance, rho_scale=rho_scale)

    def _grid(self, parameters):
        """The point's grid: projected again at its best cell if that is
        more than RECENTRE from the projection time, and rebuilt for the SNR
        at the best cell's distance if that is over RHO_REBUILD times the
        one the grid is for, or under 1 / RHO_SHRINK times it (the SNR at u
        plus a conditional width: see RHO_SHRINK); None if the waveform
        failed."""
        data, reference, polarizations = self.harmonic_data(parameters)
        if data is None:
            return None, None
        if not (np.all(np.isfinite(data.H)) and np.all(np.isfinite(data.x))):
            logger.warning(f"non-finite waveform at {parameters}: ln L = -inf")
            return None, None
        rho_scale = 1.0
        grid = self.time_phase_grid(data, rho_scale)
        for _ in range(MAX_REBUILDS):
            # the peak (the best cell of the taus with the highest bounds),
            # not the best of every cell: a grid rebuilt never holds its cells
            tau, _, u, lnl, b = grid.peak
            recentre = abs(tau - data.offset) > RECENTRE and lnl > RECENTRE_LNL
            louder = u > RHO_REBUILD * rho_scale
            needed = RHO_MARGIN * (u + 1 / np.sqrt(max(b, 1e-300)))
            quieter = self._distance is not None and RHO_SHRINK * needed < rho_scale
            if not (recentre or louder or quieter):
                break
            if recentre:
                data, reference, _ = self.harmonic_data(
                    parameters, polarizations=polarizations, t_centre=self._t_mid + tau)
            if louder:
                rho_scale = RHO_MARGIN * u
            elif quieter:
                rho_scale = needed
            grid = self.time_phase_grid(data, rho_scale)
        return grid, reference

    # --- the likelihood ------------------------------------------------------

    def log_likelihood_ratio(self, parameters=None):
        try:
            grid, _ = self._grid(_fallback_to_parameters(self, parameters))
        except Negligible as point:
            return point.bound
        if grid is None:
            return np.nan_to_num(-np.inf)
        return grid.log_marginal()

    def log_likelihood_ratio_at(self, parameters, taus, phases, t_centre=None):
        """ln L ratio, not marginalised, at the times ``window centre + taus``
        (of the time reference) and the phases (and the parameters'
        luminosity_distance), from the harmonics projected at ``t_centre``
        (by default :meth:`projection_centre`)."""
        parameters = _fallback_to_parameters(self, parameters)
        data, _, _ = self.harmonic_data(parameters, t_centre=t_centre)
        u = 1.0
        if self._distance is not None:
            u = self._distance.d_ref / float(parameters["luminosity_distance"])
        return data.log_likelihood_ratio(np.asarray(taus, dtype=float),
                                         np.asarray(phases, dtype=float), u=u)

    def calculate_snrs(self, waveform_polarizations, interferometer, return_array=True,
                       parameters=None):
        """bilby's, for the strain at the parameters' own time and phase
        (the harmonics, generated at that phase, summed)."""
        return super().calculate_snrs(sum_harmonics(waveform_polarizations), interferometer,
                                      return_array=return_array, parameters=parameters)

    def generate_posterior_sample_from_marginalized_likelihood(self, parameters=None):
        """The parameters with the time (of the time reference, and the
        geocentre time) and the phase drawn from their conditional (and the
        distance, with distance marginalisation)."""
        from bilby.core.utils import random
        parameters = copy.deepcopy(_fallback_to_parameters(self, parameters))
        try:
            grid, reference = self._grid(parameters)
        except Negligible:
            grid = None
        if grid is None:
            return parameters
        tau, phase, distance = grid.sample(random.rng)
        parameters[self._time_key] = self._t_mid + tau
        parameters["geocent_time"] = reference["geocent_time"] + tau - grid.data.offset
        parameters["phase"] = phase
        if distance is not None:
            parameters["luminosity_distance"] = distance
        return parameters

    # --- checks --------------------------------------------------------------

    def check_harmonics(self, parameters, phase=0.7):
        """The sign s with which the waveform generator's harmonics go as
        exp(i s m phase), checked at ``parameters`` (two waveform calls);
        raises if neither sign holds to HARMONIC_TOLERANCE."""
        p0 = dict(parameters, phase=0.0)
        p1 = dict(parameters, phase=phase)
        h0 = copy.deepcopy(self.waveform_generator.frequency_domain_strain(p0))
        h1 = self.waveform_generator.frequency_domain_strain(p1)
        scale = max(np.max(np.abs(h[k])) for h in h0.values() for k in ("plus", "cross"))
        errors = {}
        for sign in (1, -1):
            errors[sign] = max(
                np.max(np.abs(h1[m][k] - np.exp(1j * sign * int(m) * phase) * h0[m][k]))
                for m in h0 for k in ("plus", "cross")) / scale
        sign = min(errors, key=errors.get)
        if errors[sign] > HARMONIC_TOLERANCE:
            raise ValueError(f"the strain is not a sum of exp(i m phase) harmonics: "
                             f"relative errors {errors}")
        worst = max(h0, key=lambda m: max(
            np.max(np.abs(h1[m][k] - np.exp(1j * sign * int(m) * phase) * h0[m][k]))
            for k in ("plus", "cross")))
        message = (f"Phase harmonics exp({'+' if sign > 0 else '-'}i m phase), "
                   f"relative error {errors[sign]:.1e} (largest in |m| = {worst})")
        if errors[sign] > HARMONIC_WARNING:
            logger.warning(message + ": with XHM's (3, 2) mode, LAL's rounding noise "
                           "(see bilby_xG.source.lal_binary_black_hole_phase_harmonics)")
        else:
            logger.info(message)
        return sign


class TimePhaseMarginalizedGravitationalWaveTransient(
        TimePhaseMarginalization, GravitationalWaveTransient):
    """bilby's transient likelihood (its detectors' response), marginalised
    over time and phase: see :class:`TimePhaseMarginalization`."""


class TimePhaseMarginalizedGravitationalWaveTransientNextGeneration(
        TimePhaseMarginalization, GravitationalWaveTransientNextGeneration):
    """:class:`bilby_xG.likelihood.GravitationalWaveTransientNextGeneration`
    (the frequency-dependent response, each harmonic with its own |m|'s
    time-frequency map) marginalised over time and phase: see
    :class:`TimePhaseMarginalization`. The response is that at the window's
    centre, shifted in time by a phase only; not with ``geocent_time_offset``.
    Untested: it needs bilby_xG's own parameter conversion (the response's
    time-frequency map reads ``chi_1``, ``chi_2``)."""

    def _project_harmonics(self, polarizations, keys, interferometer, parameters, index):
        return np.array([self._compute_full_waveform(
            signal_polarizations={k: polarizations[k]}, interferometer=interferometer,
            parameters=parameters)[index] for k in keys])
