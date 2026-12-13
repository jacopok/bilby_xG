# Licensed under an MIT style license -- see LICENSE

"""Time, phase and distance marginalisation of the mode-by-mode
relative-binning likelihood.

:mod:`bilby_xG.time_phase_marginalization` works on the full frequency grid
(a chirp-z transform over every frequency): impossible for the hours-long
BNS signals of the third-generation detectors, which use relative binning.
This module marginalises the relative-binning likelihood itself,
:class:`~bilby_xG.likelihood.RelativeBinningGravitationalWaveTransientNextGenerationModebyMode`
(either ``precessing_scheme``), without changing it: the marginal is the
integral of the very function the sampler would otherwise explore.
:class:`RelativeBinningMarginalization` evaluates it point by point (numpy;
also the posterior draws), :class:`BatchedRelativeBinningMarginalization`
for whole batches (JAX, on
:class:`~bilby_xG.batched.BatchedRelativeBinningLikelihood`).

**Time.** The likelihood evaluates each mode's response at the bin edges
over the fiducial's, and linearises it in each bin b (edge values p, q, width
w): with ``precessing_scheme="ratio"``, r0 = (p + q) / 2, r1 = (q - p) / w;
with ``"split"``, p and q are the fast factor's ratio, and the slow factor's
linearisation c0 + c1 (f - f_c) multiplies it, r0 = c0 (p + q) / 2,
r1 = c1 (p + q) / 2 + c0 (q - p) / w. Either way

    r0 = A_p p + A_q q,    r1 = B_p p + B_q q.

A shift tau of the coalescence time multiplies the template by
exp(-2 pi i f tau), so each edge value by exp(-2 pi i f_e tau). (The
response's own change over tau, from the Earth's rotation and orbit, is left
out, as in the full-grid version: the delay's drift, ~1.5e-6 s/s, stretches
the time axis by ~1.5e-6, which moves ln L at a point off the peak by ~1e-6
nats per microsecond of tau, and the marginal by ~1e-6 nats.) The
summary-data contraction is linear in conj(r0), conj(r1), so

    <d, h>(tau) = sum_m z_m(tau),   z_m(tau) = sum_e G_{m,e} exp(2 pi i f_e tau),

a non-uniform Fourier sum over the ~1000 edges, with G_{m,e} = conj(p)
(a0 A_p* + a1 B_p*) from the bin on the edge's right and conj(q) (a0 A_q* +
a1 B_q*) from the one on its left. <h, h> is bilinear in the edge values:
its p p'* and q q'* terms do not change with tau, its p q'* and q p'* terms
get exp(+-2 pi i w_b tau),

    H_mm'(tau) = H0 + sum_b [C+_b exp(2 pi i w_b tau) + C-_b exp(-2 pi i w_b tau)]

(:func:`harmonic_coefficients`). The true <h, h> does not depend on tau;
relative binning's does, by ~(2 pi w tau)^2 / 6, its own error: kept, so that
this is exactly the explicit likelihood at every tau.

**Phase.** Each mode key "l,m" (for a precessing source the coprecessing m)
goes as exp(i s |m| phase): s = +1 for bilby_xG's mlgw_bns sources, aligned
and precessing, to 1e-13 (in the split scheme, the fast factor carries it).
It is measured against the wrapped likelihood when the marginal is built,
which raises if the strain is not such a sum. With the keys grouped by |m|

    ln L(tau, phase, u) = u Re sum_m exp(-i s m phase) z_m(tau)
                          - u^2 / 2 Re sum_mm' exp(i s (m - m') phase) H_mm'(tau),

u = d_ref / d_L. A shift of the phase by 2 pi k / M (M the dominant |m|)
multiplies harmonic m by exp(-i s m 2 pi k / M): for M = 2, odd m change sign.
The likelihood's images phase + 2 pi k / M (for a BNS the phase + pi of the
(2, 2) mode, split only by the odd-m modes) are evaluated on the same cells
as phase, from the same z and H ("folding"): one peak to find and one grid,
however many images.

**The peak.** At third-generation SNRs the conditional of (tau, phase) is
microseconds by milliradians, so the integral is done about its peak:

1. tau: |z_M(tau)| of the loudest |m| (the phase-profiled dominant
   harmonic) on a coarse grid over ``search_half_width`` about the projection
   time, then refined;
2. phase: exp(-i s M phase) z_M real and positive gives M candidates, 2 pi / M
   apart, each refined by Newton's method on ln L (all modes, at the
   profiled u), which also gives its Hessian.

The projection time is the fiducial's arrival time at the first
interferometer, less the point's own delay (the geocentre time of a sky mode
across the Earth differs by up to 21 ms).

**Quadrature** about the best peak, folded over the M images. The image of
the best peak is checked against the other candidates' own peaks: a
candidate more than ``image_tolerance`` conditional widths from every image
(and within ``threshold`` nats of the best) gets its own grid, and takes the
place of the image it is near, if any. The rules, in coordinates that follow
the tau-phase correlation (rows in tau over the phase-marginal width; in each
row, phases about the row's conditional peak over the conditional width):

* ``"gauss-hermite"`` (default): ``n_gh`` x ``n_gh`` nodes. At the peaks of
  the posterior's live points it is within 2e-6 nats of a dense trapezoid
  at n = 6 (checked on ET-Delta BNS runs at SNR 290-710);
* ``"trapezoid"``: steps of the widths over ``oversample``, over
  +-``n_sigma`` widths (spectrally accurate for a smooth peak); also the
  grid of the posterior draws.

A point whose best peak has no negative-definite Hessian (one the data
disfavour, its ln L far from a Gaussian: early live points only) gets the
nominal widths (:meth:`PointData.nominal_widths`): numpy integrates it over
the whole phase circle by the trapezoid, JAX by its Gauss-Hermite rule about
the peak and its image only.

**Distance.** With ``distance_marginalization``, each cell's integral over
u = d_ref / d_L of the prior times exp(u a - u^2 b / 2) (Gauss-Legendre).

The result is the marginal over the peaks found. A point whose peak is
farther than ``search_half_width`` from the projection time, or whose
likelihood has a further peak the M candidates miss, gets a lower value;
so, at points far from the Gaussian regime, does the quadrature. Such points
are far below the likelihood of the posterior (the templates near it are
aligned with the fiducial, and their peaks are Gaussian to 1/SNR^2), so the
likelihood contours that carry the evidence are those of the exact
marginal; and relative binning is not accurate there anyway (its <h, h>
error grows as (w_b tau)^2).

Posterior samples: (tau, phase) by sampling-importance resampling of
uniform jitters inside the cells of the trapezoid grid, the distance from
its exact conditional there.
"""
import copy
import time as _time

import numpy as np
from bilby.core.likelihood import Likelihood
from bilby.core.prior import Uniform
from bilby.core.utils import logger, speed_of_light
from scipy.special import logsumexp, roots_legendre

from .batched import BatchedRelativeBinningLikelihood

#: the quadrature: Gauss-Hermite nodes per dimension; the trapezoid's
#: oversampling of the conditional widths and half-width (widths)
QUADRATURE = "gauss-hermite"
N_GH = 10
OVERSAMPLE = 2.0
N_SIGMA = 8.0
#: candidates this many nats below the best are left out
THRESHOLD = 40.0
#: a candidate this far (conditional widths) from every image of the best
#: peak has a grid of its own; one this near an image takes its place
IMAGE_TOLERANCE = 1.0
IMAGE_OVERLAP = 16.0
#: the peak search: half-width (s) about the projection time (the peaks of a
#: merger-referenced waveform spread over ~11 ms midway through an ET-Delta
#: BNS run), coarse step (in 1 / the band holding all
#: but BAND_TAIL of |G_M|: |z_M| varies no faster), refinements and Newton
#: iterations; JAX: the number of coarse points (steps ~80 us over +-20 ms)
SEARCH_HALF_WIDTH = 20e-3
COARSE_STEP = 1 / 4
BAND_TAIL = 0.01
MAX_COARSE = 2 ** 14
N_COARSE = 160
#: JAX: the coarse grid's inner factor (see _marginal), the search's
#: refinements (from ~0.25 ms to ~0.2 us) and Newton's steps (from the
#: search's point, within ~0.1 widths of the peak)
COARSE_INNER = 16
JAX_REFINEMENTS = 5
JAX_NEWTON_STEPS = 3
REFINEMENTS = 12
NEWTON_STEPS = 8
#: the fallback grid's most phases (the whole circle)
MAX_PHASES = 2 ** 14
#: distance: window (conditional widths about the cells' best u), chunk
#: width (widths), relative chunk width at small u, nodes per chunk (numpy);
#: Gauss-Legendre nodes in ln u (JAX)
K_SIGMA = 10.0
DISTANCE_CHUNK = 3.0
DISTANCE_RATIO = 0.25
DISTANCE_NODES = 8
N_DISTANCE_JAX = 40
#: posterior draws: candidates per sample (SIR), points of the distance's
#: inverse-CDF grid
N_CANDIDATES = 64
N_DISTANCE_GRID = 4000

_LEGENDRE = roots_legendre(DISTANCE_NODES)

TIME_OFFSET = "geocent_time_offset"
TIME_ORIGIN = "time_origin"


def _key_m(key):
    return abs(int(str(key).split(",")[1]))


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


# -- the harmonics' coefficients (numpy or JAX) --------------------------


def ratio_scheme_coefficients(widths):
    """(A_p, A_q, B_p, B_q) of ``precessing_scheme="ratio"``: r0 = (p + q) / 2,
    r1 = (q - p) / w."""
    return 0.5, 0.5, -1 / widths, 1 / widths


def split_scheme_edge_coefficients(slow, widths):
    """(A_p, A_q, B_p, B_q) of ``precessing_scheme="split"`` (p, q the fast
    factor's ratio at the edges; ``slow`` at the edges, last axis):
    r0 = c0 (p + q) / 2, r1 = c1 (p + q) / 2 + c0 (q - p) / w."""
    c0 = 0.5 * (slow[..., 1:] + slow[..., :-1])
    c1 = (slow[..., 1:] - slow[..., :-1]) / widths
    return c0 / 2, c0 / 2, c1 / 2 - c0 / widths, c1 / 2 + c0 / widths


def harmonic_coefficients(xp, P, Q, Ap, Aq, Bp, Bq, a0, a1, b0, b1, b2, onehot):
    """G (n_groups, n_edges), H0 (n_groups, n_groups) and C+, C- (n_groups,
    n_groups, n_bins) of one point (see the module's docstring), from the
    edge values P, Q (detector, mode, bin), the coefficients A, B
    (broadcastable to them), the summary data a0, a1 (detector, mode, bin)
    and b0, b1, b2 (detector, mode, mode, bin), and ``onehot`` (mode, group)
    grouping the modes by |m|. ``xp``: numpy or jax.numpy."""
    conj = xp.conj
    X, Y, V, W = Ap * P, Aq * Q, Bp * P, Bq * Q
    cX, cY, cV, cW = conj(X), conj(Y), conj(V), conj(W)
    gp = xp.sum(conj(P) * (a0 * conj(Ap) + a1 * conj(Bp)), axis=0)
    gq = xp.sum(conj(Q) * (a0 * conj(Aq) + a1 * conj(Bq)), axis=0)
    zeros = xp.zeros_like(gp[:, :1])
    G = xp.concatenate([gp, zeros], axis=1) + xp.concatenate([zeros, gq], axis=1)

    def S(c, x, y):
        return xp.einsum("ikjb,ikb,ijb->kjb", c, x, y)

    H0 = xp.sum(S(b0, X, cX) + S(b0, Y, cY) + S(b1, X, cV) + S(b1, Y, cW) + S(b1, V, cX)
                + S(b1, W, cY) + S(b2, V, cV) + S(b2, W, cW), axis=-1)
    Cp = S(b0, X, cY) + S(b1, X, cW) + S(b1, V, cY) + S(b2, V, cW)
    Cm = S(b0, Y, cX) + S(b1, Y, cV) + S(b1, W, cX) + S(b2, W, cV)
    G = onehot.T @ G
    H0 = onehot.T @ H0 @ onehot
    Cp = xp.einsum("kjb,kg,jh->ghb", Cp, onehot, onehot)
    Cm = xp.einsum("kjb,kg,jh->ghb", Cm, onehot, onehot)
    return G, H0, Cp, Cm


# -- one point ------------------------------------------------------------


class Peak:
    """A peak of ln L(tau, phase) at fixed u: position, Hessian, ln L."""

    def __init__(self, tau, phase, hessian, lnl):
        self.tau, self.phase, self.hessian, self.lnl = tau, phase, hessian, lnl

    def widths(self):
        """sigma_tau (phase-marginal), sigma_phase (conditional) and the
        slope of the conditional phase peak in tau; None if the Hessian is
        not negative definite."""
        h = -self.hessian
        if not (h[0, 0] > 0 and h[1, 1] > 0 and np.linalg.det(h) > 0):
            return None
        cov = np.linalg.inv(h)
        return np.sqrt(cov[0, 0]), 1 / np.sqrt(h[1, 1]), -h[0, 1] / h[1, 1]

    def distance_to(self, tau, phase):
        """The Mahalanobis distance (this peak's Hessian) to (tau, phase),
        the phase difference wrapped; inf without a negative-definite
        Hessian."""
        if self.widths() is None:
            return np.inf
        d = np.array([tau - self.tau, _wrap(phase - self.phase)])
        return float(np.sqrt(max(d @ (-self.hessian) @ d, 0.0)))


class PointData:
    """The harmonics of one point: G (n_m, n_edges) for z_m, the H pieces,
    the edges' frequencies, the bins' widths; ``t_project``, the time (of
    the sampled time parameter) tau counts from."""

    def __init__(self, ms, sign, f_edges, G, H0, Cp, Cm, widths, t_project=0.0):
        self.ms, self.sign = ms, sign
        self.f, self.G = f_edges, G
        self.H0, self.Cp, self.Cm, self.w = H0, Cp, Cm, widths
        self.t_project = float(t_project)
        self.dominant = int(np.argmax(np.diag(H0).real))

    def z(self, taus, derivatives=0):
        """z_m(tau) (n_m, len(taus)) and, with derivatives = k, its first k
        derivatives in tau as well (a list)."""
        taus = np.atleast_1d(np.asarray(taus, float))
        e = np.exp(2j * np.pi * np.outer(self.f, taus))
        out = [self.G @ e]
        twopif = 2j * np.pi * self.f
        g = self.G
        for _ in range(derivatives):
            g = g * twopif
            out.append(g @ e)
        return out if derivatives else out[0]

    def z_dominant(self, taus):
        taus = np.atleast_1d(np.asarray(taus, float))
        return self.G[self.dominant] @ np.exp(2j * np.pi * np.outer(self.f, taus))

    def H(self, taus):
        """H_mm'(tau) (len(taus), n_m, n_m)."""
        taus = np.atleast_1d(np.asarray(taus, float))
        e = np.exp(2j * np.pi * np.outer(taus, self.w))
        n = len(self.ms)
        out = e @ self.Cp.reshape(n * n, -1).T + e.conj() @ self.Cm.reshape(n * n, -1).T
        return self.H0[None] + out.reshape(len(taus), n, n)

    def phase_factors(self, phases):
        """exp(-i s m phase) (n_m, len(phases))."""
        return np.exp(-1j * self.sign * np.outer(self.ms, np.atleast_1d(phases)))

    def terms(self, taus, phases):
        """a = Re <d, h> and b = <h, h> at the pairs (taus[i], phases[i])."""
        taus, phases = np.atleast_1d(taus), np.atleast_1d(phases)
        factors = self.phase_factors(phases)
        a = np.real(np.sum(self.z(taus) * factors, axis=0))
        H = self.H(taus)
        b = np.real(np.einsum("mt,tmn,nt->t", factors.conj(), H, factors))
        return a, b

    def row_terms(self, taus, phases, shifts=(0.0,)):
        """a and b on rows, (n_shifts, n_rows, n_cols): ``taus`` (n_rows,),
        ``phases`` (n_rows, n_cols), each phase shifted by each of
        ``shifts`` (z and H once per row, for every shift)."""
        z = self.z(taus)
        H = self.H(taus)
        f = np.exp(-1j * self.sign * self.ms[:, None, None] * np.asarray(phases)[None])
        zf = z[:, :, None] * f
        hf = np.einsum("mrc,rmn,nrc->mnrc", f.conj(), H, f)
        a, b = [], []
        for shift in shifts:
            c = np.exp(-1j * self.sign * self.ms * shift)
            a.append(np.real(np.einsum("m,mrc->rc", c, zf)))
            b.append(np.real(np.einsum("mn,mnrc->rc", np.outer(c.conj(), c), hf)))
        return np.array(a), np.array(b)

    def log_likelihood_ratio(self, taus, phases, u=1.0):
        a, b = self.terms(taus, phases)
        return u * a - u ** 2 * b / 2

    # -- the peak --------------------------------------------------------

    def bandwidth(self):
        """The band holding all but BAND_TAIL of |G_M| (Hz)."""
        weights = np.abs(self.G[self.dominant])
        cdf = np.cumsum(weights) / max(np.sum(weights), 1e-300)
        lo = self.f[min(np.searchsorted(cdf, BAND_TAIL / 2), len(self.f) - 1)]
        hi = self.f[min(np.searchsorted(cdf, 1 - BAND_TAIL / 2), len(self.f) - 1)]
        return max(hi - lo, 1e-3)

    def nominal_widths(self, u=1.0):
        """sigma_tau and sigma_phase from H (as the full-grid version sets
        its steps): 1 / (2 pi f_rms rho) and 1 / (m_rms rho)."""
        power = np.diag(self.H0).real
        rho = max(u * np.sqrt(max(np.sum(power), 0.0)), 1.0)
        weights = np.abs(self.G[self.dominant])
        f_rms = np.sqrt(np.sum(weights * self.f ** 2) / max(np.sum(weights), 1e-300))
        m_rms = np.sqrt(np.sum(self.ms ** 2 * power) / max(np.sum(power), 1e-300))
        return 1 / (2 * np.pi * max(f_rms, 1e-3) * rho), 1 / (max(m_rms, 1.0) * rho)

    def search_tau(self, tau_0, half_width):
        """The tau maximising |z_M| within half_width of tau_0."""
        step = max(COARSE_STEP / self.bandwidth(), half_width / MAX_COARSE)
        n = int(np.ceil(half_width / step))
        taus = tau_0 + step * np.arange(-n, n + 1)
        centre = taus[int(np.argmax(np.abs(self.z_dominant(taus))))]
        for _ in range(REFINEMENTS):
            taus = centre + step * np.linspace(-1, 1, 9)
            centre = taus[int(np.argmax(np.abs(self.z_dominant(taus))))]
            step /= 4
        return float(centre)

    def derivatives(self, tau, phase, u):
        """ln L, gradient and Hessian in (tau, phase) at u, a and b (H's own
        tau dependence, ~(w tau)^2, left out of the derivatives)."""
        z, z1, z2 = (x[:, 0] for x in self.z([tau], derivatives=2))
        f = self.phase_factors([phase])[:, 0]
        sm = self.sign * self.ms
        H = self.H([tau])[0]
        dm = sm[:, None] - sm[None, :]
        E = np.exp(1j * dm * phase) * H
        a = np.real(np.sum(f * z))
        b = np.real(np.sum(E))
        lnl = u * a - u ** 2 * b / 2
        g_t = u * np.real(np.sum(f * z1))
        g_p = u * np.real(np.sum(-1j * sm * f * z)) - u ** 2 / 2 * np.real(np.sum(1j * dm * E))
        h_tt = u * np.real(np.sum(f * z2))
        h_tp = u * np.real(np.sum(-1j * sm * f * z1))
        h_pp = u * np.real(np.sum(-(sm ** 2) * f * z)) + u ** 2 / 2 * np.real(np.sum(dm ** 2 * E))
        return lnl, np.array([g_t, g_p]), np.array([[h_tt, h_tp], [h_tp, h_pp]]), a, b

    def newton(self, tau, phase, u_of=None):
        """Newton's method on ln L(tau, phase) at the profiled u
        (``u_of(a, b)``, else 1); returns the :class:`Peak` and its u."""
        u = 1.0
        for _ in range(NEWTON_STEPS):
            if u_of is not None:
                u = float(u_of(*self.derivatives(tau, phase, u)[3:]))
            lnl, g, h, a, b = self.derivatives(tau, phase, u)
            if not (h[0, 0] < 0 and h[1, 1] < 0 and np.linalg.det(h) > 0):
                break
            step = -np.linalg.solve(h, g)
            tau, phase = tau + step[0], phase + step[1]
            if abs(step[0]) * np.sqrt(-h[0, 0]) < 1e-6 and abs(step[1]) * np.sqrt(-h[1, 1]) < 1e-6:
                break
        if u_of is not None:
            u = float(u_of(*self.derivatives(tau, phase, u)[3:]))
        lnl, g, h, a, b = self.derivatives(tau, phase, u)
        return Peak(tau, float(np.mod(phase, 2 * np.pi)), h, lnl), u


class Grid:
    """Cells of one point: tau, phase, a, b, ln of the cell's weight (time
    prior times the cell's area, over 2 pi) and, for the trapezoid, the
    steps (the cell's extent, for the posterior draws)."""

    def __init__(self, taus, phases, a, b, ln_w, h_tau=None, h_phase=None):
        self.taus, self.phases, self.a, self.b = taus, phases, a, b
        self.ln_w, self.h_tau, self.h_phase = ln_w, h_tau, h_phase

    @classmethod
    def concatenate(cls, grids):
        def cat(name):
            values = [getattr(g, name) for g in grids]
            return None if any(v is None for v in values) else np.concatenate(values)
        return cls(*(cat(n) for n in ("taus", "phases", "a", "b", "ln_w", "h_tau", "h_phase")))


class Component:
    """A grid's centre and widths and the image shifts it is evaluated at."""

    def __init__(self, tau, phase, s_tau, s_phase, slope, shifts, full_circle=False):
        self.tau, self.phase = tau, phase
        self.s_tau, self.s_phase, self.slope = s_tau, s_phase, slope
        self.shifts, self.full_circle = list(shifts), full_circle


# -- the marginal (numpy) --------------------------------------------------


class RelativeBinningMarginalization(Likelihood):
    """The likelihood of a mode-by-mode relative-binning likelihood
    marginalised over the coalescence time, the phase and
    (``distance_marginalization``) the luminosity distance: see the module's
    docstring. It wraps the likelihood (e.g. one loaded from a pickle) and
    leaves it unchanged; a bilby likelihood, evaluated point by point.

    Parameters
    ==========
    likelihood:
        The relative-binning likelihood.
    priors: dict
        The priors on the time (``geocent_time``, or ``geocent_time_offset``
        with a fixed ``time_origin``), on the phase (uniform on [0, 2 pi))
        and, with distance marginalisation, on ``luminosity_distance``.
    projection_time: float, optional
        The time (of the sampled time parameter) the templates are evaluated
        at, for the fiducial's sky: by default the fiducial's. A point is
        projected at the time with the same arrival time at the first
        interferometer, for its own sky.
    distance_reference: float, optional
        The templates' distance (default the fiducial's).
    sign: int, optional
        The modes go as exp(i sign |m| phase); measured against the
        likelihood if not given (two evaluations).
    quadrature: {"gauss-hermite", "trapezoid"}
    n_gh, oversample, n_sigma, threshold, image_tolerance, search_half_width:
        See the module's docstring.
    """

    def __init__(self, likelihood, priors, distance_marginalization=True,
                 projection_time=None, distance_reference=None, sign=None,
                 quadrature=QUADRATURE, n_gh=N_GH, oversample=OVERSAMPLE, n_sigma=N_SIGMA,
                 threshold=THRESHOLD, image_tolerance=IMAGE_TOLERANCE,
                 search_half_width=SEARCH_HALF_WIDTH):
        super().__init__()
        if getattr(likelihood, "distance_marginalization", False) or \
                getattr(likelihood, "time_marginalization", False) or \
                getattr(likelihood, "phase_marginalization", False):
            raise ValueError("wrap a likelihood without its own marginalisation")
        if quadrature not in ("gauss-hermite", "trapezoid"):
            raise ValueError(f"quadrature {quadrature!r}")
        self.likelihood = likelihood
        self.split = getattr(likelihood, "precessing_scheme", "ratio") == "split"
        self.priors = priors
        self.quadrature, self.n_gh = quadrature, int(n_gh)
        self.oversample, self.n_sigma = float(oversample), float(n_sigma)
        self.threshold, self.image_tolerance = float(threshold), float(image_tolerance)
        self.search_half_width = float(search_half_width)
        fiducial = likelihood.fiducial_parameters
        self.time_key = TIME_OFFSET if TIME_OFFSET in priors else "geocent_time"
        self.time_prior = priors[self.time_key]
        self.origin = (float(priors[TIME_ORIGIN].peak) if self.time_key == TIME_OFFSET
                       else 0.0)
        if projection_time is None:
            projection_time = fiducial.get(self.time_key)
            if projection_time is None:  # a fiducial with geocent_time only
                projection_time = fiducial["geocent_time"] - self.origin
        self.t_project = float(projection_time)
        phase_prior = priors["phase"]
        if not (np.isclose(phase_prior.minimum, 0) and np.isclose(phase_prior.maximum, 2 * np.pi)
                and np.isclose(float(phase_prior.prob(1.0)), 1 / (2 * np.pi))):
            raise ValueError("phase marginalisation needs a uniform phase prior on [0, 2 pi)")
        self.distance_marginalization = bool(distance_marginalization)
        self.distance_prior = priors["luminosity_distance"]
        self.d_ref = float(fiducial["luminosity_distance"] if distance_reference is None
                           else distance_reference)
        self.d_min = float(self.distance_prior.minimum)
        self.d_max = float(self.distance_prior.maximum)
        self.u_min = self.d_ref / self.d_max
        self.u_max = self.d_ref / self.d_min if self.d_min > 0 else np.inf

        self._delay_vertex = np.asarray(likelihood.interferometers[0].vertex, float)
        from bilby_cython.geometry import greenwich_mean_sidereal_time
        self._delay_gmst = float(greenwich_mean_sidereal_time(self.origin + self.t_project))
        self._fiducial_delay = float(self.delays(fiducial["ra"], fiducial["dec"]))

        self.f_edges = np.asarray(likelihood.bin_freqs, float)
        self.widths = np.asarray(likelihood.bin_widths, float)
        self.keys = [f"{ell},{emm}" for ell, emm in likelihood.mode_array]
        self.ms = np.array(sorted({_key_m(k) for k in self.keys}), float)
        self.group = np.array([int(np.searchsorted(self.ms, _key_m(k))) for k in self.keys])
        self.onehot = np.eye(len(self.ms))[self.group]
        self.sign = 1 if sign is None else int(sign)
        if sign is None:
            self.sign = self.measure_sign(dict(fiducial))
        self.M = int(self.ms[self.point_data(dict(fiducial)).dominant])
        self.timing = dict(waveform=0.0, marginal=0.0, calls=0)
        logger.info(
            f"Relative-binning marginalisation over {self.time_key}, phase"
            + (" and luminosity_distance" if self.distance_marginalization else "")
            + f": modes {self.keys} as exp({'+' if self.sign > 0 else '-'}i |m| phase), "
            f"{M_images(self.M)} images folded, {quadrature} quadrature")

    # -- one point's harmonics -------------------------------------------

    def delays(self, ra, dec):
        """The first interferometer's delay from the geocentre (at the
        projection time's Earth orientation), vectorised."""
        ra, dec = np.asarray(ra, float), np.asarray(dec, float)
        phi = ra - self._delay_gmst
        omega = np.stack([np.cos(dec) * np.cos(phi), np.cos(dec) * np.sin(phi), np.sin(dec)])
        return -np.tensordot(self._delay_vertex, omega, axes=(0, 0)) / speed_of_light

    def projection_time(self, parameters):
        """The time (of the sampled time parameter) ``parameters`` are
        projected at: the fiducial's arrival time at the first
        interferometer, less the parameters' delay (vectorised)."""
        return self.t_project + self._fiducial_delay - self.delays(parameters["ra"],
                                                                   parameters["dec"])

    def reference_parameters(self, parameters):
        p = dict(parameters)
        p[self.time_key] = float(self.projection_time(parameters))
        p["phase"] = 0.0
        if self.distance_marginalization:
            p["luminosity_distance"] = self.d_ref
        p.setdefault("fiducial", 0)
        return p

    def _edge_values(self, polarizations, interferometer, p):
        """(P, Q, A_p, A_q, B_p, B_q) of one detector, (mode, bin)."""
        lk = self.likelihood
        w = self.widths
        if not self.split:
            r0, r1 = lk.compute_waveform_ratio_per_interferometer(polarizations, interferometer,
                                                                  parameters=p)
            r0 = np.array([r0[k] for k in self.keys])
            r1 = np.array([r1[k] for k in self.keys])
            return (r0 - r1 * w / 2, r0 + r1 * w / 2) + ratio_scheme_coefficients(w)
        converted, _ = lk.waveform_generator.parameter_conversion(p)
        factors = interferometer.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations={k: polarizations[k] for k in self.keys},
            parameters=converted, start_time=interferometer.strain_data.start_time,
            frequencies=lk.bin_freqs, earth_rotation_time_delay=lk.earth_rotation_time_delay,
            earth_rotation_beam_patterns=lk.earth_rotation_beam_patterns,
            finite_size=lk.finite_size, orbital_motion=lk.orbital_motion, center=lk.center,
            shared=lk._shared_response(converted), split=True)
        calibration = lk._calibration_factor(interferometer, p)
        reference = lk.per_detector_per_mode_fiducial_waveform_points[interferometer.name]
        fast = np.array([factors[k][0] / reference[k] for k in self.keys])
        slow = np.array([factors[k][1] for k in self.keys])
        if calibration is not None:
            slow = slow * calibration
        return (fast[:, :-1], fast[:, 1:]) + split_scheme_edge_coefficients(slow, w)

    def point_data(self, parameters, reference=True):
        """The :class:`PointData` of ``parameters`` (at the projection time,
        phase 0 and d_ref if ``reference``, else at the parameters' own)."""
        lk = self.likelihood
        p = self.reference_parameters(parameters) if reference else dict(parameters)
        polarizations = lk.waveform_generator.frequency_domain_strain(p)
        if polarizations is None:
            return None
        values = [self._edge_values(polarizations, ifo, p) for ifo in lk.interferometers]
        P, Q, Ap, Aq, Bp, Bq = (np.array([np.broadcast_to(v[i], v[0].shape) for v in values])
                                for i in range(6))
        summary = [lk.summary_data[ifo.name] for ifo in lk.interferometers]
        a0 = np.array([[s["a0"][k] for k in self.keys] for s in summary])
        a1 = np.array([[s["a1"][k] for k in self.keys] for s in summary])
        b = {name: np.array([[[s[name][k][kp] for kp in self.keys] for k in self.keys]
                             for s in summary]) for name in ("b0", "b1")}
        b2 = np.array([[[lk._second_order_summary_data(ifo.name)[k][kp] for kp in self.keys]
                        for k in self.keys] for ifo in lk.interferometers])
        G, H0, Cp, Cm = harmonic_coefficients(np, P, Q, Ap, Aq, Bp, Bq, a0, a1, b["b0"],
                                              b["b1"], b2, self.onehot)
        return PointData(self.ms, self.sign, self.f_edges, G, H0, Cp, Cm, self.widths,
                         t_project=p[self.time_key])

    def explicit_log_likelihood_ratio(self, parameters):
        """The wrapped likelihood's ln L at ``parameters``."""
        lk = self.likelihood
        try:
            return float(lk.log_likelihood_ratio(parameters))
        except TypeError:  # bilby < 2.8: the parameters as state
            lk.parameters.update(parameters)
            return float(lk.log_likelihood_ratio())

    def measure_sign(self, parameters, phase=0.7):
        """The s with which the modes go as exp(i s |m| phase), from the
        wrapped likelihood at ``parameters`` (phase 0 and ``phase``)."""
        parameters = dict(parameters, luminosity_distance=self.d_ref)
        data = self.point_data(parameters)
        p = self.reference_parameters(parameters)
        p["phase"] = phase
        explicit = self.explicit_log_likelihood_ratio(p)
        errors = {}
        for s in (1, -1):
            data.sign = s
            errors[s] = abs(float(data.log_likelihood_ratio([0.0], [phase])[0]) - explicit)
        sign = min(errors, key=errors.get)
        if not errors[sign] < 1e-6 * max(1.0, abs(explicit)) + 1e-6:
            raise ValueError(f"the modes are not exp(i s |m| phase) harmonics: errors {errors}")
        return sign

    # -- the distance ----------------------------------------------------

    def ln_prior_u(self, u):
        with np.errstate(divide="ignore"):
            return self.distance_prior.ln_prob(self.d_ref / u) + np.log(self.d_ref / u ** 2)

    def profile_u(self, a, b):
        """The u in the prior's range maximising u a - u^2 b / 2 (1 without
        distance marginalisation)."""
        if not self.distance_marginalization:
            return np.ones_like(np.asarray(a, float))
        return np.clip(np.asarray(a) / np.maximum(np.asarray(b), 1e-300), self.u_min,
                       min(self.u_max, 1e300))

    def distance_nodes(self, lo, hi, sigma):
        """Gauss-Legendre nodes in u on [lo, hi] and ln (weight x prior)."""
        lo = float(np.clip(lo, self.u_min, self.u_max))
        hi = float(np.clip(hi, self.u_min, self.u_max))
        if not hi > lo:
            hi = min(lo * (1 + DISTANCE_RATIO), self.u_max)
            lo = max(hi / (1 + DISTANCE_RATIO), self.u_min)
        step = DISTANCE_CHUNK * sigma
        switch = min(step / DISTANCE_RATIO, hi)
        edges = [lo]
        if switch > lo and lo > 0:
            n = int(np.ceil(np.log(switch / lo) / np.log1p(DISTANCE_RATIO)))
            edges = list(np.geomspace(lo, switch, n + 1))
        elif switch > lo:
            edges = [lo, switch]
        if hi > edges[-1] * (1 + 1e-12):
            n = int(np.ceil((hi - edges[-1]) / step))
            edges.extend(np.linspace(edges[-1], hi, n + 1)[1:])
        edges = np.asarray(edges)
        x, wt = _LEGENDRE
        half = np.diff(edges)[:, None] / 2
        u = (edges[:-1, None] + half * (x + 1)).ravel()
        return u, (np.log(wt) + np.log(half)).ravel() + self.ln_prior_u(u)

    def cell_masses(self, grid):
        """ln of each cell's mass: ln L (or its distance integral) plus the
        cell's weight."""
        if not self.distance_marginalization:
            return grid.a - grid.b / 2 + grid.ln_w
        b = np.maximum(grid.b, 1e-300)
        u_best = self.profile_u(grid.a, b)
        sigma = 1 / np.sqrt(b)
        u, ln_q = self.distance_nodes(np.min(u_best - K_SIGMA * sigma),
                                      np.max(u_best + K_SIGMA * sigma), sigma.min())
        out = np.empty(len(grid.a))
        n = max(1, 2 ** 20 // len(u))
        for i in range(0, len(out), n):
            s = slice(i, i + n)
            e = np.outer(grid.a[s], u) - np.outer(grid.b[s], u ** 2 / 2) + ln_q
            out[s] = logsumexp(e, axis=1)
        return out + grid.ln_w

    # -- the peaks and the grids -----------------------------------------

    def peaks(self, data):
        """The M candidates refined by Newton's method, best first, each
        (:class:`Peak`, u)."""
        tau = data.search_tau(0.0, self.search_half_width)
        z = data.z_dominant([tau])[0]
        M = int(data.ms[data.dominant])
        phases = (np.angle(z) + 2 * np.pi * np.arange(M)) / (data.sign * M)
        found = [data.newton(tau, ph, self.profile_u) for ph in phases]
        return sorted(found, key=lambda x: -x[0].lnl)

    def components(self, data, peaks):
        """The grids: the best peak's, folded over its M images, and one for
        each candidate away from every image (see the module's
        docstring)."""
        best, u = peaks[0]
        M = int(data.ms[data.dominant])
        widths = best.widths()
        if widths is None:
            s_tau, s_phase = data.nominal_widths(u)
            return [Component(best.tau, best.phase, s_tau, s_phase, 0.0, [0.0],
                              full_circle=True)]
        shifts = list(2 * np.pi * np.arange(M) / M)
        separate = []
        for peak, _ in peaks[1:]:
            w = peak.widths()
            if w is None or peak.lnl < best.lnl - self.threshold:
                continue
            distances = [best.distance_to(peak.tau, peak.phase - s) for s in shifts]
            k = int(np.argmin(distances))
            if distances[k] <= self.image_tolerance:
                continue  # an image, folded
            if k == 0 and distances[k] <= IMAGE_OVERLAP:
                continue  # within the best peak's grid
            if distances[k] <= IMAGE_OVERLAP:
                shifts = [s for s in shifts if not np.isclose(s, 2 * np.pi * k / M)]
            separate.append(Component(peak.tau, peak.phase, *w, [0.0]))
        return [Component(best.tau, best.phase, *widths, shifts)] + separate

    def cells(self, data, component, rule):
        """The :class:`Grid` of a component, by ``rule``."""
        c = component
        if c.full_circle:
            n = int(np.ceil(self.n_sigma * self.oversample))
            rows = c.tau + np.arange(-n, n + 1) * c.s_tau / self.oversample
            n_phase = int(min(max(16, np.ceil(2 * np.pi * self.oversample / c.s_phase)),
                              MAX_PHASES))
            phases = np.broadcast_to(2 * np.pi * np.arange(n_phase) / n_phase,
                                     (len(rows), n_phase))
            ln_cell = np.full(phases.shape, np.log(c.s_tau / self.oversample / n_phase))
            h = (c.s_tau / self.oversample, 2 * np.pi / n_phase)
        elif rule == "trapezoid":
            n = int(np.ceil(self.n_sigma * self.oversample))
            offsets = np.arange(-n, n + 1)
            rows = c.tau + offsets * c.s_tau / self.oversample
            phases = (c.phase + c.slope * (rows - c.tau))[:, None] \
                + offsets[None, :] * c.s_phase / self.oversample
            ln_cell = np.full(phases.shape, np.log(c.s_tau * c.s_phase / self.oversample ** 2
                                                   / (2 * np.pi)))
            h = (c.s_tau / self.oversample, c.s_phase / self.oversample)
        else:
            t, w = np.polynomial.hermite.hermgauss(self.n_gh)
            rows = c.tau + np.sqrt(2) * c.s_tau * t
            phases = (c.phase + c.slope * (rows - c.tau))[:, None] \
                + np.sqrt(2) * c.s_phase * t[None, :]
            lw = np.log(w) + t ** 2
            ln_cell = np.log(2 * c.s_tau * c.s_phase / (2 * np.pi)) + lw[:, None] + lw[None, :]
            h = (None, None)
        a, b = data.row_terms(rows, phases, c.shifts)
        with np.errstate(divide="ignore"):
            ln_t = self.time_prior.ln_prob(data.t_project + rows)
        n_s = len(c.shifts)
        shape = (n_s,) + phases.shape
        taus = np.broadcast_to(rows[None, :, None], shape).ravel()
        all_phases = (np.asarray(phases)[None] + np.asarray(c.shifts)[:, None, None]).ravel()
        ln_w = np.broadcast_to(ln_cell[None] + ln_t[None, :, None], shape).ravel()
        steps = [None if x is None else np.full(len(taus), x) for x in h]
        return Grid(taus, all_phases, a.ravel(), b.ravel(), ln_w, *steps)

    def grid(self, data, rule=None):
        """Every cell of the point (a :class:`Grid`) and the components."""
        components = self.components(data, self.peaks(data))
        grids = [self.cells(data, c, rule or self.quadrature) for c in components]
        return Grid.concatenate(grids), components

    def evaluate(self, parameters, rule=None):
        """(ln marginal, grid, data, cell masses) at ``parameters``."""
        t0 = _time.perf_counter()
        data = self.point_data(parameters)
        t1 = _time.perf_counter()
        if data is None or not (np.all(np.isfinite(data.G)) and np.all(np.isfinite(data.H0))):
            return -np.inf, None, data, None
        grid, _ = self.grid(data, rule)
        masses = self.cell_masses(grid)
        t2 = _time.perf_counter()
        self.timing["waveform"] += t1 - t0
        self.timing["marginal"] += t2 - t1
        self.timing["calls"] += 1
        return float(logsumexp(masses)), grid, data, masses

    def log_likelihood_ratio(self, parameters=None):
        if parameters is None:
            parameters = self.parameters
        return self.evaluate(parameters)[0]

    def noise_log_likelihood(self):
        return self.likelihood.noise_log_likelihood()

    def log_likelihood(self, parameters=None):
        return self.log_likelihood_ratio(parameters) + self.noise_log_likelihood()

    # -- posterior samples -----------------------------------------------

    def sample_distance(self, a, b, rng):
        """d_L from p(u) exp(u a - u^2 b / 2), by the inverse CDF on a grid."""
        b = max(float(b), 1e-300)
        u_best = float(self.profile_u(a, b))
        sigma = 1 / np.sqrt(b)
        lo = max(self.u_min, u_best - K_SIGMA * sigma)
        hi = min(self.u_max, u_best + K_SIGMA * sigma)
        u = np.linspace(lo, hi, N_DISTANCE_GRID)
        ln_p = u * a - u ** 2 * b / 2 + self.ln_prior_u(u)
        p = np.exp(ln_p - np.max(ln_p))
        cdf = np.concatenate([[0], np.cumsum((p[1:] + p[:-1]) / 2)])
        x = rng.uniform() * cdf[-1]
        j = min(max(int(np.searchsorted(cdf, x)), 1), len(u) - 1)
        frac = (x - cdf[j - 1]) / max(cdf[j] - cdf[j - 1], 1e-300)
        return self.d_ref / (u[j - 1] + frac * (u[j] - u[j - 1]))

    def _log_target(self, a, b):
        """ln of the unnormalised conditional of (tau, phase) at a, b, without
        the time prior: ln L, or its integral over the distance prior."""
        if not self.distance_marginalization:
            return a - b / 2
        b = np.maximum(b, 1e-300)
        target = np.empty(len(a))
        with np.errstate(divide="ignore"):
            for i, (ai, bi) in enumerate(zip(a, b)):
                u, ln_q = self.distance_nodes(max(self.u_min, ai / bi - K_SIGMA / np.sqrt(bi)),
                                              ai / bi + K_SIGMA / np.sqrt(bi), 1 / np.sqrt(bi))
                target[i] = logsumexp(u * ai - u ** 2 * bi / 2 + ln_q)
        return target

    def sample(self, parameters, rng, n_candidates=N_CANDIDATES):
        """``parameters`` with the time, phase (and distance) drawn from
        their conditional."""
        out = copy.deepcopy(dict(parameters))
        data = self.point_data(parameters)
        if data is None or not np.all(np.isfinite(data.G)):
            return out
        grid, _ = self.grid(data, "trapezoid")
        masses = self.cell_masses(grid)
        p = np.exp(masses - logsumexp(masses))
        chosen = rng.choice(len(p), size=n_candidates, p=p / p.sum())
        taus = grid.taus[chosen] + (rng.uniform(size=n_candidates) - 0.5) * grid.h_tau[chosen]
        # the cell is a parallelogram: its phase centre moves with tau as
        # the row's; the jitter stays within the row's phase step
        phases = grid.phases[chosen] + (rng.uniform(size=n_candidates) - 0.5) * grid.h_phase[chosen]
        a, b = data.terms(taus, phases)
        with np.errstate(divide="ignore"):
            target = self._log_target(a, b) + self.time_prior.ln_prob(data.t_project + taus)
            log_q = np.log(p[chosen]) - np.log(grid.h_tau[chosen] * grid.h_phase[chosen])
        log_w = target - log_q
        w = np.exp(log_w - np.max(log_w))
        i = rng.choice(n_candidates, p=w / w.sum())
        out[self.time_key] = data.t_project + float(taus[i])
        if self.time_key == TIME_OFFSET:
            out["geocent_time"] = self.origin + out[TIME_OFFSET]
        out["phase"] = float(np.mod(phases[i], 2 * np.pi))
        if self.distance_marginalization:
            out["luminosity_distance"] = self.sample_distance(a[i], b[i], rng)
        return out


def M_images(M):
    return f"{M}" if M > 1 else "no"


# -- the marginal (JAX, batched) --------------------------------------------


class BatchedRelativeBinningMarginalization(BatchedRelativeBinningLikelihood):
    """:class:`RelativeBinningMarginalization` for batches of points, in
    JAX (the mlgw_bns sources of
    :class:`~bilby_xG.batched.BatchedRelativeBinningLikelihood`): the same
    harmonics, peak search, Newton refinement and folded Gauss-Hermite rule
    with fixed shapes (two candidates: the dominant |m| must be 2), and the
    distance by ``n_distance`` Gauss-Legendre nodes in ln u about the best
    peak's u. ``self.marginal`` is the numpy version (posterior draws,
    checks).

    For speed, <h, h> is taken at the search's point for Newton's method and
    for the grids (its tau dependence is relative binning's own, ~(2 pi w
    tau)^2 / 6, and the peaks are within ~0.1 widths of that point): the
    marginal then differs from the numpy version's by <= 2e-5 nats at the
    late live points of ET-Delta BNS runs, ~5e-3 midway (peaks up to ~1 ms
    from the projection time) and up to ~0.04 at -ln X ~ 15 (~10 ms), where
    relative binning itself is no better. In the ratio scheme the cross terms
    of <h, h> are contracted at the one time, not kept bin by bin. Cost: ~2.3
    times the explicit batched likelihood (aligned spins), 1.2-2.4 times
    (precessing).

    Parameters
    ==========
    likelihood, priors, distance_marginalization, projection_time,
    distance_reference, sign, n_gh, threshold, image_tolerance,
    search_half_width:
        As :class:`RelativeBinningMarginalization`.
    batch_size: int
        As :class:`~bilby_xG.batched.BatchedRelativeBinningLikelihood`.
    """

    def __init__(self, likelihood, priors, batch_size=256, distance_marginalization=True,
                 projection_time=None, distance_reference=None, sign=None, n_gh=N_GH,
                 threshold=THRESHOLD, image_tolerance=IMAGE_TOLERANCE,
                 search_half_width=SEARCH_HALF_WIDTH, n_distance=N_DISTANCE_JAX):
        self.marginal = RelativeBinningMarginalization(
            likelihood, priors, distance_marginalization=distance_marginalization,
            projection_time=projection_time, distance_reference=distance_reference, sign=sign,
            n_gh=n_gh, threshold=threshold, image_tolerance=image_tolerance,
            search_half_width=search_half_width)
        m = self.marginal
        if m.M != 2:
            raise NotImplementedError(f"the batched marginal folds two images (|m| = 2 dominant); "
                                      f"here |m| = {m.M}")
        super().__init__(likelihood, batch_size=batch_size)
        self.n_gh, self.n_distance = int(n_gh), int(n_distance)
        self.threshold, self.image_tolerance = float(threshold), float(image_tolerance)
        self.search_half_width = float(search_half_width)
        self.distance_marginalization = m.distance_marginalization
        self.sign = m.sign
        prior = m.time_prior
        if not isinstance(prior, Uniform):
            raise NotImplementedError("the batched marginal needs a uniform time prior")
        t, w = np.polynomial.hermite.hermgauss(self.n_gh)
        x, wx = roots_legendre(self.n_distance)
        if not self.split:
            # the ratio scheme's A and B are the same for every point: the
            # quadratic forms' coefficients once (H0 = sum c_pp P P'* + c_qq
            # Q Q'*, C+ = c_x P Q'*, C- = c_x Q P'*; G from g_p, g_q)
            a = self._arrays
            wb = a["bin_widths"]
            self._arrays.update(
                c_pp=a["b0"] / 4 - a["b1"] / wb + a["b2"] / wb ** 2,
                c_qq=a["b0"] / 4 + a["b1"] / wb + a["b2"] / wb ** 2,
                c_x=a["b0"] / 4 - a["b2"] / wb ** 2,
                g_p=a["a0"] / 2 - a["a1"] / wb, g_q=a["a0"] / 2 + a["a1"] / wb)
        self._arrays.update(
            onehot=m.onehot, ms=m.ms, f_edges=m.f_edges, gh_t=t, gh_lw=np.log(w) + t ** 2,
            gl_x=x, gl_lw=np.log(wx),
            time_window=np.array([prior.minimum, prior.maximum], float),
            distance_table=self._distance_table())

    def _distance_table(self):
        """ln p(d) on a grid in ln d (interpolated; exact for bilby's
        PowerLaw, whose ln p is linear in ln d)."""
        m = self.marginal
        lo = m.d_min if m.d_min > 0 else m.d_max * 1e-6
        ln_d = np.linspace(np.log(lo), np.log(m.d_max), 8192)
        with np.errstate(divide="ignore"):
            ln_p = m.distance_prior.ln_prob(np.exp(ln_d))
        # below the table (a prior down to d = 0), ln p continues linearly in
        # ln d with bilby's PowerLaw's alpha (NaN for another prior: such
        # distances are ~1e6 times below the prior's largest)
        return dict(ln_d=ln_d, ln_p=np.where(np.isfinite(ln_p), ln_p, -1e300),
                    alpha=np.float64(getattr(m.distance_prior, "alpha", np.nan)))

    # -- inputs ----------------------------------------------------------

    def _inputs(self, parameters):
        m = self.marginal
        parameters = {key: np.asarray(value) for key, value in parameters.items()}
        size = max((value.size for value in parameters.values()), default=1)
        ra = np.broadcast_to(parameters["ra"], (size,)).astype(float)
        dec = np.broadcast_to(parameters["dec"], (size,)).astype(float)
        t_project = m.projection_time(dict(ra=ra, dec=dec))
        parameters = dict(parameters)
        parameters[m.time_key] = t_project
        parameters["phase"] = np.zeros(size)
        if m.distance_marginalization:
            parameters["luminosity_distance"] = np.full(size, m.d_ref)
        inputs, size = super()._inputs(parameters)
        inputs["t_project"] = np.broadcast_to(t_project, (size,)).astype(float)
        return inputs, size

    # -- one point -------------------------------------------------------

    def _project(self, p, modes, time_to_merger, arrays):
        G, H0, H_at = self._harmonic_terms(p, modes, time_to_merger, arrays)
        return self._marginal(G, H0, H_at, p["t_project"], arrays)

    def _harmonic_terms(self, p, modes, time_to_merger, arrays):
        """G, the tau-invariant H0 and H(tau) (a function) of one point. In
        the ratio scheme the cross terms are contracted at each tau asked
        for, rather than kept bin by bin."""
        import jax.numpy as jnp

        values = self._edge_ratios(p, modes, time_to_merger, arrays)
        w = arrays["bin_widths"]
        twopi = 2 * jnp.pi
        if self.split:
            fast, slow = values
            G, H0, Cp, Cm = harmonic_coefficients(
                jnp, fast[..., :-1], fast[..., 1:], *split_scheme_edge_coefficients(slow, w),
                arrays["a0"], arrays["a1"], arrays["b0"], arrays["b1"], arrays["b2"],
                arrays["onehot"])

            def H_at(tau):
                e = jnp.exp(1j * twopi * w * tau)
                return H0 + Cp @ e + Cm @ jnp.conj(e)
            return G, H0, H_at
        onehot = arrays["onehot"]
        P, Q = values[..., :-1], values[..., 1:]
        cP, cQ = jnp.conj(P), jnp.conj(Q)
        G_p = jnp.sum(cP * arrays["g_p"], axis=0)
        G_q = jnp.sum(cQ * arrays["g_q"], axis=0)
        zeros = jnp.zeros_like(G_p[:, :1])
        G = jnp.concatenate([G_p, zeros], axis=1) + jnp.concatenate([zeros, G_q], axis=1)
        H0 = (jnp.einsum("ikjb,ikb,ijb->kj", arrays["c_pp"], P, cP)
              + jnp.einsum("ikjb,ikb,ijb->kj", arrays["c_qq"], Q, cQ))

        def H_at(tau):
            Pe = P * jnp.exp(1j * twopi * w * tau)
            cross = (jnp.einsum("ikjb,ikb,ijb->kj", arrays["c_x"], Pe, cQ)
                     + jnp.einsum("ikjb,ikb,ijb->kj", arrays["c_x"], Q, jnp.conj(Pe)))
            return onehot.T @ (H0 + cross) @ onehot
        return onehot.T @ G, onehot.T @ H0 @ onehot, H_at

    def _coefficients(self, p, modes, time_to_merger, arrays):
        """G, H0, C+, C- of one point (see :func:`harmonic_coefficients`)."""
        import jax.numpy as jnp

        values = self._edge_ratios(p, modes, time_to_merger, arrays)
        w = arrays["bin_widths"]
        if self.split:
            fast, slow = values
            P, Q = fast[..., :-1], fast[..., 1:]
            Ap, Aq, Bp, Bq = split_scheme_edge_coefficients(slow, w)
        else:
            P, Q = values[..., :-1], values[..., 1:]
            return self._ratio_coefficients(P, Q, arrays)
        return harmonic_coefficients(
            jnp, P, Q, Ap, Aq, Bp, Bq, arrays["a0"], arrays["a1"], arrays["b0"], arrays["b1"],
            arrays["b2"], arrays["onehot"])

    @staticmethod
    def _ratio_coefficients(P, Q, arrays):
        """:func:`harmonic_coefficients` for the ratio scheme, from the
        precomputed coefficients."""
        import jax.numpy as jnp

        cP, cQ = jnp.conj(P), jnp.conj(Q)
        G_p = jnp.sum(cP * arrays["g_p"], axis=0)
        G_q = jnp.sum(cQ * arrays["g_q"], axis=0)
        zeros = jnp.zeros_like(G_p[:, :1])
        G = jnp.concatenate([G_p, zeros], axis=1) + jnp.concatenate([zeros, G_q], axis=1)
        H0 = (jnp.einsum("ikjb,ikb,ijb->kj", arrays["c_pp"], P, cP)
              + jnp.einsum("ikjb,ikb,ijb->kj", arrays["c_qq"], Q, cQ))
        Cp = jnp.einsum("ikjb,ikb,ijb->kjb", arrays["c_x"], P, cQ)
        Cm = jnp.einsum("ikjb,ikb,ijb->kjb", arrays["c_x"], Q, cP)
        onehot = arrays["onehot"]
        return (onehot.T @ G, onehot.T @ H0 @ onehot,
                jnp.einsum("kjb,kg,jh->ghb", Cp, onehot, onehot),
                jnp.einsum("kjb,kg,jh->ghb", Cm, onehot, onehot))

    def _harmonics_batch(self, p, arrays):
        import jax
        import jax.numpy as jnp

        if self.precessing:
            modes, time_to_merger = self._modes(p)
        else:
            theta = jnp.stack([p["q"], p["lambda_1"], p["lambda_2"], p["chi_1"], p["chi_2"]],
                              axis=1)
            plus, cross, time_to_merger = self._modes(
                theta, p["total_mass"], p["distance"], p["inclination"], p["phase"],
                arrays["frequencies"])
            modes = (plus, cross)
        return jax.vmap(self._coefficients,
                        in_axes=(0, 0, None if time_to_merger is None else 0, None))(
            p, modes, time_to_merger, arrays)

    def harmonics(self, parameters):
        """The :class:`PointData` of each point of ``parameters`` (a dict of
        equal-length arrays), from the JAX waveforms (for checks)."""
        import jax

        if not hasattr(self, "_harmonics_jit"):
            self._harmonics_jit = jax.jit(self._harmonics_batch)
        inputs, size = self._inputs(parameters)
        G, H0, Cp, Cm = (np.asarray(x) for x in self._harmonics_jit(inputs, self._arrays))
        m = self.marginal
        return [PointData(m.ms, m.sign, m.f_edges, G[i], H0[i], Cp[i], Cm[i], m.widths,
                          t_project=inputs["t_project"][i]) for i in range(size)]

    #: for profiling: stop after "coefficients", "search" or "newton" (the
    #: returned value is then not the marginal)
    _profile_stage = None

    def _marginal(self, G, H0, H_at, t_project, arrays):
        import jax
        import jax.numpy as jnp
        from jax.scipy.special import logsumexp as jlogsumexp

        if self._profile_stage == "coefficients":
            return jnp.real(jnp.sum(G) + jnp.trace(H0) + jnp.trace(H_at(0.0)))
        m = self.marginal
        f, ms = arrays["f_edges"], arrays["ms"]
        sm = self.sign * ms
        dm = sm[:, None] - sm[None, :]
        twopi = 2 * jnp.pi
        twopif = 1j * twopi * f
        dominant = jnp.argmax(jnp.real(jnp.diag(H0)))
        g_dom = G[dominant]

        def profile_u(a, b):
            if not self.distance_marginalization:
                return jnp.ones_like(a)
            return jnp.clip(a / jnp.maximum(b, 1e-300), m.u_min, min(m.u_max, 1e300))

        # 1. tau: |z_M| on a coarse grid, then refined. The coarse grid is
        # uniform, tau_j = -S + j step with j = n_b a + b: exp(2 pi i f tau_j)
        # = [exp(2 pi i f (-S + n_b a step))] [exp(2 pi i f b step)], so z on
        # it is one product of two small tables (n_a + n_b exponentials per
        # edge, not N_COARSE); each refinement's 9 points are powers of one
        # step's exponential
        S = self.search_half_width
        n_b = COARSE_INNER
        n_a = -(-N_COARSE // n_b)
        step = 2 * S / (n_a * n_b - 1)
        outer = jnp.exp(twopif[None, :] * (-S + n_b * step * jnp.arange(n_a))[:, None])
        inner = jnp.exp(twopif[None, :] * (step * jnp.arange(n_b))[:, None])
        centre = -S + step * jnp.argmax(jnp.abs((outer * g_dom) @ inner.T).ravel())
        for _ in range(JAX_REFINEMENTS):
            row = g_dom * jnp.exp(twopif * (centre - step))
            ratio = jnp.exp(twopif * step / 4)
            rows = [row]
            for _ in range(8):
                rows.append(rows[-1] * ratio)
            j = jnp.argmax(jnp.abs(jnp.sum(jnp.stack(rows), axis=1)))
            centre = centre - step + step / 4 * j
            step = step / 4
        if self._profile_stage == "search":
            return centre
        z_c = g_dom @ jnp.exp(twopif * centre)
        M = ms[dominant]

        # 2. the two candidates, by Newton's method at the profiled u, with
        # <h, h> at the search's point: its own change over the peak's offset
        # (relative binning's ~(2 pi w tau)^2 / 6) moves the peak by ~0.03
        # widths; each grid takes it at its own peak
        H_c = H_at(centre)

        def derivatives(tau, phase, u):
            ge = G * jnp.exp(twopif * tau)
            z, z1, z2 = jnp.sum(ge, axis=1), ge @ twopif, ge @ (twopif ** 2)
            fac = jnp.exp(-1j * sm * phase)
            E = jnp.exp(1j * dm * phase) * H_c
            a = jnp.real(jnp.sum(fac * z))
            b = jnp.real(jnp.sum(E))
            lnl = u * a - u ** 2 * b / 2
            g_t = u * jnp.real(jnp.sum(fac * z1))
            g_p = (u * jnp.real(jnp.sum(-1j * sm * fac * z))
                   - u ** 2 / 2 * jnp.real(jnp.sum(1j * dm * E)))
            h_tt = u * jnp.real(jnp.sum(fac * z2))
            h_tp = u * jnp.real(jnp.sum(-1j * sm * fac * z1))
            h_pp = (u * jnp.real(jnp.sum(-(sm ** 2) * fac * z))
                    + u ** 2 / 2 * jnp.real(jnp.sum(dm ** 2 * E)))
            return lnl, (g_t, g_p), (h_tt, h_tp, h_pp), a, b

        def definite(h):
            h_tt, h_tp, h_pp = h
            return (h_tt < 0) & (h_pp < 0) & (h_tt * h_pp - h_tp ** 2 > 0)

        def newton(phase):
            # u is profiled at the previous step's (a, b), which do not
            # depend on u; the 2 x 2 system in closed form
            tau = centre
            _, _, _, a, b = derivatives(tau, phase, 1.0)
            for _ in range(JAX_NEWTON_STEPS):
                _, (g_t, g_p), h, a, b = derivatives(tau, phase, profile_u(a, b))
                h_tt, h_tp, h_pp = h
                det = h_tt * h_pp - h_tp ** 2
                ok = definite(h)
                det = jnp.where(ok, det, 1.0)
                tau = tau + jnp.where(ok, -(h_pp * g_t - h_tp * g_p) / det, 0.0)
                phase = phase + jnp.where(ok, -(h_tt * g_p - h_tp * g_t) / det, 0.0)
            _, _, _, a, b = derivatives(tau, phase, 1.0)
            u = profile_u(a, b)
            lnl, _, h, a, b = derivatives(tau, phase, u)
            return tau, jnp.mod(phase, twopi), h, lnl, u, a, b

        phase_0 = jnp.angle(z_c) / (self.sign * M)
        # both candidates at once: (tau, phase, Hessian, ln L, u, a, b)
        both = jax.vmap(newton)(jnp.stack([phase_0, phase_0 + twopi / M]))
        if self._profile_stage == "newton":
            return jnp.sum(both[3])
        first = both[3][0] >= both[3][1]
        pick = jnp.where(first, 0, 1)
        best = jax.tree_util.tree_map(lambda x: x[pick], both)
        other = jax.tree_util.tree_map(lambda x: x[1 - pick], both)

        # widths: the nominal ones if the Hessian is not negative definite
        # (the grid then does not cover the whole phase circle: an
        # approximation, for points far below the posterior)
        power = jnp.real(jnp.diag(H0))
        weights = jnp.abs(g_dom)
        f_rms = jnp.sqrt(jnp.sum(weights * f ** 2) / jnp.maximum(jnp.sum(weights), 1e-300))
        m_rms = jnp.sqrt(jnp.sum(ms ** 2 * power) / jnp.maximum(jnp.sum(power), 1e-300))

        def widths(peak):
            u = peak[4]
            h_tt, h_tp, h_pp = peak[2]
            ok = definite(peak[2])
            # A = -Hessian: sigma_tau^2 = (A^-1)_tt, sigma_phase = A_pp^-1/2
            a_tt = jnp.where(ok, -h_tt, 1.0)
            a_pp = jnp.where(ok, -h_pp, 1.0)
            a_tp = jnp.where(ok, -h_tp, 0.0)
            rho = jnp.maximum(u * jnp.sqrt(jnp.maximum(jnp.sum(power), 0.0)), 1.0)
            s_tau = jnp.where(ok, jnp.sqrt(a_pp / (a_tt * a_pp - a_tp ** 2)),
                              1 / (twopi * jnp.maximum(f_rms, 1e-3) * rho))
            s_phase = jnp.where(ok, 1 / jnp.sqrt(a_pp), 1 / (jnp.maximum(m_rms, 1.0) * rho))
            slope = jnp.where(ok, -a_tp / a_pp, 0.0)
            return ok, s_tau, s_phase, slope

        def distance(peak, tau, phase):
            h_tt, h_tp, h_pp = peak[2]
            d_t = tau - peak[0]
            d_p = jnp.mod(phase - peak[1] + jnp.pi, twopi) - jnp.pi
            q = -(h_tt * d_t ** 2 + 2 * h_tp * d_t * d_p + h_pp * d_p ** 2)
            return jnp.where(definite(peak[2]), jnp.sqrt(jnp.maximum(q, 0.0)), jnp.inf)

        # the other candidate: an image of the best (folded), within the
        # best's grid, or a grid of its own (taking the place of the image
        # it is near)
        ok_best = widths(best)[0]
        ok_other = widths(other)[0]
        d0 = distance(best, other[0], other[1])
        d1 = distance(best, other[0], other[1] - jnp.pi)
        near = jnp.minimum(d0, d1)
        separate = (ok_best & ok_other & (other[3] >= best[3] - self.threshold)
                    & (near > self.image_tolerance) & ~((d0 <= d1) & (d0 <= IMAGE_OVERLAP)))
        drop_image = separate & (d1 < d0) & (d1 <= IMAGE_OVERLAP)

        # 3. the folded Gauss-Hermite rule, and the distance
        t, lw = arrays["gh_t"], arrays["gh_lw"]
        x, lwx = arrays["gl_x"], arrays["gl_lw"]
        window = arrays["time_window"]
        table = arrays["distance_table"]

        def ln_time_prior(taus):
            t_abs = t_project + taus
            inside = (t_abs >= window[0]) & (t_abs <= window[1])
            return jnp.where(inside, -jnp.log(window[1] - window[0]), -jnp.inf)

        def ln_prior_u(u):
            ln_d = jnp.log(m.d_ref) - jnp.log(u)
            inside = (ln_d >= table["ln_d"][0]) & (ln_d <= table["ln_d"][-1])
            below = (ln_d < table["ln_d"][0]) & (m.d_min == 0)
            ln_p = jnp.interp(ln_d, table["ln_d"], table["ln_p"])
            ln_p = jnp.where(below, table["ln_p"][0] + table["alpha"] * (ln_d - table["ln_d"][0]),
                             ln_p)
            ln_p = jnp.where(inside | below, ln_p, -jnp.inf)
            return ln_p + jnp.log(m.d_ref) - 2 * jnp.log(u)

        def masses(peak, shifts_mask):
            # <h, h> at the search's point for the whole grid: its tau
            # dependence (relative binning's own) is a tilt across the grid,
            # which moves a grid's mass by ~(s sigma_tau)^2 / 2, and the peaks
            # are within ~0.1 widths of that point (a separate peak elsewhere,
            # mid-run only, gets it as an approximation)
            ok, s_tau, s_phase, slope = widths(peak)
            tau0, phase0 = peak[0], peak[1]
            H = H_c
            rows = tau0 + jnp.sqrt(2.0) * s_tau * t
            phases = (phase0 + slope * (rows - tau0))[:, None] + jnp.sqrt(2.0) * s_phase * t[None, :]
            z = G @ jnp.exp(twopif[:, None] * rows[None, :])
            fac = jnp.exp(-1j * sm[:, None, None] * phases[None])
            ln_cell = (jnp.log(2 * s_tau * s_phase / twopi) + lw[:, None] + lw[None, :]
                       + ln_time_prior(rows)[:, None])
            if self.distance_marginalization:
                # Gauss-Legendre in ln u about the peak's u
                a_pk, b_pk = peak[5], peak[6]
                u_pk = profile_u(a_pk, b_pk)
                sigma = 1 / jnp.sqrt(jnp.maximum(b_pk, 1e-300))
                lo = jnp.log(jnp.maximum(m.u_min, u_pk - K_SIGMA * sigma))
                hi = jnp.log(jnp.minimum(min(m.u_max, 1e300), u_pk + K_SIGMA * sigma))
                half = (hi - lo) / 2
                ln_u = lo + half * (x + 1)
                u = jnp.exp(ln_u)
                ln_q = lwx + jnp.log(half) + ln_prior_u(u) + ln_u
            out = []
            for k, include in enumerate(shifts_mask):
                F = fac * jnp.exp(-1j * sm * jnp.pi * k)[:, None, None]
                a = jnp.real(jnp.einsum("mr,mrc->rc", z, F))
                b = jnp.real(jnp.einsum("mrc,mn,nrc->rc", jnp.conj(F), H, F))
                if self.distance_marginalization:
                    e = (a[..., None] * u - b[..., None] * u ** 2 / 2 + ln_q)
                    cell = jlogsumexp(e, axis=-1)
                else:
                    cell = a - b / 2
                out.append(jnp.where(include, cell + ln_cell, -jnp.inf))
            return jnp.stack(out)

        main = masses(best, [True, ~drop_image])
        extra = masses(other, [separate, False])
        total = jlogsumexp(jnp.concatenate([main.ravel(), extra.ravel()]))
        return jnp.where(jnp.isfinite(total), total, -jnp.inf)

    def sample(self, parameters, rng):
        """See :meth:`RelativeBinningMarginalization.sample`."""
        return self.marginal.sample(parameters, rng)
