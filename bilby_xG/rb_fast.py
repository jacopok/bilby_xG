# Licensed under an MIT style license -- see LICENSE

"""A fast evaluation of :class:`bilby_xG.rb_marginalization.RelativeBinningMarginalization`.

The same function, the marginal of the mode-by-mode relative-binning
likelihood over time, phase and distance (same bins, summary data, fiducial,
peak selection and Gauss-Hermite rule), for a point-by-point sampler on CPU.
Where the general class spends ~15 ms a call in Python around ~2 ms of LAL
(GW150914, 303 bins), this one keeps the arithmetic and drops the rest:

* **the waveform**: LAL's ``SimInspiralChooseFDWaveformSequence`` once per
  mode, with its ``lal.Dict`` and frequency vector built once (the source's
  ``SimInspiralWaveformParamsInsert<Name>`` options, the mode array, an extra
  leading frequency per mode if asked), rather than through bilby's
  generator and conversion;
* **the response** at the edges with the Earth's rotation, its orbit and the
  detectors' size off (the only setting this class accepts): the antenna
  patterns and the delay once per detector, F+ h+ + Fx hx times the arrival
  phase; the ratio to the fiducial's and the calibration factor (bilby's
  spline, as weights on its nodes) as the likelihood's;
* **the harmonics' coefficients** (``precessing_scheme="ratio"``): the
  summary data's contraction with the scheme's coefficients is fixed, so G,
  H0 and C+- are a few products of the edge values with precomputed arrays;
* **the peak**: |z_M| on a coarse grid fine enough for the full band (the
  general class's step for the band holding the signal, or finer), from a
  precomputed phase matrix, three local refinements by precomputed offsets,
  then Newton's method in (tau, phase) as the general class does (one
  evaluation of z, its derivatives and H per step);
* **the cells**: the Gauss-Hermite rule about the peak and its images, with
  the distance marginal from the run's table
  (:func:`bilby_xG.distance_table.shared_table`; exact quadrature for the
  cells it does not hold).

Components the general class integrates over the whole phase circle (points
without a negative-definite Hessian at their best peak) are handed back to
it. Agreement with the general class: checked by :meth:`check`.
"""
import time as _time

import numpy as np
from bilby.core.utils import parsec, solar_mass
from scipy.special import logsumexp

from . import rb_marginalization as rbm
from .distance_table import shared_table

#: refinements of the coarse peak, each a local grid of N_LOCAL points
#: over +-(previous step) (steps / 4)
N_REFINE = 3
N_LOCAL = 9
#: parameters the waveform takes as they are sampled
SOURCE_KEYS = ("a_1", "tilt_1", "phi_12", "a_2", "tilt_2", "phi_jl", "theta_jn")
_SOURCE_DEFAULTS = dict(
    waveform_approximant="IMRPhenomPv2", reference_frequency=50.0, minimum_frequency=20.0,
    catch_waveform_errors=False, pn_spin_order=-1, pn_tidal_order=-1, pn_phase_order=-1,
    pn_amplitude_order=0)


def cexp(x):
    """exp(i x) of a real array (cos and sin: cheaper than a complex exp)."""
    out = np.empty(np.shape(x), complex)
    np.cos(x, out=out.real)
    np.sin(x, out=out.imag)
    return out


def component_masses(parameters):
    """mass_1, mass_2 (solar masses) where they follow from the parameters
    unambiguously (the sampler's chirp_mass and mass_ratio, or mass_1 and
    mass_2 alone), as bilby's conversion has them; None otherwise (the
    caller then converts)."""
    p = parameters
    masses = {"mass_1", "mass_2", "total_mass", "symmetric_mass_ratio"}
    if "chirp_mass" in p and "mass_ratio" in p and not masses & set(p):
        q = float(p["mass_ratio"])
        total = float(p["chirp_mass"]) * (1 + q) ** 1.2 / q ** 0.6
        m1 = total / (1 + q)
        return m1, m1 * q
    if "mass_1" in p and "mass_2" in p and not {"chirp_mass", "mass_ratio"} & set(p):
        return float(p["mass_1"]), float(p["mass_2"])
    return None


class EdgeWaveform:
    """Each mode's polarisations at the bin edges, from LAL directly: what
    :func:`bilby_xG.source.lal_binary_black_hole_relative_binning_individual_modes`
    returns with ``fiducial=0`` and that mode alone in ``mode_array``.
    ``leading``: an extra first frequency for a mode's sequence (dropped
    from its output), ``{mode_key: f0 or None}``. ``anchor``: a mode ``[l,
    m]`` added to every other mode's call and, called alone, subtracted
    from it (IMRPhenomXPHM's SpinTaylor angles start at 2 f_min / max|m| of
    the call's modes: with the highest |m| as anchor every mode gets the
    angles of the call with all the modes); the anchor mode's own entry is
    its call alone."""

    def __init__(self, waveform_arguments, edges, modes, leading=None, anchor=None):
        # kept for pickling: LAL's dicts and vectors do not pickle, and are
        # rebuilt from these
        self._init = (dict(waveform_arguments), np.asarray(edges, float),
                      [list(m) for m in modes], dict(leading or {}),
                      None if anchor is None else [int(x) for x in anchor])
        self._setup(*self._init)

    def __getstate__(self):
        return {"_init": self._init}

    def __setstate__(self, state):
        self._init = tuple(state["_init"]) + (None,) * (5 - len(state["_init"]))
        self._setup(*self._init)

    def _setup(self, waveform_arguments, edges, modes, leading, anchor=None):
        import lal
        import lalsimulation as ls
        args = dict(_SOURCE_DEFAULTS)
        args.update({k: v for k, v in waveform_arguments.items()
                     if k not in ("mode_array", "frequency_bin_edges")})
        self.approximant = ls.GetApproximantFromString(args["waveform_approximant"])
        self.f_ref = float(args["reference_frequency"])
        self.catch = bool(args["catch_waveform_errors"])
        self.keys, self._calls = [], []
        edges = np.asarray(edges, float)
        leading = leading or {}
        if anchor is not None and list(anchor) not in [list(m) for m in modes]:
            raise ValueError(f"the anchor {anchor} must be one of the modes {modes}")
        anchor_key = None if anchor is None else f"{anchor[0]},{anchor[1]}"
        # the anchor first: the others subtract it
        if anchor is not None:
            modes = [list(anchor)] + [list(m) for m in modes if list(m) != list(anchor)]
        self._order = None
        for ell, emm in modes:
            key = f"{ell},{emm}"
            d = lal.CreateDict()
            ls.SimInspiralWaveformParamsInsertPNSpinOrder(d, int(args["pn_spin_order"]))
            ls.SimInspiralWaveformParamsInsertPNTidalOrder(d, int(args["pn_tidal_order"]))
            ls.SimInspiralWaveformParamsInsertPNPhaseOrder(d, int(args["pn_phase_order"]))
            ls.SimInspiralWaveformParamsInsertPNAmplitudeOrder(d, int(args["pn_amplitude_order"]))
            ls.SimInspiralWaveformParamsInsertTidalLambda1(d, 0.0)
            ls.SimInspiralWaveformParamsInsertTidalLambda2(d, 0.0)
            for name, value in args.items():
                setter = getattr(ls, "SimInspiralWaveformParamsInsert" + name, None)
                if setter is not None:
                    setter(d, value)
            mode_array = ls.SimInspiralCreateModeArray()
            ls.SimInspiralModeArrayActivateMode(mode_array, ell, emm)
            if anchor is not None and key != anchor_key:
                ls.SimInspiralModeArrayActivateMode(mode_array, int(anchor[0]), int(anchor[1]))
            ls.SimInspiralWaveformParamsInsertModeArray(d, mode_array)
            f0 = leading.get(key)
            drop = int(f0 is not None and len(edges) > 0 and edges[0] > f0)
            frequencies = np.concatenate([[f0], edges]) if drop else edges
            vector = lal.CreateREAL8Vector(len(frequencies))
            vector.data = frequencies
            self.keys.append(key)
            self._calls.append((d, vector, drop))
        self._anchored = anchor is not None
        if self._anchored:
            # back to the caller's order
            given = [f"{l},{m}" for l, m in self._init[2]]
            self._order = [self.keys.index(k) for k in given]
            self.keys = given
        self._ls = ls

    def __call__(self, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2,
                 tilt_2, phi_jl, theta_jn, phase):
        """(plus, cross), each (n_modes, n_edges); None if LAL failed and
        the source catches its errors."""
        from bilby.gw.conversion import bilby_to_lalsimulation_spins
        m1, m2 = mass_1 * solar_mass, mass_2 * solar_mass
        distance = luminosity_distance * 1e6 * parsec
        iota, s1x, s1y, s1z, s2x, s2y, s2z = bilby_to_lalsimulation_spins(
            theta_jn=theta_jn, phi_jl=phi_jl, tilt_1=tilt_1, tilt_2=tilt_2, phi_12=phi_12,
            a_1=a_1, a_2=a_2, mass_1=m1, mass_2=m2, reference_frequency=self.f_ref,
            phase=phase)
        plus, cross = [], []
        try:
            for d, vector, drop in self._calls:
                hp, hc = self._ls.SimInspiralChooseFDWaveformSequence(
                    float(phase), float(m1), float(m2), float(s1x), float(s1y), float(s1z),
                    float(s2x), float(s2y), float(s2z), self.f_ref, float(distance),
                    float(iota), d, self.approximant, vector)
                plus.append(hp.data.data[drop:])
                cross.append(hc.data.data[drop:])
        except Exception:
            if not self.catch:
                raise
            return None
        plus, cross = np.array(plus), np.array(cross)
        if self._anchored:
            plus[1:] -= plus[0]
            cross[1:] -= cross[0]
            plus, cross = plus[self._order], cross[self._order]
        return plus, cross


class FastRelativeBinningMarginalization:
    """:class:`~bilby_xG.rb_marginalization.RelativeBinningMarginalization`
    ``marginal`` evaluated fast (see the module's docstring); ``waveform``
    an :class:`EdgeWaveform` for its likelihood's source. ``distance_table``:
    the distance marginal of the cells from the run's table (else the
    general class's quadrature)."""

    def __init__(self, marginal, waveform, distance_table=True):
        m = marginal
        lk = m.likelihood
        if m.split:
            raise ValueError("precessing_scheme='split' is not supported")
        if m.quadrature != "gauss-hermite":
            raise ValueError("only the Gauss-Hermite rule is supported")
        if any(getattr(lk, name, False) for name in (
                "earth_rotation_time_delay", "earth_rotation_beam_patterns", "finite_size",
                "orbital_motion")):
            raise ValueError("the fast path needs the Earth's rotation, its orbit and the "
                             "detectors' size off")
        if m.time_key != "geocent_time":
            raise ValueError("the fast path needs geocent_time sampled")
        if list(waveform.keys) != list(m.keys):
            raise ValueError(f"waveform modes {waveform.keys} are not the likelihood's {m.keys}")
        self.marginal, self.waveform = m, waveform
        self.f = np.asarray(m.f_edges, float)
        self.w = np.asarray(m.widths, float)
        self.ms = m.ms
        self.n_g = len(self.ms)
        self.sm = m.sign * self.ms
        self.dm = self.sm[:, None] - self.sm[None, :]
        self.onehot = m.onehot
        self.ifos = list(lk.interferometers)
        self.start = np.array([float(ifo.strain_data.start_time) for ifo in self.ifos])
        self.inv_ref = np.array([[1 / np.asarray(lk.per_detector_per_mode_fiducial_waveform_points[
            ifo.name][k]) for k in m.keys] for ifo in self.ifos])
        from .calibration import calibration_at
        cal = calibration_at(self.ifos, lk.bin_freqs)
        self.calibration = [cal.get(ifo.name) for ifo in self.ifos]

        # the summary data contracted with the ratio scheme's coefficients
        # (r0 = (p + q) / 2, r1 = (q - p) / w; see harmonic_coefficients)
        summary = [lk.summary_data[ifo.name] for ifo in self.ifos]
        keys = m.keys
        a0 = np.array([[s["a0"][k] for k in keys] for s in summary])
        a1 = np.array([[s["a1"][k] for k in keys] for s in summary])
        b0 = np.array([[[s["b0"][k][kp] for kp in keys] for k in keys] for s in summary])
        b1 = np.array([[[s["b1"][k][kp] for kp in keys] for k in keys] for s in summary])
        b2 = np.array([[[lk._second_order_summary_data(ifo.name)[k][kp] for kp in keys]
                        for k in keys] for ifo in self.ifos])
        w = self.w
        n_e = len(self.f)
        g_p = 0.5 * a0 - a1 / w
        g_q = 0.5 * a0 + a1 / w
        c_pp = 0.25 * b0 - b1 / w + b2 / w ** 2
        c_qq = 0.25 * b0 + b1 / w + b2 / w ** 2
        c_pq = 0.25 * b0 - b2 / w ** 2   # P Q* in C+, Q P* in C-
        # per edge: an edge is the left end (p) of the bin to its right and
        # the right end (q) of the one to its left
        self.g_edge = np.zeros(a0.shape[:2] + (n_e,), complex)
        self.g_edge[..., :-1] += g_p
        self.g_edge[..., 1:] += g_q
        self.d_edge = np.zeros(b0.shape[:3] + (n_e,), complex)
        self.d_edge[..., :-1] += c_pp
        self.d_edge[..., 1:] += c_qq
        self.c_pq = c_pq
        # C-_kj = conj(C+_jk) if the summary data are Hermitian in the modes
        scale = np.max(np.abs(c_pq))
        self.hermitian = bool(np.max(np.abs(c_pq - np.conj(np.swapaxes(c_pq, 1, 2))))
                              <= 1e-12 * scale)
        n_k = len(keys)
        self.group_pairs = np.kron(self.onehot, self.onehot).T      # (g g, k k)
        self.twopi_f = 2 * np.pi * self.f
        if not np.allclose(np.diff(self.f), self.w, rtol=1e-12, atol=0):
            raise ValueError("the bins' widths are not the edges' differences")
        self.tensors = np.array([ifo.detector_tensor for ifo in self.ifos])   # (det, 3, 3)
        self.vertices = [np.asarray(ifo.vertex, float) for ifo in self.ifos]
        self.sm_powers = np.stack([np.ones_like(self.sm), self.sm, self.sm ** 2])   # (3, g)
        self.dm_powers = np.stack([np.ones(self.dm.size), self.dm.ravel(),
                                   self.dm.ravel() ** 2], axis=1)                 # (g g, 3)
        self.moments = np.stack([np.ones(n_e), 2j * np.pi * self.f,
                                 (2j * np.pi * self.f) ** 2], axis=1)   # (e, 3)
        self._n_k = n_k

        # the time prior (uniform: its bounds) and the distance table
        prior = m.time_prior
        self._uniform_time = type(prior).__name__ == "Uniform"
        self._t_bounds = (float(prior.minimum), float(prior.maximum))
        self._ln_t = -np.log(self._t_bounds[1] - self._t_bounds[0])
        self.table = None
        if m.distance_marginalization and distance_table:
            self.table = shared_table(m.d_ref, m.distance_prior)

        # the peak search: a coarse grid fine enough for the whole band
        # (the general class's step for the band holding the signal is
        # at least this), and the refinements' offsets
        band = max(self.f[-1] - self.f[0], 1e-3)
        step = max(rbm.COARSE_STEP / band, m.search_half_width / rbm.MAX_COARSE)
        n = int(np.ceil(m.search_half_width / step))
        self.coarse_taus = step * np.arange(-n, n + 1)
        self.coarse = np.exp(2j * np.pi * np.outer(self.f, self.coarse_taus))
        self.local = []
        for _ in range(N_REFINE):
            offsets = step * np.linspace(-1, 1, N_LOCAL)
            self.local.append((offsets, np.exp(2j * np.pi * np.outer(self.f, offsets))))
            step /= 4
        t, weights = np.polynomial.hermite.hermgauss(m.n_gh)
        self.gh_t = t
        self.gh_lw = np.log(weights) + t ** 2
        self.timing = dict(waveform=0.0, marginal=0.0, calls=0)

    # -- one point -------------------------------------------------------

    def _source(self, parameters):
        """The source parameters at the reference (phase 0, d_ref)."""
        m = self.marginal
        masses = component_masses(parameters)
        if masses is None or any(k not in parameters for k in SOURCE_KEYS):
            converted, _ = m.likelihood.waveform_generator.parameter_conversion(dict(parameters))
            masses = converted["mass_1"], converted["mass_2"]
            parameters = converted
        return dict(mass_1=masses[0], mass_2=masses[1], luminosity_distance=m.d_ref,
                    **{k: float(parameters[k]) for k in SOURCE_KEYS}, phase=0.0)

    def harmonics(self, parameters):
        """G (n_g, n_edges), H0 (n_g, n_g), C+, C- (n_g, n_g, n_bins) of a
        point, and its projection time; None if the waveform failed."""
        m = self.marginal
        t_project = float(m.projection_time(parameters))
        h = self.waveform(**self._source(parameters))
        if h is None:
            return None
        plus, cross = h
        from bilby_cython.geometry import get_polarization_tensor, time_delay_from_geocenter
        ra, dec, psi = (float(parameters[k]) for k in ("ra", "dec", "psi"))
        e_plus = get_polarization_tensor(ra, dec, t_project, psi, "plus")
        e_cross = get_polarization_tensor(ra, dec, t_project, psi, "cross")
        F_plus = np.einsum("dij,ij->d", self.tensors, e_plus)
        F_cross = np.einsum("dij,ij->d", self.tensors, e_cross)
        ratios = []
        for i in range(len(self.ifos)):
            delay = time_delay_from_geocenter(self.vertices[i], ra, dec, t_project)
            shift = cexp(-self.twopi_f * ((t_project - self.start[i]) + delay))
            r = (F_plus[i] * plus + F_cross[i] * cross) * (shift * self.inv_ref[i])
            if self.calibration[i] is not None:
                factor = self.calibration[i].factor(parameters)
                if factor is not None:
                    r = r * factor
            ratios.append(r)
        R = np.array(ratios)                          # (det, mode, edge)
        Rc = R.conj()
        G = np.einsum("ike,ike->ke", Rc, self.g_edge)
        H0 = np.einsum("ikje,ike,ije->kj", self.d_edge, R, Rc)
        Cp = np.einsum("ikjb,ikb,ijb->kjb", self.c_pq, R[..., :-1], Rc[..., 1:])
        n_k, n_b = self._n_k, len(self.w)
        O, S = self.onehot, self.group_pairs
        G = O.T @ G
        H0 = O.T @ H0 @ O
        Cp = S @ Cp.reshape(n_k * n_k, n_b)
        if self.hermitian:
            Cm = None
        else:
            Cm = S @ np.einsum("ikjb,ikb,ijb->kjb", self.c_pq, R[..., 1:],
                               Rc[..., :-1]).reshape(n_k * n_k, n_b)
        return G, H0, Cp, Cm, t_project

    def _H(self, Cp, Cm, H0, e):
        """H(tau) (n, n_g, n_g) from the edges' exp(2 pi i f tau), e (n,
        n_edges): a bin's exp(2 pi i w tau) is its right edge's over its
        left's."""
        ew = e[:, 1:] * e[:, :-1].conj()
        n = self.n_g
        X = (ew @ Cp.T).reshape(len(e), n, n)
        if Cm is None:
            return H0[None] + X + np.conj(np.swapaxes(X, 1, 2))
        return H0[None] + X + (ew.conj() @ Cm.T).reshape(len(e), n, n)

    def _search(self, G):
        """tau maximising |z_M| (the dominant |m|) within the search
        half-width of the projection time."""
        g = G[self.dominant]
        k = int(np.argmax(np.abs(g @ self.coarse)))
        tau = self.coarse_taus[k]
        for offsets, phase in self.local:
            gc = g * cexp(self.twopi_f * tau)
            tau = tau + offsets[int(np.argmax(np.abs(gc @ phase)))]
        return float(tau)

    def _pieces(self, G, H0, Cp, Cm, taus, phases):
        """The u-independent pieces of ln L and its derivatives at the pairs
        (taus[i], phases[i]), as PointData.derivatives: a, b, and the sums
        giving the gradient and Hessian (each (n,))."""
        e = cexp(np.outer(taus, self.twopi_f))                     # (n, e)
        Z = (G[None] * e[:, None, :]) @ self.moments               # (n, g, 3): z, z', z''
        H = self._H(Cp, Cm, H0, e)                                 # (n, g, g)
        f = cexp(-np.outer(phases, self.sm))                       # (n, g)
        E = f.conj()[:, :, None] * H * f[:, None, :]               # exp(i dm phase) H
        W = self.sm_powers @ (f[:, :, None] * Z)                   # (n, 3, 3): sum sm^k f z^(j)
        S = E.reshape(len(taus), -1) @ self.dm_powers              # (n, 3): sum dm^k E
        return (W[:, 0, 0].real, S[:, 0].real, W[:, 0, 1].real, W[:, 0, 2].real,
                W[:, 1, 0].imag, -S[:, 1].imag, W[:, 1, 1].imag, -W[:, 2, 0].real,
                S[:, 2].real)

    def _profile_u(self, a, b):
        m = self.marginal
        if not m.distance_marginalization:
            return np.ones_like(a)
        return np.clip(a / np.maximum(b, 1e-300), m.u_min, min(m.u_max, 1e300))

    @staticmethod
    def _combine(pieces, u):
        """ln L, gradient (2, n) and Hessian (2, 2, n) at u (n,)."""
        a, b, zt, ztt, zp, ep, ztp, zpp, epp = pieces
        lnl = u * a - u ** 2 * b / 2
        g = np.array([u * zt, u * zp - u ** 2 / 2 * ep])
        h = np.array([[u * ztt, u * ztp], [u * ztp, u * zpp + u ** 2 / 2 * epp]])
        return lnl, g, h

    def _newtons(self, G, H0, Cp, Cm, tau, phases):
        """PointData.newton at the profiled u from (tau, each of phases),
        stepped together: [(Peak, u)]."""
        n = len(phases)
        taus = np.full(n, float(tau))
        phases = np.array(phases, float)
        active = np.ones(n, bool)
        for _ in range(rbm.NEWTON_STEPS):
            idx = np.flatnonzero(active)
            if not len(idx):
                break
            pieces = self._pieces(G, H0, Cp, Cm, taus[idx], phases[idx])
            _, g, h = self._combine(pieces, self._profile_u(pieces[0], pieces[1]))
            det = h[0, 0] * h[1, 1] - h[0, 1] ** 2
            ok = (h[0, 0] < 0) & (h[1, 1] < 0) & (det > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                d_tau = -(h[1, 1] * g[0] - h[0, 1] * g[1]) / det
                d_phase = -(h[0, 0] * g[1] - h[0, 1] * g[0]) / det
                done = (np.abs(d_tau) * np.sqrt(-h[0, 0]) < 1e-6) & \
                    (np.abs(d_phase) * np.sqrt(-h[1, 1]) < 1e-6)
            taus[idx[ok]] += d_tau[ok]
            phases[idx[ok]] += d_phase[ok]
            active[idx[~ok | done]] = False
        pieces = self._pieces(G, H0, Cp, Cm, taus, phases)
        u = self._profile_u(pieces[0], pieces[1])
        lnl, g, h = self._combine(pieces, u)
        return [(rbm.Peak(float(taus[i]), float(np.mod(phases[i], 2 * np.pi)), h[:, :, i],
                          float(lnl[i])), float(u[i])) for i in range(n)]

    def _gh_cells(self, G, H0, Cp, Cm, t_project, c):
        """a, b, ln w of a component's Gauss-Hermite cells (flat)."""
        root2 = np.sqrt(2)
        t = self.gh_t
        rows = c.tau + root2 * c.s_tau * t
        phases = (c.phase + c.slope * (rows - c.tau))[:, None] + root2 * c.s_phase * t[None, :]
        ln_cell = (np.log(2 * c.s_tau * c.s_phase / (2 * np.pi)) + self.gh_lw[:, None]
                   + self.gh_lw[None, :])
        e = cexp(np.outer(rows, self.twopi_f))                       # (r, e)
        z = e @ G.T                                                  # (r, g)
        H = self._H(Cp, Cm, H0, e)                                   # (r, g, g)
        shifts = np.asarray(c.shifts)
        F = cexp(-(self.sm[None, :, None, None]
                   * (phases[None, None] + shifts[:, None, None, None])))   # (s, g, r, c)
        a = np.einsum("sgrc,rg->src", F, z).real
        HF = np.einsum("rgh,shrc->sgrc", H, F)
        b = np.einsum("sgrc,sgrc->src", F.conj(), HF).real
        if self._uniform_time:
            t_abs = t_project + rows
            ln_t = np.where((t_abs >= self._t_bounds[0]) & (t_abs <= self._t_bounds[1]),
                            self._ln_t, -np.inf)
        else:
            with np.errstate(divide="ignore"):
                ln_t = self.marginal.time_prior.ln_prob(t_project + rows)
        ln_w = np.broadcast_to(ln_cell[None] + ln_t[None, :, None], a.shape)
        return a.ravel(), b.ravel(), ln_w.ravel()

    def _masses(self, a, b, ln_w):
        m = self.marginal
        if not m.distance_marginalization:
            return a - b / 2 + ln_w
        if self.table is None:
            return m.cell_masses(rbm.Grid(None, None, a, b, ln_w))
        out, held = self.table.cells(a, b)
        if not np.all(held):
            rest = ~held
            out[rest] = m.cell_masses(rbm.Grid(None, None, a[rest], b[rest],
                                               np.zeros(int(rest.sum()))))
        return out + ln_w

    def evaluate(self, parameters):
        """ln of the marginal at ``parameters``, and the peaks found."""
        t0 = _time.perf_counter()
        out = self.harmonics(parameters)
        t1 = _time.perf_counter()
        self.timing["waveform"] += t1 - t0
        self.timing["calls"] += 1
        if out is None:
            return -np.inf, None
        G, H0, Cp, Cm, t_project = out
        if not (np.all(np.isfinite(G)) and np.all(np.isfinite(H0))):
            return -np.inf, None
        self.dominant = int(np.argmax(np.diag(H0).real))
        M = int(self.ms[self.dominant])
        tau = self._search(G)
        z = np.sum(G[self.dominant] * cexp(self.twopi_f * tau))
        phases = (np.angle(z) + 2 * np.pi * np.arange(M)) / (self.marginal.sign * M)
        peaks = sorted(self._newtons(G, H0, Cp, Cm, tau, phases), key=lambda x: -x[0].lnl)
        n = self.n_g
        Cp3 = Cp.reshape(n, n, -1)
        Cm3 = np.conj(np.swapaxes(Cp3, 0, 1)) if Cm is None else Cm.reshape(n, n, -1)
        data = rbm.PointData(self.ms, self.marginal.sign, self.f, G, H0, Cp3, Cm3, self.w,
                             t_project=t_project)
        masses = []
        for c in self.marginal.components(data, peaks):
            if c.full_circle:
                grid = self.marginal.cells(data, c, "trapezoid")
                masses.append(self._masses(grid.a, grid.b, grid.ln_w))
            else:
                masses.append(self._masses(*self._gh_cells(G, H0, Cp, Cm, t_project, c)))
        result = float(logsumexp(np.concatenate(masses)))
        self.timing["marginal"] += _time.perf_counter() - t1
        return result, peaks

    def log_likelihood_ratio(self, parameters):
        return self.evaluate(parameters)[0]

    def check(self, points):
        """|fast - general| at each of ``points`` (the general class's
        marginal, with its own distance quadrature)."""
        return np.array([self.log_likelihood_ratio(p) - self.marginal.log_likelihood_ratio(p)
                         for p in points])
