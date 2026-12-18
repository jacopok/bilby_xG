"""The distance marginal from a table built once per likelihood.

The grids of :mod:`bilby_xG.time_phase_marginalization` need, for every
(tau, phase) cell they keep, the distance marginal

    F(a, b) = ln int p(d) exp(u a - u^2 b / 2) dd,    u = d_ref / d,

a function of the cell's two numbers a = Re<d, h_ref> and b = <h_ref, h_ref>
only, for a prior that does not change during a run. Summing it on
quadrature nodes for each cell costs a few hundred exponentials a cell. A
quiet point keeps every cell (~1e5), so that sum was most of such a call.
:class:`DistanceTable` tabulates F once, exactly
(:func:`bilby_xG.distance_marginalization.log_marginal`), and a call
interpolates it.

**Variables.** With s = sqrt(b) (the template's SNR at d_ref), x = a / s and
the prior's range in w = u s, [w_min, w_max] = s [u_min, u_max],

    F = ln int p_w(w) exp(w x - w^2 / 2) dw,

a Gaussian of unit width in w about x, over the prior. Its steep part, the
profile F_p = w* x - w*^2 / 2 (w* = x clipped to [w_min, w_max]), is
analytic. The rest, R = F - F_p, is smooth on a unit scale in
xi = x - w_min, the distance from the prior's far edge (d_max) in
conditional widths: the edge sits at xi = 0 for every s. Far from it on
either side R is logarithmic in |xi| (ln of a Mills ratio below the edge, ln
p_w(x) inside), so the table's columns are uniform in zeta = asinh(xi) (unit
steps near the edge, logarithmic far away) and its rows uniform in
y = ln s. A row's R and dR/dzeta are interpolated to each of the call's
phases (b) by cubic Lagrange in y, then each cell by cubic Hermite in zeta.

**Where it holds.** The prior's near edge (d_min), at
xi_max = (u_max - u_min) s, moves with y across the rows of a stencil. A
cell is taken from the table when it is EDGE_MARGIN conditional widths below
that edge in every row of its stencil, or when the whole prior is narrow
there (xi_max at most NARROW in conditional widths, so the edge moves by a
small fraction of a width across the stencil). Cells outside the table's y
and zeta ranges, or near d_min, are left to the caller's exact quadrature
(:meth:`DistanceTable.lookup` returns which). The accuracy is checked by
:meth:`DistanceTable.check` against the exact integral.
"""
import numpy as np
from scipy.special import logsumexp

from . import distance_marginalization as dm

#: rows: y = ln sqrt(b) on [Y_MIN, Y_MAX], steps H_Y
Y_MIN = np.log(1e-4)
Y_MAX = np.log(1e5)
H_Y = 0.04
#: columns: zeta = asinh(xi) on [ZETA_MIN, ZETA_MAX], steps H_ZETA
ZETA_MIN = -12.0
ZETA_MAX = 11.0
H_ZETA = 0.04
#: the near edge (d_min): a cell at least EDGE_MARGIN widths below it in
#: every row of its stencil, or a prior at most NARROW widths wide there
EDGE_MARGIN = 10.0
NARROW = 2.0
#: table points per exact evaluation batch (memory: ~250 nodes a point)
BUILD_CHUNK = 4096


def _marginal_and_mean(a, b, d_ref, d_min, d_max, ln_prior):
    """F(a, b) and E[u] under p(d) exp(u a - u^2 b / 2), on the nodes of
    :func:`bilby_xG.distance_marginalization.log_marginal`."""
    y, lw = dm._nodes(dm._pieces(a, b, d_ref, d_min, d_max))
    e = dm._log_integrand(y, a[..., None], b[..., None], d_ref, ln_prior) + lw
    f = logsumexp(e, axis=-1)
    with np.errstate(divide="ignore"):
        mean = np.exp(logsumexp(e + np.log(d_ref) - y, axis=-1) - f)
    return f, mean


def _lagrange4(t):
    """Cubic Lagrange weights of nodes -1, 0, 1, 2 at t in [0, 1)."""
    return np.stack([-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2,
                     -(t + 1) * t * (t - 2) / 2, (t + 1) * t * (t - 1) / 6])


_SHARED = {}


def shared_table(d_ref, prior):
    """The :class:`DistanceTable` of ``prior`` (a bilby prior on the
    luminosity distance) at ``d_ref``, built once per process: the exact
    and the relative-binning marginals of a run, and a likelihood built
    again in the same process, share it. Build it in the parent before a
    pool forks, and the workers inherit it."""
    key = (float(d_ref), float(prior.minimum), float(prior.maximum), repr(prior))
    if key not in _SHARED:
        _SHARED[key] = DistanceTable(d_ref, prior.minimum, prior.maximum, prior.ln_prob)
    return _SHARED[key]


class DistanceTable:
    """R = F - F_p and dR/dzeta on the (y, zeta) grid, for the prior
    ``ln_prior`` (log density of d) on [d_min, d_max] and the reference
    distance d_ref."""

    def __init__(self, d_ref, d_min, d_max, ln_prior, y_range=(Y_MIN, Y_MAX), h_y=H_Y,
                 zeta_range=(ZETA_MIN, ZETA_MAX), h_zeta=H_ZETA):
        self.d_ref, self.d_min, self.d_max = float(d_ref), float(d_min), float(d_max)
        self.ln_prior = ln_prior
        self.u_min, self.u_max = self.d_ref / self.d_max, self.d_ref / self.d_min
        self.n_y = int(round((y_range[1] - y_range[0]) / h_y)) + 1
        self.n_z = int(round((zeta_range[1] - zeta_range[0]) / h_zeta)) + 1
        self.y = np.linspace(y_range[0], y_range[1], self.n_y)
        self.zeta = np.linspace(zeta_range[0], zeta_range[1], self.n_z)
        self.h_y, self.h_zeta = self.y[1] - self.y[0], self.zeta[1] - self.zeta[0]
        Y, Z = np.meshgrid(self.y, self.zeta, indexing="ij")
        self.R, self.dR = self._residual(Y.ravel(), Z.ravel())
        self.R = self.R.reshape(Y.shape)
        self.dR = self.dR.reshape(Y.shape)

    def exact(self, a, b):
        """F(a, b) by quadrature (elementwise)."""
        return dm.log_marginal(a, b, self.d_ref, self.d_min, self.d_max, self.ln_prior)

    def profile(self, a, b):
        """F_p(a, b) = max over u in the prior of u a - u^2 b / 2."""
        u = np.clip(a / np.maximum(b, 1e-300), self.u_min, self.u_max)
        return u * (a - u * b / 2)

    def _residual(self, y, zeta):
        s = np.exp(y)
        xi = np.sinh(zeta)
        x = xi + self.u_min * s
        a, b = x * s, s ** 2
        R, dR = np.empty(len(y)), np.empty(len(y))
        for i in range(0, len(y), BUILD_CHUNK):
            c = slice(i, i + BUILD_CHUNK)
            f, mean_u = _marginal_and_mean(a[c], b[c], self.d_ref, self.d_min, self.d_max,
                                           self.ln_prior)
            w_star = np.clip(x[c], self.u_min * s[c], self.u_max * s[c])
            R[c] = f - (w_star * x[c] - w_star ** 2 / 2)
            # dF/dxi = E[w] = s E[u]; dF_p/dxi = w*; dxi/dzeta = cosh(zeta)
            dR[c] = (s[c] * mean_u - w_star) * np.cosh(zeta[c])
        return R, dR

    # -- a call: the rows for its phases, then the cells --------------------

    def rows(self, b, a_lo, a_hi):
        """The table interpolated to the phases' b (n_phase,), over the
        columns that a in [a_lo, a_hi] can reach: a dict for
        :meth:`lookup`."""
        b = np.asarray(b, float)
        s = np.sqrt(np.maximum(b, 1e-300))
        y = np.log(s)
        t = (y - self.y[0]) / self.h_y
        j = np.floor(t).astype(np.int64)
        ok = (j >= 1) & (j <= self.n_y - 3)
        jc = np.clip(j, 1, self.n_y - 3)
        weights = _lagrange4(t - jc)                       # (4, n_phase)
        w_min = self.u_min * s
        xi_lo = np.min(a_lo / s - w_min)
        xi_hi = np.max(a_hi / s - w_min)
        k0 = int(np.clip(np.floor((np.arcsinh(xi_lo) - self.zeta[0]) / self.h_zeta), 0,
                         self.n_z - 2))
        k1 = int(np.clip(np.ceil((np.arcsinh(xi_hi) - self.zeta[0]) / self.h_zeta) + 1, k0 + 2,
                         self.n_z))
        R = sum(weights[i][:, None] * self.R[jc - 1 + i, k0:k1] for i in range(4))
        dR = sum(weights[i][:, None] * self.dR[jc - 1 + i, k0:k1] for i in range(4))
        # the near edge in the stencil's lowest row (y - 2 h_y at worst)
        span = (self.u_max - self.u_min) * s
        x_max = np.where(span * np.exp(2 * self.h_y) <= NARROW, np.inf,
                         self.u_max * s * np.exp(-2 * self.h_y) - EDGE_MARGIN)
        return dict(s=s, inv_s=1 / s, w_min=w_min, w_max=self.u_max * s, x_max=x_max,
                    ok=ok, k0=k0, n=k1 - k0, R=R.ravel(), dR=dR.ravel())

    def lookup(self, rows, a, col):
        """F at the cells (a, phase index col) and the mask of the cells
        the table holds (the others are left to exact quadrature)."""
        inv_s = rows["inv_s"][col]
        w_min = rows["w_min"][col]
        x = a * inv_s
        xi = x - w_min
        z = (np.arcsinh(xi) - self.zeta[0]) / self.h_zeta - rows["k0"]
        k = np.floor(z).astype(np.int64)
        n = rows["n"]
        ok = rows["ok"][col] & (k >= 0) & (k <= n - 2) & (x <= rows["x_max"][col])
        k = np.clip(k, 0, n - 2)
        t = z - k
        index = col * n + k
        f0, f1 = rows["R"][index], rows["R"][index + 1]
        d0, d1 = rows["dR"][index] * self.h_zeta, rows["dR"][index + 1] * self.h_zeta
        delta = f1 - f0
        out = 2 * (-delta) + d0 + d1
        out *= t
        out += 3 * delta - 2 * d0 - d1
        out *= t
        out += d0
        out *= t
        out += f0
        w_star = np.clip(x, w_min, rows["w_max"][col])
        out += w_star * x - w_star ** 2 / 2
        return out, ok

    def cells(self, a, b):
        """F at cells with their own b each (relative binning's: b changes
        with tau and the phase), and the mask of the cells the table holds:
        cubic Lagrange in y at the cell's two zeta nodes, then cubic Hermite
        in zeta, as :meth:`rows` and :meth:`lookup` do for a whole row."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        if self.__dict__.get("_stencil") is None:
            R, dR = self.R.ravel(), self.dR.ravel()
            # each point with its right neighbour in zeta (the last column's
            # is never read: k <= n_z - 2), flat
            self._stencil = np.stack([R, np.roll(R, -1), dR * self.h_zeta,
                                      np.roll(dR, -1) * self.h_zeta], axis=1).ravel()
            self._rows4 = (np.arange(4) * self.n_z * 4)[:, None] + np.arange(4)   # (4, 4)
        b = np.maximum(b, 1e-300)
        s = np.sqrt(b)
        t = (0.5 * np.log(b) - self.y[0]) / self.h_y
        j = np.floor(t)
        jc = np.minimum(np.maximum(j, 1), self.n_y - 3)
        x = a / s
        w_min = self.u_min * s
        z = (np.arcsinh(x - w_min) - self.zeta[0]) / self.h_zeta
        k = np.floor(z)
        kc = np.minimum(np.maximum(k, 0), self.n_z - 2)
        if (self.u_max - self.u_min) * np.exp(2 * self.h_y) * np.max(s) <= NARROW:
            x_max = np.inf
        else:
            x_max = self.u_max * np.exp(-2 * self.h_y) * s - EDGE_MARGIN
            x_max[(self.u_max - self.u_min) * np.exp(2 * self.h_y) * s <= NARROW] = np.inf
        ok = (j == jc) & (k == kc) & (x <= x_max)
        # cubic Lagrange weights of rows jc - 1 .. jc + 2 at t - jc
        t -= jc
        tm1, tm2, tp1 = t - 1, t - 2, t + 1
        q, r = t * tm1, tp1 * tm2
        weights = np.empty((len(t), 4))
        weights[:, 0] = q * tm2 * (-1 / 6)
        weights[:, 1] = r * tm1 * 0.5
        weights[:, 2] = r * t * -0.5
        weights[:, 3] = q * tp1 * (1 / 6)
        flat = (((jc - 1) * self.n_z + kc) * 4).astype(np.int64)
        values = self._stencil.take(flat[:, None, None] + self._rows4)   # (n, row, q)
        f0, f1, d0, d1 = np.einsum("nr,nrq->qn", weights, values)
        u = z - kc
        delta = f1 - f0
        out = (((d0 + d1 - 2 * delta) * u + 3 * delta - 2 * d0 - d1) * u + d0) * u + f0
        w_star = np.minimum(np.maximum(x, w_min), self.u_max * s)
        return out + w_star * x - w_star ** 2 / 2, ok

    def __call__(self, a, b):
        """F at arbitrary (a, b) pairs (each its own row; for tests) and
        the mask."""
        a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
        a, b = a.ravel(), b.ravel()
        out, ok = np.empty(len(a)), np.zeros(len(a), bool)
        for i in range(len(a)):
            rows = self.rows(b[i:i + 1], a[i], a[i])
            o, k = self.lookup(rows, a[i:i + 1], np.zeros(1, np.int64))
            out[i], ok[i] = o[0], k[0]
        return out, ok

    def check(self, n=20000, rng=None, snr_max=100.0):
        """The largest |table - exact| over n random (a, b) pairs the table
        holds, |F| < 1e6 (b log-uniform over the rows, a / sqrt(b) uniform on
        [-snr_max, snr_max] and about the prior's edges), and the fraction
        held."""
        rng = np.random.default_rng(1) if rng is None else rng
        y = rng.uniform(self.y[1], self.y[-3], n)
        s = np.exp(y)
        kind = rng.integers(0, 3, n)
        x = np.where(kind == 0, rng.uniform(-snr_max, snr_max, n),
                     np.where(kind == 1, self.u_min * s + rng.normal(0, 3, n),
                              self.u_max * s + rng.normal(0, 3, n)))
        a, b = x * s, s ** 2
        approx, ok = self(a, b)
        exact = self.exact(a, b)
        # |F| > 1e6: cells with no mass, where only float64 round-off is left
        err = np.abs(approx - exact)[ok & (np.abs(exact) < 1e6)]
        return dict(max_abs=float(err.max()) if len(err) else None,
                    p99=float(np.quantile(err, 0.99)) if len(err) else None,
                    held=float(ok.mean()), n=n)
