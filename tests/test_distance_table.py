"""The run-level distance table (bilby_xG.distance_table) against exact
quadrature, alone and inside the time-phase grids."""
import numpy as np
import pytest

import bilby

from bilby_xG import time_phase_marginalization as tpm
from bilby_xG.distance_table import DistanceTable

from test_time_phase_marginalization import (  # noqa: F401 (fixtures)
    DISTANCE_PRIOR, INJECTION, _priors, _setup, setup)

pytest.importorskip("lalsimulation")


@pytest.mark.parametrize("prior", [
    DISTANCE_PRIOR,
    bilby.gw.prior.UniformSourceFrame(minimum=100.0, maximum=10000.0, cosmology="Planck15",
                                      name="luminosity_distance")])
def test_table_against_quadrature(prior):
    """Random (a, b) about the prior's edges and at SNRs up to 100: within
    1e-3 nats wherever the table holds, except at cells so far below their
    peak (|F| > 1e6) that only float64 round-off is left."""
    d_ref = float(prior.rescale(0.5))
    table = DistanceTable(d_ref, prior.minimum, prior.maximum, prior.ln_prob)
    rng = np.random.default_rng(2)
    n = 4000
    s = np.exp(rng.uniform(table.y[1], table.y[-3], n))
    kind = rng.integers(0, 3, n)
    x = np.where(kind == 0, rng.uniform(-100, 100, n),
                 np.where(kind == 1, table.u_min * s + rng.normal(0, 3, n),
                          table.u_max * s + rng.normal(0, 3, n)))
    a, b = x * s, s ** 2
    approx, held = table(a, b)
    exact = table.exact(a, b)
    keep = held & (np.abs(exact) < 1e6)
    assert held.mean() > 0.6
    assert np.max(np.abs(approx - exact)[keep]) < 1e-3


def test_grid_with_table_matches_quadrature(setup):
    """The marginal at the injection and at points the data disfavour
    (every cell kept) agrees with the table off; most cells come from the
    table."""
    marginal, _, injection, _ = setup
    priors = _priors()
    priors["luminosity_distance"] = DISTANCE_PRIOR
    like = tpm.TimePhaseMarginalizedGravitationalWaveTransient(
        marginal.interferometers, marginal.waveform_generator, priors=priors,
        distance_marginalization=True, distance_table=True)
    d_ref = like._distance.d_ref
    points = [dict(injection, luminosity_distance=d_ref),
              dict(injection, luminosity_distance=d_ref, mass_1=60.0, mass_2=20.0,
                   ra=2.0, dec=-0.6, psi=1.0, theta_jn=1.4)]
    for point in points:
        like._distance.use_table = False
        off = like.log_likelihood_ratio(dict(point))
        like._distance.use_table = True
        on = like.log_likelihood_ratio(dict(point))
        grid, _ = like._grid(dict(point))
        grid.log_marginal()
        assert on == pytest.approx(off, abs=1e-3)
        assert getattr(grid, "n_exact", 0) < 0.5 * grid._distance_stats()["n"]
