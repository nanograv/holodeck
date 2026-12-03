"""Statistical checks of the Poisson-realization code used for the GWB and the loudest single sources.

The mean over many realizations of sum_i N_i * h_i^2 must equal sum_i lambda_i * h_i^2.  Cells with zero
expected number are skipped internally, so these tests include many of them.
"""

import numpy as np
import pytest

from holodeck import gravwaves, single_sources

NREALS = 4000


def _problem(seed=0):
    rng = np.random.default_rng(seed)
    M, Q, Z, F = 12, 10, 8, 4
    num = 10**rng.uniform(-3, 1.5, (M, Q, Z, F))
    num[rng.uniform(size=(M, Q, Z)) < 0.5] = 0.0          # empty cells
    hc2 = 10**rng.uniform(-31, -29, (M, Q, Z, F))
    return num, hc2


def _toy_singles(num, hc2, nreals=NREALS, loudest=3, params=False):
    """Run `ss_gws_redz` on a toy grid whose strain `hc2` is given directly; also return the M, Q, Z centers."""
    M, Q, Z, F = num.shape
    edges = [np.linspace(1, 2, M + 1), np.linspace(0.1, 1, Q + 1), np.linspace(0.1, 1, Z + 1),
             np.linspace(1, 2, F + 1)]
    # positive final redshifts on the (M, Q, Z) edge grid; only `params=True` uses them (and `dnum`)
    redz = np.ones((M + 1, Q + 1, Z + 1, F))
    vals = single_sources.ss_gws_redz(edges, redz, num, nreals, loudest=loudest, params=params,
                                      dnum=np.ones_like(redz), h2fdf=hc2)
    cents = [0.5 * (ee[1:] + ee[:-1]) for ee in edges[:3]]
    return vals, cents


def _check_mean(samples, num, hc2):
    expect = np.sum(num * hc2, axis=(0, 1, 2))
    stderr = np.sqrt(np.sum(num * hc2**2, axis=(0, 1, 2)) / samples.shape[-1])
    zscore = (samples.mean(axis=-1) - expect) / stderr
    assert np.all(np.abs(zscore) < 6.0), f"{zscore=}"


def test_strain_grid_same_for_minus_one_and_minus_inf():
    """With the 'weighted' method, stalled corners marked -1 or -inf give the same strain grid, which is
    what lets `run_model` compute it once for both the GWB and the single sources."""
    rng = np.random.default_rng(3)
    shape = (6, 5, 4, 3)
    edges = [np.logspace(38, 42, shape[0]), np.logspace(-2, 0, shape[1]),
             np.linspace(0.1, 2.0, shape[2]), np.logspace(-9, -8, shape[3] + 1)]
    redz = rng.uniform(0.05, 2.0, shape)
    stalled = rng.uniform(size=shape) < 0.3
    dnum = np.where(stalled, 0.0, rng.uniform(0.1, 1.0, shape))
    a = gravwaves.char_strain_sq_from_bin_edges_redz(edges, np.where(stalled, -1.0, redz), dnum=dnum,
                                                     redz_method='weighted')
    b = gravwaves.char_strain_sq_from_bin_edges_redz(edges, np.where(stalled, -np.inf, redz), dnum=dnum,
                                                     redz_method='weighted')
    assert np.array_equal(a, b)


def test_gwb_realizations_mean():
    num, hc2 = _problem()
    edges = None   # unused when `hc2` is given
    hc = gravwaves._gws_from_number_grid_integrated_redz(edges, None, num, NREALS, hc2=hc2)
    _check_mean(hc**2, num, hc2)


@pytest.mark.parametrize('params', [False, True])
def test_loudest_plus_background_mean(params):
    """Loudest sources plus background must add up to the full GWB, on average, and the loudest sources
    must come out loudest-first at every frequency.

    `_problem` draws each cell's strain independently at each frequency, so the order of the cells changes
    from one frequency to the next, as it does when the final redshift depends on frequency.
    """
    num, hc2 = _problem(seed=1)
    (hc_ss, hc_bg, *pars), cents = _toy_singles(num, hc2, params=params)
    total = hc_bg**2 + np.sum(hc_ss**2, axis=-1)
    _check_mean(total, num, hc2)
    # ranked separately at each frequency, the loudest source is never quieter than the next one
    assert np.all(np.diff(hc_ss, axis=-1) <= 0.0)

    if params:
        # each loud source's (M, Q, Z) parameters must point to a cell with that source's strain
        sspar = pars[0]
        mm, qq, zz = [np.abs(sspar[ii][..., np.newaxis] - cents[ii]).argmin(axis=-1) for ii in range(3)]
        ff = np.arange(num.shape[-1])[:, np.newaxis, np.newaxis]
        found = hc_ss > 0.0
        assert np.allclose(hc_ss[found]**2, hc2[mm, qq, zz, ff][found], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize('params', [False, True])
def test_loudest_cell_changes_with_frequency(params):
    """Cell `kk` is the loudest at frequency `kk`; the loudest sources must come from it at every frequency."""
    M = F = 3
    num = np.full((M, 1, 1, F), 50.0)                 # every cell is occupied in every realization
    hc2 = np.ones((M, 1, 1, F))
    hc2[np.arange(M), 0, 0, np.arange(F)] = 2.0
    (hc_ss, *rest), cents = _toy_singles(num, hc2, nreals=20, loudest=2, params=params)
    assert np.all(hc_ss == np.sqrt(2.0))
    if params:
        sspar = rest[1]
        assert np.allclose(sspar[0], cents[0][:, np.newaxis, np.newaxis], rtol=1e-12, atol=0.0)
