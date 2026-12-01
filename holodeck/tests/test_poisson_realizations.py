"""Statistical checks of the Poisson-realization code used for the GWB and the loudest single sources.

The mean over many realizations of sum_i N_i * h_i^2 must equal sum_i lambda_i * h_i^2.  Cells with zero
expected number are skipped internally, so these tests include many of them.
"""

import numpy as np

from holodeck import gravwaves, single_sources

NREALS = 4000


def _problem(seed=0):
    rng = np.random.default_rng(seed)
    M, Q, Z, F = 12, 10, 8, 4
    num = 10**rng.uniform(-3, 1.5, (M, Q, Z, F))
    num[rng.uniform(size=(M, Q, Z)) < 0.5] = 0.0          # empty cells
    hc2 = 10**rng.uniform(-31, -29, (M, Q, Z, F))
    return num, hc2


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


def test_loudest_plus_background_mean():
    """Loudest sources plus background must add up to the full GWB, on average."""
    num, hc2 = _problem(seed=1)
    mt = np.linspace(1, 2, num.shape[0] + 1)
    mr = np.linspace(0.1, 1, num.shape[1] + 1)
    rz = np.linspace(0.1, 1, num.shape[2] + 1)
    fo = np.linspace(1, 2, num.shape[3] + 1)
    redz = np.ones((num.shape[0] + 1, num.shape[1] + 1, num.shape[2] + 1, num.shape[3]))
    hc_ss, hc_bg = single_sources.ss_gws_redz([mt, mr, rz, fo], redz, num, NREALS, loudest=3, h2fdf=hc2)
    total = hc_bg**2 + np.sum(hc_ss**2, axis=-1)
    _check_mean(total, num, hc2)
    # bins are ranked by their strain at the first frequency, so there the loudest source is never
    # quieter than the second loudest
    assert np.all(hc_ss[0, :, 0] >= hc_ss[0, :, 1])
