"""Tests for adding M-Mbulge scatter to SAM binary densities (`sams.sam.add_scatter_to_masses`).

Test population: two black holes whose log10 masses are independent Normal(mu, s) draws, stored as ordered
pairs (m1 >= m2).  Its density per dlog10(m1) dlog10(m2) is 2 N(x) N(y) for x >= y, and per dlog10(M) dq it is
that divided by q ln(10).  Adding scatter sigma to each mass must give the same form with s -> sqrt(s^2 + sigma^2).
"""

import numpy as np

from holodeck import utils
from holodeck.constants import MSOL
from holodeck.sams import sam as sam_module

MU, S0, SIGMA = 8.0, 0.3, 0.3


def _pair_density(mtot, mrat, width):
    m1, m2 = utils.m1m2_from_mtmr(mtot[:, np.newaxis], mrat[np.newaxis, :])
    x, y = np.log10(m1/MSOL), np.log10(m2/MSOL)
    norm = lambda v: np.exp(-0.5*((v - MU)/width)**2) / (np.sqrt(2*np.pi) * width)  # noqa
    per_logm1_logm2 = 2.0 * norm(x) * norm(y)
    return (per_logm1_logm2 / (mrat[np.newaxis, :] * np.log(10.0)))[..., np.newaxis]


def _grid():
    mtot = np.logspace(5, 12, 71) * MSOL
    mrat = np.logspace(-3, 0, 61)
    return mtot, mrat


def _number(mtot, mrat, dens):
    xx = utils.trapz(dens[..., 0], mrat, axis=1, cumsum=False)
    return utils.trapz(xx, np.log10(mtot), axis=0, cumsum=False).sum()


def test_scatter_conserves_number():
    """Scatter only moves binaries between bins; it must not create or destroy them."""
    mtot, mrat = _grid()
    dens = _pair_density(mtot, mrat, S0)
    new = sam_module.add_scatter_to_masses(mtot, mrat, dens, np.array([SIGMA]))
    before, after = _number(mtot, mrat, dens), _number(mtot, mrat, new)
    assert np.isclose(after, before, rtol=0.03), f"number changed: {before:.4e} -> {after:.4e}"


def test_scatter_matches_analytic():
    """Both masses must be smoothed independently, and the m1 >= m2 ordering folded correctly."""
    mtot, mrat = _grid()
    dens = _pair_density(mtot, mrat, S0)
    new = sam_module.add_scatter_to_masses(mtot, mrat, dens, np.array([SIGMA]))
    truth = _pair_density(mtot, mrat, np.sqrt(S0**2 + SIGMA**2))
    # compare where the population lives (largest 99% of the m1-m2 density)
    sel = (truth * mrat[np.newaxis, :, np.newaxis]) > 1e-2 * np.max(truth * mrat[np.newaxis, :, np.newaxis])
    err = np.abs(new[sel] / truth[sel] - 1.0)
    assert np.median(err) < 0.01, f"median relative error {np.median(err):.3e}"
    assert np.max(err) < 0.05, f"max relative error {np.max(err):.3e}"
