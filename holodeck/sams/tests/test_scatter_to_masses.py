"""Tests for `holodeck.sams.sam.add_scatter_to_masses` against known answers.

The function takes the binary density d^2n / [dlog10(M) dq] on an (M, q) grid. It should return the density after
each binary's log10(m1) and log10(m2) are scattered independently by N(0, sigma) [dex], which is what the M-Mbulge
scatter means.

A density written per dlog10(m1) dlog10(m2) converts to one per dlog10(M) dq with the Jacobian
|d(log10 m1, log10 m2) / d(log10 M, q)| = 1 / (q ln10).
"""
import numpy as np
import pytest

from holodeck import utils
from holodeck.constants import MSOL
from holodeck.sams.sam import add_scatter_to_masses

LN10 = np.log(10.0)


def _gauss(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (np.sqrt(2.0 * np.pi) * sd)


def _grid(lm_lo, lm_hi, nm, lq_lo, nq):
    """Total masses [g] log-spaced over [10^lm_lo, 10^lm_hi] Msol, mass ratios log-spaced over [10^lq_lo, 1]."""
    return np.logspace(lm_lo, lm_hi, nm) * MSOL, np.logspace(lq_lo, 0.0, nq)


def _number(dens, mtot, mrat):
    """Number of binaries for `dens` = d^2n / [dlog10(M) dq], integrated as in `Semi_Analytic_Model`."""
    x = utils.trapz(dens, np.log10(mtot), axis=0, cumsum=False)
    return utils.trapz(x, mrat, axis=1, cumsum=False).sum()


def _scatter(dens, mtot, mrat, sigma, refine=4):
    return add_scatter_to_masses(mtot, mrat, dens[:, :, np.newaxis], np.array([sigma]), refine=refine)[:, :, 0]


def _per_dlogm_dq(func, mtot, mrat):
    """d^2n / [dlog10(M) dq] on the grid, for a density `func(l1, l2)` per dlog10(m1) dlog10(m2) [m in Msol]."""
    m1, m2 = utils.m1m2_from_mtmr(mtot[:, np.newaxis], mrat[np.newaxis, :])
    return func(np.log10(m1 / MSOL), np.log10(m2 / MSOL)) / (mrat[np.newaxis, :] * LN10)


def _gaussian_m1m2(mu1, mu2, sd):
    return lambda l1, l2: _gauss(l1, mu1, sd) * _gauss(l2, mu2, sd)


# Product of Gaussians in (log10 m1, log10 m2), far from q = 1 and from the grid edges. Scatter by sigma turns each
# Gaussian of width sd into one of width sqrt(sd^2 + sigma^2). The input sits at log10 q = -1.5, 4.2 standard
# deviations (after scatter) from both q = 1 and the q = 1e-3 grid edge.
_GAUSS = dict(mu1=9.2, mu2=7.7, sd=0.15, sigma=0.2)


def _gaussian_error(refine):
    """Max relative error of the scattered density where the expected value is within 1e-3 of its peak."""
    mu1, mu2, sd, sigma = (_GAUSS[k] for k in ("mu1", "mu2", "sd", "sigma"))
    mtot, mrat = _grid(6.0, 12.0, 121, -3.0, 121)
    dens = _per_dlogm_dq(_gaussian_m1m2(mu1, mu2, sd), mtot, mrat)
    expected = _per_dlogm_dq(_gaussian_m1m2(mu1, mu2, np.hypot(sd, sigma)), mtot, mrat)
    result = _scatter(dens, mtot, mrat, sigma, refine=refine)
    sel = expected > 1e-3 * expected.max()
    return np.abs(result[sel] / expected[sel] - 1.0).max()


def test_gaussian_known_answer():
    # Tolerance 2 %. The error is set by linear interpolation on the intermediate (m1, m2) grid and
    # falls as its spacing squared: 3.0 % at refine=4 (0.025 dex), 0.7 % at refine=8 (0.0125 dex) on this grid.
    err = _gaussian_error(refine=8)
    assert err < 0.02, f"max relative error {err:.4f}"


def test_gaussian_converges():
    """Halving the intermediate grid spacing must cut the error by at least 3x (second order would give 4x)."""
    coarse, fine = _gaussian_error(refine=4), _gaussian_error(refine=8)
    assert coarse / fine > 3.0, f"error {coarse:.4f} -> {fine:.4f} when the spacing halves"


@pytest.mark.parametrize("sigma", [0.15, 0.3, 0.9])
def test_number_conserved(sigma):
    """Scatter moves binaries but must not create or destroy them.

    The input is negligible at the grid edges before and after scatter. At sigma = 0.9 dex about 13 % of it is
    scattered past q = 1; those binaries must be relabelled (m1 <-> m2), not lost.
    """
    mtot, mrat = _grid(4.0, 14.0, 101, -6.0, 121)
    dens = _per_dlogm_dq(_gaussian_m1m2(9.5, 8.0, 0.2), mtot, mrat)
    before = _number(dens, mtot, mrat)
    after = _number(_scatter(dens, mtot, mrat, sigma), mtot, mrat)
    # Tolerance 2 %. The scatter moves binaries but must not create or remove them.
    assert abs(after / before - 1.0) < 0.02, f"number after / before = {after / before:.4f}"


def _mc_scatter(lm0, slm, lq0, slq, sigma, qmin, num, seed):
    """Monte Carlo reference: draw binaries with log10 M ~ N(lm0, slm) and log10 q ~ N(lq0, slq) truncated to
    q <= 1, scatter log10 m1 and log10 m2 by N(0, sigma), relabel so that m1 >= m2, and keep q >= qmin.

    Returns the kept fraction and log10 q, log10 M [Msol] of the kept binaries.
    """
    rng = np.random.default_rng(seed)
    lm, lq = rng.normal(lm0, slm, 4 * num), rng.normal(lq0, slq, 4 * num)
    ok = lq <= 0.0
    lm, lq = lm[ok][:num], lq[ok][:num]
    assert lm.size == num
    mt, q = 10.0 ** lm, 10.0 ** lq
    m1 = mt / (1.0 + q) * 10.0 ** rng.normal(0.0, sigma, num)
    m2 = mt * q / (1.0 + q) * 10.0 ** rng.normal(0.0, sigma, num)
    m1, m2 = np.maximum(m1, m2), np.minimum(m1, m2)
    q2 = m2 / m1
    keep = q2 >= qmin
    return keep.mean(), np.log10(q2[keep]), np.log10((m1 + m2)[keep])


@pytest.mark.parametrize("lq0, slq", [(-0.1, 0.5), (0.0, 0.2)])
def test_q1_boundary_matches_monte_carlo(lq0, slq):
    """Density that reaches q = 1, compared with a seeded Monte Carlo of the same scatter.

    Binaries scattered to m2 > m1 must be relabelled, and the empty m2 > m1 half of the (m1, m2) plane must not
    contribute binaries. Tolerance: each quantity within 4 Monte Carlo standard errors
    (false-failure rate about 6e-5 per comparison) plus 0.5 % of the number, or 0.005 dex for the moments.
    """
    lm0, slm, sigma, num = 9.0, 0.3, 0.3, 1_000_000
    mtot, mrat = _grid(6.0, 12.0, 121, -3.0, 121)
    lmt = np.log10(mtot / MSOL)[:, np.newaxis]
    lmr = np.log10(mrat)[np.newaxis, :]
    dens = _gauss(lmt, lm0, slm) * _gauss(lmr, lq0, slq) / (mrat[np.newaxis, :] * LN10)
    dens /= _number(dens, mtot, mrat)

    result = _scatter(dens, mtot, mrat, sigma)
    frac, lq_mc, lm_mc = _mc_scatter(lm0, slm, lq0, slq, sigma, mrat[0], num, seed=20261130)

    number = _number(result, mtot, mrat)
    assert abs(number - frac) < 4.0 * np.sqrt(frac * (1.0 - frac) / num) + 0.005, f"number {number:.4f} vs MC {frac:.4f}"
    for name, grid_vals, mc in [("log10 q", lmr, lq_mc), ("log10 M", lmt, lm_mc)]:
        mean = _number(result * grid_vals, mtot, mrat) / number
        std = np.sqrt(_number(result * (grid_vals - mean) ** 2, mtot, mrat) / number)
        n_mc = mc.size
        assert abs(mean - mc.mean()) < 4.0 * mc.std() / np.sqrt(n_mc) + 0.005, f"mean {name}: {mean:.4f} vs MC {mc.mean():.4f}"
        assert abs(std - mc.std()) < 4.0 * mc.std() / np.sqrt(2.0 * n_mc) + 0.005, f"std {name}: {std:.4f} vs MC {mc.std():.4f}"
