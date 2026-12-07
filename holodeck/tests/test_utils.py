"""
"""

import pytest
import numpy as np

# import holodeck as holo
from holodeck import utils
from holodeck.constants import YR


def test_minmax():
    data = np.random.uniform(-1000, 1000, 100)
    truth = [data.min(), data.max()]
    assert np.all(truth == utils.minmax(data))

    return


class Test__nyquist_freqs:

    def test_basic(self):
        dur = 10.0
        cad = 0.1
        truth = np.arange(1, 51) * 0.1
        test = utils.nyquist_freqs(dur, cad)
        assert np.allclose(truth, test)
        return

    def test_trim(self):
        dur = 10.0
        cad = 0.1
        # Remove the first (0.1) and last (10.0) elements with `trim`
        trim = [0.15, 4.95]
        truth = np.arange(1, 51)[1:-1] * 0.1
        test = utils.nyquist_freqs(dur, cad, trim=trim)
        assert np.allclose(truth, test)
        return

    def test_trim_raises(self):
        dur = 10.0
        cad = 0.1

        bad_trims = [0.0, 10.0, [-2.0]]
        for trim in bad_trims:
            with pytest.raises(ValueError):
                utils.nyquist_freqs(dur, cad, trim=trim)

        return


class Test_GW_Methods:

    def test_with_fixed_values(self):
        """

        All of these values were calculated in the `utils.ipynb` on 2022-08-08, by Luke Zoltan Kelley

        """
        freq = 1.0 / YR
        # time = GYR

        m1 = [1.57413313e+41, 8.14164709e+41, 3.60895311e+41, 9.19991375e+39, 1.06186683e+41]
        m2 = [1.62059681e+42, 9.26879287e+39, 3.91354504e+40, 3.44058558e+40, 3.10034300e+40]
        aa = [5.24456784e+17, 2.78829325e+16, 7.93618648e+15, 3.68590010e+14, 2.72097813e+16]
        ee = [7.25868969e-01, 3.75506309e-01, 3.42479721e-01, 5.43473856e-01, 9.99000000e-01]
        dc = [6.63399191e+25, 1.76236980e+24, 5.54714846e+22, 3.78302329e+23, 1.50096058e+20]

        mc = [3.92683830e+41, 5.54007398e+40, 9.32292666e+40, 1.48710242e+40, 4.81973673e+40]
        hs = [3.72246602e-15, 5.35750864e-15, 4.05245287e-13, 2.78780956e-15, 4.98735430e-11]
        gwlum = [9.75931974e+47, 1.42668479e+45, 8.08693051e+45, 1.77996894e+43, 8.96782668e+44]
        dedt = [-8.50812477e-18, -1.48341135e-15, -1.73541089e-13, -2.71156486e-10, -1.60176941e-09]
        dade = [2.16041096e+18, 7.42617422e+16, 2.15759501e+16, 1.05091558e+15, 2.72192326e+19]
        dadt = [-1.83810460e+01, -1.10160711e+02, -3.74431389e+03, -2.84962577e+05, -4.35989342e+10]
        dfdt = [2.92125254e-18, 7.34264884e-21, 1.50683392e-20, 2.20635454e-21, 2.94579604e-11]
        tau = [4.03507842e+11, 1.05535297e+13, 4.43271589e+12, 9.44834061e+13, 1.33112288e+13]

        check_mc = utils.chirp_mass(m1, m2)
        check_hs = utils.gw_strain_source(mc, dc, freq)
        check_gwlum = utils.gw_lum_circ(mc, freq)
        check_dedt = utils.gw_dedt(m1, m2, aa, ee)
        check_dade = utils.gw_dade(aa, ee)
        check_dadt = utils.gw_hardening_rate_dadt(m1, m2, aa, ee)
        check_dfdt, _ = utils.gw_hardening_rate_dfdt(m1, m2, freq, ee)
        check_tau = utils.gw_hardening_timescale_freq(mc, freq)

        keys = ['mc', 'hs', 'gwlum', 'dedt', 'dade', 'dadt', 'dfdt', 'tau']
        test = [mc, hs, gwlum, dedt, dade, dadt, dfdt, tau]
        check = [check_mc, check_hs, check_gwlum, check_dedt, check_dade, check_dadt, check_dfdt, check_tau]

        for kk, tt, cc in zip(keys, test, check):
            vv = np.isclose(tt, cc)
            print(f"{kk} :: {vv}")
            assert np.all(vv), f"{kk} did not match cached values!!"

        return

    # def test_hardening_dadt(self):


class Test__scatter_with_weights:
    """Regression tests: `_scatter_with_weights` must convolve along `axis` only.

    Before the fix, numpy's implicit-mode einsum put the new axis last, so 2-D results came out
    transposed and the M-Mbulge scatter in `sams.sam.add_scatter_to_masses` smoothed m1 twice and
    never smoothed m2.
    """

    @staticmethod
    def _expected(dens, weights, axis):
        # new[..k..] = sum_j dens[..j..] * weights[j, k], along `axis` only
        return np.moveaxis(np.tensordot(weights, np.moveaxis(dens, axis, 0), axes=(0, 0)), 0, axis)

    @pytest.mark.parametrize("shape, axis", [
        ((5, 7), 0),
        ((7, 5), 1),
        ((5, 3, 4), 0),
        ((3, 5, 4), 1),
        ((3, 4, 5), 2),
    ])
    def test_matches_tensordot(self, shape, axis):
        rng = np.random.default_rng(12345)
        dens = rng.uniform(size=shape)
        num = shape[axis]
        weights = rng.uniform(size=(num, num))    # non-symmetric
        assert not np.allclose(weights, weights.T)
        truth = self._expected(dens, weights, axis)
        test = utils._scatter_with_weights(dens, weights, axis=axis)
        assert test.shape == dens.shape
        assert np.allclose(test, truth, rtol=1e-12, atol=0.0)

    def test_m1m2_point_mass_spreads_symmetrically(self):
        """The two-call sequence used in `add_scatter_to_masses` must smooth m1 and m2 equally."""
        import scipy as sp
        num = 41
        log_cents = np.linspace(6.0, 10.0, num)    # 0.1 dex spacing
        dist = sp.stats.norm(loc=0.0, scale=0.3)
        weights = utils._get_rolled_weights(log_cents, dist)

        # point mass off the diagonal; mirror-image positions so both axes truncate the tails equally
        i0 = 18
        j0 = num - 1 - i0
        dens = np.zeros((num, num))
        dens[i0, j0] = 1.0

        # same call sequence as `sams.sam.add_scatter_to_masses`
        dens = utils._scatter_with_weights(dens, weights, axis=0)
        dens = utils._scatter_with_weights(dens, weights, axis=1)

        # smoothing along each axis independently gives the separable (outer-product) kernel
        truth = np.outer(weights[i0, :], weights[j0, :])
        assert np.allclose(dens, truth, rtol=1e-12, atol=1e-15)

        # marginal standard deviations (in dex) in m1 and m2 are equal
        m1_marg = dens.sum(axis=1)
        m2_marg = dens.sum(axis=0)

        def std(marg):
            mean = np.sum(marg * log_cents) / marg.sum()
            return np.sqrt(np.sum(marg * (log_cents - mean)**2) / marg.sum())

        assert np.isclose(std(m1_marg), std(m2_marg), rtol=1e-10)
        # and match the input scatter (the 0.1 dex binning adds dx^2/12 in quadrature)
        assert np.isclose(std(m1_marg), np.sqrt(0.3**2 + 0.1**2/12), rtol=1e-2)


class Test__scatter_redistribute_densities:

    def test_1d(self):
        rng = np.random.default_rng(2)
        cents = np.logspace(6, 10, 21)
        dens = rng.uniform(size=cents.size)
        import scipy as sp
        weights = utils._get_rolled_weights(np.log10(cents), sp.stats.norm(loc=0.0, scale=0.2))
        test = utils.scatter_redistribute_densities(cents, dens, scatter=0.2)
        assert np.allclose(test, dens @ weights, rtol=1e-12, atol=0.0)

    def test_2d_axis0(self):
        """Each column along the non-scattered axis is redistributed independently."""
        rng = np.random.default_rng(3)
        cents = np.logspace(6, 10, 21)
        dens = rng.uniform(size=(cents.size, 4))
        test = utils.scatter_redistribute_densities(cents, dens, scatter=0.2)
        assert test.shape == dens.shape
        for ii in range(dens.shape[1]):
            col = utils.scatter_redistribute_densities(cents, dens[:, ii], scatter=0.2)
            assert np.allclose(test[:, ii], col, rtol=1e-12, atol=0.0)

    def test_2d_axis1(self):
        """`axis=1` must redistribute along the second axis (it used to be ignored)."""
        rng = np.random.default_rng(4)
        cents = np.logspace(6, 10, 21)
        dens = rng.uniform(size=(4, cents.size))
        test = utils.scatter_redistribute_densities(cents, dens, scatter=0.2, axis=1)
        truth = utils.scatter_redistribute_densities(cents, dens.T, scatter=0.2, axis=0).T
        assert test.shape == dens.shape
        assert np.allclose(test, truth, rtol=1e-12, atol=0.0)
