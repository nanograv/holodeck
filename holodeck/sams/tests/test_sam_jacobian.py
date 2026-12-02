"""Tests for the galaxy -> MBH Jacobian used in `Semi_Analytic_Model.static_binary_density`."""

import numpy as np
import pytest

import holodeck as holo
from holodeck import host_relations
from holodeck.constants import MSOL


def _sam(mmbulge):
    return holo.sams.Semi_Analytic_Model(
        mtot=(1.0e6*MSOL, 1.0e11*MSOL, 11), mrat=(1e-3, 1.0, 9), redz=(1e-3, 5.0, 7),
        gsmf=holo.sams.GSMF_Double_Schechter(), gmr=holo.sams.GMR_Illustris(), mmbulge=mmbulge,
    )


@pytest.mark.parametrize("zplaw_slope", [0.0, 0.5])
def test_jacobian_power_law(zplaw_slope):
    """With a constant bulge fraction the relation is a pure power law with slope p(z) = p (1+z)^s, so
    |d(log10 M*1, q*) / d(log10 M, q)| = q^(1/p - 1) / p^2 exactly."""
    mmb = host_relations.MMBulge_Redshift_KH2013(
        bulge_frac=host_relations.BF_Constant(0.7), zplaw_slope=zplaw_slope, scatter_dex=0.0,
    )
    sam = _sam(mmb)
    test = sam._galaxy_to_bh_jacobian()
    pz = mmb._mplaw * (1.0 + sam.redz[np.newaxis, np.newaxis, :])**zplaw_slope
    qq = sam.mrat[np.newaxis, :, np.newaxis]
    truth = qq**(1.0/pz - 1.0) / pz**2
    assert np.allclose(test, truth, rtol=1e-5)


def _sigmoid_k1_reference(mmb, mbh, flo, fhi, mchar):
    """Exact log10 M* and dlnM*/dlnM_bh for a BF_Sigmoid with width_dex = 1.

    With width_dex = 1 the bulge fraction is f(M*) = flo + (fhi - flo) M*/mchar below mchar and fhi above, so
    M_bulge = f(M*) M* can be inverted in closed form (a quadratic), independently of holodeck's interpolation.
    """
    mb = mmb.mbulge_from_mbh(mbh, redz=None, scatter=False)
    dd = (fhi - flo) / mchar
    ms = (-flo + np.sqrt(flo**2 + 4 * dd * mb)) / (2 * dd)
    above = ms >= mchar
    ms = np.where(above, mb / fhi, ms)
    dmb_dms = np.where(above, fhi, flo + 2 * dd * ms)
    dlnms_dlnmbh = (mb / (ms * dmb_dms)) / mmb._mplaw
    return ms, dlnms_dlnmbh


def test_jacobian_sigmoid_bulge_fraction_matches_closed_form():
    """Mass-dependent bulge fraction: compare with the closed-form determinant.

    Writing a_i = dln M*_i / dln M_bh,i for each galaxy, the Jacobian of (M, q) -> (log10 M*1, q*) is
        |d(log10 M*1, q*) / d(log10 M, q)| = a_1 a_2 q* / q .
    The old product of diagonal terms, (dlog10 M*1/dlog10 M) (dq*/dq), drops a cross term and must differ.
    """
    flo, fhi, lmc = 0.4, 0.8, 11.0
    mmb = host_relations.MMBulge_KH2013(bulge_frac=host_relations.BF_Sigmoid(flo, fhi, lmc, 1.0), scatter_dex=0.0)
    sam = _sam(mmb)
    test = sam._galaxy_to_bh_jacobian()[:, :, 0]

    mt, qq = sam.mtot[:, np.newaxis], sam.mrat[np.newaxis, :]
    m1, m2 = mt / (1 + qq), mt * qq / (1 + qq)
    ms1, a1 = _sigmoid_k1_reference(mmb, m1, flo, fhi, 10**lmc * MSOL)
    ms2, a2 = _sigmoid_k1_reference(mmb, m2, flo, fhi, 10**lmc * MSOL)
    qs = ms2 / ms1
    truth = a1 * a2 * qs / qq
    # skip points within 1% of the kink at M* = mchar, where the derivative jumps
    near_kink = (np.abs(ms1 / (10**lmc * MSOL) - 1) < 0.01) | (np.abs(ms2 / (10**lmc * MSOL) - 1) < 0.01)
    # 0.2%: holodeck inverts the bulge fraction by interpolation (largest error seen: 0.11%)
    assert np.allclose(test[~near_kink], truth[~near_kink], rtol=2e-3)

    # the old product form: dlog10 M*1/dlog10 M = a1 (q fixed);  dq*/dq = q* (a2/(q(1+q)) + a1/(1+q))
    product = a1 * qs * (a2 / (qq * (1 + qq)) + a1 / (1 + qq))
    assert np.max(np.abs(product / truth - 1)[~near_kink]) > 0.1
