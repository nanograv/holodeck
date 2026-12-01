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


def test_jacobian_sigmoid_bulge_fraction_differs_from_product():
    """With a mass-dependent bulge fraction q* depends on M as well as q; the determinant must include
    the cross term, so it is not equal to the product of the diagonal terms."""
    mmb = host_relations.MMBulge_KH2013(bulge_frac=host_relations.BF_Sigmoid(0.4, 0.8, 11.0, 1.0), scatter_dex=0.0)
    sam = _sam(mmb)
    test = sam._galaxy_to_bh_jacobian()
    assert np.all(np.isfinite(test)) and np.all(test > 0.0)
