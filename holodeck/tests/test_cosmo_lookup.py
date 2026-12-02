"""The comoving-distance lookup used in the strain calculations must match astropy closely."""

import numpy as np

from holodeck import cosmo


def test_z_to_dcom_matches_astropy():
    zz = np.logspace(-3, 1, 2000)
    test = cosmo.z_to_dcom(zz)
    truth = cosmo.comoving_distance(zz).cgs.value
    assert np.allclose(test, truth, rtol=1e-5, atol=0.0)
