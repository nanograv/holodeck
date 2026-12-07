"""Tests for the redshift-evolving M-Mbulge relation (`MMBulge_Redshift`)."""

import numpy as np
import pytest

from holodeck import host_relations
from holodeck.constants import MSOL


@pytest.mark.parametrize("zplaw_slope", [0.0, 0.5, -0.4])
@pytest.mark.parametrize("redz", [0.0, 1.0, 3.0])
def test_dmbulge_dmbh_uses_redshift_slope(zplaw_slope, redz):
    """dM_bulge/dM_bh must use the slope at the given redshift, plaw * (1+z)**zplaw_slope."""
    mmb = host_relations.MMBulge_Redshift_KH2013(zplaw_slope=zplaw_slope, zplaw_amp=0.3)
    mbulge = np.logspace(9, 12, 7) * MSOL
    zz = redz * np.ones_like(mbulge)
    test = mmb.dmbulge_dmbh(mbulge, redz=zz)

    # numerical derivative of the inverse relation
    mbh = mmb.mbh_from_mbulge(mbulge, redz=zz, scatter=False)
    hh = 1.0e-6
    lo = mmb.mbulge_from_mbh(mbh * (1 - hh), redz=zz, scatter=False)
    hi = mmb.mbulge_from_mbh(mbh * (1 + hh), redz=zz, scatter=False)
    truth = (hi - lo) / (2 * hh * mbh)
    assert np.allclose(test, truth, rtol=1e-6)
