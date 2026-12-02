"""Binary evolution hardening submodules.

To-Do (Hardening)
-----------------
*Dynamical_Friction_NFW
    *   Allow stellar-density profiles to also be specified (instead of using a hard-coded
        Dehnen profile)
    *   Generalize calculation of stellar characteristic radius.  Make self-consistent with
        stellar-profile, and user-specifiable.
*   Evolution
    *   `_sample_universe()` : sample in comoving-volume instead of redshift
*   Sesana_Scattering
    *   Allow stellar-density profile (or otherwise the binding-radius) to be user-specified
        and flexible.  Currently hard-coded to Dehnen profile estimate.
*   _SHM06
    *   Interpolants of hardening parameters return 1D arrays.
*   Fixed_Time_2PL 
    *   Handle `rchar` better with respect to interpolation.  Currently not an interpolation
        variable, which restricts it's usage.
    *   This class should be separated into a generic `_Fixed_Time` class that can use any
        functional form, and then a 2-power-law functional form that requires a specified
        normalization.  When they're combined, it will produce the same effect.  Another good
        functional form to implement would be GW + log-uniform hardening time, the same as the
        current phenomenological model but with both power-laws set to 0.


TODO: (cosmosim) use simulation-measured host properties instead of this mbh -> mstar -> mhalo chain.
        
        *Dynamical_Friction_NFW: Discrete cosmosims provide the stellar mass directly (`pop.mstar_tot`) and the halo mass
        is recoverable from the merger/group catalog, removing two inferential hops before
        the NFW profile is built.  Same optional-argument pattern as suggested in
        Sesana_Scattering.

        *Sesana_Scattering: use simulation-measured `mbulge` and `vdisp` when available, instead of
        re-deriving them from `mtot` via the M-Mbulge / M-sigma relations.
        The discrete populations already carry these per-binary (`pop.mbulge` from
        `SubhaloMassInRadType`, `pop.vdisp` from `SubhaloVelDisp`), and `Evolution`
        keeps a reference to the population as `evo._pop`.
        
        Suggested approach: add optional `mbulge=None, vdisp=None` arguments here and
        fall back to the scaling relations only when they are not supplied; have
        `dadt_dedt()` pass `evo._pop.mbulge` / `evo._pop.vdisp` when present.
        
        NOTE: with `PM_Mass_Reset(scatter=True)` (the default), `pop.mass` was itself
        drawn from `pop.mbulge` through `mmbulge` *with* scatter, so the round-trip
        mbulge_sim -> mbh -> mbulge_inferred below does NOT recover the sim value.
        
        CAUTION: `pop.mbulge` is measured inside a stellar half-mass radius, which is
        not the same quantity the M-Mbulge relation was calibrated against.
    
        CAUTION: indexing. In `cEvolution` the host arrays must be indexed by `bin`,
        which only aligns with `pop` if no binaries were dropped in `cEvolution.__init__`.

References
----------
* [BBR1980]_ Begelman, Blandford & Rees 1980.
* [Chen2017]_ Chen, Sesana, & Del Pozzo 2017.
* [Kelley2017a]_ Kelley, Blecha & Hernquist 2017.
* [Quinlan1996]_ Quinlan 1996.
* [Sesana2006]_ Sesana, Haardt & Madau et al. 2006.
* [Sesana2010]_ Sesana 2010.
* [Siwek2023]_ Siwek+2023

"""

from __future__ import annotations

import abc
from copy import copy
import json
import os
# from typing import Union, TypeVar  # , Callable, Iterator
import warnings

import numpy as np
import scipy as sp
import scipy.interpolate   # noqa
import pickle as pkl
from scipy.interpolate import RectBivariateSpline

import holodeck as holo
from holodeck import utils, cosmo, log, _PATH_DATA, galaxy_profiles
from holodeck.host_relations import (
    get_stellar_mass_halo_mass_relation, get_mmbulge_relation, get_msigma_relation
)
from holodeck.constants import GYR, NWTG, PC, MSOL, SPLC, YR

#: number of influence radii to set minimum radius for dens calculation
_MIN_DENS_RAD__INFL_RAD_MULT = 10.0
_SCATTERING_DATA_FILENAME = "SHM06_scattering_experiments.json"

# Absolute upper limit on dadt for binary hardening
# Currently implemented only for FixedOuterTime_InnerPL_SAM hardening method.
_DADT_SPEED_LIMIT = 1.0 * SPLC

# Default PTA duration
DEF_PTA_DUR = utils.get_current_pta_dur()

# =================================================================================================
# ====    Hardening Classes    ====
# =================================================================================================


class _Hardening(abc.ABC):
    """Base class for binary-hardening models, providing the `dadt_dedt(evo, step, ...)` method.
    """

    CONSISTENT = None

    @abc.abstractmethod
    def dadt_dedt(self, evo, step, *args, **kwargs):
        pass

    def dadt(self, *args, **kwargs):
        rv_dadt, _dedt = self.dadt_dedt(*args, **kwargs)
        return rv_dadt

    def dedt(self, *args, **kwargs):
        _dadt, rv_dedt = self.dadt_dedt(*args, **kwargs)
        return rv_dedt


# =================================================================================================
# ====    Physical Hardening Classes    ====
# =================================================================================================


class Hard_GW(_Hardening):
    """Gravitational-wave driven binary hardening.
    """

    CONSISTENT = False

    @staticmethod
    def dadt_dedt(evo, step, bin=None):
        """Calculate GW binary evolution (hardening rate) in semi-major-axis and eccentricity.

        Parameters
        ----------
        evo : `Evolution`
            Evolution instance providing the binary parameters for calculating hardening rates.
        step : int
            Evolution integration step index from which to load binary parameters.
            e.g. separations are loaded as ``evo.sepa[:, step]``.
        bin : int or None
            If `None`, we are using the old evolution class, supplying `bin = None` since we integrate all the 
            binaries at the same time at a given step.
            If an integer index, we are using the new evolution class, and `bin` specifies which binary
            we are calculating the hardening rate for.

        Returns
        -------
        dadt : np.ndarray
            Hardening rate in semi-major-axis, returns negative value, units [cm/s].
        dedt : np.ndarray
            Hardening rate in eccentricity, returns negative value, units [1/s].

        """
        if bin is None:
            # we are using old evolution class, supplying bin = None since we integrate all the 
            # binaries at the same time at a given step
            m1, m2 = evo.mass[:, step].T
            sepa = evo.sepa[:, step]
            eccen = evo.eccen[:, step] if (evo.eccen is not None) else None

        else:
            # in new evolution class, we give a binary index ('bin') since 
            # we are looping over individual binaries
            m1, m2 = evo.mass[step, :]
            sepa = evo.sepa[step]
            eccen = evo.eccen[step] if (evo.eccen is not None) else None
        
        dadt = utils.gw_hardening_rate_dadt(m1, m2, sepa, eccen=eccen)

        if eccen is None:
            dedt = None
        else:
            dedt = utils.gw_dedt(m1, m2, sepa, eccen)

        return dadt, dedt

    @staticmethod
    def dadt(mtot, mrat, sepa, eccen=None):
        """Calculate GW Hardening rate of semi-major-axis vs. time.

        See [Peters1964]_, Eq. 5.6

        Parameters
        ----------
        mtot : array_like
            Total mass of each binary system.  Units of [gram].
        mrat : array_like
            Mass ratio of each binary, defined as $q \\equiv m_1/m_2 \\leq 1.0$.
        sepa : array_like
            Binary semi-major axis (separation), in units of [cm].
        eccen : array_like or None
            Binary eccentricity, `None` is the same as zero eccentricity (circular orbit).

        Returns
        -------
        dadt : np.ndarray
            Hardening rate in semi-major-axis, result is negative, units [cm/s].

        """
        m1, m2 = utils.m1m2_from_mtmr(mtot, mrat)
        dadt = utils.gw_hardening_rate_dadt(m1, m2, sepa, eccen=eccen)
        return dadt

    @staticmethod
    def dedt(mtot, mrat, sepa, eccen=None):
        """Calculate GW Hardening rate of eccentricity vs. time.

        See [Peters1964]_, Eq. 5.7

        If `eccen` is `None`, zeros are returned.

        Parameters
        ----------
        mtot : array_like
            Total mass of each binary system.  Units of [gram].
        mrat : array_like
            Mass ratio of each binary, defined as $q \\equiv m_1/m_2 \\leq 1.0$.
        sepa : array_like
            Binary semi-major axis (separation), in units of [cm].
        eccen : array_like or None
            Binary eccentricity, `None` is the same as zero eccentricity (circular orbit).

        Returns
        -------
        dedt : np.ndarray
            Hardening rate in eccentricity, result is <= 0.0, units [1/s].
            Zero values if `eccen` is `None`.

        """
        if eccen is None:
            return np.zeros_like(mtot)
        m1, m2 = utils.m1m2_from_mtmr(mtot, mrat)
        dedt = utils.gw_dedt(m1, m2, sepa, eccen=eccen)
        return dedt

    @staticmethod
    def deda(sepa, eccen):
        """Rate of eccentricity change versus separation change.

        See [Peters1964]_, Eq. 5.8

        Parameters
        ----------
        sepa : array_like,
            Binary semi-major axis (i.e. separation) [cm].
        eccen : array_like,
            Binary orbital eccentricity.

        Returns
        -------
        rv : array_like,
            Binary deda rate [1/cm] due to GW emission.
            Values are always positive.

        """
        # fe = utils._gw_ecc_func(eccen)
        # rv = 19 * eccen * (1.0 + (121/304)*eccen*eccen)   # numerator
        # rv = rv / (12 * sepa * fe)
        rv = 1.0 / utils.gw_dade(sepa, eccen)
        return rv

    @property
    def consistent(self):
        return False


class CBD_Torques(_Hardening):
    """Binary Orbital Evolution based on Hydrodynamic Simulations by Siwek+23.
    https://academic.oup.com/mnras/article/522/2/2707/7131464

    This module uses data from Siwek+23, which supplies rates of change of
    binary semi-major axis a_b
    and
    binary eccentricity e_b.
    The calculation of a_b and e_b versus time requires accretion rates 
    to scale the magnitude of the orbital migration rates.
    """

    CONSISTENT = None

    def __init__(self, f_edd=0.10, subpc=True, allow_softening=False):
        """Construct a CBD-Torque instance.

        Parameters
        ----------
        
        f_edd : float
            Eddington fraction for accretion rate scaling.
        subpc : bool
            Whether to use sub-parsec scale calculations.
        allow_softening : bool
            Whether to allow positive dadt values (softening).

        """

        self.f_edd = f_edd
        self.subpc = subpc
        self.allow_softening = allow_softening

        """ STORE instance of _Siwek2023 with interpolated dadt and dedt functions here """
        self.SWK23 = _Siwek2023()

        return

    def dadt_dedt(self, evo, idx, bin=None):
        """Circumbinary Disk Torque hardening rate.

        Parameters
        ----------
        evo : `Evolution`
            Evolution instance providing binary parameters at the given intergration step.
        step : int
            Integration step at which to calculate hardening rates.

        Returns
        -------
        dadt : array_like
            Binary hardening rates in units of [cm/s], defined to be negative.
        dedt : array_like
            Binary rate-of-change of eccentricity in units of [1/sec].

        """

        if bin is None:
            # we are using old evolution class, supplying bin = None since we integrate all the 
            # binaries at the same time at a given step
            mass = evo.mass[:, idx, :]
            sepa = evo.sepa[:, idx]
            eccen = evo.eccen[:, idx] if (evo.eccen is not None) else None

        else:
            # in new evolution class, we give a binary index ('bin') since 
            # we are looping over individual binaries
            mass = evo.mass[idx, :]
            sepa = evo.sepa[idx]
            eccen = evo.eccen[idx] if (evo.eccen is not None) else None

        """ An instance of the accretion class has been supplied,
            and binary masses are evolved through accretion
            Get total accretion rates """
        mdot = evo._acc.mdot_total(evo, idx, bin)

        dadt, dedt = self._dadt_dedt(mass, sepa, eccen, mdot)

        """ CURRENTLY WE CANNOT USE +ve dadt VALUES, SO WE SET THEM TO 0 """

        if bin is None:
            if (not self.allow_softening) and np.any(dadt > 0.0):
                inds_dadt_pos = dadt > 0.0
                dadt[inds_dadt_pos] = 0.0
            inds_dadt_nan = np.isnan(dadt)
            dadt[inds_dadt_nan] = 0.0
        else:
            if (not self.allow_softening) and (dadt > 0.0):
                dadt = 0.0
            if np.isnan(dadt):
                dadt = 0.0

        return dadt, dedt

    def _dadt_dedt(self, mass, sepa, eccen, mdot):
        """Circumbinary Disk Torque hardening rate from Siwek+23.

        Parameters
        ----------
        mass : (N,2) array_like
            Masses of each MBH component (0-primary, 1-secondary) in units of [gram].
        sepa : (N,) array_like
            Binary separation in units of [cm].
        eccen : (N,) array_like or `None`
            Binary eccentricity.  `None` if eccentricity is not being evolved.

        Returns
        -------
        dadt : (N,) array-like of scalar
            Binary hardening rates in units of [cm/s], defined to be negative.
        dedt : (N,) array-like of scalar  or  `None`
            Binary rate-of-change of eccentricity in units of [1/sec].
            If eccentricity is not being evolved (i.e. `eccen==None`) then `None` is returned.

        """
        mtot, mrat = utils.mtmr_from_m1m2(mass)

        """ dadt and dedt from Siwek+23 are parameterized
            by the semimajor axis, mass and accretion rate
            of the accreting binary systems. Below dadt and dedt
            are converted into physical quantities:
            [dadt] = cm/s
            [dedt] = 1/s
            which depend on the physical scale
            and accretion rate of the system """
        dadt = self.SWK23.dadt(mrat, eccen) * sepa * (mdot/mtot)
        if eccen is not None:
            dedt =  self.SWK23.dedt(mrat, eccen) * (mdot/mtot)
        else:
            dedt = np.zeros_like(sepa)

        return dadt, dedt


class Sesana_Scattering(_Hardening):
    """Binary-Hardening Rates calculated based on the Sesana stellar-scattering model.

    This module uses the stellar-scattering rate constants from the fits in [Sesana2006]_ using the
    `_SHM06` class.  Scattering is assumed to only be effective once the binary is bound.  An
    exponential cutoff is imposed at larger radii.

    """

    def __init__(self, gamma_dehnen=1.0, mmbulge=None, msigma=None):
        """Construct an `Stellar_Scattering` instance with the given MBH-Host relations.

        Parameters
        ----------
        gamma_dehnen : array_like
            Dehnen stellar-density profile inner power-law slope.
            Fiducial Dehnen inner density profile slope ``gamma=1.0`` is used in [Chen2017]_.
        mmbulge : None or `holodeck.relations._MMBulge_Relation`
            Mbh-Mbulge relation to calculate stellar mass for a given BH mass.
            If `None` a default relationship is used.
        msigma : None or `holodeck.relations._MSigma_Relation`
            Mbh-Sigma relation to calculate stellar velocity dispersion for a given BH mass.
            If `None` a default relationship is used.

        """
        self._mmbulge = get_mmbulge_relation(mmbulge)
        self._msigma = get_msigma_relation(msigma)
        self._gamma_dehnen = gamma_dehnen
        self._shm06 = _SHM06()
        return

    def dadt_dedt(self, evo, idx, bin=None):
        """Stellar scattering hardening rate.

        Parameters
        ----------
        evo : `Evolution`
            Evolution instance providing binary parameters at the given intergration step.
        step : int
            Integration step at which to calculate hardening rates.

        Returns
        -------
        dadt : array_like
            Binary hardening rates in units of [cm/s], defined to be negative.
        dedt : array_like
            Binary rate-of-change of eccentricity in units of [1/sec].

        """

        if bin is None:
            # we are using old evolution class, supplying bin = None since we integrate all the 
            # binaries at the same time at a given step
            mass = evo.mass[:, idx, :]
            sepa = evo.sepa[:, idx]
            eccen = evo.eccen[:, idx] if (evo.eccen is not None) else None

        else:
            # in new evolution class, we give a binary index ('bin') since 
            # we are looping over individual binaries
            mass = evo.mass[idx, :]
            sepa = evo.sepa[idx]
            eccen = evo.eccen[idx] if (evo.eccen is not None) else None
        
        dadt, dedt = self._dadt_dedt(mass, sepa, eccen)
        return dadt, dedt

    def _dadt_dedt(self, mass, sepa, eccen):
        """Stellar scattering hardening rate calculated from physical quantities.

        Parameters
        ----------
        mass : (N,2) array_like
            Masses of each MBH component (0-primary, 1-secondary) in units of [gram].
        sepa : (N,) array_like
            Binary separation in units of [cm].
        eccen : (N,) array_like or `None`
            Binary eccentricity.  `None` if eccentricity is not being evolved.

        Returns
        -------
        dadt : (N,) array-like of scalar
            Binary hardening rates in units of [cm/s], defined to be negative.
        dedt : (N,) array-like of scalar  or  `None`
            Binary rate-of-change of eccentricity in units of [1/sec].
            If eccentricity is not being evolved (i.e. `eccen==None`) then `None` is returned.

        """
        m1,m2 = utils.m1m2_ordered(mass.T[0], mass.T[1])

        mtot, mrat = utils.mtmr_from_m1m2(mass)
        
        """ Make sure that mass ratio is always < 1, and find primary/secondary masses """
        if np.any(mrat>1):
            import sys
            sys.terminate("mrat>1 in stellar scattering.")

        mbulge = self._mmbulge.mbulge_from_mbh(mtot, scatter=False)
        vdisp = self._msigma.vdisp_from_mbh(mtot, scatter=False)
        dens = _density_at_influence_radius_dehnen(mtot, mbulge, self._gamma_dehnen)
        rhard = _Quinlan1996.radius_hardening(m2, vdisp)
        hh = self._shm06.H(mrat, sepa/rhard)
        dadt = _Quinlan1996.dadt(sepa, dens, vdisp, hh)

        rbnd = _radius_influence_dehnen(mtot, mbulge)
        atten = np.exp(-sepa / rbnd)
        dadt = dadt * atten

        if eccen is not None:
            kk = self._shm06.K(mrat, sepa/rhard, eccen)
            dedt = _Quinlan1996.dedt(sepa, dens, vdisp, hh, kk)
        else:
            dedt = None

        return dadt, dedt


class Dynamical_Friction_NFW(_Hardening):
    """Dynamical Friction (DF) hardening module assuming an NFW dark-matter density profile.

    This class calculates densities and orbital velocities based on a NFW profile with parameters based on those of
    each MBH binary.  The `holodeck.observations.NFW` class is used for profile calculations, and the halo parameters
    are calculated from Stellar-mass--Halo-mass relations (see 'arguments' below).  The 'effective-mass' of the
    inspiralling secondary is modeled as a power-law decreasing from the sum of secondary MBH and its stellar-bulge
    (calculated using the `mmbulge` - Mbh-Mbulge relation), down to just the bare secondary MBH after 10 dynamical
    times.  This is to model tidal-stripping of the secondary host galaxy.

    Attenuation of the DF hardening rate is typically also included, to account for the inefficiency of DF once the
    binary enters the hardened regime.  This is calculated using the prescription from [BBR1980]_.  The different
    characteristic radii, needed for the attenuation calculation, currently use a fixed Dehnen stellar-density profile
    as in [Chen2017]_, and a fixed scaling relationship to find the characteristic stellar-radius.

    Notes
    -----
    *   This module does not evolve eccentricity.
    *   The hardening rate (da/dt) is not allowed to be larger than the orbital/virial velocity of the halo
        (as a function of radius).

    """

    _TIDAL_STRIPPING_DYNAMICAL_TIMES = 10.0

    def __init__(self, mmbulge=None, msigma=None, smhm=None, coulomb=10.0, attenuate=True, rbound_from_density=True):
        """Create a hardening rate instance with the given parameters.

        Parameters
        ----------
        mmbulge : None or `holodeck.relations._MMBulge_Relation`
            Mbh-Mbulge relation to calculate stellar mass for a given BH mass.
            If `None` a default relationship is used.
        msigma : None or `holodeck.relations._MSigma_Relation`
            Mbh-Sigma relation to calculate stellar velocity dispersion for a given BH mass.
            If `None` a default relationship is used.
        smhm : class, instance or None
            Stellar-mass--halo-mass relation (_StellarMass_HaloMass subclass)
            If `None` the default is loaded.
        coulomb : scalar,
            coulomb-logarithm ("log(Lambda)"), typically in the range of 10-20.
            This parameter is formally the log of the ratio of maximum to minimum impact parameters.
        attenuate : bool,
            Whether the DF hardening rate should be 'attenuated' due to stellar-scattering effects at
            small radii.  If `True`, DF becomes significantly less effective for radii < R-hard and R-LC
        rbound_from_density : bool,
            Determines how the binding radius (of MBH pair) is calculated, which is used for attenuation.
            NOTE: this is only used if `attenuate==True`
            If True:  calculate R-bound using an assumed stellar density profile.
            If False: calculate R-bound using a velocity dispersion (constant in radius, from `gbh` instance).

        """
        if not attenuate:
            log.warning("WARNING: `{attenuate=}` no-attenuation should be used with CAUTION --- NON-PHYSICAL RESULTS!")

        self._mmbulge = get_mmbulge_relation(mmbulge)
        self._msigma = get_msigma_relation(msigma)
        self._smhm = get_stellar_mass_halo_mass_relation(smhm)
        self._coulomb = coulomb
        self._attenuate = attenuate
        self._rbound_from_density = rbound_from_density

        self._NFW = galaxy_profiles.NFW
        self._time_dynamical = None
        return

    def dadt_dedt(self, evo, idx, bin=None, attenuate=None):
        """Calculate DF hardening rate given `Evolution` instance, and an integration `step`.

        Parameters
        ----------
        evo : `Evolution` instance
            The evolutionary tracks of the binary population, providing binary parameters.
        step : int,
            Integration step at which to calculate hardening rates.

        Returns
        -------
        dadt : (N,) np.ndarray of scalar,
            Binary hardening rates in units of [cm/s].
        dedt : (N,) np.ndarray or None
            Rate-of-change of eccentricity, which is not included in this calculation, it is zero.
            `None` is returned if the input `eccen` is None.

        """

        if attenuate is None:
            attenuate = self._attenuate

        # in new_evolution, df hardening can be expensive
        # so we skip df when separations are below a parsec
        if bin is not None and evo.sepa[idx] <= 1*PC:
            dadt = 0
            dedt = 0
            return dadt, dedt
        if bin is None:
            mass = evo.mass[:, idx, :]
            sepa = evo.sepa[:, idx]
            eccen = evo.eccen[:, idx] if (evo.eccen is not None) else None
            #initial lookback time at binary formation - current lookback time
            dt = evo.tlook[:,0] - evo.tlook[:,idx]
            redz = np.zeros_like(sepa)
            val = (evo.scafa[:,idx] > 0.0)
            redz[val] = cosmo.a_to_z(evo.scafa[val, idx])
        else:
            mass = evo.mass[idx, :]
            sepa = evo.sepa[idx]
            eccen = evo.eccen[idx] if (evo.eccen is not None) else None
            dt = evo._tlook_init[bin] - evo.tlook[idx]   # positive time-duration since 'formation'
            redz = evo.redz[idx]

        dadt, dedt = self._dadt_dedt(mass, sepa, redz, dt, eccen, attenuate)
        return dadt, dedt

    def _dadt_dedt(self, mass, sepa, redz, dt, eccen, attenuate):
        """Calculate DF hardening rate given physical quantities.

        Parameters
        ----------
        mass : (N, 2) array_like
            Masses of both MBHs (0-primary, 1-secondary) in units of [grams].
        sepa : (N,) array_like
            Binary separation in [cm].
        redz : (N,) array_like
            Binary redshifts.
        dt : (N,) array_like
            Time step [sec], required for modeling tidal stripping of secondary galaxy.
        eccen : (N,) array_like or None
            Binary eccentricity.
        attenuate : bool
            Whether to include 'attenuation' as the radius approach the stellar-scattering regime.

        Returns
        -------
        dadt : (N,) np.ndarray
            Binary hardening rates in units of [cm/s].
        dedt : (N,) np.ndarray or None
            Rate-of-change of eccentricity, which is not included in this calculation, it is zero.
            `None` is returned if the input `eccen` is None.

        """
        m1,m2 = utils.m1m2_ordered(mass.T[0], mass.T[1])
        mtot = m1 + m2

        # Get Host DM-Halo mass
        # assume galaxies are merged, and total stellar mass is given from Mstar-Mbh of total MBH mass
        mstar = self._mmbulge.mstar_from_mbh(mtot, scatter=False)
        mhalo = self._smhm.halo_mass(mstar, redz, clip=True)

        # ---- Get effective mass of inspiraling secondary
        m2 = mass.min(axis=-1)
        mstar_sec = self._mmbulge.mstar_from_mbh(m2, scatter=False)
        # model tidal-stripping of secondary's bulge (see: [Kelley2017a]_ Eq.6)
        time_dyn = self._NFW.time_dynamical(sepa, mhalo, redz)
        tfrac = dt / (time_dyn * self._TIDAL_STRIPPING_DYNAMICAL_TIMES)
        power_index = np.clip(1.0 - tfrac, 0.0, 1.0)
        meff = m2 * np.power((m2 + mstar_sec)/m2, power_index)
        # log.debug(f"DF tfrac = {utils.stats(tfrac)}")
        # log.debug(f"DF meff/m2 = {utils.stats(meff/m2)} [Msol]")

        # ---- Get local density
        # set minimum radius to be a factor times influence-radius
        rinfl = _MIN_DENS_RAD__INFL_RAD_MULT * _radius_influence_dehnen(m2, mstar_sec)
        dens_rads = np.maximum(sepa, rinfl)
        dens = self._NFW.density(dens_rads, mhalo, redz)

        # ---- Get velocity of secondary MBH
        mt, mr = utils.mtmr_from_m1m2(m1, m2)
        vhalo = self._NFW.velocity_circular(sepa, mhalo, redz)
        _, vorb_sec = utils.velocity_orbital(mt, mr, sepa=sepa)
        velo = np.sqrt(vhalo**2 + vorb_sec**2)

        # ---- Calculate hardening rate
        # dvdt is negative [cm/s]
        dvdt = self._dvdt(meff, dens, velo)
        # convert from deceleration to hardening-rate assuming virialized orbit (i.e. ``GM/a = v^2``)
        dadt = 2 * time_dyn * dvdt
        dedt = None if (eccen is None) else np.zeros_like(dadt)

        # ---- Apply 'attenuation' following [BBR1980]_ to account for stellar-scattering / loss-cone effects
        if attenuate:
            atten = self._attenuation_BBR1980(sepa, m1, m2, mstar)
            dadt = dadt / atten

        # Hardening rate cannot be larger than orbital/virial velocity
        # clip = (np.fabs(dadt) > velo)
        # if np.any(clip):
        #     log.debug(f"clipping {utils.frac_str(clip)} dynamical friction `dadt` values to vcirc")
        #     dadt[clip] = - velo[clip]
        if hasattr(dadt, "__len__"):
            #dadt is array
            clip = (np.fabs(dadt) > velo)
            if np.any(clip):
                log.debug(f"clipping {utils.frac_str(clip)} dynamical friction `dadt` values to vcirc")
                dadt[clip] = - velo[clip]
        else:
            #dadt is float
            if dadt < -velo:
                log.debug(f"clipping dynamical friction `dadt` values to vcirc ({dadt=:.8e} ==> {velo:.8e})")
                dadt = - velo

        return dadt, dedt

    def _dvdt(self, mass_sec_eff, dens, velo):
        """Chandrasekhar dynamical friction formalism providing a deceleration (dv/dt).

        Parameters
        ----------
        mass_sec_eff : (N,) array-like of scalar
            Effective mass (i.e. the mass that should be used in this equation) of the inspiraling
            secondary component in units of [gram].
        dens : (N,) array-like of scalar
            Effective density at the location of the inspiraling secondary in units of [g/cm^3].
        velo : (N,) array-like of scalar
            Effective velocity of the inspiraling secondary in units of [cm/s].

        Returns
        -------
        dvdt (N,) np.ndarray of scalar
            Deceleration rate of the secondary object in units of [cm/s^2].

        """
        dvdt = - 2*np.pi * mass_sec_eff * dens * self._coulomb * np.square(NWTG / velo)
        return dvdt

    def _attenuation_BBR1980(self, sepa, m1, m2, mstar):
        """Calculate attentuation factor following [BBR1980]_ prescription.

        Characteristic radii are currently calculated using hard-coded Dehnen stellar-density profiles, and a fixed
        scaling-relationship between stellar-mass and stellar characteristic radius.

        The binding radius can be calculated either using the stellar density profile, or from a velocity dispersion,
        based on the `self._rbound_from_density` flag.  See the 'arguments' section of `docs::Dynamical_Friction_NFW`.

        The attenuation factor is defined as >= 1.0, with 1.0 meaning no attenuation.

        Parameters
        ----------
        sepa : (N,) array-like of scalar,
            Binary separations in units of [cm].
        m1m2 : (N, 2) array-like of scalar,
            Masses of each binary component (0-primary, 1-secondary).
        mstar : (N,) array-like of scalar,
            Mass of the stellar-bulge / stellar-core (ambiguous).

        Returns
        -------
        atten : (N,) np.ndarray of scalar
            Attenuation factor (defined as >= 1.0).

        """

        mbh = m1 + m2

        # characteristic stellar radius in [cm]
        rstar = _radius_stellar_characteristic_dabringhausen_2008(mstar)
        # characteristic hardening-radius in [cm]
        rhard = _radius_hard_BBR1980_dehnen(mbh, mstar)
        # characteristic loss-cone-radius in [cm]
        rlc = _radius_loss_cone_BBR1980_dehnen(mbh, mstar)

        # Calculate R-bound based on stellar density profile (mass enclosed)
        if self._rbound_from_density:
            rbnd = _radius_influence_dehnen(mbh, mstar)
        # Calculate R-bound based on uniform velocity dispersion (MBH scaling relation)
        else:
            vdisp = self._msigma.vdisp_from_mbh(m1)   # use primary-bh's mass (index 0)
            rbnd = NWTG * mbh / vdisp**2

        # Number of stars in the stellar bulge/core
        nstar = mstar / (0.6 * MSOL)
        # --- Attenuation for separations less than the hardening radius
        # [BBR1980] Eq.3
        atten_hard = np.maximum((rhard/sepa) * np.log(nstar), np.square(mbh/mstar) * nstar)
        # use an exponential turn-on at larger radii
        cut = np.exp(-sepa/rhard)
        atten_hard *= cut

        # --- Attenuation for separations less than the loss-cone Radius
        # [BBR1980] Eq.2
        #find where m1 and m2 are switched
        # inds_wrongq = (m2/m1)>1
        q_fixed = m2/m1
        if np.any(q_fixed > 1.0):
            raise ValueError("Mass ratio greater than 1 encountered")
        # q_fixed[inds_wrongq] = 1./(q_fixed[inds_wrongq])
        #then calculate attenuation coefficient with correct mass ratio
        atten_lc = np.power(q_fixed, 1.75) * nstar * np.power(rbnd/rstar, 6.75) * (rlc / sepa)

        #atten_lc = np.power(m2/m1, 1.75) * nstar * np.power(rbnd/rstar, 6.75) * (rlc / sepa)
        atten_lc = np.maximum(atten_lc, 1.0)
        # use an exponential turn-on at larger radii
        cut = np.exp(-sepa/rlc)
        atten_hard *= cut

        atten = np.maximum(atten_hard, atten_lc)
        # Make sure that attenuation is always >= 1.0 (i.e. this never _increases_ the hardening rate)
        atten = np.maximum(atten, 1.0)
        return atten


class Fixed_Time_2PL(_Hardening):
    """Provide a binary hardening rate such that the total lifetime matches a given value.

    This class uses a phenomenological functional form (defined in :meth:`Fixed_Time.function`) to
    model the hardening rate ($da/dt$) of binaries.  The functional form is,

    .. math::
        \\dot{a} = - A * (1.0 + x)^{-g_2 - 1} / x^{g_1 - 1},

    where :math:`x \\equiv a / r_\\mathrm{char}` is the binary separation scaled to a characteristic
    transition radius (:math:`r_\\mathrm{char}`) between two power-law indices $g_1$ and $g_2$.  There is
    also an overall normalization $A$ that is calculated to yield the desired binary lifetimes.

    NOTE/BUG: the actual binary lifetimes tend to be 1-5% shorter than the requested value.

    The normalization for each binary, to produce the desired lifetime, is calculated as follows:
    (1) A set of random test binary parameters are chosen.
    (2) The normalization constants are determined, using least-squares optimization, to yield the
        desired lifetime.
    (3) Interpolants are constructed to interpolate between the test binary parameters.
    (4) The interpolants are called on the provided binary parameters, to calculate the
        interpolated normalization constants to reach the desired lifetimes.

    Construction/Initialization: note that in addition to the standard :meth:`Fixed_Time.__init__`
    constructor, there are two additional constructors are provided:
    *   :meth:`Fixed_Time.from_pop` - accept a :class:`holodeck.population._Discrete_Population`,
    *   :meth:`Fixed_Time.from_sam` - accept a :class:`holodeck.sam.Semi_Analytic_Model`.

    #! Using a callable for `rchar` probably doesnt work - `_calculate_norm_interpolant` looks like
    #! it only accepts a scalar value.

    """

    # _INTERP_NUM_POINTS = 1e4             #: number of random data points used to construct interpolant
    _INTERP_NUM_POINTS = 3e4
    _INTERP_THRESH_PAD_FACTOR = 5.0      #: allowance for when to use chunking and when to process full array
    _NORM_CHUNK_SIZE = 1e3
    CONSISTENT = True
    
    def __init__(self, time, mtot, mrat, redz, sepa_init,
                 rchar=100.0*PC, gamma_inner=-1.0, gamma_outer=+1.5,
                 progress=False, interpolate_norm=False):
        """Initialize `Fixed_Time` instance for the given binary properties and function parameters.

        Parameters
        ----------
        time : float,  callable  or  array_like
            Total merger time of binaries, units of [sec], specifiable in the following ways:
            *   float : uniform merger time for all binaries
            *   callable : function `time(mtot, mrat, redz)` which returns the total merger time
            *   array_like : (N,) matching the shape of `mtot` (etc) giving the merger time for
                each binary
        mtot : array_like
            Binary total-mass [gram].
        mrat : array_like
            Binary mass-ratio $q \\equiv m_2 / m_1 \\leq 1$.
        redz : array_like
            Binary Redshift.
            NOTE: this is only used as an argument to callable `rchar` and `time` values.
        sepa_init : array_like
            Binary semi-major axis (separation) [cm].
        rchar : scalar  or  callable
            Characteristic radius dividing two power-law regimes, in units of [cm]:
            *   scalar : uniform radius for all binaries
            *   callable : function `rchar(mtot, mrat, redz)` which returns the radius
        gamma_inner : scalar
            Power-law of hardening timescale in the stellar-scattering regime,
            (small separations: r < rchar), at times referred to internally as `g1`.
        gamma_outer : scalar
            Power-law of hardening timescale in the dynamical-friction regime
            (large separations: r > rchar), at times referred to internally as `g2`.

        """
        self._progress = progress

        # ---- Initialize / Sanitize arguments

        # Ensure `time` is ndarray matching binary variables
        if np.isscalar(time):
            time = time * np.ones_like(mtot)
        elif callable(time):
            time = time(mtot, mrat, redz)
        elif np.shape(time) != np.shape(mtot):
            err = f"Shape of `time` ({np.shape(time)}) does not match `mtot` ({np.shape(mtot)})!"
            log.exception(err)
            raise ValueError(err)

        # `rchar` must be a function of only mtot, mrat; or otherwise a fixed value
        # This is because it is not being used as an interpolation variable, only an external parameter
        # FIX/BUG: either an ndarray could be allowed when interpolation is not needed (i.e. small numbers of systems)
        #      or `rchar` could be added as an explicit interpolation variable
        if callable(rchar):
            log.warning("!!It looks like you're using a callable `rchar`, this probably doesn't work!!")
            rchar = rchar(mtot, mrat, redz)
        elif not np.isscalar(rchar):
            err = "`rchar` must be a scalar or callable: (`rchar(mtot, mrat)`)!"
            log.exception(err)
            raise ValueError(err)

        # ---- Calculate normalization parameter
        self._sepa_init = sepa_init
        mtot, mrat, time, sepa_init = np.broadcast_arrays(mtot, mrat, time, sepa_init)
        if mtot.ndim != 1:
            err = f"Error in input shapes (`mtot.shape={np.shape(mtot)})"
            log.exception(err)
            raise ValueError(err)

        # if `interpolate_norm` is True:  use an interpolant.
        # if `interpolate_norm` is False: use exact calculation.
        # if `interpolate_norm` is None:  use an interpolant if there are lots of points to calculate
        interp_num_thresh = self._INTERP_THRESH_PAD_FACTOR * self._INTERP_NUM_POINTS
        log.debug(f"size={len(mtot)} vs. limit={interp_num_thresh}; `interpolate_norm`={interpolate_norm}")
        if (interpolate_norm is True) or ((interpolate_norm is None) and (len(mtot) > interp_num_thresh)):
            log.debug("constructing hardening normalization interpolant")
            log.warning("INTERPOLATED NORMALIZATION DOES NOT PERFORM AS WELL")
            # both are callable as `interp(args)`, with `args` shaped (N, 4),
            # the 4 parameters are:      [log10(M/MSOL), log10(q), time/Gyr, log10(Rmax/PC)]
            # the interpolants return the log10 of the norm values
            interp, backup = self._calculate_norm_interpolant(rchar, gamma_inner, gamma_outer)

            log.debug("calculating normalization from interpolants")
            points = [np.log10(mtot/MSOL), np.log10(mrat), time/GYR, np.log10(sepa_init/PC)]
            points = np.array(points)
            norm = interp(points.T)
            bads = ~np.isfinite(norm)
            if np.any(bads):
                msg = f"Normal interpolant failed on {utils.frac_str(bads, 4)} points.  Using backup interpolant"
                log.info(msg)
                bp = points.T[bads]
                # If scipy throws an error on the shape here, see: https://github.com/scipy/scipy/issues/4123
                # or https://stackoverflow.com/a/26806707/230468
                norm[bads] = backup(bp)
                bads = ~np.isfinite(norm)
                if np.any(bads):
                    err = f"Backup interpolant failed on {utils.frac_str(bads, 4)} points!"
                    log.exception(err)
                    raise ValueError(err)

            norm = 10.0 ** norm

        # For small numbers of points, calculate the normalization directly
        else:
            log.info("calculating normalization exactly")
            norm = self._get_norm_chunk(time, mtot, mrat, rchar, gamma_inner, gamma_outer, sepa_init, progress=progress)
        self._gamma_inner = gamma_inner
        self._gamma_outer = gamma_outer
        self._time = time
        self._norm = norm
        self._rchar = rchar
        return

    # ====     Constructors    ====

    @classmethod
    def from_pop(cls, pop, time, **kwargs):
        """Initialize a `Fixed_Time` instance using a provided `_Discrete_Population` instance.

        Parameters
        ----------
        pop : `_Discrete_Population`
            Input population, from which to use masses, redshifts and separations.
        time : float,  callable  or  array_like
            Total merger time of binaries, units of [sec], specifiable in the following ways:
            *   float : uniform merger time for all binaries
            *   callable : function `time(mtot, mrat, redz)` which returns the total merger time
            *   array_like : (N,) matching the shape of `mtot` (etc) giving the merger time for
                each binary
        **kwargs : dict
            Additional keyword-argument pairs passed to the `Fixed_Time` initialization method.

        Returns
        -------
        `Fixed_Time`
            Instance configured for the given binary population.

        """
        return cls(time, *pop.mtmr, pop.redz, pop.sepa, **kwargs)

    @classmethod
    def from_sam(cls, sam, time, sepa_init=1e4*PC, **kwargs):
        """Initialize a `Fixed_Time` instance using a provided `Semi_Analytic_Model` instance.

        Parameters
        ----------
        sam : `holodeck.sam.Semi_Analytic_Model`
            Input population, from which to use masses, redshifts and separations.
        time : float,  callable  or  array_like
            Total merger time of binaries, units of [sec], specifiable in the following ways:
            *   float : uniform merger time for all binaries
            *   callable : function `time(mtot, mrat, redz)` which returns the total merger time
            *   array_like : (N,) matching the shape of `mtot` (etc) giving the merger time for
                each binary
        sepa_init : float  or  array_like
            Initial binary separation.  Units of [cm].
            *   float : initial separation applied to all binaries,
            *   array_like : initial separations for all binaries, shaped (N,) matching the number
                binaries.
        **kwargs : dict
            Additional keyword-argument pairs passed to the `Fixed_Time` initialization method.

        Returns
        -------
        `Fixed_Time`
            Instance configured for the given binary population.

        """
        grid = np.meshgrid(*sam.edges, indexing='ij')
        mtot, mrat, redz = [gg.ravel() for gg in grid]
        return cls(time, mtot, mrat, redz, sepa_init, **kwargs)

    # ====     Hardening Rate Methods    ====

    def dadt_dedt(self, evo, step, bin=None):
        """Calculate hardening rate at the given integration `step`, for the given population.

        Parameters
        ----------
        evo : `Evolution` instance
            The evolutionary tracks of the binary population, providing binary parameters.
        step : int,
            Integration step at which to calculate hardening rates.

        Returns
        -------
        dadt : (N,) np.ndarray
            Binary hardening rates in units of [cm/s].
        dedt : (N,) np.ndarray or None
            Rate-of-change of eccentricity, which is not included in this calculation, it is zero.
            `None` is returned if the input `eccen` is None.

        """
        if bin is None:
            #we are using the old evolution class and hence we integrate
            #binaries at the same time at a give step
            mass = evo.mass[:, step, :]
            sepa = evo.sepa[:, step]
        else:
            #in new evolution class, we give each binary an index ('bin') and
            # we loop over individual binaries
            mass = evo.mass[step, :]
            sepa = evo.sepa[step]
        mt, mr = utils.mtmr_from_m1m2(mass)
        dadt, _dedt = self._dadt_dedt(mt, mr, sepa, self._norm, self._rchar, self._gamma_inner, self._gamma_outer)
        dedt = None if evo.eccen is None else np.zeros_like(dadt)
        return dadt, dedt

    @classmethod
    def _dadt_dedt(cls, mtot, mrat, sepa, norm, rchar, gamma_inner, gamma_outer):
        r"""Calculate hardening rate for the given raw parameters.

        Parameters
        ----------
        mtot : array_like
            Binary total-mass [gram].
        mrat : array_like
            Binary mass-ratio $q \equiv m_2 / m_1 \leq 1$.
        redz : array_like
            Redshift.
        sepa : array_like
            Binary semi-major axis (separation) [cm].
        norm : array_like
            Hardening rate normalization, units of [cm/s].
        rchar : array_like
            Characteristic transition radius between the two power-law indices of the hardening
            rate model, units of [cm].
        gamma_inner : scalar
            Power-law of hardening timescale in the inner regime (small separations: r < rchar).
        gamma_outer : scalar
            Power-law of hardening timescale in the outer regime (large separations: r > rchar).

        Returns
        -------
        dadt : (N,) np.ndarray
            Binary hardening rates in units of [cm/s].
        dedt : (N,) np.ndarray or None
            Rate-of-change of eccentricity, which is not included in this calculation, it is zero.
            `None` is returned if the input `eccen` is None.

        """
        m1, m2 = utils.m1m2_from_mtmr(mtot, mrat)
        dadt_gw = utils.gw_hardening_rate_dadt(m1, m2, sepa)

        xx = sepa / rchar
        dadt = cls.function(norm, xx, gamma_inner, gamma_outer)
        dadt += dadt_gw

        dedt = None
        return dadt, dedt

    @classmethod
    def function(cls, norm, xx, gamma_inner, gamma_outer):
        r"""Hardening rate given the parameters for this hardening model.

        The functional form is,

        .. math::

            \dot{a} = - A * (1.0 + x)^{-g_out + g_in} / x^{g_in - 1},

        Where $A$ is an overall normalization, and x \equiv a / r_\mathrm{char}$ is the binary
        separation scaled to a characteristic transition radius ($r_\mathrm{char}$) between two
        power-law indices $g_inner$ and $g_outer$.

        Parameters
        ----------
        norm : array_like
            Hardening rate normalization, units of [cm/s].
        xx : array_like
            Dimensionless binary separation, the semi-major axis in units of the characteristic
            (i.e. transition) radius of the model `rchar`.
        gamma_inner : scalar
            Power-law of hardening timescale in the inner regime (small separations: r < rchar).
        gamma_outer : scalar
            Power-law of hardening timescale in the outer regime (large separations: r > rchar).

        """
        dadt = - norm * np.power(1.0 + xx, -gamma_outer+gamma_inner) / np.power(xx, gamma_inner-1)
        return dadt

    # ====     Internal Functions    ====

    @classmethod
    def _calculate_norm_interpolant(cls, rchar, gamma_inner, gamma_outer):
        """Generate interpolants to map from binary parameters to hardening rate normalization.

        Interpolants are calculated as follows:
        (1) A set of random test binary parameters and lifetimes are chosen.
        (2) The normalizations to yield those binary lifetimes are calculated with least-squares
            optimization.
        (3) Interpolants are constructed to yield the normalization paramters for the given
            binary parameters and binary lifetime.

        Two interpolators are returned, a linear-interpolator that is the preferable one, and a
        backup nearest-interplator that is more robust and works at times when the linear
        interpolator fails.

        Parameters
        ----------
        rchar : scalar  or  array_like  #! Possible that only a scalar value is currently working!
            Characteristic radius separating the two power-law regimes, in units of [cm]:
            *   scalar : uniform radius for all binaries
            *   array_like : characteristic radius for each binary.
        gamma_inner : scalar
            Power-law of hardening timescale in the stellar-scattering regime,
            (small separations: r < rchar), at times referred to internally as `g1`.
        gamma_outer : scalar
            Power-law of hardening timescale in the dynamical-friction regime
            (large separations: r > rchar), at times referred to internally as `g1`.

        Returns
        -------
        interp : callable
            Linear interpolator from (M, q, t, r) => A
            (total-mass, mass-ratio, lifetime, initial-radius) => hardening normalization
        backup : callable
            Nearest interpolator from (M, q, t, r) => A, to use as a backup when `interp` fails.
            (total-mass, mass-ratio, lifetime, initial-radius) => hardening normalization

        """

        def get_norm_for_random_points(num_points):
            num = int(num_points)
            max_fix_tries = 10

            # ---- Initialization
            # Define the range of parameters to be explored
            mt = [1e5, 1e11]   #: total mass [Msol]
            mr = [1e-5, 1.0]   #: mass ratio
            # td = [0.0, 20.0]   #: lifetime [Gyr]    LINEAR
            td = [1.0e-3, 3.0e1]   #: lifetime [Gyr]        LOG
            rm = [1e3, 1e5]    #: radius maximum (initial separation) [pc]

            # Choose random test binary parameters
            mt = 10.0 ** np.random.uniform(*np.log10(mt), num) * MSOL
            mr = 10.0 ** np.random.uniform(*np.log10(mr), num)
            td = np.random.uniform(*td, num+1)[1:] * GYR
            # td = 10.0 ** np.random.uniform(*np.log10(td), num) * GYR
            rm = 10.0 ** np.random.uniform(*np.log10(rm), num) * PC

            # ---- Get normalization for these parameters
            norm = cls._get_norm_chunk(td, mt, mr, rchar, gamma_inner, gamma_outer, rm)
            points = [mt, mr, td, rm]
            bads = ~(np.isfinite(norm) & (norm > 0.0))
            fix_tries = 0
            while np.any(bads) and (fix_tries < max_fix_tries):
                err = f"bad random point norms {utils.frac_str(bads)}, norms: {utils.stats(norm)}"
                if fix_tries >= max_fix_tries:
                    log.exception(err)
                    raise RuntimeError(err)

                # bads = np.where(bads)[0]
                # units = [MSOL, 1.0, GYR, PC]
                # for pp, un in zip(points, units):
                #     # print(f"{utils.stats(pp[bads]/un)}")
                #     print(f"{pp[bads]/un}")

                args = [aa[bads] for aa in [td, mt, mr, rm]]
                num = args[0].size
                args = [aa*np.random.normal(1.0, 0.05, num) for aa in args]
                # args = [td, mt, mr, rchar, gamma_inner, gamma_outer, rm]
                args = args[:-1] + [rchar, gamma_inner, gamma_outer] + [args[-1],]
                norm[bads] = cls._get_norm_chunk(*args)
                fix_tries += 1
                log.debug(f"fixing bad norm values: {fix_tries} :: {norm[bads]=}")
                bads = ~(np.isfinite(norm) & (norm > 0.0))

            return norm, points

        def convert_points_to_interp_vals(points):
            units = [MSOL, 1.0, GYR, PC]
            logs = [True, True, False, True]   #: which parameters to interpolate in log-space
            # logs = [True, True, True, True]   #: which parameters to interpolate in log-space
            vals = [pp/uu for pp, uu in zip(points, units)]
            vals = [np.log10(pp) if ll else pp for pp, ll in zip(vals, logs)]
            vals = np.array(vals).T
            return vals

        num_points = int(cls._INTERP_NUM_POINTS)
        log.debug("calculating exact normalization for {num_points:.2e} points")
        norm, points = get_norm_for_random_points(num_points)

        # Make sure results are valid
        valid = np.isfinite(norm) & (norm > 0.0)
        frac_val = np.count_nonzero(valid) / valid.size
        if frac_val > 0.9:
            norm = norm[valid]
            points = [pp[valid] for pp in points]
        else:
            log.error(f"norms from random points: {utils.stats(norm)}")
            err = f"Invalid normalizations!  {utils.frac_str(valid)}"
            log.exception(err)
            raise ValueError(err)

        vals = convert_points_to_interp_vals(points)

        # ---- Construct interpolants

        # construct both a linear (1th order) and nearest (0th order) interpolant
        log.debug("constructing interpolants")
        interp = sp.interpolate.LinearNDInterpolator(vals, np.log10(norm), rescale=True)
        backup = sp.interpolate.NearestNDInterpolator(vals, np.log10(norm), rescale=True)

        log.debug("testing interpolants")
        check_norm, check_points = get_norm_for_random_points(1000)
        check_vals = convert_points_to_interp_vals(check_points)
        interp_norm = 10.0 ** interp(check_vals)
        backup_norm = 10.0 ** backup(check_vals)
        error_interp = (interp_norm - check_norm) / check_norm
        error_backup = (backup_norm - check_norm) / check_norm

        log.debug(f"{utils.stats(check_norm)=}")
        log.debug(f"{utils.stats(interp_norm)=}")
        log.debug(f"{utils.stats(backup_norm)=}")
        log.debug(f"{utils.stats(error_interp)=}")
        log.debug(f"{utils.stats(error_backup)=}")

        return interp, backup

    @classmethod
    def _get_norm_chunk(cls, target_time, *args, progress=True, **kwargs):
        """Calculate normalizations in 'chunks' of the input arrays, to obtain the target lifetime.

        Calculates normalizations for groups of parameters of size `chunk` at a time.  Loops over
        these chunks until all inputs have been processed.  Calls :meth:`Fixed_Time._get_norm` to
        calculate the normalization for each chunk.

        Parameters
        ----------
        target_time : (N,) np.ndarray
            Target binary lifetimes, units of [sec].
        *args : list[np.ndarray]
            The parameters eventually passed to :meth:`Fixed_Time._time_total`, to get the total
            lifetime.  The normalization parameter is varied until the `_time_total` return value
            matches the target input lifetime.
        guess : float
            Initial value of the normalization parameter for the optimization routine to start on.
            Units of [cm/s].
        chunk : float
            Size of each 'chunk' of parameters to process at a time, cast to `int`.
        progress : bool
            Whether or not to show a `tqdm` progress bar while iterating over chunks.

        Returns
        -------
        norm : (N,) np.ndarray
            The normalizations required to produce the target lifetimes given by `target_time`.

        """
        if np.ndim(target_time) not in [0, 1]:
            raise

        chunk_size = int(cls._NORM_CHUNK_SIZE)
        size = np.size(target_time)
        # if number of array elements is less than (or comparable to) chunk size, to it all in one pass
        if size <= chunk_size * cls._INTERP_THRESH_PAD_FACTOR:
            return cls._get_norm(target_time, *args, **kwargs)

        # broadcast arrays to all be the same shape (some `floats` are passed in)
        args = [target_time, *args]
        target_time, *args = np.broadcast_arrays(*args)

        # iterate over each chunk, storing the normalization values
        num = int(np.ceil(size / chunk_size))
        norm = np.zeros_like(target_time)
        step_iter = range(num)
        step_iter = utils.tqdm(step_iter, desc='calculating hardening normalization') if progress else step_iter
        for ii in step_iter:
            lo = ii * chunk_size
            hi = np.minimum((ii + 1) * chunk_size, size)
            cut = slice(lo, hi)
            # calculate normalizations for this chunk
            norm[cut] = cls._get_norm(target_time[cut], *[aa[cut] for aa in args], **kwargs)
        return norm

    @classmethod
    def _get_norm(cls, target_time, *args, guess=1e7, max_err=1e-6):
        """Calculate normalizations of the input arrays, to obtain the target binary lifetime.

        Uses deterministic least-squares optimization to find the best normalization values, using
        `scipy.optimize.newton`.

        Parameters
        ----------
        target_time : (N,) np.ndarray
            Target binary lifetimes, units of [sec].
        *args : list[np.ndarray]
            The parameters eventually passed to :meth:`Fixed_Time._time_total`, to get the total
            lifetime.  The normalization parameter is varied until the `_time_total` return value
            matches the target input lifetime.
        guess : float
            Initial value of the normalization parameter for the optimization routine to start on.
            Units of [cm/s].

        Returns
        -------
        norm : (N,) np.ndarray
            The normalizations required to produce the target lifetimes given by `target_time`.

        """

        # convenience wrapper function
        def integ(norm):
            return cls._time_total(norm, *args)

        # Assume linear scaling to refine the first guess
        g0 = guess * np.ones_like(target_time)
        test = integ(g0)
        g1 = g0 * (test / target_time)
        log.debug(f"Guess {guess:.4e} ==> {utils.stats(g1)}")

        # perform optimization
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            norm = sp.optimize.newton(lambda xx: integ(xx) - target_time, g1, maxiter=200, tol=1e-6)
            err = (integ(norm) - target_time) / target_time
            log.debug(f"Fixed_Time._get_norm() : errors = {utils.stats(err)}")
            if np.any(err > max_err):
                fail = f"Errors in Fixed_Time norm exceed allowed: {utils.stats(err)} vs. {max_err})"
                log.exception(fail)
                raise ValueError(fail)

        return norm

    def time_total(self, mt, mr):
        args = [self._norm, mt, mr, self._rchar, self._gamma_inner, self._gamma_outer, self._sepa_init]
        args = np.broadcast_arrays(*args)
        return self._time_total(*args)

    @classmethod
    def _time_total(cls, norm, mt, mr, rchar, gamma_inner, gamma_outer, sepa_init, num=123):
        r"""For the given parameters, integrate the binary evolution to find total lifetime.

        Parameters
        ----------
        norm : float  or  array_like
            Hardening rate normalization, units of [cm/s].
        mtot : float  or  array_like
            Binary total-mass [gram].
        mrat : float  or  array_like
            Binary mass-ratio $q \equiv m_2 / m_1 \leq 1$.
        rchar : float  or  array_like
            Characteristic transition radius between the two power-law indices of the hardening
            rate model, units of [cm].
        gamma_inner : float  or  array_like
            Power-law of hardening timescale in the stellar-scattering regime,
            (small separations: r < rchar).
        gamma_outer : float  or  array_like
            Power-law of hardening timescale in the dynamical-friction regime,
            (large separations: r > rchar).
        sepa_init : float  or  array_like
            Initial binary separation.  Units of [cm].
        num : int
            Number of steps in separation overwhich to integrate the binary evolution

        Returns
        -------
        tt : np.ndarray
            Total binary lifetime [sec].

        """

        # Convert input values to broadcastable np.ndarray's
        norm = np.atleast_1d(norm)
        rmin = utils.rad_isco(mt)

        args = [norm, mt, mr, rchar, gamma_inner, gamma_outer, sepa_init, rmin]
        args = np.broadcast_arrays(*args)
        norm, mt, mr, rchar, gamma_inner, gamma_outer, sepa_init, rmin = args

        # define separations (radii) for each binary's evolution
        rextr = np.log10([rmin, sepa_init]).T
        rads = np.linspace(0.0, 1.0, num)[np.newaxis, :]
        rads = rextr[:, 0, np.newaxis] + rads * np.diff(rextr, axis=1)
        # (N, R) for N-binaries and R-radii (`num`)
        rads = 10.0 ** rads

        # Make hardening parameters broadcastable
        args = [norm, mt, mr, rchar, gamma_inner, gamma_outer]
        args = [aa[:, np.newaxis] for aa in args]
        norm, mt, mr, rchar, gamma_inner, gamma_outer = args

        # Calculate hardening rates along full evolutionary history
        dadt, _ = cls._dadt_dedt(mt, mr, rads, norm, rchar, gamma_inner, gamma_outer)

        # Integrate (inverse) hardening rates to calculate total lifetime
        tt = utils.trapz_loglog(- 1.0 / dadt, rads, axis=-1)
        tt = tt[:, -1]

        # dadt_left = dadt[..., :-1]
        # dadt_right = dadt[..., 1:]
        # sepa_left = rads[..., :-1]
        # sepa_right = rads[..., 1:]
        # tt = 2.0 * (sepa_left - sepa_right) / (dadt_left + dadt_right)
        # tt = np.sum(tt, axis=-1)

        return tt


class Fixed_Time(Fixed_Time_2PL):
    """Legacy Version of `Fixed_Time` class such that outer power-law in time (a/dadt) is g1+g2+1.
    """

    def __init__(self, *args, **kwargs):
        log.warning("class `Fixed_Time` has been deprecated!  Please use `Fixed_Time_2PL` with new parametrization!")

        # Convert from old to new parameter names
        replace_kwargs = [['gamma_sc', 'gamma_inner'], ['gamma_df', 'gamma_outer']]
        for replace in replace_kwargs:
            val = kwargs.pop(replace[0], None)
            if replace[1] in kwargs:
                err = f"Cannot accept kwargs for both {replace[0]} and {replace[1]}!"
                log.exception(err)
                raise ValueError(err)

            if val is not None:
                kwargs[replace[1]] = val

        super().__init__(*args, **kwargs)
        return

    @classmethod
    def function(cls, norm, xx, g1, g2):
        """Hardening rate given the parameters for this hardening model.

        The functional form is,

        .. math::

            \\dot{a} = - A * (1.0 + x)^{-g_2 - 1} / x^{g_1 - 1},

        Where $A$ is an overall normalization, and x \\equiv a / r_\\mathrm{char}$ is the binary
        separation scaled to a characteristic transition radius ($r_\\mathrm{char}$) between two
        power-law indices $g_1$ and $g_2$.

        Parameters
        ----------
        norm : array_like
            Hardening rate normalization, units of [cm/s].
        xx : array_like
            Dimensionless binary separation, the semi-major axis in units of the characteristic
            (i.e. transition) radius of the model `rchar`.
        g1 : scalar
            Power-law of hardening timescale in the stellar-scattering regime,
            (small separations: r < rchar).
        g2 : scalar
            Power-law of hardening timescale in the dynamical-friction regime,
            (large separations: r > rchar).

        """
        dadt = - norm * np.power(1.0 + xx, -g2-1) / np.power(xx, g1-1)
        return dadt


class Fixed_Time_2PL_SAM(_Hardening):
    """Provide a binary hardening rate such that the total lifetime matches a given value.
    """

    CONSISTENT = True
    def __init__(self, sam, time, sepa_init=1.0e3*PC, rchar=10.0*PC, gamma_inner=-1.0, gamma_outer=+1.5, num_steps=300):
        """Initialize a `Fixed_Time` instance using a provided `Semi_Analytic_Model` instance.

        Parameters
        ----------
        sam : `holodeck.sam.Semi_Analytic_Model`
            Input population, from which to use masses, redshifts and separations.
        time : float,
            Total merger time of binaries, units of [sec].
        sepa_init : float,
            Initial binary separation.  Units of [cm].
        **kwargs : dict
            Additional keyword-argument pairs passed to the `Fixed_Time` initialization method.

        Returns
        -------
        `Fixed_Time`
            Instance configured for the given binary population.

        """
        assert np.ndim(time) == 0
        assert np.ndim(rchar) == 0
        assert np.ndim(gamma_inner) == 0
        assert np.ndim(gamma_outer) == 0
        mtot, mrat = np.meshgrid(sam.mtot, sam.mrat, indexing='ij')
        shape = mtot.shape
        mt, mr = [mm.flatten() for mm in [mtot, mrat]]

        norm_log10 = holo.sams.sam_cyutils.find_2pwl_hardening_norm(
            time, mt, mr,
            sepa_init, rchar, gamma_inner, gamma_outer, num_steps,
        )
        # (M*Q,) ==> (M, Q)
        norm_log10 = np.reshape(norm_log10, shape)

        self._target_time = time
        self._norm = 10.0 ** norm_log10
        self._num_steps = num_steps
        self._sepa_init = sepa_init
        self._rchar = rchar
        self._gamma_inner = gamma_inner
        self._gamma_outer = gamma_outer

        return

    def __str__(self):
        msg = (
            f"{super().__str__()} :: "
            f"target_time/Gyr={self._target_time/GYR:.2e} num_steps={self._num_steps} "
            f"sepa_init/pc={self._sepa_init/PC:.2e} rchar/pc={self._rchar/PC:.2e} "
            f"gamma_inner={self._gamma_inner:.2e} gamma_outer={self._gamma_outer:.2e} "
        )
        return msg

    def dadt_dedt(self, evo, bin, step, *args, **kwargs):
        raise NotImplementedError()

    def dadt(self, mtot, mrat, sepa, norm=None):
        if norm is None:
            norm = self._norm
            # change shape of `norm` from (M,Q) to (M,Q,Z,R)
            mtot, norm = np.broadcast_arrays(
                mtot, 
                norm[:, :, np.newaxis, np.newaxis]
            )

        args = np.broadcast_arrays(mtot, mrat, sepa, norm)
        shape = args[0].shape
        args = [aa.flatten() for aa in args]
        mtot, mrat, sepa, norm = args
        dadt_vals = holo.sams.sam_cyutils.hard_func_2pwl_gw(
            mtot, mrat, sepa, norm,                             # must all be 1darrays of matching size (X,)
            self._rchar, self._gamma_inner, self._gamma_outer   # must all be scalars
        )
        dadt_vals = dadt_vals.reshape(shape)

        return dadt_vals
    


# ====    New hardening implementation    ====
class FixedOuterTime_InnerPL_SAM(_Hardening):
    """
    Semi-analytic binary evolution model with a fixed 'outer' inspiral time and
    a single power-law 'inner' hardening rate, prior to the GW-dominated regime.

    **Outer phase (galaxy-scale evolution)**:
    A fixed time delay (`outer_time`) is imposed between galaxy merger and the onset
    of efficient binary hardening. Binary separation is not explicitly evolved here.

    **Inner phase (binary hardening)**:
    Once the binary reaches a characteristic separation (`rchar`), its evolution
    is modeled as a combination of GW emission and phenomenological power-law hardening.

    The transition between environmental hardening and GW-dominated evolution is
    controlled by a critical radius (`r_gw_crit`) with a mass-dependent scaling.

    Parameters
    ----------
    sam : `holodeck.sam.Semi_Analytic_Model`
        Input semi-analytic model providing binary total mass, mass ratio, redshift
    num_steps : int, optional
        Number of binary separations at which hardening is calculated. Default: 300.
    inner_model_type : int, optional
        Flag controlling how the inner hardening is parameterized (Default: 0):
        - 0 : Power-law model defined by (`nu_inner`, `r_gw_crit_9`, `alpha_gw_crit`)
        - 1 : Power-law inferred from (`dadt_rchar`, `r_gw_crit_9`, `alpha_gw_crit`)
        - 2 : (`dadt_rchar`, `nu_inner`) [not implemented]
        - 3 : (`nu_inner`, `inner_time`) [not implemented]
    outer_time : float, optional
        Time delay between galaxy merger and the onset of inner binary hardening [s].
        Default: 1.0*GYR.
    rchar_9 : float, optional
        Characteristic separation at which the inner hardening begins,
        for 1e9 Msun BHs [cm]. Default: 0.1*PC.
    alpha_char : float, optional
        Power-law index governing mass dependence of rchar. Default: -2.0/3.0.
    nu_inner : float, optional
        Power-law slope of the inner hardening timescale. Default: 0.0.
        Used only for `inner_model_type=0`.
    dadt_rchar : float, optional
        Hardening rate for equal=mass binaries at rchar [cm/s]. Default: None
        Sets power-law slope for `inner_model_type=1`.
    inner_time : float, optional
        Total duration of inner evolution phase (not yet implemented). Default: None.
    gw_crit_units : {'rg', 'pc'}, optional
        Specifies if GW transition radius is in gravitational radii [rg] or parsec [pc].
        Default: 'rg'.
    r_gw_crit_9 : float, optional
        GW transition radius for M=1e9 Msun binaries. Default: 10**2.5.
        Units determined by `gw_crit_units`.
    alpha_gw_crit : float, optional
        Power-law index governing mass dependence of the GW transition radius. Default: -0.25.
    beta_gw_crit : float, optional
        Power-law index governing dependence of GW transition radius on 
        normalized symmetric mass ratio. Default: +0.25.
    fobs_min : float, optional
        Minimum observed GW frequency to consider [Hz]. All binaries must have 
        2*forb(rchar) < fobs_min if `enforce_physical_params`=True. 
        Default: 0.5/(DEF_PTA_DUR*YR). 
    enforce_physical_params : bool, optional
        If True, require that all model parameters satisfy physical constraints
        (e.g., allowed ranges from `check_params_allowed`). Default: False.
    require_inner_and_gw_phases : bool, optional
        if True, require that all binaries have rISCO < aGW < rchar. Default: False.

    Attributes
    ----------
    _inner_model_type : int
        Flag controlling how the inner hardening is parameterized.
    _fobs_min : float
        Defines low-frequency edge of PTA band [Hz].
    _enforce_physical_params : bool
        Require all model params to satisfy physical constraints from
        `check_params_allowed`.
    _require_inner_and_gw_phases : bool
        Require all binaries to satisfy rISCO < aGW < rchar.
    _outer_time : float
        Outer phase duration [s].
    _num_steps : int
        Number of steps at which to calculate hardening. Currently unused.
    _rchar_9 : float
        Characteristic radius at which a 1e9Msun binary transitions from 
        'outer' to 'inner' hardening [cm].
    _alpha_char : float
        mass scaling of characteristic radius. _alpha_char=-1 yields no mass scaling
        when _rchar_9 is in physical (not gravitational) units.
    _nu_inner : float or None
        Inner power-law slope.
    _dadt_rchar : float or None
        Hardening rate of equal-mass binaries at _rchar_9 [cm/s].
    _inner_time : float or None
        Not used for currently defined inner model types.
    _r_gw_crit_9 : float
        GW transition radius for M=1e9Msun binaries.
    _gw_crit_units : str
        Units for GW transition radius ('pc' or 'rg').
    _alpha_gw_crit : float
        Mass scaling of GW transition radius. _alpha_gw_crit=-1 yields no mass scaling
        when _r_gw_crit_9 is in physical (not gravitational) units.
    _beta_gw_crit : float
        Normalized symmetric mass ratio scaling of GW transition radius.
    _params_allowed : ndarray of bool
        Mask indicating which (mass, mass ratio) combinations satisfy
        physical constraints.

    Notes
    -----
    - The total hardening rate is the sum of the GW and inner hardening rates.
    - For `inner_model_type=1`, the inner slope ν_inner is inferred from:
          dadt(rchar) = dadt_rchar × η_norm
      where η_norm = 4q / (1+q)^2 is the symmetric mass ratio normalization.
    - The model assumes dadt < 0 at all times.

    """
    CONSISTENT = True
    
    def __init__(self, sam, num_steps=300, outer_time=1.0*GYR, 
                 inner_model_type=0, rchar_9=0.1*PC, alpha_char=-2.0/3.0,
                 nu_inner=0.0, dadt_rchar=None, inner_time=None,
                 gw_crit_units='rg', r_gw_crit_9=10**2.5, 
                 alpha_gw_crit=-0.25, beta_gw_crit=+0.25,
                 fobs_min=0.5/(DEF_PTA_DUR*YR),
                 enforce_physical_params=False,
                 require_inner_and_gw_phases=False):
        """
        Initialize the binary hardening model.

        See class docstring for full parameter descriptions and model details.

        Notes
        -----
        - Only `inner_model_type` 0 and 1 are currently supported.
        - If `enforce_physical_params=True`, invalid parameter combinations
          will raise an exception instead of issuing warnings.
        - Allowed parameter regions are precomputed using `check_params_allowed()`.

        """

        import holodeck.sams  # noqa
        import holodeck.sams.sam_cyutils  # noqa

        if outer_time is None or np.ndim(outer_time) != 0:
            raise ValueError("`outer_time` cannot be None & must be a scalar (ndim=0).")
        if rchar_9 is None or np.ndim(rchar_9) != 0:
            raise ValueError("`rchar_9` cannot be None & must be a scalar (ndim=0).")
        if r_gw_crit_9 is None or np.ndim(r_gw_crit_9) != 0:
            raise ValueError("`r_gw_crit_9` cannot be None & must be a scalar (ndim=0).")
        if alpha_gw_crit is None or np.ndim(alpha_gw_crit) != 0:
            raise ValueError("`alpha_gw_crit` cannot be None & must be a scalar (ndim=0).")

        assert gw_crit_units in ('pc','rg')

        if inner_model_type == 0:
            # set inner hardening using nu_inner, r_gw_crit_9, and alpha_gw_crit
            assert np.ndim(nu_inner) == 0 and nu_inner is not None
            if dadt_rchar is not None or inner_time is not None:
                log.warning(f"For {inner_model_type=}, setting to None: {dadt_rchar=}, {inner_time=}.")
                dadt_rchar = None
                inner_time = None
        elif inner_model_type == 1:
            # set inner hardening using dadt_rchar, r_gw_crit_9, and alpha_gw_crit
            assert np.ndim(dadt_rchar) == 0 and dadt_rchar is not None
            if nu_inner is not None or inner_time is not None:
                log.warning(f"For {inner_model_type=}, setting to None: {nu_inner=}, {inner_time=}.")
                nu_inner = None
                inner_time = None
                
        elif inner_model_type == 2:
            # set inner hardening using dadt_rchar and nu_inner
            raise NotImplementedError("inner_model_type=2 is not yet implemented.")
            
        elif inner_model_type == 3:
            # set inner hardening using nu_inner and inner_time
            raise NotImplementedError("inner_model_type=3 is not yet implemented.")

        else:
            raise ValueError(f"Invalid {inner_model_type=}. Must be one of: 0, 1, 2, 3.")

        if fobs_min is not None and fobs_min > 0.5/(DEF_PTA_DUR*YR):
                warn = (f"{fobs_min=} >0.5/(current PTA Tspan): {0.5/(DEF_PTA_DUR*YR)}. "
                        f"This is *incorrect* unless you are using an older PTA data set.")
                log.warning(warn)
            
        self._inner_model_type = inner_model_type  
        self._fobs_min = fobs_min # if not None, ensure all binaries start outside the PTA band
        self._enforce_physical_params = enforce_physical_params # throw error if not physical
        self._require_inner_and_gw_phases = require_inner_and_gw_phases # rISCO < aGW < rchar
        self._outer_time = outer_time        # [s]
        self._num_steps = num_steps
        self._rchar_9 = rchar_9              # [cm]; rchar for a 1e9 Msun BH
        self._alpha_char = alpha_char        # determines mass scaling of rchar
        self._nu_inner = nu_inner            # None for model 1
        self._dadt_rchar = dadt_rchar        # [cm/s]; None for models 0 and 3
        self._inner_time = inner_time        # [s]; None for models 0-2
        self._r_gw_crit_9 = r_gw_crit_9      # units defined by `gw_crit_units`
        self._gw_crit_units = gw_crit_units  # 'rg' or 'pc'
        self._alpha_gw_crit = alpha_gw_crit  # determines mass scaling of r_gw_crit
        self._beta_gw_crit = beta_gw_crit  # determines normed symm mass ratio scaling of r_gw_crit

        self._params_allowed = self.check_params_allowed(sam.mtot, sam.mrat)
        if self._enforce_physical_params:
            if np.any(self._params_allowed==False):   
                err = ("Invalid hardening model! It probably should not be "
                       "used for GW calculations.\nSet enforce_physical_params=False "
                       "to generate this model without raising an exception.")
                log.error(err)
                log.error(f"{self._bad_list=}")
                classvars = {
                    k: v for k, v in vars(self).items() 
                    if not k.startswith('__') and not callable(v)
                }
                log.error(f"Invalid params: {classvars}")
                log.error(f"total # of bad mt,mr combos: "
                          f"{self._params_allowed[self._params_allowed==False].shape}")
                raise ValueError(err)
        else:
            if np.any(self._params_allowed==False):
                warn = ("\n*** This hardening model has invalid parameters! "
                        "It probably should not be used for GW calculations. ***\n"
                        "Set enforce_physical_params=True to "
                        "raise an exception for invalid hardening model parameters.")
                log.warning(warn)
        
        return

    def __str__(self):
        nu_str = f"{self._nu_inner:.2e}" if self._nu_inner is not None else f"dadt_rchar={self._dadt_rchar:.2e}" if self._dadt_rchar is not None else "None"
        msg = (
            f"{super().__str__()} :: "
            f"outer_time/Gyr={self._outer_time/GYR:.2e} num_steps={self._num_steps} "
            f"rchar_9/pc={self._rchar_9/PC:.2e} "
            f"inner_model_type={self._inner_model_type} "
            f"{nu_str} "
        )
        return msg

    def dadt_dedt(self, evo, step, *args, **kwargs):
        raise NotImplementedError()

    def dadt(self, _mtot, _mrat, _redz, _sepa):
        """
        Compute the binary hardening rate and associated evolution quantities.
    
        Inputs are broadcast to a common shape: (N_mtot, N_mrat, N_redshift, N_radii)
    
        Parameters
        ----------
        _mtot : ndarray
            Total binary mass [g].
        _mrat : ndarray
            Mass ratio q = m2/m1 ≤ 1.
        _redz : ndarray
            Cosmological redshift at the start of the inner evolution phase.
        _sepa : ndarray
            Array of binary separations in [cm] at which to calculate the
            hardening rate dadt.

        Returns
        -------
        dadt_vals : ndarray
            Total hardening rate [cm/s] evaluated at each separation (GW + phenom):    
        rgw_crit : ndarray
            GW transition radius [cm]
        redz_char : ndarray
            Redshift at the start of the inner phase (i.e., after `outer_time` delay).
        redz_final : ndarray
            Final redshift at binary coalescence.
    
        Notes
        -----
        The 'inner' hardening is defined differently depending on `inner_model_type`:
        - Model 0: explicit power-law model where ν_inner is specified directly.
        - Model 1: the effective ν_inner is inferred from dadt_rchar and r_gw_crit
        Transition radius between environmental and GW regimes occurs at:
            r_gw_crit = r9 × (M / 1e9 Msun)^(alpha_gw_crit + 1) × (4 * eta)^beta_gw_crit 
        where r9 is specified in either gravitational radii or parsecs.
        Assumes dadt < 0 everywhere; positive values will lead to invalid logs.

        """        

        if np.any(self._params_allowed==False):
            log.warning(f"Found invalid hardening model params!")

        m9 = _mtot / (1.0e9*MSOL)

        m1, m2 = utils.m1m2_from_mtmr(_mtot, _mrat)

        # normalized symmetric mass ratio is 1.0 for equal-mass BHBs
        eta_norm = _mrat / np.square(1 + _mrat) * 4

        # Convert GW critical radius into cm
        if self._gw_crit_units == 'rg':
            r9 = self._r_gw_crit_9 * utils.gravitational_radius(1.0e9*MSOL)
        else:
            r9 = self._r_gw_crit_9 * PC

        # ISCO radius
        risco = utils.rad_isco(m1,m2)

        # warn if any binary separations are < risco
        if np.any(_sepa < risco):
            num_below = np.sum(_sepa < risco)
            log.warning(f"Found {num_below} binary separations below r_ISCO! (_sepa < risco)")
            
        # rchar is always assumed to be in cm, no need for conversion
        rchar = self._rchar_9 * m9**(self._alpha_char+1)

        # transition radius from inner to GW regime
        rgw_crit = r9 * m9**(self._alpha_gw_crit+1) * eta_norm**(self._beta_gw_crit)

        redz_char = utils.redz_after(self._outer_time, redz=_redz, age=None)   # redshift at end of 'outer' phase 

        # mask to identify binaries with an inner hardening phase
        # NOTE: any rgw_crit >= rchar are allowed to persist here, but dadt_phenom=0 for these binaries
        mask_inner = rgw_crit < rchar

        # mask to identify binaries with a GW-dominated phase
        # NOTE: any rgw_crit <= risco are set to risco, 
        # such that rgw_crit and dadt_gw_crit are not evaluated below risco
        mask_isco = rgw_crit > risco

        # set rgw_crit to isco for any rgw_crit<risco
        if np.any(~mask_isco):
            rgw_crit[~mask_isco] = risco[~mask_isco]
            warn="found rgw_crit<=risco. Setting to risco for these binaries with no GW phase."
            log.warning(warn)

        # calculate GW-driven dadt at radius of critical transition to GW regime
        dadt_gw_crit = utils.gw_hardening_rate_dadt(m1, m2, rgw_crit)

        ## GW-driven hardening rate
        dadt_gw_vals = utils.gw_hardening_rate_dadt(m1, m2, _sepa)

        ## initialize inner hardening rate (will remain zero for binaries with no inner phase)
        dadt_phenom_vals = np.zeros_like(dadt_gw_crit)

        if self._inner_model_type == 0:
            # set inner hardening using nu_inner, r_gw_crit_9 (in units of rg or pc), and alpha_gw_crit
            # alpha_gw_crit = 0 corresponds to no mass dependence of r_gw_crit in units of Rg
            # alpha_gw_crit = -1 corresponds to no mass dependence of r_gw_crit in physical units
                
            # "inner" PL hardening rate (zero if rgw_crit >= rchar)
            dadt_phenom_vals[mask_inner] = (
                dadt_gw_crit[mask_inner] * ( _sepa[mask_inner] / rgw_crit[mask_inner] ) ** (1.0-self._nu_inner)
            )
            
        elif self._inner_model_type == 1:
            # set inner hardening using dadt_rchar, r_gw_crit_9 (in units of rg or pc), and alpha_gw_crit
            # naturally avoids superluminal hardening by setting dadt_rchar)

            # "inner" PL and hardening rate
            # multiplied by eta_norm to maintain same nu_inner for a given mtot
            dadt_phenom_rchar = np.zeros_like(dadt_gw_crit)
            dadt_phenom_rchar[mask_inner] = self._dadt_rchar * eta_norm[mask_inner]

            nu_inner = np.nan * np.ones_like(dadt_gw_crit)
            nu_inner[mask_inner] = ( 
                1 + ( np.log10(-dadt_gw_crit[mask_inner]) - np.log10(-dadt_phenom_rchar[mask_inner]) ) / 
                ( np.log10(rchar[mask_inner]) - np.log10(rgw_crit[mask_inner]) ) 
            )
            # note that nu_inner only has mass dependence, not mrat dependence, 
            # by definition since dadt_rchar is multiplied by eta_norm
            dadt_phenom_vals[mask_inner] = (
                dadt_gw_crit[mask_inner] * ( _sepa[mask_inner] / rgw_crit[mask_inner] ) ** (1.0-nu_inner[mask_inner])
            )

        elif self._inner_model_type == 2:
            # set inner hardening using dadt_rchar and nu_inner (lowest priority for testing)
            raise NotImplementedError()

        elif self._inner_model_type == 3:
            # set inner hardening using nu_inner and inner_time (closest analogue to 2PL model)
            raise NotImplementedError()
            
        else:
            raise ValueError(f"{self._inner_model_type=} not defined. valid values are 0-3.")

        dadt_vals = dadt_phenom_vals + dadt_gw_vals

        if self._enforce_physical_params:
            if np.any(self._params_allowed==False):
                err = "Invalid hardening model parameters!"
                log.error(err)
                raise ValueError(err)
            else:
                # additional check on dadt_vals
                if np.any(np.abs(dadt_vals) > _DADT_SPEED_LIMIT):
                    err = ("Hardening model exceeds dadt speed limit despite passing "
                           "`self._params_allowed` check! Something has gone wrong.")
                    log.error(err)
                    raise ValueError(err)
            
        inner_time = -utils.trapz_loglog(-1.0 / dadt_vals, _sepa, axis=-1, cumsum=True)
        inner_time = inner_time[:,:,:,-1]
        redz_final = utils.redz_after(inner_time, redz=redz_char[:,:,:,-1], age=None) # merger redshift 

        return dadt_vals, rgw_crit, redz_char, redz_final

    def check_params_allowed(self, _mtot, _mrat, nu_inner_absmax=4.0):
        """
        Return a 2D boolean array specifying which total mass and mass ratio 
        values are allowed for the current set of hardening model params.

        Parameters
        ----------
        _mtot : array_like
            Total binary mass values [in grams]. Shape (N,).
        _mrat : array_like
            Mass ratio values (m2/m1 <= 1). Shape (M,).
        nu_inner_absmax : float, optional
            Maximum allowed absolute value of the inner PL slope (nu_inner). Default: 4.0.

        Returns
        -------
        modelAllowed : ndarray of bool
            Boolean array of shape (N, M), where True indicates that the
            corresponding (mtot, mrat) combo satisfies all model constraints.
    
        Notes
        -----
        The following conditions are enforced:
        1. Hardening rate 'speed limit' check:
           If the phenomenological hardening rate at rchar (`self._dadt_rchar`) exceeds
           the global speed limit (`_DADT_SPEED_LIMIT`), all models are rejected.
        2. Constraints on critical radius for transition to the GW regime 
           (applied *only if* self._require_inner_and_gw_phases=True): 
           - r_gw_crit must be greater rISCO.
           - r_gw_crit must be less than rchar.
        3. Total hardening rate at rchar:
           The sum of GW and phenomenological hardening rates must not
           exceed `_DADT_SPEED_LIMIT`.
        4. Inner slope (nu_inner) constraints:
           The inferred phenomenological hardening rate at rchar must lie
           within bounds set by ±nu_inner_absmax.
       
        """

        if nu_inner_absmax < 0:
            raise ValueError(f"{nu_inner_absmax=} not allowed. Must be > 0.")

        mt, mr, = np.broadcast_arrays(
            _mtot[:, np.newaxis],
            _mrat[np.newaxis, :]
        )

        self._bad_list = {}

        # CHECK: are model params disallowed for all values of mtot and mrat?
        if self._inner_model_type == 0:
            if np.abs(self._nu_inner) > nu_inner_absmax:
                log.warning("In check_params_allowed(): self._nu_inner > nu_inner_absmax")
                self._bad_list['all_nuin_absmax'] = (mt.size, mt.size/mt.size)
                modelAllowed = np.zeros_like(mt).astype('bool')
                return modelAllowed
            else:
                modelAllowed = np.ones_like(mt).astype('bool')        
        elif self._inner_model_type == 1:
            if np.abs(self._dadt_rchar) >= _DADT_SPEED_LIMIT:
                log.warning("In check_params_allowed(): |self.dadt_rchar| >= _DADT_SPEED_LIMIT")
                self._bad_list['all_dadt_rchar_gt_max'] = (mt.size, mt.size/mt.size)
                modelAllowed = np.zeros_like(mt).astype('bool')
                return modelAllowed
            else:
                modelAllowed = np.ones_like(mt).astype('bool')        
        else:
            raise ValueError("`self._inner_model_type` must be 0 or 1.")
            
        # Normalize total mass to 1e9 solar masses
        m9 = mt / (1.0e9*MSOL)

        # get individual masses
        m1, m2 = utils.m1m2_from_mtmr(mt, mr)

        # Normalized symmetric mass ratio (eta_norm=1 for equal-mass binaries)
        eta_norm = mr / np.square(1 + mr) * 4

        # Convert GW critical radius into cm
        if self._gw_crit_units == 'rg':
            r9 = self._r_gw_crit_9 * utils.gravitational_radius(1.0e9*MSOL)
        else:
            r9 = self._r_gw_crit_9 * PC
                
        # ISCO radius    
        risco = utils.rad_isco(m1,m2)

        #rchar is always assumed to be in cm, no need for conversion
        rchar = self._rchar_9 * m9**(self._alpha_char+1)

        # CHECK: is rchar > rISCO?
        modelAllowed[(rchar <= risco)] = False
        if np.any(modelAllowed == False):
            self._bad_list['rchar_lt_risco'] = (mt[modelAllowed==False].size, 
                                                mt[modelAllowed==False].size/mt.size)
            log.warning("In check_params_allowed(): found rchar <= risco!")

        # CHECK: is rchar > r(fobs_min) for circular binaries?
        if self._fobs_min is not None:
            r_fobsmin = ( NWTG * mt / (self._fobs_min * np.pi) **2 )**(1.0/3)
            if np.any(rchar < r_fobsmin):
                modelAllowed[(rchar < r_fobsmin)] = False
                self._bad_list['rchar_lt_rfobsmin'] = (mt[rchar < r_fobsmin].size, 
                                                       mt[rchar < r_fobsmin].size/mt.size)
                log.warning("In check_params_allowed(): found rchar <= r(fobs_min) for circular binaries!")
        else:
            log.warning("self._fobs_min is None! No check performed to ensure rchar <= r(fobs_min). "
                        "These results probably shouldnt be used for GWB calculations.")
        
        # GW critical radius scaling
        rgw_crit = r9 * m9**(self._alpha_gw_crit+1) * eta_norm**(self._beta_gw_crit)

        # mask to identify binaries with an inner hardening phase
        # NOTE: any rgw_crit >= rchar are allowed to persist here, but dadt_phenom=0 for these binaries
        mask_inner = rgw_crit < rchar
        
        # mask to identify binaries with a GW-dominated phase
        # NOTE: any rgw_crit <= risco are set to risco, 
        # such that rgw_crit and dadt_gw_crit are not evaluated below risco
        mask_isco = rgw_crit > risco

        # flags modelAllowed=False *only if* self._require_inner_and_gw_phases = True
        if self._require_inner_and_gw_phases:
            # CHECK: does model have rcritGW > rISCO for all binaries?
            if np.any(~mask_isco):
                modelAllowed[~mask_isco] = False
                self._bad_list['rgwcrit_lt_risco'] = (mt[~mask_isco].size, 
                                                      mt[~mask_isco].size/mt.size)
            # CHECK: does model have rcritGW < rchar for all binaries?
            if np.any(~mask_inner):            
                modelAllowed[~mask_inner] = False
                self._bad_list['rgwcrit_lt_risco'] = (mt[~mask_inner].size, 
                                                      mt[~mask_inner].size/mt.size)                

        # set rgw_crit to isco for any rgw_crit<risco
        if np.any(~mask_isco):
            rgw_crit[~mask_isco] = risco[~mask_isco]
            warn="found rgw_crit<=risco. Setting to risco for these binaries with no GW phase."
            log.warning(warn)
    
        # calculate dadt_gw_crit and rch_rgw_ratio
        dadt_gw_crit = utils.gw_hardening_rate_dadt(m1, m2, rgw_crit)
        rch_rgw_ratio = rchar / rgw_crit

        # Calculate phenomenological hardning rate at rchar, 
        # setting to zero for any binaries with no inner hardening phase
        dadt_phenom_rchar = np.zeros_like(dadt_gw_crit)
        if self._inner_model_type == 0:
            # calculate dadt_phenom_rchar
            dadt_phenom_rchar[mask_inner] = dadt_gw_crit[mask_inner] * rch_rgw_ratio[mask_inner] ** (1.0-self._nu_inner)    
        elif self._inner_model_type == 1:
            # Scale dadt_phenom_rchar by eta_norm (so derived nu_inner has no mass ratio dependence)
            dadt_phenom_rchar[mask_inner] = self._dadt_rchar * eta_norm[mask_inner]
        else:
            raise NotImplementedError()
        
        # CHECK: is total dadt at rchar less than speed limit?
        dadt_tot_rchar = dadt_phenom_rchar + utils.gw_hardening_rate_dadt(m1, m2, rchar)
        if np.any(np.abs(dadt_tot_rchar) >= _DADT_SPEED_LIMIT):
            log.warning("found total |dadt(rchar)| > _DADT_SPEED_LIMIT")
            modelAllowed[np.abs(dadt_tot_rchar)>=_DADT_SPEED_LIMIT] = False
            self._bad_list['dadt_rchar_gt_max'] = (mt[np.abs(dadt_tot_rchar)>=_DADT_SPEED_LIMIT].size, 
                                                   mt[np.abs(dadt_tot_rchar)>=_DADT_SPEED_LIMIT].size/mt.size)  
        
        # We don't need additional checks if inner_model_type=0 b/c we checked nu_inner globally above
        if self._inner_model_type == 1:
            # Bounds on log10(dadt_rchar) implied by |nu_inner| <= nu_inner_absmax        
            # (1-nu)*lgrdiff + lgdadtgw is a min or max depending if dadtrchar > or < dadt_gw_crit
            min_lgdadtrchar_nuinmax = ( -1.0*np.log10(eta_norm) + 
                                       (1-nu_inner_absmax)*np.log10(rch_rgw_ratio) + 
                                       np.log10(-dadt_gw_crit) )
            max_lgdadtrchar_nuinmax = ( -1.0*np.log10(eta_norm) + 
                                       (1+nu_inner_absmax)*np.log10(rch_rgw_ratio) + 
                                       np.log10(-dadt_gw_crit) )
        
            # CHECK: does model obey criterion: |nu_inner| < nu_inner,max?
            # (ignore the ones with no inner phase for which dadt_phenom_rchar=0)
            modelAllowed[(min_lgdadtrchar_nuinmax > max_lgdadtrchar_nuinmax)&(mask_inner)] = False
            modelAllowed[(np.log10(-dadt_phenom_rchar) < min_lgdadtrchar_nuinmax)&(mask_inner)] = False
            modelAllowed[(np.log10(-dadt_phenom_rchar) > max_lgdadtrchar_nuinmax)&(mask_inner)] = False
            self._bad_list['nuin_gt_absmax'] = (mt[(min_lgdadtrchar_nuinmax > max_lgdadtrchar_nuinmax)|
                                                   ((np.log10(-dadt_phenom_rchar) < min_lgdadtrchar_nuinmax)&
                                                    (mask_inner))|
                                                   ((np.log10(-dadt_phenom_rchar) > max_lgdadtrchar_nuinmax)&
                                                    (mask_inner))])
        
        return modelAllowed

# =================================================================================================
# ====    Utility Classes and Functions    ====
# =================================================================================================


class _Quinlan1996:
    """Hardening rates from stellar scattering parametrized as in [Quinlan1996]_.

    Fits from scattering experiments must be provided as `hparam` and `kparam`.

    """

    @staticmethod
    def dadt(sepa, rho, sigma, hparam):
        """Binary hardening rate from stellar scattering.

        [Sesana2010]_ Eq.8

        Parameters
        ----------
        sepa : (N,) array-like of scalar
            Binary separation in units of [cm].
        rho : (N,) array-like of scalar
            Effective stellar-density at binary separation in units of [g/cm^3].
        sigma : (N,) array-like of scalar
            Stellar velocity-dispersion at binary separation in units of [cm/s].
        hparam : (N,) array-like of scalar
            Binary hardening efficiency parameter "H" (unitless).

        Returns
        -------
        rv : (N,) np.ndarray of scalar
            Binary hardening rate in units of [cm/s].

        """
        rv = - (sepa ** 2) * NWTG * rho * hparam / sigma
        return rv

    @staticmethod
    def dedt(sepa, rho, sigma, hparam, kparam):
        """Binary rate-of-change of eccentricity from stellar scattering.

        [Sesana2010]_ Eq.9

        Parameters
        ----------
        sepa : (N,) array-like of scalar
            Binary separation in units of [cm].
        rho : (N,) array-like of scalar
            Effective stellar-density at binary separation in units of [g/cm^3].
        sigma : (N,) array-like of scalar
            Stellar velocity-dispersion at binary separation in units of [cm/s].
        hparam : (N,) array-like of scalar
            Binary hardening efficiency parameter "H" (unitless).
        kparam : (N,) array-like of scalar
            Binary eccentricity-change efficiency parameter "K" (unitless).

        Returns
        -------
        rv : (N,) np.ndarray of scalar
            Change of eccentricity rate in units of [1/s].

        """
        rv = sepa * NWTG * rho * hparam * kparam / sigma
        return rv

    @staticmethod
    def radius_hardening(msec, sigma):
        """
        [Sesana2010]_ Eq. 10
        """
        rv = NWTG * msec / (4 * sigma**2)
        return rv


class _SHM06:
    """Fits to stellar-scattering hardening rates from [Sesana2006]_, based on the [Quinlan1996]_ formalism.

    Parameters describe the efficiency of hardening as a function of mass-ratio (`mrat`) and separation (`sepa`).

    """

    def __init__(self):
        self._bound_H = [0.0, 40.0]    # See [Sesana2006]_ Fig.3
        self._bound_K = [0.0, 0.4]     # See [Sesana2006]_ Fig.4

        # Get the data filename
        fname = os.path.join(_PATH_DATA, _SCATTERING_DATA_FILENAME)
        if not os.path.isfile(fname):
            err = f"file ({fname}) not does exist!"
            log.error(err)
            raise FileNotFoundError(err)

        # Load Data
        data = json.load(open(fname, 'r'))
        self._data = data['SHM06']
        # 'H' : Hardening Rate
        self._init_h()
        # 'K' : Eccentricity growth
        self._init_k()
        return

    def get_closest(self, table, val_table, val):
        if hasattr(val, "__len__"):
            closest_ind = []
            for val_i in val:
                closest_ind_i = np.absolute(val_table-val_i).argmin()
                closest_ind.append(closest_ind_i)
        else:
            closest_ind = np.absolute(val_table-val).argmin()
        return table[closest_ind]

    def H(self, mrat, sepa_rhard):
        """Hardening rate efficiency parameter.

        Parameters
        ----------
        mrat : (N,) array-like of scalar
            Binary mass-ratio (q = M2/M1 <= 1.0).
        sepa_rhard : (N,) array-like of scalar
            Binary separation in *units of hardening radius (r_h)*.

        Returns
        -------
        hh : (N,) np.ndarray of scalar
            Hardening parameter.

        """
        # closest_H_a0 = self.get_closest(self._H_a0_table, self.h_mass_ratios_table, mrat)
        # closest_H_A = self.get_closest(self._H_A_table, self.h_mass_ratios_table, mrat)
        # closest_H_g = self.get_closest(self._H_g_table, self.h_mass_ratios_table, mrat)
        # xx = sepa_rhard / closest_H_a0
        # hh = closest_H_A * np.power(1.0 + xx, closest_H_g)

        xx = sepa_rhard / self._H_a0(mrat)
        hh = self._H_A(mrat) * np.power(1.0 + xx, self._H_g(mrat))
        hh = np.clip(hh, *self._bound_H)
        return hh

    def K(self, mrat, sepa_rhard, ecc):
        """Eccentricity hardening rate efficiency parameter.

        Parameters
        ----------
        mrat : (N,) array-like of scalar
            Binary mass-ratio (q = M2/M1 <= 1.0).
        sepa_rhard : (N,) array-like of scalar
            Binary separation in *units of hardening radius (r_h)*.
        ecc : (N,) array-like of scalar
            Binary eccentricity.

        Returns
        -------
        kk : (N,) np.ndarray of scalar
            Eccentricity change parameter.

        """
        use_a = (sepa_rhard / self._K_a0(mrat, ecc))
        A = self._K_A(mrat, ecc)
        g = self._K_g(mrat, ecc)
        B = self._K_B(mrat, ecc)

        kk = A * np.power((1 + use_a), g) + B
        kk = np.clip(kk, *self._bound_K)
        return kk

    def _init_k(self):
        """Initialize and store the interpolants for calculating the K parameter.
        """
        data = self._data['K']
        # Get all of the mass ratios (ignore other keys)
        _kq_keys = list(data.keys())
        """ Need to reverse _kq_keys into descending order for later interpolation """
        _kq_keys.reverse()
        kq_keys = []
        for kq in _kq_keys:
            try:
                int(kq)
                kq_keys.append(kq)
            except (TypeError, ValueError):
                pass

        nq = len(kq_keys)
        if nq < 2:
            raise ValueError("Something is wrong... `kq_keys` = '{}'\ndata:\n{}".format(kq_keys, data))
        k_mass_ratios = 1.0/np.array([int(kq) for kq in kq_keys])
        k_eccen = np.array(data[kq_keys[0]]['e'])
        ne = len(k_eccen)
        k_A = np.zeros((ne, nq))
        k_a0 = np.zeros((ne, nq))
        k_g = np.zeros((ne, nq))
        k_B = np.zeros((ne, nq))

        for ii, kq in enumerate(kq_keys):
            _dat = data[kq]
            k_A[:, ii] = _dat['A']
            k_a0[:, ii] = _dat['a0']
            k_g[:, ii] = _dat['g']
            k_B[:, ii] = _dat['B']

        """
            Interpolate using RectBivariateSpline
            the interpolation functions below are assigned
            RectBivariateSpline().ev
            to evaluate the interpolation at individual points,
            allowing q_b and e_b in future calls of the function
            to be in non-ascending order
        """
        self._K_A = RectBivariateSpline(k_mass_ratios, k_eccen, np.array(k_A).T, kx=1, ky=1).ev
        self._K_a0 = RectBivariateSpline(k_mass_ratios, k_eccen, np.array(k_a0).T, kx=1, ky=1).ev
        self._K_g = RectBivariateSpline(k_mass_ratios, k_eccen, np.array(k_g).T, kx=1, ky=1).ev
        self._K_B = RectBivariateSpline(k_mass_ratios, k_eccen, np.array(k_B).T, kx=1, ky=1).ev

        return

    def _init_h(self):
        """Initialize and store the interpolants for calculating the H parameter.
        """
        _dat = self._data['H']
        h_mass_ratios = 1.0/np.array(_dat['q'])
        h_A = np.array(_dat['A'])
        h_a0 = np.array(_dat['a0'])
        h_g = np.array(_dat['g'])

        self._H_A = sp.interpolate.interp1d(h_mass_ratios, h_A, kind='linear', fill_value='extrapolate')
        self._H_a0 = sp.interpolate.interp1d(h_mass_ratios, h_a0, kind='linear', fill_value='extrapolate')
        self._H_g = sp.interpolate.interp1d(h_mass_ratios, h_g, kind='linear', fill_value='extrapolate')

        # self.h_mass_ratios_table = np.logspace(-5,0,1000000)
        # self._H_A_table = self._H_A(self.h_mass_ratios_table)
        # self._H_a0_table = self._H_a0(self.h_mass_ratios_table)
        # self._H_g_table = self._H_g(self.h_mass_ratios_table)
        return


class _Siwek2023:
    r""" Hardening rates from circumbinary disk simulations as in [Siwek2023]_.

        Mass ratios and eccentricities must be provided.

        The lookup tables (in form of a dictionary) are located here:
        data/cbd_torques/siwek+23/ebdot_abdot_tmin3000Pb_tmax10000Pb.pkl
        and contain \dot{e} and \dot{a} as a function of q,e
    """

    def __init__(self):
        """ STORE dadt AND dedt DATA FROM SIWEK+23b """

        """Binary hardening rate from circumbinary disk torques.

        [Siwek2023]_ Table 2

        Parameters
        ----------
        sepa : (N,) array-like of scalar
            Binary separation in units of [cm].

        Returns
        -------
        dadt : (N,) np.ndarray of scalar
            Binary hardening rate in units of [cm/s].

        """
        fp_dadt_dedt_pkl = 'cbd_torques/siwek+23/ebdot_abdot_tmin3000Pb_tmax10000Pb.pkl'
        fp_dadt_dedt_pkl = os.path.join(_PATH_DATA, fp_dadt_dedt_pkl)
        fp_mean_ebdot_abdot = open(fp_dadt_dedt_pkl, 'rb')
        mean_ebdot_abdot = pkl.load(fp_mean_ebdot_abdot)
        all_es = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
        all_qs = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]
        torque_contribution = 'sum_grav_acc'

        mean_abdot_arr = np.zeros((len(all_qs),len(all_es)))
        mean_ebdot_arr = np.zeros((len(all_qs),len(all_es)))
        for i,q in enumerate(all_qs):
            for j,e in enumerate(all_es):
                this_key_ab = 'e=%.2f_q=%.2f_ab_dot_ab_%s' %(e,q,torque_contribution)
                mean_abdot_arr[i][j] = mean_ebdot_abdot[this_key_ab]

        dadt_qe_interp = RectBivariateSpline(np.array(all_qs), np.array(all_es), np.array(mean_abdot_arr), kx = 1, ky = 1)
        self.dadt_interp = dadt_qe_interp

        """Binary eccentricity rate of change from circumbinary disk torques.

        [Siwek2023]_ Table 3

        Parameters
        ----------
        sepa : (N,) array-like of scalar
            Binary separation in units of [cm].

        Returns
        -------
        dedt : (N,) np.ndarray of scalar
            Binary eccentricity rate of change in units of [cm/s].

        """

        fp_dadt_dedt_pkl = 'cbd_torques/siwek+23/ebdot_abdot_tmin3000Pb_tmax10000Pb.pkl'
        fp_dadt_dedt_pkl = os.path.join(_PATH_DATA, fp_dadt_dedt_pkl)
        fp_mean_ebdot_abdot = open(fp_dadt_dedt_pkl, 'rb')
        mean_ebdot_abdot = pkl.load(fp_mean_ebdot_abdot)
        all_es = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
        all_qs = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]
        torque_contribution = 'sum_grav_acc'

        mean_ebdot_arr = np.zeros((len(all_qs),len(all_es)))
        for i,q in enumerate(all_qs):
            for j,e in enumerate(all_es):
                this_key_eb = 'e=%.2f_q=%.2f_eb_dot_%s' %(e,q,torque_contribution)
                mean_ebdot_arr[i][j] = mean_ebdot_abdot[this_key_eb]

        dedt_qe_interp = RectBivariateSpline(np.array(all_qs), np.array(all_es), np.array(mean_ebdot_arr), kx = 1, ky = 1)

        self.dedt_interp = dedt_qe_interp


    def dadt(self, mrat, eccen):
        dadt = self.dadt_interp.ev(mrat, eccen)
        return dadt

    def dedt(self, mrat, eccen):
        dedt = self.dedt_interp.ev(mrat, eccen)
        return dedt


def _radius_stellar_characteristic_dabringhausen_2008(mstar, gamma=1.0):
    """Characteristic stellar radius based on total stellar mass.

    [Chen2017]_ Eq.27 - from [Dabringhausen+2008]
    """
    rchar = 239 * PC * (np.power(2.0, 1.0/(3.0 - gamma)) - 1.0)
    rchar *= np.power(mstar / (1e9*MSOL), 0.596)
    return rchar


def _radius_influence_dehnen(mbh, mstar, gamma=1.0):
    """Characteristic radius of influence based on a Dehnen density profile.

    [Chen2017]_ Eq.25
    """
    rchar = _radius_stellar_characteristic_dabringhausen_2008(mstar, gamma)
    rinfl = np.power(2*mbh/mstar, 1.0/(gamma - 3.0))
    rinfl = rchar / (rinfl - 1.0)
    return rinfl


def _density_at_influence_radius_dehnen(mbh, mstar, gamma=1.0):
    """Density at the characteristic influence radius, based on a Dehnen density profile.
    [Chen2017]_ Eq.26
    """
    # [Chen2017] Eq.27 - from [Dabringhausen+2008]
    rchar = _radius_stellar_characteristic_dabringhausen_2008(mstar, gamma)
    dens = mstar * (3.0 - gamma) / np.power(rchar, 3.0) / (4.0 * np.pi)
    dens *= np.power(2*mbh / mstar, gamma / (gamma - 3.0))
    return dens


def _radius_hard_BBR1980_dehnen(mbh, mstar, gamma=1.0):
    """Characteristic 'hardened' radius from [BBR1980]_, assuming a Dehnen stellar density profile.

    [Kelley2017a]_ paragraph below Eq.8 - from [BBR1980]_
    """
    rbnd = _radius_influence_dehnen(mbh, mstar, gamma=gamma)
    rstar = _radius_stellar_characteristic_dabringhausen_2008(mstar, gamma)
    rhard = rstar * (rbnd/rstar) ** 3
    return rhard


def _radius_loss_cone_BBR1980_dehnen(mbh, mstar, gamma=1.0):
    """Characteristic 'loss-cone' radius from [BBR1980]_, assuming a Dehnen stellar density profile.

    [Kelley2017a]_ Eq.9 - from [BBR1980]_
    """
    mass_of_a_star = 0.6 * MSOL
    rbnd = _radius_influence_dehnen(mbh, mstar, gamma=gamma)
    rstar = _radius_stellar_characteristic_dabringhausen_2008(mstar, gamma)
    rlc = np.power(mass_of_a_star / mbh, 0.25) * np.power(rbnd/rstar, 2.25) * rstar
    return rlc


def allowed_param_range(mtot, mrat, alpha_char, rchar_9, alpha_gw, beta_gw, r9rg, 
                        risco_in_rg=6.0, nu_inner_absmax=4.0):
    """
    Compute allowed parameter ranges for FixedOuterTime_InnerPL_SAM hardening 

    This function evaluates the physically allowed ranges of aGW,9, nu_inner, and dadt(rchar),
    under constraints imposed by:
      - The ISCO radius
      - The characteristic radius rchar
      - A maximum allowed inner slope parameter (nu_inner_absmax)
      - A global hardening rate speed limit (_DADT_SPEED_LIMIT)

    It is meant primarily for exploring the valid ranges for given hardening params,
    and it is not currently part of any GWB calculation workflow. It should not be confused with
    the FixedOuterTime_InnerPL_SAM.check_params_allowed() function, which is called when the 
    FixedOuterTime_InnerPL_SAM class is initialized

    The function modifies `r9rg` in-place by setting invalid values to NaN.

    Parameters
    ----------
    mtot : array_like
        Total binary mass [grams].
    mrat : array_like
        Mass ratio (m2/m1 ≤ 1).
    alpha_char : float
        Power-law index for the scaling of the characteristic radius rchar with mass:
            rchar ∝ mtot^(alpha_char + 1)
    rchar_9 : float
        Characteristic radius (cm) where 'inner' phenomenological hardening regime begins,
        for Mtot=1e9Msun binaries.
    alpha_gw : float
        Power-law index for the scaling of the critical GW transition radius with mass:
            r_gw_crit [cm] ∝ mtot^(alpha_gw + 1) * eta_norm^(beta_gw)
    beta_gw : float
        Power-law index for the scaling of the critical GW transition radius 
        with normed symm mass ratio:
            r_gw_crit [cm] ∝ mtot^(alpha_gw + 1) * eta_norm^(beta_gw)
    r9rg : array_like
        Critical GW transition radius for Mtot=1e9Msun binaries, in units of gravitational radii
        This array is modified in-place: invalid values are set to NaN.
    risco_in_rg : float, optional
        ISCO radius in units of gravitational radius, currently hardcoded in other relevant 
        hardening functions (default: 6.0).
    nu_inner_absmax : float, optional
        Maximum allowed absolute value of the inner hardening PL slope nu_inner (default: 4.0).

    Returns
    -------
    (min_lgr9rg, max_lgr9rg) : tuple of ndarray
        Allowed range of log10(r9rg) from geometric constraints: r_ISCO < r_gw_crit < rchar
    (min_nuin, max_nuin) : tuple of ndarray
        Allowed range of nu_inner        
    (min_lgdadtrchar, max_lgdadtrchar) : tuple of ndarray
        Allowed range of log10(-dadt_rchar) at each r_gw_crit, constrained by:
            - GW hardening rate at r_gw_crit
            - Maximum |nu_inner|
            - Maximum total hardening rate `_DADT_SPEED_LIMIT`.
    (absmin_lgdadtrchar, absmax_lgdadtrchar) : tuple of ndarray
        Absolute allowed bounds on log10(-dadt_rchar) for extremal allowed values of r_gw_crit.

    """

    # Check for valid nu_inner_absmax (valid range is -nu_inner_absmax to +nu_inner_absmax, 
    # unless constrained by 'speed limit')
    if nu_inner_absmax < 0:
        raise ValueError(f"{nu_inner_absmax=} not allowed. Must be > 0.")
        
    # Normalize mass to 1e9 solar masses
    m9 = mtot / (1.0e9*MSOL)    
    
    # Symmetric mass ratio normalization
    eta_norm = mrat / np.square(1 + mrat) * 4    

    #rchar is always assumed to be in cm, no need for conversion
    rchar = rchar_9 * m9**(alpha_char+1)

    # Compute allowed log10(r9rg) bounds from ISCO and rchar constraints
    # (min depends on mtot & alpha_gw, max depends on mtot, alpha_gw, & rchar)
    lg_risco_in_rg = np.log10(risco_in_rg)
    min_lgr9rg = lg_risco_in_rg - alpha_gw * np.log10(m9) - beta_gw * np.log10(eta_norm)
    tmp = np.log10(rchar/utils.gravitational_radius(1.0e9*MSOL))
    max_lgr9rg = tmp - (alpha_gw+1) * np.log10(m9) - beta_gw * np.log10(eta_norm)

    # Invalidate r9rg values outside allowed range (note: modifies r9rg in place)
    if np.any(min_lgr9rg > max_lgr9rg):
        log.warning("Found min_lgr9rg > max_lgr9rg.")

    r9rg[(np.log10(r9rg)<min_lgr9rg)|(np.log10(r9rg)>max_lgr9rg)] = np.nan

    # Obtain physical critical GW transition radii from r9rg, min_lgr9rg, and max_lgr9rg:  
    fac = utils.gravitational_radius(1.0e9*MSOL) * m9**(alpha_gw+1) * eta_norm**beta_gw
    rgw_crit = 10.0**np.log10(r9rg) * fac
    min_rgw_crit = 10.0**min_lgr9rg * fac
    max_rgw_crit = 10.0**max_lgr9rg * fac

    # Component masses
    m1, m2 = utils.m1m2_from_mtmr(mtot, mrat)

    # Calculate dadt at rgw_crit (larger rgw_crit = slower hardening in GW phase)
    lgdadtgwcrit = np.log10(-utils.gw_hardening_rate_dadt(m1, m2, rgw_crit))
    min_lgdadtgwcrit = np.log10(-utils.gw_hardening_rate_dadt(m1, m2, max_rgw_crit))
    max_lgdadtgwcrit = np.log10(-utils.gw_hardening_rate_dadt(m1, m2, min_rgw_crit))
    if np.any(min_lgdadtgwcrit >= max_lgdadtgwcrit):
        log.error('something is wrong. min_lgdadtgwcrit >= max_lgdadtgwcrit.')
        raise ValueError()

    lgrdiff = np.log10(rchar)-np.log10(rgw_crit)
    max_lgrdiff = np.log10(rchar)-np.log10(min_rgw_crit)
    
    # Compute allowed bounds on nu_inner and dadt_rchar
    #(1-vmax)*lgrdiff + lgadotgw is a min or max depending if dadtrchar > or < dadt_gw_crit

    # Allowed dadt_rchar range for given mtot, mrat, rchar, alpha_gw, a & r9rg
    # and allowed nu_inner range 
        
    # max nu_inner corresponds to min log(-dadt(rchar))
    max_nuin = nu_inner_absmax
    min_lgdadtrchar = -1.0*np.log10(eta_norm) + (1-nu_inner_absmax)*lgrdiff + lgdadtgwcrit

    # min nu_inner corresponds to max log(-dadt(rchar))
    max_lgdadtrchar_nuinmax = -1.0*np.log10(eta_norm) + (1+nu_inner_absmax)*lgrdiff + lgdadtgwcrit
    print(f"{max_lgdadtrchar_nuinmax.shape=}, {eta_norm.shape=}")
    if np.any(max_lgdadtrchar_nuinmax > np.log10(_DADT_SPEED_LIMIT*eta_norm)):
        # reducing max dadt_rchar will always increase min_nuin, 
        # so min_nuin will be > -nu_inner_absmax (less negative) by definition
        max_lgdadtrchar = np.minimum(max_lgdadtrchar_nuinmax, np.log10(_DADT_SPEED_LIMIT*eta_norm))
        numerator = np.log10(10.0**max_lgdadtrchar/10.0**lgdadtgwcrit - 1)
        min_nuin = np.maximum(-1.0*nu_inner_absmax, 1 - numerator / lgrdiff)
        print(f"{max_lgdadtrchar.shape=} {min_nuin.shape=}")
    else:
        max_lgdadtrchar = copy(max_lgdadtrchar_nuinmax)
        min_nuin = -1.0*nu_inner_absmax
    
    # Absolute bounds on dadt_rchar for given mtot, mrat, rchar, & alpha_gw 
    # (independent of specific r9rg choice)
    absmin_lgdadtrchar = -1.0*np.log10(eta_norm) + (1-max_nuin)*max_lgrdiff + min_lgdadtgwcrit
    absmax_lgdadtrchar_nuinmax = -1.0*np.log10(eta_norm) + (1+min_nuin)*max_lgrdiff + max_lgdadtgwcrit    
    absmax_lgdadtrchar = np.minimum(absmax_lgdadtrchar_nuinmax, np.log10(_DADT_SPEED_LIMIT))

    # Safety checks
    if np.any(absmin_lgdadtrchar > absmax_lgdadtrchar):
        log.warning("Found absmin_lgdadtrchar > absmax_lgdadtrchar.")
    if np.any(min_lgdadtrchar > max_lgdadtrchar):
        log.warning("Found min_lgdadtrchar > max_lgdadtrchar.")
    if np.any(min_nuin > max_nuin):
        log.error(f"{min_nuin=} > {max_nuin=}")
    if np.any(np.abs(min_nuin) > nu_inner_absmax) or np.any(np.abs(max_nuin) > nu_inner_absmax):
        log.error(f"{min_nuin=} or {max_nuin=} > {nu_inner_absmax}.")
        
    return (
        (min_lgr9rg, max_lgr9rg), 
        (min_nuin, max_nuin),
        (min_lgdadtrchar, max_lgdadtrchar), 
        (absmin_lgdadtrchar, absmax_lgdadtrchar)
    )

