"""Parameter-Space definitions for holodeck libraries."""


import numpy as np
from scipy.interpolate import PchipInterpolator
import holodeck as holo
from holodeck.constants import GYR, PC, MSOL, YR, NG20_PTA_DUR
from holodeck.librarian.lib_tools import _Param_Space, PD_Uniform, PD_Normal, PD_Uniform_Log, PD_MVNormal, PD_2D_Uniform_Variable_Ymin


# Define a new Parameter-Space class by subclassing the base class:
# :py:class:`holodeck.librarian.libaries._Param_Space`.  The names of all parameter-space subclasses
# should typically be prefixed by `PS_` to denote that they are parameter-spaces.
class PS_Test(_Param_Space):
    """Simple Test Parameter Space: SAM with strongly astrophysically-motivated parameters.

    This model uses a double-Schechter GSMF, an Illustris-derived galaxy merger rate, a Kormendy+Ho
    M-MBulge relationship, and a phenomenology binary evolution model.

    """

    # The `DEFAULTS` attribute is a dictionary of default parameter values.  These are automatically
    # copied over to the `params` arguments that are passed into the `_init_sam` and `_init_hard`
    # methods.  Specifying these is strongly recommended to ensure that parameters are set
    # consistently, by setting them explicitly.
    # Notice that each group of parameters is named with a common prefix, e.g. 'hard_' or 'gsmf_'.
    # This is not required, but simply used to more easily organize/identify parameters.
    DEFAULTS = dict(
        hard_time=3.0,  # [Gyr]
        hard_sepa_init=1e4,  # [pc]
        hard_rchar=100.0,  # [pc]
        hard_gamma_inner=-1.0,
        hard_gamma_outer=+2.5,
        # Galaxy stellar-mass Function (``GSMF_Schechter``)
        gsmf_phi0_log10=-2.77,
        gsmf_phiz=-0.6,
        gsmf_mchar0_log10=11.24,
        gsmf_mcharz=0.11,
        gsmf_alpha0=-1.21,
        gsmf_alphaz=-0.03,
        # Galaxy merger rate (``GMR_Illustris``)
        # Parameters are taken directly from [Rodriguez-Gomez2015]_
        gmr_norm0_log10=-2.2287,  # -2.2287 ± 0.0045    A0 [log10(A*Gyr)]
        gmr_normz=+2.4644,  # +2.4644 ± 0.0128    eta
        gmr_malpha0=+0.2241,  # +0.2241 ± 0.0038    alpha0
        gmr_malphaz=-1.1759,  # -1.1759 ± 0.0316    alpha1
        gmr_mdelta0=+0.7668,  # +0.7668 ± 0.0202    delta0
        gmr_mdeltaz=-0.4695,  # -0.4695 ± 0.0440    delta1
        gmr_qgamma0=-1.2595,  # -1.2595 ± 0.0026    beta0
        gmr_qgammaz=+0.0611,  # +0.0611 ± 0.0021    beta1
        gmr_qgammam=-0.0477,  # -0.0477 ± 0.0013    gamma
        # M-MBulge Relationship (``MMBulge_KH2013``)
        # From [KH2013]_
        mmb_mamp=0.49e9,  # 0.49e9 + 0.06 - 0.05  [Msol]
        mmb_plaw=1.17,  # 1.17 ± 0.08
        mmb_scatter_dex=0.28,  # no uncertainties given
    )

    # The initialization method should typically include the below arguments, which are passed
    # directly to the parent/super ``_Param_Space`` constructor.  These arguments could be passed
    # along using ``**kwargs``, but they are included explicitly for clarity and for convenience
    # when examining the function signature.
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None, **kwargs):
        # NOTE: this is where the parameter-space is actually defined:
        parameters = [
            # The names of the parameters passed to the parameter distribution constructors
            # MUST match the variable names expected in the parameter space methods (``_init_sam``
            # and ``_init_hard``).
            PD_Uniform("hard_time", 0.1, 11.0, default=3.0),  # [Gyr]
            # For the "hard_time" and "hard_gamma_inner" parameters, default values are specified
            # explicitly because the fiducial parameters are not the central/average values.  If no
            # ``default`` value was specified, then the central/average value would be used, for
            # example :math:`(11.0 + 0.1)/2 = 5.5` in the case of "hard_time" above.
            PD_Uniform("hard_gamma_inner", -1.5, +0.0, default=-1.0),
            # This specifies a normal distribution with the given mean and standard-deviation.  In
            # this case, no ``default`` value is specified, so the value returned from an input of
            # 0.5 will be used which, for a normal distribution, is by definition the mean (0.49e9
            # in this case).
            PD_Normal("mmb_mamp", 0.49e9, 0.055e9),
        ]
        # Call the parent/super constructor, passing in these parameters to define the domain of
        # the parameter space.
        _Param_Space.__init__(self, parameters, log=log, nsamples=nsamples, sam_shape=sam_shape, seed=seed, **kwargs)
        return

    # Define the function which actually constructs the SAM, using a dictionary of model parameters.
    # This is not intended as an API function, but an internal method used to build the SAM model.
    # The call signature of this function should *not* be changed, and the function must always
    # return a single object: the instance of :py:class:`holodeck.sams.sam.Semi_Analytic_Model`.
    def _init_sam(self, sam_shape, params):

        # Schechter Galaxy Stellar-Mass Function
        gsmf = holo.sams.GSMF_Schechter(
            phi0=params["gsmf_phi0_log10"],
            phiz=params["gsmf_phiz"],
            mchar0_log10=params["gsmf_mchar0_log10"],
            mcharz=params["gsmf_mcharz"],
            alpha0=params["gsmf_alpha0"],
            alphaz=params["gsmf_alphaz"],
        )

        # Illustris Galaxy Merger Rate
        gmr = holo.sams.GMR_Illustris(
            norm0_log10=params["gmr_norm0_log10"],
            normz=params["gmr_normz"],
            malpha0=params["gmr_malpha0"],
            malphaz=params["gmr_malphaz"],
            mdelta0=params["gmr_mdelta0"],
            mdeltaz=params["gmr_mdeltaz"],
            qgamma0=params["gmr_qgamma0"],
            qgammaz=params["gmr_qgammaz"],
            qgammam=params["gmr_qgammam"],
        )

        # Notice that a unit-conversion is being performed here, in the M-Mbulge constructor.  The
        # parameter space is defined such that the normalization is in units of solar-masses, while
        # the M-Mbulge class itself is defined such that the normalization is in units of grams.
        # This is a very easy place to make mistakes, and so any/all units (and particularly unit
        # conversions) should be described carefully in docstrings.
        mmbulge = holo.host_relations.MMBulge_KH2013(
            mamp=params["mmb_mamp"] * MSOL,
            mplaw=params["mmb_plaw"],
            scatter_dex=params["mmb_scatter_dex"],
        )

        sam = holo.sams.Semi_Analytic_Model(
            gsmf=gsmf,
            gmr=gmr,
            mmbulge=mmbulge,
            shape=sam_shape,
            log=self._log,
        )
        return sam

    # Define the function which constructs the hardening model, used by the SAM.
    # This is not intended as an API function, but an internal method used to build the SAM model.
    # The call signature of this function should *not* be changed, and the function must always
    # return a single object: an instance of a subclass of
    # :py:class:`holodeck.hardening._Hardening`.
    def _init_hard(self, sam, params):
        hard = holo.hardening.Fixed_Time_2PL_SAM(
            sam,
            params["hard_time"] * GYR,
            sepa_init=params["hard_sepa_init"] * PC,
            rchar=params["hard_rchar"] * PC,
            gamma_inner=params["hard_gamma_inner"],
            gamma_outer=params["hard_gamma_outer"],
        )
        return hard


class _PS_Astro_Strong(_Param_Space):
    """SAM Model with strongly astrophysically-motivated parameters.

    This model uses a double-Schechter GSMF, an Illustris-derived galaxy merger rate, a Kormendy+Ho
    M-MBulge relationship, and a phenomenology binary evolution model.

    """

    __version__ = "0.3"

    DEFAULTS = dict(
        # Hardening model (phenom 2PL)
        hard_time=3.0,  # [Gyr]
        hard_sepa_init=1e4,  # [pc]
        hard_rchar=10.0,  # [pc]
        hard_gamma_inner=-1.0,
        hard_gamma_outer=+2.5,
        # Galaxy stellar-mass Function (``GSMF_Double_Schechter``)
        # Parameters are based on `double-schechter.ipynb` conversions from [Leja2020]_
        gsmf_log10_phi_one_z0=-2.383,  # - 2.383 ± 0.028
        gsmf_log10_phi_one_z1=-0.264,  # - 0.264 ± 0.072
        gsmf_log10_phi_one_z2=-0.107,  # - 0.107 ± 0.031
        gsmf_log10_phi_two_z0=-2.818,  # - 2.818 ± 0.050
        gsmf_log10_phi_two_z1=-0.368,  # - 0.368 ± 0.070
        gsmf_log10_phi_two_z2=+0.046,  # + 0.046 ± 0.020
        gsmf_log10_mstar_z0=+10.767,  # +10.767 ± 0.026
        gsmf_log10_mstar_z1=+0.124,  # + 0.124 ± 0.045
        gsmf_log10_mstar_z2=-0.033,  # - 0.033 ± 0.015
        gsmf_alpha_one=-0.28,  # - 0.280 ± 0.070
        gsmf_alpha_two=-1.48,  # - 1.480 ± 0.0150
        # Galaxy merger rate (``GMR_Illustris``)
        # Parameters are taken directly from [Rodriguez-Gomez2015]_
        gmr_norm0_log10=-2.2287,  # -2.2287 ± 0.0045    A0 [log10(A*Gyr)]
        gmr_normz=+2.4644,  # +2.4644 ± 0.0128    eta
        gmr_malpha0=+0.2241,  # +0.2241 ± 0.0038    alpha0
        gmr_malphaz=-1.1759,  # -1.1759 ± 0.0316    alpha1
        gmr_mdelta0=+0.7668,  # +0.7668 ± 0.0202    delta0
        gmr_mdeltaz=-0.4695,  # -0.4695 ± 0.0440    delta1
        gmr_qgamma0=-1.2595,  # -1.2595 ± 0.0026    beta0
        gmr_qgammaz=+0.0611,  # +0.0611 ± 0.0021    beta1
        gmr_qgammam=-0.0477,  # -0.0477 ± 0.0013    gamma
        # M-MBulge Relationship (``MMBulge_KH2013``)
        # From [KH2013]_
        mmb_mamp_log10=8.69,  # 8.69±0.05  [log10(M/Msol)]  approx uncertainties!
        mmb_plaw=1.17,  # 1.17 ± 0.08
        mmb_scatter_dex=0.28,  # no uncertainties given
        # bulge fraction
        bf_frac_lo=0.4,
        bf_frac_hi=0.8,
        bf_mstar_crit=11.0,  # [log10(M_star/M_Sol)]
        bf_width_dex=1.0,  # [dex]
    )

    def _init_sam(self, sam_shape, params):
        log10_phi_one = [
            params["gsmf_log10_phi_one_z0"],
            params["gsmf_log10_phi_one_z1"],
            params["gsmf_log10_phi_one_z2"],
        ]
        log10_phi_two = [
            params["gsmf_log10_phi_two_z0"],
            params["gsmf_log10_phi_two_z1"],
            params["gsmf_log10_phi_two_z2"],
        ]
        log10_mstar = [
            params["gsmf_log10_mstar_z0"],
            params["gsmf_log10_mstar_z1"],
            params["gsmf_log10_mstar_z2"],
        ]
        gsmf = holo.sams.GSMF_Double_Schechter(
            log10_phi1=log10_phi_one,
            log10_phi2=log10_phi_two,
            log10_mstar=log10_mstar,
            alpha1=params["gsmf_alpha_one"],
            alpha2=params["gsmf_alpha_two"],
        )

        # Illustris Galaxy Merger Rate
        gmr = holo.sams.GMR_Illustris(
            norm0_log10=params["gmr_norm0_log10"],
            normz=params["gmr_normz"],
            malpha0=params["gmr_malpha0"],
            malphaz=params["gmr_malphaz"],
            mdelta0=params["gmr_mdelta0"],
            mdeltaz=params["gmr_mdeltaz"],
            qgamma0=params["gmr_qgamma0"],
            qgammaz=params["gmr_qgammaz"],
            qgammam=params["gmr_qgammam"],
        )

        # Mbh-MBulge relationship (and bulge-fractions)
        bulge_frac = holo.host_relations.BF_Sigmoid(
            bulge_frac_lo=params["bf_frac_lo"],
            bulge_frac_hi=params["bf_frac_hi"],
            mstar_char_log10=params["bf_mstar_crit"],
            width_dex=params["bf_width_dex"],
        )
        mmbulge = holo.host_relations.MMBulge_KH2013(
            mamp_log10=params["mmb_mamp_log10"],
            mplaw=params["mmb_plaw"],
            scatter_dex=params["mmb_scatter_dex"],
            bulge_frac=bulge_frac,
        )

        sam = holo.sams.Semi_Analytic_Model(
            gsmf=gsmf,
            gmr=gmr,
            mmbulge=mmbulge,
            shape=sam_shape,
            log=self._log,
        )
        return sam

    def _init_hard(self, sam, params):
        hard = holo.hardening.Fixed_Time_2PL_SAM(
            sam,
            params["hard_time"] * GYR,
            sepa_init=params["hard_sepa_init"] * PC,
            rchar=params["hard_rchar"] * PC,
            gamma_inner=params["hard_gamma_inner"],
            gamma_outer=params["hard_gamma_outer"],
        )
        return hard


class PS_Astro_Strong_All(_PS_Astro_Strong):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):
        parameters = [
            # Hardening model (phenom 2PL)
            PD_Uniform("hard_time", 0.1, 11.0, default=3.0),  # [Gyr]
            PD_Uniform("hard_gamma_inner", -2.0, +0.0, default=-1.0),
            PD_Uniform("hard_rchar", 2.0, 20.0, default=10.0),  # [pc]
            # GSMF
            PD_Normal("gsmf_log10_phi_one_z0", -2.383, 0.028),  # - 2.383 ± 0.028
            PD_Normal("gsmf_log10_phi_one_z1", -0.264, 0.072),  # - 0.264 ± 0.072
            PD_Normal("gsmf_log10_phi_one_z2", -0.107, 0.031),  # - 0.107 ± 0.031
            PD_Normal("gsmf_log10_phi_two_z0", -2.818, 0.050),  # - 2.818 ± 0.050
            PD_Normal("gsmf_log10_phi_two_z1", -0.368, 0.070),  # - 0.368 ± 0.070
            PD_Normal("gsmf_log10_phi_two_z2", +0.046, 0.020),  # + 0.046 ± 0.020
            PD_Normal("gsmf_log10_mstar_z0", +10.767, 0.026),  # +10.767 ± 0.026
            PD_Normal("gsmf_log10_mstar_z1", +0.124, 0.045),  # + 0.124 ± 0.045
            PD_Normal("gsmf_log10_mstar_z2", -0.033, 0.015),  # - 0.033 ± 0.015
            PD_Normal("gsmf_alpha_one", -0.28, 0.070),  # - 0.280 ± 0.070
            PD_Normal("gsmf_alpha_two", -1.48, 0.0150),  # - 1.480 ± 0.0150
            # GMR
            PD_Normal("gmr_norm0_log10", -2.2287, 0.0045),  # -2.2287 ± 0.0045    A0 [log10(A*Gyr)]
            PD_Normal("gmr_normz", +2.4644, 0.0128),  # +2.4644 ± 0.0128    eta
            PD_Normal("gmr_malpha0", +0.2241, 0.0038),  # +0.2241 ± 0.0038    alpha0
            PD_Normal("gmr_malphaz", -1.1759, 0.0316),  # -1.1759 ± 0.0316    alpha1
            PD_Normal("gmr_mdelta0", +0.7668, 0.0202),  # +0.7668 ± 0.0202    delta0
            PD_Normal("gmr_mdeltaz", -0.4695, 0.0440),  # -0.4695 ± 0.0440    delta1
            PD_Normal("gmr_qgamma0", -1.2595, 0.0026),  # -1.2595 ± 0.0026    beta0
            PD_Normal("gmr_qgammaz", +0.0611, 0.0021),  # +0.0611 ± 0.0021    beta1
            PD_Normal("gmr_qgammam", -0.0477, 0.0013),  # -0.0477 ± 0.0013    gamma
            # MMBulge
            # From [KH2013]_
            PD_Normal("mmb_mamp_log10", 8.69, 0.05),  # 8.69 ± 0.05  [log10(M/Msol)]
            PD_Normal("mmb_plaw", 1.17, 0.08),  # 1.17 ± 0.08
            # Extra
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),  # no uncertainties given
            PD_Uniform("bf_frac_lo", 0.1, 0.4),
            PD_Uniform("bf_frac_hi", 0.6, 1.0),
            PD_Uniform("bf_width_dex", 0.5, 1.5),  # [dex]
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return


class PS_Astro_Strong_Hard(_PS_Astro_Strong):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):
        parameters = [
            # Hardening model (phenom 2PL)
            PD_Uniform("hard_time", 0.1, 11.0, default=3.0),  # [Gyr]
            PD_Uniform("hard_gamma_inner", -2.0, +0.0, default=-1.0),
            PD_Uniform("hard_rchar", 2.0, 20.0, default=10.0),  # [pc]
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return


class PS_Astro_Strong_Hard_All(_PS_Astro_Strong):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):
        parameters = [
            # Hardening model (phenom 2PL)
            PD_Uniform("hard_time", 0.1, 11.0, default=3.0),  # [Gyr]
            PD_Uniform("hard_gamma_inner", -2.0, +0.0, default=-1.0),
            PD_Uniform("hard_rchar", 2.0, 20.0, default=10.0),  # [pc]
            PD_Uniform_Log("hard_sepa_init", 1e3, 1e4, default=1e4),  # [pc]
            PD_Uniform("hard_gamma_outer", 0.0, +2.5, default=0.0),
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return


class PS_Astro_Strong_GSMF(_PS_Astro_Strong):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):
        parameters = [
            # GSMF
            PD_Normal("gsmf_log10_phi_one_z0", -2.383, 0.028),  # - 2.383 ± 0.028
            PD_Normal("gsmf_log10_phi_one_z1", -0.264, 0.072),  # - 0.264 ± 0.072
            PD_Normal("gsmf_log10_phi_one_z2", -0.107, 0.031),  # - 0.107 ± 0.031
            PD_Normal("gsmf_log10_phi_two_z0", -2.818, 0.050),  # - 2.818 ± 0.050
            PD_Normal("gsmf_log10_phi_two_z1", -0.368, 0.070),  # - 0.368 ± 0.070
            PD_Normal("gsmf_log10_phi_two_z2", +0.046, 0.020),  # + 0.046 ± 0.020
            PD_Normal("gsmf_log10_mstar_z0", +10.767, 0.026),  # +10.767 ± 0.026
            PD_Normal("gsmf_log10_mstar_z1", +0.124, 0.045),  # + 0.124 ± 0.045
            PD_Normal("gsmf_log10_mstar_z2", -0.033, 0.015),  # - 0.033 ± 0.015
            PD_Normal("gsmf_alpha_one", -0.28, 0.070),  # - 0.280 ± 0.070
            PD_Normal("gsmf_alpha_two", -1.48, 0.0150),  # - 1.480 ± 0.0150
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return


# --- GSMF Covariance Data (derived from Leja+2020 as seen in notebooks/dev/covariant-double-schecter.ipynb) ---
# Perhaps this should be moved to the data directory?
GSMF_COV_NAMES = [
    "gsmf_log10_phi_one_z0",
    "gsmf_log10_phi_one_z1",
    "gsmf_log10_phi_one_z2",
    "gsmf_log10_phi_two_z0",
    "gsmf_log10_phi_two_z1",
    "gsmf_log10_phi_two_z2",
    "gsmf_log10_mstar_z0",
    "gsmf_log10_mstar_z1",
    "gsmf_log10_mstar_z2",
    "gsmf_alpha_one",
    "gsmf_alpha_two",
]
GSMF_COV_MEANS = [
    -2.38605866,
    -0.25897199,
    -0.10951613,
    -2.82070514,
    -0.36816392,
    0.04568619,
    10.76498848,
    0.12976555,
    -0.03443286,
    -0.27756761,
    -1.47916569,
]
# ruff: disable[E501]
GSMF_COV_MATRIX = [
    [
        9.97362541e-04,
        -1.75952495e-03,
        6.64667123e-04,
        -1.22588632e-04,
        -1.38383795e-04,
        6.72750271e-05,
        -3.75077937e-04,
        6.82393902e-04,
        -2.27547904e-04,
        -1.74718494e-04,
        -1.22584103e-04,
    ],
    [
        -1.75952495e-03,
        3.86310686e-03,
        -1.54843880e-03,
        2.76580123e-04,
        3.38194509e-04,
        -1.62399202e-04,
        5.36023989e-04,
        -1.46778730e-03,
        5.52098977e-04,
        8.21823185e-04,
        1.88617607e-04,
    ],
    [
        6.64667123e-04,
        -1.54843880e-03,
        7.17015559e-04,
        -1.53369714e-04,
        -1.22257443e-04,
        7.12455172e-05,
        -1.27727417e-04,
        4.70667715e-04,
        -1.99297686e-04,
        -3.96605202e-04,
        -9.11970213e-05,
    ],
    [
        -1.22588632e-04,
        2.76580123e-04,
        -1.53369714e-04,
        1.30829541e-03,
        -1.78028307e-04,
        -1.94597386e-05,
        -4.73316265e-04,
        2.89730040e-05,
        2.48570545e-05,
        2.19588739e-03,
        5.31183997e-04,
    ],
    [
        -1.38383795e-04,
        3.38194509e-04,
        -1.22257443e-04,
        -1.78028307e-04,
        4.57300656e-04,
        -1.70579413e-04,
        2.30730634e-04,
        -5.33099365e-04,
        1.94166589e-04,
        1.12878278e-04,
        7.91474258e-06,
    ],
    [
        6.72750271e-05,
        -1.62399202e-04,
        7.12455172e-05,
        -1.94597386e-05,
        -1.70579413e-04,
        7.46084434e-05,
        -5.32932948e-05,
        2.01144553e-04,
        -8.02847917e-05,
        -1.86917626e-04,
        -3.93673897e-05,
    ],
    [
        -3.75077937e-04,
        5.36023989e-04,
        -1.27727417e-04,
        -4.73316265e-04,
        2.30730634e-04,
        -5.32932948e-05,
        5.32167282e-04,
        -5.89018509e-04,
        1.76566274e-04,
        -7.98939131e-04,
        -1.24156129e-04,
    ],
    [
        6.82393902e-04,
        -1.46778730e-03,
        4.70667715e-04,
        2.89730040e-05,
        -5.33099365e-04,
        2.01144553e-04,
        -5.89018509e-04,
        1.36062137e-03,
        -4.76115334e-04,
        -4.36423012e-04,
        -9.24872624e-05,
    ],
    [
        -2.27547904e-04,
        5.52098977e-04,
        -1.99297686e-04,
        2.48570545e-05,
        1.94166589e-04,
        -8.02847917e-05,
        1.76566274e-04,
        -4.76115334e-04,
        1.84634729e-04,
        2.22527764e-04,
        4.31135674e-05,
    ],
    [
        -1.74718494e-04,
        8.21823185e-04,
        -3.96605202e-04,
        2.19588739e-03,
        1.12878278e-04,
        -1.86917626e-04,
        -7.98939131e-04,
        -4.36423012e-04,
        2.22527764e-04,
        4.57272842e-03,
        9.05757285e-04,
    ],
    [
        -1.22584103e-04,
        1.88617607e-04,
        -9.11970213e-05,
        5.31183997e-04,
        7.91474258e-06,
        -3.93673897e-05,
        -1.24156129e-04,
        -9.24872624e-05,
        4.31135674e-05,
        9.05757285e-04,
        2.46586887e-04,
    ],
]
# ruff: enable[E501]


class PS_Astro_Strong_Covariant_GSMF(_PS_Astro_Strong):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):
        parameters = [
            PD_MVNormal(GSMF_COV_NAMES, GSMF_COV_MEANS, np.array(GSMF_COV_MATRIX)),
        ]

        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return


class PS_Astro_Strong_GMR(_PS_Astro_Strong):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):
        parameters = [
            # GMR
            PD_Normal("gmr_norm0_log10", -2.2287, 0.0045),  # -2.2287 ± 0.0045    A0 [log10(A*Gyr)]
            PD_Normal("gmr_normz", +2.4644, 0.0128),  # +2.4644 ± 0.0128    eta
            PD_Normal("gmr_malpha0", +0.2241, 0.0038),  # +0.2241 ± 0.0038    alpha0
            PD_Normal("gmr_malphaz", -1.1759, 0.0316),  # -1.1759 ± 0.0316    alpha1
            PD_Normal("gmr_mdelta0", +0.7668, 0.0202),  # +0.7668 ± 0.0202    delta0
            PD_Normal("gmr_mdeltaz", -0.4695, 0.0440),  # -0.4695 ± 0.0440    delta1
            PD_Normal("gmr_qgamma0", -1.2595, 0.0026),  # -1.2595 ± 0.0026    beta0
            PD_Normal("gmr_qgammaz", +0.0611, 0.0021),  # +0.0611 ± 0.0021    beta1
            PD_Normal("gmr_qgammam", -0.0477, 0.0013),  # -0.0477 ± 0.0013    gamma
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return


class PS_Astro_Strong_MMBulge_BFrac(_PS_Astro_Strong):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):
        parameters = [
            # MMbulge - from [KH2013]_
            PD_Normal("mmb_mamp_log10", 8.69, 0.05),  # 8.69 ± 0.05  [log10(M/Msol)]
            PD_Normal("mmb_plaw", 1.17, 0.08),  # 1.17 ± 0.08
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),  # no uncertainties given
            PD_Uniform("bf_frac_lo", 0.1, 0.4),
            PD_Uniform("bf_frac_hi", 0.6, 1.0),
            PD_Uniform("bf_width_dex", 0.5, 1.5),  # [dex]
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return


class PS_Astro_Strong_MMBulge(_PS_Astro_Strong):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):
        parameters = [
            # MMbulge - from [KH2013]_
            PD_Normal("mmb_mamp_log10", 8.69, 0.05),  # 8.69 ± 0.05  [log10(M/Msol)]
            PD_Normal("mmb_plaw", 1.17, 0.08),  # 1.17 ± 0.08
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),  # no uncertainties given
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return


class PS_Test_Astro_Strong_Covariant_MMBulge(_PS_Astro_Strong):
    """
    Test Parameter Space derived from PS_Astro_Strong, demonstrating a
    Multivariate Normal distribution for MMBulge parameters.

    - mmb_mamp_log10 and mmb_plaw are strongly coupled (rho=0.9).
    - mmb_scatter_dex remains independent.
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # --- 1. Define the parameters using a mix of univariate and multivariate distributions ---
        parameters = [
            # 1. Multivariate Distribution: mmb_mamp_log10 and mmb_plaw
            PD_MVNormal(
                names=("mmb_mamp_log10", "mmb_plaw"),
                means=[8.69, 1.17],
                cov=[
                    [0.0025, 0.0036],  # Variance for mamp (0.05^2), Covariance with plaw (0.9*0.05*0.08)
                    [0.0036, 0.0064],  # Covariance with mamp, Variance for plaw (0.08^2)
                ],
            ),
            # 2. Univariate Distribution: mmb_scatter_dex (Independent)
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),
        ]

        # --- 2. Initialize the base class (_Param_Space) ---
        # The base class handles flattening the names and sampling 3 dimensions in total.
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return


class PS_Astro_Strong_Covariant_All(_PS_Astro_Strong):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):
        parameters = [
            # Hardening model (phenom 2PL) ## Kayhan thinks this should be updated to Laura's hardening method
            PD_Uniform("hard_time", 0.1, 11.0, default=3.0),  # [Gyr]
            PD_Uniform("hard_gamma_inner", -2.0, +0.0, default=-1.0),
            PD_Uniform("hard_rchar", 2.0, 20.0, default=10.0),  # [pc]
            # GSMF
            PD_MVNormal(GSMF_COV_NAMES, GSMF_COV_MEANS, np.array(GSMF_COV_MATRIX)),
            # GMR ## This could become covariant, but Kayhan will have to look harder at the papers
            PD_Normal("gmr_norm0_log10", -2.2287, 0.0045),  # -2.2287 ± 0.0045    A0 [log10(A*Gyr)]
            PD_Normal("gmr_normz", +2.4644, 0.0128),  # +2.4644 ± 0.0128    eta
            PD_Normal("gmr_malpha0", +0.2241, 0.0038),  # +0.2241 ± 0.0038    alpha0
            PD_Normal("gmr_malphaz", -1.1759, 0.0316),  # -1.1759 ± 0.0316    alpha1
            PD_Normal("gmr_mdelta0", +0.7668, 0.0202),  # +0.7668 ± 0.0202    delta0
            PD_Normal("gmr_mdeltaz", -0.4695, 0.0440),  # -0.4695 ± 0.0440    delta1
            PD_Normal("gmr_qgamma0", -1.2595, 0.0026),  # -1.2595 ± 0.0026    beta0
            PD_Normal("gmr_qgammaz", +0.0611, 0.0021),  # +0.0611 ± 0.0021    beta1
            PD_Normal("gmr_qgammam", -0.0477, 0.0013),  # -0.0477 ± 0.0013    gamma
            # MMBulge
            # From [KH2013]_
            PD_Normal("mmb_mamp_log10", 8.69, 0.05),  # 8.69 ± 0.05  [log10(M/Msol)]
            PD_Normal("mmb_plaw", 1.17, 0.08),  # 1.17 ± 0.08
            # Extra
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),  # no uncertainties given
            PD_Uniform("bf_frac_lo", 0.1, 0.4),
            PD_Uniform("bf_frac_hi", 0.6, 1.0),
            PD_Uniform("bf_width_dex", 0.5, 1.5),  # [dex]
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return


###############################################################################
### "Classic Plus" param spaces use classic NG15 methods but with one new model
### (thus far, only classic NG15 + new hardening param spaces are defined)
###############################################################################

class _PS_ClassicPlusBIO_NoLims(_Param_Space):
    """Base class for classic phenom param space but with FixedOuterTime_InnerPL_SAM hardening.

     Does NOT exclude unphysical hardening params (as defined in Blecha (2026) 'inside-out' model). 
     Note that the default rchar_9 is set to 0.1 pc, which differs from the default of 1pc in Blecha (2026).
    """

    DEFAULTS = dict(
        hard_outer_time=1.0,          # [Gyr]
        hard_r_gw_crit_9_log10=2.5,     # [log10(Rg)]
        hard_nu_inner=0.0,       
        hard_rchar_9=0.1,             # [pc]
        hard_alpha_gw_crit=-0.25,
        hard_beta_gw_crit=0.25,
        hard_alpha_char=-2.0/3.0,

        # Parameters are based on `sam-parameters.ipynb` fit to [Tomczak+2014]
        gsmf_phi0_log10=-2.77,
        gsmf_phiz=-0.6,
        gsmf_mchar0_log10=11.24,
        gsmf_mcharz=0.11,
        gsmf_alpha0=-1.21,
        gsmf_alphaz=-0.03,

        gpf_frac_norm_allq=0.025,
        gpf_malpha=0.0,
        gpf_qgamma=0.0,
        gpf_zbeta=1.0,
        gpf_max_frac=1.0,

        gmt_norm=0.5,           # [Gyr]
        gmt_malpha=0.0,
        gmt_qgamma=-1.0,        # Boylan-Kolchin+2008
        gmt_zbeta=-0.5,

        mmb_mamp_log10=8.69,
        mmb_plaw=1.10,          # average MM2013 and KH2013
        mmb_scatter_dex=0.3,
    )

    def _init_sam(self, sam_shape, params):
        gsmf = holo.sams.GSMF_Schechter(
            phi0=params['gsmf_phi0_log10'],
            phiz=params['gsmf_phiz'],
            mchar0_log10=params['gsmf_mchar0_log10'],
            mcharz=params['gsmf_mcharz'],
            alpha0=params['gsmf_alpha0'],
            alphaz=params['gsmf_alphaz'],
        )
        gpf = holo.sams.GPF_Power_Law(
            frac_norm_allq=params['gpf_frac_norm_allq'],
            malpha=params['gpf_malpha'],
            qgamma=params['gpf_qgamma'],
            zbeta=params['gpf_zbeta'],
            max_frac=params['gpf_max_frac'],
        )
        gmt = holo.sams.GMT_Power_Law(
            time_norm=params['gmt_norm']*GYR,
            malpha=params['gmt_malpha'],
            qgamma=params['gmt_qgamma'],
            zbeta=params['gmt_zbeta'],
        )
        mmbulge = holo.host_relations.MMBulge_KH2013(
            mamp_log10=params['mmb_mamp_log10'],
            mplaw=params['mmb_plaw'],
            scatter_dex=params['mmb_scatter_dex'],
        )

        sam = holo.sams.Semi_Analytic_Model(
            gsmf=gsmf, gpf=gpf, gmt=gmt, mmbulge=mmbulge,
            shape=sam_shape,
        )
        return sam

    def _init_hard(self, sam, params):
        hard = holo.hardening.FixedOuterTime_InnerPL_SAM(
            sam,
            outer_time=params['hard_outer_time']*GYR,
            r_gw_crit_9=np.power(10.0, params['hard_r_gw_crit_9_log10']),
            nu_inner=params['hard_nu_inner'],
            rchar_9=params['hard_rchar_9']*PC,
            alpha_gw_crit=params['hard_alpha_gw_crit'],
            beta_gw_crit=params['hard_beta_gw_crit'],
            alpha_char=params['hard_alpha_char'],
            enforce_physical_params=False,
        )
        return hard

class PS_ClassicPlusBIO_Hard_NoLims_Uniform(_PS_ClassicPlusBIO_NoLims):
    """Classic 6D phenom, uniform param space used in 15yr but with FixedOuterTime_InnerPL_SAM hardening

    Varies hardening params r_gw_crit_9 and nu_inner. Uses base class _PS_ClassicPlusBIO_NoLims 
    that does NOT exclude unphysical hardening params (as defined in Blecha (2026)).
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):
        parameters = [
            PD_Uniform("gsmf_phi0_log10", -3.5, -1.5),
            PD_Uniform("gsmf_mchar0_log10", 10.5, 12.5),   # [log10(Msol)]
            PD_Uniform("mmb_mamp_log10", +7.6, +9.0),      # [log10(Msol)]
            PD_Uniform("mmb_scatter_dex", +0.0, +0.9),
            PD_Uniform("hard_r_gw_crit_9_log10", 0.778, 4.0),   # [Rg] (lower bound 0.778 is rISCO=6Rg)
            PD_Uniform("hard_nu_inner", -4.0, +4.0),
        ]

        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return

class _PS_ClassicPlusBIO_WithLims(_Param_Space):
    """Base class for classic phenom param space but with FixedOuterTime_InnerPL_SAM hardening.

     Excludes unphysical hardening params as defined in Blecha (2026) 'inside-out' hardening model. 
     Note that the default rchar_9 is set to 0.1 pc, which differs from the default of 1pc in Blecha (2026).
    """

    DEFAULTS = dict(
        hard_outer_time=1.0,          # [Gyr]
        hard_r_gw_crit_9_log10=2.5,     # [log10(Rg)]
        hard_nu_inner=0.0,       
        hard_rchar_9=0.1,             # [pc] 
        hard_alpha_gw_crit=-0.25,
        hard_beta_gw_crit=0.25,
        hard_alpha_char=-2.0/3.0,

        # Parameters are based on `sam-parameters.ipynb` fit to [Tomczak+2014]
        gsmf_phi0_log10=-2.77,
        gsmf_phiz=-0.6,
        gsmf_mchar0_log10=11.24,
        gsmf_mcharz=0.11,
        gsmf_alpha0=-1.21,
        gsmf_alphaz=-0.03,

        gpf_frac_norm_allq=0.025,
        gpf_malpha=0.0,
        gpf_qgamma=0.0,
        gpf_zbeta=1.0,
        gpf_max_frac=1.0,

        gmt_norm=0.5,           # [Gyr]
        gmt_malpha=0.0,
        gmt_qgamma=-1.0,        # Boylan-Kolchin+2008
        gmt_zbeta=-0.5,

        mmb_mamp_log10=8.69,
        mmb_plaw=1.10,          # average MM2013 and KH2013
        mmb_scatter_dex=0.3,
    )

    def _init_sam(self, sam_shape, params):
        gsmf = holo.sams.GSMF_Schechter(
            phi0=params['gsmf_phi0_log10'],
            phiz=params['gsmf_phiz'],
            mchar0_log10=params['gsmf_mchar0_log10'],
            mcharz=params['gsmf_mcharz'],
            alpha0=params['gsmf_alpha0'],
            alphaz=params['gsmf_alphaz'],
        )
        gpf = holo.sams.GPF_Power_Law(
            frac_norm_allq=params['gpf_frac_norm_allq'],
            malpha=params['gpf_malpha'],
            qgamma=params['gpf_qgamma'],
            zbeta=params['gpf_zbeta'],
            max_frac=params['gpf_max_frac'],
        )
        gmt = holo.sams.GMT_Power_Law(
            time_norm=params['gmt_norm']*GYR,
            malpha=params['gmt_malpha'],
            qgamma=params['gmt_qgamma'],
            zbeta=params['gmt_zbeta'],
        )
        mmbulge = holo.host_relations.MMBulge_KH2013(
            mamp_log10=params['mmb_mamp_log10'],
            mplaw=params['mmb_plaw'],
            scatter_dex=params['mmb_scatter_dex'],
        )

        sam = holo.sams.Semi_Analytic_Model(
            gsmf=gsmf, gpf=gpf, gmt=gmt, mmbulge=mmbulge,
            shape=sam_shape,
        )
        return sam

    def _init_hard(self, sam, params):
        hard = holo.hardening.FixedOuterTime_InnerPL_SAM(
            sam,
            outer_time=params['hard_outer_time']*GYR,
            r_gw_crit_9=np.power(10.0, params['hard_r_gw_crit_9_log10']),
            nu_inner=params['hard_nu_inner'],
            rchar_9=params['hard_rchar_9']*PC,
            alpha_gw_crit=params['hard_alpha_gw_crit'],
            beta_gw_crit=params['hard_beta_gw_crit'],
            alpha_char=params['hard_alpha_char'],
            enforce_physical_params=True,
        )
        return hard

    
class PS_ClassicPlusBIO_Hard_Uniform(_PS_ClassicPlusBIO_WithLims):
    """Classic 6D phenom, uniform param space used in 15yr but with FixedOuterTime_InnerPL_SAM hardening

    Varies hardening params r_gw_crit_9 and nu_inner. Uses base class _PS_ClassicPlus_NewHard_WithLims 
    that excludes unphysical hardening params (as defined in Blecha (2026)). 
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: these values should match the ranges and shapes used in the SAM!
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')

        parameters = [
            PD_Uniform("gsmf_phi0_log10", -3.5, -1.5),
            PD_Uniform("gsmf_mchar0_log10", 10.5, 12.5),   # [log10(Msol)]
            PD_Uniform("mmb_mamp_log10", +7.6, +9.0),      # [log10(Msol)]
            PD_Uniform("mmb_scatter_dex", +0.0, +0.9),
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (lower bound 0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims)
        ]
        
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )

        return


class PS_ClassicPlusBIO_HardTauOut3_Uniform(_PS_ClassicPlusBIO_WithLims):
    """Classic 6D phenom, uniform param space used in 15yr but with FixedOuterTime_InnerPL_SAM hardening

    Varies hardening params r_gw_crit_9 and nu_inner. Uses base class _PS_ClassicPlus_NewHard_WithLims 
    that excludes unphysical hardening params (as defined in Blecha (2026)). Uses tau_out=3 Gyr 
    instead of default tau_out=1 Gyr.
    """

    DEFAULTS = dict(_PS_ClassicPlusBIO_WithLims.DEFAULTS)
    DEFAULTS["hard_outer_time"] = 3.0       # [Gyr]
    
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: these values should match the ranges and shapes used in the SAM!
        self.mtot_for_nuin_lims =  holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')

        parameters = [
            PD_Uniform("gsmf_phi0_log10", -3.5, -1.5),
            PD_Uniform("gsmf_mchar0_log10", 10.5, 12.5),   # [log10(Msol)]
            PD_Uniform("mmb_mamp_log10", +7.6, +9.0),      # [log10(Msol)]
            PD_Uniform("mmb_scatter_dex", +0.0, +0.9),
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (lower bound 0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims)
        ]
        
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )

        return

    
class PS_ClassicPlusBIO_Hard3Par_Uniform(_PS_ClassicPlusBIO_WithLims):
    """7D variant of Classic 6D phenom, uniform 15yr param space with FixedOuterTime_InnerPL_SAM hardening

    Varies hardening params r_gw_crit_9, nu_inner, and outer_time. Uses base class 
    _PS_ClassicPlus_NewHard_WithLims that excludes unphysical hardening params 
    (as defined in Blecha (2026)).
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: these values should match the ranges and shapes used in the SAM!
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')

        parameters = [
            PD_Uniform("gsmf_phi0_log10", -3.5, -1.5),
            PD_Uniform("gsmf_mchar0_log10", 10.5, 12.5),   # [log10(Msol)]
            PD_Uniform("mmb_mamp_log10", +7.6, +9.0),      # [log10(Msol)]
            PD_Uniform("mmb_scatter_dex", +0.0, +0.9),
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (lower bound 0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
            PD_Uniform("hard_outer_time", 0.1, 10.0),
        ]

        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return    





class PS_ClassicPlusBIO_Astro_Extended(_PS_ClassicPlusBIO_WithLims):
    """Classic 12D phenom 15yr param space with astro-informed priors & FixedOuterTime_InnerPL_SAM hardening.

    Varies hardening params r_gw_crit_9 and nu_inner. Uses base class _PS_ClassicPlusBIO_WithLims
    that excludes unphysical hardening params (as defined in Blecha (2026)).
    """
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: these values should match the ranges and shapes used in the SAM!
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')

        parameters = [
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (lower bound 0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
            # from `sam-parameters.ipynb` fits to [Tomczak+2014] with 4x stdev values
            PD_Normal("gsmf_phi0_log10", -2.56, 0.4),
            PD_Normal("gsmf_mchar0_log10", 10.9, 0.4),   # [log10(Msol)]
            PD_Normal("gsmf_alpha0", -1.2, 0.2),

            PD_Normal("gpf_zbeta", +0.8, 0.4),
            PD_Normal("gpf_qgamma", +0.5, 0.3),

            PD_Uniform("gmt_norm", 0.2, 5.0),    # [Gyr]
            PD_Uniform("gmt_zbeta", -2.0, +0.0),

            PD_Normal("mmb_mamp_log10", +8.6, 0.2),   # [log10(Msol)]
            PD_Normal("mmb_plaw", +1.2, 0.2),
            PD_Normal("mmb_scatter_dex", +0.32, 0.15),
        ]
        super().__init__(
            parameters,
            log=log, nsamples=nsamples, sam_shape=sam_shape, seed=seed,
        )

class PS_ClassicPlusBIO_Hard3Par_Astro_Extended(_PS_ClassicPlusBIO_WithLims):
    """Classic 12D phenom 15yr param space with astro-informed priors & FixedOuterTime_InnerPL_SAM hardening.

    Varies hardening params outer_time, r_gw_crit_9 and nu_inner. Uses base class _PS_ClassicPlusBIO_WithLims
    that excludes unphysical hardening params (as defined in Blecha (2026)).
    """
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: these values should match the ranges and shapes used in the SAM!
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')

        parameters = [
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (lower bound 0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
            PD_Uniform("hard_outer_time", 0.1, 10.0),
            # from `sam-parameters.ipynb` fits to [Tomczak+2014] with 4x stdev values
            PD_Normal("gsmf_phi0_log10", -2.56, 0.4),
            PD_Normal("gsmf_mchar0_log10", 10.9, 0.4),   # [log10(Msol)]
            PD_Normal("gsmf_alpha0", -1.2, 0.2),

            PD_Normal("gpf_zbeta", +0.8, 0.4),
            PD_Normal("gpf_qgamma", +0.5, 0.3),

            PD_Uniform("gmt_norm", 0.2, 5.0),    # [Gyr]
            PD_Uniform("gmt_zbeta", -2.0, +0.0),

            PD_Normal("mmb_mamp_log10", +8.6, 0.2),   # [log10(Msol)]
            PD_Normal("mmb_plaw", +1.2, 0.2),
            PD_Normal("mmb_scatter_dex", +0.32, 0.15),
        ]
        super().__init__(
            parameters,
            log=log, nsamples=nsamples, sam_shape=sam_shape, seed=seed,
        )

class PS_ClassicPlusBIO_Astro(_PS_ClassicPlusBIO_WithLims):
    """Classic 6D phenom 15yr param space with astro-informed priors & FixedOuterTime_InnerPL_SAM hardening.

    Varies hardening params r_gw_crit_9 and nu_inner. Uses base class _PS_ClassicPlusBIO_WithLims
    that excludes unphysical hardening params (as defined in Blecha (2026)).
    """
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: these values should match the ranges and shapes used in the SAM!
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')

        parameters = [
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (lower bound 0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
            # from `sam-parameters.ipynb` fits to [Tomczak+2014] with 4x stdev values
            PD_Normal("gsmf_phi0_log10", -2.56, 0.4),
            PD_Normal("gsmf_mchar0_log10", 10.9, 0.4),   # [log10(Msol)]

            PD_Normal("mmb_mamp_log10", +8.6, 0.2),   # [log10(Msol)]
            PD_Normal("mmb_scatter_dex", +0.32, 0.15),
        ]
        super().__init__(
            parameters,
            log=log, nsamples=nsamples, sam_shape=sam_shape, seed=seed,
        )

class PS_ClassicPlusBIO_Hard3Par_Astro(_PS_ClassicPlusBIO_WithLims):
    """Classic 6D phenom 15yr param space with astro-informed priors & FixedOuterTime_InnerPL_SAM hardening.

    Varies hardening params outer_time, r_gw_crit_9 and nu_inner. Uses base class _PS_ClassicPlusBIO_WithLims
    that excludes unphysical hardening params (as defined in Blecha (2026)).
    """
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: these values should match the ranges and shapes used in the SAM!
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')

        parameters = [
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (lower bound 0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
            PD_Uniform("hard_outer_time", 0.1, 10.0),
            # from `sam-parameters.ipynb` fits to [Tomczak+2014] with 4x stdev values
            PD_Normal("gsmf_phi0_log10", -2.56, 0.4),
            PD_Normal("gsmf_mchar0_log10", 10.9, 0.4),   # [log10(Msol)]

            PD_Normal("mmb_mamp_log10", +8.6, 0.2),   # [log10(Msol)]
            PD_Normal("mmb_scatter_dex", +0.32, 0.15),
        ]
        super().__init__(
            parameters,
            log=log, nsamples=nsamples, sam_shape=sam_shape, seed=seed,
        )

class _PS_AstroStrongBIO(_Param_Space):
    """SAM Model with strongly astrophysically-motivated parameters.

    This model uses a double-Schechter GSMF, an Illustris-derived galaxy merger rate, a Kormendy+Ho
    M-MBulge relationship, and the inside-out hardening model.

    """

    __version__ = "0.3b"

    DEFAULTS = dict(
        # Hardening model ('inside-out' Blecha 2026)
        hard_outer_time=1.0,          # [Gyr]
        hard_r_gw_crit_9_log10=2.5,     # [log10(Rg)]
        hard_nu_inner=0.0,       
        hard_rchar_9=0.1,             # [pc] 
        hard_alpha_gw_crit=-0.25,
        hard_beta_gw_crit=0.25,
        hard_alpha_char=-2.0/3.0,
        # Galaxy stellar-mass Function (``GSMF_Double_Schechter``)
        # Parameters are based on `double-schechter.ipynb` conversions from [Leja2020]_
        gsmf_log10_phi_one_z0=-2.383,  # - 2.383 ± 0.028
        gsmf_log10_phi_one_z1=-0.264,  # - 0.264 ± 0.072
        gsmf_log10_phi_one_z2=-0.107,  # - 0.107 ± 0.031
        gsmf_log10_phi_two_z0=-2.818,  # - 2.818 ± 0.050
        gsmf_log10_phi_two_z1=-0.368,  # - 0.368 ± 0.070
        gsmf_log10_phi_two_z2=+0.046,  # + 0.046 ± 0.020
        gsmf_log10_mstar_z0=+10.767,  # +10.767 ± 0.026
        gsmf_log10_mstar_z1=+0.124,  # + 0.124 ± 0.045
        gsmf_log10_mstar_z2=-0.033,  # - 0.033 ± 0.015
        gsmf_alpha_one=-0.28,  # - 0.280 ± 0.070
        gsmf_alpha_two=-1.48,  # - 1.480 ± 0.0150
        # Galaxy merger rate (``GMR_Illustris``)
        # Parameters are taken directly from [Rodriguez-Gomez2015]_
        gmr_norm0_log10=-2.2287,  # -2.2287 ± 0.0045    A0 [log10(A*Gyr)]
        gmr_normz=+2.4644,  # +2.4644 ± 0.0128    eta
        gmr_malpha0=+0.2241,  # +0.2241 ± 0.0038    alpha0
        gmr_malphaz=-1.1759,  # -1.1759 ± 0.0316    alpha1
        gmr_mdelta0=+0.7668,  # +0.7668 ± 0.0202    delta0
        gmr_mdeltaz=-0.4695,  # -0.4695 ± 0.0440    delta1
        gmr_qgamma0=-1.2595,  # -1.2595 ± 0.0026    beta0
        gmr_qgammaz=+0.0611,  # +0.0611 ± 0.0021    beta1
        gmr_qgammam=-0.0477,  # -0.0477 ± 0.0013    gamma
        # M-MBulge Relationship (``MMBulge_KH2013``)
        # From [KH2013]_
        mmb_mamp_log10=8.69,  # 8.69±0.05  [log10(M/Msol)]  approx uncertainties!
        mmb_plaw=1.17,  # 1.17 ± 0.08
        mmb_scatter_dex=0.28,  # no uncertainties given
        # bulge fraction
        bf_frac_lo=0.4,
        bf_frac_hi=0.8,
        bf_mstar_crit=11.0,  # [log10(M_star/M_Sol)]
        bf_width_dex=1.0,  # [dex]
    )

    def _init_sam(self, sam_shape, params):
        log10_phi_one = [
            params["gsmf_log10_phi_one_z0"],
            params["gsmf_log10_phi_one_z1"],
            params["gsmf_log10_phi_one_z2"],
        ]
        log10_phi_two = [
            params["gsmf_log10_phi_two_z0"],
            params["gsmf_log10_phi_two_z1"],
            params["gsmf_log10_phi_two_z2"],
        ]
        log10_mstar = [
            params["gsmf_log10_mstar_z0"],
            params["gsmf_log10_mstar_z1"],
            params["gsmf_log10_mstar_z2"],
        ]
        gsmf = holo.sams.GSMF_Double_Schechter(
            log10_phi1=log10_phi_one,
            log10_phi2=log10_phi_two,
            log10_mstar=log10_mstar,
            alpha1=params["gsmf_alpha_one"],
            alpha2=params["gsmf_alpha_two"],
        )

        # Illustris Galaxy Merger Rate
        gmr = holo.sams.GMR_Illustris(
            norm0_log10=params["gmr_norm0_log10"],
            normz=params["gmr_normz"],
            malpha0=params["gmr_malpha0"],
            malphaz=params["gmr_malphaz"],
            mdelta0=params["gmr_mdelta0"],
            mdeltaz=params["gmr_mdeltaz"],
            qgamma0=params["gmr_qgamma0"],
            qgammaz=params["gmr_qgammaz"],
            qgammam=params["gmr_qgammam"],
        )

        # Mbh-MBulge relationship (and bulge-fractions)
        bulge_frac = holo.host_relations.BF_Sigmoid(
            bulge_frac_lo=params["bf_frac_lo"],
            bulge_frac_hi=params["bf_frac_hi"],
            mstar_char_log10=params["bf_mstar_crit"],
            width_dex=params["bf_width_dex"],
        )
        mmbulge = holo.host_relations.MMBulge_KH2013(
            mamp_log10=params["mmb_mamp_log10"],
            mplaw=params["mmb_plaw"],
            scatter_dex=params["mmb_scatter_dex"],
            bulge_frac=bulge_frac,
        )

        sam = holo.sams.Semi_Analytic_Model(
            gsmf=gsmf,
            gmr=gmr,
            mmbulge=mmbulge,
            shape=sam_shape,
            log=self._log,
        )
        return sam

    def _init_hard(self, sam, params):
        hard = holo.hardening.FixedOuterTime_InnerPL_SAM(
            sam,
            outer_time=params['hard_outer_time']*GYR,
            r_gw_crit_9=np.power(10.0, params['hard_r_gw_crit_9_log10']),
            nu_inner=params['hard_nu_inner'],
            rchar_9=params['hard_rchar_9']*PC,
            alpha_gw_crit=params['hard_alpha_gw_crit'],
            beta_gw_crit=params['hard_beta_gw_crit'],
            alpha_char=params['hard_alpha_char'],
            enforce_physical_params=True,
        )
        return hard

    
    

class PS_AstroStrongBIO_Hard(_PS_AstroStrongBIO):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: these values should match the ranges and shapes used in the SAM!
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')

        parameters = [
            # Inside-out hardening
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (lower bound 0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
            PD_Uniform("hard_outer_time", 0.1, 10.0),
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return

    
class PS_AstroStrongBIO_Covariant_All(_PS_AstroStrongBIO):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: these values should match the ranges and shapes used in the SAM!
        self.mtot_for_nuin_lims = (1.0e4*MSOL, 1.0e12*MSOL, 91)
        self.mrat_for_nuin_lims = (1e-3, 1.0, 81)

        parameters = [
            # Inside-out hardening
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (lower bound 0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
            PD_Uniform("hard_outer_time", 0.1, 10.0),
            # GSMF
            PD_MVNormal(GSMF_COV_NAMES, GSMF_COV_MEANS, np.array(GSMF_COV_MATRIX)),
            # GMR ## This could become covariant, but Kayhan will have to look harder at the papers
            PD_Normal("gmr_norm0_log10", -2.2287, 0.0045),  # -2.2287 ± 0.0045    A0 [log10(A*Gyr)]
            PD_Normal("gmr_normz", +2.4644, 0.0128),  # +2.4644 ± 0.0128    eta
            PD_Normal("gmr_malpha0", +0.2241, 0.0038),  # +0.2241 ± 0.0038    alpha0
            PD_Normal("gmr_malphaz", -1.1759, 0.0316),  # -1.1759 ± 0.0316    alpha1
            PD_Normal("gmr_mdelta0", +0.7668, 0.0202),  # +0.7668 ± 0.0202    delta0
            PD_Normal("gmr_mdeltaz", -0.4695, 0.0440),  # -0.4695 ± 0.0440    delta1
            PD_Normal("gmr_qgamma0", -1.2595, 0.0026),  # -1.2595 ± 0.0026    beta0
            PD_Normal("gmr_qgammaz", +0.0611, 0.0021),  # +0.0611 ± 0.0021    beta1
            PD_Normal("gmr_qgammam", -0.0477, 0.0013),  # -0.0477 ± 0.0013    gamma
            # MMBulge
            # From [KH2013]_
            PD_Normal("mmb_mamp_log10", 8.69, 0.05),  # 8.69 ± 0.05  [log10(M/Msol)]
            PD_Normal("mmb_plaw", 1.17, 0.08),  # 1.17 ± 0.08
            # Extra
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),  # no uncertainties given
            PD_Uniform("bf_frac_lo", 0.1, 0.4),
            PD_Uniform("bf_frac_hi", 0.6, 1.0),
            PD_Uniform("bf_width_dex", 0.5, 1.5),  # [dex]
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return

    
class PS_AstroStrongBIO_Hard_MMbulge_Covariant_GSMF(_PS_AstroStrongBIO):
    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: these values should match the ranges and shapes used in the SAM!
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')

        parameters = [
            # Inside-out hardening
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (lower bound 0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
            # GSMF
            PD_MVNormal(GSMF_COV_NAMES, GSMF_COV_MEANS, np.array(GSMF_COV_MATRIX)),
            # MMBulge
            # From [KH2013]_
            PD_Normal("mmb_mamp_log10", 8.69, 0.05),  # 8.69 ± 0.05  [log10(M/Msol)]
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),  # no uncertainties given
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return



# ==============================================================================
# ====    NG20 Flagship / Fiducial Parameter Spaces    ====
# ==============================================================================


class _PS_NG20_Base(_Param_Space):
    """Base parameter space class for NANOGrav 20-year (NG20) astrophysical modeling.

    Components:
    - Blecha Inside-Out (BIO) Hardening (`FixedOuterTime_InnerPL_SAM`, Model 0, with physical limits on hard_nu_inner)
    - Double-Schechter GSMF with Leja+2020 11-D covariance matrix
    - Illustris Galaxy Merger Rate (`GMR_Illustris`, Rodriguez-Gomez+2015)
    - Kormendy & Ho (2013) M-Mbulge with Matt et al. (2026a) redshift-evolving amplitude
    """

    __version__ = "1.0"

    DEFAULTS = dict(
        # BIO Hardening (FixedOuterTime_InnerPL_SAM) - Model 0
        hard_inner_model_type=0,
        hard_outer_time=1.0,  # [Gyr]
        hard_nu_inner=0.0,       
        hard_r_gw_crit_9_log10=2.5,     # [log10(Rg)]
        hard_alpha_gw_crit=-0.25,
        hard_beta_gw_crit=+0.25,
        hard_gw_crit_units="rg",
        hard_rchar_9=0.1,             # [pc] 
        hard_alpha_char=-2.0/3.0,
        hard_dadt_rchar=None,    # unused for Model 0
        fobs_min=0.5/(NG20_PTA_DUR*YR),        # [Hz]

        # Galaxy stellar-mass Function (``GSMF_Double_Schechter``)
        # Parameters based on conversions from [Leja2020]_
        gsmf_log10_phi_one_z0=-2.386,
        gsmf_log10_phi_one_z1=-0.259,
        gsmf_log10_phi_one_z2=-0.110,
        gsmf_log10_phi_two_z0=-2.821,
        gsmf_log10_phi_two_z1=-0.368,
        gsmf_log10_phi_two_z2=+0.046,
        gsmf_log10_mstar_z0=+10.765,
        gsmf_log10_mstar_z1=+0.130,
        gsmf_log10_mstar_z2=-0.034,
        gsmf_alpha_one=-0.278,
        gsmf_alpha_two=-1.479,

        # Galaxy merger rate (``GMR_Illustris``)
        # Parameters from [Rodriguez-Gomez2015]_
        gmr_norm0_log10=-2.2287,  # -2.2287 ± 0.0045    A0 [log10(A*Gyr)]
        gmr_normz=+2.4644,  # +2.4644 ± 0.0128    eta
        gmr_malpha0=+0.2241,  # +0.2241 ± 0.0038    alpha0
        gmr_malphaz=-1.1759,  # -1.1759 ± 0.0316    alpha1
        gmr_mdelta0=+0.7668,  # +0.7668 ± 0.0202    delta0
        gmr_mdeltaz=-0.4695,  # -0.4695 ± 0.0440    delta1
        gmr_qgamma0=-1.2595,  # -1.2595 ± 0.0026    beta0
        gmr_qgammaz=+0.0611,  # +0.0611 ± 0.0021    beta1
        gmr_qgammam=-0.0477,  # -0.0477 ± 0.0013    gamma

        # M-MBulge Relationship (``MMBulge_Redshift_KH2013``)
        # Kormendy & Ho (2013) z=0 plus Matt et al. (2026a) redshift evolution
        mmb_mamp_log10=8.69,  # 8.69 ± 0.05 [log10(M/Msol)]
        mmb_plaw=1.17,  # 1.17 ± 0.08
        mmb_scatter_dex=0.28,  # 0.28 ± 0.05
        mmb_zplaw_amp=0.0,  # Redshift power-law exponent on normalization (Matt et al.)
        mmb_zplaw_slope=0.0, # Redshift power-law exponent on slope (Matt et al.)
        mmb_zplaw_scatter=0.0, # Redshift power-law exponent on scatter (Matt et al.)

        # Bulge fraction (``BF_Sigmoid``)
        bf_frac_lo=0.4,
        bf_frac_hi=0.8,
        bf_mstar_crit=11.0,  # [log10(M_star/M_Sol)]
        bf_width_dex=1.0,  # [dex]
    )

    def _init_sam(self, sam_shape, params):
        log10_phi_one = [
            params["gsmf_log10_phi_one_z0"],
            params["gsmf_log10_phi_one_z1"],
            params["gsmf_log10_phi_one_z2"],
        ]
        log10_phi_two = [
            params["gsmf_log10_phi_two_z0"],
            params["gsmf_log10_phi_two_z1"],
            params["gsmf_log10_phi_two_z2"],
        ]
        log10_mstar = [
            params["gsmf_log10_mstar_z0"],
            params["gsmf_log10_mstar_z1"],
            params["gsmf_log10_mstar_z2"],
        ]
        gsmf = holo.sams.GSMF_Double_Schechter(
            log10_phi1=log10_phi_one,
            log10_phi2=log10_phi_two,
            log10_mstar=log10_mstar,
            alpha1=params["gsmf_alpha_one"],
            alpha2=params["gsmf_alpha_two"],
        )

        # Illustris Galaxy Merger Rate
        gmr = holo.sams.GMR_Illustris(
            norm0_log10=params["gmr_norm0_log10"],
            normz=params["gmr_normz"],
            malpha0=params["gmr_malpha0"],
            malphaz=params["gmr_malphaz"],
            mdelta0=params["gmr_mdelta0"],
            mdeltaz=params["gmr_mdeltaz"],
            qgamma0=params["gmr_qgamma0"],
            qgammaz=params["gmr_qgammaz"],
            qgammam=params["gmr_qgammam"],
        )

        # Mbh-MBulge relationship (and bulge-fractions)
        bulge_frac = holo.host_relations.BF_Sigmoid(
            bulge_frac_lo=params["bf_frac_lo"],
            bulge_frac_hi=params["bf_frac_hi"],
            mstar_char_log10=params["bf_mstar_crit"],
            width_dex=params["bf_width_dex"],
        )
        mmbulge = holo.host_relations.MMBulge_Redshift_KH2013(
            mamp_log10=params["mmb_mamp_log10"],
            mplaw=params["mmb_plaw"],
            scatter_dex=params["mmb_scatter_dex"],
            zplaw_amp=params["mmb_zplaw_amp"],
            zplaw_scatter=params["mmb_zplaw_scatter"],
            zplaw_slope=params["mmb_zplaw_slope"],
            bulge_frac=bulge_frac,
        )

        sam = holo.sams.Semi_Analytic_Model(
            gsmf=gsmf,
            gmr=gmr,
            mmbulge=mmbulge,
            shape=sam_shape,
            log=self._log,
        )
        return sam

    def _init_hard(self, sam, params):
        hard = holo.hardening.FixedOuterTime_InnerPL_SAM(
            sam,
            inner_model_type=int(params.get("hard_inner_model_type", 0)),
            outer_time=params["hard_outer_time"] * GYR,
            nu_inner=params.get("hard_nu_inner",0.0),
            r_gw_crit_9=np.power(10.0, params.get("hard_r_gw_crit_9_log10",2.5)),
            alpha_gw_crit=params.get("hard_alpha_gw_crit", -0.25),
            beta_gw_crit=params.get("hard_beta_gw_crit", +0.25),
            gw_crit_units=params.get("hard_gw_crit_units", "rg"),
            rchar_9=params.get("hard_rchar_9",0.1) * PC,
            alpha_char=params.get("hard_alpha_char", -2.0 / 3.0),
            dadt_rchar=params.get("hard_dadt_rchar",None),
            fobs_min=params.get("fobs_min",0.5/(NG20_PTA_DUR*YR)),
            enforce_physical_params=True,
        )
        return hard
    
    
class PS_NG20_Fiducial(_PS_NG20_Base):
    """NG20 Fiducial Parameter Space for Astrophysical Interpretation.

    In addition to parameters that use astro-informed priors with means and uncertainties from 
    empirical EM data, parameters are varied that control binary hardening and the redshift 
    evolution of the M-Mbulge normalization (with uniform priors).

    Components:
    - Blecha (2026) Inside-Out (BIO) Hardening (`FixedOuterTime_InnerPL_SAM`, Model 0)
    - Double-Schechter GSMF with Leja+2020 11-D covariance matrix (`PD_MVNormal`)
    - Illustris Galaxy Merger Rate (`GMR_Illustris`)
    - Kormendy & Ho (2013) M-Mbulge with Matt et al. (2026a) redshift-evolving amplitude
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: the ranges should match those in SAM, and shapes should 
        # not be smaller than SAM shape for robust interpolation
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')
        
        parameters = [
            # Hardening model (BIO-hardening / FixedOuterTime_InnerPL_SAM)
            PD_Uniform("hard_outer_time", 0.1, 10.0, default=1.0),  # [Gyr]
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),            
            # GSMF (Leja+2020 11-D Covariance)
            PD_MVNormal(GSMF_COV_NAMES, GSMF_COV_MEANS, np.array(GSMF_COV_MATRIX)),
            # GMR (Illustris)
            PD_Normal("gmr_norm0_log10", -2.2287, 0.0045),
            PD_Normal("gmr_normz", +2.4644, 0.0128),
            PD_Normal("gmr_malpha0", +0.2241, 0.0038),
            PD_Normal("gmr_malphaz", -1.1759, 0.0316),
            PD_Normal("gmr_mdelta0", +0.7668, 0.0202),
            PD_Normal("gmr_mdeltaz", -0.4695, 0.0440),
            PD_Normal("gmr_qgamma0", -1.2595, 0.0026),
            PD_Normal("gmr_qgammaz", +0.0611, 0.0021),
            PD_Normal("gmr_qgammam", -0.0477, 0.0013),
            # MMBulge (KH2013 + Matt et al. redshift evolution)
            PD_Normal("mmb_mamp_log10", 8.69, 0.05),
            PD_Normal("mmb_plaw", 1.17, 0.08),
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),
            PD_Uniform("mmb_zplaw_amp", -2.0, +2.0, default=0.0),
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return
    
class PS_NG20_Fiducial_Hard(_PS_NG20_Base):
    """NG20 'Hard' Fiducial Parameter Space for Astrophysical Interpretation.

    In addition to parameters that use astro-informed priors with means and uncertainties from 
    empirical EM data, parameters are varied that control binary hardening (with uniform priors).

    Components:
    - Blecha (2026) Inside-Out (BIO) Hardening (`FixedOuterTime_InnerPL_SAM`, Model 0)
    - Double-Schechter GSMF with Leja+2020 11-D covariance matrix (`PD_MVNormal`)
    - Illustris Galaxy Merger Rate (`GMR_Illustris`)
    - Kormendy & Ho (2013) M-Mbulge with no redshift evolution
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: the ranges should match those in SAM, and shapes should 
        # not be smaller than SAM shape for robust interpolation
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')
        
        parameters = [
            # Hardening model (BIO-hardening / FixedOuterTime_InnerPL_SAM)
            PD_Uniform("hard_outer_time", 0.1, 10.0, default=1.0),  # [Gyr]
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),            
            # GSMF (Leja+2020 11-D Covariance)
            PD_MVNormal(GSMF_COV_NAMES, GSMF_COV_MEANS, np.array(GSMF_COV_MATRIX)),
            # GMR (Illustris)
            PD_Normal("gmr_norm0_log10", -2.2287, 0.0045),
            PD_Normal("gmr_normz", +2.4644, 0.0128),
            PD_Normal("gmr_malpha0", +0.2241, 0.0038),
            PD_Normal("gmr_malphaz", -1.1759, 0.0316),
            PD_Normal("gmr_mdelta0", +0.7668, 0.0202),
            PD_Normal("gmr_mdeltaz", -0.4695, 0.0440),
            PD_Normal("gmr_qgamma0", -1.2595, 0.0026),
            PD_Normal("gmr_qgammaz", +0.0611, 0.0021),
            PD_Normal("gmr_qgammam", -0.0477, 0.0013),
            # MMBulge (KH2013, no redshift evolution)
            PD_Normal("mmb_mamp_log10", 8.69, 0.05),
            PD_Normal("mmb_plaw", 1.17, 0.08),
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return

class PS_NG20_Fiducial_MMbz2Par(_PS_NG20_Base):
    """NG20 Fiducial Parameter Space with z-evolution of M-Mbulge scatter (in addition to amplitude).

    In addition to parameters that use astro-informed priors with means and uncertainties from 
    empirical EM data, parameters are varied that control binary hardening and the redshift 
    evolution of the M-Mbulge normalization and scatter (with uniform priors).

    Components:
    - Blecha (2026) Inside-Out (BIO) Hardening (`FixedOuterTime_InnerPL_SAM`, Model 0)
    - Double-Schechter GSMF with Leja+2020 11-D covariance matrix (`PD_MVNormal`)
    - Illustris Galaxy Merger Rate (`GMR_Illustris`)
    - Kormendy & Ho (2013) M-Mbulge with Matt et al. (2026a) redshift-evolving amplitude & scatter
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: the ranges should match those in SAM, and shapes should 
        # not be smaller than SAM shape for robust interpolation
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')
        
        parameters = [
            # Hardening model (BIO-hardening / FixedOuterTime_InnerPL_SAM)
            PD_Uniform("hard_outer_time", 0.1, 10.0, default=1.0),  # [Gyr]
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),            
            # GSMF (Leja+2020 11-D Covariance)
            PD_MVNormal(GSMF_COV_NAMES, GSMF_COV_MEANS, np.array(GSMF_COV_MATRIX)),
            # GMR (Illustris)
            PD_Normal("gmr_norm0_log10", -2.2287, 0.0045),
            PD_Normal("gmr_normz", +2.4644, 0.0128),
            PD_Normal("gmr_malpha0", +0.2241, 0.0038),
            PD_Normal("gmr_malphaz", -1.1759, 0.0316),
            PD_Normal("gmr_mdelta0", +0.7668, 0.0202),
            PD_Normal("gmr_mdeltaz", -0.4695, 0.0440),
            PD_Normal("gmr_qgamma0", -1.2595, 0.0026),
            PD_Normal("gmr_qgammaz", +0.0611, 0.0021),
            PD_Normal("gmr_qgammam", -0.0477, 0.0013),
            # MMBulge (KH2013 + Matt et al. redshift evolution)
            PD_Normal("mmb_mamp_log10", 8.69, 0.05),
            PD_Normal("mmb_plaw", 1.17, 0.08),
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),
            PD_Uniform("mmb_zplaw_amp", -2.0, +2.0, default=0.0),
            PD_Uniform("mmb_zplaw_scatter", -0.2, +2.0, default=0.0),
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return
    
class PS_NG20_Fiducial_MMbz3Par(_PS_NG20_Base):
    """NG20 Fiducial Parameter Space with z-evolution of M-Mbulge scatter & slope (+ amplitude)

    In addition to parameters that use astro-informed priors with means and uncertainties from 
    empirical EM data, parameters are varied that control binary hardening and the redshift evolution 
    of the M-Mbulge amplitude, scatter, and slope (with uniform priors).

    Components:
    - Blecha (2026) Inside-Out (BIO) Hardening (`FixedOuterTime_InnerPL_SAM`, Model 0)
    - Double-Schechter GSMF with Leja+2020 11-D covariance matrix (`PD_MVNormal`)
    - Illustris Galaxy Merger Rate (`GMR_Illustris`)
    - Kormendy & Ho (2013) M-Mbulge with Matt et al. (2026a) redshift-evolving amplitude, 
      scatter, and slope
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: the ranges should match those in SAM, and shapes should 
        # not be smaller than SAM shape for robust interpolation
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')
        
        parameters = [
            # Hardening model (BIO-hardening / FixedOuterTime_InnerPL_SAM)
            PD_Uniform("hard_outer_time", 0.1, 10.0, default=1.0),  # [Gyr]
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),            
            # GSMF (Leja+2020 11-D Covariance)
            PD_MVNormal(GSMF_COV_NAMES, GSMF_COV_MEANS, np.array(GSMF_COV_MATRIX)),
            # GMR (Illustris)
            PD_Normal("gmr_norm0_log10", -2.2287, 0.0045),
            PD_Normal("gmr_normz", +2.4644, 0.0128),
            PD_Normal("gmr_malpha0", +0.2241, 0.0038),
            PD_Normal("gmr_malphaz", -1.1759, 0.0316),
            PD_Normal("gmr_mdelta0", +0.7668, 0.0202),
            PD_Normal("gmr_mdeltaz", -0.4695, 0.0440),
            PD_Normal("gmr_qgamma0", -1.2595, 0.0026),
            PD_Normal("gmr_qgammaz", +0.0611, 0.0021),
            PD_Normal("gmr_qgammam", -0.0477, 0.0013),
            # MMBulge (KH2013 + Matt et al. redshift evolution)
            PD_Normal("mmb_mamp_log10", 8.69, 0.05),
            PD_Normal("mmb_plaw", 1.17, 0.08),
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),
            PD_Uniform("mmb_zplaw_amp", -2.0, +2.0, default=0.0),
            PD_Uniform("mmb_zplaw_scatter", -0.2, +2.0, default=0.0),
            PD_Uniform("mmb_zplaw_slope", -0.5, +1.0, default=0.0),
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return
    

class PS_NG20_Fiducial_Extended_All(_PS_NG20_Base):
    """NG20 Extended Fiducial Parameter Space for Astrophysical Interpretation.

    In addition to parameters that use astro-informed priors with means and uncertainties from 
    empirical EM data, parameters are varied that control binary hardening, the redshift 
    evolution of the M-Mbulge relation (amplitude, scatter, & slope), and the stellar bulge 
    fraction in galaxies (with uniform priors).

    Components:
    - Blecha (2026) Inside-Out (BIO) Hardening (`FixedOuterTime_InnerPL_SAM`, Model 0)
    - Double-Schechter GSMF with Leja+2020 11-D covariance matrix (`PD_MVNormal`)
    - Illustris Galaxy Merger Rate (`GMR_Illustris`)
    - Kormendy & Ho (2013) M-Mbulge with Matt et al. (2026a) redshift-evolving 
      amplitude, scatter, & slope
    - Variable bulge fraction and scatter
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: the ranges should match those in SAM, and shapes should 
        # not be smaller than SAM shape for robust interpolation
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')
        
        parameters = [
            # Hardening model (BIO-hardening / FixedOuterTime_InnerPL_SAM)
            PD_Uniform("hard_outer_time", 0.1, 10.0, default=1.0),  # [Gyr]
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),            
            # GSMF (Leja+2020 11-D Covariance)
            PD_MVNormal(GSMF_COV_NAMES, GSMF_COV_MEANS, np.array(GSMF_COV_MATRIX)),
            # GMR (Illustris)
            PD_Normal("gmr_norm0_log10", -2.2287, 0.0045),
            PD_Normal("gmr_normz", +2.4644, 0.0128),
            PD_Normal("gmr_malpha0", +0.2241, 0.0038),
            PD_Normal("gmr_malphaz", -1.1759, 0.0316),
            PD_Normal("gmr_mdelta0", +0.7668, 0.0202),
            PD_Normal("gmr_mdeltaz", -0.4695, 0.0440),
            PD_Normal("gmr_qgamma0", -1.2595, 0.0026),
            PD_Normal("gmr_qgammaz", +0.0611, 0.0021),
            PD_Normal("gmr_qgammam", -0.0477, 0.0013),
            # MMBulge (KH2013 + Matt et al. redshift evolution)
            PD_Normal("mmb_mamp_log10", 8.69, 0.05),
            PD_Normal("mmb_plaw", 1.17, 0.08),
            PD_Normal("mmb_scatter_dex", 0.28, 0.05),
            PD_Uniform("mmb_zplaw_amp", -2.0, +2.0, default=0.0),
            PD_Uniform("mmb_zplaw_slope", -0.5, +1.0, default=0.0),
            PD_Uniform("mmb_zplaw_scatter", -0.2, +2.0, default=0.0),
            # Bulge Fraction
            PD_Uniform("bf_frac_lo", 0.1, 0.4, default=0.4),
            PD_Uniform("bf_frac_hi", 0.6, 1.0, default=0.8),
            PD_Uniform("bf_width_dex", 0.5, 1.5, default=1.0),
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return
    

class PS_NG20_NoAstroVar(_PS_NG20_Base):
    """NG20 Parameter Space with all astro-informed parameters fixed to mean values.

    3 parameters controlling binary hardening are varied, plus the redshift evolution of
    the M-Mbulge normalization, all with uniform priors. All other parameters are fixed 
    to the mean values of astro-informed priors from empirical EM data.

    Components:
    - Blecha (2026) Inside-Out (BIO) Hardening (`FixedOuterTime_InnerPL_SAM`, Model 0)
    - Double-Schechter GSMF (Leja+2020)
    - Illustris Galaxy Merger Rate (`GMR_Illustris`)
    - Kormendy & Ho (2013) M-Mbulge with Matt et al. (2026a) redshift-evolving amplitude
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: the ranges should match those in SAM, and shapes should 
        # not be smaller than SAM shape for robust interpolation
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')
        
        parameters = [
            # Hardening model (BIO-hardening / FixedOuterTime_InnerPL_SAM)
            PD_Uniform("hard_outer_time", 0.1, 10.0, default=1.0),  # [Gyr]
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
            # MMBulge (Matt et al. redshift evolution)
            PD_Uniform("mmb_zplaw_amp", -2.0, +2.0, default=0.0),
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return

class PS_NG20_NoAstroVar_Hard(_PS_NG20_Base):
    """NG20 Parameter Space with astro-informed params fixed to means, & no M-Mbulge z-evolution.

    3 parameters controlling binary hardening are varied, with uniform priors. 
    All other parameters are fixed to the mean values of astro-informed priors 
    from empirical EM data.

    Components:
    - Blecha (2026) Inside-Out (BIO) Hardening (`FixedOuterTime_InnerPL_SAM`, Model 0)
    - Double-Schechter GSMF (Leja+2020)
    - Illustris Galaxy Merger Rate (`GMR_Illustris`)
    - Kormendy & Ho (2013) M-Mbulge with no redshift evolution
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: the ranges should match those in SAM, and shapes should 
        # not be smaller than SAM shape for robust interpolation
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')
        
        parameters = [
            # Hardening model (BIO-hardening / FixedOuterTime_InnerPL_SAM)
            PD_Uniform("hard_outer_time", 0.1, 10.0, default=1.0),  # [Gyr]
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return
    
class PS_NG20_NoAstroVar_MMbz2Par(_PS_NG20_Base):
    """NG20 Parameter Space with astro params fixed to means + M-Mbulge z-evolving amp & scatter.

    3 parameters controlling binary hardening are varied, plus the redshift evolution of
    the M-Mbulge normalization and scatter, all with uniform priors. All other parameters 
    are fixed to the mean values of astro-informed priors from empirical EM data.

    Components:
    - Blecha (2026) Inside-Out (BIO) Hardening (`FixedOuterTime_InnerPL_SAM`, Model 0)
    - Double-Schechter GSMF (Leja+2020)
    - Illustris Galaxy Merger Rate (`GMR_Illustris`)
    - Kormendy & Ho (2013) M-Mbulge with Matt et al. (2026a) redshift-evolving amplitude &
      normalization
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: the ranges should match those in SAM, and shapes should 
        # not be smaller than SAM shape for robust interpolation
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')
        
        parameters = [
            # Hardening model (BIO-hardening / FixedOuterTime_InnerPL_SAM)
            PD_Uniform("hard_outer_time", 0.1, 10.0, default=1.0),  # [Gyr]
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
            # MMBulge (Matt et al. redshift evolution)
            PD_Uniform("mmb_zplaw_amp", -2.0, +2.0, default=0.0),
            PD_Uniform("mmb_zplaw_scatter", -0.2, +2.0, default=0.0),
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return

class PS_NG20_NoAstroVar_MMbz3Par(_PS_NG20_Base):
    """NG20 Parameter Space with astro params fixed + M-Mbulge z-evolving amp, slope, scatter.

    3 parameters controlling binary hardening are varied, plus the redshift evolution of
    the M-Mbulge normalization, scatter, and slope, all with uniform priors. All other 
    parameters are fixed to the mean values of astro-informed priors from empirical EM data.

    Components:
    - Blecha (2026) Inside-Out (BIO) Hardening (`FixedOuterTime_InnerPL_SAM`, Model 0)
    - Double-Schechter GSMF (Leja+2020)
    - Illustris Galaxy Merger Rate (`GMR_Illustris`)
    - Kormendy & Ho (2013) M-Mbulge with Matt et al. (2026a) redshift-evolving amplitude, 
      normalization, & slope
    """

    def __init__(self, log=None, nsamples=None, sam_shape=None, seed=None):

        # NOTE: the ranges should match those in SAM, and shapes should 
        # not be smaller than SAM shape for robust interpolation
        self.mtot_for_nuin_lims = holo.utils.default_sam_grid(var='mtot')
        self.mrat_for_nuin_lims = holo.utils.default_sam_grid(var='mrat')
        
        parameters = [
            # Hardening model (BIO-hardening / FixedOuterTime_InnerPL_SAM)
            PD_Uniform("hard_outer_time", 0.1, 10.0, default=1.0),  # [Gyr]
            PD_2D_Uniform_Variable_Ymin("hard_r_gw_crit_9_log10", "hard_nu_inner",
                                       0.778, 4.0, # [log10(Rg)] (0.778 is rISCO=6Rg)
                                       -4.0, +4.0, # largest allowed range of nu_inner
                                       holo.utils.get_nuin_min, self.DEFAULTS,
                                       mtot=self.mtot_for_nuin_lims, 
                                       mrat=self.mrat_for_nuin_lims),
            # MMBulge (Matt et al. redshift evolution)
            PD_Uniform("mmb_zplaw_amp", -2.0, +2.0, default=0.0),
            PD_Uniform("mmb_zplaw_scatter", -0.2, +2.0, default=0.0),
            PD_Uniform("mmb_zplaw_slope", -0.5, +1.0, default=0.0),
        ]
        _Param_Space.__init__(
            self,
            parameters,
            log=log,
            nsamples=nsamples,
            sam_shape=sam_shape,
            seed=seed,
        )
        return

_param_spaces_dict = {
    "PS_Test": PS_Test,
    "PS_Astro_Strong_All": PS_Astro_Strong_All,
    "PS_Astro_Strong_Hard": PS_Astro_Strong_Hard,
    "PS_Astro_Strong_Hard_All": PS_Astro_Strong_Hard_All,
    "PS_Astro_Strong_GSMF": PS_Astro_Strong_GSMF,
    "PS_Astro_Strong_GMR": PS_Astro_Strong_GMR,
    "PS_Astro_Strong_MMBulge": PS_Astro_Strong_MMBulge,
    "PS_Astro_Strong_MMBulge_BFrac": PS_Astro_Strong_MMBulge_BFrac,
    "PS_Test_Astro_Strong_Covariant_MMBulge": PS_Test_Astro_Strong_Covariant_MMBulge,
    "PS_Astro_Strong_Covariant_All": PS_Astro_Strong_Covariant_All,
    "PS_Astro_Strong_Covariant_GSMF": PS_Astro_Strong_Covariant_GSMF,
    "PS_ClassicPlusBIO_Hard_NoLims_Uniform": PS_ClassicPlusBIO_Hard_NoLims_Uniform,
    "PS_ClassicPlusBIO_Hard_Uniform": PS_ClassicPlusBIO_Hard_Uniform,
    "PS_ClassicPlusBIO_HardTauOut3_Uniform": PS_ClassicPlusBIO_HardTauOut3_Uniform,
    "PS_ClassicPlusBIO_Hard3Par_Uniform": PS_ClassicPlusBIO_Hard3Par_Uniform,     
    "PS_ClassicPlusBIO_Astro": PS_ClassicPlusBIO_Astro,
    "PS_ClassicPlusBIO_Hard3Par_Astro": PS_ClassicPlusBIO_Hard3Par_Astro,
    "PS_ClassicPlusBIO_Astro_Extended": PS_ClassicPlusBIO_Astro_Extended,
    "PS_ClassicPlusBIO_Hard3Par_Astro_Extended": PS_ClassicPlusBIO_Hard3Par_Astro_Extended,
    "PS_AstroStrongBIO_Hard": PS_AstroStrongBIO_Hard,
    "PS_AstroStrongBIO_Covariant_All": PS_AstroStrongBIO_Covariant_All,
    "PS_AstroStrongBIO_Hard_MMbulge_Covariant_GSMF": PS_AstroStrongBIO_Hard_MMbulge_Covariant_GSMF,
    "PS_NG20_Fiducial": PS_NG20_Fiducial,
    "PS_NG20_Fiducial_Hard": PS_NG20_Fiducial_Hard,
    "PS_NG20_Fiducial_MMbz2Par": PS_NG20_Fiducial_MMbz2Par,
    "PS_NG20_Fiducial_MMbz3Par": PS_NG20_Fiducial_MMbz3Par,
    "PS_NG20_Fiducial_Extended_All": PS_NG20_Fiducial_Extended_All,
    "PS_NG20_NoAstroVar": PS_NG20_NoAstroVar,
    "PS_NG20_NoAstroVar_Hard": PS_NG20_NoAstroVar_Hard,
    "PS_NG20_NoAstroVar_MMbz2Par": PS_NG20_NoAstroVar_MMbz2Par,
    "PS_NG20_NoAstroVar_MMbz3Par": PS_NG20_NoAstroVar_MMbz3Par,
}

