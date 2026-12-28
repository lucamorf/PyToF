########################################################
# Author of this version: Luca Morf - luca.morf@uzh.ch #
########################################################

import numpy as np
import scipy

from PyToF.options import Options
from PyToF.solvers import (
    get_Js_errors,
    get_Kn,
    get_NMoI,
    get_r_l_mu,
    get_U_l_mu,
    relax_to_barotrope,
    relax_to_density,
    relax_to_shape,
    set_barotrope,
)


class ToF:
    """
    This class contains standard routines when using the Theory of Figures.
    """

    # Shape and density relaxation:
    relax_to_shape = relax_to_shape
    relax_to_barotrope = relax_to_barotrope
    relax_to_density = relax_to_density
    set_barotrope = set_barotrope

    # Derived quantities:
    get_Js_errors = get_Js_errors
    get_NMoI = get_NMoI
    get_Kn = get_Kn
    get_r_l_mu = get_r_l_mu
    get_U_l_mu = get_U_l_mu

    def reset(self):
        """
        Resets all results to the initial conditions given by the options, so
        that a new relaxation starts from scratch.

        Sets... (arrays run from the outermost level surface inwards)

        - li:               Array, level surfaces l, Eq. (B.1) in
                            arXiv:1708.06177v1
        - rhoi:             Array, densities at the level surfaces li
        - Pi:               Array, pressures at the level surfaces li
        - Js:               Array, gravitational harmonics, Eq. (B.11) in
                            arXiv:1708.06177v1
        - Js_errors:        Array, estimated absolute errors of the
                            gravitational harmonics Js
        - R_calc            Float, calculated equatorial radius in SI units
        - m_rot_calc:       Float, dimensionless rotational parameter
        - figure_functions: List of arrays, figure functions s_n introduced in
                            Eq. (B.1) in arXiv:1708.06177v1
        - volume_integrals: List of arrays, dimensionless volume integrals S_n
                            introduced in Eq. (B.7) in arXiv:1708.06177v1,
                            followed by the primed integrals S'_n
        - U:                Array, total potential (gravity plus centrifugal)
                            on the level surfaces (-GM/r for a point mass),
                            dP = -rho dU
        - A0:               Array, important to determine the total potential
                            introduced in Eq. (B.3) in arXiv:1708.06177v1
        - R_eq_to_R_m:      Float, ratio of the equatorial radius to the
                            volumetric mean radius li[0] of the outermost level
                            surface
        - R_po_to_R_m:      Float, ratio of the polar radius to the
                            volumetric mean radius li[0] of the outermost level
                            surface
        - history:          ConvergenceHistory of the relaxation
        - atmosphere_index: Integer, defines the index of atmosphere transition
        """

        self.li = (
            np.linspace(1, 1 / self.opts["N"], self.opts["N"])
            * self.opts["R_phys"][0]
        )
        rho_pre = np.linspace(0, 1, self.opts["N"])
        self.rhoi = (
            rho_pre
            * self.opts["M_phys"]
            / (
                -4
                * np.pi
                * scipy.integrate.simpson(rho_pre * self.li**2, x=self.li)
            )
        )
        self._simpson_failed = False
        self.history = None
        self._last_relaxation = None
        self.Pi = np.zeros(self.opts["N"])
        self.Js = np.hstack((-1, np.zeros(self.opts["order"])))
        self.Js_errors = np.hstack(
            (np.nan, np.nan * np.zeros(self.opts["order"]))
        )
        self.R_calc = self.opts["R_phys"][0]
        self.m_rot_calc = (
            (2 * np.pi / self.opts["Period"]) ** 2
            * self.li[0] ** 3
            / (self.opts["G"] * self.opts["M_phys"])
        )
        self.figure_functions = (self.opts["order"] + 1) * [
            np.zeros(self.opts["N"])
        ]
        self.volume_integrals = (self.opts["order"] + 1) * [
            np.zeros(self.opts["N"])
        ]
        self.A0 = np.zeros(self.opts["N"])
        self.U = np.zeros(self.opts["N"])
        self.R_eq_to_R_m = 1.0
        self.R_po_to_R_m = 1.0
        # The inputs as they are now, to tell whether the user has set them
        # (the object itself and a copy of its values):
        self._untouched = {
            name: (getattr(self, name), np.copy(getattr(self, name)))
            for name in ("li", "rhoi", "m_rot_calc")
        }
        self.atmosphere_index = 0
        self._atmosphere_last_step = 0
        self._atmosphere_locked = False

    def __init__(self, **kwargs):
        """
        Initializes the ToF class, all options see PyToF.options.Options.
        """

        self.opts = Options.from_kwargs(**kwargs)

        if self.opts["R_ref"] is None:
            self.opts["R_ref"] = self.opts["R_phys"][0]

        # Set initial conditions:
        self.reset()

    @property
    def simpson_in_use(self):
        """
        Whether Simpson's rule is currently used.
        """

        return bool(self.opts["use_simpson"]) and not self._simpson_failed
