########################################################
# Author of this version: Luca Morf - luca.morf@uzh.ch #
########################################################

import time
from pathlib import Path

import numpy as np
import scipy

import PyToF.algorithm as algorithm
from PyToF.history import ConvergenceHistory
from PyToF.messages import (
    AccuracyWarning,
    ConvergenceWarning,
    PressureError,
    PyToFWarning,
    RenormalisationError,
    say,
    warn,
    warn_simpson_fallback,
    warn_surface_slope,
)

# Iteration of _relax() in which _check_surface_slope() looks at the densities:
SURFACE_CHECK_ITERATION = 3

# Tolerances this tight never limit the error estimates of get_Js_errors():
TIGHT_TOLERANCE = 1e-10


def _mass_int(tof):
    """
    Calculates and returns the total mass implied by the level surfaces
    tof.li and densities tof.rhoi using the simpson rule.
    """

    # Negative sign because beginning of the array is the outer surface:
    return -4 * np.pi * scipy.integrate.simpson(tof.rhoi * tof.li**2, x=tof.li)


def _fixradius(tof):
    """
    Renormalizes the level surfaces tof.li for consistency with the
    initially provided physical radius.
    """

    # Renormalize the level surfaces in such a way that the newly calculated
    # R_calc equatorial radius is the same as the initial one:
    if tof.opts["R_phys"][1] == "equatorial":
        tof.li = (tof.li / tof.li[0]) * (
            tof.opts["R_phys"][0] / tof.R_eq_to_R_m
        )
        tof.R_calc = tof.li[0] * tof.R_eq_to_R_m

    elif tof.opts["R_phys"][1] == "mean":
        tof.li = (tof.li / tof.li[0]) * tof.opts["R_phys"][0]
        tof.R_calc = tof.li[0]

    elif tof.opts["R_phys"][1] == "polar":
        tof.li = (tof.li / tof.li[0]) * (
            tof.opts["R_phys"][0] / tof.R_po_to_R_m
        )
        tof.R_calc = tof.li[0] * tof.R_po_to_R_m

    else:
        raise KeyError(
            "Invalid R_phys type specification! Valid options: 'equatorial', "
            "'mean', 'polar'"
        )

    if not np.isclose(tof.R_calc, tof.opts["R_phys"][0]):
        raise RenormalisationError(
            "Renormalizing the level surfaces for consistency with the "
            "initially provided physical radius failed!"
        )


def _fixmass(tof):
    """
    Renormalizes the densities tof.rhoi for consistency with the
    initially provided mass.
    """

    # Renormalize the densities in such a way that the newly calculated mass is
    # the same as the initial one:
    tof.rhoi = tof.rhoi * tof.opts["M_phys"] / _mass_int(tof)

    # Sanity check:
    if not np.isclose(_mass_int(tof), tof.opts["M_phys"]):
        raise RenormalisationError(
            "Renormalizing the densities for consistency with the initially "
            "provided mass failed!"
        )


def _fixrot(tof):
    """
    Renormalizes the rotational parameter for consistency with the initially
    provided period.
    """

    # We update the m_rot_calc parameter such that it is consistent with the
    # period, the outermost level surface and the calculated mass:
    tof.m_rot_calc = (
        (2 * np.pi / tof.opts["Period"]) ** 2
        * tof.li[0] ** 3
        / (tof.opts["G"] * _mass_int(tof))
    )


def _ensure_consistency(tof):
    """
    This function updates all variables necessary to ensure consistency with
    the initially provided physical values tof.opts['R_phys'] and
    tof.opts['M_phys'].
    """

    trace = tof.opts["verbosity"] >= 3
    if trace:
        radius_before = tof.li[0]

    # Changes the radii to be self-consistent with the provided radius
    # (affects mass and rotational parameter):
    _fixradius(tof)
    if trace:
        mass_factor = tof.opts["M_phys"] / _mass_int(tof)
    # Changes the densities to to be self-consistent with the provided mass
    # (affects rotational parameter):
    _fixmass(tof)
    if trace:
        # Shown as 1 +/- deviation, since the factors soon differ from 1 by
        # less than what a fixed number of decimals can show:
        radius_dev = tof.li[0] / radius_before - 1
        density_dev = mass_factor - 1
        say(
            tof.opts["verbosity"],
            3,
            "Renormalized the radii by a factor 1 {radius_sign} "
            "{radius_dev:.2e} and the densities by a factor 1 "
            "{density_sign} {density_dev:.2e}.",
            radius_sign="-" if radius_dev < 0 else "+",
            radius_dev=abs(radius_dev),
            density_sign="-" if density_dev < 0 else "+",
            density_dev=abs(density_dev),
        )
    # Changes the rotational parameter to be self-consistent
    # (affects nothing else):
    _fixrot(tof)


def _pressurize(tof):
    """
    Calculates the pressure tof.Pi at the level surfaces tof.li
    assuming hydrostatic equilibrium.
    """

    # The potential is negative (-GM/r for a point mass), so dP = -rho dU:
    tof.U = (
        -tof.opts["G"]
        * tof.opts["M_phys"]
        / tof.li[0] ** 3
        * tof.li**2
        * tof.A0
    )

    tof.Pi = _pressure_profile(tof, tof.simpson_in_use)

    invalid = not (tof.Pi >= 0).all() or not (np.diff(tof.Pi) >= 0).all()

    if invalid and tof.opts["debug_plot"]:
        from PyToF.debug_plots import debug_relax_plot

        debug_relax_plot(tof, failure=True)

    if tof.simpson_in_use and tof.opts["simpson_check"] and invalid:
        tof._simpson_failed = True
        warn_simpson_fallback(
            "the calculated pressure contains negative or non-monotonic "
            "entries."
        )
        _pressurize(tof)

    if not (tof.Pi >= 0).all():
        raise PressureError(
            "Calculated pressure contains negative entries! If you switched "
            "off the option simpson_check, Simpson's rule may have failed."
        )

    if not (np.diff(tof.Pi) >= 0).all():
        raise PressureError(
            "Calculated pressure is not monotonically increasing! If you "
            "switched off the option simpson_check, Simpson's rule may have "
            "failed."
        )


def _pressure_profile(tof, use_simpson):
    """
    Pressure from hydrostatic equilibrium, dP = -rho dU.
    """

    integrand = tof.rhoi * np.gradient(-tof.U, tof.li, edge_order=2)

    if use_simpson:
        return tof.opts["P0"] - scipy.integrate.cumulative_simpson(
            integrand, x=tof.li[::-1], initial=0.0
        )

    return tof.opts["P0"] + scipy.integrate.cumulative_trapezoid(
        integrand, x=tof.li, initial=0.0
    )


def _check_surface_slope(tof):
    """
    Warns if the density has an infinite slope at the surface, i.e. if the
    exponent n of rho ~ (R - r)^n, estimated from the three outermost points,
    is below surface_exponent_warn. A large P0 hides the singularity.
    """

    threshold = tof.opts["surface_exponent_warn"]
    if not tof.simpson_in_use or threshold <= 0:
        return

    first = tof.rhoi[0] - tof.rhoi[1]
    second = tof.rhoi[1] - tof.rhoi[2]
    # Flat or decreasing outwards (e.g. a zero-density layer): no exponent.
    if not (first < 0 and second < 0):
        return

    exponent = np.log2(1 + second / first)
    if exponent < threshold:
        warn_surface_slope(exponent, threshold)


def _update_densities_barotrope(tof):
    """
    This function is called by relax_to_barotrope() and implements the
    barotrope model density = barotrope(pressure), i.e. tof.rhoi =
    tof.barotrope(tof.Pi, tof.opts["baro_param"]).
    """

    # Calculates the pressure values according to hydrostatic equilibrium:
    _pressurize(tof)

    # Set new densitites:
    tof.rhoi = tof.barotrope(tof.Pi, tof.opts["baro_param"])

    # Ensure physical mass stays unaffacted:
    _fixmass(tof)

    # Check for unphysical density inversions:
    if np.any(np.diff(tof.rhoi) < 0):
        raise ValueError("Barotrope created density inversion!")

    # Optional, use a provided atmospheric model:
    if tof.opts["use_atmosphere"]:
        _apply_atmosphere(tof)

        # Ensure physical mass stays unaffacted:
        _fixmass(tof)


def _apply_atmosphere(tof):
    """
    This function is called by e.g. _update_densities_barotrope() and
    implements the atmosphere model density = atmosphere(argument), i.e.
    tof.rhoi[specified by tof.opts['atmosphere_until']] =
    tof.opts['atmosphere'](tof.li[:index], tof.Pi[:index]).
    """

    # Define index that marks the transition from the atmosphere to the rest of
    # the model:
    index = np.arange(tof.opts["N"])[tof.Pi > tof.opts["atmosphere_until"]][0]
    old_index = tof.atmosphere_index
    # Lock the transition once it reverses, else it may never converge:
    step = index - old_index
    if step * tof._atmosphere_last_step < 0:
        tof._atmosphere_locked = True
    if tof._atmosphere_locked:
        index = max(index, old_index)
    if step != 0:
        tof._atmosphere_last_step = step
    tof.atmosphere_index = index
    if tof.atmosphere_index != old_index:
        say(
            tof.opts["verbosity"],
            2,
            "The atmosphere model now extends to level surface {index} of "
            "{N} at a pressure of {pressure:.2e} Pa.",
            index=tof.atmosphere_index,
            N=tof.opts["N"],
            pressure=tof.Pi[tof.atmosphere_index],
        )

    # Adjust the densities to fit the atmosphere model:
    tof.rhoi[: (tof.atmosphere_index + 1)] = tof.opts["atmosphere"](
        tof.li[: (tof.atmosphere_index + 1)],
        tof.Pi[: (tof.atmosphere_index + 1)],
    )

    # Check for unphysical density inversions:
    if np.any(np.diff(tof.rhoi) < 0):
        raise ValueError("Atmosphere created density inversion!")


def _check_atmosphere(tof):
    """
    Warns if the atmosphere extends deeper than atmosphere_until.
    """

    index = tof.atmosphere_index
    if index > 1 and tof.Pi[index - 2] > tof.opts["atmosphere_until"]:
        warn(
            "The atmosphere model extends to a pressure of {pressure:.2e} Pa, "
            "deeper than atmosphere_until = {until:.2e} Pa.",
            AccuracyWarning,
            stacklevel=4,
            pressure=tof.Pi[index - 2],
            until=tof.opts["atmosphere_until"],
        )


def _warn_not_converged_drho(tof, drho):
    """
    Warns that the densities did not converge.
    """

    warn(
        "drho = {drho:.0e} > {tol:.0e} = drho_tol after "
        "max_iter_density_update = {max_iter} iterations.",
        ConvergenceWarning,
        stacklevel=4,
        drho=drho,
        tol=tof.opts["drho_tol"],
        max_iter=tof.opts["max_iter_density_update"],
    )


def _warn_not_converged(tof, drot, dJs, drho, max_iter_name):
    """
    Warns that the relaxation did not converge.
    """

    quantities = [
        ("drot", drot, tof.opts["drot_tol"]),
        ("dJ", dJs, tof.opts["dJ_tol"]),
        ("drho", drho, tof.opts["drho_tol"]),
    ]
    parts = [
        f"{name} = {value:.0e} {'<' if value < tol else '>'} {tol:.0e}"
        for name, value, tol in quantities
    ]

    warn(
        "{details} after {name} = {max_iter} iterations.",
        ConvergenceWarning,
        stacklevel=4,
        details=", ".join(parts),
        name=max_iter_name,
        max_iter=tof.opts[max_iter_name],
    )


def get_Js_errors(self):
    """
    Fills self.Js_errors with absolute error estimates of the Js, based on
    accuracy/accuracy.ipynb. Not available with differential rotation or a
    non-equidistant grid. Warns if the last relaxation did not converge or its
    tolerances are too loose.
    """

    if np.any(self.opts["Cs"]):
        warn(
            "Accuracy when using differential rotation is unknown. "
            "PyToF provides no error estimates."
        )
        return 0

    if not np.allclose(np.diff(self.li), np.diff(self.li)[0]):
        warn(
            "Mean levels surfaces are not equidistant! Accuracy will be "
            "greatly reduced and PyToF provides no error estimates."
        )
        return 0

    HERE = Path(__file__).resolve().parent
    if self.simpson_in_use:
        accuracy_data = np.load(HERE / "accuracy_data_simpson.npz")
    else:
        accuracy_data = np.load(HERE / "accuracy_data_trapezoid.npz")

    Ns_n_bins = accuracy_data["Ns_n_bins"]
    rel_error_04 = accuracy_data["rel_error_04"]
    rel_error_07 = accuracy_data["rel_error_07"]
    rel_error_10 = accuracy_data["rel_error_10"]

    if self.opts["order"] == 4:
        rel_error = rel_error_04
    elif self.opts["order"] == 7:
        rel_error = rel_error_07
    elif self.opts["order"] == 10:
        rel_error = rel_error_10

    # Negative n_bin is equivalent to n_bin = N, see algorithm.py:
    n_bin = self.opts["n_bin"]
    if n_bin < 0:
        n_bin = self.opts["N"]

    # n_bin<4 throws an error in the interpolation anyways:
    mask = Ns_n_bins[:, 1] >= 4
    points = Ns_n_bins[mask, :]

    estimates = []
    for i, J in enumerate(self.Js):
        if i != 0:
            values = rel_error[:, i - 1, :].reshape(-1)[mask]
            err_func = scipy.interpolate.LinearNDInterpolator(
                np.log2(points), np.log10(values)
            )

            estimate = 10 ** err_func(
                np.log2(self.opts["N"]),
                np.log2(n_bin),
            )
            estimates.append(float(estimate))
            self.Js_errors[i] = abs(J * estimate)

            if np.isnan(self.Js_errors[i]):
                warn(
                    "Tuple (N, n_bin) outside range that has been tested for "
                    "accuracy. PyToF provides no error estimates."
                )

    _check_relaxation(self, estimates)


def _check_relaxation(tof, estimates):
    """
    Warns if the last relaxation is not good enough for the estimates.
    """

    if tof._last_relaxation is None:
        return

    converged, tolerance, name = tof._last_relaxation

    if not converged:
        warn(
            "The last relaxation did not converge: the error estimates do not "
            "apply and the true errors may be much larger.",
            AccuracyWarning,
            stacklevel=3,
        )

    if not estimates or np.all(np.isnan(estimates)):
        return

    smallest = np.nanmin(estimates)
    if tolerance > TIGHT_TOLERANCE and tolerance > smallest / 10:
        warn(
            "{name} = {tolerance:.0e} is too loose for errors down to "
            "{smallest:.0e}: the true errors may be much larger. Tighten the "
            "tolerances and relax again.",
            AccuracyWarning,
            stacklevel=3,
            name=name,
            tolerance=tolerance,
            smallest=smallest,
        )


def _record_relaxation(tof, converged, names):
    """
    Stores convergence and loosest tolerance for get_Js_errors().
    """

    name = max(names, key=lambda key: tof.opts[key])
    tof._last_relaxation = (bool(converged), tof.opts[name], name)


def get_r_l_mu(self, mu):
    """
    This function returns an array with shape (self.opts['N'], length(mu))
    that stores the values of r_l_mu that is defined in equation (B.1) from
    arXiv:1708.06177v1 for each l and each mu.

    mu: Array of cos(theta) values where theta is the colatitude.
    """

    # Calculate array with r_l(mu):
    r_l_mu = 1

    for i in range(len(self.figure_functions)):
        r_l_mu = r_l_mu + np.outer(
            self.figure_functions[i],
            np.polynomial.legendre.Legendre.basis(2 * i)(mu),
        )

    return r_l_mu * np.outer(self.li, np.ones_like(mu))


def get_U_l_mu(self, mu):
    """
    This function returns an array with shape (self.opts['N'], length(mu))
    that stores the values of the potential U that is defined in equation (B.3)
    from arXiv:1708.06177v1 for each l and each mu. As for self.U, the sign is
    such that the potential of a point mass is -GM/r.

    mu: Array of cos(theta) values where theta is the colatitude.
    """

    return (
        -self.opts["G"]
        * self.opts["M_phys"]
        / self.li[0] ** 3
        * np.outer(self.li**2 * self.A0, np.ones_like(mu))
    )


def get_NMoI(self, N=1000):
    """
    This function returns a float that represents the value of the normalized
    moment of inertia.

    N: Number of mu points to use in the integration.
    """

    # Define variables to integrate over:
    mu = np.linspace(-1, 1, N)
    mu_2D = np.outer(np.ones_like(self.li), mu)
    r_l_mu = get_r_l_mu(self, mu)

    # Change of variables in integration:
    dr_dl = np.gradient(r_l_mu, self.li, mu, edge_order=2)[0]

    # Perform integrations:
    integrand_l_theta = (
        2
        * np.pi
        * np.outer(self.rhoi, np.ones_like(mu))
        * r_l_mu**2
        * (1 - mu_2D**2)
        * r_l_mu**2
        * dr_dl
    )  # dmu dl

    if not np.allclose(np.diff(self.li), np.diff(self.li)[0]):
        warn(
            "Mean levels surfaces are not equidistant! NMoI integration "
            "will be inaccurate."
        )

    integrand_l = scipy.integrate.simpson(integrand_l_theta, x=mu, axis=1)
    MoI = -scipy.integrate.simpson(integrand_l, x=self.li)  # minus sign due
    # to integration from outside to inside
    NMoI = MoI / (_mass_int(self) * self.li[0] ** 2)

    return NMoI


def get_Kn(self, n, bs=None, rtol=None, atol=None):
    """
    This function returns arrays l, T_n and K_n. K_n(l) is the Love function
    of n-th degree based on solving a differential equation for T_n(l).

    n: An integer greater or equal to two, determines Love function degree.
    bs: An array that contains the radii of all density discontinuities
        inside the planet.
    rtol, atol: Tolerances of scipy.integrate.solve_ivp.
    """

    # Assure that the potential has been calculated for the current density
    # distribution:
    _pressurize(self)

    # Get smallest and largest radius:
    l0 = self.li[-1]
    R = self.li[0]
    if not l0 < R:
        raise ValueError(
            "The level surfaces must be ordered from the outside (li[0]) "
            "inwards, but li[-1] is not smaller than li[0]."
        )

    # Define array with all radii where boundary conditions apply:
    if bs is None:
        bs = np.array([l0, R])
    else:
        bs = np.concatenate(
            (np.atleast_1d(l0), np.sort(np.atleast_1d(bs)), np.atleast_1d(R))
        )

    # Grid index and size of every density jump:
    jumps = []
    for b in bs[1:-1]:
        k = np.argmin(np.abs(self.li - b))
        jumps.append(
            (
                k,
                max(
                    self.rhoi[k] - self.rhoi[k - 1],
                    self.rhoi[k + 1] - self.rhoi[k],
                ),
            )
        )

    # Derivatives of density (without the jumps) and potential:
    drho = np.gradient(self.rhoi, self.li)
    for k, _ in jumps:
        drho[k - 1 : k + 2] = 0.0
    rho_prime = scipy.interpolate.interp1d(self.li[::-1], drho[::-1])
    # Gravitational acceleration g = dU/dl, positive since U increases
    # outwards:
    g = scipy.interpolate.interp1d(
        self.li[::-1], np.gradient(self.U, self.li)[::-1]
    )

    # Tolerances only if given, so that None means the SciPy defaults:
    tolerances = {
        key: value
        for key, value in (("rtol", rtol), ("atol", atol))
        if value is not None
    }

    # Define right-hand side of the differential equation:
    # (1D, 2nd order) -> (2D, 1st order)
    def rhs(t, y):
        Q = (
            4 * np.pi * self.opts["G"] * rho_prime(t) / g(t)
            + n * (n + 1) / t**2
        )
        return [y[1], Q * y[0] - 2 / t * y[1]]

    # Initial condition:
    y0 = [1.0, n / l0]

    # Solve first part of the differential equation:
    sol = scipy.integrate.solve_ivp(
        rhs,
        (bs[0], bs[1]),
        y0,
        max_step=(R - l0) / self.opts["N"],
        **tolerances,
    )

    # Store solutions:
    levels = sol.t
    T_n = sol.y[0]
    T_n_prime = sol.y[1]

    # Solve further parts of the differential equation, if there are any:
    for i in range(1, len(bs) - 1):
        delta_rho = jumps[i - 1][1]
        say(
            self.opts["verbosity"],
            2,
            "Boundary condition applied at a radius of l/R={radius:.2f} "
            "with a density jump of {jump:.2e} kg m^-3.",
            radius=bs[i] / R,
            jump=delta_rho,
        )

        # Initial condition:
        y0 = [
            T_n[-1],
            T_n_prime[-1]
            - 4 * np.pi * self.opts["G"] * delta_rho * T_n[-1] / g(bs[i]),
        ]

        # Solve further parts of the differential equation:
        sol = scipy.integrate.solve_ivp(
            rhs,
            (bs[i], bs[i + 1]),
            y0,
            max_step=(R - l0) / self.opts["N"],
            **tolerances,
        )

        # Store solutions:
        levels = np.concatenate((levels, sol.t))
        T_n = np.concatenate((T_n, sol.y[0]))
        T_n_prime = np.concatenate((T_n_prime, sol.y[1]))

    # Apply final boundary condition. If the density is not zero at the
    # surface, T_n' jumps there as well, by the same condition as inside:
    jump_surface = (
        4 * np.pi * self.opts["G"] * self.rhoi[0] * sol.y[0, -1] / g(R)
    )
    T_n_prime_outside = sol.y[1, -1] - jump_surface
    scale = (
        (2 * n + 1) * g(R) / (T_n_prime_outside + (n + 1) * sol.y[0, -1] / R)
    )
    T_n *= scale
    T_n_prime *= scale

    # Calculate Love function:
    K_n = (T_n / R / g(R)) * (R / levels) ** n - 1

    return levels, T_n, K_n


def set_barotrope(self, fun):
    """
    This function allows the user to internally set the function relating the
    density self.rhoi to the pressure self.Pi via self.rhoi =
    fun(self.Pi, param).

    fun: Function handle for the barotrope model.
    """

    # Set function:
    self.barotrope = fun


def _check_radius_consistency(tof):
    """
    Warns if the calculated radius differs from opts['R_phys'].
    """

    kind = tof.opts["R_phys"][1]
    ratio = {
        "equatorial": tof.R_eq_to_R_m,
        "polar": tof.R_po_to_R_m,
    }.get(kind)

    if ratio is None:  # 'mean' is consistent by construction
        return

    given = tof.opts["R_phys"][0]
    calculated = ratio * tof.li[0]

    if not np.isclose(calculated, given):
        warn(
            "Your provided {which} radius is not consistent with the shape of "
            "the planet calculated by PyToF! Your value: {given:.5e} / PyToF "
            "value: {calculated:.5e}",
            PyToFWarning,
            stacklevel=3,
            which=kind,
            given=given,
            calculated=calculated,
        )


def _check_inputs_set(tof, names, method):
    """
    Warns if an input has not been set since reset().
    """

    untouched = []
    for name in names:
        defaults = getattr(tof, "_untouched", {})
        original, values = defaults.get(name, (None, None))
        current = getattr(tof, name)
        if current is original and np.array_equal(current, values):
            untouched.append(f"ToF.{name}")

    if untouched:
        warn(
            "{method}() is using the default value of {names}. Set these "
            "to relax your own planet.",
            PyToFWarning,
            stacklevel=3,
            method=method,
            names=", ".join(untouched),
        )


def _relax_to_shape(tof, maxiter="default"):
    """
    Runs algorithm.Algorithm and stores the results in tof.
    """

    # Initialize variables:
    # algorithm.py reads 12 entries, a shorter Cs means that the rest is zero:
    Cs = tof.opts["Cs"]
    alphas = np.zeros(max(12, len(Cs)))

    if maxiter == "default":
        maxiter = tof.opts["max_iter_relax_shape"]

    # Convert C_2i (option Cs) to the unitless alpha_2i:
    if np.any(tof.opts["Cs"]):
        for i in range(len(Cs)):
            alphas[i] = (
                2
                * (i + 1)
                * (tof.li[0]) ** (2 * i)
                * tof.opts["Cs"][i]
                / (
                    (tof.m_rot_calc * tof.opts["G"] * tof.opts["M_phys"])
                    / tof.li[0] ** 3
                )
                / tof.opts["R_ref"] ** (2 * (i + 1))
            )

    # Measure ToF performance:
    tic = time.time()

    # Implement the Theory of Figures:
    tof.Js, out = algorithm.Algorithm(
        tof.li,
        tof.rhoi,
        tof.m_rot_calc,
        order=tof.opts["order"],
        n_bin=tof.opts["n_bin"],
        tol=tof.opts["dJ_tol"],
        maxiter=maxiter,
        verbosity=tof.opts["verbosity"],
        debug_plot=tof.opts["debug_plot"],
        debug_label=getattr(tof, "_debug_label", None) or "relax_to_shape",
        debug_primed=tof.opts["debug_primed"],
        simpson_check=tof.opts["simpson_check"],
        R_ref=tof.opts["R_ref"],
        # algorithm.py wants the innermost level surface first:
        ss_initial=[np.flip(s) for s in tof.figure_functions],
        alphas=alphas,
        use_simpson=tof.simpson_in_use,
    )

    # Measure ToF performance (reported by the callers):
    out.seconds = time.time() - tic

    # Save results, ordered from the outside inwards like li:
    tof.A0 = np.flip(out.A0)
    tof.figure_functions = [np.flip(s) for s in out.ss]
    tof.volume_integrals = [np.flip(S) for S in out.SS]
    tof.R_eq_to_R_m = out.R_eq_to_R_m
    tof.R_po_to_R_m = out.R_po_to_R_m
    if tof.simpson_in_use and not out.use_simpson:
        tof._simpson_failed = True

    return out


def relax_to_shape(self, check_consistency=True, maxiter="default"):
    """
    Calls Algorithm from algorithm.py until either the accuray given by
    self.opts['dJ_tol'] is fulfilled or maxiter is reached.

    check_consistency:  If True, checks whether the user provided radius is
                        consistent with the shape of the planet calculated by
                        PyToF
    maxiter:            Maximum number of iterations to perform. If "default",
                        uses the self.opts['max_iter_relax_shape'] value.
    """

    _check_inputs_set(self, ("li", "rhoi", "m_rot_calc"), "relax_to_shape")
    out = _relax_to_shape(self, maxiter)
    _record_relaxation(self, out.converged, ("dJ_tol",))

    say(
        self.opts["verbosity"],
        1,
        "Relaxing to shape finished after {iterations} iterations: "
        "dJ = {dJ:.1e}.",
        iterations=out.it + 1,
        dJ=out.dJ_max,
    )
    say(
        self.opts["verbosity"],
        2,
        "Relaxing to shape done in {seconds:.2e} seconds.",
        seconds=out.seconds,
    )

    if not out.converged:
        warn(
            "Theory of Figures did not converge: max(dJs) = {dJ:.0e} > "
            "{tol:.0e} = dJ_tol after maxiter = {maxiter} iterations.",
            ConvergenceWarning,
            dJ=out.dJ_max,
            tol=self.opts["dJ_tol"],
            maxiter=out.it + 1,
        )

    if check_consistency:
        _check_radius_consistency(self)

    return out.it


def _relax(self, update_densities, max_iter_name, name):
    """
    Shared iteration of relax_to_barotrope() and relax_to_density().
    """

    # Measure ToF performance:
    tic = time.time()

    # Only relevant if debug plots are activated:
    self._debug_name = name
    self._debug_history = []
    self._debug_iteration = 0
    self._debug_label = f"relax_to_{name}, start"
    self.history = history = ConvergenceHistory(name)

    # Call relax_to_shape() and ensure consistency for the first time:
    _relax_to_shape(self, maxiter=2)
    _ensure_consistency(self)
    iteration = 1

    # Converge on gravitational moments:
    while iteration < self.opts[max_iter_name]:
        # Store old gravitational moment values:
        old_Js = self.Js

        # Define iteration counter for density loop:
        IterUpdate = 1
        n_updates = 0

        self._debug_iteration = iteration
        self._debug_label = f"relax_to_{name}, iteration {iteration}"

        # Converge on densities (without an atmosphere this loop ends after
        # one iteration for relax_to_density()):
        while IterUpdate < self.opts["max_iter_density_update"]:
            # Store old values:
            old_rho = self.rhoi

            update_densities(self)
            n_updates += 1
            if iteration == SURFACE_CHECK_ITERATION and n_updates == 1:
                _check_surface_slope(self)

            # Update drho, ignore first entry to avoid possible division by
            # zero:
            drho = np.max(np.abs(self.rhoi[1:] / old_rho[1:] - 1))

            # Check convergence:
            if drho < self.opts["drho_tol"]:
                break

            # Update iteration parameter:
            IterUpdate += 1

        # Warning if not converged:
        if IterUpdate == self.opts["max_iter_density_update"]:
            _warn_not_converged_drho(self, drho)

        # Call relax_to_shape():
        shape = _relax_to_shape(self, maxiter=2)

        # Store old values:
        old_m = self.m_rot_calc
        old_rho = self.rhoi

        # Ensure consistency:
        _ensure_consistency(self)

        # Check convergence, and address division by zero issues:
        if old_m != 0:
            drot = np.abs(self.m_rot_calc / old_m - 1)
        else:
            drot = 0.0

        mask = ~np.logical_and(self.Js == 0, old_Js == 0)

        dJs = np.max(np.abs(self.Js[mask] / old_Js[mask] - 1))
        drho = np.max(np.abs(self.rhoi[1:] / old_rho[1:] - 1))

        if self.opts["debug_plot"]:
            from PyToF.debug_plots import debug_relax_plot

            debug_relax_plot(self, convergence=(drot, dJs, drho))

        history.record(self.Js, drot, dJs, drho)

        say(
            self.opts["verbosity"],
            3,
            "Iteration {iteration}: drot = {drot:.1e}, dJ = {dJs:.1e}, "
            "drho = {drho:.1e}; {n_updates} density updates, {n_shape} shape "
            "iterations in {seconds:.2e} seconds.",
            iteration=iteration,
            drot=drot,
            dJs=dJs,
            drho=drho,
            n_updates=n_updates,
            n_shape=shape.it + 1,
            seconds=shape.seconds,
        )

        if (
            drot < self.opts["drot_tol"]
            and dJs < self.opts["dJ_tol"]
            and drho < self.opts["drho_tol"]
        ):
            history.converged = True
            break

        # Update iteration parameter:
        iteration += 1

    # Measure ToF performance:
    toc = time.time()
    self._debug_label = None
    history.simpson_failed = self._simpson_failed
    _record_relaxation(
        self, history.converged, ("dJ_tol", "drot_tol", "drho_tol")
    )

    # Warning if not converged:
    if iteration == self.opts[max_iter_name]:
        _warn_not_converged(self, drot, dJs, drho, max_iter_name)

    if self.opts["use_atmosphere"]:
        _check_atmosphere(self)

    # Verbosity output:
    say(
        self.opts["verbosity"],
        1,
        "Relaxing to {name} finished after {iterations} iterations: "
        "drot = {drot:.1e}, dJ = {dJs:.1e}, drho = {drho:.1e}.",
        name=name,
        iterations=iteration,
        drot=drot,
        dJs=dJs,
        drho=drho,
    )
    say(
        self.opts["verbosity"],
        2,
        "Relaxing to {name} done in {seconds:.2e} seconds.",
        name=name,
        seconds=toc - tic,
    )

    return iteration


def _update_densities_given(tof):
    """
    Update step of relax_to_density().
    """

    # Calculates the pressure values according to hydrostatic equilibrium:
    _pressurize(tof)

    # Optional, use a provided atmospheric model:
    if tof.opts["use_atmosphere"]:
        _apply_atmosphere(tof)

    # Ensure physical mass stays unaffacted:
    _fixmass(tof)


def relax_to_barotrope(self):
    """
    Calls relax_to_shape() and _update_densities_barotrope() until either the
    accuray given by self.opts['dJ_tol'], self.opts['drot_tol'] and
    self.opts['drho_tol'] is fulfilled or
    self.opts['max_iter_relax_barotrope'] is reached.
    """

    return _relax(
        self,
        _update_densities_barotrope,
        "max_iter_relax_barotrope",
        "barotrope",
    )


def relax_to_density(self):
    """
    Calls relax_to_shape() until either the accuray given by
    self.opts['dJ_tol'], self.opts['drot_tol'] and
    self.opts['drho_tol'] is fulfilled or
    self.opts['max_iter_relax_density'] is reached.
    """

    _check_inputs_set(self, ("li", "rhoi"), "relax_to_density")

    return _relax(
        self, _update_densities_given, "max_iter_relax_density", "density"
    )
