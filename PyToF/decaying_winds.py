########################################################
# Author of this version: Luca Morf - luca.morf@uzh.ch #
########################################################

import numpy as np
import scipy.integrate
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.polynomial import legendre as npl
from scipy.interpolate import CubicSpline

from PyToF.messages import ConvergenceWarning, warn

# Highest odd Legendre degree of the series of the wind forcing in mu:
FORCING_DEGREE = 45


def _P(n, mu):
    """
    Returns the Legendre polynomial P_n(mu).
    """

    return npl.legval(mu, np.eye(n + 1)[n])


def _dP(n, mu):
    """
    Returns the derivative of the Legendre polynomial P_n with respect to mu.
    """

    return npl.legval(mu, npl.legder(np.eye(n + 1)[n]))


def _project(f, mu, w, degrees):
    """
    Legendre coefficients of f[..., mu] by Gauss-Legendre quadrature.
    """

    return np.array([(2 * n + 1) / 2 * (f * _P(n, mu)) @ w for n in degrees])


def _fd_ops(x):
    """
    Second-order finite-difference operators D1 and D2 on the grid x.
    """

    h = np.diff(x)
    hm, hp = h[:-1], h[1:]
    z = np.zeros(1)
    D1 = sp.diags(
        [
            np.r_[-hp / (hm * (hm + hp)), z],
            np.r_[z, (hp - hm) / (hm * hp), z],
            np.r_[z, hm / (hp * (hm + hp))],
        ],
        [-1, 0, 1],
    ).tolil()
    D2 = sp.diags(
        [
            np.r_[2 / (hm * (hm + hp)), z],
            np.r_[z, -2 / (hm * hp), z],
            np.r_[z, 2 / (hp * (hm + hp))],
        ],
        [-1, 0, 1],
    )
    a, b = h[0], h[1]
    D1[0, :3] = [
        -(2 * a + b) / (a * (a + b)),
        (a + b) / (a * b),
        -a / (b * (a + b)),
    ]
    a, b = h[-1], h[-2]
    D1[-1, -3:] = [
        a / (b * (a + b)),
        -(a + b) / (a * b),
        (2 * a + b) / (a * (a + b)),
    ]

    return D1.tocsr(), D2.tocsr()


def _background(tof, nr=3001, nmu=64):
    """
    Angle-averaged density and potential of the relaxed model as splines in
    r / R_ref, and the mean density.
    """

    G, M, R = tof.opts["G"], tof.opts["M_phys"], tof.opts["R_ref"]
    Omega_squared = tof.m_rot_calc * G * M / tof.li[0] ** 3

    # Gauss-Legendre nodes and weights in mu:
    mu, w = npl.leggauss(nmu)
    r_grid = np.linspace(1e-4, 1, nr) * R

    # r(l, mu) with l ascending (tof.li runs from the outside inwards):
    r_levels = tof.get_r_l_mu(mu)[::-1]
    rho0, U = np.zeros((2, nr, nmu))

    # Interpolate the density and the potential from the level surfaces to the
    # Eulerian grid, use the exterior multipoles outside of the planet:
    for j in range(nmu):
        rho0[:, j] = np.interp(r_grid, r_levels[:, j], tof.rhoi[::-1], right=0)
        U_inside = np.interp(r_grid, r_levels[:, j], tof.U[::-1], right=np.nan)
        U_exterior = sum(
            G
            * M
            / r_grid
            * (R / r_grid) ** (2 * n)
            * tof.Js[n]
            * _P(2 * n, mu[j])
            for n in range(len(tof.Js))
        )
        U_exterior -= (
            0.5 * Omega_squared * (r_grid * np.sqrt(1 - mu[j] ** 2)) ** 2
        )
        U[:, j] = np.where(np.isnan(U_inside), U_exterior, U_inside)

    rho_bar = 3 * M / (4 * np.pi * R**3)
    rho0_tilde = CubicSpline(r_grid / R, rho0 @ w / 2 / rho_bar)
    phi0_tilde = CubicSpline(r_grid / R, U @ w / 2 / (G * M / R))

    return rho0_tilde, phi0_tilde, rho_bar


def _levels(tof, mu, w):
    """
    Background quantities on the level surfaces (l, mu), l ascending.
    """

    # The arrays of the ToF object run from the outside inwards, reverse them:
    li, r = tof.li[::-1], tof.get_r_l_mu(mu)[::-1]
    lv = dict(l=li, r=r, mu=mu, w=w, rho0=tof.rhoi[::-1])
    lv["rho0_l"] = np.gradient(lv["rho0"], li)
    lv["Phi0_l"] = np.gradient(tof.U[::-1], li)
    lv["r_l"] = np.gradient(r, li, axis=0)
    dP = np.array([_dP(2 * n, mu) for n in range(len(tof.figure_functions))])
    s_2n = np.array([f[::-1] for f in tof.figure_functions])
    lv["r_mu"] = li[:, None] * (s_2n.T @ dP)
    lv["rho0_r"] = lv["rho0_l"][:, None] / lv["r_l"]
    lv["rho0_mu"] = -lv["rho0_l"][:, None] * lv["r_mu"] / lv["r_l"]
    lv["vol_weight"] = r**2 * lv["r_l"] * w

    return lv


def _forcing(lv, wind, Omega, K=FORCING_DEGREE):
    """
    Forcing C(l, mu) of the thermal wind balance, from the equator to mu.
    """

    r, mu, w = lv["r"], lv["mu"], lv["w"]
    sin_theta, mu_2d = np.sqrt(1 - mu**2)[None, :], mu[None, :]
    u, u_r, u_mu = wind(r, mu)
    s = r * sin_theta
    # Azimuthal force per mass f and its derivatives (f_r at fixed mu, f_mu at
    # fixed r):
    f = 2 * Omega * u + u**2 / s
    f_r = 2 * Omega * u_r + 2 * u * u_r / s - u**2 / (s * r)
    f_mu = (
        2 * Omega * u_mu
        + 2 * u * u_mu / s
        + u**2 / s**2 * r * mu_2d / sin_theta
    )
    rho0 = lv["rho0"][:, None]
    F_r = lv["rho0_r"] * f + rho0 * f_r
    F_mu = lv["rho0_mu"] * f + rho0 * f_mu

    # The forcing G is odd in mu and expanded in odd Legendre polynomials:
    G = -(r / sin_theta) * (mu_2d * F_r + (1 - mu_2d**2) / r * F_mu)
    k = np.arange(1, K + 1, 2)

    # P_0 ... P_{K+1} at the nodes:
    P_values = npl.legvander(mu, K + 1)

    # Integral of P_k up to a constant, and its value at mu = 0, such that the
    # integral starts at the equator:
    Q_k = (P_values[:, k + 1] - P_values[:, k - 1]) / (2 * k + 1)
    P_values_0 = npl.legvander(0.0, K + 1)[0]
    Q_k_0 = (P_values_0[k + 1] - P_values_0[k - 1]) / (2 * k + 1)
    g_k = ((lv["r_l"] * G * w) @ P_values[:, k]) * (2 * k + 1) / 2

    return g_k @ (Q_k - Q_k_0).T


def _equator(f, lv):
    """
    Value at mu = 0 of an even function given on the mu nodes.
    """

    degrees = range(0, 12, 2)
    c_n = _project(f, lv["mu"], lv["w"], degrees)

    return sum(c * _P(n, 0.0) for c, n in zip(c_n, degrees, strict=True))


def _rho_prime(lv, Phi_prime, C, g=None):
    """
    Returns rho'(l, mu), epsilon_R and epsilon_M from Phi'. The level mean of
    rho' is fixed by keeping the mass and the equatorial radius, weighted by
    the depth profile g (None means g = 1).
    """

    li, vol_weight, rho0 = lv["l"], lv["vol_weight"], lv["rho0"]
    rho0_l, Phi0_l = lv["rho0_l"], lv["Phi0_l"]
    g = np.ones_like(li) if g is None else g
    S = rho0_l[:, None] * Phi_prime - C

    # Volume of the level (up to 2 pi dl) and the level mean <S>:
    V_l = vol_weight.sum(axis=1)
    S_mean = (S * vol_weight).sum(axis=1) / V_l
    rho_zero_mean = (S - S_mean[:, None]) / Phi0_l[:, None]

    # Level mean <r / r_l>:
    a = ((lv["r"] / lv["r_l"]) * vol_weight).sum(axis=1) / V_l

    # Mass condition (integrals over the level label with the simpson rule):
    K_mass = scipy.integrate.simpson(
        a * g * rho0_l * V_l, x=li
    ) / scipy.integrate.simpson(rho0 * g * V_l, x=li)
    epsilon_R = _equator(rho_zero_mean[-1], lv) / (
        a[-1] * rho0_l[-1] - K_mass * rho0[-1]
    )
    epsilon_M = K_mass * epsilon_R
    delta_rho = epsilon_M * rho0 * g - epsilon_R * a * g * rho0_l
    rho_prime = rho_zero_mean + delta_rho[:, None]

    return rho_prime, epsilon_R, epsilon_M


def _poisson_lus(x, kappa, degrees):
    """
    LU factors of the radial Poisson operator for every degree n, and the mask
    of the interior rows.
    """

    N = len(x)

    # The centre row is masked below, its value is irrelevant. Avoid 2 / 0 =
    # inf, since inf * 0 = nan:
    x_safe = x.copy()
    x_safe[0] = 1.0
    D1, D2 = _fd_ops(x)
    identity = sp.identity(N, format="csr")
    mask, first, last = np.ones(N), np.zeros(N), np.zeros(N)
    mask[[0, -1]], first[0], last[-1] = 0, 1, 1
    lus = []

    for n in degrees:
        A = D2 + sp.diags(2 / x_safe) @ D1 - sp.diags(n * (n + 1) / x_safe**2)
        A = A - (sp.diags(3 * kappa) if n >= 2 else 0)
        A = sp.diags(mask) @ A + sp.diags(first) @ (D1 if n == 0 else identity)
        A = A + sp.diags(last) @ (D1 + (n + 1) * identity)
        lus.append(spla.splu(sp.csc_matrix(A)))

    return lus, mask


def get_dJs_wind(
    tof, wind, N=600, Lmax=8, nmu=96, max_iter=60, tol=1e-9, depth=None
):
    """
    This function returns (dJs, out), the change of the gravitational harmonics
    caused by a zonal wind u(r, mu) to first order (thermal wind) and the
    perturbation fields. The wind must be symmetric about the equator, and the
    density at the outer level surface must be small.

    tof:      ToF object with a relaxed model without wind.
    wind:     Function wind(r, mu) -> (u, du/dr, du/dmu) in m s^-1, see
              wind_law.
    N:        Number of radial points of the Poisson grid.
    Lmax:     Highest Legendre degree (even).
    nmu:      Number of Gauss-Legendre points in mu.
    max_iter: Maximum number of iterations.
    tol:      Relative change of Phi' at which the iteration stops.
    depth:    Weight g(l / l_max) of the interior adjustment, None uses
              wind.depth or g = 1.

    dJs[n] is the shift of J_2n: add it as tof.Js[: len(dJs)] + dJs.
    """

    # U is zero as long as the model is in the initial state from reset():
    if not np.any(tof.U):
        raise ValueError(
            "get_dJs_wind needs the potential of a relaxed model: call "
            "relax_to_barotrope() or relax_to_density() first "
            "(relax_to_shape() does not calculate it)."
        )
    if Lmax < 2 or Lmax % 2:
        raise ValueError(f"Lmax must be an even integer >= 2, not {Lmax!r}.")
    if N < 10 or nmu < 4 or max_iter < 1:
        raise ValueError(
            "N must be >= 10, nmu >= 4 and max_iter >= 1, not "
            f"{N!r}, {nmu!r}, {max_iter!r}."
        )

    G, M, R = tof.opts["G"], tof.opts["M_phys"], tof.opts["R_ref"]
    Omega = np.sqrt(tof.m_rot_calc * G * M / tof.li[0] ** 3)
    rho0_tilde, phi0_tilde, rho_bar = _background(tof)

    # Gauss-Legendre quadrature in mu, see _background:
    mu, w = npl.leggauss(nmu)
    lv = _levels(tof, mu, w)
    C = _forcing(lv, wind, Omega)
    r = lv["r"]
    degrees = list(range(0, Lmax + 1, 2))

    # Weight of the interior adjustment:
    depth = depth if depth is not None else getattr(wind, "depth", None)
    g = None if depth is None else depth(lv["l"] / lv["l"][-1])

    # Radial grid (clustered at the surface) and Poisson operators:
    x = 1 - (1 - np.linspace(0, 1, N)) ** 2
    x_edges = np.r_[0, (x[1:] + x[:-1]) / 2, 1]

    # Mean slope of rho0 in each cell, which stays finite at density jumps:
    rho0_tilde_x = np.diff(rho0_tilde(x_edges)) / np.diff(x_edges)

    # Dimensionless gravity. kappa[0] is unused (the centre row is masked), 0
    # avoids 0 / 0:
    g_tilde = phi0_tilde.derivative()
    kappa = np.r_[0.0, rho0_tilde_x[1:] / g_tilde(x[1:])]
    lus, mask = _poisson_lus(x, kappa, degrees)

    # Legendre polynomials at the nodes, shape (nmu, len(degrees)):
    P_n_mu = np.array([_P(n, mu) for n in degrees]).T

    def phi_to_lag(phi_tilde):
        """
        Returns Phi'(l, mu) in SI units from the coefficients phi_tilde_n(x).
        """

        spline = CubicSpline(x * R, (phi_tilde * G * M / R).T)

        return np.einsum("ijn,jn->ij", spline(np.minimum(r, R)), P_n_mu)

    def lag_to_euler(rho_prime):
        """
        Coefficients rho_tilde_n(x) from rho'(l, mu), mass conserving.
        """

        rho_euler = np.zeros((N, nmu))

        # The cumulative integral over r is interpolated at the cell edges,
        # its difference is the cell average:
        for q in range(nmu):
            F = np.r_[
                0,
                scipy.integrate.cumulative_trapezoid(rho_prime[:, q], r[:, q]),
            ]
            F_edges = np.interp(x_edges * R, r[:, q], F, left=0, right=F[-1])
            rho_euler[:, q] = np.diff(F_edges) / np.diff(x_edges * R)

        return _project(rho_euler, mu, w, degrees) / rho_bar

    # Fixed-point iteration Phi' -> rho' -> Phi':
    phi_tilde = np.zeros((len(degrees), N))
    n_iter = 0
    for _ in range(max_iter):
        n_iter += 1
        rho_tilde_n = lag_to_euler(
            _rho_prime(lv, phi_to_lag(phi_tilde), C, g)[0]
        )
        phi_new = np.array(
            [
                lu.solve(
                    (3 * rho_n - (3 * kappa * phi_n if n >= 2 else 0)) * mask
                )
                for lu, rho_n, phi_n, n in zip(
                    lus, rho_tilde_n, phi_tilde, degrees, strict=True
                )
            ]
        )
        change = np.max(np.abs(phi_new - phi_tilde)) / max(
            np.max(np.abs(phi_new)), 1e-300
        )
        phi_tilde = phi_new
        if change < tol:
            break
    else:
        warn(
            "get_dJs_wind: Phi' did not converge in {max_iter} iterations "
            "(relative change {change:.1e}, tol = {tol:.1e}).",
            ConvergenceWarning,
            max_iter=max_iter,
            change=change,
            tol=tol,
        )

    # Final density change for the converged potential:
    rho_prime, epsilon_R, epsilon_M = _rho_prime(
        lv, phi_to_lag(phi_tilde), C, g
    )
    rho_tilde_n = lag_to_euler(rho_prime)
    dJs = np.zeros(Lmax // 2 + 1)

    # J_2n is the exterior coefficient of the potential at the surface:
    dJs[1:] = phi_tilde[1:, -1]
    out = dict(
        x=x,
        degrees=degrees,
        rho_tilde_n=rho_tilde_n,
        phi_tilde_n=phi_tilde,
        rho_prime=rho_prime,
        epsilon_R=epsilon_R,
        epsilon_M=epsilon_M,
        n_iter=n_iter,
        mass_change=3 * scipy.integrate.simpson(rho_tilde_n[0] * x**2, x=x),
    )

    return dJs, out


def wind_law(H, R, u_cyl):
    """
    Returns the wind u_cyl(r sin(theta)) * exp((r / R - 1) / H) as a function
    wind(r, mu) -> (u, du/dr, du/dmu) for get_dJs_wind.

    H:     Decay depth in units of R, np.inf gives the cylindrical wind.
    R:     Radius in m (tof.opts["R_ref"]).
    u_cyl: Function s -> (u_cyl, du_cyl/ds), s in m.
    """

    def wind(r, mu):
        sin_theta, mu_2d = np.sqrt(1 - mu**2)[None, :], mu[None, :]
        u_s, du_ds = u_cyl(r * sin_theta)

        # Decay with depth:
        E = np.exp((r / R - 1) / H)

        # Chain rule with ds/dr = sin(theta) and ds/dmu = -r mu / sin(theta),
        # E is multiplied below:
        u_r = du_ds * sin_theta + u_s / (H * R)
        u_mu = -du_ds * r * mu_2d / sin_theta

        return u_s * E, u_r * E, u_mu * E

    wind.depth = lambda x: np.exp((x - 1) / H)

    return wind
