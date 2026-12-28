"""
Reference solutions from the literature.
"""

import numpy as np
import scipy.special

JUPITER_RADIUS = (
    71492000.0  # m, equatorial radius used for the J_2n of Jupiter
)

# J_2 of Jupiter (Juno) without the tide, (value, sigma), Durante et al.
# (2020), doi:10.1029/2019GL086572, as in arXiv:2401.12166.
JUNO_J2 = (14696.5063e-6, 0.0006e-6)

# J_2 of Saturn (Cassini) with the tide, (value, sigma), Iess et al. (2019),
# doi:10.1126/science.aat2965
SATURN_J2_RADIUS = 60330000.0  # m
CASSINI_J2 = (16290.573e-6, 0.028e-6)

# Rotating n=1 polytrope, Bessel solution [R_eq/R, J2, ..., J20] of Wisdom &
# Hubbard (2016), doi:10.1016/j.icarus.2015.12.030. R is the angular mean
# radius, so R_eq/R = X.R_eq_to_R_m / (1 + s0).
Bessel = np.array(
    [
        1.022875431133174e0,
        1.398851089834702e-2,
        -5.318281001092907e-4,
        3.011832290533641e-5,
        -2.132115710725050e-6,
        1.740671195871128e-7,
        -1.568219505602588e-8,
        1.518099230068580e-9,
        -1.551985393081485e-10,
        1.655948019619652e-11,
        -1.829544870258362e-12,
    ]
)

# Same paper: CMS results for the wind profiles DR2 and DR3.
CMSDR2 = np.array(
    [
        np.nan,
        1.399685529663848e-2,
        -5.358080750264726e-4,
        3.159100841281628e-5,
        -2.626580737287536e-6,
        2.745394255627955e-7,
        -3.247718410175606e-8,
        4.106439257702602e-9,
        -5.430942499498113e-10,
        7.456525895586537e-11,
        -1.057232912152619e-11,
    ]
)
CMSDR3 = np.array(
    [
        np.nan,
        1.399739489765669e-2,
        -5.358967290243679e-4,
        3.163072519976169e-5,
        -2.715682955893595e-6,
        3.482051102658201e-7,
        1.908012504014946e-8,
        -1.019589599416940e-7,
        1.028205395308815e-7,
        -2.636937795839493e-8,
        -3.593890869111017e-8,
    ]
)

# C_2i of DR2 and DR3 in m^2 s^-2 (option Cs of PyToF):
CS_DR2 = (
    np.array(
        [
            -5.8954166431924311100e-2,
            4.6123389620922838894e-1,
            -1.0426642770099761037e0,
            8.3030636453130002295e-1,
        ]
    )
    * 1e6
)
CS_DR3 = (
    np.array(
        [
            -5.4553556626624011283e-1,
            2.0659730767589977063e1,
            -2.9751201811994826585e2,
            2.1388899216795743996e3,
            -8.7087211563139935606e3,
            2.1342828803262666042e4,
            -3.2058440847282883624e4,
            2.8850390979208579665e4,
            -1.4264411879490267893e4,
            2.9770389071934714593e3,
        ]
    )
    * 1e6
)


def Cs_array(Cs):
    """Pad a list of the C_2i with zeros to the length PyToF expects (12)."""
    out = np.zeros(12)
    out[: len(Cs)] = Cs
    return out


# Normalized moment of inertia of spheres:
NMOI_SPHERE_CONSTANT_DENSITY = 2 / 5
NMOI_SPHERE_LINEAR_DENSITY = 4 / 15  # rho = rho_c * r / R


# Love functions K_n of analytical density profiles,
# Gavrilov, Zharkov & Leontev (1976), Soviet Astronomy 19, 618. x = r/R.


def two_layer_k2(r_core, rho_core, rho_mantle, radius=1.0):
    """
    k_2 of a two-layer planet, Eq. (2) of Consorzi et al. (2023),
    doi:10.1051/0004-6361/202346352, divided there by 3/2.
    """

    z = r_core / radius
    a = (rho_core - rho_mantle) / rho_core
    return (
        1.5
        * 2
        * (5 + a * (5 * a * z**8 + 8 * (1 - a) * z**5 + 3 * a - 8))
        / (10 + a * (9 * z**5 * (a - 1) + 5 * z**3 * (5 - 3 * a) + 6 * a - 16))
    )


def love_cases(rho_mean, radius, G, n_terms=50):
    """
    Analytical rho, g, T_n and K_n of the three density profiles.
    """

    def _series(n, ratio, step, num_k, den_k):
        # P[i] = P[i-1] * Delta(k = i-1), the recurrence of the power series
        # solutions of the linear and quadratic profiles.
        P = np.ones(n_terms)
        for i in range(1, n_terms):
            P[i] = P[i - 1] * num_k(i - 1, n) / den_k(i - 1, n)
        i = np.arange(1, n_terms)
        denom = (2 * n + 1) + np.sum(ratio**i * (step * i + 2 * n + 1) * P[1:])
        return P, denom

    lin = (
        lambda n: _series(
            n,
            3 / 4,
            1,
            lambda k, n: k**2 + (2 * n + 1) * k - 4,
            lambda k, n: k**2 + (2 * n + 3) * k + 2 * (n + 1),
        ),
        3 / 4,
        1,
    )
    quad = (
        lambda n: _series(
            n,
            3 / 5,
            2,
            lambda k, n: 2 * k**2 + (2 * n + 1) * k - 5,
            lambda k, n: 2 * k**2 + (2 * n + 5) * k + 2 * n + 3,
        ),
        3 / 5,
        2,
    )

    def series_case(spec, g_func):
        build, ratio, step = spec

        def T(r, n):
            x = r / radius
            P, denom = build(n)
            C0 = (2 * n + 1) * g_func(radius) * radius / denom
            Ci = C0 * ratio ** np.arange(n_terms) * P
            return sum(Ci[i] * x ** (n + step * i) for i in range(n_terms))

        def K(r, n):
            x = r / radius
            P, denom = build(n)
            s = sum(
                ratio**i * P[i] * x ** (step * i) for i in range(1, n_terms)
            )
            return x**n * ((2 * n + 1) * (1.0 + s) / denom - 1.0)

        return T, K

    def g_linear(r):
        x = r / radius
        return 16 / 3 * np.pi * G * rho_mean * radius * x * (1 - 3 * x / 4)

    def g_quadratic(r):
        x = r / radius
        return 10 * np.pi * G * rho_mean * radius * x * (1 / 3 - x**2 / 5)

    def g_polytropic(r):
        x = r / radius

        def dsinc(y):  # derivative of sinc
            return (y * np.cos(y) - np.sin(y)) / y**2

        return (
            -4 / 3 * np.pi * G * radius**3 * rho_mean
            * dsinc(np.pi * x) * np.pi / radius**2
        )  # fmt: skip

    jv = scipy.special.jv

    def T_polytropic(r, n):
        x = r / radius
        return (
            (2 * n + 1) * radius * g_polytropic(radius)
            / (np.pi * jv(n - 0.5, np.pi))
            * x**-0.5 * jv(n + 0.5, np.pi * x)
        )  # fmt: skip

    def K_polytropic(r, n):
        x = r / radius
        return (2 * n + 1) * jv(n + 0.5, np.pi * x) / (
            np.pi * x**0.5 * jv(n - 0.5, np.pi)
        ) - x**n

    T_lin, K_lin = series_case(lin, g_linear)
    T_quad, K_quad = series_case(quad, g_quadratic)
    return {
        "linear": dict(
            rho=lambda r: 4 * rho_mean * (1 - r / radius),
            g=g_linear, T=T_lin, K=K_lin,
        ),
        "quadratic": dict(
            rho=lambda r: 2.5 * rho_mean * (1 - (r / radius) ** 2),
            g=g_quadratic, T=T_quad, K=K_quad,
        ),
        "polytropic": dict(
            rho=lambda r: np.pi**2 / 3 * rho_mean
            * np.sin(np.pi * r / radius) / (np.pi * r / radius),
            g=g_polytropic, T=T_polytropic, K=K_polytropic,
        ),
    }  # fmt: skip
