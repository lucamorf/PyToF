"""PyToF.decaying_winds: dJs of winds with depth, checked against ToF."""

import numpy as np
import pytest

from PyToF import ToF
from PyToF.decaying_winds import get_dJs_wind, wind_law
from PyToF.messages import ConvergenceWarning
from tests.cases import R_JUPITER, jupiter_polytrope

# Coefficients of the example profile u_cyl_two_term:
A, B = 102.0, 170.0  # m s^-1


def u_cyl_two_term(R, A=A, B=B):
    """
    u(s) = (A + 3B) s/R - 4B (s/R)^3 and du/ds.
    """
    a, b = A + 3 * B, 4 * B

    def u_cyl(s):
        sigma = s / R
        return a * sigma - b * sigma**3, (a - 3 * b * sigma**2) / R

    return u_cyl


@pytest.fixture(scope="module")
def model():
    return jupiter_polytrope(order=4, N=512)


def _cylindrical_Cs(X, eps):
    """
    Option Cs of the cylindrical wind eps * u_cyl_two_term.
    """
    R = X.opts["R_ref"]
    Omega = 2 * np.pi / X.opts["Period"]
    a, b = eps * (A + 3 * B), eps * 4 * B
    Cs = np.zeros(12)
    Cs[:3] = [
        Omega * R * a + a**2 / 2,
        -Omega * R * b / 2 - a * b / 2,
        b**2 / 6,
    ]
    return Cs


def _tof_with_wind(X0, Cs):
    """
    ToF with the density of X0 held fixed and the wind through Cs.
    """
    X = ToF(
        N=len(X0.li), order=X0.opts["order"], R_ref=X0.opts["R_ref"],
        Cs=Cs,
    )  # fmt: skip
    X.li, X.rhoi, X.m_rot_calc = X0.li.copy(), X0.rhoi.copy(), X0.m_rot_calc
    X.relax_to_density()
    return X


def _wind(H, eps=1.0, R=R_JUPITER):
    return wind_law(H, R, u_cyl_two_term(R, eps * A, eps * B))


def test_cylindrical_wind_agrees_with_tof(model):
    """
    The difference to ToF are the non-linear terms.
    """
    X0 = _tof_with_wind(model, np.zeros(12))
    tolerances = {0.05: (1e-3, 1e-2), 1.0: (1e-2, 0.25)}
    for eps, tol in tolerances.items():
        ref = _tof_with_wind(model, _cylindrical_Cs(model, eps)).Js
        ref = (ref - X0.Js)[1:3]
        dJs, _ = get_dJs_wind(X0, _wind(np.inf, eps))
        np.testing.assert_array_less(np.abs(dJs[1:3] / ref - 1), tol)


def test_closure_conditions_agree_with_tofs_renormalisation(model):
    """
    eps_R and eps_M agree with the rescaling of ToF.
    """
    X0 = _tof_with_wind(model, np.zeros(12))
    X = _tof_with_wind(model, _cylindrical_Cs(model, 0.2))
    _, out = get_dJs_wind(X0, _wind(np.inf, 0.2))
    middle = len(X.rhoi) // 2
    assert out["epsilon_R"] == pytest.approx(X.li[0] / X0.li[0] - 1, rel=1e-2)
    assert out["epsilon_M"] == pytest.approx(
        X.rhoi[middle] / X0.rhoi[middle] - 1, rel=1e-2
    )


def test_mass_is_conserved(model):
    for H in (0.05, 0.3, np.inf):
        _, out = get_dJs_wind(model, _wind(H))
        assert abs(out["mass_change"]) < 1e-6


def test_no_wind_no_change(model):
    dJs, out = get_dJs_wind(model, _wind(0.2, eps=0.0))
    np.testing.assert_allclose(dJs, 0, atol=1e-15)
    assert out["epsilon_R"] == 0


def test_dJs_are_linear_in_the_wind_amplitude_for_weak_winds(model):
    """The Coriolis term 2 Omega u dominates, so dJ(2 u) is about 2 dJ(u)."""
    dJ_1 = get_dJs_wind(model, _wind(0.3, 0.02))[0]
    dJ_2 = get_dJs_wind(model, _wind(0.3, 0.04))[0]
    np.testing.assert_allclose(dJ_2[1:4], 2 * dJ_1[1:4], rtol=2e-2)


def test_shallower_winds_change_J2_less(model):
    dJ2 = [get_dJs_wind(model, _wind(H))[0][1] for H in (0.05, 0.2, 1, np.inf)]
    assert np.all(np.diff(dJ2) > 0)


def test_result_is_converged_in_the_numerical_parameters(model):
    wind = _wind(0.2)
    ref = get_dJs_wind(model, wind)[0][1:4]
    for kwargs in (dict(N=1200), dict(nmu=160), dict(Lmax=12)):
        dJs = get_dJs_wind(model, wind, **kwargs)[0][1:4]
        np.testing.assert_allclose(dJs, ref, rtol=5e-4)


def test_depth_weight_defaults_to_the_wind_law(model):
    """g = exp((x - 1) / H) is used unless depth is given; g = 1 differs."""
    wind = _wind(0.1)
    default = get_dJs_wind(model, wind)[0][1]
    same = get_dJs_wind(model, wind, depth=wind.depth)[0][1]
    flat = get_dJs_wind(model, wind, depth=np.ones_like)[0][1]
    assert default == same
    assert abs(flat / default - 1) > 0.05


def test_wind_law_derivatives_match_finite_differences():
    R = R_JUPITER
    wind = wind_law(0.3, R, u_cyl_two_term(R))
    r = np.array([[0.4, 0.8, 0.99]]).T * R * np.ones((1, 5))
    mu = np.array([-0.7, -0.2, 0.1, 0.5, 0.9])
    u, u_r, u_mu = wind(r, mu)
    dr, dmu = 1e-5 * R, 1e-5
    np.testing.assert_allclose(
        u_r, (wind(r + dr, mu)[0] - wind(r - dr, mu)[0]) / (2 * dr), rtol=1e-5
    )
    np.testing.assert_allclose(
        u_mu,
        (wind(r, mu + dmu)[0] - wind(r, mu - dmu)[0]) / (2 * dmu),
        rtol=1e-5,
    )


def test_not_converged_warns(model):
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        get_dJs_wind(model, _wind(0.2), max_iter=1)


def test_invalid_input(model):
    X = ToF(N=64, R_ref=R_JUPITER)  # not relaxed
    with pytest.raises(ValueError, match="relaxed"):
        get_dJs_wind(X, _wind(0.2))
    with pytest.raises(ValueError, match="Lmax"):
        get_dJs_wind(model, _wind(0.2), Lmax=5)
