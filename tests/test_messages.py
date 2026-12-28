"""Console output: verbosity levels, colours, and warnings."""

import warnings

import numpy as np
import pytest

from PyToF import ToF
from PyToF.messages import (
    AccuracyWarning,
    ConvergenceWarning,
    PyToFWarning,
    format_message,
    say,
    warn,
)
from tests.cases import jupiter_polytrope, polytrope_n1, uniform_sphere

ESC = "\033["


# ---------------------------------------------------------------- formatting


def test_format_plain():
    assert format_message("x = {x:.1e}!", x=1234.5) == "x = 1.2e+03!"


def test_format_colour_highlights_only_the_fields():
    out = format_message("a {x} b", colour=True, kind="warn", x=7)
    assert out.startswith("\033[91m")  # warn colour
    assert "\033[93m7\033[91m" in out  # count highlighted, base restored
    assert out.endswith("\033[0m")


def test_format_colour_distinguishes_counts_from_results():
    out = format_message("{n} steps, J = {j:.1e}", colour=True, n=7, j=0.5)
    assert "\033[93m7" in out  # integer
    assert "\033[96m5.0e-01" in out  # float


def test_info_text_stays_plain_and_only_numbers_are_coloured():
    out = format_message("see {name}: {n}", colour=True, name="shape", n=3)
    assert out.startswith("see shape: ")  # no colour before the number
    assert "\033[93m3\033[0m" in out


def test_format_colour_keeps_format_spec_and_literal_braces():
    out = format_message("{{{x:.2f}}}", colour=True, x=1.0)
    assert "{" in out and "1.00" in out and "}" in out


# ------------------------------------------------------------- say / levels


@pytest.mark.parametrize(
    "verbosity, shown", [(0, False), (1, True), (2, True)]
)
def test_say_respects_level(capsys, verbosity, shown):
    say(verbosity, 1, "hello {n}", n=3)
    assert ("hello 3" in capsys.readouterr().out) is shown


def test_no_colour_codes_when_output_is_not_a_terminal(capsys):
    say(5, 1, "value {v}", v=1)
    assert ESC not in capsys.readouterr().out


def test_force_colour(capsys, monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")
    say(5, 1, "value {v}", v=1)
    assert ESC in capsys.readouterr().out


def test_no_colour_wins(capsys, monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("NO_COLOR", "1")
    say(5, 1, "value {v}", v=1)
    assert ESC not in capsys.readouterr().out


# ------------------------------------------------------------------ warnings


def _library_function():
    warn("n={n}", n=3)


def test_warn_uses_category_and_points_at_the_user():
    # Like a library function: the warning is attributed to whoever called it.
    with pytest.warns(PyToFWarning, match="n=3") as record:
        _library_function()
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    "verbosity, expected",
    [
        (0, []),
        (1, ["Relaxing to barotrope finished after"]),
        (2, ["Relaxing to barotrope finished after", "barotrope done in"]),
        (
            3,
            [
                "Relaxing to barotrope finished after",
                "barotrope done in",
                "Iteration 1: drot",
                "Renormalized the radii",
            ],
        ),
    ],
)
def test_messages_by_verbosity(capsys, verbosity, expected):
    jupiter_polytrope(4, 64, verbosity=verbosity)
    out = capsys.readouterr().out
    for text in expected:
        assert text in out
    if verbosity < 2:
        assert "done in" not in out
    if verbosity < 3:
        assert "Iteration" not in out and "Renormalized" not in out


@pytest.mark.filterwarnings("ignore::PyToF.messages.AccuracyWarning")
def test_relax_to_shape_summary(capsys):
    X = uniform_sphere(N=128, period=24 * 3600, verbosity=0)
    X.opts["verbosity"] = 2
    X.relax_to_shape()
    out = capsys.readouterr().out
    assert "Relaxing to shape finished after" in out
    assert "Relaxing to shape done in" in out


def test_simpson_fallback_warns_even_when_quiet():
    X = ToF(
        N=128, M_phys=1e24, R_phys=[1e6, "mean"], Period=np.inf, order=4
    )
    X.li = 1e6 * np.linspace(1, 1e-3, 128) ** 1.5  # non-uniform grid
    X.rhoi = 1000.0 * np.ones(128)
    X.m_rot_calc = 0.0
    with pytest.warns(AccuracyWarning, match="radius grid is non-uniform"):
        X.relax_to_shape()
    assert not X.simpson_in_use


def test_non_equidistant_grid_warns_in_get_NMoI():
    X = jupiter_polytrope(4, 64)
    X.li = X.li ** 1.1
    with pytest.warns(PyToFWarning, match="not equidistant"):
        X.get_NMoI()


@pytest.mark.filterwarnings("ignore::PyToF.messages.AccuracyWarning")
def test_atmosphere_transition_is_reported(capsys):
    X = ToF(
        N=128,
        R_ref=71492000,
        verbosity=2,
        use_atmosphere=True,
        atmosphere_until=1e5,
        atmosphere=lambda level, P: 0.1 * np.sqrt(P) / np.sqrt(1e5) + 1.0,
    )
    X.set_barotrope(polytrope_n1)
    try:
        X.relax_to_barotrope()
    except ValueError:  # the toy atmosphere may create a density inversion
        pass
    assert "The atmosphere model now extends to level surface" in (
        capsys.readouterr().out
    )


def test_normal_run_issues_no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        jupiter_polytrope(7, 128)


def test_density_jump_warns_about_the_trapezoid_fallback():
    # A uniform sphere has a density jump at its surface, which makes S_0
    # non-monotonic.
    with pytest.warns(AccuracyWarning, match="trapezoid rule"):
        uniform_sphere(N=128, period=24 * 3600)


@pytest.mark.filterwarnings("ignore::PyToF.messages.AccuracyWarning")
def test_shape_not_converging_warns():
    with pytest.warns(ConvergenceWarning, match="dJ_tol"):
        uniform_sphere(N=128, period=24 * 3600, max_iter_relax_shape=1)


def test_barotrope_not_converging_warns_and_names_the_limit():
    X = ToF(N=64, order=4, R_ref=71492000, max_iter_relax_barotrope=3)
    X.set_barotrope(polytrope_n1)
    with pytest.warns(
        ConvergenceWarning, match="max_iter_relax_barotrope = 3"
    ) as record:
        X.relax_to_barotrope()
    assert record[0].filename == __file__  # points at the user's line


@pytest.mark.filterwarnings("ignore::PyToF.messages.AccuracyWarning")
def test_inconsistent_radius_warns():
    # The sphere helper fixes the *mean* radius; declaring it equatorial
    # contradicts the flattening of a rotating body.
    with pytest.warns(PyToFWarning, match="equatorial radius"):
        uniform_sphere(N=128, period=24 * 3600, R_phys=[1e6, "equatorial"])


def test_error_estimate_unavailable_warns():
    X = jupiter_polytrope(4, 64, Cs=np.r_[1.0, np.zeros(11)])
    with pytest.warns(PyToFWarning, match="differential rotation"):
        X.get_Js_errors()


# ------------------------------------------------- infinite slope at surface


def _polytrope(n, **kwargs):
    X = ToF(**{"N": 256, "order": 4, **kwargs})
    X.set_barotrope(lambda P, param: P ** (n / (n + 1)))
    return X


def test_surface_slope_warns_for_polytrope_below_one():
    X = _polytrope(0.8)
    with pytest.warns(AccuracyWarning, match=r"\(R - r\)\^0\.8\d"):
        X.relax_to_barotrope()


@pytest.mark.filterwarnings("ignore::PyToF.messages.ConvergenceWarning")
def test_surface_slope_warns_with_realistic_surface_pressure():
    X = _polytrope(0.8, P0=1e5, N=1024)
    with pytest.warns(AccuracyWarning, match="surface_exponent_warn"):
        X.relax_to_barotrope()


@pytest.mark.parametrize("P0", [1e5, 1e6])
@pytest.mark.filterwarnings("ignore::PyToF.messages.ConvergenceWarning")
def test_surface_slope_warns_up_to_a_surface_pressure_of_1e6_pa(P0):
    # The estimate rises with P0 (0.86, 0.87, 0.90 for 0, 1e5, 1e6 Pa at
    # N = 1024) but stays below the default limit 0.9 for small P0.
    X = _polytrope(0.8, P0=P0, N=1024)
    with pytest.warns(AccuracyWarning, match="surface_exponent_warn"):
        X.relax_to_barotrope()


def test_surface_slope_detector_is_blind_for_a_large_surface_pressure():
    # Known limitation: a large P0 hides the singularity.
    X = _polytrope(0.8, P0=1e7, N=1024)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        X.relax_to_barotrope()
    messages = [str(w.message) for w in caught]
    assert not any("surface_exponent_warn" in m for m in messages)
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught)


@pytest.mark.parametrize("n", [1.0, 1.5])
def test_surface_slope_silent_for_finite_slope(n):
    X = _polytrope(n)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AccuracyWarning)
        X.relax_to_barotrope()


def test_surface_slope_option_changes_or_disables_the_check():
    X = _polytrope(0.8, surface_exponent_warn=0.8)  # estimate ~0.86 is above
    with warnings.catch_warnings():
        warnings.simplefilter("error", AccuracyWarning)
        X.relax_to_barotrope()

    X = _polytrope(0.8, surface_exponent_warn=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AccuracyWarning)
        X.relax_to_barotrope()


def test_surface_slope_silent_without_simpson():
    X = _polytrope(0.8, use_simpson=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AccuracyWarning)
        X.relax_to_barotrope()


def test_surface_slope_option_is_validated():
    with pytest.raises(ValueError, match="between 0 and 1"):
        ToF(surface_exponent_warn=1.5)


NEEDED = {
    "relax_to_shape": ("li", "rhoi", "m_rot_calc"),
    "relax_to_density": ("li", "rhoi"),
}


@pytest.mark.parametrize(
    "method, missing",
    [(method, name) for method, names in NEEDED.items() for name in names],
)
def test_untouched_input_warns(method, missing):
    X = ToF(N=64)
    for name in NEEDED[method]:
        if name != missing:
            setattr(X, name, getattr(X, name) * 1.0)  # a new, equal object
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(X, method)()
    messages = [str(w.message) for w in caught]
    assert [m for m in messages if f"default value of ToF.{missing}." in m]


@pytest.mark.parametrize("method", NEEDED)
def test_inputs_set_in_place_or_anew_do_not_warn(method):
    X = ToF(N=64)
    X.li = X.li.copy()  # the default grid, chosen on purpose
    X.rhoi[:] = 2 * X.rhoi + 1  # changed in place
    X.m_rot_calc = X.m_rot_calc * 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(X, method)()
    assert not [w for w in caught if "default value" in str(w.message)]


def _relaxed(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return jupiter_polytrope(**kwargs)


def test_error_estimates_warn_for_loose_tolerances():
    X = _relaxed(drho_tol=1e-3)
    with pytest.warns(AccuracyWarning, match="drho_tol = 1e-03"):
        X.get_Js_errors()


def test_error_estimates_warn_without_convergence():
    X = _relaxed(max_iter_relax_barotrope=3)
    with pytest.warns(AccuracyWarning, match="did not converge"):
        X.get_Js_errors()


@pytest.mark.parametrize("tol", [1e-10, 1e-8])
def test_error_estimates_silent_for_sufficient_tolerances(tol):
    X = _relaxed(dJ_tol=tol, drot_tol=tol, drho_tol=tol)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        X.get_Js_errors()


def test_error_estimates_forget_the_relaxation_after_reset():
    X = _relaxed(drho_tol=1e-3)
    X.reset()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        X.get_Js_errors()
