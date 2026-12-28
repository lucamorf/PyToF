"""
Options of the ToF class, set as keyword arguments of ToF and stored in
ToF.opts. Options.describe() returns their table.
"""

import copy
import difflib
import re
from dataclasses import MISSING, dataclass, field, fields

import numpy as np

from PyToF.messages import RenamedWarning, warn

# Defaults follow the Jupiter benchmark of Wisdom & Hubbard (2016),
# "Differential rotation in Jupiter: A comparison of methods", Icarus 267, 315.
_G = 6.6738480e-11  # m^3 kg^-1 s^-2
_GM = 126686536.1 * (1000) ** 3  # m^3 s^-2
_RADIUS = 71492000  # m, equatorial
_ROTATIONAL_PARAMETER = 0.089195487
_JS = [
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

# Options that were renamed. The old names keep working but warn.
RENAMED = {"alphas": "Cs"}

RADIUS_KINDS = ("equatorial", "mean", "polar")
ORDERS = (4, 7, 10)


def _option(default, doc, group, factory=False):
    if factory:
        return field(
            default_factory=default, metadata={"doc": doc, "group": group}
        )
    return field(default=default, metadata={"doc": doc, "group": group})


@dataclass
class Options:
    # ------------------------------------------------------------ numerics
    N: int = _option(
        2**10,
        "Number of level surfaces, which are the grid points of the model. "
        "Each one is a surface of constant density and is labelled by its "
        "volumetric mean radius (ToF.li).",
        "numerics",
    )
    n_bin: int = _option(
        -1,
        "Number of bins used to speed up the calculation of the figure "
        "functions. Positive values smaller than N are faster but less "
        "accurate. The values -1 and N switch binning off.",
        "numerics",
    )
    order: int = _option(
        4,
        "Order of the Theory of Figures, which can be 4, 7 or 10. Higher "
        "orders are more accurate but slower.",
        "numerics",
    )
    use_simpson: bool = _option(
        True,
        "PyToF integrates with Simpson's rule if True and with the trapezoid "
        "rule if False. It also switches to the trapezoid rule on its own if "
        "Simpson's rule becomes unstable. The attribute ToF.simpson_in_use "
        "shows which rule is in use.",
        "numerics",
    )
    surface_exponent_warn: float = _option(
        0.9,
        "PyToF warns if the density near the surface behaves like (R - r)^n "
        "with n below this value, because Simpson's rule may then converge "
        "slowly. The estimate of n is slightly too low, so the default of 0.9"
        " flags n of about 0.85 and below. A value of 0 switches the warning "
        "off.",
        "numerics",
    )
    simpson_check: bool = _option(
        True,
        "Only meant for diagnostics and development: leave it at True in "
        "normal use. If True, PyToF switches to the trapezoid rule when "
        "Simpson's rule gives an unphysical enclosed mass or pressure. If "
        "False, Simpson's rule stays in use, so that the failure can be "
        "examined in the debug plots, and the calculation may fail or give "
        "wrong results.",
        "numerics",
    )
    dJ_tol: float = _option(
        1e-10,
        "Relative tolerance for the convergence of the gravitational "
        "harmonics.",
        "numerics",
    )
    drot_tol: float = _option(
        1e-10,
        "Relative tolerance for the convergence of the rotational parameter.",
        "numerics",
    )
    drho_tol: float = _option(
        1e-10,
        "Relative tolerance for the convergence of the densities.",
        "numerics",
    )
    max_iter_relax_shape: int = _option(
        100,
        "Maximum number of iterations of relax_to_shape(). Each iteration is "
        "one full pass of the Theory of Figures algorithm.",
        "numerics",
    )
    max_iter_relax_barotrope: int = _option(
        100,
        "Maximum number of iterations of relax_to_barotrope(), which must be "
        "an integer of at least 2. Each iteration updates both the shape and "
        "the densities of the planet.",
        "numerics",
    )
    max_iter_relax_density: int = _option(
        100,
        "Maximum number of iterations of relax_to_density(), which must be an"
        " integer of at least 2. Each iteration updates both the shape and "
        "the pressure of the planet.",
        "numerics",
    )
    max_iter_density_update: int = _option(
        100,
        "Maximum number of density updates within one iteration of "
        "relax_to_barotrope() or relax_to_density(), which must be an integer"
        " of at least 2. The updates stop once the densities change by less "
        "than drho_tol.",
        "numerics",
    )
    # -------------------------------------------------------------- output
    verbosity: int = _option(
        0,
        "Controls how much PyToF prints, while warnings are always shown. "
        "Level 0 is quiet and level 1 prints a summary of each relaxation. "
        "Level 2 adds timings and other details, and level 3 also reports "
        "every iteration.",
        "output",
    )
    debug_plot: object = _option(
        False,
        "Draws a figure at each iteration of the relaxation and of the Theory"
        " of Figures algorithm, which is very slow and needs matplotlib. The "
        "value 'show' displays the figures and 'save' or True writes them as "
        "PNG files to the current directory. False draws nothing.",
        "output",
    )
    debug_primed: bool = _option(
        False,
        "Selects the volume integrals shown in the debug figures of the "
        "Theory of Figures algorithm. True shows the primed integrals and "
        "False the unprimed ones.",
        "output",
    )
    # -------------------------------------------------------------- planet
    G: float = _option(
        _G, "Gravitational constant in m^3 kg^-1 s^-2.", "planet"
    )
    M_phys: float = _option(
        _GM / _G,
        "Mass of the planet in kg. The default is the mass of Jupiter.",
        "planet",
    )
    R_phys: list = _option(
        lambda: [_RADIUS, "equatorial"],
        "Radius of the planet in m and its kind, given as [value, kind]. The "
        "kind is 'equatorial', 'mean' or 'polar'. The default is the "
        "equatorial radius of Jupiter.",
        "planet",
        factory=True,
    )
    R_ref: float = _option(
        None,
        "Reference radius in m for the definition of the gravitational "
        "harmonics. The default is the radius given in R_phys.",
        "planet",
    )
    Period: float = _option(
        2
        * np.pi
        / np.sqrt(
            (126686536.1 * (1000) ** 3 * _ROTATIONAL_PARAMETER) / (_RADIUS**3)
        ),
        "Rotation period of the planet in s. The default is the period of "
        "Jupiter.",
        "planet",
    )
    P0: float = _option(
        0,
        "Pressure in Pa at the surface of the planet. The surface is the "
        "outermost level surface of the model, i.e. the first entry of the "
        "arrays ToF.li, ToF.rhoi and ToF.Pi.",
        "planet",
    )
    Cs: np.ndarray = _option(
        lambda: np.zeros(12),
        "Coefficients C2 to C24 in m^2 s^-2 that describe differential "
        "rotation on cylinders, as in Wisdom & Hubbard (2016). Typical values"
        " are about 1e5, and missing entries are zero. The tutorial on "
        "differential rotation gives the definition.",
        "planet",
        factory=True,
    )
    # --------------------------------------------------------------- model
    baro_param: object = _option(
        None,
        "Parameters of the barotrope that is set with set_barotrope(). The "
        "barotrope is called as f(P, baro_param), so any object can be used.",
        "model",
    )
    use_atmosphere: bool = _option(
        False,
        "If True, an atmosphere model sets the densities in the outermost "
        "part of the planet.",
        "model",
    )
    atmosphere: object = _option(
        None,
        "Function that returns the densities of the atmosphere model. It is "
        "called with the volumetric mean radii of the level surfaces and the "
        "pressures, "
        "in this order.",
        "model",
    )
    atmosphere_until: float = _option(
        None,
        "Pressure in Pa down to which the atmosphere model is applied, "
        "starting from the surface.",
        "model",
    )

    # ------------------------------------------------------------ creation
    @classmethod
    def from_kwargs(cls, **kwargs):
        """Like ``Options(**kwargs)``, with helpful errors for bad names."""

        resolved = {}
        for name, value in kwargs.items():
            new_name = cls._resolve(name, stacklevel=4)
            if new_name in resolved:
                raise TypeError(
                    f"{name!r} and {new_name!r} are the same option."
                )
            cls._check_name(new_name)
            resolved[new_name] = value

        return cls(**resolved)

    @classmethod
    def _resolve(cls, name, stacklevel=3):
        """Translate a renamed option to its new name (with a warning)."""

        if name not in RENAMED:
            return name

        warn(
            "The option {old!r} was renamed to {new!r}. The old name still "
            "works but will be removed in a future version.",
            RenamedWarning,
            stacklevel=stacklevel,
            old=name,
            new=RENAMED[name],
        )

        return RENAMED[name]

    @classmethod
    def names(cls):
        return [f.name for f in fields(cls)]

    @classmethod
    def _check_name(cls, name):
        if name in cls.names():
            return

        message = f"{name!r} is not a PyToF option."
        close = difflib.get_close_matches(name, cls.names(), n=3, cutoff=0.5)
        if close:
            message += " Did you mean " + " or ".join(map(repr, close)) + "?"

        raise TypeError(message)

    # ---------------------------------------------------------- validation
    def __setattr__(self, name, value):
        name = self._resolve(name)
        self._check_name(name)
        validate = getattr(self, "_validate_" + name, None)
        if validate is not None:
            validate(value)

        super().__setattr__(name, value)

    @staticmethod
    def _validate_order(value):
        if value not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}, not {value!r}.")

    @staticmethod
    def _validate_R_phys(value):
        try:
            radius, kind = value
        except (TypeError, ValueError):
            raise TypeError(
                "R_phys must be a pair [radius in SI units, kind] with kind "
                f"in {RADIUS_KINDS}, not {value!r}."
            ) from None

        if kind not in RADIUS_KINDS:
            raise ValueError(
                f"The second entry of R_phys must be one of {RADIUS_KINDS}, "
                f"not {kind!r}."
            )

    @staticmethod
    def _validate_max_iteration_count(name, value):
        # The relaxation loops count from 1 and run while the counter is below
        # the limit, so a limit of 1 would never run them at all.
        if not isinstance(value, (int, np.integer)) or value < 2:
            raise ValueError(f"{name} must be an integer >= 2, not {value!r}.")

    @classmethod
    def _validate_max_iter_density_update(cls, value):
        cls._validate_max_iteration_count("max_iter_density_update", value)

    @classmethod
    def _validate_max_iter_relax_barotrope(cls, value):
        cls._validate_max_iteration_count("max_iter_relax_barotrope", value)

    @classmethod
    def _validate_max_iter_relax_density(cls, value):
        cls._validate_max_iteration_count("max_iter_relax_density", value)

    @staticmethod
    def _validate_surface_exponent_warn(value):
        is_number = isinstance(value, (int, float, np.integer, np.floating))
        if not is_number or not 0 <= value <= 1:
            raise ValueError(
                f"surface_exponent_warn must be a number between 0 and 1, "
                f"not {value!r}."
            )

    @staticmethod
    def _validate_debug_plot(value):
        if value not in (False, True, "show", "save"):
            raise ValueError(
                "debug_plot must be False, True, 'show' or 'save', not "
                f"{value!r}."
            )

    @staticmethod
    def _validate_verbosity(value):
        if not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(
                f"verbosity must be a non-negative integer, not {value!r}."
            )

    # ------------------------------------------------------- dict interface
    def __getattr__(self, name):
        # Only called if normal lookup failed: serves renamed options.
        if name in RENAMED:
            return getattr(self, self._resolve(name))
        raise AttributeError(name)

    def __getitem__(self, name):
        name = self._resolve(name)
        self._check_name(name)
        return getattr(self, name)

    def __setitem__(self, name, value):
        setattr(self, name, value)

    def __contains__(self, name):
        return RENAMED.get(name, name) in self.names()

    def keys(self):
        return self.names()

    def items(self):
        return [(name, getattr(self, name)) for name in self.names()]

    def get(self, name, default=None):
        return self[name] if name in self else default

    def copy(self):
        return copy.copy(self)

    # ---------------------------------------------------------- documentation
    @classmethod
    def describe(cls):
        """
        All options as a Markdown table.
        """

        def cell(text):
            # A pipe would start a new column; line breaks would end the row.
            return " ".join(str(text).split()).replace("|", "\\|")

        def doc_cell(text):
            # Show identifiers (names with an underscore or a dot, calls like
            # relax_to_shape()) as code so that Markdown cannot misread them.
            text = re.sub(
                r"(?<![\w.])(?!(?:i\.e|e\.g|\d+\.\d+)\b)\w+(?:[._]\w+)+(?:\(\))?"
                r"|\b\w+\(\)",
                r"`\g<0>`",
                text,
            )
            return cell(text)

        rows = [
            "| group | option | default | description |",
            "|---|---|---|---|",
        ]
        for f in fields(cls):
            default = (
                f.default if f.default is not MISSING else f.default_factory()
            )
            if isinstance(default, np.ndarray):
                text = f"array of length {len(default)}"
            else:
                if isinstance(default, np.generic):
                    default = default.item()
                text = repr(default)
            if len(text) > 40:
                text = text[:37] + "..."
            # Backticks may not contain a backtick themselves.
            default_cell = "`" + cell(text).replace("`", "'") + "`"
            rows.append(
                f"| {f.metadata['group']} | `{f.name}` | {default_cell} | "
                f"{doc_cell(f.metadata['doc'])} |"
            )

        return "\n".join(rows)
