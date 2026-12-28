"""
Console output of PyToF: warnings (warn) if the result may be wrong, and
progress messages (say) depending on the option verbosity (1 summary,
2 details, 3 every iteration). Set NO_COLOR or FORCE_COLOR for the colors.
"""

import numbers
import os
import string
import sys
import warnings

__all__ = [
    "AccuracyWarning",
    "ConvergenceWarning",
    "PressureError",
    "PyToFError",
    "PyToFWarning",
    "RenormalisationError",
    "RenamedWarning",
    "paint",
    "say",
    "warn",
    "warn_simpson_fallback",
    "warn_surface_slope",
]

_RESET = "\033[0m"
_NUMBER = "\033[96m"  # floats: results
_COUNT = "\033[93m"  # integers: counts such as iterations
_KINDS = {
    "info": "",  # plain text, only the numbers are highlighted
    "warn": "\033[91m",
    "good": "\033[92m",
}


class PyToFError(RuntimeError):
    """Base class of the errors raised by PyToF at run time."""


class PressureError(PyToFError):
    """
    The pressure profile is negative or not monotonic.
    """


class RenormalisationError(PyToFError):
    """
    Rescaling to the physical radius or mass failed.
    """


class PyToFWarning(UserWarning):
    """Base class of all warnings issued by PyToF."""


class ConvergenceWarning(PyToFWarning):
    """An iterative procedure did not reach the requested tolerance."""


class AccuracyWarning(PyToFWarning):
    """The result is less accurate than requested, e.g. after a fallback."""


class RenamedWarning(PyToFWarning, FutureWarning):
    """
    A name was changed (FutureWarning, so it is shown by default).
    """


def _use_colour(stream):
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if "ipykernel" in sys.modules:  # Jupyter renders ANSI colours
        return True
    return hasattr(stream, "isatty") and stream.isatty()


def format_message(template, colour=False, kind="info", **fields):
    """
    Fill template with fields, optionally with colors.
    """

    if not colour:
        return template.format(**fields)

    base = _KINDS[kind]
    parts = [base]
    for literal, name, spec, conversion in string.Formatter().parse(template):
        parts.append(literal)
        if name is not None:
            value = string.Formatter().get_field(name, (), fields)[0]
            if conversion:
                value = string.Formatter().convert_field(value, conversion)
            text = format(value, spec or "")
            if isinstance(value, numbers.Integral) and not isinstance(
                value, bool
            ):
                text = _COUNT + text + (base or _RESET)
            elif isinstance(value, numbers.Real):
                text = _NUMBER + text + (base or _RESET)
            parts.append(text)
    parts.append(_RESET)

    return "".join(parts)


def paint(text, kind="info"):
    """Return ``text`` in the colour of ``kind`` if colours are in use."""

    if not _use_colour(sys.stdout) or not _KINDS[kind]:
        return text

    return _KINDS[kind] + text + _RESET


def say(verbosity, level, template, kind="info", **fields):
    """
    Print template if verbosity >= level.
    """

    if verbosity < level:
        return

    print(
        format_message(
            template,
            colour=_use_colour(sys.stdout),
            kind=kind,
            **fields,
        )
    )


def warn(template, category=PyToFWarning, stacklevel=2, **fields):
    """
    Issue a warning with the formatted template.
    """

    warnings.warn(
        format_message(template, **fields),
        category,
        stacklevel=stacklevel + 1,
    )


def warn_simpson_fallback(reason):
    """
    Warn that PyToF switched to the trapezoid rule.
    """

    warn(
        "Reverting to the more stable and less accurate trapezoid rule for "
        "integration because {reason}",
        AccuracyWarning,
        stacklevel=2,
        reason=reason,
    )


def warn_surface_slope(exponent, threshold):
    """
    Warn about an infinite density slope at the surface.
    """

    warn(
        "The density near the surface behaves like (R - r)^{exponent:.2f}, "
        "below the limit {threshold:.2f} of the option surface_exponent_warn: "
        "its slope is (nearly) infinite there. Simpson's rule may then "
        "converge slowly or not at all (ConvergenceWarning); try "
        "use_simpson=False.",
        AccuracyWarning,
        stacklevel=2,
        exponent=exponent,
        threshold=threshold,
    )
