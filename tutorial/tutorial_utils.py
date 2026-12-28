"""
Small helpers shared by the tutorial notebooks.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "accuracy"))
from references import JUPITER_RADIUS, Bessel  # noqa: E402,F401

from PyToF import ToF  # noqa: E402


def jupiter(N=1024, order=4, **options):
    """
    Relaxed n=1 polytrope of Wisdom & Hubbard (2016).
    """
    X = ToF(N=N, order=order, R_ref=JUPITER_RADIUS, **options)
    X.set_barotrope(lambda P, param: np.sqrt(P))
    X.relax_to_barotrope()
    return X


def profiles(X):
    """
    Radius, mass (both normalized), density in g cm^-3 and pressure in bar of
    every level surface, from the outside inwards.
    """
    # Mass of every shell between two level surfaces, and the mass inside
    # each shell (cumulative sum from the centre outwards, O(N)):
    shell_mass = (
        4 / 3 * np.pi * (X.li**3 - np.append(X.li[1:], 0) ** 3) * X.rhoi
    )
    enclosed = np.cumsum(shell_mass[::-1])[::-1]
    return {
        "r": X.li / X.li[0],
        "m": enclosed / enclosed[0],
        "rho": X.rhoi / 1000,
        "P": X.Pi / 1e5,
    }


LABELS = {
    "r": r"volumetric mean radius $l / l_\mathrm{max}$",
    "m": r"enclosed mass $m / M$",
    "rho": r"density $\rho$ [g cm$^{-3}$]",
    "P": r"pressure $P$ [bar]",
}
