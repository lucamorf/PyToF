"""Record of the convergence of relax_to_barotrope() / relax_to_density()."""

from dataclasses import dataclass, field

import numpy as np

__all__ = ["ConvergenceHistory"]


@dataclass
class ConvergenceHistory:
    """
    Js, drot, dJs and drho after every iteration of the last
    relax_to_barotrope() or relax_to_density(), stored as ToF.history.
    """

    name: str
    Js: list = field(default_factory=list)
    drot: list = field(default_factory=list)
    dJs: list = field(default_factory=list)
    drho: list = field(default_factory=list)
    converged: bool = False
    simpson_failed: bool = False

    def __len__(self):
        return len(self.drot)

    def record(self, Js, drot, dJs, drho):
        """Append the result of one iteration."""

        self.Js.append(np.array(Js, dtype=float))
        self.drot.append(float(drot))
        self.dJs.append(float(dJs))
        self.drho.append(float(drho))

    def as_arrays(self):
        """Dictionary of numpy arrays: Js (iterations x entries), drot, dJs,
        drho."""

        return {
            "Js": np.array(self.Js),
            "drot": np.array(self.drot),
            "dJs": np.array(self.dJs),
            "drho": np.array(self.drho),
        }
