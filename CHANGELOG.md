# PyToF changelog

Newest first. Longer notes of the overhaul are in the git history.

## 3.0.0 (2026-12-28)

The modules are renamed and `PyToF.decaying_winds` is new.

### Breaking changes
- Modules renamed without forwarding: `ClassToF` to `model`, `AlgoToF` to `algorithm`, `FunctionsToF` to `solvers`, `PlotDebugToF` to `debug_plots`.
- **The potential changed sign:** `ToF.U` and `get_U_l_mu()` are now negative, so scripts that read them must flip the sign.
- Option `H` removed.
- Option `alphas` renamed to `Cs`; the old name still works but warns.
- The old names that were renamed in 2.0.0 no longer work.

### Fixes and additions
- New module `PyToF.decaying_winds` for the gravitational harmonics of winds that decay with depth.
- `get_Js_errors()` warns if the last relaxation did not converge or its tolerances are too loose.
- `relax_to_shape()` and `relax_to_density()` warn if an input has not been set.
- `get_Kn()`: the first returned array is now called `l`.
- Fixed: a short `Cs` raised an `IndexError`.
- The accuracy notebook has no quick mode any more.
- Debug plots, tutorials and notebook figures restyled and reorganised.

### Limitations of `decaying_winds`
- First order in the wind, and only for winds that are symmetric about the equator.
- There is no reference solution for winds that depend on depth.

## 2.1.0 (2026-11-24)

### Changes
- `assert` statements replaced by exceptions; code that caught `AssertionError` must now catch `PressureError`.
- `get_Kn()` accepts tolerances for the ODE solver.
- New `ToF.history` records the convergence of the last relaxation.
- The options table in the README is generated from the code.
- More tests, and fewer expected warnings in their output.

## 2.0.0

### Breaking changes
- The MCMC routines, their options and their dependencies are removed.
- `PlotToF` and the `plot_*` methods are removed; matplotlib is only needed for `debug_plot`.
- Unknown keyword arguments raise an error.
- Several names changed; the old ones still work but warn:

  | Was | Now |
  |---|---|
  | `MaxIterShape`, `MaxIterUpdate` | `max_iter_relax_shape`, `max_iter_density_update` |
  | `MaxIterBar`, `MaxIterDen` | `max_iter_relax_barotrope`, `max_iter_relax_density` |
  | `baro_param_init`, `baro_param_calc` | `baro_param` |
  | `X._set_IC()` | `X.reset()` |
  | `X.Js_error` | `X.Js_errors` |
  | `X.ss`, `X.SS` | `X.figure_functions`, `X.volume_integrals` |

### Fixes and additions
- Newer Python, NumPy and SciPy versions are supported and tested in CI.
- `reset()` also undoes the fallback from Simpson's rule.
- Love numbers: density jumps are no longer counted twice, and the surface jump is included.
- New warning for an infinite density slope at the surface.
- New debug plots, test suite, tutorials and accuracy notebook.

### Findings
- The radius ratio differs from the Bessel solution only by the definition of the mean radius.
- The Love numbers agree with analytical solutions.
- Differential-rotation results of order 10 from some 1.x versions were wrong, but were never published.

## Open
- A polytrope with an infinite surface slope can end in a `PressureError` on fine grids after the fallback to the trapezoid rule.
- The surface slope warning misses such cases if the surface pressure is large.
- The debug plots could return their figures.
- `algorithm.default_opts()` could become a real signature.
- A future major version could require the planet parameters instead of defaulting to Jupiter.

## Earlier versions
See the git history.
