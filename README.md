# PyToF

PyToF computes the shape and the gravitational harmonics of rotating planets with the Theory of Figures. It supports 4th, 7th and 10th order, differential rotation, the moment of inertia and Love numbers.

**You are free to use this code for your own work if you cite**

Morf, L., Müller, S., and Helled, R., "The interior of Uranus: Thermal profile, bulk composition, and the distribution of rock, water, and hydrogen and helium", <i>Astronomy and Astrophysics</i>, vol. 690, Art. no. A105, EDP, 2024. doi:10.1051/0004-6361/202450698.

## Installation

Download or clone this repository and run the following command inside it.

```console
pip install .
```

PyToF needs Python >= 3.10, numpy >= 1.26 and scipy >= 1.12. The debug plots and the tutorials also need matplotlib, which `pip install .[plot]` installs.

## Basic usage

### A first model

A planet is a `ToF` object, and the default planet is Jupiter. You give it a barotrope and let it find the equilibrium.

```python
import numpy as np
from PyToF import ToF

X = ToF(order=4, N=1024)
X.set_barotrope(lambda P, param: np.sqrt(P))  # a polytrope of index 1
X.relax_to_barotrope()

X.get_Js_errors()
for n in range(1, 5):
    print(f"J_{2*n} = {X.Js[n]:.4e} +/- {X.Js_errors[n]:.1e}")
```

```text
J_2 = 1.3988e-02 +/- 7.1e-08
J_4 = -5.3196e-04 +/- 1.3e-07
J_6 = 2.9860e-05 +/- 2.6e-07
J_8 = -2.3363e-06 +/- 2.0e-07
```

The profiles `X.li` (volumetric mean radius), `X.rhoi` (density), `X.Pi` (pressure) and `X.U` (potential) run from the surface to the centre.

### Moment of inertia and Love numbers

```python
nmoi = X.get_NMoI()
l, T, K = X.get_Kn(2)
k2 = K[-1]
print(f"NMoI = {nmoi:.4f}, k_2 = {k2:.4f}")
```

```text
NMoI = 0.2702, k_2 = 0.5571
```

### Your own planet

The planet is set with keyword arguments. The values in `baro_param` are passed on to your barotrope.

```python
def two_layers(P, param):
    P_core, ratio = param  # density jump at the fraction P_core of the central pressure
    return np.where(P / np.max(P) > P_core, ratio * np.sqrt(P), np.sqrt(P))

neptune = ToF(M_phys=1.02409e26, R_phys=[24766e3, "equatorial"], R_ref=25225e3,
              Period=57996, P0=1e5, order=7, baro_param=[0.01, 1.46])
neptune.set_barotrope(two_layers)
neptune.relax_to_barotrope()
print(f"J_2 = {neptune.Js[1]:.4e}, J_4 = {neptune.Js[2]:.4e}")
```

```text
J_2 = 3.4082e-03, J_4 = -3.2135e-05
```

This example warns that PyToF switches from Simpson's rule to the more stable trapezoid rule.

### A density profile instead of a barotrope

```python
radii = 1e6 * np.linspace(1, 1e-3, 1024)  # outer surface first
densities = 1000 * (2 - radii / radii[0])
mass = -4 * np.pi * np.trapezoid(densities * radii**2, radii)

Y = ToF(N=1024, M_phys=mass, R_phys=[radii[0], "mean"], Period=24 * 3600)
Y.li, Y.rhoi = radii, densities
Y.relax_to_density()
print(f"J_2 = {Y.Js[1]:.4e}, central pressure = {Y.Pi[-1]:.2e} Pa")
```

```text
J_2 = 6.4066e-03, central pressure = 2.83e+08 Pa
```

Use `relax_to_density()` if you want pressures or an atmosphere. Use `relax_to_shape()` to keep your arrays exactly as they are, in which case you also set `Y.m_rot_calc`.

### Differential rotation

The option `Cs` describes a rotation that depends only on the distance from the rotation axis.

```python
Z = ToF(Cs=[0.0, 1e5], order=7)  # C_2, C_4, ... in m^2 s^-2
Z.set_barotrope(lambda P, param: np.sqrt(P))
Z.relax_to_barotrope()
print(f"J_2 = {Z.Js[1]:.4e}, J_4 = {Z.Js[2]:.4e}")
```

```text
J_2 = 1.4001e-02, J_4 = -5.3421e-04
```

A wind that also decays with depth is computed to first order with `PyToF.decaying_winds`.

```python
from PyToF.decaying_winds import get_dJs_wind, wind_law

R = X.opts["R_ref"]

def u_cyl(s):  # wind speed and its derivative at the distance s from the axis
    return 100 * s / R, 100 / R * np.ones_like(s)

dJs, out = get_dJs_wind(X, wind_law(0.2, R, u_cyl))  # decay depth of 0.2 R
Js_with_wind = X.Js[:len(dJs)] + dJs
for n in (1, 2):
    print(f"J_{2*n}: {X.Js[n]:.4e} without wind, {Js_with_wind[n]:.4e} with wind")
```

```text
J_2: 1.3988e-02 without wind, 1.4053e-02 with wind
J_4: -5.3196e-04 without wind, -5.3919e-04 with wind
```

## Tutorials

The notebooks in `tutorial/` explain everything in detail.

1. [`01_first_model`](tutorial/01_first_model.ipynb) builds a first planet and estimates its accuracy.
2. [`02_plotting`](tutorial/02_plotting.ipynb) plots profiles, shapes and figure functions.
3. [`03_your_own_planet`](tutorial/03_your_own_planet.ipynb) covers density profiles, atmospheres, density jumps and fitting to measurements.
4. [`04_differential_rotation`](tutorial/04_differential_rotation.ipynb) treats zonal winds.
5. [`05_beyond_the_Js`](tutorial/05_beyond_the_Js.ipynb) covers the moment of inertia and Love numbers.
6. [`06_numerics_guide`](tutorial/06_numerics_guide.ipynb) explains accuracy, speed, warnings and debugging.

## Options

All options are keyword arguments of `ToF` and are stored in `X.opts`. Unknown names raise an error.

<!-- options:start (generated by tests/make_readme.py) -->

| group | option | default | description |
|---|---|---|---|
| numerics | `N` | `1024` | Number of level surfaces, which are the grid points of the model. Each one is a surface of constant density and is labelled by its volumetric mean radius (`ToF.li`). |
| numerics | `n_bin` | `-1` | Number of bins used to speed up the calculation of the figure functions. Positive values smaller than N are faster but less accurate. The values -1 and N switch binning off. |
| numerics | `order` | `4` | Order of the Theory of Figures, which can be 4, 7 or 10. Higher orders are more accurate but slower. |
| numerics | `use_simpson` | `True` | PyToF integrates with Simpson's rule if True and with the trapezoid rule if False. It also switches to the trapezoid rule on its own if Simpson's rule becomes unstable. The attribute `ToF.simpson_in_use` shows which rule is in use. |
| numerics | `surface_exponent_warn` | `0.9` | PyToF warns if the density near the surface behaves like (R - r)^n with n below this value, because Simpson's rule may then converge slowly. The estimate of n is slightly too low, so the default of 0.9 flags n of about 0.85 and below. A value of 0 switches the warning off. |
| numerics | `simpson_check` | `True` | Only meant for diagnostics and development: leave it at True in normal use. If True, PyToF switches to the trapezoid rule when Simpson's rule gives an unphysical enclosed mass or pressure. If False, Simpson's rule stays in use, so that the failure can be examined in the debug plots, and the calculation may fail or give wrong results. |
| numerics | `dJ_tol` | `1e-10` | Relative tolerance for the convergence of the gravitational harmonics. |
| numerics | `drot_tol` | `1e-10` | Relative tolerance for the convergence of the rotational parameter. |
| numerics | `drho_tol` | `1e-10` | Relative tolerance for the convergence of the densities. |
| numerics | `max_iter_relax_shape` | `100` | Maximum number of iterations of `relax_to_shape()`. Each iteration is one full pass of the Theory of Figures algorithm. |
| numerics | `max_iter_relax_barotrope` | `100` | Maximum number of iterations of `relax_to_barotrope()`, which must be an integer of at least 2. Each iteration updates both the shape and the densities of the planet. |
| numerics | `max_iter_relax_density` | `100` | Maximum number of iterations of `relax_to_density()`, which must be an integer of at least 2. Each iteration updates both the shape and the pressure of the planet. |
| numerics | `max_iter_density_update` | `100` | Maximum number of density updates within one iteration of `relax_to_barotrope()` or `relax_to_density()`, which must be an integer of at least 2. The updates stop once the densities change by less than `drho_tol`. |
| output | `verbosity` | `0` | Controls how much PyToF prints, while warnings are always shown. Level 0 is quiet and level 1 prints a summary of each relaxation. Level 2 adds timings and other details, and level 3 also reports every iteration. |
| output | `debug_plot` | `False` | Draws a figure at each iteration of the relaxation and of the Theory of Figures algorithm, which is very slow and needs matplotlib. The value 'show' displays the figures and 'save' or True writes them as PNG files to the current directory. False draws nothing. |
| output | `debug_primed` | `False` | Selects the volume integrals shown in the debug figures of the Theory of Figures algorithm. True shows the primed integrals and False the unprimed ones. |
| planet | `G` | `6.673848e-11` | Gravitational constant in m^3 kg^-1 s^-2. |
| planet | `M_phys` | `1.8982532431065258e+27` | Mass of the planet in kg. The default is the mass of Jupiter. |
| planet | `R_phys` | `[71492000, 'equatorial']` | Radius of the planet in m and its kind, given as [value, kind]. The kind is 'equatorial', 'mean' or 'polar'. The default is the equatorial radius of Jupiter. |
| planet | `R_ref` | `None` | Reference radius in m for the definition of the gravitational harmonics. The default is the radius given in `R_phys`. |
| planet | `Period` | `35729.699778131784` | Rotation period of the planet in s. The default is the period of Jupiter. |
| planet | `P0` | `0` | Pressure in Pa at the surface of the planet. The surface is the outermost level surface of the model, i.e. the first entry of the arrays `ToF.li`, `ToF.rhoi` and `ToF.Pi`. |
| planet | `Cs` | `array of length 12` | Coefficients C2 to C24 in m^2 s^-2 that describe differential rotation on cylinders, as in Wisdom & Hubbard (2016). Typical values are about 1e5, and missing entries are zero. The tutorial on differential rotation gives the definition. |
| model | `baro_param` | `None` | Parameters of the barotrope that is set with `set_barotrope()`. The barotrope is called as f(P, `baro_param`), so any object can be used. |
| model | `use_atmosphere` | `False` | If True, an atmosphere model sets the densities in the outermost part of the planet. |
| model | `atmosphere` | `None` | Function that returns the densities of the atmosphere model. It is called with the volumetric mean radii of the level surfaces and the pressures, in this order. |
| model | `atmosphere_until` | `None` | Pressure in Pa down to which the atmosphere model is applied, starting from the surface. |

<!-- options:end -->

## Accuracy

The notebook [`accuracy/accuracy.ipynb`](accuracy/accuracy.ipynb) compares PyToF with exact solutions, with Wisdom and Hubbard (2016, [doi:10.1016/j.icarus.2015.12.030](https://doi.org/10.1016/j.icarus.2015.12.030)) and with the code of Movshovitz and Fortney (2022, [doi:10.3847/PSJ/ac60ff](https://doi.org/10.3847/PSJ/ac60ff)).

The first figure shows the error and the run time against the number of grid points. The dashed lines belong to Movshovitz and Fortney.

![convergence](accuracy/images/convergence_bessel.png)

Moderate binning with `n_bin` saves time without losing accuracy.

![binning](accuracy/images/binning.png)

The last figure shows the best error that a given run time can reach.

![work_precision](accuracy/images/work_precision.png)

## Testing

Install the test dependencies with `pip install .[test]` and run the tests from the repository root.

```console
PYTHONPATH=$PWD pytest
```

The slow notebook tests only run on request.

```console
PYTOF_TEST_NOTEBOOKS=1 PYTHONPATH=$PWD pytest
```

Run `python -m tests.make_golden` after an intended change of the numerics. Run `python -m tests.make_readme` after changing an option.

## Changelog

See [`CHANGELOG.md`](CHANGELOG.md).
