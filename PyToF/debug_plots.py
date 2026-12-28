########################################################
# Author of this version: Luca Morf - luca.morf@uzh.ch #
########################################################

"""
Debug plots, drawn if the option debug_plot is "show" or "save" (True):
one figure per iteration of the relaxation (debug_relax_plot) and one per
iteration of the Theory of Figures algorithm (debug_algorithm_plot).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# "shade" is the tab20 shade: 0 dark, 1 light.
_SIMPSON = {"label": "Simpson", "linestyle": "-", "color": "k", "shade": 1}
_TRAPEZOID = {
    "label": "trapezoid",
    "linestyle": ":",
    "color": "0.65",
    "shade": 0,
}

# The relax figure is black and white: markers tell the curves
# apart, and this gray is the solid line under a dotted black one.
_GRAY = "0.65"

# For quantities that are shown with one rule only:
_PLAIN = {"linestyle": "-", "shade": 0}

_DPI = 150


def _color(k, shade):
    """The dark (shade 0) or light (shade 1) tab20 color of the color k."""
    return plt.get_cmap("tab20")(2 * k + shade)


def _normalized(y):
    """y divided by its largest absolute value (y itself if that is zero)."""
    scale = np.max(np.abs(y))
    return y / scale if scale > 0 else y


def _emit(fig, mode, base_name):
    """
    Show the figure or save it as base_name_<i>.png, then close it.
    """
    if mode == "show":
        plt.show()
    else:
        i = 0
        while os.path.exists(f"{base_name}_{i}.png"):
            i += 1
        fig.savefig(f"{base_name}_{i}.png", dpi=_DPI)
    plt.close(fig)


def _panels(nrows, ncols, size=(3.6, 3.0)):
    """A figure with a grid of panels, returned as a 2D array of axes."""
    fig, axs = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * size[0], nrows * size[1]),
        dpi=_DPI,
        layout="constrained",
        squeeze=False,
    )
    return fig, axs


def _share_x(axs, columns, skip=()):
    """
    Share the x axis within each of the given columns.
    """
    for c in columns:
        column = [axs[r, c] for r in range(axs.shape[0]) if (r, c) not in skip]
        for ax in column[1:]:
            ax.sharex(column[0])
        for ax in column[:-1]:
            ax.tick_params(labelbottom=False)


def _set(ax, text, xlabel=None, ylabel=None, fontsize="medium"):
    """Axis labels, and ``text`` inside the panel above the curves."""
    if text:
        bottom, top = ax.get_ylim()
        ax.set_ylim(bottom, top + 0.25 * (top - bottom))  # room for the text
        ax.text(
            0.03,
            0.97,
            text,
            transform=ax.transAxes,
            va="top",
            fontsize=fontsize,
        )
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def _note(ax, text, **kwargs):
    """Text in the middle of a panel (for what cannot be drawn)."""
    ax.text(
        0.5,
        0.5,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        color="gray",
        **kwargs,
    )


def _info_panel(ax, lines):
    """A panel that only holds text, one entry per line."""
    ax.axis("off")
    ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=9)


def _mode(value):
    return "show" if value == "show" else "save"


# ------------------------------------------------------------ relax_to_*


def debug_relax_plot(tof, convergence=None, failure=False):
    """
    State of one iteration of relax_to_barotrope() or relax_to_density().

    tof:         ToF object.
    convergence: (drot, dJ, drho) of the finished iteration.
    failure:     True if the pressure is invalid.
    """

    from PyToF.solvers import _pressure_profile

    name = getattr(tof, "_debug_name", "relax")
    iteration = getattr(tof, "_debug_iteration", 0)
    history = getattr(tof, "_debug_history", [])
    previous = history[-1] if history else None
    current = {"rho": tof.rhoi.copy(), "convergence": convergence}
    if convergence is not None:
        history.append(current)
    runs = [h for h in history if h["convergence"] is not None]

    r = tof.li / tof.li[0]
    rho = tof.rhoi / 1000  # g cm^-3
    P = tof.Pi / 1e5  # bar

    fig = plt.figure(figsize=(10.4, 8.4), dpi=_DPI, layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[3, 1, 2.2])
    axs = np.empty((3, 2), dtype=object)
    for row in range(2):
        for col in range(2):
            axs[row, col] = fig.add_subplot(
                grid[row, col], sharex=axs[0, col] if row else None
            )
    for col in range(2):
        axs[0, col].tick_params(labelbottom=False)
    axs[2, 0] = fig.add_subplot(grid[2, 0])
    axs[2, 1] = fig.add_subplot(grid[2, 1])

    # Density, with the previous iteration for comparison:
    ax = axs[0, 0]
    if previous is not None:
        ax.plot(
            r, previous["rho"] / 1000, color=_GRAY, label="previous"
        )
    ax.plot(
        r,
        rho,
        color="k",
        linestyle=":",
        label="current",
    )
    _set(ax, "", None, r"density $\rho$ [g cm$^{-3}$]")
    ax.legend(frameon=False)

    # Where the density still changes:
    ax = axs[1, 0]
    if failure:
        _note(ax, "densities not yet updated")
    elif previous is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            change = np.abs(tof.rhoi[1:] / previous["rho"][1:] - 1)
        ax.semilogy(r[1:], np.maximum(change, 1e-17), color="k")
    else:
        _note(ax, "no previous iteration")
    _set(
        ax,
        "",
        r"volumetric mean radius $l / l_\mathrm{max}$",
        r"$|\rho/\rho_\mathrm{previous} - 1|$",
    )

    # Pressure from both integration rules:
    ax = axs[0, 1]
    profiles = {}
    for rule in (_SIMPSON, _TRAPEZOID):
        if rule is _SIMPSON and not tof.simpson_in_use and not failure:
            continue
        profiles[rule["label"]] = _pressure_profile(tof, rule is _SIMPSON)
        ax.plot(
            r,
            profiles[rule["label"]] / 1e5,
            color=_GRAY if rule is _SIMPSON else "k",
            linestyle=rule["linestyle"],
            label=rule["label"],
        )
    scale = max(np.max(np.abs(P)), 1e-300)
    ax.set_yscale("log")
    ax.set_ylim(bottom=scale / 1e5 * 1e-6)
    _set(ax, "", None, r"pressure $P$ [bar]")
    ax.legend(frameon=False)

    # The two rules compared:
    ax = axs[1, 1]
    if len(profiles) == 2:
        with np.errstate(divide="ignore", invalid="ignore"):
            deviation = np.abs(profiles["Simpson"] / profiles["trapezoid"] - 1)
        ax.semilogy(r, np.maximum(deviation, 1e-17), color="k")
    else:
        _note(ax, "Simpson's rule not in use")
    _set(
        ax,
        "",
        r"volumetric mean radius $l / l_\mathrm{max}$",
        r"$|P_\mathrm{Simpson}/P_\mathrm{trapezoid} - 1|$",
    )

    # Convergence history:
    ax = axs[2, 0]
    if runs:
        k = np.arange(len(runs)) + 1
        for i, (label, marker, size) in enumerate(
            (("drot", "o", 7), ("dJ", "s", 7), ("drho", "^", 12))
        ):
            ax.semilogy(
                k,
                [max(h["convergence"][i], 1e-17) for h in runs],
                marker=marker,
                color="k",
                # equal values stay visible: the large triangle lies below,
                # and the white edge sets the circle off from it
                markersize=size,
                markeredgecolor="white",
                zorder=2 if label == "drho" else 3,
                label=label,
            )
        ax.legend(frameon=False)
        ax.set_xlim(0.5, len(runs) + 0.5)
    else:
        _note(ax, "no finished iteration")
    if len(runs) <= 10:
        ax.set_xticks(np.arange(len(runs)) + 1)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _set(
        ax,
        "",
        "iteration",
    )

    # Text, for what is not shown in the panels:
    opts = tof.opts
    lines = [
        f"relax_to_{name}, iteration {iteration}",
        f"in use: {'Simpson' if tof.simpson_in_use else 'trapezoid'}",
        f"N = {len(r)}, order = {opts['order']}",
        f"central density: {rho[-1]:.3f} g cm^-3",
        f"central pressure: {P[-1]:.3e} bar",
        f"surface density: {rho[0]:.3f} g cm^-3",
        f"surface pressure: {P[0]:.3e} bar",
    ]
    if convergence is not None:
        lines.append("")
        lines.append("finished:   value   tolerance")
        for label, value, tol in zip(
            ("drot", "dJ", "drho"),
            convergence,
            (opts["drot_tol"], opts["dJ_tol"], opts["drho_tol"]),
            strict=True,
        ):
            lines.append(f"{label:<5} {value:10.1e} {tol:10.1e}")
    _info_panel(axs[2, 1], lines)

    _emit(fig, _mode(tof.opts["debug_plot"]), f"debug_relax_{name}")


# --------------------------------------------------------------- algorithm.py


def _plot_rules(ax, x, curves_of_rule, rules):
    """
    One line per index j and integration rule.
    """
    for rule in rules:
        for j, y in enumerate(curves_of_rule(rule)):
            ax.plot(
                x,
                y,
                color=_color(j, rule["shade"]),
                linestyle=rule["linestyle"],
                alpha=0.9,
            )


def debug_algorithm_plot(
    z,
    domain,
    fs,
    ss,
    Js,
    old_Js,
    order,
    iteration,
    use_simpson,
    mode,
    label="",
    primed=False,
):
    """
    State of one iteration of algorithm.Algorithm, with Simpson's rule and the
    trapezoid rule. For the arguments see Algorithm(), mode is "show" or
    "save" and primed selects the volume integrals S'_2j.
    """

    from PyToF.algorithm import _integrals, _volume_integrals

    n_j = order + 1
    j = np.arange(n_j)
    uniform = np.allclose(np.diff(z), np.diff(z)[0])
    key = "S_p" if primed else "S"

    # The volume integrals for both rules (Simpson's only on an equidistant
    # grid):
    rules = ([_SIMPSON] if uniform else []) + [_TRAPEZOID]
    results = {}
    for rule in rules:
        _, _, integral, integral_p = _integrals(
            fs, z, domain, order, rule is _SIMPSON
        )
        volume = _volume_integrals(fs, z, domain, integral, integral_p, order)
        results[rule["label"]] = {
            "S": np.array(volume[:n_j]),
            "S_p": np.array(volume[n_j:]),
        }
    trapezoid = results["trapezoid"]

    fig, axs = _panels(2, 3, size=(4.2, 3.4))
    _share_x(axs, (0, 1))

    # The density slope, which enters the integrands of Simpson's rule, and
    # the stability check of Simpson's rule (S_0 must not increase with z):
    axs[0, 0].plot(z, np.gradient(domain, z, edge_order=2), color="k")
    _set(
        axs[0, 0],
        "",
        None,
        r"d$(\rho/\bar\rho)$/d$z$",
    )

    ax = axs[1, 0]
    for rule in rules:
        S0 = results[rule["label"]]["S"][0]
        dS0 = np.diff(S0) / np.diff(z)
        ax.plot(
            z[:-1],
            dS0,
            color=_color(0, rule["shade"]),
            linestyle=rule["linestyle"],
            label=rule["label"],
        )
    _set(
        ax,
        r"$S_0(z)=\frac{m(z)}{M z^3}$, must satisfy"
        r" $\mathrm{d}S_0/\mathrm{d}z\leq 0$",
        r"$z = l / l_\mathrm{max}$",
        r"d$S_0$/d$z$",
    )

    # The volume integrals of both rules:
    ax = axs[0, 1]
    _plot_rules(
        ax,
        z,
        lambda rule: [
            y / max(np.max(np.abs(t)), 1e-300)
            for y, t in zip(
                results[rule["label"]][key], trapezoid[key], strict=True
            )
        ],
        rules,
    )
    if primed:
        text = (
            r"$S^\prime_{2j}(z)=-\frac{\rho(z)}{\bar\rho} f^\prime_{2j}(z)"
            r"+\frac{1}{z^{2-2j}}\left(\frac{\rho(1)}{\bar\rho}"
            r"f^\prime_{2j}(1)-\int_z^1\frac{\mathrm{d}\rho}{\bar\rho}"
            r"z'^{2-2j}f^\prime_{2j}(z')\right)$"
        )
        ylabel = r"$S^\prime_{2j}$ / max |$S^\prime_{2j}$|"
    else:
        text = (
            r"$S_{2j}(z)=\frac{\rho(z)}{\bar\rho} f_{2j}(z)"
            r"-\frac{1}{z^{2j+3}}\int_0^z\frac{\mathrm{d}\rho}{\bar\rho}"
            r"z'^{2j+3}f_{2j}(z')$"
        )
        ylabel = r"$S_{2j}$ / max |$S_{2j}$|"
    _set(ax, text, None, ylabel, fontsize="small")

    # The new figure functions, the result of the step:
    _plot_rules(
        axs[1, 1],
        z,
        lambda rule: [_normalized(s) for s in ss],
        [_PLAIN],
    )
    _set(
        axs[1, 1],
        r"$r_z(\vartheta)=z\,(1+\Sigma)$, "
        r"$\Sigma=\sum_j s_{2j}(z)P_{2j}(\cos\vartheta)$",
        r"$z = l / l_\mathrm{max}$",
        "$s_{2j}$ / max |$s_{2j}$|",
    )

    # The shape functions, the input of the step:
    offset = n_j if primed else 0
    _plot_rules(
        axs[0, 2],
        z,
        lambda rule: [_normalized(f) for f in fs[offset : offset + n_j]],
        [_PLAIN],
    )
    _set(
        axs[0, 2],
        (
            r"$f^\prime_{2j}(z)=\frac{3}{2(2-2j)}\int_{-1}^{1}\mathrm{d}\mu"
            r"\,P_{2j}(\mu)(1+\Sigma)^{2-2j}$"
            if primed
            else r"$f_{2j}(z)=\frac{3}{2(2j+3)}\int_{-1}^{1}\mathrm{d}\mu"
            r"\,P_{2j}(\mu)(1+\Sigma)^{2j+3}$"
        ),
        r"$z = l / l_\mathrm{max}$",
        (
            r"$f^\prime_{2j}$ / max |$f^\prime_{2j}$|"
            if primed
            else r"$f_{2j}$ / max |$f_{2j}$|"
        ),
    )

    # Text and the legend of the colors:
    ax = axs[1, 2]
    lines = [label] if label else []
    lines += [
        f"step {iteration}",
        f"in use: {'Simpson' if use_simpson else 'trapezoid'}",
        f"max |dJ/J|: {_max_change(Js, old_Js):.1e}",
    ]
    lines += [f"J{2 * i} = {Js[i] * 1e6:.4f}e-6" for i in range(1, 4)]
    _info_panel(ax, lines)
    handles = [
        Line2D(
            [],
            [],
            color=_color(jj, rule["shade"]),
            linestyle=rule["linestyle"],
            label=f"j = {jj}, {rule['label']}",
        )
        for rule in rules
        for jj in j
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        ncol=len(rules),
        frameon=False,
        fontsize="small",
        title="light solid: Simpson, dark dotted: trapezoid",
        title_fontsize="small",
    )

    _emit(fig, _mode(mode), "debug_algorithm")


def _max_change(new, old):
    """Largest relative change of the moments (0 if nothing to compare)."""
    mask = new != 0
    if not mask.any():
        return 0.0
    return float(np.max(np.abs((old[mask] - new[mask]) / new[mask])))
