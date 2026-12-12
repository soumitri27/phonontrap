"""Figures, each written as a light and a dark PNG: coverage maps, island maps, the Pareto curve
with the Protocol I points, and per-cell maps after one impact (dose, peak x_qp, footprint).
Colours, line weights and marks follow the dataviz reference palette: series slots blue, orange
and aqua (validated for both modes), one blue ramp for magnitude whose low end recedes toward the
surface, text in the ink colours only. The CSV files beside each figure are its table view."""
from math import ceil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

from .islands import dither  # noqa: E402

PX = 72 / 100  # points per CSS pixel: figures are laid out at 100 px per inch and saved at twice that
DPI = 200
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
              "series": ("#257de0", "#f47230", "#00b894")},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
             "series": ("#338ced", "#e76624", "#00a888")},
}
BLUE = ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
        "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")  # the blue ramp, steps 100 to 700


def _rc(th):
    return {"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 12 * PX,
            "text.color": th["ink"], "axes.labelcolor": th["ink2"], "axes.edgecolor": th["axis"], "axes.linewidth": PX,
            "axes.facecolor": th["surface"], "figure.facecolor": th["surface"], "savefig.facecolor": th["surface"],
            "xtick.color": th["axis"], "ytick.color": th["axis"], "xtick.labelcolor": th["ink2"],
            "ytick.labelcolor": th["ink2"], "xtick.major.width": PX, "ytick.major.width": PX, "xtick.minor.width": PX,
            "ytick.minor.width": PX, "grid.color": th["grid"], "grid.linewidth": PX, "grid.linestyle": "-",
            "axes.titlesize": 13 * PX, "axes.titlecolor": th["ink"], "axes.titlelocation": "left",
            "figure.titlesize": 15 * PX, "legend.frameon": False, "legend.fontsize": 12 * PX,
            "legend.labelcolor": th["ink2"], "axes.spines.top": False, "axes.spines.right": False}


def _ramp(th):
    return LinearSegmentedColormap.from_list("ramp", BLUE if th is THEMES["light"] else BLUE[::-1])


def save(make, out, name):
    """Draw make(theme) -> figure for each theme and write out/<name>_light.png and _dark.png."""
    for mode, th in THEMES.items():
        with plt.rc_context(_rc(th)):
            fig = make(th)
            fig.savefig(Path(out) / f"{name}_{mode}.png", dpi=DPI)
            plt.close(fig)


def _die(ax, chip, th, mark=None):
    """mm axes for the die, the qubits as small ink dots with a surface ring (annotations, kept
    small so the map stays readable), the impact as a cross."""
    ax.set_xlim(0, chip.Lx * 1e3)
    ax.set_ylim(0, chip.Ly * 1e3)
    ax.set_aspect("equal")
    step = 2 if max(chip.Lx, chip.Ly) <= 12e-3 else 5
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_locator(MultipleLocator(step))
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    q = chip.qubits * 1e3
    ax.plot(q[:, 0], q[:, 1], "o", ms=5 * PX, mfc=th["ink"], mec=th["surface"], mew=PX, lw=0)
    if mark is not None:
        ax.plot(mark[0] * 1e3, mark[1] * 1e3, "+", ms=14 * PX, mew=2 * PX, color=th["ink"])


def _grid(n, ncols, panel=2.0, extra=1.0):
    ncols = min(ncols, n)
    panel = 4.0 if ncols == 1 else panel
    nrows = ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel * ncols + extra, panel * nrows + 0.7), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes


def maps_figure(panels, chip, label, th, title, vmax=None, log=False, mark=None, ncols=4):
    """Panels [(name, (ny, nx) array)] on one colour scale (log spans four decades below the top),
    qubits as dots, the impact at mark (m) as a cross; the die in mm."""
    fig, axes = _grid(len(panels), ncols)
    values = np.concatenate([np.ravel(a) for _, a in panels])
    if log:
        top = values.max()
        norm = LogNorm(vmin=top * 1e-4, vmax=top, clip=True)
    else:
        norm = Normalize(0, values.max() if vmax is None else vmax)
    for ax, (name, a) in zip(axes.flat, panels):
        im = ax.imshow(a, origin="lower", extent=[0, chip.Lx * 1e3, 0, chip.Ly * 1e3], cmap=_ramp(th), norm=norm,
                       interpolation="nearest")
        _die(ax, chip, th, mark)
        if name:
            ax.set_title(name)
    for ax in axes[-1]:
        ax.set_xlabel("mm")
    for ax in axes[:, 0]:
        ax.set_ylabel("mm")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, label=label)
    cb.outline.set_edgecolor(th["axis"])
    cb.outline.set_linewidth(PX)
    fig.suptitle(title, x=0.01, ha="left")
    return fig


def islands_figure(panels, chip, th, title, ncols=4):
    """Panels [(name, islands (n, 4) of x0, y0, x1, y1 in m)], each island a filled square."""
    fig, axes = _grid(len(panels), ncols, extra=0.3)
    for ax, (name, isl) in zip(axes.flat, panels):
        isl = np.asarray(isl, float).reshape(-1, 4) * 1e3
        ax.add_collection(PatchCollection([Rectangle((x0, y0), x1 - x0, y1 - y0) for x0, y0, x1, y1 in isl],
                                          facecolor=th["series"][0], edgecolor="none"))
        _die(ax, chip, th)
        ax.set_title(f"{name}, {len(isl)} islands")
    for ax in axes[-1]:
        ax.set_xlabel("mm")
    for ax in axes[:, 0]:
        ax.set_ylabel("mm")
    fig.suptitle(title, x=0.01, ha="left")
    return fig


SERIES = (("J_uniform", "uniform", "Uniform"), ("J_family", "family", "Best family"), ("J_optimised", "logical", "Optimised"))


def pareto_figure(pareto_rows, rows, budgets, th, title, decoded):
    """p_imp against copper area in two panels on one scale: on the left the surrogate's estimate over
    the sweep (lines) for uniform coverage, the best family member and the optimised map; on the right
    the decoded (Protocol I) means with their 95 % intervals at the budgets, no copper as a dashed line
    and the full grid as a dot. The surrogate ranks layouts but sits far from the decoded values, so
    the two are drawn apart. Lines are labelled directly where they are furthest apart, if the labels fit."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.9), sharey=True, layout="constrained")
    f = np.array([r["f"] for r in pareto_rows]) * 100
    curves = np.array([[r[col] for r in pareto_rows] for col, _, _ in SERIES])
    mean = lambda match: next(r for r in rows if r.get("study") == "main" and r["kind"] == "mean" and match(str(r["layout"])))
    tops = [curves.max()]
    for i, ((col, stem, label), color) in enumerate(zip(SERIES, th["series"])):
        a1.plot(f, curves[i], color=color, lw=2 * PX, solid_capstyle="round", solid_joinstyle="round", zorder=2)
        pts = [mean(lambda name: name == f"{stem} {b:g}") for b in budgets]
        x = np.array(budgets) * 100 * 1.035 ** (i - 1)  # small offsets keep the three intervals apart
        a2.vlines(x, [r["p_imp_low"] for r in pts], [r["p_imp_high"] for r in pts], color=color, lw=2 * PX, zorder=3)
        a2.plot(x, [r["p_imp"] for r in pts], "o", ms=8 * PX, mfc=color, mec=th["surface"], mew=2 * PX, lw=0, zorder=4)
        tops += [r["p_imp_high"] for r in pts]
    none, full = mean(lambda name: name == "none"), mean(lambda name: name.startswith("full"))
    fx = float(str(full["layout"]).split()[1]) * 100
    a2.axhline(none["p_imp"], color=th["ink2"], lw=PX, ls=(0, (4, 3)), zorder=1)
    a2.annotate("no copper", (fx * 1.3, none["p_imp"]), xytext=(0, 4), textcoords="offset points", ha="right",
                va="bottom", color=th["ink2"])
    a2.vlines([fx], [full["p_imp_low"]], [full["p_imp_high"]], color=th["ink"], lw=2 * PX, zorder=3)
    a2.plot([fx], [full["p_imp"]], "o", ms=8 * PX, mfc=th["ink"], mec=th["surface"], mew=2 * PX, lw=0, zorder=4)
    a2.annotate("full grid", (fx, full["p_imp"]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                color=th["ink2"])
    tops += [none["p_imp"], full["p_imp_high"]]
    for ax, ticks in ((a1, [1, 2, 5, 10, 20, 32, 64]), (a2, [5, 10, 20, 32, 64])):
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{t} %" for t in ticks])
        ax.minorticks_off()
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_xlabel("Copper area, share of the die")
    a1.set_xlim(f.min() / 1.15, f.max() * 1.15)
    a2.set_xlim(min(budgets) * 100 / 1.3, fx * 1.3)
    a1.set_ylim(0, max(tops) * 1.08)
    a1.set_ylabel("p_imp, mean over impacts")
    a1.set_title("Surrogate, the optimiser's estimate")
    a2.set_title(decoded)
    fig.suptitle(title, x=0.01, ha="left")
    j = int(np.argmax(np.ptp(curves, axis=0)))
    ys = curves[:, j]
    lo, hi = a1.get_ylim()
    if np.min(np.diff(np.sort(ys))) > 0.05 * (hi - lo):  # labels only where they do not collide
        for (col, stem, label), y in zip(SERIES, ys):
            a1.annotate(label, (f[j], y), xytext=(6, 0), textcoords="offset points", va="center", color=th["ink"])
    keys = [Line2D([], [], color=c, lw=2 * PX, label=label) for (_, _, label), c in zip(SERIES, th["series"])]
    a1.legend(handles=keys, loc="upper right")
    return fig


def all_figures(out, chip, p, maps, budgets, pareto_rows, rows, fields, xy):
    """The comparison's figures: coverage, islands, pareto, peak_x and footprint, light and dark."""
    pct = lambda f: f"{f * 100:g} %"
    R = rows[0]["R"]
    cov = [(f"Logical, {pct(f)}", maps[f, "logical"]) for f in budgets] + [(f"Energy, {pct(f)}", maps[f, "energy"]) for f in budgets]
    save(lambda th: maps_figure(cov, chip, "Copper coverage", th, "Optimised copper maps, logical (top) and energy (bottom)",
                                vmax=p["phi_max"], ncols=len(budgets)), out, "coverage")
    isl = [(pct(f), dither(maps[f, "logical"], chip, p["island_pitch"], p["island_side"], p["phi_max"])) for f in budgets]
    side = p["island_side"] * 1e6
    save(lambda th: islands_figure(isl, chip, th, f"The logical maps as {side:g} um copper islands", ncols=len(budgets)),
         out, "islands")
    n_imp = sum(r.get("study") == "main" and r["kind"] == "impact" and r["layout"] == "none" for r in rows)
    save(lambda th: pareto_figure(pareto_rows, rows, budgets, th, f"Impact flip probability against copper area: "
                                  f"{p['name']}, {p['impact_energy'] / 1.602176634e-16:g} keV, {R} rounds",
                                  f"Decoded, mean over {n_imp} impacts"), out, "pareto")
    names = list(fields)
    save(lambda th: maps_figure([(n, fields[n]["peak_x"]) for n in names], chip, "Peak x_qp", th,
                                "Peak quasiparticle density after an impact at the die centre", log=True, mark=xy, ncols=3),
         out, "peak_x")
    save(lambda th: maps_figure([(n, fields[n]["poisoned"] * 1e6) for n in names], chip, "Time with T1 below 10 us (us)", th,
                                "Poisoned footprint after an impact at the die centre", mark=xy, ncols=3), out, "footprint")
