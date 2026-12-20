"""Figures: the cumulative curves, the bar plots and the QC contact sheet.

Everything is written as PNG (300 dpi), PDF and SVG. In the PDF and the SVG the text stays text,
so labels can still be edited in Illustrator or Inkscape.
"""
from __future__ import annotations

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from .stats import p_text  # noqa: E402

__all__ = ["PALETTE", "REFERENCE_COLOR", "apply_style", "condition_colors",
           "cumulative_curves", "bars", "qc_sheet"]

# colours used in order for the conditions; the reference condition is always grey
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a4fbd", "#19a3b8"]
REFERENCE_COLOR = "#8c8c8c"
FS = 14


def apply_style():
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    if "Arial" in {f.name for f in matplotlib.font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = "Arial"


def condition_colors(conditions, reference):
    colors = {c: PALETTE[i % len(PALETTE)]
              for i, c in enumerate([c for c in conditions if c != reference])}
    colors[reference] = REFERENCE_COLOR
    return colors


def _save(fig, out, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _frame(ax):
    ax.tick_params(labelsize=FS - 3, width=1.4, length=6)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(1.4)


def cumulative_curves(table, cum, radii, conditions, colors, out, xmax, absolute=False):
    """Cumulative GSC volume against distance from the spheroid centre, mean +- SEM per
    condition. ``absolute``: in mm3 instead of as a percentage of the slice's own volume."""
    fig, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
    for c in conditions:
        A = np.array([cum[n] for n in table[table.condition == c]["name"]])
        if not len(A):
            continue
        if not absolute:
            A = A / A[:, -1][:, None] * 100
        m = A.mean(0)
        se = A.std(0, ddof=1) / np.sqrt(len(A)) if len(A) > 1 else np.zeros_like(m)
        ax.fill_between(radii, m - se, m + se, color=colors[c], alpha=.2, lw=0)
        ax.plot(radii, m, color=colors[c], lw=2.4, label=f"{c} (n = {len(A)})")
    if absolute:
        ax.set_ylim(bottom=0)
        ax.set_ylabel("cumulative GSC volume (mm³)", fontsize=FS)
    else:
        ax.axhline(90, color=".6", lw=.9, ls=":", zorder=0)   # R90 is read off here
        ax.set_ylim(0, 101)
        ax.set_ylabel("cumulative GSC volume (%)", fontsize=FS)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("distance from spheroid centre (µm)", fontsize=FS)
    _frame(ax)
    ax.legend(frameon=False, fontsize=FS - 4, loc="upper left" if absolute else "lower right")
    _save(fig, out, "cumulative_volume_distance" + ("_absolute" if absolute else ""))


def bars(table, col, ylabel, name, stats, conditions, colors, out):
    """Bar plot of one metric: bars mean +- SEM, one dot per slice, a bracket with the
    Holm-corrected p-value from each condition to the reference."""
    table = table[np.isfinite(table[col])]
    rng = np.random.default_rng(7)                 # fixed seed: the dot jitter is reproducible
    fig, ax = plt.subplots(figsize=(1.1 + .9 * len(conditions), 4.8), constrained_layout=True)
    for j, c in enumerate(conditions):
        v = table[table.condition == c][col].to_numpy(float)
        if not len(v):
            continue
        m = v.mean()
        se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
        ax.bar(j, m, width=.66, color=colors[c], alpha=.85, edgecolor="none", zorder=1)
        ax.errorbar(j, m, yerr=se, color="k", capsize=4, lw=1.4, capthick=1.4, zorder=3)
        ax.scatter(j + rng.uniform(-.16, .16, len(v)), v, s=26, marker="o", color="white",
                   edgecolor="k", lw=.9, zorder=4)
    top = table[col].max()
    step = .075 * top
    y = top + step * .9
    sub = stats[stats.metric == col]
    for j, c in enumerate(conditions):
        if j == 0 or not len(sub[sub.condition == c]):
            continue
        p = sub[sub.condition == c].p_holm.iloc[0]
        ax.plot([0, 0, j, j], [y - step * .3, y, y, y - step * .3], color="k", lw=1.2)
        ax.text(j / 2, y + step * .06, p_text(p), ha="center", va="bottom", fontsize=FS - 4)
        y += step * 1.5
    ax.set_ylim(0, y + step * .2)
    ax.set_xlim(-.6, len(conditions) - .4)
    ax.set_xticks(range(len(conditions)), conditions, rotation=45, ha="right",
                  rotation_mode="anchor", fontsize=FS - 2)
    ax.set_ylabel(ylabel, fontsize=FS)
    _frame(ax)
    ax.tick_params(axis="x", width=1.4, length=6)
    _save(fig, out, name)


def qc_sheet(grids, table, out):
    """Contact sheet: the mask of every slice projected along z, with the spheroid centre (+)
    and the R50 (dashed) and R90 (solid) circles. A wrong mask channel, a slice holding two
    spheroids or a centre that landed off the spheroid is visible here."""
    n = len(table)
    nc = min(5, n)
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.5 * nc, 3.0 * nr), squeeze=False)
    for ax in axs.flat:
        ax.set_axis_off()
    cmap = matplotlib.colors.ListedColormap(["black", "#1fd11f"])
    for ax, (_, r) in zip(axs.flat, table.iterrows()):
        g = grids[r["name"]]
        f = g["fine"]
        proj = g["gf"].sum(0) > 0
        ex = [g["x0"] - r.centre_x_um, g["x0"] + proj.shape[1] * f - r.centre_x_um,
              g["y0"] - r.centre_y_um, g["y0"] + proj.shape[0] * f - r.centre_y_um]
        ax.set_axis_on()
        ax.set_facecolor("black")
        ax.imshow(proj, origin="lower", extent=ex, cmap=cmap, vmin=0, vmax=1,
                  interpolation="nearest")
        for radius, ls in ((r.R50_um, "--"), (r.R90_um, "-")):
            ax.add_patch(Circle((0, 0), radius, fill=False, ec="#ffd21f", lw=1.0, ls=ls))
        ax.plot(0, 0, marker="+", color="#ffd21f", ms=7, mew=1.3)
        lim = max(abs(v) for v in ex)        # the whole mask, so a second spheroid is visible
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{r['name'][:28]}\n{r.condition}  R90 {r.R90_um:.0f} µm", fontsize=7)
    fig.tight_layout(h_pad=1.6)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"qc_slices.{ext}"), dpi=150)
    plt.close(fig)
