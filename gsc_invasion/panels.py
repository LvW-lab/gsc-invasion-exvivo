"""Image panels and the multipanel method figure.

Three figures are made from the projections of :mod:`gsc_invasion.mips`:

``mip_panel``      every slice (or a chosen subset), grouped by condition: a merge row, one row
                   per channel and an xz row, with one display range for the whole run.
``merge_panel``    one representative slice per condition, merge only, side by side.
``method_figure``  the multipanel page: the method on one example slice (merge, the GSC mask
                   projected along z with the spheroid centre and the R50 / R90 circles, and the
                   mask in xz), that slice's cumulative curve, a merge per condition, the
                   cumulative curves of all conditions and the R90 bar plot.

``method_figure`` reads the per-slice table, the statistics and the cached grids written by
``python -m gsc_invasion``, so run the analysis first.
"""
from __future__ import annotations

import os
import pickle

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from . import figures, grids, mips  # noqa: E402
from .stats import p_text  # noqa: E402

__all__ = ["mip_panel", "merge_panel", "method_figure", "representatives"]

MASK_CMAP = matplotlib.colors.ListedColormap(["black", "#1fd11f"])
MARK_COLOR = "#ffd21f"          # spheroid centre and the R50 / R90 circles
KEY_COLORS = {"GSC": "#1aff1a", "pHH3": "white", "DAPI": "#4080ff", "Hoechst": "#4080ff"}


def _save(fig, out, name, dpi=400):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _scalebar(ax, fov, length, color="white", lw=2):
    ax.plot([fov * .04, fov * .04 + length], [fov * .05] * 2, color=color, lw=lw,
            solid_capstyle="butt")


def _channel_key(ax, names, fs=7):
    """The channel names in their colours, in the bottom right corner of an image panel."""
    for k, name in enumerate(reversed(list(names))):
        ax.text(.96, .04 + .075 * k, name, transform=ax.transAxes,
                color=KEY_COLORS.get(name, "white"), ha="right", va="bottom",
                fontsize=fs - 1, fontweight="bold")


def representatives(table, conditions):
    """One slice per condition: the one whose R90 is closest to the mean R90 of its condition."""
    out = {}
    for c in conditions:
        t = table[table.condition == c]
        if not len(t):
            continue
        out[c] = t.iloc[(t.R90_um - t.R90_um.mean()).abs().to_numpy().argmin()]["name"]
    return out


# --------------------------------------------------------------------------- panel of slices
def mip_panel(names, table, mip_cache, ranges, out, fov_um=2000.0, scalebar_um=500.0,
              channels=None, name="mip_panel", fs=7):
    """Rows: the merge, then one row per channel, then xz. Columns: the slices in ``names``."""
    channels = list(channels or next(iter(mip_cache.values()))["xy"])
    rows = ["merge"] + channels + ["xz"]
    labels = {n: table.set_index("name").loc[n, "condition"] for n in names}
    zr = {n: mips.tissue_range(mip_cache[n], ranges, fov_um, gsc=channels[0]) for n in names}
    dz = max(b - a for a, b in zr.values())
    h_xz = dz / fov_um

    ncol = len(names)
    fig, axs = plt.subplots(len(rows), ncol, squeeze=False,
                            figsize=(1.6 * ncol, 1.6 * (len(rows) - 1 + h_xz)),
                            gridspec_kw={"height_ratios": [1] * (len(rows) - 1) + [h_xz],
                                         "wspace": .04, "hspace": .04})
    for j, n in enumerate(names):
        m = mip_cache[n]
        for i, row in enumerate(rows):
            ax = axs[i][j]
            ax.set_axis_off()
            if row == "xz":
                img = mips.merge(m, ranges, fov_um, "xz", channels)
                t0, _ = zr[n]
                ax.imshow(img, extent=[0, fov_um, img.shape[0] * m["pz"], 0], aspect="auto",
                          interpolation="nearest")
                ax.set_xlim(0, fov_um)
                ax.set_ylim(t0 + dz, t0)
            else:
                chans = channels if row == "merge" else [row]
                ax.imshow(mips.merge(m, ranges, fov_um, "xy", chans), origin="lower",
                          extent=[0, fov_um, 0, fov_um], interpolation="nearest")
            if j == 0:
                ax.text(-0.04, .5, "merge" if row == "merge" else row, transform=ax.transAxes,
                        rotation=90, ha="right", va="center", fontsize=fs)
            if i == 0:
                ax.set_title(f"{labels[n]}\n{os.path.basename(n)}", fontsize=fs, pad=2)
            if i == 0 and j == 0:
                _scalebar(ax, fov_um, scalebar_um)
                _channel_key(ax, channels, fs)
    _save(fig, out, name, dpi=300)


def merge_panel(reps, mip_cache, ranges, out, fov_um=1600.0, scalebar_um=500.0, channels=None,
                name="mip_merge", fs=9):
    """One merge projection per condition, side by side."""
    channels = list(channels or next(iter(mip_cache.values()))["xy"])
    fig, axs = plt.subplots(1, len(reps), figsize=(2.2 * len(reps), 2.3),
                            gridspec_kw={"wspace": .03}, squeeze=False)
    for ax, (condition, n) in zip(axs[0], reps.items()):
        ax.set_axis_off()
        ax.imshow(mips.merge(mip_cache[n], ranges, fov_um, "xy", channels), origin="lower",
                  extent=[0, fov_um, 0, fov_um], interpolation="nearest")
        ax.text(fov_um * .04, fov_um * .96, condition, color="white", ha="left", va="top",
                fontsize=fs, fontweight="bold")
    _scalebar(axs[0][0], fov_um, scalebar_um)
    _channel_key(axs[0][0], channels, fs)
    _save(fig, out, name, dpi=300)


# --------------------------------------------------------------------------- method figure
def _cumulative(grid_cache, row, radii):
    centre = (row.centre_x_um, row.centre_y_um, row.centre_z_um)
    cw, _, _ = grids.cumulative(grid_cache[row.name_], centre, radii)
    return cw / cw[-1] * 100


def method_figure(table, stats, grid_cache, mip_cache, ranges, conditions, reference, out,
                  example=None, reps=None, fov_um=2000.0, scalebar_um=500.0, channels=None,
                  max_um=1200.0, name="method_figure", fs=7):
    """The multipanel page (see the module docstring). Sizes are in inches, so the page comes
    out at its final printed size."""
    channels = list(channels or next(iter(mip_cache.values()))["xy"])
    table = table.copy()
    table["name_"] = table["name"]
    radii = np.arange(0, max_um + .1, 5.0)
    reps = reps or representatives(table, conditions)
    if example is None:                       # an average slice of the reference condition
        example = reps.get(reference, table["name"].iloc[0])
    row = table[table.name_ == example].iloc[0]

    plt.rcParams.update({"font.size": fs, "axes.labelsize": fs, "xtick.labelsize": fs - .5,
                         "ytick.labelsize": fs - .5, "axes.linewidth": .8,
                         "xtick.major.width": .8, "ytick.major.width": .8,
                         "xtick.major.size": 3, "ytick.major.size": 3})
    L = fov_um / 2                            # half-width shown around the spheroid centre
    S = 1.75                                  # side of the square image panels (inches)
    pw = min(1.6, 6.9 / max(len(reps), 1))    # width of a condition panel
    g = grid_cache[example]
    dz_mask = 300.0
    h_xz = S * dz_mask / (2 * L)
    y_a, y_c = .3, .3 + S + h_xz + .45
    y_d = y_c + pw + .85
    W, H = 7.2, y_d + 1.7 + .45

    fig = plt.figure(figsize=(W, H))

    def axes_in(x, y, w, h):                  # inches from the top-left corner of the page
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    def letter(t, x, y):
        fig.text(x / W, 1 - y / H, t, fontsize=10, fontweight="bold", ha="left", va="top")

    # ---- A: the method on one example slice
    ax = axes_in(.45, y_a, S, S)
    ax.set_axis_off()
    ax.imshow(mips.merge(mip_cache[example], ranges, fov_um, "xy", channels), origin="lower",
              extent=[-L, L, -L, L], interpolation="nearest")
    ax.text(-L * .93, L * .93, row.condition, color="white", ha="left", va="top", fontsize=fs,
            fontweight="bold")
    ax.plot([-L * .9, -L * .9 + scalebar_um], [-L * .9] * 2, color="white", lw=2,
            solid_capstyle="butt")
    _channel_key(ax, channels, fs)
    letter("A", .06, y_a - .12)

    f = g["fine"]
    proj = g["gf"].sum(0) > 0
    axm = axes_in(.45 + S + .06, y_a, S, S)
    axm.set_facecolor("black")
    axm.pcolormesh(g["x0"] + np.arange(proj.shape[1] + 1) * f - row.centre_x_um,
                   g["y0"] + np.arange(proj.shape[0] + 1) * f - row.centre_y_um,
                   proj.astype(float), cmap=MASK_CMAP, vmin=0, vmax=1, rasterized=True)
    for radius, ls in ((row.R50_um, "--"), (row.R90_um, "-")):
        axm.add_patch(Circle((0, 0), radius, fill=False, ec=MARK_COLOR, lw=1.0, ls=ls))
    axm.plot(0, 0, marker="+", color=MARK_COLOR, ms=7, mew=1.3)
    axm.set_xlim(-L, L)
    axm.set_ylim(-L, L)
    axm.set_xticks([])
    axm.set_yticks([])
    for sp in axm.spines.values():
        sp.set_visible(False)
    axm.text(-L * .93, L * .93, "GSC mask (xy projection)", color="white", ha="left", va="top",
             fontsize=fs - 1)
    axm.text(L * .93, -L * .93,
             f"+ centre\n- - R50 = {row.R50_um:.0f} µm\n—  R90 = {row.R90_um:.0f} µm",
             color=MARK_COLOR, ha="right", va="bottom", fontsize=fs - 1, linespacing=1.2)

    dzp = g["gf"].sum(1)                       # (z, x) projection of the mask
    axz = axes_in(.45 + S + .06, y_a + S + .04, S, h_xz)
    axz.set_facecolor("black")
    axz.pcolormesh(g["x0"] + np.arange(dzp.shape[1] + 1) * f - row.centre_x_um,
                   g["z0"] + np.arange(dzp.shape[0] + 1) * f, (dzp > 0).astype(float),
                   cmap=MASK_CMAP, vmin=0, vmax=1, rasterized=True)
    for radius, ls in ((row.R50_um, "--"), (row.R90_um, "-")):
        axz.add_patch(Circle((0, row.centre_z_um), radius, fill=False, ec=MARK_COLOR, lw=1.0,
                             ls=ls))
    axz.plot(0, row.centre_z_um, marker="+", color=MARK_COLOR, ms=6, mew=1.2)
    axz.set_xlim(-L, L)
    axz.set_ylim(g["z0"] + dz_mask, g["z0"])
    axz.set_xticks([])
    axz.set_yticks([])
    for sp in axz.spines.values():
        sp.set_visible(False)
    axz.text(-L * .97, g["z0"] + dz_mask * .08, "xz", color="white", ha="left", va="top",
             fontsize=fs - 1, fontweight="bold")

    # ---- B: the cumulative curve of that slice
    axb = axes_in(4.75, y_a, 2.1, S)
    axb.plot(radii, _cumulative(grid_cache, row, radii), color="#8c8c8c", lw=1.4)
    for q, radius, ls in ((50, row.R50_um, "--"), (90, row.R90_um, "-")):
        axb.plot([0, radius, radius], [q, q, 0], color="#c79a00", lw=.8, ls=ls)
        axb.text(radius + 20, 3 if q == 90 else 14, f"R{q}", fontsize=fs - 1, va="bottom",
                 color="#8a6a00")
    axb.set_xlim(0, max_um)
    axb.set_ylim(0, 101)
    axb.set_xlabel("distance from spheroid centre (µm)")
    axb.set_ylabel("cumulative GSC volume (%)")
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    letter("B", 4.25, y_a - .12)

    # ---- C: one merge per condition
    for j, (condition, n) in enumerate(reps.items()):
        axc = axes_in(.45 + j * (pw + .04), y_c, pw, pw)
        axc.set_axis_off()
        axc.imshow(mips.merge(mip_cache[n], ranges, fov_um, "xy", channels), origin="lower",
                   extent=[0, fov_um, 0, fov_um], interpolation="nearest")
        axc.text(fov_um * .04, fov_um * .96, condition, color="white", ha="left", va="top",
                 fontsize=fs, fontweight="bold")
        if j == 0:
            _scalebar(axc, fov_um, scalebar_um)
    letter("C", .06, y_c - .12)

    # ---- D: the cumulative curves of every condition
    colors = figures.condition_colors(conditions, reference)
    axd = axes_in(.6, y_d, 2.4, 1.7)
    for c in conditions:
        rows = table[table.condition == c]
        if not len(rows):
            continue
        A = np.array([_cumulative(grid_cache, r, radii) for r in rows.itertuples()])
        m = A.mean(0)
        se = A.std(0, ddof=1) / np.sqrt(len(A)) if len(A) > 1 else np.zeros_like(m)
        axd.fill_between(radii, m - se, m + se, color=colors[c], alpha=.25, lw=0)
        axd.plot(radii, m, color=colors[c], lw=1.3, label=f"{c} (n = {len(A)})")
    axd.axhline(90, color=".6", lw=.6, ls=":", zorder=0)
    axd.set_xlim(0, max_um)
    axd.set_ylim(0, 101)
    axd.set_xlabel("distance from spheroid centre (µm)")
    axd.set_ylabel("cumulative GSC volume (%)")
    axd.legend(frameon=False, fontsize=fs - 1.5, loc="lower right", handlelength=1.6,
               borderaxespad=.1)
    axd.spines["top"].set_visible(False)
    axd.spines["right"].set_visible(False)
    letter("D", .06, y_d - .12)

    # ---- E: R90 per condition
    axe = axes_in(3.95, y_d, .55 + .5 * len(conditions), 1.7)
    rng = np.random.default_rng(9)
    for j, c in enumerate(conditions):
        v = table[table.condition == c].R90_um.to_numpy(float)
        if not len(v):
            continue
        m = v.mean()
        se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
        axe.bar(j, m, width=.66, color=colors[c], alpha=.85, edgecolor="none", zorder=1)
        axe.errorbar(j, m, yerr=se, color="k", capsize=2.5, lw=.9, capthick=.9, zorder=3)
        axe.scatter(j + rng.uniform(-.17, .17, len(v)), v, s=9, marker="o", color="white",
                    edgecolor="k", lw=.6, zorder=4)
    top = table.R90_um.max()
    step = .085 * top
    y = top + step * .8
    sub = stats[stats.metric == "R90_um"]
    for j, c in enumerate(conditions):
        if c == reference or not len(sub[sub.condition == c]):
            continue
        p = sub[sub.condition == c].p_holm.iloc[0]
        ref_j = conditions.index(reference)
        axe.plot([ref_j, ref_j, j, j], [y - step * .3, y, y, y - step * .3], color="k", lw=.7)
        axe.text((ref_j + j) / 2, y + step * .05, p_text(p), ha="center", va="bottom",
                 fontsize=fs - 1)
        y += step * 1.5
    axe.set_ylim(0, y + step * .2)
    axe.set_xlim(-.6, len(conditions) - .4)
    axe.set_xticks(range(len(conditions)), conditions, rotation=45, ha="right",
                   rotation_mode="anchor")
    axe.set_ylabel("R90 (µm)")
    axe.spines["top"].set_visible(False)
    axe.spines["right"].set_visible(False)
    letter("E", 3.45, y_d - .12)

    _save(fig, out, name)
    print(f"example slice {example} (R50 {row.R50_um:.0f}, R90 {row.R90_um:.0f} µm); "
          f"representatives {dict(reps)}", flush=True)


def load_results(results_dir):
    """The per-slice table, the statistics and the grids written by ``python -m gsc_invasion``."""
    table = pd.read_csv(os.path.join(results_dir, "per_slice.csv"))
    stats = pd.read_csv(os.path.join(results_dir, "stats.csv"))
    with open(os.path.join(results_dir, "grids.pkl"), "rb") as fh:
        grid_cache = pickle.load(fh)
    return table, stats, grid_cache


# --------------------------------------------------------------------------- command line
def main(argv=None):
    import argparse

    from .discovery import discover

    ap = argparse.ArgumentParser(
        prog="python -m gsc_invasion.panels", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder with the .ims files")
    ap.add_argument("--out", required=True, help="output folder (created if needed)")
    ap.add_argument("--results", default=None,
                    help="the --out folder of a finished 'python -m gsc_invasion' run; needed "
                         "for the method figure and for picking the representative slices")
    ap.add_argument("--channels", default="GSC=488_GFP,pHH3=Cy5,DAPI=DAPI",
                    help="name=channel, comma separated. A channel is a 0-based index or the "
                         "start of the channel's name in the .ims (default: "
                         "'GSC=488_GFP,pHH3=Cy5,DAPI=DAPI'). The first one is the GSC channel.")
    ap.add_argument("--condition-from", choices=["folder", "name"], default="folder")
    ap.add_argument("--pattern", default=r"^(?P<condition>[A-Za-z0-9]+)")
    ap.add_argument("--conditions", default=None,
                    help="comma-separated order of the conditions; the first is the reference")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--include", default=None, help="only files whose name matches this regex")
    ap.add_argument("--figures", default="panel,merge,method",
                    help="which figures to make (default: all three)")
    ap.add_argument("--slices", default=None,
                    help="comma-separated slice names for the big panel (default: every slice)")
    ap.add_argument("--example", default=None,
                    help="slice shown in panel A of the method figure (default: an average "
                         "slice of the reference condition)")
    ap.add_argument("--representatives", default=None,
                    help="condition=slice pairs for the per-condition images, comma separated "
                         "(default: the slice closest to the mean R90 of its condition)")
    ap.add_argument("--level", type=int, default=2,
                    help="resolution level the projections are read from (default 2)")
    ap.add_argument("--cache-fov-um", type=float, default=3000.0,
                    help="square field cached per slice (default 3000)")
    ap.add_argument("--fov-um", type=float, default=2000.0, help="field shown (default 2000)")
    ap.add_argument("--scalebar-um", type=float, default=500.0)
    ap.add_argument("--max-um", type=float, default=1200.0,
                    help="x limit of the cumulative curves (default 1200)")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    channels = mips.parse_channels(args.channels)
    gsc_name = next(iter(channels))
    entries = discover(args.input, args.condition_from, args.pattern, args.include)
    if not entries:
        raise SystemExit(f"no .ims files found under {args.input}")

    conditions = ([c.strip() for c in args.conditions.split(",")] if args.conditions
                  else sorted({e["condition"] for e in entries}))
    entries = [e for e in entries if e["condition"] in conditions]
    reference = args.reference or conditions[0]
    if reference not in conditions:
        raise SystemExit(f"--reference {reference!r} is not one of {conditions}")

    mip_cache = mips.load_mips(entries, channels, args.out, args.level, args.cache_fov_um,
                               gsc_name)
    ranges = mips.display_ranges(mip_cache, list(channels))

    wanted = {f.strip() for f in args.figures.split(",") if f.strip()}
    table = stats = grid_cache = None
    if args.results:
        table, stats, grid_cache = load_results(args.results)
        table = table[table.name.isin(mip_cache)]
    elif wanted & {"merge", "method"}:
        raise SystemExit("--results is needed for the merge and method figures (run "
                         "'python -m gsc_invasion' first), or pass --figures panel")

    reps = None
    if args.representatives:
        reps = dict(p.split("=", 1) for p in args.representatives.split(","))
    elif table is not None:
        reps = representatives(table, conditions)
    if reps:
        missing = [n for n in reps.values() if n not in mip_cache]
        if missing:
            raise SystemExit(f"--representatives names slices that were not read: {missing}")

    if "panel" in wanted:
        names = ([n.strip() for n in args.slices.split(",")] if args.slices
                 else [e["name"] for e in entries])
        order = {c: i for i, c in enumerate(conditions)}
        by_condition = {e["name"]: e["condition"] for e in entries}
        names = sorted(names, key=lambda n: (order.get(by_condition.get(n), 9), n))
        if table is None:
            table = pd.DataFrame([{"name": n, "condition": by_condition.get(n, "")}
                                  for n in names])
        mip_panel(names, table, mip_cache, ranges, args.out, args.fov_um, args.scalebar_um,
                  list(channels))
    if "merge" in wanted:
        merge_panel(reps, mip_cache, ranges, args.out, min(args.fov_um, 1600.0),
                    args.scalebar_um, list(channels))
    if "method" in wanted:
        method_figure(table, stats, grid_cache, mip_cache, ranges, conditions, reference,
                      args.out, args.example, reps, args.fov_um, args.scalebar_um,
                      list(channels), args.max_um)
    print("written to", args.out, flush=True)


if __name__ == "__main__":
    main()
