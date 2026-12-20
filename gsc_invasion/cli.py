"""Command line: read the masks, measure every slice, write the tables and the figures.

    python -m gsc_invasion --input DIR --out DIR [options]

See README.md, or ``--help``.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats as ss

from . import figures, grids, imaris
from .discovery import discover, find_phh3_export
from .stats import compare, p_text


def _parser():
    ap = argparse.ArgumentParser(
        prog="python -m gsc_invasion", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder with the .ims files (searched recursively)")
    ap.add_argument("--out", required=True, help="output folder (created if needed)")
    ap.add_argument("--mask-channel", default="Masked",
                    help="mask channel: 0-based index, or the start of its name (default 'Masked')")
    ap.add_argument("--condition-from", choices=["folder", "name"], default="folder",
                    help="condition = the sub-folder of --input (default), or from the file name")
    ap.add_argument("--pattern", default=r"^(?P<condition>[A-Za-z0-9]+)",
                    help="with --condition-from name: regex with a group 'condition' (or group 1)")
    ap.add_argument("--conditions", default=None,
                    help="comma-separated order of the conditions; the first is the reference")
    ap.add_argument("--reference", default=None, help="reference condition (default: the first)")
    ap.add_argument("--include", default=None,
                    help="only files whose name matches this regex (to test on a few slices)")
    ap.add_argument("--level", type=int, default=0,
                    help="resolution level of the mask (default 0 = native)")
    ap.add_argument("--fine-um", type=float, default=10.0, help="fine grid (default 10)")
    ap.add_argument("--bin-um", type=float, default=30.0, help="analysis voxel (default 30)")
    ap.add_argument("--max-um", type=float, default=2000.0,
                    help="largest distance computed (default 2000)")
    ap.add_argument("--xmax-um", type=float, default=None,
                    help="x limit of the curve plot (default: from the data)")
    ap.add_argument("--phh3", action="store_true",
                    help="also count pHH3+ cells per mm3 GSC, from the Imaris 'Cell' exports")
    ap.add_argument("--phh3-stats-root", default=None,
                    help="folder holding the <slice>_Statistics export folders, if they are not "
                         "next to the .ims files")
    ap.add_argument("--phh3-pattern", default="Cell_*Detailed*.csv",
                    help="file name of the pHH3 export inside a _Statistics folder")
    ap.add_argument("--phh3-component", default=None,
                    help="object set in that export, when it holds more than one")
    ap.add_argument("--ims-suffix", default="_masked",
                    help="suffix the masked copies carry, stripped to find the export folder")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse grids.pkl in --out instead of reading the images again")
    return ap


def read_slices(entries, args, cache):
    """Read every slice that is not in the cache yet, saving after each one."""
    t0 = time.time()
    print(f"{len(entries)} .ims files", flush=True)
    for i, e in enumerate(entries, 1):
        if e["name"] in cache:
            continue
        print(f"[{i}/{len(entries)}] {e['name']}  ({e['condition']})", flush=True)
        try:
            g = grids.slice_grids(e["path"], args.mask_channel, args.level,
                                  args.fine_um, args.bin_um)
        except (ValueError, OSError) as err:
            print(f"    [skip] {err}", flush=True)
            continue
        g.update(name=e["name"], condition=e["condition"], file=e["path"])
        cache[e["name"]] = g
        with open(os.path.join(args.out, "grids.pkl"), "wb") as fh:
            pickle.dump(cache, fh)
        print(f"    GSC volume {g['gsc_volume_mm3']:.4f} mm³   [{time.time() - t0:.0f} s]",
              flush=True)
    return cache


def measure(cache, entries, args, radii):
    """Per-slice table and the cumulative curve of every slice."""
    threshold = grids.pooled_threshold(list(cache.values()))
    by_name = {e["name"]: e for e in entries}
    cum, rows = {}, []
    for name, g in cache.items():
        centre = grids.core_centre(g, threshold)
        cw, r50, r90 = grids.cumulative(g, centre, radii)
        cum[name] = cw
        row = dict(name=name, condition=g["condition"], gsc_volume_mm3=g["gsc_volume_mm3"],
                   R50_um=r50, R90_um=r90, centre_x_um=centre[0], centre_y_um=centre[1],
                   centre_z_um=centre[2], mask_channel=g["mask_channel"],
                   mask_name=g["mask_name"], file=g["file"])
        if args.phh3:
            export = find_phh3_export(by_name.get(name, dict(name=name, path=g["file"])),
                                      args.phh3_stats_root, args.ims_suffix, args.phh3_pattern)
            if export is None:
                print(f"[warn] {name}: no pHH3 export ({args.phh3_pattern}) -> left out of the "
                      f"pHH3 figure", flush=True)
                row.update(phh3_per_mm3_gsc=np.nan, n_phh3_in_gsc=np.nan,
                           gsc_volume_occupied_mm3=np.nan, phh3_file="")
            else:
                index, n, v = grids.phh3_index(g, imaris.object_positions(
                    export, args.phh3_component))
                row.update(phh3_per_mm3_gsc=index, n_phh3_in_gsc=n,
                           gsc_volume_occupied_mm3=v, phh3_file=export)
        rows.append(row)
    return pd.DataFrame(rows), cum, threshold


def write_report(path, table, stats, conditions, reference, threshold, args, metrics):
    lines = [
        f"GSC invasion in organotypic brain slices, from the Imaris mask channel.",
        f"{len(table)} slices, mask channel {args.mask_channel!r}, resolution level {args.level}, "
        f"fine grid {args.fine_um:g} um, analysis voxel {args.bin_um:g} um.",
        f"Spheroid centre = the GSC-weighted centre of the largest connected group of analysis "
        f"voxels with cellularity >= the pooled median of the occupied voxels ({threshold:.3f}).",
        f"R50 / R90 = the distance from that centre holding 50 % / 90 % of the slice's GSC volume.",
    ]
    if args.phh3:
        lines.append("pHH3 per GSC volume = pHH3+ cells inside GSC-occupied analysis voxels, "
                     "divided by the GSC volume in those voxels.")
    lines += [
        f"Tests: every condition vs {reference!r}, Welch t-test, Holm-corrected over the "
        f"{len(conditions) - 1} other condition(s). Bars: mean +- SEM, dots: slices.", ""]
    for metric, label in metrics:
        if metric not in table:
            continue
        lines.append(label)
        v = table[table.condition == reference][metric].dropna()
        sem = ss.sem(v) if len(v) > 1 else np.nan
        lines.append(f"  {reference:<16} {v.mean():.4g} +- {sem:.3g} (n = {len(v)})   [reference]")
        for _, r in stats[stats.metric == metric].iterrows():
            lines.append(f"  {r.condition:<16} {r['mean']:.4g} +- {r['sem']:.3g} (n = {r.n:.0f}); "
                         f"ratio {r.ratio_vs_reference:.2f}; Welch p = {r.p_welch:.3g}, "
                         f"Holm p = {r.p_holm:.3g}; Mann-Whitney p = {r.p_mwu:.3g}; "
                         f"Hedges g = {r.hedges_g:.2f}")
        lines.append("")
    text = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def main(argv=None):
    args = _parser().parse_args(argv)
    if abs(round(args.bin_um / args.fine_um) * args.fine_um - args.bin_um) > 1e-6:
        sys.exit("--fine-um must divide --bin-um (for example 10 and 30)")
    os.makedirs(args.out, exist_ok=True)

    entries = discover(args.input, args.condition_from, args.pattern, args.include)
    if not entries:
        sys.exit(f"no .ims files found under {args.input}")

    pkl = os.path.join(args.out, "grids.pkl")
    cache = {}
    if args.reuse and os.path.isfile(pkl):
        with open(pkl, "rb") as fh:
            cache = pickle.load(fh)
    cache = read_slices(entries, args, cache)
    if not cache:
        sys.exit("no slice could be read")

    radii = np.arange(0, args.max_um + .1, 5.0)
    table, cum, threshold = measure(cache, entries, args, radii)

    conditions = ([c.strip() for c in args.conditions.split(",")] if args.conditions
                  else sorted(table.condition.unique()))
    missing = set(conditions) - set(table.condition)
    if missing:
        sys.exit(f"--conditions names a condition with no slices: {sorted(missing)}")
    reference = args.reference or conditions[0]
    if reference not in conditions:
        sys.exit(f"--reference {reference!r} is not one of the conditions {conditions}")
    table = table[table.condition.isin(conditions)].copy()
    table["_order"] = table.condition.map({c: i for i, c in enumerate(conditions)})
    table = table.sort_values(["_order", "name"]).drop(columns="_order")
    table.to_csv(os.path.join(args.out, "per_slice.csv"), index=False)

    metrics = [("R90_um", "R90 (um)"), ("R50_um", "R50 (um)"),
               ("gsc_volume_mm3", "GSC volume (mm3)")]
    if args.phh3:
        metrics.append(("phh3_per_mm3_gsc", "pHH3+ cells per mm3 GSC"))
    stats = pd.concat([compare(table, m, conditions, reference) for m, _ in metrics],
                      ignore_index=True)
    stats.to_csv(os.path.join(args.out, "stats.csv"), index=False)

    figures.apply_style()
    colors = figures.condition_colors(conditions, reference)
    xmax = args.xmax_um or float(np.ceil(table.R90_um.max() * 1.6 / 100) * 100)
    figures.cumulative_curves(table, cum, radii, conditions, colors, args.out, xmax)
    figures.cumulative_curves(table, cum, radii, conditions, colors, args.out, xmax,
                              absolute=True)
    figures.bars(table, "R90_um", "distance holding 90 % of\nGSC volume (µm)",
                 "r90_distance_bar", stats, conditions, colors, args.out)
    figures.bars(table, "gsc_volume_mm3", "GSC volume (mm³)", "gsc_volume_bar", stats,
                 conditions, colors, args.out)
    if args.phh3 and np.isfinite(table["phh3_per_mm3_gsc"]).any():
        figures.bars(table, "phh3_per_mm3_gsc", "pHH3$^{+}$ cells per mm³ GSC",
                     "phh3_per_gsc_volume_bar", stats, conditions, colors, args.out)
    figures.qc_sheet(cache, table, args.out)

    print(write_report(os.path.join(args.out, "README_stats.txt"), table, stats, conditions,
                       reference, threshold, args, metrics))
    print("written to", args.out, flush=True)


if __name__ == "__main__":
    main()
