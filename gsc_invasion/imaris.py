"""Reading Imaris files: the ``.ims`` image (HDF5) and the statistics CSV exports.

Only two things are read from an ``.ims``:

* the geometry of a resolution level (voxel size and image corner, both in um, in the same
  coordinate frame as the statistics exports);
* a binary mask channel, written back into the image by Imaris
  (``Image Edit > Object Masking Channels...``, or ``imaris/XTMaskSurfacesFolder.py``).

The statistics reader is used only for the pHH3 objects.
"""
from __future__ import annotations

import csv
import os
import re

import h5py
import numpy as np
import pandas as pd

__all__ = ["attr", "geometry", "mask_channel", "read_block", "mask_bbox",
           "load_stats_csv", "object_positions"]


# --------------------------------------------------------------------------- .ims image
def attr(obj, key, default=None):
    """Read one Imaris HDF5 attribute (they are stored as arrays of single characters)."""
    v = obj.attrs.get(key)
    if v is None:
        return default
    s = v.tobytes().decode("latin-1") if hasattr(v, "tobytes") else str(v)
    return s.strip("\x00 ")


def geometry(path, level):
    """Geometry of one resolution level.

    Returns a dict with the voxel size (``px``, ``py``, ``pz``, um), the image corner
    (``x0``, ``y0``, ``z0``, um), the array ``shape`` (z, y, x), the channel ``names`` and the
    resolution ``levels`` present in the file.
    """
    with h5py.File(path, "r") as h:
        im = h["DataSetInfo/Image"]
        mn = [float(attr(im, f"ExtMin{i}")) for i in range(3)]
        mx = [float(attr(im, f"ExtMax{i}")) for i in range(3)]
        levels = sorted(int(k.split()[-1]) for k in h["DataSet"] if k.startswith("ResolutionLevel"))
        if level not in levels:
            raise ValueError(f"{os.path.basename(path)}: resolution level {level} is not in the "
                             f"file (it has {levels})")
        g = h[f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel 0"]
        nx, ny, nz = (int(attr(g, k)) for k in ("ImageSizeX", "ImageSizeY", "ImageSizeZ"))
        names, i = {}, 0
        while f"DataSetInfo/Channel {i}" in h:
            names[i] = attr(h[f"DataSetInfo/Channel {i}"], "Name", "?")
            i += 1
    return dict(x0=mn[0], y0=mn[1], z0=mn[2],
                px=(mx[0] - mn[0]) / nx, py=(mx[1] - mn[1]) / ny, pz=(mx[2] - mn[2]) / nz,
                shape=(nz, ny, nx), names=names, levels=levels)


def mask_channel(path, spec):
    """Index of the mask channel. ``spec`` is a 0-based index or the start of the channel name."""
    with h5py.File(path, "r") as h:
        n = len(h["DataSet/ResolutionLevel 0/TimePoint 0"])
        if re.fullmatch(r"\d+", str(spec)):
            c = int(spec)
            return c if c < n else None
        hits = [c for c in range(n)
                if attr(h[f"DataSetInfo/Channel {c}"], "Name", "").startswith(str(spec))]
    return hits[-1] if hits else None


def read_block(path, level, channel, zs, ys, xs):
    """One (z, y, x) block of a channel. The stored arrays are padded, so always slice."""
    with h5py.File(path, "r") as h:
        return h[f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}/Data"][zs, ys, xs]


def mask_bbox(path, channel, level, geo):
    """Bounding box of the mask as voxel-index slices of ``level``.

    It is found on the coarsest resolution level in the file, so that a full-resolution stack
    (hundreds of MB per channel) never has to be read whole just to locate the tumour.
    """
    coarse = max(geo["levels"])
    gc = geometry(path, coarse)
    nz, ny, nx = gc["shape"]
    a = read_block(path, coarse, channel, slice(0, nz), slice(0, ny), slice(0, nx)) > 0
    if not a.any():
        raise ValueError(f"{os.path.basename(path)}: the mask channel is empty")
    zz, yy, xx = (np.flatnonzero(a.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1)))
    out = []
    for lo, hi, pc, p0, c0, n in ((zz[0], zz[-1], gc["pz"], geo["pz"], gc["z0"], geo["shape"][0]),
                                  (yy[0], yy[-1], gc["py"], geo["py"], gc["y0"], geo["shape"][1]),
                                  (xx[0], xx[-1], gc["px"], geo["px"], gc["x0"], geo["shape"][2])):
        # coarse voxel bounds -> um -> voxel indices of the requested level, one voxel of margin
        u0, u1 = c0 + lo * pc, c0 + (hi + 1) * pc
        i0 = int(np.clip(np.floor((u0 - c0) / p0) - 1, 0, n - 1))
        i1 = int(np.clip(np.ceil((u1 - c0) / p0) + 1, 1, n))
        out.append(slice(i0, max(i1, i0 + 1)))
    return tuple(out)


# --------------------------------------------------------------------------- statistics CSV
def _read_lines(path):
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read().splitlines()
        except UnicodeDecodeError:
            continue
    with open(path, "r", encoding="latin-1") as f:
        return f.read().splitlines()


def load_stats_csv(path):
    """An Imaris statistics export -> DataFrame.

    The banner above the table is skipped, and every row is cut to the length of the header:
    the last column holds the original file name, and a comma inside that path would otherwise
    shift all following columns by one.
    """
    lines = _read_lines(path)
    header = next((i for i, ln in enumerate(lines)
                   if "Position X" in ln and "Position Y" in ln), None)
    if header is None:
        raise ValueError(f"{path}: no 'Position X' / 'Position Y' header line")
    delim = max((",", "\t", ";"), key=lines[header].count)
    rows = list(csv.reader(lines[header:], delimiter=delim))
    hdr = [str(c).strip() for c in rows[0]]
    n = len(hdr)
    df = pd.DataFrame([r[:n] + [""] * (n - len(r)) for r in rows[1:] if any(r)], columns=hdr)
    return df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]


def _column(df, token, avoid=()):
    """The shortest column whose name contains ``token`` (Imaris column names vary by version)."""
    tl = token.lower()
    hits = [c for c in df.columns
            if tl in c.lower() and not any(a.lower() in c.lower() for a in avoid)]
    return min(hits, key=lambda c: (len(c), c)) if hits else None


def object_positions(path, component=None):
    """Object centres (um) from a statistics export -> DataFrame with columns x, y, z.

    ``component`` selects one object set when the export holds several (the ``Component Name``
    column), e.g. only the pHH3 cells.
    """
    df = load_stats_csv(path)
    if component is not None and "Component Name" in df.columns:
        sub = df[df["Component Name"].astype(str).str.strip() == component]
        if sub.empty:
            raise ValueError(f"{path}: no component {component!r} "
                             f"(it holds {sorted(set(df['Component Name'].astype(str)))})")
        df = sub
    cols = {k: _column(df, f"Position {k.upper()}") for k in ("x", "y", "z")}
    missing = [k for k, v in cols.items() if v is None]
    if missing:
        raise ValueError(f"{path}: no position column for {missing}")
    out = pd.DataFrame({k: pd.to_numeric(df[v], errors="coerce") for k, v in cols.items()})
    return out.dropna().reset_index(drop=True)
