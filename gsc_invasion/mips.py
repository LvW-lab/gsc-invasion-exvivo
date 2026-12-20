"""Maximum intensity projections of the slices, for the image panels.

The projections are read from a coarse resolution level (2 by default, about 5 um in xy), which
is enough for a printed panel and fast enough to read every slice of a run. Per slice this
module keeps an xy and an xz projection of a square field centred on the spheroid, so that every
panel shows the same field of view whatever the stage position was.

The display range of a channel is the same for every slice of a run, so that panels can be
compared by eye: per slice the 1st and 99.7th percentile of its xy projection, then the median
over the slices.
"""
from __future__ import annotations

import os
import pickle
import re

import numpy as np
from scipy import ndimage

from . import imaris

__all__ = ["COLORS", "parse_channels", "resolve_channels", "read_mip", "load_mips",
           "display_ranges", "crop", "merge", "tissue_range"]

# default colour per channel name; anything else is drawn magenta
COLORS = {"GSC": (0.1, 1.0, 0.1), "pHH3": (1.0, 1.0, 1.0), "DAPI": (0.25, 0.5, 1.0),
          "Hoechst": (0.25, 0.5, 1.0), "TUBB3": (1.0, 0.25, 1.0)}
OTHER_COLOR = (1.0, 0.25, 1.0)


def parse_channels(spec):
    """``"GSC=1,pHH3=0,DAPI=2"`` or ``"GSC=488_GFP,pHH3=Cy5"`` -> {name: index or name prefix}.

    A value that is a number is a 0-based channel index; anything else is matched against the
    start of the channel names stored in the ``.ims``, which keeps one command working across
    runs whose channel order differs.
    """
    out = {}
    for part in spec.split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"--channels: expected name=channel, got {part!r}")
        name, value = part.split("=", 1)
        out[name.strip()] = value.strip()
    if not out:
        raise ValueError("--channels is empty")
    return out


def resolve_channels(path, channels):
    """{name: index or name prefix} -> {name: channel index} for one file."""
    names = imaris.geometry(path, 0)["names"]
    out = {}
    for name, value in channels.items():
        if re.fullmatch(r"\d+", str(value)):
            idx = int(value)
            if idx not in names:
                raise ValueError(f"{os.path.basename(path)}: no channel {idx} "
                                 f"(it has {names})")
        else:
            hits = [c for c, n in names.items() if str(n).startswith(str(value))]
            if not hits:
                raise ValueError(f"{os.path.basename(path)}: no channel whose name starts with "
                                 f"{value!r} (it has {names})")
            idx = hits[0]
        out[name] = idx
    return out


def read_mip(path, channels, level=2, fov_um=3000.0, centre_channel="GSC"):
    """Projections of one slice.

    Returns a dict with ``xy`` and ``xz`` (both {channel name: array}), the pixel sizes ``px``
    and ``pz``, the spheroid ``centre`` in image pixels, and ``inside``: where the cached square
    field actually holds image (a field centred near an edge sticks out, and that part is 0).
    """
    idx = resolve_channels(path, channels)
    geo = imaris.geometry(path, level)
    nz, ny, nx = geo["shape"]
    px, py, pz = geo["px"], geo["py"], geo["pz"]
    stacks = {name: imaris.read_block(path, level, c, slice(0, nz), slice(0, ny),
                                      slice(0, nx)).astype(np.float32)
              for name, c in idx.items()}

    # spheroid centre: the largest bright blob of the GSC channel in the smoothed xy projection
    ref = stacks[centre_channel] if centre_channel in stacks else next(iter(stacks.values()))
    G = ndimage.gaussian_filter(ref.max(axis=0), 4)
    thr = np.percentile(G, 50) + 0.5 * (np.percentile(G, 99.9) - np.percentile(G, 50))
    lab, n = ndimage.label(G > thr)
    if n:
        sizes = ndimage.sum(np.ones_like(G), lab, range(1, n + 1))
        coms = ndimage.center_of_mass(G, lab, range(1, n + 1))
        big = [i for i in range(n) if sizes[i] >= 0.25 * sizes.max()]
        # the blob nearest the centre of the field, since some slices hold a second spheroid
        k = min(big, key=lambda i: (coms[i][0] - ny / 2) ** 2 + (coms[i][1] - nx / 2) ** 2)
        cy, cx = coms[k]
    else:
        cy, cx = ny / 2, nx / 2

    n0 = int(round(fov_um / px))
    i0, j0 = int(round(cx - n0 / 2)), int(round(cy - n0 / 2))
    a0, a1 = max(i0, 0), min(i0 + n0, nx)
    b0, b1 = max(j0, 0), min(j0 + n0, ny)
    out = {"xy": {}, "xz": {}}
    for name, A in stacks.items():
        sub = np.zeros((nz, n0, n0), np.float32)
        sub[:, b0 - j0:b1 - j0, a0 - i0:a1 - i0] = A[:, b0:b1, a0:a1]
        out["xy"][name] = sub.max(axis=0)
        out["xz"][name] = sub.max(axis=1)
    inside = np.zeros((n0, n0), bool)
    inside[b0 - j0:b1 - j0, a0 - i0:a1 - i0] = True
    out.update(px=float(px), pz=float(pz), nz=int(nz), inside=inside,
               centre=(float(cx), float(cy)), fov_um=float(fov_um), level=int(level))
    return out


def load_mips(entries, channels, out_dir, level=2, fov_um=3000.0, centre_channel="GSC",
              cache_name="mips.pkl"):
    """Projections of every slice, cached in ``out_dir``.

    A slice is read again when its file has changed, so the cache never goes stale silently.
    """
    cache_path = os.path.join(out_dir, cache_name)
    cache = {}
    if os.path.isfile(cache_path):
        with open(cache_path, "rb") as fh:
            cache = pickle.load(fh)
    changed = False
    for e in entries:
        key = (os.path.getmtime(e["path"]), level, fov_um, tuple(sorted(channels.items())))
        if cache.get(e["name"], {}).get("key") != key:
            print(f"[mip] {e['name']}", flush=True)
            m = read_mip(e["path"], channels, level, fov_um, centre_channel)
            m["key"] = key
            cache[e["name"]] = m
            changed = True
    if changed:
        with open(cache_path, "wb") as fh:
            pickle.dump(cache, fh)
    return {e["name"]: cache[e["name"]] for e in entries}


def display_ranges(mips, names, pct=(1.0, 99.7)):
    """One display range per channel for the whole run (see the module docstring)."""
    out = {}
    for name in names:
        lo, hi, top = [], [], []
        for m in mips.values():
            v = m["xy"][name][m["inside"]]
            v = v[v > 0]
            if not v.size:
                continue
            a, b = np.percentile(v, pct)
            lo.append(a)
            hi.append(b)
            top.append(v.max())
        if not lo:
            out[name] = (0.0, 1.0)
            continue
        a, b = float(np.median(lo)), float(np.median(hi))
        if b <= a:
            # a channel with (nearly) one value, e.g. a binary mask: the percentiles coincide
            # and would make the panel black, so show it from zero to its brightest value
            a, b = 0.0, float(max(np.median(top), 1.0))
        out[name] = (a, b)
    return out


def crop(a, m, fov_um, view="xy"):
    """Cut a cached projection down to the field of view that is shown."""
    n = a.shape[-1]
    c = int(round(n * (1 - fov_um / (n * m["px"])) / 2))
    c = max(c, 0)
    return a[c:n - c, c:n - c] if view == "xy" else a[:, c:n - c]


def merge(m, ranges, fov_um, view="xy", channels=None):
    """Channels of one projection as one RGB image."""
    names = list(channels or m[view])
    out = 0
    for name in names:
        a = crop(m[view][name], m, fov_um, view)
        lo, hi = ranges[name]
        colour = COLORS.get(name, OTHER_COLOR)
        out = out + np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)[..., None] * np.asarray(colour)
    return np.clip(out, 0, 1)


def tissue_range(m, ranges, fov_um, dapi="DAPI", gsc="GSC"):
    """Depth range (um) of the slice in the xz projection: the longest run of rows that hold
    tissue. The black planes above and below are trimmed off the xz panels."""
    def norm(name):
        lo, hi = ranges[name]
        return np.clip((crop(m["xz"][name], m, fov_um, "xz") - lo) / max(hi - lo, 1e-9), 0, 1)

    ok = np.zeros(m["xz"][gsc].shape[0], bool)
    if dapi in m["xz"]:
        ok |= np.median(norm(dapi), axis=1) >= .05
    ok |= np.percentile(norm(gsc), 99, axis=1) >= .25
    best, start = (0, 0), None
    for i, v in enumerate(np.r_[ok, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            best = max(best, (start, i), key=lambda t: t[1] - t[0])
            start = None
    if best[1] <= best[0]:          # nothing passed the thresholds: keep the whole stack
        best = (0, len(ok))
    return best[0] * m["pz"], best[1] * m["pz"]
