"""From a GSC mask channel to the readouts of one brain slice.

1. ``slice_grids``   the mask is read at full resolution and binned onto a fine grid (10 um by
   default). Every fine voxel holds the fraction of its volume that is masked, so the GSC volume
   is the true volume of the mask and does not depend on how the image was sampled. The fine grid
   is then pooled into analysis voxels (30 um); the "cellularity" of an analysis voxel is the
   fraction of it filled with GSC.
2. ``core_centre``   the spheroid centre: the GSC-weighted centre of the dense core, which is the
   largest 3D-connected group of analysis voxels whose cellularity reaches a threshold. The
   threshold is pooled over every slice of the run (see ``pooled_threshold``). Using the dense
   core rather than the centre of mass of all GSC keeps the centre on the spheroid body instead
   of letting the invading cells drag it outwards.
3. ``cumulative``    cumulative GSC volume against 3D distance from that centre, and R50 / R90,
   the distances holding 50 % and 90 % of the slice's GSC volume.
4. ``phh3_index``    pHH3+ cells inside GSC-occupied analysis voxels, per mm3 of GSC volume in
   those voxels.
"""
from __future__ import annotations

import os

import numpy as np
from scipy import ndimage

from . import imaris

__all__ = ["slice_grids", "pooled_threshold", "core_centre", "cumulative", "phh3_index"]


def slice_grids(path, mask_spec, level=0, fine=10.0, binsize=30.0, slab=64, verbose=True):
    """Read the mask of one slice onto the fine and the analysis grid.

    The mask is read in slabs of ``slab`` planes, so a full-resolution stack never has to fit in
    memory. The fine grid is snapped to multiples of ``binsize``, which makes the pooling exact.

    Returns a dict with ``gf`` (GSC volume fraction per fine voxel), ``gc`` (GSC volume per
    analysis voxel, um3), ``cell`` (cellularity per analysis voxel), the grid origin and the
    total ``gsc_volume_mm3``.
    """
    geo = imaris.geometry(path, level)
    ch = imaris.mask_channel(path, mask_spec)
    if ch is None:
        raise ValueError(f"{os.path.basename(path)}: no mask channel {mask_spec!r}. "
                         f"The channels in this file are {geo['names']}")
    zs, ys, xs = imaris.mask_bbox(path, ch, level, geo)
    px, py, pz = geo["px"], geo["py"], geo["pz"]

    # image voxel centres of the crop (um)
    xc = geo["x0"] + (np.arange(xs.start, xs.stop) + .5) * px
    yc = geo["y0"] + (np.arange(ys.start, ys.stop) + .5) * py
    zc = geo["z0"] + (np.arange(zs.start, zs.stop) + .5) * pz
    x0, y0, z0 = (np.floor(c[0] / binsize) * binsize for c in (xc, yc, zc))
    per = int(round(binsize / fine))
    NX, NY, NZ = (int(np.ceil((c[-1] - o) / binsize)) + 1
                  for c, o in ((xc, x0), (yc, y0), (zc, z0)))
    nx, ny, nz = NX * per, NY * per, NZ * per
    fxi = np.clip(np.floor((xc - x0) / fine).astype(int), 0, nx - 1)
    fyi = np.clip(np.floor((yc - y0) / fine).astype(int), 0, ny - 1)
    fzi = np.clip(np.floor((zc - z0) / fine).astype(int), 0, nz - 1)

    pos = np.zeros((nz, ny, nx), np.float64)
    for a in range(0, len(zc), slab):
        b = min(a + slab, len(zc))
        m = imaris.read_block(path, level, ch,
                              slice(zs.start + a, zs.start + b), ys, xs) > 0
        if not m.any():
            continue
        iz, iy, ix = np.nonzero(m)
        np.add.at(pos, (fzi[a:b][iz], fyi[iy], fxi[ix]), 1.0)

    # image voxels per fine voxel (separable), so partly covered fine voxels are not over-counted
    cz, cy, cx = (np.bincount(i, minlength=n).astype(float)
                  for i, n in ((fzi, nz), (fyi, ny), (fxi, nx)))
    cnt = cz[:, None, None] * cy[None, :, None] * cx[None, None, :]
    gf = np.where(cnt > 0, pos / np.maximum(cnt, 1), 0.0)
    gc = (gf * fine ** 3).reshape(NZ, per, NY, per, NX, per).sum(axis=(1, 3, 5))   # um3 per voxel
    cell = gc / binsize ** 3
    if verbose:
        print(f"    mask channel {ch} ({geo['names'].get(ch)}), image voxel "
              f"{px:.2f} x {py:.2f} x {pz:.2f} um, fine grid {nz} x {ny} x {nx}", flush=True)
    return dict(gf=gf.astype(np.float32), gc=gc.astype(np.float32), cell=cell.astype(np.float32),
                x0=float(x0), y0=float(y0), z0=float(z0), fine=float(fine), binsize=float(binsize),
                shape=(NZ, NY, NX), mask_channel=int(ch), mask_name=geo["names"].get(ch),
                voxel_um=(float(px), float(py), float(pz)),
                gsc_volume_mm3=float(gf.sum()) * fine ** 3 / 1e9)


def pooled_threshold(grids):
    """Cellularity threshold for the dense core: the median over the occupied analysis voxels of
    every slice in the run. One threshold for the whole run, so the core of a sparse slice is
    found by the same rule as the core of a dense one."""
    return float(np.median(np.concatenate([g["cell"][g["gc"] > 0].ravel() for g in grids])))


def core_centre(g, threshold):
    """GSC-weighted centre (x, y, z in um) of the largest connected group of analysis voxels
    whose cellularity reaches ``threshold``. Without such a voxel, all GSC is used."""
    NZ, NY, NX = g["shape"]
    b = g["binsize"]
    high = (g["gc"] > 0) & (g["cell"] >= threshold)
    lab, n = ndimage.label(high, structure=np.ones((3, 3, 3)))
    if not n:
        w = g["gc"]
    else:
        k = int(np.argmax(ndimage.sum(g["gc"], lab, index=np.arange(1, n + 1)))) + 1
        w = g["gc"] * (lab == k)
    Z, Y, X = np.meshgrid(g["z0"] + (np.arange(NZ) + .5) * b,
                          g["y0"] + (np.arange(NY) + .5) * b,
                          g["x0"] + (np.arange(NX) + .5) * b, indexing="ij")
    s = w.sum()
    return tuple(float((A * w).sum() / s) for A in (X, Y, Z))


def cumulative(g, centre, radii):
    """Cumulative GSC volume (mm3) at each radius, plus R50 and R90 (um).

    Every fine voxel contributes its GSC volume at its own 3D distance from ``centre``.
    """
    f = g["fine"]
    iz, iy, ix = np.nonzero(g["gf"] > 0)
    w = g["gf"][iz, iy, ix].astype(np.float64) * f ** 3 / 1e9
    d = np.sqrt((g["x0"] + (ix + .5) * f - centre[0]) ** 2
                + (g["y0"] + (iy + .5) * f - centre[1]) ** 2
                + (g["z0"] + (iz + .5) * f - centre[2]) ** 2)
    o = np.argsort(d)
    cw, ds = np.cumsum(w[o]), d[o]
    frac = cw / cw[-1]
    return (np.interp(radii, ds, cw, left=0.0),
            float(np.interp(.5, frac, ds)), float(np.interp(.9, frac, ds)))


def phh3_index(g, points):
    """pHH3 per GSC volume for one slice.

    ``points`` are the pHH3 object centres (um, DataFrame with x, y, z, same frame as the image).
    A cell counts when it falls in a GSC-occupied analysis voxel; the volume it is divided by is
    the GSC volume of those occupied voxels, not the volume of the whole slice.

    Returns (cells per mm3 GSC, cells counted, GSC volume of the occupied voxels in mm3).
    """
    NZ, NY, NX = g["shape"]
    b = g["binsize"]
    occ = g["gc"] > 0
    v = float(g["gc"][occ].sum()) / 1e9
    if not len(points) or v <= 0:
        return float("nan"), 0, v
    ix = np.floor((points["x"].to_numpy(float) - g["x0"]) / b).astype(int)
    iy = np.floor((points["y"].to_numpy(float) - g["y0"]) / b).astype(int)
    iz = np.floor((points["z"].to_numpy(float) - g["z0"]) / b).astype(int)
    inside = ((ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY) & (iz >= 0) & (iz < NZ))
    n = int(occ[iz[inside], iy[inside], ix[inside]].sum())
    return n / v, n, v
