# gsc-invasion-exvivo

Analysis pipeline for the ex vivo organotypic brain-slice assay: how far GSCs spread from their
spheroid, and how much they proliferate, measured directly from Imaris `.ims` files.

The unit of analysis is **one brain slice**. The readouts are:

* **cumulative GSC volume vs 3D distance from the spheroid centre**, mean ± SEM per condition;
* **R90** (and R50): the distance holding 90 % (50 %) of a slice's GSC volume — the main measure
  of spread. Unlike the furthest cell, it is not set by a single stray object;
* **GSC volume** per slice;
* **pHH3⁺ cells per mm³ GSC**, optional, from the Imaris `Cell` statistics export.

It also builds the image panels and the multipanel method figure from the same files.

Code only — no data, no results.

## Requirements

Python 3.9 or newer and `pip install -r requirements.txt` (numpy, scipy, pandas, matplotlib, h5py).
No Imaris licence and no MATLAB are needed to run the analysis.

## Input

One `.ims` per brain slice, each holding a **binary mask channel** of the GSCs. In Imaris, make the
GSC surface, then write it back into the image with `Image Edit → Object Masking Channels…`; the new
channel's name starts with `Masked`. [`imaris/XTMaskSurfacesFolder.py`](imaris/XTMaskSurfacesFolder.py)
is an Imaris XTension that does this for every `.ims` in a folder and saves the masked copies
alongside, so the originals keep their surfaces.

The mask is the only thing measured, so everything below depends on it being a sensible
segmentation — always check `qc_slices.png` before trusting the numbers.

Arrange the files either as one folder per condition (the folder name becomes the condition):

```
experiment/
├── DMSO/        slice1.ims  slice2.ims  slice3.ims
├── inhibitorX/  slice4.ims  slice5.ims
└── inhibitorY/  slice6.ims  slice7.ims
```

or all in one folder, with `--condition-from name` and a `--pattern` that marks the condition as
`(?P<condition>...)`.

## Running

```bash
python -m gsc_invasion --input experiment --out results \
    --conditions DMSO,inhibitorX,inhibitorY --reference DMSO
```

The first condition is the reference unless `--reference` says otherwise; it is drawn in grey and
every other condition is compared with it. Add `--phh3` to also count pHH3⁺ cells; the Imaris
`Cell_*Detailed*.csv` export is looked for in the `<slice>_Statistics` folder next to the image, or
under `--phh3-stats-root`.

Reading a mask takes a few seconds to a few minutes per slice. The grids are cached in
`results/grids.pkl`, so `--reuse` re-makes the figures without reading the images again — use it
when only the order, the colours or the axis limits change. `--help` lists every option.

## Output

| File | What it is |
|---|---|
| `qc_slices.png` / `.pdf` | **Look at this first.** Every mask projected along z, with the spheroid centre (+) and the R50 (dashed) and R90 (solid) circles. |
| `cumulative_volume_distance.*` | Cumulative GSC volume (%) vs distance, mean ± SEM per condition. |
| `cumulative_volume_distance_absolute.*` | The same in mm³. |
| `r90_distance_bar.*` | R90 per condition: bars mean ± SEM, dots = slices, brackets with the p-value. |
| `gsc_volume_bar.*`, `phh3_per_gsc_volume_bar.*` | GSC volume and pHH3 per GSC volume, same style. |
| `per_slice.csv` | One row per slice: GSC volume, R50, R90, the centre, the pHH3 count, the mask channel used. |
| `stats.csv` | Per comparison: n, mean ± SEM, ratio, Welch and Mann-Whitney p, Holm-corrected p, Hedges' g. |
| `README_stats.txt` | The same numbers as readable text, with the settings used. |

Figures are written as PNG (300 dpi), PDF and SVG; the PDF and SVG keep text as text, so labels can
be edited in Illustrator or Inkscape.

## Image panels and the method figure

```bash
python -m gsc_invasion.panels --input experiment --out panels --results results \
    --channels "GSC=488_GFP,pHH3=Cy5,DAPI=DAPI" --conditions DMSO,inhibitorX,inhibitorY
```

A channel is given as a 0-based index or as the start of its name in the `.ims`; names keep one
command working across runs whose channel order differs. The first channel listed is the GSC
channel, which is also what the spheroid is centred on. Projections are read at resolution level 2
and cached in `panels/mips.pkl`.

| File | What it is |
|---|---|
| `mip_panel.*` | Every slice, grouped by condition: a merge row, one row per channel, and an xz row. One display range per channel for the whole run, so slices can be compared by eye. |
| `mip_merge.*` | One representative slice per condition, merge only. |
| `method_figure.*` | The multipanel page at final printed size: **A** the method on one example slice (merge, the GSC mask projected along z with the spheroid centre and the R50/R90 circles, and the mask in xz), **B** that slice's cumulative curve, **C** a merge per condition, **D** the cumulative curves of all conditions, **E** the R90 bar plot. |

`--figures panel` makes the big panel alone and is the only one that works without `--results`.
The representative of a condition is the slice whose R90 is closest to the mean R90 of that
condition; `--representatives DMSO=slice2,inhibitorX=slice5` and `--example` override that choice.

## How the measurement works

1. **GSC volume.** The mask is read at full resolution and binned onto a fine grid (10 µm by
   default). Every fine voxel stores the fraction of its volume that is masked, so the total is the
   true volume of the mask in mm³, independent of how the image was sampled.
2. **Analysis voxels.** The fine grid is pooled into 30 µm voxels; the *cellularity* of a voxel is
   the fraction of it filled with GSC.
3. **Spheroid centre.** All slices in the run are pooled and the median cellularity of the occupied
   voxels is taken as one threshold for the run. Within a slice, the largest 3D-connected group of
   voxels above that threshold is the dense core, and the centre is the GSC-weighted centre of that
   core. This finds the spheroid body rather than the centre of mass of all GSCs, which the invading
   cells would drag outwards.
4. **Spread.** Each fine voxel's 3D distance to the centre gives the cumulative curve; R50 and R90
   are read off it.
5. **Proliferation.** pHH3⁺ cells falling inside GSC-occupied analysis voxels, divided by the GSC
   volume in those voxels.
6. **Statistics.** One slice is one data point. Each condition is compared with the reference by a
   Welch t-test, Holm-corrected over the other conditions. `stats.csv` also carries the
   Mann-Whitney p-value and Hedges' g. With fewer than about 5 slices per group the Mann-Whitney
   test cannot reach p < 0.05 whatever the difference, so it is a check on the t-test rather than a
   replacement for it.

## Layout

```
gsc_invasion/
├── imaris.py      reading .ims geometry, mask channels and statistics exports
├── grids.py       fine and analysis grids, spheroid centre, cumulative curve, pHH3 index
├── discovery.py   which files to analyse, their condition, their pHH3 export
├── stats.py       Welch, Holm, Mann-Whitney, Hedges' g
├── figures.py     curves, bar plots, QC contact sheet
├── mips.py        projections of the slices, display ranges, merges
├── panels.py      image panels and the method figure (second command line)
└── cli.py         the command line
imaris/XTMaskSurfacesFolder.py   Imaris XTension: write GSC surfaces back as a mask channel
```

## License

MIT — see [LICENSE](LICENSE).
