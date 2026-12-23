# Cohorts and inputs

A cohort is described by one `cohort.yaml` (`ixtli.config`). A cohort needs:

- **a label table**, a CSV with `slide_id`, `label` (an index into the cohort's `classes`)
  and `case_id` (the patient, used to group the folds);
- **folds**, `splits_{k}.csv` files with the columns `train`, `val` and `test`, each a
  list of slide ids;
- **the slides**, whole-slide images read with OpenSlide; the selector reads their thumbnails;
- **the store of each slide**, written by LazySlide, with the slide's tiles and their features.

```yaml
name: tcga_brca_er
classes: [ER-, ER+]
labels: labels.csv
splits: splits
features:
  key: conch_v1.5
  dim: 768
slides:
  wsi: ${IXTLI_DATA}/tcga_brca/slides/{slide_id}.svs
```

Paths may use environment variables, written `${NAME}`; relative paths are relative to the
cohort file; per-slide paths contain the placeholder `{slide_id}`. `examples/` holds a commented
cohort file with a label table and a fold in this format, and
`examples/make_synthetic_cohort.py` writes a complete small cohort.

## Stores

LazySlide saves what it computes on a slide in a Zarr store, by default `SLIDE.zarr` next to
`SLIDE.svs`. These steps write a store that ixtli reads:

```python
import lazyslide as zs
from ixtli.lazyslide import lay_tiles

wsi = zs.open_wsi('SLIDE.svs')
lay_tiles(wsi)
zs.tl.feature_extraction(wsi, 'conch_v1.5')
wsi.write()
```

| Key of the cohort file | Content |
|---|---|
| `features.key` | the encoder, by its name in LazySlide: the features are the table `conch_v1.5_tiles` of the store. A store may hold the features of several encoders |
| `features.dim` | the size of a feature |
| `features.path` | the path of the stores when they are not next to the slides, such as `${IXTLI_DATA}/tcga_brca/stores/{slide_id}.zarr` |

`lay_tiles` lays 256 x 256 px tiles at 0.5 microns per pixel without overlap on the tissue that
LazySlide's HEST model finds. Any other tiles laid with LazySlide under its default name, `tiles`,
serve too, but `ixtli-predict` lays those of `lay_tiles` unless it is given the store
(`--coords SLIDE.zarr`).

A store also keeps the metadata of the slide's file (the scan date and the file name, among others):
handle it with the same care as the slide before sharing it.

A store is a directory of some 75 small files. On a network disk, `ixtli-train --feature-cache DIR`
copies the features once to a local directory, and training then takes as long as from HDF5 files.

## HDF5 files

Features that were extracted with another tool are read from one HDF5 file per slide, named by
`features.path`. TRIDENT's files, from which the paper's results come, are read as they are:

```yaml
features:
  path: ${IXTLI_DATA}/tcga_brca/features_conch_v15/{slide_id}.h5
  dim: 768
```

| Item | Shape or type | Content |
|---|---|---|
| `features` (or the dataset named by `features.key`) | [N, D] float16 or float32 | one feature per tile |
| `coords` | [N, 2] integers | level-0 `(x, y)` of each tile's top-left corner, in the order of `features` |
| `coords` attributes `patch_size`, `patch_size_level0` | integers | the side of a tile in pixels of its image and at level 0; read only by `ixtli-predict --coords`. TRIDENT's `level0_magnification` and `target_magnification` are read in place of the second when present |
| `coords` attribute `level_dim` | [2] integers | level-0 width and height of the slide; needed for slides stored as images |

The coordinates must be in the level-0 pixels of the image the thumbnail is read from. A cohort
whose slides are stored as images gives `slides.thumbnail` or `slides.image` in place of
`slides.wsi`. `ixtli-predict` encodes with LazySlide, whose preparation of the tiles is not
TRIDENT's for every encoder (H-optimus-0 is resized with another filter); `--check` shows the
difference on a slide.

The cohorts of the paper, their sources and the scripts that prepare their inputs are
documented in the experiments repository (`ixtli-experiments`, `docs/data.md`).
