# Cohorts and inputs

A cohort is described by one `cohort.yaml` (`ixtli.config`). A cohort needs:

- **a label table**, a CSV with `slide_id`, `label` (an index into the cohort's `classes`)
  and `case_id` (the patient, used to group the folds);
- **folds**, `splits_{k}.csv` files with the columns `train`, `val` and `test`, each a
  list of slide ids;
- **features**, one HDF5 file per slide with the tile features under `features`
  ([N, D]) and the level-0 coordinates of the tiles' top-left corners under `coords`
  ([N, 2]);
- **an image** of each slide from which the thumbnail is read: a whole-slide image read
  with OpenSlide, or, for cohorts stored as images, a thumbnail or the full image. In the
  second case the level-0 size of the image is read from the `level_dim` attribute of the
  `coords` dataset.

```yaml
name: tcga_brca_er
classes: [ER-, ER+]
labels: labels.csv
splits: splits
features:
  path: ${IXTLI_DATA}/tcga_brca/features_conch_v15/{slide_id}.h5
  dim: 768
slides:
  wsi: ${IXTLI_DATA}/tcga_brca/slides/{slide_id}.svs
```

Paths may use environment variables, written `${NAME}`; relative paths are relative to the
cohort file; per-slide paths contain the placeholder `{slide_id}`. `examples/` holds a commented
cohort file with a label table and a fold in this format, and
`examples/make_synthetic_cohort.py` writes a complete small cohort.

## Feature files

| Item | Shape or type | Content |
|---|---|---|
| `features` (the dataset named by `features.key`) | [N, D] float16 or float32 | one feature per tile |
| `coords` | [N, 2] integers | level-0 `(x, y)` of each tile's top-left corner, in the order of `features` |
| `coords` attributes `patch_size`, `patch_size_level0` | integers | the side of a tile in pixels of its image and at level 0; read only for inference from the slide file (`read_tile_grid`). TRIDENT's `level0_magnification` and `target_magnification` are read in place of the second when present |
| `coords` attributes `read_level`, `read_size` | integers, optional | the pyramid level the tiles were read from and their side in its pixels, written by `ixtli.lazyslide` so that inference reads them as LazySlide did; without them the tiles are read as TRIDENT does |
| `coords` attribute `level_dim` | [2] integers | level-0 width and height of the slide; needed for cohorts stored as images, read from the slide otherwise |

The selector places each tile on its score map from `coords` and the slide's level-0 size, so
the coordinates must be in the level-0 pixels of the image the thumbnail is read from.

## Features

ixtli reads feature files and does not extract them; any tool that writes the datasets above
serves, with the tiles and the encoder of one's choice. `ixtli.data.features.write_features`
writes one from arrays, and `ixtli.lazyslide.export` from a slide processed with LazySlide
(README, "Features").

The paper uses tiles of 256 x 256 px at 20x without overlap and CONCH v1.5 features
(768-d), extracted with TRIDENT. TRIDENT reads the magnification from the slide's metadata
and sizes the level-0 tile so that every tile covers the tissue of a 256 px tile at 20x; its
feature files hold `features` and `coords` as above. To classify a new slide, `ixtli-predict`
takes the tiles from LazySlide or from a file, and encodes only those it chooses (README,
"Predict a slide").

The cohorts of the paper, their sources and the scripts that prepare their inputs are
documented in the experiments repository (`ixtli-experiments`, `docs/data.md`).
