# ixtli

ixtli classifies a whole-slide image from a small number of tiles chosen on its thumbnail.
A U-Net scores every tile from the slide thumbnail, a Gumbel top-k draws k tiles from the
scores, and only those tiles are encoded and classified by an attention-MIL head. The
selector and the head are trained together, in one stage, from the classification loss.

- **Selector.** A U-Net with a ResNet-34 encoder initialized from ImageNet and a random
  decoder maps a 1024 x 1024 thumbnail to a 336 x 336 score map, read at each tile's grid
  cell.
- **Selection.** At inference, k tiles are drawn without replacement with probability
  proportional to softmax(s / T) (Gumbel top-k); the paper uses T = 0.5. In training the
  draw is relaxed with the entropic optimal-transport soft top-k of Xie et al. (2020).
- **Classifier.** Attention-based MIL with gated attention (Ilse et al., 2018), at the
  layer sizes of CLAM-SB, trained from random weights. Its attention is restricted to the
  selected tiles.
- **Training step.** Each slide is classified at three budgets, following the sandwich
  rule of Yu and Huang (2019): 4 tiles, a budget drawn log-uniformly on [4, 64], and the
  whole bag. An alignment term trains the distribution of the selector's scores towards
  the head's attention over the whole bag.


The trainer's docstring (`src/ixtli/train/ixtli.py`) describes the model, the objective and
every ablation switch.

The experiments of the paper (the competitor methods, the evaluation over tile budgets,
the baselines on every tile, the cost, the statistics, the figures and the tables) are
built on this library in a separate repository, `ixtli-experiments`.

## Predict a slide

`ixtli-predict` classifies one whole-slide image with a trained run, from the slide file alone.
[LazySlide](https://lazyslide.readthedocs.io) segments the tissue and encodes the tiles:

```bash
pip install "ixtli[lazyslide]"
ixtli-predict --wsi SLIDE.svs --run RUN_DIR --fold 0 --classes ER- ER+ --out SLIDE.json
```

`RUN_DIR` is a run directory written by `ixtli-train` (`run.yaml` and `checkpoints/`). The size
of the features and the number of classes are read from its checkpoint, so no cohort file is
needed. The command

1. segments the tissue with LazySlide (`--tissue`, its HEST model by default) and lays 256 px
   tiles at 0.5 microns per pixel on it;
2. scores every tile on the thumbnail with the run's selector and draws k of them (`--k`,
   256 by default);
3. reads only these k tiles from the slide, encodes them with the encoder of the run's
   features (`--encoder`, a model of LazySlide: `conch_v1.5`, the paper's, by default) and
   classifies them with the run's head.

The features of the whole slide are never extracted. The command prints the class
probabilities and the time of each step; `--out` also writes them, with the coordinates of the
chosen tiles, to a JSON file. The draw is random, as in training; `--seed` makes it
reproducible. `ixtli-predict --help` lists the other options.

The HEST model reads the slide at 1 micron per pixel and takes from half a minute to five minutes
per slide on a GPU, most of the time of the command. `--tissue thresholds` finds the tissue in
seconds without a network, and `--coords` takes a file of tile coordinates of the slide (a
feature file, or TRIDENT's `_patches.h5`) in place of LazySlide's tissue and tiles. The same from
Python:

```python
from ixtli.predict import predict_wsi

result = predict_wsi('SLIDE.svs', 'RUN_DIR', fold=0, classes=['ER-', 'ER+'], seed=0)
result.probabilities          # {'ER-': ..., 'ER+': ...}
result.coords, result.times   # the chosen tiles (level-0 x, y) and the seconds of each step
```

LazySlide downloads the weights of its models from the Hugging Face Hub on first use, under each
model's license. Several are gated (CONCH v1.5 comes with MahmoodLab/TITAN): request access on
their pages, then `hf auth login` or set `HF_TOKEN`. A GPU is used when there is one (`--device`).

## Features

ixtli does not extract features. Training reads them from one HDF5 file per slide, `features`
and `coords` (`docs/data.md`), written by any tool: TRIDENT's files are read as they are, and
`ixtli.lazyslide` writes LazySlide's:

```python
import lazyslide as zs
from ixtli.lazyslide import export, lay_tiles

wsi = zs.open_wsi('SLIDE.svs', store=None)
lay_tiles(wsi)                                # tissue, and 256 px tiles at 0.5 microns per pixel
zs.tl.feature_extraction(wsi, 'conch_v1.5')
export(wsi, 'conch_v1.5', 'features/SLIDE.h5')
```

The features of the paper were extracted with TRIDENT. LazySlide lays other tiles and prepares
them in another way, so its features are close to the paper's but not equal; the paper's numbers
are reproduced from TRIDENT's features
([ixtli-MIDL](https://github.com/PREMIS-Lab/ixtli-MIDL)).

## Install

Python 3.11 or later, from PyPI:

```bash
pip install ixtli                  # training and inference from feature files
pip install "ixtli[lazyslide]"     # with LazySlide, to classify a slide from its file
```

From a clone of this repository, with the tests:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"     # the library and pytest, from a clone of this repository
pytest                      # unit tests and a synthetic training and inference run, CPU only
```

PyTorch comes from PyPI; for a given CUDA version, install the matching `torch` and
`torchvision` first, as described at pytorch.org.

OpenSlide comes with `openslide-bin`; no system package is needed.

## Quickstart

`examples/quickstart.ipynb` walks through the basic example in a notebook: the input format, a
short training on the CPU and the inference on one slide (`pip install -e ".[examples]"` adds
Jupyter and matplotlib). The same steps from the command line, on a synthetic cohort of twelve
slides, take a few minutes on the CPU:

```bash
python examples/make_synthetic_cohort.py /tmp/ixtli_demo
ixtli-train --cohort /tmp/ixtli_demo/cohort.yaml --output-root /tmp/ixtli_demo/outputs \
    --folds 0 --seed 0 --epochs 20 --lr 1e-3 --patience 20 --k 8 --k-min 2 --unet-arch simple \
    --thumbnail-size 64 --grid-size 32 --device cpu
python examples/infer.py --cohort /tmp/ixtli_demo/cohort.yaml \
    --output-root /tmp/ixtli_demo/outputs --run ixtli_seed0 --fold 0 --slide slide00 --k 8
```

## Data

A cohort is described by one `cohort.yaml` that names the label table, the split files,
the per-slide feature files and the slide images (`docs/data.md`). Each feature file is an
HDF5 file with the tile features under `features` and the level-0 coordinates of the tiles'
top-left corners under `coords`. `examples/cohort.yaml` is a commented cohort file, with a
label table (`examples/labels.csv`) and a fold (`examples/splits/splits_0.csv`) in this format.

## Training

Every output goes under an output root, `IXTLI_OUTPUT` or `--output-root`:

```
$IXTLI_OUTPUT/<cohort>/<run>/                    run.yaml, checkpoints/, history_fold_{k}.csv
$IXTLI_OUTPUT/cache/<cohort>/thumbnails_<size>/  thumbnails
```

```bash
export IXTLI_DATA=/path/to/data IXTLI_OUTPUT=/path/to/outputs

# ixtli with the recipe of the paper (T = 0.5) on ten folds
ixtli-train --cohort cohort.yaml --folds 0-9 --seed 32 --sample-temperature 0.5 \
    --run ixtli_temp05_seed32

# an ablation: a run of its own name, with trainer switches
ixtli-train --cohort cohort.yaml --folds 0-9 --seed 32 --attn-align 0 --run ixtli_align0_seed32
```

A run writes `run.yaml` with its settings and, per fold, `checkpoints/unet_fold_{k}.pt`,
`checkpoints/head_fold_{k}.pt` and `history_fold_{k}.csv`. A fold whose two checkpoints exist
is skipped, so a run can be resumed.

## Inference

`ixtli.inference` loads a trained fold, scores the tiles on the thumbnail, draws k of them
and classifies them; only the chosen tiles need features.

```python
import numpy as np
import torch
from ixtli import config, inference
from ixtli.data.slides import read_coords, read_thumbnail

cohort = config.load_cohort('cohort.yaml')
run = inference.resolve_run(config.output_root(), cohort, 'ixtli_temp05_seed32')
settings = inference.read_run(run)
unet = inference.load_selector(run, fold=0)
head = inference.load_head(run, fold=0, in_dim=cohort.feature_dim, n_classes=cohort.n_classes)

thumb, level0 = read_thumbnail(cohort, slide_id, settings['thumbnail_size'])
coords, _ = read_coords(cohort, slide_id)
scores = inference.selector_scores(unet, thumb, coords, level0, settings['grid_size'])
tiles = inference.sample_tiles(scores, 256, np.random.default_rng(0),
                               settings.get('sample_temperature', 1.0))
probabilities = inference.predict(head, features_of(tiles))   # features of the chosen tiles
```

`inference.predict_slide` does the same from the whole-slide image, and reads and encodes only
the k chosen tiles. The candidate tiles are the slide's tile coordinates (a file of them, or
`ixtli.lazyslide.tissue_tiles`), and the encoder is any function from a list of tile images to
their features:

```python
from ixtli.data.slides import read_tile_grid

coords, grid = read_tile_grid('job/20x_256px_0px_overlap/patches/SLIDE_patches.h5')
result = inference.predict_slide('SLIDE.svs', coords, grid, encoder, unet, head, settings,
                                 k=256, rng=np.random.default_rng(0))
result.probabilities, result.tiles
```

The tiles reach the encoder as they were read for the features of the file, by TRIDENT or by
LazySlide (`ixtli.data.slides.read_tiles`); the encoder must then prepare them as the run's
features were prepared, since another preparation gives other features without any error.
LazySlide's H-optimus-0, for one, resizes the tiles with another filter than TRIDENT's. `ixtli.lazyslide.LazySlideEncoder` gives LazySlide's encoders,
and `ixtli-predict --check` compares the features and the prediction with a feature file of the
slide; `examples/infer_slide.py` runs it on a slide of a cohort, with the cohort's class names.

## Layout

```
src/ixtli/
  config.py              cohort files and output locations
  selection.py           Gumbel top-k, soft top-k, sampling without replacement
  inference.py           a trained run: selector scores, the draw of k tiles, the prediction
  lazyslide.py           tiles, features and encoders from LazySlide (the extra lazyslide)
  predict.py             one slide from its file: its tiles, k of them encoded (ixtli-predict)
  metrics.py             slide-level metrics
  data/                  labels and folds; feature files; thumbnails, coordinates and bags
  models/                selector U-Nets; attention-MIL heads (gated ABMIL, CLAM-SB, CLAM-MB,
                         DSMIL, ACMIL, TransMIL, DTFD-MIL)
  train/ixtli.py         the trainer (ixtli-train)
  data/synthetic.py      a small synthetic cohort, for the examples and the tests
examples/                a quickstart notebook, a commented cohort file with labels and a fold,
                         the synthetic cohort, inference on one slide from its features or
                         from the slide file
docs/                    the input format
tests/                   unit tests and a synthetic training and inference run
```

## References

- Cao, Z. et al. Learning to rank: from pairwise approach to listwise approach. ICML 2007.
- He, K. et al. Deep residual learning for image recognition. CVPR 2016.
- Ilse, M., Tomczak, J., Welling, M. Attention-based deep multiple instance learning.
  ICML 2018.
- Kool, W., van Hoof, H., Welling, M. Stochastic beams and where to find them: the
  Gumbel-top-k trick for sampling sequences without replacement. ICML 2019.
- Lu, M. Y. et al. Data-efficient and weakly supervised computational pathology on
  whole-slide images. Nature Biomedical Engineering, 2021.
- Xie, Y. et al. Differentiable top-k operator with optimal transport. NeurIPS 2020.
- Yu, J., Huang, T. Universally slimmable networks and improved training techniques.
  ICCV 2019.

## License

Apache 2.0 (`LICENSE`).
