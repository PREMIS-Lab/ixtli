"""Classify one whole-slide image from its file with a trained ixtli run: ``ixtli-predict``.

Only the slide and a run directory written by ``ixtli-train`` (``run.yaml`` and
``checkpoints/``) are needed: no cohort file, no tile coordinates, no features of the slide.

1. TRIDENT segments the tissue and lays the tile grid with the settings of the paper's
   preprocessing: its ``hest`` segmenter at 10x, then the 256 px tiles at 20x, without overlap,
   that touch the tissue. Its files go to a temporary directory, removed afterwards.
2. The run's selector scores every tile on the slide's thumbnail, and k tiles are drawn as the
   run was trained (:func:`ixtli.inference.predict_slide`).
3. Only these k tiles are read from the slide and encoded, by a TRIDENT patch encoder with its
   own transforms and precision, and the run's head classifies them.

The size of the features and the number of classes are read from the head's checkpoint. The
encoder must be the one the run's features were extracted with (CONCH v1.5 for the paper's).

Usage::

    ixtli-predict --wsi SLIDE.svs --run RUN_DIR --fold 0 --classes ER- ER+
    ixtli-predict --wsi SLIDE.svs --run RUN_DIR --encoder hoptimus0 --seed 0 --out SLIDE.json

From Python::

    from ixtli.predict import predict_wsi

    result = predict_wsi('SLIDE.svs', 'RUN_DIR', fold=0, classes=['ER-', 'ER+'])
    result.probabilities        # {'ER-': ..., 'ER+': ...}

Needs TRIDENT, which is not on PyPI and is installed apart, at the commit this was checked with::

    pip install "trident @ git+https://github.com/mahmoodlab/TRIDENT.git@27f724762550092f4812fb788d0d671f979ac481"

(``pip install --group predict`` in a clone), and the encoder's weights from the Hugging Face
Hub: CONCH v1.5 and H-optimus-0 are gated, so request access on the Hub, then log in
(``hf auth login``) or set ``HF_TOKEN``. The encoders' weights are stored under ``HF_HOME``,
the segmenter's under ``TRIDENT_HOME`` and ``TORCH_HOME``.
"""
import argparse
import importlib
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ixtli import inference
from ixtli.data.slides import TileGrid, read_tile_grid

DEFAULT_ENCODER = 'conch_v15'
# TRIDENT's settings of the tile grid of the paper's preprocessing.
SEGMENTER, SEGMENTATION_MAG = 'hest', 10
TILE_MAG, TILE_SIZE = 20, 256
TRIDENT = ('trident @ git+https://github.com/mahmoodlab/TRIDENT.git'
           '@27f724762550092f4812fb788d0d671f979ac481')
INSTALL = f'pip install "{TRIDENT}"'
# The times of a prediction, in seconds, in the order of the steps.
TIMES = (('load_run', 'loading the run'), ('load_encoder', 'loading the encoder'),
         ('load_segmenter', 'loading the segmenter'), ('segmentation', 'tissue segmentation'),
         ('grid', 'tile grid'), ('selection', 'selection'), ('read', 'tile reading'),
         ('encode', 'tile encoding'), ('classification', 'classification'), ('total', 'total'))


class TridentMissing(ImportError):
    """TRIDENT, which lays the tile grid and provides the encoders, is not installed."""


class InputError(ValueError):
    """The inputs do not fit together: the run, the encoder, the class names or the slide."""


def trident(module='trident'):
    """A module of TRIDENT, imported when first needed: ixtli itself does not need TRIDENT."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as e:
        if (e.name or '').split('.')[0] != 'trident':
            raise
        raise TridentMissing(f'this needs TRIDENT (https://github.com/mahmoodlab/TRIDENT): {INSTALL}') from e


def trident_encoder(name=DEFAULT_ENCODER, device='cpu'):
    """An encoder for :func:`ixtli.inference.predict_slide` from a TRIDENT patch encoder, applied
    as TRIDENT's feature step applies it: the encoder's own transforms (for CONCH v1.5, 448 px
    and its normalization) and, on a GPU, its precision; float32 on the CPU."""
    factory = trident('trident.patch_encoder_models.load').encoder_factory
    model = factory(name).to(device).eval()
    dev = torch.device(device)
    precision = model.precision if dev.type == 'cuda' else torch.float32

    def encode(images):
        x = torch.stack([model.eval_transforms(img) for img in images]).to(dev)
        with torch.inference_mode(), torch.autocast(dev.type, dtype=precision,
                                                    enabled=precision != torch.float32):
            return model(x).float()

    encode.__name__ = name
    return encode


def feature_size(encoder, patch_size=TILE_SIZE):
    """Width of the features ``encoder`` returns, from one plain tile."""
    tile = Image.new('RGB', (patch_size, patch_size), (220, 170, 200))
    return int(torch.as_tensor(encoder([tile])).shape[-1])


def tissue_grid(wsi, device='cpu', workers=0, mpp=None):
    """TRIDENT's tile grid of a slide, with the settings of the paper's preprocessing.

    TRIDENT segments the tissue with its ``hest`` model at 10x (``segment_tissue``) and keeps
    the 256 px tiles at 20x, without overlap, that touch the tissue (``extract_tissue_coords``
    with ``min_tissue_proportion=0``). Its files go to a temporary directory, removed afterwards.
    The tiles are listed column by column (by x, then y), the order of the paper's files.

    Parameters
    ----------
    wsi : str
        The slide, read with OpenSlide.
    device : str
        Where the segmenter runs.
    workers : int
        DataLoader workers of the segmentation. 0 reads the slide in this process, which works
        everywhere, also in a process that cannot start workers.
    mpp : float or None
        Microns per pixel at level 0, for a slide whose metadata lack it.

    Returns
    -------
    coords : ndarray of int64, shape (N, 2)
        Level-0 ``(x, y)`` of the tiles' top-left corners.
    grid : TileGrid
    times : dict
        Seconds to load the segmenter (``load_segmenter``), to segment the tissue
        (``segmentation``) and to lay the tiles (``grid``).
    """
    times = {}
    start = time.perf_counter()
    factory = trident('trident.segmentation_models').segmentation_model_factory
    load_wsi = trident().load_wsi
    segmenter = factory(SEGMENTER)
    times['load_segmenter'] = time.perf_counter() - start
    job = tempfile.mkdtemp(prefix='ixtli-predict-')
    try:
        start = time.perf_counter()
        slide = load_wsi(wsi, reader_type='openslide', lazy_init=False, mpp=mpp)
        try:
            slide.segment_tissue(segmentation_model=segmenter, target_mag=SEGMENTATION_MAG,
                                 job_dir=job, device=device, num_workers=workers)
            times['segmentation'] = time.perf_counter() - start
            start = time.perf_counter()
            path = slide.extract_tissue_coords(target_mag=TILE_MAG, patch_size=TILE_SIZE,
                                               save_coords=job, overlap=0, min_tissue_proportion=0.0)
            coords, grid = read_tile_grid(path)
            # TRIDENT now lists the tiles row by row; the paper's files, from an earlier TRIDENT,
            # column by column. In their order, a seed draws the same tiles as on these files.
            coords = coords.reshape(-1, 2)
            coords = coords[np.lexsort((coords[:, 1], coords[:, 0]))]
            times['grid'] = time.perf_counter() - start
        finally:
            slide.release()
    finally:
        shutil.rmtree(job, ignore_errors=True)
    return coords, grid, times


def check_features(path, coords, features, head, device='cpu', key='features', min_cosine=0.99):
    """Compare the encoder's features of the chosen tiles, and the prediction from them, with
    those of a feature file of the slide written by TRIDENT.

    Tiles missing from the file are counted and left out: a grid laid again may differ from
    the file's by a tile.

    Returns
    -------
    dict
        ``file``; the ``tiles`` compared and those ``missing`` from the file; ``min_cosine``
        and ``mean_cosine``, the cosine similarity of the two features of each tile;
        ``max_probability_difference`` between the predictions from the two sets of features;
        ``ok``, every tile's features agree to ``min_cosine``.
    """
    with h5py.File(path, 'r') as f:
        row = {(int(x), int(y)): i for i, (x, y) in enumerate(f['coords'][:])}
        stored = f[key][:]
    tiles = [(int(x), int(y)) for x, y in np.asarray(coords)]
    present = [i for i, tile in enumerate(tiles) if tile in row]
    if not present:
        raise InputError(f'none of the chosen tiles is in {path}')
    ref = torch.from_numpy(stored[[row[tiles[i]] for i in present]].astype(np.float32))
    ours = features[present].float().cpu()
    cosine = F.cosine_similarity(ours, ref, dim=1)
    difference = inference.predict(head, ref.to(device)) - inference.predict(head, ours.to(device))
    return {'file': os.fspath(path), 'tiles': len(present), 'missing': len(tiles) - len(present),
            'min_cosine': float(cosine.min()), 'mean_cosine': float(cosine.mean()),
            'max_probability_difference': float(np.abs(difference).max()),
            'ok': bool(cosine.min() >= min_cosine)}


@dataclass
class WSIPrediction:
    """What :func:`predict_wsi` returns.

    Attributes
    ----------
    slide : str
    probabilities : dict
        Class name to probability, in the order of the run's classes.
    coords : ndarray of int64, shape (k, 2)
        Level-0 ``(x, y)`` of the top-left corners of the tiles read and classified.
    grid : TileGrid
        The size of the tiles.
    n_tiles : int
        Tiles of the grid, among which the k were drawn.
    features : torch.Tensor, shape (k, dim)
        The encoder's features of the chosen tiles.
    times : dict
        Seconds of each step, the keys of :data:`TIMES`.
    settings : dict
        What was run: ``run``, ``fold``, ``encoder``, ``k``, ``seed``, ``entropy`` (the seed of
        the draw: ``--seed`` repeats a draw made without one), ``device`` and the source of
        the grid, ``coords``.
    check : dict or None
        The comparison with a feature file (:func:`check_features`).
    """
    slide: str
    probabilities: dict
    coords: np.ndarray
    grid: TileGrid
    n_tiles: int
    features: torch.Tensor
    times: dict
    settings: dict
    check: dict = None

    @property
    def prediction(self):
        """The class of highest probability."""
        return max(self.probabilities, key=self.probabilities.get)

    def to_dict(self):
        """The result in plain values, as ``--out`` writes it (without the features)."""
        return {'slide': self.slide, **self.settings,
                'probabilities': {c: float(p) for c, p in self.probabilities.items()},
                'prediction': self.prediction,
                'grid': {'tiles': self.n_tiles, 'patch_size': self.grid.patch_size,
                         'patch_size_level0': round(self.grid.patch_size * self.grid.downsample)},
                'tiles': self.coords.tolist(),
                'times': {name: round(seconds, 3) for name, seconds in self.times.items()},
                'check': self.check}


def run_folds(run):
    """The folds of a run that have a head checkpoint."""
    folder = os.path.join(run, 'checkpoints')
    names = os.listdir(folder) if os.path.isdir(folder) else []
    return sorted(int(m.group(1)) for m in (re.fullmatch(r'head_fold_(\d+)\.pt', n) for n in names) if m)


def class_names(classes, n_classes):
    """The names of the run's classes: ``classes`` or ``class_0``, ``class_1``, ..."""
    if classes is None:
        return [f'class_{c}' for c in range(n_classes)]
    if len(classes) != n_classes:
        raise InputError(f'{len(classes)} class names for a run of {n_classes} classes')
    return [str(c) for c in classes]


def predict_wsi(wsi, run, fold=0, k=256, encoder=DEFAULT_ENCODER, classes=None, device=None,
                seed=None, coords=None, batch_size=64, seg_workers=0, mpp=None, check=None,
                check_key='features', out=None):
    """Classify one whole-slide image with a trained ixtli run, from the slide file alone.

    Parameters
    ----------
    wsi : str
        The slide, in any format OpenSlide reads.
    run : str
        A run directory written by ``ixtli-train``: ``run.yaml`` and ``checkpoints/``.
    fold : int
        The fold whose checkpoints classify the slide.
    k : int
        Tiles to read, encode and classify.
    encoder : str or callable
        The name of the TRIDENT patch encoder of the run's features (``conch_v15``,
        ``hoptimus0``, ...), or an encoder already built, ``encoder(images) -> features``, such
        as :func:`trident_encoder`'s, to load it once for many slides.
    classes : list of str or None
        Names of the classes, in the order of the run's labels.
    device : str or None
        ``cuda`` when available, else ``cpu``.
    seed : int or None
        Seed of the draw of the k tiles; None draws from fresh entropy.
    coords : str or None
        TRIDENT's tile coordinates of the slide (its ``_patches.h5`` or a feature file), in
        place of the segmentation.
    batch_size : int
        Tiles given to the encoder at once.
    seg_workers : int
        DataLoader workers of the segmentation (:func:`tissue_grid`).
    mpp : float or None
        Microns per pixel at level 0, for a slide whose metadata lack it.
    check : str or None
        A feature file of the slide written by TRIDENT, to compare the features of the chosen
        tiles with (:func:`check_features`); ``check_key`` is its dataset of features.
    out : str or None
        Write the result as JSON there (:meth:`WSIPrediction.to_dict`).

    Returns
    -------
    WSIPrediction

    Raises
    ------
    InputError
        If the slide, the coordinates, the feature file, the run's ``run.yaml`` or its checkpoint
        of the fold is missing, the encoder's features do not have the size the head takes, the
        class names do not match the run, or the slide has no tile.
    TridentMissing
        If TRIDENT is needed (an encoder by name or the segmentation) and not installed.
    """
    begin = time.perf_counter()
    wsi, run = os.fspath(wsi), os.fspath(run)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    for label, path in (('slide', wsi), ('coordinates', coords), ('feature file', check)):
        if path is not None and not os.path.exists(path):
            raise InputError(f'no {label} at {os.fspath(path)}')
    if not os.path.exists(os.path.join(run, 'run.yaml')):
        raise InputError(f'{run} is not an ixtli run: no run.yaml')
    if not os.path.exists(os.path.join(run, 'checkpoints', f'head_fold_{fold}.pt')):
        raise InputError(f'{run} has no checkpoint of fold {fold}; its folds: '
                         f'{", ".join(map(str, run_folds(run))) or "none"}')
    times = {}

    start = time.perf_counter()
    settings = inference.read_run(run)
    in_dim, n_classes = inference.head_shape(run, fold)
    names = class_names(classes, n_classes)
    head = inference.load_head(run, fold, in_dim, n_classes, device)
    unet = inference.load_selector(run, fold, device)
    times['load_run'] = time.perf_counter() - start

    start = time.perf_counter()
    name = encoder if isinstance(encoder, str) else getattr(encoder, '__name__', type(encoder).__name__)
    encode = trident_encoder(encoder, device) if isinstance(encoder, str) else encoder
    dim = feature_size(encode)
    if dim != in_dim:
        raise InputError(f'the encoder {name} gives {dim} features per tile and the head of the run '
                         f'takes {in_dim}: give the encoder the run was trained on')
    times['load_encoder'] = time.perf_counter() - start

    if coords is None:
        grid_coords, grid, grid_times = tissue_grid(wsi, device, seg_workers, mpp)
        times.update(grid_times)
    else:
        grid_coords, grid = read_tile_grid(coords)
    if len(grid_coords) == 0:
        raise InputError(f'{wsi}: no tile on the tissue')

    draw = np.random.SeedSequence(seed)
    result = inference.predict_slide(wsi, grid_coords, grid, encode, unet, head, settings, k=k,
                                     rng=np.random.default_rng(draw), batch_size=batch_size,
                                     device=device, times=times)
    chosen = grid_coords[result.tiles]
    report = None if check is None else check_features(check, chosen, result.features, head,
                                                       device, check_key)
    times['total'] = time.perf_counter() - begin

    prediction = WSIPrediction(
        slide=wsi, probabilities=dict(zip(names, (float(p) for p in result.probabilities))),
        coords=chosen, grid=grid, n_tiles=len(grid_coords), features=result.features,
        times={key: times[key] for key, _ in TIMES if key in times},
        settings={'run': run, 'fold': fold, 'encoder': name, 'k': k, 'seed': seed,
                  'entropy': draw.entropy, 'device': device,
                  'coords': 'trident' if coords is None else os.fspath(coords)},
        check=report)
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, 'w') as fh:
            json.dump(prediction.to_dict(), fh, indent=2)
    return prediction


def summary(result):
    """The result as ``ixtli-predict`` prints it."""
    lines = [f'{os.path.basename(result.slide)}: {len(result.coords)} of {result.n_tiles} tiles '
             f'read and encoded, on {result.settings["device"]}']
    lines += [f'  P({c}) = {p:.3f}' for c, p in result.probabilities.items()]
    lines.append('time (s):')
    lines += [f'  {label:<22}{result.times[key]:8.2f}' for key, label in TIMES if key in result.times]
    if result.check:
        c = result.check
        lines += [f'check against {c["file"]}:',
                  f'  tiles compared: {c["tiles"]} ({c["missing"]} not in the file)',
                  f'  cosine similarity of the features: min {c["min_cosine"]:.4f}, '
                  f'mean {c["mean_cosine"]:.4f}',
                  f'  largest difference in probability: {c["max_probability_difference"]:.4f}',
                  '  OK: the encoder reproduces the features of the file' if c['ok'] else
                  '  MISMATCH: the encoder does not prepare the tiles as the features of the file were']
    return '\n'.join(lines)


def build_parser():
    """The options of ``ixtli-predict``."""
    p = argparse.ArgumentParser(prog='ixtli-predict', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--wsi', required=True, help='the whole-slide image, in any format OpenSlide reads')
    p.add_argument('--run', required=True,
                   help='a run directory written by ixtli-train (run.yaml, checkpoints/)')
    p.add_argument('--fold', type=int, default=0, help='the fold whose checkpoints classify the slide')
    p.add_argument('--k', type=int, default=256, help='tiles to read, encode and classify')
    p.add_argument('--encoder', default=DEFAULT_ENCODER,
                   help="TRIDENT patch encoder of the run's features (conch_v15, the paper's; "
                        "hoptimus0; ...)")
    p.add_argument('--classes', nargs='+', default=None,
                   help="names of the classes, in the order of the run's labels (default class_0 ...)")
    p.add_argument('--device', default=None, help='cuda when available, else cpu')
    p.add_argument('--seed', type=int, default=None,
                   help='seed of the draw of the k tiles, for a reproducible result '
                        '(default: fresh entropy, recorded in --out)')
    p.add_argument('--out', default=None,
                   help='write the result as JSON: probabilities, chosen tiles, times')
    p.add_argument('--coords', default=None,
                   help="TRIDENT's tile coordinates of the slide (its _patches.h5, or a feature "
                        ".h5), in place of the segmentation")
    p.add_argument('--check', default=None,
                   help="a TRIDENT feature file of the slide: compare its features of the chosen "
                        "tiles with the encoder's")
    p.add_argument('--batch-size', type=int, default=64, help='tiles given to the encoder at once')
    p.add_argument('--seg-workers', type=int, default=0,
                   help='DataLoader workers of the tissue segmentation (0: in this process, '
                        'which works everywhere)')
    p.add_argument('--mpp', type=float, default=None,
                   help='microns per pixel at level 0, for a slide whose metadata lack it')
    return p


def run_command(args, **options):
    """Classify the slide of parsed :func:`build_parser` arguments and print the result;
    ``options`` go to :func:`predict_wsi`."""
    try:
        result = predict_wsi(args.wsi, args.run, fold=args.fold, k=args.k, encoder=args.encoder,
                             classes=args.classes, device=args.device, seed=args.seed,
                             coords=args.coords, batch_size=args.batch_size,
                             seg_workers=args.seg_workers, mpp=args.mpp, check=args.check,
                             out=args.out, **options)
    except (TridentMissing, InputError) as e:
        raise SystemExit(f'ixtli-predict: {e}') from None
    print(summary(result))
    if args.out:
        print(f'written to {args.out}')
    return result


def main(argv=None):
    """``ixtli-predict``: classify one slide from its file and print the class probabilities
    and the time of each step."""
    run_command(build_parser().parse_args(argv))


if __name__ == '__main__':
    main()
