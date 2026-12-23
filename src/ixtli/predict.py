"""Classify one whole-slide image from its file with a trained ixtli run: ``ixtli-predict``.

Only the slide and a run directory written by ``ixtli-train`` (``run.yaml`` and
``checkpoints/``) are needed: no cohort file, no tile coordinates, no features of the slide.
LazySlide segments the tissue and runs the encoder.

1. LazySlide segments the tissue and lays 256 px tiles at 0.5 microns per pixel on it
   (:func:`ixtli.lazyslide.tissue_tiles`), or the tiles are those already laid in the slide's
   store (``--coords SLIDE.zarr``).
2. The run's selector scores every tile on the slide's thumbnail, and k tiles are drawn as the
   run was trained (:func:`ixtli.inference.predict_slide`).
3. Only these k tiles are read from the slide and encoded by a model of LazySlide
   (:class:`ixtli.lazyslide.LazySlideEncoder`), and the run's head classifies them.

The size of the features and the number of classes are read from the head's checkpoint. The
encoder must be the one the run's features were extracted with (CONCH v1.5 for the paper's).

Usage::

    ixtli-predict --wsi SLIDE.svs --run RUN_DIR --fold 0 --classes ER- ER+
    ixtli-predict --wsi SLIDE.svs --run RUN_DIR --encoder h-optimus-0 --seed 0 --out SLIDE.json

From Python::

    from ixtli.predict import predict_wsi

    result = predict_wsi('SLIDE.svs', 'RUN_DIR', fold=0, classes=['ER-', 'ER+'])
    result.probabilities        # {'ER-': ..., 'ER+': ...}

LazySlide downloads the weights of its models from the Hugging Face Hub on first use. Several are
gated (CONCH v1.5 comes with MahmoodLab/TITAN): request access on their pages, then log in
(``hf auth login``) or set ``HF_TOKEN``. From Python, any other function from a list of tile
images to their features can be the encoder.
"""
import argparse
import json
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ixtli import inference
from ixtli.data.features import (MissingFeatures, TileGrid, is_store, read_features, read_tile_coords,
                                 read_tile_grid)
from ixtli.lazyslide import TILE_SIZE, LazySlideEncoder, ModelUnavailable, NoTiles, tissue_tiles

DEFAULT_ENCODER = 'conch_v1.5'

# The times of a prediction, in seconds, in the order of the steps.
TIMES = (('load_run', 'loading the run'), ('load_encoder', 'loading the encoder'),
         ('tiles', 'tissue and tiles'), ('selection', 'selection'), ('read', 'tile reading'),
         ('encode', 'tile encoding'), ('classification', 'classification'), ('total', 'total'))


class InputError(ValueError):
    """The inputs do not fit together: the run, the encoder, the class names or the slide."""


def feature_size(encoder, patch_size=TILE_SIZE):
    """Width of the features ``encoder`` returns, from one plain tile."""
    tile = Image.new('RGB', (patch_size, patch_size), (220, 170, 200))
    return int(torch.as_tensor(encoder([tile])).shape[-1])


def check_features(path, key, coords, features, head, device='cpu', min_cosine=0.99):
    """Compare the encoder's features of the chosen tiles, and the prediction from them, with the
    features ``key`` of the slide's store, or of an HDF5 file (:func:`ixtli.data.features.read_features`).

    Tiles missing from the store are counted and left out: a grid laid again may differ from
    the stored one by a tile.

    Returns
    -------
    dict
        ``file``; the ``tiles`` compared and those ``missing`` from it; ``min_cosine``
        and ``mean_cosine``, the cosine similarity of the two features of each tile;
        ``max_probability_difference`` between the predictions from the two sets of features;
        ``ok``, every tile's features agree to ``min_cosine``.
    """
    row = {(int(x), int(y)): i for i, (x, y) in enumerate(read_tile_coords(path)[0])}
    stored = read_features(path, key)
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
        The comparison with stored features (:func:`check_features`).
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
                seed=None, coords=None, batch_size=64, tissue='hest', mpp=None, check=None,
                check_key=None, out=None):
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
        The encoder of the run's features: the name of a model of LazySlide (``conch_v1.5``, the
        paper's, by default), or a function ``encoder(images) -> features``, such as a
        :class:`ixtli.lazyslide.LazySlideEncoder` loaded once for many slides.
    classes : list of str or None
        Names of the classes, in the order of the run's labels.
    device : str or None
        ``cuda`` when available, else ``cpu``.
    seed : int or None
        Seed of the draw of the k tiles; None draws from fresh entropy.
    coords : str or None
        Tiles of the slide already laid, in place of laying them again: its store of LazySlide,
        or an HDF5 file of coordinates, such as TRIDENT's ``_patches.h5``.
    batch_size : int
        Tiles given to the encoder at once.
    tissue : str or None
        LazySlide's tissue model (``hest``, ``grandqc`` or ``pathprofiler``), or None for its
        thresholds, without a network (:func:`ixtli.lazyslide.lay_tiles`).
    mpp : float or None
        Microns per pixel at level 0, for a slide whose metadata lack it.
    check : str or None
        The slide's store of LazySlide, or an HDF5 file of its features, to compare the features
        of the chosen tiles with (:func:`check_features`). ``check_key`` is the encoder's name in
        the store (``encoder`` by default) or the dataset of the file (``features``).
    out : str or None
        Write the result as JSON there (:meth:`WSIPrediction.to_dict`).

    Returns
    -------
    WSIPrediction

    Raises
    ------
    InputError
        If the slide, the coordinates, the features to check, the run's ``run.yaml`` or its
        checkpoint of the fold is missing, the encoder's features do not have the size the head
        takes, the class names do not match the run, or there is no tile in ``coords``.
    ixtli.data.features.MissingFeatures
        If the store or file of ``coords`` or ``check`` lacks the tiles or the features.
    ixtli.lazyslide.NoTiles
        If LazySlide finds no tissue, or the slide gives no microns per pixel and ``mpp`` is not
        given, or was scanned below 20x.
    ixtli.lazyslide.ModelUnavailable
        If LazySlide does not have the model or cannot download its weights.
    """
    begin = time.perf_counter()
    wsi, run = os.fspath(wsi), os.fspath(run)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    for label, path in (('slide', wsi), ('coordinates', coords), ('features', check)):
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
    encode = LazySlideEncoder(encoder, device) if isinstance(encoder, str) else encoder
    dim = feature_size(encode)
    if dim != in_dim:
        raise InputError(f'the encoder {name} gives {dim} features per tile and the head of the run '
                         f'takes {in_dim}: give the encoder the run was trained on')
    times['load_encoder'] = time.perf_counter() - start

    if coords is None:
        start = time.perf_counter()
        grid_coords, grid = tissue_tiles(wsi, tissue, device, mpp)
        times['tiles'] = time.perf_counter() - start
    else:
        grid_coords, grid = read_tile_grid(coords)
    if len(grid_coords) == 0:
        raise InputError(f'no tile in {os.fspath(coords or wsi)}')

    draw = np.random.SeedSequence(seed)
    result = inference.predict_slide(wsi, grid_coords, grid, encode, unet, head, settings, k=k,
                                     rng=np.random.default_rng(draw), batch_size=batch_size,
                                     device=device, times=times)
    chosen = grid_coords[result.tiles]
    report = None
    if check is not None:
        report = check_features(check, check_key or (name if is_store(check) else 'features'),
                                chosen, result.features, head, device)
    times['total'] = time.perf_counter() - begin

    prediction = WSIPrediction(
        slide=wsi, probabilities=dict(zip(names, (float(p) for p in result.probabilities))),
        coords=chosen, grid=grid, n_tiles=len(grid_coords), features=result.features,
        times={key: times[key] for key, _ in TIMES if key in times},
        settings={'run': run, 'fold': fold, 'encoder': name, 'k': k, 'seed': seed,
                  'entropy': draw.entropy, 'device': device,
                  'coords': f'lazyslide:{tissue or "thresholds"}' if coords is None else os.fspath(coords)},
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
                  f'  tiles compared: {c["tiles"]} ({c["missing"]} not in it)',
                  f'  cosine similarity of the features: min {c["min_cosine"]:.4f}, '
                  f'mean {c["mean_cosine"]:.4f}',
                  f'  largest difference in probability: {c["max_probability_difference"]:.4f}',
                  '  OK: the encoder reproduces the stored features' if c['ok'] else
                  '  MISMATCH: the encoder does not prepare the tiles as the stored features were']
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
                   help="encoder of the run's features, a model of LazySlide (conch_v1.5, the paper's)")
    p.add_argument('--classes', nargs='+', default=None,
                   help="names of the classes, in the order of the run's labels (default class_0 ...)")
    p.add_argument('--device', default=None, help='cuda when available, else cpu')
    p.add_argument('--seed', type=int, default=None,
                   help='seed of the draw of the k tiles, for a reproducible result '
                        '(default: fresh entropy, recorded in --out)')
    p.add_argument('--out', default=None,
                   help='write the result as JSON: probabilities, chosen tiles, times')
    p.add_argument('--coords', default=None,
                   help="the slide's store of LazySlide (SLIDE.zarr), to use its tiles in place of laying "
                        "them again, or an HDF5 file of coordinates (TRIDENT's _patches.h5)")
    p.add_argument('--tissue', default='hest', choices=['hest', 'grandqc', 'pathprofiler', 'thresholds'],
                   help="LazySlide's tissue model, or its thresholds, without a network")
    p.add_argument('--check', default=None,
                   help="the slide's store of LazySlide, or an HDF5 file of features: compare its "
                        "features of the chosen tiles with the encoder's")
    p.add_argument('--batch-size', type=int, default=64, help='tiles given to the encoder at once')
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
                             tissue=None if args.tissue == 'thresholds' else args.tissue,
                             mpp=args.mpp, check=args.check, out=args.out, **options)
    except (MissingFeatures, ModelUnavailable, NoTiles, InputError) as e:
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
