"""Inference with a trained ixtli run: score the tiles on the thumbnail, choose k of them and
classify the chosen tiles.

A run is the directory written by ``ixtli-train`` (``ixtli.train.ixtli``): ``run.yaml`` with
its settings and, per fold, ``checkpoints/unet_fold_{k}.pt`` and ``checkpoints/head_fold_{k}.pt``.
At inference the selector reads only the thumbnail; only the k chosen tiles need features.

Example
-------
::

    import numpy as np
    from ixtli import inference
    from ixtli.data.slides import read_thumbnail

    run = inference.resolve_run(output_root, cohort, 'ixtli_temp05_seed32')
    settings = inference.read_run(run)
    unet = inference.load_selector(run, fold=0)
    head = inference.load_head(run, fold=0, in_dim=cohort.feature_dim, n_classes=cohort.n_classes)
    thumb, level0 = read_thumbnail(cohort, slide_id, settings['thumbnail_size'])
    scores = inference.selector_scores(unet, thumb, coords, level0, settings['grid_size'])
    tiles = inference.sample_tiles(scores, 256, np.random.default_rng(0),
                                   settings.get('sample_temperature', 1.0))
    probabilities = inference.predict(head, features_of(tiles))

``features_of(tiles)`` stands for the features of the chosen tiles, the only ones that need
encoding. :func:`predict_slide` does all of it from the whole-slide image: it reads the
thumbnail, chooses k tiles, reads only those tiles from the slide and encodes them with an
``encoder`` given by the caller, a function from a list of tile images to their features::

    from ixtli.data.slides import read_tile_grid

    coords, grid = read_tile_grid('features/slide.h5')   # the tile coordinates of a feature file
    result = inference.predict_slide('slide.svs', coords, grid, encoder, unet, head, settings,
                                     k=256, rng=np.random.default_rng(0))
    result.probabilities

The encoder must prepare the tiles as they were prepared for the features the run was trained
on (:func:`ixtli.encoders.load_encoder` gives the paper's encoders); a different preparation
gives other features without any error. ``ixtli-predict`` (:mod:`ixtli.predict`) does all of it
from the slide file alone: :mod:`ixtli.tissue` lays the tile grid and :mod:`ixtli.encoders`
encodes the chosen tiles.
"""
import os
import time
from typing import NamedTuple

import numpy as np
import torch
import yaml

from ixtli import config
from ixtli.data.slides import read_tiles, thumbnail_tensor, tile_cells, wsi_thumbnail
from ixtli.models.heads import build_ixtli_head
from ixtli.models.mil import from_clam_state_dict, load_state
from ixtli.models.unet import build_unet
from ixtli.selection import sample_without_replacement
from ixtli.utils.openslide import openslide


def read_run(path):
    """Settings of a run, from its ``run.yaml``."""
    run_file = os.path.join(path, 'run.yaml')
    if not os.path.exists(run_file):
        raise SystemExit(f'{path} is not a run: no run.yaml')
    with open(run_file) as fh:
        return yaml.safe_load(fh)


def resolve_run(root, cohort, name):
    """Directory of a run given by name under ``<root>/<cohort>/`` or by path."""
    return name if os.path.isabs(name) or os.path.isdir(name) else config.run_dir(root, cohort, name)


def load_selector(run, fold, device='cpu'):
    """The U-Net of one fold of an ixtli run, in evaluation mode, or None for a run without one."""
    settings = read_run(run)
    if settings.get('selector', 'unet') == 'none':
        return None
    grid = settings['grid_size'] if settings['grid_size'] != settings['thumbnail_size'] else None
    unet = build_unet(settings['unet_arch'], out_size=grid, pretrained=False)
    state = torch.load(os.path.join(run, 'checkpoints', f'unet_fold_{fold}.pt'), map_location='cpu',
                       weights_only=True)
    unet.load_state_dict(state)
    return unet.to(device).eval()


def state_shape(state):
    """Feature size and number of classes of an ixtli head, from the shapes of its state dict
    (any head of ``ixtli-train --head``, in this library's layout or in CLAM's).

    Returns
    -------
    in_dim, n_classes : int
    """
    state = from_clam_state_dict(state.get('state_dict', state))
    if 'project.0.weight' in state:                     # ABMIL, CLAM-SB, CLAM-MB, ACMIL
        in_dim = state['project.0.weight'].shape[1]
    elif 'instance_classifier.weight' in state:         # DSMIL
        in_dim = state['instance_classifier.weight'].shape[1]
    else:
        raise ValueError('not the state of an ixtli head: no project.0.weight or instance_classifier.weight')
    for key in ('classifier.weight', 'slide_classifier.weight', 'instance_classifier.weight'):
        if key in state:
            return int(in_dim), int(state[key].shape[0])
    n_classes = sum(1 for key in state if key.startswith('bag_classifiers.') and key.endswith('.weight'))
    if not n_classes:                                   # CLAM-MB has one bag classifier per class
        raise ValueError('not the state of an ixtli head: no classifier')
    return int(in_dim), n_classes


def head_shape(run, fold):
    """Feature size and number of classes of the head of one fold of an ixtli run, read from
    its checkpoint; a run needs nothing else to classify a slide."""
    path = os.path.join(run, 'checkpoints', f'head_fold_{fold}.pt')
    return state_shape(torch.load(path, map_location='cpu', weights_only=True))


def load_head(run, fold, in_dim=None, n_classes=None, device='cpu'):
    """The classification head of one fold of an ixtli run, in evaluation mode; ``in_dim`` and
    ``n_classes`` default to those of its checkpoint (:func:`head_shape`)."""
    if in_dim is None or n_classes is None:
        dim, classes = head_shape(run, fold)
        in_dim = dim if in_dim is None else in_dim
        n_classes = classes if n_classes is None else n_classes
    head = build_ixtli_head(in_dim, n_classes, read_run(run))
    return load_state(head, os.path.join(run, 'checkpoints', f'head_fold_{fold}.pt')).to(device).eval()


@torch.no_grad()
def selector_scores(unet, thumbnail, coords, level0_size, grid_size, device='cpu'):
    """The selector's score of every tile.

    Parameters
    ----------
    unet : torch.nn.Module
        A selector from :func:`load_selector`.
    thumbnail : ndarray of uint8, shape (size, size, 3)
        The square thumbnail the run was trained with (``thumbnail_size`` of its settings).
    coords : ndarray, shape (N, 2)
        Level-0 ``(x, y)`` coordinates of the tiles' top-left corners.
    level0_size : (int, int)
        Level-0 width and height of the slide.
    grid_size : int
        Side of the score map (``grid_size`` of the run's settings).

    Returns
    -------
    ndarray of float64, shape (N,)
        The score map read at each tile's cell.
    """
    smap = unet(thumbnail_tensor(thumbnail, device))[0, 0].cpu().numpy()
    gx, gy = tile_cells(coords, level0_size, grid_size)
    return smap[gy, gx].astype(np.float64)


def sample_tiles(scores, k, rng, temperature=1.0):
    """The inference rule of ixtli: k tiles drawn without replacement in proportion to
    softmax(scores / temperature), or every tile when k is at least their number."""
    n = len(scores)
    if k >= n:
        return np.arange(n)
    return sample_without_replacement(scores, k, rng, temperature)


def top_tiles(scores, k):
    """The k tiles of highest score, the rule of a run trained without the Gumbel noise."""
    n = len(scores)
    if k >= n:
        return np.arange(n)
    return np.argpartition(np.asarray(scores), -k)[-k:]


@torch.no_grad()
def predict(head, features, tiles=None, pool_scores=None):
    """Class probabilities of a slide from the features of its chosen tiles.

    Parameters
    ----------
    head : MILHead
        A head from :func:`load_head`.
    features : torch.Tensor, shape (N, dim)
        Tile features on the head's device: every tile of the slide with ``tiles`` given, or
        only the chosen tiles.
    tiles : array of int or None
        Indices of the chosen tiles among ``features``; None classifies every row.
    pool_scores : torch.Tensor or None
        For a run trained with ``--pool selector``, the selector's scores of the rows of
        ``features``, with which the head pools in place of its attention.

    Returns
    -------
    ndarray, shape (n_classes,)
    """
    a, state = head.attend(features)
    idx = np.arange(features.shape[0]) if tiles is None else np.asarray(tiles)
    return head.classify_subsets(a, state, [idx], pool_scores)[0]


def choose_tiles(settings, k, rng, scores=None, n=None):
    """The k tiles a run classifies: drawn from the selector's ``scores`` as the run was
    trained (the Gumbel top-k at its temperature, or the top k without the noise), or, for a
    run without a selector (``scores`` None), k of the ``n`` tiles drawn uniformly."""
    if scores is None:
        return rng.choice(n, min(k, n), replace=False)
    if settings.get('noise') == 'none':
        return top_tiles(scores, k)
    return sample_tiles(scores, k, rng, settings.get('sample_temperature', 1.0))


@torch.no_grad()
def encode_tiles(slide, coords, grid, encoder, batch_size=64, device='cpu', times=None):
    """Features of the tiles at ``coords``, read with :func:`ixtli.data.slides.read_tiles` in
    batches of ``batch_size`` and given to ``encoder``; a float32 tensor [N, dim] on ``device``.

    ``times``, a dict, receives the seconds spent reading the tiles (``read``) and the rest of
    the step, the encoder (``encode``).

    Raises
    ------
    ValueError
        If the encoder does not return one feature vector per tile.
    """
    out, read = [], 0.0
    start = time.perf_counter()
    for first in range(0, len(coords), batch_size):
        t = time.perf_counter()
        images = read_tiles(slide, coords[first:first + batch_size], grid)
        read += time.perf_counter() - t
        feats = torch.as_tensor(encoder(images))
        if feats.ndim != 2 or feats.shape[0] != len(images):
            raise ValueError(f'the encoder returned features of shape {tuple(feats.shape)} for '
                             f'{len(images)} tiles; expected ({len(images)}, dim)')
        out.append(feats.float().to(device))
    features = torch.cat(out)
    if features.is_cuda:
        torch.cuda.synchronize(features.device)
    if times is not None:
        times['read'] = read
        times['encode'] = time.perf_counter() - start - read
    return features


class SlidePrediction(NamedTuple):
    """What :func:`predict_slide` returns: the class ``probabilities``, the indices of the
    chosen ``tiles`` among the coordinates, in increasing order, and their ``features``."""
    probabilities: np.ndarray
    tiles: np.ndarray
    features: torch.Tensor


@torch.no_grad()
def predict_slide(slide, coords, grid, encoder, unet, head, settings, k=256, rng=None,
                  batch_size=64, device='cpu', times=None):
    """Classify a whole-slide image from its thumbnail and k of its tiles, reading and encoding
    only those k tiles.

    The selector scores every tile on the thumbnail, k tiles are chosen as the run was trained
    (:func:`choose_tiles`), and only these are read from the slide, encoded by ``encoder`` and
    classified by the head. The result equals :func:`predict` on the rows of a feature file for
    the same tiles, when the encoder reproduces the features of that file.

    Parameters
    ----------
    slide : str or openslide.OpenSlide
        Path of the whole-slide image, or the slide opened with OpenSlide.
    coords : ndarray, shape (N, 2)
        Level-0 ``(x, y)`` of the candidate tiles' top-left corners, as the run was trained
        with (:func:`ixtli.tissue.tissue_grid`, or a file read by
        :func:`ixtli.data.slides.read_tile_grid`).
    grid : ixtli.data.slides.TileGrid
        The size of the tiles.
    encoder : callable
        ``encoder(images) -> features``: a list of PIL RGB tiles of ``grid.patch_size`` pixels
        to a tensor or array [len(images), dim], the features the head was trained on.
    unet, head, settings
        From :func:`load_selector` (None for a run without a selector), :func:`load_head` and
        :func:`read_run`.
    k : int
        Tiles to classify.
    rng : numpy.random.Generator or None
        For the draw; None draws from fresh entropy.
    batch_size : int
        Tiles given to the encoder at once.
    times : dict or None
        Receives the seconds of each step: ``selection`` (the thumbnail, the selector and the
        draw), ``read`` and ``encode`` (the chosen tiles) and ``classification``.

    Returns
    -------
    SlidePrediction
    """
    rng = np.random.default_rng() if rng is None else rng
    coords = np.asarray(coords)
    times = {} if times is None else times
    own = isinstance(slide, (str, os.PathLike))
    if own:
        slide = openslide.OpenSlide(slide)
    try:
        start = time.perf_counter()
        if unet is None:
            tiles = choose_tiles(settings, k, rng, n=len(coords))
        else:
            thumb, level0 = wsi_thumbnail(slide, settings['thumbnail_size'])
            scores = selector_scores(unet, thumb, coords, level0, settings['grid_size'], device)
            tiles = choose_tiles(settings, k, rng, scores)
        tiles = np.sort(tiles)
        times['selection'] = time.perf_counter() - start
        features = encode_tiles(slide, coords[tiles], grid, encoder, batch_size, device, times)
    finally:
        if own:
            slide.close()
    start = time.perf_counter()
    probabilities = predict(head, features)
    times['classification'] = time.perf_counter() - start
    return SlidePrediction(probabilities, tiles, features)
