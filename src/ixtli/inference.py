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

    coords, grid = read_tile_grid('patches/slide.h5')   # TRIDENT's tile coordinates
    result = inference.predict_slide('slide.svs', coords, grid, encoder, unet, head, settings,
                                     k=256, rng=np.random.default_rng(0))
    result.probabilities

The encoder must prepare the tiles as they were prepared for the features the run was trained
on (for TRIDENT's features, the encoder's own transforms and precision); a different
preparation gives other features without any error. ``examples/infer_slide.py`` builds the
encoder from TRIDENT and checks it against a feature file.
"""
import os
from typing import NamedTuple

import numpy as np
import torch
import yaml

from ixtli import config
from ixtli.data.slides import read_tiles, thumbnail_tensor, tile_cells, wsi_thumbnail
from ixtli.models.heads import build_ixtli_head
from ixtli.models.mil import load_state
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


def load_head(run, fold, in_dim, n_classes, device='cpu'):
    """The classification head of one fold of an ixtli run, in evaluation mode."""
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
def encode_tiles(slide, coords, grid, encoder, batch_size=64, device='cpu'):
    """Features of the tiles at ``coords``, read with :func:`ixtli.data.slides.read_tiles` in
    batches of ``batch_size`` and given to ``encoder``; a float32 tensor [N, dim] on ``device``.

    Raises
    ------
    ValueError
        If the encoder does not return one feature vector per tile.
    """
    out = []
    for start in range(0, len(coords), batch_size):
        images = read_tiles(slide, coords[start:start + batch_size], grid)
        feats = torch.as_tensor(encoder(images))
        if feats.ndim != 2 or feats.shape[0] != len(images):
            raise ValueError(f'the encoder returned features of shape {tuple(feats.shape)} for '
                             f'{len(images)} tiles; expected ({len(images)}, dim)')
        out.append(feats.float().to(device))
    return torch.cat(out)


class SlidePrediction(NamedTuple):
    """What :func:`predict_slide` returns: the class ``probabilities``, the indices of the
    chosen ``tiles`` among the coordinates, in increasing order, and their ``features``."""
    probabilities: np.ndarray
    tiles: np.ndarray
    features: torch.Tensor


@torch.no_grad()
def predict_slide(slide, coords, grid, encoder, unet, head, settings, k=256, rng=None,
                  batch_size=64, device='cpu'):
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
        with (TRIDENT's tile coordinates; see :func:`ixtli.data.slides.read_tile_grid`).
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

    Returns
    -------
    SlidePrediction
    """
    rng = np.random.default_rng() if rng is None else rng
    coords = np.asarray(coords)
    own = isinstance(slide, (str, os.PathLike))
    if own:
        slide = openslide.OpenSlide(slide)
    try:
        if unet is None:
            tiles = choose_tiles(settings, k, rng, n=len(coords))
        else:
            thumb, level0 = wsi_thumbnail(slide, settings['thumbnail_size'])
            scores = selector_scores(unet, thumb, coords, level0, settings['grid_size'], device)
            tiles = choose_tiles(settings, k, rng, scores)
        tiles = np.sort(tiles)
        features = encode_tiles(slide, coords[tiles], grid, encoder, batch_size, device)
    finally:
        if own:
            slide.close()
    return SlidePrediction(predict(head, features), tiles, features)
