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
encoding.
"""
import os

import numpy as np
import torch
import yaml

from ixtli import config
from ixtli.data.slides import thumbnail_tensor, tile_cells
from ixtli.models.heads import build_ixtli_head
from ixtli.models.mil import load_state
from ixtli.models.unet import build_unet
from ixtli.selection import sample_without_replacement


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
