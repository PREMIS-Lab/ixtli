"""Tiles and features from LazySlide: ``pip install "ixtli[lazyslide]"``.

ixtli reads the tile features of a slide from an HDF5 file (``docs/data.md``), whatever tool
wrote it, and extracts none itself. This module connects it to LazySlide
(https://lazyslide.readthedocs.io), which segments the tissue, lays the tiles and runs the
patch encoders:

- :func:`lay_tiles` lays the tiles of a slide opened with LazySlide, 256 px at 0.5 microns per
  pixel on its tissue, and :func:`export` writes them with their features as a feature file;
- :func:`tissue_tiles` and :class:`LazySlideEncoder` serve ``ixtli-predict``, which encodes only
  the k tiles it chooses.

Usage::

    import lazyslide as zs
    from ixtli.lazyslide import export, lay_tiles

    wsi = zs.open_wsi('SLIDE.svs', store=None)
    lay_tiles(wsi)
    zs.tl.feature_extraction(wsi, 'conch_v1.5')
    export(wsi, 'conch_v1.5', 'features/SLIDE.h5')

LazySlide downloads the weights of its models from the Hugging Face Hub, under the license of
each model. Several are gated: request access on their pages, then log in (``hf auth login``) or
set ``HF_TOKEN``.
"""
import os

import numpy as np
import torch

from ixtli.data.features import write_features
from ixtli.data.slides import TileGrid

TILE_SIZE, TILE_MPP = 256, 0.5      # 20x
MAX_MPP = 0.6                       # above it, the slide was scanned below 20x


class MissingDependency(ImportError):
    """LazySlide is not installed."""


class ModelUnavailable(RuntimeError):
    """LazySlide could not load a model: an unknown name, gated weights or no network."""


class NoTiles(ValueError):
    """LazySlide cannot tile the slide: no tissue, no microns per pixel or too coarse a scan."""


def _lazyslide():
    try:
        import lazyslide
    except ModuleNotFoundError as e:
        raise MissingDependency(f'this needs LazySlide ({e}): pip install "ixtli[lazyslide]"') from e
    return lazyslide


def _load(name, load):
    """``load()``, with its error (gated weights, no network) in one line."""
    try:
        return load()
    except Exception as e:
        raise ModelUnavailable(f'LazySlide could not load {name} ({type(e).__name__}: {e})') from e


def lay_tiles(wsi, tissue='hest', device=None):
    """Segment the tissue of a slide opened with LazySlide and lay its tiles: 256 px at 0.5
    microns per pixel, without overlap, or at the slide's own pixel size when it is a little
    coarser than 0.5 (up to 0.6), which LazySlide would refuse.

    Parameters
    ----------
    wsi : wsidata.WSIData
        From ``lazyslide.open_wsi``; receives the shapes ``tissues`` and ``tiles``.
    tissue : str or None
        The model of ``lazyslide.seg.tissue`` (``hest``, ``grandqc`` or ``pathprofiler``), or
        None for ``lazyslide.pp.find_tissues``, by thresholds and without a network.
    device : str or None
        Of the model; LazySlide's default when None.

    Raises
    ------
    NoTiles
        Without tissue (LazySlide would tile the whole slide), without microns per pixel, or
        for a slide scanned below 20x.
    """
    zs = _lazyslide()
    mpp = wsi.properties.mpp
    if mpp is None:
        raise NoTiles('the slide gives no microns per pixel; give them (wsi.set_mpp, --mpp)')
    if mpp > MAX_MPP:
        raise NoTiles(f'{mpp:g} microns per pixel: the slide was scanned below 20x')
    if tissue is None:
        zs.pp.find_tissues(wsi)
    else:
        _load(f'the tissue model {tissue}', lambda: zs.seg.tissue(wsi, model=tissue, device=device))
    if 'tissues' not in wsi.shapes:
        raise NoTiles('no tissue found on the slide')
    zs.pp.tile_tissues(wsi, TILE_SIZE, mpp=max(TILE_MPP, mpp))
    if 'tiles' not in wsi.shapes:
        raise NoTiles('no tile on the tissue')


def tile_grid(wsi, tile_key='tiles'):
    """Level-0 ``(x, y)`` of the top-left corners of LazySlide's tiles, in its order, and their
    :class:`~ixtli.data.slides.TileGrid`."""
    spec = wsi.tile_spec(tile_key)
    coords = wsi.shapes[tile_key].bounds[['minx', 'miny']].to_numpy().astype(np.int64)
    return coords, TileGrid(spec.width, spec.base_width / spec.width, spec.ops_level, spec.ops_width)


def export(wsi, model, out, tile_key='tiles'):
    """Write the features that ``lazyslide.tl.feature_extraction(wsi, model)`` left in ``wsi`` as
    a feature file of ixtli (:func:`ixtli.data.features.write_features`)."""
    key = f'{model}_{tile_key}'
    if key not in wsi.tables:
        raise KeyError(f'no features {key} in the slide; it has: {", ".join(wsi.tables) or "none"}')
    coords, grid = tile_grid(wsi, tile_key)
    height, width = wsi.properties.shape
    write_features(out, coords, np.asarray(wsi.tables[key].X), grid, (width, height), encoder=model)


def tissue_tiles(path, tissue='hest', device=None, mpp=None):
    """The tiles of :func:`lay_tiles` on a slide file: their coordinates and TileGrid. ``mpp``
    replaces the microns per level-0 pixel of the slide's metadata."""
    wsi = _lazyslide().open_wsi(os.fspath(path), store=None)
    if mpp is not None:
        wsi.set_mpp(float(mpp))
    lay_tiles(wsi, tissue, device)
    return tile_grid(wsi)


class LazySlideEncoder:
    """A model of LazySlide as the encoder of :func:`ixtli.inference.predict_slide`: a list of
    PIL RGB tiles to a float32 tensor [N, dim], prepared by the model's own transform.

    Parameters
    ----------
    model : str
        A name of ``lazyslide.models.list_models()``, such as ``conch_v1.5`` or ``h-optimus-0``.
    device : str
    """

    def __init__(self, model, device='cpu'):
        _lazyslide()
        from lazyslide_models import MODEL_REGISTRY

        if model not in MODEL_REGISTRY:
            raise ModelUnavailable(f'LazySlide has no model {model}; its models: '
                                   'lazyslide.models.list_models()')
        self.model, self.device = _load(model, lambda: MODEL_REGISTRY[model]()), device
        self.model.to(device)
        self.transform = self.model.get_transform()
        self.__name__ = model

    @torch.inference_mode()
    def __call__(self, images):
        batch = torch.stack([self.transform(np.array(image)) for image in images])
        return torch.as_tensor(self.model.encode_image(batch.to(self.device))).float()
