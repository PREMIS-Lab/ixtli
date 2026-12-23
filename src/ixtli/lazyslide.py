"""The tissue, the tiles and the encoders of ixtli, which come from LazySlide
(https://lazyslide.readthedocs.io).

To train, every slide is processed once with LazySlide, which saves its results in a store that
ixtli reads (:mod:`ixtli.data.features`), by default ``SLIDE.zarr`` next to ``SLIDE.svs``::

    import lazyslide as zs
    from ixtli.lazyslide import lay_tiles

    wsi = zs.open_wsi('SLIDE.svs')
    lay_tiles(wsi)
    zs.tl.feature_extraction(wsi, 'conch_v1.5')
    wsi.write()

:func:`lay_tiles` lays 256 px tiles at 0.5 microns per pixel on the tissue. ``ixtli-predict`` lays
them in the same way (:func:`tissue_tiles`) and encodes only the k tiles it chooses
(:class:`LazySlideEncoder`), without a store.

LazySlide downloads the weights of its models from the Hugging Face Hub, under the license of
each model. Several are gated: request access on their pages, then log in (``hf auth login``) or
set ``HF_TOKEN``.
"""
import os

import lazyslide as zs
import numpy as np
import torch
from lazyslide_models import MODEL_REGISTRY

from ixtli.data.features import TILES, TileGrid, tile_corners

TILE_SIZE, TILE_MPP = 256, 0.5      # 20x
MAX_MPP = 0.6                       # above it, the slide was scanned below 20x


class ModelUnavailable(RuntimeError):
    """LazySlide could not load a model: an unknown name, gated weights or no network."""


class NoTiles(ValueError):
    """LazySlide cannot tile the slide: no tissue, no microns per pixel or too coarse a scan."""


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
        From ``lazyslide.open_wsi``; receives the shapes ``tissues`` and ``tiles``;
        ``wsi.write()`` saves them.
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
    if TILES not in wsi.shapes:
        raise NoTiles('no tile on the tissue')


def tissue_tiles(path, tissue='hest', device=None, mpp=None):
    """The tiles of :func:`lay_tiles` on a slide file: their coordinates and TileGrid. ``mpp``
    replaces the microns per level-0 pixel of the slide's metadata."""
    wsi = zs.open_wsi(os.fspath(path), store=None)
    if mpp is not None:
        wsi.set_mpp(float(mpp))
    lay_tiles(wsi, tissue, device)
    return tile_corners(wsi.shapes[TILES]), TileGrid.from_spec(wsi.tile_spec(TILES))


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
