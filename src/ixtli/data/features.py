"""The tiles of a slide and their features, read from the store LazySlide keeps for the slide.

LazySlide (https://lazyslide.readthedocs.io) saves what it computes on a slide in a Zarr store,
by default ``SLIDE.zarr`` next to ``SLIDE.svs``: the tiles, which :func:`ixtli.lazyslide.lay_tiles`
lays, and one table of features per encoder, which ``lazyslide.tl.feature_extraction`` adds. These
functions read the store without opening the slide.

Each of them also reads an HDF5 file with the datasets ``coords`` and ``features``, such as
TRIDENT's, for features that were not extracted with LazySlide (``docs/data.md``).
"""
import os
from dataclasses import dataclass

import h5py
import numpy as np
import spatialdata
import zarr
from wsidata import TileSpec

TILES = 'tiles'                 # LazySlide's name of the tiles of a slide


class MissingFeatures(ValueError):
    """The store or the file does not hold the tiles or the features asked of it."""


@dataclass(frozen=True)
class TileGrid:
    """The size of the tiles of a slide: ``patch_size``, the side in pixels of the tile's image,
    and ``downsample``, the level-0 pixels per pixel of that image (2 for 20x tiles on a 40x
    slide). ``read_level`` and ``read_size``, the pyramid level LazySlide reads the tiles from and
    their side in its pixels, are None for the tiles of an HDF5 file, which are read as TRIDENT
    does (:func:`ixtli.data.slides.read_tiles`)."""
    patch_size: int
    downsample: float
    read_level: int | None = None
    read_size: int | None = None

    @classmethod
    def from_spec(cls, spec):
        """The grid of LazySlide's tiles, from their ``wsidata.TileSpec``."""
        return cls(spec.width, spec.base_width / spec.width, spec.ops_level, spec.ops_width)

    @classmethod
    def from_attrs(cls, attrs):
        """The grid of the attributes of an HDF5 ``coords`` dataset: ``patch_size`` with TRIDENT's
        ``level0_magnification`` and ``target_magnification``, or with ``patch_size_level0``."""
        if 'patch_size' not in attrs:
            raise ValueError('the coords have no patch_size attribute')
        patch_size = int(attrs['patch_size'])
        if 'level0_magnification' in attrs and 'target_magnification' in attrs:
            return cls(patch_size, float(attrs['level0_magnification']) / float(attrs['target_magnification']))
        if 'patch_size_level0' in attrs:
            return cls(patch_size, float(attrs['patch_size_level0']) / patch_size)
        raise ValueError('the coords give neither the magnifications nor patch_size_level0')


def is_store(path):
    """Whether a path names a store of LazySlide (``.zarr``) and not an HDF5 file."""
    return os.fspath(path).rstrip('/').endswith('.zarr')


def tile_corners(shapes):
    """Level-0 ``(x, y)`` of the top-left corners of LazySlide's tiles, int64 [N, 2]."""
    return shapes.bounds[['minx', 'miny']].to_numpy().astype(np.int64)


def _store_tiles(path):
    """The tiles of a store, a GeoDataFrame, and the attributes of the store."""
    store = spatialdata.read_zarr(path, selection=('shapes',))
    if TILES not in store.shapes:
        raise MissingFeatures(f'{path} has no tiles: lay them with ixtli.lazyslide.lay_tiles and write the slide')
    return store.shapes[TILES], store.attrs


def _store_table(path, key):
    """The array of the features ``key`` of a store: the name of the encoder, or of its table."""
    tables = zarr.open_group(path, mode='r').get('tables') or {}
    for name in (f'{key}_{TILES}', key):
        if name in tables:
            return tables[name]['X']
    raise MissingFeatures(f'{path} has no features of {key}; it has: {", ".join(sorted(tables)) or "none"}')


def _dataset(file, path, key):
    if key not in file:
        raise MissingFeatures(f'{path} has no dataset {key}; it has: {", ".join(sorted(file)) or "none"}')
    return file[key]


def read_tile_coords(path):
    """Level-0 ``(x, y)`` of the tiles of a store or an HDF5 file, and the level-0 size of the
    slide, ``(width, height)``, or None when it does not record it."""
    if is_store(path):
        tiles, attrs = _store_tiles(path)
        shape = attrs.get('slide_properties', {}).get('shape')
        return tile_corners(tiles), None if shape is None else (int(shape[1]), int(shape[0]))
    with h5py.File(path, 'r') as f:
        ds = _dataset(f, path, 'coords')
        dims = ds.attrs.get('level_dim')
        return np.asarray(ds[:]), None if dims is None else (int(dims[0]), int(dims[1]))


def read_tile_grid(path):
    """Level-0 tile coordinates and their :class:`TileGrid`, from a store of LazySlide or an HDF5
    file with a ``coords`` dataset (a feature file, or the coordinates of TRIDENT's patching step).

    Returns
    -------
    coords : ndarray of int, shape (N, 2)
    grid : TileGrid
    """
    if is_store(path):
        tiles, attrs = _store_tiles(path)
        return tile_corners(tiles), TileGrid.from_spec(TileSpec(**attrs['tile_spec'][TILES]))
    with h5py.File(path, 'r') as f:
        ds = _dataset(f, path, 'coords')
        return np.asarray(ds[:]).astype(np.int64), TileGrid.from_attrs(dict(ds.attrs))


def read_features(path, key):
    """Features of every tile [N, D], in the order of the coordinates and in the stored dtype.

    Parameters
    ----------
    path : str
        A store of LazySlide or an HDF5 file.
    key : str
        The encoder's name in LazySlide (``conch_v1.5``), or the dataset of the HDF5 file.
    """
    if is_store(path):
        return _store_table(path, key)[:]
    with h5py.File(path, 'r') as f:
        return _dataset(f, path, key)[:]


def count_features(path, key):
    """The number of tiles with features ``key``, without reading them."""
    if is_store(path):
        return int(_store_table(path, key).shape[0])
    with h5py.File(path, 'r') as f:
        return int(_dataset(f, path, key).shape[0])
