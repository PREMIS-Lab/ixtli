"""Thumbnails, tile coordinates, tile images and feature bags of a slide.

A slide's thumbnail is read once, resized to a square of the selector's input size, and
stored together with the slide's level-0 size, which places each tile on the thumbnail
grid. Tile features and coordinates come from HDF5 files; feature bags can be copied once
to a local directory, since every training step reads the whole bag.

The thumbnail of a whole-slide image is OpenSlide's ``get_thumbnail`` at the requested
size, resized to a square with Lanczos filtering; the level-0 size is the slide's. For a
cohort stored as images, the thumbnail is the cohort's thumbnail file or, without one, the
full image, and the level-0 size is the ``level_dim`` attribute stored with the tile
coordinates, or the full image's own size.

At deployment the tiles are read from the whole-slide image as the tool that extracted the
features, TRIDENT or LazySlide, reads them (:func:`read_tiles`), so that an encoder given these
tiles returns the features the model was trained on.
"""
import functools
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import h5py
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from ixtli.utils.openslide import openslide

# Largest smallest-level size read to make a thumbnail (2^30 px, 4 GB as RGBA). A slide
# above it has no pyramid, and OpenSlide would read its whole level-0 image.
MAX_THUMBNAIL_SOURCE_PIXELS = 1 << 30


def tile_cells(coords, level0_size, grid):
    """Cell of a ``grid x grid`` map under each tile.

    Parameters
    ----------
    coords : ndarray, shape (N, 2)
        Level-0 ``(x, y)`` coordinates of the tiles' top-left corners.
    level0_size : (int, int)
        Level-0 width and height of the slide.
    grid : int
        Side of the map.

    Returns
    -------
    gx, gy : ndarray of int, shape (N,)
        Column and row of each tile, clipped to ``[0, grid - 1]``.
    """
    w, h = level0_size
    gx = np.minimum(grid - 1, (coords[:, 0] / w * grid).astype(int))
    gy = np.minimum(grid - 1, (coords[:, 1] / h * grid).astype(int))
    return gx, gy


def read_coords(cohort, slide_id):
    """Tile coordinates of a slide and the level-0 size stored with them, if any.

    Returns
    -------
    coords : ndarray, shape (N, 2)
    level0_size : (int, int) or None
        The ``level_dim`` attribute of the ``coords`` dataset.
    """
    with h5py.File(cohort.coords_path(slide_id), 'r') as f:
        ds = f['coords']
        coords = np.asarray(ds[:])
        dims = ds.attrs.get('level_dim')
    return coords, (int(dims[0]), int(dims[1])) if dims is not None else None


def read_thumbnail(cohort, slide_id, size):
    """Square thumbnail of a slide and its level-0 size.

    Returns
    -------
    thumbnail : ndarray of uint8, shape (size, size, 3)
    level0_size : (int, int)

    Raises
    ------
    FileNotFoundError
        If the cohort has no image for the slide.
    ValueError
        If the whole-slide image has no pyramid, or the level-0 size is unknown.
    """
    wsi = cohort.slide_path('wsi', slide_id)
    if wsi and os.path.exists(wsi):
        slide = openslide.OpenSlide(wsi)
        try:
            return wsi_thumbnail(slide, size, name=wsi)
        finally:
            slide.close()
    else:
        path = cohort.slide_path('thumbnail', slide_id)
        full = False
        if not (path and os.path.exists(path)):
            path, full = cohort.slide_path('image', slide_id), True
        if not (path and os.path.exists(path)):
            raise FileNotFoundError(f'no image for slide {slide_id}')
        Image.MAX_IMAGE_PIXELS = None
        img = Image.open(path)
        _, level0 = read_coords(cohort, slide_id)
        if level0 is None:
            if not full:
                raise ValueError(f'{slide_id}: level-0 size unknown (no coords level_dim)')
            level0 = img.size
        thumb = img.convert('RGB')
    thumb = thumb.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(thumb, dtype=np.uint8), (int(level0[0]), int(level0[1]))


def wsi_thumbnail(slide, size, name='slide'):
    """Square thumbnail and level-0 size of an open whole-slide image, as :func:`read_thumbnail`
    reads them; ``name`` goes in the error message.

    Raises
    ------
    ValueError
        If the slide has no pyramid: its smallest level is above ``MAX_THUMBNAIL_SOURCE_PIXELS``.
    """
    lw, lh = slide.level_dimensions[-1]
    if lw * lh > MAX_THUMBNAIL_SOURCE_PIXELS:
        raise ValueError(f'{name}: smallest level is {lw} x {lh}, too large to read')
    thumb = slide.get_thumbnail((size, size)).convert('RGB').resize((size, size), Image.Resampling.LANCZOS)
    level0 = slide.dimensions
    return np.asarray(thumb, dtype=np.uint8), (int(level0[0]), int(level0[1]))


@dataclass(frozen=True)
class TileGrid:
    """The size of the tiles of a slide: ``patch_size``, the side in pixels at the target
    magnification, and ``downsample``, the level-0 pixels per target pixel (2 for 20x tiles
    on a 40x slide). ``read_level`` and ``read_size``, the pyramid level and the side in its
    pixels, say how LazySlide read the tiles for their features (:mod:`ixtli.lazyslide`); without
    them the tiles are read as TRIDENT does (:func:`read_tiles`)."""
    patch_size: int
    downsample: float
    read_level: int | None = None
    read_size: int | None = None

    @classmethod
    def from_attrs(cls, attrs):
        """The grid of the attributes of a ``coords`` dataset: ``patch_size`` with TRIDENT's
        ``level0_magnification`` and ``target_magnification``, or with ``patch_size_level0``;
        ``read_level`` and ``read_size`` are optional."""
        if 'patch_size' not in attrs:
            raise ValueError('the coords have no patch_size attribute')
        patch_size = int(attrs['patch_size'])
        if 'level0_magnification' in attrs and 'target_magnification' in attrs:
            downsample = float(attrs['level0_magnification']) / float(attrs['target_magnification'])
        elif 'patch_size_level0' in attrs:
            downsample = float(attrs['patch_size_level0']) / patch_size
        else:
            raise ValueError('the coords give neither the magnifications nor patch_size_level0')
        if 'read_level' in attrs and 'read_size' in attrs:
            return cls(patch_size, downsample, int(attrs['read_level']), int(attrs['read_size']))
        return cls(patch_size, downsample)


def read_tile_grid(path):
    """Level-0 tile coordinates and their :class:`TileGrid` from an HDF5 file with a ``coords``
    dataset: a feature file (``docs/data.md``) or the coordinates of TRIDENT's patching step.

    Returns
    -------
    coords : ndarray of int, shape (N, 2)
    grid : TileGrid
    """
    with h5py.File(path, 'r') as f:
        ds = f['coords']
        return np.asarray(ds[:]).astype(np.int64), TileGrid.from_attrs(dict(ds.attrs))


def tile_level(level_downsamples, downsample, tolerance=0.1):
    """The pyramid level TRIDENT's patcher reads a tile from: the level whose downsample is
    within ``tolerance`` of ``downsample``, else the highest level below it, else, for a tile
    finer than level 0, the first level above it."""
    for level, d in enumerate(level_downsamples):
        if abs(d - downsample) <= tolerance:
            return level
    if downsample >= level_downsamples[0]:
        return max(level for level, d in enumerate(level_downsamples) if d <= downsample)
    return next(level for level, d in enumerate(level_downsamples) if d >= downsample)


@functools.lru_cache(maxsize=8)
def _area_weights(source, target):
    """Share of each of ``source`` pixels in each of ``target`` pixels: float32 [target, source]."""
    edges = np.arange(target + 1) * (source / target)
    pixels = np.arange(source)
    overlap = np.minimum(edges[1:, None], pixels + 1) - np.maximum(edges[:-1, None], pixels)
    return (np.clip(overlap, 0, None) * (target / source)).astype(np.float32)


def shrink(image, size):
    """A square RGB image reduced to ``size`` pixels by averaging the area under each pixel, as
    OpenCV's ``INTER_AREA``, with which LazySlide reduces its tiles."""
    pixels = np.asarray(image, dtype=np.float32)
    weights = _area_weights(len(pixels), size)
    rows = (weights @ pixels.reshape(len(pixels), -1)).reshape(size, -1, 3)
    out = (weights @ rows.transpose(1, 0, 2).reshape(len(pixels), -1)).reshape(size, size, 3)
    return Image.fromarray((out.transpose(1, 0, 2) + 0.5).astype(np.uint8))


def read_tiles(slide, coords, grid):
    """Images of the tiles at ``coords``, read as they were for the features of the slide.

    Each tile covers ``patch_size * downsample`` level-0 pixels. It is read with OpenSlide's
    ``read_region`` from the level of :func:`tile_level`, at that level's integer downsample,
    converted to RGB, and resized to ``patch_size`` with PIL's default filter, as TRIDENT's
    ``WSIPatcher`` does with ``pil=True``. A grid of LazySlide (``read_level``, ``read_size``) is
    read as LazySlide does: ``read_size`` pixels of that level, reduced by :func:`shrink`. An
    encoder's own transforms then apply to these images.

    Parameters
    ----------
    slide : openslide.OpenSlide
        The open slide (any object with ``level_downsamples`` and ``read_region``).
    coords : ndarray, shape (N, 2)
        Level-0 ``(x, y)`` of the tiles' top-left corners.
    grid : TileGrid

    Returns
    -------
    list of PIL.Image.Image
        RGB images of ``patch_size`` x ``patch_size`` pixels, in the order of ``coords``.
    """
    if grid.read_level is None:
        level = tile_level([float(d) for d in slide.level_downsamples], grid.downsample)
        side = round(round(grid.patch_size * grid.downsample) / int(slide.level_downsamples[level]))
    else:
        level, side = grid.read_level, grid.read_size
    tiles = []
    for x, y in np.asarray(coords):
        tile = slide.read_region((int(x), int(y)), level, (side, side)).convert('RGB')
        if grid.read_level is not None and side > grid.patch_size:
            tiles.append(shrink(tile, grid.patch_size))
        else:
            tiles.append(tile.resize((grid.patch_size, grid.patch_size)))
    return tiles


class ThumbnailCache:
    """Thumbnails of a cohort at one size, stored as ``{slide_id}.pt`` files.

    Each file holds ``thumb`` (uint8, size x size x 3) and ``w``, ``h``, the level-0 size.
    Files are written under a temporary name and renamed, so processes can share the
    directory.
    """

    def __init__(self, cohort, directory, size):
        self.cohort, self.size = cohort, int(size)
        self.dir = os.path.join(directory, f'thumbnails_{self.size}')
        os.makedirs(self.dir, exist_ok=True)

    def path(self, slide_id):
        return os.path.join(self.dir, f'{slide_id}.pt')

    def get(self, slide_id):
        """Thumbnail and level-0 size, read from the slide on first use."""
        path = self.path(slide_id)
        if not os.path.exists(path):
            thumb, (w, h) = read_thumbnail(self.cohort, slide_id, self.size)
            tmp = f'{path}.{os.getpid()}.tmp'
            torch.save({'thumb': thumb, 'w': w, 'h': h}, tmp)
            os.replace(tmp, path)
        d = torch.load(path, weights_only=False)
        return d['thumb'], (d['w'], d['h'])

    def fill(self, slide_ids, workers=16):
        """Read the thumbnails missing from the cache; return the ids that failed."""
        todo = [s for s in slide_ids if not os.path.exists(self.path(s))]
        failed = []
        if not todo:
            return failed
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(self.get, s): s for s in todo}
            for fu in tqdm(as_completed(futs), total=len(futs), desc='thumbnails'):
                try:
                    fu.result()
                except Exception as e:
                    failed.append(futs[fu])
                    print(f'  thumbnail skipped for {futs[fu]}: {e}')
        return failed


def thumbnail_tensor(thumb, device):
    """uint8 H x W x 3 thumbnail as a float tensor [1, 3, H, W] in [0, 1]."""
    t = torch.from_numpy(np.array(thumb)).permute(2, 0, 1).float().div_(255.0)
    return t.unsqueeze(0).to(device)


class FeatureStore:
    """Feature bags of a cohort, optionally copied to a local directory as ``.npy`` files.

    Bags keep the dtype of the feature file, so float16 features stay half the size in the
    local copy and on the way to the device; ``tensor`` casts them to float32 on the device.
    A copy is keyed by the absolute path of the feature file and the dataset name, and is
    written under a temporary name and renamed.
    """

    def __init__(self, cohort, local_dir=None):
        self.cohort, self.local_dir = cohort, local_dir
        if local_dir:
            os.makedirs(local_dir, exist_ok=True)

    def _local(self, path):
        tag = hashlib.sha1(f'{os.path.abspath(path)}::{self.cohort.feature_key}'.encode())
        return os.path.join(self.local_dir, f'{tag.hexdigest()[:20]}.npy')

    def read(self, path):
        """Features of one bag [N, D], in the dtype of the feature file."""
        if self.local_dir:
            local = self._local(path)
            if os.path.exists(local):
                return np.load(local)
        with h5py.File(path, 'r') as f:
            return f[self.cohort.feature_key][:]

    def copy_local(self, paths, workers=8):
        """Copy the bags not yet in the local directory."""
        if not self.local_dir:
            return
        todo = [p for p in paths if not os.path.exists(self._local(p))]

        def one(path):
            out = self._local(path)
            with h5py.File(path, 'r') as f:
                a = f[self.cohort.feature_key][:]
            tmp = f'{out}.{os.getpid()}.part'
            with open(tmp, 'wb') as fh:
                np.save(fh, a)
            os.replace(tmp, out)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fu in tqdm(as_completed([ex.submit(one, p) for p in todo]), total=len(todo),
                           desc='features -> local copy'):
                fu.result()

    def tensor(self, path, device):
        """Features of one bag as a float32 tensor [N, D] on ``device``."""
        return torch.from_numpy(self.read(path)).to(device).float()


def slide_inputs(cohort, slide, thumbnails, grid):
    """Thumbnail and grid cells of a slide's tiles, as the selector reads them.

    Returns
    -------
    dict or None
        ``thumb`` (uint8), ``gx`` and ``gy`` (long tensors, one entry per tile), or None
        when the coordinates and the features of the slide differ in length.
    """
    thumb, level0 = thumbnails.get(slide.slide_id)
    coords, _ = read_coords(cohort, slide.slide_id)
    with h5py.File(slide.features, 'r') as f:
        n = int(f[cohort.feature_key].shape[0])
    if n == 0 or len(coords) != n:
        return None
    gx, gy = tile_cells(coords, level0, grid)
    return {'thumb': thumb, 'gx': torch.from_numpy(gx).long(), 'gy': torch.from_numpy(gy).long()}
