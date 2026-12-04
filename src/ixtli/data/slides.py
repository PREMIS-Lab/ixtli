"""Thumbnails, tile coordinates and feature bags of a slide.

A slide's thumbnail is read once, resized to a square of the selector's input size, and
stored together with the slide's level-0 size, which places each tile on the thumbnail
grid. Tile features and coordinates come from HDF5 files; feature bags can be copied once
to a local directory, since every training step reads the whole bag.

The thumbnail of a whole-slide image is OpenSlide's ``get_thumbnail`` at the requested
size, resized to a square with Lanczos filtering; the level-0 size is the slide's. For a
cohort stored as images, the thumbnail is the cohort's thumbnail file or, without one, the
full image, and the level-0 size is the ``level_dim`` attribute stored with the tile
coordinates, or the full image's own size.
"""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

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
            lw, lh = slide.level_dimensions[-1]
            if lw * lh > MAX_THUMBNAIL_SOURCE_PIXELS:
                raise ValueError(f'{wsi}: smallest level is {lw} x {lh}, too large to read')
            thumb = slide.get_thumbnail((size, size)).convert('RGB')
            level0 = slide.dimensions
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
