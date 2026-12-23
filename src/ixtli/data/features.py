"""The feature file of a slide (``docs/data.md``): what ixtli reads from a feature extractor."""
import os

import h5py
import numpy as np


def write_features(out, coords, features, grid, level_dim, encoder=None):
    """Write the tile features of a slide, through a temporary file so that an interrupted run
    leaves no partial file.

    Parameters
    ----------
    out : str
    coords : array, shape (N, 2)
        Level-0 ``(x, y)`` of the tiles' top-left corners.
    features : array, shape (N, dim)
        In the order of ``coords``.
    grid : ixtli.data.slides.TileGrid
        The size of the tiles.
    level_dim : (int, int)
        Level-0 width and height of the slide.
    encoder : str or None
        The name of the encoder, stored with the features.
    """
    if len(coords) != len(features):
        raise ValueError(f'{len(coords)} tiles and {len(features)} features')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    partial = f'{out}.partial'
    with h5py.File(partial, 'w') as f:
        ds = f.create_dataset('coords', data=np.asarray(coords, dtype=np.int64))
        ds.attrs.update({'patch_size': grid.patch_size,
                         'patch_size_level0': round(grid.patch_size * grid.downsample),
                         'level_dim': np.asarray(level_dim, dtype=np.int64)})
        if grid.read_level is not None:
            ds.attrs.update({'read_level': grid.read_level, 'read_size': grid.read_size})
        fs = f.create_dataset('features', data=np.asarray(features, dtype=np.float32))
        if encoder:
            fs.attrs['encoder'] = encoder
    os.replace(partial, out)
