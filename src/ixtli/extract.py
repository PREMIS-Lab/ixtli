"""Extract the tile features of whole-slide images: ``ixtli-extract``.

Training reads the features of every tile of a slide; this writes them, one HDF5 file per
slide in the format of a cohort (``docs/data.md``), with the settings of the paper's
preprocessing:

1. the tissue is segmented and the tiles of 256 px at 20x that touch it are laid
   (:func:`ixtli.tissue.tissue_grid`), or the tile coordinates are read from a file
   (``--coords``, e.g. TRIDENT's ``*_patches.h5`` or a feature file);
2. every tile is read from the slide and encoded (:mod:`ixtli.encoders`, CONCH v1.5 by
   default, the paper's features), the tiles read and prepared by ``--workers`` processes.

Each file holds ``features`` [N, dim] (float32) and ``coords`` [N, 2] (level-0 ``x, y`` of
the tiles' top-left corners, column by column), with the attributes of TRIDENT's files
(``patch_size``, ``patch_size_level0``, ``level0_magnification``, ``target_magnification``,
``level_dim``), so a cohort can mix them with the paper's. A slide whose file exists is
skipped, so a run can be resumed, and ``--shard i/n`` splits the slides among n jobs.

Usage::

    ixtli-extract --wsi slides/*.svs --out features_conch_v15 --device cuda
    ixtli-extract --wsi-list slides.txt --out features_hoptimus0 --encoder hoptimus0 --shard 0/4

From Python::

    from ixtli.extract import extract_slide
    from ixtli.encoders import load_encoder

    encoder = load_encoder('conch_v15', device='cuda')
    coords, features = extract_slide('SLIDE.svs', encoder, out='SLIDE.h5')
"""
import argparse
import glob
import os
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ixtli import __version__
from ixtli.data.slides import read_tile_grid, read_tiles
from ixtli.encoders import (DEFAULT_ENCODER, ENCODERS, MissingDependency, WeightsUnavailable,
                            load_encoder)
from ixtli.tissue import (TILE_MAGNIFICATION, TILE_SIZE, HestSegmenter, nominal_magnification,
                          slide_mpp, tissue_grid)
from ixtli.utils.openslide import openslide


class TileDataset(Dataset):
    """The tiles of a slide at ``coords``, read as :func:`ixtli.data.slides.read_tiles` reads
    them and prepared by ``transform``; each worker opens the slide once."""

    def __init__(self, path, coords, grid, transform):
        self.path, self.coords, self.grid, self.transform = path, coords, grid, transform
        self.slide = None

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        if self.slide is None:
            self.slide = openslide.OpenSlide(self.path)
        return self.transform(read_tiles(self.slide, self.coords[i:i + 1], self.grid)[0])


def slide_name(path):
    """The name of a slide's files: its file name without the extension."""
    return os.path.splitext(os.path.basename(path))[0]


def coords_file(coords, name):
    """The coordinate file of slide ``name``: ``coords`` itself, or, for a directory, its
    ``{name}_patches.h5`` (TRIDENT's patching step) or ``{name}.h5`` (a feature file)."""
    if coords is None or not os.path.isdir(coords):
        return coords
    for candidate in (f'{name}_patches.h5', f'{name}.h5'):
        path = os.path.join(coords, candidate)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f'no {name}_patches.h5 or {name}.h5 in {coords}')


@torch.inference_mode()
def encode_all(path, coords, grid, encoder, batch_size=64, workers=4):
    """Features of every tile of a slide: a float32 array [N, dim]."""
    loader = DataLoader(TileDataset(path, coords, grid, encoder.transform), batch_size=batch_size,
                        num_workers=workers, pin_memory=encoder.device.type == 'cuda',
                        persistent_workers=False)
    out = [encoder.forward(batch).cpu() for batch in loader]
    return torch.cat(out).numpy() if out else np.zeros((0, encoder.dim), dtype=np.float32)


def write_features(out, coords, features, grid, level0_magnification, level_dim, name, encoder):
    """Write a feature file with TRIDENT's attributes, through a temporary file so that an
    interrupted run leaves no partial file."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    partial = f'{out}.partial'
    with h5py.File(partial, 'w') as f:
        ds = f.create_dataset('coords', data=np.asarray(coords, dtype=np.int64))
        ds.attrs.update({
            'patch_size': grid.patch_size,
            'patch_size_level0': round(grid.patch_size * grid.downsample),
            'level0_magnification': level0_magnification,
            'target_magnification': round(level0_magnification / grid.downsample),
            'overlap': 0,
            'level_dim': np.asarray(level_dim, dtype=np.int64),
            'name': name,
        })
        fs = f.create_dataset('features', data=np.asarray(features, dtype=np.float32))
        fs.attrs.update({'encoder': encoder, 'ixtli_version': __version__})
    os.replace(partial, out)


def extract_slide(wsi, encoder, out=None, coords=None, segmenter=None, magnification=TILE_MAGNIFICATION,
                  patch_size=TILE_SIZE, mpp=None, batch_size=64, workers=4, times=None):
    """The features of every tile of one slide on its tissue.

    Parameters
    ----------
    wsi : str
        The slide, in any format OpenSlide reads.
    encoder : ixtli.encoders.Encoder
    out : str or None
        Write the feature file there.
    coords : str or None
        A file of tile coordinates with TRIDENT's attributes, in place of the segmentation.
    segmenter : ixtli.tissue.HestSegmenter or None
        Loaded once for many slides; None loads it when the tissue is segmented.
    magnification, patch_size : int
        Of the tiles (20x and 256 px, the paper's).
    mpp : float or None
        Microns per level-0 pixel, for a slide whose metadata lack it.
    batch_size, workers : int
        Tiles per forward pass of the encoder; processes that read and prepare the tiles.
    times : dict or None
        Receives the seconds of the ``grid`` (segmentation and tiles) and of the ``features``.

    Returns
    -------
    coords : ndarray of int64, shape (N, 2)
    features : ndarray of float32, shape (N, dim)
    """
    times = {} if times is None else times
    wsi = os.fspath(wsi)
    start = time.perf_counter()
    slide = openslide.OpenSlide(wsi)
    try:
        level0_mpp = slide_mpp(slide, mpp)
        level_dim = slide.dimensions
        if coords is None:
            tiles, grid = tissue_grid(slide, encoder.device, segmenter, magnification, patch_size, level0_mpp)
        else:
            tiles, grid = read_tile_grid(coords)
    finally:
        slide.close()
    times['grid'] = time.perf_counter() - start
    start = time.perf_counter()
    features = encode_all(wsi, tiles, grid, encoder, batch_size, workers)
    times['features'] = time.perf_counter() - start
    if out is not None:
        write_features(out, tiles, features, grid, nominal_magnification(level0_mpp), level_dim,
                       slide_name(wsi), encoder.name)
    return tiles, features


def slide_paths(wsi=(), wsi_list=None):
    """The slides of the command line: paths or glob patterns, and the lines of a text file."""
    paths = []
    for item in wsi or ():
        matches = sorted(glob.glob(item))
        paths += matches if matches else [item]
    if wsi_list:
        with open(wsi_list) as fh:
            paths += [line.strip() for line in fh if line.strip() and not line.startswith('#')]
    return paths


def shard(items, spec):
    """The ``i``-th of ``n`` interleaved parts of ``items``, for ``spec`` ``'i/n'``."""
    if not spec:
        return items
    i, n = (int(v) for v in spec.split('/'))
    if not 0 <= i < n:
        raise ValueError(f'--shard {spec}: expected i/n with 0 <= i < n')
    return items[i::n]


def build_parser():
    """The options of ``ixtli-extract``."""
    p = argparse.ArgumentParser(prog='ixtli-extract', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--wsi', nargs='+', default=(),
                   help='whole-slide images, or glob patterns of them (quoted)')
    p.add_argument('--wsi-list', default=None, help='a text file with one slide path per line')
    p.add_argument('--out', required=True, help='directory of the feature files, {slide}.h5')
    p.add_argument('--encoder', default=DEFAULT_ENCODER, choices=sorted(ENCODERS),
                   help='patch encoder (conch_v15, the paper\'s features)')
    p.add_argument('--weights', default=None,
                   help="a local copy of the encoder's weights file, in place of the Hugging Face Hub's")
    p.add_argument('--coords', default=None,
                   help='tile coordinates in place of the segmentation: a file, or a directory of '
                        '{slide}_patches.h5 or {slide}.h5 files')
    p.add_argument('--magnification', type=int, default=TILE_MAGNIFICATION, help='of the tiles')
    p.add_argument('--patch-size', type=int, default=TILE_SIZE,
                   help='side of a tile in pixels at --magnification')
    p.add_argument('--segmenter-weights', default=None,
                   help="a local copy of the segmenter's deeplabv3_seg_v4.ckpt")
    p.add_argument('--mpp', type=float, default=None,
                   help='microns per pixel at level 0, for slides whose metadata lack it')
    p.add_argument('--device', default=None, help='cuda when available, else cpu')
    p.add_argument('--batch-size', type=int, default=64, help='tiles per forward pass of the encoder')
    p.add_argument('--workers', type=int, default=4, help='processes that read and prepare the tiles')
    p.add_argument('--shard', default=None, help='i/n: extract only the i-th of n parts of the slides')
    p.add_argument('--overwrite', action='store_true', help='extract again slides whose file exists')
    return p


def main(argv=None):
    """``ixtli-extract``: write the tile features of each slide to ``--out/{slide}.h5``."""
    args = build_parser().parse_args(argv)
    paths = shard(slide_paths(args.wsi, args.wsi_list), args.shard)
    if not paths:
        raise SystemExit('ixtli-extract: no slide given (--wsi, --wsi-list)')
    todo = [p for p in paths
            if args.overwrite or not os.path.exists(os.path.join(args.out, f'{slide_name(p)}.h5'))]
    print(f'{len(paths)} slides, {len(paths) - len(todo)} already extracted, {len(todo)} to extract')
    if not todo:
        return
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        encoder = load_encoder(args.encoder, device, args.weights)
        segmenter = None if args.coords else HestSegmenter(args.segmenter_weights).to(device)
    except (MissingDependency, WeightsUnavailable) as e:
        raise SystemExit(f'ixtli-extract: {e}') from None
    failed = []
    for path in tqdm(todo, desc='slides'):
        name = slide_name(path)
        times = {}
        try:
            coords, _ = extract_slide(path, encoder, os.path.join(args.out, f'{name}.h5'),
                                      coords_file(args.coords, name), segmenter, args.magnification,
                                      args.patch_size, args.mpp, args.batch_size, args.workers, times)
        except Exception as e:      # one unreadable slide does not stop the others
            failed.append(path)
            tqdm.write(f'{name}: failed: {type(e).__name__}: {e}')
            continue
        tqdm.write(f'{name}: {len(coords)} tiles, grid {times["grid"]:.1f} s, '
                   f'features {times["features"]:.1f} s')
    if failed:
        raise SystemExit(f'ixtli-extract: {len(failed)} of {len(todo)} slides failed: {", ".join(failed)}')


if __name__ == '__main__':
    main()
