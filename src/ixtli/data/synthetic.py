"""A small synthetic cohort in the input format of the library, for examples and tests.

``make_cohort`` writes twelve small slides of two classes, each with the store of LazySlide that
holds its tiles and their features, and two folds:

::

    <root>/cohort.yaml              the cohort file
    <root>/labels.csv               slide_id, label, case_id
    <root>/splits/splits_{k}.csv    train, val, test
    <root>/slides/{slide_id}.tif    the slide, 512 x 512 px of noise
    <root>/slides/{slide_id}.zarr   its store: the tiles and the features ``synthetic``

The tiles are 16 px wide, and a quarter of the tiles of each slide carry the class in their first
feature, so that a selector can learn where the signal is. The features are drawn at random; no
encoder is run.
"""
import csv

import lazyslide as zs
import numpy as np
import pandas as pd
import tifffile
from wsidata import TileSpec
from wsidata.io import add_features, add_tiles

from ixtli.data.features import TILES

DIM, SIZE = 16, 512
STEP = 16  # side of a tile
MPP = 0.5


def make_cohort(root, name='synthetic', dim=DIM, classes=('a', 'b'), seed=0, prefix='slide'):
    """Write the synthetic cohort under ``root`` (a ``pathlib.Path``); the cohort file's path."""
    rng = np.random.default_rng(seed)
    for d in ('slides', 'splits'):
        (root / d).mkdir(parents=True, exist_ok=True)
    rows = []
    side = SIZE // STEP
    for i in range(12):
        sid, label = f'{prefix}{i:02d}', i % 2
        n = int(rng.integers(40, 80))
        cells = rng.choice(side * side, n, replace=False)
        coords = np.stack([cells % side, cells // side], 1) * STEP
        coords = coords[np.lexsort((coords[:, 1], coords[:, 0]))]
        feats = rng.normal(size=(n, dim)).astype(np.float32)
        feats[: n // 4, 0] += 3.0 * (1 if label else -1)
        img = rng.integers(120, 255, size=(SIZE, SIZE, 3), dtype=np.uint8)
        path = root / 'slides' / f'{sid}.tif'
        tifffile.imwrite(path, img, tile=(256, 256), photometric='rgb', resolution=(1e4 / MPP,) * 2,
                         resolutionunit='CENTIMETER')
        wsi = zs.open_wsi(path)
        add_tiles(wsi, TILES, coords, TileSpec(STEP, STEP, STEP, STEP, mpp=MPP), np.zeros(n, dtype=int))
        add_features(wsi, f'synthetic_{TILES}', TILES, feats)
        wsi.write()
        rows.append({'slide_id': sid, 'label': label, 'case_id': f'case{i:02d}'})
    pd.DataFrame(rows).to_csv(root / 'labels.csv', index=False)
    ids = [r['slide_id'] for r in rows]
    for fold in range(2):
        test = ids[fold * 4: fold * 4 + 4]
        val = ids[8:10] if fold == 0 else ids[10:12]
        train = [s for s in ids if s not in test and s not in val]
        with open(root / 'splits' / f'splits_{fold}.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['train', 'val', 'test'])
            for j in range(len(train)):
                w.writerow([train[j], val[j] if j < len(val) else '', test[j] if j < len(test) else ''])
    (root / 'cohort.yaml').write_text(
        f'name: {name}\nclasses: [{", ".join(classes)}]\nlabels: labels.csv\nsplits: splits\n'
        f'folds: 2\nfeatures:\n  key: synthetic\n  dim: {dim}\n'
        'slides:\n  wsi: slides/{slide_id}.tif\n')
    return str(root / 'cohort.yaml')
