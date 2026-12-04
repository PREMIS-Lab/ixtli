"""A small synthetic cohort in the input format of the library, for examples and tests.

``make_cohort`` writes twelve slides of two classes, stored as images, with two folds:

::

    <root>/cohort.yaml              the cohort file
    <root>/labels.csv               slide_id, label, case_id
    <root>/splits/splits_{k}.csv    train, val, test
    <root>/features/{slide_id}.h5   features [N, dim] and coords [N, 2] with their attributes
    <root>/images/{slide_id}.png    the slide image, 512 x 512 px, read for its thumbnail

The tiles lie on a grid of step 16 px at level 0, and a quarter of the tiles of each slide
carry the class in their first feature, so that a selector can learn where the signal is.
"""
import csv

import h5py
import numpy as np
import pandas as pd
from PIL import Image

DIM, SIZE = 16, 512
STEP = 16  # level-0 side of a 20x tile of the synthetic slides


def make_cohort(root, name='synthetic', dim=DIM, classes=('a', 'b'), seed=0, prefix='slide'):
    """Write the synthetic cohort under ``root`` (a ``pathlib.Path``); the cohort file's path."""
    rng = np.random.default_rng(seed)
    for d in ('features', 'images', 'splits'):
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
        with h5py.File(root / 'features' / f'{sid}.h5', 'w') as f:
            f['features'] = feats
            f['coords'] = coords
            f['coords'].attrs.update({'level_dim': np.array([SIZE, SIZE]), 'patch_size_level0': STEP,
                                      'patch_size': 256, 'target_magnification': 20})
        img = rng.integers(120, 255, size=(SIZE, SIZE, 3), dtype=np.uint8)
        Image.fromarray(img).save(root / 'images' / f'{sid}.png')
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
        f'folds: 2\nfeatures:\n  path: features/{{slide_id}}.h5\n  dim: {dim}\n'
        'slides:\n  image: images/{slide_id}.png\n')
    return str(root / 'cohort.yaml')
