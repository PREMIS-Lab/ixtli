import os
import runpy

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from ixtli import config, inference
from ixtli.data.cohort import read_labels, read_split
from ixtli.data.features import read_features
from ixtli.data.slides import read_coords, read_thumbnail
from ixtli.data.synthetic import make_cohort
from ixtli.train import ixtli as train_ixtli

EXAMPLES = os.path.join(os.path.dirname(__file__), '..', 'examples')


@pytest.fixture(scope='module')
def cohort(tmp_path_factory):
    """Twelve slides of two classes with their stores of LazySlide, and two folds."""
    return make_cohort(tmp_path_factory.mktemp('cohort'))


SMALL = ['--seed', '0', '--k', '8', '--k-min', '2', '--thumbnail-size', '64', '--grid-size', '32',
         '--workers', '2']


def train(cohort, out, *args):
    train_ixtli.main(['--cohort', cohort, '--output-root', out, '--device', 'cpu'] + SMALL + list(args))


def test_train_and_infer(cohort, tmp_path):
    out = str(tmp_path / 'outputs')
    train(cohort, out, '--folds', '0-1', '--epochs', '2', '--unet-arch', 'simple')
    run = os.path.join(out, 'synthetic', 'ixtli_seed0')
    for fold in (0, 1):
        for name in ('unet', 'head'):
            assert os.path.exists(os.path.join(run, 'checkpoints', f'{name}_fold_{fold}.pt'))
    history = pd.read_csv(os.path.join(run, 'history_fold_0.csv'))
    assert len(history) == 2

    # Inference through the public API: scores on the thumbnail, a draw of k tiles, the head.
    c = config.load_cohort(cohort)
    settings = inference.read_run(run)
    assert inference.resolve_run(out, c, 'ixtli_seed0') == run
    unet = inference.load_selector(run, 0)
    head = inference.load_head(run, 0, c.feature_dim, c.n_classes)
    thumb, level0 = read_thumbnail(c, 'slide00', settings['thumbnail_size'])
    coords, _ = read_coords(c, 'slide00')
    scores = inference.selector_scores(unet, thumb, coords, level0, settings['grid_size'])
    assert scores.shape == (len(coords),)
    tiles = inference.sample_tiles(scores, 8, np.random.default_rng(0), settings.get('sample_temperature', 1.0))
    assert len(set(tiles.tolist())) == 8
    assert np.array_equal(np.sort(inference.sample_tiles(scores, len(scores) + 1, None)), np.arange(len(scores)))
    x = torch.from_numpy(read_features(c.feature_path('slide00'), c.feature_key))
    p = inference.predict(head, x, tiles)
    assert p.shape == (2,) and np.isclose(p.sum(), 1.0)
    assert np.allclose(p, inference.predict(head, x[torch.as_tensor(tiles)]), atol=1e-6), \
        'classifying the chosen rows equals classifying them among every tile'
    top = inference.top_tiles(scores, 8)
    assert set(top.tolist()) == set(np.argsort(-scores)[:8].tolist())


def test_training_variants(cohort, tmp_path):
    out = str(tmp_path / 'outputs')
    # The head of CLAM-SB inside ixtli: CLAM's instance loss and dropout.
    train(cohort, out, '--folds', '0', '--epochs', '1', '--unet-arch', 'simple', '--clustering', '0.43',
          '--dropout', '0.25', '--run', 'ixtli_clam_head')
    with open(os.path.join(out, 'synthetic', 'ixtli_clam_head', 'run.yaml')) as fh:
        settings = fh.read()
    assert 'clustering: 0.43' in settings and 'dropout: 0.25' in settings
    # Without the Gumbel noise.
    train(cohort, out, '--folds', '0', '--epochs', '1', '--unet-arch', 'simple', '--noise', 'none',
          '--run', 'ixtli_no_noise')
    with open(os.path.join(out, 'synthetic', 'ixtli_no_noise', 'run.yaml')) as fh:
        assert 'noise: none' in fh.read()
    # One drawn budget per slide with the alignment term.
    train(cohort, out, '--folds', '0', '--epochs', '1', '--unet-arch', 'simple', '--budgets', 'drawn',
          '--run', 'ixtli_drawn_align')
    with open(os.path.join(out, 'synthetic', 'ixtli_drawn_align', 'run.yaml')) as fh:
        settings = fh.read()
    assert 'budgets: drawn' in settings and 'attn_align: 1.0' in settings
    # Without a selector: the head trained on tiles drawn uniformly at random.
    train(cohort, out, '--folds', '0', '--epochs', '1', '--selector', 'none', '--attn-align', '0',
          '--run', 'ixtli_no_selector')
    no_sel = os.path.join(out, 'synthetic', 'ixtli_no_selector')
    assert os.path.exists(os.path.join(no_sel, 'checkpoints', 'head_fold_0.pt'))
    assert not os.path.exists(os.path.join(no_sel, 'checkpoints', 'unet_fold_0.pt'))
    assert inference.load_selector(no_sel, 0) is None
    with open(os.path.join(out, 'synthetic', 'ixtli_no_noise', 'run.yaml')) as fh:
        assert 'clustering' not in fh.read(), 'settings at their default are not recorded'


@pytest.mark.parametrize('head', ['clam_mb', 'dsmil', 'acmil'])
def test_ixtli_with_other_heads(cohort, tmp_path, head):
    out = str(tmp_path / 'outputs')
    extra = ['--clustering', '0.43', '--dropout', '0.25'] if head == 'clam_mb' else []
    train(cohort, out, '--folds', '0', '--epochs', '1', '--unet-arch', 'simple', '--head', head,
          '--run', f'ixtli_{head}', *extra)
    run = os.path.join(out, 'synthetic', f'ixtli_{head}')
    with open(os.path.join(run, 'run.yaml')) as fh:
        assert f'head: {head}' in fh.read()
    c = config.load_cohort(cohort)
    model = inference.load_head(run, 0, c.feature_dim, c.n_classes)
    x = torch.from_numpy(read_features(c.feature_path('slide00'), c.feature_key))
    p = inference.predict(model, x, np.arange(8))
    assert p.shape == (2,) and np.isclose(p.sum(), 1.0, atol=1e-5)


def test_a_cohort_of_images_with_hdf5_features(cohort, tmp_path):
    """Slides stored as images, with their tiles and features in HDF5 files, train the same way."""
    c, root = config.load_cohort(cohort), tmp_path / 'hdf5'
    for folder in ('features', 'images'):
        (root / folder).mkdir(parents=True)
    for slide in read_labels(c):
        coords, size = read_coords(c, slide)
        with h5py.File(root / 'features' / f'{slide}.h5', 'w') as f:
            f['features'] = read_features(c.feature_path(slide), c.feature_key)
            f['coords'] = coords
            f['coords'].attrs['level_dim'] = size
        Image.open(c.slide_path('wsi', slide)).save(root / 'images' / f'{slide}.png')
    (root / 'cohort.yaml').write_text(
        f'name: hdf5\nclasses: [a, b]\nlabels: {c.labels}\nsplits: {c.splits}\nfolds: 2\n'
        'features:\n  path: features/{slide_id}.h5\n  dim: 16\nslides:\n  image: images/{slide_id}.png\n')
    train(str(root / 'cohort.yaml'), str(tmp_path / 'outputs'), '--folds', '0', '--epochs', '1',
          '--unet-arch', 'simple')
    history = pd.read_csv(tmp_path / 'outputs' / 'hdf5' / 'ixtli_seed0' / 'history_fold_0.csv')
    assert len(history) == 1 and np.isfinite(history.train_loss[0])


def test_the_features_of_a_cohort_file(tmp_path):
    def load(features, slides='wsi: "slides/{slide_id}.svs"'):
        path = tmp_path / 'cohort.yaml'
        path.write_text('name: c\nclasses: [a, b]\nlabels: l.csv\nsplits: s\n'
                        f'features: {{dim: 4, {features}}}\nslides: {{{slides}}}\n')
        return config.load_cohort(str(path))
    assert load('key: uni').feature_path('x.1') == str(tmp_path / 'slides' / 'x.1.zarr'), "LazySlide's default"
    assert load('key: uni, path: "stores/{slide_id}.zarr"').feature_path('x') == str(tmp_path / 'stores' / 'x.zarr')
    assert load('path: "h5/{slide_id}.h5"').feature_key == 'features'
    with pytest.raises(SystemExit, match='needs key'):
        load('')
    with pytest.raises(SystemExit, match='needs a path'):
        load('key: uni', 'image: "{slide_id}.png"')


def test_example_inference_script(cohort, tmp_path):
    out = str(tmp_path / 'outputs')
    train(cohort, out, '--folds', '0', '--epochs', '1', '--unet-arch', 'simple')
    script = runpy.run_path(os.path.join(EXAMPLES, 'infer.py'))
    p = script['main'](['--cohort', cohort, '--output-root', out, '--run', 'ixtli_seed0', '--fold', '0',
                        '--slide', 'slide00', '--k', '8'])
    assert p.shape == (2,) and np.isclose(p.sum(), 1.0, atol=1e-5)


def test_example_cohort_file(monkeypatch):
    monkeypatch.setenv('IXTLI_DATA', '/data')
    c = config.load_cohort(os.path.join(EXAMPLES, 'cohort.yaml'))
    assert c.classes == ('ER-', 'ER+') and c.feature_dim == 768
    assert c.feature_path('s') == '/data/tcga_brca/slides/s.zarr' and c.feature_key == 'conch_v1.5'
    labels = read_labels(c)
    split = read_split(c, 0)
    ids = [s for part in ('train', 'val', 'test') for s in split[part]]
    assert sorted(ids) == sorted(labels) and len(ids) == 12
    case = pd.read_csv(os.path.join(EXAMPLES, 'labels.csv')).set_index('slide_id').case_id
    patients = [set(case[s] for s in split[part]) for part in ('train', 'val', 'test')]
    assert not (patients[0] & patients[1] or patients[0] & patients[2] or patients[1] & patients[2])
