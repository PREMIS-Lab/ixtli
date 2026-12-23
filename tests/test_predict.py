"""ixtli-predict: one slide classified from its file and a run directory, without a cohort file.
LazySlide's tiles and encoder are replaced by fakes, and the slide by an OpenSlide-like
pyramid."""
import json
import os
import runpy
import subprocess
import sys
import types

import h5py
import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from ixtli import inference, predict
from ixtli.data.slides import TileGrid
from ixtli.data.synthetic import make_cohort
from ixtli.lazyslide import ModelUnavailable
from ixtli.models.heads import build_ixtli_head
from ixtli.models.unet import build_unet
from test_slide_inference import FakeSlide

EXAMPLES = os.path.join(os.path.dirname(__file__), '..', 'examples')
DIM, N, K = 16, 60, 8
SETTINGS = {'unet_arch': 'simple', 'thumbnail_size': 64, 'grid_size': 32, 'sample_temperature': 0.5}
PROJECTION = torch.randn(3, DIM, generator=torch.Generator().manual_seed(0))


def colour_encoder(images):
    """Features of the mean colour of each image; the tiles of FakeSlide all differ."""
    rgb = np.stack([np.asarray(img.convert('RGB'), dtype=np.float32).mean((0, 1)) for img in images])
    return torch.from_numpy(rgb / 255) @ PROJECTION


def write_run(root, n_classes=2):
    """A run directory as ixtli-train writes it, with random weights for fold 0."""
    torch.manual_seed(0)
    (root / 'checkpoints').mkdir(parents=True)
    (root / 'run.yaml').write_text(yaml.safe_dump(SETTINGS))
    torch.save(build_unet('simple', out_size=32).state_dict(), root / 'checkpoints' / 'unet_fold_0.pt')
    torch.save(build_ixtli_head(DIM, n_classes, SETTINGS).state_dict(), root / 'checkpoints' / 'head_fold_0.pt')
    return str(root)


@pytest.fixture
def run(tmp_path):
    return write_run(tmp_path / 'run')


@pytest.fixture
def slide(tmp_path, monkeypatch):
    """A 40x slide with N tiles of 20x, opened as FakeSlide, and TRIDENT's feature file of it
    (its coordinates and the features colour_encoder gives its tiles)."""
    rng = np.random.default_rng(0)
    cells = rng.choice(16 * 12, N, replace=False)
    coords = np.stack([cells % 16, cells // 16], 1) * 512
    coords = coords[np.lexsort((coords[:, 1], coords[:, 0]))]     # column by column, as the paper's files
    fake = FakeSlide((8192, 6144), (1, 4, 16), coords)
    monkeypatch.setattr(inference.openslide, 'OpenSlide', lambda path: fake)
    path = tmp_path / 'slide.svs'
    path.write_bytes(b'')
    h5 = tmp_path / 'slide.h5'
    with h5py.File(h5, 'w') as f:
        f['coords'] = coords
        f['coords'].attrs.update({'patch_size': 256, 'level0_magnification': 40, 'target_magnification': 20})
        f['features'] = colour_encoder([Image.new('RGB', (256, 256), (i % 256, i // 256, 7))
                                        for i in range(N)]).numpy()
    return types.SimpleNamespace(path=str(path), h5=str(h5), fake=fake, coords=coords)


@pytest.fixture
def fake_tiles(monkeypatch, slide):
    """ixtli.lazyslide.tissue_tiles, recording how it is called, laying the slide's tiles."""
    calls = {}

    def tissue_tiles(path, tissue, device, mpp):
        calls.update(path=path, tissue=tissue, device=device, mpp=mpp)
        return slide.coords, TileGrid(256, 2.0)

    monkeypatch.setattr(predict, 'tissue_tiles', tissue_tiles)
    return calls


def test_arguments():
    parse = predict.build_parser().parse_args
    args = parse(['--wsi', 'slide.svs', '--run', 'run'])
    assert (args.fold, args.k, args.encoder, args.classes, args.device, args.seed, args.coords,
            args.out, args.check, args.mpp, args.tissue) == (0, 256, 'conch_v1.5', None, None, None,
                                                             None, None, None, None, 'hest')
    args = parse(['--wsi', 'slide.svs', '--run', 'run', '--fold', '5', '--k', '64', '--encoder',
                  'h-optimus-0', '--classes', 'ER-', 'ER+', '--device', 'cuda', '--seed', '32',
                  '--coords', 'slide.h5', '--out', 'slide.json'])
    assert (args.fold, args.k, args.encoder, args.classes, args.device, args.seed, args.coords,
            args.out) == (5, 64, 'h-optimus-0', ['ER-', 'ER+'], 'cuda', 32, 'slide.h5', 'slide.json')
    with pytest.raises(SystemExit):
        parse(['--wsi', 'slide.svs'])


@pytest.mark.parametrize('settings', [{}, {'clustering': 0.43}, {'head': 'clam_mb'},
                                      {'head': 'dsmil'}, {'head': 'acmil'}])
@pytest.mark.parametrize('n_classes', [2, 3])
def test_feature_size_and_classes_from_the_checkpoint(settings, n_classes):
    state = build_ixtli_head(DIM, n_classes, settings).state_dict()
    assert inference.state_shape(state) == (DIM, n_classes)


def test_feature_size_and_classes_from_a_clam_checkpoint():
    state = build_ixtli_head(DIM, 3, {}).state_dict()
    clam = {'module.' + k.replace('project.0.', 'attention_net.0.').replace('classifier.', 'classifiers.'): v
            for k, v in state.items()}
    assert inference.state_shape({'state_dict': clam}) == (DIM, 3)
    with pytest.raises(ValueError, match='not the state'):
        inference.state_shape({'fc.weight': torch.zeros(2, DIM)})


def test_predict_from_coordinates(run, slide, tmp_path):
    out = tmp_path / 'out' / 'slide.json'
    result = predict.predict_wsi(slide.path, run, k=K, encoder=colour_encoder, classes=['neg', 'pos'],
                                 device='cpu', seed=3, coords=slide.h5, batch_size=3, out=str(out))
    assert len(slide.fake.reads) == K, 'only the k chosen tiles are read'
    assert list(result.probabilities) == ['neg', 'pos'] and result.prediction in ('neg', 'pos')
    assert np.isclose(sum(result.probabilities.values()), 1.0, atol=1e-5)
    assert result.n_tiles == N and result.coords.shape == (K, 2) and result.features.shape == (K, DIM)
    assert {'load_run', 'load_encoder', 'selection', 'read', 'encode', 'classification',
            'total'} == set(result.times)

    # predict_slide on the same tiles, with the run's selector and head (dimensions from the checkpoint).
    direct = inference.predict_slide(slide.path, slide.coords, TileGrid(256, 2.0), colour_encoder,
                                     inference.load_selector(run, 0), inference.load_head(run, 0),
                                     inference.read_run(run), k=K, rng=np.random.default_rng(3))
    assert np.array_equal(result.coords, slide.coords[direct.tiles])
    assert np.allclose(list(result.probabilities.values()), direct.probabilities, atol=1e-6)

    saved = json.loads(out.read_text())
    assert saved['probabilities'] == result.probabilities and saved['tiles'] == result.coords.tolist()
    assert saved['grid'] == {'tiles': N, 'patch_size': 256, 'patch_size_level0': 512}
    assert (saved['seed'], saved['k'], saved['coords']) == (3, K, slide.h5)
    assert set(saved['times']) == set(result.times)


def test_the_draw_is_reproducible(run, slide):
    def chosen(seed):
        return predict.predict_wsi(slide.path, run, k=K, encoder=colour_encoder, device='cpu', seed=seed,
                                   coords=slide.h5)
    fresh = chosen(None)
    assert np.array_equal(chosen(7).coords, chosen(7).coords)
    assert np.array_equal(chosen(fresh.settings['entropy']).coords, fresh.coords), \
        'the recorded entropy repeats a draw made without a seed'


def test_check_against_a_feature_file(run, slide):
    result = predict.predict_wsi(slide.path, run, k=K, encoder=colour_encoder, device='cpu', seed=0,
                                 coords=slide.h5, check=slide.h5)
    assert (result.check['tiles'], result.check['missing'], result.check['ok']) == (K, 0, True)
    assert result.check['min_cosine'] > 0.9999 and result.check['max_probability_difference'] < 1e-5
    assert 'OK' in predict.summary(result)


def test_tiles_from_lazyslide(run, slide, fake_tiles):
    result = predict.predict_wsi(slide.path, run, k=K, encoder=colour_encoder, device='cpu', seed=0,
                                 mpp=0.25)
    assert fake_tiles == {'path': slide.path, 'tissue': 'hest', 'device': 'cpu', 'mpp': 0.25}
    assert result.n_tiles == N and len(slide.fake.reads) == K
    assert result.settings['coords'] == 'lazyslide:hest' and 'tiles' in result.times


def test_command(run, slide, fake_tiles, monkeypatch, capsys, tmp_path):
    loaded = []
    monkeypatch.setattr(predict, 'LazySlideEncoder',
                        lambda name, device: loaded.append(name) or colour_encoder)
    out = tmp_path / 'slide.json'
    predict.main(['--wsi', slide.path, '--run', run, '--k', str(K), '--classes', 'ER-', 'ER+',
                  '--seed', '32', '--device', 'cpu', '--tissue', 'thresholds', '--out', str(out)])
    printed = capsys.readouterr().out
    for text in ('P(ER-) = ', 'P(ER+) = ', 'tissue and tiles', 'selection', 'tile reading',
                 'tile encoding', 'classification', f'{K} of {N} tiles'):
        assert text in printed
    saved = json.loads(out.read_text())
    assert loaded == ['conch_v1.5'] and fake_tiles['tissue'] is None
    assert (saved['encoder'], saved['seed'], saved['coords']) == ('conch_v1.5', 32, 'lazyslide:thresholds')


def test_command_errors_are_one_line(run, slide, monkeypatch):
    def unavailable(name, device):
        raise ModelUnavailable('LazySlide could not load conch_v1.5')
    monkeypatch.setattr(predict, 'LazySlideEncoder', unavailable)
    with pytest.raises(SystemExit, match='ixtli-predict: LazySlide could not load'):
        predict.main(['--wsi', slide.path, '--run', run, '--device', 'cpu'])
    with pytest.raises(SystemExit):
        predict.main(['--wsi', slide.path, '--run', run, '--tissue', 'otsu'])


def test_inputs_that_do_not_fit(run, slide):
    def call(**kwargs):
        options = dict(wsi=slide.path, run=run, encoder=colour_encoder, coords=slide.h5, device='cpu')
        return predict.predict_wsi(**{**options, **kwargs})
    with pytest.raises(predict.InputError, match='3 class names for a run of 2'):
        call(classes=['a', 'b', 'c'])
    with pytest.raises(predict.InputError, match='no checkpoint of fold 5; its folds: 0'):
        call(fold=5)
    with pytest.raises(predict.InputError, match='gives 8 features .* takes 16'):
        call(encoder=lambda images: torch.zeros(len(images), 8))
    with pytest.raises(predict.InputError, match='no slide'):
        call(wsi=slide.path + '.missing')
    with pytest.raises(predict.InputError, match='no run.yaml'):
        call(run=os.path.dirname(slide.path))


def test_ixtli_without_lazyslide(run, slide):
    """Without the extra, ixtli imports and classifies from a file of coordinates with an encoder
    given by the caller; what needs LazySlide says how to install it."""
    src = os.path.dirname(os.path.dirname(predict.__file__))
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([src, os.environ.get('PYTHONPATH', '')])}
    code = ("import sys; sys.modules['lazyslide'] = None; "
            "import ixtli.inference; from ixtli import predict; "
            f"predict.main(['--wsi', {slide.path!r}, '--run', {run!r}, '--device', 'cpu'])")
    done = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
    assert done.returncode == 1 and 'pip install "ixtli[lazyslide]"' in done.stderr
    assert 'Traceback' not in done.stderr


def test_example_script(slide, monkeypatch, tmp_path):
    """examples/infer_slide.py: the run by name under the output root, the classes of the cohort."""
    cohort = make_cohort(tmp_path / 'cohort')
    write_run(tmp_path / 'outputs' / 'synthetic' / 'ixtli_seed0')
    monkeypatch.setattr(predict, 'LazySlideEncoder', lambda name, device: colour_encoder)
    script = runpy.run_path(os.path.join(EXAMPLES, 'infer_slide.py'))
    result = script['main'](['--cohort', cohort, '--output-root', str(tmp_path / 'outputs'), '--run',
                             'ixtli_seed0', '--wsi', slide.path, '--coords', slide.h5, '--k', str(K),
                             '--check', slide.h5, '--device', 'cpu'])
    assert list(result.probabilities) == ['a', 'b'] and result.settings['seed'] == 0
    assert result.check['ok'] and len(slide.fake.reads) == K
