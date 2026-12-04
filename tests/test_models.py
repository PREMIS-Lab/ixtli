"""Selector networks, the MIL heads and baselines, checkpoint loading and feature bags."""
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from ixtli.data.slides import FeatureStore, tile_cells
from ixtli.models.heads import FULL_BAG, build_ixtli_head
from ixtli.models.mil import CLAMSB, AttentionMIL, MILHead, load_state
from ixtli.models.unet import build_unet

# Parameter names of the reference CLAM implementation, keyed by this package's names.
CLAM_NAMES = {'project.0.': 'attention_net.0.', 'attention.a.0.': 'attention_net.3.attention_a.0.',
              'attention.b.0.': 'attention_net.3.attention_b.0.',
              'attention.c.': 'attention_net.3.attention_c.', 'classifier.': 'classifiers.'}


def to_clam_names(state):
    out = {}
    for key, value in state.items():
        for new, old in CLAM_NAMES.items():
            if key.startswith(new):
                key = old + key[len(new):]
                break
        out[key] = value
    return out


def test_unet_output_sizes():
    x = torch.rand(1, 3, 64, 64)
    for arch in ('simple', 'resnet34'):
        unet = build_unet(arch, out_size=32, pretrained=False).eval()
        assert unet(x).shape == (1, 1, 32, 32)
        assert build_unet(arch, pretrained=False).eval()(x).shape == (1, 1, 64, 64)


def test_loads_reference_clam_checkpoints(tmp_path):
    torch.manual_seed(0)
    clam = CLAMSB(24, 3, subtyping=True).eval()
    path = tmp_path / 'clam.pt'
    torch.save(to_clam_names(clam.state_dict()), path)
    x = torch.randn(40, 24)
    for model in (CLAMSB(24, 3).eval(), AttentionMIL(24, 3).eval()):
        load_state(model, path)
        with torch.no_grad():
            assert torch.allclose(model(x), clam(x))


def test_instance_loss():
    torch.manual_seed(0)
    for subtyping in (False, True):
        clam = CLAMSB(24, 3, subtyping=subtyping)
        a, h = clam.attend(torch.randn(40, 24))
        loss = clam.instance_loss(a, h, 1)
        loss.backward()
        assert torch.isfinite(loss)
    a, h = clam.attend(torch.randn(3, 24))
    assert torch.isfinite(clam.instance_loss(a, h, 0))


def test_tile_cells():
    coords = np.array([[0, 0], [999, 499], [500, 250]])
    gx, gy = tile_cells(coords, (1000, 500), 10)
    assert gx.tolist() == [0, 9, 5] and gy.tolist() == [0, 9, 5]


def test_feature_store_keeps_float16_until_the_tensor(tmp_path):
    feats = np.random.default_rng(0).normal(size=(10, 4)).astype(np.float16)
    path = str(tmp_path / 'bag.h5')
    with h5py.File(path, 'w') as f:
        f['features'] = feats
    for local in (None, str(tmp_path / 'local')):
        store = FeatureStore(SimpleNamespace(feature_key='features'), local)
        store.copy_local([path], workers=1)
        assert store.read(path).dtype == np.float16
        x = store.tensor(path, 'cpu')
        assert x.dtype == torch.float32 and torch.equal(x, torch.from_numpy(feats).float())


@pytest.mark.parametrize('name', ['abmil', 'clam_mb', 'dsmil', 'acmil'])
def test_heads_restricted_to_a_selection_equal_the_head_on_it(name):
    torch.manual_seed(0)
    head = build_ixtli_head(16, 3, {'head': name}).eval()
    x = torch.randn(40, 16)
    idx = torch.tensor([1, 5, 7, 20, 33])
    w = torch.zeros(40)
    w[idx] = 1.0
    with torch.no_grad():
        a, state = head.attend(x)
        restricted, _ = head.pool_with_aux(a, state, w)
        sub_a, sub_state = head.attend(x[idx])
        alone, _ = head.pool_with_aux(sub_a, sub_state)
    assert torch.allclose(restricted, alone, atol=1e-5)
    probs = head.classify_subsets(a, state, [idx.numpy(), np.array([0, 2, 4, 6, 8])])
    assert probs.shape == (2, 3) and np.allclose(probs.sum(1), 1, atol=1e-5)
    assert np.allclose(probs[0], head.probabilities(alone, _)[0].numpy(), atol=1e-5)


@pytest.mark.parametrize('name', ['abmil', 'clam_mb', 'dsmil', 'acmil'])
def test_heads_train_through_zero_weights(name):
    torch.manual_seed(0)
    head = build_ixtli_head(16, 2, {'head': name}).train()
    x = torch.randn(30, 16)
    w = torch.zeros(30, requires_grad=True)
    with torch.no_grad():
        w[:12] = torch.rand(12)
    a, state = head.attend(x)
    logits, aux = head.pool_with_aux(a, state, w)
    head.loss(logits, aux, torch.tensor([1])).backward()
    assert torch.isfinite(w.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)


def test_batched_subsets_of_attention_mil_match_the_loop():
    torch.manual_seed(0)
    head = AttentionMIL(16, 2).eval()
    x = torch.randn(50, 16)
    subsets = [np.random.default_rng(i).choice(50, 8, replace=False) for i in range(4)]
    with torch.no_grad():
        a, h = head.attend(x)
    batched = head.classify_subsets(a, h, subsets)
    looped = MILHead.classify_subsets(head, a, h, subsets)
    assert np.allclose(batched, looped, atol=1e-6)


@pytest.mark.parametrize('name', ['transmil', 'dtfd_mil'])
def test_full_bag_models_on_any_bag_size(name):
    torch.manual_seed(0)
    model = FULL_BAG[name](16, 3).eval()
    assert not model.has_attention
    for n in (1, 2, 3, 4, 5, 17, 64):
        a, state = model.attend(torch.randn(n, 16))
        logits, aux = model.pool_with_aux(a, state)
        assert logits.shape == (1, 3)
    x = torch.randn(40, 16)
    a, state = model.attend(x)
    subsets = [np.arange(10), np.arange(4, 40)]
    first = model.classify_subsets(a, state, subsets)
    assert np.allclose(first, model.classify_subsets(a, state, subsets)), 'evaluation is deterministic'
    model.train()
    logits, aux = model.pool_with_aux(*model.attend(x))
    model.loss(logits, aux, torch.tensor([2])).backward()
