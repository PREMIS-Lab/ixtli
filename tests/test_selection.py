"""The selection operator: relaxation, equivalence with hard indexing, gradients, sampling."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ixtli.models.mil import AttentionMIL
from ixtli.selection import gumbel_topk, sample_without_replacement, sinkhorn_topk, soft_topk


def test_soft_topk_sums_to_k():
    s = torch.randn(500, dtype=torch.float64)
    for tau in (1.0, 0.3, 0.03):
        w = soft_topk(s, 64, tau)
        assert abs(float(w.sum()) - 64) < 1e-6
        assert float(w.min()) >= 0 and float(w.max()) <= 1


@pytest.mark.parametrize('tau', [1.0, 0.3, 0.1, 0.03])
def test_closed_form_is_the_sinkhorn_solution(tau):
    s = torch.randn(900, dtype=torch.float64)
    assert float((soft_topk(s, 64, tau) - sinkhorn_topk(s, 64, tau)).abs().max()) < 1e-9


def test_matches_xie_et_al_2020():
    """soft_topk is the transport plan of Algorithm 1 of Xie et al. (2020), value and gradient.

    Their problem: sources x with mass 1/n, two targets {0, 1} with masses (n-k)/n and k/n,
    squared cost, entropic regularisation eps, generic Sinkhorn; the indicator is
    n * Gamma[:, 1]. Only the difference of the cost columns matters, 2x - 1, so the plan is
    soft_topk(2x - 1, k, eps).
    """
    n, k, eps = 500, 64, 0.3
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, generator=g, dtype=torch.float64) * 2.1
    y = torch.tensor([0.0, 1.0], dtype=torch.float64)
    mu = torch.full((n,), 1.0 / n, dtype=torch.float64)
    nu = torch.tensor([(n - k) / n, k / n], dtype=torch.float64)

    def xie(xv, iters=3000):
        kern = torch.exp(-((xv[:, None] - y[None, :]) ** 2) / eps)
        a, b = torch.ones(n, dtype=torch.float64), torch.ones(2, dtype=torch.float64)
        for _ in range(iters):
            a = mu / (kern @ b)
            b = nu / (kern.t() @ a)
        return n * (a[:, None] * kern * b[None, :])[:, 1]

    with torch.no_grad():
        assert float((xie(x) - soft_topk(2 * x - 1, k, eps)).abs().max()) < 1e-9
    v = torch.randn(n, generator=g, dtype=torch.float64)
    xa = x.clone().requires_grad_(True)
    (xie(xa) * v).sum().backward()
    xb = x.clone().requires_grad_(True)
    (soft_topk(2 * xb - 1, k, eps) * v).sum().backward()
    assert float((xa.grad - xb.grad).abs().max()) < 1e-9


def test_hard_selection_pools_like_indexing():
    """With the hard mask, pooling the whole bag equals classifying the selected tiles."""
    torch.manual_seed(0)
    head = AttentionMIL(32, 2).eval()
    for _ in range(5):
        x, s = torch.randn(300, 32), torch.randn(300)
        m, idx = gumbel_topk(s, 16, 1.0, mode='hard')
        with torch.no_grad():
            assert torch.allclose(head(x, m), head(x[idx]), atol=1e-5)


@pytest.mark.parametrize('mode', ['soft', 'st'])
def test_gradient_reaches_unselected_tiles(mode):
    torch.manual_seed(0)
    head = AttentionMIL(32, 2)
    x = torch.randn(300, 32)
    s = torch.randn(300, requires_grad=True)
    w, idx = gumbel_topk(s, 16, 1.0, mode=mode)
    F.cross_entropy(head(x, w), torch.tensor([1])).backward()
    unselected = torch.ones(300, dtype=torch.bool)
    unselected[idx] = False
    assert torch.isfinite(s.grad).all()
    assert (s.grad[unselected] != 0).any()


def test_hard_mode_and_whole_bag():
    s = torch.randn(100)
    m, idx = gumbel_topk(s, 10, 0.3, mode='hard')
    assert set(m.unique().tolist()) <= {0.0, 1.0} and int(m.sum()) == 10 and len(idx) == 10
    w, idx = gumbel_topk(s, 100, 0.3, mode='soft')
    assert torch.equal(w, torch.ones_like(s)) and len(idx) == 100


def test_without_noise_the_selection_is_the_top_k():
    s = torch.randn(200)
    m, idx = gumbel_topk(s, 12, 0.3, mode='hard', noise=False)
    assert set(idx.tolist()) == set(torch.topk(s, 12).indices.tolist())
    w, _ = gumbel_topk(s, 12, 0.3, mode='soft', temperature=0.5, noise=False)
    assert torch.allclose(w, soft_topk(s / 0.5, 12, 0.3))


def test_sampling_is_without_replacement_and_follows_the_weights():
    rng = np.random.default_rng(0)
    log_w = np.zeros(50)
    log_w[:5] = 5.0
    counts = np.zeros(50)
    for _ in range(2000):
        idx = sample_without_replacement(log_w, 5, rng)
        assert len(set(idx.tolist())) == 5
        counts[idx] += 1
    assert counts[:5].mean() > 10 * counts[5:].mean()
    assert len(sample_without_replacement(np.zeros(3), 10, rng)) == 3
