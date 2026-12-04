"""Selection of k tiles from their scores: Gumbel top-k and its relaxation.

Adding i.i.d. Gumbel noise to the scores s and taking the top k draws k tiles without
replacement with probability proportional to softmax(s / T) (Kool et al., 2019), where T
is the sampling temperature. This is the inference rule of ixtli
(:func:`sample_without_replacement`).

In training, the same draw is relaxed. Selecting k of N tiles is the entropic optimal
transport problem between the N tiles and two bins of mass k and N - k, the soft top-k of
Xie et al. (2020). With unit row sums the Sinkhorn iterations reduce to one scalar dual
variable mu, and the solution is::

    w_i = sigmoid((s~_i + mu) / tau),   sum_i w_i = k,   s~ = s / T + Gumbel

where tau is the entropic regularisation, in units of the scores. :func:`soft_topk` finds
mu by bisection and recovers its gradient with one Newton step (implicit function theorem);
:func:`sinkhorn_topk` runs the Sinkhorn iterations and gives the same w.

Notation
--------
::

    s     selector scores of the tiles                      [N]   differentiable
    s~    s / T + Gumbel, one draw                          [N]
    m     one-hot of the top k of s~                        [N]   the hard selection
    w     soft_topk(s~, k, tau), relaxation of the draw     [N]   sum(w) = k

:func:`gumbel_topk` returns w in training (``mode='soft'``), m in validation and inference
(``mode='hard'``), and ``m + w - stopgrad(w)`` for the straight-through variant
(``mode='st'``), whose forward is the hard selection and whose gradient is that of w. The
weights multiply the attention of the classifier in weight space
(``ixtli.models.mil.AttentionMIL.pool``); with m the pooled bag equals the softmax over the
selected tiles alone.

References
----------
Kool, W., van Hoof, H., Welling, M. Stochastic beams and where to find them: the
Gumbel-top-k trick for sampling sequences without replacement. ICML 2019.
Xie, Y. et al. Differentiable top-k operator with optimal transport. NeurIPS 2020.
"""
import numpy as np
import torch

MODES = ('soft', 'st', 'hard')
IMPLS = ('closed', 'sinkhorn')


def soft_topk(s, k, tau=1.0, iters=50):
    """Relaxed indicator of the top k: w in [0, 1]^N with sum(w) = k, differentiable in s.

    Parameters
    ----------
    s : Tensor [N]
    k : int, 0 < k < N
    tau : float
        Entropic regularisation.
    iters : int
        Bisection steps for the dual variable.
    """
    with torch.no_grad():
        lo = (-s.max() - 10.0 * tau).detach()
        hi = (-s.min() + 10.0 * tau).detach()
        for _ in range(iters):
            mid = (lo + hi) / 2
            if torch.sigmoid((s + mid) / tau).sum() < k:
                lo = mid
            else:
                hi = mid
        mu = ((lo + hi) / 2).detach()
    w = torch.sigmoid((s + mu) / tau)
    # One Newton step on sum(w) = k. At the root the correction is zero in value, and it
    # carries the dependence of mu on s into the gradient.
    mu = mu - (w.sum() - k) / ((w * (1 - w)).sum() / tau).clamp_min(1e-8)
    return torch.sigmoid((s + mu) / tau)


def sinkhorn_topk(s, k, tau=1.0, iters=None):
    """The same relaxation by Sinkhorn iterations in log space.

    The transport plan is N x 2: every tile is assigned in full (row sums 1), the first
    column receives k units and the second N - k. The utility of the first column is s and
    of the second zero. Convergence slows as tau decreases, so the default number of
    iterations grows as 1/tau.
    """
    if iters is None:
        iters = max(200, int(30.0 / max(float(tau), 1e-6)))
    n = s.numel()
    log_k = torch.stack([s / tau, torch.zeros_like(s)], dim=1)
    log_b = torch.log(torch.tensor([float(k), float(n - k)], device=s.device,
                                   dtype=s.dtype).clamp_min(1e-12))
    f = torch.zeros(n, device=s.device, dtype=s.dtype)
    g = torch.zeros(2, device=s.device, dtype=s.dtype)
    for _ in range(iters):
        f = -torch.logsumexp(log_k + g.unsqueeze(0), dim=1)
        g = log_b - torch.logsumexp(log_k + f.unsqueeze(1), dim=0)
    return torch.exp(log_k + f.unsqueeze(1) + g.unsqueeze(0))[:, 0]


def gumbel_topk(s, k, tau, generator=None, mode='soft', impl='closed', temperature=1.0,
                noise=True):
    """One Gumbel top-k draw of k tiles, returned as selection weights.

    Parameters
    ----------
    s : Tensor [N]
        Scores.
    k : int
        Tiles to select; ``k >= N`` selects every tile with weight 1.
    tau : float
        Relaxation temperature (``mode`` ``soft`` or ``st``).
    generator : torch.Generator, optional
        Source of the Gumbel noise.
    mode : {'soft', 'st', 'hard'}
        What is returned: the relaxed weights w, the straight-through weights, or the hard
        selection m.
    impl : {'closed', 'sinkhorn'}
        :func:`soft_topk` or :func:`sinkhorn_topk`.
    temperature : float
        Sampling temperature T; the draw is proportional to softmax(s / T).
    noise : bool
        Add the Gumbel noise. Without it the selection is the top k of s, and the relaxed
        weights are the soft top-k of s / T.

    Returns
    -------
    weights : Tensor [N]
    idx : Tensor [k]
        Indices of the hard selection.
    """
    n = s.numel()
    if k >= n:
        return torch.ones_like(s), torch.arange(n, device=s.device)
    s = s / temperature
    if noise:
        # The uniform is clamped, not its logarithm, so that neither logarithm is infinite.
        u = torch.rand(s.shape, device=s.device, generator=generator).clamp(1e-12, 1 - 1e-12)
        s_t = s - torch.log(-torch.log(u))
    else:
        s_t = s
    idx = torch.topk(s_t, int(k)).indices
    m = torch.zeros_like(s_t)
    m[idx] = 1.0
    if mode == 'hard':
        return m, idx
    w = sinkhorn_topk(s_t, int(k), tau) if impl == 'sinkhorn' else soft_topk(s_t, int(k), tau)
    return (w if mode == 'soft' else m + w - w.detach()), idx


def sample_without_replacement(log_w, k, rng, temperature=1.0):
    """k distinct indices drawn with probability proportional to exp(log_w / T).

    Gumbel top-k in NumPy: the inference draw of :func:`gumbel_topk`, exact and O(N).

    Parameters
    ----------
    log_w : array [N]
        Log-weights, e.g. the selector scores or the attention logits.
    k : int
    rng : numpy.random.Generator
    temperature : float

    Returns
    -------
    ndarray of int [min(k, N)]
    """
    lw = np.asarray(log_w, dtype=np.float64) / float(temperature)
    k = min(int(k), lw.shape[0])
    keys = lw + rng.gumbel(size=lw.shape[0])
    return np.argpartition(keys, -k)[-k:]
