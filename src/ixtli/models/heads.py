"""MIL classifiers beside gated attention: CLAM-MB, DSMIL, ACMIL, TransMIL and DTFD-MIL.

Each follows the reference implementation of its paper on precomputed tile features and
offers the interface of :class:`ixtli.models.mil.MILHead`, so that ixtli can train it on the
tiles it selects and the evaluation can classify any subset of tiles with it.

Selection enters a model through the weights ``w`` of the tiles, as in ixtli's gated head:
every softmax over tiles becomes ``exp(A) * w`` normalised (:func:`restricted_softmax`), so
that tiles of weight zero are left out and the hard selection of k tiles equals the model on
those k tiles. A model with one logit per tile gives it as ``a``, the attention aligned with
the selector's scores and ranked by the post-hoc oracle; for the models with several
attention distributions (one per class or per branch), ``a`` is the log of their mean.
TransMIL and DTFD-MIL have no single attention over tiles; they are trained on whole bags
and evaluated on subsets, without weights.

=============  =================================================================================
model          reference
=============  =================================================================================
``clam_mb``    Lu et al. (2021): one attention branch and one bag classifier per class, and
               the instance loss of the slide's class
``dsmil``      Li et al. (2021): instance classifier, attention to the critical instance of each
               class, loss ``0.5 BCE(bag) + 0.5 BCE(max)``
``acmil``      Zhang et al. (2024): five gated branches with a diversity term and stochastic
               masking of each branch's top tiles in training
``transmil``   Shao et al. (2021): class token, two self-attention layers and the PPEG
               position encoding between them
``dtfd_mil``   Zhang et al. (2022): four random pseudo-bags, tier-1 gated attention per
               pseudo-bag, tier-2 attention over their features (AFS)
=============  =================================================================================

Notes
-----
TransMIL computes exact softmax attention (``torch.nn.functional.scaled_dot_product_attention``)
where the paper uses its Nystrom approximation with 256 landmarks; the value residual
convolution of the Nystrom layer is kept. DSMIL's probabilities are its per-class sigmoids
normalised to sum to one. DTFD-MIL draws its pseudo-bags at random in training and from a
fixed permutation in evaluation, so a subset is always classified the same way.

References
----------
Li, B., Li, Y., Eliceiri, K. W. Dual-stream multiple instance learning network for whole slide
image classification with self-supervised contrastive learning. CVPR 2021.
Lu, M. Y. et al. Data-efficient and weakly supervised computational pathology on whole-slide
images. Nature Biomedical Engineering 5, 555-570, 2021.
Shao, Z. et al. TransMIL: Transformer based correlated multiple instance learning for whole
slide image classification. NeurIPS 2021.
Zhang, H. et al. DTFD-MIL: Double-tier feature distillation multiple instance learning for
histopathology whole slide image classification. CVPR 2022.
Zhang, Y. et al. Attention-challenging multiple instance learning for whole slide image
classification. ECCV 2024.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ixtli.models.mil import CLAMSB, AttentionMIL, GatedAttention, MILHead


def restricted_softmax(logits, weights=None):
    """Softmax over the last axis of ``exp(logits) * weights``.

    The product is formed in weight space so that the gradient is finite on the tiles whose
    weight is zero.
    """
    e = torch.exp(logits - logits.max(dim=-1, keepdim=True).values)
    if weights is not None:
        e = e * weights
    return e / e.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def log_mean_attention(A):
    """Log of the mean of the softmax over tiles of each row of A [rows, N]: one logit per tile."""
    return torch.log(torch.softmax(A, dim=-1).mean(0).clamp_min(1e-30))


class CLAMMB(MILHead):
    """CLAM-MB: gated attention with one branch and one bag classifier per class.

    Parameters
    ----------
    in_dim, n_classes : int
    hidden, attention_hidden : int
        Widths of the projected features and of the attention's hidden layer.
    dropout : float
        Dropout after the projection and inside the attention, 0.25 in CLAM.
    k_sample : int
        Tiles of highest and of lowest attention per instance step.
    subtyping : bool
        Also label the top tiles of every other class's branch negative for that class.
    instance_loss : nn.Module, optional
        Loss of the instance classifiers, cross-entropy by default.
    """

    def __init__(self, in_dim, n_classes, hidden=512, attention_hidden=256, dropout=0.25,
                 k_sample=8, subtyping=False, instance_loss=None):
        super().__init__()
        self.n_classes = n_classes
        self.project = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attention = GatedAttention(hidden, attention_hidden, dropout, n_out=n_classes)
        self.bag_classifiers = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(n_classes)])
        self.instance_classifiers = nn.ModuleList([nn.Linear(hidden, 2) for _ in range(n_classes)])
        self.k_sample, self.subtyping = k_sample, subtyping
        self.instance_loss_fn = instance_loss or nn.CrossEntropyLoss()

    def attend(self, x):
        """Mean attention logits [N] and the state (A [classes, N], h [N, hidden])."""
        h = self.project(x)
        A = self.attention(h).reshape(h.shape[0], self.n_classes).T
        return log_mean_attention(A), (A, h)

    def pool(self, a, state, weights=None):
        A, h = state
        M = restricted_softmax(A, weights) @ h                             # [classes, hidden]
        return torch.cat([clf(M[c]) for c, clf in enumerate(self.bag_classifiers)]).unsqueeze(0)

    def subset(self, state, idx):
        A, h = state
        return A[:, idx], h[idx]

    def instance_loss(self, a, state, label):
        """CLAM's instance loss, each class read on its own attention branch."""
        A, h = state
        k = min(self.k_sample, h.shape[0])
        total = h.new_zeros(())
        for c, clf in enumerate(self.instance_classifiers):
            top = torch.topk(A[c], k).indices
            if c == int(label):
                bottom = torch.topk(-A[c], k).indices
                x = torch.cat([h[top], h[bottom]])
                y = torch.cat([torch.ones(k), torch.zeros(k)]).long().to(h.device)
            elif self.subtyping:
                x, y = h[top], torch.zeros(k, dtype=torch.long, device=h.device)
            else:
                continue
            total = total + self.instance_loss_fn(clf(x), y)
        return total / self.n_classes if self.subtyping else total


class DSMIL(MILHead):
    """DSMIL with the instance classifier of the reference code for precomputed features.

    The instance stream scores every tile per class; the tile of highest score of each class
    is its critical instance. The bag stream attends to every tile by the similarity of its
    query to the critical instance's, and a per-class 1-D convolution over the attended
    features gives the bag logits. Under selection weights, the critical instance is the
    highest of ``c + log w``.
    """

    def __init__(self, in_dim, n_classes, q_dim=128):
        super().__init__()
        self.n_classes = n_classes
        self.instance_classifier = nn.Linear(in_dim, n_classes)
        self.q = nn.Sequential(nn.Linear(in_dim, q_dim), nn.ReLU(), nn.Linear(q_dim, q_dim), nn.Tanh())
        self.fcc = nn.Conv1d(n_classes, n_classes, kernel_size=in_dim)

    def attend(self, x):
        """Mean attention logits [N] and the state (x, queries, instance scores)."""
        c = self.instance_classifier(x)                                     # [N, classes]
        Q = self.q(x)                                                       # [N, q]
        state = (x, Q, c)
        return log_mean_attention(self._scores(state, self._critical(c))), state

    @staticmethod
    def _critical(c, weights=None):
        score = c if weights is None else c + torch.log(weights.clamp_min(1e-12)).unsqueeze(1)
        return score.argmax(0)                                              # [classes]

    def _scores(self, state, m):
        x, Q, _ = state
        q_max = self.q(x[m])                                                # [classes, q]
        return (Q @ q_max.T).T / math.sqrt(Q.shape[1])                      # [classes, N]

    def pool_with_aux(self, a, state, weights=None):
        x, _, c = state
        m = self._critical(c, weights)
        alpha = restricted_softmax(self._scores(state, m), weights)        # [classes, N]
        B = alpha @ x                                                       # [classes, in_dim]
        logits = self.fcc(B.unsqueeze(0)).view(1, -1)
        max_logits = c[m, torch.arange(self.n_classes, device=c.device)].unsqueeze(0)
        return logits, {'max': max_logits}

    def loss(self, logits, aux, y):
        t = F.one_hot(y, self.n_classes).float()
        return (0.5 * F.binary_cross_entropy_with_logits(logits, t)
                + 0.5 * F.binary_cross_entropy_with_logits(aux['max'], t))

    def probabilities(self, logits, aux):
        p = torch.sigmoid(logits)
        return p / p.sum(dim=1, keepdim=True)

    def subset(self, state, idx):
        return tuple(t[idx] for t in state)


class ACMIL(MILHead):
    """ACMIL with gated attention: several branches, diversity term, top-tile masking.

    Each of ``n_token`` attention branches pools the tiles for its own classifier; the slide
    classifier pools with the mean of the branches' attention. In training, a ``mask_drop``
    fraction of each branch's ``n_masked_patch`` tiles of highest attention is masked out of
    its softmax (STKIM), and the loss is the cross-entropy of the slide and of every branch
    plus the mean pairwise cosine similarity of the branches' attention.
    """

    def __init__(self, in_dim, n_classes, hidden=512, attention_hidden=128, n_token=5,
                 n_masked_patch=10, mask_drop=0.6):
        super().__init__()
        self.n_token, self.n_masked_patch, self.mask_drop = n_token, n_masked_patch, mask_drop
        self.project = nn.Sequential(nn.Linear(in_dim, hidden, bias=False), nn.ReLU())
        self.attention = GatedAttention(hidden, attention_hidden, n_out=n_token)
        self.branch_classifiers = nn.ModuleList([nn.Linear(hidden, n_classes) for _ in range(n_token)])
        self.slide_classifier = nn.Linear(hidden, n_classes)

    def attend(self, x):
        """Mean attention logits [N] and the state (A [branches, N], h [N, hidden])."""
        h = self.project(x)
        A = self.attention(h).reshape(h.shape[0], self.n_token).T
        return log_mean_attention(A), (A, h)

    def _mask(self, A, weights):
        n = min(self.n_masked_patch, A.shape[1])
        drop = int(n * self.mask_drop)
        if drop == 0:
            return A
        rank = A if weights is None else A + torch.log(weights.clamp_min(1e-12))
        top = torch.topk(rank.detach(), n, dim=1).indices                   # [branches, n]
        pick = torch.argsort(torch.rand(top.shape, device=A.device), dim=1)[:, :drop]
        masked = torch.zeros_like(A, dtype=torch.bool)
        masked.scatter_(1, torch.gather(top, 1, pick), True)
        return A.masked_fill(masked, -1e9)

    def pool_with_aux(self, a, state, weights=None):
        A, h = state
        if self.training and self.n_masked_patch > 0:
            A = self._mask(A, weights)
        alpha = restricted_softmax(A, weights)                              # [branches, N]
        feats = alpha @ h                                                   # [branches, hidden]
        branches = torch.stack([clf(feats[t]) for t, clf in enumerate(self.branch_classifiers)])
        logits = self.slide_classifier(alpha.mean(0, keepdim=True) @ h)
        return logits, {'branches': branches, 'attention': alpha}

    def loss(self, logits, aux, y):
        loss = F.cross_entropy(logits, y)
        if self.n_token > 1:
            loss = loss + F.cross_entropy(aux['branches'], y.repeat(self.n_token))
            alpha, pairs = aux['attention'], self.n_token * (self.n_token - 1) / 2
            for i in range(self.n_token):
                for j in range(i + 1, self.n_token):
                    loss = loss + F.cosine_similarity(alpha[i], alpha[j], dim=-1) / pairs
        return loss

    def subset(self, state, idx):
        A, h = state
        return A[:, idx], h[idx]


class _FullBagHead(MILHead):
    """A model that reads the features of the tiles themselves; it takes no weights."""

    has_attention = False

    def attend(self, x):
        return None, x

    def pool_with_aux(self, a, state, weights=None):
        if weights is not None:
            raise ValueError(f'{type(self).__name__} does not take selection weights')
        return self.forward(state), {}

    def pool(self, a, state, weights=None):
        return self.pool_with_aux(a, state, weights)[0]


class _SelfAttention(nn.Module):
    """TransMIL's self-attention layer with exact attention and the value residual convolution."""

    def __init__(self, dim=512, heads=8, dropout=0.1, residual_kernel=33):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.res_conv = nn.Conv2d(heads, heads, (residual_kernel, 1),
                                  padding=(residual_kernel // 2, 0), groups=heads, bias=False)

    def forward(self, x):                                                   # [1, n, dim]
        b, n, d = x.shape
        q, k, v = (t.view(b, n, self.heads, d // self.heads).transpose(1, 2)
                   for t in self.qkv(self.norm(x)).chunk(3, dim=-1))        # [1, heads, n, dh]
        o = F.scaled_dot_product_attention(q, k, v) + self.res_conv(v)
        return x + self.out(o.transpose(1, 2).reshape(b, n, d))


class _PPEG(nn.Module):
    """Pyramid position encoding: depthwise 7, 5 and 3 convolutions on the square of tokens."""

    def __init__(self, dim=512):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, side):
        b, _, d = x.shape
        cls, feat = x[:, :1], x[:, 1:]
        f = feat.transpose(1, 2).reshape(b, d, side, side)
        f = self.proj(f) + f + self.proj1(f) + self.proj2(f)
        return torch.cat([cls, f.flatten(2).transpose(1, 2)], dim=1)


class TransMIL(_FullBagHead):
    """TransMIL: tokens padded to a square, class token, attention, PPEG, attention."""

    def __init__(self, in_dim, n_classes, dim=512, heads=8):
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU())
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.layer1 = _SelfAttention(dim, heads)
        self.pos_layer = _PPEG(dim)
        self.layer2 = _SelfAttention(dim, heads)
        self.norm = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, n_classes)

    def forward(self, x):                                                   # [N, in_dim]
        h = self.fc1(x).unsqueeze(0)
        n = h.shape[1]
        side = math.ceil(math.sqrt(n))
        h = torch.cat([h, h[:, :side * side - n]], dim=1)
        h = torch.cat([self.cls_token, h], dim=1)
        h = self.layer2(self.pos_layer(self.layer1(h), side))
        return self.fc2(self.norm(h)[:, 0])


class _AttentionClassifier(nn.Module):
    """Gated attention over instances followed by a linear classifier (DTFD-MIL's tiers)."""

    def __init__(self, dim, hidden, n_classes):
        super().__init__()
        self.attention = GatedAttention(dim, hidden)
        self.classifier = nn.Linear(dim, n_classes)

    def pooled(self, h):
        return torch.softmax(self.attention(h), dim=0) @ h

    def forward(self, h):
        return self.classifier(self.pooled(h)).unsqueeze(0)


class DTFDMIL(_FullBagHead):
    """DTFD-MIL with the AFS distillation.

    The tiles are split into ``groups`` pseudo-bags. Tier 1 pools each pseudo-bag with gated
    attention and classifies it with the slide's label; tier 2 pools the pseudo-bags'
    features with gated attention and classifies the slide. The loss is the sum of the mean
    tier-1 cross-entropy and the tier-2 cross-entropy.
    """

    def __init__(self, in_dim, n_classes, hidden=512, attention_hidden=128, groups=4):
        super().__init__()
        self.groups = groups
        self.reduce = nn.Sequential(nn.Linear(in_dim, hidden, bias=False), nn.ReLU())
        self.tier1 = _AttentionClassifier(hidden, attention_hidden, n_classes)
        self.tier2 = _AttentionClassifier(hidden, attention_hidden, n_classes)

    def pool_with_aux(self, a, state, weights=None):
        if weights is not None:
            raise ValueError('DTFDMIL does not take selection weights')
        h = self.reduce(state)
        n = h.shape[0]
        if self.training:
            order = torch.randperm(n, device=h.device)
        else:
            gen = torch.Generator().manual_seed(0)
            order = torch.randperm(n, generator=gen).to(h.device)
        chunks = [c for c in torch.tensor_split(order, min(self.groups, n)) if c.numel()]
        pooled = torch.stack([self.tier1.pooled(h[c]) for c in chunks])    # [groups, hidden]
        return self.tier2(pooled), {'tier1': self.tier1.classifier(pooled)}

    def loss(self, logits, aux, y):
        return (F.cross_entropy(aux['tier1'], y.repeat(aux['tier1'].shape[0]))
                + F.cross_entropy(logits, y))


# Models trained on every tile, by the name recorded in run.yaml.
FULL_BAG = {'dsmil': DSMIL, 'acmil': ACMIL, 'transmil': TransMIL, 'dtfd_mil': DTFDMIL}
# Heads that ixtli can train on its selection (``ixtli-train --head``).
IXTLI_HEADS = ('abmil', 'clam_mb', 'dsmil', 'acmil')


def build_ixtli_head(in_dim, n_classes, settings):
    """The head of an ixtli run from its settings (``head``, ``clustering``, ``dropout``).

    ``abmil`` is :class:`AttentionMIL`, or :class:`CLAMSB` when the instance loss is used.
    """
    head = settings.get('head', 'abmil')
    dropout = settings.get('dropout', 0.0)
    subtyping = bool(settings.get('subtyping', False))
    if head == 'abmil':
        if settings.get('clustering', 0.0):
            return CLAMSB(in_dim, n_classes, dropout=dropout, subtyping=subtyping)
        return AttentionMIL(in_dim, n_classes, dropout=dropout)
    if head == 'clam_mb':
        return CLAMMB(in_dim, n_classes, dropout=dropout, subtyping=subtyping)
    if head in ('dsmil', 'acmil'):
        return FULL_BAG[head](in_dim, n_classes)
    raise ValueError(f'unknown head {head!r}; choose from {IXTLI_HEADS}')
