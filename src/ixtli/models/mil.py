"""Attention-MIL classifiers of a bag of tile features.

``AttentionMIL`` is the classifier of ixtli: attention-based MIL with gated attention
(Ilse et al., 2018), at the layer sizes of CLAM-SB (Lu et al., 2021). A tile feature x_i is
projected to h_i, the gated attention gives one logit a_i per tile, and the bag is the
attention-weighted mean of the h_i::

    h_i     = ReLU(W_h x_i)                                      [512]
    a_i     = w_a^T (tanh(V h_i) * sigmoid(U h_i))
    alpha_i = exp(a_i) w_i / sum_j exp(a_j) w_j
    logits  = W_c sum_i alpha_i h_i

The optional weights w restrict the attention to a selection: with a hard 0/1 mask the
bag is the softmax-weighted mean over the selected tiles only, and with relaxed weights it
is the pooling used in training.

``CLAMSB`` is the same network with CLAM's instance classifiers and instance loss, the
full-bag baseline.

Both classes load checkpoints written by the reference implementation of CLAM, whose
parameter names differ (:func:`from_clam_state_dict`).

Every classifier of the package (here and in ``ixtli.models.heads``) offers the same
interface, through which ixtli and the evaluation use it: ``attend(x)`` gives one attention
logit per tile (None for a model without tile attention) and the state the pooling needs;
``pool_with_aux(a, state, weights)`` gives the class logits of the bag restricted by the
weights and the extra outputs of the model's own loss; ``loss`` is that loss; ``subset`` keeps
the state of some tiles; ``classify_subsets`` gives class probabilities of subsets of tiles.

References
----------
Ilse, M., Tomczak, J., Welling, M. Attention-based deep multiple instance learning.
ICML 2018.
Lu, M. Y. et al. Data-efficient and weakly supervised computational pathology on
whole-slide images. Nature Biomedical Engineering 5, 555-570, 2021.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttention(nn.Module):
    """Gated attention of Ilse et al. (2018): ``n_out`` logits per instance, [N] when one."""

    def __init__(self, dim=512, hidden=256, dropout=0.0, n_out=1):
        super().__init__()
        def drop():
            return [nn.Dropout(dropout)] if dropout else []

        self.a = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), *drop())
        self.b = nn.Sequential(nn.Linear(dim, hidden), nn.Sigmoid(), *drop())
        self.c = nn.Linear(hidden, n_out)

    def forward(self, h):
        out = self.c(self.a(h) * self.b(h))
        return out.squeeze(-1) if out.shape[-1] == 1 else out


class MILHead(nn.Module):
    """The interface shared by the classifiers; the defaults are those of attention MIL."""

    has_attention = True

    def pool_with_aux(self, a, state, weights=None):
        return self.pool(a, state, weights), {}

    def loss(self, logits, aux, y):
        """The model's own training loss of one bag with label tensor ``y`` [1]."""
        return F.cross_entropy(logits, y)

    def probabilities(self, logits, aux):
        return torch.softmax(logits, dim=1)

    def subset(self, state, idx):
        return state[idx]

    @torch.no_grad()
    def classify_subsets(self, a, state, subsets, pool_scores=None):
        """Class probabilities [subsets, classes], each subset pooled on its own."""
        out = []
        for idx in subsets:
            idx = torch.as_tensor(np.asarray(idx), device=state_device(state))
            logits, aux = self.pool_with_aux(None if a is None else a[idx], self.subset(state, idx))
            out.append(self.probabilities(logits, aux)[0])
        return torch.stack(out).cpu().numpy()


def state_device(state):
    """Device of a pooling state, a tensor or a tuple of tensors."""
    return (state[0] if isinstance(state, tuple) else state).device


class AttentionMIL(MILHead):
    """Gated attention-MIL classifier.

    Parameters
    ----------
    in_dim : int
        Width of a tile feature.
    n_classes : int
    hidden : int
        Width of the projected features h.
    attention_hidden : int
        Width of the gated attention's hidden layer.
    dropout : float
        Dropout after the projection and inside the attention.
    """

    def __init__(self, in_dim, n_classes, hidden=512, attention_hidden=256, dropout=0.0):
        super().__init__()
        self.n_classes = n_classes
        self.project = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attention = GatedAttention(hidden, attention_hidden, dropout)
        self.classifier = nn.Linear(hidden, n_classes)

    def attend(self, x):
        """Attention logits [N] and projected features [N, hidden] of every tile."""
        h = self.project(x)
        return self.attention(h), h

    def pool(self, a, h, weights=None):
        """Class logits [1, n_classes] of the bag pooled with ``exp(a) * weights``.

        The product is formed in weight space so that the gradient is finite on the tiles
        whose weight is zero.
        """
        e = torch.exp(a - a.max())
        if weights is not None:
            e = e * weights
        alpha = e / e.sum().clamp_min(1e-12)
        return self.classifier(alpha.unsqueeze(0) @ h)

    def forward(self, x, weights=None, return_attention=False):
        """Class logits of a bag [N, in_dim]; with ``return_attention`` also the logits a."""
        a, h = self.attend(x)
        logits = self.pool(a, h, weights)
        return (logits, a) if return_attention else logits

    @torch.no_grad()
    def classify_subsets(self, a, h, subsets, pool_scores=None):
        """Class probabilities of subsets of tiles, pooled with ``pool_scores`` (default a)."""
        scores = a if pool_scores is None else pool_scores
        idx = torch.as_tensor(np.stack(subsets), device=h.device)          # [T, k]
        alpha = torch.softmax(scores[idx], dim=1)                           # [T, k]
        bags = torch.einsum('tk,tkd->td', alpha, h[idx])                    # [T, D]
        return torch.softmax(self.classifier(bags), dim=1).cpu().numpy()


class CLAMSB(AttentionMIL):
    """CLAM-SB: AttentionMIL with CLAM's instance-level clustering loss.

    For the class of the slide, the ``k_sample`` tiles of highest attention are labelled
    positive and the ``k_sample`` of lowest attention negative, and an instance classifier
    of that class is trained on them. With ``subtyping``, the tiles of highest attention
    are also labelled negative for every other class, and the loss is averaged over the
    classes. The bag loss and the instance loss are mixed with the bag weight at training
    time (``ixtli-train --clustering``).
    """

    def __init__(self, in_dim, n_classes, hidden=512, attention_hidden=256, dropout=0.25,
                 k_sample=8, subtyping=False, instance_loss=None):
        super().__init__(in_dim, n_classes, hidden, attention_hidden, dropout)
        self.instance_classifiers = nn.ModuleList([nn.Linear(hidden, 2) for _ in range(n_classes)])
        self.k_sample, self.subtyping = k_sample, subtyping
        self.instance_loss_fn = instance_loss or nn.CrossEntropyLoss()

    def instance_loss(self, a, h, label):
        """CLAM's instance loss of one bag with attention logits a [N] and features h."""
        k = min(self.k_sample, a.numel())
        top = torch.topk(a, k).indices
        bottom = torch.topk(-a, k).indices
        total = a.new_zeros(())
        for c, clf in enumerate(self.instance_classifiers):
            if c == int(label):
                x = torch.cat([h[top], h[bottom]])
                y = torch.cat([torch.ones(k), torch.zeros(k)]).long().to(a.device)
            elif self.subtyping:
                x, y = h[top], torch.zeros(k, dtype=torch.long, device=a.device)
            else:
                continue
            total = total + self.instance_loss_fn(clf(x), y)
        return total / self.n_classes if self.subtyping else total


_CLAM_PREFIXES = (
    ('attention_net.0.', 'project.0.'),
    ('attention_net.3.attention_a.', 'attention.a.'),
    ('attention_net.3.attention_b.', 'attention.b.'),
    ('attention_net.3.attention_c.', 'attention.c.'),
    ('classifiers.', 'classifier.'),
)


def from_clam_state_dict(state):
    """Rename the parameters of a reference-CLAM checkpoint to this module's names.

    Keys already in this module's layout are returned unchanged; a ``module.`` prefix left
    by ``DataParallel`` is removed.
    """
    out = {}
    for key, value in state.items():
        key = key.removeprefix('module.')
        for old, new in _CLAM_PREFIXES:
            if key.startswith(old):
                key = new + key[len(old):]
                break
        out[key] = value
    return out


def load_state(model, path):
    """Load a checkpoint in either layout into ``model``.

    Instance classifiers in the checkpoint are ignored by a model without them; every other
    parameter must match.
    """
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = from_clam_state_dict(state.get('state_dict', state))
    # Buffers of the instance loss (the labels of the smooth top-1 SVM) are not parameters.
    state = {k: v for k, v in state.items() if not k.startswith('instance_loss_fn.')}
    if not hasattr(model, 'instance_classifiers'):
        state = {k: v for k, v in state.items() if not k.startswith('instance_classifiers.')}
    model.load_state_dict(state)
    return model
