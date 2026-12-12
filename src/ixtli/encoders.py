"""Patch encoders: tile images to the features an ixtli run is trained on.

An encoder reproduces the feature step of the paper's preprocessing (TRIDENT's): the same
network with the same weights, from the Hugging Face Hub, the same preparation of the tiles
and, on a GPU, the same precision. Features from :func:`load_encoder` can then be mixed with
those of the paper's feature files: the tiles of a slide encoded here and there agree to a
cosine similarity of about 1 (``ixtli-predict --check`` measures it on a slide).

==============  ======  ==========================================================  =========
name            dim     network and preparation                                     license
==============  ======  ==========================================================  =========
``conch_v15``   768     CONCH v1.5 (MahmoodLab/conchv1_5): ViT-L/16 at 448 px and   CC BY-NC-ND
                        its attentional pooler; tiles resized to 448 px, ImageNet   4.0, gated
                        normalization; float16 on a GPU. The paper's features.
``hoptimus0``   1536    H-optimus-0 (bioptimus/H-optimus-0): ViT-g/14 with 4        Apache 2.0,
                        registers, class token; tiles resized to 224 px, its own    gated
                        normalization; float16 on a GPU.
==============  ======  ==========================================================  =========

The weights are not part of ixtli: they are downloaded from the Hub on first use, under the
license of each model, and kept in the Hub's cache (``HF_HOME``). Both models are gated:
request access on their pages, then log in (``hf auth login``) or set ``HF_TOKEN``. A local
copy of the weights file is taken with ``weights=``.

Usage::

    from ixtli.encoders import load_encoder

    encoder = load_encoder('conch_v15', device='cuda')
    features = encoder(images)          # list of PIL RGB tiles -> float32 tensor [N, 768]

    # the two halves, to prepare the tiles in DataLoader workers
    batch = torch.stack([encoder.transform(img) for img in images])
    features = encoder.forward(batch)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HOPTIMUS_MEAN, HOPTIMUS_STD = (0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)


class Encoder:
    """A patch encoder: ``encoder(images)`` gives the features of a list of PIL RGB tiles.

    Attributes
    ----------
    name : str
    dim : int
        Width of the features.
    model : torch.nn.Module
        The network, in evaluation mode, on ``device``.
    transform : callable
        One PIL RGB tile to the network's input tensor [3, H, W].
    precision : torch.dtype
        Of the forward pass on a GPU (autocast); the CPU runs in float32.
    device : torch.device
    """

    def __init__(self, name, model, transform, dim, precision=torch.float16, device='cpu'):
        self.name, self.dim, self.transform = name, dim, transform
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.precision = precision if self.device.type == 'cuda' else torch.float32
        self.__name__ = name

    @torch.inference_mode()
    def forward(self, batch):
        """Features of a batch of prepared tiles [B, 3, H, W]: a float32 tensor [B, dim]."""
        batch = batch.to(self.device, non_blocking=True)
        with torch.autocast(self.device.type, dtype=self.precision,
                            enabled=self.precision != torch.float32):
            return self.model(batch).float()

    def __call__(self, images):
        return self.forward(torch.stack([self.transform(img) for img in images]))

    def __repr__(self):
        return f'Encoder({self.name!r}, dim={self.dim}, device={self.device}, precision={self.precision})'


class MissingDependency(ImportError):
    """A package an encoder needs (timm, huggingface_hub) is not installed."""


class WeightsUnavailable(RuntimeError):
    """The weights of a model could not be downloaded from the Hugging Face Hub."""


def _import(name):
    try:
        return __import__(name)
    except ModuleNotFoundError as e:
        raise MissingDependency(f'the encoders need {name}: pip install {name.replace("_", "-")}') from e


def hub_file(repo, filename, weights=None):
    """``weights`` if given, else ``filename`` of the Hub repository ``repo``, downloaded once
    into the Hub's cache."""
    if weights is not None:
        return weights
    hub = _import('huggingface_hub')
    try:
        return hub.hf_hub_download(repo, filename)
    except Exception as e:      # gated, offline, no token: the Hub's own message says which
        raise WeightsUnavailable(f'could not download {filename} of {repo} from the Hugging Face Hub '
                           f'({type(e).__name__}: {e}). The model is gated: request access on '
                           f'https://huggingface.co/{repo}, then log in with `hf auth login` or set '
                           f'HF_TOKEN; or give a local copy of the file with weights=') from e


# --- CONCH v1.5 -----------------------------------------------------------------------------

class AttentionalPooler(nn.Module):
    """Cross-attention of learned queries over the trunk's tokens (CoCa's attentional pooler,
    with which CONCH v1.5 pools its ViT-L tokens into one 768-d embedding). The parameter names
    are those of the released weights."""

    def __init__(self, d_model=768, context_dim=1024, n_head=8, n_queries=1):
        super().__init__()
        self.heads = n_head
        self.query = nn.Parameter(torch.zeros(n_queries, d_model))
        self.ln_k = nn.LayerNorm(context_dim)
        self.ln_q = nn.LayerNorm(d_model)
        self.to_q = nn.Linear(d_model, d_model, bias=False)
        self.to_kv = nn.Linear(context_dim, 2 * d_model, bias=False)
        self.to_out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        """Tokens [B, T, context_dim] to the queries' outputs [B, n_queries, d_model]."""
        q = self.to_q(self.ln_q(self.query)).expand(x.shape[0], -1, -1)
        k, v = self.to_kv(self.ln_k(x)).chunk(2, dim=-1)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, k, v))
        q = q * q.shape[-1] ** -0.5
        logits = q @ k.transpose(-2, -1)
        attn = (logits - logits.amax(dim=-1, keepdim=True)).softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).flatten(2)
        return self.to_out(out)


class ConchV15(nn.Module):
    """CONCH v1.5's image tower: a ViT-L/16 trunk, its attentional pooler and a final layer
    norm, from a 448 px tile to a 768-d embedding."""

    def __init__(self, img_size=448):
        super().__init__()
        timm = _import('timm')
        self.trunk = timm.models.vision_transformer.VisionTransformer(
            img_size=img_size, patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4,
            qkv_bias=True, init_values=1.0, num_classes=0, global_pool='token', weight_init='skip')
        self.attn_pool_contrast = AttentionalPooler(d_model=768, context_dim=1024, n_head=8, n_queries=1)
        self.ln_contrast = nn.LayerNorm(768)

    def forward(self, x):
        tokens = self.trunk.forward_features(x)
        return self.ln_contrast(self.attn_pool_contrast(tokens)[:, 0])


def conch_pos_embed(pos_embed, img_size=448, patch_size=16, base_size=224):
    """The position embedding CONCH v1.5 adds at ``img_size``, as its released inference code
    makes it: the stored embedding is resampled to the grid of ``base_size`` (bilinear, when it
    differs), then interpolated to the grid of ``img_size`` with DINO's bicubic interpolation
    (scale factor ``(n + 0.1) / m``). The class token's embedding is kept.

    Parameters
    ----------
    pos_embed : torch.Tensor, shape (1, 1 + m*m, dim)

    Returns
    -------
    torch.Tensor, shape (1, 1 + n*n, dim), n = img_size // patch_size
    """
    cls, grid = pos_embed[:, :1], pos_embed[:, 1:].float()
    dim = grid.shape[-1]
    m, base = math.isqrt(grid.shape[1]), base_size // patch_size
    grid = grid.reshape(1, m, m, dim).permute(0, 3, 1, 2)
    if m != base:
        grid = F.interpolate(grid, size=(base, base), mode='bilinear', align_corners=False,
                             antialias=False)
    n = img_size // patch_size
    if n != base:
        scale = (n + 0.1) / base
        grid = F.interpolate(grid, scale_factor=(scale, scale), mode='bicubic')
    grid = grid.permute(0, 2, 3, 1).reshape(1, n * n, dim)
    return torch.cat([cls.float(), grid], dim=1).to(pos_embed.dtype)


def build_conch_v15(weights=None):
    """CONCH v1.5 with its weights, ``pytorch_model_vision.bin`` of MahmoodLab/conchv1_5 (or a
    local copy), and its preparation of a tile."""
    model = ConchV15()
    state = torch.load(hub_file('MahmoodLab/conchv1_5', 'pytorch_model_vision.bin', weights),
                       map_location='cpu', weights_only=True)
    state['trunk.pos_embed'] = conch_pos_embed(state['trunk.pos_embed'])
    model.load_state_dict(state, strict=True)
    transform = transforms.Compose([
        transforms.Resize(448, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(448),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return model, transform, 768


# --- H-optimus-0 ----------------------------------------------------------------------------

def build_hoptimus0(weights=None):
    """H-optimus-0 with its weights, from bioptimus/H-optimus-0 (or a local copy of its
    ``pytorch_model.bin``), and its preparation of a tile."""
    timm = _import('timm')
    kwargs = dict(num_classes=0, img_size=224, global_pool='token', init_values=1e-5,
                  dynamic_img_size=False)
    if weights is None:
        _import('huggingface_hub')
        try:
            model = timm.create_model('hf-hub:bioptimus/H-optimus-0', pretrained=True, **kwargs)
        except Exception as e:
            hub_file('bioptimus/H-optimus-0', 'pytorch_model.bin')   # its error says what to do
            raise e
    else:
        model = timm.create_model('vit_giant_patch14_reg4_dinov2', pretrained=False, **kwargs)
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(HOPTIMUS_MEAN, HOPTIMUS_STD),
    ])
    return model, transform, 1536


ENCODERS = {'conch_v15': build_conch_v15, 'hoptimus0': build_hoptimus0}
DEFAULT_ENCODER = 'conch_v15'


def load_encoder(name=DEFAULT_ENCODER, device='cpu', weights=None, precision=torch.float16):
    """A patch encoder by name (:data:`ENCODERS`), its weights from the Hugging Face Hub.

    Parameters
    ----------
    name : str
        ``conch_v15`` (the paper's features) or ``hoptimus0``.
    device : str
    weights : str or None
        A local copy of the weights file, in place of the Hub's.
    precision : torch.dtype
        Of the forward pass on a GPU; float16 reproduces the paper's features.

    Returns
    -------
    Encoder
    """
    if name not in ENCODERS:
        raise ValueError(f'unknown encoder {name!r}; the encoders: {", ".join(ENCODERS)}')
    model, transform, dim = ENCODERS[name](weights)
    return Encoder(name, model, transform, dim, precision, device)
