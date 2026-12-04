"""Train ixtli: a thumbnail tile selector and an attention-MIL classifier, in one stage.

ixtli classifies a whole-slide image from a small number of tiles chosen on the slide's
thumbnail. A U-Net scores every tile from the thumbnail, a Gumbel top-k turns the scores
into a selection, and a gated attention-MIL head classifies the selected tiles. Both
networks are trained together from the classification loss.

Model
-----
::

    thumbnail  --U-Net-->  s          one score per tile, read at the tile's grid cell
    s + Gumbel --top-k-->  w          relaxed membership in the selected set, sum(w) = k
    features   --head-->   a, h       attention logits and projected features
    alpha_i    = exp(a_i) w_i / sum_j exp(a_j) w_j
    logits     = W_c sum_i alpha_i h_i

The U-Net has a ResNet-34 encoder initialised from ImageNet and a random decoder; a
1024 x 1024 thumbnail gives a 336 x 336 score map (``ixtli.models.unet``). The top-k is the
entropic optimal-transport relaxation of Xie et al. (2020) applied to Gumbel-perturbed
scores (``ixtli.selection``). The head is ``ixtli.models.mil.AttentionMIL`` from random
weights.

Training step
-------------
Each training slide is scored once and classified at three budgets, following the
sandwich rule of Yu and Huang (2019): ``k_min`` tiles, a budget drawn log-uniformly on
``[k_min, k_max]``, and the whole bag, where every weight is 1. Each budget draws its own
Gumbel noise. The loss is the mean of the three cross-entropies plus an attention alignment
term, the cross-entropy between the detached attention distribution of the whole bag and
the distribution of the scores::

    L_align = - sum_i softmax(a_full)_i log softmax(s)_i
    loss    = mean_b CE(logits_b, y) + lambda * L_align

With a_full detached, L_align equals KL(softmax(a_full) || softmax(s)) up to a constant; it
has the form of the top-one ListNet loss (Cao et al., 2007). The attention logits come before
the selection weights, so they are the same in every branch; the target is taken from the
whole-bag branch when there is one and otherwise from the last branch, so that the alignment
also applies with ``--budgets drawn``, ``--budgets fixed`` or ``--top max``.

With ``--clustering mu`` the head is CLAM-SB (``ixtli.models.mil.CLAMSB``) and CLAM's
instance loss of the whole-bag branch is added, ``loss += mu * L_inst``: the tiles of highest
and of lowest whole-bag attention train an instance classifier of the slide's class (Lu et
al., 2021). mu = 0.43 is CLAM's balance, a bag weight of 0.7. ``--dropout`` sets the dropout
of the head, 0.25 in CLAM-SB.

``--head`` replaces the gated head by another attention-MIL model (``ixtli.models.heads``):
CLAM-MB, DSMIL or ACMIL. Each pools with its own attention restricted by the weights, and
each branch is trained with the model's own loss in place of the cross-entropy; the
alignment target is the head's whole-bag attention, the mean of its distributions for a head
with several. ``--clustering`` also applies to CLAM-MB.

The relaxation temperature tau is annealed geometrically from ``--tau`` to ``--tau-final``
over ``--epochs``. Validation classifies every slide from a hard draw of ``--k`` tiles, as
inference does. The checkpoint kept is the one with the lowest validation loss, and
training stops after ``--patience`` epochs without improvement.

Ablations
---------
``--budgets fixed`` trains at ``--k`` only and ``--budgets drawn`` at one drawn budget per
slide; ``--top max`` replaces the whole bag by ``k_max``; ``--attn-align 0`` removes the
alignment term; ``--pool selector`` pools with ``exp(s) * w`` instead of the attention;
``--selector none`` trains the head on tiles drawn uniformly at random, with no selector
(it needs ``--attn-align 0``); ``--clustering`` adds CLAM's instance loss and ``--dropout``
the head's dropout;
``--relaxation st`` uses the straight-through estimator and ``--topk sinkhorn`` the Sinkhorn
iterations; ``--sample-temperature`` changes T in softmax(s / T); ``--noise none`` removes
the Gumbel noise from training and validation, so that the relaxation is the soft top-k of
s / T and validation classifies from the top-k tiles, and the run chooses its tiles with
``ixtli.inference.top_tiles``; ``--unet-arch simple``
uses a smaller U-Net from random weights; ``--thumbnail-size`` and ``--grid-size`` set the
selector's input and output resolution.

Outputs
-------
Under ``<output root>/<cohort>/<run>/``: ``run.yaml`` with the settings,
``checkpoints/unet_fold_{k}.pt`` and ``checkpoints/head_fold_{k}.pt``, and
``history_fold_{k}.csv`` with one row per epoch. A fold whose two checkpoints exist is
skipped, so a run can be resumed; a run directory holding other settings is refused.
``--save-epochs`` also writes the two networks after every epoch, as
``checkpoints/epochs/{unet,head}_fold{k}_ep{e}.pt`` with ``ep000`` the initialisation and
``ep{e}`` the state after e epochs, and rewrites the history after each epoch, so that the
course of training can be followed while it runs.

Notes
-----
With ``--seed S``, fold k seeds Python, NumPy and PyTorch with S + k: the initialisation
of the head and of the U-Net decoder, the Gumbel noise, the budget draws and the order of
the training slides, which is reshuffled every epoch. Validation draws from a generator
reset every epoch, so early stopping compares the same tiles. cuDNN runs in deterministic
mode; the backward pass of bilinear upsampling on the GPU is not deterministic, so reruns
agree closely but not bit for bit.

References
----------
Cao, Z. et al. Learning to rank: from pairwise approach to listwise approach. ICML 2007.
Lu, M. Y. et al. Data-efficient and weakly supervised computational pathology on
whole-slide images. Nature Biomedical Engineering 5, 555-570, 2021.
Xie, Y. et al. Differentiable top-k operator with optimal transport. NeurIPS 2020.
Yu, J., Huang, T. Universally slimmable networks and improved training techniques.
ICCV 2019.

Usage::

    ixtli-train --cohort cohorts/tcga_brca_er/cohort.yaml --folds 0-9 --seed 32 \\
        --output-root /path/to/outputs
"""
import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from ixtli import config
from ixtli.data.cohort import fold_slides, read_labels
from ixtli.data.slides import FeatureStore, ThumbnailCache, slide_inputs, thumbnail_tensor
from ixtli.metrics import auroc
from ixtli.models.heads import IXTLI_HEADS, build_ixtli_head
from ixtli.models.unet import UNET_ARCHS, build_unet
from ixtli.selection import IMPLS, gumbel_topk

# Settings recorded in run.yaml; a run directory holds folds trained with one set of them.
RUN_KEYS = ('k', 'k_min', 'k_max', 'budgets', 'top', 'pool', 'attn_align', 'relaxation',
            'topk', 'sample_temperature', 'unet_arch', 'thumbnail_size', 'grid_size', 'tau',
            'tau_final', 'epochs', 'patience', 'lr', 'weight_decay', 'seed')
# Settings added later, recorded only when they differ from their default, so the run.yaml of
# a run made before them still matches.
LATER_KEYS = {'clustering': 0.0, 'dropout': 0.0, 'selector': 'unet', 'head': 'abmil',
              'noise': 'gumbel'}


def parse_folds(text):
    """Fold indices from ``0,3,5`` or ``0-9``."""
    out = []
    for part in text.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def build_parser():
    p = argparse.ArgumentParser(prog='ixtli-train', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True, help='cohort file, e.g. cohorts/tcga_brca_er/cohort.yaml')
    p.add_argument('--folds', default='0', help='fold indices, e.g. 0,1 or 0-9')
    p.add_argument('--run', default=None, help='run name; defaults to ixtli_seed<SEED>')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--seed', type=int, default=None, help='fold k uses seed + k; unset, nothing is seeded')
    g = p.add_argument_group('budgets')
    g.add_argument('--k', type=int, default=64, help='deployment budget, used for validation')
    g.add_argument('--k-min', type=int, default=4, help='smallest training budget')
    g.add_argument('--k-max', type=int, default=None, help='largest drawn budget; defaults to --k')
    g.add_argument('--budgets', default='sandwich', choices=['sandwich', 'drawn', 'fixed'],
                   help="'sandwich': k-min, a drawn budget and the top branch per slide; "
                        "'drawn': one budget drawn log-uniformly on [k-min, k-max]; "
                        "'fixed': --k only")
    g.add_argument('--top', default='all', choices=['all', 'max'],
                   help="top branch of the sandwich: the whole bag or k-max")
    g = p.add_argument_group('model')
    g.add_argument('--pool', default='attention', choices=['attention', 'selector'],
                   help="'attention': the head's gated attention restricted by the selection; "
                        "'selector': weights exp(s) * w from the selector scores")
    g.add_argument('--selector', default='unet', choices=['unet', 'none'],
                   help="'none' draws the tiles uniformly at random: the head without a selector")
    g.add_argument('--head', default='abmil', choices=list(IXTLI_HEADS),
                   help="MIL head: 'abmil' (gated attention), 'clam_mb', 'dsmil' or 'acmil'")
    g.add_argument('--clustering', type=float, default=0.0,
                   help="weight of CLAM's instance loss on the whole-bag branch; 0 leaves it out")
    g.add_argument('--dropout', type=float, default=0.0,
                   help='dropout of the head after the projection and in the attention')
    g.add_argument('--attn-align', type=float, default=1.0,
                   help='weight of the attention alignment term; 0 removes it')
    g.add_argument('--relaxation', default='soft', choices=['soft', 'st'],
                   help="'soft': relaxed weights in the forward; 'st': straight-through")
    g.add_argument('--topk', default='closed', choices=list(IMPLS),
                   help='soft top-k in closed form or by Sinkhorn iterations')
    g.add_argument('--sample-temperature', type=float, default=1.0,
                   help='T of the draw, proportional to softmax(s / T)')
    g.add_argument('--noise', default='gumbel', choices=['gumbel', 'none'],
                   help='Gumbel noise on the scores in training and validation; none selects the top k')
    g.add_argument('--unet-arch', default='resnet34', choices=list(UNET_ARCHS))
    g.add_argument('--thumbnail-size', type=int, default=1024, help='selector input side')
    g.add_argument('--grid-size', type=int, default=336, help='selector output side')
    g = p.add_argument_group('optimisation')
    g.add_argument('--tau', type=float, default=0.3, help='initial relaxation temperature')
    g.add_argument('--tau-final', type=float, default=0.03, help='final relaxation temperature')
    g.add_argument('--epochs', type=int, default=25)
    g.add_argument('--patience', type=int, default=6)
    g.add_argument('--lr', type=float, default=1e-4)
    g.add_argument('--weight-decay', type=float, default=1e-5)
    g = p.add_argument_group('input/output')
    g.add_argument('--feature-cache', default=None,
                   help='local directory for copies of the feature bags')
    g.add_argument('--workers', type=int, default=8, help='threads for thumbnails and copies')
    g.add_argument('--save-epochs', action='store_true',
                   help='also write both networks after every epoch, under checkpoints/epochs/')
    g.add_argument('--device', default=None, help='defaults to cuda when available')
    return p


def parse_args(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if args.budgets != 'fixed' and not 0 < args.k_min < (args.k_max or args.k):
        p.error('--k-min must be positive and below --k-max (or --k)')
    if args.attn_align:
        if args.pool != 'attention':
            p.error('--attn-align needs --pool attention; pass --attn-align 0 with --pool selector')
    if args.selector == 'none' and (args.attn_align or args.pool != 'attention'):
        p.error('--selector none needs --attn-align 0 and --pool attention: there are no scores')
    if args.clustering:
        if args.pool != 'attention' or args.budgets != 'sandwich' or args.top != 'all':
            p.error('--clustering needs --pool attention --budgets sandwich --top all, whose top '
                    'branch gives the whole-bag attention')
        if args.head not in ('abmil', 'clam_mb'):
            p.error('--clustering needs --head abmil or clam_mb, the heads with instance classifiers')
    if args.head != 'abmil' and args.pool != 'attention':
        p.error('--pool selector needs --head abmil')
    if args.dropout and args.head not in ('abmil', 'clam_mb'):
        p.error('--dropout applies to --head abmil and clam_mb')
    if args.run is None:
        args.run = f'ixtli_seed{args.seed}' if args.seed is not None else 'ixtli'
    return args


def run_settings(args):
    out = {k: getattr(args, k) for k in RUN_KEYS}
    out.update({k: getattr(args, k) for k, d in LATER_KEYS.items() if getattr(args, k) != d})
    return out


def selector_scores(unet, inputs, device):
    """Score of every tile: the selector's map read at each tile's grid cell."""
    smap = unet(thumbnail_tensor(inputs['thumb'], device))[0, 0]
    return smap[inputs['gy'].to(device), inputs['gx'].to(device)]


def classify(head, x, s, weights, pool):
    """Class logits, the head's loss terms, the attention logits and the head's state.

    The attention logits are None when the head pools with the selector's scores.
    """
    a, state = head.attend(x)
    if pool == 'selector':
        return head.pool(s, state, weights), {}, None, state
    logits, aux = head.pool_with_aux(a, state, weights)
    return logits, aux, a, state


def train_fold(cohort, args, fold, device, out, labels):
    """Train one fold and write its checkpoints and history."""
    fold_seed = None
    train_gen = shuffle_rng = val_seed = None
    if args.seed is not None:
        fold_seed = args.seed + fold
        random.seed(fold_seed); np.random.seed(fold_seed)
        torch.manual_seed(fold_seed); torch.cuda.manual_seed_all(fold_seed)
        train_gen = torch.Generator(device=device).manual_seed(fold_seed + 1_000_003)
        shuffle_rng = np.random.default_rng([args.seed, fold, 1])
        val_seed = fold_seed + 2_000_003
        print(f'  fold {fold}: seed {fold_seed}')

    head = build_ixtli_head(cohort.feature_dim, cohort.n_classes,
                            {**run_settings(args),
                             'subtyping': cohort.baseline.get('subtyping', False)}).to(device)
    grid = args.grid_size if args.grid_size != args.thumbnail_size else None
    unet = (build_unet(args.unet_arch, out_size=grid, pretrained=True).to(device)
            if args.selector == 'unet' else None)
    params = (list(unet.parameters()) if unet is not None else []) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)

    train = fold_slides(cohort, fold, ['train'], labels)
    val = fold_slides(cohort, fold, ['val'], labels)
    store = FeatureStore(cohort, args.feature_cache)
    store.copy_local([s.features for s in train + val], args.workers)
    thumbs = ThumbnailCache(cohort, config.cache_dir(args.output_root, cohort), args.thumbnail_size)
    thumbs.fill([s.slide_id for s in train + val], args.workers)
    inputs = {}
    for s in tqdm(train + val, desc=f'fold {fold} inputs', leave=False):
        try:
            item = slide_inputs(cohort, s, thumbs, args.grid_size)
        except Exception as e:
            print(f'  slide {s.slide_id} skipped: {e}')
            continue
        if item is not None:
            inputs[s.slide_id] = item
    print(f'  fold {fold}: {sum(s.slide_id in inputs for s in train)} training and '
          f'{sum(s.slide_id in inputs for s in val)} validation slides')

    budget_rng = np.random.default_rng([args.seed, fold, 2] if args.seed is not None else None)
    k_hi = args.k_max or args.k

    def budgets_of(n, training):
        if not training or args.budgets == 'fixed':
            return [args.k]
        k_mid = int(round(np.exp(budget_rng.uniform(np.log(args.k_min), np.log(k_hi)))))
        if args.budgets == 'drawn':
            return [k_mid]
        return [args.k_min, k_mid, n if args.top == 'all' else k_hi]

    def epoch(slides, training, tau):
        if unet is not None:
            unet.train(training)
        head.train(training)
        if training and shuffle_rng is not None:
            slides = [slides[i] for i in shuffle_rng.permutation(len(slides))]
        gen = (train_gen if training else
               torch.Generator(device=device).manual_seed(val_seed) if val_seed is not None
               else None)
        ys, ps, total, eff = [], [], 0.0, []
        for slide in tqdm(slides, desc=f'fold {fold} {"train" if training else "val"}', leave=False):
            item = inputs.get(slide.slide_id)
            if item is None:
                continue
            x = store.tensor(slide.features, device)
            y = torch.tensor([slide.label], device=device)
            with torch.set_grad_enabled(training):
                # Without a selector every tile scores 0, so the draw is uniform.
                s = (selector_scores(unet, item, device) if unet is not None
                     else torch.zeros(item['gx'].numel(), device=device))
                losses, soft, a_full, state_full, a_any = [], None, None, None, None
                for k in budgets_of(s.numel(), training):
                    w, _ = gumbel_topk(s, k, tau, generator=gen,
                                       mode=args.relaxation if training else 'hard',
                                       impl=args.topk, temperature=args.sample_temperature,
                                       noise=args.noise == 'gumbel')
                    if k < s.numel():
                        soft = w
                    logits, aux, a, state = classify(head, x, s, w, args.pool)
                    a_any = a
                    if k >= s.numel():
                        a_full, state_full = a, state
                    losses.append(head.loss(logits, aux, y))
                loss = torch.stack(losses).mean()
                a_target = a_full if a_full is not None else a_any
                if training and args.attn_align and a_target is not None:
                    target = torch.softmax(a_target.detach(), 0)
                    loss = loss - args.attn_align * (target * F.log_softmax(s, 0)).sum()
                if training and args.clustering and a_full is not None:
                    loss = loss + args.clustering * head.instance_loss(a_full, state_full, slide.label)
            if training:
                opt.zero_grad()
                loss.backward()
                opt.step()
                if soft is not None:
                    with torch.no_grad():
                        eff.append(float(soft.sum() ** 2 / (soft ** 2).sum()))
            total += loss.item()
            ps.append(head.probabilities(logits, aux)[0].detach().cpu().numpy())
            ys.append(slide.label)
        return (total / max(1, len(ys)), auroc(ys, ps),
                float(np.mean(eff)) if eff else float('nan'))

    ckpt = os.path.join(out, 'checkpoints')
    history_path = os.path.join(out, f'history_fold_{fold}.csv')

    def write_history():
        with open(history_path, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)

    def save_epoch(e):
        # the checkpoints first, then the history row that lists them
        d = os.path.join(ckpt, 'epochs')
        os.makedirs(d, exist_ok=True)
        if unet is not None:
            torch.save(unet.state_dict(), os.path.join(d, f'unet_fold{fold}_ep{e:03d}.pt'))
        torch.save(head.state_dict(), os.path.join(d, f'head_fold{fold}_ep{e:03d}.pt'))

    history = []
    best, best_state, bad = float('inf'), None, 0
    if args.save_epochs:
        save_epoch(0)
    for ep in range(args.epochs):
        tau = (args.tau if not args.tau_final or args.epochs < 2 else
               args.tau * (args.tau_final / args.tau) ** (ep / (args.epochs - 1)))
        train_loss, _, eff = epoch(train, True, tau)
        val_loss, val_auc, _ = epoch(val, False, tau)
        history.append({'epoch': ep, 'tau': tau, 'train_loss': train_loss, 'val_loss': val_loss,
                        'val_auroc': val_auc, 'effective_tiles': eff})
        print(f'  fold {fold} ep {ep}: tau {tau:.3f}  train {train_loss:.4f}  val {val_loss:.4f}  '
              f'val AUROC {val_auc:.4f}  soft selection = {eff:.0f} effective tiles', flush=True)
        if args.save_epochs:
            save_epoch(ep + 1)
            write_history()
        if val_loss < best:
            best, bad = val_loss, 0
            best_state = ({n: v.detach().cpu().clone() for n, v in unet.state_dict().items()}
                          if unet is not None else None,
                          {n: v.detach().cpu().clone() for n, v in head.state_dict().items()})
        else:
            bad += 1
            if bad >= args.patience:
                break

    if best_state[0] is not None:
        torch.save(best_state[0], os.path.join(ckpt, f'unet_fold_{fold}.pt'))
    torch.save(best_state[1], os.path.join(ckpt, f'head_fold_{fold}.pt'))
    write_history()
    print(f'fold {fold} -> {ckpt}', flush=True)


def main(argv=None):
    args = parse_args(argv)
    cohort = config.load_cohort(args.cohort)
    args.output_root = config.output_root(args.output_root)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    out = config.run_dir(args.output_root, cohort, args.run)
    os.makedirs(os.path.join(out, 'checkpoints'), exist_ok=True)
    config.record_settings(os.path.join(out, 'run.yaml'),
                           {'model': 'ixtli', 'cohort': cohort.name, **run_settings(args)})
    print(f'ixtli on {cohort.name}: budgets {args.budgets}, pool {args.pool}, attention '
          f'alignment {args.attn_align:g}, U-Net {args.unet_arch}, tau {args.tau} to '
          f'{args.tau_final} -> {out}', flush=True)
    if args.seed is not None:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    labels = read_labels(cohort)
    for fold in parse_folds(args.folds):
        names = ('unet', 'head') if args.selector == 'unet' else ('head',)
        done = [os.path.join(out, 'checkpoints', f'{n}_fold_{fold}.pt') for n in names]
        if all(os.path.exists(p) for p in done):
            print(f'fold {fold}: checkpoints exist, skipped')
            continue
        train_fold(cohort, args, fold, device, out, labels)


if __name__ == '__main__':
    main()
