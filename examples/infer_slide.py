"""Classify one whole-slide image with a trained ixtli run, reading and encoding only k tiles.

The selector scores the tiles on the slide's thumbnail, k tiles are chosen, and only those are
read from the slide and encoded, here by a TRIDENT patch encoder (CONCH v1.5 by default, the
encoder of the paper's features). The candidate tiles are TRIDENT's tile coordinates: the file
of its patching step (``--task coords``, which encodes nothing),
``<job_dir>/20x_256px_0px_overlap/patches/<slide>_patches.h5``, or a feature file of the slide.

ixtli gives the encoder the tile images and takes their features, so any encoder works if it
prepares the tiles as the features of the run were prepared. A different preparation (another
size, another normalization) gives other features without any error: ``--check`` compares, on
the chosen tiles, the encoder's features and the prediction with those of a feature file of the
slide written by TRIDENT.

Needs TRIDENT (https://github.com/mahmoodlab/TRIDENT) in the environment, and access on the
Hugging Face Hub to the encoder's weights (CONCH v1.5 is gated).

Usage::

    python examples/infer_slide.py --cohort cohort.yaml --run ixtli_temp05_seed32 --fold 0 \\
        --wsi slides/SLIDE.svs --coords job/20x_256px_0px_overlap/patches/SLIDE_patches.h5 \\
        --k 256 --device cuda
    # the same, checked against TRIDENT's features of the slide
    python examples/infer_slide.py ... --check job/20x_256px_0px_overlap/features_conch_v15/SLIDE.h5
"""
import argparse
import os
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from ixtli import config, inference
from ixtli.data.slides import read_tile_grid


def trident_encoder(name='conch_v15', device='cpu'):
    """An encoder for :func:`ixtli.inference.predict_slide` from a TRIDENT patch encoder, applied
    as TRIDENT's feature step applies it: the encoder's own transforms (for CONCH v1.5, 448 px
    and its normalization) and, on a GPU, its precision; float32 on the CPU."""
    from trident.patch_encoder_models.load import encoder_factory

    model = encoder_factory(name).to(device).eval()
    dev = torch.device(device)
    precision = model.precision if dev.type == 'cuda' else torch.float32

    def encode(images):
        x = torch.stack([model.eval_transforms(img) for img in images]).to(dev)
        with torch.inference_mode(), torch.autocast(dev.type, dtype=precision,
                                                    enabled=precision != torch.float32):
            return model(x).float()

    return encode


def check(path, key, coords, result, head, device, min_cosine=0.99):
    """Compare the encoder's features of the chosen tiles, and the prediction, with those of a
    feature file of the slide; True when every tile's features agree to ``min_cosine``."""
    with h5py.File(path, 'r') as f:
        row = {(int(x), int(y)): i for i, (x, y) in enumerate(f['coords'][:])}
        missing = sum((int(x), int(y)) not in row for x, y in coords)
        if missing:
            raise SystemExit(f'{missing} of the chosen tiles are not in {path}')
        stored = f[key][:]
    ref = torch.from_numpy(stored[[row[(int(x), int(y))] for x, y in coords]].astype(np.float32))
    cosine = F.cosine_similarity(result.features.cpu(), ref, dim=1)
    p_file = inference.predict(head, ref.to(device))
    print(f'check against {path}:')
    print(f'  cosine similarity of the features: min {cosine.min():.4f}, mean {cosine.mean():.4f}')
    print(f'  largest difference in probability: {np.abs(p_file - result.probabilities).max():.4f}')
    ok = bool(cosine.min() >= min_cosine)
    print('  OK: the encoder reproduces the features of the file' if ok else
          '  MISMATCH: the encoder does not prepare the tiles as the features of the file were')
    return ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True, help='cohort file of the run (its classes and feature size)')
    p.add_argument('--run', required=True, help='run name under the output root, or a path')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--wsi', required=True, help='whole-slide image')
    p.add_argument('--coords', required=True, help="TRIDENT's tile coordinates of the slide (.h5)")
    p.add_argument('--encoder', default='conch_v15', help='TRIDENT patch encoder of the features')
    p.add_argument('--k', type=int, default=256, help='tiles to read, encode and classify')
    p.add_argument('--seed', type=int, default=0, help='seed of the draw')
    p.add_argument('--batch-size', type=int, default=64, help='tiles given to the encoder at once')
    p.add_argument('--check', default=None, help='a feature file of the slide to compare with')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--device', default='cpu')
    args = p.parse_args(argv)

    cohort = config.load_cohort(args.cohort)
    run = inference.resolve_run(config.output_root(args.output_root), cohort, args.run)
    settings = inference.read_run(run)
    unet = inference.load_selector(run, args.fold, args.device)
    head = inference.load_head(run, args.fold, cohort.feature_dim, cohort.n_classes, args.device)
    coords, grid = read_tile_grid(args.coords)
    encoder = trident_encoder(args.encoder, args.device)

    start = time.time()
    result = inference.predict_slide(args.wsi, coords, grid, encoder, unet, head, settings, k=args.k,
                                     rng=np.random.default_rng(args.seed), batch_size=args.batch_size,
                                     device=args.device)
    print(f'{os.path.basename(args.wsi)}: {len(result.tiles)} of {len(coords)} tiles read and encoded '
          f'in {time.time() - start:.1f} s')
    for name, q in zip(cohort.classes, result.probabilities):
        print(f'  P({name}) = {q:.3f}')
    if args.check:
        check(args.check, cohort.feature_key, coords[result.tiles], result, head, args.device)
    return result


if __name__ == '__main__':
    main()
