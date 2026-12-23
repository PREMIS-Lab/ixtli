"""Classify one slide with a trained ixtli run: the selector scores the tiles on the thumbnail,
k tiles are chosen and the head classifies their features.

The features of every tile are read from the slide's store and the chosen rows are taken;
``ixtli-predict`` (and examples/infer_slide.py) instead reads and encodes only the chosen tiles
from the slide.

Usage::

    python examples/infer.py --cohort /tmp/ixtli_demo/cohort.yaml \\
        --output-root /tmp/ixtli_demo/outputs --run ixtli_seed0 --fold 0 --slide slide00 --k 8
"""
import argparse

import numpy as np
import torch

from ixtli import config, inference
from ixtli.data.features import read_features
from ixtli.data.slides import read_coords, read_thumbnail


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True, help='cohort file')
    p.add_argument('--run', required=True, help='run name under the output root, or a path')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--slide', required=True, help='slide id')
    p.add_argument('--k', type=int, default=256, help='tiles to choose')
    p.add_argument('--seed', type=int, default=0, help='seed of the draw')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--device', default='cpu')
    args = p.parse_args(argv)

    cohort = config.load_cohort(args.cohort)
    run = inference.resolve_run(config.output_root(args.output_root), cohort, args.run)
    settings = inference.read_run(run)
    unet = inference.load_selector(run, args.fold, args.device)
    head = inference.load_head(run, args.fold, cohort.feature_dim, cohort.n_classes, args.device)

    coords, _ = read_coords(cohort, args.slide)
    rng = np.random.default_rng(args.seed)
    if unet is None:                                   # a run trained without a selector
        tiles = inference.choose_tiles(settings, args.k, rng, n=len(coords))
    else:
        thumb, level0 = read_thumbnail(cohort, args.slide, settings['thumbnail_size'])
        scores = inference.selector_scores(unet, thumb, coords, level0, settings['grid_size'], args.device)
        tiles = inference.choose_tiles(settings, args.k, rng, scores)

    stored = read_features(cohort.feature_path(args.slide), cohort.feature_key)
    features = torch.from_numpy(stored[np.sort(tiles)]).float().to(args.device)
    probabilities = inference.predict(head, features)
    print(f'{args.slide}: {len(tiles)} of {len(coords)} tiles')
    for name, q in zip(cohort.classes, probabilities):
        print(f'  P({name}) = {q:.3f}')
    return probabilities


if __name__ == '__main__':
    main()
