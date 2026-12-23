"""Classify one whole-slide image of a cohort with a trained ixtli run, reading and encoding
only k tiles: ``ixtli-predict`` (``ixtli.predict``) with the run found by its name under the
output root and the class names of the cohort file.

The selector scores the tiles on the slide's thumbnail, k tiles are chosen, and only those are
read from the slide and encoded, with the encoder of the cohort's features. Every option of
``ixtli-predict`` applies (``ixtli-predict --help``): without ``--coords`` LazySlide segments the
tissue and lays the tiles; with it, the candidate tiles are those of the slide's store. The draw
is seeded with 0 unless ``--seed`` is given.

The encoder must prepare the tiles as the features of the run were prepared. A different
preparation (another size, another normalization) gives other features without any error:
``--check`` compares, on the chosen tiles, the encoder's features and the prediction with those
of the slide's store.

Needs access on the Hugging Face Hub to the encoder's weights (CONCH v1.5 comes with
MahmoodLab/TITAN, which is gated).

Usage::

    python examples/infer_slide.py --cohort cohort.yaml --run ixtli_temp05_seed32 --fold 0 \\
        --wsi slides/SLIDE.svs --k 256 --device cuda
    # on the tiles of the slide's store, checked against its features
    python examples/infer_slide.py ... --coords slides/SLIDE.zarr --check slides/SLIDE.zarr
"""
import os

from ixtli import config, inference, predict
from ixtli.data.features import is_store


def main(argv=None):
    p = predict.build_parser()
    p.prog, p.description = 'infer_slide.py', __doc__
    p.add_argument('--cohort', required=True,
                   help='cohort file of the run: its class names and the encoder of its features')
    p.add_argument('--output-root', default=None,
                   help=f'where a --run given by name is found; defaults to ${config.OUTPUT_ENV}')
    p.set_defaults(seed=0, encoder=None)
    args = p.parse_args(argv)

    cohort = config.load_cohort(args.cohort)
    if not os.path.isdir(args.run):
        args.run = inference.resolve_run(config.output_root(args.output_root), cohort, args.run)
    args.classes = args.classes or list(cohort.classes)
    stores = is_store(cohort.features)                 # their key is the encoder's name
    args.encoder = args.encoder or (cohort.feature_key if stores else predict.DEFAULT_ENCODER)
    return predict.run_command(args, check_key=None if stores else cohort.feature_key)


if __name__ == '__main__':
    main()
