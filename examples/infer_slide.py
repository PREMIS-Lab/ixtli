"""Classify one whole-slide image of a cohort with a trained ixtli run, reading and encoding
only k tiles: ``ixtli-predict`` (``ixtli.predict``) with the run found by its name under the
output root and the class names of the cohort file.

The selector scores the tiles on the slide's thumbnail, k tiles are chosen, and only those are
read from the slide and encoded, by a TRIDENT patch encoder (CONCH v1.5 by default, the encoder
of the paper's features). Every option of ``ixtli-predict`` applies (``ixtli-predict --help``):
without ``--coords`` TRIDENT segments the tissue and lays the tile grid as the paper's
preprocessing did; with it, the candidate tiles are TRIDENT's tile coordinates of the slide,
the file of its patching step, ``<job_dir>/20x_256px_0px_overlap/patches/<slide>_patches.h5``,
or a feature file of the slide. The draw is seeded with 0 unless ``--seed`` is given.

The encoder must prepare the tiles as the features of the run were prepared. A different
preparation (another size, another normalization) gives other features without any error:
``--check`` compares, on the chosen tiles, the encoder's features and the prediction with those
of a feature file of the slide written by TRIDENT (its dataset named as in the cohort file).

Needs TRIDENT (the extra ``predict`` of ixtli) and access on the Hugging Face Hub to the
encoder's weights (CONCH v1.5 is gated).

Usage::

    python examples/infer_slide.py --cohort cohort.yaml --run ixtli_temp05_seed32 --fold 0 \\
        --wsi slides/SLIDE.svs --k 256 --device cuda
    # on TRIDENT's tile coordinates of the slide, checked against its features
    python examples/infer_slide.py ... --coords job/20x_256px_0px_overlap/patches/SLIDE_patches.h5 \\
        --check job/20x_256px_0px_overlap/features_conch_v15/SLIDE.h5
"""
import os

from ixtli import config, inference, predict


def main(argv=None):
    p = predict.build_parser()
    p.prog, p.description = 'infer_slide.py', __doc__
    p.add_argument('--cohort', required=True,
                   help='cohort file of the run: its class names and its features dataset')
    p.add_argument('--output-root', default=None,
                   help=f'where a --run given by name is found; defaults to ${config.OUTPUT_ENV}')
    p.set_defaults(seed=0)
    args = p.parse_args(argv)

    cohort = config.load_cohort(args.cohort)
    if not os.path.isdir(args.run):
        args.run = inference.resolve_run(config.output_root(args.output_root), cohort, args.run)
    args.classes = args.classes or list(cohort.classes)
    return predict.run_command(args, check_key=cohort.feature_key)


if __name__ == '__main__':
    main()
