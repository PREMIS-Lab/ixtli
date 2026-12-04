"""Write a small synthetic cohort in the input format of the library (``ixtli.data.synthetic``).

Twelve slides of two classes, stored as 512 x 512 images, with their feature files, labels,
two folds and the cohort file, enough to train ixtli and run inference on the CPU in a few
minutes.

Usage::

    python examples/make_synthetic_cohort.py /tmp/ixtli_demo
"""
import argparse
import pathlib

from ixtli.data.synthetic import make_cohort


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root', help='directory to write the cohort into')
    args = p.parse_args(argv)
    path = make_cohort(pathlib.Path(args.root))
    print(f'cohort file: {path}')


if __name__ == '__main__':
    main()
