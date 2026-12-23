"""Labels and cross-validation folds of a cohort.

The label table is a CSV with one row per slide and the columns ``slide_id`` and ``label``
(an integer index into the cohort's classes). A fold is a CLAM-style split file,
``splits_{k}.csv``, with the columns ``train``, ``val`` and ``test``, each a list of slide
ids padded with empty cells.

Notes
-----
Slide ids are compared as strings. Pandas reads a numeric id as a float and writes it back
with a ``.0`` suffix; :func:`slide_id` removes that suffix.
"""
import dataclasses
import os

import pandas as pd

PARTITIONS = ('train', 'val', 'test')


@dataclasses.dataclass(frozen=True)
class Slide:
    """A labelled slide with the path of its features: a store of LazySlide or an HDF5 file."""

    slide_id: str
    label: int
    features: str


def slide_id(value):
    """Slide id as a string, without the ``.0`` pandas appends to numeric ids."""
    s = str(value).strip()
    return s[:-2] if s.endswith('.0') else s


def read_labels(cohort):
    """Label of every slide in the label table, keyed by slide id.

    Slides in the cohort's ``exclude`` list are left out, so no run uses them.
    """
    df = pd.read_csv(cohort.labels)
    missing = {'slide_id', 'label'} - set(df.columns)
    if missing:
        raise SystemExit(f'{cohort.labels}: missing columns {sorted(missing)}')
    labels = {slide_id(s): int(y) for s, y in zip(df['slide_id'], df['label'])
              if slide_id(s) not in cohort.exclude}
    bad = {y for y in labels.values() if not 0 <= y < cohort.n_classes}
    if bad:
        raise SystemExit(f'{cohort.labels}: labels {sorted(bad)} outside 0..{cohort.n_classes - 1}')
    return labels


def split_file(cohort, fold):
    return os.path.join(cohort.splits, f'splits_{fold}.csv')


def read_split(cohort, fold):
    """Slide ids of each partition of one fold."""
    df = pd.read_csv(split_file(cohort, fold), dtype=str)
    return {p: sorted({slide_id(s) for s in df[p].dropna()}) if p in df.columns else []
            for p in PARTITIONS}


def fold_slides(cohort, fold, partitions, labels=None):
    """Slides of the given partitions of one fold that have a label and features.

    Parameters
    ----------
    cohort : ixtli.config.Cohort
    fold : int
        Index of the split file.
    partitions : sequence of str
        Any of ``train``, ``val`` and ``test``.
    labels : dict, optional
        Output of :func:`read_labels`; read from the cohort when not given.

    Returns
    -------
    list of Slide
        Sorted by slide id, so that a seeded run visits the slides in the same order in
        every process.
    """
    labels = read_labels(cohort) if labels is None else labels
    split = read_split(cohort, fold)
    ids = sorted({s for p in partitions for s in split[p]})
    out = []
    for sid in ids:
        path = cohort.feature_path(sid)
        if sid in labels and os.path.exists(path):
            out.append(Slide(sid, labels[sid], path))
    return out
