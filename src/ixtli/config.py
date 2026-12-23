"""Cohort configuration and output locations.

A cohort is described by one YAML file. Paths may contain environment variables, written
``${NAME}``; relative paths are relative to the cohort file; per-slide paths contain the
placeholder ``{slide_id}``. A cohort file names the label table, the directory of split files,
the slides and the features of their tiles, which are read from the store LazySlide keeps for
each slide (:mod:`ixtli.data.features`). Two optional blocks are
kept for the programs built on the library, such as the experiments of the paper
(``ixtli-experiments``): ``baseline``, the training recipe of a model trained on every tile,
and ``competitors``, further per-slide inputs (features of the 10x and 5x grids aligned on the
20x tiles, a 1.25x view of every 20x tile, the 20x tiles as JPEG images) and per-method
settings that depend on the cohort.

Everything a run writes goes under an output root, given with ``--output-root`` or the
``IXTLI_OUTPUT`` environment variable::

    <root>/<cohort>/<run>/                  one run: run.yaml, checkpoints, histories
    <root>/<cohort>/<run>/evaluation/       degradation curves of the run
    <root>/cache/<cohort>/                  thumbnails, shared by every run of the cohort

Example
-------
::

    name: tcga_brca_er
    classes: [ER-, ER+]
    labels: labels.csv
    splits: splits
    features:
      key: conch_v1.5
      dim: 768
    slides:
      wsi: ${IXTLI_DATA}/tcga_brca/slides/{slide_id}.svs
    competitors:
      features_10x: ${IXTLI_DATA}/tcga_brca/features_conch_v15_10x/{slide_id}.h5
      features_5x: ${IXTLI_DATA}/tcga_brca/features_conch_v15_5x/{slide_id}.h5
      images_1.25x: ${IXTLI_DATA}/tcga_brca/images_1.25x/{slide_id}.h5
      hdmil:
        mask_ratio: 0.7
"""
import dataclasses
import os
import re
import time

import yaml

OUTPUT_ENV = 'IXTLI_OUTPUT'


@dataclasses.dataclass(frozen=True)
class Cohort:
    """One cohort: its labels, folds, features and slide images.

    Attributes
    ----------
    name : str
        Short name, used for output directories.
    classes : tuple of str
        Class names in label order; ``label`` in the label table indexes this tuple.
    labels : str
        CSV with the columns ``slide_id`` and ``label`` (``case_id`` is optional).
    splits : str
        Directory of ``splits_{k}.csv`` files, each with the columns ``train``, ``val`` and
        ``test`` listing slide ids.
    folds : int
        Number of split files.
    features : str
        Path pattern of the store LazySlide keeps for a slide, with its tiles and their
        features: ``features.path`` in the cohort file, or LazySlide's default, the path of the
        slide with the suffix ``.zarr``. A path without that suffix is an HDF5 file with the
        tile features under ``feature_key`` and, unless ``coords`` is given, the level-0 tile
        coordinates under ``coords``.
    feature_key : str
        The encoder of the features, by its name in LazySlide (``conch_v1.5``), or the dataset of
        the features in the HDF5 files (``features`` by default).
    feature_dim : int
        Width of a tile feature.
    coords : str or None
        Path pattern of a separate HDF5 file with the tile coordinates, for HDF5 files that hold
        features only.
    wsi : str or None
        Path pattern of the whole-slide image, read with OpenSlide.
    thumbnail : str or None
        Path pattern of a thumbnail image, for cohorts stored as images.
    image : str or None
        Path pattern of a full-resolution image, used when no thumbnail exists.
    baseline : dict
        Training recipe of a model trained on every tile, read by the programs built on the
        library.
    exclude : frozenset of str
        Slide ids left out of every run, with the reason recorded in the cohort file.
    competitors : dict
        Further inputs for the programs built on the library: the path patterns ``features_10x``, ``features_5x``,
        ``images_1.25x`` and ``tiles_20x`` (HDF5 files per slide with ``features``, ``images``
        or ``jpeg`` and ``coords``), and optional per-method settings under the method's name (``zoommil``,
        ``hdmil``), which the method's trainer reads over its defaults.
    """

    name: str
    classes: tuple
    labels: str
    splits: str
    folds: int
    features: str
    feature_key: str
    feature_dim: int
    coords: str | None
    wsi: str | None
    thumbnail: str | None
    image: str | None
    baseline: dict
    exclude: frozenset = frozenset()
    competitors: dict = dataclasses.field(default_factory=dict)

    @property
    def n_classes(self):
        return len(self.classes)

    def feature_path(self, slide_id):
        return self.features.format(slide_id=slide_id)

    def coords_path(self, slide_id):
        return (self.coords or self.features).format(slide_id=slide_id)

    def slide_path(self, kind, slide_id):
        """Path of the ``wsi``, ``thumbnail`` or ``image`` of a slide, or None."""
        pattern = getattr(self, kind)
        return pattern.format(slide_id=slide_id) if pattern else None

    def competitor_path(self, kind, slide_id):
        """Path of a competitor input of a slide: ``features_10x``, ``features_5x``,
        ``images_1.25x``, ``tiles_20x`` or ``features_ctranspath`` of the ``competitors`` block."""
        pattern = self.competitors.get(kind)
        if not pattern:
            raise SystemExit(f'cohort {self.name}: the competitors block has no {kind}')
        return pattern.format(slide_id=slide_id)

    def competitor_settings(self, method):
        """Per-cohort settings of a competitor method from the ``competitors`` block."""
        return dict(self.competitors.get(method) or {})


# Keys of the competitors block that are path patterns.
COMPETITOR_PATHS = ('features_10x', 'features_5x', 'images_1.25x', 'tiles_20x')


def _expand(value, where):
    """Path with environment variables expanded, relative to the cohort file's directory."""
    if value is None:
        return None
    out = os.path.expandvars(str(value))
    missing = re.findall(r'\$\{?(\w+)\}?', out)
    if missing:
        raise SystemExit(f'{where}: environment variable {missing[0]} is not set')
    return out if os.path.isabs(out) else os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(where)), out))


def load_cohort(path):
    """Read a cohort file; see :class:`Cohort` for the fields."""
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    feats = raw.get('features') or {}
    slides = raw.get('slides') or {}
    if not (slides.get('wsi') or slides.get('thumbnail') or slides.get('image')):
        raise SystemExit(f'{path}: slides needs one of wsi, thumbnail or image')
    features, feature_key = feats.get('path'), feats.get('key')
    if features is None:                                # where LazySlide keeps it by default
        if not slides.get('wsi'):
            raise SystemExit(f'{path}: features needs a path when the cohort has no wsi')
        features = os.path.splitext(slides['wsi'])[0] + '.zarr'
    if feature_key is None:
        if features.endswith('.zarr'):
            raise SystemExit(f'{path}: features needs key, the name of the encoder in LazySlide')
        feature_key = 'features'
    competitors = dict(raw.get('competitors') or {})
    for key in COMPETITOR_PATHS:
        if key in competitors:
            competitors[key] = _expand(competitors[key], path)
    return Cohort(
        name=raw['name'],
        classes=tuple(raw['classes']),
        labels=_expand(raw['labels'], path),
        splits=_expand(raw['splits'], path),
        folds=int(raw.get('folds', 10)),
        features=_expand(features, path),
        feature_key=feature_key,
        feature_dim=int(feats['dim']),
        coords=_expand(raw.get('coords'), path),
        wsi=_expand(slides.get('wsi'), path),
        thumbnail=_expand(slides.get('thumbnail'), path),
        image=_expand(slides.get('image'), path),
        baseline=dict(raw.get('baseline') or {}),
        exclude=frozenset(str(s) for s in raw.get('exclude') or ()),
        competitors=competitors,
    )


def output_root(value=None):
    """Output root from ``--output-root`` or ``IXTLI_OUTPUT``."""
    root = value or os.environ.get(OUTPUT_ENV)
    if not root:
        raise SystemExit(f'give --output-root or set {OUTPUT_ENV}')
    return os.path.abspath(root)


def run_dir(root, cohort, run):
    """Directory of one run of a cohort."""
    return os.path.join(root, cohort.name, run)


def cache_dir(root, cohort):
    """Directory of the cohort's cached thumbnails."""
    return os.path.join(root, 'cache', cohort.name)


def record_settings(path, settings):
    """Write a run's settings to ``path``, or check them against the file already there.

    Folds of one run may start together, so the file is written under a temporary name and
    renamed, and a reader that finds it empty waits for it. A difference stops the caller,
    since one directory holds the results of one set of settings.
    """
    if not os.path.exists(path):
        tmp = f'{path}.{os.getpid()}.tmp'
        with open(tmp, 'w') as fh:
            yaml.safe_dump(settings, fh, sort_keys=False)
        if not os.path.exists(path):
            os.replace(tmp, path)
            return
        os.remove(tmp)
    old = None
    for _ in range(50):
        with open(path) as fh:
            old = yaml.safe_load(fh)
        if old:
            break
        time.sleep(0.2)
    diff = {k: (old.get(k), settings.get(k)) for k in set(old) | set(settings)
            if old.get(k) != settings.get(k)}
    if diff:
        raise SystemExit(f'{os.path.dirname(path)} holds results of other settings '
                         f'(was, now): {diff}')
