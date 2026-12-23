"""ixtli.lazyslide on a small pyramidal slide: LazySlide lays the tiles and extracts features
with a model registered for the test; no weights are downloaded."""
import lazyslide as zs
import numpy as np
import pytest
import tifffile
import torch
from lazyslide_models import MODEL_REGISTRY
from lazyslide_models.base import ImageModel

from ixtli import lazyslide as lz
from ixtli import predict
from ixtli.data.features import (MissingFeatures, count_features, read_features, read_tile_coords,
                                 read_tile_grid)
from ixtli.data.slides import read_tiles
from ixtli.utils.openslide import openslide
from test_predict import DIM, PROJECTION, write_run

W, H = 6144, 4096


class Colour(ImageModel):
    """Features of the mean colour of a tile, of the size of test_predict's runs."""

    def __init__(self, model_path=None, token=None):
        self.model = torch.nn.Identity()

    def to(self, device):
        return self

    def get_transform(self):
        return lambda tile: torch.from_numpy(np.asarray(tile, dtype=np.float32) / 255).permute(2, 0, 1)

    def encode_image(self, image):
        return image.mean((2, 3)) @ PROJECTION


@pytest.fixture(autouse=True)
def colour_model(monkeypatch):
    monkeypatch.setattr(zs.settings, 'device', 'cpu')
    MODEL_REGISTRY['colour'] = Colour
    yield
    del MODEL_REGISTRY['colour']


def write_slide(path, mpp, tissue=True):
    """A slide of two levels (1 and 4) with an ellipse of pink texture on a white background."""
    rng = np.random.default_rng(0)
    image = np.full((H, W, 3), 244, dtype=np.uint8)
    if tissue:
        y, x = np.mgrid[0:H, 0:W]
        inside = ((y - 2000) / 1500) ** 2 + ((x - 2900) / 2300) ** 2 < 1
        texture = np.kron(rng.integers(0, 60, (H // 32, W // 32, 3)), np.ones((32, 32, 1))).astype(np.uint8)
        image[inside] = (np.array([200, 90, 150], dtype=np.uint8) - texture)[inside]
    options = dict(tile=(256, 256), photometric='rgb', resolutionunit='CENTIMETER')
    with tifffile.TiffWriter(path) as tif:
        for d in (1, 4):
            tif.write(image[::d, ::d], subfiletype=int(d > 1), resolution=(1e4 / mpp / d,) * 2, **options)
    return str(path)


@pytest.fixture
def slide(tmp_path):
    return write_slide(tmp_path / 'slide.tif', 0.2527)


def test_tiles_of_256_px_at_half_a_micron(slide):
    coords, grid = lz.tissue_tiles(slide, tissue=None)
    assert grid.patch_size == 256 and round(256 * grid.downsample) == 506
    assert (grid.read_level, grid.read_size) == (0, 506)
    assert len(coords) > 30 and (coords >= 0).all() and (coords + 506 <= [W, H]).all()


def test_a_slide_a_little_coarser_than_20x_keeps_its_pixels(tmp_path):
    coords, grid = lz.tissue_tiles(write_slide(tmp_path / 'coarse.tif', 0.5031), tissue=None)
    assert len(coords) and grid.downsample == 1.0


def test_slides_that_cannot_be_tiled(tmp_path, slide):
    with pytest.raises(lz.NoTiles, match='below 20x'):
        lz.tissue_tiles(slide, tissue=None, mpp=1.0)
    with pytest.raises(lz.NoTiles, match='no tissue'):
        lz.tissue_tiles(write_slide(tmp_path / 'blank.tif', 0.25, tissue=False), tissue=None)
    wsi = zs.open_wsi(slide, store=None)
    wsi.set_mpp(None)
    with pytest.raises(lz.NoTiles, match='microns per pixel'):
        lz.lay_tiles(wsi, tissue=None)


@pytest.fixture
def store(slide):
    """The slide processed as the README says: its store, next to it, with tiles and features."""
    wsi = zs.open_wsi(slide)
    lz.lay_tiles(wsi, tissue=None)
    zs.tl.feature_extraction(wsi, 'colour', pbar=False)
    wsi.write()
    return slide.replace('.tif', '.zarr')


def test_the_store_of_a_slide(slide, store):
    coords, grid = read_tile_grid(store)
    assert (grid.read_level, grid.read_size) == (0, 506)
    again, size = read_tile_coords(store)
    assert np.array_equal(coords, again) and size == (W, H)
    features = read_features(store, 'colour')
    assert features.shape == (len(coords), DIM) and count_features(store, 'colour') == len(coords)
    assert np.array_equal(read_features(store, 'colour_tiles'), features), 'the full name of the table'

    # The tiles are read as LazySlide reads them, and get the features it stored.
    tiles = read_tiles(openslide.OpenSlide(slide), coords, grid)
    theirs = [item['image'] for item in zs.open_wsi(slide).ds.tile_images('tiles')]
    assert all(np.array_equal(a, b) for a, b in zip(tiles, theirs, strict=True))
    assert np.allclose(lz.LazySlideEncoder('colour')(tiles).numpy(), features, atol=1e-5)


def test_predict_and_the_store(tmp_path, slide, store):
    """ixtli-predict lays the tiles of the store in the same order and gives the chosen ones the
    same features, and classifies from the tiles of the store as from its own."""
    run = write_run(tmp_path / 'run')
    options = dict(k=8, encoder='colour', device='cpu', seed=3)
    laid = predict.predict_wsi(slide, run, tissue=None, check=store, **options)
    given = predict.predict_wsi(slide, run, coords=store, **options)
    assert laid.check['missing'] == 0 and laid.check['ok']
    assert np.array_equal(laid.coords, given.coords) and laid.probabilities == given.probabilities


def test_a_store_without_the_tiles_or_the_features(tmp_path, slide):
    wsi = zs.open_wsi(slide)
    wsi.write()
    empty = slide.replace('.tif', '.zarr')
    with pytest.raises(MissingFeatures, match='no tiles'):
        read_tile_grid(empty)
    with pytest.raises(MissingFeatures, match='no features of colour; it has: none'):
        read_features(empty, 'colour')
    with pytest.raises(SystemExit, match='ixtli-predict: .* has no tiles'):
        predict.main(['--wsi', slide, '--run', write_run(tmp_path / 'run'), '--encoder', 'colour',
                      '--device', 'cpu', '--coords', empty])


def test_errors_name_the_cause():
    with pytest.raises(lz.ModelUnavailable, match='no model nothing'):
        lz.LazySlideEncoder('nothing')
    MODEL_REGISTRY['colour'] = lambda: (_ for _ in ()).throw(OSError('gated'))
    with pytest.raises(lz.ModelUnavailable, match='could not load colour .OSError: gated'):
        lz.LazySlideEncoder('colour')
