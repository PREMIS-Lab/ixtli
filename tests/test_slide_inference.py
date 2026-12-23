"""Inference from the whole-slide image: the tiles read as TRIDENT reads them, only the k chosen
tiles read and encoded, and the same prediction as from the rows of a feature file."""
import numpy as np
import pytest
import torch
from PIL import Image

from ixtli import inference
from ixtli.data.features import TileGrid
from ixtli.data.slides import read_tiles, tile_level
from ixtli.models.heads import build_ixtli_head
from ixtli.models.unet import build_unet


class FakeSlide:
    """An OpenSlide-like pyramid that records its reads. Each read is filled with one colour
    that encodes the index of the tile at its location, so that an encoder can tell which tile
    it was given."""

    def __init__(self, size, downsamples, coords=()):
        self.dimensions = size
        self.level_downsamples = tuple(float(d) for d in downsamples)
        self.level_dimensions = [(int(size[0] / d), int(size[1] / d)) for d in downsamples]
        self.index = {(int(x), int(y)): i for i, (x, y) in enumerate(coords)}
        self.reads = []

    def read_region(self, location, level, size):
        self.reads.append((location, level, size))
        i = self.index.get(location, 0)
        return Image.new('RGBA', size, (i % 256, i // 256, 7, 255))

    def get_thumbnail(self, size):
        w, h = self.dimensions
        s = min(size[0] / w, size[1] / h)
        rng = np.random.default_rng(1)
        return Image.fromarray(rng.integers(0, 255, (round(h * s), round(w * s), 3), dtype=np.uint8))

    def close(self):
        pass


@pytest.mark.parametrize('downsamples, grid, level, side', [
    ((1, 4, 16), TileGrid(256, 2.0), 0, 512),     # 20x tiles on a 40x slide: read at 40x, halved
    ((1, 2, 8), TileGrid(256, 2.0), 1, 256),      # a 20x level in the pyramid: read as is
    ((1, 4, 16), TileGrid(256, 1.0), 0, 256),     # 20x tiles on a 20x slide
    ((1, 4.002, 16.01), TileGrid(256, 4.0), 1, 256),  # a level within the tolerance of TRIDENT
    ((1, 4, 16), TileGrid(256, 8.0), 1, 512),     # 5x tiles on a 40x slide: read at 10x, halved
])
def test_tiles_are_read_as_trident_reads_them(downsamples, grid, level, side):
    slide = FakeSlide((4096, 4096), downsamples)
    assert tile_level(slide.level_downsamples, grid.downsample) == level
    tiles = read_tiles(slide, np.array([[0, 0], [512, 1024]]), grid)
    assert [r[1:] for r in slide.reads] == [(level, (side, side))] * 2
    assert [r[0] for r in slide.reads] == [(0, 0), (512, 1024)]
    assert all(t.mode == 'RGB' and t.size == (grid.patch_size, grid.patch_size) for t in tiles)


def test_tile_grid_from_trident_attributes():
    assert TileGrid.from_attrs({'patch_size': 256, 'level0_magnification': 40,
                                'target_magnification': 20}) == TileGrid(256, 2.0)
    assert TileGrid.from_attrs({'patch_size': 256, 'patch_size_level0': 1024}) == TileGrid(256, 4.0)
    with pytest.raises(ValueError):
        TileGrid.from_attrs({'patch_size_level0': 512})


DIM, N, K = 16, 60, 8


@pytest.fixture
def model():
    """A selector and a head with random weights, in evaluation mode, and their settings."""
    torch.manual_seed(0)
    settings = {'thumbnail_size': 64, 'grid_size': 32, 'sample_temperature': 0.5}
    unet = build_unet('simple', out_size=32).eval()
    head = build_ixtli_head(DIM, 2, settings).eval()
    return unet, head, settings


@pytest.fixture
def slide_and_features():
    """A 40x slide of 8192 x 6144 px, N tiles of 20x on it, and the features a feature file
    would hold for them."""
    rng = np.random.default_rng(0)
    cells = rng.choice(16 * 12, N, replace=False)
    coords = np.stack([cells % 16, cells // 16], 1) * 512
    slide = FakeSlide((8192, 6144), (1, 4, 16), coords)
    features = torch.from_numpy(rng.normal(size=(N, DIM)).astype(np.float32))
    return slide, coords, features


def lookup_encoder(features, seen):
    """An encoder that returns the feature of the tile each image shows, and records the images."""
    def encode(images):
        seen.extend(images)
        idx = [img.getpixel((0, 0))[0] + 256 * img.getpixel((0, 0))[1] for img in images]
        return features[idx]
    return encode


def test_predict_slide_reads_and_encodes_only_the_chosen_tiles(model, slide_and_features):
    unet, head, settings = model
    slide, coords, features = slide_and_features
    seen = []
    result = inference.predict_slide(slide, coords, TileGrid(256, 2.0), lookup_encoder(features, seen),
                                     unet, head, settings, k=K, rng=np.random.default_rng(3), batch_size=3)
    assert len(slide.reads) == K and len(seen) == K, 'only the k chosen tiles are read and encoded'
    assert all(img.size == (256, 256) for img in seen)
    assert np.array_equal(result.tiles, np.sort(result.tiles)) and len(set(result.tiles.tolist())) == K
    assert [r[0] for r in slide.reads] == [tuple(int(v) for v in c) for c in coords[result.tiles]]

    # The same draw as from the thumbnail and the selector directly.
    thumb = np.asarray(slide.get_thumbnail((64, 64)).resize((64, 64), Image.Resampling.LANCZOS))
    scores = inference.selector_scores(unet, thumb, coords, slide.dimensions, 32)
    expected = inference.sample_tiles(scores, K, np.random.default_rng(3), 0.5)
    assert np.array_equal(result.tiles, np.sort(expected))

    # The same prediction as from the rows of the feature file.
    assert torch.equal(result.features, features[result.tiles])
    assert np.allclose(result.probabilities, inference.predict(head, features, result.tiles), atol=1e-6)


def test_predict_slide_without_a_selector(model, slide_and_features):
    _, head, settings = model
    slide, coords, features = slide_and_features
    result = inference.predict_slide(slide, coords, TileGrid(256, 2.0), lookup_encoder(features, []),
                                     None, head, settings, k=K, rng=np.random.default_rng(0))
    assert len(slide.reads) == K and len(result.tiles) == K
    assert np.isclose(result.probabilities.sum(), 1.0, atol=1e-5)


def test_an_encoder_with_the_wrong_number_of_rows_is_an_error(model, slide_and_features):
    unet, head, settings = model
    slide, coords, _ = slide_and_features
    with pytest.raises(ValueError, match='expected'):
        inference.predict_slide(slide, coords, TileGrid(256, 2.0), lambda images: torch.zeros(1, DIM),
                                unet, head, settings, k=K, rng=np.random.default_rng(0))
