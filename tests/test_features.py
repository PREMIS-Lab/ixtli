"""Feature extraction without TRIDENT: the encoders, the tissue segmentation and tile grid, and
``ixtli-extract``. The networks run with random weights; the slide is an OpenSlide-like
pyramid."""
import os

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

from ixtli import encoders, extract, tissue
from ixtli.data.slides import TileGrid, read_tile_grid, read_tiles
from test_slide_inference import FakeSlide

PROJECTION = torch.randn(3, 16, generator=torch.Generator().manual_seed(0))


# --- encoders -------------------------------------------------------------------------------

class MeanColour(torch.nn.Module):
    def forward(self, x):
        return x.mean((2, 3)) @ PROJECTION


def to_tensor(image):
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1)


def colour_encoder(device='cpu'):
    return encoders.Encoder('colour', MeanColour(), to_tensor, 16, device=device)


def test_an_encoder_runs_its_transform_and_model_in_float32_on_the_cpu():
    encoder = colour_encoder()
    images = [Image.new('RGB', (8, 8), (i, 2 * i, 3 * i)) for i in range(5)]
    features = encoder(images)
    assert features.dtype == torch.float32 and features.shape == (5, 16)
    assert encoder.precision == torch.float32 and encoder.__name__ == 'colour'
    expected = torch.stack([to_tensor(img) for img in images]).mean((2, 3)) @ PROJECTION
    assert torch.allclose(features, expected)


def test_the_attentional_pooler_is_multi_head_cross_attention():
    torch.manual_seed(0)
    pool = encoders.AttentionalPooler(d_model=24, context_dim=32, n_head=4, n_queries=1).eval()
    tokens = torch.randn(3, 10, 32)
    q = pool.to_q(pool.ln_q(pool.query))
    k, v = pool.to_kv(pool.ln_k(tokens)).chunk(2, -1)
    attention = torch.nn.MultiheadAttention(24, 4, bias=False, batch_first=True)
    attention.in_proj_weight.data = torch.eye(24).repeat(3, 1)
    attention.out_proj.weight.data = pool.to_out.weight.data
    expected, _ = attention(q.expand(3, -1, -1), k, v)
    assert torch.allclose(pool(tokens), expected, atol=1e-5)


def test_the_position_embedding_of_conch_v15():
    stored = torch.randn(1, 1 + 14 * 14, 8)
    pos = encoders.conch_pos_embed(stored)
    assert pos.shape == (1, 1 + 28 * 28, 8) and torch.equal(pos[:, 0], stored[:, 0])
    grid = stored[:, 1:].reshape(1, 14, 14, 8).permute(0, 3, 1, 2)
    up = torch.nn.functional.interpolate(grid, scale_factor=(28.1 / 14, 28.1 / 14), mode='bicubic')
    assert torch.allclose(pos[:, 1:], up.permute(0, 2, 3, 1).reshape(1, -1, 8))
    # weights stored at 448 px are first brought to the 224 px grid
    assert encoders.conch_pos_embed(torch.randn(1, 1 + 28 * 28, 8)).shape == (1, 1 + 28 * 28, 8)
    assert torch.equal(encoders.conch_pos_embed(stored, img_size=224), stored)


def test_conch_v15_loads_its_released_weights_and_gives_768_features(tmp_path, monkeypatch):
    """The architecture takes the state of the released file, whose position embedding is that
    of the 224 px grid, and gives one 768-d feature per 448 px tile."""
    model = encoders.ConchV15()
    state = model.state_dict()
    state['trunk.pos_embed'] = torch.randn(1, 1 + 14 * 14, 1024) * 0.02
    path = tmp_path / 'pytorch_model_vision.bin'
    torch.save(state, path)
    built, transform, dim = encoders.build_conch_v15(str(path))
    assert dim == 768
    tile = transform(Image.new('RGB', (256, 256), (200, 120, 180)))
    assert tile.shape == (3, 448, 448)
    with torch.no_grad():
        assert built.eval()(tile[None]).shape == (1, 768)


def test_unknown_encoder():
    with pytest.raises(ValueError, match='unknown encoder'):
        encoders.load_encoder('uni')


def test_weights_that_cannot_be_downloaded(monkeypatch):
    import huggingface_hub

    def gated(repo, filename):
        raise OSError('401 Client Error: access to model MahmoodLab/conchv1_5 is restricted')
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', gated)
    with pytest.raises(encoders.WeightsUnavailable, match='request access on https://huggingface.co/MahmoodLab/conchv1_5'):
        encoders.hub_file('MahmoodLab/conchv1_5', 'pytorch_model_vision.bin')
    assert encoders.hub_file('any/repo', 'file.bin', weights='/local/file.bin') == '/local/file.bin'


# --- tissue ---------------------------------------------------------------------------------

class Properties(FakeSlide):
    def __init__(self, properties, **kwargs):
        super().__init__((1000, 1000), (1,), **kwargs)
        self.properties = properties


@pytest.mark.parametrize('properties, mpp', [
    ({'openslide.mpp-x': '0.2527'}, 0.2527),
    ({'aperio.MPP': '0.499'}, 0.499),
    ({'openslide.mpp-x': 'n/a', 'aperio.MPP': '0.25'}, 0.25),
    ({'tiff.XResolution': '40000', 'tiff.ResolutionUnit': 'centimeter'}, 0.25),
    ({'tiff.XResolution': '50800', 'tiff.ResolutionUnit': 'inch'}, 0.5),
])
def test_microns_per_pixel_from_the_metadata(properties, mpp):
    assert tissue.slide_mpp(Properties(properties)) == mpp


def test_microns_per_pixel_given_or_missing():
    assert tissue.slide_mpp(Properties({}), mpp=0.3) == 0.3
    with pytest.raises(tissue.UnknownMpp):
        tissue.slide_mpp(Properties({'tiff.XResolution': '1'}))


@pytest.mark.parametrize('mpp, mag', [(0.12, 80), (0.17, 60), (0.2527, 40), (0.5, 20), (1.0, 10), (2.0, 5)])
def test_nominal_magnification(mpp, mag):
    assert tissue.nominal_magnification(mpp) == mag


def mask_with_regions():
    """A 10x mask of a 0.25 micron slide of 4000 x 3000 level-0 pixels: a ring (a region with
    a hole) and a speck smaller than the smallest region kept."""
    mask = np.zeros((750, 1000), np.uint8)
    mask[100:400, 100:400] = 1
    mask[200:300, 200:300] = 0              # the hole of the ring
    mask[600:605, 800:805] = 1              # a speck
    return mask


def test_contours_fill_holes_and_drop_specks():
    polygons = tissue.tissue_contours(mask_with_regions(), mpp=0.25)
    assert len(polygons) == 1
    minx, miny, maxx, maxy = polygons[0].bounds
    assert (minx, miny) == pytest.approx((400, 400), abs=8) and (maxx, maxy) == pytest.approx((1600, 1600), abs=8)
    assert not polygons[0].interiors, 'the hole counts as tissue'


def test_the_grid_keeps_the_tiles_that_touch_the_tissue_column_by_column():
    polygons = tissue.tissue_contours(mask_with_regions(), mpp=0.25)
    grid = TileGrid(256, 2.0)                       # 512 level-0 pixels a tile
    coords = tissue.grid_tiles(polygons, 4000, 3000, grid)
    assert coords.tolist() == [[x, y] for x in (0, 512, 1024, 1536) for y in (0, 512, 1024, 1536)]
    assert tissue.grid_tiles([], 4000, 3000, grid).shape == (0, 2)


class ColourSegmenter(torch.nn.Module):
    """Tissue wherever a tile is darker than white."""
    input_size, threshold = 512, 0.5

    def __init__(self):
        super().__init__()
        self.transform = to_tensor

    def forward(self, batch):
        return (batch.mean(1) < 0.9).to(torch.uint8)


class TissueSlide(FakeSlide):
    """A 40x slide of 8192 x 6144 level-0 pixels, white but for a square of tissue."""

    def __init__(self, square=(2048, 1024, 4096, 3072)):
        super().__init__((8192, 6144), (1, 4, 16))
        self.properties = {'openslide.mpp-x': '0.25'}
        self.square = square

    def read_region(self, location, level, size):
        self.reads.append((location, level, size))
        d = self.level_downsamples[level]
        x0, y0, x1, y1 = self.square
        image = np.full((size[1], size[0], 4), 255, np.uint8)
        xs = location[0] + np.arange(size[0]) * d
        ys = location[1] + np.arange(size[1]) * d
        inside = ((ys >= y0) & (ys < y1))[:, None] & ((xs >= x0) & (xs < x1))[None, :]
        image[inside, :3] = (180, 90, 160)
        return Image.fromarray(image, 'RGBA')


def test_segmentation_reads_10x_tiles_and_stitches_their_masks():
    slide = TissueSlide()
    mask = tissue.segment(slide, ColourSegmenter(), mpp=0.25)
    assert mask.shape == (1536, 2048)
    assert {r[1:] for r in slide.reads} == {(1, (512, 512))}, '512 px tiles at 10x, read at 10x'
    assert len(slide.reads) == 4 * 3
    expected = np.zeros_like(mask)
    expected[256:768, 512:1024] = 1
    assert np.array_equal(mask > 0, expected > 0)


def test_tissue_grid_of_a_slide():
    times = {}
    coords, grid, mask = tissue.tissue_grid(TissueSlide(), segmenter=ColourSegmenter(), times=times,
                                           return_mask=True)
    assert grid == TileGrid(256, 2.0) and mask.shape == (1536, 2048)
    inside = [[x, y] for x in range(2048, 4096, 512) for y in range(1024, 3072, 512)]
    assert all(tile in coords.tolist() for tile in inside), 'every tile on the tissue square'
    assert len(coords) <= (len(range(1536, 4097, 512)) * len(range(512, 3073, 512))), \
        'and only the tiles that touch it'
    assert np.array_equal(coords, coords[np.lexsort((coords[:, 1], coords[:, 0]))]), 'column by column'
    assert set(times) == {'load_segmenter', 'segmentation', 'grid'}


# --- ixtli-extract --------------------------------------------------------------------------

@pytest.fixture
def slide(tmp_path, monkeypatch):
    fake = TissueSlide()
    monkeypatch.setattr(tissue.openslide, 'OpenSlide', lambda path: fake)
    path = tmp_path / 'slides' / 'slide-1.svs'
    path.parent.mkdir()
    path.write_bytes(b'')
    return str(path)


def test_extract_a_slide(slide, tmp_path):
    encoder = colour_encoder()
    out = tmp_path / 'features' / 'slide-1.h5'
    times = {}
    coords, features = extract.extract_slide(slide, encoder, out=str(out), segmenter=ColourSegmenter(),
                                             batch_size=5, workers=0, times=times)
    assert coords.shape == (30, 2) and features.shape == (30, 16) and set(times) == {'grid', 'features'}
    expected = encoder(read_tiles(TissueSlide(), coords, TileGrid(256, 2.0)))
    assert torch.allclose(torch.from_numpy(features), expected)
    with h5py.File(out) as f:
        assert np.array_equal(f['coords'][:], coords) and np.allclose(f['features'][:], features)
        attrs = dict(f['coords'].attrs)
        assert f['features'].attrs['encoder'] == 'colour'
    assert (attrs['patch_size'], attrs['patch_size_level0'], attrs['level0_magnification'],
            attrs['target_magnification'], attrs['name']) == (256, 512, 40, 20, 'slide-1')
    assert attrs['level_dim'].tolist() == [8192, 6144]
    on_file, grid = read_tile_grid(str(out))
    assert np.array_equal(on_file, coords) and grid == TileGrid(256, 2.0)
    assert not os.path.exists(f'{out}.partial')


def test_extract_on_given_coordinates(slide, tmp_path):
    coords_file = tmp_path / 'slide-1_patches.h5'
    with h5py.File(coords_file, 'w') as f:
        f['coords'] = np.array([[2048, 1024], [0, 0]])
        f['coords'].attrs.update({'patch_size': 256, 'patch_size_level0': 512})
    assert extract.coords_file(str(tmp_path), 'slide-1') == str(coords_file)
    coords, features = extract.extract_slide(slide, colour_encoder(), coords=str(coords_file), workers=0)
    assert coords.tolist() == [[2048, 1024], [0, 0]] and features.shape == (2, 16)
    assert not np.allclose(features[0], features[1]), 'tissue and background differ'


def test_shards_and_slide_lists(tmp_path):
    listing = tmp_path / 'slides.txt'
    listing.write_text('# slides\na.svs\n\nb.svs\n')
    assert extract.slide_paths(['c.svs'], str(listing)) == ['c.svs', 'a.svs', 'b.svs']
    items = list(range(7))
    assert extract.shard(items, '1/3') == [1, 4] and extract.shard(items, None) == items
    with pytest.raises(ValueError):
        extract.shard(items, '3/3')


def test_command_skips_slides_already_extracted(slide, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(extract, 'load_encoder', lambda name, device, weights: colour_encoder())
    monkeypatch.setattr(extract, 'HestSegmenter', lambda weights: ColourSegmenter())
    out = tmp_path / 'features'
    extract.main(['--wsi', slide, '--out', str(out), '--device', 'cpu', '--workers', '0'])
    assert 'slide-1: 30 tiles' in capsys.readouterr().out
    assert (out / 'slide-1.h5').exists()
    extract.main(['--wsi', slide, '--out', str(out), '--device', 'cpu', '--workers', '0'])
    assert '1 already extracted, 0 to extract' in capsys.readouterr().out
