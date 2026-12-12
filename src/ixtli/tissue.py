"""Tissue segmentation and the tile grid of a whole-slide image.

The tile grid of the paper's preprocessing (TRIDENT's) is laid again from the slide file:

1. **Segmentation.** The slide is read at 10x (1 micron per pixel) in 512 px tiles, and a
   DeepLabV3-ResNet50 trained for tissue segmentation on HEST (MahmoodLab/hest-tissue-seg)
   labels each pixel; a pixel is tissue when its probability exceeds 0.5.
2. **Contours.** The mask is reduced to 2000 rows, and the outer contours of its regions are
   traced. A region is kept when its area, less that of its holes, exceeds 1000 pixels of the
   reduced mask; its holes count as tissue.
3. **Grid.** The tiles of ``patch_size`` pixels at ``magnification`` cover the whole slide
   from its corner, without overlap, and those that touch a contour, simplified to a quarter
   of a tile, are kept.

The tiles are listed column by column (by x, then y), the order of the paper's feature files,
so that with the same seed a run draws the same tiles as on them. A tile's level-0 size comes
from the slide's magnification, rounded to 5x, 10x, 20x, 40x, 60x or 80x from its microns per
pixel, so that a tile covers the same tissue as in the paper's files.

The segmenter's weights are not part of ixtli: they are downloaded from the Hugging Face Hub
on first use (``deeplabv3_seg_v4.ckpt``, under CC BY-NC-SA 4.0), or read from ``weights=``.

Usage::

    from ixtli.tissue import tissue_grid

    coords, grid = tissue_grid('SLIDE.svs', device='cuda')    # level-0 (x, y), TileGrid
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from ixtli.data.slides import TileGrid, tile_level
from ixtli.encoders import IMAGENET_MEAN, IMAGENET_STD, MissingDependency, hub_file
from ixtli.utils.openslide import openslide

# The settings of the paper's preprocessing.
SEGMENTATION_MPP, SEGMENTATION_TILE = 1.0, 512      # 10x, 512 px tiles
MASK_ROWS, MIN_AREA = 2000, 1000                     # rows of the reduced mask; pixels of it
TILE_MAGNIFICATION, TILE_SIZE = 20, 256
MPP_KEYS = ('openslide.mpp-x', 'openslide.mirax.MPP', 'aperio.MPP')


def _cv2():
    try:
        import cv2
    except ModuleNotFoundError as e:
        raise MissingDependency('the tissue segmentation needs OpenCV: '
                                'pip install opencv-python-headless') from e
    return cv2


def _shapely():
    try:
        import shapely
    except ModuleNotFoundError as e:
        raise MissingDependency('the tile grid needs shapely: pip install shapely') from e
    return shapely


class UnknownMpp(ValueError):
    """The slide's metadata give no microns per pixel."""


def slide_mpp(slide, mpp=None):
    """Microns per pixel at level 0 of an open slide: ``mpp`` if given, else from its metadata
    (OpenSlide's ``mpp-x``, MIRAX's or Aperio's, else the TIFF resolution), to 4 decimals.

    Raises
    ------
    UnknownMpp
        If the metadata give none.
    """
    if mpp is not None:
        return float(mpp)
    props = slide.properties
    for key in MPP_KEYS:
        try:
            return round(float(props[key]), 4)
        except (KeyError, ValueError):
            continue
    resolution, unit = props.get('tiff.XResolution'), (props.get('tiff.ResolutionUnit') or '').lower()
    microns = {'centimeter': 1e4, 'inch': 25400.0}.get(unit)
    if resolution and microns:
        try:
            return round(microns / float(resolution), 4)
        except (ValueError, ZeroDivisionError):
            pass
    raise UnknownMpp('the slide gives no microns per pixel; give them (mpp=, --mpp)')


def nominal_magnification(mpp):
    """The nominal magnification of a level-0 pixel size, as TRIDENT rounds it: 80x below
    0.16 microns, 60x below 0.2, 40x below 0.3, 20x below 0.6, 10x below 1.2, 5x below 2.4."""
    for limit, mag in ((0.16, 80), (0.2, 60), (0.3, 40), (0.6, 20), (1.2, 10), (2.4, 5)):
        if mpp < limit:
            return mag
    raise ValueError(f'{mpp} microns per pixel: too coarse for a whole-slide image')


class HestSegmenter(nn.Module):
    """The tissue segmenter of the paper's preprocessing: a DeepLabV3-ResNet50 with two classes,
    trained on HEST by its authors (MahmoodLab/hest-tissue-seg), on 512 px tiles at 10x.

    ``segmenter(batch)`` gives the tissue mask [B, H, W] (uint8) of a batch of prepared tiles.
    """

    input_size, mpp, threshold = SEGMENTATION_TILE, SEGMENTATION_MPP, 0.5

    def __init__(self, weights=None):
        super().__init__()
        from torchvision.models.segmentation import deeplabv3_resnet50

        self.model = deeplabv3_resnet50(weights=None, weights_backbone=None)
        self.model.classifier[4] = nn.Conv2d(256, 2, kernel_size=1, stride=1)
        path = hub_file('MahmoodLab/hest-tissue-seg', 'deeplabv3_seg_v4.ckpt', weights)
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state = {key.replace('model.', ''): value
                 for key, value in checkpoint.get('state_dict', checkpoint).items() if 'aux' not in key}
        self.model.load_state_dict(state)
        self.eval()
        self.transform = transforms.Compose([transforms.ToTensor(),
                                             transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def forward(self, batch):
        probability = self.model(batch)['out'].softmax(dim=1)[:, 1]
        return (probability > self.threshold).to(torch.uint8)


def _read_segmentation_tiles(slide, xs, ys, mpp, size):
    """The 10x tiles at level-0 ``(xs, ys)``, read as TRIDENT's segmentation reads them: from
    the level of :func:`ixtli.data.slides.tile_level`, converted to RGB and resized to ``size``
    with OpenCV's bilinear filter."""
    cv2 = _cv2()
    downsample = SEGMENTATION_MPP / mpp
    level = tile_level([float(d) for d in slide.level_downsamples], downsample)
    side = round(round(size * downsample) / int(slide.level_downsamples[level]))
    tiles = []
    for x, y in zip(xs, ys):
        tile = np.asarray(slide.read_region((int(x), int(y)), level, (side, side)).convert('RGB'))
        tiles.append(cv2.resize(tile, (size, size))[:, :, :3])
    return tiles


@torch.inference_mode()
def segment(slide, segmenter, mpp, device='cpu', batch_size=16):
    """The tissue mask of a slide at 10x (1 micron per pixel).

    Parameters
    ----------
    slide : openslide.OpenSlide
    segmenter : HestSegmenter
        On ``device``.
    mpp : float
        Microns per level-0 pixel.

    Returns
    -------
    ndarray of uint8, shape (round(height * mpp), round(width * mpp))
        Nonzero on tissue.
    """
    size = segmenter.input_size
    width, height = slide.dimensions
    reduction = mpp / SEGMENTATION_MPP
    mask_w, mask_h = int(round(width * reduction)), int(round(height * reduction))
    mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
    step = round(size * SEGMENTATION_MPP / mpp)
    cols, rows = math.ceil(width / step), math.ceil(height / step)
    xs = np.repeat(np.arange(cols) * step, rows)
    ys = np.tile(np.arange(rows) * step, cols)
    dev = torch.device(device)
    precision = torch.float16 if dev.type == 'cuda' else torch.float32
    for first in range(0, len(xs), batch_size):
        bx, by = xs[first:first + batch_size], ys[first:first + batch_size]
        tiles = _read_segmentation_tiles(slide, bx, by, mpp, size)
        batch = torch.stack([segmenter.transform(t) for t in tiles]).to(dev)
        with torch.autocast(dev.type, dtype=precision, enabled=precision != torch.float32):
            predictions = segmenter(batch).cpu().numpy()
        x0 = np.clip(np.round(bx * reduction).astype(int), 0, mask_w - 1)
        y0 = np.clip(np.round(by * reduction).astype(int), 0, mask_h - 1)
        x1, y1 = np.clip(x0 + size, 0, mask_w), np.clip(y0 + size, 0, mask_h)
        for p, (a, b, c, d) in zip(predictions, zip(x0, x1, y0, y1)):
            if a < b and c < d:
                mask[c:d, a:b] += p[:d - c, :b - a]
    return mask


def tissue_contours(mask, mpp):
    """The tissue regions of a 10x mask (:func:`segment`) as polygons in level-0 pixels.

    The mask is reduced to :data:`MASK_ROWS` rows with OpenCV's bilinear filter, and the outer
    contours of its regions are traced. A region is kept when its area, less that of its
    holes, exceeds :data:`MIN_AREA` pixels of the reduced mask; its holes are filled.

    Returns
    -------
    list of shapely.Polygon
    """
    cv2, shapely = _cv2(), _shapely()
    mask = (mask > 0).astype(np.uint8) * 255
    scale = MASK_ROWS / mask.shape[0]
    small = cv2.resize(mask, (round(mask.shape[1] * scale), round(mask.shape[0] * scale)))
    contours, hierarchy = cv2.findContours(small, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    parents = hierarchy[0][:, 3]
    to_level0 = 1 / (mpp / SEGMENTATION_MPP) / scale
    polygons = []
    for i in np.flatnonzero(parents == -1):
        holes = np.flatnonzero(parents == i)
        area = cv2.contourArea(contours[i]) - sum(cv2.contourArea(contours[j]) for j in holes)
        if area <= 0 or area <= MIN_AREA:
            continue
        points = np.array(contours[i][:, 0] * to_level0, dtype=np.int32)
        polygons.append(valid_polygon(shapely.Polygon(points)))
    return polygons


def valid_polygon(polygon):
    """``polygon``, or, for a contour that crosses itself, the first valid polygon of its
    buffers by 0, 0.1, -0.1 and 0.2 pixels (TRIDENT's repair), else shapely's repair."""
    if polygon.is_valid:
        return polygon
    shapely = _shapely()
    for distance in (0, 0.1, -0.1, 0.2):
        repaired = polygon.buffer(distance)
        if isinstance(repaired, shapely.Polygon) and repaired.is_valid:
            return repaired
    return shapely.make_valid(polygon)


def grid_tiles(polygons, width, height, grid):
    """The tiles of ``grid`` over a ``width`` x ``height`` slide that touch the tissue.

    The tiles cover the slide from (0, 0) without overlap; a tile is kept when its square
    intersects a polygon, each simplified with a tolerance of a quarter of a tile
    (``grid.patch_size / 4`` level-0 pixels, as TRIDENT's patcher).

    Returns
    -------
    ndarray of int64, shape (N, 2)
        Level-0 ``(x, y)`` of the tiles' top-left corners, column by column (by x, then y).
    """
    shapely = _shapely()
    step = round(grid.patch_size * grid.downsample)
    if not polygons:
        return np.zeros((0, 2), dtype=np.int64)
    simplified = [p.simplify(grid.patch_size / 4, preserve_topology=True) for p in polygons]
    cols, rows = math.ceil(width / step), math.ceil(height / step)
    cx, cy = np.meshgrid(np.arange(cols, dtype=np.int64) * step, np.arange(rows, dtype=np.int64) * step,
                         indexing='ij')
    coords = np.stack([cx.ravel(), cy.ravel()], 1)
    near = np.zeros(len(coords), dtype=bool)
    for p in simplified:
        minx, miny, maxx, maxy = p.bounds
        near |= ((coords[:, 0] >= minx - step) & (coords[:, 0] <= maxx + step)
                 & (coords[:, 1] >= miny - step) & (coords[:, 1] <= maxy + step))
    candidates = coords[near]
    boxes = shapely.box(candidates[:, 0], candidates[:, 1], candidates[:, 0] + step, candidates[:, 1] + step)
    tissue = shapely.union_all(simplified)
    keep = shapely.intersects(boxes, tissue)
    return candidates[keep]


def tissue_grid(wsi, device='cpu', segmenter=None, magnification=TILE_MAGNIFICATION,
                patch_size=TILE_SIZE, mpp=None, batch_size=16, times=None, return_mask=False):
    """The tile grid of a slide on its tissue, with the settings of the paper's preprocessing.

    Parameters
    ----------
    wsi : str or openslide.OpenSlide
    device : str
        Where the segmenter runs.
    segmenter : HestSegmenter or None
        Loaded once for many slides; None loads it (its weights from the Hub).
    magnification : int
        Of the tiles (20, the paper's).
    patch_size : int
        Side of a tile, in pixels at ``magnification`` (256, the paper's).
    mpp : float or None
        Microns per level-0 pixel, for a slide whose metadata lack it.
    times : dict or None
        Receives the seconds to load the segmenter (``load_segmenter``), to segment the tissue
        (``segmentation``) and to lay the tiles (``grid``).
    return_mask : bool
        Also return the 10x tissue mask.

    Returns
    -------
    coords : ndarray of int64, shape (N, 2)
        Level-0 ``(x, y)`` of the tiles' top-left corners, column by column.
    grid : TileGrid
        ``patch_size`` and the level-0 pixels per target pixel, from the slide's nominal
        magnification (:func:`nominal_magnification`).
    mask : ndarray of uint8
        Only with ``return_mask``.
    """
    times = {} if times is None else times
    own = not hasattr(wsi, 'read_region')
    slide = openslide.OpenSlide(str(wsi)) if own else wsi
    try:
        start = time.perf_counter()
        if segmenter is None:
            segmenter = HestSegmenter()
        segmenter = segmenter.to(device)
        times['load_segmenter'] = time.perf_counter() - start
        level0_mpp = slide_mpp(slide, mpp)
        start = time.perf_counter()
        mask = segment(slide, segmenter, level0_mpp, device, batch_size)
        times['segmentation'] = time.perf_counter() - start
        start = time.perf_counter()
        grid = TileGrid(patch_size, nominal_magnification(level0_mpp) / magnification)
        width, height = slide.dimensions
        coords = grid_tiles(tissue_contours(mask, level0_mpp), width, height, grid)
        times['grid'] = time.perf_counter() - start
    finally:
        if own:
            slide.close()
    return (coords, grid, mask) if return_mask else (coords, grid)
