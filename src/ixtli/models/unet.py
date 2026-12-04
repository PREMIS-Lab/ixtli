"""Selector networks: U-Nets that map a thumbnail to one score per grid cell.

Both networks take an RGB image in [0, 1] and return a single-channel logit map, resized to
``out_size x out_size`` when given and to the input size otherwise. The score of a tile is
the map read at the tile's grid cell (``ixtli.data.slides.tile_cells``).

``ResNetUNet`` is the selector of ixtli: a ResNet-34 encoder initialised from ImageNet
(He et al., 2016), as in TernausNet (Iglovikov and Shvets, 2018), and a randomly
initialised decoder. ``SimpleUNet`` is a four-level U-Net (Ronneberger et al., 2015) from
random weights, used as an ablation.

References
----------
He, K. et al. Deep residual learning for image recognition. CVPR 2016.
Iglovikov, V., Shvets, A. TernausNet: U-Net with VGG11 encoder pre-trained on ImageNet for
image segmentation. arXiv:1801.05746, 2018.
Ronneberger, O. et al. U-Net: convolutional networks for biomedical image segmentation.
MICCAI 2015.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

UNET_ARCHS = ('resnet34', 'simple')


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by batch normalisation and ReLU."""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        mid_channels = mid_channels or out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Up(nn.Module):
    """Bilinear upsampling by two, concatenation with the skip connection, DoubleConv."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        dy, dx = x2.size(2) - x1.size(2), x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    """1x1 convolution to the output channels."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


def _resize(logits, size):
    return F.interpolate(logits, size=size, mode='bilinear', align_corners=False)


class SimpleUNet(nn.Module):
    """Four-level U-Net with ``base_ch`` channels at full resolution, from random weights.

    Parameters
    ----------
    base_ch : int
        Channels of the first level; each level doubles them.
    dropout : float
        Channel dropout at the bottleneck.
    out_size : int, optional
        Side of the output map.
    """

    def __init__(self, n_channels=3, n_classes=1, base_ch=32, dropout=0.3, out_size=None):
        super().__init__()
        self.out_size = out_size
        c = base_ch
        self.inc = DoubleConv(n_channels, c)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c, c * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c * 2, c * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c * 4, c * 8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c * 8, c * 8))
        self.dropout = nn.Dropout2d(p=dropout)
        self.up1 = Up(c * 16, c * 4)
        self.up2 = Up(c * 8, c * 2)
        self.up3 = Up(c * 4, c)
        self.up4 = Up(c * 2, c)
        self.outc = OutConv(c, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.dropout(self.down4(x4))
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return _resize(logits, (self.out_size, self.out_size)) if self.out_size else logits


class _DecoderBlock(nn.Module):
    """Upsampling to the skip connection's size, concatenation, DoubleConv."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = _resize(x, skip.shape[-2:])
        return self.conv(torch.cat([skip, x], dim=1))


class ResNetUNet(nn.Module):
    """U-Net with a ResNet-34 encoder (torchvision) and a four-level decoder.

    The input is normalised with the ImageNet mean and standard deviation inside the
    network. The encoder has strides 2, 4, 8, 16 and 32; the decoder ends at half the input
    resolution, and the logit map is resized to ``out_size`` (or to the input size).

    Parameters
    ----------
    pretrained : bool
        Initialise the encoder from ImageNet. Pass False when a trained checkpoint is
        loaded on top.
    dropout : float
        Channel dropout on the deepest encoder features.
    out_size : int, optional
        Side of the output map.
    """

    def __init__(self, n_classes=1, out_size=None, pretrained=True, dropout=0.3):
        super().__init__()
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = models.resnet34(weights=weights)
        self.out_size = out_size
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)         # 64 channels, 1/2
        self.pool = r.maxpool
        self.enc1, self.enc2 = r.layer1, r.layer2                  # 64 at 1/4, 128 at 1/8
        self.enc3, self.enc4 = r.layer3, r.layer4                  # 256 at 1/16, 512 at 1/32
        self.dropout = nn.Dropout2d(p=dropout)
        self.dec4 = _DecoderBlock(512, 256, 256)
        self.dec3 = _DecoderBlock(256, 128, 128)
        self.dec2 = _DecoderBlock(128, 64, 64)
        self.dec1 = _DecoderBlock(64, 64, 32)
        self.outc = OutConv(32, n_classes)

    def forward(self, x):
        size = x.shape[-2:]
        x = (x - self.mean) / self.std
        s0 = self.stem(x)
        e1 = self.enc1(self.pool(s0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.dropout(self.enc4(e3))
        d = self.dec4(e4, e3)
        d = self.dec3(d, e2)
        d = self.dec2(d, e1)
        d = self.dec1(d, s0)
        logits = self.outc(d)
        return _resize(logits, (self.out_size, self.out_size) if self.out_size else size)


def build_unet(arch='resnet34', out_size=None, pretrained=True):
    """Selector network by name (``resnet34`` or ``simple``).

    ``pretrained`` applies to the ResNet-34 encoder only.
    """
    if arch == 'resnet34':
        return ResNetUNet(n_classes=1, out_size=out_size, pretrained=pretrained)
    if arch == 'simple':
        return SimpleUNet(n_channels=3, n_classes=1, out_size=out_size)
    raise ValueError(f'unknown U-Net architecture {arch!r}; expected one of {UNET_ARCHS}')
