"""RRDBNet (ESRGAN generator) as used by Real-ESRGAN, re-implemented for inference only.

Architecture follows xinntao/BasicSR (Apache-2.0) / Real-ESRGAN (BSD-3-Clause); only the layers
needed to load the official ``RealESRGAN_x4plus*.pth`` weights (scale 4, no pixel-unshuffle).
Self-contained (torch only), so the GPU job needs no other dependency. Experiment E step 0.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RDB(nn.Module):
    def __init__(self, nf: int = 64, gc: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class _RRDB(nn.Module):
    def __init__(self, nf: int = 64, gc: int = 32) -> None:
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = _RDB(nf, gc), _RDB(nf, gc), _RDB(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, nb: int, nf: int = 64, gc: int = 32) -> None:
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[_RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        fea = self.conv_first(x)
        fea = fea + self.conv_body(self.body(fea))
        fea = self.lrelu(self.conv_up1(F.interpolate(fea, scale_factor=2, mode="nearest")))
        fea = self.lrelu(self.conv_up2(F.interpolate(fea, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(fea)))


NB = {"realesrgan_x4plus": 23, "realesrgan_anime6b": 6}
WEIGHTS = {
    "realesrgan_x4plus": "RealESRGAN_x4plus.pth",
    "realesrgan_anime6b": "RealESRGAN_x4plus_anime_6B.pth",
}


def load(name: str, weights_dir, device: str) -> RRDBNet:
    net = RRDBNet(NB[name])
    sd = torch.load(f"{weights_dir}/{WEIGHTS[name]}", map_location="cpu", weights_only=True)
    net.load_state_dict(sd.get("params_ema", sd.get("params", sd)), strict=True)
    return net.eval().to(device)


@torch.no_grad()
def upscale_gray(net: RRDBNet, gray, device: str, tile: int = 400, pad: int = 10):
    """uint8 (H, W) -> uint8 (4H, 4W) gray (the net sees the gray page as 3 equal channels)."""
    import numpy as np

    h, w = gray.shape
    x = torch.from_numpy(gray.astype("float32") / 255.0)[None, None].repeat(1, 3, 1, 1)
    out = torch.zeros(1, 3, 4 * h, 4 * w)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            ya, yb = max(y0 - pad, 0), min(y0 + tile + pad, h)
            xa, xb = max(x0 - pad, 0), min(x0 + tile + pad, w)
            t = net(x[:, :, ya:yb, xa:xb].to(device)).clamp(0, 1).cpu()
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            out[:, :, 4 * y0 : 4 * y1, 4 * x0 : 4 * x1] = t[
                :, :, 4 * (y0 - ya) : 4 * (y1 - ya), 4 * (x0 - xa) : 4 * (x1 - xa)
            ]
    return (out[0].mean(0).numpy() * 255.0 + 0.5).astype(np.uint8)
