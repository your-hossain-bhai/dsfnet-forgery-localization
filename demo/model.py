"""DSF-Net (variant M0): MobileNetV3-Large spatial stream + fixed 8x8 block-DCT stream,
concatenation fusion at 1/8 and 1/16, U-Net style decoder (width 48). 3,232,305 parameters.
Same definitions as the thesis training code (thesis_lib.py / dsfnet.py)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_large

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def dct_matrix(n=8):
    k = np.arange(n)[:, None]; x = np.arange(n)[None, :]
    c = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    c[0] /= np.sqrt(2.0)
    return c


class BlockDCT(nn.Module):
    """Fixed orthonormal 8x8 block DCT of luminance; 63 AC coefficients, signed log, standardized."""
    def __init__(self):
        super().__init__()
        c = dct_matrix(8)
        self.register_buffer("basis", torch.tensor(np.kron(c, c), dtype=torch.float32))
        self.register_buffer("mu", torch.zeros(63))
        self.register_buffer("sd", torch.ones(63))

    def forward(self, x_norm):
        rgb = (x_norm.float() * STD.to(x_norm.device) + MEAN.to(x_norm.device)) * 255.0
        y = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])[:, None] - 128.0
        b, _, h, w = y.shape
        blocks = F.unfold(y, kernel_size=8, stride=8)
        coef = torch.einsum("fp,bpl->bfl", self.basis, blocks).reshape(b, 64, h // 8, w // 8)[:, 1:]
        z = torch.sign(coef) * torch.log1p(coef.abs())
        return (z - self.mu.view(1, -1, 1, 1)) / self.sd.view(1, -1, 1, 1)


def dwsep(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False),
        nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def cbr(cin, cout, k=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DecoderBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(cbr(cin, cout, 3), cbr(cout, cout, 3))


class DSFNet(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        f = mobilenet_v3_large(weights=None).features
        self.stem = nn.Identity()
        self.layers = nn.ModuleList([f[0:4], f[4:7], f[7:13], f[13:17]])
        chans = [24, 40, 112, 960]
        self.fusion_kind = "concat"
        self.proj = nn.ModuleList([nn.Conv2d(c, width, 1) for c in chans])
        self.decode = nn.ModuleList([DecoderBlock(2 * width, width) for _ in range(3)])
        self.head = nn.Conv2d(width, 1, 1)
        self.dct_scales = (8, 16)
        self.dct = BlockDCT()
        self.f8 = nn.Sequential(cbr(63, width), dwsep(width, width))
        self.f16 = dwsep(width, width, stride=2)
        self.f32 = None
        self.mix = nn.ModuleDict({str(s): cbr(2 * width, width) for s in self.dct_scales})

    def forward(self, x):
        z = self.stem(x); feats = []
        for layer in self.layers:
            z = layer(z); feats.append(z)
        feats = [p(t) for p, t in zip(self.proj, feats)]
        f8 = self.f8(self.dct(x)); f16 = self.f16(f8)
        feats[1] = self.mix["8"](torch.cat([feats[1], f8], 1))
        feats[2] = self.mix["16"](torch.cat([feats[2], f16], 1))
        z = feats[-1]
        for block, skip in zip(self.decode, reversed(feats[:-1])):
            z = F.interpolate(z, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            z = block(torch.cat([z, skip], 1))
        return F.interpolate(self.head(z), size=x.shape[-2:], mode="bilinear", align_corners=False)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    m = DSFNet()
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval()
