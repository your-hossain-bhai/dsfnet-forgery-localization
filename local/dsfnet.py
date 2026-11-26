"""DSF-Net: Dual-Stream Spatial-Frequency Network for image forgery localization.

Plug-in for thesis_lib.py. `import dsfnet` registers configs R0-R4 and patches
thesis_lib.build_model and thesis_lib.seg_loss, so train_run / evaluate / thesis_eval
work unchanged. Existing configs A-H keep their exact old behaviour.

  R0  ResNet-34 encoder + 8x8 block-DCT branch, concat fusion at 1/8, 1/16   (base model)
  R1  R0 + boundary (edge) auxiliary loss
  R2  R0 + fixed SRM noise-residual stream fused at 1/4, 1/8
  R3  R0 + DCT fused at three scales (1/8, 1/16, 1/32)
  R4  full DSF-Net = R0 + edge loss + SRM stream + 3-scale DCT
  M0-M4  the same five variants on a MobileNetV3-Large encoder (mid-size, ~3-5 M params)

Run `python dsfnet.py` first: it builds every config, runs a forward/backward pass
and prints parameter counts (smoke test).
"""
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights, mobilenet_v3_large, MobileNet_V3_Large_Weights

import thesis_lib as TL
from thesis_lib import BlockDCT, cbr, dwsep, DecoderBlock, MEAN, STD, HP, CONFIGS

DSF_CONFIGS = {
    "R0": dict(fusion="concat", width=64, desc="DSF base: ResNet-34 + DCT concat @1/8,1/16",
               edge=False, srm=False, dct_scales=(8, 16)),
    "R1": dict(fusion="concat", width=64, desc="R0 + boundary loss",
               edge=True, srm=False, dct_scales=(8, 16)),
    "R2": dict(fusion="concat", width=64, desc="R0 + SRM noise stream @1/4,1/8",
               edge=False, srm=True, dct_scales=(8, 16)),
    "R3": dict(fusion="concat", width=64, desc="R0 + DCT @1/8,1/16,1/32",
               edge=False, srm=False, dct_scales=(8, 16, 32)),
    "R4": dict(fusion="concat", width=64, desc="DSF-Net full: edge + SRM + 3-scale DCT",
               edge=True, srm=True, dct_scales=(8, 16, 32)),
}
for _k in list(DSF_CONFIGS):
    DSF_CONFIGS[_k]["encoder"] = "resnet34"
    _m = dict(DSF_CONFIGS[_k]); _m["encoder"] = "mnv3l"; _m["width"] = 48
    _m["desc"] = _m["desc"].replace("ResNet-34", "MobileNetV3-Large").replace("R0", "M0")
    DSF_CONFIGS["M" + _k[1:]] = _m            # M0-M4: same variants on MobileNetV3-Large (~3-5 M params)
CONFIGS.update(DSF_CONFIGS)
EDGE_WEIGHT = 0.5
_EDGE_STASH = {"logits": None}       # filled by DSFNet.forward in train mode only


def srm_kernels():
    k1 = np.array([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0],
                   [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]], np.float32) / 4.0
    k2 = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                   [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12.0
    k3 = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0],
                   [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 2.0
    w = np.zeros((3, 3, 5, 5), np.float32)
    for o, k in enumerate((k1, k2, k3)):
        for c in range(3):
            w[o, c] = k / 3.0                       # same filter on R, G, B, averaged
    return torch.tensor(w)


class SRM(nn.Module):
    """Fixed SRM high-pass filters on the 0-255 RGB image, truncated to [-3, 3]."""
    def __init__(self):
        super().__init__()
        self.register_buffer("w", srm_kernels())

    def forward(self, x_norm):
        with torch.autocast("cuda", enabled=False):
            rgb = (x_norm.float() * STD.to(x_norm.device) + MEAN.to(x_norm.device)) * 255.0
            return F.conv2d(rgb, self.w, padding=2).clamp(-3, 3) / 3.0


class DSFNet(nn.Module):
    def __init__(self, width=64, pretrained=True, edge=False, srm=False, dct_scales=(8, 16), encoder="resnet34"):
        super().__init__()
        self.encoder_name = encoder
        if encoder == "resnet34":
            r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)      # 1/4
            self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])  # 1/4 .. 1/32
            chans = [64, 128, 256, 512]
        elif encoder == "mnv3l":
            f = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None).features
            # strides: f[0:4] -> 1/4 (24 ch), f[4:7] -> 1/8 (40), f[7:13] -> 1/16 (112), f[13:17] -> 1/32 (960)
            self.stem = nn.Identity()
            self.layers = nn.ModuleList([f[0:4], f[4:7], f[7:13], f[13:17]])
            chans = [24, 40, 112, 960]
        else:
            raise ValueError(encoder)
        self.fusion_kind = "concat"
        self.proj = nn.ModuleList([nn.Conv2d(c, width, 1) for c in chans])
        self.decode = nn.ModuleList([DecoderBlock(2 * width, width) for _ in range(3)])
        self.head = nn.Conv2d(width, 1, 1)
        self.dct_scales = tuple(dct_scales)
        self.dct = BlockDCT()
        self.f8 = nn.Sequential(cbr(63, width), dwsep(width, width))
        self.f16 = dwsep(width, width, stride=2)
        self.f32 = dwsep(width, width, stride=2) if 32 in self.dct_scales else None
        self.mix = nn.ModuleDict({str(s): cbr(2 * width, width) for s in self.dct_scales})
        self.use_srm = srm
        if srm:
            self.srm = SRM()
            self.s4 = nn.Sequential(cbr(3, 32, 3), nn.MaxPool2d(2), cbr(32, 32, 3), nn.MaxPool2d(2),
                                    cbr(32, width, 3))                       # 1/4
            self.s8 = dwsep(width, width, stride=2)                          # 1/8
            self.smix4 = cbr(2 * width, width)
            self.smix8 = cbr(2 * width, width)
        self.use_edge = edge
        if edge:
            self.edge_head = nn.Sequential(cbr(width, width // 2, 3), nn.Conv2d(width // 2, 1, 1))

    def encode(self, x):
        z = self.stem(x); out = []
        for layer in self.layers:
            z = layer(z); out.append(z)
        return out

    def forward(self, x):
        feats = [p(z) for p, z in zip(self.proj, self.encode(x))]          # 1/4,1/8,1/16,1/32
        f = {8: self.f8(self.dct(x))}
        f[16] = self.f16(f[8])
        if self.f32 is not None:
            f[32] = self.f32(f[16])
        idx = {4: 0, 8: 1, 16: 2, 32: 3}
        for s in self.dct_scales:
            i = idx[s]
            assert f[s].shape[-2:] == feats[i].shape[-2:], (s, f[s].shape, feats[i].shape)
            feats[i] = self.mix[str(s)](torch.cat([feats[i], f[s]], 1))
        if self.use_srm:
            n4 = self.s4(self.srm(x)); n8 = self.s8(n4)
            feats[0] = self.smix4(torch.cat([feats[0], n4], 1))
            feats[1] = self.smix8(torch.cat([feats[1], n8], 1))
        z = feats[-1]
        for block, skip in zip(self.decode, reversed(feats[:-1])):
            z = F.interpolate(z, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            z = block(torch.cat([z, skip], 1))
        if self.use_edge and self.training:
            _EDGE_STASH["logits"] = F.interpolate(self.edge_head(z), size=x.shape[-2:],
                                                  mode="bilinear", align_corners=False)
        return F.interpolate(self.head(z), size=x.shape[-2:], mode="bilinear", align_corners=False)


def edge_target(y, k=5):
    dil = F.max_pool2d(y, k, 1, k // 2)
    ero = -F.max_pool2d(-y, k, 1, k // 2)
    return (dil - ero).clamp(0, 1)


_base_build_model = TL.build_model
_base_seg_loss = TL.seg_loss


def build_model(cfg, pretrained=True, encoder=None, width=None):
    # LOCAL CHANGE: accept the encoder/width kwargs of the local thesis_lib.build_model
    # (train_run calls build_model(cfg, encoder=..., width=...)). DSF configs ignore them.
    if cfg in DSF_CONFIGS:
        c = DSF_CONFIGS[cfg]
        return DSFNet(c["width"], pretrained, c["edge"], c["srm"], c["dct_scales"], c["encoder"])
    return _base_build_model(cfg, pretrained, encoder=encoder, width=width)


def seg_loss(logits, y, labels):
    loss, bce, dice = _base_seg_loss(logits, y, labels)
    e = _EDGE_STASH["logits"]; _EDGE_STASH["logits"] = None
    if e is not None and e.shape == logits.shape:
        man = labels.bool()
        if man.any():
            t = edge_target(y[man].float())
            el = F.binary_cross_entropy_with_logits(e[man].float(), t, pos_weight=torch.tensor(5.0, device=t.device))
            loss = loss + EDGE_WEIGHT * el
    return loss, bce, dice


TL.build_model = build_model          # train_run, evaluate, thesis_eval.load_runs use these globals
TL.seg_loss = seg_loss
for _mod in ("thesis_eval", "__main__"):     # modules that did `from thesis_lib import *` earlier
    _m = sys.modules.get(_mod)
    if _m is not None and hasattr(_m, "build_model"):
        _m.build_model = build_model
        if hasattr(_m, "seg_loss"):
            _m.seg_loss = seg_loss


@torch.no_grad()
def predict_tta(model, x):
    """Test-time augmentation: mean logit of the image and its horizontal flip."""
    return 0.5 * (model(x) + torch.flip(model(torch.flip(x, dims=[3])), dims=[3]))


def smoke(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(2, 3, 512, 512, device=device)
    y = (torch.rand(2, 1, 512, 512, device=device) > 0.9).float()
    lab = torch.tensor([1, 0], device=device)
    for cfg in DSF_CONFIGS:
        m = build_model(cfg, pretrained=False).to(device).train()
        m.dct.mu.zero_(); m.dct.sd.fill_(1.0)
        out = m(x)
        loss, _, _ = TL.seg_loss(out, y, lab)
        loss.backward()
        assert out.shape == (2, 1, 512, 512) and torch.isfinite(loss)
        m.eval(); assert predict_tta(m, x).shape == out.shape
        print(f"{cfg}: params {TL.n_params(m)[0]:,} | loss {float(loss):.4f} | OK")
    print("DSF-Net smoke test PASSED")


if __name__ == "__main__":
    smoke(sys.argv[1] if len(sys.argv) > 1 else None)
