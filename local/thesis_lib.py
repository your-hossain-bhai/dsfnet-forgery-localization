import os as _os
KAGGLE_INPUT = _os.environ.get("KAGGLE_INPUT", "/kaggle/input")
KAGGLE_WORKING = _os.environ.get("KAGGLE_WORKING", "/kaggle/working")
# =====================================================================
# Thesis_Final_Experiments — library cell
# Degradation-Aware Spatial–Frequency Fusion for Lightweight Image
# Forgery Localization (Muhammad Hossain, IIUC CSE)
#
# Proposal configurations (Table "Core comparisons"):
#   C  spatial only                     + post-processing augmentation
#   D  spatial + DCT, concat fusion     + augmentation
#   E  spatial + DCT, local gate        + augmentation   (proposed)
#   F  spatial + DCT, static learned gate (input-independent) + aug
#   G  spatial + DCT, squeeze-and-excitation on concat   + aug
#   H  wider spatial-only, parameter budget matched to E + aug
# A and B (no augmentation, 256 px) correspond to the earlier
# exploratory runs and are NOT retrained here.
#
# Rules enforced in code:
#   * same saved source-grouped split as all earlier runs
#   * test split is never read during training / selection
#   * checkpoint chosen on validation only:
#       score = 0.5 * (clean val F1 + seen-degradation val F1)
#   * every epoch is checkpointed; runs resume after interruption
# =====================================================================
from pathlib import Path
import os, io, json, math, time, random, hashlib, shutil, zipfile, warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------
# 0. Global constants
# ---------------------------------------------------------------------
SIZE = 512                       # evaluation canvas (input == eval grid)
THRESHOLD = 0.5                  # fixed before any test evaluation
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
WORK = Path(KAGGLE_WORKING)
RUNS_DIR = WORK / "runs"
JPEG_SUBSAMPLING = 2             # PIL: 2 = 4:2:0 chroma subsampling
INTERP = "PIL bilinear (down and up)"

# Training-time degradations (proposal §6.1)
SEEN_CONDITIONS = [
    ("jpeg", 60), ("jpeg", 75), ("jpeg", 90),
    ("resample", 0.50), ("resample", 0.75),
]

# Evaluation suite (proposal Table "Provisional conditions")
EVAL_CONDITIONS = {
    "reference":        [],
    "jpeg90":           [("jpeg", 90)],
    "jpeg75":           [("jpeg", 75)],
    "jpeg60":           [("jpeg", 60)],
    "resample0.75":     [("resample", 0.75)],
    "resample0.50":     [("resample", 0.50)],
    # held-out severity
    "jpeg45":           [("jpeg", 45)],
    "jpeg30":           [("jpeg", 30)],
    "resample0.35":     [("resample", 0.35)],
    # held-out operation
    "blur0.5":          [("blur", 0.5)],
    "blur1.0":          [("blur", 1.0)],
    "blur1.5":          [("blur", 1.5)],
    # held-out compositions (both orders)
    "resample0.50>jpeg45": [("resample", 0.50), ("jpeg", 45)],
    "jpeg45>resample0.50": [("jpeg", 45), ("resample", 0.50)],
}
CONDITION_GROUP = {
    "reference": "reference",
    "jpeg90": "seen", "jpeg75": "seen", "jpeg60": "seen",
    "resample0.75": "seen", "resample0.50": "seen",
    "jpeg45": "heldout_severity", "jpeg30": "heldout_severity",
    "resample0.35": "heldout_severity",
    "blur0.5": "heldout_operation", "blur1.0": "heldout_operation",
    "blur1.5": "heldout_operation",
    "resample0.50>jpeg45": "heldout_composition",
    "jpeg45>resample0.50": "heldout_composition",
}

CONFIGS = {
    "C": dict(fusion="none",   width=48, desc="spatial only + aug"),
    "D": dict(fusion="concat", width=48, desc="spatial + DCT, concatenation + aug"),
    "E": dict(fusion="gate",   width=48, desc="spatial + DCT, local adaptive gate + aug (proposed)"),
    "F": dict(fusion="static", width=48, desc="spatial + DCT, learned input-independent gate + aug"),
    "G": dict(fusion="se",     width=48, desc="spatial + DCT, squeeze-and-excitation + aug"),
    "H": dict(fusion="none",   width=None, desc="wider spatial only, params matched to E + aug"),
}

HP = dict(
    epochs=25, min_epochs=8, patience=6,
    batch=16, lr=2e-4, min_lr=1e-6, weight_decay=1e-2,
    warmup_epochs=1, grad_clip=1.0, amp=True, num_workers=4,
    hflip=0.5, p_clean=0.5, p_jpeg=0.25, p_resample=0.25,
    gate_bias_init=1.5,          # sigmoid(1.5)=0.82: starts close to spatial
    train_monitor_images=400,    # fixed clean train subset to measure the gap
)


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_json(obj, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float)); os.replace(tmp, path)


def save_pt(obj, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp); os.replace(tmp, path)


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# ---------------------------------------------------------------------
# 1. Data: locate CASIA2 + saved manifests, repair paths, verify split
# ---------------------------------------------------------------------
def find_casia_root(base=Path(KAGGLE_INPUT)):
    for p in base.rglob("CASIA2"):
        if p.is_dir() and (p / "Au").is_dir() and (p / "Tp").is_dir():
            return p
    for p in base.rglob("Tp"):
        if p.is_dir() and (p.parent / "Au").is_dir():
            return p.parent
    raise FileNotFoundError("CASIA2 (Au/, Tp/) not found under /kaggle/input")


def find_file(name, base=Path(KAGGLE_INPUT), must_contain=None):
    hits = sorted(p for p in base.rglob(name) if p.is_file()
                  and (must_contain is None or must_contain in str(p)))
    return hits


def build_index(root):
    idx = {}
    for p in root.rglob("*"):
        if p.is_file():
            idx.setdefault(p.name, []).append(p)
    return idx


def repair(path_str, root, index):
    if not isinstance(path_str, str) or not path_str:
        return ""
    parts = Path(path_str).parts
    if "CASIA2" in parts:
        cand = root.joinpath(*parts[parts.index("CASIA2") + 1:])
        if cand.is_file():
            return str(cand)
    hits = index.get(Path(path_str).name, [])
    if len(hits) == 1:
        return str(hits[0])
    raise FileNotFoundError(f"Cannot uniquely resolve {path_str} ({len(hits)} hits)")


def load_split(log=print):
    root = find_casia_root()
    index = build_index(root)
    tr_c = find_file("train_manifest.csv", must_contain="D_matched_spatial_dct_v1_seed42")
    va_c = find_file("validation_manifest.csv", must_contain="D_matched_spatial_dct_v1_seed42")
    full_c = find_file("full_grouped_manifest.csv")
    assert tr_c and va_c, "Attach dataset thesis-d-original-archive (D manifests)."
    assert full_c, "Attach dataset thesis-progress-backup (full_grouped_manifest.csv)."
    train = pd.read_csv(tr_c[0]); val = pd.read_csv(va_c[0])
    # full manifest: choose the copy whose train/val sets equal the D manifests
    full = None
    for c in full_c:
        f = pd.read_csv(c)
        if "split" not in f.columns:
            continue
        names = lambda d: set(d.image.map(lambda s: Path(s).name))
        if (names(f[f.split == "train"]) == names(train)
                and names(f[f.split == "validation"]) == names(val)):
            full = f; full_src = c; break
    assert full is not None, "No full_grouped_manifest matches the D train/val manifests."
    test = full[full.split == "test"].copy()
    for d in (train, val, test):
        d["image"] = [repair(s, root, index) for s in d.image]
        d["mask"] = [repair(s, root, index) if l == 1 else ""
                     for s, l in zip(d["mask"].fillna(""), d.label)]
        d.reset_index(drop=True, inplace=True)
    assert len(train) == 9847 and len(val) == 1305, (len(train), len(val))
    g_tr, g_va, g_te = set(train.group), set(val.group), set(test.group)
    assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te), "group leakage"
    h = lambda d: set(d.pixel_hash)
    assert not (h(train) & h(val)) and not (h(train) & h(test)) and not (h(val) & h(test)), "hash leakage"
    info = dict(casia_root=str(root), train_manifest=str(tr_c[0]),
                validation_manifest=str(va_c[0]), full_manifest=str(full_src),
                train=len(train), validation=len(val), test=len(test),
                train_manipulated=int(train.label.sum()),
                validation_manipulated=int(val.label.sum()),
                test_manipulated=int(test.label.sum()),
                train_sha256=sha256(tr_c[0]), validation_sha256=sha256(va_c[0]),
                full_sha256=sha256(full_src))
    log(json.dumps(info, indent=2))
    return train, val, test, info

# ---------------------------------------------------------------------
# 2. Degradations (applied AFTER mapping to the 512 canvas; mask untouched)
# ---------------------------------------------------------------------
def apply_op(img, op, val):
    if op == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(val), subsampling=JPEG_SUBSAMPLING)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if op == "resample":
        w, h = img.size
        small = img.resize((max(1, round(w * val)), max(1, round(h * val))),
                           Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BILINEAR)
    if op == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=float(val)))
    raise ValueError(op)


def apply_chain(img, chain):
    for op, val in chain:
        img = apply_op(img, op, val)
    return img


def read_mask(path, size):
    with Image.open(path) as m:
        a = np.array(m)
    if a.ndim == 3:
        a = a[..., 0]
    m = Image.fromarray(((a > 0) * 255).astype(np.uint8))
    m = m.resize((size, size), Image.Resampling.NEAREST)
    return (np.array(m) > 127).astype(np.float32)


def to_tensor(img):
    x = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
    return (x - MEAN) / STD


class ForgeryData(Dataset):
    """mode='train': random flip + random seen degradation.
    mode='eval' : deterministic chain (same pixels for every model)."""

    def __init__(self, frame, mode="eval", chain=None, per_item_chains=None):
        self.f = frame.reset_index(drop=True)
        self.mode = mode
        self.chain = chain or []
        self.per_item = per_item_chains

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        r = self.f.iloc[i]
        with Image.open(r.image) as im:
            img = im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        if int(r.label) == 1 and isinstance(r["mask"], str) and r["mask"]:
            m = read_mask(r["mask"], SIZE)
        else:
            m = np.zeros((SIZE, SIZE), np.float32)
        if self.mode == "train":
            if random.random() < HP["hflip"]:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                m = m[:, ::-1].copy()
            u = random.random()
            if u < HP["p_jpeg"]:
                img = apply_op(img, "jpeg", random.choice([60, 75, 90]))
            elif u < HP["p_jpeg"] + HP["p_resample"]:
                img = apply_op(img, "resample", random.choice([0.50, 0.75]))
        else:
            chain = self.per_item[i] if self.per_item is not None else self.chain
            img = apply_chain(img, chain)
        return to_tensor(img), torch.from_numpy(m)[None], int(r.label), i


def seen_val_chains(n):
    # deterministic, balanced assignment of one seen degradation per val image
    return [[SEEN_CONDITIONS[i % len(SEEN_CONDITIONS)]] for i in range(n)]


def worker_init(worker_id):
    s = torch.initial_seed() % 2**32
    random.seed(s); np.random.seed(s)


def make_loader(ds, batch, shuffle, seed=0, workers=None):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, generator=g,
                      num_workers=HP["num_workers"] if workers is None else workers,
                      pin_memory=True, worker_init_fn=worker_init,
                      persistent_workers=(os.environ.get("THESIS_PERSISTENT") == "1"
                                          and (HP["num_workers"] if workers is None else workers) > 0),
                      prefetch_factor=(4 if (HP["num_workers"] if workers is None else workers) > 0 else None),
                      drop_last=False)

# ---------------------------------------------------------------------
# 3. Model
# ---------------------------------------------------------------------
def dct_matrix(n=8):
    k = np.arange(n)[:, None]; x = np.arange(n)[None, :]
    c = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    c[0] /= np.sqrt(2.0)
    return c                      # orthonormal DCT-II, rows = frequencies


class BlockDCT(nn.Module):
    """Fixed orthonormal 8x8 block DCT of decoded luminance.
    Output: 63 non-DC coefficients (row-major u*8+v, DC dropped) on an H/8 grid,
    signed-log compressed and standardized with TRAIN-set channel statistics."""

    def __init__(self):
        super().__init__()
        c = dct_matrix(8)
        basis = np.kron(c, c)          # (64,64): coeff[u*8+v] = sum basis * block
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.float32))
        self.register_buffer("mu", torch.zeros(63))
        self.register_buffer("sd", torch.ones(63))

    def raw(self, x_norm):
        with torch.autocast("cuda", enabled=False):
            rgb = (x_norm.float() * STD.to(x_norm.device) + MEAN.to(x_norm.device)) * 255.0
            y = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])[:, None] - 128.0
            b, _, h, w = y.shape
            assert h % 8 == 0 and w % 8 == 0
            blocks = F.unfold(y, kernel_size=8, stride=8)          # (B,64,L)
            coef = torch.einsum("fp,bpl->bfl", self.basis, blocks)
            coef = coef.reshape(b, 64, h // 8, w // 8)[:, 1:]
            return torch.sign(coef) * torch.log1p(coef.abs())

    def forward(self, x_norm):
        z = self.raw(x_norm)
        return (z - self.mu.view(1, -1, 1, 1)) / self.sd.view(1, -1, 1, 1)


def dwsep(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False),
        nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def cbr(cin, cout, k=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Fusion(nn.Module):
    def __init__(self, kind, c, gate_bias):
        super().__init__()
        self.kind = kind
        self.override = None          # None | 'mean' | 'shuffle' | float
        self.last_alpha = None
        if kind == "concat":
            self.mix = cbr(2 * c, c)
        elif kind == "gate":
            self.g = nn.Sequential(
                nn.Conv2d(3 * c, 3 * c, 3, padding=1, groups=3 * c, bias=False),
                nn.BatchNorm2d(3 * c), nn.ReLU(inplace=True),
                nn.Conv2d(3 * c, 1, 1))
            nn.init.zeros_(self.g[-1].weight); nn.init.constant_(self.g[-1].bias, gate_bias)
            self.refine = cbr(c, c)
        elif kind == "static":
            self.logit = nn.Parameter(torch.tensor(float(gate_bias)))
            self.refine = cbr(c, c)
        elif kind == "se":
            r = max(8, (2 * c) // 4)
            self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(2 * c, r, 1),
                                    nn.ReLU(inplace=True), nn.Conv2d(r, 2 * c, 1), nn.Sigmoid())
            self.mix = cbr(2 * c, c)
        else:
            raise ValueError(kind)

    def forward(self, s, f):
        if self.kind == "concat":
            return self.mix(torch.cat([s, f], 1))
        if self.kind == "se":
            z = torch.cat([s, f], 1)
            return self.mix(z * self.se(z))
        if self.kind == "static":
            a = torch.sigmoid(self.logit).view(1, 1, 1, 1).expand(s.shape[0], 1, *s.shape[-2:])
        else:
            a = torch.sigmoid(self.g(torch.cat([s, f, (s - f).abs()], 1)))
        if self.override == "mean":
            a = a.mean(dim=(2, 3), keepdim=True).expand_as(a)
        elif self.override == "shuffle":
            b, _, h, w = a.shape
            perm = torch.randperm(h * w, device=a.device,
                                  generator=torch.Generator(device=a.device).manual_seed(0))
            a = a.flatten(2)[:, :, perm].view(b, 1, h, w)
        elif isinstance(self.override, float):
            a = torch.full_like(a, self.override)
        self.last_alpha = a.detach()
        return self.refine(a * s + (1 - a) * f)


class DecoderBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(cbr(cin, cout, 3), cbr(cout, cout, 3))


def make_encoder(name, pretrained=True):
    """Returns (sequential encoder, layer indices at 1/4,1/8,1/16,1/32, channels)."""
    tvm = __import__("torchvision.models", fromlist=["x"])
    if name == "mnv3s":
        w = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        return mobilenet_v3_small(weights=w).features, (1, 3, 8, 12), [16, 24, 48, 576]
    if name == "mnv3l":
        w = tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        return tvm.mobilenet_v3_large(weights=w).features, (3, 6, 12, 16), [24, 40, 112, 960]
    if name in ("resnet18", "resnet34", "resnet50"):
        wcls = {"resnet18": tvm.ResNet18_Weights, "resnet34": tvm.ResNet34_Weights,
                "resnet50": tvm.ResNet50_Weights}[name]
        r = getattr(tvm, name)(weights=wcls.IMAGENET1K_V1 if pretrained else None)
        seq = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool,
                            r.layer1, r.layer2, r.layer3, r.layer4)
        ch = [64, 128, 256, 512] if name != "resnet50" else [256, 512, 1024, 2048]
        return seq, (4, 5, 6, 7), ch
    raise ValueError(f"unknown encoder {name}")


class ForgeryNet(nn.Module):
    PICK = (1, 3, 8, 12)          # 1/4, 1/8, 1/16, 1/32 of MobileNetV3-Small (default)

    def __init__(self, fusion="none", width=48, pretrained=True, gate_bias=1.5,
                 encoder="mnv3s"):
        super().__init__()
        self.encoder, self.PICK, chans = make_encoder(encoder, pretrained)
        self.encoder_name = encoder
        self.fusion_kind = fusion
        self.proj = nn.ModuleList([nn.Conv2d(c, width, 1) for c in chans])
        self.decode = nn.ModuleList([DecoderBlock(2 * width, width) for _ in range(3)])
        self.head = nn.Conv2d(width, 1, 1)
        if fusion != "none":
            self.dct = BlockDCT()
            self.f8 = nn.Sequential(cbr(63, width), dwsep(width, width))
            self.f16 = dwsep(width, width, stride=2)
            self.fuse8 = Fusion(fusion, width, gate_bias)
            self.fuse16 = Fusion(fusion, width, gate_bias)

    def encode(self, x):
        out = []
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if i in self.PICK:
                out.append(x)
        return out

    def forward(self, x):
        feats = [p(z) for p, z in zip(self.proj, self.encode(x))]
        if self.fusion_kind != "none":
            f8 = self.f8(self.dct(x))
            f16 = self.f16(f8)
            assert f8.shape[-2:] == feats[1].shape[-2:] and f16.shape[-2:] == feats[2].shape[-2:]
            feats[1] = self.fuse8(feats[1], f8)
            feats[2] = self.fuse16(feats[2], f16)
        z = feats[-1]
        for block, skip in zip(self.decode, reversed(feats[:-1])):
            z = F.interpolate(z, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            z = block(torch.cat([z, skip], 1))
        return F.interpolate(self.head(z), size=x.shape[-2:], mode="bilinear", align_corners=False)


def n_params(m):
    return sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m.parameters() if p.requires_grad)


def matched_width_for_H():
    target = n_params(ForgeryNet("gate", 48, pretrained=False))[0]
    best = None
    for w in range(48, 161, 2):
        p = n_params(ForgeryNet("none", w, pretrained=False))[0]
        if best is None or abs(p - target) < abs(best[1] - target):
            best = (w, p)
    return best[0], best[1], target


def build_model(cfg, pretrained=True, encoder=None, width=None):
    """encoder: None -> config/env default ('mnv3s'); 'mnv3l', 'resnet18/34/50'.
    width: decoder width override (default: config width, 48)."""
    c = CONFIGS[cfg]
    enc = encoder or c.get("encoder") or os.environ.get("THESIS_ENCODER", "mnv3s")
    if width is None:
        width = c["width"] if c["width"] is not None else matched_width_for_H()[0]
    return ForgeryNet(c["fusion"], width, pretrained, HP["gate_bias_init"], encoder=enc)


def check_dct_alignment(device="cpu"):
    """Synthetic coordinate test: a single 8x8 checkerboard block must light up
    exactly one cell of the DCT grid, at the expected (row, col)."""
    d = BlockDCT().to(device)
    img = np.full((64, 64, 3), 128, np.uint8)
    r, c = 3, 5
    blk = (np.indices((8, 8)).sum(0) % 2) * 100 + 78
    img[r * 8:(r + 1) * 8, c * 8:(c + 1) * 8] = blk[..., None]
    x = to_tensor(Image.fromarray(img))[None].to(device)
    e = d.raw(x).abs().sum(1)[0]
    hit = (e > 1e-3).nonzero().tolist()
    assert hit == [[r, c]], f"DCT grid misaligned: {hit}"
    # orthonormality
    B = d.basis.cpu().numpy()
    assert np.allclose(B @ B.T, np.eye(64), atol=1e-5)
    return True


@torch.no_grad()
def fit_dct_stats(train_df, n=300, seed=0, device="cuda"):
    """Channel mean/std of signed-log DCT over n clean TRAIN images only."""
    sub = train_df.sample(n=min(n, len(train_df)), random_state=seed)
    loader = make_loader(ForgeryData(sub, "eval"), 16, False, workers=HP["num_workers"])
    d = BlockDCT().to(device)
    s1 = torch.zeros(63, device=device, dtype=torch.float64); s2 = s1.clone(); cnt = 0
    for x, _, _, _ in loader:
        z = d.raw(x.to(device)).double()
        s1 += z.sum((0, 2, 3)); s2 += (z ** 2).sum((0, 2, 3)); cnt += z[:, 0].numel()
    mu = s1 / cnt; sd = (s2 / cnt - mu ** 2).clamp_min(1e-8).sqrt()
    return mu.float().cpu(), sd.float().cpu()

# ---------------------------------------------------------------------
# 4. Loss and metrics
# ---------------------------------------------------------------------
def seg_loss(logits, y, labels):
    """BCE on every image (authentic images penalise false positives)
    + soft Dice on manipulated images only (Dice is undefined for empty masks)."""
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none").flatten(1).mean(1).mean()
    man = labels.bool()
    if man.any():
        p = torch.sigmoid(logits[man]).flatten(1); t = y[man].flatten(1)
        dice = (1 - (2 * (p * t).sum(1) + 1.0) / (p.sum(1) + t.sum(1) + 1.0)).mean()
    else:
        dice = logits.new_zeros(())
    return bce + dice, bce.detach(), dice.detach()


NBINS = 1000


class Meter:
    """Per-image F1/IoU at THRESHOLD + pooled-pixel probability histograms (for AP)."""

    def __init__(self):
        self.rows = []
        self.hpos = torch.zeros(NBINS, dtype=torch.float64)
        self.hneg = torch.zeros(NBINS, dtype=torch.float64)
        self.loss_sum = 0.0; self.n = 0

    @torch.no_grad()
    def add(self, logits, y, labels, idx, loss=None):
        p = torch.sigmoid(logits.float())
        pred = p >= THRESHOLD; t = y > 0.5
        tp = (pred & t).flatten(1).sum(1).double(); fp = (pred & ~t).flatten(1).sum(1).double()
        fn = (~pred & t).flatten(1).sum(1).double()
        area = pred.flatten(1).float().mean(1)
        gt_area = t.flatten(1).float().mean(1)
        denom = 2 * tp + fp + fn
        f1 = torch.where(denom > 0, 2 * tp / denom.clamp_min(1), torch.zeros_like(tp))
        iou = torch.where(tp + fp + fn > 0, tp / (tp + fp + fn).clamp_min(1), torch.zeros_like(tp))
        bins = (p.flatten() * NBINS).long().clamp(0, NBINS - 1)
        tf = t.flatten()
        self.hpos += torch.bincount(bins[tf], minlength=NBINS).double().cpu()
        self.hneg += torch.bincount(bins[~tf], minlength=NBINS).double().cpu()
        cols = torch.stack([f1, iou, area.double(), gt_area.double(), tp, fp, fn], 1).cpu().numpy()
        lab = labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
        ids = idx.cpu().numpy() if torch.is_tensor(idx) else np.asarray(idx)
        for j in range(len(lab)):
            c = cols[j]
            self.rows.append(dict(idx=int(ids[j]), label=int(lab[j]), f1=c[0], iou=c[1],
                                  pred_area=c[2], gt_area=c[3], tp=c[4], fp=c[5], fn=c[6]))
        if loss is not None:
            self.loss_sum += float(loss) * len(labels); self.n += len(labels)

    def frame(self):
        return pd.DataFrame(self.rows).sort_values("idx").reset_index(drop=True)

    def summary(self):
        d = self.frame()
        man = d[(d.label == 1) & (d.gt_area > 0)]
        au = d[d.label == 0]
        return dict(
            f1=float(man.f1.mean()) if len(man) else float("nan"),
            iou=float(man.iou.mean()) if len(man) else float("nan"),
            pixel_ap=hist_ap(self.hpos, self.hneg),
            pooled_pixel_f1=float(2 * d.tp.sum() / max(2 * d.tp.sum() + d.fp.sum() + d.fn.sum(), 1)),
            precision_pooled=float(d.tp.sum() / max(d.tp.sum() + d.fp.sum(), 1)),
            recall_pooled=float(d.tp.sum() / max(d.tp.sum() + d.fn.sum(), 1)),
            mcc_pooled=mcc(d.tp.sum(), d.fp.sum(), d.fn.sum(),
                           float(SIZE * SIZE * len(d)) - d.tp.sum() - d.fp.sum() - d.fn.sum()),
            auth_fp_pct=float(100 * au.pred_area.mean()) if len(au) else float("nan"),
            auth_fp_median_pct=float(100 * au.pred_area.median()) if len(au) else float("nan"),
            auth_fp_p90_pct=float(100 * au.pred_area.quantile(0.9)) if len(au) else float("nan"),
            auth_any_pred_pct=float(100 * (au.pred_area > 0).mean()) if len(au) else float("nan"),
            man_no_pred=int((man.pred_area == 0).sum()),
            n_manipulated=int(len(man)), n_authentic=int(len(au)),
            empty_resized_masks=int(((d.label == 1) & (d.gt_area == 0)).sum()),
            loss=self.loss_sum / max(self.n, 1) if self.n else float("nan"))


def hist_ap(hpos, hneg):
    pos = hpos.flip(0).cumsum(0); neg = hneg.flip(0).cumsum(0)
    P = float(hpos.sum())
    if P == 0:
        return float("nan")
    prec = pos / (pos + neg).clamp_min(1); rec = pos / P
    rec_prev = torch.cat([torch.zeros(1, dtype=rec.dtype), rec[:-1]])
    return float(((rec - rec_prev) * prec).sum())


def mcc(tp, fp, fn, tn):
    tp, fp, fn, tn = map(float, (tp, fp, fn, tn))
    den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    return (tp * tn - fp * fn) / den


@torch.no_grad()
def evaluate(model, loader, device, with_loss=True):
    model.eval(); m = Meter()
    for x, y, lab, idx in loader:
        x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
        lab_t = torch.as_tensor(lab, device=device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=HP["amp"]):
            logits = model(x)
        loss = seg_loss(logits, y, lab_t)[0] if with_loss else None
        m.add(logits, y, lab_t, idx, loss)
    return m

# ---------------------------------------------------------------------
# 5. Training one run (resumable)
# ---------------------------------------------------------------------
def lr_at(epoch_float, total):
    w = HP["warmup_epochs"]
    if epoch_float < w:
        return HP["lr"] * max(epoch_float / w, 0.05)
    t = (epoch_float - w) / max(total - w, 1e-8)
    return HP["min_lr"] + 0.5 * (HP["lr"] - HP["min_lr"]) * (1 + math.cos(math.pi * min(t, 1.0)))


def train_run(cfg, seed, train_df, val_df, dct_stats, device, deadline=None,
              run_root=RUNS_DIR, epochs=None, log=print, tag=""):
    epochs = epochs or HP["epochs"]
    enc = os.environ.get("THESIS_ENCODER", "mnv3s")
    enc_tag = "" if enc == "mnv3s" else f"_{enc}"
    name = f"{cfg}{enc_tag}_s{seed}{tag}"
    out = run_root / name; out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        log(f"[{name}] already complete — skipped"); return json.loads((out / "complete.json").read_text())
    seed_everything(seed)
    dec_w = int(os.environ["THESIS_WIDTH"]) if os.environ.get("THESIS_WIDTH") else None
    model = build_model(cfg, encoder=enc, width=dec_w).to(device)
    if hasattr(model, "dct"):
        model.dct.mu.copy_(dct_stats[0]); model.dct.sd.copy_(dct_stats[1])
    total, trainable = n_params(model)
    config = dict(run=name, config=cfg, **{k: v for k, v in CONFIGS[cfg].items() if k not in ("width", "encoder")},
                  width=model.proj[0].out_channels, seed=seed, size=SIZE, threshold=THRESHOLD,
                  hp={**HP, "epochs": epochs}, params_total=total, params_trainable=trainable,
                  train_images=len(train_df), validation_images=len(val_df),
                  augmentation=dict(p_clean=HP["p_clean"], p_jpeg=HP["p_jpeg"],
                                    p_resample=HP["p_resample"], jpeg_q=[60, 75, 90],
                                    resample=[0.5, 0.75], hflip=HP["hflip"],
                                    jpeg_subsampling="4:2:0 (PIL subsampling=2)",
                                    interpolation=INTERP),
                  selection="max 0.5*(val F1 reference + val F1 seen-degradation)",
                  loss="BCE (all images) + soft Dice (manipulated images only)",
                  encoder=getattr(model, "encoder_name", enc), init=f"ImageNet {getattr(model, 'encoder_name', enc)} (IMAGENET1K_V1); new layers random",
                  split=os.environ.get("THESIS_SPLIT", "strict"),
                  test_evaluated=False, torch=torch.__version__, started=now())
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=HP["amp"])
    history, best, best_epoch, start = [], -1.0, 0, 1
    if (out / "last.pt").exists():
        st = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        assert st["config"]["config"] == cfg and st["config"]["seed"] == seed
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        history, best, best_epoch, start = st["history"], st["best"], st["best_epoch"], st["epoch"] + 1
        random.setstate(st["py_rng"]); np.random.set_state(st["np_rng"]); torch.set_rng_state(st["torch_rng"])
        log(f"[{name}] resumed after epoch {st['epoch']}")
    else:
        save_json(config, out / "config.json")

    tr_loader = make_loader(ForgeryData(train_df, "train"), HP["batch"], True, seed=seed)
    ev_w = int(os.environ.get("THESIS_EVAL_WORKERS", HP["num_workers"]))
    va_ref = make_loader(ForgeryData(val_df, "eval"), 16, False, workers=ev_w)
    va_deg = make_loader(ForgeryData(val_df, "eval", per_item_chains=seen_val_chains(len(val_df))), 16, False, workers=ev_w)
    mon_df = train_df.groupby("label", group_keys=False).apply(
        lambda d: d.sample(n=min(len(d), HP["train_monitor_images"] // 2), random_state=0))
    tr_mon = make_loader(ForgeryData(mon_df, "eval"), 16, False, workers=ev_w)
    steps = len(tr_loader)

    for epoch in range(start, epochs + 1):
        if deadline and time.time() > deadline:
            log(f"[{name}] session time guard hit before epoch {epoch}; resumable"); return None
        tr_loader.generator.manual_seed(seed * 1000 + epoch)   # resume-safe shuffling
        model.train(); t0 = time.time(); ls = bs = ds = 0.0; n = 0
        for it, (x, y, lab, _) in enumerate(tr_loader):
            for gidx in opt.param_groups:
                gidx["lr"] = lr_at(epoch - 1 + it / steps, epochs)
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            lab_t = torch.as_tensor(lab, device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=HP["amp"]):
                logits = model(x)
            loss, b_, d_ = seg_loss(logits, y, lab_t)
            assert torch.isfinite(loss), f"non-finite loss at epoch {epoch} iter {it}"
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), HP["grad_clip"])
            scaler.step(opt); scaler.update()
            ls += float(loss) * len(lab); bs += float(b_) * len(lab); ds += float(d_) * len(lab); n += len(lab)
        ref = evaluate(model, va_ref, device).summary()
        deg = evaluate(model, va_deg, device).summary()
        mon = evaluate(model, tr_mon, device).summary()
        score = 0.5 * (ref["f1"] + deg["f1"])
        row = dict(epoch=epoch, lr_end=opt.param_groups[0]["lr"], train_loss=ls / n,
                   train_bce=bs / n, train_dice=ds / n,
                   train_clean_f1=mon["f1"], train_clean_loss=mon["loss"],
                   val_loss=ref["loss"], val_f1=ref["f1"], val_iou=ref["iou"], val_ap=ref["pixel_ap"],
                   val_auth_fp_pct=ref["auth_fp_pct"],
                   val_deg_loss=deg["loss"], val_deg_f1=deg["f1"], val_deg_iou=deg["iou"],
                   score=score, minutes=(time.time() - t0) / 60)
        if hasattr(model, "fuse8") and model.fusion_kind in ("gate", "static"):
            row["alpha8_mean_train_monitor"] = float(model.fuse8.last_alpha.mean()) if model.fuse8.last_alpha is not None else float("nan")
        history.append(row)
        improved = score > best
        if improved:
            best, best_epoch = score, epoch
            save_pt(dict(model=model.state_dict(), epoch=epoch, score=score, config=config), out / "best.pt")
        save_pt(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                     epoch=epoch, history=history, best=best, best_epoch=best_epoch, config=config,
                     py_rng=random.getstate(), np_rng=np.random.get_state(),
                     torch_rng=torch.get_rng_state()), out / "last.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        log(f"[{name}] ep {epoch:02d}/{epochs} | train {row['train_loss']:.4f} (clean-F1 {mon['f1']:.3f}) | "
            f"val loss {ref['loss']:.4f} F1 {ref['f1']:.4f} deg-F1 {deg['f1']:.4f} | "
            f"auth FP {ref['auth_fp_pct']:.2f}% | score {score:.4f}{' *' if improved else ''} | {row['minutes']:.1f} min")
        if epoch >= HP["min_epochs"] and epoch - best_epoch >= HP["patience"]:
            log(f"[{name}] early stop: no val improvement for {HP['patience']} epochs"); break
    plot_history(pd.DataFrame(history), out / "curves.png", name, best_epoch)
    done = dict(run=name, config=cfg, seed=seed, best_epoch=best_epoch, best_score=best,
                epochs_run=len(history), params_total=total,
                best_row=[h for h in history if h["epoch"] == best_epoch][0],
                finished=now(), test_evaluated=False)
    save_json(done, out / "complete.json")
    (out / "last.pt").unlink(missing_ok=True)       # keep best.pt; last.pt only needed to resume
    return done


def plot_history(h, path, title, best_epoch):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train (augmented, online)")
    ax[0].plot(h.epoch, h.train_clean_loss, label="train subset (clean, eval mode)")
    ax[0].plot(h.epoch, h.val_loss, label="validation (reference)")
    ax[0].plot(h.epoch, h.val_deg_loss, label="validation (seen degradation)")
    ax[0].set_title("Loss (BCE + Dice)")
    ax[1].plot(h.epoch, h.train_clean_f1, label="train subset (clean)")
    ax[1].plot(h.epoch, h.val_f1, label="validation reference")
    ax[1].plot(h.epoch, h.val_deg_f1, label="validation seen-degradation")
    ax[1].set_title("Mean foreground F1 (manipulated images)")
    ax[2].plot(h.epoch, h.score, label="selection score"); ax[2].set_title("Selection score")
    for a in ax:
        a.axvline(best_epoch, color="k", ls=":", lw=1); a.set_xlabel("epoch"); a.grid(alpha=.25); a.legend(fontsize=7)
    fig.suptitle(f"{title} — dotted line = selected epoch {best_epoch}")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)

# ---------------------------------------------------------------------
# 6. Sanity checks
# ---------------------------------------------------------------------
def tiny_overfit_check(cfg, train_df, dct_stats, device, steps=200, n=16, log=print):
    """Model + loss must be able to memorise 16 manipulated images.
    If clean F1 on those images stays low, the pipeline is broken."""
    seed_everything(0)
    sub = train_df[train_df.label == 1].sample(n=n, random_state=0)
    model = build_model(cfg).to(device)
    if hasattr(model, "dct"):
        model.dct.mu.copy_(dct_stats[0]); model.dct.sd.copy_(dct_stats[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loader = make_loader(ForgeryData(sub, "eval"), 8, True, workers=0)
    batches = [b for b in loader]
    for s in range(steps):
        x, y, lab, _ = batches[s % len(batches)]
        model.train()
        logits = model(x.to(device))
        loss = seg_loss(logits, y.to(device), torch.as_tensor(lab, device=device))[0]
        opt.zero_grad(); loss.backward(); opt.step()
    f1 = evaluate(model, make_loader(ForgeryData(sub, "eval"), 8, False, workers=0), device).summary()["f1"]
    log(f"[overfit-check {cfg}] final loss {float(loss):.4f} | F1 on the 16 memorised images {f1:.3f}")
    return f1

# ---------------------------------------------------------------------
# 7. Backup helper
# ---------------------------------------------------------------------
def zip_dir(src, dst, skip_suffix=(".tmp",)):
    src, dst = Path(src), Path(dst)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src.rglob("*")):
            if p.is_file() and not p.name.endswith(skip_suffix):
                z.write(p, p.relative_to(src.parent))
    with zipfile.ZipFile(dst) as z:
        bad = z.testzip()
    assert bad is None, f"zip integrity failed at {bad}"
    return dst, dst.stat().st_size / 2**20


def import_previous_runs(log=print):
    """Copy completed / partial runs from attached earlier versions of this notebook."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for cfg_json in Path(KAGGLE_INPUT).rglob("runs/*/config.json"):
        src = cfg_json.parent; dst = RUNS_DIR / src.name
        if (dst / "complete.json").exists():
            continue
        if (src / "complete.json").exists() or (src / "last.pt").exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst); copied.append(src.name)
    if copied:
        log("Imported earlier runs: " + ", ".join(sorted(copied)))
    return copied
