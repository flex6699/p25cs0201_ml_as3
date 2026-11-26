"""
common.py -- shared machinery for every question of Assignment 3.

Design notes
------------
* All augmentation / corruption is done **on the accelerator, in batches**.
  The dataset therefore stays a plain uint8 tensor in host RAM and there are
  no DataLoader worker processes at all (this also keeps the code portable to
  Windows, where worker processes need an __main__ guard).
* Every "pixel transform" (permutation, block shuffle, occlusion, ...) is a
  deterministic function of the image, fixed once from a seed, so that exactly
  the same transform can be applied to train, validation and test images --
  which the assignment explicitly requires.
* Every experiment writes its numbers to results/<q>/... as JSON + CSV so the
  report can be written straight from the files.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config

# ============================================================================
#  Housekeeping
# ============================================================================


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def qdir(name: str) -> Path:
    """results/<name>/ , created on demand."""
    return ensure_dir(Path(config.RESULTS_ROOT) / name)


SHARED = lambda: qdir("shared")          # noqa: E731  (checkpoints reused across questions)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(verbose: bool = True) -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        dev = torch.device("mps")
        name = "Apple MPS"
    else:
        dev = torch.device("cpu")
        name = "CPU"
    if verbose:
        print(f"[device] {dev} ({name})")
    return dev


def amp_tools(device: torch.device):
    """Returns (autocast_factory, grad_scaler). Mixed precision only on CUDA."""
    use = device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use)

        def ctx():
            return torch.amp.autocast("cuda", enabled=use)
    except (AttributeError, TypeError):           # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=use)

        def ctx():
            return torch.cuda.amp.autocast(enabled=use)
    return ctx, scaler


def save_json(obj, path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_jsonable)
    print(f"[saved] {path}")


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def save_rows(rows, path, fieldnames=None) -> None:
    """Write a list of dicts as CSV."""
    if not rows:
        return
    path = Path(path)
    ensure_dir(path.parent)
    fieldnames = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"[saved] {path}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def fmt_params(n: int) -> str:
    return f"{n/1e6:.2f}M" if n >= 1e6 else f"{n/1e3:.1f}k"


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t0


# ============================================================================
#  Data
# ============================================================================


def _fake_cifar(n_train=2000, n_test=500, seed=0):
    """Random stand-in for CIFAR-10, used only by the --smoke self-test."""
    rng = np.random.default_rng(seed)
    xtr = rng.integers(0, 256, size=(n_train, 32, 32, 3), dtype=np.uint8)
    ytr = rng.integers(0, 10, size=(n_train,), dtype=np.int64)
    xte = rng.integers(0, 256, size=(n_test, 32, 32, 3), dtype=np.uint8)
    yte = rng.integers(0, 10, size=(n_test,), dtype=np.int64)
    return xtr, ytr, xte, yte


def load_cifar10():
    """Returns (train_images, train_labels, test_images, test_labels) as numpy."""
    if os.environ.get("ML3_FAKE_DATA") == "1":
        print("[data] *** ML3_FAKE_DATA=1: using random tensors, numbers are meaningless ***")
        return _fake_cifar()
    from torchvision.datasets import CIFAR10
    tr = CIFAR10(config.DATA_ROOT, train=True, download=True)
    te = CIFAR10(config.DATA_ROOT, train=False, download=True)
    return (np.asarray(tr.data, dtype=np.uint8), np.asarray(tr.targets, dtype=np.int64),
            np.asarray(te.data, dtype=np.uint8), np.asarray(te.targets, dtype=np.int64))


def stratified_split(labels: np.ndarray, seed: int = config.SEED, n_val: int = config.N_VAL):
    """
    One stratified train/val split, seeded by the roll number, cached on disk so
    that every question in the assignment uses *literally* the same split.
    """
    cache = SHARED() / "split_indices.npz"
    if cache.exists():
        z = np.load(cache)
        if int(z["seed"]) == seed and len(z["train"]) + len(z["val"]) == len(labels):
            return z["train"], z["val"]
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(labels))
    tr, va = train_test_split(idx, test_size=n_val, random_state=seed,
                              stratify=labels, shuffle=True)
    tr.sort()
    va.sort()
    np.savez(cache, train=tr, val=va, seed=np.int64(seed))
    print(f"[split] seed={seed}  train={len(tr)}  val={len(va)}  (cached at {cache})")
    return tr, va


class Cifar:
    """Container holding the three splits as uint8 torch tensors (N,3,32,32)."""

    def __init__(self, seed: int = config.SEED, n_val: int = config.N_VAL):
        xtr, ytr, xte, yte = load_cifar10()
        n_val = min(n_val, max(1, len(ytr) // 10))
        tr_idx, va_idx = stratified_split(ytr, seed, n_val)

        def pack(x):
            return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))

        self.xtr, self.ytr = pack(xtr[tr_idx]), torch.from_numpy(ytr[tr_idx])
        self.xva, self.yva = pack(xtr[va_idx]), torch.from_numpy(ytr[va_idx])
        self.xte, self.yte = pack(xte), torch.from_numpy(yte)
        self.train_idx, self.val_idx = tr_idx, va_idx

        # channel statistics from the *training split only*
        m = (self.xtr.float() / 255.0).mean(dim=(0, 2, 3))
        s = (self.xtr.float() / 255.0).std(dim=(0, 2, 3))
        self.mean = tuple(round(float(v), 4) for v in m)
        self.std = tuple(round(float(v), 4) for v in s)
        print(f"[data] train={len(self.ytr)} val={len(self.yva)} test={len(self.yte)}  "
              f"mean={self.mean} std={self.std}")

    def subset(self, which: str, n: int, seed: int = config.SEED):
        x, y = getattr(self, f"x{which}"), getattr(self, f"y{which}")
        if n >= len(y):
            return x, y
        g = torch.Generator().manual_seed(seed)
        sel = torch.randperm(len(y), generator=g)[:n]
        return x[sel], y[sel]


def batches(x, y, batch_size, shuffle=False, seed=0, drop_last=False):
    """Simple index-based batch iterator (no DataLoader, no worker processes)."""
    n = len(y)
    if shuffle:
        g = torch.Generator().manual_seed(int(seed))
        order = torch.randperm(n, generator=g)
    else:
        order = torch.arange(n)
    last = n - (n % batch_size) if drop_last else n
    for k in range(0, last, batch_size):
        sel = order[k:k + batch_size]
        yield x[sel], y[sel], sel


# ============================================================================
#  Deterministic pixel transforms
#  Each one is a callable  (B,3,32,32) float in [0,1]  ->  same shape.
#  They are fixed at construction time from a seed, so train and test images
#  receive exactly the same transformation.
# ============================================================================


class Identity:
    name = "clean"

    def __call__(self, x):
        return x


class FixedPermutation:
    """
    One permutation of the 1024 spatial positions, applied identically to the
    three colour channels.  Every pixel *value* (and every RGB triple) survives;
    only the spatial arrangement is destroyed.
    """

    def __init__(self, seed=config.PERM_SEED):
        g = torch.Generator().manual_seed(int(seed))
        self.perm = torch.randperm(32 * 32, generator=g)
        self.name = "pixelperm"
        self._cached_device = None

    def _p(self, device):
        if self._cached_device != device:
            self.perm = self.perm.to(device)
            self._cached_device = device
        return self.perm

    def __call__(self, x):
        b, c, h, w = x.shape
        p = self._p(x.device)
        return x.reshape(b, c, h * w)[:, :, p].reshape(b, c, h, w)


class BlockShuffle:
    """
    Cut the image into block_size x block_size tiles and apply one fixed
    permutation to the tile order.  Local statistics inside a tile are intact;
    the global layout is destroyed.  block_size=1 degenerates to FixedPermutation
    with an independent seed, which makes the sweep a continuum.
    """

    def __init__(self, block_size, seed=config.BLOCK_SEED):
        assert 32 % block_size == 0
        self.bs = block_size
        self.nb = 32 // block_size
        g = torch.Generator().manual_seed(int(seed) + block_size)
        self.perm = torch.randperm(self.nb * self.nb, generator=g)
        self.name = f"block{block_size}"
        self._cached_device = None

    def _p(self, device):
        if self._cached_device != device:
            self.perm = self.perm.to(device)
            self._cached_device = device
        return self.perm

    def __call__(self, x):
        b, c, h, w = x.shape
        bs, nb = self.bs, self.nb
        t = x.reshape(b, c, nb, bs, nb, bs).permute(0, 1, 2, 4, 3, 5)      # b,c,nb,nb,bs,bs
        t = t.reshape(b, c, nb * nb, bs, bs)[:, :, self._p(x.device)]
        t = t.reshape(b, c, nb, nb, bs, bs).permute(0, 1, 2, 4, 3, 5)
        return t.reshape(b, c, h, w)


class Occlude:
    """Zero out one fixed square patch (grey if fill='mean')."""

    def __init__(self, size=12, top=10, left=10, fill=0.0):
        self.size, self.top, self.left, self.fill = size, top, left, fill
        self.name = f"occlude{size}"

    def __call__(self, x):
        x = x.clone()
        s, t, l = self.size, self.top, self.left
        x[:, :, t:t + s, l:l + s] = self.fill
        return x


class Shift:
    """Cyclic translation -- keeps every pixel value, moves the object."""

    def __init__(self, dy=4, dx=4):
        self.dy, self.dx = dy, dx
        self.name = f"shift{dy}_{dx}"

    def __call__(self, x):
        return torch.roll(x, shifts=(self.dy, self.dx), dims=(2, 3))


class Grayscale:
    name = "gray"

    def __call__(self, x):
        g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
        return g.expand(-1, 3, -1, -1).contiguous()


class ChannelShuffleFixed:
    """Fixed permutation of the colour channels -- values kept, colour semantics broken."""

    def __init__(self, order=(2, 0, 1)):
        self.order = list(order)
        self.name = "chanperm"

    def __call__(self, x):
        return x[:, self.order]


class CenterOcclude:
    """Replace a centred s x s square with the training-set mean colour (Q2c)."""

    def __init__(self, side, fill):
        self.side = int(side)
        self.fill = torch.tensor(fill, dtype=torch.float32).view(1, 3, 1, 1)
        self.n_pixels = self.side * self.side
        self.name = f"centre{self.side}"

    def __call__(self, x):
        x = x.clone()
        s = self.side
        t = (32 - s) // 2
        x[:, :, t:t + s, t:t + s] = self.fill.to(x.device, x.dtype)
        return x


class BorderOcclude:
    """Replace an outer ring of width r with the training-set mean colour (Q2c)."""

    def __init__(self, ring, fill):
        self.ring = int(ring)
        self.fill = torch.tensor(fill, dtype=torch.float32).view(1, 3, 1, 1)
        self.n_pixels = 32 * 32 - (32 - 2 * self.ring) ** 2
        self.name = f"border{self.ring}"

    def __call__(self, x):
        r = self.ring
        keep = torch.zeros(1, 1, 32, 32, dtype=torch.bool, device=x.device)
        keep[:, :, r:32 - r, r:32 - r] = True
        return torch.where(keep, x, self.fill.to(x.device, x.dtype))


def random_square_mask(x, size, gen=None):
    """
    Q3(b) corruption: one size x size square per image, at a uniformly random
    position, set to 0 (black).  x is a float batch in [0,1].  The pixels under
    the square are lost, so the only way to restore them is to infer them from
    the surrounding context -- exactly what a reconstruction model can learn.
    """
    b, _, h, w = x.shape
    top = _rand((b,), x.device, gen, high=h - size + 1)
    left = _rand((b,), x.device, gen, high=w - size + 1)
    rows = torch.arange(h, device=x.device)[None, :]
    cols = torch.arange(w, device=x.device)[None, :]
    in_r = (rows >= top[:, None]) & (rows < top[:, None] + size)      # b,h
    in_c = (cols >= left[:, None]) & (cols < left[:, None] + size)    # b,w
    hole = (in_r[:, :, None] & in_c[:, None, :])[:, None]             # b,1,h,w
    return x.masked_fill(hole, 0.0)


def masked_split(images_uint8: torch.Tensor, size: int, seed: int) -> torch.Tensor:
    """Fixed masked copy of a whole split (identical on every run and for every model)."""
    g = torch.Generator().manual_seed(int(seed))
    return random_square_mask(images_uint8.float() / 255.0, size, gen=g)


def gaussian_noise_np(images_uint8: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    """
    Pre-computed additive Gaussian corruption of a whole split (so the corrupted
    test set is byte-identical on every run and across every model).
    Returns a float tensor in [0,1].
    """
    g = torch.Generator().manual_seed(int(seed))
    x = images_uint8.float() / 255.0
    noise = torch.randn(x.shape, generator=g) * sigma
    return (x + noise).clamp(0.0, 1.0)


# ============================================================================
#  Input pipeline (runs on the accelerator)
# ============================================================================


class Pipeline:
    """
    uint8 batch -> float [0,1] -> (optional) augmentation -> (optional) fixed
    pixel transform -> (optional) normalisation.

    Augmentation is applied in the *original* pixel space, before the fixed
    transform, so that a permuted-pixel model receives exactly the same
    augmentation distribution as the clean model (fairness requirement).
    """

    def __init__(self, mean, std, augment=False, transform=None, normalize=True):
        self.augment = augment
        self.transform = transform
        self.normalize = normalize
        self._mean = torch.tensor(mean).view(1, 3, 1, 1)
        self._std = torch.tensor(std).view(1, 3, 1, 1)
        self._dev = None

    def to(self, device):
        if self._dev != device:
            self._mean = self._mean.to(device)
            self._std = self._std.to(device)
            self._dev = device
        return self

    def __call__(self, xb_uint8, gen: torch.Generator | None = None):
        x = xb_uint8.float() / 255.0
        self.to(x.device)
        if self.augment:
            x = _random_crop(x, pad=4, gen=gen)
            x = _random_hflip(x, gen=gen)
        if self.transform is not None:
            x = self.transform(x)
        if self.normalize:
            x = (x - self._mean) / self._std
        return x


def _rand(shape, device, gen, high=None):
    if gen is not None and gen.device.type != device.type:
        gen = None                       # generators are device-bound; fall back
    if high is None:
        return torch.rand(shape, device=device, generator=gen)
    return torch.randint(0, high, shape, device=device, generator=gen)


def _random_crop(x, pad=4, gen=None):
    b, c, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    i = _rand((b,), x.device, gen, high=2 * pad + 1)
    j = _rand((b,), x.device, gen, high=2 * pad + 1)
    ar = torch.arange(h, device=x.device)
    rows = (i[:, None] + ar)[:, None, :, None].expand(b, c, h, w)
    cols = (j[:, None] + ar)[:, None, None, :].expand(b, c, h, w)
    bidx = torch.arange(b, device=x.device)[:, None, None, None].expand(b, c, h, w)
    cidx = torch.arange(c, device=x.device)[None, :, None, None].expand(b, c, h, w)
    return xp[bidx, cidx, rows, cols]


def _random_hflip(x, gen=None):
    m = _rand((x.shape[0],), x.device, gen) < 0.5
    return torch.where(m[:, None, None, None], x.flip(-1), x)


# ============================================================================
#  Models
# ============================================================================


class MLP(nn.Module):
    """Fully connected net on the raw 3x32x32 vector."""

    def __init__(self, hidden=(512, 256), in_dim=3072, n_classes=10,
                 dropout=0.0, batchnorm=True):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)
        self.hidden = tuple(hidden)

    def forward(self, x):
        return self.net(x.flatten(1))


def mlp_for_budget(target_params, depth=2, taper=0.5, **kw):
    """
    Smallest-error MLP whose parameter count matches `target_params`.
    Widths are h, h*taper, h*taper^2, ...  ; h found by bisection.
    """
    def build(h):
        hs = [max(8, int(round(h * taper ** k))) for k in range(depth)]
        return MLP(hidden=hs, **kw)

    lo, hi = 8, 20000
    while lo < hi:
        mid = (lo + hi) // 2
        if count_params(build(mid)) < target_params:
            lo = mid + 1
        else:
            hi = mid
    a, b = build(max(8, lo - 1)), build(lo)
    best = a if abs(count_params(a) - target_params) <= abs(count_params(b) - target_params) else b
    return best


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)


class SmallCNN(nn.Module):
    """
    Plain VGG-style CNN: three stages of two 3x3 convolutions, max-pooling
    between stages, global average pooling, one linear classifier.
    No residual connections, no pretrained weights.
    """

    def __init__(self, width=64, n_classes=10, dropout=0.1, in_ch=3):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            ConvBlock(in_ch, w), ConvBlock(w, w), nn.MaxPool2d(2),            # 16
            ConvBlock(w, 2 * w), ConvBlock(2 * w, 2 * w), nn.MaxPool2d(2),    # 8
            ConvBlock(2 * w, 4 * w), ConvBlock(4 * w, 4 * w), nn.MaxPool2d(2),  # 4
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(4 * w, n_classes))
        self.width = width

    def forward(self, x):
        return self.head(self.features(x))

    def embed(self, x):
        """Penultimate representation: globally pooled last-stage features (4*width)."""
        return self.features(x).mean(dim=(2, 3))


def cnn_for_budget(target_params, **kw):
    best, best_err = None, None
    for w in range(8, 257, 2):
        m = SmallCNN(width=w, **kw)
        err = abs(count_params(m) - target_params)
        if best_err is None or err < best_err:
            best, best_err = m, err
    return best


def _conv_bn_relu(cin, cout, stride=1):
    return [nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(True)]


def _up_bn_relu(cin, cout):
    return [nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(True)]


class ConvAE(nn.Module):
    """
    Convolutional autoencoder.  Only the two bottleneck projections change
    between the three variants of Q3(a); the convolutional trunk is identical.
    Images live in [0,1]; the decoder ends in a sigmoid.

    Each resolution has a strided convolution followed by a 3x3 refinement
    convolution, in the encoder and (mirrored, with transposed convolutions)
    in the decoder.  The extra refinement layers give the decoder enough
    capacity to synthesise texture inside masked regions instead of only
    upsampling a blurry average.  There are no skip connections, so all
    information has to pass through the bottleneck.
    """

    def __init__(self, latent=64, base=48):
        super().__init__()
        b = base
        self.encoder_conv = nn.Sequential(
            *_conv_bn_relu(3, b, 2), *_conv_bn_relu(b, b),                     # 16
            *_conv_bn_relu(b, 2 * b, 2), *_conv_bn_relu(2 * b, 2 * b),         # 8
            *_conv_bn_relu(2 * b, 4 * b, 2), *_conv_bn_relu(4 * b, 4 * b),     # 4
        )
        self.flat_dim = 4 * b * 4 * 4
        self.to_latent = nn.Linear(self.flat_dim, latent)
        self.from_latent = nn.Linear(latent, self.flat_dim)
        self.decoder_conv = nn.Sequential(
            *_up_bn_relu(4 * b, 2 * b), *_conv_bn_relu(2 * b, 2 * b),          # 8
            *_up_bn_relu(2 * b, b), *_conv_bn_relu(b, b),                      # 16
            *_up_bn_relu(b, b), nn.Conv2d(b, 3, 3, padding=1),                 # 32
        )
        self.latent = latent
        self.base = base

    def encode(self, x):
        return self.to_latent(self.encoder_conv(x).flatten(1))

    def decode(self, z):
        h = self.from_latent(z).view(-1, 4 * self.base, 4, 4)
        return torch.sigmoid(self.decoder_conv(h))

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


# ============================================================================
#  Training / evaluation
# ============================================================================


def make_optimizer(model, lr, cfg=config.OPTIM):
    if cfg["name"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg["momentum"],
                               nesterov=cfg["nesterov"], weight_decay=cfg["weight_decay"])
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])


def lr_at(epoch, epochs, base_lr, warmup=config.OPTIM["warmup_epochs"]):
    if epoch < warmup:
        return base_lr * (epoch + 1) / max(1, warmup)
    p = (epoch - warmup) / max(1, epochs - warmup)
    return 0.5 * base_lr * (1 + math.cos(math.pi * min(1.0, p)))


@torch.no_grad()
def evaluate(model, x, y, pipeline, device, batch_size=512, return_outputs=False):
    """Accuracy + cross-entropy on a split; optionally returns logits."""
    model.eval()
    pipeline.to(device)
    tot, correct, loss_sum = 0, 0, 0.0
    logits_all = [] if return_outputs else None
    for xb, yb, _ in batches(x, y, batch_size):
        xb = pipeline(xb.to(device, non_blocking=True))
        yb = yb.to(device, non_blocking=True)
        out = model(xb)
        loss_sum += F.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
        tot += len(yb)
        if return_outputs:
            logits_all.append(out.float().cpu())
    acc, loss = correct / tot, loss_sum / tot
    if return_outputs:
        return acc, loss, torch.cat(logits_all)
    return acc, loss


def train_classifier(model, data, device, *, epochs, lr, batch_size,
                     train_transform=None, eval_transform=None, augment=True,
                     train_labels=None, extra_eval=None, tag="model",
                     seed=config.SEED, verbose=True, log_every=1):
    """
    Generic classifier training loop.

    train_labels : optional replacement labels (used by the label-noise run).
    extra_eval   : dict name -> callable(model) -> float, evaluated every epoch
                   (used to track memorisation of noisy vs clean examples).
    Returns (model, history) where history is a list of per-epoch dicts.
    """
    model = model.to(device)
    ytr = data.ytr if train_labels is None else train_labels
    pipe_tr = Pipeline(data.mean, data.std, augment=augment, transform=train_transform)
    pipe_ev = Pipeline(data.mean, data.std, augment=False,
                       transform=eval_transform if eval_transform is not None else train_transform)
    opt = make_optimizer(model, lr)
    autocast, scaler = amp_tools(device)
    history = []

    for ep in range(epochs):
        model.train()
        cur_lr = lr_at(ep, epochs, lr)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        run_loss, run_correct, seen = 0.0, 0, 0
        t0 = time.time()
        drop_last = (len(ytr) % batch_size) == 1
        for xb, yb, _ in batches(data.xtr, ytr, batch_size, shuffle=True,
                                 seed=seed * 1000 + ep, drop_last=drop_last):
            xb = pipe_tr(xb.to(device, non_blocking=True))
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast():
                out = model(xb)
                loss = F.cross_entropy(out, yb)
            scaler.scale(loss).backward()
            if config.OPTIM["grad_clip"]:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), config.OPTIM["grad_clip"])
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * len(yb)
            run_correct += (out.argmax(1) == yb).sum().item()
            seen += len(yb)
        va_acc, va_loss = evaluate(model, data.xva, data.yva, pipe_ev, device)
        rec = {"epoch": ep + 1, "lr": round(cur_lr, 6),
               "train_loss": run_loss / seen, "train_acc": run_correct / seen,
               "val_loss": va_loss, "val_acc": va_acc, "sec": round(time.time() - t0, 1)}
        if extra_eval:
            for k, fn in extra_eval.items():
                rec[k] = fn(model)
        history.append(rec)
        if verbose and ((ep + 1) % log_every == 0 or ep == epochs - 1):
            extra = "".join(f" {k}={rec[k]:.4f}" for k in rec if k not in
                            ("epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "sec"))
            print(f"  [{tag}] ep {ep+1:3d}/{epochs}  loss {rec['train_loss']:.3f}  "
                  f"tr {rec['train_acc']:.4f}  val {rec['val_acc']:.4f}{extra}  ({rec['sec']}s)")
    return model, history


def select_lr(build_fn, data, device, *, grid, epochs, batch_size,
              train_transform=None, augment=True, tag="lrsearch", cache_key=None):
    """
    Short validation-only learning-rate search.  Result is cached in
    results/shared/lr_search.json so the same family is not searched twice.
    """
    cache_file = SHARED() / "lr_search.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    if cache_key and cache_key in cache:
        print(f"  [lr] cached {cache_key}: {cache[cache_key]['lr']}")
        return cache[cache_key]["lr"], cache[cache_key]["trials"]
    trials = []
    for lr in grid:
        set_seed(config.SEED)
        m = build_fn()
        _, hist = train_classifier(m, data, device, epochs=epochs, lr=lr,
                                   batch_size=batch_size, train_transform=train_transform,
                                   augment=augment, tag=f"{tag}|lr={lr}", verbose=False)
        best = max(h["val_acc"] for h in hist)
        trials.append({"lr": lr, "val_acc": best})
        print(f"  [lr] {tag} lr={lr}: val={best:.4f}")
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
    best_lr = max(trials, key=lambda t: t["val_acc"])["lr"]
    if cache_key:
        cache[cache_key] = {"lr": best_lr, "trials": trials}
        cache_file.write_text(json.dumps(cache, indent=2))
    print(f"  [lr] {tag} -> {best_lr}")
    return best_lr, trials


# ---------------------------------------------------------------------------
#  Checkpoint reuse across questions
# ---------------------------------------------------------------------------


def save_ckpt(model, name, meta=None):
    path = SHARED() / f"{name}.pt"
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, path)
    print(f"[ckpt] saved {path}")
    return path


def load_ckpt(model, name, device):
    path = SHARED() / f"{name}.pt"
    if not path.exists():
        return None
    blob = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    print(f"[ckpt] loaded {path}")
    return blob.get("meta", {})


# ============================================================================
#  Metrics
# ============================================================================


def softmax_stats(logits, labels):
    """Confidence / correctness statistics used in the Q2(c) analysis."""
    p = torch.softmax(logits.float(), dim=1)
    conf, pred = p.max(1)
    correct = (pred == labels)
    out = {
        "accuracy": correct.float().mean().item(),
        "mean_confidence": conf.mean().item(),
        "mean_conf_correct": conf[correct].mean().item() if correct.any() else float("nan"),
        "mean_conf_wrong": conf[~correct].mean().item() if (~correct).any() else float("nan"),
        "mean_entropy": (-(p * (p + 1e-12).log()).sum(1)).mean().item(),
        "ece": expected_calibration_error(conf, correct),
    }
    out["overconfidence_gap"] = out["mean_confidence"] - out["accuracy"]
    return out


def expected_calibration_error(conf, correct, n_bins=15):
    conf = conf.detach().cpu().numpy()
    correct = correct.detach().cpu().numpy().astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, n = 0.0, len(conf)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def per_class_accuracy(pred, labels, n_classes=10):
    return [float((pred[labels == c] == c).float().mean()) if (labels == c).any() else float("nan")
            for c in range(n_classes)]


def confusion(pred, labels, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(labels.tolist(), pred.tolist()):
        cm[t, p] += 1
    return cm


def hardest_pairs(cm, k=3):
    """Class pairs with the largest symmetric confusion count."""
    n = cm.shape[0]
    pairs = [((i, j), int(cm[i, j] + cm[j, i])) for i in range(n) for j in range(i + 1, n)]
    pairs.sort(key=lambda t: -t[1])
    return pairs[:k]


# ============================================================================
#  Plotting
# ============================================================================


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_histories(histories: dict, keys=("train_acc", "val_acc"), path="curves.png",
                   title="", ylabel="accuracy"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=140)
    cmap = plt.get_cmap("tab10")
    for i, (name, hist) in enumerate(histories.items()):
        ep = [h["epoch"] for h in hist]
        for j, key in enumerate(keys):
            if key not in hist[0]:
                continue
            ax.plot(ep, [h[key] for h in hist], color=cmap(i % 10),
                    ls="-" if j == 0 else "--", lw=1.6,
                    label=f"{name} ({key.replace('_', ' ')})")
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    ensure_dir(Path(path).parent)
    fig.savefig(path)
    plt.close(fig)
    print(f"[plot] {path}")


def plot_image_grid(images, titles, path, ncol=8, cmap=None, suptitle="",
                    title_fontsize=6, panel_w=1.35, panel_h=1.55):
    """images: list of (3,32,32) or (32,32,3) arrays in [0,1]."""
    plt = _plt()
    n = len(images)
    ncol = min(ncol, max(1, n))
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(panel_w * ncol, panel_h * nrow), dpi=150)
    axes = np.atleast_1d(axes).ravel()
    for k, ax in enumerate(axes):
        ax.axis("off")
        if k >= n:
            continue
        im = images[k]
        if torch.is_tensor(im):
            im = im.detach().cpu().numpy()
        if im.ndim == 3 and im.shape[0] == 3:
            im = im.transpose(1, 2, 0)
        ax.imshow(np.clip(im, 0, 1), cmap=cmap)
        if titles is not None:
            ax.set_title(titles[k], fontsize=title_fontsize)
    if suptitle:
        fig.suptitle(suptitle, fontsize=9)
    fig.tight_layout()
    ensure_dir(Path(path).parent)
    fig.savefig(path)
    plt.close(fig)
    print(f"[plot] {path}")


def plot_matrix(mat, path, xlabels=None, ylabels=None, title="", xlabel="", ylabel="",
                annotate=True, fmt="{:d}"):
    plt = _plt()
    mat = np.asarray(mat)
    fig, ax = plt.subplots(figsize=(0.55 * mat.shape[1] + 2.5, 0.5 * mat.shape[0] + 2.2), dpi=150)
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_yticks(range(mat.shape[0]))
    if xlabels is not None:
        ax.set_xticklabels(xlabels, rotation=90, fontsize=7)
    if ylabels is not None:
        ax.set_yticklabels(ylabels, fontsize=7)
    if annotate and mat.size <= 400:
        thr = mat.max() * 0.6 if mat.max() else 1
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center",
                        fontsize=5.5, color="white" if mat[i, j] > thr else "black")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax, fraction=0.045)
    fig.tight_layout()
    ensure_dir(Path(path).parent)
    fig.savefig(path)
    plt.close(fig)
    print(f"[plot] {path}")


# ============================================================================
#  CLI helper shared by q1..q4
# ============================================================================


def base_argparser(description):
    import argparse
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--mode", choices=["full", "quick", "smoke"], default="full",
                    help="training budget preset (see config.BUDGET)")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--no-lr-search", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="retrain even if a cached checkpoint exists")
    return ap


def budget(args):
    b = dict(config.BUDGET[args.mode])
    if args.no_lr_search:
        b["lr_search"] = False
    return b


def banner(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)
