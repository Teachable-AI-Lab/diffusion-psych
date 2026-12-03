"""MNIST / Fashion-MNIST for the basic-level sanity check (the setting of 2609.13047 Sec. 4): raw idx files from
torchvision's download, upsampled 28 -> 64 (bilinear) and replicated to 3 channels so the repo's 64x64x3 EDM U-Net
and scripts/basic_level.py run unchanged. Returns uint8 (N, 64, 64, 3) and int labels."""
from __future__ import annotations

import numpy as np

ROOT = {"mnist": "/coc/flash10/ksingara3/data/torchvision/MNIST/raw",
        "fmnist": "/coc/flash10/ksingara3/data/torchvision/FashionMNIST/raw"}
CLASSES = {"mnist": [str(i) for i in range(10)],
           "fmnist": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag",
                      "Ankle boot"]}


def _idx(path):
    raw = open(path, "rb").read()
    ndim = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load(name: str, split: str):
    import torch
    import torch.nn.functional as F

    pre = "train" if split == "train" else "t10k"
    x = _idx(f"{ROOT[name]}/{pre}-images-idx3-ubyte")
    y = _idx(f"{ROOT[name]}/{pre}-labels-idx1-ubyte").astype(np.int64)
    t = torch.from_numpy(x.copy()).float()[:, None] / 255.0
    t = F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=False).clamp(0, 1)
    out = (t * 255.0).round().to(torch.uint8)[:, 0, :, :, None].repeat(1, 1, 1, 3).numpy()
    return out, y
