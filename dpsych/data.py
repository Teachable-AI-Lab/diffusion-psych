"""MPI3D-real stimulus world: memmap access, development/test split, and item -> photograph sampling.

MPI3D-real (Gondal et al., 2019): 1,036,800 real 64x64 RGB photographs, factor grid in this order:
  color(6), shape(6), size(2), camera(3), background(3), horizontal(40), vertical(40).
The npz stores them flattened in C order over that grid, so a factor tuple maps to an index by ravel.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

ROOT = "/coc/flash10/ksingara3/data/mpi3d"
NPZ = os.path.join(ROOT, "mpi3d_real.npz")
NPY = os.path.join(ROOT, "mpi3d_real_images.npy")  # uint8 (N, 64, 64, 3), written by scripts/convert_mpi3d.py

FACTORS = ("color", "shape", "size", "camera", "background", "horizontal", "vertical")
SIZES = (6, 6, 2, 3, 3, 40, 40)
N_IMAGES = int(np.prod(SIZES))
COLOR_NAMES = ("white", "green", "red", "blue", "brown", "olive")
SHAPE_NAMES = ("cone", "cube", "cylinder", "hexagonal", "pyramid", "sphere")
SIZE_NAMES = ("small", "large")
CAMERA_NAMES = ("top", "center", "bottom")
BACKGROUND_NAMES = ("purple", "sea_green", "salmon")

HOLDOUT_FRAC = 0.20
SPLIT_SEED = 20261202


def images(mmap: bool = True) -> np.ndarray:
    """All photographs as a uint8 (N, 64, 64, 3) array (memory-mapped)."""
    return np.load(NPY, mmap_mode="r" if mmap else None)


def factor_index(**f) -> np.ndarray:
    """Indices of every photograph matching the given factor constraints.

    Each keyword is a factor name mapped to an int, a sequence of ints, or None (any value).
    """
    axes = []
    for name, size in zip(FACTORS, SIZES):
        v = f.get(name)
        if v is None:
            axes.append(np.arange(size))
        else:
            axes.append(np.atleast_1d(np.asarray(v, dtype=np.int64)))
    unknown = set(f) - set(FACTORS)
    if unknown:
        raise KeyError(f"unknown factors {unknown}")
    grids = np.meshgrid(*axes, indexing="ij")
    return np.ravel_multi_index([g.ravel() for g in grids], SIZES)


def factors_of(idx) -> np.ndarray:
    """(len(idx), 7) factor values of photograph indices."""
    return np.stack(np.unravel_index(np.asarray(idx), SIZES), axis=-1)


def holdout_mask() -> np.ndarray:
    """Boolean (N,) mask, True = held out of development (pool for test photographs)."""
    rng = np.random.default_rng(SPLIT_SEED)
    return rng.random(N_IMAGES) < HOLDOUT_FRAC


@dataclass
class ItemSampler:
    """Draws photographs of abstract items. Each draw is a fresh photograph (nuisance factors vary)."""

    pool: str = "holdout"  # "holdout" (both halves), "study", "test" (disjoint halves of holdout), or "all"
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        if self.pool == "all":
            self.mask = None
        else:
            h = holdout_mask()
            half = np.random.default_rng(SPLIT_SEED + 1).random(N_IMAGES) < 0.5
            self.mask = {"holdout": h, "study": h & half, "test": h & ~half}[self.pool]
        self._cache: dict = {}

    def candidates(self, spec: dict) -> np.ndarray:
        key = tuple(sorted((k, tuple(np.atleast_1d(v).tolist()) if v is not None else None) for k, v in spec.items()))
        if key not in self._cache:
            idx = factor_index(**spec)
            if self.mask is not None:
                idx = idx[self.mask[idx]]
            if len(idx) == 0:
                raise ValueError(f"no photographs for {spec}")
            self._cache[key] = idx
        return self._cache[key]

    def draw(self, spec: dict, n: int = 1) -> np.ndarray:
        c = self.candidates(spec)
        return self.rng.choice(c, size=n, replace=len(c) < n)


def to_tensor_batch(imgs_uint8: np.ndarray):
    """uint8 (B,64,64,3) -> float32 torch (B,3,64,64) in [-1, 1]."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(imgs_uint8)).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1.0
