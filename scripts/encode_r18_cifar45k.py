"""Encode the EXACT 45,000 CIFAR-10 training images strictly disjoint from the 5,000 labeled pool Z_tr.

Matches run_r10_cifar10h_human.py (rng = np.random.default_rng(2026), 500/class) to guarantee
0 overlap with Z_tr (5,000 labeled pool) and 0 overlap with Z_te (10,000 CIFAR-10H test images).
Saves results/cifar10_disjoint45k_moco_z.npy with shape (45000, 256) float32.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.rcg_adapter import load_rcg, rcg_reps  # noqa: E402
from scripts.run_r10_cifar10h_human import CACHE_PATH, _load_cifar_raw  # noqa: E402

OUT_NPY = os.path.join(ROOT, "results", "cifar10_disjoint45k_moco_z.npy")


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr, y_tr, _, _ = _load_cifar_raw()
    assert len(X_tr) == 50000, f"Expected 50000 CIFAR-10 train images, got {len(X_tr)}"

    # Reproduce exact deterministic 5,000 labeled pool indices from run_r10_cifar10h_human.py
    rng = np.random.default_rng(2026)
    keep = []
    for c in range(10):
        idx = np.where(y_tr == c)[0]
        keep.append(rng.choice(idx, size=500, replace=False))
    keep = np.concatenate(keep)
    keep_mask = np.zeros(len(X_tr), dtype=bool)
    keep_mask[keep] = True
    disjoint_idx = np.where(~keep_mask)[0]
    assert len(disjoint_idx) == 45000

    _, enc = load_rcg(dev, verbose=False)

    # Sanity-verify that first 128 of keep match cached Z_tr identically!
    z_cache = np.load(CACHE_PATH)
    Z_check = rcg_reps(enc, X_tr[keep[:128]], dev, batch=128)[:, :, 0, 0].cpu().numpy().astype(np.float32)
    max_diff = float(np.max(np.abs(Z_check - z_cache["Z_tr"][:128])))
    print(f"Sanity check against cached Z_tr[:128]: max_abs_diff={max_diff:.6f}", flush=True)
    assert max_diff < 1e-3, f"Pool mismatch! max_diff={max_diff}"

    # Encode all 45,000 disjoint CIFAR-10 training images
    X_disj = X_tr[disjoint_idx]
    Z_disj = rcg_reps(enc, X_disj, dev, batch=256)[:, :, 0, 0].cpu().numpy().astype(np.float32)
    assert Z_disj.shape == (45000, 256)

    # Verify zero exact duplicates against Z_tr (5k labeled pool)
    z_tr_n = z_cache["Z_tr"] / np.maximum(np.linalg.norm(z_cache["Z_tr"], axis=1, keepdims=True), 1e-8)
    z_dj_n = Z_disj / np.maximum(np.linalg.norm(Z_disj, axis=1, keepdims=True), 1e-8)
    max_cos = float((z_tr_n[:1000] @ z_dj_n.T).max())
    print(f"Encoded disjoint 45k CIFAR-10: {Z_disj.shape}, mean={Z_disj.mean():.4f}, std={Z_disj.std():.4f}, max_cos_vs_Ztr={max_cos:.5f}", flush=True)

    np.save(OUT_NPY, Z_disj)
    print(f"Saved {OUT_NPY} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
