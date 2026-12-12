"""Evaluate the two Round 17 2x2 attribution backbones (mae_in1k & diff_cifar) on CIFAR-10H
using the EXACT SAME splits, seeds, per-class rank-8 LoRA adapters, and 64 shared eval draws as Round 16.

Saves results/r17_2x2_scores_{500,2000}_s{s}.npz containing (10000, 10) score matrices for:
  - diff_cifar_p64_t{50..800} (64 shared Gaussian noise draws, identical to BB2/RCG!)
  - mae_in1k_p64_m{0,15,25,40,50,75} (64 shared random feature masks at 6 masking rates, plus noiseless m0!)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.cond_rdm_learner import ConditionalRDMLearner  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.run_r13_cifar10h_audit import CACHE_PATH, CLASS_NAMES  # noqa: E402
from scripts.run_r13_training_curve import _build_per_class_opts, train_pass_minibatch  # noqa: E402
from scripts.run_r14_cifar10h_mechanisms import T_CURVE, score_diff_matched  # noqa: E402
from scripts.train_r15_backbone2 import build_backbone2  # noqa: E402
from scripts.train_r17_2x2_backbones import DIFF_CIFAR_PT, MAE_CIFAR_PT, MAE_IN1K_PT  # noqa: E402


def train_and_score_mae_lora(
    base_mlp: torch.nn.Module,
    ac: torch.Tensor,
    Z_tr_t: torch.Tensor,
    y_tr: np.ndarray,
    Z_te_t: torch.Tensor,
    dev: torch.device,
    seed: int,
    bpc: int,
    prefix: str = "mae_in1k",
) -> dict[str, np.ndarray]:
    """Train IDENTICAL per-class rank-8 LoRA adapters on frozen MAE-In1k using 25% masking MSE (0 CE)."""
    learner = ConditionalRDMLearner(
        base_mlp, ac, CLASS_NAMES, dev,
        shared_backbone=False, rank=8, use_t_mod=True,
        lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
        alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
        score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
    )
    opts = _build_per_class_opts(learner)
    adapter = learner.adapter
    g = torch.Generator(device=dev).manual_seed(seed + 777)
    pass_rng = np.random.default_rng(seed + 55555)
    cls_idx = [np.where(y_tr == c)[0].copy() for c in range(10)]
    bf_en = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    n_masks = 16
    mask_p = 0.25
    wd = 1e-4

    def _step(xb: torch.Tensor, ci: int):
        B, D = xb.shape
        x_rep = xb.unsqueeze(1).expand(B, n_masks, D).reshape(B * n_masks, D)
        keep = (torch.rand(x_rep.shape, device=dev, generator=g) >= mask_p).float()
        t0v = torch.zeros((B * n_masks,), device=dev, dtype=torch.long)
        opts[ci].zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
            pred = adapter(base_mlp, x_rep * keep, t0v, ci)
            loss = ((pred.float() - x_rep) ** 2).mean()
            l2 = sum((p ** 2).sum() for p in adapter.loras[ci].parameters())
            l2 = l2 + (adapter.cond_emb[ci] ** 2).sum()
            if adapter.cond_mod is not None:
                l2 = l2 + (adapter.cond_mod[ci] ** 2).sum()
            loss = loss + wd * l2
        loss.backward()
        opts[ci].step()

    adapter.train()
    for p_idx in range(1, 65):
        if p_idx == 1:
            for i in range(len(Z_tr_t)):
                _step(Z_tr_t[i:i + 1], int(y_tr[i]))
        else:
            for ci in range(10):
                pass_rng.shuffle(cls_idx[ci])
            n_steps = max(1, math.ceil(max(len(ix) for ix in cls_idx) / bpc))
            for st in range(n_steps):
                for ci in pass_rng.permutation(10):
                    ci_i = int(ci)
                    sl = cls_idx[ci_i][st * bpc:(st + 1) * bpc]
                    if len(sl) == 0:
                        continue
                    _step(Z_tr_t[sl], ci_i)

    # Score with 64 shared random masks across multiple masking levels (0, 15, 25, 40, 50, 75%)
    adapter.eval()
    N, D = Z_te_t.shape
    mask_grid = (0, 15, 25, 40, 50, 75)
    out = {f"{prefix}_p64_m{m}": np.zeros((N, 10), dtype=np.float32) for m in mask_grid}
    ge = torch.Generator(device=dev).manual_seed(seed * 1009 + 31)
    n_eps = 64
    batch = 256
    with torch.no_grad():
        for start in range(0, N, batch):
            zb = Z_te_t[start:start + batch]
            B = zb.shape[0]
            for mp_int in mask_grid:
                mp = mp_int / 100.0
                if mp_int == 0:
                    t0v = torch.zeros((B,), device=dev, dtype=torch.long)
                    for ci in range(10):
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                            pred = adapter(base_mlp, zb, t0v, ci)
                        mse = (pred.float() - zb).pow(2).mean(dim=1)
                        out[f"{prefix}_p64_m{mp_int}"][start:start + B, ci] = (-256.0 * mse).cpu().numpy()
                else:
                    acc_mse = torch.zeros((B, 10), device=dev, dtype=torch.float32)
                    u = torch.rand((B, n_eps, D), device=dev, generator=ge)
                    keep = (u >= mp).float()
                    for ck in range(2):  # 2 chunks of 32
                        kp = keep[:, ck * 32:(ck + 1) * 32, :]
                        zin = (zb.unsqueeze(1) * kp).reshape(B * 32, D)
                        t0v = torch.zeros((B * 32,), device=dev, dtype=torch.long)
                        for ci in range(10):
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                                pred = adapter(base_mlp, zin, t0v, ci)
                            acc_mse[:, ci] += (pred.float().reshape(B, 32, D) - zb.unsqueeze(1)).pow(2).mean(dim=(1, 2)) * 0.5
                    out[f"{prefix}_p64_m{mp_int}"][start:start + B] = (-256.0 * acc_mse).cpu().numpy()
    del learner, adapter
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["online_500", "online_2000"], required=True)
    ap.add_argument("--seed_idx", type=int, required=True)
    ap.add_argument("--out_npz", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z = np.load(CACHE_PATH)
    Z_pool, y_pool = z["Z_tr"].astype(np.float32), z["y_tr"].astype(np.int64)
    Z_te = z["Z_te"].astype(np.float32)
    Z_te_t = torch.from_numpy(Z_te).to(dev)

    rdm_eps, _ = load_rcg(dev, verbose=False)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    del rdm_eps
    torch.cuda.empty_cache()

    if args.regime == "online_500":
        n_per_class, seed_base, bpc = 50, 95000, 5
    else:
        n_per_class, seed_base, bpc = 200, 96000, 10

    s = args.seed_idx
    seed = seed_base + s
    rng = np.random.default_rng(seed)
    sel = np.concatenate([rng.choice(np.where(y_pool == c)[0], size=n_per_class, replace=False) for c in range(10)])
    rng.shuffle(sel)
    Z_tr, y_tr = Z_pool[sel], y_pool[sel]
    Z_tr_t = torch.from_numpy(Z_tr).to(dev)

    scores: dict[str, np.ndarray] = {}

    # 1. Diff-CIFAR (6x768 diffusion pretrained ONLY on unlabeled CIFAR-10 train embeddings)
    t_dc = time.time()
    ck_dc = torch.load(DIFF_CIFAR_PT, map_location="cpu", weights_only=False)
    bb_dc = build_backbone2(dev)
    bb_dc.load_state_dict(ck_dc["ema_state_dict"])
    bb_dc.eval()
    for p in bb_dc.parameters():
        p.requires_grad_(False)

    learner = ConditionalRDMLearner(
        bb_dc, ac, CLASS_NAMES, dev,
        shared_backbone=False, rank=8, use_t_mod=True,
        lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
        alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
        score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
    )
    pass_rng = np.random.default_rng(seed + 55555)
    per_cls_opts = _build_per_class_opts(learner)
    for p_idx in range(1, 65):
        if p_idx == 1:
            for i in range(len(Z_tr)):
                learner.study(Z_tr_t[i], CLASS_NAMES[int(y_tr[i])], lab_context=False)
        else:
            train_pass_minibatch(learner, per_cls_opts, Z_tr_t, y_tr, pass_rng, batch_per_class=bpc)
    d_sc = score_diff_matched(learner, Z_te_t, t_grid=T_CURVE, n_eps=64, batch=256, seed=seed, use_bf16=True)
    for tv in T_CURVE:
        scores[f"diff_cifar_p64_t{tv}"] = d_sc[tv].astype(np.float32)
    del learner, bb_dc
    torch.cuda.empty_cache()
    print(f"  [{args.regime} s{s}] diff_cifar P=64 done ({time.time()-t_dc:.1f}s)", flush=True)

    # 2. MAE-In1k (6x768 non-diffusion MAE pretrained on EXACT SAME 50k unlabeled ImageNet embeddings)
    t_m = time.time()
    ck_m = torch.load(MAE_IN1K_PT, map_location="cpu", weights_only=False)
    bb_m = build_backbone2(dev)
    bb_m.load_state_dict(ck_m["ema_state_dict"])
    bb_m.eval()
    for p in bb_m.parameters():
        p.requires_grad_(False)
    mae_sc = train_and_score_mae_lora(bb_m, ac, Z_tr_t, y_tr, Z_te_t, dev, seed, bpc, prefix="mae_in1k")
    scores.update(mae_sc)
    del bb_m
    torch.cuda.empty_cache()
    print(f"  [{args.regime} s{s}] mae_in1k P=64 done ({time.time()-t_m:.1f}s)", flush=True)

    # 3. MAE-CIFAR (6x768 non-diffusion MAE pretrained ONLY on 50k unlabeled CIFAR-10 train embeddings)
    t_mc = time.time()
    ck_mc = torch.load(MAE_CIFAR_PT, map_location="cpu", weights_only=False)
    bb_mc = build_backbone2(dev)
    bb_mc.load_state_dict(ck_mc["ema_state_dict"])
    bb_mc.eval()
    for p in bb_mc.parameters():
        p.requires_grad_(False)
    maec_sc = train_and_score_mae_lora(bb_mc, ac, Z_tr_t, y_tr, Z_te_t, dev, seed, bpc, prefix="mae_cifar")
    scores.update(maec_sc)
    del bb_mc
    torch.cuda.empty_cache()
    print(f"  [{args.regime} s{s}] mae_cifar P=64 done ({time.time()-t_mc:.1f}s)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez_compressed(args.out_npz, **scores)
    print(f"Saved {args.out_npz} ({len(scores)} arrays) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
