"""Round 21 Targeted GPU Controls (all 5+5 seeds, L40S):

  --mode cif45k:
    C1 (matched per-class rank-8 LoRA + FiLM -MSE at t=100, trained with CE) on the frozen
    IN-DOMAIN pretrained Diff-CIFAR-45k backbone (results/r18_diff_cif45k_6x768.pt).
    Completes the 4-backbone C1 prior ablation:
      Random (unpretrained) vs. Diff-CIFAR-45k (9M in-domain) vs. BB2 (9M ImageNet-50k) vs. RCG (63M ImageNet-1.28M).
    Saves standalone-val, fused-val, matched lr=3e-4, and zero-human fused-val under the exact same grid.

  --mode uncond:
    Computes exact 64-draw unconditional frozen-prior denoising scores s0(z; t=100) (zero adapters)
    for RCG, BB2, Diff-CIFAR-45k, and Random across all 10,000 CIFAR-10H test photographs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.cond_rdm_learner import make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.eval_r20_c1_random_and_fused import run_backbone_c1  # noqa: E402
from scripts.run_r13_cifar10h_audit import CACHE_PATH  # noqa: E402
from scripts.train_r15_backbone2 import OUT_PT as BB2_PT, build_backbone2  # noqa: E402

DIFF_CIF45K_PT = os.path.join(ROOT, "results", "r18_diff_cif45k_6x768.pt")


@torch.no_grad()
def score_unconditional_t(
    base_mlp: torch.nn.Module,
    ac: torch.Tensor,
    Z_t: torch.Tensor,
    dev: torch.device,
    t_val: int = 100,
    n_eps: int = 64,
    batch: int = 512,
    seed: int = 20261212,
) -> np.ndarray:
    """Unconditional frozen prior score s0(z; t) = -w(t) * E_eps[||z_hat(z_t, t) - z||_2^2] (zero adapters)."""
    base_mlp.eval()
    N, D = Z_t.shape
    ab = ac[t_val]
    sq_a = ab.sqrt()
    sq_1ma = (1.0 - ab).sqrt()
    w_t = float(1.0 / (1.0 - ab).clamp_min(1e-3).item())
    g = torch.Generator(device=dev).manual_seed(seed + t_val * 13)
    out = np.zeros(N, dtype=np.float64)
    for start in range(0, N, batch):
        zb = Z_t[start:start + batch]
        B = zb.shape[0]
        mse_acc = torch.zeros(B, device=dev, dtype=torch.float64)
        for _ in range(n_eps):
            eps = torch.randn((B, D), device=dev, generator=g, dtype=zb.dtype)
            zt = sq_a * zb + sq_1ma * eps
            tv = torch.full((B,), t_val, device=dev, dtype=torch.long)
            ctx = torch.zeros(B, 1, 512, device=dev)
            pred = base_mlp(zt[:, :, None, None], tv, context=ctx).squeeze(-1).squeeze(-1).float()
            mse_acc += ((pred - zb.float()) ** 2).mean(dim=-1).double()
        out[start:start + B] = -w_t * (mse_acc / n_eps).cpu().numpy()
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cif45k", "uncond"], required=True)
    ap.add_argument("--regime", choices=["online_500", "online_2000"], default="online_500")
    ap.add_argument("--seed_idx", type=int, default=0)
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--out_meta", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z = np.load(CACHE_PATH)
    Z_pool, y_pool = z["Z_tr"].astype(np.float32), z["y_tr"].astype(np.int64)
    Z_te, y_te = z["Z_te"].astype(np.float32), z["y_te"].astype(np.int64)
    hc = z["human_counts"].astype(np.float64)
    p_hum = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)
    Z_te_t = torch.from_numpy(Z_te).to(dev)

    rdm_eps, _ = load_rcg(dev, verbose=False)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    rcg_mlp = rdm_eps.mlp.eval()
    for p in rcg_mlp.parameters():
        p.requires_grad_(False)

    if args.mode == "uncond":
        scores = {}
        scores["uncond_rcg_t100"] = score_unconditional_t(rcg_mlp, ac, Z_te_t, dev, t_val=100, batch=1024)
        print(f"  uncond_rcg_t100 done ({time.time()-t0:.1f}s)", flush=True)
        rand_mlp = make_independent_random_backbone(rcg_mlp, seed=95000 * 10 + 1).eval()
        scores["uncond_rand_t100"] = score_unconditional_t(rand_mlp, ac, Z_te_t, dev, t_val=100, batch=1024)
        print(f"  uncond_rand_t100 done ({time.time()-t0:.1f}s)", flush=True)
        del rdm_eps, rcg_mlp, rand_mlp
        torch.cuda.empty_cache()

        for tag, pt_path in (("bb2", BB2_PT), ("diff_cif45k", DIFF_CIF45K_PT)):
            ck = torch.load(pt_path, map_location="cpu", weights_only=False)
            bb = build_backbone2(dev)
            bb.load_state_dict(ck["ema_state_dict"])
            bb.eval()
            scores[f"uncond_{tag}_t100"] = score_unconditional_t(bb, ac, Z_te_t, dev, t_val=100, batch=1024)
            print(f"  uncond_{tag}_t100 done ({time.time()-t0:.1f}s)", flush=True)
            del bb
            torch.cuda.empty_cache()

        os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
        np.savez_compressed(args.out_npz, **scores)
        meta = {"mode": "uncond", "keys": list(scores.keys()), "elapsed_sec": round(time.time() - t0, 1)}
        with open(args.out_meta, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Saved {args.out_npz} ({len(scores)} arrays) in {meta['elapsed_sec']}s", flush=True)
        return

    # --mode cif45k
    del rdm_eps, rcg_mlp
    torch.cuda.empty_cache()

    tag_reg = "500" if args.regime == "online_500" else "2000"
    npz16 = np.load(os.path.join(ROOT, "results", f"r16_scores_{tag_reg}_s{args.seed_idx}.npz"))
    val_idx = npz16["val_idx"]
    mlp_v = npz16["mlp_p64_val_wd"][val_idx].astype(np.float64)
    mlp_v = (mlp_v - mlp_v.mean(axis=1, keepdims=True)) / (float(mlp_v.std()) + 1e-8)
    zh_mlp_v = npz16["mlp_p64_wd1e4"][val_idx].astype(np.float64)
    zh_mlp_v = (zh_mlp_v - zh_mlp_v.mean(axis=1, keepdims=True)) / (float(zh_mlp_v.std()) + 1e-8)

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

    ck = torch.load(DIFF_CIF45K_PT, map_location="cpu", weights_only=False)
    cif_mlp = build_backbone2(dev)
    cif_mlp.load_state_dict(ck["ema_state_dict"])
    cif_mlp.eval()
    for p in cif_mlp.parameters():
        p.requires_grad_(False)

    sc, mt = run_backbone_c1(
        cif_mlp, ac, Z_tr_t, y_tr, Z_te_t, val_idx, p_hum, y_te, mlp_v, zh_mlp_v,
        dev, seed, bpc, "cif45k", save_stand_and_3e4=True,
    )
    meta = {"mode": "cif45k", "regime": args.regime, "seed_idx": s, "seed": seed, **mt, "elapsed_sec": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez_compressed(args.out_npz, **sc)
    with open(args.out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{args.regime} s{s}] C1-Diff-CIFAR-45k done ({meta['elapsed_sec']}s) {mt}", flush=True)


if __name__ == "__main__":
    main()
