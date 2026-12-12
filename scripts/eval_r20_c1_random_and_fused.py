"""Round 20 Targeted GPU Controls (all 5+5 seeds, L40S):

  --mode rand:
    C1 (matched per-class rank-8 LoRA + FiLM -MSE at t=100, trained with CE) on the UNPRETRAINED
    Random backbone (exact same make_independent_random_backbone seed=seed*10+1 as r16 rand_p64).
    Tests whether the pretrained diffusion prior -- rather than per-class LoRA parameterization alone --
    drives complementarity with MLP(z). Saves standalone-val, fused-val, matched lr=3e-4, and zero-human fused-val.

  --mode rcg_bb2:
    Fused-val-selected C1 on frozen RCG and frozen BB2: selects (lr, wd, pass) strictly by minimizing
    fused (MLP + C1) validation human CE (matching the exact fused-val selection rule used for MLP + RCG val-t!),
    plus strictly zero-human fused (zh_mlp + C1) validation label CE.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.eval_r19_matched_controls import (  # noqa: E402
    _score_from_sd,
    _score_perclass_t100,
    _val_human_ce,
    _val_label_ce,
)
from scripts.run_r13_cifar10h_audit import CACHE_PATH, CLASS_NAMES, _softmax_np  # noqa: E402
from scripts.train_r15_backbone2 import OUT_PT as BB2_PT, build_backbone2  # noqa: E402


def _fast_fused_val_ce(mlp_v_z: np.ndarray, c1_v_raw: np.ndarray, targets_v: np.ndarray) -> float:
    """Fast 2-weight nonnegative fusion validation CE on val_idx (matching _fit_nonneg_mix_targets)."""
    s2 = c1_v_raw.astype(np.float64)
    s2 = s2 - s2.mean(axis=1, keepdims=True)
    s2 = s2 / (float(s2.std()) + 1e-8)
    S = np.stack([mlp_v_z, s2], axis=0)

    def _loss_grad(w: np.ndarray):
        logits = w[0] * S[0] + w[1] * S[1]
        p = _softmax_np(logits)
        ce = float(-np.mean(np.sum(targets_v * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))
        reg = 1e-5 * float(np.sum(w ** 2))
        diff = (p - targets_v) / len(targets_v)
        g0 = float(np.sum(S[0] * diff)) + 2e-5 * w[0]
        g1 = float(np.sum(S[1] * diff)) + 2e-5 * w[1]
        return ce + reg, np.array([g0, g1], dtype=np.float64)

    res = minimize(_loss_grad, np.array([0.5, 0.5]), jac=True, method="L-BFGS-B", bounds=[(0.0, 20.0), (0.0, 20.0)])
    logits = res.x[0] * S[0] + res.x[1] * S[1]
    p = _softmax_np(logits)
    return float(-np.mean(np.sum(targets_v * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))


def _train_c1_multi_select(
    base_mlp: nn.Module,
    ac: torch.Tensor,
    Z_tr_t: torch.Tensor,
    y_tr: np.ndarray,
    Z_val_t: torch.Tensor,
    p_hum_val: np.ndarray,
    y_val: np.ndarray,
    y_val_oh: np.ndarray,
    mlp_v_z: np.ndarray,
    zh_mlp_v_z: np.ndarray,
    dev: torch.device,
    seed: int,
    bpc: int,
    lr: float,
    wd: float,
    eval_passes: tuple[int, ...] = (8, 16, 32, 64),
    n_train_eps: int = 2,
) -> dict:
    """Train C1 (exact same architecture as R19) and track best checkpoint on:
       - standalone val_human_ce
       - fused (MLP + C1) val_human_ce
       - strictly zero-human fused (zh_mlp + C1) val_label_ce
    """
    learner = ConditionalRDMLearner(
        base_mlp, ac, CLASS_NAMES, dev,
        shared_backbone=False, rank=8, use_t_mod=True,
        lr=lr, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
        alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
        score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
    )
    adapter = learner.adapter
    cond_params = [adapter.cond_emb] + ([adapter.cond_mod] if adapter.cond_mod is not None else [])
    cond_ids = {id(p) for p in cond_params}
    lora_params = [p for p in adapter.parameters() if id(p) not in cond_ids]
    log_tau = nn.Parameter(torch.tensor(0.0, device=dev))
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": lr, "weight_decay": 0.0},
        {"params": cond_params, "lr": lr * 3.0, "weight_decay": 0.0},
        {"params": [log_tau], "lr": lr * 3.0, "weight_decay": 0.0},
    ])
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(dev)
    ab = ac[100]
    sq_a, sq_1ma = ab.sqrt(), (1.0 - ab).sqrt()
    w_t = float(1.0 / (1.0 - ab).clamp_min(1e-3).item())
    bf_en = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator(device=dev).manual_seed(seed + 4141)
    pass_rng = np.random.default_rng(seed + 55555)
    cls_idx = [np.where(y_tr == c)[0].copy() for c in range(10)]

    best = {
        "stand": [1e9, None, None],
        "fused": [1e9, None, None],
        "fused_lbl": [1e9, None, None],
    }

    for p_idx in range(1, max(eval_passes) + 1):
        adapter.train()
        for ci in range(10):
            pass_rng.shuffle(cls_idx[ci])
        n_steps = max(1, math.ceil(max(len(ix) for ix in cls_idx) / bpc))
        for st in range(n_steps):
            bix = [cls_idx[int(ci)][st * bpc:(st + 1) * bpc] for ci in pass_rng.permutation(10)]
            bix = [s for s in bix if len(s) > 0]
            if not bix:
                continue
            ix = np.concatenate(bix)
            xb, yb = Z_tr_t[ix], yt[ix]
            B, D = xb.shape
            eps = torch.randn((B, n_train_eps, D), device=dev, generator=g)
            zt = (sq_a * xb.unsqueeze(1) + sq_1ma * eps).reshape(B * n_train_eps, D)
            tvec = torch.full((B * n_train_eps,), 100, device=dev, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            sc_cols = []
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                for ci in range(10):
                    pred = adapter(base_mlp, zt, tvec, ci)
                    mse = (pred.float().reshape(B, n_train_eps, D) - xb.unsqueeze(1)).pow(2).mean(dim=(1, 2))
                    sc_cols.append(-256.0 * w_t * mse)
                logits = torch.stack(sc_cols, dim=1)
                logits = (logits - logits.mean(dim=1, keepdim=True)) * log_tau.exp().clamp(0.05, 50.0)
                loss = loss_fn(logits, yb) + wd * adapter.l2_norm_sq()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
            opt.step()

        if p_idx in eval_passes:
            sc_v = _score_perclass_t100(base_mlp, adapter, ac, Z_val_t, dev, seed, n_eps=8, batch=256)
            v_stand = _val_human_ce(sc_v, p_hum_val)
            v_fused = _fast_fused_val_ce(mlp_v_z, sc_v, p_hum_val)
            v_flbl = _fast_fused_val_ce(zh_mlp_v_z, sc_v, y_val_oh)
            sd_cpu = None
            for key, val in (("stand", v_stand), ("fused", v_fused), ("fused_lbl", v_flbl)):
                if val < best[key][0]:
                    if sd_cpu is None:
                        sd_cpu = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                    best[key] = [val, p_idx, sd_cpu]

    del learner, adapter
    torch.cuda.empty_cache()
    return best


def run_backbone_c1(
    base_mlp: nn.Module,
    ac: torch.Tensor,
    Z_tr_t: torch.Tensor,
    y_tr: np.ndarray,
    Z_te_t: torch.Tensor,
    val_idx: np.ndarray,
    p_hum: np.ndarray,
    y_te: np.ndarray,
    mlp_v_z: np.ndarray,
    zh_mlp_v_z: np.ndarray,
    dev: torch.device,
    seed: int,
    bpc: int,
    tag: str,
    save_stand_and_3e4: bool = False,
) -> tuple[dict[str, np.ndarray], dict]:
    Z_val_t = Z_te_t[val_idx]
    p_hum_val = p_hum[val_idx]
    y_val = y_te[val_idx]
    y_val_oh = np.eye(10, dtype=np.float64)[y_val]

    gbest = {
        "stand": [1e9, None, None],
        "fused": [1e9, None, None],
        "fused_lbl": [1e9, None, None],
        "lr3e4_stand": [1e9, None, None],
        "lr3e4_fused": [1e9, None, None],
    }
    for lr in (3e-4, 1e-3):
        for wd in (1e-5, 1e-4, 1e-3, 1e-2):
            b = _train_c1_multi_select(
                base_mlp, ac, Z_tr_t, y_tr, Z_val_t, p_hum_val, y_val, y_val_oh,
                mlp_v_z, zh_mlp_v_z, dev, seed, bpc, lr=lr, wd=wd,
            )
            for key in ("stand", "fused", "fused_lbl"):
                if b[key][0] < gbest[key][0]:
                    gbest[key] = [b[key][0], {"lr": lr, "wd": wd, "pass": b[key][1], "val_ce": round(b[key][0], 5)}, b[key][2]]
            if abs(lr - 3e-4) < 1e-9:
                if b["stand"][0] < gbest["lr3e4_stand"][0]:
                    gbest["lr3e4_stand"] = [b["stand"][0], {"lr": lr, "wd": wd, "pass": b["stand"][1], "val_ce": round(b["stand"][0], 5)}, b["stand"][2]]
                if b["fused"][0] < gbest["lr3e4_fused"][0]:
                    gbest["lr3e4_fused"] = [b["fused"][0], {"lr": lr, "wd": wd, "pass": b["fused"][1], "val_ce": round(b["fused"][0], 5)}, b["fused"][2]]

    # Score distinct winners once with full 64 shared draws
    sd_cache: dict[int, np.ndarray] = {}

    def _sc(sd_cpu: dict) -> np.ndarray:
        sid = id(sd_cpu)
        if sid not in sd_cache:
            sd_cache[sid] = _score_from_sd(base_mlp, ac, Z_te_t, dev, seed, sd_cpu)
        return sd_cache[sid]

    scores = {
        f"c1_{tag}_fused": _sc(gbest["fused"][2]),
        f"c1_{tag}_fused_lbl": _sc(gbest["fused_lbl"][2]),
        f"c1_{tag}_lr3e4_fused": _sc(gbest["lr3e4_fused"][2]),
    }
    meta = {
        f"c1_{tag}_fused_cfg": gbest["fused"][1],
        f"c1_{tag}_fused_lbl_cfg": gbest["fused_lbl"][1],
        f"c1_{tag}_lr3e4_fused_cfg": gbest["lr3e4_fused"][1],
    }
    if save_stand_and_3e4:
        scores[f"c1_{tag}_val"] = _sc(gbest["stand"][2])
        scores[f"c1_{tag}_lr3e4"] = _sc(gbest["lr3e4_stand"][2])
        meta[f"c1_{tag}_val_cfg"] = gbest["stand"][1]
        meta[f"c1_{tag}_lr3e4_cfg"] = gbest["lr3e4_stand"][1]
    return scores, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rand", "rcg_bb2"], required=True)
    ap.add_argument("--regime", choices=["online_500", "online_2000"], required=True)
    ap.add_argument("--seed_idx", type=int, required=True)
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
    Z_te_t = torch.from_numpy(Z_te).to(dev)

    rdm_eps, _ = load_rcg(dev, verbose=False)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    rcg_mlp = rdm_eps.mlp.eval()
    for p in rcg_mlp.parameters():
        p.requires_grad_(False)

    scores: dict[str, np.ndarray] = {}
    meta: dict = {"mode": args.mode, "regime": args.regime, "seed_idx": s, "seed": seed}

    if args.mode == "rand":
        rand_mlp = make_independent_random_backbone(rcg_mlp, seed=seed * 10 + 1).eval()
        for p in rand_mlp.parameters():
            p.requires_grad_(False)
        del rdm_eps, rcg_mlp
        torch.cuda.empty_cache()
        sc, mt = run_backbone_c1(
            rand_mlp, ac, Z_tr_t, y_tr, Z_te_t, val_idx, p_hum, y_te, mlp_v, zh_mlp_v,
            dev, seed, bpc, "rand", save_stand_and_3e4=True,
        )
        scores.update(sc); meta.update(mt)
        print(f"  [{args.regime} s{s}] C1-Random done ({time.time()-t0:.1f}s) {mt}", flush=True)
    else:
        sc_r, mt_r = run_backbone_c1(
            rcg_mlp, ac, Z_tr_t, y_tr, Z_te_t, val_idx, p_hum, y_te, mlp_v, zh_mlp_v,
            dev, seed, bpc, "rcg", save_stand_and_3e4=False,
        )
        scores.update(sc_r); meta.update(mt_r)
        print(f"  [{args.regime} s{s}] C1-RCG fused-val done ({time.time()-t0:.1f}s) {mt_r}", flush=True)
        del rdm_eps, rcg_mlp
        torch.cuda.empty_cache()

        ck_bb2 = torch.load(BB2_PT, map_location="cpu", weights_only=False)
        bb2_mlp = build_backbone2(dev)
        bb2_mlp.load_state_dict(ck_bb2["ema_state_dict"])
        bb2_mlp.eval()
        for p in bb2_mlp.parameters():
            p.requires_grad_(False)
        sc_b, mt_b = run_backbone_c1(
            bb2_mlp, ac, Z_tr_t, y_tr, Z_te_t, val_idx, p_hum, y_te, mlp_v, zh_mlp_v,
            dev, seed, bpc, "bb2", save_stand_and_3e4=False,
        )
        scores.update(sc_b); meta.update(mt_b)
        print(f"  [{args.regime} s{s}] C1-BB2 fused-val done ({time.time()-t0:.1f}s) {mt_b}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez_compressed(args.out_npz, **scores)
    meta["elapsed_sec"] = round(time.time() - t0, 1)
    with open(args.out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {args.out_npz} ({len(scores)} arrays) in {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
