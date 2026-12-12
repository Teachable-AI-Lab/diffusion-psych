"""Round 19 Matched Objective-Swap & Widened Interior-Grid Discriminative Controls (all 5+5 seeds).

Saves results/r19_scores_{500,2000}_s{s}.npz and results/r19_meta_{500,2000}_s{s}.json containing:
  1. C1 (Matched Per-Class LoRA + Cross-Entropy Objective Swap) on BOTH frozen RCG & BB2:
       EXACT SAME SeparateConditionalAdapter (10 per-class rank-8 LoRAs + cond_emb + FiLM t-mod),
       scoring -MSE at t=100, trained with CrossEntropyLoss on the 10 per-class scores across
       lr in {3e-4, 1e-3} x wd in {1e-4, 1e-2, 1e-1, 1.0} with validation early stopping (P in {8,16,32,64}).
       Saves: c1_rcg_val, c1_rcg_lr3e4, c1_bb2_val.
  2. C1-GenInit (Path to 4.5!): Initialize EXACT SAME per-class LoRA adapters from the trained
       generative denoiser (64-pass pure denoising), then fine-tune discriminatively with CE on the
       10 per-class t=100 scores (lr in {1e-4, 3e-4}, early stopping at {4, 8, 16, 32} passes).
       Saves: c1_geninit_rcg_val, c1_geninit_bb2_val.
  3. Widened Interior-Grid DDAE PCA-MLP (blocks {0,1,2,5,11} for RCG, {0,1,3,5} for BB2;
       t in {0,20,100}; k in {16,32,64,128}; coupled L2 wd in {0.03,0.1,0.3,1.0,3.0,10.0};
       early stopping at passes {8,16,32,64}).
       Saves: ddae_wide_rcg_mlp, ddae_wide_bb2_mlp.
  4. Widened Interior-Grid Shared LoRA+CE (with z-skip & early-block option + coupled L2 wd in
       {0.01,0.1,1.0,3.0,10.0} x lr in {1e-4,3e-4,1e-3} + early stopping at {8,16,32,64}).
       Saves: lorace_wide_rcg, lorace_wide_bb2.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.cond_rdm_learner import ConditionalRDMLearner  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.eval_r18_controls import extract_ddae_hidden  # noqa: E402
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    CACHE_PATH,
    CLASS_NAMES,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
)
from scripts.run_r13_training_curve import _build_per_class_opts, train_pass_minibatch  # noqa: E402
from scripts.train_r15_backbone2 import OUT_PT as BB2_PT, build_backbone2  # noqa: E402


# -------------------- Helpers: Fast Val-Only Calibration & Label-Only Val CE --------------------
def _val_label_ce(sc_val: np.ndarray, y_val: np.ndarray) -> float:
    """Strictly zero-human-data validation CE: 1D temperature on hard labels y_val."""
    s64 = sc_val.astype(np.float64)
    s64 = s64 - s64.mean(axis=1, keepdims=True)
    sd = float(s64.std()) + 1e-8
    sn = s64 / sd

    def _nll(log_t: float) -> float:
        z = sn * math.exp(log_t)
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float(np.mean(lse - z[np.arange(len(y_val)), y_val]))

    res = minimize_scalar(_nll, bounds=(-4.0, 4.0), method="bounded")
    return float(res.fun)


def _val_human_ce(sc_val: np.ndarray, p_hum_val: np.ndarray) -> float:
    """Fast validation-only human CE with 1D temperature fit."""
    s64 = sc_val.astype(np.float64)
    s64 = s64 - s64.mean(axis=1, keepdims=True)
    sd = float(s64.std()) + 1e-8
    sn = s64 / sd

    def _ce(log_t: float) -> float:
        z = sn * math.exp(log_t)
        z = z - z.max(axis=1, keepdims=True)
        lsm = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-np.mean(np.sum(p_hum_val * lsm, axis=1)))

    res = minimize_scalar(_ce, bounds=(-4.0, 4.0), method="bounded")
    return float(res.fun)


# -------------------- Helpers: Score Per-Class Adapter at t=100 (64 shared draws) --------------------
@torch.no_grad()
def _score_perclass_t100(
    base_mlp: nn.Module,
    adapter: nn.Module,
    ac: torch.Tensor,
    Z_te_t: torch.Tensor,
    dev: torch.device,
    seed: int,
    n_eps: int = 64,
    batch: int = 256,
) -> np.ndarray:
    adapter.eval()
    N, D = Z_te_t.shape
    out = np.zeros((N, 10), dtype=np.float32)
    ab = ac[100]
    sq_a = ab.sqrt()
    sq_1ma = (1.0 - ab).sqrt()
    w_t = float(1.0 / (1.0 - ab).clamp_min(1e-3).item())
    bf_en = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    g = torch.Generator(device=dev).manual_seed(seed * 1009 + 100)
    chunks = max(1, n_eps // 16)
    ch_sz = n_eps // chunks
    for start in range(0, N, batch):
        zb = Z_te_t[start:start + batch]
        B = zb.shape[0]
        acc = torch.zeros((B, 10), device=dev, dtype=torch.float32)
        for _ in range(chunks):
            eps = torch.randn((B, ch_sz, D), device=dev, generator=g)
            zt = (sq_a * zb.unsqueeze(1) + sq_1ma * eps).reshape(B * ch_sz, D)
            tvec = torch.full((B * ch_sz,), 100, device=dev, dtype=torch.long)
            for ci in range(10):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                    pred = adapter(base_mlp, zt, tvec, ci)
                mse = (pred.float().reshape(B, ch_sz, D) - zb.unsqueeze(1)).pow(2).mean(dim=(1, 2))
                acc[:, ci] += mse / chunks
        out[start:start + B] = (-256.0 * w_t * acc).cpu().numpy()
    return out


# -------------------- 1 & 2. C1 (Matched Per-Class LoRA + CE) & C1-GenInit --------------------
def _train_c1_single(
    base_mlp: nn.Module,
    ac: torch.Tensor,
    Z_tr_t: torch.Tensor,
    y_tr: np.ndarray,
    Z_te_t: torch.Tensor,
    p_hum: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    dev: torch.device,
    seed: int,
    bpc: int,
    lr: float,
    wd: float,
    init_adapter_sd: dict | None = None,
    eval_passes: tuple[int, ...] = (8, 16, 32, 64),
    n_train_eps: int = 2,
) -> tuple[float, int, dict, float, int, dict]:
    """Train EXACT SAME SeparateConditionalAdapter with CrossEntropyLoss on 10 per-class t=100 scores.
    Saves lightweight CPU state_dicts on val improvement; caller runs 64-draw full test scoring ONLY on winners!
    """
    learner = ConditionalRDMLearner(
        base_mlp, ac, CLASS_NAMES, dev,
        shared_backbone=False, rank=8, use_t_mod=True,
        lr=lr, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
        alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
        score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
    )
    adapter = learner.adapter
    if init_adapter_sd is not None:
        adapter.load_state_dict(init_adapter_sd)

    # Match ConditionalRDMLearner param groups (3x lr on cond_emb / cond_mod) + learnable scalar temp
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
    max_p = max(eval_passes)
    p_hum_val = p_hum[val_idx]
    y_val = y_te[val_idx]

    best_vhum, bp_hum, sd_hum = 1e9, eval_passes[0], None
    best_vlbl, bp_lbl, sd_lbl = 1e9, eval_passes[0], None

    def _step_ix(ix_np: np.ndarray):
        xb = Z_tr_t[ix_np]
        yb = yt[ix_np]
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
            ce = loss_fn(logits, yb)
            loss = ce + wd * adapter.l2_norm_sq()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
        opt.step()

    for p_idx in range(1, max_p + 1):
        adapter.train()
        for ci in range(10):
            pass_rng.shuffle(cls_idx[ci])
        n_steps = max(1, math.ceil(max(len(ix) for ix in cls_idx) / bpc))
        for st in range(n_steps):
            bix = []
            for ci in pass_rng.permutation(10):
                sl = cls_idx[int(ci)][st * bpc:(st + 1) * bpc]
                if len(sl) > 0:
                    bix.append(sl)
            if bix:
                _step_ix(np.concatenate(bix))

        if p_idx in eval_passes:
            sc_v = _score_perclass_t100(base_mlp, adapter, ac, Z_te_t[val_idx], dev, seed, n_eps=8, batch=256)
            vhum = _val_human_ce(sc_v, p_hum_val)
            vlbl = _val_label_ce(sc_v, y_val)
            sd_cpu = None
            if vhum < best_vhum:
                sd_cpu = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                best_vhum, bp_hum, sd_hum = vhum, p_idx, sd_cpu
            if vlbl < best_vlbl:
                if sd_cpu is None:
                    sd_cpu = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
                best_vlbl, bp_lbl, sd_lbl = vlbl, p_idx, sd_cpu

    del learner, adapter
    torch.cuda.empty_cache()
    return best_vhum, bp_hum, sd_hum, best_vlbl, bp_lbl, sd_lbl


def _score_from_sd(
    base_mlp: nn.Module,
    ac: torch.Tensor,
    Z_te_t: torch.Tensor,
    dev: torch.device,
    seed: int,
    sd_cpu: dict,
) -> np.ndarray:
    learner = ConditionalRDMLearner(
        base_mlp, ac, CLASS_NAMES, dev,
        shared_backbone=False, rank=8, use_t_mod=True,
        lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
        alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
        score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
    )
    learner.adapter.load_state_dict({k: v.to(dev) for k, v in sd_cpu.items()})
    sc = _score_perclass_t100(base_mlp, learner.adapter, ac, Z_te_t, dev, seed, n_eps=64, batch=256)
    del learner
    torch.cuda.empty_cache()
    return sc


def run_c1_and_geninit(
    base_mlp: nn.Module,
    ac: torch.Tensor,
    Z_tr_t: torch.Tensor,
    y_tr: np.ndarray,
    Z_te_t: torch.Tensor,
    p_hum: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    dev: torch.device,
    seed: int,
    bpc: int,
    tag: str,
) -> tuple[dict[str, np.ndarray], dict]:
    # A. C1 from zero-init across lr x wd (5 orders bracketing prior_wd=1e-4!) with early stopping
    best_all = (1e9, None, None)
    best_lbl = (1e9, None, None)
    best_lr3e4 = (1e9, None, None)
    for lr in (3e-4, 1e-3):
        for wd in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
            vh, bph, sdh, vl, bpl, sdl = _train_c1_single(
                base_mlp, ac, Z_tr_t, y_tr, Z_te_t,
                p_hum, y_te, val_idx, dev, seed, bpc,
                lr=lr, wd=wd, init_adapter_sd=None, eval_passes=(8, 16, 32, 64),
            )
            if vh < best_all[0]:
                best_all = (vh, {"lr": lr, "wd": wd, "pass": bph, "val_ce": round(vh, 5)}, sdh)
            if vl < best_lbl[0]:
                best_lbl = (vl, {"lr": lr, "wd": wd, "pass": bpl, "val_lbl_ce": round(vl, 5)}, sdl)
            if abs(lr - 3e-4) < 1e-9 and vh < best_lr3e4[0]:
                best_lr3e4 = (vh, {"lr": lr, "wd": wd, "pass": bph, "val_ce": round(vh, 5)}, sdh)
    print(f"    [{tag}] C1 grid done: val={best_all[1]} lbl={best_lbl[1]}", flush=True)

    # B. Train generative adapters once (exact same 64-pass pure denoising as r16), then run C1-GenInit!
    gen_learner = ConditionalRDMLearner(
        base_mlp, ac, CLASS_NAMES, dev,
        shared_backbone=False, rank=8, use_t_mod=True,
        lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
        alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
        score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
    )
    pass_rng = np.random.default_rng(seed + 55555)
    per_cls_opts = _build_per_class_opts(gen_learner)
    for p_idx in range(1, 65):
        if p_idx == 1:
            for i in range(len(Z_tr_t)):
                gen_learner.study(Z_tr_t[i], CLASS_NAMES[int(y_tr[i])], lab_context=False)
        else:
            train_pass_minibatch(gen_learner, per_cls_opts, Z_tr_t, y_tr, pass_rng, batch_per_class=bpc)
    gen_sd = copy.deepcopy(gen_learner.adapter.state_dict())
    del gen_learner
    torch.cuda.empty_cache()

    best_gi = (1e9, None, None)
    best_gi_lbl = (1e9, None, None)
    for lr in (1e-4, 3e-4):
        for wd in (1e-5, 1e-4, 1e-3, 1e-2):
            vh, bph, sdh, vl, bpl, sdl = _train_c1_single(
                base_mlp, ac, Z_tr_t, y_tr, Z_te_t,
                p_hum, y_te, val_idx, dev, seed, bpc,
                lr=lr, wd=wd, init_adapter_sd=gen_sd, eval_passes=(4, 8, 16, 32),
            )
            if vh < best_gi[0]:
                best_gi = (vh, {"lr": lr, "wd": wd, "pass": bph, "val_ce": round(vh, 5)}, sdh)
            if vl < best_gi_lbl[0]:
                best_gi_lbl = (vl, {"lr": lr, "wd": wd, "pass": bpl, "val_lbl_ce": round(vl, 5)}, sdl)
    print(f"    [{tag}] C1-GenInit grid done: val={best_gi[1]} lbl={best_gi_lbl[1]}", flush=True)

    # Full 64-draw scoring ONLY ONCE per distinct winning checkpoint!
    sc_all = _score_from_sd(base_mlp, ac, Z_te_t, dev, seed, best_all[2])
    sc_lbl = sc_all if (best_lbl[2] is best_all[2]) else _score_from_sd(base_mlp, ac, Z_te_t, dev, seed, best_lbl[2])
    sc_3e4 = sc_all if (best_lr3e4[2] is best_all[2]) else _score_from_sd(base_mlp, ac, Z_te_t, dev, seed, best_lr3e4[2])
    sc_gi = _score_from_sd(base_mlp, ac, Z_te_t, dev, seed, best_gi[2])
    sc_gi_lbl = sc_gi if (best_gi_lbl[2] is best_gi[2]) else _score_from_sd(base_mlp, ac, Z_te_t, dev, seed, best_gi_lbl[2])

    scores = {
        f"c1_{tag}_val": sc_all,
        f"c1_{tag}_lbl": sc_lbl,
        f"c1_{tag}_lr3e4": sc_3e4,
        f"c1_geninit_{tag}_val": sc_gi,
        f"c1_geninit_{tag}_lbl": sc_gi_lbl,
    }
    meta = {
        f"c1_{tag}_val_cfg": best_all[1],
        f"c1_{tag}_lbl_cfg": best_lbl[1],
        f"c1_{tag}_lr3e4_cfg": best_lr3e4[1],
        f"c1_geninit_{tag}_cfg": best_gi[1],
        f"c1_geninit_{tag}_lbl_cfg": best_gi_lbl[1],
    }
    return scores, meta


# -------------------- 3. Widened Interior-Grid DDAE PCA-MLP (with Early Stopping & Coupled L2!) --------------------
def _train_mlp_coupled_es(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    wd: float,
    p_hum_val: np.ndarray,
    y_val: np.ndarray,
    val_idx: np.ndarray,
    dev: torch.device,
    seed: int,
    bpc: int,
    eval_passes: tuple[int, ...] = (8, 16, 32, 64),
) -> tuple[float, int, np.ndarray, float, int, np.ndarray]:
    """Train 1-hidden-layer MLP with COUPLED L2 (Adam weight_decay=wd, matching baseline MLP!) + early stopping."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    A = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(dev)
    B = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(dev)
    B_val = B[val_idx]
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(dev)

    torch.manual_seed(seed + 19)
    net = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()
    pass_rng = np.random.default_rng(seed + 55555)
    cls_idx = [np.where(y_tr == c)[0].copy() for c in range(10)]

    best_vhum, bp_hum, sc_hum = 1e9, 64, None
    best_vlbl, bp_lbl, sc_lbl = 1e9, 64, None
    for p_idx in range(1, max(eval_passes) + 1):
        net.train()
        for ci in range(10):
            pass_rng.shuffle(cls_idx[ci])
        n_steps = max(1, math.ceil(max(len(ix) for ix in cls_idx) / bpc))
        for st in range(n_steps):
            bix = [cls_idx[int(ci)][st * bpc:(st + 1) * bpc] for ci in pass_rng.permutation(10)]
            bix = [s for s in bix if len(s) > 0]
            if not bix:
                continue
            ix = np.concatenate(bix)
            opt.zero_grad(set_to_none=True)
            loss_fn(net(A[ix]), yt[ix]).backward()
            opt.step()
        if p_idx in eval_passes:
            net.eval()
            with torch.no_grad():
                sc_v = net(B_val).cpu().numpy().astype(np.float32)
            vh = _val_human_ce(sc_v, p_hum_val)
            vl = _val_label_ce(sc_v, y_val)
            full_sc = None
            if vh < best_vhum:
                with torch.no_grad():
                    full_sc = net(B).cpu().numpy().astype(np.float32)
                best_vhum, bp_hum, sc_hum = vh, p_idx, full_sc
            if vl < best_vlbl:
                if full_sc is None:
                    with torch.no_grad():
                        full_sc = net(B).cpu().numpy().astype(np.float32)
                best_vlbl, bp_lbl, sc_lbl = vl, p_idx, full_sc
    del net
    return best_vhum, bp_hum, sc_hum, best_vlbl, bp_lbl, sc_lbl


def run_ddae_wide(
    base_mlp: nn.Module,
    ac: torch.Tensor,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te: np.ndarray,
    block_indices: list[int],
    p_hum: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    dev: torch.device,
    seed: int,
    bpc: int,
    tag: str,
) -> tuple[dict[str, np.ndarray], dict]:
    Z_tr_t = torch.from_numpy(Z_tr).to(dev)
    Z_te_t = torch.from_numpy(Z_te).to(dev)
    p_hum_val = p_hum[val_idx]
    y_val = y_te[val_idx]
    saved_tr, saved_te = {}, {}
    for tv in (0, 20, 100):
        htr_m = extract_ddae_hidden(base_mlp, ac, Z_tr_t, tv, block_indices, n_draws=8, seed=seed)
        hte_m = extract_ddae_hidden(base_mlp, ac, Z_te_t, tv, block_indices, n_draws=8, seed=seed + 7)
        for bi in block_indices:
            saved_tr[(bi, tv)] = htr_m[bi]
            saved_te[(bi, tv)] = hte_m[bi]

    cand_bt = list(dict.fromkeys([(block_indices[0], 0), (block_indices[1], 0), (block_indices[0], 20), (block_indices[-1], 100)]))
    best_h = (1e9, None, None)
    best_l = (1e9, None, None)
    for bi, tv in cand_bt:
        Htr = saved_tr[(bi, tv)].astype(np.float64)
        Hte = saved_te[(bi, tv)].astype(np.float64)
        mu = Htr.mean(axis=0, keepdims=True)
        sd = Htr.std(axis=0, keepdims=True) + 1e-6
        Htr_s, Hte_s = (Htr - mu) / sd, (Hte - mu) / sd
        _, _, Vt = np.linalg.svd(Htr_s, full_matrices=False)
        for k in (16, 32, 64, 128):
            kk = min(k, Vt.shape[0])
            Xtr_c = np.concatenate([Z_tr, (Htr_s @ Vt[:kk].T).astype(np.float32)], axis=1)
            Xte_c = np.concatenate([Z_te, (Hte_s @ Vt[:kk].T).astype(np.float32)], axis=1)
            for wd in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
                vh, bph, sch, vl, bpl, scl = _train_mlp_coupled_es(
                    Xtr_c, y_tr, Xte_c, wd, p_hum_val, y_val, val_idx, dev, seed, bpc,
                )
                if vh < best_h[0]:
                    best_h = (vh, {"block": bi, "t": tv, "pca_k": k, "wd": wd, "pass": bph, "val_ce": round(vh, 5)}, sch)
                if vl < best_l[0]:
                    best_l = (vl, {"block": bi, "t": tv, "pca_k": k, "wd": wd, "pass": bpl, "val_lbl_ce": round(vl, 5)}, scl)
    return (
        {f"ddae_wide_{tag}_mlp": best_h[2], f"ddae_wide_{tag}_lbl": best_l[2]},
        {f"ddae_wide_{tag}_cfg": best_h[1], f"ddae_wide_{tag}_lbl_cfg": best_l[1]},
    )


# -------------------- 4. Widened Interior-Grid Shared LoRA+CE (with z-skip + early-block + lr x wd + ES!) --------------------
class WideDiscrimLoRAHead(nn.Module):
    def __init__(self, base_mlp: nn.Module, n_classes: int = 10, rank: int = 8, read_block: int = -1, z_skip: bool = True):
        super().__init__()
        self.read_block = read_block if read_block >= 0 else (len(base_mlp.res_blocks) - 1)
        self.z_skip = z_skip
        self.loras = nn.ModuleList()
        for blk in base_mlp.res_blocks[:self.read_block + 1]:
            for lin in (blk.in_layers[2], blk.out_layers[3]):
                la = nn.Linear(lin.in_features, rank, bias=False)
                lb = nn.Linear(rank, lin.out_features, bias=False)
                nn.init.normal_(la.weight, std=0.02)
                nn.init.zeros_(lb.weight)
                self.loras.append(nn.ModuleList([la, lb]))
        self.head_norm = nn.LayerNorm(base_mlp.model_channels)
        in_d = base_mlp.model_channels + (256 if z_skip else 0)
        self.head = nn.Linear(in_d, n_classes)

    def forward(self, base_mlp: nn.Module, z_in: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        from rdm.modules.diffusionmodules.util import timestep_embedding

        h = base_mlp.input_proj(z_in)
        te = base_mlp.time_embed(timestep_embedding(t, base_mlp.model_channels, repeat_only=False))
        for i in range(self.read_block + 1):
            blk = base_mlp.res_blocks[i]
            x_in = blk.in_layers[1](blk.in_layers[0](h))
            la_in, lb_in = self.loras[2 * i]
            la_out, lb_out = self.loras[2 * i + 1]
            u = blk.in_layers[2](x_in) + lb_in(la_in(x_in)) + blk.emb_layers(te)
            u_mid = blk.out_layers[2](blk.out_layers[1](blk.out_layers[0](u)))
            u_out = blk.out_layers[3](u_mid) + lb_out(la_out(u_mid))
            h = h + u_out
        feat = nn.functional.silu(self.head_norm(h))
        if self.z_skip:
            feat = torch.cat([z_in, feat], dim=1)
        return self.head(feat)


def run_lorace_wide(
    base_mlp: nn.Module,
    Z_tr_t: torch.Tensor,
    y_tr: np.ndarray,
    Z_te_t: torch.Tensor,
    p_hum: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    dev: torch.device,
    seed: int,
    bpc: int,
    read_blocks: tuple[int, ...],
    tag: str,
) -> tuple[dict[str, np.ndarray], dict]:
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(dev)
    bf_en = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    loss_fn = nn.CrossEntropyLoss()
    Z_val_t = Z_te_t[val_idx]
    p_hum_val = p_hum[val_idx]
    y_val = y_te[val_idx]
    best_h = (1e9, None, None)
    best_l = (1e9, None, None)

    @torch.no_grad()
    def _eval_tensor(model: nn.Module, Zt: torch.Tensor) -> np.ndarray:
        model.eval()
        N = len(Zt)
        sc = np.zeros((N, 10), dtype=np.float32)
        for start in range(0, N, 512):
            zb = Zt[start:start + 512]
            tv = torch.zeros((zb.shape[0],), device=dev, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                sc[start:start + zb.shape[0]] = model(base_mlp, zb, tv).float().cpu().numpy()
        return sc

    for rb in read_blocks:
        for lr in (1e-4, 3e-4, 1e-3):
            for wd in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1):
                torch.manual_seed(seed + 707 + rb)
                model = WideDiscrimLoRAHead(base_mlp, n_classes=10, rank=8, read_block=rb, z_skip=True).to(dev)
                opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
                pass_rng = np.random.default_rng(seed + 55555)
                cls_idx = [np.where(y_tr == c)[0].copy() for c in range(10)]
                for p_idx in range(1, 65):
                    model.train()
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
                        tv = torch.zeros((xb.shape[0],), device=dev, dtype=torch.long)
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                            loss = loss_fn(model(base_mlp, xb, tv).float(), yb)
                        loss.backward()
                        opt.step()
                    if p_idx in (8, 16, 32, 64):
                        sc_v = _eval_tensor(model, Z_val_t)
                        vh = _val_human_ce(sc_v, p_hum_val)
                        vl = _val_label_ce(sc_v, y_val)
                        full_sc = None
                        if vh < best_h[0]:
                            full_sc = _eval_tensor(model, Z_te_t)
                            best_h = (vh, {"read_block": rb, "lr": lr, "wd": wd, "pass": p_idx, "val_ce": round(vh, 5)}, full_sc)
                        if vl < best_l[0]:
                            if full_sc is None:
                                full_sc = _eval_tensor(model, Z_te_t)
                            best_l = (vl, {"read_block": rb, "lr": lr, "wd": wd, "pass": p_idx, "val_lbl_ce": round(vl, 5)}, full_sc)
                del model
                torch.cuda.empty_cache()
    return (
        {f"lorace_wide_{tag}": best_h[2], f"lorace_wide_{tag}_lbl": best_l[2]},
        {f"lorace_wide_{tag}_cfg": best_h[1], f"lorace_wide_{tag}_lbl_cfg": best_l[1]},
    )


def main():
    ap = argparse.ArgumentParser()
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
    mean_z_rt = np.load(RT_CLEAN_PATH)["mean_z_log_rt"].astype(np.float64)

    rng_sp = np.random.default_rng(42)
    val_idx, test_idx = [], []
    for c in range(10):
        idx = np.where(y_te == c)[0]
        rng_sp.shuffle(idx)
        val_idx.append(idx[:200])
        test_idx.append(idx[200:])
    val_idx = np.concatenate(val_idx)
    test_idx = np.concatenate(test_idx)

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
    meta: dict = {"regime": args.regime, "seed_idx": s, "seed": seed}

    # --- 1. RCG: C1 + C1-GenInit + Wide DDAE + Wide LoRA+CE ---
    t1 = time.time()
    sc_c1, m_c1 = run_c1_and_geninit(
        rcg_mlp, ac, Z_tr_t, y_tr, Z_te_t,
        p_hum, y_te, val_idx, dev, seed, bpc, "rcg",
    )
    scores.update(sc_c1); meta.update(m_c1)
    print(f"  [{args.regime} s{s}] RCG C1 + GenInit done ({time.time()-t1:.1f}s) {m_c1}", flush=True)

    t2 = time.time()
    sc_dw, m_dw = run_ddae_wide(
        rcg_mlp, ac, Z_tr, y_tr, Z_te, [0, 1, 2, 5, 11],
        p_hum, y_te, val_idx, dev, seed, bpc, "rcg",
    )
    scores.update(sc_dw); meta.update(m_dw)
    sc_lw, m_lw = run_lorace_wide(
        rcg_mlp, Z_tr_t, y_tr, Z_te_t,
        p_hum, y_te, val_idx, dev, seed, bpc, read_blocks=(1, 11), tag="rcg",
    )
    scores.update(sc_lw); meta.update(m_lw)
    del rdm_eps, rcg_mlp
    torch.cuda.empty_cache()
    print(f"  [{args.regime} s{s}] RCG Wide DDAE + Wide LoRA+CE done ({time.time()-t2:.1f}s) dw={m_dw} lw={m_lw}", flush=True)

    # --- 2. BB2: C1 + C1-GenInit + Wide DDAE + Wide LoRA+CE ---
    t3 = time.time()
    ck_bb2 = torch.load(BB2_PT, map_location="cpu", weights_only=False)
    bb2_mlp = build_backbone2(dev)
    bb2_mlp.load_state_dict(ck_bb2["ema_state_dict"])
    bb2_mlp.eval()
    for p in bb2_mlp.parameters():
        p.requires_grad_(False)
    sc_c1b, m_c1b = run_c1_and_geninit(
        bb2_mlp, ac, Z_tr_t, y_tr, Z_te_t,
        p_hum, y_te, val_idx, dev, seed, bpc, "bb2",
    )
    scores.update(sc_c1b); meta.update(m_c1b)
    sc_dwb, m_dwb = run_ddae_wide(
        bb2_mlp, ac, Z_tr, y_tr, Z_te, [0, 1, 3, 5],
        p_hum, y_te, val_idx, dev, seed, bpc, "bb2",
    )
    scores.update(sc_dwb); meta.update(m_dwb)
    sc_lwb, m_lwb = run_lorace_wide(
        bb2_mlp, Z_tr_t, y_tr, Z_te_t,
        p_hum, y_te, val_idx, dev, seed, bpc, read_blocks=(1, 5), tag="bb2",
    )
    scores.update(sc_lwb); meta.update(m_lwb)
    del bb2_mlp
    torch.cuda.empty_cache()
    print(f"  [{args.regime} s{s}] BB2 all done ({time.time()-t3:.1f}s) c1={m_c1b} dw={m_dwb} lw={m_lwb}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez_compressed(args.out_npz, **scores)
    meta["elapsed_sec"] = round(time.time() - t0, 1)
    with open(args.out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {args.out_npz} ({len(scores)} arrays) in {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
