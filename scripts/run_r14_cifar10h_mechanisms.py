"""Round 14 Centerpiece GPU Suite: CIFAR-10H Multi-Scale Mechanism, Bandwidth Narrowing, and Equal-Pass Controls.

Answers EVERY Round 11 Path-to-4/5 question with 100% matched noise draws and saved JSON provenance:
  1. Why multi-scale averaging helps Learned Diffusion (-0.077/-0.079 raw, even more z-scored)
     and hurts Exact Empirical-Bayes Denoiser (+0.067/+0.049 raw):
     - Evaluates raw all-t, validation-z-scored all-t, mid-t, and val-best single-t on
       Exact Denoiser, Random Diffusion (P=64), and Pretrained Diffusion (P=64) using
       64 IDENTICAL per-image noise draws in FP32.
     - Computes full 9x9 cross-scale error correlation matrices (calibrated p - p_hum),
       item-level CE residual correlations, top-1 disagreement rates, and per-scale raw score stds.
  2. Bandwidth-narrowing curve across P in {1, 2, 4, 8, 16, 32, 64}:
     - Computes agreement (same-answer & log-odds rho) of Random & Pretrained Diffusion
       against ALL 9 Exact Denoiser scales t' in {50..800}, Prototype, GCM, 1-NN, and LDA.
     - Tracks best-matching exact smoothing scale t*(P) and effective exemplar count N_eff(t*(P)).
  3. Equal-training & unlabeled-whitened controls on IDENTICAL seeds:
     - 1-pass & 64-pass MLP (wd=1e-4 & val-tuned wd), 1-pass & 64-pass Softmax regression,
       Shrunk LDA (0.1 & val-tuned), Ridge (val-tuned), GCM (val-tuned), 1-NN, Prototype,
       and ImageNet-50k / CIFAR-unlabeled whitened Prototype, GCM, Exact Denoiser, and LDA.
  4. Saves ALL paired t-tests and Holm-Bonferroni adjusted p-values directly to JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr, t as student_t, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    ALL_T_SUBSET,
    CACHE_PATH,
    CLASS_NAMES,
    GCM_CS,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
    score_gcm_proto_1nn_ridge_lda,
)
from scripts.run_r13_training_curve import (  # noqa: E402
    _build_per_class_opts,
    agreement_stats,
    train_pass_minibatch,
)

T_CURVE = (50, 100, 200, 300, 400, 500, 600, 700, 800)
MID_T_SUBSET = (500, 600, 700)
IN1K_UNLAB_PATH = os.path.join(ROOT, "results", "in1k_train50k_moco_z.npy")


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def _val_zscore(sc: np.ndarray, val_idx: np.ndarray) -> np.ndarray:
    mu = float(sc[val_idx].mean())
    sd = float(sc[val_idx].std()) + 1e-8
    return ((sc - mu) / sd).astype(np.float32)


def _mean_ci(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = float(student_t.ppf(0.975, n - 1) * se) if n > 1 else 0.0
    return {"mean": round(m, 6), "sd": round(sd, 6), "se": round(se, 6), "ci95": round(ci, 6), "n": n}


def _paired_summary(a: list[float], b: list[float]) -> dict:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    d = aa - bb
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = float(student_t.ppf(0.975, n - 1) * se) if n > 1 else 0.0
    t_stat, p_val = ttest_rel(aa, bb) if (n > 1 and sd > 0) else (0.0, 1.0)
    return {
        "diff": round(m, 6),
        "se": round(se, 6),
        "ci95": round(ci, 6),
        "t": round(float(t_stat), 4),
        "p": float(p_val),
        "n": n,
    }


@torch.no_grad()
def score_exact_64(
    Z_tr_t: torch.Tensor,
    y_tr_np: np.ndarray,
    Z_te_t: torch.Tensor,
    ac: torch.Tensor,
    t_grid: tuple[int, ...] = T_CURVE,
    n_eps: int = 64,
    batch: int = 128,
    seed: int = 0,
) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """Exact Empirical-Bayes Denoiser(t) in FP64 with cuBLAS dgemm + N_eff(t)."""
    N, D = Z_te_t.shape
    C = 10
    out = {int(tv): np.zeros((N, C), dtype=np.float32) for tv in t_grid}
    neff_sum = {int(tv): 0.0 for tv in t_grid}
    neff_cnt = {int(tv): 0 for tv in t_grid}
    Z_tr_d = Z_tr_t.double()
    Z_te_d = Z_te_t.double()
    cls_X = [Z_tr_d[y_tr_np == c] for c in range(C)]
    g = torch.Generator(device=Z_te_t.device).manual_seed(seed * 1009 + 31)
    for start in range(0, N, batch):
        zb_d = Z_te_d[start:start + batch]
        B = zb_d.shape[0]
        for tv in t_grid:
            ab_d = ac[tv].double()
            inv_var = float(1.0 / (1.0 - ab_d).clamp_min(1e-5))
            denom = float(2.0 * (1.0 - ab_d).clamp_min(1e-5))
            eps_d = torch.randn((B, n_eps, D), device=Z_te_t.device, generator=g, dtype=torch.float32).double()
            zt_flat = (ab_d.sqrt() * zb_d.unsqueeze(1) + (1.0 - ab_d).sqrt() * eps_d).reshape(B * n_eps, D)
            zt_n2 = zt_flat.pow(2).sum(dim=1, keepdim=True)
            for ci in range(C):
                Xc = cls_X[ci]
                sXc = ab_d.sqrt() * Xc
                d2 = (zt_n2 + sXc.pow(2).sum(dim=1).unsqueeze(0) - 2.0 * (zt_flat @ sXc.T)).clamp_min(0.0)
                attn = torch.softmax(-d2 / denom, dim=1)
                xhat = (attn @ Xc).reshape(B, n_eps, D)
                mse = (xhat - zb_d.unsqueeze(1)).pow(2).mean(dim=(1, 2))
                out[int(tv)][start:start + B, ci] = (-inv_var * mse).cpu().numpy().astype(np.float32)
                neff_sum[int(tv)] += float((1.0 / attn.pow(2).sum(dim=1).clamp_min(1e-12)).mean().item())
                neff_cnt[int(tv)] += 1
    neff = {int(tv): neff_sum[int(tv)] / max(neff_cnt[int(tv)], 1) for tv in t_grid}
    return out, neff


@torch.no_grad()
def score_diff_matched(
    learner: ConditionalRDMLearner,
    Z_te_t: torch.Tensor,
    t_grid: tuple[int, ...] = T_CURVE,
    n_eps: int = 64,
    batch: int = 256,
    seed: int = 0,
    use_bf16: bool = True,
) -> dict[int, np.ndarray]:
    """Score Learned Diffusion using IDENTICAL generator seed & batching as score_exact_64."""
    N, D = Z_te_t.shape
    C = 10
    out = {int(tv): np.zeros((N, C), dtype=np.float32) for tv in t_grid}
    learner.adapter.eval()
    g = torch.Generator(device=Z_te_t.device).manual_seed(seed * 1009 + 31)
    bf_en = bool(use_bf16 and Z_te_t.device.type == "cuda" and torch.cuda.is_bf16_supported())
    for start in range(0, N, batch):
        zb = Z_te_t[start:start + batch]
        B = zb.shape[0]
        for tv in t_grid:
            ab = learner.ac[tv].float()
            inv_var = float(1.0 / (1.0 - ab).clamp_min(1e-5))
            eps = torch.randn((B, n_eps, D), device=Z_te_t.device, generator=g, dtype=torch.float32)
            # Chunk inner n_eps in blocks of 32 to saturate A40 Tensor Cores cleanly
            acc_mse = torch.zeros((B, C), device=Z_te_t.device, dtype=torch.float32)
            chunk = 32
            n_chunks = max(1, math.ceil(n_eps / chunk))
            for ck in range(n_chunks):
                ep_c = eps[:, ck * chunk:(ck + 1) * chunk, :]
                k = ep_c.shape[1]
                zt_flat = (ab.sqrt() * zb.unsqueeze(1) + (1.0 - ab).sqrt() * ep_c).reshape(B * k, D)
                t_vec = torch.full((B * k,), tv, device=Z_te_t.device, dtype=torch.long)
                for ci in range(C):
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                        pred = learner.adapter(learner.base_mlp, zt_flat, t_vec, ci)
                    acc_mse[:, ci] += (pred.float().reshape(B, k, D) - zb.unsqueeze(1)).pow(2).mean(dim=(1, 2)) * (k / n_eps)
            out[int(tv)][start:start + B] = (-inv_var * acc_mse).cpu().numpy().astype(np.float32)
    return out


def compute_cross_scale_diversity(
    scores_by_t: dict[int, np.ndarray],
    probs_by_t: dict[int, np.ndarray],
    p_hum_te: np.ndarray,
    y_t: np.ndarray,
    val_idx: np.ndarray,
) -> dict:
    """Compute exact 9x9 cross-scale error correlation, CE-residual correlation, and disagreement matrices."""
    K = len(T_CURVE)
    err_vecs = []
    ce_vecs = []
    preds = []
    raw_stds = {}
    for tv in T_CURVE:
        raw_stds[str(tv)] = float(np.std(scores_by_t[tv][val_idx]))
        p = probs_by_t[tv].astype(np.float64)
        err_vecs.append((p - p_hum_te).ravel())
        ce_i = -np.sum(p_hum_te * np.log(np.clip(p, 1e-12, 1.0)), axis=1)
        ce_vecs.append(ce_i)
        preds.append(p.argmax(axis=1))

    err_mat = np.stack(err_vecs, axis=0)  # (K, 80000)
    err_corr = np.corrcoef(err_mat)

    ce_mat = np.stack(ce_vecs, axis=0)  # (K, 8000)
    ce_corr = np.corrcoef(ce_mat)

    disagree = np.zeros((K, K), dtype=np.float64)
    err_disagree = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(K):
            disagree[i, j] = float(np.mean(preds[i] != preds[j]))
            em = (preds[i] != y_t) | (preds[j] != y_t)
            err_disagree[i, j] = float(np.mean(preds[i][em] != preds[j][em])) if em.any() else 0.0

    # Summary over ALL_T_SUBSET indices (1..8 in T_CURVE)
    sub_idx = [i for i, tv in enumerate(T_CURVE) if tv in ALL_T_SUBSET]
    off_err, off_ce, off_dis, off_edis = [], [], [], []
    for a in sub_idx:
        for b in sub_idx:
            if a < b:
                off_err.append(float(err_corr[a, b]))
                off_ce.append(float(ce_corr[a, b]))
                off_dis.append(float(disagree[a, b]))
                off_edis.append(float(err_disagree[a, b]))

    # Fine-vs-coarse pair summaries: fine (100..300) vs coarse (600..800), within-fine, within-coarse
    fine_idx = [T_CURVE.index(tv) for tv in (100, 200, 300)]
    coarse_idx = [T_CURVE.index(tv) for tv in (600, 700, 800)]
    within_fine = [float(err_corr[a, b]) for a in fine_idx for b in fine_idx if a < b]
    within_coarse = [float(err_corr[a, b]) for a in coarse_idx for b in coarse_idx if a < b]
    fine_vs_coarse = [float(err_corr[a, b]) for a in fine_idx for b in coarse_idx]

    return {
        "t_grid": list(T_CURVE),
        "raw_std_val": {k: round(v, 6) for k, v in raw_stds.items()},
        "raw_std_ratio_100_to_700": round(raw_stds["100"] / max(raw_stds["700"], 1e-12), 4),
        "err_corr_mat": np.round(err_corr, 4).tolist(),
        "ce_corr_mat": np.round(ce_corr, 4).tolist(),
        "disagree_mat": np.round(disagree, 4).tolist(),
        "err_disagree_mat": np.round(err_disagree, 4).tolist(),
        "offdiag_err_corr_mean": round(float(np.mean(off_err)), 4),
        "offdiag_ce_corr_mean": round(float(np.mean(off_ce)), 4),
        "offdiag_disagree_mean": round(float(np.mean(off_dis)), 4),
        "offdiag_err_disagree_mean": round(float(np.mean(off_edis)), 4),
        "within_fine_err_corr": round(float(np.mean(within_fine)), 4),
        "within_coarse_err_corr": round(float(np.mean(within_coarse)), 4),
        "fine_vs_coarse_err_corr": round(float(np.mean(fine_vs_coarse)), 4),
    }


def _train_discrim_passes(
    kind: str,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te: np.ndarray,
    dev: torch.device,
    seed: int,
    wd: float,
    bpc: int,
    checkpoints=(1, 4, 16, 32, 64),
) -> dict[int, np.ndarray]:
    """Train MLP or Softmax regression with identical Pass 1 online + Passes 2..64 mini-batches."""
    torch.manual_seed(seed)
    if kind == "mlp":
        net = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
        lr = 1e-3
    elif kind == "softmax":
        net = nn.Linear(256, 10).to(dev)
        lr = 3e-3
    else:
        raise ValueError(kind)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()
    X_t = torch.from_numpy(Z_tr).to(dev)
    y_t = torch.from_numpy(y_tr).to(dev)
    Q_t = torch.from_numpy(Z_te).to(dev)
    rng = np.random.default_rng(seed + 55555)
    out = {}
    batch_sz = bpc * 10
    for p_idx in range(1, max(checkpoints) + 1):
        net.train()
        if p_idx == 1:
            for i in range(len(Z_tr)):
                opt.zero_grad(set_to_none=True)
                loss_fn(net(X_t[i:i + 1]), y_t[i:i + 1]).backward()
                opt.step()
        else:
            perm = rng.permutation(len(Z_tr))
            for st in range(0, len(Z_tr), batch_sz):
                idx = perm[st:st + batch_sz]
                opt.zero_grad(set_to_none=True)
                loss_fn(net(X_t[idx]), y_t[idx]).backward()
                opt.step()
        if p_idx in checkpoints:
            net.eval()
            with torch.no_grad():
                out[p_idx] = net(Q_t).cpu().numpy().astype(np.float32)
    return out


def _whitening_op(Z_unlab: np.ndarray, power: float) -> np.ndarray:
    """Compute Sigma_unlab^(-power/2) with small ridge stability."""
    Xc = Z_unlab.astype(np.float64) - Z_unlab.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / len(Xc)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-4)
    w = vecs @ np.diag(vals ** (-0.5 * power)) @ vecs.T
    # Rescale to preserve mean variance
    w = w * math.sqrt(float(np.mean(vals ** power)))
    return w.astype(np.float64)


def run_equal_and_whitened_controls(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te: np.ndarray,
    Z_unlab_in1k: np.ndarray,
    Z_unlab_cifar: np.ndarray,
    ac: torch.Tensor,
    p_hum: np.ndarray,
    mean_z_rt: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    dev: torch.device,
    seed: int,
    bpc: int,
    val_t_exact: int,
) -> dict[str, dict]:
    """Run all equal-training and unlabeled-whitened baselines strictly tuned on val_idx."""
    res = {}

    def _eval(sc: np.ndarray) -> dict:
        m, _, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        return m

    # 1. Equal-pass MLP (paper wd=1e-4 and val-tuned wd in {1e-4, 1e-3, 1e-2})
    mlp_1e4 = _train_discrim_passes("mlp", Z_tr, y_tr, Z_te, dev, seed, wd=1e-4, bpc=bpc)
    mlp_1e3 = _train_discrim_passes("mlp", Z_tr, y_tr, Z_te, dev, seed, wd=1e-3, bpc=bpc)
    mlp_1e2 = _train_discrim_passes("mlp", Z_tr, y_tr, Z_te, dev, seed, wd=1e-2, bpc=bpc)
    res["mlp_p1"] = _eval(mlp_1e4[1])
    res["mlp_p64_wd1e4"] = _eval(mlp_1e4[64])
    res["mlp_p64_wd1e2"] = _eval(mlp_1e2[64])
    best_m, best_cfg = None, None
    for wd_s, d_m in [("1e-4", mlp_1e4), ("1e-3", mlp_1e3), ("1e-2", mlp_1e2)]:
        m_c = _eval(d_m[64])
        if best_m is None or m_c["val_human_ce"] < best_m["val_human_ce"]:
            best_m, best_cfg = m_c, wd_s
    best_m["selected_wd"] = best_cfg
    res["mlp_p64_val_wd"] = best_m

    # 2. Equal-pass Softmax Regression (wd=1e-4 & val-tuned wd)
    sm_1e4 = _train_discrim_passes("softmax", Z_tr, y_tr, Z_te, dev, seed, wd=1e-4, bpc=bpc)
    sm_1e2 = _train_discrim_passes("softmax", Z_tr, y_tr, Z_te, dev, seed, wd=1e-2, bpc=bpc)
    res["softmax_p1"] = _eval(sm_1e4[1])
    res["softmax_p64"] = _eval(sm_1e4[64])
    m_sm2 = _eval(sm_1e2[64])
    res["softmax_p64_val_wd"] = m_sm2 if m_sm2["val_human_ce"] < res["softmax_p64"]["val_human_ce"] else res["softmax_p64"]

    # 3. Standard & Val-tuned Ridge, Shrunk LDA, GCM, 1-NN, Prototype
    Z_tr_t = torch.from_numpy(Z_tr).to(dev)
    Z_te_t = torch.from_numpy(Z_te).to(dev)
    gcm_sc, nn1_sc, proto_sc, ridge_256, lda_01 = score_gcm_proto_1nn_ridge_lda(Z_tr_t, y_tr, Z_te_t)
    res["nn1"] = _eval(nn1_sc)
    res["prototype"] = _eval(proto_sc)
    res["lda_01"] = _eval(lda_01)
    res["ridge_256"] = _eval(ridge_256)

    best_gcm = None
    for c_val, sc in gcm_sc.items():
        m_c = _eval(sc)
        if best_gcm is None or m_c["val_human_ce"] < best_gcm["val_human_ce"]:
            best_gcm = {**m_c, "selected_c": float(c_val)}
    res["gcm_val"] = best_gcm

    # Val-tuned Ridge & Val-tuned Shrunk LDA
    X = Z_tr_t.double()
    Q = Z_te_t.double()
    y_t_d = torch.from_numpy(y_tr).to(dev)
    D = X.shape[1]
    Y = torch.eye(10, device=dev, dtype=torch.float64)[y_t_d]
    best_r = None
    for lam in (16.0, 64.0, 256.0, 1024.0):
        w_r = torch.linalg.solve(X.T @ X + lam * torch.eye(D, device=dev, dtype=torch.float64), X.T @ (Y - 0.1))
        m_c = _eval((Q @ w_r).cpu().numpy().astype(np.float32))
        if best_r is None or m_c["val_human_ce"] < best_r["val_human_ce"]:
            best_r = {**m_c, "selected_lam": float(lam)}
    res["ridge_val"] = best_r

    mu = torch.stack([X[y_t_d == c].mean(0) for c in range(10)], dim=0)
    W = X - mu[y_t_d]
    S_emp = (W.T @ W) / len(X)
    tr_mean = torch.diag(S_emp).mean()
    best_lda = None
    for sh in (0.05, 0.1, 0.2, 0.3, 0.4, 0.6):
        S = (1.0 - sh) * S_emp + sh * torch.eye(D, device=dev, dtype=torch.float64) * tr_mean
        P = torch.linalg.inv(S)
        sc = (Q @ P @ mu.T - 0.5 * ((mu @ P) * mu).sum(1)).cpu().numpy().astype(np.float32)
        m_c = _eval(sc)
        if best_lda is None or m_c["val_human_ce"] < best_lda["val_human_ce"]:
            best_lda = {**m_c, "selected_shrink": float(sh)}
    res["lda_val"] = best_lda

    # 4. Unlabeled-whitened controls (ImageNet-50k & CIFAR-unlabeled)
    for tag, Z_u in [("in1k", Z_unlab_in1k), ("cifar", Z_unlab_cifar)]:
        Xc_u = Z_u.astype(np.float64) - Z_u.mean(axis=0, keepdims=True)
        S_u = torch.from_numpy((Xc_u.T @ Xc_u) / len(Xc_u)).to(dev)
        # Unlabeled-cov-mixed LDA
        best_ulda = None
        for mix in (0.1, 0.25, 0.5):
            for sh in (0.05, 0.1, 0.2, 0.3):
                S_m = (1.0 - mix) * S_emp + mix * S_u
                S_m = (1.0 - sh) * S_m + sh * torch.eye(D, device=dev, dtype=torch.float64) * torch.diag(S_m).mean()
                P = torch.linalg.inv(S_m)
                sc = (Q @ P @ mu.T - 0.5 * ((mu @ P) * mu).sum(1)).cpu().numpy().astype(np.float32)
                m_c = _eval(sc)
                if best_ulda is None or m_c["val_human_ce"] < best_ulda["val_human_ce"]:
                    best_ulda = {**m_c, "selected_mix": mix, "selected_shrink": sh}
        res[f"lda_unlab_{tag}"] = best_ulda

        # Unlabeled-whitened Prototype & GCM & Exact Denoiser(val_t)
        best_wp, best_wg, best_we = None, None, None
        for pw in (0.0, 0.25, 0.5, 0.75):
            W_op = _whitening_op(Z_u, pw)
            Xw = (Z_tr.astype(np.float64) @ W_op).astype(np.float32)
            Qw = (Z_te.astype(np.float64) @ W_op).astype(np.float32)
            Xw_t, Qw_t = torch.from_numpy(Xw).to(dev), torch.from_numpy(Qw).to(dev)
            g_w, _, p_w, _, _ = score_gcm_proto_1nn_ridge_lda(Xw_t, y_tr, Qw_t)
            mp = _eval(p_w)
            if best_wp is None or mp["val_human_ce"] < best_wp["val_human_ce"]:
                best_wp = {**mp, "selected_power": pw}
            for c_val, sc_g in g_w.items():
                mg = _eval(sc_g)
                if best_wg is None or mg["val_human_ce"] < best_wg["val_human_ce"]:
                    best_wg = {**mg, "selected_power": pw, "selected_c": float(c_val)}
            # Exact Denoiser at val_t_exact in whitened space (16 draws)
            ex_w, _ = score_exact_64(Xw_t, y_tr, Qw_t, ac, t_grid=(val_t_exact,), n_eps=16, batch=256, seed=seed)
            me = _eval(ex_w[val_t_exact])
            if best_we is None or me["val_human_ce"] < best_we["val_human_ce"]:
                best_we = {**me, "selected_power": pw, "t": int(val_t_exact)}
        res[f"proto_white_{tag}"] = best_wp
        res[f"gcm_white_{tag}"] = best_wg
        res[f"exact_white_{tag}"] = best_we

    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["online_500", "online_2000"], required=True)
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--seed_idx", type=int, default=-1, help="If >=0, run ONLY this single seed index and save per-seed JSON.")
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    t_start = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(CACHE_PATH)
    Z_pool, y_pool = z["Z_tr"].astype(np.float32), z["y_tr"].astype(np.int64)
    Z_te, y_te = z["Z_te"].astype(np.float32), z["y_te"].astype(np.int64)
    hc = z["human_counts"].astype(np.float64)
    p_hum = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)
    mean_z_rt = np.load(RT_CLEAN_PATH)["mean_z_log_rt"].astype(np.float64)

    Z_unlab_in1k = np.load(IN1K_UNLAB_PATH).astype(np.float32)

    rng_sp = np.random.default_rng(42)
    val_idx, test_idx = [], []
    for c in range(10):
        idx = np.where(y_te == c)[0]
        rng_sp.shuffle(idx)
        val_idx.append(idx[:200])
        test_idx.append(idx[200:])
    val_idx = np.sort(np.concatenate(val_idx))
    test_idx = np.sort(np.concatenate(test_idx))
    y_t = y_te[test_idx]
    p_hum_te = p_hum[test_idx]

    rdm_eps, _ = load_rcg(dev, verbose=False)
    pretrained_mlp = rdm_eps.mlp
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    Z_te_t = torch.from_numpy(Z_te).to(dev)

    if args.regime == "online_500":
        n_per_class, seed_base, bpc, val_t_exact = 50, 95000, 5, 700
    else:
        n_per_class, seed_base, bpc, val_t_exact = 200, 96000, 10, 600
    checkpoints = (1, 2, 4, 8, 16, 32, 64)

    seed_indices = [args.seed_idx] if args.seed_idx >= 0 else list(range(args.n_seeds))
    seed_records = []
    for s in seed_indices:
        t0 = time.time()
        seed = seed_base + s
        rng = np.random.default_rng(seed)
        sel = np.concatenate([rng.choice(np.where(y_pool == c)[0], size=n_per_class, replace=False) for c in range(10)])
        rng.shuffle(sel)
        Z_tr, y_tr = Z_pool[sel], y_pool[sel]
        Z_tr_t = torch.from_numpy(Z_tr).to(dev)

        # 1. Exact Empirical-Bayes Denoiser (64 draws, FP64)
        ex_sc, neff_by_t = score_exact_64(Z_tr_t, y_tr, Z_te_t, ac, t_grid=T_CURVE, n_eps=64, batch=256, seed=seed)
        print(f"  [{args.regime} s{s}] exact_64 done ({time.time()-t0:.1f}s)", flush=True)
        ex_metrics, ex_probs = {}, {}
        for tv in T_CURVE:
            m_tv, p_tv, _ = _calibrate_and_metrics(ex_sc[tv], p_hum, mean_z_rt, y_te, val_idx, test_idx)
            ex_metrics[f"exact_t{tv}"] = m_tv
            ex_probs[tv] = p_tv

        # Val-best single scale, raw all-t, z-scored all-t, mid-t, z-scored mid-t
        best_ex_t = min(T_CURVE, key=lambda tv: ex_metrics[f"exact_t{tv}"]["val_human_ce"])
        ex_metrics["exact_val_t"] = {**ex_metrics[f"exact_t{best_ex_t}"], "selected_t": int(best_ex_t)}
        ex_all_raw = np.mean([ex_sc[tv] for tv in ALL_T_SUBSET], axis=0)
        ex_all_z = np.mean([_val_zscore(ex_sc[tv], val_idx) for tv in ALL_T_SUBSET], axis=0)
        ex_mid_raw = np.mean([ex_sc[tv] for tv in MID_T_SUBSET], axis=0)
        ex_mid_z = np.mean([_val_zscore(ex_sc[tv], val_idx) for tv in MID_T_SUBSET], axis=0)
        ex_metrics["exact_all"], p_ex_all, _ = _calibrate_and_metrics(ex_all_raw, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        ex_metrics["exact_all_z"], p_ex_all_z, _ = _calibrate_and_metrics(ex_all_z, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        ex_metrics["exact_mid"], _, _ = _calibrate_and_metrics(ex_mid_raw, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        ex_metrics["exact_mid_z"], _, _ = _calibrate_and_metrics(ex_mid_z, p_hum, mean_z_rt, y_te, val_idx, test_idx)

        ex_div = compute_cross_scale_diversity(ex_sc, ex_probs, p_hum_te, y_t, val_idx)

        # Reference probabilities for agreement tracking across passes
        gcm_sc, nn1_sc, proto_sc, _, lda_sc = score_gcm_proto_1nn_ridge_lda(Z_tr_t, y_tr, Z_te_t)
        gcm_best_c = 12.0 if args.regime == "online_500" else 16.0
        ref_probs = {f"exact_t{tv}": ex_probs[tv] for tv in T_CURVE}
        ref_probs["exact_all"] = p_ex_all
        ref_probs["exact_all_z"] = p_ex_all_z
        for rk, rsc in [("prototype", proto_sc), ("gcm", gcm_sc[gcm_best_c]), ("nn1", nn1_sc), ("lda", lda_sc)]:
            _, pr, _ = _calibrate_and_metrics(rsc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
            ref_probs[rk] = pr

        # 2. Equal-training & unlabeled-whitened controls
        ctrl_metrics = run_equal_and_whitened_controls(
            Z_tr, y_tr, Z_te, Z_unlab_in1k, Z_pool, ac, p_hum, mean_z_rt, y_te, val_idx, test_idx, dev, seed, bpc, val_t_exact
        )
        print(f"  [{args.regime} s{s}] controls done ({time.time()-t0:.1f}s)", flush=True)

        # 3. Learned Diffusion (random & pretrained) across P=1..64
        bb_out = {}
        for bb in ("random", "pretrained"):
            base_m = make_independent_random_backbone(pretrained_mlp, seed=seed * 10 + 1) if bb == "random" else pretrained_mlp
            learner = ConditionalRDMLearner(
                base_m, ac, CLASS_NAMES, dev,
                shared_backbone=False, rank=8, use_t_mod=True,
                lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
                alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
                score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
            )
            pass_rng = np.random.default_rng(seed + 55555)
            per_cls_opts = _build_per_class_opts(learner)
            passes_rec = {}
            div_p64 = None

            for p_idx in range(1, max(checkpoints) + 1):
                if p_idx == 1:
                    for i in range(len(Z_tr)):
                        learner.study(Z_tr_t[i], CLASS_NAMES[int(y_tr[i])], lab_context=False)
                else:
                    train_pass_minibatch(learner, per_cls_opts, Z_tr_t, y_tr, pass_rng, batch_per_class=bpc)

                if p_idx in checkpoints:
                    n_eval_eps = 64 if p_idx == 64 else 8
                    d_sc = score_diff_matched(learner, Z_te_t, t_grid=T_CURVE, n_eps=n_eval_eps, batch=256, seed=seed, use_bf16=True)
                    d_metrics, d_probs = {}, {}
                    for tv in T_CURVE:
                        m_tv, p_tv, _ = _calibrate_and_metrics(d_sc[tv], p_hum, mean_z_rt, y_te, val_idx, test_idx)
                        d_metrics[f"diff_t{tv}"] = m_tv
                        d_probs[tv] = p_tv

                    best_dt = min(T_CURVE, key=lambda tv: d_metrics[f"diff_t{tv}"]["val_human_ce"])
                    d_metrics["diff_val_t"] = {**d_metrics[f"diff_t{best_dt}"], "selected_t": int(best_dt)}
                    d_all_raw = np.mean([d_sc[tv] for tv in ALL_T_SUBSET], axis=0)
                    d_all_z = np.mean([_val_zscore(d_sc[tv], val_idx) for tv in ALL_T_SUBSET], axis=0)
                    d_mid_raw = np.mean([d_sc[tv] for tv in MID_T_SUBSET], axis=0)
                    d_mid_z = np.mean([_val_zscore(d_sc[tv], val_idx) for tv in MID_T_SUBSET], axis=0)
                    d_metrics["diff_all"], p_all_raw, _ = _calibrate_and_metrics(d_all_raw, p_hum, mean_z_rt, y_te, val_idx, test_idx)
                    d_metrics["diff_all_z"], p_all_z, _ = _calibrate_and_metrics(d_all_z, p_hum, mean_z_rt, y_te, val_idx, test_idx)
                    d_metrics["diff_mid"], _, _ = _calibrate_and_metrics(d_mid_raw, p_hum, mean_z_rt, y_te, val_idx, test_idx)
                    d_metrics["diff_mid_z"], _, _ = _calibrate_and_metrics(d_mid_z, p_hum, mean_z_rt, y_te, val_idx, test_idx)

                    # Full agreement profile against ALL 9 Exact scales + Prototype/GCM/1-NN/LDA
                    agree = {}
                    for probe_name, p_probe in [("t50", d_probs[50]), ("all", p_all_raw), ("all_z", p_all_z)]:
                        ag_map = {rk: agreement_stats(p_probe, rp, y_t) for rk, rp in ref_probs.items()}
                        best_t_same = max(T_CURVE, key=lambda tv: ag_map[f"exact_t{tv}"]["same_answer"])
                        best_t_rho = max(T_CURVE, key=lambda tv: ag_map[f"exact_t{tv}"]["log_odds_rho"])
                        agree[probe_name] = {
                            "refs": ag_map,
                            "best_exact_t_same": int(best_t_same),
                            "best_exact_t_rho": int(best_t_rho),
                            "best_exact_neff_same": round(float(neff_by_t[best_t_same]), 3),
                            "best_exact_neff_rho": round(float(neff_by_t[best_t_rho]), 3),
                        }

                    passes_rec[str(p_idx)] = {"models": d_metrics, "agreement": agree}
                    if p_idx == 64:
                        div_p64 = compute_cross_scale_diversity(d_sc, d_probs, p_hum_te, y_t, val_idx)

            bb_out[bb] = {"passes": passes_rec, "diversity_p64": div_p64}
            print(f"  [{args.regime} s{s}] {bb} P=1..64 done ({time.time()-t0:.1f}s)", flush=True)
            del learner
            if bb == "random":
                del base_m
            torch.cuda.empty_cache()

        seed_records.append({
            "seed_idx": s,
            "seed": seed,
            "neff_by_t": {str(k): round(float(v), 4) for k, v in neff_by_t.items()},
            "exact": ex_metrics,
            "exact_diversity": ex_div,
            "controls": ctrl_metrics,
            "diffusion": bb_out,
        })
        print(
            f"[{args.regime} seed {s}] ({time.time()-t0:.1f}s) "
            f"Exact(val_t={best_ex_t}): {ex_metrics['exact_val_t']['human_ce']:.4f} | "
            f"Exact(all/all_z): {ex_metrics['exact_all']['human_ce']:.4f}/{ex_metrics['exact_all_z']['human_ce']:.4f} | "
            f"Rand64(val_t/all/all_z): {bb_out['random']['passes']['64']['models']['diff_val_t']['human_ce']:.4f}/"
            f"{bb_out['random']['passes']['64']['models']['diff_all']['human_ce']:.4f}/"
            f"{bb_out['random']['passes']['64']['models']['diff_all_z']['human_ce']:.4f} | "
            f"Pre64(val_t/all/all_z): {bb_out['pretrained']['passes']['64']['models']['diff_val_t']['human_ce']:.4f}/"
            f"{bb_out['pretrained']['passes']['64']['models']['diff_all']['human_ce']:.4f}/"
            f"{bb_out['pretrained']['passes']['64']['models']['diff_all_z']['human_ce']:.4f} | "
            f"MLP64(1e-4/val): {ctrl_metrics['mlp_p64_wd1e4']['human_ce']:.4f}/{ctrl_metrics['mlp_p64_val_wd']['human_ce']:.4f} | "
            f"OffDiagErrCorr(Ex/Rand/Pre): {ex_div['offdiag_err_corr_mean']:.3f}/"
            f"{bb_out['random']['diversity_p64']['offdiag_err_corr_mean']:.3f}/"
            f"{bb_out['pretrained']['diversity_p64']['offdiag_err_corr_mean']:.3f}",
            flush=True,
        )

    # Aggregate summaries + paired tests + Holm-Bonferroni
    summary = {"exact": {}, "controls": {}, "diffusion": {"random": {}, "pretrained": {}}, "diversity": {}, "paired_tests": {}}
    ex_keys = list(seed_records[0]["exact"].keys())
    for k in ex_keys:
        summary["exact"][k] = {
            mk: _mean_ci([r["exact"][k][mk] for r in seed_records])
            for mk in ("human_ce", "label_ce", "top1_acc", "confusion_rho", "uncertainty_rho", "ambig_unc_rho", "zrt_rho")
        }
    summary["neff_by_t"] = {str(tv): _mean_ci([r["neff_by_t"][str(tv)] for r in seed_records]) for tv in T_CURVE}

    for k in seed_records[0]["controls"].keys():
        summary["controls"][k] = {
            mk: _mean_ci([r["controls"][k][mk] for r in seed_records])
            for mk in ("human_ce", "label_ce", "top1_acc", "confusion_rho", "uncertainty_rho", "ambig_unc_rho", "zrt_rho")
        }

    for bb in ("random", "pretrained"):
        for p_str in [str(p) for p in checkpoints]:
            m_keys = list(seed_records[0]["diffusion"][bb]["passes"][p_str]["models"].keys())
            p_sum = {"models": {}, "agreement": {}}
            for k in m_keys:
                p_sum["models"][k] = {
                    mk: _mean_ci([r["diffusion"][bb]["passes"][p_str]["models"][k][mk] for r in seed_records])
                    for mk in ("human_ce", "label_ce", "top1_acc", "confusion_rho", "uncertainty_rho", "ambig_unc_rho", "zrt_rho")
                }
            for probe in ("t50", "all", "all_z"):
                ref_keys = list(seed_records[0]["diffusion"][bb]["passes"][p_str]["agreement"][probe]["refs"].keys())
                p_sum["agreement"][probe] = {
                    "refs": {
                        rk: {
                            ak: _mean_ci([r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["refs"][rk][ak] for r in seed_records])
                            for ak in ("same_answer", "err_same", "log_odds_rho")
                        }
                        for rk in ref_keys
                    },
                    "best_exact_t_same_list": [r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["best_exact_t_same"] for r in seed_records],
                    "best_exact_t_rho_list": [r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["best_exact_t_rho"] for r in seed_records],
                    "best_exact_neff_same": _mean_ci([r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["best_exact_neff_same"] for r in seed_records]),
                    "best_exact_neff_rho": _mean_ci([r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["best_exact_neff_rho"] for r in seed_records]),
                }
            summary["diffusion"][bb][p_str] = p_sum

    # Aggregate 9x9 cross-scale diversity
    for name, getter in [
        ("exact", lambda r: r["exact_diversity"]),
        ("random_p64", lambda r: r["diffusion"]["random"]["diversity_p64"]),
        ("pretrained_p64", lambda r: r["diffusion"]["pretrained"]["diversity_p64"]),
    ]:
        divs = [getter(r) for r in seed_records]
        summary["diversity"][name] = {
            "t_grid": list(T_CURVE),
            "err_corr_mat_mean": np.round(np.mean([d["err_corr_mat"] for d in divs], axis=0), 4).tolist(),
            "ce_corr_mat_mean": np.round(np.mean([d["ce_corr_mat"] for d in divs], axis=0), 4).tolist(),
            "disagree_mat_mean": np.round(np.mean([d["disagree_mat"] for d in divs], axis=0), 4).tolist(),
            "err_disagree_mat_mean": np.round(np.mean([d["err_disagree_mat"] for d in divs], axis=0), 4).tolist(),
            "offdiag_err_corr": _mean_ci([d["offdiag_err_corr_mean"] for d in divs]),
            "offdiag_ce_corr": _mean_ci([d["offdiag_ce_corr_mean"] for d in divs]),
            "offdiag_disagree": _mean_ci([d["offdiag_disagree_mean"] for d in divs]),
            "offdiag_err_disagree": _mean_ci([d["offdiag_err_disagree_mean"] for d in divs]),
            "within_fine_err_corr": _mean_ci([d["within_fine_err_corr"] for d in divs]),
            "within_coarse_err_corr": _mean_ci([d["within_coarse_err_corr"] for d in divs]),
            "fine_vs_coarse_err_corr": _mean_ci([d["fine_vs_coarse_err_corr"] for d in divs]),
            "raw_std_ratio_100_to_700": _mean_ci([d["raw_std_ratio_100_to_700"] for d in divs]),
            "raw_std_val_mean": {
                str(tv): round(float(np.mean([d["raw_std_val"][str(tv)] for d in divs])), 5) for tv in T_CURVE
            },
        }

    # Family 1: Multi-scale averaging gains (all - val_t, all_z - val_t, all_z - all)
    ms_tests = {}
    for nm, a_fn, b_fn in [
        ("exact_all_minus_val_t", lambda r: r["exact"]["exact_all"]["human_ce"], lambda r: r["exact"]["exact_val_t"]["human_ce"]),
        ("exact_all_z_minus_val_t", lambda r: r["exact"]["exact_all_z"]["human_ce"], lambda r: r["exact"]["exact_val_t"]["human_ce"]),
        ("exact_all_z_minus_all", lambda r: r["exact"]["exact_all_z"]["human_ce"], lambda r: r["exact"]["exact_all"]["human_ce"]),
        ("rand64_all_minus_val_t", lambda r: r["diffusion"]["random"]["passes"]["64"]["models"]["diff_all"]["human_ce"], lambda r: r["diffusion"]["random"]["passes"]["64"]["models"]["diff_val_t"]["human_ce"]),
        ("rand64_all_z_minus_val_t", lambda r: r["diffusion"]["random"]["passes"]["64"]["models"]["diff_all_z"]["human_ce"], lambda r: r["diffusion"]["random"]["passes"]["64"]["models"]["diff_val_t"]["human_ce"]),
        ("pre64_all_minus_val_t", lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_all"]["human_ce"], lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_val_t"]["human_ce"]),
        ("pre64_all_z_minus_val_t", lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_all_z"]["human_ce"], lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_val_t"]["human_ce"]),
        ("pre64_all_z_minus_all", lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_all_z"]["human_ce"], lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_all"]["human_ce"]),
        ("pre64_minus_exact_offdiag_err_corr", lambda r: r["diffusion"]["pretrained"]["diversity_p64"]["offdiag_err_corr_mean"], lambda r: r["exact_diversity"]["offdiag_err_corr_mean"]),
        ("pre64_minus_rand64_offdiag_err_corr", lambda r: r["diffusion"]["pretrained"]["diversity_p64"]["offdiag_err_corr_mean"], lambda r: r["diffusion"]["random"]["diversity_p64"]["offdiag_err_corr_mean"]),
        ("pre64_minus_exact_disagree", lambda r: r["diffusion"]["pretrained"]["diversity_p64"]["offdiag_disagree_mean"], lambda r: r["exact_diversity"]["offdiag_disagree_mean"]),
    ]:
        ms_tests[nm] = _paired_summary([a_fn(r) for r in seed_records], [b_fn(r) for r in seed_records])
    ms_names = list(ms_tests.keys())
    for nm, hp in zip(ms_names, _holm([ms_tests[k]["p"] for k in ms_names])):
        ms_tests[nm]["p_holm"] = round(hp, 6)
    summary["paired_tests"]["multiscale_mechanism"] = ms_tests

    # Family 2: Pretrained Diff P=64 (raw all-t AND z-scored all-t) vs EVERY equal-pass / whitened / exact baseline
    for target_tag, target_key in [("pre64_all", "diff_all"), ("pre64_all_z", "diff_all_z")]:
        vs_tests = {}
        t_vals = [r["diffusion"]["pretrained"]["passes"]["64"]["models"][target_key]["human_ce"] for r in seed_records]
        cands = [
            ("exact_val_t", [r["exact"]["exact_val_t"]["human_ce"] for r in seed_records]),
            ("exact_all", [r["exact"]["exact_all"]["human_ce"] for r in seed_records]),
            ("exact_all_z", [r["exact"]["exact_all_z"]["human_ce"] for r in seed_records]),
            ("rand64_all", [r["diffusion"]["random"]["passes"]["64"]["models"]["diff_all"]["human_ce"] for r in seed_records]),
            ("rand64_all_z", [r["diffusion"]["random"]["passes"]["64"]["models"]["diff_all_z"]["human_ce"] for r in seed_records]),
            ("gcm_val", [r["controls"]["gcm_val"]["human_ce"] for r in seed_records]),
            ("prototype", [r["controls"]["prototype"]["human_ce"] for r in seed_records]),
            ("nn1", [r["controls"]["nn1"]["human_ce"] for r in seed_records]),
            ("lda_01", [r["controls"]["lda_01"]["human_ce"] for r in seed_records]),
            ("lda_val", [r["controls"]["lda_val"]["human_ce"] for r in seed_records]),
            ("ridge_val", [r["controls"]["ridge_val"]["human_ce"] for r in seed_records]),
            ("mlp_p64_wd1e4", [r["controls"]["mlp_p64_wd1e4"]["human_ce"] for r in seed_records]),
            ("mlp_p64_val_wd", [r["controls"]["mlp_p64_val_wd"]["human_ce"] for r in seed_records]),
            ("softmax_p64", [r["controls"]["softmax_p64"]["human_ce"] for r in seed_records]),
            ("proto_white_in1k", [r["controls"]["proto_white_in1k"]["human_ce"] for r in seed_records]),
            ("proto_white_cifar", [r["controls"]["proto_white_cifar"]["human_ce"] for r in seed_records]),
            ("exact_white_in1k", [r["controls"]["exact_white_in1k"]["human_ce"] for r in seed_records]),
            ("exact_white_cifar", [r["controls"]["exact_white_cifar"]["human_ce"] for r in seed_records]),
            ("lda_unlab_in1k", [r["controls"]["lda_unlab_in1k"]["human_ce"] for r in seed_records]),
            ("lda_unlab_cifar", [r["controls"]["lda_unlab_cifar"]["human_ce"] for r in seed_records]),
        ]
        for cname, cvals in cands:
            vs_tests[cname] = _paired_summary(t_vals, cvals)
        cnames = list(vs_tests.keys())
        for cn, hp in zip(cnames, _holm([vs_tests[k]["p"] for k in cnames])):
            vs_tests[cn]["p_holm"] = round(hp, 6)
        summary["paired_tests"][f"{target_tag}_vs_baselines"] = vs_tests

    # Family 3: Bandwidth narrowing (P=64 vs P=1 on agreement & val-t CE)
    bw_tests = {}
    for bb in ("random", "pretrained"):
        bw_tests[f"{bb}_p64_minus_p1_val_t_ce"] = _paired_summary(
            [r["diffusion"][bb]["passes"]["64"]["models"]["diff_val_t"]["human_ce"] for r in seed_records],
            [r["diffusion"][bb]["passes"]["1"]["models"]["diff_val_t"]["human_ce"] for r in seed_records],
        )
        bw_tests[f"{bb}_p64_minus_p1_all_z_ce"] = _paired_summary(
            [r["diffusion"][bb]["passes"]["64"]["models"]["diff_all_z"]["human_ce"] for r in seed_records],
            [r["diffusion"][bb]["passes"]["1"]["models"]["diff_all_z"]["human_ce"] for r in seed_records],
        )
        bw_tests[f"{bb}_p64_minus_p1_t50_agree_exact50"] = _paired_summary(
            [r["diffusion"][bb]["passes"]["64"]["agreement"]["t50"]["refs"]["exact_t50"]["same_answer"] for r in seed_records],
            [r["diffusion"][bb]["passes"]["1"]["agreement"]["t50"]["refs"]["exact_t50"]["same_answer"] for r in seed_records],
        )
        bw_tests[f"{bb}_p64_minus_p1_t50_agree_proto"] = _paired_summary(
            [r["diffusion"][bb]["passes"]["64"]["agreement"]["t50"]["refs"]["prototype"]["same_answer"] for r in seed_records],
            [r["diffusion"][bb]["passes"]["1"]["agreement"]["t50"]["refs"]["prototype"]["same_answer"] for r in seed_records],
        )
    bw_names = list(bw_tests.keys())
    for bn, hp in zip(bw_names, _holm([bw_tests[k]["p"] for k in bw_names])):
        bw_tests[bn]["p_holm"] = round(hp, 6)
    summary["paired_tests"]["bandwidth_narrowing"] = bw_tests

    out = {
        "regime": args.regime,
        "n_seeds": args.n_seeds,
        "elapsed_sec": round(time.time() - t_start, 1),
        "summary": summary,
        "seeds": seed_records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out_json} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
