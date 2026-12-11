"""Round 15 Crown-Jewel GPU Audit: Pretrained Multi-Scale Mechanism Dissection, Second Independent Backbone,
Fitted Scale Weights, Within-Image Z-Scoring, and Side-by-Side Autoencoder / Softmax / MLP Learning Curves.

Fixes EVERY Round 12 Review A, Review B, and Lead Reviewer Path-to-4/5 item with 100% programmatic JSON provenance:
  1. Evaluates FOUR denoisers with 64 IDENTICAL noise draws at EVERY checkpoint P in {1, 4, 16, 64}:
       - Exact Empirical-Bayes Denoiser (FP64 cuBLAS dgemm)
       - Random Diffusion (12x1536 random backbone)
       - Pretrained RCG Diffusion (Li et al. 2024, 12x1536, 62.7M, unconditional ImageNet)
       - Pretrained Backbone-2 Diffusion (independent 6x768, 8.5M, trained on 50k unlabeled ImageNet)
  2. Evaluates SEVEN readouts strictly on val_idx:
       val_t, raw_all, z_all (global val z), rowz_all (within-image centered val z),
       mid_z (t in {500,600,700}), val_weights (L-BFGS-B nonnegative weights on val),
       and two_scale_100_600 (only t=100 + t=600 fitted on val).
  3. Dissects WHY fine (t=100) + coarse (t=600) combine so strongly in BOTH pretrained networks:
       - Cost vs Ensemble-Gain decomposition (Reviewer B)
       - Per-scale alignment with Prototype, 1-NN, GCM, Exact(t), and Shrunk LDA
       - Fine-only-right vs Coarse-only-right error anatomy (centroid distance, prototype-error rate,
         LDA accuracy, human agreement, and rescue rates under 2-scale / val-weights!)
  4. Tracks Per-Class Autoencoder (256-64-256), Softmax (wd=1e-4 & val-tuned wd), and MLP (wd=1e-4 & val-tuned wd)
     across P in {1, 2, 4, 8, 16, 32, 64} on the exact same splits, plus RT partial rho for EVERY model.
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
from scipy.optimize import minimize
from scipy.stats import rankdata, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    ALL_T_SUBSET,
    CACHE_PATH,
    CLASS_NAMES,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
    _softmax_np,
    score_gcm_proto_1nn_ridge_lda,
)
from scripts.run_r13_training_curve import (  # noqa: E402
    _build_per_class_opts,
    agreement_stats,
    train_pass_minibatch,
)
from scripts.run_r14_cifar10h_mechanisms import (  # noqa: E402
    IN1K_UNLAB_PATH,
    MID_T_SUBSET,
    T_CURVE,
    _train_discrim_passes,
    _val_zscore,
    _whitening_op,
    compute_cross_scale_diversity,
    score_diff_matched,
    score_exact_64,
)
from scripts.train_r15_backbone2 import OUT_PT as BB2_PT, build_backbone2  # noqa: E402

DIFF_CKPTS = (1, 4, 16, 64)
CURVE_CKPTS = (1, 2, 4, 8, 16, 32, 64)


def _row_centered_val_zscore(sc: np.ndarray, val_idx: np.ndarray) -> np.ndarray:
    """Subtract each image's mean across classes (cancels in softmax), then divide by val SD."""
    c = sc.astype(np.float64) - sc.mean(axis=1, keepdims=True)
    sd = float(c[val_idx].std()) + 1e-8
    return (c / sd).astype(np.float32)


def _fit_val_weights(
    scores_by_t: dict[int, np.ndarray],
    t_subset: tuple[int, ...],
    p_hum: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    """Fit nonnegative scale weights w_t >= 0 strictly on val_idx to minimize validation human CE."""
    # Use within-image centered val-standardized scales so weights are directly interpretable
    S_all = np.stack([_row_centered_val_zscore(scores_by_t[tv], val_idx) for tv in t_subset], axis=0)  # (K, N, 10)
    S_val = S_all[:, val_idx, :].astype(np.float64)
    ph_val = p_hum[val_idx].astype(np.float64)
    K = len(t_subset)

    def loss_and_grad(w: np.ndarray):
        logits = np.tensordot(w, S_val, axes=(0, 0))  # (N_val, 10)
        p = _softmax_np(logits)
        ce = float(-np.mean(np.sum(ph_val * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))
        # Tiny L2 regularization 1e-5 for numerical stability
        reg = 1e-5 * float(np.sum(w ** 2))
        diff = (p - ph_val) / len(ph_val)  # (N_val, 10)
        grad = np.tensordot(S_val, diff, axes=([1, 2], [0, 1])) + 2e-5 * w
        return ce + reg, grad

    w0 = np.full(K, 1.0 / K, dtype=np.float64)
    res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, 20.0)] * K)
    w_opt = res.x
    combined = np.tensordot(w_opt, S_all.astype(np.float64), axes=(0, 0)).astype(np.float32)
    return combined, [round(float(x), 4) for x in w_opt]


def _partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> float:
    """Partial Spearman correlation between x and y controlling for columns of covs (OLS residualization on ranks)."""
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    X = np.column_stack([np.ones(len(x)), covs])
    bx, _, _, _ = np.linalg.lstsq(X, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(X, ry, rcond=None)
    ex = rx - X @ bx
    ey = ry - X @ by
    denom = float(np.linalg.norm(ex) * np.linalg.norm(ey))
    return float(np.dot(ex, ey) / denom) if denom > 1e-12 else 0.0


def _train_perclass_ae_passes(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te: np.ndarray,
    dev: torch.device,
    seed: int,
    bpc: int,
    checkpoints=CURVE_CKPTS,
) -> dict[int, np.ndarray]:
    """Per-class bottleneck autoencoder (256 -> 64 -> 256, zero noise, MSE reconstruction) matching Reviewer B."""
    torch.manual_seed(seed)
    aes = [nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 256)).to(dev) for _ in range(10)]
    opts = [torch.optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-4) for ae in aes]
    X_t = torch.from_numpy(Z_tr).to(dev)
    Q_t = torch.from_numpy(Z_te).to(dev)
    rng = np.random.default_rng(seed + 55555)
    cls_idx = [np.where(y_tr == c)[0].copy() for c in range(10)]
    out = {}
    for p_idx in range(1, max(checkpoints) + 1):
        for ae in aes:
            ae.train()
        if p_idx == 1:
            for i in range(len(Z_tr)):
                ci = int(y_tr[i])
                xb = X_t[i:i + 1]
                opts[ci].zero_grad(set_to_none=True)
                ((aes[ci](xb) - xb) ** 2).mean().backward()
                opts[ci].step()
        else:
            for ci in range(10):
                rng.shuffle(cls_idx[ci])
            n_steps = max(1, math.ceil(max(len(ix) for ix in cls_idx) / bpc))
            for st in range(n_steps):
                for ci in rng.permutation(10):
                    ci_i = int(ci)
                    sl = cls_idx[ci_i][st * bpc:(st + 1) * bpc]
                    if len(sl) == 0:
                        continue
                    xb = X_t[sl]
                    opts[ci_i].zero_grad(set_to_none=True)
                    ((aes[ci_i](xb) - xb) ** 2).mean().backward()
                    opts[ci_i].step()
        if p_idx in checkpoints:
            sc = np.zeros((len(Z_te), 10), dtype=np.float32)
            with torch.no_grad():
                for ci in range(10):
                    aes[ci].eval()
                    sc[:, ci] = (-((aes[ci](Q_t) - Q_t) ** 2).mean(dim=1)).cpu().numpy()
            out[p_idx] = sc
    return out


def compute_fine_coarse_anatomy(
    p_100: np.ndarray,
    p_600: np.ndarray,
    p_two: np.ndarray,
    p_vw: np.ndarray,
    p_zall: np.ndarray,
    p_proto: np.ndarray,
    p_lda: np.ndarray,
    p_nn1: np.ndarray,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te_test: np.ndarray,
    y_t: np.ndarray,
    p_hum_te: np.ndarray,
) -> dict:
    """Dissect what fine scale t=100 gets right that coarse scale t=600 gets wrong, and vice versa."""
    N = len(y_t)
    # Compute Euclidean distance to own-class centroid & margin to nearest rival centroid
    protos = np.stack([Z_tr[y_tr == c].mean(axis=0) for c in range(10)], axis=0)  # (10, 256)
    d_mat = np.sqrt(((Z_te_test[:, None, :] - protos[None, :, :]) ** 2).mean(axis=2))  # (N, 10)
    idx = np.arange(N)
    d_own = d_mat[idx, y_t]
    d_rival = np.where(np.eye(10, dtype=bool)[y_t], 1e9, d_mat).min(axis=1)
    proto_margin = d_rival - d_own  # < 0 means image is closer to a rival centroid than its own!
    z_d_own = (d_own - d_own.mean()) / (d_own.std() + 1e-8)

    hum_top1 = p_hum_te.max(axis=1)
    amb_mask = hum_top1 < (0.90 - 1e-9)

    c100 = (p_100.argmax(1) == y_t)
    c600 = (p_600.argmax(1) == y_t)
    ctwo = (p_two.argmax(1) == y_t)
    cvw = (p_vw.argmax(1) == y_t)
    czall = (p_zall.argmax(1) == y_t)
    cpro = (p_proto.argmax(1) == y_t)
    clda = (p_lda.argmax(1) == y_t)
    cnn1 = (p_nn1.argmax(1) == y_t)

    only100 = c100 & (~c600)
    only600 = (~c100) & c600
    both_ok = c100 & c600
    both_err = (~c100) & (~c600)

    def _subset_stats(mask: np.ndarray) -> dict:
        n_m = int(mask.sum())
        if n_m == 0:
            return {"count": 0}
        return {
            "count": n_m,
            "frac": round(n_m / N, 4),
            "z_dist_own_centroid": round(float(z_d_own[mask].mean()), 4),
            "proto_margin": round(float(proto_margin[mask].mean()), 4),
            "frac_proto_wrong": round(float((~cpro[mask]).mean()), 4),
            "lda_acc": round(float(clda[mask].mean()), 4),
            "nn1_acc": round(float(cnn1[mask].mean()), 4),
            "mean_human_top1": round(float(hum_top1[mask].mean()), 4),
            "frac_ambig": round(float(amb_mask[mask].mean()), 4),
            "two_scale_acc": round(float(ctwo[mask].mean()), 4),
            "val_weights_acc": round(float(cvw[mask].mean()), 4),
            "z_all_acc": round(float(czall[mask].mean()), 4),
        }

    # Also break down CE by Prototype-Correct vs Prototype-Error images, and Unanimous vs Ambiguous!
    def _ce_on(p: np.ndarray, mask: np.ndarray) -> float:
        lp = np.log(np.clip(p[mask], 1e-12, 1.0))
        return round(float(-np.mean(np.sum(p_hum_te[mask] * lp, axis=1))), 4)

    ce_breakdown = {}
    for nm, m in [("proto_correct", cpro), ("proto_wrong", ~cpro), ("unanimous", ~amb_mask), ("ambiguous", amb_mask)]:
        ce_breakdown[nm] = {
            "count": int(m.sum()),
            "t100": _ce_on(p_100, m),
            "t600": _ce_on(p_600, m),
            "two_scale": _ce_on(p_two, m),
            "z_all": _ce_on(p_zall, m),
            "val_weights": _ce_on(p_vw, m),
            "lda": _ce_on(p_lda, m),
        }

    # Per-scale agreement of t=100, t=600, two_scale, z_all, val_weights with Proto, 1-NN, LDA
    return {
        "only_t100_right": _subset_stats(only100),
        "only_t600_right": _subset_stats(only600),
        "both_right": _subset_stats(both_ok),
        "both_wrong": _subset_stats(both_err),
        "ce_breakdown": ce_breakdown,
    }


def _evaluate_denoiser_readouts(
    scores_by_t: dict[int, np.ndarray],
    p_hum: np.ndarray,
    mean_z_rt: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[dict, dict, dict]:
    """Evaluate all 9 single scales + raw_all, z_all, rowz_all, mid_z, two_scale_100_600, val_weights."""
    metrics = {}
    probs = {}
    for tv in T_CURVE:
        m_tv, p_tv, _ = _calibrate_and_metrics(scores_by_t[tv], p_hum, mean_z_rt, y_te, val_idx, test_idx)
        metrics[f"t{tv}"] = m_tv
        probs[f"t{tv}"] = p_tv

    best_t = min(T_CURVE, key=lambda tv: metrics[f"t{tv}"]["val_human_ce"])
    metrics["val_t"] = {**metrics[f"t{best_t}"], "selected_t": int(best_t)}
    probs["val_t"] = probs[f"t{best_t}"]

    raw_all = np.mean([scores_by_t[tv] for tv in ALL_T_SUBSET], axis=0)
    z_all = np.mean([_val_zscore(scores_by_t[tv], val_idx) for tv in ALL_T_SUBSET], axis=0)
    rowz_all = np.mean([_row_centered_val_zscore(scores_by_t[tv], val_idx) for tv in ALL_T_SUBSET], axis=0)
    mid_z = np.mean([_val_zscore(scores_by_t[tv], val_idx) for tv in MID_T_SUBSET], axis=0)
    mid_rowz = np.mean([_row_centered_val_zscore(scores_by_t[tv], val_idx) for tv in MID_T_SUBSET], axis=0)
    vw_sc, w_all = _fit_val_weights(scores_by_t, ALL_T_SUBSET, p_hum, val_idx)
    two_sc, w_two = _fit_val_weights(scores_by_t, (100, 600), p_hum, val_idx)

    for nm, sc in [
        ("raw_all", raw_all),
        ("z_all", z_all),
        ("rowz_all", rowz_all),
        ("mid_z", mid_z),
        ("mid_rowz", mid_rowz),
        ("val_weights", vw_sc),
        ("two_scale_100_600", two_sc),
    ]:
        m_c, p_c, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        metrics[nm] = m_c
        probs[nm] = p_c

    # Cost vs Ensemble-Gain decomposition (Reviewer B)
    mean_8 = float(np.mean([metrics[f"t{tv}"]["human_ce"] for tv in ALL_T_SUBSET]))
    best_ce = float(metrics["val_t"]["human_ce"])
    decomp = {
        "mean_8_scale_ce": round(mean_8, 6),
        "best_single_ce": round(best_ce, 6),
        "cost_bad_scales": round(mean_8 - best_ce, 6),
        "gain_z_all": round(mean_8 - float(metrics["z_all"]["human_ce"]), 6),
        "net_z_all": round(float(metrics["z_all"]["human_ce"]) - best_ce, 6),
        "gain_rowz_all": round(mean_8 - float(metrics["rowz_all"]["human_ce"]), 6),
        "net_rowz_all": round(float(metrics["rowz_all"]["human_ce"]) - best_ce, 6),
        "net_mid_z": round(float(metrics["mid_z"]["human_ce"]) - best_ce, 6),
        "net_val_weights": round(float(metrics["val_weights"]["human_ce"]) - best_ce, 6),
        "net_two_scale": round(float(metrics["two_scale_100_600"]["human_ce"]) - best_ce, 6),
        "fitted_weights_all": w_all,
        "fitted_weights_two_100_600": w_two,
        # Within-image centered std ratio 100/700
        "centred_std_ratio_100_to_700": round(
            float((scores_by_t[100][val_idx] - scores_by_t[100][val_idx].mean(1, keepdims=True)).std())
            / max(float((scores_by_t[700][val_idx] - scores_by_t[700][val_idx].mean(1, keepdims=True)).std()), 1e-12),
            4,
        ),
    }
    return metrics, probs, decomp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["online_500", "online_2000"], required=True)
    ap.add_argument("--seed_idx", type=int, required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    t0 = time.time()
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
    rt_te = mean_z_rt[test_idx]
    Z_te_test = Z_te[test_idx]

    rdm_eps, _ = load_rcg(dev, verbose=False)
    pretrained_rcg = rdm_eps.mlp
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    Z_te_t = torch.from_numpy(Z_te).to(dev)

    # Load independent second pretrained unconditional backbone (6x768, 8.5M, trained on unlabeled ImageNet-50k)
    ck2 = torch.load(BB2_PT, map_location="cpu", weights_only=False)
    pretrained_bb2 = build_backbone2(dev)
    pretrained_bb2.load_state_dict(ck2["ema_state_dict"])
    pretrained_bb2.eval()
    for p in pretrained_bb2.parameters():
        p.requires_grad_(False)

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

    # 1. Exact Empirical-Bayes Denoiser (64 draws, FP64)
    ex_sc, neff_by_t = score_exact_64(Z_tr_t, y_tr, Z_te_t, ac, t_grid=T_CURVE, n_eps=64, batch=256, seed=seed)
    ex_metrics, ex_probs, ex_decomp = _evaluate_denoiser_readouts(ex_sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
    ex_div = compute_cross_scale_diversity(ex_sc, {tv: ex_probs[f"t{tv}"] for tv in T_CURVE}, p_hum_te, y_t, val_idx)
    print(f"  [{args.regime} s{s}] exact_64 done ({time.time()-t0:.1f}s) val_t={ex_metrics['val_t']['human_ce']:.4f} z_all={ex_metrics['z_all']['human_ce']:.4f} vw={ex_metrics['val_weights']['human_ce']:.4f}", flush=True)

    # 2. Core Baselines + Unlabeled-Cov Controls + Side-by-side AE/Softmax/MLP Curves
    gcm_sc, nn1_sc, proto_sc, ridge_256, lda_01 = score_gcm_proto_1nn_ridge_lda(Z_tr_t, y_tr, Z_te_t)
    ctrl_m, ctrl_p = {}, {}

    def _add_ctrl(name: str, sc: np.ndarray, extra: dict | None = None):
        m, p, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if extra:
            m.update(extra)
        ctrl_m[name] = m
        ctrl_p[name] = p

    _add_ctrl("nn1", nn1_sc)
    _add_ctrl("prototype", proto_sc)
    _add_ctrl("lda_01", lda_01)

    best_gcm = None
    for c_v, sc in gcm_sc.items():
        m, p, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_gcm is None or m["val_human_ce"] < best_gcm[0]["val_human_ce"]:
            best_gcm = ({**m, "selected_c": float(c_v)}, p)
    ctrl_m["gcm_val"], ctrl_p["gcm_val"] = best_gcm

    # Val-tuned Ridge & Shrunk LDA + Unlabeled-cov-mixed LDA (ImageNet & CIFAR)
    X_d = Z_tr_t.double(); Q_d = Z_te_t.double(); y_td = torch.from_numpy(y_tr).to(dev); D = X_d.shape[1]
    Y_d = torch.eye(10, device=dev, dtype=torch.float64)[y_td]
    best_r = None
    for lam in (16.0, 64.0, 256.0, 1024.0):
        w_r = torch.linalg.solve(X_d.T @ X_d + lam * torch.eye(D, device=dev, dtype=torch.float64), X_d.T @ (Y_d - 0.1))
        m, p, _ = _calibrate_and_metrics((Q_d @ w_r).cpu().numpy().astype(np.float32), p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_r is None or m["val_human_ce"] < best_r[0]["val_human_ce"]:
            best_r = ({**m, "selected_lam": lam}, p)
    ctrl_m["ridge_val"], ctrl_p["ridge_val"] = best_r

    mu = torch.stack([X_d[y_td == c].mean(0) for c in range(10)], dim=0)
    W_d = X_d - mu[y_td]
    S_emp = (W_d.T @ W_d) / len(X_d)
    tr_m = torch.diag(S_emp).mean()
    best_l = None
    for sh in (0.05, 0.1, 0.2, 0.3, 0.4, 0.6):
        S = (1.0 - sh) * S_emp + sh * torch.eye(D, device=dev, dtype=torch.float64) * tr_m
        P_inv = torch.linalg.inv(S)
        sc = (Q_d @ P_inv @ mu.T - 0.5 * ((mu @ P_inv) * mu).sum(1)).cpu().numpy().astype(np.float32)
        m, p, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_l is None or m["val_human_ce"] < best_l[0]["val_human_ce"]:
            best_l = ({**m, "selected_shrink": sh}, p)
    ctrl_m["lda_val"], ctrl_p["lda_val"] = best_l

    for tag, Z_u in [("in1k", Z_unlab_in1k), ("cifar", Z_pool)]:
        Xc_u = Z_u.astype(np.float64) - Z_u.mean(axis=0, keepdims=True)
        S_u = torch.from_numpy((Xc_u.T @ Xc_u) / len(Xc_u)).to(dev)
        best_ul = None
        for mix in (0.1, 0.25, 0.5):
            for sh in (0.05, 0.1, 0.2, 0.3):
                S_m = (1.0 - mix) * S_emp + mix * S_u
                S_m = (1.0 - sh) * S_m + sh * torch.eye(D, device=dev, dtype=torch.float64) * torch.diag(S_m).mean()
                P_inv = torch.linalg.inv(S_m)
                sc = (Q_d @ P_inv @ mu.T - 0.5 * ((mu @ P_inv) * mu).sum(1)).cpu().numpy().astype(np.float32)
                m, p, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
                if best_ul is None or m["val_human_ce"] < best_ul[0]["val_human_ce"]:
                    best_ul = ({**m, "selected_mix": mix, "selected_shrink": sh}, p)
        ctrl_m[f"lda_unlab_{tag}"], ctrl_p[f"lda_unlab_{tag}"] = best_ul

    # Reference probabilities for consistent agreement tracking (includes ALL 9 Exact scales, Proto, 1-NN, GCM, Shrunk LDA!)
    ref_probs = {f"exact_t{tv}": ex_probs[f"t{tv}"] for tv in T_CURVE}
    ref_probs["prototype"] = ctrl_p["prototype"]
    ref_probs["nn1"] = ctrl_p["nn1"]
    ref_probs["gcm"] = ctrl_p["gcm_val"]
    ref_probs["lda"] = ctrl_p["lda_val"]

    def _agreement_bundle(p_probe: np.ndarray) -> dict:
        ag = {rk: agreement_stats(p_probe, rp, y_t) for rk, rp in ref_probs.items()}
        bt_same = max(T_CURVE, key=lambda tv: ag[f"exact_t{tv}"]["same_answer"])
        bt_rho = max(T_CURVE, key=lambda tv: ag[f"exact_t{tv}"]["log_odds_rho"])
        return {
            "refs": ag,
            "best_exact_t_same": int(bt_same),
            "best_exact_t_rho": int(bt_rho),
            "best_exact_neff_same": round(float(neff_by_t[bt_same]), 3),
        }

    # Side-by-side non-diffusion learning curves: Per-Class AE, Softmax (1e-4 & val-wd), MLP (1e-4 & val-wd)
    ae_sc = _train_perclass_ae_passes(Z_tr, y_tr, Z_te, dev, seed, bpc, checkpoints=CURVE_CKPTS)
    sm_1e4 = _train_discrim_passes("softmax", Z_tr, y_tr, Z_te, dev, seed, wd=1e-4, bpc=bpc, checkpoints=CURVE_CKPTS)
    sm_1e3 = _train_discrim_passes("softmax", Z_tr, y_tr, Z_te, dev, seed, wd=1e-3, bpc=bpc, checkpoints=CURVE_CKPTS)
    sm_1e2 = _train_discrim_passes("softmax", Z_tr, y_tr, Z_te, dev, seed, wd=1e-2, bpc=bpc, checkpoints=CURVE_CKPTS)
    mlp_1e4 = _train_discrim_passes("mlp", Z_tr, y_tr, Z_te, dev, seed, wd=1e-4, bpc=bpc, checkpoints=CURVE_CKPTS)
    mlp_1e3 = _train_discrim_passes("mlp", Z_tr, y_tr, Z_te, dev, seed, wd=1e-3, bpc=bpc, checkpoints=CURVE_CKPTS)
    mlp_1e2 = _train_discrim_passes("mlp", Z_tr, y_tr, Z_te, dev, seed, wd=1e-2, bpc=bpc, checkpoints=CURVE_CKPTS)

    # Best val-wd at P=64 for Softmax & MLP
    best_sm = None
    for wd_s, d_s in [("1e-4", sm_1e4), ("1e-3", sm_1e3), ("1e-2", sm_1e2)]:
        m, p, _ = _calibrate_and_metrics(d_s[64], p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_sm is None or m["val_human_ce"] < best_sm[0]["val_human_ce"]:
            best_sm = ({**m, "selected_wd": wd_s}, p)
    ctrl_m["softmax_p64_val_wd"], ctrl_p["softmax_p64_val_wd"] = best_sm
    _add_ctrl("softmax_p1", sm_1e4[1])
    _add_ctrl("softmax_p64_wd1e4", sm_1e4[64])

    best_mlp = None
    for wd_s, d_m in [("1e-4", mlp_1e4), ("1e-3", mlp_1e3), ("1e-2", mlp_1e2)]:
        m, p, _ = _calibrate_and_metrics(d_m[64], p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_mlp is None or m["val_human_ce"] < best_mlp[0]["val_human_ce"]:
            best_mlp = ({**m, "selected_wd": wd_s}, p)
    ctrl_m["mlp_p64_val_wd"], ctrl_p["mlp_p64_val_wd"] = best_mlp
    _add_ctrl("mlp_p1", mlp_1e4[1])
    _add_ctrl("mlp_p64_wd1e4", mlp_1e4[64])
    _add_ctrl("perclass_ae_p64", ae_sc[64])

    nondiff_curves = {}
    for nm, sc_dict in [("perclass_ae", ae_sc), ("softmax_wd1e4", sm_1e4), ("mlp_wd1e4", mlp_1e4)]:
        nondiff_curves[nm] = {}
        for p_idx in CURVE_CKPTS:
            m, p, _ = _calibrate_and_metrics(sc_dict[p_idx], p_hum, mean_z_rt, y_te, val_idx, test_idx)
            nondiff_curves[nm][str(p_idx)] = {"metrics": m, "agreement": _agreement_bundle(p)}

    print(f"  [{args.regime} s{s}] controls + AE/SM/MLP curves done ({time.time()-t0:.1f}s) SM_val={ctrl_m['softmax_p64_val_wd']['human_ce']:.4f} MLP_val={ctrl_m['mlp_p64_val_wd']['human_ce']:.4f} AE64={ctrl_m['perclass_ae_p64']['human_ce']:.4f}", flush=True)

    # Exact anatomy at P=64
    ex_anatomy = compute_fine_coarse_anatomy(
        ex_probs["t100"], ex_probs["t600"], ex_probs["two_scale_100_600"], ex_probs["val_weights"], ex_probs["z_all"],
        ctrl_p["prototype"], ctrl_p["lda_val"], ctrl_p["nn1"], Z_tr, y_tr, Z_te_test, y_t, p_hum_te
    )
    ex_per_t_agree = {f"t{tv}": _agreement_bundle(ex_probs[f"t{tv}"]) for tv in (100, 300, 600, 700, 800)}
    ex_per_t_agree["z_all"] = _agreement_bundle(ex_probs["z_all"])
    ex_per_t_agree["val_weights"] = _agreement_bundle(ex_probs["val_weights"])

    # 3. THREE Diffusion Backbones: random, pretrained_rcg (12x1536), pretrained_bb2 (6x768)
    # 64 IDENTICAL noise draws at EVERY checkpoint P in {1, 4, 16, 64}!
    diff_out = {}
    rt_probs_pool = {
        "exact_val_t": ex_probs["val_t"],
        "exact_val_weights": ex_probs["val_weights"],
        "gcm_val": ctrl_p["gcm_val"],
        "prototype": ctrl_p["prototype"],
        "lda_val": ctrl_p["lda_val"],
        "ridge_val": ctrl_p["ridge_val"],
        "softmax_p64_val_wd": ctrl_p["softmax_p64_val_wd"],
        "mlp_p64_val_wd": ctrl_p["mlp_p64_val_wd"],
        "perclass_ae_p64": ctrl_p["perclass_ae_p64"],
    }

    for bb_name in ("random", "pretrained_rcg", "pretrained_bb2"):
        t_bb = time.time()
        if bb_name == "random":
            base_m = make_independent_random_backbone(pretrained_rcg, seed=seed * 10 + 1)
        elif bb_name == "pretrained_rcg":
            base_m = pretrained_rcg
        else:
            base_m = pretrained_bb2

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
        div_p64, anatomy_p64, per_t_agree_p64 = None, None, None

        for p_idx in range(1, max(DIFF_CKPTS) + 1):
            if p_idx == 1:
                for i in range(len(Z_tr)):
                    learner.study(Z_tr_t[i], CLASS_NAMES[int(y_tr[i])], lab_context=False)
            else:
                train_pass_minibatch(learner, per_cls_opts, Z_tr_t, y_tr, pass_rng, batch_per_class=bpc)

            if p_idx in DIFF_CKPTS:
                d_sc = score_diff_matched(learner, Z_te_t, t_grid=T_CURVE, n_eps=64, batch=256, seed=seed, use_bf16=True)
                d_m, d_p, d_dec = _evaluate_denoiser_readouts(d_sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
                # Consistent agreement across ALL THREE probes (t50, z_all, val_weights) for EVERY backbone!
                agree = {
                    "t50": _agreement_bundle(d_p["t50"]),
                    "raw_all": _agreement_bundle(d_p["raw_all"]),
                    "z_all": _agreement_bundle(d_p["z_all"]),
                    "val_weights": _agreement_bundle(d_p["val_weights"]),
                }
                passes_rec[str(p_idx)] = {"models": d_m, "decomp": d_dec, "agreement": agree}

                if p_idx == 64:
                    div_p64 = compute_cross_scale_diversity(d_sc, {tv: d_p[f"t{tv}"] for tv in T_CURVE}, p_hum_te, y_t, val_idx)
                    anatomy_p64 = compute_fine_coarse_anatomy(
                        d_p["t100"], d_p["t600"], d_p["two_scale_100_600"], d_p["val_weights"], d_p["z_all"],
                        ctrl_p["prototype"], ctrl_p["lda_val"], ctrl_p["nn1"], Z_tr, y_tr, Z_te_test, y_t, p_hum_te
                    )
                    per_t_agree_p64 = {f"t{tv}": _agreement_bundle(d_p[f"t{tv}"]) for tv in (50, 100, 300, 600, 700, 800)}
                    per_t_agree_p64["two_scale_100_600"] = _agreement_bundle(d_p["two_scale_100_600"])
                    per_t_agree_p64["z_all"] = _agreement_bundle(d_p["z_all"])
                    per_t_agree_p64["val_weights"] = _agreement_bundle(d_p["val_weights"])
                    rt_probs_pool[f"{bb_name}_val_t"] = d_p["val_t"]
                    rt_probs_pool[f"{bb_name}_z_all"] = d_p["z_all"]
                    rt_probs_pool[f"{bb_name}_val_weights"] = d_p["val_weights"]

        diff_out[bb_name] = {
            "passes": passes_rec,
            "diversity_p64": div_p64,
            "anatomy_p64": anatomy_p64,
            "per_t_agree_p64": per_t_agree_p64,
        }
        m64 = passes_rec["64"]["models"]
        dec64 = passes_rec["64"]["decomp"]
        print(
            f"  [{args.regime} s{s}] {bb_name:14s} ({time.time()-t_bb:.1f}s) "
            f"val_t={m64['val_t']['human_ce']:.4f} z_all={m64['z_all']['human_ce']:.4f} rowz={m64['rowz_all']['human_ce']:.4f} "
            f"2sc={m64['two_scale_100_600']['human_ce']:.4f} vw={m64['val_weights']['human_ce']:.4f} | w={dec64['fitted_weights_all']}",
            flush=True,
        )
        del learner
        if bb_name == "random":
            del base_m
        torch.cuda.empty_cache()

    # 4. Complete Difficulty-Controlled RT Alignment across ALL models (including Pretrained RCG & BB2!)
    # Common pooled NLL covariate across all models in rt_probs_pool + 9 class dummies
    idx_n = np.arange(len(y_t))
    nlls = np.stack([-np.log(np.clip(p[idx_n, y_t], 1e-12, 1.0)) for p in rt_probs_pool.values()], axis=0)
    pooled_nll = nlls.mean(axis=0)
    cls_dum = np.eye(10, dtype=np.float64)[y_t][:, :9]
    cov_common = np.column_stack([rankdata(pooled_nll), cls_dum])
    rt_audit = {}
    for mk, p in rt_probs_pool.items():
        ent = -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=1)
        rt_audit[mk] = {
            "raw_zrt_rho": round(float(spearmanr(ent, rt_te).statistic), 4),
            "common_nll_cls_rho": round(_partial_spearman(ent, rt_te, cov_common), 4),
        }

    out = {
        "regime": args.regime,
        "seed_idx": s,
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "neff_by_t": {str(k): round(float(v), 4) for k, v in neff_by_t.items()},
        "exact": {"models": ex_metrics, "decomp": ex_decomp, "diversity": ex_div, "anatomy": ex_anatomy, "per_t_agree": ex_per_t_agree},
        "controls": ctrl_m,
        "nondiff_curves": nondiff_curves,
        "diffusion": diff_out,
        "rt_audit": rt_audit,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.out_json} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
