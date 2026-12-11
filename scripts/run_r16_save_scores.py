"""Round 16 Complete Per-Image Score Saver (100% matched seeds/splits/64 draws to Round 15).

Saves full (10000, 10) float32 score matrices (2,000 val + 8,000 test) for:
  - Exact Denoiser (all 9 scales, 64 draws)
  - Random, Pretrained RCG (62.7M), and Pretrained BB2 (8.95M) at P=1 & P=64 (all 9 scales, 64 draws)
  - All non-diffusion controls with EXTENDED tuning grids (no grid-edge truncation):
      * Softmax & MLP wd in {1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0} (plus 1-pass & 3-seed MLP ensemble)
      * Shrunk LDA shrink in {0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6} (+ In1k / CIFAR unlab cov)
      * Ridge lam in {4, 16, 64, 256, 1024, 4096}
      * GCM, 1-NN, Prototype, Per-Class AE (P=64), Per-Class PCA Subspace (val k in {4,8,16,32,48})
Enables exact CPU-side evaluation of:
  1. Matched ensemble controls (LDA+MLP, Softmax+LDA, MLPx3, Exact+Subspace, Softmax/MLP + Diffusion)
  2. Per-class bias (vector scaling) calibration controls
  3. Selection-free prototype-wrong accuracy & per-item log-odds regression (no tautology)
  4. True zero-val-stat per-image z-scoring & equal-weight vs val-weighted 2-scale
  5. Direct CIFAR-10H human RT test of pretrained-t=100-unique items vs null rescuers
  6. Item-level bootstrap (resampling the 8,000 test images) alongside seed paired t-tests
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

from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    CACHE_PATH,
    CLASS_NAMES,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
    score_gcm_proto_1nn_ridge_lda,
)
from scripts.run_r13_training_curve import (  # noqa: E402
    _build_per_class_opts,
    train_pass_minibatch,
)
from scripts.run_r14_cifar10h_mechanisms import (  # noqa: E402
    IN1K_UNLAB_PATH,
    T_CURVE,
    _train_discrim_passes,
    score_diff_matched,
    score_exact_64,
)
from scripts.run_r15_multiscale_audit import _train_perclass_ae_passes  # noqa: E402
from scripts.train_r15_backbone2 import OUT_PT as BB2_PT, build_backbone2  # noqa: E402

WD_GRID = [
    ("1e-4", 1e-4),
    ("1e-3", 1e-3),
    ("1e-2", 1e-2),
    ("3e-2", 3e-2),
    ("1e-1", 1e-1),
    ("3e-1", 3e-1),
    ("1.0", 1.0),
]
SHRINK_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6)
RIDGE_GRID = (4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0)
PCA_K_GRID = (4, 8, 16, 32, 48)


def _score_perclass_pca_subspace(
    Z_tr: np.ndarray, y_tr: np.ndarray, Z_te: np.ndarray, k_grid=PCA_K_GRID
) -> dict[int, np.ndarray]:
    """Per-class local linear subspace reconstruction error: -||x - mu_c - U_k U_k^T (x - mu_c)||^2."""
    out = {}
    N = len(Z_te)
    Z_te64 = Z_te.astype(np.float64)
    # Precompute SVD per class once
    mus, vts = [], []
    for c in range(10):
        Xc = Z_tr[y_tr == c].astype(np.float64)
        mu = Xc.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Xc - mu, full_matrices=False)
        mus.append(mu)
        vts.append(Vt)
    for k in k_grid:
        sc = np.zeros((N, 10), dtype=np.float32)
        for c in range(10):
            kk = min(k, vts[c].shape[0])
            Uk = vts[c][:kk]  # (kk, D)
            diff = Z_te64 - mus[c]
            proj = (diff @ Uk.T) @ Uk
            err = np.mean((diff - proj) ** 2, axis=1)
            sc[:, c] = (-err).astype(np.float32)
        out[int(k)] = sc
    return out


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

    rdm_eps, _ = load_rcg(dev, verbose=False)
    pretrained_rcg = rdm_eps.mlp
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    Z_te_t = torch.from_numpy(Z_te).to(dev)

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

    scores: dict[str, np.ndarray] = {}
    meta: dict[str, object] = {"regime": args.regime, "seed_idx": s, "seed": seed}

    # 1. Exact Empirical-Bayes Denoiser (64 draws, FP64)
    ex_sc, neff_by_t = score_exact_64(Z_tr_t, y_tr, Z_te_t, ac, t_grid=T_CURVE, n_eps=64, batch=256, seed=seed)
    for tv in T_CURVE:
        scores[f"exact_t{tv}"] = ex_sc[tv].astype(np.float32)
    meta["neff_by_t"] = {str(k): round(float(v), 4) for k, v in neff_by_t.items()}
    print(f"  [{args.regime} s{s}] exact_64 done ({time.time()-t0:.1f}s)", flush=True)

    # 2. Core Baselines + Extended Grids + Per-Class PCA Subspace + 3-Seed MLP Ensemble
    gcm_sc, nn1_sc, proto_sc, _, _ = score_gcm_proto_1nn_ridge_lda(Z_tr_t, y_tr, Z_te_t)
    scores["nn1"] = nn1_sc.astype(np.float32)
    scores["prototype"] = proto_sc.astype(np.float32)

    best_gcm = None
    for c_v, sc in gcm_sc.items():
        m, _, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_gcm is None or m["val_human_ce"] < best_gcm[0]:
            best_gcm = (m["val_human_ce"], float(c_v), sc)
    scores["gcm_val"] = best_gcm[2].astype(np.float32)
    meta["selected_gcm_c"] = best_gcm[1]

    # Extended Ridge & Shrunk LDA + Unlabeled-cov LDA
    X_d = Z_tr_t.double(); Q_d = Z_te_t.double(); y_td = torch.from_numpy(y_tr).to(dev); D = X_d.shape[1]
    Y_d = torch.eye(10, device=dev, dtype=torch.float64)[y_td]
    best_r = None
    for lam in RIDGE_GRID:
        w_r = torch.linalg.solve(X_d.T @ X_d + lam * torch.eye(D, device=dev, dtype=torch.float64), X_d.T @ (Y_d - 0.1))
        sc = (Q_d @ w_r).cpu().numpy().astype(np.float32)
        m, _, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_r is None or m["val_human_ce"] < best_r[0]:
            best_r = (m["val_human_ce"], lam, sc)
    scores["ridge_val"] = best_r[2]
    meta["selected_ridge_lam"] = best_r[1]

    mu = torch.stack([X_d[y_td == c].mean(0) for c in range(10)], dim=0)
    W_d = X_d - mu[y_td]
    S_emp = (W_d.T @ W_d) / len(X_d)
    tr_m = torch.diag(S_emp).mean()
    best_l = None
    for sh in SHRINK_GRID:
        S = (1.0 - sh) * S_emp + sh * torch.eye(D, device=dev, dtype=torch.float64) * tr_m
        P_inv = torch.linalg.inv(S)
        sc = (Q_d @ P_inv @ mu.T - 0.5 * ((mu @ P_inv) * mu).sum(1)).cpu().numpy().astype(np.float32)
        m, _, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_l is None or m["val_human_ce"] < best_l[0]:
            best_l = (m["val_human_ce"], sh, sc)
    scores["lda_val"] = best_l[2]
    meta["selected_lda_shrink"] = best_l[1]

    for tag, Z_u in [("in1k", Z_unlab_in1k), ("cifar", Z_pool)]:
        Xc_u = Z_u.astype(np.float64) - Z_u.mean(axis=0, keepdims=True)
        S_u = torch.from_numpy((Xc_u.T @ Xc_u) / len(Xc_u)).to(dev)
        best_ul = None
        for mix in (0.1, 0.25, 0.5):
            for sh in (0.02, 0.05, 0.1, 0.2, 0.3):
                S_m = (1.0 - mix) * S_emp + mix * S_u
                S_m = (1.0 - sh) * S_m + sh * torch.eye(D, device=dev, dtype=torch.float64) * torch.diag(S_m).mean()
                P_inv = torch.linalg.inv(S_m)
                sc = (Q_d @ P_inv @ mu.T - 0.5 * ((mu @ P_inv) * mu).sum(1)).cpu().numpy().astype(np.float32)
                m, _, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
                if best_ul is None or m["val_human_ce"] < best_ul[0]:
                    best_ul = (m["val_human_ce"], mix, sh, sc)
        scores[f"lda_unlab_{tag}"] = best_ul[3]
        meta[f"selected_lda_unlab_{tag}"] = {"mix": best_ul[1], "shrink": best_ul[2]}

    # Per-Class PCA Subspace (Reviewer B local linear manifold control)
    pca_all = _score_perclass_pca_subspace(Z_tr, y_tr, Z_te, k_grid=PCA_K_GRID)
    best_pca = None
    for kv, sc in pca_all.items():
        m, _, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_pca is None or m["val_human_ce"] < best_pca[0]:
            best_pca = (m["val_human_ce"], kv, sc)
    scores["pca_subspace_val"] = best_pca[2]
    meta["selected_pca_k"] = best_pca[1]

    # Per-Class Autoencoder (P=64)
    ae_sc = _train_perclass_ae_passes(Z_tr, y_tr, Z_te, dev, seed, bpc, checkpoints=(1, 64))
    scores["perclass_ae_p1"] = ae_sc[1].astype(np.float32)
    scores["perclass_ae_p64"] = ae_sc[64].astype(np.float32)

    # Softmax & MLP across EXTENDED weight-decay grid (1-pass + 64-pass)
    best_sm = None
    best_sm_p1 = None
    for wd_s, wd_v in WD_GRID:
        d_s = _train_discrim_passes("softmax", Z_tr, y_tr, Z_te, dev, seed, wd=wd_v, bpc=bpc, checkpoints=(1, 64))
        if wd_s == "1e-4":
            scores["softmax_p1_wd1e4"] = d_s[1].astype(np.float32)
            scores["softmax_p64_wd1e4"] = d_s[64].astype(np.float32)
        m64, _, _ = _calibrate_and_metrics(d_s[64], p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_sm is None or m64["val_human_ce"] < best_sm[0]:
            best_sm = (m64["val_human_ce"], wd_s, wd_v, d_s[64])
        m1, _, _ = _calibrate_and_metrics(d_s[1], p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_sm_p1 is None or m1["val_human_ce"] < best_sm_p1[0]:
            best_sm_p1 = (m1["val_human_ce"], wd_s, d_s[1])
    scores["softmax_p64_val_wd"] = best_sm[3].astype(np.float32)
    scores["softmax_p1_val_wd"] = best_sm_p1[2].astype(np.float32)
    meta["selected_sm_wd"] = best_sm[1]
    meta["selected_sm_p1_wd"] = best_sm_p1[1]

    best_mlp = None
    best_mlp_p1 = None
    for wd_s, wd_v in WD_GRID:
        d_m = _train_discrim_passes("mlp", Z_tr, y_tr, Z_te, dev, seed, wd=wd_v, bpc=bpc, checkpoints=(1, 64))
        if wd_s == "1e-4":
            scores["mlp_p1_wd1e4"] = d_m[1].astype(np.float32)
            scores["mlp_p64_wd1e4"] = d_m[64].astype(np.float32)
        m64, _, _ = _calibrate_and_metrics(d_m[64], p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_mlp is None or m64["val_human_ce"] < best_mlp[0]:
            best_mlp = (m64["val_human_ce"], wd_s, wd_v, d_m[64])
        m1, _, _ = _calibrate_and_metrics(d_m[1], p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if best_mlp_p1 is None or m1["val_human_ce"] < best_mlp_p1[0]:
            best_mlp_p1 = (m1["val_human_ce"], wd_s, d_m[1])
    scores["mlp_p64_val_wd"] = best_mlp[3].astype(np.float32)
    scores["mlp_p1_val_wd"] = best_mlp_p1[2].astype(np.float32)
    meta["selected_mlp_wd"] = best_mlp[1]
    meta["selected_mlp_p1_wd"] = best_mlp_p1[1]

    # 3-seed MLP ensemble at validation-chosen wd (seed+0, seed+1000, seed+2000)
    scores["mlp_ens_0"] = best_mlp[3].astype(np.float32)
    for k_ens in (1, 2):
        d_e = _train_discrim_passes("mlp", Z_tr, y_tr, Z_te, dev, seed + 1000 * k_ens, wd=best_mlp[2], bpc=bpc, checkpoints=(64,))
        scores[f"mlp_ens_{k_ens}"] = d_e[64].astype(np.float32)

    print(
        f"  [{args.regime} s{s}] controls done ({time.time()-t0:.1f}s) "
        f"lda_sh={meta['selected_lda_shrink']} sm_wd={meta['selected_sm_wd']} mlp_wd={meta['selected_mlp_wd']} pca_k={meta['selected_pca_k']}",
        flush=True,
    )

    # 3. THREE Diffusion Backbones at P=1 & P=64 (64 shared draws, identical to R15!)
    for bb_name, tag in (("random", "rand"), ("pretrained_rcg", "rcg"), ("pretrained_bb2", "bb2")):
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

        for p_idx in range(1, 65):
            if p_idx == 1:
                for i in range(len(Z_tr)):
                    learner.study(Z_tr_t[i], CLASS_NAMES[int(y_tr[i])], lab_context=False)
            else:
                train_pass_minibatch(learner, per_cls_opts, Z_tr_t, y_tr, pass_rng, batch_per_class=bpc)

            if p_idx in (1, 64):
                d_sc = score_diff_matched(learner, Z_te_t, t_grid=T_CURVE, n_eps=64, batch=256, seed=seed, use_bf16=True)
                for tv in T_CURVE:
                    scores[f"{tag}_p{p_idx}_t{tv}"] = d_sc[tv].astype(np.float32)

        print(f"  [{args.regime} s{s}] {bb_name:14s} P=1,64 saved ({time.time()-t_bb:.1f}s)", flush=True)
        del learner
        if bb_name == "random":
            del base_m
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez_compressed(args.out_npz, val_idx=val_idx, test_idx=test_idx, y_tr=y_tr, **scores)
    meta["elapsed_sec"] = round(time.time() - t0, 1)
    meta["n_score_arrays"] = len(scores)
    with open(args.out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {args.out_npz} ({len(scores)} arrays) in {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
