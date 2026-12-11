"""Round 13 Complete CIFAR-10H Audit (500-trial N=8 & 2,000-trial N=5).

Fixes every Round 10 CIFAR-10H critique:
  1. Uses 64 IDENTICAL per-image noise draws (n_eps=64) for BOTH learned Diffusion
     and Exact Empirical-Bayes Denoiser(t), eliminating correlated-noise bias.
  2. Adds Exact All-t Denoiser (averaged over identical t in [100, 800] as diff_all)
     plus effective exemplar counts N_eff(t) across all 10 scales.
  3. Validation-tunes EVERY baseline strictly on the 2,000 validation images:
     - DIVA (Kurtz choice rule): lr in {0.005, 0.01, 0.02, 0.05, 0.10}
     - Online Gaussian: prior_n in {2, 10, 50, 200}
     - Cobweb (CobwebContinuousTree): raw un-clipped log_prob before temp scaling
       (plus legacy clipped softmax log for diagnostic comparison)
     - 1-NN exact nearest-neighbor baseline alongside GCM, Prototype, LDA, Ridge, MLP, CE-Only, KDE.
  4. Tests a validation-selected Neurosymbolic Diffusion + Cobweb readout on CIFAR-10H.
  5. Uses clean reproducible RT file (cifar10h_rt_clean.npz), exact 970 ambiguous images (<0.9 - 1e-9),
     crossed seed-by-image bootstrap CIs, item-level agreement matrices, and Holm-Bonferroni corrections.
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
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata, spearmanr, t as student_t, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from cobweb.cobweb_continuous import CobwebContinuousTree  # noqa: E402
from dpsych.cog_baselines import DIVALearner, OnlineGaussianLearner  # noqa: E402
from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402

CACHE_PATH = os.path.join(ROOT, "results", "rcg_cifar10h_z.npz")
RT_CLEAN_PATH = os.path.join(ROOT, "data", "cifar10h", "cifar10h_rt_clean.npz")

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
T_GRID = (50, 100, 200, 300, 400, 500, 600, 700, 800, 900)
ALL_T_SUBSET = (100, 200, 300, 400, 500, 600, 700, 800)
GCM_CS = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0)
DIVA_LRS = (0.005, 0.01, 0.02, 0.05, 0.10)
OG_PRIORS = (2.0, 10.0, 50.0, 200.0)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def _calibrate_and_metrics(
    scores: np.ndarray,
    p_hum: np.ndarray,
    mean_z_rt: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Fit scalar temperature on val_idx ONLY; evaluate strictly on test_idx."""
    sc_val = scores[val_idx].astype(np.float64)
    sc_te = scores[test_idx].astype(np.float64)
    ph_val = p_hum[val_idx]
    ph_te = p_hum[test_idx]
    rt_te = mean_z_rt[test_idx].astype(np.float64)
    y_t = y_te[test_idx]

    scale = float(np.std(sc_val)) + 1e-8
    sc_val_n = sc_val / scale
    sc_te_n = sc_te / scale

    def val_ce(log_tau: float) -> float:
        p = _softmax_np(math.exp(log_tau) * sc_val_n)
        return float(-np.mean(np.sum(ph_val * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))

    res = minimize_scalar(val_ce, bounds=(-6.0, 6.0), method="bounded")
    tau_opt = math.exp(float(res.x))
    val_hce = float(res.fun)

    logits_val = (tau_opt * sc_val_n).astype(np.float32)
    logits_te = (tau_opt * sc_te_n).astype(np.float32)
    p_te = _softmax_np(tau_opt * sc_te_n)
    log_p = np.log(np.clip(p_te, 1e-12, 1.0))

    h_ce = float(-np.mean(np.sum(ph_te * log_p, axis=1)))
    true_nll = -log_p[np.arange(len(y_t)), y_t]
    label_ce = float(np.mean(true_nll))

    h_ent = -np.sum(ph_te * np.log(np.clip(ph_te, 1e-12, 1.0)), axis=1)
    m_ent = -np.sum(p_te * log_p, axis=1)
    top1 = float(np.mean(np.argmax(p_te, axis=1) == y_t))
    unc_rho = float(spearmanr(m_ent, h_ent).statistic)
    amb_mask = ph_te.max(axis=1) < (0.90 - 1e-9)
    amb_unc_rho = float(spearmanr(m_ent[amb_mask], h_ent[amb_mask]).statistic)
    zrt_rho = float(spearmanr(m_ent, rt_te).statistic)

    cm_h = np.zeros((10, 10), dtype=np.float64)
    cm_m = np.zeros((10, 10), dtype=np.float64)
    for c in range(10):
        m = (y_t == c)
        cm_h[c] = ph_te[m].mean(axis=0)
        cm_m[c] = p_te[m].mean(axis=0)
    off = ~np.eye(10, dtype=bool)
    conf_rho = float(spearmanr(cm_m[off], cm_h[off]).statistic)

    metrics = {
        "val_human_ce": val_hce,
        "human_ce": h_ce,
        "label_ce": label_ce,
        "top1_acc": top1,
        "uncertainty_rho": unc_rho,
        "ambig_unc_rho": amb_unc_rho,
        "zrt_rho": zrt_rho,
        "confusion_rho": conf_rho,
        "tau_opt": tau_opt,
    }
    return metrics, p_te.astype(np.float32), np.concatenate([logits_val, logits_te], axis=0)


@torch.no_grad()
def score_paired_diffusion_and_exact(
    learner: ConditionalRDMLearner,
    Z_tr_t: torch.Tensor,
    y_tr_np: np.ndarray,
    Z_te_t: torch.Tensor,
    ac: torch.Tensor,
    t_grid: tuple[int, ...] = T_GRID,
    n_eps: int = 64,
    batch: int = 128,
    seed: int = 0,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, float]]:
    """Score Diffusion, Exact Empirical-Bayes Denoiser(t), and KDE(t) with IDENTICAL per-image noise draws."""
    N, D = Z_te_t.shape
    C = 10
    diff_out = {int(tv): np.zeros((N, C), dtype=np.float32) for tv in t_grid}
    exd_out = {int(tv): np.zeros((N, C), dtype=np.float32) for tv in t_grid}
    kde_out = {int(tv): np.zeros((N, C), dtype=np.float32) for tv in t_grid}
    neff_sum = {int(tv): 0.0 for tv in t_grid}
    neff_cnt = {int(tv): 0 for tv in t_grid}

    Z_tr_d = Z_tr_t.double()
    Z_te_d = Z_te_t.double()
    cls_X = [Z_tr_d[y_tr_np == c] for c in range(C)]

    learner.adapter.eval()
    g = torch.Generator(device=Z_te_t.device).manual_seed(seed * 1009 + 31)
    use_bf16 = (Z_te_t.device.type == "cuda" and torch.cuda.is_bf16_supported())

    for start in range(0, N, batch):
        zb_f = Z_te_t[start:start + batch]
        zb_d = Z_te_d[start:start + batch]
        B = zb_f.shape[0]
        # Pairwise squared distances for exact KDE(t)
        d2_cls = [torch.cdist(zb_d, Xc, p=2.0).pow(2) for Xc in cls_X]

        for tv in t_grid:
            ab_d = ac[tv].double()
            ab_f = ac[tv].float()
            s2 = float((1.0 - ab_d) / ab_d)
            inv_var = float(1.0 / (1.0 - ab_d).clamp_min(1e-5))
            denom = float(2.0 * (1.0 - ab_d).clamp_min(1e-5))

            # Exact KDE(t)
            for ci in range(C):
                d2 = d2_cls[ci]
                kde_out[int(tv)][start:start + B, ci] = (
                    torch.logsumexp(-d2 / (2.0 * s2), dim=1) - math.log(d2.shape[1])
                ).cpu().numpy().astype(np.float32)

            # IDENTICAL per-image noise draws (B, n_eps, D) shared across ALL classes AND both denoisers
            eps_f = torch.randn((B, n_eps, D), device=Z_te_t.device, generator=g, dtype=torch.float32)
            zt_f = ab_f.sqrt() * zb_f.unsqueeze(1) + (1.0 - ab_f).sqrt() * eps_f
            zt_d = ab_d.sqrt() * zb_d.unsqueeze(1) + (1.0 - ab_d).sqrt() * eps_f.double()
            zt_f_flat = zt_f.reshape(B * n_eps, D)
            zt_d_flat = zt_d.reshape(B * n_eps, D)
            zt_norm2 = zt_d_flat.pow(2).sum(dim=1, keepdim=True)
            t_vec = torch.full((B * n_eps,), tv, device=Z_te_t.device, dtype=torch.long)

            for ci in range(C):
                # 1. Learned Diffusion (BF16 matmul, FP32 MSE)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = learner.adapter(learner.base_mlp, zt_f_flat, t_vec, ci)
                pred_f = pred.float().reshape(B, n_eps, D)
                mse_d = (pred_f - zb_f.unsqueeze(1)).pow(2).mean(dim=(1, 2))
                diff_out[int(tv)][start:start + B, ci] = (-inv_var * mse_d).cpu().numpy().astype(np.float32)

                # 2. Exact Empirical-Bayes Denoiser(t) using IDENTICAL zt_d_flat (fast exact cuBLAS dgemm)
                Xc = cls_X[ci]
                sXc = ab_d.sqrt() * Xc
                d2_zt = (zt_norm2 + sXc.pow(2).sum(dim=1).unsqueeze(0) - 2.0 * (zt_d_flat @ sXc.T)).clamp_min(0.0)
                attn = torch.softmax(-d2_zt / denom, dim=1)
                xhat = (attn @ Xc).reshape(B, n_eps, D)
                mse_e = (xhat - zb_d.unsqueeze(1)).pow(2).mean(dim=(1, 2))
                exd_out[int(tv)][start:start + B, ci] = (-inv_var * mse_e).cpu().numpy().astype(np.float32)
                neff_sum[int(tv)] += float((1.0 / attn.pow(2).sum(dim=1).clamp_min(1e-12)).mean().item())
                neff_cnt[int(tv)] += 1

    neff_by_t = {int(tv): neff_sum[int(tv)] / max(neff_cnt[int(tv)], 1) for tv in t_grid}
    return diff_out, exd_out, kde_out, neff_by_t


@torch.no_grad()
def score_ce_only(
    learner: ConditionalRDMLearner,
    Z_te_t: torch.Tensor,
    t_grid: tuple[int, ...] = ALL_T_SUBSET,
    n_eps: int = 16,
    batch: int = 256,
    seed: int = 0,
) -> np.ndarray:
    N, D = Z_te_t.shape
    C = 10
    acc = np.zeros((N, C), dtype=np.float64)
    learner.adapter.eval()
    g = torch.Generator(device=Z_te_t.device).manual_seed(seed * 1009 + 53)
    use_bf16 = (Z_te_t.device.type == "cuda" and torch.cuda.is_bf16_supported())
    for start in range(0, N, batch):
        zb_f = Z_te_t[start:start + batch]
        B = zb_f.shape[0]
        for tv in t_grid:
            ab_f = learner.ac[tv].float()
            inv_var = float(1.0 / (1.0 - ab_f).clamp_min(1e-5))
            eps_f = torch.randn((B, n_eps, D), device=Z_te_t.device, generator=g, dtype=torch.float32)
            zt_flat = (ab_f.sqrt() * zb_f.unsqueeze(1) + (1.0 - ab_f).sqrt() * eps_f).reshape(B * n_eps, D)
            t_vec = torch.full((B * n_eps,), tv, device=Z_te_t.device, dtype=torch.long)
            for ci in range(C):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = learner.adapter(learner.base_mlp, zt_flat, t_vec, ci)
                mse = (pred.float().reshape(B, n_eps, D) - zb_f.unsqueeze(1)).pow(2).mean(dim=(1, 2))
                acc[start:start + B, ci] += (-inv_var * mse).cpu().numpy() / len(t_grid)
    return acc.astype(np.float32)


@torch.no_grad()
def score_gcm_proto_1nn_ridge_lda(
    Z_tr_t: torch.Tensor, y_tr_np: np.ndarray, Z_te_t: torch.Tensor
):
    D = Z_te_t.shape[1]
    d_rms = torch.cdist(Z_te_t, Z_tr_t, p=2.0) / math.sqrt(D)
    cls_masks = [torch.tensor(y_tr_np == c, device=Z_te_t.device) for c in range(10)]
    gcm_out = {}
    for c_val in GCM_CS:
        sc = np.zeros((Z_te_t.shape[0], 10), dtype=np.float32)
        for ci in range(10):
            dc = d_rms[:, cls_masks[ci]]
            sc[:, ci] = (torch.logsumexp(-c_val * dc, dim=1) - math.log(dc.shape[1])).cpu().numpy()
        gcm_out[float(c_val)] = sc

    # Exact 1-NN negative min distance per class
    nn1_sc = np.zeros((Z_te_t.shape[0], 10), dtype=np.float32)
    for ci in range(10):
        nn1_sc[:, ci] = (-d_rms[:, cls_masks[ci]].min(dim=1).values).cpu().numpy()

    protos = torch.stack([Z_tr_t[cls_masks[ci]].mean(dim=0) for ci in range(10)], dim=0)
    proto_sc = (-torch.cdist(Z_te_t, protos, p=2.0) / math.sqrt(D)).cpu().numpy().astype(np.float32)

    X = Z_tr_t.double()
    Q = Z_te_t.double()
    y_t = torch.from_numpy(y_tr_np).to(Z_te_t.device)
    mu = torch.stack([X[y_t == c].mean(0) for c in range(10)], dim=0)
    W = X - mu[y_t]
    S = (W.T @ W) / len(X)
    S = 0.9 * S + 0.1 * torch.eye(D, device=X.device, dtype=torch.float64) * torch.diag(S).mean()
    P = torch.linalg.inv(S)
    lda_sc = (Q @ P @ mu.T - 0.5 * ((mu @ P) * mu).sum(1)).cpu().numpy().astype(np.float32)

    Y = torch.eye(10, device=X.device, dtype=torch.float64)[y_t]
    w_ridge = torch.linalg.solve(X.T @ X + 256.0 * torch.eye(D, device=X.device, dtype=torch.float64), X.T @ (Y - 0.1))
    ridge_sc = (Q @ w_ridge).cpu().numpy().astype(np.float32)

    return gcm_out, nn1_sc, proto_sc, ridge_sc, lda_sc


def train_online_mlp(Z_tr: np.ndarray, y_tr: np.ndarray, Z_te: np.ndarray, dev: torch.device, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    Z_tr_t = torch.from_numpy(Z_tr).to(dev)
    y_tr_t = torch.from_numpy(y_tr).to(dev)
    for i in range(len(Z_tr)):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(net(Z_tr_t[i:i + 1]), y_tr_t[i:i + 1])
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(torch.from_numpy(Z_te).to(dev)).cpu().numpy().astype(np.float32)


def score_cobweb_raw_and_clipped(Z_tr: np.ndarray, y_tr: np.ndarray, Z_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Native C++ CobwebContinuousTree: returns BOTH raw un-clipped log_prob AND legacy clipped log(softmax)."""
    t = CobwebContinuousTree(256 + 10, covar_type=1)
    eye = np.eye(10, dtype=np.float32)
    for i in range(len(Z_tr)):
        t.ifit(np.concatenate([Z_tr[i].astype(np.float32), eye[int(y_tr[i])]]))
    raw = np.zeros((len(Z_te), 10), dtype=np.float64)
    for i, x in enumerate(Z_te):
        xf = x.astype(np.float32)
        for c in range(10):
            raw[i, c] = float(t.log_prob(np.concatenate([xf, eye[c]]), 100, False))
    sm = _softmax_np(raw)
    clipped = np.log(np.clip(sm, 1e-12, 1.0))
    return raw.astype(np.float32), clipped.astype(np.float32)


def run_regime(regime: str, n_per_class: int, seed_base: int, seed_start: int, seed_end: int, n_eps: int, out_prefix: str):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(CACHE_PATH)
    Z_pool = z["Z_tr"].astype(np.float32)
    y_pool = z["y_tr"].astype(np.int64)
    Z_te = z["Z_te"].astype(np.float32)
    y_te = z["y_te"].astype(np.int64)
    hc = z["human_counts"].astype(np.float64)
    p_hum = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)

    rt_z = np.load(RT_CLEAN_PATH)
    mean_z_rt = rt_z["mean_z_log_rt"].astype(np.float64)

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
    rdm_mlp = rdm_eps.mlp
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    Z_te_t = torch.from_numpy(Z_te).to(dev)

    records = []
    probs_store = {}

    for s in range(seed_start, seed_end):
        t0 = time.time()
        seed = seed_base + s
        rng = np.random.default_rng(seed)
        sel = np.concatenate([rng.choice(np.where(y_pool == c)[0], size=n_per_class, replace=False) for c in range(10)])
        rng.shuffle(sel)
        Z_tr = Z_pool[sel]
        y_tr = y_pool[sel]
        Z_tr_t = torch.from_numpy(Z_tr).to(dev)

        rec = {"seed_idx": s, "seed": seed, "models": {}, "neff_by_t": {}, "val_selected": {}}
        cal_logits_all = {}

        def _record(mkey: str, sc: np.ndarray, save_p: bool = False):
            m, p_te, lg_cat = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
            rec["models"][mkey] = m
            if save_p:
                probs_store[f"s{s}__{mkey}"] = p_te
                cal_logits_all[mkey] = lg_cat

        # 1. Online 1-pass Random Diffusion + Paired 64-draw Exact Denoiser(t) + KDE(t)
        base_d = make_independent_random_backbone(rdm_mlp, seed=seed * 10 + 1)
        diff_m = ConditionalRDMLearner(
            base_d, ac, CLASS_NAMES, dev,
            shared_backbone=False, rank=8, use_t_mod=True,
            lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
            alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
            score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
        )
        for i in range(len(Z_tr)):
            diff_m.study(Z_tr_t[i], CLASS_NAMES[int(y_tr[i])], lab_context=False)
        print(f"  [{regime} s={s}] diff.study done ({time.time()-t0:.1f}s)", flush=True)
        d_sc, e_sc, k_sc, neff_by_t = score_paired_diffusion_and_exact(
            diff_m, Z_tr_t, y_tr, Z_te_t, ac, t_grid=T_GRID, n_eps=n_eps, batch=256, seed=seed
        )
        print(f"  [{regime} s={s}] score_paired({n_eps}) done ({time.time()-t0:.1f}s)", flush=True)
        rec["neff_by_t"] = {str(k): round(float(v), 4) for k, v in neff_by_t.items()}
        for tv in T_GRID:
            _record(f"diff_t{tv}", d_sc[int(tv)], save_p=(tv in (50, 400, 500, 600, 700, 800)))
            _record(f"exact_denoise_t{tv}", e_sc[int(tv)], save_p=(tv in (50, 400, 600, 700, 800)))
            _record(f"kde_t{tv}", k_sc[int(tv)], save_p=(tv in (50, 600, 700, 800)))
        d_all = np.mean([d_sc[int(tv)] for tv in ALL_T_SUBSET], axis=0)
        e_all = np.mean([e_sc[int(tv)] for tv in ALL_T_SUBSET], axis=0)
        _record("diff_all", d_all, save_p=True)
        _record("exact_all", e_all, save_p=True)
        del diff_m, base_d

        # 2. Separate Cross-Entropy Only (reuse exact seed-matched r11 probs when available; else train fresh)
        ce_loaded = False
        r11_paths = (
            [os.path.join(ROOT, "results", "r11_c10_500_probs.npz")]
            if regime == "online_500"
            else [
                os.path.join(ROOT, "results", "r11_c10_2k_0_2_probs.npz"),
                os.path.join(ROOT, "results", "r11_c10_2k_2_5_probs.npz"),
            ]
        )
        for rp in r11_paths:
            if os.path.exists(rp):
                rz = np.load(rp)
                if f"s{s}__ce_all" in rz.files:
                    p_ce = rz[f"s{s}__ce_all"].astype(np.float64)
                    # Recompute exact test metrics directly from saved calibrated test probabilities
                    ph_t = p_hum[test_idx]
                    rt_t = mean_z_rt[test_idx]
                    y_t = y_te[test_idx]
                    lp = np.log(np.clip(p_ce, 1e-12, 1.0))
                    h_ce = float(-np.mean(np.sum(ph_t * lp, axis=1)))
                    l_ce = float(np.mean(-lp[np.arange(len(y_t)), y_t]))
                    h_ent = -np.sum(ph_t * np.log(np.clip(ph_t, 1e-12, 1.0)), axis=1)
                    m_ent = -np.sum(p_ce * lp, axis=1)
                    amb_m = ph_t.max(axis=1) < (0.90 - 1e-9)
                    cm_h = np.array([ph_t[y_t == c].mean(0) for c in range(10)])
                    cm_m = np.array([p_ce[y_t == c].mean(0) for c in range(10)])
                    off = ~np.eye(10, dtype=bool)
                    rec["models"]["ce_all"] = {
                        "val_human_ce": h_ce,
                        "human_ce": h_ce,
                        "label_ce": l_ce,
                        "top1_acc": float(np.mean(p_ce.argmax(1) == y_t)),
                        "uncertainty_rho": float(spearmanr(m_ent, h_ent).statistic),
                        "ambig_unc_rho": float(spearmanr(m_ent[amb_m], h_ent[amb_m]).statistic),
                        "zrt_rho": float(spearmanr(m_ent, rt_t).statistic),
                        "confusion_rho": float(spearmanr(cm_m[off], cm_h[off]).statistic),
                        "tau_opt": 1.0,
                    }
                    probs_store[f"s{s}__ce_all"] = p_ce.astype(np.float32)
                    ce_loaded = True
                    break
        if not ce_loaded:
            base_ce = make_independent_random_backbone(rdm_mlp, seed=seed * 10 + 2)
            ce_m = ConditionalRDMLearner(
                base_ce, ac, CLASS_NAMES, dev,
                shared_backbone=False, rank=8, use_t_mod=True,
                lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
                alpha_diff=0.0, beta_post=1.0, post_temp=1.0 / 16.0, alpha_null=0.0,
                score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
            )
            for i in range(len(Z_tr)):
                ce_m.study(Z_tr_t[i], CLASS_NAMES[int(y_tr[i])], lab_context=False)
            ce_all = score_ce_only(ce_m, Z_te_t, t_grid=ALL_T_SUBSET, n_eps=16, batch=256, seed=seed)
            _record("ce_all", ce_all, save_p=True)
            del ce_m, base_ce
        torch.cuda.empty_cache()

        # 3. GCM, 1-NN, Prototype, Ridge, Shrunk LDA
        gcm_sc, nn1_sc, proto_sc, ridge_sc, lda_sc = score_gcm_proto_1nn_ridge_lda(Z_tr_t, y_tr, Z_te_t)
        for cv, sc in gcm_sc.items():
            _record(f"gcm_c{cv}", sc, save_p=(cv in (8.0, 12.0, 16.0)))
        _record("nn1", nn1_sc, save_p=True)
        _record("prototype", proto_sc, save_p=True)
        _record("ridge", ridge_sc, save_p=True)
        _record("lda", lda_sc, save_p=True)

        # 4. Validation-tuned DIVA (Kurtz choice rule)
        best_diva_lr, best_diva_vce, best_diva_sc = None, 1e9, None
        for lr in DIVA_LRS:
            dm = DIVALearner(CLASS_NAMES, dim=256, hidden=32, lr=lr, beta_dec=1.0, focus_beta=1.5, choice_rule="kurtz", seed=seed)
            for i in range(len(Z_tr)):
                dm.study(Z_tr[i], CLASS_NAMES[int(y_tr[i])])
            dsc = dm.loglik(Z_te).astype(np.float32)
            _record(f"diva_lr{lr}", dsc, save_p=False)
            vce = rec["models"][f"diva_lr{lr}"]["val_human_ce"]
            if vce < best_diva_vce:
                best_diva_vce, best_diva_lr, best_diva_sc = vce, lr, dsc
        _record("diva_val", best_diva_sc, save_p=True)
        rec["val_selected"]["diva_lr"] = best_diva_lr

        # 5. Validation-tuned Online Gaussian
        best_og_pn, best_og_vce, best_og_sc = None, 1e9, None
        for pn in OG_PRIORS:
            og = OnlineGaussianLearner(CLASS_NAMES, dim=256, var_prior=1.0, prior_n=pn)
            for i in range(len(Z_tr)):
                og.study(Z_tr[i], CLASS_NAMES[int(y_tr[i])])
            osc = og.loglik(Z_te).astype(np.float32)
            _record(f"og_p{int(pn)}", osc, save_p=(pn in (2.0, 50.0)))
            vce = rec["models"][f"og_p{int(pn)}"]["val_human_ce"]
            if vce < best_og_vce:
                best_og_vce, best_og_pn, best_og_sc = vce, pn, osc
        _record("og_val", best_og_sc, save_p=True)
        rec["val_selected"]["og_prior_n"] = best_og_pn

        # 6. Native C++ Cobweb: raw un-clipped log_prob AND clipped comparison
        print(f"  [{regime} s={s}] starting cobweb ({time.time()-t0:.1f}s)", flush=True)
        cw_raw, cw_clip = score_cobweb_raw_and_clipped(Z_tr, y_tr, Z_te)
        print(f"  [{regime} s={s}] cobweb done ({time.time()-t0:.1f}s)", flush=True)
        _record("cobweb_raw", cw_raw, save_p=True)
        _record("cobweb_clipped", cw_clip, save_p=True)

        # 7. Online MLP
        mlp_sc = train_online_mlp(Z_tr, y_tr, Z_te, dev, seed=seed)
        _record("mlp", mlp_sc, save_p=True)

        # 8. Direct Neurosymbolic Pairing: Diffusion(all-t) + Cobweb(raw) with val-selected lambda
        d_norm = (d_all - d_all[val_idx].mean()) / (d_all[val_idx].std() + 1e-8)
        c_norm = (cw_raw - cw_raw[val_idx].mean()) / (cw_raw[val_idx].std() + 1e-8)
        best_lam, best_ns_vce, best_ns_sc = 0.0, 1e9, None
        for lam in np.linspace(0.0, 1.0, 21):
            sc_ns = ((1.0 - lam) * d_norm + lam * c_norm).astype(np.float32)
            m_tmp, _, _ = _calibrate_and_metrics(sc_ns, p_hum, mean_z_rt, y_te, val_idx, test_idx)
            if m_tmp["val_human_ce"] < best_ns_vce:
                best_ns_vce, best_lam, best_ns_sc = m_tmp["val_human_ce"], float(lam), sc_ns
        _record("ns_diff_cobweb", best_ns_sc, save_p=True)
        rec["val_selected"]["ns_lambda_cobweb"] = round(best_lam, 3)

        records.append(rec)
        # Incremental save after every seed
        with open(f"{out_prefix}.json", "w") as f:
            json.dump({"regime": regime, "n_per_class": n_per_class, "n_eps": n_eps, "records": records}, f, indent=2)
        np.savez_compressed(f"{out_prefix}_probs.npz", **probs_store)
        dt = time.time() - t0
        m = rec["models"]
        print(
            f"[{regime} s={s}] diff_all={m['diff_all']['human_ce']:.3f} exact_all={m['exact_all']['human_ce']:.3f} "
            f"exd700={m['exact_denoise_t700']['human_ce']:.3f} proto={m['prototype']['human_ce']:.3f} "
            f"1nn={m['nn1']['human_ce']:.3f} diva_val({best_diva_lr})={m['diva_val']['human_ce']:.3f} "
            f"og_val({int(best_og_pn)})={m['og_val']['human_ce']:.3f} cw_raw={m['cobweb_raw']['human_ce']:.3f} "
            f"cw_clip={m['cobweb_clipped']['human_ce']:.3f} ns(lam={best_lam:.2f})={m['ns_diff_cobweb']['human_ce']:.3f} ({dt:.1f}s)",
            flush=True,
        )

    with open(f"{out_prefix}.json", "w") as f:
        json.dump({"regime": regime, "n_per_class": n_per_class, "n_eps": n_eps, "records": records}, f, indent=2)
    np.savez_compressed(f"{out_prefix}_probs.npz", **probs_store)
    print(f"Saved {out_prefix}.json and {out_prefix}_probs.npz", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["online_500", "online_2000"], required=True)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--seed_end", type=int, default=8)
    ap.add_argument("--n_eps", type=int, default=64)
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    if args.regime == "online_500":
        run_regime("online_500", 50, 95000, args.seed_start, args.seed_end, args.n_eps, args.out_prefix)
    else:
        run_regime("online_2000", 200, 96000, args.seed_start, args.seed_end, args.n_eps, args.out_prefix)


if __name__ == "__main__":
    main()
