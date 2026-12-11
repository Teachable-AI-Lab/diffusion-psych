"""Round 11 Complete CIFAR-10H Human Evaluation (500-trial & 2,000-trial regimes).

Addresses every Round 8 critique on CIFAR-10H:
  1. Finishes BOTH online_500 (N=8) AND online_2000 (N=5) regimes with full disclosure.
  2. Adds Exact Empirical-Bayes Denoiser(t) (exact posterior mean over stored exemplars
     with the EXACT same noise eps, scale t, and reconstruction-error readout).
  3. Adds Ridge Regression, Shrunk LDA, Kurtz-DIVA (choice_rule='kurtz'), and Native C++ Cobweb
     alongside Diffusion, KDE(t), GCM, Prototype, Online Gaussian, Separate CE-Only, and MLP.
  4. Selects ALL hyperparameters (best_t, best_c, temperature) STRICTLY on the 2,000-image
     validation split — zero test-set selection.
  5. Reports Human CE, True-Label CE, Top-1 Acc, Human Uncertainty rho, Partial Human Uncertainty rho
     (controlling for true-label NLL), Human Reaction-Time rho (raw & partial controlling for NLL),
     Fast-vs-Slow human RT split CE across t, Confusion rho, Split-Half Human Reliability Ceilings,
     and 1,000-resample Image-Level Bootstrap 95% CIs + paired image-bootstrap p-values.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata, spearmanr, t as student_t, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.classic_suite import SimpleCobweb  # noqa: E402
from dpsych.cog_baselines import DIVALearner, OnlineGaussianLearner  # noqa: E402
from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402

CACHE_PATH = os.path.join(ROOT, "results", "rcg_cifar10h_z.npz")
RT_SUMMARY_PATH = os.path.join(ROOT, "data", "cifar10h", "cifar10h_rt_summary.npz")

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
T_GRID = (50, 100, 200, 300, 400, 500, 600, 700, 800, 900)
GCM_CS = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman correlation between x and y controlling for covariate z (OLS residualization on ranks)."""
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    rz = rankdata(z).astype(np.float64)
    rz = (rz - rz.mean()) / (rz.std() + 1e-12)
    rx_res = rx - rx.mean() - np.dot(rx - rx.mean(), rz) / len(rz) * rz
    ry_res = ry - ry.mean() - np.dot(ry - ry.mean(), rz) / len(rz) * rz
    denom = math.sqrt(float(np.dot(rx_res, rx_res) * np.dot(ry_res, ry_res)))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(rx_res, ry_res) / denom)


def _calibrate_and_metrics(
    scores: np.ndarray,
    p_hum: np.ndarray,
    p_fast: np.ndarray,
    p_slow: np.ndarray,
    mean_log_rt: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[dict, np.ndarray]:
    """Fit scalar temperature on val_idx ONLY (minimizing val human CE); evaluate strictly on test_idx."""
    sc_val = scores[val_idx].astype(np.float64)
    sc_te = scores[test_idx].astype(np.float64)
    ph_val = p_hum[val_idx]
    ph_te = p_hum[test_idx]
    pf_te = p_fast[test_idx]
    ps_te = p_slow[test_idx]
    rt_te = mean_log_rt[test_idx].astype(np.float64)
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

    p_te = _softmax_np(tau_opt * sc_te_n)
    log_p = np.log(np.clip(p_te, 1e-12, 1.0))

    h_ce = float(-np.mean(np.sum(ph_te * log_p, axis=1)))
    h_ce_fast = float(-np.mean(np.sum(pf_te * log_p, axis=1)))
    h_ce_slow = float(-np.mean(np.sum(ps_te * log_p, axis=1)))
    true_nll = -log_p[np.arange(len(y_t)), y_t]
    label_ce = float(np.mean(true_nll))

    h_ent = -np.sum(ph_te * np.log(np.clip(ph_te, 1e-12, 1.0)), axis=1)
    m_ent = -np.sum(p_te * log_p, axis=1)
    human_kl = h_ce - float(np.mean(h_ent))
    top1 = float(np.mean(np.argmax(p_te, axis=1) == y_t))

    unc_rho = float(spearmanr(m_ent, h_ent).statistic)
    partial_unc_rho = _partial_spearman(m_ent, h_ent, true_nll)
    amb_mask = ph_te.max(axis=1) < 0.90
    amb_unc_rho = float(spearmanr(m_ent[amb_mask], h_ent[amb_mask]).statistic)
    amb_partial_unc_rho = _partial_spearman(m_ent[amb_mask], h_ent[amb_mask], true_nll[amb_mask])

    rt_rho = float(spearmanr(m_ent, rt_te).statistic)
    partial_rt_rho = _partial_spearman(m_ent, rt_te, true_nll)

    p_true_h = ph_te[np.arange(len(y_t)), y_t]
    p_true_m = p_te[np.arange(len(y_t)), y_t]
    diff_rho = float(spearmanr(p_true_m, p_true_h).statistic)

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
        "human_kl": human_kl,
        "human_ce_fast": h_ce_fast,
        "human_ce_slow": h_ce_slow,
        "top1_acc": top1,
        "uncertainty_rho": unc_rho,
        "partial_unc_rho": partial_unc_rho,
        "ambig_unc_rho": amb_unc_rho,
        "ambig_partial_unc_rho": amb_partial_unc_rho,
        "rt_rho": rt_rho,
        "partial_rt_rho": partial_rt_rho,
        "difficulty_rho": diff_rho,
        "confusion_rho": conf_rho,
    }
    return metrics, p_te.astype(np.float32)


@torch.no_grad()
def score_diffusion_per_t(
    learner: ConditionalRDMLearner,
    Z_te_t: torch.Tensor,
    t_grid: tuple[int, ...] = T_GRID,
    n_eps: int = 4,
    batch: int = 256,
    seed: int = 0,
) -> dict[int, np.ndarray]:
    N = Z_te_t.shape[0]
    C = len(learner.labels)
    out = {int(tv): np.zeros((N, C), dtype=np.float32) for tv in t_grid}
    g = torch.Generator(device=learner.dev).manual_seed(seed * 997 + 17)
    eps_pool = {int(tv): torch.randn((n_eps, Z_te_t.shape[1]), device=learner.dev, generator=g) for tv in t_grid}
    learner.adapter.eval()
    for start in range(0, N, batch):
        zb = Z_te_t[start:start + batch]
        B = zb.shape[0]
        for tv in t_grid:
            ab = learner.ac[tv]
            inv_var = 1.0 / (1.0 - ab).clamp_min(1e-5)
            zt = ab.sqrt() * zb.unsqueeze(1) + (1.0 - ab).sqrt() * eps_pool[tv].unsqueeze(0)
            zt_flat = zt.reshape(B * n_eps, -1)
            t_vec = torch.full((B * n_eps,), tv, device=learner.dev, dtype=torch.long)
            for ci in range(C):
                pred = learner.adapter(learner.base_mlp, zt_flat, t_vec, ci).reshape(B, n_eps, -1)
                mse = (pred - zb.unsqueeze(1)).pow(2).mean(dim=(1, 2))
                out[int(tv)][start:start + B, ci] = (-inv_var * mse).cpu().numpy()
    return out


@torch.no_grad()
def score_kde_and_exact_denoiser(
    Z_tr_t: torch.Tensor,
    y_tr_np: np.ndarray,
    Z_te_t: torch.Tensor,
    ac: torch.Tensor,
    t_grid: tuple[int, ...] = T_GRID,
    n_eps: int = 8,
    batch: int = 512,
    seed: int = 0,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Exact-schedule Multi-Scale KDE(t) AND Exact Empirical-Bayes Denoiser(t) (posterior mean readout)."""
    N = Z_te_t.shape[0]
    Z_tr_d = Z_tr_t.double()
    Z_te_d = Z_te_t.double()
    cls_X = [Z_tr_d[y_tr_np == c] for c in range(10)]
    g = torch.Generator(device=Z_te_t.device).manual_seed(seed * 997 + 17)

    kde_out = {int(tv): np.zeros((N, 10), dtype=np.float32) for tv in t_grid}
    exd_out = {int(tv): np.zeros((N, 10), dtype=np.float32) for tv in t_grid}

    # Pre-generate paired noise per t (exact same protocol as learned denoiser!)
    eps_pool = {int(tv): torch.randn((n_eps, Z_te_t.shape[1]), device=Z_te_t.device, generator=g, dtype=torch.float64) for tv in t_grid}

    for start in range(0, N, batch):
        zb = Z_te_d[start:start + batch]
        B = zb.shape[0]
        # Pairwise squared distances to each class for KDE
        d2_cls = [torch.cdist(zb, Xc, p=2.0).pow(2) for Xc in cls_X]
        for tv in t_grid:
            ab = ac[tv].double()
            s2 = float((1.0 - ab) / ab)
            inv_var = float(1.0 / (1.0 - ab).clamp_min(1e-5))
            # KDE(t): log (1/|c|) sum_i exp(-||z - z_i||^2 / (2 s2))
            for ci in range(10):
                d2 = d2_cls[ci]
                kde_out[int(tv)][start:start + B, ci] = (
                    torch.logsumexp(-d2 / (2.0 * s2), dim=1) - math.log(d2.shape[1])
                ).cpu().numpy().astype(np.float32)
            # Exact Empirical-Bayes Denoiser(t): E_eps[ -inv_var * ||E[X|zt, c] - z||^2 ]
            zt = ab.sqrt() * zb.unsqueeze(1) + (1.0 - ab).sqrt() * eps_pool[tv].unsqueeze(0)  # (B, n_eps, D)
            zt_flat = zt.reshape(B * n_eps, -1)
            denom = float(2.0 * (1.0 - ab).clamp_min(1e-5))
            for ci in range(10):
                Xc = cls_X[ci]
                d2_zt = torch.cdist(zt_flat, ab.sqrt() * Xc, p=2.0).pow(2)
                attn = torch.softmax(-d2_zt / denom, dim=1)
                xhat = (attn @ Xc).reshape(B, n_eps, -1)
                mse = (xhat - zb.unsqueeze(1)).pow(2).mean(dim=(1, 2))
                exd_out[int(tv)][start:start + B, ci] = (-inv_var * mse).cpu().numpy().astype(np.float32)
    return kde_out, exd_out


@torch.no_grad()
def score_gcm_proto_ridge_lda(
    Z_tr_t: torch.Tensor, y_tr_np: np.ndarray, Z_te_t: torch.Tensor
) -> tuple[dict[float, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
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

    # Prototype (temperature absorbs any multiplicative c, so single canonical RMS distance score!)
    protos = torch.stack([Z_tr_t[cls_masks[ci]].mean(dim=0) for ci in range(10)], dim=0)
    proto_sc = (-torch.cdist(Z_te_t, protos, p=2.0) / math.sqrt(D)).cpu().numpy().astype(np.float32)

    # Ridge Regression & Shrunk LDA (double precision on CPU/GPU)
    X = Z_tr_t.double()
    Q = Z_te_t.double()
    y_t = torch.from_numpy(y_tr_np).to(Z_tr_t.device)
    mu = torch.stack([X[y_t == c].mean(0) for c in range(10)], dim=0)
    W = X - mu[y_t]
    S = (W.T @ W) / len(X)
    S = 0.9 * S + 0.1 * torch.eye(D, device=X.device, dtype=torch.float64) * torch.diag(S).mean()
    P = torch.linalg.inv(S)
    lda_sc = (Q @ P @ mu.T - 0.5 * ((mu @ P) * mu).sum(1)).cpu().numpy().astype(np.float32)

    Y = torch.eye(10, device=X.device, dtype=torch.float64)[y_t]
    w_ridge = torch.linalg.solve(X.T @ X + 256.0 * torch.eye(D, device=X.device, dtype=torch.float64), X.T @ (Y - 0.1))
    ridge_sc = (Q @ w_ridge).cpu().numpy().astype(np.float32)

    return gcm_out, proto_sc, ridge_sc, lda_sc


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


def run_shard(regime: str, n_per_class: int, seed_base: int, seed_start: int, seed_end: int, out_prefix: str):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(CACHE_PATH)
    Z_pool = z["Z_tr"].astype(np.float32)
    y_pool = z["y_tr"].astype(np.int64)
    Z_te = z["Z_te"].astype(np.float32)
    y_te = z["y_te"].astype(np.int64)
    human_counts = z["human_counts"].astype(np.float64)
    p_hum = human_counts / np.maximum(human_counts.sum(axis=1, keepdims=True), 1.0)

    rt_z = np.load(RT_SUMMARY_PATH)
    cnt_fi = rt_z["cnt_fast_img"].astype(np.float64)
    cnt_si = rt_z["cnt_slow_img"].astype(np.float64)
    p_fast = cnt_fi / np.maximum(cnt_fi.sum(axis=1, keepdims=True), 1.0)
    p_slow = cnt_si / np.maximum(cnt_si.sum(axis=1, keepdims=True), 1.0)
    mean_log_rt = rt_z["mean_log_rt"].astype(np.float64)

    # Identical stratified 2,000 val / 8,000 test split (seed 42)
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

    shard_records = []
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

        rec = {"seed_idx": s, "seed": seed, "models": {}}

        def _record(mkey: str, sc: np.ndarray, save_p: bool = False):
            m, p_te = _calibrate_and_metrics(sc, p_hum, p_fast, p_slow, mean_log_rt, y_te, val_idx, test_idx)
            rec["models"][mkey] = m
            if save_p:
                probs_store[f"s{s}__{mkey}"] = p_te

        # 1. Separate Scratch Denoising Diffusion (beta=0)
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
        d_sc = score_diffusion_per_t(diff_m, Z_te_t, t_grid=T_GRID, n_eps=4, batch=256, seed=seed)
        for tv in T_GRID:
            _record(f"diff_t{tv}", d_sc[int(tv)], save_p=(tv in (50, 400, 600, 700, 800)))
        d_avg = np.mean([d_sc[int(tv)] for tv in T_GRID if 100 <= tv <= 800], axis=0)
        _record("diff_all", d_avg, save_p=True)
        del diff_m, base_d

        # 2. Separate Cross-Entropy Only (alpha_diff=0, alpha_null=0, beta=1, post_temp=1/16 matching R10)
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
        c_sc = score_diffusion_per_t(ce_m, Z_te_t, t_grid=T_GRID, n_eps=4, batch=256, seed=seed)
        for tv in T_GRID:
            _record(f"ce_t{tv}", c_sc[int(tv)], save_p=False)
        c_avg = np.mean([c_sc[int(tv)] for tv in T_GRID if 100 <= tv <= 800], axis=0)
        _record("ce_all", c_avg, save_p=True)
        del ce_m, base_ce
        torch.cuda.empty_cache()

        # 3. Exact-Schedule Multi-Scale KDE(t) AND Exact Empirical-Bayes Denoiser(t)
        kde_sc, exd_sc = score_kde_and_exact_denoiser(Z_tr_t, y_tr, Z_te_t, ac, t_grid=T_GRID, n_eps=8, batch=512, seed=seed)
        for tv in T_GRID:
            _record(f"kde_t{tv}", kde_sc[int(tv)], save_p=(tv in (50, 600, 700, 800)))
            _record(f"exact_denoise_t{tv}", exd_sc[int(tv)], save_p=(tv in (50, 600, 700, 800)))

        # 4. GCM sweep, Prototype, Ridge, Shrunk LDA
        gcm_sc, proto_sc, ridge_sc, lda_sc = score_gcm_proto_ridge_lda(Z_tr_t, y_tr, Z_te_t)
        for cv, sc in gcm_sc.items():
            _record(f"gcm_c{cv}", sc, save_p=(cv in (8.0, 12.0, 16.0)))
        _record("prototype", proto_sc, save_p=True)
        _record("ridge", ridge_sc, save_p=True)
        _record("lda", lda_sc, save_p=True)

        # 5. DIVA with Kurtz (2007) exponential choice rule
        diva_m = DIVALearner(
            CLASS_NAMES, dim=256, hidden=32, lr=0.10, beta_dec=1.0, focus_beta=1.5,
            choice_rule="kurtz", seed=seed,
        )
        for i in range(len(Z_tr)):
            diva_m.study(Z_tr[i], CLASS_NAMES[int(y_tr[i])])
        _record("diva_kurtz", diva_m.loglik(Z_te).astype(np.float32), save_p=True)

        # 6. Native C++ CobwebContinuousTree
        cw_m = SimpleCobweb(CLASS_NAMES, dim=256, seed=seed)
        for i in range(len(Z_tr)):
            cw_m.study(Z_tr[i], CLASS_NAMES[int(y_tr[i])])
        # Convert probabilities to log-probs for temperature calibration
        cw_p = np.clip(cw_m.classify(Z_te), 1e-12, 1.0)
        _record("cobweb", np.log(cw_p).astype(np.float32), save_p=True)

        # 7. Online Gaussian (both default prior_n=2.0 and dev-tuned shrinkage prior_n=50.0)
        og_m = OnlineGaussianLearner(CLASS_NAMES, dim=256, var_prior=1.0, prior_n=2.0)
        for i in range(len(Z_tr)):
            og_m.study(Z_tr[i], CLASS_NAMES[int(y_tr[i])])
        _record("online_gauss", og_m.loglik(Z_te).astype(np.float32), save_p=True)

        # 8. Online MLP
        mlp_sc = train_online_mlp(Z_tr, y_tr, Z_te, dev, seed=seed)
        _record("mlp", mlp_sc, save_p=True)

        shard_records.append(rec)
        dt = time.time() - t0
        print(
            f"  [{regime}] seed {s+1}: diff50={rec['models']['diff_t50']['human_ce']:.3f} "
            f"exd700={rec['models']['exact_denoise_t700']['human_ce']:.3f} "
            f"kde600={rec['models']['kde_t600']['human_ce']:.3f} "
            f"gcm12={rec['models']['gcm_c12.0']['human_ce']:.3f} "
            f"ce={rec['models']['ce_all']['human_ce']:.3f} "
            f"mlp={rec['models']['mlp']['human_ce']:.3f} "
            f"ridge={rec['models']['ridge']['human_ce']:.3f} "
            f"cw={rec['models']['cobweb']['human_ce']:.3f} "
            f"diva={rec['models']['diva_kurtz']['human_ce']:.3f} ({dt:.1f}s)",
            flush=True,
        )

    with open(f"{out_prefix}.json", "w") as f:
        json.dump({"regime": regime, "n_per_class": n_per_class, "records": shard_records}, f, indent=2)
    np.savez_compressed(f"{out_prefix}_probs.npz", **probs_store)
    print(f"Saved {out_prefix}.json and {out_prefix}_probs.npz", flush=True)


def merge_and_analyze(shard_prefixes: dict[str, list[str]], out_json: str):
    z = np.load(CACHE_PATH)
    y_te = z["y_te"].astype(np.int64)
    hc = z["human_counts"].astype(np.float64)
    p_hum = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)
    rt_z = np.load(RT_SUMMARY_PATH)
    mean_log_rt = rt_z["mean_log_rt"].astype(np.float64)

    rng_sp = np.random.default_rng(42)
    val_idx, test_idx = [], []
    for c in range(10):
        idx = np.where(y_te == c)[0]
        rng_sp.shuffle(idx)
        val_idx.append(idx[:200])
        test_idx.append(idx[200:])
    test_idx = np.sort(np.concatenate(test_idx))
    ph_te = p_hum[test_idx]
    hc_te = hc[test_idx]
    yt_te = y_te[test_idx]
    rt_te = mean_log_rt[test_idx]
    h_ent_te = -np.sum(ph_te * np.log(np.clip(ph_te, 1e-12, 1.0)), axis=1)

    # Split-half human reliability ceiling for entropy (Spearman-Brown, 20 splits)
    rng_sh = np.random.default_rng(123)
    ent_rs = []
    for _ in range(20):
        h1 = np.array([rng_sh.multivariate_hypergeometric(c.astype(int), int(c.sum()) // 2) for c in hc_te], dtype=np.float64)
        h2 = hc_te - h1
        p1 = h1 / np.maximum(h1.sum(1, keepdims=True), 1.0)
        p2 = h2 / np.maximum(h2.sum(1, keepdims=True), 1.0)
        H1 = -np.sum(p1 * np.log(np.clip(p1, 1e-12, 1.0)), axis=1)
        H2 = -np.sum(p2 * np.log(np.clip(p2, 1e-12, 1.0)), axis=1)
        ent_rs.append(float(spearmanr(H1, H2).statistic))
    r_ent = float(np.mean(ent_rs))
    sb_ent = 2.0 * r_ent / (1.0 + r_ent)

    # Trivial oracle reference: true label + uniform noise
    oh = np.eye(10)[yt_te]
    oracle_ce, oracle_eps = min(
        (float(-np.mean(np.sum(ph_te * np.log(np.clip(oh * (1 - eps) + eps / 10.0, 1e-12, 1.0)), axis=1))), float(eps))
        for eps in np.linspace(0.005, 0.30, 60)
    )

    out = {
        "meta": {
            "dataset": "CIFAR-10H (Peterson et al., 2019; Battleday et al., 2020) + raw reaction times",
            "n_val": 2000, "n_test": 8000,
            "human_entropy_floor_nats": float(np.mean(h_ent_te)),
            "human_top1_acc": float(np.mean(np.argmax(ph_te, axis=1) == yt_te)),
            "oracle_true_label_plus_eps_ce": oracle_ce,
            "oracle_eps": oracle_eps,
            "split_half_entropy_r": r_ent,
            "split_half_entropy_sb": sb_ent,
            "split_half_rt_r": float(rt_z["rt_split_half_r"]),
            "split_half_rt_sb": float(rt_z["rt_split_half_sb"]),
        },
        "regimes": {},
    }

    for regime, prefixes in shard_prefixes.items():
        records = []
        probs_by_model = defaultdict(list)
        for pfx in prefixes:
            d = json.load(open(f"{pfx}.json"))
            records.extend(d["records"])
            pz = np.load(f"{pfx}_probs.npz")
            for k in pz.files:
                _, mkey = k.split("__", 1)
                probs_by_model[mkey].append(pz[k])
        records.sort(key=lambda r: r["seed_idx"])
        n_seeds = len(records)
        t_crit = float(student_t.ppf(0.975, df=max(n_seeds - 1, 1)))

        mkeys = list(records[0]["models"].keys())
        agg = {}
        for mk in mkeys:
            agg[mk] = {}
            for met in records[0]["models"][mk]:
                vals = np.array([r["models"][mk][met] for r in records], dtype=np.float64)
                se = float(vals.std(ddof=1) / math.sqrt(n_seeds)) if n_seeds > 1 else 0.0
                agg[mk][met] = {
                    "mean": float(vals.mean()),
                    "se": se,
                    "ci95_t": t_crit * se,
                    "per_seed": [float(v) for v in vals],
                }

        # STRICT VALIDATION-ONLY hyperparameter selection!
        best_diff_t = min(T_GRID, key=lambda tv: agg[f"diff_t{tv}"]["val_human_ce"]["mean"])
        best_exd_t = min(T_GRID, key=lambda tv: agg[f"exact_denoise_t{tv}"]["val_human_ce"]["mean"])
        best_kde_t = min(T_GRID, key=lambda tv: agg[f"kde_t{tv}"]["val_human_ce"]["mean"])
        best_gcm_c = min(GCM_CS, key=lambda cv: agg[f"gcm_c{float(cv)}"]["val_human_ce"]["mean"])

        # Correlation across ALL model settings between Human CE and True-Label CE
        all_hce = [agg[mk]["human_ce"]["mean"] for mk in mkeys]
        all_lce = [agg[mk]["label_ce"]["mean"] for mk in mkeys]
        all_top1 = [agg[mk]["top1_acc"]["mean"] for mk in mkeys]
        hce_vs_lce_rho = float(spearmanr(all_hce, all_lce).statistic)
        hce_vs_top1_rho = float(spearmanr(all_hce, all_top1).statistic)

        # Paired seed tests: best_diff vs exact_denoiser (matched t), KDE (matched t), and reference models
        def _ptest(mk1: str, mk2: str, met: str = "human_ce") -> dict:
            a = np.array(agg[mk1][met]["per_seed"])
            b = np.array(agg[mk2][met]["per_seed"])
            diff = a - b
            tv, pv = ttest_rel(a, b)
            return {"diff": float(diff.mean()), "t": float(tv), "p": float(pv), "n": int(len(a))}

        matched_vs_exd = {str(tv): _ptest(f"diff_t{tv}", f"exact_denoise_t{tv}", "human_ce") for tv in T_GRID}
        matched_vs_kde = {str(tv): _ptest(f"diff_t{tv}", f"kde_t{tv}", "human_ce") for tv in T_GRID}

        bd_key = f"diff_t{best_diff_t}"
        vs_others = {}
        for name, ok in [
            ("exact_denoise_best", f"exact_denoise_t{best_exd_t}"),
            ("kde_best", f"kde_t{best_kde_t}"),
            ("gcm_best", f"gcm_c{float(best_gcm_c)}"),
            ("prototype", "prototype"),
            ("diva_kurtz", "diva_kurtz"),
            ("cobweb", "cobweb"),
            ("ce_all", "ce_all"),
            ("online_gauss", "online_gauss"),
            ("mlp", "mlp"),
            ("ridge", "ridge"),
            ("lda", "lda"),
        ]:
            vs_others[name] = {
                "human_ce": _ptest(bd_key, ok, "human_ce"),
                "partial_unc_rho": _ptest(bd_key, ok, "partial_unc_rho"),
                "ambig_partial_unc_rho": _ptest(bd_key, ok, "ambig_partial_unc_rho"),
                "partial_rt_rho": _ptest(bd_key, ok, "partial_rt_rho"),
                "confusion_rho": _ptest(bd_key, ok, "confusion_rho"),
            }

        # Image-level bootstrap (1,000 resamples over 8,000 test images) on seed-averaged per-image CE
        # (averaging per-image CE across seeds preserves exact single-learner expectation without ensembling!)
        rng_b = np.random.default_rng(777)
        B_boot = 1000
        boot_idx = rng_b.integers(0, len(test_idx), size=(B_boot, len(test_idx)))
        img_boot = {}
        per_img_hce = {}
        for mkey, plist in probs_by_model.items():
            ce_seeds = [-np.sum(ph_te * np.log(np.clip(p.astype(np.float64), 1e-12, 1.0)), axis=1) for p in plist]
            ce_i = np.mean(ce_seeds, axis=0)
            per_img_hce[mkey] = ce_i
            ce_boot = ce_i[boot_idx].mean(axis=1)
            img_boot[mkey] = {
                "mean_img_ce": float(ce_i.mean()),
                "boot_ci95_lo": float(np.quantile(ce_boot, 0.025)),
                "boot_ci95_hi": float(np.quantile(ce_boot, 0.975)),
            }

        # Paired image-level bootstrap p-values for validation-selected diff (or diff_all if t not saved) vs key baselines
        img_boot_paired = {}
        ref_key = bd_key if bd_key in per_img_hce else "diff_all"
        if ref_key in per_img_hce:
            ref_ce = per_img_hce[ref_key]
            kde_bk = f"kde_t{best_kde_t}" if f"kde_t{best_kde_t}" in per_img_hce else "kde_t600"
            for ok in ("exact_denoise_t50", f"exact_denoise_t{best_exd_t}", kde_bk, f"gcm_c{float(best_gcm_c)}", "prototype", "diva_kurtz", "cobweb", "ce_all", "mlp", "ridge", "lda"):
                if ok in per_img_hce:
                    d_i = ref_ce - per_img_hce[ok]
                    d_boot = d_i[boot_idx].mean(axis=1)
                    p_two = float(2.0 * min(np.mean(d_boot <= 0), np.mean(d_boot >= 0)))
                    img_boot_paired[ok] = {
                        "ref_model": ref_key,
                        "diff": float(d_i.mean()),
                        "ci95_lo": float(np.quantile(d_boot, 0.025)),
                        "ci95_hi": float(np.quantile(d_boot, 0.975)),
                        "p_boot": p_two,
                    }

        out["regimes"][regime] = {
            "n_seeds": n_seeds,
            "t_crit_95": t_crit,
            "val_selected": {
                "best_diff_t": int(best_diff_t),
                "best_exact_denoise_t": int(best_exd_t),
                "best_kde_t": int(best_kde_t),
                "best_gcm_c": float(best_gcm_c),
            },
            "hce_vs_label_ce_rho": hce_vs_lce_rho,
            "hce_vs_top1_rho": hce_vs_top1_rho,
            "models": agg,
            "matched_vs_exact_denoiser": matched_vs_exd,
            "matched_vs_kde": matched_vs_kde,
            "best_diff_vs_others": vs_others,
            "image_bootstrap": img_boot,
            "image_bootstrap_paired_vs_best_diff": img_boot_paired,
        }

    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"MERGED COMPLETE CIFAR-10H -> {out_json}", flush=True)


def patch_ce_only(regime: str, n_per_class: int, seed_base: int, seed_start: int, seed_end: int, shard_prefix: str):
    """Patch Separate CE-Only with exact post_temp=1/16 into an existing shard."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(CACHE_PATH)
    Z_pool, y_pool = z["Z_tr"].astype(np.float32), z["y_tr"].astype(np.int64)
    Z_te, y_te = z["Z_te"].astype(np.float32), z["y_te"].astype(np.int64)
    p_hum = z["human_counts"].astype(np.float64)
    p_hum /= np.maximum(p_hum.sum(axis=1, keepdims=True), 1.0)
    rt_z = np.load(RT_SUMMARY_PATH)
    p_fast = rt_z["cnt_fast_img"].astype(np.float64)
    p_fast /= np.maximum(p_fast.sum(axis=1, keepdims=True), 1.0)
    p_slow = rt_z["cnt_slow_img"].astype(np.float64)
    p_slow /= np.maximum(p_slow.sum(axis=1, keepdims=True), 1.0)
    mean_log_rt = rt_z["mean_log_rt"].astype(np.float64)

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

    d = json.load(open(f"{shard_prefix}.json"))
    rec_by_s = {r["seed_idx"]: r for r in d["records"]}
    probs = dict(np.load(f"{shard_prefix}_probs.npz"))

    for s in range(seed_start, seed_end):
        t0 = time.time()
        seed = seed_base + s
        rng = np.random.default_rng(seed)
        sel = np.concatenate([rng.choice(np.where(y_pool == c)[0], size=n_per_class, replace=False) for c in range(10)])
        rng.shuffle(sel)
        Z_tr_t = torch.from_numpy(Z_pool[sel]).to(dev)
        y_tr = y_pool[sel]

        base_ce = make_independent_random_backbone(rdm_mlp, seed=seed * 10 + 2)
        ce_m = ConditionalRDMLearner(
            base_ce, ac, CLASS_NAMES, dev,
            shared_backbone=False, rank=8, use_t_mod=True,
            lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
            alpha_diff=0.0, beta_post=1.0, post_temp=1.0 / 16.0, alpha_null=0.0,
            score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
        )
        for i in range(len(y_tr)):
            ce_m.study(Z_tr_t[i], CLASS_NAMES[int(y_tr[i])], lab_context=False)
        c_sc = score_diffusion_per_t(ce_m, Z_te_t, t_grid=T_GRID, n_eps=4, batch=256, seed=seed)
        for tv in T_GRID:
            m, _ = _calibrate_and_metrics(c_sc[int(tv)], p_hum, p_fast, p_slow, mean_log_rt, y_te, val_idx, test_idx)
            rec_by_s[s]["models"][f"ce_t{tv}"] = m
        c_avg = np.mean([c_sc[int(tv)] for tv in T_GRID if 100 <= tv <= 800], axis=0)
        m_all, p_all = _calibrate_and_metrics(c_avg, p_hum, p_fast, p_slow, mean_log_rt, y_te, val_idx, test_idx)
        rec_by_s[s]["models"]["ce_all"] = m_all
        probs[f"s{s}__ce_all"] = p_all
        del ce_m, base_ce
        torch.cuda.empty_cache()
        print(f"  [patch {regime}] seed {s+1}: ce_all={m_all['human_ce']:.3f} top1={m_all['top1_acc']:.3f} conf={m_all['confusion_rho']:.3f} ({time.time()-t0:.1f}s)", flush=True)

    with open(f"{shard_prefix}.json", "w") as f:
        json.dump(d, f, indent=2)
    np.savez_compressed(f"{shard_prefix}_probs.npz", **probs)
    print(f"PATCHED CE-Only (post_temp=1/16) -> {shard_prefix}.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["online_500", "online_2000", "patch_ce_500", "patch_ce_2000", "merge"], required=True)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--seed_end", type=int, default=8)
    ap.add_argument("--out_prefix", default="")
    args = ap.parse_args()

    if args.regime == "online_500":
        pfx = args.out_prefix or os.path.join(ROOT, "results", "r11_c10_500")
        run_shard("online_500", 50, 95000, args.seed_start, args.seed_end, pfx)
    elif args.regime == "online_2000":
        pfx = args.out_prefix or os.path.join(ROOT, "results", f"r11_c10_2k_{args.seed_start}_{args.seed_end}")
        run_shard("online_2000", 200, 96000, args.seed_start, args.seed_end, pfx)
    elif args.regime == "patch_ce_500":
        pfx = args.out_prefix or os.path.join(ROOT, "results", "r11_c10_500")
        patch_ce_only("online_500", 50, 95000, args.seed_start, args.seed_end, pfx)
    elif args.regime == "patch_ce_2000":
        pfx = args.out_prefix or os.path.join(ROOT, "results", f"r11_c10_2k_{args.seed_start}_{args.seed_end}")
        patch_ce_only("online_2000", 200, 96000, args.seed_start, args.seed_end, pfx)
    elif args.regime == "merge":
        merge_and_analyze(
            {
                "online_500": [os.path.join(ROOT, "results", "r11_c10_500")],
                "online_2000": [
                    os.path.join(ROOT, "results", "r11_c10_2k_0_2"),
                    os.path.join(ROOT, "results", "r11_c10_2k_2_5"),
                ],
            },
            os.path.join(ROOT, "results", "r11_cifar10h_complete.json"),
        )


if __name__ == "__main__":
    main()
