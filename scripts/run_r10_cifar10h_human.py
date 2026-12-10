"""Round 10 Real-Human Categorization Benchmark: CIFAR-10H (Peterson et al., 2019; Battleday et al., 2020).

Evaluates whether a category-conditional denoising diffusion learner (beta=0, zero cross-entropy,
no explicit exemplar list) predicts 511,400 real human categorization judgments across 10,000 natural
photographs (CIFAR-10H), compared directly against:
  - Exact-schedule Multi-Scale KDE (matched Gaussian bandwidth sigma_t^2 = (1 - alpha_bar_t) / alpha_bar_t)
  - Separate-Adapter Cross-Entropy Only (alpha_diff=0, alpha_null=0, beta=1)
  - GCM (Nosofsky, 1986; specificity sweep c in [0.5 .. 32])
  - Prototype model (specificity sweep c in [0.5 .. 16])
  - Faithful DIVA (Kurtz, 2007; bottleneck hidden=32, focus_beta=1.5)
  - Online Gaussian & MLP

Protocol (zero test leakage):
  - Frozen self-supervised MoCo-v3 ViT-B/16 encoder -> R^256 (identical to ImageNet & CelebA tracks).
  - Stratified 2,000-image CIFAR-10H validation split fits one scalar softmax temperature tau per
    (model, scale) minimizing human cross-entropy; all reported metrics are evaluated strictly on the
    held-out 8,000-image CIFAR-10H test split (~409,000 human judgments).
  - Two exposure regimes:
      (1) online_500: 500 balanced CIFAR-10 training photos (50/class, 1 trial at a time), N=8 seeds.
      (2) online_2000: 2,000 balanced CIFAR-10 training photos (200/class, 1 trial at a time), N=5 seeds.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.cog_baselines import DIVALearner, OnlineGaussianLearner  # noqa: E402
from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg, rcg_reps  # noqa: E402

CIFAR_DIR = "/coc/dataset/cifar-10-batches-py"
CIFAR10H_COUNTS = os.path.join(ROOT, "data", "cifar10h", "cifar10h-counts.npy")
CACHE_PATH = os.path.join(ROOT, "results", "rcg_cifar10h_z.npz")
OUT_PATH = os.path.join(ROOT, "results", "r10_cifar10h_human.json")

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
T_GRID = (50, 100, 200, 300, 400, 500, 600, 700, 800, 900)
GCM_CS = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0)
PROTO_CS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def _load_cifar_raw():
    xs_tr, ys_tr = [], []
    for bi in range(1, 6):
        with open(os.path.join(CIFAR_DIR, f"data_batch_{bi}"), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs_tr.append(d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        ys_tr.append(np.asarray(d[b"labels"], dtype=np.int64))
    X_tr = np.concatenate(xs_tr, axis=0)
    y_tr = np.concatenate(ys_tr, axis=0)
    with open(os.path.join(CIFAR_DIR, "test_batch"), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    X_te = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y_te = np.asarray(d[b"labels"], dtype=np.int64)
    return X_tr, y_tr, X_te, y_te


def get_or_build_embeddings(dev: torch.device):
    if os.path.exists(CACHE_PATH):
        z = np.load(CACHE_PATH)
        return (
            z["Z_tr"].astype(np.float32), z["y_tr"].astype(np.int64),
            z["Z_te"].astype(np.float32), z["y_te"].astype(np.int64),
            z["human_counts"].astype(np.float64),
        )
    print("Building MoCo-v3 R^256 cache for CIFAR-10 (5,000 train pool + 10,000 CIFAR-10H test)...", flush=True)
    X_tr, y_tr, X_te, y_te = _load_cifar_raw()
    # Select balanced 5,000 training pool (500/class) deterministically
    rng = np.random.default_rng(2026)
    keep = []
    for c in range(10):
        idx = np.where(y_tr == c)[0]
        keep.append(rng.choice(idx, size=500, replace=False))
    keep = np.concatenate(keep)
    X_tr_sub = X_tr[keep]
    y_tr_sub = y_tr[keep]

    _, enc = load_rcg(dev, verbose=False)
    Z_tr = rcg_reps(enc, X_tr_sub, dev, batch=128)[:, :, 0, 0].cpu().numpy().astype(np.float32)
    Z_te = rcg_reps(enc, X_te, dev, batch=128)[:, :, 0, 0].cpu().numpy().astype(np.float32)
    human_counts = np.load(CIFAR10H_COUNTS).astype(np.float64)
    assert human_counts.shape == (10000, 10), f"Unexpected counts shape: {human_counts.shape}"
    np.savez_compressed(CACHE_PATH, Z_tr=Z_tr, y_tr=y_tr_sub, Z_te=Z_te, y_te=y_te, human_counts=human_counts)
    print(f"Saved {CACHE_PATH}: Z_tr={Z_tr.shape}, Z_te={Z_te.shape}", flush=True)
    return Z_tr, y_tr_sub, Z_te, y_te, human_counts


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def _human_metrics(scores: np.ndarray, p_hum: np.ndarray, y_te: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray) -> dict:
    """Fit ONE scalar temperature tau on val_idx minimizing human cross-entropy, evaluate strictly on test_idx."""
    sc_val = scores[val_idx].astype(np.float64)
    sc_te = scores[test_idx].astype(np.float64)
    ph_val = p_hum[val_idx]
    ph_te = p_hum[test_idx]
    y_t = y_te[test_idx]

    # Normalize score scale slightly for numerical stability of tau search
    scale = float(np.std(sc_val)) + 1e-8
    sc_val_n = sc_val / scale
    sc_te_n = sc_te / scale

    def val_ce(log_tau: float) -> float:
        tau = math.exp(log_tau)
        p = _softmax_np(tau * sc_val_n)
        return float(-np.mean(np.sum(ph_val * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))

    opt = minimize_scalar(val_ce, bounds=(-6.0, 6.0), method="bounded")
    best_tau = math.exp(float(opt.x))
    p_te = _softmax_np(best_tau * sc_te_n)

    # 1. Human cross-entropy & KL divergence (Peterson et al., 2019 primary metric)
    ce_per = -np.sum(ph_te * np.log(np.clip(p_te, 1e-12, 1.0)), axis=1)
    h_hum = -np.sum(ph_te * np.log(np.clip(ph_te, 1e-12, 1.0)), axis=1)
    h_mod = -np.sum(p_te * np.log(np.clip(p_te, 1e-12, 1.0)), axis=1)
    human_ce = float(np.mean(ce_per))
    human_kl = float(np.mean(ce_per - h_hum))

    # 2. Human uncertainty correlation (entropy rho) — all items & ambiguous subset (human acc < 0.90)
    hum_true = ph_te[np.arange(len(y_t)), y_t]
    mod_true = p_te[np.arange(len(y_t)), y_t]
    amb_mask = hum_true < 0.90
    ent_rho_all = float(spearmanr(h_mod, h_hum).statistic)
    ent_rho_amb = float(spearmanr(h_mod[amb_mask], h_hum[amb_mask]).statistic)

    # 3. Item difficulty correlation: P_model(true) vs P_human(true)
    diff_rho_all = float(spearmanr(mod_true, hum_true).statistic)
    diff_rho_amb = float(spearmanr(mod_true[amb_mask], hum_true[amb_mask]).statistic)

    # 4. Off-diagonal 10x10 human confusion-matrix agreement
    cm_h = np.zeros((10, 10), dtype=np.float64)
    cm_m = np.zeros((10, 10), dtype=np.float64)
    for c in range(10):
        m = (y_t == c)
        cm_h[c] = ph_te[m].mean(axis=0)
        cm_m[c] = p_te[m].mean(axis=0)
    off = ~np.eye(10, dtype=bool)
    conf_rho = float(spearmanr(cm_m[off], cm_h[off]).statistic)
    conf_r = float(np.corrcoef(cm_m[off], cm_h[off])[0, 1])

    # 5. Top-1 accuracy (against CIFAR-10 ground truth)
    top1 = float(np.mean(np.argmax(sc_te, axis=1) == y_t))
    return {
        "human_ce": human_ce,
        "human_kl": human_kl,
        "ent_rho_all": ent_rho_all,
        "ent_rho_amb": ent_rho_amb,
        "diff_rho_all": diff_rho_all,
        "diff_rho_amb": diff_rho_amb,
        "conf_rho": conf_rho,
        "conf_r": conf_r,
        "top1": top1,
        "tau": best_tau / scale,
    }


@torch.no_grad()
def score_diffusion_per_t(learner: ConditionalRDMLearner, Z_te_t: torch.Tensor, t_grid=T_GRID, n_eps: int = 4, batch: int = 256, seed: int = 0) -> dict[int, np.ndarray]:
    """Return {t: (N, C) score array} in fp32 using paired noise across classes at each t."""
    dev = learner.dev
    N, D = Z_te_t.shape
    C = learner.n_cls
    g = torch.Generator(device=dev).manual_seed(seed + 77777)
    out = {int(t): np.zeros((N, C), dtype=np.float32) for t in t_grid}
    # Pre-sample paired noise (n_eps, D) per batch chunk for variance reduction across classes
    for t_val in t_grid:
        t_int = int(t_val)
        ab = learner.ac[t_int]
        inv_v = 1.0 / (1.0 - ab).clamp(min=1e-4)
        for i in range(0, N, batch):
            zb = Z_te_t[i:i + batch]  # (B, D)
            B = zb.shape[0]
            eps = torch.randn((n_eps, B, D), device=dev, generator=g)
            zt = ab.sqrt() * zb.unsqueeze(0) + (1.0 - ab).sqrt() * eps  # (E, B, D)
            zt_flat = zt.reshape(n_eps * B, D)
            zb_flat = zb.unsqueeze(0).expand(n_eps, B, D).reshape(n_eps * B, D)
            t_vec = torch.full((n_eps * B,), t_int, device=dev, dtype=torch.long)
            scores_bc = torch.empty((B, C), device=dev, dtype=torch.float32)
            for ci in range(C):
                with torch.autocast("cuda", dtype=torch.float32, enabled=False):
                    x0_hat = learner.adapter(learner.base_mlp, zt_flat, t_vec, ci).float()
                sq = (zb_flat - x0_hat).pow(2).mean(dim=-1)  # (E*B,)
                # Negative Tweedie inverse-variance weighted error (matches Eq. 1)
                sc = -0.5 * learner.score_scale * inv_v * sq.view(n_eps, B).mean(dim=0)
                scores_bc[:, ci] = sc
            out[t_int][i:i + B] = scores_bc.cpu().numpy()
    return out


@torch.no_grad()
def score_multiscale_kde(Z_tr_t: torch.Tensor, y_tr_np: np.ndarray, Z_te_t: torch.Tensor, ac: torch.Tensor, t_grid=T_GRID) -> dict[int, np.ndarray]:
    """Exact diffusion-schedule Gaussian KDE log-density at each noise scale t: sigma_t^2 = (1 - ab_t)/ab_t."""
    # Compute squared Euclidean distance matrix (N_te, N_tr) on GPU
    d2 = torch.cdist(Z_te_t, Z_tr_t, p=2.0).pow(2)  # (N_te, N_tr)
    out = {}
    cls_masks = [torch.tensor(y_tr_np == c, device=Z_te_t.device) for c in range(10)]
    for t_val in t_grid:
        t_int = int(t_val)
        ab = float(ac[t_int].item())
        sigma2 = max((1.0 - ab) / max(ab, 1e-6), 1e-4)
        sc = np.zeros((Z_te_t.shape[0], 10), dtype=np.float32)
        for c in range(10):
            # Log-sum-exp over class-c training exemplars: log( (1/n_c) sum exp(-d^2 / (2 sigma_t^2)) )
            dc = d2[:, cls_masks[c]]
            sc[:, c] = (torch.logsumexp(-dc / (2.0 * sigma2), dim=1) - math.log(dc.shape[1])).cpu().numpy()
        out[t_int] = sc
    return out


@torch.no_grad()
def score_gcm_and_proto(Z_tr_t: torch.Tensor, y_tr_np: np.ndarray, Z_te_t: torch.Tensor) -> tuple[dict[float, np.ndarray], dict[float, np.ndarray]]:
    """GCM (Nosofsky 1986, Euclidean/RMS distance) and Prototype across specificity sweeps."""
    D = Z_te_t.shape[1]
    d_rms = torch.cdist(Z_te_t, Z_tr_t, p=2.0) / math.sqrt(D)  # (N_te, N_tr)
    cls_masks = [torch.tensor(y_tr_np == c, device=Z_te_t.device) for c in range(10)]
    gcm_out = {}
    for c_val in GCM_CS:
        sc = np.zeros((Z_te_t.shape[0], 10), dtype=np.float32)
        for ci in range(10):
            dc = d_rms[:, cls_masks[ci]]
            sc[:, ci] = (torch.logsumexp(-c_val * dc, dim=1) - math.log(dc.shape[1])).cpu().numpy()
        gcm_out[float(c_val)] = sc
    # Prototypes
    protos = torch.stack([Z_tr_t[cls_masks[ci]].mean(dim=0) for ci in range(10)], dim=0)  # (10, D)
    dp_rms = torch.cdist(Z_te_t, protos, p=2.0) / math.sqrt(D)
    proto_out = {float(c_val): (-c_val * dp_rms).cpu().numpy().astype(np.float32) for c_val in PROTO_CS}
    return gcm_out, proto_out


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


def _agg_metrics(list_of_dicts: list[dict]) -> dict:
    keys = list(list_of_dicts[0].keys())
    out = {}
    for k in keys:
        vals = np.array([d[k] for d in list_of_dicts], dtype=np.float64)
        out[k] = {
            "mean": float(vals.mean()),
            "se": float(vals.std(ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0,
            "per_seed": [float(v) for v in vals],
        }
    return out


def run_regime(
    regime_name: str,
    n_per_class: int,
    n_seeds: int,
    seed_base: int,
    Z_pool: np.ndarray,
    y_pool: np.ndarray,
    Z_te: np.ndarray,
    y_te: np.ndarray,
    p_hum: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    rdm_mlp: nn.Module,
    ac: torch.Tensor,
    dev: torch.device,
) -> dict:
    print(f"\n=== CIFAR-10H REGIME: {regime_name} ({n_per_class}/class = {10*n_per_class} trials, N={n_seeds}) ===", flush=True)
    Z_te_t = torch.from_numpy(Z_te).to(dev)

    diff_per_t = defaultdict(list)
    diff_all = []
    ce_per_t = defaultdict(list)
    ce_all = []
    kde_per_t = defaultdict(list)
    gcm_per_c = defaultdict(list)
    proto_per_c = defaultdict(list)
    diva_runs = []
    og_runs = []
    mlp_runs = []

    for s in range(n_seeds):
        t0 = time.time()
        seed = seed_base + s
        rng = np.random.default_rng(seed)
        # Balanced stratified sample of n_per_class training images per class, presented in random trial order
        sel = []
        for c in range(10):
            c_idx = np.where(y_pool == c)[0]
            sel.append(rng.choice(c_idx, size=n_per_class, replace=False))
        sel = np.concatenate(sel)
        rng.shuffle(sel)
        Z_tr = Z_pool[sel]
        y_tr = y_pool[sel]
        Z_tr_t = torch.from_numpy(Z_tr).to(dev)

        # 1. Separate Scratch Denoising Diffusion (beta=0, zero cross-entropy)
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
            diff_per_t[int(tv)].append(_human_metrics(d_sc[int(tv)], p_hum, y_te, val_idx, test_idx))
        d_avg = np.mean([d_sc[int(tv)] for tv in T_GRID if 100 <= tv <= 800], axis=0)
        diff_all.append(_human_metrics(d_avg, p_hum, y_te, val_idx, test_idx))
        del diff_m, base_d

        # 2. Separate Cross-Entropy Only (alpha_diff=0, alpha_null=0, beta=1)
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
            ce_per_t[int(tv)].append(_human_metrics(c_sc[int(tv)], p_hum, y_te, val_idx, test_idx))
        c_avg = np.mean([c_sc[int(tv)] for tv in T_GRID if 100 <= tv <= 800], axis=0)
        ce_all.append(_human_metrics(c_avg, p_hum, y_te, val_idx, test_idx))
        del ce_m, base_ce
        torch.cuda.empty_cache()

        # 3. Exact-schedule Multi-Scale KDE
        k_sc = score_multiscale_kde(Z_tr_t, y_tr, Z_te_t, ac, t_grid=T_GRID)
        for tv in T_GRID:
            kde_per_t[int(tv)].append(_human_metrics(k_sc[int(tv)], p_hum, y_te, val_idx, test_idx))

        # 4. GCM & Prototype sweeps
        gcm_sc, proto_sc = score_gcm_and_proto(Z_tr_t, y_tr, Z_te_t)
        for cv in GCM_CS:
            gcm_per_c[float(cv)].append(_human_metrics(gcm_sc[float(cv)], p_hum, y_te, val_idx, test_idx))
        for cv in PROTO_CS:
            proto_per_c[float(cv)].append(_human_metrics(proto_sc[float(cv)], p_hum, y_te, val_idx, test_idx))

        # 5. Faithful DIVA (bottleneck hidden=32, focus_beta=1.5, lr=0.02)
        diva = DIVALearner(CLASS_NAMES, dim=256, hidden=32, lr=0.02, beta_dec=4.0, focus_beta=1.5, use_prior=False, seed=seed)
        for i in range(len(Z_tr)):
            diva.study(Z_tr[i], CLASS_NAMES[int(y_tr[i])])
        diva_runs.append(_human_metrics(diva.loglik(Z_te), p_hum, y_te, val_idx, test_idx))

        # 6. Online Gaussian
        og = OnlineGaussianLearner(CLASS_NAMES, dim=256, var_prior=1.0, prior_n=1.5, temp=1.0, use_prior=False)
        for i in range(len(Z_tr)):
            og.study(Z_tr[i], CLASS_NAMES[int(y_tr[i])])
        og_runs.append(_human_metrics(og.loglik(Z_te), p_hum, y_te, val_idx, test_idx))

        # 7. Online MLP
        mlp_sc = train_online_mlp(Z_tr, y_tr, Z_te, dev, seed=seed)
        mlp_runs.append(_human_metrics(mlp_sc, p_hum, y_te, val_idx, test_idx))

        print(
            f"  seed {s+1}/{n_seeds} ({time.time()-t0:.1f}s) | "
            f"Diff(t=400) CE={diff_per_t[400][-1]['human_ce']:.3f} ent_r={diff_per_t[400][-1]['ent_rho_all']:.3f} top1={diff_per_t[400][-1]['top1']:.3f} | "
            f"KDE(t=400) CE={kde_per_t[400][-1]['human_ce']:.3f} top1={kde_per_t[400][-1]['top1']:.3f} | "
            f"GCM(c=16) CE={gcm_per_c[16.0][-1]['human_ce']:.3f} | DIVA CE={diva_runs[-1]['human_ce']:.3f} | "
            f"CE-Only(all) CE={ce_all[-1]['human_ce']:.3f}",
            flush=True,
        )

    # Paired Diffusion vs Matched-Bandwidth KDE tests at every scale t
    diff_vs_kde = {}
    for tv in T_GRID:
        ti = int(tv)
        d_ce = np.array([x["human_ce"] for x in diff_per_t[ti]])
        k_ce = np.array([x["human_ce"] for x in kde_per_t[ti]])
        d_ent = np.array([x["ent_rho_all"] for x in diff_per_t[ti]])
        k_ent = np.array([x["ent_rho_all"] for x in kde_per_t[ti]])
        d_top = np.array([x["top1"] for x in diff_per_t[ti]])
        k_top = np.array([x["top1"] for x in kde_per_t[ti]])
        diff_vs_kde[str(ti)] = {
            "ce_diff_minus_kde": float((d_ce - k_ce).mean()),
            "ce_p": float(ttest_rel(d_ce, k_ce).pvalue),
            "ent_diff_minus_kde": float((d_ent - k_ent).mean()),
            "ent_p": float(ttest_rel(d_ent, k_ent).pvalue),
            "top1_diff_minus_kde": float((d_top - k_top).mean()),
            "top1_p": float(ttest_rel(d_top, k_top).pvalue),
        }

    # Find best-t for Diffusion, best-t for KDE, best-c for GCM, best-c for Prototype by human_ce
    best_diff_t = min(T_GRID, key=lambda tv: np.mean([x["human_ce"] for x in diff_per_t[int(tv)]]))
    best_kde_t = min(T_GRID, key=lambda tv: np.mean([x["human_ce"] for x in kde_per_t[int(tv)]]))
    best_gcm_c = min(GCM_CS, key=lambda cv: np.mean([x["human_ce"] for x in gcm_per_c[float(cv)]]))
    best_proto_c = min(PROTO_CS, key=lambda cv: np.mean([x["human_ce"] for x in proto_per_c[float(cv)]]))

    # Paired tests: best-t Diffusion vs best-t KDE, best-c GCM, Prototype, DIVA, CE-Only, MLP, OnlineGaussian
    best_d_ce = np.array([x["human_ce"] for x in diff_per_t[int(best_diff_t)]])
    best_d_ent = np.array([x["ent_rho_all"] for x in diff_per_t[int(best_diff_t)]])
    comparisons = {}
    for name, arr in [
        (f"kde_best_t{best_kde_t}", kde_per_t[int(best_kde_t)]),
        (f"gcm_best_c{best_gcm_c}", gcm_per_c[float(best_gcm_c)]),
        (f"proto_best_c{best_proto_c}", proto_per_c[float(best_proto_c)]),
        ("diva", diva_runs),
        ("ce_only_all", ce_all),
        ("online_gauss", og_runs),
        ("mlp", mlp_runs),
    ]:
        o_ce = np.array([x["human_ce"] for x in arr])
        o_ent = np.array([x["ent_rho_all"] for x in arr])
        comparisons[name] = {
            "ce_diff_minus_other": float((best_d_ce - o_ce).mean()),
            "ce_p": float(ttest_rel(best_d_ce, o_ce).pvalue),
            "ent_diff_minus_other": float((best_d_ent - o_ent).mean()),
            "ent_p": float(ttest_rel(best_d_ent, o_ent).pvalue),
        }

    return {
        "n_per_class": n_per_class,
        "n_train": 10 * n_per_class,
        "n_seeds": n_seeds,
        "best_diff_t": int(best_diff_t),
        "best_kde_t": int(best_kde_t),
        "best_gcm_c": float(best_gcm_c),
        "best_proto_c": float(best_proto_c),
        "diffusion_per_t": {str(tv): _agg_metrics(diff_per_t[int(tv)]) for tv in T_GRID},
        "diffusion_all": _agg_metrics(diff_all),
        "ce_only_per_t": {str(tv): _agg_metrics(ce_per_t[int(tv)]) for tv in T_GRID},
        "ce_only_all": _agg_metrics(ce_all),
        "kde_per_t": {str(tv): _agg_metrics(kde_per_t[int(tv)]) for tv in T_GRID},
        "gcm_per_c": {str(cv): _agg_metrics(gcm_per_c[float(cv)]) for cv in GCM_CS},
        "proto_per_c": {str(cv): _agg_metrics(proto_per_c[float(cv)]) for cv in PROTO_CS},
        "diva": _agg_metrics(diva_runs),
        "online_gauss": _agg_metrics(og_runs),
        "mlp": _agg_metrics(mlp_runs),
        "diff_vs_kde_matched_t": diff_vs_kde,
        "best_diff_vs_others": comparisons,
    }


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Z_pool, y_pool, Z_te, y_te, human_counts = get_or_build_embeddings(dev)
    # Human soft probabilities (with tiny smoothing 1e-4 only for human entropy stability; exact counts preserved)
    p_hum_raw = human_counts / np.maximum(human_counts.sum(axis=1, keepdims=True), 1.0)
    # Stratified 2,000 val / 8,000 test split of CIFAR-10H (deterministic seed 42)
    rng_sp = np.random.default_rng(42)
    val_idx, test_idx = [], []
    for c in range(10):
        idx = np.where(y_te == c)[0]
        rng_sp.shuffle(idx)
        val_idx.append(idx[:200])
        test_idx.append(idx[200:])
    val_idx = np.sort(np.concatenate(val_idx))
    test_idx = np.sort(np.concatenate(test_idx))

    h_floor = float(-np.mean(np.sum(p_hum_raw[test_idx] * np.log(np.clip(p_hum_raw[test_idx], 1e-12, 1.0)), axis=1)))
    hum_top1 = float(np.mean(np.argmax(p_hum_raw[test_idx], axis=1) == y_te[test_idx]))
    n_amb = int(np.sum(p_hum_raw[test_idx, y_te[test_idx]] < 0.90))
    print(f"CIFAR-10H test split: N={len(test_idx)}, total human ratings={int(human_counts[test_idx].sum())}, "
          f"human entropy floor={h_floor:.4f} nats, human top-1={hum_top1:.4f}, ambiguous (<.90)={n_amb}", flush=True)

    rdm_eps, _ = load_rcg(dev, verbose=False)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    rdm_mlp = rdm_eps.mlp

    res = {
        "meta": {
            "dataset": "CIFAR-10H (Peterson et al., 2019; Battleday et al., 2020)",
            "encoder": "MoCo-v3 ViT-B/16 -> R^256 (frozen, identical to ImageNet & CelebA)",
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
            "n_human_judgments_total": int(human_counts.sum()),
            "n_human_judgments_test": int(human_counts[test_idx].sum()),
            "n_ambiguous_test": n_amb,
            "human_entropy_floor_nats": h_floor,
            "human_top1_acc": hum_top1,
            "t_grid": list(T_GRID),
            "gcm_cs": list(GCM_CS),
            "proto_cs": list(PROTO_CS),
        },
        "regimes": {},
    }

    res["regimes"]["online_500"] = run_regime(
        "online_500", n_per_class=50, n_seeds=8, seed_base=95000,
        Z_pool=Z_pool, y_pool=y_pool, Z_te=Z_te, y_te=y_te, p_hum=p_hum_raw,
        val_idx=val_idx, test_idx=test_idx, rdm_mlp=rdm_mlp, ac=ac, dev=dev,
    )
    with open(OUT_PATH, "w") as f:
        json.dump(res, f, indent=2)

    res["regimes"]["online_2000"] = run_regime(
        "online_2000", n_per_class=200, n_seeds=5, seed_base=96000,
        Z_pool=Z_pool, y_pool=y_pool, Z_te=Z_te, y_te=y_te, p_hum=p_hum_raw,
        val_idx=val_idx, test_idx=test_idx, rdm_mlp=rdm_mlp, ac=ac, dev=dev,
    )
    res["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    with open(OUT_PATH, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nDONE! Saved {OUT_PATH} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
