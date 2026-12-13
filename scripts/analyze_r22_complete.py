"""Round 22 Complete Analysis, RT Robustness Suite (Same-45k, Human-Unc., Low-Level),
Classic Per-Class Density Fusion Controls, Fixed Grid-Edge Audit, & Photo Case Studies.

Reads all saved score/meta caches from r16–r21 + results/cifar10_disjoint45k_moco_z.npy
+ /coc/dataset/cifar-10-batches-py/test_batch + data/cifar10h/cifar10h_rt_clean.npz.

Writes:
  - results/r22_c10_500_complete.json
  - results/r22_c10_2000_complete.json
  - results/r22_fig2_exact_paired_se.json
  - results/r22_case_studies.json
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import zlib

import numpy as np
from scipy.special import logsumexp
from scipy.stats import pearsonr, rankdata, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from scripts.analyze_r16_complete import (  # noqa: E402
    _apply_holm,
    _eval_sc,
    _fit_nonneg_mix,
    _mean_se,
    _paired_ci,
    _true_per_image_zscore,
)
from scripts.analyze_r17_complete import (  # noqa: E402
    MAE_MASKS,
    _item_bootstrap_diff_v2,
)
from scripts.analyze_r18_complete import (  # noqa: E402
    _eval_sc_labelfit,
    _fit_nonmodal_only_test,
    _fit_nonneg_mix_targets,
)
from scripts.analyze_r19_complete import _jsd_rows, _val_ce_of_mix  # noqa: E402
from scripts.analyze_r20_complete import (  # noqa: E402
    _item_boot_partial_rho,
    _item_boot_partial_rho_diff,
    _p_margin,
    _raw_margin,
    _raw_max,
)
from scripts.analyze_r21_complete import (  # noqa: E402
    _compute_seed_perclass_gauss,
    _compute_static_familiarity_baselines,
    _two_way_boot_ce_diff,
    _two_way_boot_partial_rho,
)
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    CACHE_PATH,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
)
from scripts.run_r14_cifar10h_mechanisms import ALL_T_SUBSET, T_CURVE, _val_zscore  # noqa: E402
from scripts.run_r15_multiscale_audit import _partial_spearman  # noqa: E402

CIFAR_TEST_BATCH = "/coc/dataset/cifar-10-batches-py/test_batch"
CIFAR_CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def _compute_same45k_familiarity(Z_te_all: np.ndarray) -> dict[str, np.ndarray]:
    """Compute 1-NN, 10-NN, and shrunk Gaussian Mahalanobis on the IDENTICAL 45k CIFAR embeddings."""
    cif45k_path = os.path.join(ROOT, "results", "cifar10_disjoint45k_moco_z.npy")
    Z_45k = np.load(cif45k_path).astype(np.float32)  # (45000, 256)
    Z_te_f32 = Z_te_all.astype(np.float32)
    N_te = len(Z_te_f32)
    sq_45k = np.sum(Z_45k ** 2, axis=1)[None, :]  # (1, 45000)

    # Track top-10 smallest squared distances per test image across chunks of 45k
    top10_d2 = np.full((N_te, 10), np.inf, dtype=np.float32)
    for j in range(0, len(Z_45k), 5000):
        zb_ref = Z_45k[j:j + 5000]
        sq_ref = sq_45k[:, j:j + 5000]
        for i in range(0, N_te, 1000):
            zb = Z_te_f32[i:i + 1000]
            d2 = np.sum(zb ** 2, axis=1, keepdims=True) + sq_ref - 2.0 * (zb @ zb_ref.T)
            d2 = np.maximum(d2, 0.0)
            # Keep smallest 10 from this chunk and merge with running top10
            part = np.partition(d2, 10, axis=1)[:, :10]
            merged = np.concatenate([top10_d2[i:i + 1000], part], axis=1)
            top10_d2[i:i + 1000] = np.partition(merged, 10, axis=1)[:, :10]

    top10_d = np.sqrt(np.maximum(np.sort(top10_d2, axis=1), 0.0)).astype(np.float64)
    nn1_cif45k = top10_d[:, 0]
    nn10_cif45k = top10_d.mean(axis=1)

    # Class-agnostic shrunk Gaussian on identical 45k embeddings (lam=0.10)
    Z64 = Z_45k.astype(np.float64)
    mu = Z64.mean(axis=0)
    Xc = Z64 - mu
    cov = (Xc.T @ Xc) / len(Z64)
    lam = 0.10
    cov_s = (1.0 - lam) * cov + lam * float(np.trace(cov) / cov.shape[0]) * np.eye(cov.shape[0])
    prec = np.linalg.inv(cov_s)
    diff = Z_te_all.astype(np.float64) - mu
    gauss_uncond_45k = np.sum((diff @ prec) * diff, axis=1)

    return {
        "nn1_cif45k": nn1_cif45k,
        "nn10_cif45k": nn10_cif45k,
        "gauss_uncond_45k": gauss_uncond_45k,
    }


def _compute_low_level_image_stats(y_te: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute low-level visual statistics directly from raw CIFAR-10 test batch; verify 100% label alignment."""
    with open(CIFAR_TEST_BATCH, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    raw_labels = np.array(batch[b"labels"], dtype=np.int64)
    assert np.array_equal(raw_labels, y_te), "CIFAR-10 test_batch labels do not match cached y_te!"
    imgs = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # (10000, 32, 32, 3) uint8
    N = len(imgs)

    zlib_sz = np.empty(N, dtype=np.float64)
    lum_mean = np.empty(N, dtype=np.float64)
    rms_contrast = np.empty(N, dtype=np.float64)
    grad_energy = np.empty(N, dtype=np.float64)
    colorfulness = np.empty(N, dtype=np.float64)

    for i in range(N):
        im = imgs[i]
        zlib_sz[i] = float(len(zlib.compress(im.tobytes())))
        imf = im.astype(np.float64)
        R, G, B = imf[:, :, 0], imf[:, :, 1], imf[:, :, 2]
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        lum_mean[i] = float(Y.mean())
        rms_contrast[i] = float(Y.std())
        gx = np.diff(Y, axis=1)
        gy = np.diff(Y, axis=0)
        grad_energy[i] = float(np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2).mean())
        rg = R - G
        yb = 0.5 * (R + G) - B
        colorfulness[i] = float(
            np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
        )

    stats = {
        "zlib_size": zlib_sz,
        "luminance": lum_mean,
        "rms_contrast": rms_contrast,
        "grad_energy": grad_energy,
        "colorfulness": colorfulness,
    }
    return stats, imgs


def _compute_classic_density_scores(
    Z_pool: np.ndarray,
    y_pool: np.ndarray,
    Z_te_all: np.ndarray,
    p_hum: np.ndarray,
    val_idx: np.ndarray,
    regime: str,
    seed_idx: int,
) -> dict[str, np.ndarray]:
    """Fit classic per-class density models (shrunk QDA, diagonal Gaussian, class-conditional kNN density)
    on the EXACT same 500/2,000 seed subsample as all other models."""
    n_per_class, seed_base = (50, 95000) if regime == "online_500" else (200, 96000)
    rng = np.random.default_rng(seed_base + seed_idx)
    sel = np.concatenate([rng.choice(np.where(y_pool == c)[0], size=n_per_class, replace=False) for c in range(10)])
    rng.shuffle(sel)
    Z_tr, y_tr = Z_pool[sel], y_pool[sel]
    D = Z_tr.shape[1]
    N_te = len(Z_te_all)

    # Precompute class means and empirical covariances
    mus = [Z_tr[y_tr == c].mean(axis=0) for c in range(10)]
    covs = []
    vars_diag = []
    for c in range(10):
        Xc = Z_tr[y_tr == c] - mus[c]
        covs.append((Xc.T @ Xc) / len(Xc))
        vars_diag.append(np.var(Xc, axis=0) + 1e-3)

    # 1. Diagonal Gaussian per-class log-density
    sc_diag = np.empty((N_te, 10), dtype=np.float64)
    for c in range(10):
        diff = Z_te_all - mus[c]
        sc_diag[:, c] = -0.5 * (np.sum((diff ** 2) / vars_diag[c], axis=1) + np.sum(np.log(vars_diag[c])))

    # 2. Full-covariance shrunk QDA (val-selected shrinkage lambda in {0.05, 0.1, 0.2, 0.4, 0.6, 0.8})
    best_qda = (1e9, None)
    for lam in (0.05, 0.10, 0.20, 0.40, 0.60, 0.80):
        sc_q = np.empty((N_te, 10), dtype=np.float64)
        for c in range(10):
            cov_c = covs[c]
            tr_c = float(np.trace(cov_c) / D)
            cs = (1.0 - lam) * cov_c + lam * tr_c * np.eye(D)
            sign, logdet = np.linalg.slogdet(cs)
            prec = np.linalg.inv(cs)
            diff = Z_te_all - mus[c]
            sc_q[:, c] = -0.5 * (np.sum((diff @ prec) * diff, axis=1) + logdet)
        vc, _, _ = _val_ce_of_mix([sc_q], p_hum, val_idx)
        if vc < best_qda[0]:
            best_qda = (vc, sc_q)

    # 3. Class-conditional kNN negative distance (-mean distance to k nearest class exemplars, val-selected k)
    d2_cls = []
    for c in range(10):
        Zc = Z_tr[y_tr == c]
        sq_c = np.sum(Zc ** 2, axis=1)[None, :]
        d2 = np.sum(Z_te_all ** 2, axis=1, keepdims=True) + sq_c - 2.0 * (Z_te_all @ Zc.T)
        d_sorted = np.sqrt(np.maximum(np.sort(d2, axis=1)[:, :15], 0.0))
        d2_cls.append(d_sorted)
    best_knn = (1e9, None)
    for k_nn in (1, 3, 5, 10):
        sc_k = np.column_stack([-d2_cls[c][:, :k_nn].mean(axis=1) for c in range(10)])
        vc, _, _ = _val_ce_of_mix([sc_k], p_hum, val_idx)
        if vc < best_knn[0]:
            best_knn = (vc, sc_k)

    return {
        "qda_shrunk_val": best_qda[1],
        "diag_gauss": sc_diag,
        "knn_dens_val": best_knn[1],
    }


def _audit_grid_edges(hyper_audit_500: dict, hyper_audit_2000: dict) -> dict:
    """Fix ALL G1-G4 audit bugs: true grids, float conversion for string wd, and ALL C1 stand-val + GenInit rows."""
    def _pool(k):
        return hyper_audit_500[k] + hyper_audit_2000[k]

    def _edge_float(vals, lo, hi, tol=1e-9):
        fs = [float(v) for v in vals]
        return {
            "n": len(fs),
            "lo_val": lo,
            "hi_val": hi,
            "at_lo": int(sum(abs(x - lo) <= tol * max(1.0, abs(lo)) for x in fs)),
            "at_hi": int(sum(abs(x - hi) <= tol * max(1.0, abs(hi)) for x in fs)),
        }

    def _c1_edges(key, lo_lr=3e-4, hi_lr=1e-3, lo_wd=1e-5, hi_wd=1e-2, lo_p=8, hi_p=64):
        cfgs = _pool(key)
        cfgs_500 = hyper_audit_500[key]
        cfgs_2k = hyper_audit_2000[key]
        return {
            "n": len(cfgs),
            "lr": _edge_float([c["lr"] for c in cfgs], lo_lr, hi_lr),
            "wd": _edge_float([c["wd"] for c in cfgs], lo_wd, hi_wd),
            "passes": _edge_float([c["pass"] for c in cfgs], lo_p, hi_p),
            "at_500_corners": {
                "lr_lo": int(sum(abs(float(c["lr"]) - lo_lr) < 1e-9 for c in cfgs_500)),
                "wd_hi": int(sum(abs(float(c["wd"]) - hi_wd) < 1e-9 for c in cfgs_500)),
                "passes_hi": int(sum(int(c["pass"]) == hi_p for c in cfgs_500)),
            },
            "at_2000_corners": {
                "lr_lo": int(sum(abs(float(c["lr"]) - lo_lr) < 1e-9 for c in cfgs_2k)),
                "wd_hi": int(sum(abs(float(c["wd"]) - hi_wd) < 1e-9 for c in cfgs_2k)),
                "passes_hi": int(sum(int(c["pass"]) == hi_p for c in cfgs_2k)),
            },
        }

    ddae_all = _pool("ddae_wide_rcg_cfg") + _pool("ddae_wide_bb2_cfg")
    lora_all = _pool("lorace_wide_rcg_cfg") + _pool("lorace_wide_bb2_cfg")

    return {
        "softmax_wd": _edge_float(_pool("selected_sm_wd"), 1e-4, 1.0),
        "mlp_wd": _edge_float(_pool("selected_mlp_wd"), 1e-4, 1.0),
        "lda_shrink": _edge_float(_pool("selected_lda_shrink"), 0.01, 0.6),  # G1 fixed: true top=0.6!
        "pca_k": _edge_float(_pool("selected_pca_k"), 4, 48),                # G3 fixed: true grid {4,8,16,32,48}!
        "ddae_wide": {
            "n": len(ddae_all),
            "wd": _edge_float([c["wd"] for c in ddae_all], 1e-3, 0.3),
            "pca_k": _edge_float([c["pca_k"] for c in ddae_all], 16, 128),
            "passes": _edge_float([c["pass"] for c in ddae_all], 8, 64),
        },
        "lorace_wide": {
            "n": len(lora_all),
            "wd": _edge_float([c["wd"] for c in lora_all], 1e-4, 0.3),
            "lr": _edge_float([c["lr"] for c in lora_all], 3e-4, 1e-3),
            "passes": _edge_float([c["pass"] for c in lora_all], 8, 64),
        },
        "c1_rcg_stand": _c1_edges("c1_rcg_stand_cfg"),
        "c1_rcg_fused": _c1_edges("c1_rcg_fused_cfg"),
        "c1_bb2_fused": _c1_edges("c1_bb2_fused_cfg"),
        "c1_cif45k_stand": _c1_edges("c1_cif45k_stand_cfg"),                 # G4 fixed!
        "c1_cif45k_fused": _c1_edges("c1_cif45k_fused_cfg"),
        "c1_rand_stand": _c1_edges("c1_rand_stand_cfg"),                     # G4 fixed!
        "c1_rand_fused": _c1_edges("c1_rand_fused_cfg"),
        "c1_geninit_rcg": _c1_edges("c1_geninit_rcg_cfg", lo_p=4, hi_p=32),  # G4 fixed (lo_wd=1e-5 counted)!
    }


def analyze_regime(
    regime: str,
    static_fam: dict,
    same45k_fam: dict,
    low_stats: dict,
    uncond_npz: dict,
    n_seeds: int = 5,
    extract_case_studies: bool = False,
):
    t0 = time.time()
    z = np.load(CACHE_PATH)
    Z_pool = z["Z_tr"].astype(np.float64)
    y_pool = z["y_tr"].astype(np.int64)
    Z_te_all = z["Z_te"].astype(np.float64)
    znorm_all = np.linalg.norm(Z_te_all, axis=1)
    y_te = z["y_te"].astype(np.int64)
    y_oh = np.eye(10, dtype=np.float64)[y_te]
    hc = z["human_counts"].astype(np.float64)
    p_hum = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)
    rt_npz = np.load(RT_CLEAN_PATH)
    mean_z_rt = rt_npz["mean_z_log_rt"].astype(np.float64)
    med_rt_ms = rt_npz["median_rt_ms"].astype(np.float64) if "median_rt_ms" in rt_npz.files else None

    tag_reg = "500" if regime == "online_500" else "2000"
    seed_records = []
    item_ce_accum: dict[str, list[np.ndarray]] = {}
    resid_accum: dict[str, list[np.ndarray]] = {}
    atyp_vec_accum: dict[str, list[np.ndarray]] = {}
    jsd_vec_accum: dict[str, list[np.ndarray]] = {}
    cov_eq_accum: list[np.ndarray] = []
    cov_eq_hum_accum: list[np.ndarray] = []
    cov_eq_same45k_accum: list[np.ndarray] = []
    cov_strict_accum: list[np.ndarray] = []
    cov_disagree_accum: list[np.ndarray] = []
    val_idx_ref, test_idx_ref = None, None

    # Accumulators for reproducible case studies (2,000 regime)
    cs_probs_mlp, cs_probs_hyb, cs_probs_proto, cs_probs_c1f = [], [], [], []

    for s in range(n_seeds):
        npz16 = np.load(os.path.join(ROOT, "results", f"r16_scores_{tag_reg}_s{s}.npz"))
        npz18 = np.load(os.path.join(ROOT, "results", f"r18_scores_{tag_reg}_s{s}.npz"))
        npz19 = np.load(os.path.join(ROOT, "results", f"r19_scores_{tag_reg}_s{s}.npz"))
        npz20r = np.load(os.path.join(ROOT, "results", f"r20_rand_scores_{tag_reg}_s{s}.npz"))
        npz20f = np.load(os.path.join(ROOT, "results", f"r20_fused_scores_{tag_reg}_s{s}.npz"))
        npz21c = np.load(os.path.join(ROOT, "results", f"r21_cif45k_scores_{tag_reg}_s{s}.npz"))
        meta16 = json.load(open(os.path.join(ROOT, "results", f"r16_meta_{tag_reg}_s{s}.json")))
        meta18 = json.load(open(os.path.join(ROOT, "results", f"r18_meta_{tag_reg}_s{s}.json")))
        meta19 = json.load(open(os.path.join(ROOT, "results", f"r19_meta_{tag_reg}_s{s}.json")))
        meta20r = json.load(open(os.path.join(ROOT, "results", f"r20_rand_meta_{tag_reg}_s{s}.json")))
        meta20f = json.load(open(os.path.join(ROOT, "results", f"r20_fused_meta_{tag_reg}_s{s}.json")))
        meta21c = json.load(open(os.path.join(ROOT, "results", f"r21_cif45k_meta_{tag_reg}_s{s}.json")))

        val_idx = npz16["val_idx"]
        test_idx = npz16["test_idx"]
        val_idx_ref, test_idx_ref = val_idx, test_idx
        y_t = y_te[test_idx]
        p_hum_te = p_hum[test_idx]
        rt_te = mean_z_rt[test_idx]
        zn_te = znorm_all[test_idx]

        def _get(k: str) -> np.ndarray:
            for d_arr in (npz21c, npz20f, npz20r, npz19, npz18, npz16):
                if k in d_arr.files:
                    return d_arr[k]
            raise KeyError(k)

        models_s: dict[str, dict] = {}
        probs_s: dict[str, np.ndarray] = {}
        weights_s: dict[str, list[float]] = {}

        def _rec(name: str, sc: np.ndarray, add_bias: bool = False):
            m, p_te = _eval_sc(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx, add_class_bias=add_bias)
            models_s[name] = {k: v for k, v in m.items() if not k.startswith("_")}
            probs_s[name] = p_te
            item_ce_accum.setdefault(name, []).append(m["_h_ce_vec"])

        def _rec_lf(name: str, sc: np.ndarray):
            m, p_te = _eval_sc_labelfit(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
            models_s[name] = {k: v for k, v in m.items() if not k.startswith("_")}
            probs_s[name] = p_te
            item_ce_accum.setdefault(name, []).append(m["_h_ce_vec"])

        # 1. Single controls + R19/R20/R21 controls
        single_keys = [
            "nn1", "prototype", "gcm_val", "lda_val", "lda_unlab_in1k", "lda_unlab_cifar",
            "ridge_val", "perclass_ae_p64", "pca_subspace_val",
            "softmax_p1_val_wd", "softmax_p64_wd1e4", "softmax_p64_val_wd",
            "mlp_p1_val_wd", "mlp_p64_wd1e4", "mlp_p64_val_wd", "mlp_ens_1", "mlp_ens_2",
            "vae_in1k_p64_elbo", "vae_in1k_p64_recon",
            "ddae_rcg_lin_h", "ddae_rcg_lin_zh", "ddae_rcg_mlp_val",
            "lora_ce_rcg_t0", "lora_ce_rcg_t100",
            "ddae_bb2_lin_h", "ddae_bb2_lin_zh", "ddae_bb2_mlp_val",
            "lora_ce_bb2_t0", "lora_ce_bb2_t100",
            "c1_rcg_val", "c1_rcg_lr3e4", "c1_geninit_rcg_val",
            "ddae_wide_rcg_mlp", "lorace_wide_rcg",
            "c1_bb2_val", "c1_bb2_lr3e4", "c1_geninit_bb2_val",
            "ddae_wide_bb2_mlp", "lorace_wide_bb2",
            "c1_rand_val", "c1_rand_fused", "c1_rand_lr3e4", "c1_rand_lr3e4_fused",
            "c1_rcg_fused", "c1_rcg_lr3e4_fused", "c1_bb2_fused", "c1_bb2_lr3e4_fused",
            "c1_cif45k_val", "c1_cif45k_fused", "c1_cif45k_lr3e4", "c1_cif45k_lr3e4_fused",
        ]
        for ck in single_keys:
            _rec(ck, _get(ck))

        # 1B. Classic per-class density models (QDA, Diagonal Gaussian, Class-Conditional kNN density)
        classic_dens = _compute_classic_density_scores(Z_pool, y_pool, Z_te_all, p_hum, val_idx, regime, s)
        for dk, dsc in classic_dens.items():
            _rec(dk, dsc)

        # 2. Diffusion denoisers
        sel_val_t = {}
        for dtag, pref in [
            ("exact", "exact"), ("rand_p64", "rand_p64"),
            ("rcg_p64", "rcg_p64"), ("bb2_p64", "bb2_p64"),
            ("diff_cif45k_p64", "diff_cif45k_p64"),
            ("rcg_p1", "rcg_p1"), ("bb2_p1", "bb2_p1"),
        ]:
            sc_by_t = {tv: _get(f"{pref}_t{tv}") for tv in T_CURVE}
            best_tv, best_vce = None, 1e9
            for tv in T_CURVE:
                m_tv, _, _ = _calibrate_and_metrics(sc_by_t[tv], p_hum, mean_z_rt, y_te, val_idx, test_idx)
                if tv in (100, 600):
                    _rec(f"{dtag}_t{tv}", sc_by_t[tv])
                if m_tv["val_human_ce"] < best_vce:
                    best_vce, best_tv = m_tv["val_human_ce"], tv
            sel_val_t[dtag] = int(best_tv)
            _rec(f"{dtag}_val_t", sc_by_t[best_tv])

            true_rowz = np.mean([_true_per_image_zscore(sc_by_t[tv]) for tv in ALL_T_SUBSET], axis=0)
            two_eq = 0.5 * (_val_zscore(sc_by_t[100], val_idx) + _val_zscore(sc_by_t[600], val_idx))
            two_fit, w_two = _fit_nonneg_mix([sc_by_t[100], sc_by_t[600]], p_hum, val_idx)
            vw_fit, w_all = _fit_nonneg_mix([sc_by_t[tv] for tv in ALL_T_SUBSET], p_hum, val_idx)
            _rec(f"{dtag}_true_rowz", true_rowz)
            _rec(f"{dtag}_2sc_eq", two_eq)
            _rec(f"{dtag}_2sc_fit", two_fit)
            _rec(f"{dtag}_vw", vw_fit)
            weights_s[f"{dtag}_all8"] = w_all
            weights_s[f"{dtag}_2sc"] = w_two
            if dtag in ("exact", "rand_p64", "rcg_p64", "bb2_p64", "diff_cif45k_p64"):
                _rec(f"{dtag}_val_t_bias", sc_by_t[best_tv], add_bias=True)
                vw_b, _ = _fit_nonneg_mix([sc_by_t[tv] for tv in ALL_T_SUBSET], p_hum, val_idx, add_class_bias=True)
                _rec(f"{dtag}_vw_bias", vw_b)

        # 3. Feature-Dropout DAEs
        sel_val_m, dae_best_sc = {}, {}
        for mtag in ("dae_in1k_p64", "dae_cif45k_p64"):
            sc_by_m = {mv: _get(f"{mtag}_m{mv}") for mv in MAE_MASKS}
            best_mv, best_vce = None, 1e9
            for mv in MAE_MASKS:
                m_mv, _, _ = _calibrate_and_metrics(sc_by_m[mv], p_hum, mean_z_rt, y_te, val_idx, test_idx)
                _rec(f"{mtag}_m{mv}", sc_by_m[mv])
                if m_mv["val_human_ce"] < best_vce:
                    best_vce, best_mv = m_mv["val_human_ce"], mv
            sel_val_m[mtag] = int(best_mv)
            dae_best_sc[mtag] = sc_by_m[best_mv]
            _rec(f"{mtag}_val_m", sc_by_m[best_mv])
            vw_m, w_m = _fit_nonneg_mix([sc_by_m[mv] for mv in MAE_MASKS], p_hum, val_idx)
            _rec(f"{mtag}_vw", vw_m)
            weights_s[f"{mtag}_all6"] = w_m

        # 4. Val-Selected Single-Scale Fusion
        mlp_sc = _get("mlp_p64_val_wd")
        mlp_fw_sc = _get("mlp_p64_wd1e4")
        sm_sc = _get("softmax_p64_val_wd")
        lda_sc = _get("lda_val")

        best_fuse_rcg = (1e9, None, None, None)
        best_fuse_bb2 = (1e9, None, None, None)
        for tv in ALL_T_SUBSET:
            vc, cb, ww = _val_ce_of_mix([mlp_sc, _get(f"rcg_p64_t{tv}")], p_hum, val_idx)
            if vc < best_fuse_rcg[0]:
                best_fuse_rcg = (vc, int(tv), cb, ww)
            vcb, cbb, wwb = _val_ce_of_mix([mlp_sc, _get(f"bb2_p64_t{tv}")], p_hum, val_idx)
            if vcb < best_fuse_bb2[0]:
                best_fuse_bb2 = (vcb, int(tv), cbb, wwb)
        sel_fuse_t = {"rcg_hum": best_fuse_rcg[1], "bb2_hum": best_fuse_bb2[1]}
        _rec("ens_mlp_rcg_valt", best_fuse_rcg[2])
        weights_s["ens_mlp_rcg_valt"] = best_fuse_rcg[3]
        _rec("ens_mlp_bb2_valt", best_fuse_bb2[2])
        weights_s["ens_mlp_bb2_valt"] = best_fuse_bb2[3]

        # 5. Matched Ensembles (4-Backbone C1 Ablation + Classic Per-Class Density Controls + 3-Weight Audit)
        c1_std = _get("c1_rcg_val")
        c1_fus = _get("c1_rcg_fused")
        ens_specs = {
            "ens_mlp3": [mlp_sc, _get("mlp_ens_1"), _get("mlp_ens_2")],
            "ens_lda_mlp": [lda_sc, mlp_sc],
            "ens_all8_discrim": [
                mlp_sc, lda_sc, _get("ddae_wide_rcg_mlp"), _get("ddae_rcg_lin_zh"),
                _get("lorace_wide_rcg"), _get("lora_ce_rcg_t100"), _get("mlp_ens_1"), _get("mlp_ens_2"),
            ],
            "ens_all_nondiff": [
                lda_sc, _get("gcm_val"), _get("nn1"), _get("prototype"),
                sm_sc, mlp_sc, _get("pca_subspace_val"), _get("perclass_ae_p64"),
            ],
            # Classic per-class density fusion controls
            "ens_mlp_qda": [mlp_sc, classic_dens["qda_shrunk_val"]],
            "ens_mlp_diag_gauss": [mlp_sc, classic_dens["diag_gauss"]],
            "ens_mlp_knn_dens": [mlp_sc, classic_dens["knn_dens_val"]],
            "ens_mlp_exact8": [mlp_sc] + [_get(f"exact_t{tv}") for tv in ALL_T_SUBSET],
            "ens_mlp_ae": [mlp_sc, _get("perclass_ae_p64")],
            "ens_mlp_gcm": [mlp_sc, _get("gcm_val")],
            "ens_mlp_rand100": [mlp_sc, _get("rand_p64_t100")],
            "ens_mlp_rcg600": [mlp_sc, _get("rcg_p64_t600")],
            "ens_mlp_rcg100": [mlp_sc, _get("rcg_p64_t100")],
            "ens_mlp_rcg2": [mlp_sc, _get("rcg_p64_t100"), _get("rcg_p64_t600")],
            "ens_mlp_rcg_all8": [mlp_sc] + [_get(f"rcg_p64_t{tv}") for tv in ALL_T_SUBSET],
            "ens_lda_mlp_rcg100": [lda_sc, mlp_sc, _get("rcg_p64_t100")],
            "ens_mlp_ddae_wide_rcg": [mlp_sc, _get("ddae_wide_rcg_mlp")],
            "ens_mlp_lorace_wide_rcg": [mlp_sc, _get("lorace_wide_rcg")],
            "ens_mlp_ddae_wide_bb2": [mlp_sc, _get("ddae_wide_bb2_mlp")],
            "ens_mlp_lorace_wide_bb2": [mlp_sc, _get("lorace_wide_bb2")],
            "ens_mlp_c1_rcg_stand": [mlp_sc, c1_std],
            "ens_mlp_c1_rcg_fused": [mlp_sc, c1_fus],
            "ens_mlp_c1_rcg_lr3e4": [mlp_sc, _get("c1_rcg_lr3e4")],
            "ens_mlp_c1_geninit_rcg": [mlp_sc, _get("c1_geninit_rcg_val")],
            "ens_mlp_c1_bb2_stand": [mlp_sc, _get("c1_bb2_val")],
            "ens_mlp_c1_bb2_fused": [mlp_sc, _get("c1_bb2_fused")],
            "ens_mlp_c1_bb2_lr3e4": [mlp_sc, _get("c1_bb2_lr3e4")],
            "ens_mlp_c1_geninit_bb2": [mlp_sc, _get("c1_geninit_bb2_val")],
            "ens_mlp_c1_cif45k_stand": [mlp_sc, _get("c1_cif45k_val")],
            "ens_mlp_c1_cif45k_fused": [mlp_sc, _get("c1_cif45k_fused")],
            "ens_mlp_c1_cif45k_lr3e4": [mlp_sc, _get("c1_cif45k_lr3e4")],
            "ens_mlp_c1_rand_stand": [mlp_sc, _get("c1_rand_val")],
            "ens_mlp_c1_rand_fused": [mlp_sc, _get("c1_rand_fused")],
            "ens_mlp_c1_rand_lr3e4": [mlp_sc, _get("c1_rand_lr3e4")],
            "ens3_c1s_rcg100": [mlp_sc, c1_std, _get("rcg_p64_t100")],
            "ens3_c1s_geninit": [mlp_sc, c1_std, _get("c1_geninit_rcg_val")],
            "ens3_c1s_lda": [mlp_sc, c1_std, lda_sc],
            "ens3_c1s_bb2": [mlp_sc, c1_std, _get("bb2_p64_t100")],
            "ens3_c1s_ddae": [mlp_sc, c1_std, _get("ddae_wide_rcg_mlp")],
            "ens3_c1s_lorace": [mlp_sc, c1_std, _get("lorace_wide_rcg")],
            "ens3_c1s_mlp2": [mlp_sc, c1_std, _get("mlp_ens_2")],
            "ens3_c1s_sm": [mlp_sc, c1_std, sm_sc],
            "ens3_c1s_c1rand": [mlp_sc, c1_std, _get("c1_rand_fused")],
            "ens3_c1f_rcg100": [mlp_sc, c1_fus, _get("rcg_p64_t100")],
            "ens3_c1f_geninit": [mlp_sc, c1_fus, _get("c1_geninit_rcg_val")],
            "ens3_c1f_lda": [mlp_sc, c1_fus, lda_sc],
            "ens3_c1f_ddae": [mlp_sc, c1_fus, _get("ddae_wide_rcg_mlp")],
            "ens3_c1f_mlp2": [mlp_sc, c1_fus, _get("mlp_ens_2")],
            "ens3_c1f_c1rand": [mlp_sc, c1_fus, _get("c1_rand_fused")],
            "ens3_c1f_c1cif45k": [mlp_sc, c1_fus, _get("c1_cif45k_fused")],
            "ens_mlp_bb2_100": [mlp_sc, _get("bb2_p64_t100")],
            "ens_mlp_diff_cif45k_100": [mlp_sc, _get("diff_cif45k_p64_t100")],
            "ens_mlp_dae_in1k_m25": [mlp_sc, _get("dae_in1k_p64_m25")],
            "ens_mlp_dae_in1k_best": [mlp_sc, dae_best_sc["dae_in1k_p64"]],
            "ens_mlp_dae_cif45k_m25": [mlp_sc, _get("dae_cif45k_p64_m25")],
            "ens_mlp_dae_cif45k_best": [mlp_sc, dae_best_sc["dae_cif45k_p64"]],
            "ens_mlp_vae_in1k_elbo": [mlp_sc, _get("vae_in1k_p64_elbo")],
            "ens_mlp_bb2_all8": [mlp_sc] + [_get(f"bb2_p64_t{tv}") for tv in ALL_T_SUBSET],
            "ens_mlp_diff_cif45k_all8": [mlp_sc] + [_get(f"diff_cif45k_p64_t{tv}") for tv in ALL_T_SUBSET],
            "ens_mlp_dae_in1k_all6": [mlp_sc] + [_get(f"dae_in1k_p64_m{mv}") for mv in MAE_MASKS],
            "ens_mlp_dae_cif45k_all6": [mlp_sc] + [_get(f"dae_cif45k_p64_m{mv}") for mv in MAE_MASKS],
        }
        for ek, slist in ens_specs.items():
            comb, w_e = _fit_nonneg_mix(slist, p_hum, val_idx)
            _rec(ek, comb)
            weights_s[ek] = w_e

        if extract_case_studies:
            cs_probs_mlp.append(probs_s["mlp_p64_val_wd"])
            cs_probs_hyb.append(probs_s["ens_mlp_rcg_valt"])
            cs_probs_proto.append(probs_s["prototype"])
            cs_probs_c1f.append(probs_s["ens_mlp_c1_rcg_fused"])

        # 6. Zero-Human-Data Pipeline
        best_zh_rcg = (1e9, None, None, None)
        for tv in ALL_T_SUBSET:
            vc, cb, ww = _val_ce_of_mix([mlp_fw_sc, _get(f"rcg_p64_t{tv}")], y_oh, val_idx)
            if vc < best_zh_rcg[0]:
                best_zh_rcg = (vc, int(tv), cb, ww)
        sel_fuse_t["rcg_zero_human"] = best_zh_rcg[1]
        _rec_lf("zh_mlp_rcg_valt", best_zh_rcg[2])
        weights_s["zh_mlp_rcg_valt"] = best_zh_rcg[3]

        zh_specs = {
            "zh_mlp": [mlp_fw_sc],
            "zh_mlp_rcg100": [mlp_fw_sc, _get("rcg_p64_t100")],
            "zh_mlp_bb2_100": [mlp_fw_sc, _get("bb2_p64_t100")],
            "zh_mlp_c1_rcg_stand": [mlp_fw_sc, _get("c1_rcg_lbl")],
            "zh_mlp_c1_rcg_fused": [mlp_fw_sc, _get("c1_rcg_fused_lbl")],
            "zh_mlp_c1_cif45k_fused": [mlp_fw_sc, _get("c1_cif45k_fused_lbl")],
            "zh_mlp_c1_rand_fused": [mlp_fw_sc, _get("c1_rand_fused_lbl")],
            "zh_mlp_c1_geninit_rcg": [mlp_fw_sc, _get("c1_geninit_rcg_lbl")],
            "zh_mlp_lorace_wide": [mlp_fw_sc, _get("lorace_wide_rcg_lbl")],
            "zh_mlp_ddae_wide": [mlp_fw_sc, _get("ddae_wide_rcg_lbl")],
            "lf_mlp": [mlp_sc],
            "lf_mlp_rcg100": [mlp_sc, _get("rcg_p64_t100")],
            "lf_mlp_lorace_wide": [mlp_sc, _get("lorace_wide_rcg_lbl")],
        }
        for zhk, slist in zh_specs.items():
            if len(slist) == 1:
                _rec_lf(zhk, slist[0])
            else:
                comb_zh, w_zh = _fit_nonneg_mix_targets(slist, y_oh, val_idx)
                _rec_lf(zhk, comb_zh)
                weights_s[zhk] = w_zh

        # 7. Non-modal confusion test
        nonmodal_ctrl_s = {
            "rcg100": _fit_nonmodal_only_test(mlp_sc, _get("rcg_p64_t100"), p_hum, y_te, val_idx, test_idx),
            "c1_rcg_fused": _fit_nonmodal_only_test(mlp_sc, c1_fus, p_hum, y_te, val_idx, test_idx),
        }

        # 8. Prototype-Wrong vs. Prototype-Right Trade-Off + All 17 Unique Logit Variance Cells
        proto_ok = (probs_s["prototype"].argmax(1) == y_t)
        proto_bad = ~proto_ok
        tradeoff_s = {"proto_wrong_n": int(proto_bad.sum()), "proto_right_n": int(proto_ok.sum())}
        for mk in (
            "mlp_p64_val_wd", "ens_all8_discrim", "ddae_wide_rcg_mlp", "lorace_wide_rcg",
            "c1_rcg_fused", "c1_cif45k_fused", "c1_rand_fused",
            "rcg_p64_t100", "bb2_p64_t100", "vae_in1k_p64_elbo", "dae_in1k_p64_m25", "rand_p64_t100",
            "ens_mlp_rcg100", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_cif45k_fused", "ens_mlp_c1_rand_fused",
            "ens_mlp_ddae_wide_rcg", "ens_mlp_lorace_wide_rcg",
        ):
            ok = (probs_s[mk].argmax(1) == y_t)
            tradeoff_s[mk] = {
                "overall_acc": float(ok.mean()),
                "proto_wrong_acc": float(ok[proto_bad].mean()),
                "proto_right_acc": float(ok[proto_ok].mean()),
            }

        def _center_std(arr):
            x = arr[test_idx].astype(np.float64)
            x = x - x.mean(axis=1, keepdims=True)
            return x / (float(x.std()) + 1e-8)

        base_names = ["prototype", "lda_val", "softmax_p64_val_wd", "mlp_p64_val_wd", "perclass_ae_p64"]
        X_b = np.column_stack([_center_std(_get(bn)).reshape(-1) for bn in base_names])
        X_b = np.column_stack([np.ones(len(X_b)), X_b])
        logit_uv_s = {}
        for tk, arr in [
            ("exact_t100", _get("exact_t100")),
            ("rand_t100", _get("rand_p64_t100")),
            ("rcg_t600", _get("rcg_p64_t600")),
            ("ddae_wide_rcg", _get("ddae_wide_rcg_mlp")),
            ("lorace_wide_rcg", _get("lorace_wide_rcg")),
            ("c1_rand_fused", _get("c1_rand_fused")),
            ("c1_cif45k_fused", _get("c1_cif45k_fused")),
            ("c1_rcg_fused", c1_fus),
            ("c1_geninit_rcg", _get("c1_geninit_rcg_val")),
            ("vae_in1k_elbo", _get("vae_in1k_p64_elbo")),
            ("dae_in1k_val_m", dae_best_sc["dae_in1k_p64"]),
            ("dae_in1k_m25", _get("dae_in1k_p64_m25")),
            ("bb2_t100", _get("bb2_p64_t100")),
            ("rcg_t100", _get("rcg_p64_t100")),
            ("diff_cif45k_t100", _get("diff_cif45k_p64_t100")),
            ("dae_cif45k_val_m", dae_best_sc["dae_cif45k_p64"]),
            ("dae_cif45k_m25", _get("dae_cif45k_p64_m25")),
        ]:
            yv = _center_std(arr).reshape(-1)
            beta, _, _, _ = np.linalg.lstsq(X_b, yv, rcond=None)
            res = yv - X_b @ beta
            logit_uv_s[tk] = float(np.var(res) / (np.var(yv) + 1e-12))
            resid_accum.setdefault(tk, []).append(res.astype(np.float32))

        # 9A. Honest JSD Disagreement Specificity
        p_m1 = probs_s["mlp_p64_val_wd"]
        p_m2 = probs_s["mlp_ens_2"]
        p_lda = probs_s["lda_val"]
        p_sm = probs_s["softmax_p64_val_wd"]
        e_m1 = -np.sum(p_m1 * np.log(np.clip(p_m1, 1e-12, 1.0)), axis=1)
        e_m2 = -np.sum(p_m2 * np.log(np.clip(p_m2, 1e-12, 1.0)), axis=1)
        e_lda = -np.sum(p_lda * np.log(np.clip(p_lda, 1e-12, 1.0)), axis=1)
        e_sm = -np.sum(p_sm * np.log(np.clip(p_sm, 1e-12, 1.0)), axis=1)
        c_m1 = p_m1.max(axis=1)
        pred_m1 = p_m1.argmax(axis=1)
        corr_m1 = (pred_m1 == y_t).astype(np.float64)
        idx_n = np.arange(len(y_t))
        hum_ent = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
        hum_ptrue = p_hum_te[idx_n, y_t]
        cls_dum = np.eye(10, dtype=np.float64)[y_t][:, :-1]

        cov_dis_rank = np.column_stack([rankdata(e_m1), rankdata(c_m1), corr_m1, cls_dum])
        cov_disagree_accum.append(cov_dis_rank)

        disagree_s = {}
        for dm in (
            "rcg_p64_t100", "rcg_p64_vw", "bb2_p64_t100", "vae_in1k_p64_elbo",
            "c1_geninit_rcg_val", "c1_rcg_fused", "c1_cif45k_fused", "c1_rand_fused",
            "mlp_ens_2", "lorace_wide_rcg", "ddae_wide_rcg_mlp", "lda_val", "rand_p64_t100",
        ):
            pm = probs_s[dm]
            jsd = _jsd_rows(p_m1, pm)
            jsd_vec_accum.setdefault(dm, []).append(jsd)
            disagree_s[dm] = {
                "disagree_rate": float((pm.argmax(1) != pred_m1).mean()),
                "jsd_partial_rho_ent": float(_partial_spearman(jsd, hum_ent, cov_dis_rank)),
                "jsd_partial_rho_zrt": float(_partial_spearman(jsd, rt_te, cov_dis_rank)),
            }

        # 9B. POST-HOC EXPLORATORY RT ATYPICALITY + FULL ROBUSTNESS SUITE
        cov_eq = np.column_stack([
            rankdata(zn_te), rankdata(_p_margin(p_m1)), rankdata(e_m1), corr_m1,
            rankdata(_p_margin(p_m2)), rankdata(e_m2), rankdata(e_lda), rankdata(e_sm),
            cls_dum,
        ])
        cov_eq_hum = np.column_stack([cov_eq, rankdata(hum_ent), rankdata(hum_ptrue)])
        low_cols = np.column_stack([
            rankdata(low_stats[k][test_idx])
            for k in ("zlib_size", "luminance", "rms_contrast", "grad_energy", "colorfulness")
        ])
        cov_eq_low = np.column_stack([cov_eq, low_cols])
        cov_eq_hum_low = np.column_stack([cov_eq_hum, low_cols])

        nn1_45k_te = same45k_fam["nn1_cif45k"][test_idx]
        nn10_45k_te = same45k_fam["nn10_cif45k"][test_idx]
        gauss_45k_te = same45k_fam["gauss_uncond_45k"][test_idx]
        cov_eq_same45k = np.column_stack([
            cov_eq, rankdata(nn1_45k_te), rankdata(nn10_45k_te), rankdata(gauss_45k_te),
        ])
        cov_eq_same45k_hum = np.column_stack([
            cov_eq_hum, rankdata(nn1_45k_te), rankdata(nn10_45k_te), rankdata(gauss_45k_te),
        ])

        cov_strict = np.column_stack([
            cov_eq,
            rankdata(_raw_max(_get("prototype")[test_idx])),
            rankdata(_raw_max(_get("gcm_val")[test_idx])),
        ])
        cov_base_m1 = np.column_stack([rankdata(_p_margin(p_m1)), rankdata(e_m1), corr_m1, cls_dum])
        cov_eq_accum.append(cov_eq)
        cov_eq_hum_accum.append(cov_eq_hum)
        cov_eq_same45k_accum.append(cov_eq_same45k)
        cov_strict_accum.append(cov_strict)

        nn1_cif5k_te = static_fam["nn1_cif5k"][test_idx]
        gauss_un_5k_te = static_fam["gauss_uncond_5k"][test_idx]
        gauss_pc_5k_te = static_fam["gauss_perclass_5k"][test_idx]
        nn1_in1k_te = static_fam["nn1_in1k50k"][test_idx] if static_fam["nn1_in1k50k"] is not None else np.zeros(len(test_idx))
        gauss_un_seed_te, gauss_pc_seed_te = _compute_seed_perclass_gauss(Z_pool, y_pool, Z_te_all[test_idx], regime, s)

        uncond_rcg_te = -uncond_npz["uncond_rcg_t100"][test_idx].astype(np.float64)
        uncond_bb2_te = -uncond_npz["uncond_bb2_t100"][test_idx].astype(np.float64)
        uncond_cif45k_te = -uncond_npz["uncond_diff_cif45k_t100"][test_idx].astype(np.float64)
        uncond_rand_te = -uncond_npz["uncond_rand_t100"][test_idx].astype(np.float64)

        cov_eq_plus_nn1 = np.column_stack([cov_eq, rankdata(nn1_cif5k_te)])
        cov_eq_plus_cif45k = np.column_stack([cov_eq, rankdata(-_raw_max(_get("diff_cif45k_p64_t100")[test_idx]))])
        cov_eq_plus_uncond_rcg = np.column_stack([cov_eq, rankdata(uncond_rcg_te)])
        cov_eq_plus_uncond_cif45k = np.column_stack([cov_eq, rankdata(uncond_cif45k_te)])
        cov_strict_plus_nn1 = np.column_stack([cov_strict, rankdata(nn1_cif5k_te)])
        cov_strict_plus_cif45k = np.column_stack([cov_strict, rankdata(-_raw_max(_get("diff_cif45k_p64_t100")[test_idx]))])

        sc_rcg100 = _get("rcg_p64_t100")[test_idx].astype(np.float64)
        sc_bb2100 = _get("bb2_p64_t100")[test_idx].astype(np.float64)
        sc_cif45k = _get("diff_cif45k_p64_t100")[test_idx].astype(np.float64)
        sc_vae = _get("vae_in1k_p64_elbo")[test_idx].astype(np.float64)
        sc_c1f = _get("c1_rcg_fused")[test_idx].astype(np.float64)
        sc_c1lr = _get("c1_rcg_lr3e4")[test_idx].astype(np.float64)
        sc_c1c45 = _get("c1_cif45k_fused")[test_idx].astype(np.float64)
        sc_c1r = _get("c1_rand_fused")[test_idx].astype(np.float64)
        sc_rand = _get("rand_p64_t100")[test_idx].astype(np.float64)
        sc_ex100 = _get("exact_t100")[test_idx].astype(np.float64)
        sc_ex400 = _get("exact_t400")[test_idx].astype(np.float64)
        sc_ae = _get("perclass_ae_p64")[test_idx].astype(np.float64)
        sc_gcm = _get("gcm_val")[test_idx].astype(np.float64)
        sc_proto = _get("prototype")[test_idx].astype(np.float64)

        atyp_cands = {
            # Equal-footing cov_eq
            "eq_diff_cif45k_atyp": (-_raw_max(sc_cif45k), cov_eq),
            "eq_uncond_cif45k_atyp": (uncond_cif45k_te, cov_eq),
            "eq_nn1_cif45k_atyp": (nn1_45k_te, cov_eq),
            "eq_nn10_cif45k_atyp": (nn10_45k_te, cov_eq),
            "eq_gauss_uncond_45k_atyp": (gauss_45k_te, cov_eq),
            "eq_nn1_cif5k_atyp": (nn1_cif5k_te, cov_eq),
            "eq_gauss_uncond_5k_atyp": (gauss_un_5k_te, cov_eq),
            "eq_gauss_perclass_5k_atyp": (gauss_pc_5k_te, cov_eq),
            "eq_gauss_uncond_seed_atyp": (gauss_un_seed_te, cov_eq),
            "eq_gauss_perclass_seed_atyp": (gauss_pc_seed_te, cov_eq),
            "eq_ae_atyp": (-_raw_max(sc_ae), cov_eq),
            "eq_vae_elbo_atyp": (-_raw_max(sc_vae), cov_eq),
            "eq_rcg100_atyp": (-_raw_max(sc_rcg100), cov_eq),
            "eq_bb2_atyp": (-_raw_max(sc_bb2100), cov_eq),
            "eq_exact400_atyp": (-_raw_max(sc_ex400), cov_eq),
            "eq_exact100_atyp": (-_raw_max(sc_ex100), cov_eq),
            "eq_gcm_atyp": (-_raw_max(sc_gcm), cov_eq),
            "eq_proto_atyp": (-_raw_max(sc_proto), cov_eq),
            "eq_rand100_atyp": (-_raw_max(sc_rand), cov_eq),
            "eq_c1_fused_atyp": (-_raw_max(sc_c1f), cov_eq),
            "eq_c1_lr3e4_atyp": (-_raw_max(sc_c1lr), cov_eq),
            "eq_c1_cif45k_atyp": (-_raw_max(sc_c1c45), cov_eq),
            "eq_c1_rand_atyp": (-_raw_max(sc_c1r), cov_eq),
            "eq_uncond_rcg_atyp": (uncond_rcg_te, cov_eq),
            "eq_uncond_bb2_atyp": (uncond_bb2_te, cov_eq),
            "eq_uncond_rand_atyp": (uncond_rand_te, cov_eq),
            "eq_rcg100_lse_atyp": (-logsumexp(sc_rcg100, axis=1), cov_eq),
            "eq_rcg100_mean_atyp": (-sc_rcg100.mean(axis=1), cov_eq),
            "eq_nn1_in1k50k_atyp": (nn1_in1k_te, cov_eq),
            # Conditioning RCG on in-domain familiarity & own frozen prior
            "eq_rcg100_given_nn1": (-_raw_max(sc_rcg100), cov_eq_plus_nn1),
            "eq_rcg100_given_cif45k": (-_raw_max(sc_rcg100), cov_eq_plus_cif45k),
            "eq_rcg100_given_uncond_rcg": (-_raw_max(sc_rcg100), cov_eq_plus_uncond_rcg),
            # NEW ROBUSTNESS SUITE: Human Uncertainty, Low-Level Image Stats, and IDENTICAL-45k Nonparametric Controls!
            "eq_uncond_cif45k_hum": (uncond_cif45k_te, cov_eq_hum),
            "eq_uncond_cif45k_low": (uncond_cif45k_te, cov_eq_low),
            "eq_uncond_cif45k_hum_low": (uncond_cif45k_te, cov_eq_hum_low),
            "eq_uncond_cif45k_given_same45k": (uncond_cif45k_te, cov_eq_same45k),
            "eq_uncond_cif45k_given_same45k_hum": (uncond_cif45k_te, cov_eq_same45k_hum),
            "eq_nn10_45k_given_uncond_cif45k": (nn10_45k_te, cov_eq_plus_uncond_cif45k),
            "eq_nn1_45k_given_uncond_cif45k": (nn1_45k_te, cov_eq_plus_uncond_cif45k),
            "eq_diff_cif45k_hum": (-_raw_max(sc_cif45k), cov_eq_hum),
            "eq_nn1_cif5k_hum": (nn1_cif5k_te, cov_eq_hum),
            "eq_rcg100_hum": (-_raw_max(sc_rcg100), cov_eq_hum),
            "eq_bb2_hum": (-_raw_max(sc_bb2100), cov_eq_hum),
            # Relative margins
            "eq_rcg100_marg": (-_raw_margin(sc_rcg100), cov_eq),
            "eq_rcg100_marg_hum": (-_raw_margin(sc_rcg100), cov_eq_hum),
            "eq_c1_fused_marg": (-_raw_margin(sc_c1f), cov_eq),
            "eq_c1_cif45k_marg": (-_raw_margin(sc_c1c45), cov_eq),
            "eq_lorace_w_marg": (-_p_margin(probs_s["lorace_wide_rcg"]), cov_eq),
            "eq_ddae_w_marg": (-_p_margin(probs_s["ddae_wide_rcg_mlp"]), cov_eq),
            # Base covariates (2nd MLP seed comparison)
            "base_mlp2_marg": (-_p_margin(p_m2), cov_base_m1),
            "base_rcg100_marg": (-_raw_margin(sc_rcg100), cov_base_m1),
            "base_c1_fused_marg": (-_raw_margin(sc_c1f), cov_base_m1),
            # Strict covariates (continuity)
            "strict_diff_cif45k_atyp": (-_raw_max(sc_cif45k), cov_strict),
            "strict_nn1_cif5k_atyp": (nn1_cif5k_te, cov_strict),
            "strict_gauss_uncond_5k_atyp": (gauss_un_5k_te, cov_strict),
            "strict_gauss_perclass_5k_atyp": (gauss_pc_5k_te, cov_strict),
            "strict_ae_atyp": (-_raw_max(sc_ae), cov_strict),
            "strict_vae_elbo_atyp": (-_raw_max(sc_vae), cov_strict),
            "strict_rcg100_atyp": (-_raw_max(sc_rcg100), cov_strict),
            "strict_bb2_atyp": (-_raw_max(sc_bb2100), cov_strict),
            "strict_exact400_atyp": (-_raw_max(sc_ex400), cov_strict),
            "strict_exact100_atyp": (-_raw_max(sc_ex100), cov_strict),
            "strict_c1_fused_atyp": (-_raw_max(sc_c1f), cov_strict),
            "strict_c1_lr3e4_atyp": (-_raw_max(sc_c1lr), cov_strict),
            "strict_c1_cif45k_atyp": (-_raw_max(sc_c1c45), cov_strict),
            "strict_c1_rand_atyp": (-_raw_max(sc_c1r), cov_strict),
            "strict_rand100_atyp": (-_raw_max(sc_rand), cov_strict),
            "strict_uncond_rcg_atyp": (uncond_rcg_te, cov_strict),
            "strict_nn1_in1k50k_atyp": (nn1_in1k_te, cov_strict),
            "strict_rcg100_given_nn1": (-_raw_max(sc_rcg100), cov_strict_plus_nn1),
            "strict_rcg100_given_cif45k": (-_raw_max(sc_rcg100), cov_strict_plus_cif45k),
            "strict_rcg100_marg": (-_raw_margin(sc_rcg100), cov_strict),
            "strict_c1_fused_marg": (-_raw_margin(sc_c1f), cov_strict),
            "strict_lorace_w_marg": (-_p_margin(probs_s["lorace_wide_rcg"]), cov_strict),
        }

        h_even = (np.arange(len(test_idx)) % 2 == 0)
        h_odd = ~h_even
        atyp_s = {}
        for ak, (vec, cmat) in atyp_cands.items():
            atyp_vec_accum.setdefault(ak, []).append(vec)
            atyp_s[ak] = {
                "zrt_rho": float(_partial_spearman(vec, rt_te, cmat)),
                "ent_rho": float(_partial_spearman(vec, hum_ent, cmat)),
                "zrt_even": float(_partial_spearman(vec[h_even], rt_te[h_even], cmat[h_even])),
                "zrt_odd": float(_partial_spearman(vec[h_odd], rt_te[h_odd], cmat[h_odd])),
            }

        # 9C. Level vs. Relative Decomposition
        decomp_s = {}
        for dk, sc_m in [
            ("rcg100", sc_rcg100),
            ("c1_fused", sc_c1f),
            ("c1_lr3e4", sc_c1lr),
            ("c1_cif45k", sc_c1c45),
            ("bb2", sc_bb2100),
            ("vae", sc_vae),
            ("diff_cif45k", sc_cif45k),
        ]:
            lvl = -sc_m.mean(axis=1)
            rel = -(_raw_max(sc_m) - sc_m.mean(axis=1))
            mrg = -_raw_margin(sc_m)
            cov_own_rel = np.column_stack([cov_strict, rankdata(mrg), rankdata(rel)])
            cov_own_rel_eq = np.column_stack([cov_eq, rankdata(mrg), rankdata(rel)])
            sd_lvl = float(np.std(lvl))
            sd_rel = float(np.std(rel))
            decomp_s[dk] = {
                "max_strict": float(_partial_spearman(-_raw_max(sc_m), rt_te, cov_strict)),
                "level_strict": float(_partial_spearman(lvl, rt_te, cov_strict)),
                "rel_strict": float(_partial_spearman(rel, rt_te, cov_strict)),
                "level_given_own_rel_strict": float(_partial_spearman(lvl, rt_te, cov_own_rel)),
                "max_eq": float(_partial_spearman(-_raw_max(sc_m), rt_te, cov_eq)),
                "level_eq": float(_partial_spearman(lvl, rt_te, cov_eq)),
                "rel_eq": float(_partial_spearman(rel, rt_te, cov_eq)),
                "level_given_own_rel_eq": float(_partial_spearman(lvl, rt_te, cov_own_rel_eq)),
                "sd_level_over_sd_rel": float(sd_lvl / max(sd_rel, 1e-12)),
            }

        # Exploratory residual human variance beyond label-fit MLP
        p_lf_mlp = probs_s["lf_mlp"]
        e_lf = -np.sum(p_lf_mlp * np.log(np.clip(p_lf_mlp, 1e-12, 1.0)), axis=1)
        cov_lf = np.column_stack([rankdata(e_lf), rankdata(p_lf_mlp[idx_n, y_t]), cls_dum])
        beyond_lf_s = {}
        for mk in ("lf_mlp_rcg100", "zh_mlp_rcg_valt", "lf_mlp_lorace_wide", "lora_ce_rcg_t0"):
            pm = probs_s[mk]
            em = -np.sum(pm * np.log(np.clip(pm, 1e-12, 1.0)), axis=1)
            beyond_lf_s[mk] = {
                "hum_ent_partial_rho": float(_partial_spearman(em, hum_ent, cov_lf)),
                "zrt_partial_rho": float(_partial_spearman(em, rt_te, cov_lf)),
            }

        # Standard pooled-NLL RT audit
        rt_pool_keys = [
            "rcg_p64_vw", "bb2_p64_vw", "c1_rcg_fused", "c1_cif45k_fused", "c1_rand_fused",
            "lorace_wide_rcg", "ddae_wide_rcg_mlp", "lda_val", "mlp_p64_val_wd",
            "ens_all8_discrim", "ens_mlp_c1_rcg_fused", "ens_mlp_rcg100",
            "ens_lda_mlp_rcg100", "zh_mlp", "zh_mlp_rcg_valt",
        ]
        nlls = np.stack([-np.log(np.clip(probs_s[k][idx_n, y_t], 1e-12, 1.0)) for k in rt_pool_keys], axis=0)
        cov_common = np.column_stack([rankdata(nlls.mean(axis=0)), cls_dum])
        rt_audit_s = {}
        for mk in rt_pool_keys:
            pm = probs_s[mk]
            em = -np.sum(pm * np.log(np.clip(pm, 1e-12, 1.0)), axis=1)
            rt_audit_s[mk] = {
                "raw_zrt_rho": float(spearmanr(em, rt_te).statistic),
                "common_nll_cls_rho": float(_partial_spearman(em, rt_te, cov_common)),
            }

        X_rt_ctrl = np.column_stack([np.ones(len(y_t)), hum_ent, p_hum_te.max(axis=1), cls_dum])
        b_rt, _, _, _ = np.linalg.lstsq(X_rt_ctrl, rt_te, rcond=None)
        rt_resid = rt_te - X_rt_ctrl @ b_rt
        c_r100 = (probs_s["rcg_p64_t100"].argmax(1) == y_t)
        c_r600 = (probs_s["rcg_p64_t600"].argmax(1) == y_t)
        rt_set_stats = {
            "only_rcg100_vs_600": {"resid_rt": float(rt_resid[c_r100 & (~c_r600)].mean())},
            "only_rcg600_vs_100": {"resid_rt": float(rt_resid[c_r600 & (~c_r100)].mean())},
        }

        seed_records.append({
            "seed_idx": s,
            "meta16": meta16, "meta18": meta18, "meta19": meta19,
            "meta20r": meta20r, "meta20f": meta20f, "meta21c": meta21c,
            "selected_fuse_t": sel_fuse_t,
            "models": models_s, "weights": weights_s, "nonmodal_ctrl": nonmodal_ctrl_s,
            "tradeoff": tradeoff_s, "logit_uv": logit_uv_s, "disagree": disagree_s,
            "atypicality": atyp_s, "decomposition": decomp_s,
            "beyond_lf_mlp": beyond_lf_s, "rt_audit": rt_audit_s, "rt_set_stats": rt_set_stats,
        })

    # Correlation between unconditional CIFAR-45k atypicality and low-level image stats
    uncond_c45_te = -uncond_npz["uncond_diff_cif45k_t100"][test_idx_ref].astype(np.float64)
    low_level_corrs = {
        k: round(float(spearmanr(uncond_c45_te, low_stats[k][test_idx_ref]).statistic), 4)
        for k in ("zlib_size", "luminance", "rms_contrast", "grad_energy", "colorfulness")
    }

    # ================= AGGREGATE ACROSS ALL 5 SEEDS =================
    summary_models = {
        mk: {st: _mean_se([r["models"][mk][st] for r in seed_records])
             for st in ("human_ce", "label_ce", "top1_acc", "uncertainty_rho", "confusion_rho", "zrt_rho")
             if st in seed_records[0]["models"][mk]}
        for mk in seed_records[0]["models"]
    }
    summary_tradeoff = {
        "proto_wrong_n": _mean_se([r["tradeoff"]["proto_wrong_n"] for r in seed_records]),
        "proto_right_n": _mean_se([r["tradeoff"]["proto_right_n"] for r in seed_records]),
        "models": {
            mk: {st: _mean_se([r["tradeoff"][mk][st] for r in seed_records]) for st in ("overall_acc", "proto_wrong_acc", "proto_right_acc")}
            for mk in seed_records[0]["tradeoff"] if mk not in ("proto_wrong_n", "proto_right_n")
        },
    }
    summary_uv = {}
    for tk in seed_records[0]["logit_uv"]:
        uv_ms = _mean_se([r["logit_uv"][tk] for r in seed_records])
        rlist = resid_accum[tk]
        r_seed = float(np.mean([float(pearsonr(rlist[i], rlist[j]).statistic) for i in range(n_seeds) for j in range(i + 1, n_seeds)]))
        summary_uv[tk] = {"raw_unique_var": uv_ms, "r_seed": round(r_seed, 4), "reliable_unique_var": round(uv_ms["mean"] * max(r_seed, 0.0), 4)}

    summary_disagree = {
        dm: {st: _mean_se([r["disagree"][dm][st] for r in seed_records]) for st in ("disagree_rate", "jsd_partial_rho_ent", "jsd_partial_rho_zrt")}
        for dm in seed_records[0]["disagree"]
    }
    summary_atyp = {
        ak: {st: _mean_se([r["atypicality"][ak][st] for r in seed_records]) for st in ("zrt_rho", "ent_rho", "zrt_even", "zrt_odd")}
        for ak in seed_records[0]["atypicality"]
    }
    summary_decomp = {
        dk: {st: _mean_se([r["decomposition"][dk][st] for r in seed_records]) for st in seed_records[0]["decomposition"][dk]}
        for dk in seed_records[0]["decomposition"]
    }
    summary_beyond_lf = {
        mk: {st: _mean_se([r["beyond_lf_mlp"][mk][st] for r in seed_records]) for st in ("hum_ent_partial_rho", "zrt_partial_rho")}
        for mk in seed_records[0]["beyond_lf_mlp"]
    }
    summary_nonmodal = {
        k: {st: _mean_se([r["nonmodal_ctrl"][k][st] for r in seed_records]) for st in ("delta_nontrue_ce", "w_prior")}
        for k in seed_records[0]["nonmodal_ctrl"]
    }

    def _ce(mk): return [r["models"][mk]["human_ce"] for r in seed_records]
    def _st(mk, st): return [r["models"][mk][st] for r in seed_records]
    def _rt(mk): return [r["rt_audit"][mk]["common_nll_cls_rho"] for r in seed_records]
    def _at(ak, st="zrt_rho"): return [r["atypicality"][ak][st] for r in seed_records]
    def _dg(dm, st): return [r["disagree"][dm][st] for r in seed_records]

    # ================= SIX COMPLETE HOLM FAMILIES (ZERO DROPPED VS R21; ALL GAPS ADDED!) =================
    fam1 = _apply_holm({
        "exact_vw_minus_valt": _paired_ci(_ce("exact_vw"), _ce("exact_val_t")),
        "rand_vw_minus_valt": _paired_ci(_ce("rand_p64_vw"), _ce("rand_p64_val_t")),
        "rcg_truerowz_minus_valt": _paired_ci(_ce("rcg_p64_true_rowz"), _ce("rcg_p64_val_t")),
        "rcg_2sc_eq_minus_valt": _paired_ci(_ce("rcg_p64_2sc_eq"), _ce("rcg_p64_val_t")),
        "rcg_vw_minus_valt": _paired_ci(_ce("rcg_p64_vw"), _ce("rcg_p64_val_t")),
        "rcg_vw_bias_minus_valt_bias": _paired_ci(_ce("rcg_p64_vw_bias"), _ce("rcg_p64_val_t_bias")),
        "bb2_vw_minus_valt": _paired_ci(_ce("bb2_p64_vw"), _ce("bb2_p64_val_t")),
        "diff_cif45k_vw_minus_valt": _paired_ci(_ce("diff_cif45k_p64_vw"), _ce("diff_cif45k_p64_val_t")),
        "bb2_vw_minus_dae_in1k_vw": _paired_ci(_ce("bb2_p64_vw"), _ce("dae_in1k_p64_vw")),
        "bb2_vw_minus_vae_in1k_elbo": _paired_ci(_ce("bb2_p64_vw"), _ce("vae_in1k_p64_elbo")),
        "diff_cif45k_vw_minus_dae_cif45k_vw": _paired_ci(_ce("diff_cif45k_p64_vw"), _ce("dae_cif45k_p64_vw")),
        "rcg_vw_minus_ddae_wide": _paired_ci(_ce("rcg_p64_vw"), _ce("ddae_wide_rcg_mlp")),
        "rcg_vw_minus_lorace_wide": _paired_ci(_ce("rcg_p64_vw"), _ce("lorace_wide_rcg")),
        "rcg_vw_minus_c1_fused": _paired_ci(_ce("rcg_p64_vw"), _ce("c1_rcg_fused")),
        "bb2_vw_minus_ddae_wide_bb2": _paired_ci(_ce("bb2_p64_vw"), _ce("ddae_wide_bb2_mlp")),
        "rcg_vw_minus_lda_mlp": _paired_ci(_ce("rcg_p64_vw"), _ce("ens_lda_mlp")),
    })

    # Family 2 (26-way): adds BB2->RCG step, +RCG vs +C1-Random direct test, and classic QDA/kNN density fusion controls!
    fam2 = _apply_holm({
        "mlp_rcg_valt_minus_mlp": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("mlp_p64_val_wd")),
        "mlp_rcg_valt_minus_all8_discrim": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_all8_discrim")),
        "lda_mlp_rcg100_minus_all8_discrim": _paired_ci(_ce("ens_lda_mlp_rcg100"), _ce("ens_all8_discrim")),
        "mlp_rcg_valt_minus_mlp_ddae_wide": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_ddae_wide_rcg")),
        "mlp_rcg_valt_minus_mlp_lorace_wide": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_lorace_wide_rcg")),
        "mlp_rcg_valt_minus_mlp_qda": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_qda")),
        "mlp_rcg_valt_minus_mlp_knn_dens": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_knn_dens")),
        # 4-Backbone C1 Prior Ablation (ALL 3 adjacent steps + Random->RCG & Random->BB2!)
        "mlp_c1_rand_fused_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rand_fused"), _ce("mlp_p64_val_wd")),
        "mlp_c1_cif45k_fused_minus_mlp": _paired_ci(_ce("ens_mlp_c1_cif45k_fused"), _ce("mlp_p64_val_wd")),
        "mlp_c1_cif45k_fused_minus_c1_rand_fused": _paired_ci(_ce("ens_mlp_c1_cif45k_fused"), _ce("ens_mlp_c1_rand_fused")),
        "mlp_c1_bb2_fused_minus_c1_cif45k_fused": _paired_ci(_ce("ens_mlp_c1_bb2_fused"), _ce("ens_mlp_c1_cif45k_fused")),
        "mlp_c1_rcg_fused_minus_c1_bb2_fused": _paired_ci(_ce("ens_mlp_c1_rcg_fused"), _ce("ens_mlp_c1_bb2_fused")),
        "mlp_c1_rcg_fused_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rcg_fused"), _ce("mlp_p64_val_wd")),
        "mlp_c1_rcg_fused_minus_c1_rand_fused": _paired_ci(_ce("ens_mlp_c1_rcg_fused"), _ce("ens_mlp_c1_rand_fused")),
        "mlp_c1_bb2_fused_minus_c1_rand_fused": _paired_ci(_ce("ens_mlp_c1_bb2_fused"), _ce("ens_mlp_c1_rand_fused")),
        "mlp_c1_rcg_lr3e4_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rcg_lr3e4"), _ce("mlp_p64_val_wd")),
        "mlp_rcg_valt_minus_c1_rcg_fused": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_c1_rcg_fused")),
        "mlp_rcg_valt_minus_c1_geninit": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_c1_geninit_rcg")),
        "mlp_bb2_100_minus_c1_bb2_fused": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_c1_bb2_fused")),
        # Matched 3-weight audit
        "ens3_c1s_rcg_minus_c1s": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens_mlp_c1_rcg_stand")),
        "ens3_c1s_rcg_minus_c1s_lda": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens3_c1s_lda")),
        "ens3_c1s_rcg_minus_c1s_ddae": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens3_c1s_ddae")),
        "ens3_c1f_rcg_minus_c1f": _paired_ci(_ce("ens3_c1f_rcg100"), _ce("ens_mlp_c1_rcg_fused")),
        "ens3_c1f_rcg_minus_c1f_lda": _paired_ci(_ce("ens3_c1f_rcg100"), _ce("ens3_c1f_lda")),
        "ens3_c1f_rcg_minus_c1f_c1rand": _paired_ci(_ce("ens3_c1f_rcg100"), _ce("ens3_c1f_c1rand")),
        "ens3_c1f_c1rand_minus_c1f": _paired_ci(_ce("ens3_c1f_c1rand"), _ce("ens_mlp_c1_rcg_fused")),
    })

    fam3 = _apply_holm({
        "mlp_bb2_100_minus_mlp": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("mlp_p64_val_wd")),
        "mlp_dae_in1k_m25_minus_mlp": _paired_ci(_ce("ens_mlp_dae_in1k_m25"), _ce("mlp_p64_val_wd")),
        "mlp_vae_in1k_elbo_minus_mlp": _paired_ci(_ce("ens_mlp_vae_in1k_elbo"), _ce("mlp_p64_val_wd")),
        "mlp_diff_cif45k_100_minus_mlp": _paired_ci(_ce("ens_mlp_diff_cif45k_100"), _ce("mlp_p64_val_wd")),
        "mlp_dae_cif45k_m25_minus_mlp": _paired_ci(_ce("ens_mlp_dae_cif45k_m25"), _ce("mlp_p64_val_wd")),
        "mlp_bb2_100_minus_dae_in1k_m25": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_dae_in1k_m25")),
        "mlp_bb2_100_minus_dae_in1k_best": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_dae_in1k_best")),
        "mlp_bb2_100_minus_vae_in1k_elbo": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_vae_in1k_elbo")),
        "mlp_bb2_100_minus_diff_cif45k_100": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_diff_cif45k_100")),
        "mlp_bb2_all8_minus_diff_cif45k_all8": _paired_ci(_ce("ens_mlp_bb2_all8"), _ce("ens_mlp_diff_cif45k_all8")),
        "mlp_bb2_all8_minus_dae_in1k_all6": _paired_ci(_ce("ens_mlp_bb2_all8"), _ce("ens_mlp_dae_in1k_all6")),
        "mlp_rcg100_minus_bb2_100": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_mlp_bb2_100")),
        "mlp_rcg100_minus_rcg600": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_mlp_rcg600")),
        "mlp_rand100_minus_mlp": _paired_ci(_ce("ens_mlp_rand100"), _ce("mlp_p64_val_wd")),
        "mlp_exact8_minus_mlp": _paired_ci(_ce("ens_mlp_exact8"), _ce("mlp_p64_val_wd")),
        "mlp_ae_minus_mlp": _paired_ci(_ce("ens_mlp_ae"), _ce("mlp_p64_val_wd")),
    })

    # Family 4 (17-way): adds zero-human adjacent C1 staircase steps!
    fam4 = _apply_holm({
        "zh_mlp_rcg_valt_minus_zh_mlp": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp")),
        "zh_mlp_rcg_valt_minus_zh_c1_fused": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp_c1_rcg_fused")),
        "zh_mlp_c1_fused_minus_zh_c1_rand": _paired_ci(_ce("zh_mlp_c1_rcg_fused"), _ce("zh_mlp_c1_rand_fused")),
        "zh_mlp_c1_cif45k_minus_zh_mlp": _paired_ci(_ce("zh_mlp_c1_cif45k_fused"), _ce("zh_mlp")),
        "zh_mlp_c1_cif45k_minus_zh_c1_rand": _paired_ci(_ce("zh_mlp_c1_cif45k_fused"), _ce("zh_mlp_c1_rand_fused")),
        "zh_mlp_c1_rcg_minus_zh_c1_cif45k": _paired_ci(_ce("zh_mlp_c1_rcg_fused"), _ce("zh_mlp_c1_cif45k_fused")),
        "zh_mlp_rcg_valt_minus_zh_lorace_wide": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp_lorace_wide")),
        "zh_mlp_rcg_valt_minus_zh_ddae_wide": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp_ddae_wide")),
        "mlp_rcg100_unc_minus_mlp": _paired_ci(_st("ens_mlp_rcg100", "uncertainty_rho"), _st("mlp_p64_val_wd", "uncertainty_rho")),
        "zh_mlp_rcg_valt_unc_minus_zh_mlp": _paired_ci(_st("zh_mlp_rcg_valt", "uncertainty_rho"), _st("zh_mlp", "uncertainty_rho")),
        "mlp_rcg100_rt_minus_mlp": _paired_ci(_rt("ens_mlp_rcg100"), _rt("mlp_p64_val_wd")),
        "zh_mlp_rcg_valt_rt_minus_zh_mlp": _paired_ci(_rt("zh_mlp_rcg_valt"), _rt("zh_mlp")),
        "nonmodal_ctrl_rcg100_vs_zero": _paired_ci([r["nonmodal_ctrl"]["rcg100"]["delta_nontrue_ce"] for r in seed_records], [0.0] * n_seeds),
        "pw_mlp_rcg100_minus_mlp": _paired_ci([r["tradeoff"]["ens_mlp_rcg100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["mlp_p64_val_wd"]["proto_wrong_acc"] for r in seed_records]),
        "pw_mlp_rcg100_minus_all8": _paired_ci([r["tradeoff"]["ens_mlp_rcg100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["ens_all8_discrim"]["proto_wrong_acc"] for r in seed_records]),
        "pr_mlp_rcg100_minus_mlp": _paired_ci([r["tradeoff"]["ens_mlp_rcg100"]["proto_right_acc"] for r in seed_records], [r["tradeoff"]["mlp_p64_val_wd"]["proto_right_acc"] for r in seed_records]),
        "rt_resid_only100_minus_only600": _paired_ci([r["rt_set_stats"]["only_rcg100_vs_600"]["resid_rt"] for r in seed_records], [r["rt_set_stats"]["only_rcg600_vs_100"]["resid_rt"] for r in seed_records]),
    })

    # Family 5 (22-way, Post-Hoc Exploratory): adds uncond Diff-CIFAR-45k, robustness suite, and base RCG vs MLP2!
    fam5_atyp = _apply_holm({
        "eq_uncond_cif45k_vs_zero_zrt": _paired_ci(_at("eq_uncond_cif45k_atyp"), [0.0] * n_seeds),
        "eq_uncond_cif45k_hum_vs_zero_zrt": _paired_ci(_at("eq_uncond_cif45k_hum"), [0.0] * n_seeds),
        "eq_uncond_cif45k_low_vs_zero_zrt": _paired_ci(_at("eq_uncond_cif45k_low"), [0.0] * n_seeds),
        "eq_uncond_cif45k_given_same45k_vs_zero_zrt": _paired_ci(_at("eq_uncond_cif45k_given_same45k"), [0.0] * n_seeds),
        "eq_nn10_45k_given_uncond_cif45k_vs_zero_zrt": _paired_ci(_at("eq_nn10_45k_given_uncond_cif45k"), [0.0] * n_seeds),
        "eq_diff_cif45k_vs_zero_zrt": _paired_ci(_at("eq_diff_cif45k_atyp"), [0.0] * n_seeds),
        "eq_nn1_cif5k_vs_zero_zrt": _paired_ci(_at("eq_nn1_cif5k_atyp"), [0.0] * n_seeds),
        "eq_gauss_uncond_5k_vs_zero_zrt": _paired_ci(_at("eq_gauss_uncond_5k_atyp"), [0.0] * n_seeds),
        "eq_rcg100_vs_zero_zrt": _paired_ci(_at("eq_rcg100_atyp"), [0.0] * n_seeds),
        "eq_bb2_vs_zero_zrt": _paired_ci(_at("eq_bb2_atyp"), [0.0] * n_seeds),
        "eq_vae_vs_zero_zrt": _paired_ci(_at("eq_vae_elbo_atyp"), [0.0] * n_seeds),
        "eq_gcm_vs_zero_zrt": _paired_ci(_at("eq_gcm_atyp"), [0.0] * n_seeds),
        "eq_ae_vs_zero_zrt": _paired_ci(_at("eq_ae_atyp"), [0.0] * n_seeds),
        "eq_diff_cif45k_minus_rcg100_zrt": _paired_ci(_at("eq_diff_cif45k_atyp"), _at("eq_rcg100_atyp")),
        "eq_rcg100_given_nn1_vs_zero_zrt": _paired_ci(_at("eq_rcg100_given_nn1"), [0.0] * n_seeds),
        "eq_rcg100_given_cif45k_vs_zero_zrt": _paired_ci(_at("eq_rcg100_given_cif45k"), [0.0] * n_seeds),
        "eq_rcg100_minus_gcm_zrt": _paired_ci(_at("eq_rcg100_atyp"), _at("eq_gcm_atyp")),
        "eq_rcg100_marg_minus_c1_fused_zrt": _paired_ci(_at("eq_rcg100_marg"), _at("eq_c1_fused_marg")),
        "eq_rcg100_marg_minus_lorace_w_zrt": _paired_ci(_at("eq_rcg100_marg"), _at("eq_lorace_w_marg")),
        "eq_c1_fused_marg_minus_lorace_w_zrt": _paired_ci(_at("eq_c1_fused_marg"), _at("eq_lorace_w_marg")),
        "base_rcg100_marg_minus_mlp2_zrt": _paired_ci(_at("base_rcg100_marg"), _at("base_mlp2_marg")),
        "base_c1_fused_marg_minus_mlp2_zrt": _paired_ci(_at("base_c1_fused_marg"), _at("base_mlp2_marg")),
    })

    fam6_jsd = _apply_holm({
        "jsd_ent_rcg100_vs_zero": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_ent"), [0.0] * n_seeds),
        "jsd_rt_rcg100_vs_zero": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_zrt"), [0.0] * n_seeds),
        "jsd_ent_rcg100_minus_mlp2": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_ent"), _dg("mlp_ens_2", "jsd_partial_rho_ent")),
        "jsd_rt_rcg100_minus_mlp2": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_zrt"), _dg("mlp_ens_2", "jsd_partial_rho_zrt")),
        "jsd_ent_rcg100_minus_c1_fused": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_ent"), _dg("c1_rcg_fused", "jsd_partial_rho_ent")),
        "jsd_rt_rcg100_minus_c1_fused": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_zrt"), _dg("c1_rcg_fused", "jsd_partial_rho_zrt")),
        "jsd_ent_rcg100_minus_lda": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_ent"), _dg("lda_val", "jsd_partial_rho_ent")),
        "jsd_ent_rcg8_vs_zero": _paired_ci(_dg("rcg_p64_vw", "jsd_partial_rho_ent"), [0.0] * n_seeds),
    })

    # ================= ITEM-LEVEL & TWO-WAY (SEED x ITEM) BOOTSTRAP SE ESTIMATES =================
    rng_b = np.random.default_rng(20261212)
    N_te = len(test_idx_ref)
    B = 2000
    boot_idx = rng_b.integers(0, N_te, size=(B, N_te))
    avg_ce = {mk: np.mean(vs, axis=0) for mk, vs in item_ce_accum.items()}
    p_hum_te = p_hum[test_idx_ref]
    hum_ent_te = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
    rt_te_ref = mean_z_rt[test_idx_ref]
    avg_cov_eq = np.mean(cov_eq_accum, axis=0)
    avg_cov_eq_hum = np.mean(cov_eq_hum_accum, axis=0)
    avg_cov_eq_same45k = np.mean(cov_eq_same45k_accum, axis=0)
    avg_cov_dis = np.mean(cov_disagree_accum, axis=0)

    item_boot = {}
    twoway_boot = {}
    for k, ma, mb in [
        ("mlp_rcg_valt_minus_mlp", "ens_mlp_rcg_valt", "mlp_p64_val_wd"),
        ("mlp_rcg_valt_minus_all8", "ens_mlp_rcg_valt", "ens_all8_discrim"),
        ("mlp_c1_rcg_fused_minus_c1_rand", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_rand_fused"),
        ("mlp_c1_cif45k_fused_minus_c1_rand", "ens_mlp_c1_cif45k_fused", "ens_mlp_c1_rand_fused"),
        ("mlp_c1_bb2_fused_minus_c1_cif45k", "ens_mlp_c1_bb2_fused", "ens_mlp_c1_cif45k_fused"),
        ("mlp_c1_rcg_fused_minus_c1_bb2", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_bb2_fused"),
        ("mlp_rcg_valt_minus_c1_fused", "ens_mlp_rcg_valt", "ens_mlp_c1_rcg_fused"),
        ("ens3_c1s_rcg_minus_c1s", "ens3_c1s_rcg100", "ens_mlp_c1_rcg_stand"),
        ("ens3_c1f_rcg_minus_c1f", "ens3_c1f_rcg100", "ens_mlp_c1_rcg_fused"),
        ("zh_mlp_rcg_valt_minus_zh_mlp", "zh_mlp_rcg_valt", "zh_mlp"),
    ]:
        item_boot[k] = _item_bootstrap_diff_v2(avg_ce[ma], avg_ce[mb], boot_idx)
        twoway_boot[k] = _two_way_boot_ce_diff(np.stack(item_ce_accum[ma], axis=0), np.stack(item_ce_accum[mb], axis=0))

    avg_atyp = {ak: np.mean(vs, axis=0) for ak, vs in atyp_vec_accum.items()}
    avg_jsd = {dm: np.mean(vs, axis=0) for dm, vs in jsd_vec_accum.items()}
    for ak, cov_avg, cov_list in [
        ("eq_uncond_cif45k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_uncond_cif45k_hum", avg_cov_eq_hum, cov_eq_hum_accum),
        ("eq_uncond_cif45k_given_same45k", avg_cov_eq_same45k, cov_eq_same45k_accum),
        ("eq_diff_cif45k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_nn1_cif5k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_gauss_uncond_5k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_rcg100_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_vae_elbo_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_gcm_atyp", avg_cov_eq, cov_eq_accum),
    ]:
        item_boot[ak] = _item_boot_partial_rho(avg_atyp[ak], rt_te_ref, cov_avg, boot_idx)
        twoway_boot[ak] = _two_way_boot_partial_rho(atyp_vec_accum[ak], rt_te_ref, cov_list)

    item_boot["eq_diff_cif45k_minus_rcg100"] = _item_boot_partial_rho_diff(
        avg_atyp["eq_diff_cif45k_atyp"], avg_atyp["eq_rcg100_atyp"], rt_te_ref, avg_cov_eq, boot_idx
    )
    item_boot["jsd_rcg100_ent"] = _item_boot_partial_rho(avg_jsd["rcg_p64_t100"], hum_ent_te, avg_cov_dis, boot_idx)
    item_boot["jsd_rcg100_minus_mlp2_ent"] = _item_boot_partial_rho_diff(
        avg_jsd["rcg_p64_t100"], avg_jsd["mlp_ens_2"], hum_ent_te, avg_cov_dis, boot_idx
    )

    hum_floor = float(-np.mean(np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)))
    mlp_ce = summary_models["mlp_p64_val_wd"]["human_ce"]["mean"]
    red_gap = mlp_ce - hum_floor
    gap_closure = {
        k: round((mlp_ce - summary_models[k]["human_ce"]["mean"]) / red_gap * 100.0, 2)
        for k in (
            "ens_lda_mlp", "ens_all8_discrim", "ens_mlp_ddae_wide_rcg", "ens_mlp_lorace_wide_rcg",
            "ens_mlp_qda", "ens_mlp_diag_gauss", "ens_mlp_knn_dens",
            "ens_mlp_c1_rand_fused", "ens_mlp_c1_cif45k_fused", "ens_mlp_c1_bb2_fused",
            "ens_mlp_c1_rcg_stand", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_rcg_lr3e4",
            "ens_mlp_c1_geninit_rcg", "ens_mlp_rcg_valt", "ens3_c1s_rcg100", "ens3_c1f_rcg100",
            "ens_lda_mlp_rcg100", "ens_mlp_bb2_100",
        )
    }

    def _c1_share(c1_key, gen_key):
        ratios = [
            (r["models"]["mlp_p64_val_wd"]["human_ce"] - r["models"][c1_key]["human_ce"])
            / max(r["models"]["mlp_p64_val_wd"]["human_ce"] - r["models"][gen_key]["human_ce"], 1e-9)
            for r in seed_records
        ]
        return _mean_se(ratios)

    c1_shares = {
        "rcg_stand": _c1_share("ens_mlp_c1_rcg_stand", "ens_mlp_rcg_valt"),
        "rcg_fused": _c1_share("ens_mlp_c1_rcg_fused", "ens_mlp_rcg_valt"),
        "rcg_lr3e4": _c1_share("ens_mlp_c1_rcg_lr3e4", "ens_mlp_rcg_valt"),
        "bb2_stand": _c1_share("ens_mlp_c1_bb2_stand", "ens_mlp_bb2_100"),
        "bb2_fused": _c1_share("ens_mlp_c1_bb2_fused", "ens_mlp_bb2_100"),
        "cif45k_fused_vs_rcg": _c1_share("ens_mlp_c1_cif45k_fused", "ens_mlp_rcg_valt"),
        "cif45k_fused_vs_bb2": _c1_share("ens_mlp_c1_cif45k_fused", "ens_mlp_bb2_100"),
        "rand_fused": _c1_share("ens_mlp_c1_rand_fused", "ens_mlp_rcg_valt"),
    }

    fig2_se = {}
    for mk in (
        "ens_mlp_lorace_wide_rcg", "ens_mlp_ddae_wide_rcg", "ens_all8_discrim",
        "ens_mlp_qda", "ens_mlp_diag_gauss", "ens_mlp_knn_dens",
        "ens_mlp_c1_rand_fused", "ens_mlp_c1_cif45k_fused", "ens_mlp_c1_bb2_fused",
        "ens_mlp_c1_geninit_rcg", "ens_mlp_rcg_valt", "ens_mlp_c1_rcg_fused", "ens3_c1f_rcg100",
        "ens_mlp_rand100", "ens_mlp_rcg600", "ens_mlp_dae_cif45k_m25", "ens_mlp_diff_cif45k_100",
        "ens_mlp_vae_in1k_elbo", "ens_mlp_dae_in1k_m25", "ens_mlp_bb2_100", "ens_mlp_rcg100",
    ):
        diffs = [r["models"]["mlp_p64_val_wd"]["human_ce"] - r["models"][mk]["human_ce"] for r in seed_records]
        fig2_se[mk] = _mean_se(diffs)
    for dtag in ("exact", "rand_p64", "diff_cif45k_p64", "bb2_p64", "rcg_p64"):
        diffs_b = [r["models"][f"{dtag}_val_t_bias"]["human_ce"] - r["models"][f"{dtag}_vw_bias"]["human_ce"] for r in seed_records]
        fig2_se[f"{dtag}_bias_gain"] = _mean_se(diffs_b)
    # Zero-human RCG paired SE vs fixed-wd MLP
    zh_diffs = [r["models"]["zh_mlp"]["human_ce"] - r["models"]["zh_mlp_rcg_valt"]["human_ce"] for r in seed_records]
    fig2_se["zh_mlp_rcg_valt_vs_zh_mlp"] = _mean_se(zh_diffs)

    hyper_audit = {
        "selected_fuse_t": [r["selected_fuse_t"] for r in seed_records],
        "selected_sm_wd": [r["meta16"]["selected_sm_wd"] for r in seed_records],
        "selected_mlp_wd": [r["meta16"]["selected_mlp_wd"] for r in seed_records],
        "selected_lda_shrink": [r["meta16"]["selected_lda_shrink"] for r in seed_records],
        "selected_pca_k": [r["meta16"]["selected_pca_k"] for r in seed_records],
        "ddae_wide_rcg_cfg": [r["meta19"]["ddae_wide_rcg_cfg"] for r in seed_records],
        "lorace_wide_rcg_cfg": [r["meta19"]["lorace_wide_rcg_cfg"] for r in seed_records],
        "ddae_wide_bb2_cfg": [r["meta19"]["ddae_wide_bb2_cfg"] for r in seed_records],
        "lorace_wide_bb2_cfg": [r["meta19"]["lorace_wide_bb2_cfg"] for r in seed_records],
        "c1_rcg_stand_cfg": [r["meta19"]["c1_rcg_val_cfg"] for r in seed_records],
        "c1_geninit_rcg_cfg": [r["meta19"]["c1_geninit_rcg_cfg"] for r in seed_records],
        "c1_rcg_fused_cfg": [r["meta20f"]["c1_rcg_fused_cfg"] for r in seed_records],
        "c1_bb2_fused_cfg": [r["meta20f"]["c1_bb2_fused_cfg"] for r in seed_records],
        "c1_cif45k_stand_cfg": [r["meta21c"]["c1_cif45k_val_cfg"] for r in seed_records],
        "c1_cif45k_fused_cfg": [r["meta21c"]["c1_cif45k_fused_cfg"] for r in seed_records],
        "c1_rand_stand_cfg": [r["meta20r"]["c1_rand_val_cfg"] for r in seed_records],
        "c1_rand_fused_cfg": [r["meta20r"]["c1_rand_fused_cfg"] for r in seed_records],
    }

    # Case-study extraction on 2,000-trial regime (reproducible selection from test_idx)
    case_studies = None
    if extract_case_studies:
        pm_mean = np.mean(cs_probs_mlp, axis=0)
        ph_mean = np.mean(cs_probs_hyb, axis=0)
        pp_mean = np.mean(cs_probs_proto, axis=0)
        pc1_mean = np.mean(cs_probs_c1f, axis=0)
        y_t_ref = y_te[test_idx_ref]
        p_hum_t = p_hum[test_idx_ref]
        idx_te_arr = np.arange(len(y_t_ref))
        hum_agree = p_hum_t[idx_te_arr, y_t_ref]
        mlp_wrong_all = (pm_mean.argmax(1) != y_t_ref)
        proto_wrong_all = (pp_mean.argmax(1) != y_t_ref)
        hyb_right_all = (ph_mean.argmax(1) == y_t_ref)
        c1_right_all = (pc1_mean.argmax(1) == y_t_ref)
        gain_p = ph_mean[idx_te_arr, y_t_ref] - pm_mean[idx_te_arr, y_t_ref]

        # 4 diverse rescued atypical photos (proto-wrong, MLP-wrong, hybrid & C1-right, human agree >= 0.85)
        rescued = []
        used_cls = set()
        cand = np.where(proto_wrong_all & mlp_wrong_all & hyb_right_all & c1_right_all & (hum_agree >= 0.85))[0]
        cand = cand[np.argsort(-gain_p[cand])]
        for li in cand:
            c = int(y_t_ref[li])
            if c in used_cls:
                continue
            used_cls.add(c)
            gi = int(test_idx_ref[li])
            rescued.append({
                "global_test_idx": gi,
                "local_test_idx": int(li),
                "true_class": CIFAR_CLASS_NAMES[c],
                "mlp_pred": CIFAR_CLASS_NAMES[int(pm_mean[li].argmax())],
                "proto_pred": CIFAR_CLASS_NAMES[int(pp_mean[li].argmax())],
                "human_agree_pct": round(float(hum_agree[li] * 100.0), 1),
                "mlp_p_true": round(float(pm_mean[li, c]), 3),
                "hyb_p_true": round(float(ph_mean[li, c]), 3),
                "c1_p_true": round(float(pc1_mean[li, c]), 3),
                "z_rt": round(float(rt_te_ref[li]), 2),
                "median_rt_ms": round(float(med_rt_ms[gi]), 0) if med_rt_ms is not None else None,
            })
            if len(rescued) == 4:
                break

        # 3 matched-confidence familiarity-RT pairs (same class, BOTH high MLP p_true >= 0.92 & human agree >= 0.94)
        atyp_pct = rankdata(uncond_c45_te) / len(uncond_c45_te)
        fam_pairs = []
        for target_cls in (1, 3, 5, 7, 0, 9):  # auto, cat, dog, horse, plane, truck
            mask_c = (y_t_ref == target_cls) & (pm_mean[idx_te_arr, target_cls] >= 0.92) & (hum_agree >= 0.94)
            hi_fam = np.where(mask_c & (atyp_pct <= 0.12) & (rt_te_ref <= -0.30))[0]
            lo_fam = np.where(mask_c & (atyp_pct >= 0.90) & (rt_te_ref >= 0.45))[0]
            if len(hi_fam) == 0 or len(lo_fam) == 0:
                continue
            i_fast = hi_fam[np.argmin(atyp_pct[hi_fam] + 0.3 * rt_te_ref[hi_fam])]
            i_slow = lo_fam[np.argmax(atyp_pct[lo_fam] + 0.3 * rt_te_ref[lo_fam])]
            def _pack(li):
                gi = int(test_idx_ref[li])
                return {
                    "global_test_idx": gi,
                    "true_class": CIFAR_CLASS_NAMES[target_cls],
                    "mlp_p_true": round(float(pm_mean[li, target_cls]), 3),
                    "human_agree_pct": round(float(hum_agree[li] * 100.0), 1),
                    "atyp_percentile": round(float(atyp_pct[li] * 100.0), 1),
                    "z_rt": round(float(rt_te_ref[li]), 2),
                    "median_rt_ms": round(float(med_rt_ms[gi]), 0) if med_rt_ms is not None else None,
                }
            fam_pairs.append({"class": CIFAR_CLASS_NAMES[target_cls], "typical_fast": _pack(i_fast), "atypical_slow": _pack(i_slow)})
            if len(fam_pairs) == 3:
                break

        case_studies = {"rescued_atypical": rescued, "matched_conf_familiarity_pairs": fam_pairs}

    out = {
        "regime": regime, "n_seeds": n_seeds, "elapsed_sec": round(time.time() - t0, 1),
        "human_entropy_floor": round(hum_floor, 5), "reducible_gap_mlp": round(red_gap, 5),
        "gap_closure_pct": gap_closure, "c1_shares": c1_shares, "hyper_audit": hyper_audit,
        "low_level_corrs_uncond_cif45k": low_level_corrs,
        "models": summary_models, "tradeoff": summary_tradeoff, "unique_var_no1nn": summary_uv,
        "nonmodal_ctrl": summary_nonmodal, "disagree": summary_disagree,
        "atypicality": summary_atyp, "decomposition": summary_decomp,
        "beyond_lf_mlp": summary_beyond_lf,
        "paired_tests": {
            "f1_mechanism_16way": fam1,
            "f2_complementarity_26way": fam2,
            "f3_attribution_16way": fam3,
            "f4_zerohuman_and_tradeoff_17way": fam4,
            "f5_atypicality_and_margins_22way": fam5_atyp,
            "f6_jsd_specificity_8way": fam6_jsd,
        },
        "item_bootstrap": item_boot,
        "twoway_bootstrap": twoway_boot,
    }
    return out, fig2_se, case_studies


def main():
    z = np.load(CACHE_PATH)
    Z_pool = z["Z_tr"].astype(np.float64)
    y_pool = z["y_tr"].astype(np.int64)
    Z_te_all = z["Z_te"].astype(np.float64)
    y_te = z["y_te"].astype(np.int64)

    print("Computing static familiarity, same-45k controls, and low-level image stats...")
    static_fam = _compute_static_familiarity_baselines(Z_pool, y_pool, Z_te_all)
    same45k_fam = _compute_same45k_familiarity(Z_te_all)
    low_stats, _ = _compute_low_level_image_stats(y_te)
    uncond_npz = dict(np.load(os.path.join(ROOT, "results", "r21_uncond_scores.npz")))

    out5, se5, _ = analyze_regime("online_500", static_fam, same45k_fam, low_stats, uncond_npz, 5, extract_case_studies=False)
    out2, se2, case_studies = analyze_regime("online_2000", static_fam, same45k_fam, low_stats, uncond_npz, 5, extract_case_studies=True)

    grid_edges = _audit_grid_edges(out5["hyper_audit"], out2["hyper_audit"])
    out5["grid_edge_audit_pooled"] = grid_edges
    out2["grid_edge_audit_pooled"] = grid_edges

    for tag, obj in (("500", out5), ("2000", out2)):
        p = os.path.join(ROOT, "results", f"r22_c10_{tag}_complete.json")
        with open(p, "w") as f:
            json.dump(obj, f, indent=2)
        print(f"Saved {p} ({obj['elapsed_sec']}s)")

    with open(os.path.join(ROOT, "results", "r22_fig2_exact_paired_se.json"), "w") as f:
        json.dump({"500": se5, "2000": se2}, f, indent=2)
    with open(os.path.join(ROOT, "results", "r22_case_studies.json"), "w") as f:
        json.dump(case_studies, f, indent=2)

    print("\n=== KEY ROUND 22 VERIFICATION SUMMARY ===")
    for tag, o in (("500", out5), ("2000", out2)):
        print(f"\n--- Regime {tag} ---")
        f2 = o["paired_tests"]["f2_complementarity_26way"]
        f4 = o["paired_tests"]["f4_zerohuman_and_tradeoff_17way"]
        f5 = o["paired_tests"]["f5_atypicality_and_margins_22way"]
        for k in (
            "mlp_rcg_valt_minus_mlp_qda", "mlp_rcg_valt_minus_mlp_knn_dens",
            "mlp_c1_rand_fused_minus_mlp", "mlp_c1_cif45k_fused_minus_c1_rand_fused",
            "mlp_c1_bb2_fused_minus_c1_cif45k_fused", "mlp_c1_rcg_fused_minus_c1_bb2_fused",
            "ens3_c1f_rcg_minus_c1f_c1rand",
        ):
            v = f2[k]
            print(f"  F2 {k:42s}: {v['diff']:+.4f} p={v['p']:.5f} pH={v['p_holm']:.5f}")
        for mk in ("ens_mlp_qda", "ens_mlp_diag_gauss", "ens_mlp_knn_dens"):
            m = o["models"][mk]["human_ce"]
            print(f"  Classic density {mk:20s}: CE={m['mean']:.4f}+/-{m['se']:.4f}")
        for k in ("zh_mlp_c1_cif45k_minus_zh_c1_rand", "zh_mlp_c1_rcg_minus_zh_c1_cif45k"):
            v = f4[k]
            print(f"  F4 {k:42s}: {v['diff']:+.4f} p={v['p']:.5f} pH={v['p_holm']:.5f}")
        for k in (
            "eq_uncond_cif45k_vs_zero_zrt", "eq_uncond_cif45k_hum_vs_zero_zrt",
            "eq_uncond_cif45k_low_vs_zero_zrt", "eq_uncond_cif45k_given_same45k_vs_zero_zrt",
            "eq_nn10_45k_given_uncond_cif45k_vs_zero_zrt", "base_rcg100_marg_minus_mlp2_zrt",
        ):
            v = f5[k]
            print(f"  F5 {k:44s}: {v['diff']:+.4f} p={v['p']:.5f} pH={v['p_holm']:.5f}")
        for ak in (
            "eq_uncond_cif45k_atyp", "eq_uncond_cif45k_hum", "eq_uncond_cif45k_low",
            "eq_uncond_cif45k_hum_low", "eq_uncond_cif45k_given_same45k",
            "eq_uncond_cif45k_given_same45k_hum", "eq_nn1_cif45k_atyp", "eq_nn10_cif45k_atyp",
            "eq_gauss_uncond_45k_atyp", "eq_nn10_45k_given_uncond_cif45k",
            "eq_rcg100_given_uncond_rcg", "eq_rand100_atyp", "eq_c1_rand_atyp",
        ):
            v = o["atypicality"][ak]
            print(f"  RT {ak:36s}: zrt={v['zrt_rho']['mean']:+.4f} ent={v['ent_rho']['mean']:+.4f}")
    print("\nLow-level correlations with uncond_cif45k:", out2["low_level_corrs_uncond_cif45k"])
    print("\nFixed Grid Edge Audit (pooled 500+2000):", json.dumps(grid_edges, indent=2))
    print("\nCase Studies:", json.dumps(case_studies, indent=2))


if __name__ == "__main__":
    main()
