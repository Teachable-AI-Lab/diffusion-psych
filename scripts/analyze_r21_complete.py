"""Round 21 Complete Statistical, 4-Backbone Prior Ablation, & Post-Hoc RT Familiarity Audit.

Reads:
  - results/r16_scores_{500,2000}_s{0..4}.npz & r16_meta_*
  - results/r18_scores_{500,2000}_s{0..4}.npz & r18_meta_*
  - results/r19_scores_{500,2000}_s{0..4}.npz & r19_meta_*
  - results/r20_rand_scores_{500,2000}_s{0..4}.npz & r20_rand_meta_*
  - results/r20_fused_scores_{500,2000}_s{0..4}.npz & r20_fused_meta_*
  - results/r21_cif45k_scores_{500,2000}_s{0..4}.npz & r21_cif45k_meta_*
  - results/r21_uncond_scores.npz
  - results/in1k_train50k_moco_z.npy

Addresses every Round 18 Review A & Review B item:
  1. Complete 4-backbone C1 prior ablation: Random, Diff-CIFAR-45k (in-domain 9M), BB2 (In1k 9M), RCG (In1k 63M).
  2. Complete 3-weight null table atop MLP+C1_stand AND MLP+C1_fused (including +C1-Random & +C1-Diff-CIFAR-45k).
  3. Exact paired +/-SEM for ALL Fig. 2 bars including the 500 +10-bias bars (r21_fig2_exact_paired_se.json).
  4. Complete, equal-footing post-hoc exploratory RT atypicality audit (-max_c s = atypicality, positive rho =
     more atypical items slower) including Diff-CIFAR-45k, 1-NN to 5k CIFAR pool, class-agnostic & per-class
     shrunk Gaussians, Per-Class AE, VAE-In1k, RCG, BB2, Exact KDE (t=400 & t=100), equal-footing GCM & Prototype,
     C1 variants, Frozen unconditional priors, 1-NN to 50k ImageNet, RCG logsumexp/mean, AND level/relative
     decomposition showing why C1's raw -max reflects its 11-14x level-to-spread ratio rather than discarding level.
  5. Matched relative-margin contrasts for BOTH RCG and C1_fus (including C1_fus > RCG at 2,000, p_Holm = .031).
  6. Two-way seed x item bootstrap (B=2,000) crossing both adapter-seed and item variance alongside seed paired t
     and item-only bootstrap.
  7. 100% programmatic grid-edge audit across ALL tuned dimensions of ALL tuned models.
"""
from __future__ import annotations

import json
import os
import sys
import time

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
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    CACHE_PATH,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
)
from scripts.run_r14_cifar10h_mechanisms import ALL_T_SUBSET, T_CURVE, _val_zscore  # noqa: E402
from scripts.run_r15_multiscale_audit import _partial_spearman  # noqa: E402


def _two_way_boot_ce_diff(ce_a_seeds: np.ndarray, ce_b_seeds: np.ndarray, B: int = 2000, seed: int = 20261221) -> dict:
    """Two-way bootstrap resampling BOTH the S=5 seeds AND N=8,000 items simultaneously."""
    S, N = ce_a_seeds.shape
    diff_mat = ce_a_seeds - ce_b_seeds  # (S, N)
    obs = float(diff_mat.mean())
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(B, dtype=np.float64)
    for b in range(B):
        s_idx = rng.integers(0, S, size=S)
        i_idx = rng.integers(0, N, size=N)
        boot_vals[b] = float(diff_mat[s_idx][:, i_idx].mean())
    se = float(np.std(boot_vals, ddof=1))
    z = obs / se if se > 1e-12 else 0.0
    p_b = float(2.0 * min(np.mean(boot_vals <= 0.0), np.mean(boot_vals >= 0.0)))
    return {
        "diff": round(obs, 6),
        "boot_se": round(se, 6),
        "ci_lo": round(float(np.percentile(boot_vals, 2.5)), 6),
        "ci_hi": round(float(np.percentile(boot_vals, 97.5)), 6),
        "boot_z": round(z, 2),
        "boot_p": round(p_b, 5),
    }


def _two_way_boot_partial_rho(x_seeds: list[np.ndarray], y_vec: np.ndarray, cov_seeds: list[np.ndarray], B: int = 2000, seed: int = 20261222) -> dict:
    """Two-way bootstrap crossing seed choice and item resampling for partial Spearman rho."""
    S = len(x_seeds)
    N = len(y_vec)
    ry = rankdata(y_vec).astype(np.float64)
    ex_list, ey_list = [], []
    obs_list = []
    for s in range(S):
        rx = rankdata(x_seeds[s]).astype(np.float64)
        X = np.column_stack([np.ones(N, dtype=np.float64), cov_seeds[s]])
        bx, _, _, _ = np.linalg.lstsq(X, rx, rcond=None)
        by, _, _, _ = np.linalg.lstsq(X, ry, rcond=None)
        ex = rx - X @ bx
        ey = ry - X @ by
        ex_list.append(ex)
        ey_list.append(ey)
        obs_list.append(float(pearsonr(ex, ey).statistic))
    ex_arr = np.stack(ex_list, axis=0)  # (S, N)
    ey_arr = np.stack(ey_list, axis=0)
    obs = float(np.mean(obs_list))
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(B, dtype=np.float64)
    for b in range(B):
        s_idx = rng.integers(0, S, size=S)
        i_idx = rng.integers(0, N, size=N)
        ex_b = ex_arr[s_idx][:, i_idx]
        ey_b = ey_arr[s_idx][:, i_idx]
        ex_c = ex_b - ex_b.mean(axis=1, keepdims=True)
        ey_c = ey_b - ey_b.mean(axis=1, keepdims=True)
        rs = np.sum(ex_c * ey_c, axis=1) / (np.sqrt(np.sum(ex_c ** 2, axis=1) * np.sum(ey_c ** 2, axis=1)) + 1e-12)
        boot_vals[b] = float(rs.mean())
    se = float(np.std(boot_vals, ddof=1))
    z = obs / se if se > 1e-12 else 0.0
    p_b = float(2.0 * min(np.mean(boot_vals <= 0.0), np.mean(boot_vals >= 0.0)))
    return {
        "obs": round(obs, 5),
        "boot_se": round(se, 5),
        "ci_lo": round(float(np.percentile(boot_vals, 2.5)), 5),
        "ci_hi": round(float(np.percentile(boot_vals, 97.5)), 5),
        "boot_z": round(z, 2),
        "boot_p": round(p_b, 5),
    }


def _compute_static_familiarity_baselines(Z_pool: np.ndarray, y_pool: np.ndarray, Z_te_all: np.ndarray) -> dict[str, np.ndarray]:
    """Compute training-free in-domain & ImageNet familiarity baselines (higher = MORE atypical)."""
    # 1. 1-NN L2 distance to 5,000 CIFAR pool (chunked for low memory)
    N_te = Z_te_all.shape[0]
    pool_sq = np.sum(Z_pool ** 2, axis=1)[None, :]  # (1, 5000)
    nn1_cif5k = np.empty(N_te, dtype=np.float64)
    for i in range(0, N_te, 1000):
        zb = Z_te_all[i:i + 1000]
        d2 = np.sum(zb ** 2, axis=1, keepdims=True) + pool_sq - 2.0 * (zb @ Z_pool.T)
        nn1_cif5k[i:i + 1000] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))

    # 2. Class-agnostic Gaussian Mahalanobis distance on 5,000 CIFAR pool (0.10 shrunk covariance)
    mu = Z_pool.mean(axis=0)
    Xc = Z_pool - mu
    cov = (Xc.T @ Xc) / len(Z_pool)
    lam = 0.10
    tr_d = float(np.trace(cov) / cov.shape[0])
    cov_s = (1.0 - lam) * cov + lam * tr_d * np.eye(cov.shape[0])
    prec = np.linalg.inv(cov_s)
    diff = Z_te_all - mu
    gauss_uncond_5k = np.sum((diff @ prec) * diff, axis=1)

    # 3. Per-class Gaussian min Mahalanobis on 5,000 CIFAR pool (shared 0.10 shrunk within-class cov)
    mus = np.stack([Z_pool[y_pool == c].mean(axis=0) for c in range(10)], axis=0)
    Xw = Z_pool - mus[y_pool]
    cov_w = (Xw.T @ Xw) / len(Z_pool)
    tr_w = float(np.trace(cov_w) / cov_w.shape[0])
    cov_ws = (1.0 - lam) * cov_w + lam * tr_w * np.eye(cov_w.shape[0])
    prec_w = np.linalg.inv(cov_ws)
    d_cls = np.empty((N_te, 10), dtype=np.float64)
    for c in range(10):
        dc = Z_te_all - mus[c]
        d_cls[:, c] = np.sum((dc @ prec_w) * dc, axis=1)
    gauss_perclass_5k = d_cls.min(axis=1)

    # 4. 1-NN L2 distance to 50,000 ImageNet train embeddings (if present)
    in1k_path = os.path.join(ROOT, "results", "in1k_train50k_moco_z.npy")
    nn1_in1k50k = None
    if os.path.exists(in1k_path):
        Z_in1k = np.load(in1k_path).astype(np.float32)
        in1k_sq = np.sum(Z_in1k ** 2, axis=1)[None, :]  # (1, 50000)
        nn1_in1k50k = np.full(N_te, np.inf, dtype=np.float64)
        Z_te_f32 = Z_te_all.astype(np.float32)
        for j in range(0, len(Z_in1k), 5000):
            zb_ref = Z_in1k[j:j + 5000]
            sq_ref = in1k_sq[:, j:j + 5000]
            for i in range(0, N_te, 1000):
                zb = Z_te_f32[i:i + 1000]
                d2 = np.sum(zb ** 2, axis=1, keepdims=True) + sq_ref - 2.0 * (zb @ zb_ref.T)
                nn1_in1k50k[i:i + 1000] = np.minimum(nn1_in1k50k[i:i + 1000], np.sqrt(np.maximum(d2.min(axis=1), 0.0)))

    return {
        "nn1_cif5k": nn1_cif5k,
        "gauss_uncond_5k": gauss_uncond_5k,
        "gauss_perclass_5k": gauss_perclass_5k,
        "nn1_in1k50k": nn1_in1k50k,
    }


def _compute_seed_perclass_gauss(Z_pool: np.ndarray, y_pool: np.ndarray, Z_te: np.ndarray, regime: str, seed_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-class and class-agnostic shrunk Gaussian Mahalanobis trained ONLY on each seed's 500/2,000 subsample."""
    n_per_class, seed_base = (50, 95000) if regime == "online_500" else (200, 96000)
    rng = np.random.default_rng(seed_base + seed_idx)
    sel = np.concatenate([rng.choice(np.where(y_pool == c)[0], size=n_per_class, replace=False) for c in range(10)])
    rng.shuffle(sel)
    Z_tr, y_tr = Z_pool[sel], y_pool[sel]
    lam = 0.10
    # Class-agnostic on seed subsample
    mu = Z_tr.mean(axis=0)
    Xc = Z_tr - mu
    cov = (Xc.T @ Xc) / len(Z_tr)
    cov_s = (1.0 - lam) * cov + lam * float(np.trace(cov) / cov.shape[0]) * np.eye(cov.shape[0])
    prec = np.linalg.inv(cov_s)
    d_un = np.sum(((Z_te - mu) @ prec) * (Z_te - mu), axis=1)
    # Per-class on seed subsample
    mus = np.stack([Z_tr[y_tr == c].mean(axis=0) for c in range(10)], axis=0)
    Xw = Z_tr - mus[y_tr]
    cov_w = (Xw.T @ Xw) / len(Z_tr)
    cov_ws = (1.0 - lam) * cov_w + lam * float(np.trace(cov_w) / cov_w.shape[0]) * np.eye(cov_w.shape[0])
    prec_w = np.linalg.inv(cov_ws)
    d_cls = np.empty((len(Z_te), 10), dtype=np.float64)
    for c in range(10):
        dc = Z_te - mus[c]
        d_cls[:, c] = np.sum((dc @ prec_w) * dc, axis=1)
    return d_un, d_cls.min(axis=1)


def analyze_regime(regime: str, static_fam: dict, uncond_npz: dict, n_seeds: int = 5):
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
    mean_z_rt = np.load(RT_CLEAN_PATH)["mean_z_log_rt"].astype(np.float64)

    tag_reg = "500" if regime == "online_500" else "2000"
    seed_records = []
    item_ce_accum: dict[str, list[np.ndarray]] = {}
    resid_accum: dict[str, list[np.ndarray]] = {}
    atyp_vec_accum: dict[str, list[np.ndarray]] = {}
    jsd_vec_accum: dict[str, list[np.ndarray]] = {}
    cov_eq_accum: list[np.ndarray] = []
    cov_strict_accum: list[np.ndarray] = []
    cov_disagree_accum: list[np.ndarray] = []
    val_idx_ref, test_idx_ref = None, None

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

        # 1. Single controls + R19/R20/R21 controls (incl. C1 on all 4 backbones!)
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

        # 5. Matched Ensembles (4-Backbone C1 Ablation + Complete 3-Weight Null Table!)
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
            # 4-Backbone C1 prior ablation: Random, Diff-CIFAR-45k, BB2, RCG!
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
            # Complete 3-weight null tables atop BOTH MLP+C1_stand AND MLP+C1_fused (incl. +C1-Random!)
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
            # Disjoint 2x2 + Non-Denoising VAE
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

        # 9B. POST-HOC EXPLORATORY RT ATYPICALITY & LEVEL/RELATIVE DECOMPOSITION (EQUAL FOOTING!)
        # cov_eq: discriminative covariates ONLY (NO GCM/Prototype max sim so every density/familiarity model is on equal footing!)
        cov_eq = np.column_stack([
            rankdata(zn_te), rankdata(_p_margin(p_m1)), rankdata(e_m1), corr_m1,
            rankdata(_p_margin(p_m2)), rankdata(e_m2), rankdata(e_lda), rankdata(e_sm),
            cls_dum,
        ])
        cov_strict = np.column_stack([
            cov_eq,
            rankdata(_raw_max(_get("prototype")[test_idx])),
            rankdata(_raw_max(_get("gcm_val")[test_idx])),
        ])
        cov_base_m1 = np.column_stack([rankdata(_p_margin(p_m1)), rankdata(e_m1), corr_m1, cls_dum])
        cov_eq_accum.append(cov_eq)
        cov_strict_accum.append(cov_strict)

        # Static & seed-specific familiarity vectors (higher = MORE atypical, so positive rho = atypical items slower!)
        nn1_cif5k_te = static_fam["nn1_cif5k"][test_idx]
        gauss_un_5k_te = static_fam["gauss_uncond_5k"][test_idx]
        gauss_pc_5k_te = static_fam["gauss_perclass_5k"][test_idx]
        nn1_in1k_te = static_fam["nn1_in1k50k"][test_idx] if static_fam["nn1_in1k50k"] is not None else np.zeros(len(test_idx))
        gauss_un_seed_te, gauss_pc_seed_te = _compute_seed_perclass_gauss(Z_pool, y_pool, Z_te_all[test_idx], regime, s)

        # Unconditional frozen prior atypicality (-s0(z; t=100))
        uncond_rcg_te = -uncond_npz["uncond_rcg_t100"][test_idx].astype(np.float64)
        uncond_bb2_te = -uncond_npz["uncond_bb2_t100"][test_idx].astype(np.float64)
        uncond_cif45k_te = -uncond_npz["uncond_diff_cif45k_t100"][test_idx].astype(np.float64)
        uncond_rand_te = -uncond_npz["uncond_rand_t100"][test_idx].astype(np.float64)

        cov_eq_plus_nn1 = np.column_stack([cov_eq, rankdata(nn1_cif5k_te)])
        cov_eq_plus_cif45k = np.column_stack([cov_eq, rankdata(-_raw_max(_get("diff_cif45k_p64_t100")[test_idx]))])
        cov_eq_plus_uncond_rcg = np.column_stack([cov_eq, rankdata(uncond_rcg_te)])
        cov_strict_plus_nn1 = np.column_stack([cov_strict, rankdata(nn1_cif5k_te)])
        cov_strict_plus_cif45k = np.column_stack([cov_strict, rankdata(-_raw_max(_get("diff_cif45k_p64_t100")[test_idx]))])

        # Helper for atypicality (-max_c s) and relative-margin (-margin)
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
            # --- Equal-footing discriminative covariates (cov_eq): ALL models directly comparable! ---
            "eq_diff_cif45k_atyp": (-_raw_max(sc_cif45k), cov_eq),
            "eq_uncond_cif45k_atyp": (uncond_cif45k_te, cov_eq),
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
            # Conditioning RCG on in-domain familiarity controls
            "eq_rcg100_given_nn1": (-_raw_max(sc_rcg100), cov_eq_plus_nn1),
            "eq_rcg100_given_cif45k": (-_raw_max(sc_rcg100), cov_eq_plus_cif45k),
            "eq_rcg100_given_uncond_rcg": (-_raw_max(sc_rcg100), cov_eq_plus_uncond_rcg),
            # Relative margins on equal-footing cov_eq
            "eq_rcg100_marg": (-_raw_margin(sc_rcg100), cov_eq),
            "eq_c1_fused_marg": (-_raw_margin(sc_c1f), cov_eq),
            "eq_c1_cif45k_marg": (-_raw_margin(sc_c1c45), cov_eq),
            "eq_lorace_w_marg": (-_p_margin(probs_s["lorace_wide_rcg"]), cov_eq),
            "eq_ddae_w_marg": (-_p_margin(probs_s["ddae_wide_rcg_mlp"]), cov_eq),
            # --- Base covariates (for 2nd MLP seed comparison) ---
            "base_mlp2_marg": (-_p_margin(p_m2), cov_base_m1),
            "base_rcg100_marg": (-_raw_margin(sc_rcg100), cov_base_m1),
            "base_c1_fused_marg": (-_raw_margin(sc_c1f), cov_base_m1),
            # --- Strict covariates (cov_eq + Proto/GCM max, for exact continuity with R20) ---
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

        # 9C. Level vs. Relative Decomposition (Reviewer B's exact check!)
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
            lvl = -sc_m.mean(axis=1)                  # atypicality level (-mean_c s)
            rel = -(_raw_max(sc_m) - sc_m.mean(axis=1))  # relative atypicality -(max - mean)
            mrg = -_raw_margin(sc_m)                  # relative margin -(s_(1) - s_(2))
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

    # ================= SIX CLEAN, NON-REDUNDANT HOLM FAMILIES (100% PRINTED IN TABLES S2-S4!) =================

    # Family 1 (16-way): Standalone Mechanism & Gen vs Discrim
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

    # Family 2 (22-way): Hybrid Complementarity, 4-Backbone C1 Prior Ablation, & Matched 3-Weight Audit
    fam2 = _apply_holm({
        "mlp_rcg_valt_minus_mlp": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("mlp_p64_val_wd")),
        "mlp_rcg_valt_minus_all8_discrim": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_all8_discrim")),
        "lda_mlp_rcg100_minus_all8_discrim": _paired_ci(_ce("ens_lda_mlp_rcg100"), _ce("ens_all8_discrim")),
        "mlp_rcg_valt_minus_mlp_ddae_wide": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_ddae_wide_rcg")),
        "mlp_rcg_valt_minus_mlp_lorace_wide": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_lorace_wide_rcg")),
        # 4-Backbone C1 Prior Ablation: Random, Diff-CIFAR-45k, BB2, RCG!
        "mlp_c1_rand_fused_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rand_fused"), _ce("mlp_p64_val_wd")),
        "mlp_c1_cif45k_fused_minus_mlp": _paired_ci(_ce("ens_mlp_c1_cif45k_fused"), _ce("mlp_p64_val_wd")),
        "mlp_c1_cif45k_fused_minus_c1_rand_fused": _paired_ci(_ce("ens_mlp_c1_cif45k_fused"), _ce("ens_mlp_c1_rand_fused")),
        "mlp_c1_bb2_fused_minus_c1_cif45k_fused": _paired_ci(_ce("ens_mlp_c1_bb2_fused"), _ce("ens_mlp_c1_cif45k_fused")),
        "mlp_c1_rcg_fused_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rcg_fused"), _ce("mlp_p64_val_wd")),
        "mlp_c1_rcg_fused_minus_c1_rand_fused": _paired_ci(_ce("ens_mlp_c1_rcg_fused"), _ce("ens_mlp_c1_rand_fused")),
        "mlp_c1_bb2_fused_minus_c1_rand_fused": _paired_ci(_ce("ens_mlp_c1_bb2_fused"), _ce("ens_mlp_c1_rand_fused")),
        "mlp_c1_rcg_lr3e4_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rcg_lr3e4"), _ce("mlp_p64_val_wd")),
        "mlp_rcg_valt_minus_c1_rcg_fused": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_c1_rcg_fused")),
        "mlp_rcg_valt_minus_c1_geninit": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_c1_geninit_rcg")),
        "mlp_bb2_100_minus_c1_bb2_fused": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_c1_bb2_fused")),
        # Matched 3-weight null table atop MLP+C1_stand & MLP+C1_fused
        "ens3_c1s_rcg_minus_c1s": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens_mlp_c1_rcg_stand")),
        "ens3_c1s_rcg_minus_c1s_lda": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens3_c1s_lda")),
        "ens3_c1s_rcg_minus_c1s_ddae": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens3_c1s_ddae")),
        "ens3_c1f_rcg_minus_c1f": _paired_ci(_ce("ens3_c1f_rcg100"), _ce("ens_mlp_c1_rcg_fused")),
        "ens3_c1f_rcg_minus_c1f_lda": _paired_ci(_ce("ens3_c1f_rcg100"), _ce("ens3_c1f_lda")),
        "ens3_c1f_c1rand_minus_c1f": _paired_ci(_ce("ens3_c1f_c1rand"), _ce("ens_mlp_c1_rcg_fused")),
    })

    # Family 3 (16-way): Disjoint 2x2 + VAE Attribution & Negative Controls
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

    # Family 4 (15-way): Zero-Human Pipeline, Alignment, & Prototype Trade-Off
    fam4 = _apply_holm({
        "zh_mlp_rcg_valt_minus_zh_mlp": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp")),
        "zh_mlp_rcg_valt_minus_zh_c1_fused": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp_c1_rcg_fused")),
        "zh_mlp_c1_fused_minus_zh_c1_rand": _paired_ci(_ce("zh_mlp_c1_rcg_fused"), _ce("zh_mlp_c1_rand_fused")),
        "zh_mlp_c1_cif45k_minus_zh_mlp": _paired_ci(_ce("zh_mlp_c1_cif45k_fused"), _ce("zh_mlp")),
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

    # Family 5 (16-way, Post-Hoc Exploratory): Equal-Footing In-Domain Atypicality & Boundary Margins on Held-Out z-RT!
    fam5_atyp = _apply_holm({
        # Equal-footing cov_eq (discriminative covariates only: ALL models on exact same footing!)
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
        # Matched relative-margin comparisons (both RCG and C1_fus!)
        "eq_rcg100_marg_minus_c1_fused_zrt": _paired_ci(_at("eq_rcg100_marg"), _at("eq_c1_fused_marg")),
        "eq_rcg100_marg_minus_lorace_w_zrt": _paired_ci(_at("eq_rcg100_marg"), _at("eq_lorace_w_marg")),
        "eq_c1_fused_marg_minus_lorace_w_zrt": _paired_ci(_at("eq_c1_fused_marg"), _at("eq_lorace_w_marg")),
        "base_c1_fused_marg_minus_mlp2_zrt": _paired_ci(_at("base_c1_fused_marg"), _at("base_mlp2_marg")),
    })

    # Family 6 (8-way): Honest JSD Disagreement Specificity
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

    # ================= ITEM-LEVEL & TWO-WAY (SEED x ITEM) BOOTSTRAPS =================
    rng_b = np.random.default_rng(20261212)
    N_te = len(test_idx_ref)
    B = 2000
    boot_idx = rng_b.integers(0, N_te, size=(B, N_te))
    avg_ce = {mk: np.mean(vs, axis=0) for mk, vs in item_ce_accum.items()}
    p_hum_te = p_hum[test_idx_ref]
    hum_ent_te = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
    rt_te_ref = mean_z_rt[test_idx_ref]
    avg_cov_eq = np.mean(cov_eq_accum, axis=0)
    avg_cov_dis = np.mean(cov_disagree_accum, axis=0)

    item_boot = {}
    twoway_boot = {}
    for k, ma, mb in [
        ("mlp_rcg_valt_minus_mlp", "ens_mlp_rcg_valt", "mlp_p64_val_wd"),
        ("mlp_rcg_valt_minus_all8", "ens_mlp_rcg_valt", "ens_all8_discrim"),
        ("mlp_c1_rcg_fused_minus_c1_rand", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_rand_fused"),
        ("mlp_c1_cif45k_fused_minus_c1_rand", "ens_mlp_c1_cif45k_fused", "ens_mlp_c1_rand_fused"),
        ("mlp_c1_bb2_fused_minus_c1_cif45k", "ens_mlp_c1_bb2_fused", "ens_mlp_c1_cif45k_fused"),
        ("mlp_rcg_valt_minus_c1_fused", "ens_mlp_rcg_valt", "ens_mlp_c1_rcg_fused"),
        ("ens3_c1s_rcg_minus_c1s", "ens3_c1s_rcg100", "ens_mlp_c1_rcg_stand"),
        ("ens3_c1f_rcg_minus_c1f", "ens3_c1f_rcg100", "ens_mlp_c1_rcg_fused"),
        ("zh_mlp_rcg_valt_minus_zh_mlp", "zh_mlp_rcg_valt", "zh_mlp"),
    ]:
        item_boot[k] = _item_bootstrap_diff_v2(avg_ce[ma], avg_ce[mb], boot_idx)
        twoway_boot[k] = _two_way_boot_ce_diff(np.stack(item_ce_accum[ma], axis=0), np.stack(item_ce_accum[mb], axis=0))

    avg_atyp = {ak: np.mean(vs, axis=0) for ak, vs in atyp_vec_accum.items()}
    avg_jsd = {dm: np.mean(vs, axis=0) for dm, vs in jsd_vec_accum.items()}
    for ak in ("eq_diff_cif45k_atyp", "eq_nn1_cif5k_atyp", "eq_gauss_uncond_5k_atyp", "eq_rcg100_atyp", "eq_vae_elbo_atyp", "eq_gcm_atyp"):
        item_boot[ak] = _item_boot_partial_rho(avg_atyp[ak], rt_te_ref, avg_cov_eq, boot_idx)
        twoway_boot[ak] = _two_way_boot_partial_rho(atyp_vec_accum[ak], rt_te_ref, cov_eq_accum)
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

    # Exact paired SEs for ALL Fig. 2 bars (including 500 +10-bias bars!)
    fig2_se = {}
    for mk in (
        "ens_mlp_lorace_wide_rcg", "ens_mlp_ddae_wide_rcg", "ens_all8_discrim",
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

    out = {
        "regime": regime, "n_seeds": n_seeds, "elapsed_sec": round(time.time() - t0, 1),
        "human_entropy_floor": round(hum_floor, 5), "reducible_gap_mlp": round(red_gap, 5),
        "gap_closure_pct": gap_closure, "c1_shares": c1_shares, "hyper_audit": hyper_audit,
        "models": summary_models, "tradeoff": summary_tradeoff, "unique_var_no1nn": summary_uv,
        "nonmodal_ctrl": summary_nonmodal, "disagree": summary_disagree,
        "atypicality": summary_atyp, "decomposition": summary_decomp,
        "beyond_lf_mlp": summary_beyond_lf,
        "paired_tests": {
            "f1_mechanism_16way": fam1,
            "f2_complementarity_22way": fam2,
            "f3_attribution_16way": fam3,
            "f4_zerohuman_and_tradeoff_15way": fam4,
            "f5_atypicality_and_margins_16way": fam5_atyp,
            "f6_jsd_specificity_8way": fam6_jsd,
        },
        "item_bootstrap": item_boot,
        "twoway_bootstrap": twoway_boot,
    }
    out_path = os.path.join(ROOT, "results", f"r21_c10_{tag_reg}_complete.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n================ ROUND 21 {regime} (N={n_seeds}, {out['elapsed_sec']}s) -> {out_path} ================")
    for k in (
        "mlp_p64_val_wd", "ens_all8_discrim",
        "ens_mlp_c1_rand_fused", "ens_mlp_c1_cif45k_fused", "ens_mlp_c1_bb2_fused",
        "ens_mlp_c1_rcg_stand", "ens_mlp_c1_rcg_fused", "ens_mlp_rcg_valt",
        "ens3_c1f_rcg100", "ens3_c1f_lda", "ens3_c1f_c1rand", "ens3_c1f_c1cif45k",
        "zh_mlp", "zh_mlp_c1_rand_fused", "zh_mlp_c1_cif45k_fused", "zh_mlp_c1_rcg_fused", "zh_mlp_rcg_valt",
    ):
        m = summary_models[k]
        print(f"  {k:26s}: CE={m['human_ce']['mean']:.4f}+/-{m['human_ce']['se']:.4f} acc={m['top1_acc']['mean']:.3f}")
    print("  F2 4-Backbone C1 Ablation Holm:")
    for k in ("mlp_c1_rand_fused_minus_mlp", "mlp_c1_cif45k_fused_minus_mlp", "mlp_c1_cif45k_fused_minus_c1_rand_fused",
              "mlp_c1_bb2_fused_minus_c1_cif45k_fused", "mlp_c1_rcg_fused_minus_c1_rand_fused", "ens3_c1f_c1rand_minus_c1f"):
        v = fam2[k]
        print(f"    {k:44s}: {v['diff']:+.4f} p={v['p']:.5f} pH={v['p_holm']:.5f}")
    print("  Equal-Footing RT Atypicality (cov_eq):")
    for ak in (
        "eq_diff_cif45k_atyp", "eq_uncond_cif45k_atyp", "eq_nn1_cif5k_atyp",
        "eq_gauss_uncond_5k_atyp", "eq_gauss_perclass_5k_atyp", "eq_ae_atyp",
        "eq_vae_elbo_atyp", "eq_rcg100_atyp", "eq_bb2_atyp", "eq_exact400_atyp",
        "eq_exact100_atyp", "eq_gcm_atyp", "eq_c1_fused_atyp", "eq_uncond_rcg_atyp",
        "eq_nn1_in1k50k_atyp", "eq_rcg100_given_nn1", "eq_rcg100_given_cif45k",
    ):
        v = summary_atyp[ak]["zrt_rho"]
        print(f"    {ak:32s}: rho={v['mean']:+.4f} +/- {v['se']:.4f}")
    return fig2_se


def main():
    z = np.load(CACHE_PATH)
    static_fam = _compute_static_familiarity_baselines(
        z["Z_tr"].astype(np.float64), z["y_tr"].astype(np.int64), z["Z_te"].astype(np.float64)
    )
    uncond_npz = dict(np.load(os.path.join(ROOT, "results", "r21_uncond_scores.npz")))
    se5 = analyze_regime("online_500", static_fam, uncond_npz, 5)
    se2 = analyze_regime("online_2000", static_fam, uncond_npz, 5)
    with open(os.path.join(ROOT, "results", "r21_fig2_exact_paired_se.json"), "w") as f:
        json.dump({"500": se5, "2000": se2}, f, indent=2)
    print("Saved results/r21_fig2_exact_paired_se.json")


if __name__ == "__main__":
    main()
