"""Round 20 Complete CPU Statistical & Cognitive Audit (N=5 seeds at BOTH 500 and 2,000 trials).

Reads:
  - results/r16_scores_{500,2000}_s{0..4}.npz & r16_meta_*
  - results/r18_scores_{500,2000}_s{0..4}.npz & r18_meta_*
  - results/r19_scores_{500,2000}_s{0..4}.npz & r19_meta_*
  - results/r20_rand_scores_{500,2000}_s{0..4}.npz & r20_rand_meta_*
  - results/r20_fused_scores_{500,2000}_s{0..4}.npz & r20_fused_meta_*

Addresses every Round 17 review item:
  1. Genuine 8-distinct-member All-8 Discriminative ensemble (replaces duplicate mlp_ens_0 with mlp_ens_2).
  2. Complete C1 attribution: standalone-val C1, matched lr=3e-4 C1, fused-val C1 (matching RCG's val-t
     selection rule!), AND C1 on the unpretrained Random backbone (isolating the pretrained diffusion prior).
  3. Complete matched 3-weight fusion null table atop MLP + C1 (RCG t=100 vs. C1-GenInit, LDA, BB2,
     DDAE-wide, LoRA+CE-wide, Softmax, 2nd MLP seed, C1-Random) with Holm tests.
  4. Non-redundant Family 2 (no duplicate val-t / t=100 rows) and complete 100%-printed Holm families.
  5. Complete honest JSD disagreement table (including 2nd MLP seed, RCG 8-scale, C1, C1-Random) with
     2,000-resample item-level bootstraps.
  6. Direct Cognitive Dissociation (Ashby et al., 1994 Boundary Distance vs. Nosofsky & Palmeri, 1997 EBRW /
     Rosch, 1975 Generative Density Typicality): tests absolute generative density (-max_c s_theta) and
     per-class reconstruction margin predicting human z-RT and entropy under ultra-strict covariates
     (||z||, MLP1+MLP2 margins & entropies, LDA & Softmax entropies, Prototype, GCM, correctness, class,
     plus Random t=100 density), with BOTH 2,000-resample item bootstraps AND 4,000/4,000 split-half
     confirmatory checks (H1 & H2)!
  7. Complete programmatic grid-edge audit across ALL hyperparameters (wd, lr, pca_k, passes, DDAE 4 pairs).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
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
    _item_bootstrap_rho_diff_v2,
)
from scripts.analyze_r18_complete import (  # noqa: E402
    _eval_sc_labelfit,
    _fit_nonmodal_only_test,
    _fit_nonneg_mix_targets,
)
from scripts.analyze_r19_complete import _jsd_rows, _ols_partial_beta, _val_ce_of_mix  # noqa: E402
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    CACHE_PATH,
    CLASS_NAMES,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
)
from scripts.run_r14_cifar10h_mechanisms import ALL_T_SUBSET, T_CURVE, _val_zscore  # noqa: E402
from scripts.run_r15_multiscale_audit import _partial_spearman, _row_centered_val_zscore  # noqa: E402


def _p_margin(p: np.ndarray) -> np.ndarray:
    ps = np.sort(p.astype(np.float64), axis=1)
    return ps[:, -1] - ps[:, -2]


def _raw_max(sc: np.ndarray) -> np.ndarray:
    return sc.max(axis=1).astype(np.float64)


def _raw_margin(sc: np.ndarray) -> np.ndarray:
    s = np.sort(sc.astype(np.float64), axis=1)
    return s[:, -1] - s[:, -2]


def _item_boot_partial_rho(x_vec: np.ndarray, y_vec: np.ndarray, cov_mat: np.ndarray, boot_idx: np.ndarray) -> dict:
    """Item-level bootstrap for partial Spearman rho (residualize ranks once, resample items B=2,000)."""
    rx = rankdata(x_vec).astype(np.float64)
    ry = rankdata(y_vec).astype(np.float64)
    X = np.column_stack([np.ones(len(rx), dtype=np.float64), cov_mat])
    bx, _, _, _ = np.linalg.lstsq(X, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(X, ry, rcond=None)
    ex = rx - X @ bx
    ey = ry - X @ by
    obs = float(pearsonr(ex, ey).statistic)
    # Vectorized Pearson r across B resamples
    ex_b = ex[boot_idx]
    ey_b = ey[boot_idx]
    ex_c = ex_b - ex_b.mean(axis=1, keepdims=True)
    ey_c = ey_b - ey_b.mean(axis=1, keepdims=True)
    num = np.sum(ex_c * ey_c, axis=1)
    den = np.sqrt(np.sum(ex_c ** 2, axis=1) * np.sum(ey_c ** 2, axis=1)) + 1e-12
    rs = num / den
    sd = float(np.std(rs, ddof=1))
    z = obs / sd if sd > 1e-12 else 0.0
    p_b = float(2.0 * min(np.mean(rs <= 0.0), np.mean(rs >= 0.0)))
    return {
        "obs": round(obs, 5),
        "ci_lo": round(float(np.percentile(rs, 2.5)), 5),
        "ci_hi": round(float(np.percentile(rs, 97.5)), 5),
        "boot_z": round(z, 2),
        "boot_p": round(p_b, 5),
        "p_lt_001": bool(p_b < 0.001),
    }


def _item_boot_partial_rho_diff(
    xa: np.ndarray, xb: np.ndarray, y_vec: np.ndarray, cov_mat: np.ndarray, boot_idx: np.ndarray
) -> dict:
    """Item-level bootstrap for difference between two partial Spearman rhos on identical items."""
    ry = rankdata(y_vec).astype(np.float64)
    X = np.column_stack([np.ones(len(ry), dtype=np.float64), cov_mat])
    by, _, _, _ = np.linalg.lstsq(X, ry, rcond=None)
    ey = ry - X @ by

    def _res(v):
        rv = rankdata(v).astype(np.float64)
        bv, _, _, _ = np.linalg.lstsq(X, rv, rcond=None)
        return rv - X @ bv

    ea, eb = _res(xa), _res(xb)
    obs = float(pearsonr(ea, ey).statistic - pearsonr(eb, ey).statistic)
    ey_b = ey[boot_idx]
    ey_c = ey_b - ey_b.mean(axis=1, keepdims=True)
    ey_n = np.sqrt(np.sum(ey_c ** 2, axis=1)) + 1e-12

    def _b_r(e):
        eb_m = e[boot_idx]
        ec = eb_m - eb_m.mean(axis=1, keepdims=True)
        return np.sum(ec * ey_c, axis=1) / (np.sqrt(np.sum(ec ** 2, axis=1)) * ey_n + 1e-12)

    diffs = _b_r(ea) - _b_r(eb)
    sd = float(np.std(diffs, ddof=1))
    z = obs / sd if sd > 1e-12 else 0.0
    p_b = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "diff": round(obs, 5),
        "ci_lo": round(float(np.percentile(diffs, 2.5)), 5),
        "ci_hi": round(float(np.percentile(diffs, 97.5)), 5),
        "boot_z": round(z, 2),
        "boot_p": round(p_b, 5),
        "p_lt_001": bool(p_b < 0.001),
    }


def analyze_regime(regime: str, n_seeds: int = 5):
    t0 = time.time()
    z = np.load(CACHE_PATH)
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
    item_ent_accum: dict[str, list[np.ndarray]] = {}
    resid_accum: dict[str, list[np.ndarray]] = {}
    typ_vec_accum: dict[str, list[np.ndarray]] = {}
    jsd_vec_accum: dict[str, list[np.ndarray]] = {}
    cov_strict_accum: list[np.ndarray] = []
    cov_plus_rand_accum: list[np.ndarray] = []
    cov_disagree_accum: list[np.ndarray] = []
    val_idx_ref, test_idx_ref = None, None

    for s in range(n_seeds):
        npz16 = np.load(os.path.join(ROOT, "results", f"r16_scores_{tag_reg}_s{s}.npz"))
        npz18 = np.load(os.path.join(ROOT, "results", f"r18_scores_{tag_reg}_s{s}.npz"))
        npz19 = np.load(os.path.join(ROOT, "results", f"r19_scores_{tag_reg}_s{s}.npz"))
        npz20r = np.load(os.path.join(ROOT, "results", f"r20_rand_scores_{tag_reg}_s{s}.npz"))
        npz20f = np.load(os.path.join(ROOT, "results", f"r20_fused_scores_{tag_reg}_s{s}.npz"))
        meta16 = json.load(open(os.path.join(ROOT, "results", f"r16_meta_{tag_reg}_s{s}.json")))
        meta18 = json.load(open(os.path.join(ROOT, "results", f"r18_meta_{tag_reg}_s{s}.json")))
        meta19 = json.load(open(os.path.join(ROOT, "results", f"r19_meta_{tag_reg}_s{s}.json")))
        meta20r = json.load(open(os.path.join(ROOT, "results", f"r20_rand_meta_{tag_reg}_s{s}.json")))
        meta20f = json.load(open(os.path.join(ROOT, "results", f"r20_fused_meta_{tag_reg}_s{s}.json")))

        val_idx = npz16["val_idx"]
        test_idx = npz16["test_idx"]
        val_idx_ref, test_idx_ref = val_idx, test_idx
        y_t = y_te[test_idx]
        p_hum_te = p_hum[test_idx]
        rt_te = mean_z_rt[test_idx]
        zn_te = znorm_all[test_idx]

        def _get(k: str) -> np.ndarray:
            for d_arr in (npz20f, npz20r, npz19, npz18, npz16):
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
            item_ent_accum.setdefault(name, []).append(m["_mod_ent"])

        def _rec_lf(name: str, sc: np.ndarray):
            m, p_te = _eval_sc_labelfit(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
            models_s[name] = {k: v for k, v in m.items() if not k.startswith("_")}
            probs_s[name] = p_te
            item_ce_accum.setdefault(name, []).append(m["_h_ce_vec"])
            item_ent_accum.setdefault(name, []).append(m["_mod_ent"])

        # 1. Single controls + R19 + R20 controls (incl. C1-Random & Fused-Val C1 & MLP seed 2!)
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
            # R19 controls
            "c1_rcg_val", "c1_rcg_lr3e4", "c1_geninit_rcg_val",
            "ddae_wide_rcg_mlp", "lorace_wide_rcg",
            "c1_bb2_val", "c1_bb2_lr3e4", "c1_geninit_bb2_val",
            "ddae_wide_bb2_mlp", "lorace_wide_bb2",
            # R20 C1-Random & Fused-Val C1!
            "c1_rand_val", "c1_rand_fused", "c1_rand_lr3e4", "c1_rand_lr3e4_fused",
            "c1_rcg_fused", "c1_rcg_lr3e4_fused", "c1_bb2_fused", "c1_bb2_lr3e4_fused",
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
            if dtag in ("exact", "rcg_p64", "bb2_p64", "diff_cif45k_p64"):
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

        # 5. Matched Ensembles (GENUINE 8-DISTINCT All-8 Discriminative + C1-Random + Fused-Val C1 + 3-Weight Null Table!)
        c1_std = _get("c1_rcg_val")
        c1_fus = _get("c1_rcg_fused")
        ens_specs = {
            "ens_mlp3": [mlp_sc, _get("mlp_ens_1"), _get("mlp_ens_2")],
            "ens_lda_mlp": [lda_sc, mlp_sc],
            # GENUINE 8 DISTINCT MEMBERS (replaces duplicate mlp_ens_0 with mlp_ens_2!)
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
            # Pure generative fusions
            "ens_mlp_rcg100": [mlp_sc, _get("rcg_p64_t100")],
            "ens_mlp_rcg2": [mlp_sc, _get("rcg_p64_t100"), _get("rcg_p64_t600")],
            "ens_mlp_rcg_all8": [mlp_sc] + [_get(f"rcg_p64_t{tv}") for tv in ALL_T_SUBSET],
            "ens_lda_mlp_rcg100": [lda_sc, mlp_sc, _get("rcg_p64_t100")],
            # Widened shared transfer
            "ens_mlp_ddae_wide_rcg": [mlp_sc, _get("ddae_wide_rcg_mlp")],
            "ens_mlp_lorace_wide_rcg": [mlp_sc, _get("lorace_wide_rcg")],
            "ens_mlp_ddae_wide_bb2": [mlp_sc, _get("ddae_wide_bb2_mlp")],
            "ens_mlp_lorace_wide_bb2": [mlp_sc, _get("lorace_wide_bb2")],
            # Complete C1 variants (standalone-val, fused-val, lr=3e-4, C1-GenInit, AND C1-Random!)
            "ens_mlp_c1_rcg_stand": [mlp_sc, c1_std],
            "ens_mlp_c1_rcg_fused": [mlp_sc, c1_fus],
            "ens_mlp_c1_rcg_lr3e4": [mlp_sc, _get("c1_rcg_lr3e4")],
            "ens_mlp_c1_geninit_rcg": [mlp_sc, _get("c1_geninit_rcg_val")],
            "ens_mlp_c1_bb2_stand": [mlp_sc, _get("c1_bb2_val")],
            "ens_mlp_c1_bb2_fused": [mlp_sc, _get("c1_bb2_fused")],
            "ens_mlp_c1_bb2_lr3e4": [mlp_sc, _get("c1_bb2_lr3e4")],
            "ens_mlp_c1_geninit_bb2": [mlp_sc, _get("c1_geninit_bb2_val")],
            "ens_mlp_c1_rand_stand": [mlp_sc, _get("c1_rand_val")],
            "ens_mlp_c1_rand_fused": [mlp_sc, _get("c1_rand_fused")],
            "ens_mlp_c1_rand_lr3e4": [mlp_sc, _get("c1_rand_lr3e4")],
            # COMPLETE MATCHED 3-WEIGHT NULL TABLE ATOP (MLP + C1_stand) AND ATOP (MLP + C1_fused)!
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

        # 6. Strictly Zero-Human-Data Pipeline (fixed-wd 1e-4 MLP + label-val selected t & controls + label-fit weights/temp)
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

        nonmodal_ctrl_s = {
            "rcg100": _fit_nonmodal_only_test(mlp_sc, _get("rcg_p64_t100"), p_hum, y_te, val_idx, test_idx),
            "c1_fused": _fit_nonmodal_only_test(mlp_sc, c1_fus, p_hum, y_te, val_idx, test_idx),
        }

        # 7. Prototype Trade-Off (Fused & Standalone)
        proto_pred = probs_s["prototype"].argmax(1)
        proto_wrong = (proto_pred != y_t)
        proto_right = ~proto_wrong
        tradeoff_keys = [
            "rcg_p64_t100", "bb2_p64_t100", "dae_in1k_p64_m25", "vae_in1k_p64_elbo",
            "rand_p64_t100", "c1_rcg_val", "c1_rcg_fused", "c1_rand_fused",
            "mlp_p64_val_wd", "ens_all8_discrim", "ens_mlp_lorace_wide_rcg",
            "ens_mlp_c1_rand_fused", "ens_mlp_c1_rcg_stand", "ens_mlp_c1_rcg_fused",
            "ens_mlp_c1_geninit_rcg", "ens_mlp_rcg100", "ens3_c1s_rcg100",
        ]
        tradeoff_s = {"proto_wrong_n": int(proto_wrong.sum()), "proto_right_n": int(proto_right.sum())}
        for mk in tradeoff_keys:
            pr = probs_s[mk].argmax(1)
            tradeoff_s[mk] = {
                "overall_acc": float((pr == y_t).mean()),
                "proto_wrong_acc": float((pr[proto_wrong] == y_t[proto_wrong]).mean()),
                "proto_right_acc": float((pr[proto_right] == y_t[proto_right]).mean()),
            }

        # 8. Reliability-Weighted Unique Variance (ALL 16 cells!)
        def _zflat(name_or_arr):
            arr_raw = _get(name_or_arr) if isinstance(name_or_arr, str) else name_or_arr
            return _row_centered_val_zscore(arr_raw, val_idx)[test_idx].astype(np.float64).reshape(-1)

        X_base5 = np.column_stack([
            _zflat("prototype"), _zflat("lda_val"),
            _zflat("softmax_p64_val_wd"), _zflat("mlp_p64_val_wd"), _zflat("perclass_ae_p64"),
        ])

        def _r2_and_resid(y_v, X_m):
            b, _, _, _ = np.linalg.lstsq(X_m, y_v, rcond=None)
            res = y_v - X_m @ b
            ss_res = float(np.sum(res ** 2))
            ss_tot = float(np.sum((y_v - y_v.mean()) ** 2))
            return 1.0 - ss_res / max(ss_tot, 1e-12), res.astype(np.float32)

        uv_targets = {
            "exact_t100": _zflat("exact_t100"),
            "rand_t100": _zflat("rand_p64_t100"),
            "rcg_t600": _zflat("rcg_p64_t600"),
            "ddae_wide_rcg": _zflat("ddae_wide_rcg_mlp"),
            "lorace_wide_rcg": _zflat("lorace_wide_rcg"),
            "c1_rand_fused": _zflat("c1_rand_fused"),
            "c1_rcg_fused": _zflat("c1_rcg_fused"),
            "c1_geninit_rcg": _zflat("c1_geninit_rcg_val"),
            "vae_in1k_elbo": _zflat("vae_in1k_p64_elbo"),
            "dae_in1k_val_m": _zflat(dae_best_sc["dae_in1k_p64"]),
            "dae_in1k_m25": _zflat("dae_in1k_p64_m25"),
            "bb2_t100": _zflat("bb2_p64_t100"),
            "rcg_t100": _zflat("rcg_p64_t100"),
            "diff_cif45k_t100": _zflat("diff_cif45k_p64_t100"),
            "dae_cif45k_val_m": _zflat(dae_best_sc["dae_cif45k_p64"]),
            "dae_cif45k_m25": _zflat("dae_cif45k_p64_m25"),
        }
        logit_uv_s = {}
        for tk, yv in uv_targets.items():
            r2_v, rv = _r2_and_resid(yv, X_base5)
            logit_uv_s[tk] = round(1.0 - r2_v, 5)
            resid_accum.setdefault(tk, []).append(rv)

        # 9A. COMPLETE HONEST JSD DISAGREEMENT TABLE (incl. 2nd MLP seed, RCG 8-scale, C1-fused, C1-Random!)
        hum_ent = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
        idx_n = np.arange(len(y_t))
        cls_dum = np.eye(10, dtype=np.float64)[y_t][:, :9]

        p_m1 = probs_s["mlp_p64_val_wd"]
        p_m2 = probs_s["mlp_ens_2"]
        p_lda = probs_s["lda_val"]
        p_sm = probs_s["softmax_p64_val_wd"]
        pred_m1 = p_m1.argmax(1)
        e_m1 = -np.sum(p_m1 * np.log(np.clip(p_m1, 1e-12, 1.0)), axis=1)
        e_m2 = -np.sum(p_m2 * np.log(np.clip(p_m2, 1e-12, 1.0)), axis=1)
        e_lda = -np.sum(p_lda * np.log(np.clip(p_lda, 1e-12, 1.0)), axis=1)
        e_sm = -np.sum(p_sm * np.log(np.clip(p_sm, 1e-12, 1.0)), axis=1)
        conf_m1 = p_m1.max(axis=1)
        corr_m1 = (pred_m1 == y_t).astype(np.float64)

        cov_dis_rank = np.column_stack([rankdata(e_m1), rankdata(conf_m1), corr_m1, cls_dum])
        cov_disagree_accum.append(cov_dis_rank)

        jsd_models = [
            "rcg_p64_t100", "rcg_p64_vw", "bb2_p64_t100", "vae_in1k_p64_elbo",
            "c1_geninit_rcg_val", "c1_rcg_fused", "c1_rcg_val", "c1_rand_fused",
            "mlp_ens_2", "lorace_wide_rcg", "ddae_wide_rcg_mlp", "lda_val", "rand_p64_t100",
        ]
        disagree_s = {}
        for dm in jsd_models:
            pm = probs_s[dm]
            jsd = _jsd_rows(p_m1, pm)
            jsd_vec_accum.setdefault(dm, []).append(jsd)
            disagree_s[dm] = {
                "disagree_rate": float((pm.argmax(1) != pred_m1).mean()),
                "jsd_partial_rho_ent": float(_partial_spearman(jsd, hum_ent, cov_dis_rank)),
                "jsd_partial_rho_zrt": float(_partial_spearman(jsd, rt_te, cov_dis_rank)),
            }

        # 9B. DIRECT COGNITIVE DISSOCIATION: ASHBY (1994) BOUNDARY DISTANCE vs. EBRW (1997) / ROSCH (1975) GENERATIVE DENSITY TYPICALITY!
        # Ultra-strict covariates: ||z||_2 + MLP1 & MLP2 margins & entropies + LDA & SM entropies + Proto & GCM max sim + correctness + class!
        cov_strict = np.column_stack([
            rankdata(zn_te), rankdata(_p_margin(p_m1)), rankdata(e_m1), corr_m1,
            rankdata(_p_margin(p_m2)), rankdata(e_m2), rankdata(e_lda), rankdata(e_sm),
            rankdata(_raw_max(_get("prototype")[test_idx])),
            rankdata(_raw_max(_get("gcm_val")[test_idx])),
            cls_dum,
        ])
        cov_plus_rand = np.column_stack([cov_strict, rankdata(_raw_max(_get("rand_p64_t100")[test_idx]))])
        cov_strict_accum.append(cov_strict)
        cov_plus_rand_accum.append(cov_plus_rand)

        # Stratified 4,000 / 4,000 split halves of test_idx (H1 & H2 confirmatory check)
        h1 = (np.arange(len(test_idx)) % 2 == 0)
        h2 = ~h1

        # Basic boundary covariates (MLP1 margin, entropy, correctness, class) so we can show MLP2 as a direct competitor too!
        cov_base_m1 = np.column_stack([rankdata(_p_margin(p_m1)), rankdata(e_m1), corr_m1, cls_dum])

        typ_cands = {
            # Base covariates (beyond MLP1 boundary distance)
            "base_rcg100_dens": (-_raw_max(_get("rcg_p64_t100")[test_idx]), cov_base_m1),
            "base_bb2_dens": (-_raw_max(_get("bb2_p64_t100")[test_idx]), cov_base_m1),
            "base_vae_elbo": (-_raw_max(_get("vae_in1k_p64_elbo")[test_idx]), cov_base_m1),
            "base_c1_fused_dens": (-_raw_max(_get("c1_rcg_fused")[test_idx]), cov_base_m1),
            "base_c1_rand_dens": (-_raw_max(_get("c1_rand_fused")[test_idx]), cov_base_m1),
            "base_rand100_dens": (-_raw_max(_get("rand_p64_t100")[test_idx]), cov_base_m1),
            "base_proto_sim": (-_raw_max(_get("prototype")[test_idx]), cov_base_m1),
            "base_gcm_sim": (-_raw_max(_get("gcm_val")[test_idx]), cov_base_m1),
            "base_mlp2_marg": (-_p_margin(p_m2), cov_base_m1),
            "base_lorace_w_marg": (-_p_margin(probs_s["lorace_wide_rcg"]), cov_base_m1),
            "base_ddae_w_marg": (-_p_margin(probs_s["ddae_wide_rcg_mlp"]), cov_base_m1),
            "base_rcg100_marg": (-_raw_margin(_get("rcg_p64_t100")[test_idx]), cov_base_m1),
            "base_c1_fused_marg": (-_raw_margin(_get("c1_rcg_fused")[test_idx]), cov_base_m1),
            # Ultra-strict covariates (+ ||z||, MLP1+2, LDA, SM, Proto, GCM!)
            "strict_rcg100_dens": (-_raw_max(_get("rcg_p64_t100")[test_idx]), cov_strict),
            "strict_bb2_dens": (-_raw_max(_get("bb2_p64_t100")[test_idx]), cov_strict),
            "strict_vae_elbo": (-_raw_max(_get("vae_in1k_p64_elbo")[test_idx]), cov_strict),
            "strict_c1_fused_dens": (-_raw_max(_get("c1_rcg_fused")[test_idx]), cov_strict),
            "strict_c1_lr3e4_dens": (-_raw_max(_get("c1_rcg_lr3e4")[test_idx]), cov_strict),
            "strict_c1_rand_dens": (-_raw_max(_get("c1_rand_fused")[test_idx]), cov_strict),
            "strict_rand100_dens": (-_raw_max(_get("rand_p64_t100")[test_idx]), cov_strict),
            "strict_rcg100_marg": (-_raw_margin(_get("rcg_p64_t100")[test_idx]), cov_strict),
            "strict_c1_fused_marg": (-_raw_margin(_get("c1_rcg_fused")[test_idx]), cov_strict),
            "strict_c1_rand_marg": (-_raw_margin(_get("c1_rand_fused")[test_idx]), cov_strict),
            "strict_lorace_w_marg": (-_p_margin(probs_s["lorace_wide_rcg"]), cov_strict),
            "strict_ddae_w_marg": (-_p_margin(probs_s["ddae_wide_rcg_mlp"]), cov_strict),
            # Ultra-strict + Random t=100 max density!
            "prand_rcg100_dens": (-_raw_max(_get("rcg_p64_t100")[test_idx]), cov_plus_rand),
            "prand_bb2_dens": (-_raw_max(_get("bb2_p64_t100")[test_idx]), cov_plus_rand),
            "prand_vae_elbo": (-_raw_max(_get("vae_in1k_p64_elbo")[test_idx]), cov_plus_rand),
            "prand_c1_fused_dens": (-_raw_max(_get("c1_rcg_fused")[test_idx]), cov_plus_rand),
            "prand_c1_lr3e4_dens": (-_raw_max(_get("c1_rcg_lr3e4")[test_idx]), cov_plus_rand),
            "prand_c1_rand_dens": (-_raw_max(_get("c1_rand_fused")[test_idx]), cov_plus_rand),
        }
        typ_s = {}
        for tk, (vec, cmat) in typ_cands.items():
            typ_vec_accum.setdefault(tk, []).append(vec)
            typ_s[tk] = {
                "zrt_rho": float(_partial_spearman(vec, rt_te, cmat)),
                "ent_rho": float(_partial_spearman(vec, hum_ent, cmat)),
                "zrt_h1": float(_partial_spearman(vec[h1], rt_te[h1], cmat[h1])),
                "zrt_h2": float(_partial_spearman(vec[h2], rt_te[h2], cmat[h2])),
                "ent_h1": float(_partial_spearman(vec[h1], hum_ent[h1], cmat[h1])),
                "ent_h2": float(_partial_spearman(vec[h2], hum_ent[h2], cmat[h2])),
            }

        # Exploratory residual human variance beyond label-fit MLP (incl. matched fused lf_mlp_lorace_wide!)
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
            "rcg_p64_vw", "bb2_p64_vw", "c1_rcg_fused", "c1_rand_fused",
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
            "meta16": meta16, "meta18": meta18, "meta19": meta19, "meta20r": meta20r, "meta20f": meta20f,
            "selected_fuse_t": sel_fuse_t,
            "models": models_s, "weights": weights_s, "nonmodal_ctrl": nonmodal_ctrl_s,
            "tradeoff": tradeoff_s, "logit_uv": logit_uv_s, "disagree": disagree_s,
            "typicality": typ_s, "beyond_lf_mlp": beyond_lf_s,
            "rt_audit": rt_audit_s, "rt_set_stats": rt_set_stats,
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
    summary_typicality = {
        tk: {st: _mean_se([r["typicality"][tk][st] for r in seed_records]) for st in ("zrt_rho", "ent_rho", "zrt_h1", "zrt_h2", "ent_h1", "ent_h2")}
        for tk in seed_records[0]["typicality"]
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
    def _tp(tk, st): return [r["typicality"][tk][st] for r in seed_records]
    def _dg(dm, st): return [r["disagree"][dm][st] for r in seed_records]

    # ================= SIX CLEAN, NON-REDUNDANT HOLM FAMILIES (100% PRINTED IN TABLES S2-S4!) =================

    # Family 1 (16-way): Standalone Mechanism & Standalone Gen vs Discrim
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

    # Family 2 (20-way, ZERO duplicates!): Complementarity, C1-Random Prior Proof, Fused-Val C1, & 3-Weight Null Table
    fam2 = _apply_holm({
        # Headline complementarity (val-selected t, which picks t=100 on 10/10 runs)
        "mlp_rcg_valt_minus_mlp": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("mlp_p64_val_wd")),
        "mlp_rcg_valt_minus_all8_discrim": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_all8_discrim")),
        "lda_mlp_rcg100_minus_all8_discrim": _paired_ci(_ce("ens_lda_mlp_rcg100"), _ce("ens_all8_discrim")),
        "mlp_rcg_valt_minus_mlp_ddae_wide": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_ddae_wide_rcg")),
        "mlp_rcg_valt_minus_mlp_lorace_wide": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_lorace_wide_rcg")),
        # C1 attribution: Random backbone vs. Pretrained RCG & BB2 + Fused-val & lr=3e-4 C1!
        "mlp_c1_rand_fused_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rand_fused"), _ce("mlp_p64_val_wd")),
        "mlp_c1_rcg_fused_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rcg_fused"), _ce("mlp_p64_val_wd")),
        "mlp_c1_rcg_fused_minus_c1_rand_fused": _paired_ci(_ce("ens_mlp_c1_rcg_fused"), _ce("ens_mlp_c1_rand_fused")),
        "mlp_c1_bb2_fused_minus_c1_rand_fused": _paired_ci(_ce("ens_mlp_c1_bb2_fused"), _ce("ens_mlp_c1_rand_fused")),
        "mlp_c1_rcg_lr3e4_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rcg_lr3e4"), _ce("mlp_p64_val_wd")),
        "mlp_rcg_valt_minus_c1_rcg_fused": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_c1_rcg_fused")),
        "mlp_rcg_valt_minus_c1_rcg_lr3e4": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_c1_rcg_lr3e4")),
        "mlp_rcg_valt_minus_c1_geninit": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_c1_geninit_rcg")),
        "mlp_bb2_100_minus_c1_bb2_fused": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_c1_bb2_fused")),
        # Matched 3-weight null contrasts atop (MLP + C1_stand) & (MLP + C1_fused)!
        "ens3_c1s_rcg_minus_c1s": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens_mlp_c1_rcg_stand")),
        "ens3_c1s_rcg_minus_c1s_lda": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens3_c1s_lda")),
        "ens3_c1s_rcg_minus_c1s_ddae": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens3_c1s_ddae")),
        "ens3_c1s_rcg_minus_c1s_geninit": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens3_c1s_geninit")),
        "ens3_c1f_rcg_minus_c1f": _paired_ci(_ce("ens3_c1f_rcg100"), _ce("ens_mlp_c1_rcg_fused")),
        "ens3_c1f_rcg_minus_c1f_lda": _paired_ci(_ce("ens3_c1f_rcg100"), _ce("ens3_c1f_lda")),
    })

    # Family 3 (16-way): Disjoint 2x2 + Non-Denoising VAE Attribution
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

    # Family 4 (14-way): Strictly Zero-Human Pipeline, Uncertainty, RT, & Non-Modal Control
    fam4 = _apply_holm({
        "zh_mlp_rcg_valt_minus_zh_mlp": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp")),
        "zh_mlp_rcg_valt_minus_zh_c1_fused": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp_c1_rcg_fused")),
        "zh_mlp_c1_fused_minus_zh_c1_rand": _paired_ci(_ce("zh_mlp_c1_rcg_fused"), _ce("zh_mlp_c1_rand_fused")),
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

    # Family 5 (16-way): DIRECT COGNITIVE DISSOCIATION -- Boundary Distance (Ashby 1994) vs. Generative Density Typicality (EBRW 1997 / Rosch 1975)!
    fam5_typ = _apply_holm({
        # Base covariates (beyond MLP1 boundary distance)
        "base_rcg100_dens_minus_mlp2_zrt": _paired_ci(_tp("base_rcg100_dens", "zrt_rho"), _tp("base_mlp2_marg", "zrt_rho")),
        "base_rcg100_dens_minus_proto_zrt": _paired_ci(_tp("base_rcg100_dens", "zrt_rho"), _tp("base_proto_sim", "zrt_rho")),
        "base_rcg100_dens_minus_gcm_zrt": _paired_ci(_tp("base_rcg100_dens", "zrt_rho"), _tp("base_gcm_sim", "zrt_rho")),
        "base_rcg100_marg_minus_mlp2_zrt": _paired_ci(_tp("base_rcg100_marg", "zrt_rho"), _tp("base_mlp2_marg", "zrt_rho")),
        "base_rcg100_marg_minus_mlp2_ent": _paired_ci(_tp("base_rcg100_marg", "ent_rho"), _tp("base_mlp2_marg", "ent_rho")),
        # Ultra-strict covariates (+ ||z||, MLP1+2, LDA, SM, Proto, GCM!)
        "strict_rcg100_dens_vs_zero_zrt": _paired_ci(_tp("strict_rcg100_dens", "zrt_rho"), [0.0] * n_seeds),
        "strict_bb2_dens_vs_zero_zrt": _paired_ci(_tp("strict_bb2_dens", "zrt_rho"), [0.0] * n_seeds),
        "strict_vae_elbo_vs_zero_zrt": _paired_ci(_tp("strict_vae_elbo", "zrt_rho"), [0.0] * n_seeds),
        "strict_rcg100_dens_minus_c1_fused_zrt": _paired_ci(_tp("strict_rcg100_dens", "zrt_rho"), _tp("strict_c1_fused_dens", "zrt_rho")),
        "strict_rcg100_dens_minus_c1_lr3e4_zrt": _paired_ci(_tp("strict_rcg100_dens", "zrt_rho"), _tp("strict_c1_lr3e4_dens", "zrt_rho")),
        "strict_rcg100_dens_minus_rand100_zrt": _paired_ci(_tp("strict_rcg100_dens", "zrt_rho"), _tp("strict_rand100_dens", "zrt_rho")),
        "strict_rcg100_dens_minus_c1_rand_zrt": _paired_ci(_tp("strict_rcg100_dens", "zrt_rho"), _tp("strict_c1_rand_dens", "zrt_rho")),
        # Ultra-strict + Random t=100 density!
        "prand_rcg100_dens_vs_zero_zrt": _paired_ci(_tp("prand_rcg100_dens", "zrt_rho"), [0.0] * n_seeds),
        "prand_rcg100_dens_minus_c1_fused_zrt": _paired_ci(_tp("prand_rcg100_dens", "zrt_rho"), _tp("prand_c1_fused_dens", "zrt_rho")),
        "strict_rcg100_marg_minus_lorace_w_zrt": _paired_ci(_tp("strict_rcg100_marg", "zrt_rho"), _tp("strict_lorace_w_marg", "zrt_rho")),
        "strict_rcg100_marg_minus_c1_fused_zrt": _paired_ci(_tp("strict_rcg100_marg", "zrt_rho"), _tp("strict_c1_fused_marg", "zrt_rho")),
    })

    # Family 6 (8-way): Complete Honest JSD Disagreement Specificity (incl. 2nd MLP seed & RCG 8-scale!)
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

    # ================= 2,000-RESAMPLE ITEM-LEVEL BOOTSTRAPS (INCL. TYPICALITY RT & JSD!) =================
    rng_b = np.random.default_rng(20261212)
    N_te = len(test_idx_ref)
    B = 2000
    boot_idx = rng_b.integers(0, N_te, size=(B, N_te))
    avg_ce = {mk: np.mean(vs, axis=0) for mk, vs in item_ce_accum.items()}
    p_hum_te = p_hum[test_idx_ref]
    hum_ent_te = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
    rt_te_ref = mean_z_rt[test_idx_ref]
    avg_cov_strict = np.mean(cov_strict_accum, axis=0)
    avg_cov_prand = np.mean(cov_plus_rand_accum, axis=0)
    avg_cov_dis = np.mean(cov_disagree_accum, axis=0)

    item_boot = {}
    for k, ma, mb in [
        ("mlp_rcg_valt_minus_mlp", "ens_mlp_rcg_valt", "mlp_p64_val_wd"),
        ("mlp_rcg_valt_minus_all8", "ens_mlp_rcg_valt", "ens_all8_discrim"),
        ("mlp_c1_rcg_fused_minus_c1_rand", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_rand_fused"),
        ("mlp_rcg_valt_minus_c1_fused", "ens_mlp_rcg_valt", "ens_mlp_c1_rcg_fused"),
        ("ens3_c1s_rcg_minus_c1s", "ens3_c1s_rcg100", "ens_mlp_c1_rcg_stand"),
        ("ens3_c1f_rcg_minus_c1f", "ens3_c1f_rcg100", "ens_mlp_c1_rcg_fused"),
        ("zh_mlp_rcg_valt_minus_zh_mlp", "zh_mlp_rcg_valt", "zh_mlp"),
    ]:
        item_boot[k] = _item_bootstrap_diff_v2(avg_ce[ma], avg_ce[mb], boot_idx)

    # Item-level bootstrap on seed-averaged typicality vectors & JSD vectors!
    avg_typ = {tk: np.mean(vs, axis=0) for tk, vs in typ_vec_accum.items()}
    avg_jsd = {dm: np.mean(vs, axis=0) for dm, vs in jsd_vec_accum.items()}
    item_boot["strict_rcg100_dens_zrt"] = _item_boot_partial_rho(avg_typ["strict_rcg100_dens"], rt_te_ref, avg_cov_strict, boot_idx)
    item_boot["prand_rcg100_dens_zrt"] = _item_boot_partial_rho(avg_typ["prand_rcg100_dens"], rt_te_ref, avg_cov_prand, boot_idx)
    item_boot["strict_rcg100_minus_c1_fused_dens_zrt"] = _item_boot_partial_rho_diff(
        avg_typ["strict_rcg100_dens"], avg_typ["strict_c1_fused_dens"], rt_te_ref, avg_cov_strict, boot_idx
    )
    item_boot["prand_rcg100_minus_c1_fused_dens_zrt"] = _item_boot_partial_rho_diff(
        avg_typ["prand_rcg100_dens"], avg_typ["prand_c1_fused_dens"], rt_te_ref, avg_cov_prand, boot_idx
    )
    item_boot["strict_vae_elbo_zrt"] = _item_boot_partial_rho(avg_typ["strict_vae_elbo"], rt_te_ref, avg_cov_strict, boot_idx)
    item_boot["strict_bb2_dens_zrt"] = _item_boot_partial_rho(avg_typ["strict_bb2_dens"], rt_te_ref, avg_cov_strict, boot_idx)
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
            "ens_mlp_c1_rand_fused", "ens_mlp_c1_rcg_stand", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_rcg_lr3e4",
            "ens_mlp_c1_geninit_rcg", "ens_mlp_rcg_valt", "ens3_c1s_rcg100", "ens3_c1f_rcg100",
            "ens_lda_mlp_rcg100", "ens_mlp_bb2_100", "ens_mlp_c1_bb2_fused",
        )
    }

    # Exact share of RCG gain recovered by C1 across seeds (with 95% CI!)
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
        "rand_fused": _c1_share("ens_mlp_c1_rand_fused", "ens_mlp_rcg_valt"),
    }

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
        "c1_rand_fused_cfg": [r["meta20r"]["c1_rand_fused_cfg"] for r in seed_records],
    }

    out = {
        "regime": regime, "n_seeds": n_seeds, "elapsed_sec": round(time.time() - t0, 1),
        "human_entropy_floor": round(hum_floor, 5), "reducible_gap_mlp": round(red_gap, 5),
        "gap_closure_pct": gap_closure, "c1_shares": c1_shares, "hyper_audit": hyper_audit,
        "models": summary_models, "tradeoff": summary_tradeoff, "unique_var_no1nn": summary_uv,
        "nonmodal_ctrl": summary_nonmodal, "disagree": summary_disagree,
        "typicality": summary_typicality, "beyond_lf_mlp": summary_beyond_lf,
        "paired_tests": {
            "f1_mechanism_16way": fam1,
            "f2_complementarity_20way": fam2,
            "f3_attribution_16way": fam3,
            "f4_zerohuman_and_tradeoff_14way": fam4,
            "f5_typicality_vs_boundary_16way": fam5_typ,
            "f6_jsd_specificity_8way": fam6_jsd,
        },
        "item_bootstrap": item_boot,
    }
    out_path = os.path.join(ROOT, "results", f"r20_c10_{tag_reg}_complete.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n================ ROUND 20 {regime} (N={n_seeds}, {out['elapsed_sec']}s) -> {out_path} ================")
    for k in (
        "mlp_p64_val_wd", "ens_all8_discrim", "ens_mlp_ddae_wide_rcg", "ens_mlp_lorace_wide_rcg",
        "ens_mlp_c1_rand_stand", "ens_mlp_c1_rand_fused", "ens_mlp_c1_rand_lr3e4",
        "ens_mlp_c1_rcg_stand", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_rcg_lr3e4",
        "ens_mlp_c1_geninit_rcg", "ens_mlp_rcg_valt",
        "ens3_c1s_rcg100", "ens3_c1s_geninit", "ens3_c1s_lda", "ens3_c1s_ddae", "ens3_c1s_mlp2",
        "ens3_c1f_rcg100", "ens3_c1f_lda", "ens3_c1f_ddae",
        "ens_mlp_bb2_100", "ens_mlp_c1_bb2_stand", "ens_mlp_c1_bb2_fused", "ens_mlp_c1_bb2_lr3e4",
        "zh_mlp", "zh_mlp_c1_rand_fused", "zh_mlp_c1_rcg_fused", "zh_mlp_rcg_valt",
    ):
        m = summary_models[k]
        print(f"  {k:26s}: CE={m['human_ce']['mean']:.4f}±{m['human_ce']['se']:.4f} acc={m['top1_acc']['mean']:.3f}")
    print("  C1 shares:", {k: f"{v['mean']*100:.1f}% ± {v['ci95']*100:.1f}%" for k, v in c1_shares.items()})
    print("  F2 key Holm:")
    for k in ("mlp_rcg_valt_minus_all8_discrim", "mlp_c1_rand_fused_minus_mlp", "mlp_c1_rcg_fused_minus_c1_rand_fused", "mlp_rcg_valt_minus_c1_rcg_fused", "ens3_c1s_rcg_minus_c1s_lda", "ens3_c1f_rcg_minus_c1f", "ens3_c1f_rcg_minus_c1f_lda"):
        v = fam2[k]
        print(f"    {k:40s}: {v['diff']:+.4f} p={v['p']:.5f} pH={v['p_holm']:.5f}")
    print("  F5 Typicality vs Boundary Holm:")
    for k, v in fam5_typ.items():
        print(f"    {k:40s}: {v['diff']:+.4f} p={v['p']:.5f} pH={v['p_holm']:.5f}")


def main():
    analyze_regime("online_500", 5)
    analyze_regime("online_2000", 5)


if __name__ == "__main__":
    main()
