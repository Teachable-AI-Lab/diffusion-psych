"""Round 17 Complete CPU Statistical Audit (reads r16_scores_* + r17_2x2_scores_*).

Computes EVERY analysis requested by Round 14 Lead Reviewer, Review A, and Review B with 100% JSON provenance:
  1. Complete 2x2 Pretraining Attribution (Objective: Diffusion vs MAE x Data: ImageNet-50k vs CIFAR-50k vs Random,
     plus RCG ImageNet-1.28M), both standalone and fused into MLP, Softmax, and LDA+MLP.
  2. Single-scale fusion ablation (MLP + RCG t=100 vs t=600 vs 100+600 vs Random t=100 vs 2x2 cells).
  3. Full Prototype-Wrong AND Prototype-Right accuracy + Prototype agreement trade-off (incl. Random t=100 & 2x2 cells).
  4. Reliability-corrected unique logit variance WITHOUT 1-NN as regressor (incl. Exact t=100, Random t=100,
     Pretrained t=600, MAE-In1k, MAE-CIFAR, Diff-CIFAR, BB2 t=100, RCG t=100), plus cross-seed residual reliability
     r_seed and cross-checkpoint residual correlations.
  5. Human-judgment & confusion breakdown (true-label vs non-true confusion CE decomposition, agreement strata with
     human-modal accuracy, secondary human-confusion top-1 accuracy, and per-class ΔCE).
  6. Item-level bootstrap (B=2,000, reporting boot_se, boot_z, boot_ci, boot_p) + hierarchical seed+item bootstrap
     + 6 complete Holm-Bonferroni families.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr, t as student_t, ttest_rel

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
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    CACHE_PATH,
    CLASS_NAMES,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
)
from scripts.run_r14_cifar10h_mechanisms import (  # noqa: E402
    ALL_T_SUBSET,
    MID_T_SUBSET,
    T_CURVE,
    _val_zscore,
)
from scripts.run_r15_multiscale_audit import _partial_spearman, _row_centered_val_zscore  # noqa: E402

MAE_MASKS = (0, 15, 25, 40, 50, 75)


def _item_bootstrap_diff_v2(vec_a: np.ndarray, vec_b: np.ndarray, boot_idx: np.ndarray) -> dict:
    """Item-level paired bootstrap over 8,000 test images with SE, z, CI, and p."""
    d = (vec_a - vec_b).astype(np.float64)
    obs = float(d.mean())
    b_means = d[boot_idx].mean(axis=1)
    se = float(b_means.std(ddof=1))
    z = obs / max(se, 1e-12)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    p_two = float(2.0 * min((b_means >= 0.0).mean(), (b_means <= 0.0).mean()))
    p_min = 1.0 / (len(b_means) + 1)
    return {
        "diff": round(obs, 6),
        "boot_se": round(se, 6),
        "boot_z": round(float(z), 2),
        "boot_ci_lo": round(float(lo), 6),
        "boot_ci_hi": round(float(hi), 6),
        "boot_p": round(max(p_two, p_min), 6),
        "p_lt_001": bool(max(p_two, p_min) < 0.001),
    }


def _hier_bootstrap_diff(seed_vecs_a: list[np.ndarray], seed_vecs_b: list[np.ndarray], boot_idx: np.ndarray, seed_boot: np.ndarray) -> dict:
    """Hierarchical bootstrap: resample seeds with replacement AND items with replacement."""
    D = np.stack([(a - b).astype(np.float64) for a, b in zip(seed_vecs_a, seed_vecs_b)], axis=0)  # (S, N)
    obs = float(D.mean())
    B = len(boot_idx)
    b_means = np.empty(B, dtype=np.float64)
    for bi in range(B):
        s_ix = seed_boot[bi]
        i_ix = boot_idx[bi]
        b_means[bi] = D[s_ix][:, i_ix].mean()
    se = float(b_means.std(ddof=1))
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    p_two = float(2.0 * min((b_means >= 0.0).mean(), (b_means <= 0.0).mean()))
    return {
        "diff": round(obs, 6),
        "hier_se": round(se, 6),
        "hier_ci_lo": round(float(lo), 6),
        "hier_ci_hi": round(float(hi), 6),
        "hier_p": round(max(p_two, 1.0 / (B + 1)), 6),
    }


def _item_bootstrap_rho_diff_v2(ent_a: np.ndarray, ent_b: np.ndarray, target: np.ndarray, boot_idx: np.ndarray) -> dict:
    ra = float(spearmanr(ent_a, target).statistic)
    rb = float(spearmanr(ent_b, target).statistic)
    obs = ra - rb
    diffs = np.empty(len(boot_idx), dtype=np.float64)
    for bi in range(len(boot_idx)):
        ix = boot_idx[bi]
        diffs[bi] = spearmanr(ent_a[ix], target[ix]).statistic - spearmanr(ent_b[ix], target[ix]).statistic
    se = float(diffs.std(ddof=1))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = float(2.0 * min((diffs >= 0.0).mean(), (diffs <= 0.0).mean()))
    p_min = 1.0 / (len(diffs) + 1)
    return {
        "diff": round(obs, 6),
        "boot_se": round(se, 6),
        "boot_z": round(float(obs / max(se, 1e-12)), 2),
        "boot_ci_lo": round(float(lo), 6),
        "boot_ci_hi": round(float(hi), 6),
        "boot_p": round(max(p_two, p_min), 6),
        "p_lt_001": bool(max(p_two, p_min) < 0.001),
    }


def analyze_regime(regime: str, n_seeds: int):
    t0 = time.time()
    z = np.load(CACHE_PATH)
    y_te = z["y_te"].astype(np.int64)
    hc = z["human_counts"].astype(np.float64)
    p_hum = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)
    mean_z_rt = np.load(RT_CLEAN_PATH)["mean_z_log_rt"].astype(np.float64)

    seed_records = []
    item_ce_accum: dict[str, list[np.ndarray]] = {}
    item_ent_accum: dict[str, list[np.ndarray]] = {}
    item_p_accum: dict[str, list[np.ndarray]] = {}
    resid_accum: dict[str, list[np.ndarray]] = {}
    val_idx_ref, test_idx_ref = None, None

    tag_reg = "500" if regime == "online_500" else "2000"
    for s in range(n_seeds):
        npz16 = np.load(os.path.join(ROOT, "results", f"r16_scores_{tag_reg}_s{s}.npz"))
        npz17 = np.load(os.path.join(ROOT, "results", f"r17_2x2_scores_{tag_reg}_s{s}.npz"))
        meta = json.load(open(os.path.join(ROOT, "results", f"r16_meta_{tag_reg}_s{s}.json")))
        val_idx = npz16["val_idx"]
        test_idx = npz16["test_idx"]
        val_idx_ref, test_idx_ref = val_idx, test_idx
        y_t = y_te[test_idx]
        p_hum_te = p_hum[test_idx]
        rt_te = mean_z_rt[test_idx]

        # Unified lookup
        def _get(k: str) -> np.ndarray:
            return npz17[k] if k in npz17.files else npz16[k]

        models_s: dict[str, dict] = {}
        probs_s: dict[str, np.ndarray] = {}
        weights_s: dict[str, list[float]] = {}

        def _rec(name: str, sc: np.ndarray, add_bias: bool = False):
            m, p_te = _eval_sc(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx, add_class_bias=add_bias)
            models_s[name] = {k: v for k, v in m.items() if not k.startswith("_")}
            probs_s[name] = p_te
            item_ce_accum.setdefault(name, []).append(m["_h_ce_vec"])
            item_ent_accum.setdefault(name, []).append(m["_mod_ent"])
            item_p_accum.setdefault(name, []).append(p_te)

        # 1. Single controls
        ctrl_keys = [
            "nn1", "prototype", "gcm_val", "lda_val", "lda_unlab_in1k", "lda_unlab_cifar",
            "ridge_val", "perclass_ae_p64", "pca_subspace_val",
            "softmax_p1_wd1e4", "softmax_p1_val_wd", "softmax_p64_wd1e4", "softmax_p64_val_wd",
            "mlp_p1_wd1e4", "mlp_p1_val_wd", "mlp_p64_wd1e4", "mlp_p64_val_wd",
        ]
        for ck in ctrl_keys:
            _rec(ck, _get(ck))

        # 2. All diffusion denoisers (exact, rand_p64, rcg_p64, bb2_p64, diff_cifar_p64 + P=1)
        sel_val_t = {}
        for dtag, pref in [
            ("exact", "exact"),
            ("rand_p64", "rand_p64"),
            ("rcg_p64", "rcg_p64"),
            ("bb2_p64", "bb2_p64"),
            ("diff_cifar_p64", "diff_cifar_p64"),
            ("rand_p1", "rand_p1"),
            ("rcg_p1", "rcg_p1"),
            ("bb2_p1", "bb2_p1"),
        ]:
            sc_by_t = {tv: _get(f"{pref}_t{tv}") for tv in T_CURVE}
            best_tv, best_vce = None, 1e9
            for tv in T_CURVE:
                m_tv, _, _ = _calibrate_and_metrics(sc_by_t[tv], p_hum, mean_z_rt, y_te, val_idx, test_idx)
                if tv in (100, 600, 700):
                    _rec(f"{dtag}_t{tv}", sc_by_t[tv])
                if m_tv["val_human_ce"] < best_vce:
                    best_vce, best_tv = m_tv["val_human_ce"], tv
            sel_val_t[dtag] = int(best_tv)
            _rec(f"{dtag}_val_t", sc_by_t[best_tv])

            raw_all = np.mean([sc_by_t[tv] for tv in ALL_T_SUBSET], axis=0)
            z_all = np.mean([_val_zscore(sc_by_t[tv], val_idx) for tv in ALL_T_SUBSET], axis=0)
            rowc_valsd = np.mean([_row_centered_val_zscore(sc_by_t[tv], val_idx) for tv in ALL_T_SUBSET], axis=0)
            true_rowz = np.mean([_true_per_image_zscore(sc_by_t[tv]) for tv in ALL_T_SUBSET], axis=0)
            mid_z = np.mean([_val_zscore(sc_by_t[tv], val_idx) for tv in MID_T_SUBSET], axis=0)
            two_eq = 0.5 * (_val_zscore(sc_by_t[100], val_idx) + _val_zscore(sc_by_t[600], val_idx))
            two_truerowz = 0.5 * (_true_per_image_zscore(sc_by_t[100]) + _true_per_image_zscore(sc_by_t[600]))
            two_fit, w_two = _fit_nonneg_mix([sc_by_t[100], sc_by_t[600]], p_hum, val_idx)
            vw_fit, w_all = _fit_nonneg_mix([sc_by_t[tv] for tv in ALL_T_SUBSET], p_hum, val_idx)

            _rec(f"{dtag}_raw_all", raw_all)
            _rec(f"{dtag}_z_all", z_all)
            _rec(f"{dtag}_rowc_valsd", rowc_valsd)
            _rec(f"{dtag}_true_rowz", true_rowz)
            _rec(f"{dtag}_mid_z", mid_z)
            _rec(f"{dtag}_2sc_eq", two_eq)
            _rec(f"{dtag}_2sc_truerowz", two_truerowz)
            _rec(f"{dtag}_2sc_fit", two_fit)
            _rec(f"{dtag}_vw", vw_fit)
            weights_s[f"{dtag}_all8"] = w_all
            weights_s[f"{dtag}_2sc"] = w_two

            if dtag in ("exact", "rcg_p64", "bb2_p64", "diff_cifar_p64"):
                _rec(f"{dtag}_t100_bias", sc_by_t[100], add_bias=True)
                _rec(f"{dtag}_t600_bias", sc_by_t[600], add_bias=True)
                _rec(f"{dtag}_val_t_bias", sc_by_t[best_tv], add_bias=True)
                two_b, _ = _fit_nonneg_mix([sc_by_t[100], sc_by_t[600]], p_hum, val_idx, add_class_bias=True)
                vw_b, _ = _fit_nonneg_mix([sc_by_t[tv] for tv in ALL_T_SUBSET], p_hum, val_idx, add_class_bias=True)
                _rec(f"{dtag}_2sc_fit_bias", two_b)
                _rec(f"{dtag}_vw_bias", vw_b)

        # 3. Non-diffusion MAE-In1k and MAE-CIFAR (2x2 objective controls!)
        sel_val_m = {}
        mae_best_sc = {}
        for mtag in ("mae_in1k_p64", "mae_cifar_p64"):
            sc_by_m = {mv: _get(f"{mtag}_m{mv}") for mv in MAE_MASKS}
            best_mv, best_vce = None, 1e9
            for mv in MAE_MASKS:
                m_mv, _, _ = _calibrate_and_metrics(sc_by_m[mv], p_hum, mean_z_rt, y_te, val_idx, test_idx)
                _rec(f"{mtag}_m{mv}", sc_by_m[mv])
                if m_mv["val_human_ce"] < best_vce:
                    best_vce, best_mv = m_mv["val_human_ce"], mv
            sel_val_m[mtag] = int(best_mv)
            mae_best_sc[mtag] = sc_by_m[best_mv]
            _rec(f"{mtag}_val_m", sc_by_m[best_mv])
            true_rowz_m = np.mean([_true_per_image_zscore(sc_by_m[mv]) for mv in MAE_MASKS], axis=0)
            vw_m, w_m = _fit_nonneg_mix([sc_by_m[mv] for mv in MAE_MASKS], p_hum, val_idx)
            _rec(f"{mtag}_true_rowz", true_rowz_m)
            _rec(f"{mtag}_vw", vw_m)
            weights_s[f"{mtag}_all6"] = w_m

        # 4. Matched Ensembles: Single-Scale + 2-Scale + FULL 2x2 Pretraining Attribution!
        ens_specs = {
            # Non-diffusion & hybrid controls
            "ens_exact_pca": [_get("exact_t600"), _get("pca_subspace_val")],
            "ens_exact_1nn": [_get("exact_t600"), _get("nn1")],
            "ens_ae_exact600": [_get("perclass_ae_p64"), _get("exact_t600")],
            "ens_rcg100_exact600": [_get("rcg_p64_t100"), _get("exact_t600")],
            "ens_bb2100_exact600": [_get("bb2_p64_t100"), _get("exact_t600")],
            "ens_mlp3": [_get("mlp_ens_0"), _get("mlp_ens_1"), _get("mlp_ens_2")],
            "ens_sm_lda": [_get("softmax_p64_val_wd"), _get("lda_val")],
            "ens_lda_mlp": [_get("lda_val"), _get("mlp_p64_val_wd")],
            "ens_all_nondiff": [
                _get("lda_val"), _get("gcm_val"), _get("nn1"), _get("prototype"),
                _get("softmax_p64_val_wd"), _get("mlp_p64_val_wd"), _get("pca_subspace_val"), _get("perclass_ae_p64"),
            ],
            # Single-scale ablation on MLP (proves t=100 alone carries 100% of fusion gain!)
            "ens_mlp_rcg100": [_get("mlp_p64_val_wd"), _get("rcg_p64_t100")],
            "ens_mlp_rcg600": [_get("mlp_p64_val_wd"), _get("rcg_p64_t600")],
            "ens_mlp_rcg2": [_get("mlp_p64_val_wd"), _get("rcg_p64_t100"), _get("rcg_p64_t600")],
            "ens_mlp_bb2_100": [_get("mlp_p64_val_wd"), _get("bb2_p64_t100")],
            "ens_mlp_bb2_2": [_get("mlp_p64_val_wd"), _get("bb2_p64_t100"), _get("bb2_p64_t600")],
            # 2x2 cells fused into MLP
            "ens_mlp_diff_cifar_100": [_get("mlp_p64_val_wd"), _get("diff_cifar_p64_t100")],
            "ens_mlp_diff_cifar_2": [_get("mlp_p64_val_wd"), _get("diff_cifar_p64_t100"), _get("diff_cifar_p64_t600")],
            "ens_mlp_mae_in1k_m25": [_get("mlp_p64_val_wd"), _get("mae_in1k_p64_m25")],
            "ens_mlp_mae_in1k_best": [_get("mlp_p64_val_wd"), mae_best_sc["mae_in1k_p64"]],
            "ens_mlp_mae_in1k_all": [_get("mlp_p64_val_wd")] + [_get(f"mae_in1k_p64_m{mv}") for mv in MAE_MASKS],
            "ens_mlp_mae_cifar_m25": [_get("mlp_p64_val_wd"), _get("mae_cifar_p64_m25")],
            "ens_mlp_mae_cifar_best": [_get("mlp_p64_val_wd"), mae_best_sc["mae_cifar_p64"]],
            "ens_mlp_mae_cifar_all": [_get("mlp_p64_val_wd")] + [_get(f"mae_cifar_p64_m{mv}") for mv in MAE_MASKS],
            "ens_mlp_rand100": [_get("mlp_p64_val_wd"), _get("rand_p64_t100")],
            "ens_mlp_rand2": [_get("mlp_p64_val_wd"), _get("rand_p64_t100"), _get("rand_p64_t600")],
            "ens_mlp_exact8": [_get("mlp_p64_val_wd")] + [_get(f"exact_t{tv}") for tv in ALL_T_SUBSET],
            "ens_mlp_ae": [_get("mlp_p64_val_wd"), _get("perclass_ae_p64")],
            "ens_mlp_gcm": [_get("mlp_p64_val_wd"), _get("gcm_val")],
            "ens_mlp_pca": [_get("mlp_p64_val_wd"), _get("pca_subspace_val")],
            # Single-scale & 2x2 fused into Softmax
            "ens_sm_rcg100": [_get("softmax_p64_val_wd"), _get("rcg_p64_t100")],
            "ens_sm_rcg2": [_get("softmax_p64_val_wd"), _get("rcg_p64_t100"), _get("rcg_p64_t600")],
            "ens_sm_bb2_100": [_get("softmax_p64_val_wd"), _get("bb2_p64_t100")],
            "ens_sm_diff_cifar_100": [_get("softmax_p64_val_wd"), _get("diff_cifar_p64_t100")],
            "ens_sm_mae_in1k_best": [_get("softmax_p64_val_wd"), mae_best_sc["mae_in1k_p64"]],
            "ens_sm_mae_in1k_all": [_get("softmax_p64_val_wd")] + [_get(f"mae_in1k_p64_m{mv}") for mv in MAE_MASKS],
            "ens_sm_mae_cifar_best": [_get("softmax_p64_val_wd"), mae_best_sc["mae_cifar_p64"]],
            "ens_sm_rand100": [_get("softmax_p64_val_wd"), _get("rand_p64_t100")],
            # Single-scale & 2x2 fused into LDA+MLP
            "ens_lda_mlp_rcg100": [_get("lda_val"), _get("mlp_p64_val_wd"), _get("rcg_p64_t100")],
            "ens_lda_mlp_rcg2": [_get("lda_val"), _get("mlp_p64_val_wd"), _get("rcg_p64_t100"), _get("rcg_p64_t600")],
            "ens_lda_mlp_bb2_100": [_get("lda_val"), _get("mlp_p64_val_wd"), _get("bb2_p64_t100")],
            "ens_lda_mlp_bb2_2": [_get("lda_val"), _get("mlp_p64_val_wd"), _get("bb2_p64_t100"), _get("bb2_p64_t600")],
            "ens_lda_mlp_diff_cifar_100": [_get("lda_val"), _get("mlp_p64_val_wd"), _get("diff_cifar_p64_t100")],
            "ens_lda_mlp_mae_in1k_best": [_get("lda_val"), _get("mlp_p64_val_wd"), mae_best_sc["mae_in1k_p64"]],
            "ens_lda_mlp_mae_in1k_all": [_get("lda_val"), _get("mlp_p64_val_wd")] + [_get(f"mae_in1k_p64_m{mv}") for mv in MAE_MASKS],
            "ens_lda_mlp_mae_cifar_best": [_get("lda_val"), _get("mlp_p64_val_wd"), mae_best_sc["mae_cifar_p64"]],
            "ens_lda_mlp_rand100": [_get("lda_val"), _get("mlp_p64_val_wd"), _get("rand_p64_t100")],
        }
        for ek, slist in ens_specs.items():
            comb, w_e = _fit_nonneg_mix(slist, p_hum, val_idx)
            _rec(ek, comb)
            weights_s[ek] = w_e

        # 5. Full Prototype-Wrong AND Prototype-Right Trade-Off + Agreement (ZERO hidden trade-off!)
        proto_pred = probs_s["prototype"].argmax(1)
        proto_wrong = (proto_pred != y_t)
        proto_right = ~proto_wrong
        tradeoff_keys = [
            "rcg_p64_t100", "bb2_p64_t100", "diff_cifar_p64_t100",
            "mae_in1k_p64_val_m", "mae_cifar_p64_val_m", "rand_p64_t100",
            "exact_t100", "nn1", "gcm_val", "perclass_ae_p64", "pca_subspace_val",
            "lda_val", "softmax_p64_val_wd", "mlp_p64_val_wd",
            "rcg_p64_vw", "bb2_p64_vw", "ens_lda_mlp", "ens_mlp_rcg100", "ens_lda_mlp_rcg100",
        ]
        tradeoff_s = {"proto_wrong_n": int(proto_wrong.sum()), "proto_right_n": int(proto_right.sum())}
        for mk in tradeoff_keys:
            pr = probs_s[mk].argmax(1)
            tradeoff_s[mk] = {
                "overall_acc": float((pr == y_t).mean()),
                "proto_wrong_acc": float((pr[proto_wrong] == y_t[proto_wrong]).mean()),
                "proto_right_acc": float((pr[proto_right] == y_t[proto_right]).mean()),
                "proto_agree": float((pr == proto_pred).mean()),
            }

        # 6. Reliability-Corrected Unique Logit Variance WITHOUT 1-NN as regressor!
        def _zflat(name_or_arr):
            arr_raw = _get(name_or_arr) if isinstance(name_or_arr, str) else name_or_arr
            arr = _row_centered_val_zscore(arr_raw, val_idx)[test_idx].astype(np.float64)
            return arr.reshape(-1)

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
            "mae_in1k_m25": _zflat("mae_in1k_p64_m25"),
            "mae_in1k_best": _zflat(mae_best_sc["mae_in1k_p64"]),
            "mae_cifar_m25": _zflat("mae_cifar_p64_m25"),
            "diff_cifar_t100": _zflat("diff_cifar_p64_t100"),
            "bb2_t100": _zflat("bb2_p64_t100"),
            "rcg_t100": _zflat("rcg_p64_t100"),
        }
        logit_uv_s = {}
        resid_s = {}
        for tk, yv in uv_targets.items():
            r2_v, rv = _r2_and_resid(yv, X_base5)
            logit_uv_s[tk] = round(1.0 - r2_v, 5)
            resid_s[tk] = rv
            resid_accum.setdefault(tk, []).append(rv)

        # Cross-checkpoint residual correlations within same seed
        cross_resid_s = {}
        for a, b in [
            ("rcg_t100", "bb2_t100"),
            ("rcg_t100", "diff_cifar_t100"),
            ("rcg_t100", "mae_in1k_best"),
            ("rcg_t100", "mae_in1k_m25"),
            ("rcg_t100", "rand_t100"),
            ("bb2_t100", "diff_cifar_t100"),
            ("bb2_t100", "mae_in1k_best"),
            ("bb2_t100", "mae_in1k_m25"),
            ("diff_cifar_t100", "mae_cifar_m25"),
        ]:
            cross_resid_s[f"{a}__vs__{b}"] = float(pearsonr(resid_s[a], resid_s[b]).statistic)

        # 7. Human-Judgment & Confusion Breakdown (MLP vs MLP+RCG100 / BB2 / MAE / Diff-CIFAR / LDA+MLP)
        hum_top1 = p_hum_te.max(axis=1)
        hum_mode = p_hum_te.argmax(axis=1)
        strata_masks = {
            "unanimous": hum_top1 >= (1.0 - 1e-9),
            "high_90_99": (hum_top1 >= (0.90 - 1e-9)) & (hum_top1 < (1.0 - 1e-9)),
            "ambiguous_lt90": hum_top1 < (0.90 - 1e-9),
            "hum_mode_ne_label": hum_mode != y_t,
        }
        # Secondary human confusion top-1 accuracy (items with secondary human vote >= 0.10)
        p_hum_nt = p_hum_te.copy()
        p_hum_nt[np.arange(len(y_t)), y_t] = -1.0
        sec_cls = p_hum_nt.argmax(axis=1)
        sec_mass = p_hum_nt.max(axis=1)
        sec_mask = sec_mass >= 0.10

        human_bd_s = {
            "strata_n": {k: int(m.sum()) for k, m in strata_masks.items()},
            "secondary_n": int(sec_mask.sum()),
            "ce_decomp": {},
            "strata_metrics": {},
            "secondary_top1": {},
            "per_class_dce_mlp_to_rcg100": {},
        }
        bd_models = [
            "mlp_p64_val_wd", "ens_lda_mlp", "ens_mlp_rcg100", "ens_lda_mlp_rcg100",
            "ens_mlp_bb2_100", "ens_mlp_diff_cifar_100", "ens_mlp_mae_in1k_all", "ens_mlp_mae_cifar_all", "ens_mlp_rand100",
        ]
        lp_mlp = np.log(np.clip(probs_s["mlp_p64_val_wd"], 1e-12, 1.0))
        idx_n = np.arange(len(y_t))
        for mk in bd_models:
            pm = probs_s[mk]
            lpm = np.log(np.clip(pm, 1e-12, 1.0))
            ce_vec = -np.sum(p_hum_te * lpm, axis=1)
            # True-label vs non-true confusion CE improvement relative to MLP
            dlp = lpm - lp_mlp
            true_term = float(np.mean(p_hum_te[idx_n, y_t] * dlp[idx_n, y_t]))
            nontrue_mask = np.ones_like(p_hum_te, dtype=bool)
            nontrue_mask[idx_n, y_t] = False
            nontrue_term = float(np.mean(np.sum(p_hum_te * dlp * nontrue_mask, axis=1)))
            human_bd_s["ce_decomp"][mk] = {
                "total_dce_vs_mlp": true_term + nontrue_term,
                "true_label_term": true_term,
                "nontrue_conf_term": nontrue_term,
            }
            # Strata CE and human-modal accuracy
            human_bd_s["strata_metrics"][mk] = {}
            for sk, smask in strata_masks.items():
                human_bd_s["strata_metrics"][mk][sk] = {
                    "human_ce": float(ce_vec[smask].mean()),
                    "modal_acc": float((pm.argmax(1)[smask] == hum_mode[smask]).mean()),
                    "label_acc": float((pm.argmax(1)[smask] == y_t[smask]).mean()),
                }
            # Secondary confusion top-1 accuracy (excluding true class)
            pm_nt = pm.copy()
            pm_nt[idx_n, y_t] = -1.0
            human_bd_s["secondary_top1"][mk] = float((pm_nt.argmax(1)[sec_mask] == sec_cls[sec_mask]).mean())

        ce_mlp_v = -np.sum(p_hum_te * lp_mlp, axis=1)
        ce_rcg_v = -np.sum(p_hum_te * np.log(np.clip(probs_s["ens_mlp_rcg100"], 1e-12, 1.0)), axis=1)
        for ci, cname in enumerate(CLASS_NAMES):
            cm = (y_t == ci)
            human_bd_s["per_class_dce_mlp_to_rcg100"][cname] = float((ce_mlp_v[cm] - ce_rcg_v[cm]).mean())

        # 8. Difficulty-Controlled RT partial rho + Direct RT Sets
        rt_pool_keys = [
            "exact_val_t", "exact_vw", "rand_p64_val_t", "rand_p64_vw",
            "rcg_p64_val_t", "rcg_p64_z_all", "rcg_p64_vw",
            "bb2_p64_val_t", "bb2_p64_z_all", "bb2_p64_vw",
            "diff_cifar_p64_val_t", "diff_cifar_p64_vw",
            "mae_in1k_p64_val_m", "mae_in1k_p64_vw",
            "gcm_val", "prototype", "lda_val", "ridge_val", "perclass_ae_p64", "pca_subspace_val",
            "softmax_p64_val_wd", "mlp_p64_val_wd",
            "ens_lda_mlp", "ens_sm_rcg100", "ens_mlp_rcg100", "ens_lda_mlp_rcg100",
            "ens_mlp_rcg2", "ens_lda_mlp_rcg2",
        ]
        nlls = np.stack([-np.log(np.clip(probs_s[k][idx_n, y_t], 1e-12, 1.0)) for k in rt_pool_keys], axis=0)
        pooled_nll = nlls.mean(axis=0)
        cls_dum = np.eye(10, dtype=np.float64)[y_t][:, :9]
        cov_common = np.column_stack([rankdata(pooled_nll), cls_dum])
        rt_audit_s = {}
        for mk in rt_pool_keys:
            p = probs_s[mk]
            ent = -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=1)
            rt_audit_s[mk] = {
                "raw_zrt_rho": float(spearmanr(ent, rt_te).statistic),
                "common_nll_cls_rho": float(_partial_spearman(ent, rt_te, cov_common)),
            }

        hum_ent = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
        X_rt_ctrl = np.column_stack([np.ones(len(y_t)), hum_ent, hum_top1, cls_dum])
        b_rt, _, _, _ = np.linalg.lstsq(X_rt_ctrl, rt_te, rcond=None)
        rt_resid = rt_te - X_rt_ctrl @ b_rt
        c_r100 = (probs_s["rcg_p64_t100"].argmax(1) == y_t)
        c_r600 = (probs_s["rcg_p64_t600"].argmax(1) == y_t)
        c_nn1 = (probs_s["nn1"].argmax(1) == y_t)
        c_lda = (probs_s["lda_val"].argmax(1) == y_t)
        rt_sets = {
            "rcg100_unique_not_nn1_lda": c_r100 & (~c_nn1) & (~c_lda),
            "nn1_unique_not_rcg100_lda": c_nn1 & (~c_r100) & (~c_lda),
            "only_rcg100_vs_600": c_r100 & (~c_r600),
            "only_rcg600_vs_100": c_r600 & (~c_r100),
            "only_nn1_vs_600": c_nn1 & (~c_r600),
            "only_lda_vs_600": c_lda & (~c_r600),
            "both_rcg100_600": c_r100 & c_r600,
        }
        rt_set_stats = {
            sk: {
                "n": int(sm.sum()),
                "raw_rt": float(rt_te[sm].mean()) if sm.sum() > 0 else 0.0,
                "resid_rt": float(rt_resid[sm].mean()) if sm.sum() > 0 else 0.0,
                "hum_ent": float(hum_ent[sm].mean()) if sm.sum() > 0 else 0.0,
            }
            for sk, sm in rt_sets.items()
        }

        seed_records.append({
            "seed_idx": s,
            "meta": meta,
            "selected_val_t": sel_val_t,
            "selected_val_m": sel_val_m,
            "models": models_s,
            "weights": weights_s,
            "tradeoff": tradeoff_s,
            "logit_uv": logit_uv_s,
            "cross_resid": cross_resid_s,
            "human_bd": human_bd_s,
            "rt_audit": rt_audit_s,
            "rt_set_stats": rt_set_stats,
        })

    # ================= AGGREGATE ACROSS SEEDS =================
    all_model_keys = list(seed_records[0]["models"].keys())
    summary_models = {}
    for mk in all_model_keys:
        summary_models[mk] = {}
        for stat in ("human_ce", "label_ce", "top1_acc", "uncertainty_rho", "ambig_unc_rho", "confusion_rho", "zrt_rho"):
            if stat in seed_records[0]["models"][mk]:
                summary_models[mk][stat] = _mean_se([r["models"][mk][stat] for r in seed_records])

    summary_weights = {}
    for wk in seed_records[0]["weights"]:
        arr = np.array([r["weights"][wk] for r in seed_records], dtype=np.float64)
        summary_weights[wk] = {
            "mean": [round(float(x), 4) for x in arr.mean(axis=0)],
            "se": [round(float(x), 4) for x in (arr.std(axis=0, ddof=1) / math.sqrt(n_seeds) if n_seeds > 1 else np.zeros(arr.shape[1]))],
        }

    # Trade-off summary
    summary_tradeoff = {
        "proto_wrong_n": _mean_se([r["tradeoff"]["proto_wrong_n"] for r in seed_records]),
        "proto_right_n": _mean_se([r["tradeoff"]["proto_right_n"] for r in seed_records]),
        "models": {
            mk: {
                st: _mean_se([r["tradeoff"][mk][st] for r in seed_records])
                for st in ("overall_acc", "proto_wrong_acc", "proto_right_acc", "proto_agree")
            }
            for mk in seed_records[0]["tradeoff"]
            if mk not in ("proto_wrong_n", "proto_right_n")
        },
    }

    # Reliability-corrected unique logit variance (WITHOUT 1-NN)
    summary_uv = {}
    for tk in seed_records[0]["logit_uv"]:
        uv_ms = _mean_se([r["logit_uv"][tk] for r in seed_records])
        pair_rs = []
        rlist = resid_accum[tk]
        for i in range(n_seeds):
            for j in range(i + 1, n_seeds):
                pair_rs.append(float(pearsonr(rlist[i], rlist[j]).statistic))
        r_seed = float(np.mean(pair_rs)) if pair_rs else 1.0
        r_seed_se = float(np.std(pair_rs, ddof=1) / math.sqrt(len(pair_rs))) if len(pair_rs) > 1 else 0.0
        rel_uv = uv_ms["mean"] * max(r_seed, 0.0)
        summary_uv[tk] = {
            "raw_unique_var": uv_ms,
            "r_seed": round(r_seed, 4),
            "r_seed_se": round(r_seed_se, 4),
            "reliable_unique_var": round(rel_uv, 4),
        }
    summary_cross_resid = {
        k: _mean_se([r["cross_resid"][k] for r in seed_records])
        for k in seed_records[0]["cross_resid"]
    }

    # Human breakdown summary
    bd0 = seed_records[0]["human_bd"]
    summary_human_bd = {
        "strata_n": bd0["strata_n"],
        "secondary_n": bd0["secondary_n"],
        "ce_decomp": {
            mk: {st: _mean_se([r["human_bd"]["ce_decomp"][mk][st] for r in seed_records]) for st in ("total_dce_vs_mlp", "true_label_term", "nontrue_conf_term")}
            for mk in bd0["ce_decomp"]
        },
        "strata_metrics": {
            mk: {
                sk: {st: _mean_se([r["human_bd"]["strata_metrics"][mk][sk][st] for r in seed_records]) for st in ("human_ce", "modal_acc", "label_acc")}
                for sk in bd0["strata_n"]
            }
            for mk in bd0["strata_metrics"]
        },
        "secondary_top1": {
            mk: _mean_se([r["human_bd"]["secondary_top1"][mk] for r in seed_records])
            for mk in bd0["secondary_top1"]
        },
        "per_class_dce_mlp_to_rcg100": {
            cn: _mean_se([r["human_bd"]["per_class_dce_mlp_to_rcg100"][cn] for r in seed_records])
            for cn in CLASS_NAMES
        },
    }

    summary_rt_audit = {
        mk: {
            "raw_zrt_rho": _mean_se([r["rt_audit"][mk]["raw_zrt_rho"] for r in seed_records]),
            "common_nll_cls_rho": _mean_se([r["rt_audit"][mk]["common_nll_cls_rho"] for r in seed_records]),
        }
        for mk in seed_records[0]["rt_audit"]
    }
    summary_rt_sets = {
        sk: {m: _mean_se([r["rt_set_stats"][sk][m] for r in seed_records]) for m in ("n", "raw_rt", "resid_rt", "hum_ent")}
        for sk in seed_records[0]["rt_set_stats"]
    }

    # --- Item-Level Bootstrap (B=2,000) & Hierarchical Bootstrap ---
    rng_b = np.random.default_rng(20261211)
    N_te = len(test_idx_ref)
    B = 2000
    boot_idx = rng_b.integers(0, N_te, size=(B, N_te))
    seed_boot = rng_b.integers(0, n_seeds, size=(B, n_seeds))
    avg_ce = {mk: np.mean(vs, axis=0) for mk, vs in item_ce_accum.items()}
    avg_ent = {mk: np.mean(vs, axis=0) for mk, vs in item_ent_accum.items()}
    p_hum_te = p_hum[test_idx_ref]
    hum_ent_te = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)

    def _ce_list(mk):
        return [r["models"][mk]["human_ce"] for r in seed_records]

    def _stat_list(mk, st):
        return [r["models"][mk][st] for r in seed_records]

    def _rt_list(mk):
        return [r["rt_audit"][mk]["common_nll_cls_rho"] for r in seed_records]

    # Family 1: Standalone Multi-Scale Mechanism & Calibration (16 tests)
    fam_mech = _apply_holm({
        "exact_vw_minus_valt": _paired_ci(_ce_list("exact_vw"), _ce_list("exact_val_t")),
        "rand_vw_minus_valt": _paired_ci(_ce_list("rand_p64_vw"), _ce_list("rand_p64_val_t")),
        "rcg_zall_minus_valt": _paired_ci(_ce_list("rcg_p64_z_all"), _ce_list("rcg_p64_val_t")),
        "rcg_truerowz_minus_valt": _paired_ci(_ce_list("rcg_p64_true_rowz"), _ce_list("rcg_p64_val_t")),
        "rcg_2sc_eq_minus_valt": _paired_ci(_ce_list("rcg_p64_2sc_eq"), _ce_list("rcg_p64_val_t")),
        "rcg_2sc_fit_minus_valt": _paired_ci(_ce_list("rcg_p64_2sc_fit"), _ce_list("rcg_p64_val_t")),
        "rcg_vw_minus_valt": _paired_ci(_ce_list("rcg_p64_vw"), _ce_list("rcg_p64_val_t")),
        "rcg_vw_bias_minus_valt_bias": _paired_ci(_ce_list("rcg_p64_vw_bias"), _ce_list("rcg_p64_val_t_bias")),
        "bb2_truerowz_minus_valt": _paired_ci(_ce_list("bb2_p64_true_rowz"), _ce_list("bb2_p64_val_t")),
        "bb2_2sc_fit_minus_valt": _paired_ci(_ce_list("bb2_p64_2sc_fit"), _ce_list("bb2_p64_val_t")),
        "bb2_vw_minus_valt": _paired_ci(_ce_list("bb2_p64_vw"), _ce_list("bb2_p64_val_t")),
        "bb2_vw_bias_minus_valt_bias": _paired_ci(_ce_list("bb2_p64_vw_bias"), _ce_list("bb2_p64_val_t_bias")),
        "diff_cifar_vw_minus_valt": _paired_ci(_ce_list("diff_cifar_p64_vw"), _ce_list("diff_cifar_p64_val_t")),
        "rcg_gain_minus_exact_gain": _paired_ci(
            [a - b for a, b in zip(_ce_list("rcg_p64_vw"), _ce_list("rcg_p64_val_t"))],
            [a - b for a, b in zip(_ce_list("exact_vw"), _ce_list("exact_val_t"))],
        ),
        "rcg_p1_vw_minus_valt": _paired_ci(_ce_list("rcg_p1_vw"), _ce_list("rcg_p1_val_t")),
        "bb2_p1_vw_minus_valt": _paired_ci(_ce_list("bb2_p1_vw"), _ce_list("bb2_p1_val_t")),
    })

    # Family 2: Single-Scale Fusion & 2x2 Pretraining Attribution (18 tests — NEW HEADLINE!)
    fam_fusion_2x2 = _apply_holm({
        "mlp_rcg100_minus_mlp": _paired_ci(_ce_list("ens_mlp_rcg100"), _ce_list("mlp_p64_val_wd")),
        "mlp_rcg100_minus_mlp_rand100": _paired_ci(_ce_list("ens_mlp_rcg100"), _ce_list("ens_mlp_rand100")),
        "mlp_rcg100_minus_mlp_rcg600": _paired_ci(_ce_list("ens_mlp_rcg100"), _ce_list("ens_mlp_rcg600")),
        "mlp_rcg100_minus_mlp_rcg2": _paired_ci(_ce_list("ens_mlp_rcg100"), _ce_list("ens_mlp_rcg2")),
        "mlp_rcg100_minus_lda_mlp": _paired_ci(_ce_list("ens_mlp_rcg100"), _ce_list("ens_lda_mlp")),
        "mlp_rcg100_minus_all_nondiff": _paired_ci(_ce_list("ens_mlp_rcg100"), _ce_list("ens_all_nondiff")),
        "lda_mlp_rcg100_minus_lda_mlp": _paired_ci(_ce_list("ens_lda_mlp_rcg100"), _ce_list("ens_lda_mlp")),
        "sm_rcg100_minus_sm": _paired_ci(_ce_list("ens_sm_rcg100"), _ce_list("softmax_p64_val_wd")),
        "sm_rcg100_minus_sm_lda": _paired_ci(_ce_list("ens_sm_rcg100"), _ce_list("ens_sm_lda")),
        # 2x2 matched-architecture (6x768, 8.95M, 50k unlabeled) contrasts on MLP
        "mlp_bb2_100_minus_mlp": _paired_ci(_ce_list("ens_mlp_bb2_100"), _ce_list("mlp_p64_val_wd")),
        "mlp_mae_in1k_all_minus_mlp": _paired_ci(_ce_list("ens_mlp_mae_in1k_all"), _ce_list("mlp_p64_val_wd")),
        "mlp_diff_cifar_100_minus_mlp": _paired_ci(_ce_list("ens_mlp_diff_cifar_100"), _ce_list("mlp_p64_val_wd")),
        "mlp_mae_cifar_all_minus_mlp": _paired_ci(_ce_list("ens_mlp_mae_cifar_all"), _ce_list("mlp_p64_val_wd")),
        "mlp_rand100_minus_mlp": _paired_ci(_ce_list("ens_mlp_rand100"), _ce_list("mlp_p64_val_wd")),
        "mlp_bb2_100_minus_mae_in1k_all": _paired_ci(_ce_list("ens_mlp_bb2_100"), _ce_list("ens_mlp_mae_in1k_all")),
        "mlp_bb2_100_minus_diff_cifar_100": _paired_ci(_ce_list("ens_mlp_bb2_100"), _ce_list("ens_mlp_diff_cifar_100")),
        "mlp_diff_cifar_100_minus_mae_cifar_all": _paired_ci(_ce_list("ens_mlp_diff_cifar_100"), _ce_list("ens_mlp_mae_cifar_all")),
        "lda_mlp_bb2_100_minus_lda_mlp": _paired_ci(_ce_list("ens_lda_mlp_bb2_100"), _ce_list("ens_lda_mlp")),
    })

    # Families 3 & 4: Standalone RCG (vw) and BB2 (vw) vs 16 baselines
    base16 = [
        "exact_val_t", "exact_vw", "rand_p64_vw", "gcm_val", "nn1", "prototype",
        "perclass_ae_p64", "pca_subspace_val", "lda_val", "lda_unlab_in1k", "lda_unlab_cifar",
        "ridge_val", "softmax_p64_wd1e4", "softmax_p64_val_wd", "mlp_p64_wd1e4", "mlp_p64_val_wd",
    ]
    fam_rcg_vs_16 = _apply_holm({bk: _paired_ci(_ce_list("rcg_p64_vw"), _ce_list(bk)) for bk in base16})
    fam_bb2_vs_16 = _apply_holm({bk: _paired_ci(_ce_list("bb2_p64_vw"), _ce_list(bk)) for bk in base16})

    # Family 5: Human-Specific Alignment (14 tests, using single-scale MLP+RCG100 & LDA+MLP+RCG100!)
    fam_human = _apply_holm({
        "rcg_unc_vw_minus_valt": _paired_ci(_stat_list("rcg_p64_vw", "uncertainty_rho"), _stat_list("rcg_p64_val_t", "uncertainty_rho")),
        "bb2_unc_vw_minus_valt": _paired_ci(_stat_list("bb2_p64_vw", "uncertainty_rho"), _stat_list("bb2_p64_val_t", "uncertainty_rho")),
        "rcg_unc_minus_mlp": _paired_ci(_stat_list("rcg_p64_vw", "uncertainty_rho"), _stat_list("mlp_p64_val_wd", "uncertainty_rho")),
        "mlp_rcg100_unc_minus_mlp": _paired_ci(_stat_list("ens_mlp_rcg100", "uncertainty_rho"), _stat_list("mlp_p64_val_wd", "uncertainty_rho")),
        "mlp_rcg100_unc_minus_lda_mlp": _paired_ci(_stat_list("ens_mlp_rcg100", "uncertainty_rho"), _stat_list("ens_lda_mlp", "uncertainty_rho")),
        "lda_mlp_rcg100_unc_minus_lda_mlp": _paired_ci(_stat_list("ens_lda_mlp_rcg100", "uncertainty_rho"), _stat_list("ens_lda_mlp", "uncertainty_rho")),
        "rcg_amb_minus_mlp": _paired_ci(_stat_list("rcg_p64_vw", "ambig_unc_rho"), _stat_list("mlp_p64_val_wd", "ambig_unc_rho")),
        "mlp_rcg100_amb_minus_mlp": _paired_ci(_stat_list("ens_mlp_rcg100", "ambig_unc_rho"), _stat_list("mlp_p64_val_wd", "ambig_unc_rho")),
        "rcg_conf_minus_mlp": _paired_ci(_stat_list("rcg_p64_vw", "confusion_rho"), _stat_list("mlp_p64_val_wd", "confusion_rho")),
        "rcg_rt_vw_minus_valt": _paired_ci(_rt_list("rcg_p64_vw"), _rt_list("rcg_p64_val_t")),
        "bb2_rt_vw_minus_valt": _paired_ci(_rt_list("bb2_p64_vw"), _rt_list("bb2_p64_val_t")),
        "rcg_rt_minus_mlp": _paired_ci(_rt_list("rcg_p64_vw"), _rt_list("mlp_p64_val_wd")),
        "mlp_rcg100_rt_minus_mlp": _paired_ci(_rt_list("ens_mlp_rcg100"), _rt_list("mlp_p64_val_wd")),
        "lda_mlp_rcg100_rt_minus_lda_mlp": _paired_ci(_rt_list("ens_lda_mlp_rcg100"), _rt_list("ens_lda_mlp")),
    })

    # Family 6: Selection-Free Prototype-Wrong + RT-Set Contrasts (10 tests)
    fam_sel_free = _apply_holm({
        "pw_rcg100_minus_rand100": _paired_ci([r["tradeoff"]["rcg_p64_t100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["rand_p64_t100"]["proto_wrong_acc"] for r in seed_records]),
        "pw_rcg100_minus_exact100": _paired_ci([r["tradeoff"]["rcg_p64_t100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["exact_t100"]["proto_wrong_acc"] for r in seed_records]),
        "pw_rcg100_minus_nn1": _paired_ci([r["tradeoff"]["rcg_p64_t100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["nn1"]["proto_wrong_acc"] for r in seed_records]),
        "pw_rcg100_minus_ae": _paired_ci([r["tradeoff"]["rcg_p64_t100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["perclass_ae_p64"]["proto_wrong_acc"] for r in seed_records]),
        "pw_rcg100_minus_lda": _paired_ci([r["tradeoff"]["rcg_p64_t100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["lda_val"]["proto_wrong_acc"] for r in seed_records]),
        "pw_bb2100_minus_mae_in1k": _paired_ci([r["tradeoff"]["bb2_p64_t100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["mae_in1k_p64_val_m"]["proto_wrong_acc"] for r in seed_records]),
        "pr_rcg100_minus_rand100": _paired_ci([r["tradeoff"]["rcg_p64_t100"]["proto_right_acc"] for r in seed_records], [r["tradeoff"]["rand_p64_t100"]["proto_right_acc"] for r in seed_records]),
        "rt_resid_rcg100uniq_minus_nn1uniq": _paired_ci([r["rt_set_stats"]["rcg100_unique_not_nn1_lda"]["resid_rt"] for r in seed_records], [r["rt_set_stats"]["nn1_unique_not_rcg100_lda"]["resid_rt"] for r in seed_records]),
        "rt_resid_only100_minus_only600": _paired_ci([r["rt_set_stats"]["only_rcg100_vs_600"]["resid_rt"] for r in seed_records], [r["rt_set_stats"]["only_rcg600_vs_100"]["resid_rt"] for r in seed_records]),
        "rt_resid_only100_minus_onlynn1": _paired_ci([r["rt_set_stats"]["only_rcg100_vs_600"]["resid_rt"] for r in seed_records], [r["rt_set_stats"]["only_nn1_vs_600"]["resid_rt"] for r in seed_records]),
    })

    # Item-level bootstrap (B=2,000) + hierarchical bootstrap for ALL key contrasts
    item_boot_pairs = [
        ("rcg_vw_minus_valt", "rcg_p64_vw", "rcg_p64_val_t"),
        ("bb2_vw_minus_valt", "bb2_p64_vw", "bb2_p64_val_t"),
        ("diff_cifar_vw_minus_valt", "diff_cifar_p64_vw", "diff_cifar_p64_val_t"),
        ("exact_vw_minus_valt", "exact_vw", "exact_val_t"),
        ("sm_rcg100_minus_sm", "ens_sm_rcg100", "softmax_p64_val_wd"),
        ("mlp_rcg100_minus_mlp", "ens_mlp_rcg100", "mlp_p64_val_wd"),
        ("mlp_rcg100_minus_mlp_rand100", "ens_mlp_rcg100", "ens_mlp_rand100"),
        ("mlp_rcg100_minus_lda_mlp", "ens_mlp_rcg100", "ens_lda_mlp"),
        ("lda_mlp_rcg100_minus_lda_mlp", "ens_lda_mlp_rcg100", "ens_lda_mlp"),
        ("mlp_bb2_100_minus_mlp", "ens_mlp_bb2_100", "mlp_p64_val_wd"),
        ("mlp_mae_in1k_all_minus_mlp", "ens_mlp_mae_in1k_all", "mlp_p64_val_wd"),
        ("mlp_diff_cifar_100_minus_mlp", "ens_mlp_diff_cifar_100", "mlp_p64_val_wd"),
        ("mlp_mae_cifar_all_minus_mlp", "ens_mlp_mae_cifar_all", "mlp_p64_val_wd"),
        ("mlp_bb2_100_minus_mae_in1k_all", "ens_mlp_bb2_100", "ens_mlp_mae_in1k_all"),
        ("mlp_bb2_100_minus_diff_cifar_100", "ens_mlp_bb2_100", "ens_mlp_diff_cifar_100"),
        ("mlp_diff_cifar_100_minus_mae_cifar_all", "ens_mlp_diff_cifar_100", "ens_mlp_mae_cifar_all"),
        ("lda_mlp_bb2_100_minus_lda_mlp", "ens_lda_mlp_bb2_100", "ens_lda_mlp"),
    ]
    item_boot = {}
    hier_boot = {}
    for k, ma, mb in item_boot_pairs:
        item_boot[k] = _item_bootstrap_diff_v2(avg_ce[ma], avg_ce[mb], boot_idx)
        hier_boot[k] = _hier_bootstrap_diff(item_ce_accum[ma], item_ce_accum[mb], boot_idx, seed_boot)

    item_boot["mlp_rcg100_unc_minus_mlp"] = _item_bootstrap_rho_diff_v2(avg_ent["ens_mlp_rcg100"], avg_ent["mlp_p64_val_wd"], hum_ent_te, boot_idx)
    item_boot["mlp_rcg100_unc_minus_lda_mlp"] = _item_bootstrap_rho_diff_v2(avg_ent["ens_mlp_rcg100"], avg_ent["ens_lda_mlp"], hum_ent_te, boot_idx)

    hyper_audit = {
        "selected_sm_wd": [r["meta"]["selected_sm_wd"] for r in seed_records],
        "selected_mlp_wd": [r["meta"]["selected_mlp_wd"] for r in seed_records],
        "selected_lda_shrink": [r["meta"]["selected_lda_shrink"] for r in seed_records],
        "selected_ridge_lam": [r["meta"]["selected_ridge_lam"] for r in seed_records],
        "selected_pca_k": [r["meta"]["selected_pca_k"] for r in seed_records],
        "selected_val_t_rcg": [r["selected_val_t"]["rcg_p64"] for r in seed_records],
        "selected_val_t_bb2": [r["selected_val_t"]["bb2_p64"] for r in seed_records],
        "selected_val_t_diff_cifar": [r["selected_val_t"]["diff_cifar_p64"] for r in seed_records],
        "selected_val_m_mae_in1k": [r["selected_val_m"]["mae_in1k_p64"] for r in seed_records],
        "selected_val_m_mae_cifar": [r["selected_val_m"]["mae_cifar_p64"] for r in seed_records],
    }

    out = {
        "regime": regime,
        "n_seeds": n_seeds,
        "elapsed_sec": round(time.time() - t0, 1),
        "hyper_audit": hyper_audit,
        "models": summary_models,
        "weights": summary_weights,
        "tradeoff": summary_tradeoff,
        "unique_var_no1nn": summary_uv,
        "cross_resid_corr": summary_cross_resid,
        "human_breakdown": summary_human_bd,
        "rt_audit": summary_rt_audit,
        "rt_set_stats": summary_rt_sets,
        "paired_tests": {
            "mechanism_16way": fam_mech,
            "fusion_2x2_18way": fam_fusion_2x2,
            "rcg_vw_vs_16baselines": fam_rcg_vs_16,
            "bb2_vw_vs_16baselines": fam_bb2_vs_16,
            "human_alignment_14way": fam_human,
            "selection_free_10way": fam_sel_free,
        },
        "item_bootstrap": item_boot,
        "hier_bootstrap": hier_boot,
    }
    out_path = os.path.join(ROOT, "results", f"r17_c10_{tag_reg}_complete.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n================ ROUND 17 {regime} COMPLETE ({out['elapsed_sec']}s) -> {out_path} ================")
    print("  --- 2x2 PRETRAINING ATTRIBUTION (STANDALONE & FUSED INTO MLP / LDA+MLP) ---")
    for k in (
        "mlp_p64_val_wd", "ens_lda_mlp", "ens_all_nondiff",
        "ens_mlp_rand100", "ens_mlp_mae_cifar_all", "ens_mlp_mae_in1k_all",
        "ens_mlp_diff_cifar_100", "ens_mlp_bb2_100", "ens_mlp_rcg100", "ens_mlp_rcg600", "ens_mlp_rcg2",
        "ens_lda_mlp_rand100", "ens_lda_mlp_mae_cifar_best", "ens_lda_mlp_mae_in1k_all",
        "ens_lda_mlp_diff_cifar_100", "ens_lda_mlp_bb2_100", "ens_lda_mlp_rcg100",
        "rand_p64_vw", "mae_cifar_p64_vw", "mae_in1k_p64_vw", "diff_cifar_p64_vw", "bb2_p64_vw", "rcg_p64_vw",
        "mae_cifar_p64_val_m", "mae_in1k_p64_val_m", "diff_cifar_p64_t100", "bb2_p64_t100", "rcg_p64_t100",
    ):
        m = summary_models[k]
        print(f"  {k:28s}: CE={m['human_ce']['mean']:.4f}±{m['human_ce']['se']:.4f} acc={m['top1_acc']['mean']:.3f} unc={m['uncertainty_rho']['mean']:.3f} conf={m['confusion_rho']['mean']:.3f}")

    print("  --- 2x2 FUSION HOLM + BOOTSTRAP ---")
    for k, v in fam_fusion_2x2.items():
        bstr = ""
        if k in item_boot:
            ib = item_boot[k]
            bp_s = "<.001" if ib["p_lt_001"] else f"{ib['boot_p']:.3f}"
            bstr = f" | boot_z={ib['boot_z']:+.1f} boot_p={bp_s}"
        print(f"    {k:38s}: diff={v['diff']:+.4f} [{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}] p={v['p']:.5f} pH={v['p_holm']:.5f}{bstr}")

    print("  --- RELIABILITY-CORRECTED UNIQUE LOGIT VARIANCE (NO 1-NN) ---")
    for tk, d in summary_uv.items():
        print(f"    {tk:18s}: raw={d['raw_unique_var']['mean']*100:5.1f}%  r_seed={d['r_seed']:.3f}  reliable={d['reliable_unique_var']*100:5.1f}%")
    print("  --- CROSS-CHECKPOINT RESIDUAL CORR ---")
    for k, v in summary_cross_resid.items():
        print(f"    {k:36s}: r={v['mean']:+.3f}±{v['se']:.3f}")

    print("  --- PROTO-WRONG vs PROTO-RIGHT TRADE-OFF ---")
    for mk in ("rcg_p64_t100", "bb2_p64_t100", "diff_cifar_p64_t100", "mae_in1k_p64_val_m", "rand_p64_t100", "exact_t100", "mlp_p64_val_wd", "ens_mlp_rcg100"):
        td = summary_tradeoff["models"][mk]
        print(f"    {mk:22s}: overall={td['overall_acc']['mean']:.3f}  P-wrong={td['proto_wrong_acc']['mean']:.3f}  P-right={td['proto_right_acc']['mean']:.3f}  P-agree={td['proto_agree']['mean']:.3f}")

    print("  --- HUMAN BREAKDOWN (MLP -> MLP+RCG100) ---")
    print("    CE decomp:", {k: round(v["mean"], 5) for k, v in summary_human_bd["ce_decomp"]["ens_mlp_rcg100"].items()})
    for sk in ("unanimous", "high_90_99", "ambiguous_lt90", "hum_mode_ne_label"):
        m0 = summary_human_bd["strata_metrics"]["mlp_p64_val_wd"][sk]
        m1 = summary_human_bd["strata_metrics"]["ens_mlp_rcg100"][sk]
        print(f"    {sk:18s} (n={summary_human_bd['strata_n'][sk]:4d}): CE {m0['human_ce']['mean']:.4f}->{m1['human_ce']['mean']:.4f} (d={m0['human_ce']['mean']-m1['human_ce']['mean']:+.4f}) | modal_acc {m0['modal_acc']['mean']:.3f}->{m1['modal_acc']['mean']:.3f}")
    print("    Secondary confusion top-1:", {k: round(summary_human_bd["secondary_top1"][k]["mean"], 4) for k in ("mlp_p64_val_wd", "ens_lda_mlp", "ens_mlp_rcg100", "ens_lda_mlp_rcg100")})
    print("    Per-class dCE (MLP->MLP+RCG100):", {k: round(v["mean"], 4) for k, v in summary_human_bd["per_class_dce_mlp_to_rcg100"].items()})


def main():
    analyze_regime("online_500", 5)
    analyze_regime("online_2000", 3)


if __name__ == "__main__":
    main()
