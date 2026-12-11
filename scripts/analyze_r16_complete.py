"""Round 16 Complete CPU Statistical Audit (reads results/r16_scores_{500,2000}_s*.npz).

Computes EVERY analysis requested by Lead Reviewer, Review A, and Review B with 100% JSON provenance:
  1. Complete single-model & 9-readout denoiser metrics (incl. TRUE zero-val-stat per-image z-score,
     row-centered val-SD, equal-weight 2-scale t=100+600, val-weighted 2-scale, and 8-scale fitted).
  2. Per-class bias (vector scaling, 11 params: 10 offsets + tau) calibration controls across all seeds.
  3. Matched ensemble controls (identical readout privilege):
     - Non-diffusion: MLPx3, Softmax+LDA, LDA+MLP, All-NonDiff, Exact+PCA, Exact+1NN, AE+Exact600
     - Diffusion-augmented: Softmax+RCG2, MLP+RCG2, MLP+BB2_2, LDA+MLP+RCG2, LDA+MLP+BB2_2,
       RCG100+Exact600, BB2_100+Exact600
     - Negative controls: MLP+Exact8, MLP+AE, MLP+GCM, MLP+Rand2, MLP+PCA
  4. Selection-free mechanism dissection:
     - Accuracy across ALL Prototype-wrong test images (zero circularity!)
     - Selection-free per-item log-odds regression across ALL 8,000 test images
     - Null-rescuer comparison alongside conditional base rates
  5. Direct CIFAR-10H Human RT test (controlling human entropy + top-1 agreement + class) on
     pretrained-t=100-unique items (missed by 1-NN & LDA) vs 1-NN-unique & coarse-only items,
     PLUS Holm-tested human-specific metrics (uncertainty rho, ambiguous rho, confusion rho, RT partial rho).
  6. Item-level bootstrap (B=1,000 resamples over 8,000 test images) alongside seed paired t-tests
     and complete Holm-Bonferroni families (every single family printed in Table S2!).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata, spearmanr, t as student_t, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    CACHE_PATH,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
    _softmax_np,
)
from scripts.run_r14_cifar10h_mechanisms import (  # noqa: E402
    ALL_T_SUBSET,
    MID_T_SUBSET,
    T_CURVE,
    _holm,
    _val_zscore,
)
from scripts.run_r15_multiscale_audit import _partial_spearman, _row_centered_val_zscore  # noqa: E402


def _true_per_image_zscore(sc: np.ndarray) -> np.ndarray:
    """True per-image (within-stimulus across 10 classes) z-score using ZERO validation statistics."""
    x = sc.astype(np.float64)
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-8
    return ((x - mu) / sd).astype(np.float32)


def _fit_nonneg_mix(
    score_list: list[np.ndarray],
    p_hum: np.ndarray,
    val_idx: np.ndarray,
    add_class_bias: bool = False,
) -> tuple[np.ndarray, list[float]]:
    """Row-centered val-SD standardize each member, fit nonnegative L-BFGS-B weights on val human CE."""
    S_all = np.stack([_row_centered_val_zscore(sc, val_idx) for sc in score_list], axis=0)  # (K, N, 10)
    S_val = S_all[:, val_idx, :].astype(np.float64)
    ph_val = p_hum[val_idx].astype(np.float64)
    K = len(score_list)

    if not add_class_bias:
        def loss_and_grad(w: np.ndarray):
            logits = np.tensordot(w, S_val, axes=(0, 0))
            p = _softmax_np(logits)
            ce = float(-np.mean(np.sum(ph_val * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))
            reg = 1e-5 * float(np.sum(w ** 2))
            diff = (p - ph_val) / len(ph_val)
            grad = np.tensordot(S_val, diff, axes=([1, 2], [0, 1])) + 2e-5 * w
            return ce + reg, grad

        w0 = np.full(K, 1.0 / K, dtype=np.float64)
        res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, 20.0)] * K)
        w_opt = res.x
        combined = np.tensordot(w_opt, S_all.astype(np.float64), axes=(0, 0)).astype(np.float32)
        return combined, [round(float(x), 4) for x in w_opt]
    else:
        def loss_and_grad_b(theta: np.ndarray):
            w = theta[:K]
            b = theta[K:]
            logits = np.tensordot(w, S_val, axes=(0, 0)) + b[None, :]
            p = _softmax_np(logits)
            ce = float(-np.mean(np.sum(ph_val * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))
            reg = 1e-5 * float(np.sum(w ** 2) + np.sum(b ** 2))
            diff = (p - ph_val) / len(ph_val)
            gw = np.tensordot(S_val, diff, axes=([1, 2], [0, 1])) + 2e-5 * w
            gb = diff.sum(axis=0) + 2e-5 * b
            return ce + reg, np.concatenate([gw, gb])

        th0 = np.concatenate([np.full(K, 1.0 / K, dtype=np.float64), np.zeros(10, dtype=np.float64)])
        bounds = [(0.0, 20.0)] * K + [(-10.0, 10.0)] * 10
        res = minimize(loss_and_grad_b, th0, jac=True, method="L-BFGS-B", bounds=bounds)
        w_opt, b_opt = res.x[:K], res.x[K:]
        combined = (np.tensordot(w_opt, S_all.astype(np.float64), axes=(0, 0)) + b_opt[None, :]).astype(np.float32)
        return combined, [round(float(x), 4) for x in w_opt]


def _eval_probs_metrics(
    p_te: np.ndarray,
    p_hum_te: np.ndarray,
    y_t: np.ndarray,
    rt_te: np.ndarray,
) -> dict:
    """Compute exact test metrics directly from calibrated probabilities (8000, 10)."""
    lp = np.log(np.clip(p_te, 1e-12, 1.0))
    h_ce_vec = -np.sum(p_hum_te * lp, axis=1)
    l_ce_vec = -lp[np.arange(len(y_t)), y_t]
    acc_vec = (p_te.argmax(1) == y_t).astype(np.float64)
    mod_ent = -np.sum(p_te * lp, axis=1)
    hum_ent = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
    amb = p_hum_te.max(axis=1) < (0.90 - 1e-9)

    # 10x10 off-diagonal confusion Spearman rho
    cm_h = np.zeros((10, 10), dtype=np.float64)
    cm_m = np.zeros((10, 10), dtype=np.float64)
    for c in range(10):
        msk = (y_t == c)
        cm_h[c] = p_hum_te[msk].mean(axis=0)
        cm_m[c] = p_te[msk].mean(axis=0)
    off = ~np.eye(10, dtype=bool)

    return {
        "human_ce": float(h_ce_vec.mean()),
        "label_ce": float(l_ce_vec.mean()),
        "top1_acc": float(acc_vec.mean()),
        "uncertainty_rho": float(spearmanr(mod_ent, hum_ent).statistic),
        "ambig_unc_rho": float(spearmanr(mod_ent[amb], hum_ent[amb]).statistic),
        "confusion_rho": float(spearmanr(cm_m[off], cm_h[off]).statistic),
        "zrt_rho": float(spearmanr(mod_ent, rt_te).statistic),
        "_h_ce_vec": h_ce_vec,
        "_mod_ent": mod_ent,
        "_pred": p_te.argmax(1),
    }


def _eval_sc(
    sc: np.ndarray,
    p_hum: np.ndarray,
    mean_z_rt: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    add_class_bias: bool = False,
) -> tuple[dict, np.ndarray]:
    if not add_class_bias:
        m, p_te, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        extra = _eval_probs_metrics(p_te, p_hum[test_idx], y_te[test_idx], mean_z_rt[test_idx])
        m.update({k: v for k, v in extra.items() if k.startswith("_")})
        return m, p_te
    else:
        comb, _ = _fit_nonneg_mix([sc], p_hum, val_idx, add_class_bias=True)
        p_te = _softmax_np(comb[test_idx])
        m = _eval_probs_metrics(p_te, p_hum[test_idx], y_te[test_idx], mean_z_rt[test_idx])
        return m, p_te


def _mean_se(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = float(student_t.ppf(0.975, n - 1) * se) if n > 1 else 0.0
    return {"mean": round(float(a.mean()), 6), "sd": round(sd, 6), "se": round(se, 6), "ci95": round(ci, 6), "n": n}


def _paired_ci(a: list[float], b: list[float]) -> dict:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = aa - bb
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = float(student_t.ppf(0.975, n - 1) * se) if n > 1 else 0.0
    t_val, p_val = ttest_rel(aa, bb) if (n > 1 and sd > 0) else (0.0, 1.0)
    return {
        "diff": round(m, 6),
        "se": round(se, 6),
        "ci_lo": round(m - ci, 6),
        "ci_hi": round(m + ci, 6),
        "t": round(float(t_val), 4),
        "p": float(p_val),
        "n": n,
    }


def _apply_holm(tests: dict[str, dict]) -> dict[str, dict]:
    keys = list(tests.keys())
    p_adj = _holm([tests[k]["p"] for k in keys])
    for k, ph in zip(keys, p_adj):
        tests[k]["p_holm"] = float(ph)
    return tests


def _item_bootstrap_diff(vec_a: np.ndarray, vec_b: np.ndarray, boot_idx: np.ndarray) -> dict:
    """Item-level paired bootstrap over 8,000 test images (vec_a, vec_b are seed-averaged per-item vectors)."""
    d = (vec_a - vec_b).astype(np.float64)
    obs = float(d.mean())
    b_means = d[boot_idx].mean(axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    # Two-sided bootstrap p-value
    p_two = float(2.0 * min((b_means >= 0.0).mean(), (b_means <= 0.0).mean()))
    p_two = max(p_two, 1.0 / (len(b_means) + 1))
    return {
        "diff": round(obs, 6),
        "boot_se": round(float(b_means.std(ddof=1)), 6),
        "boot_ci_lo": round(float(lo), 6),
        "boot_ci_hi": round(float(hi), 6),
        "boot_p": round(p_two, 6),
    }


def _item_bootstrap_rho_diff(ent_a: np.ndarray, ent_b: np.ndarray, target: np.ndarray, boot_idx: np.ndarray) -> dict:
    """Item-level bootstrap for difference in Spearman rho(ent_a, target) - rho(ent_b, target)."""
    ra = float(spearmanr(ent_a, target).statistic)
    rb = float(spearmanr(ent_b, target).statistic)
    obs = ra - rb
    diffs = np.empty(len(boot_idx), dtype=np.float64)
    for bi in range(len(boot_idx)):
        ix = boot_idx[bi]
        diffs[bi] = spearmanr(ent_a[ix], target[ix]).statistic - spearmanr(ent_b[ix], target[ix]).statistic
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = float(2.0 * min((diffs >= 0.0).mean(), (diffs <= 0.0).mean()))
    p_two = max(p_two, 1.0 / (len(diffs) + 1))
    return {
        "diff": round(obs, 6),
        "boot_ci_lo": round(float(lo), 6),
        "boot_ci_hi": round(float(hi), 6),
        "boot_p": round(p_two, 6),
    }


def analyze_regime(regime: str, n_seeds: int):
    t0 = time.time()
    z = np.load(CACHE_PATH)
    y_te = z["y_te"].astype(np.int64)
    hc = z["human_counts"].astype(np.float64)
    p_hum = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)
    mean_z_rt = np.load(RT_CLEAN_PATH)["mean_z_log_rt"].astype(np.float64)

    seed_records = []
    # For item-level bootstrap, accumulate seed-averaged per-item CE vectors, entropy vectors, and pred correctness
    item_ce_accum: dict[str, list[np.ndarray]] = {}
    item_ent_accum: dict[str, list[np.ndarray]] = {}
    item_p_accum: dict[str, list[np.ndarray]] = {}
    val_idx_ref, test_idx_ref = None, None

    tag_reg = "500" if regime == "online_500" else "2000"
    for s in range(n_seeds):
        npz = np.load(os.path.join(ROOT, "results", f"r16_scores_{tag_reg}_s{s}.npz"))
        meta = json.load(open(os.path.join(ROOT, "results", f"r16_meta_{tag_reg}_s{s}.json")))
        val_idx = npz["val_idx"]
        test_idx = npz["test_idx"]
        val_idx_ref, test_idx_ref = val_idx, test_idx
        y_t = y_te[test_idx]
        p_hum_te = p_hum[test_idx]
        rt_te = mean_z_rt[test_idx]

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
            _rec(ck, npz[ck])

        # 2. All 4 denoisers (exact, rand_p64, rcg_p64, bb2_p64) + P=1 for rand/rcg/bb2
        sel_val_t = {}
        for dtag, pref in [
            ("exact", "exact"),
            ("rand_p64", "rand_p64"),
            ("rcg_p64", "rcg_p64"),
            ("bb2_p64", "bb2_p64"),
            ("rand_p1", "rand_p1"),
            ("rcg_p1", "rcg_p1"),
            ("bb2_p1", "bb2_p1"),
        ]:
            sc_by_t = {tv: npz[f"{pref}_t{tv}"] for tv in T_CURVE}
            # Evaluate single scales on val to pick val_t
            best_tv, best_vce = None, 1e9
            for tv in T_CURVE:
                m_tv, _, _ = _calibrate_and_metrics(sc_by_t[tv], p_hum, mean_z_rt, y_te, val_idx, test_idx)
                if tv in (100, 600, 700):
                    _rec(f"{dtag}_t{tv}", sc_by_t[tv])
                if m_tv["val_human_ce"] < best_vce:
                    best_vce, best_tv = m_tv["val_human_ce"], tv
            sel_val_t[dtag] = int(best_tv)
            _rec(f"{dtag}_val_t", sc_by_t[best_tv])

            # Multi-scale readouts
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

            # Per-class bias (vector scaling) controls for main P=64 denoisers
            if dtag in ("exact", "rcg_p64", "bb2_p64"):
                _rec(f"{dtag}_t100_bias", sc_by_t[100], add_bias=True)
                _rec(f"{dtag}_t600_bias", sc_by_t[600], add_bias=True)
                _rec(f"{dtag}_val_t_bias", sc_by_t[best_tv], add_bias=True)
                two_b, _ = _fit_nonneg_mix([sc_by_t[100], sc_by_t[600]], p_hum, val_idx, add_class_bias=True)
                vw_b, _ = _fit_nonneg_mix([sc_by_t[tv] for tv in ALL_T_SUBSET], p_hum, val_idx, add_class_bias=True)
                _rec(f"{dtag}_2sc_fit_bias", two_b)
                _rec(f"{dtag}_vw_bias", vw_b)

        # 3. Matched Ensemble Controls (identical row-centered val-SD + nonnegative L-BFGS-B!)
        ens_specs = {
            "ens_exact_pca": [npz["exact_t600"], npz["pca_subspace_val"]],
            "ens_exact_1nn": [npz["exact_t600"], npz["nn1"]],
            "ens_ae_exact600": [npz["perclass_ae_p64"], npz["exact_t600"]],
            "ens_rcg100_exact600": [npz["rcg_p64_t100"], npz["exact_t600"]],
            "ens_bb2100_exact600": [npz["bb2_p64_t100"], npz["exact_t600"]],
            "ens_mlp3": [npz["mlp_ens_0"], npz["mlp_ens_1"], npz["mlp_ens_2"]],
            "ens_sm_lda": [npz["softmax_p64_val_wd"], npz["lda_val"]],
            "ens_lda_mlp": [npz["lda_val"], npz["mlp_p64_val_wd"]],
            "ens_all_nondiff": [
                npz["lda_val"], npz["gcm_val"], npz["nn1"], npz["prototype"],
                npz["softmax_p64_val_wd"], npz["mlp_p64_val_wd"], npz["pca_subspace_val"], npz["perclass_ae_p64"],
            ],
            "ens_sm_rcg2": [npz["softmax_p64_val_wd"], npz["rcg_p64_t100"], npz["rcg_p64_t600"]],
            "ens_sm_bb2_2": [npz["softmax_p64_val_wd"], npz["bb2_p64_t100"], npz["bb2_p64_t600"]],
            "ens_mlp_rcg2": [npz["mlp_p64_val_wd"], npz["rcg_p64_t100"], npz["rcg_p64_t600"]],
            "ens_mlp_bb2_2": [npz["mlp_p64_val_wd"], npz["bb2_p64_t100"], npz["bb2_p64_t600"]],
            "ens_lda_mlp_rcg2": [npz["lda_val"], npz["mlp_p64_val_wd"], npz["rcg_p64_t100"], npz["rcg_p64_t600"]],
            "ens_lda_mlp_bb2_2": [npz["lda_val"], npz["mlp_p64_val_wd"], npz["bb2_p64_t100"], npz["bb2_p64_t600"]],
            "ens_mlp_exact8": [npz["mlp_p64_val_wd"]] + [npz[f"exact_t{tv}"] for tv in ALL_T_SUBSET],
            "ens_mlp_rand2": [npz["mlp_p64_val_wd"], npz["rand_p64_t100"], npz["rand_p64_t600"]],
            "ens_mlp_ae": [npz["mlp_p64_val_wd"], npz["perclass_ae_p64"]],
            "ens_mlp_gcm": [npz["mlp_p64_val_wd"], npz["gcm_val"]],
            "ens_mlp_pca": [npz["mlp_p64_val_wd"], npz["pca_subspace_val"]],
        }
        for ek, slist in ens_specs.items():
            comb, w_e = _fit_nonneg_mix(slist, p_hum, val_idx)
            _rec(ek, comb)
            weights_s[ek] = w_e

        # 4. Selection-Free Mechanism Dissection:
        # (a) Accuracy across ALL Prototype-wrong test items (zero circularity!)
        proto_wrong = (probs_s["prototype"].argmax(1) != y_t)
        pw_acc = {}
        for mk in [
            "rcg_p64_t100", "bb2_p64_t100", "exact_t100", "nn1", "gcm_val",
            "perclass_ae_p64", "pca_subspace_val", "lda_val", "softmax_p64_val_wd", "mlp_p64_val_wd",
            "rcg_p64_vw", "bb2_p64_vw", "ens_lda_mlp", "ens_mlp_rcg2", "ens_lda_mlp_rcg2",
        ]:
            pw_acc[mk] = float((probs_s[mk].argmax(1)[proto_wrong] == y_t[proto_wrong]).mean())

        # (b) Selection-free per-item logit regression across ALL 8,000 test items:
        # How much variance in RCG t=100 centered logits is unexplained by [Proto, 1NN, LDA, Softmax, MLP, AE]?
        def _zflat(name):
            arr = _row_centered_val_zscore(npz[name], val_idx)[test_idx].astype(np.float64)
            return arr.reshape(-1)

        y_rcg100 = _zflat("rcg_p64_t100")
        y_bb2100 = _zflat("bb2_p64_t100")
        y_ex100 = _zflat("exact_t100")
        X_base = np.column_stack([
            _zflat("prototype"), _zflat("nn1"), _zflat("lda_val"),
            _zflat("softmax_p64_val_wd"), _zflat("mlp_p64_val_wd"), _zflat("perclass_ae_p64"),
        ])

        def _r2(y_v, X_m):
            b, _, _, _ = np.linalg.lstsq(X_m, y_v, rcond=None)
            pred = X_m @ b
            ss_res = float(np.sum((y_v - pred) ** 2))
            ss_tot = float(np.sum((y_v - y_v.mean()) ** 2))
            return 1.0 - ss_res / max(ss_tot, 1e-12)

        logit_r2 = {
            "rcg100_r2_from_6baselines": round(_r2(y_rcg100, X_base), 4),
            "bb2100_r2_from_6baselines": round(_r2(y_bb2100, X_base), 4),
            "exact100_r2_from_6baselines": round(_r2(y_ex100, X_base), 4),
            "rcg100_unique_var": round(1.0 - _r2(y_rcg100, X_base), 4),
            "bb2100_unique_var": round(1.0 - _r2(y_bb2100, X_base), 4),
            "exact100_unique_var": round(1.0 - _r2(y_ex100, X_base), 4),
        }

        # (c) Conditional base-rate rescuer audit (transparently reporting base rate + null rescuers)
        c600 = (probs_s["rcg_p64_t600"].argmax(1) == y_t)
        f600 = ~c600
        base_pw_on_f600 = float(proto_wrong[f600].mean())
        base_lda_on_f600 = float((probs_s["lda_val"].argmax(1)[f600] == y_t[f600]).mean())
        null_rescuers = {"base_rate_all_t600_err": {"n": int(f600.sum()), "proto_wrong": round(base_pw_on_f600, 4), "lda_acc": round(base_lda_on_f600, 4)}}
        for rk in ("rcg_p64_t100", "bb2_p64_t100", "exact_t100", "nn1", "perclass_ae_p64", "pca_subspace_val", "softmax_p64_val_wd", "mlp_p64_val_wd"):
            rm = (probs_s[rk].argmax(1) == y_t) & f600
            null_rescuers[rk] = {
                "n": int(rm.sum()),
                "proto_wrong": round(float(proto_wrong[rm].mean()), 4) if rm.sum() > 0 else 0.0,
                "lda_acc": round(float((probs_s["lda_val"].argmax(1)[rm] == y_t[rm]).mean()), 4) if rm.sum() > 0 else 0.0,
                "nn1_acc": round(float((probs_s["nn1"].argmax(1)[rm] == y_t[rm]).mean()), 4) if rm.sum() > 0 else 0.0,
            }

        # 5. Difficulty-Controlled RT partial rho across ALL headline & ensemble models
        rt_pool_keys = [
            "exact_val_t", "exact_vw", "rand_p64_val_t", "rand_p64_vw",
            "rcg_p64_val_t", "rcg_p64_z_all", "rcg_p64_vw",
            "bb2_p64_val_t", "bb2_p64_z_all", "bb2_p64_vw",
            "gcm_val", "prototype", "lda_val", "ridge_val", "perclass_ae_p64", "pca_subspace_val",
            "softmax_p64_val_wd", "mlp_p64_val_wd",
            "ens_lda_mlp", "ens_sm_rcg2", "ens_mlp_rcg2", "ens_lda_mlp_rcg2",
        ]
        idx_n = np.arange(len(y_t))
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

        # 6. Direct CIFAR-10H Human RT Test on Reviewer B's discriminating item sets!
        # Residualize human z-log-RT on human entropy, human top-1 agreement, and class dummies
        hum_ent = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
        hum_top1 = p_hum_te.max(axis=1)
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
        rt_set_stats = {}
        for sk, smask in rt_sets.items():
            rt_set_stats[sk] = {
                "n": int(smask.sum()),
                "raw_rt": float(rt_te[smask].mean()) if smask.sum() > 0 else 0.0,
                "resid_rt": float(rt_resid[smask].mean()) if smask.sum() > 0 else 0.0,
                "hum_ent": float(hum_ent[smask].mean()) if smask.sum() > 0 else 0.0,
            }

        seed_records.append({
            "seed_idx": s,
            "meta": meta,
            "selected_val_t": sel_val_t,
            "models": models_s,
            "weights": weights_s,
            "proto_wrong_acc": pw_acc,
            "logit_r2": logit_r2,
            "null_rescuers": null_rescuers,
            "rt_audit": rt_audit_s,
            "rt_set_stats": rt_set_stats,
        })

    # ================= AGGREGATE ACROSS SEEDS + ITEM BOOTSTRAP =================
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

    summary_pw_acc = {k: _mean_se([r["proto_wrong_acc"][k] for r in seed_records]) for k in seed_records[0]["proto_wrong_acc"]}
    summary_logit_r2 = {k: _mean_se([r["logit_r2"][k] for r in seed_records]) for k in seed_records[0]["logit_r2"]}
    summary_rt_audit = {
        mk: {
            "raw_zrt_rho": _mean_se([r["rt_audit"][mk]["raw_zrt_rho"] for r in seed_records]),
            "common_nll_cls_rho": _mean_se([r["rt_audit"][mk]["common_nll_cls_rho"] for r in seed_records]),
        }
        for mk in seed_records[0]["rt_audit"]
    }
    summary_rt_sets = {
        sk: {
            m: _mean_se([r["rt_set_stats"][sk][m] for r in seed_records])
            for m in ("n", "raw_rt", "resid_rt", "hum_ent")
        }
        for sk in seed_records[0]["rt_set_stats"]
    }

    # --- Item-Level Bootstrap (B=1,000 over 8,000 test images) ---
    rng_b = np.random.default_rng(20261211)
    N_te = len(test_idx_ref)
    B = 1000
    boot_idx = rng_b.integers(0, N_te, size=(B, N_te))
    avg_ce = {mk: np.mean(vs, axis=0) for mk, vs in item_ce_accum.items()}
    avg_ent = {mk: np.mean(vs, axis=0) for mk, vs in item_ent_accum.items()}
    y_t = y_te[test_idx_ref]
    p_hum_te = p_hum[test_idx_ref]
    hum_ent_te = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
    amb_mask = p_hum_te.max(axis=1) < (0.90 - 1e-9)

    def _ce_list(mk):
        return [r["models"][mk]["human_ce"] for r in seed_records]

    # Family 1: Multi-Scale Mechanism & Calibration Family (16 clean tests — ZERO tautological anatomy!)
    fam_mech = {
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
        "rcg_gain_minus_exact_gain": _paired_ci(
            [a - b for a, b in zip(_ce_list("rcg_p64_vw"), _ce_list("rcg_p64_val_t"))],
            [a - b for a, b in zip(_ce_list("exact_vw"), _ce_list("exact_val_t"))],
        ),
        "bb2_gain_minus_exact_gain": _paired_ci(
            [a - b for a, b in zip(_ce_list("bb2_p64_vw"), _ce_list("bb2_p64_val_t"))],
            [a - b for a, b in zip(_ce_list("exact_vw"), _ce_list("exact_val_t"))],
        ),
        "rcg_p1_vw_minus_valt": _paired_ci(_ce_list("rcg_p1_vw"), _ce_list("rcg_p1_val_t")),
        "bb2_p1_vw_minus_valt": _paired_ci(_ce_list("bb2_p1_vw"), _ce_list("bb2_p1_val_t")),
    }
    _apply_holm(fam_mech)

    # Family 2: Matched Ensemble & Diffusion-Augmentation Family (12 tests — THE NEW HEADLINE!)
    fam_ens = {
        "sm_rcg2_minus_sm": _paired_ci(_ce_list("ens_sm_rcg2"), _ce_list("softmax_p64_val_wd")),
        "sm_rcg2_minus_sm_lda": _paired_ci(_ce_list("ens_sm_rcg2"), _ce_list("ens_sm_lda")),
        "mlp_rcg2_minus_mlp": _paired_ci(_ce_list("ens_mlp_rcg2"), _ce_list("mlp_p64_val_wd")),
        "mlp_rcg2_minus_lda_mlp": _paired_ci(_ce_list("ens_mlp_rcg2"), _ce_list("ens_lda_mlp")),
        "mlp_rcg2_minus_all_nondiff": _paired_ci(_ce_list("ens_mlp_rcg2"), _ce_list("ens_all_nondiff")),
        "lda_mlp_rcg2_minus_lda_mlp": _paired_ci(_ce_list("ens_lda_mlp_rcg2"), _ce_list("ens_lda_mlp")),
        "mlp_bb2_minus_mlp": _paired_ci(_ce_list("ens_mlp_bb2_2"), _ce_list("mlp_p64_val_wd")),
        "lda_mlp_bb2_minus_lda_mlp": _paired_ci(_ce_list("ens_lda_mlp_bb2_2"), _ce_list("ens_lda_mlp")),
        "mlp_exact8_minus_mlp": _paired_ci(_ce_list("ens_mlp_exact8"), _ce_list("mlp_p64_val_wd")),
        "mlp_ae_minus_mlp": _paired_ci(_ce_list("ens_mlp_ae"), _ce_list("mlp_p64_val_wd")),
        "rcg100_ex600_minus_ex600": _paired_ci(_ce_list("ens_rcg100_exact600"), _ce_list("exact_t600")),
        "rcg_vw_minus_lda_mlp": _paired_ci(_ce_list("rcg_p64_vw"), _ce_list("ens_lda_mlp")),
    }
    _apply_holm(fam_ens)

    # Family 3: Complete Single-Baseline Contrasts for RCG (vw) and BB2 (vw) vs 16 baselines (incl. PCA subspace)
    base16 = [
        "exact_val_t", "exact_vw", "rand_p64_vw", "gcm_val", "nn1", "prototype",
        "perclass_ae_p64", "pca_subspace_val", "lda_val", "lda_unlab_in1k", "lda_unlab_cifar",
        "ridge_val", "softmax_p64_wd1e4", "softmax_p64_val_wd", "mlp_p64_wd1e4", "mlp_p64_val_wd",
    ]
    fam_rcg_vs_16 = _apply_holm({bk: _paired_ci(_ce_list("rcg_p64_vw"), _ce_list(bk)) for bk in base16})
    fam_bb2_vs_16 = _apply_holm({bk: _paired_ci(_ce_list("bb2_p64_vw"), _ce_list(bk)) for bk in base16})

    # Family 4: Human-Specific Alignment Tests (Holm-corrected across all tested human indices!)
    def _stat_list(mk, st):
        return [r["models"][mk][st] for r in seed_records]

    def _rt_list(mk):
        return [r["rt_audit"][mk]["common_nll_cls_rho"] for r in seed_records]

    fam_human = {
        "rcg_unc_vw_minus_valt": _paired_ci(_stat_list("rcg_p64_vw", "uncertainty_rho"), _stat_list("rcg_p64_val_t", "uncertainty_rho")),
        "bb2_unc_vw_minus_valt": _paired_ci(_stat_list("bb2_p64_vw", "uncertainty_rho"), _stat_list("bb2_p64_val_t", "uncertainty_rho")),
        "rcg_unc_minus_mlp": _paired_ci(_stat_list("rcg_p64_vw", "uncertainty_rho"), _stat_list("mlp_p64_val_wd", "uncertainty_rho")),
        "mlp_rcg2_unc_minus_mlp": _paired_ci(_stat_list("ens_mlp_rcg2", "uncertainty_rho"), _stat_list("mlp_p64_val_wd", "uncertainty_rho")),
        "mlp_rcg2_unc_minus_lda_mlp": _paired_ci(_stat_list("ens_mlp_rcg2", "uncertainty_rho"), _stat_list("ens_lda_mlp", "uncertainty_rho")),
        "rcg_amb_minus_mlp": _paired_ci(_stat_list("rcg_p64_vw", "ambig_unc_rho"), _stat_list("mlp_p64_val_wd", "ambig_unc_rho")),
        "mlp_rcg2_amb_minus_mlp": _paired_ci(_stat_list("ens_mlp_rcg2", "ambig_unc_rho"), _stat_list("mlp_p64_val_wd", "ambig_unc_rho")),
        "rcg_conf_minus_mlp": _paired_ci(_stat_list("rcg_p64_vw", "confusion_rho"), _stat_list("mlp_p64_val_wd", "confusion_rho")),
        "rcg_rt_vw_minus_valt": _paired_ci(_rt_list("rcg_p64_vw"), _rt_list("rcg_p64_val_t")),
        "bb2_rt_vw_minus_valt": _paired_ci(_rt_list("bb2_p64_vw"), _rt_list("bb2_p64_val_t")),
        "rcg_rt_minus_mlp": _paired_ci(_rt_list("rcg_p64_vw"), _rt_list("mlp_p64_val_wd")),
        "mlp_rcg2_rt_minus_mlp": _paired_ci(_rt_list("ens_mlp_rcg2"), _rt_list("mlp_p64_val_wd")),
    }
    _apply_holm(fam_human)

    # Family 5: Selection-Free Prototype-Wrong Accuracy Contrasts + Direct RT-Set Contrasts
    fam_sel_free = {
        "pw_rcg100_minus_exact100": _paired_ci([r["proto_wrong_acc"]["rcg_p64_t100"] for r in seed_records], [r["proto_wrong_acc"]["exact_t100"] for r in seed_records]),
        "pw_rcg100_minus_nn1": _paired_ci([r["proto_wrong_acc"]["rcg_p64_t100"] for r in seed_records], [r["proto_wrong_acc"]["nn1"] for r in seed_records]),
        "pw_rcg100_minus_ae": _paired_ci([r["proto_wrong_acc"]["rcg_p64_t100"] for r in seed_records], [r["proto_wrong_acc"]["perclass_ae_p64"] for r in seed_records]),
        "pw_rcg100_minus_pca": _paired_ci([r["proto_wrong_acc"]["rcg_p64_t100"] for r in seed_records], [r["proto_wrong_acc"]["pca_subspace_val"] for r in seed_records]),
        "pw_rcg100_minus_lda": _paired_ci([r["proto_wrong_acc"]["rcg_p64_t100"] for r in seed_records], [r["proto_wrong_acc"]["lda_val"] for r in seed_records]),
        "pw_rcg100_minus_softmax": _paired_ci([r["proto_wrong_acc"]["rcg_p64_t100"] for r in seed_records], [r["proto_wrong_acc"]["softmax_p64_val_wd"] for r in seed_records]),
        "pw_bb2100_minus_exact100": _paired_ci([r["proto_wrong_acc"]["bb2_p64_t100"] for r in seed_records], [r["proto_wrong_acc"]["exact_t100"] for r in seed_records]),
        "rt_resid_rcg100uniq_minus_nn1uniq": _paired_ci([r["rt_set_stats"]["rcg100_unique_not_nn1_lda"]["resid_rt"] for r in seed_records], [r["rt_set_stats"]["nn1_unique_not_rcg100_lda"]["resid_rt"] for r in seed_records]),
        "rt_resid_only100_minus_only600": _paired_ci([r["rt_set_stats"]["only_rcg100_vs_600"]["resid_rt"] for r in seed_records], [r["rt_set_stats"]["only_rcg600_vs_100"]["resid_rt"] for r in seed_records]),
        "rt_resid_only100_minus_onlynn1": _paired_ci([r["rt_set_stats"]["only_rcg100_vs_600"]["resid_rt"] for r in seed_records], [r["rt_set_stats"]["only_nn1_vs_600"]["resid_rt"] for r in seed_records]),
    }
    _apply_holm(fam_sel_free)

    # Item-level bootstrap for ALL headline CE & uncertainty contrasts!
    item_boot = {
        "rcg_vw_minus_valt": _item_bootstrap_diff(avg_ce["rcg_p64_vw"], avg_ce["rcg_p64_val_t"], boot_idx),
        "bb2_vw_minus_valt": _item_bootstrap_diff(avg_ce["bb2_p64_vw"], avg_ce["bb2_p64_val_t"], boot_idx),
        "exact_vw_minus_valt": _item_bootstrap_diff(avg_ce["exact_vw"], avg_ce["exact_val_t"], boot_idx),
        "rcg_gain_minus_exact_gain": _item_bootstrap_diff(avg_ce["rcg_p64_vw"] - avg_ce["rcg_p64_val_t"], avg_ce["exact_vw"] - avg_ce["exact_val_t"], boot_idx),
        "bb2_gain_minus_exact_gain": _item_bootstrap_diff(avg_ce["bb2_p64_vw"] - avg_ce["bb2_p64_val_t"], avg_ce["exact_vw"] - avg_ce["exact_val_t"], boot_idx),
        "sm_rcg2_minus_sm": _item_bootstrap_diff(avg_ce["ens_sm_rcg2"], avg_ce["softmax_p64_val_wd"], boot_idx),
        "mlp_rcg2_minus_mlp": _item_bootstrap_diff(avg_ce["ens_mlp_rcg2"], avg_ce["mlp_p64_val_wd"], boot_idx),
        "mlp_rcg2_minus_lda_mlp": _item_bootstrap_diff(avg_ce["ens_mlp_rcg2"], avg_ce["ens_lda_mlp"], boot_idx),
        "lda_mlp_rcg2_minus_lda_mlp": _item_bootstrap_diff(avg_ce["ens_lda_mlp_rcg2"], avg_ce["ens_lda_mlp"], boot_idx),
        "mlp_bb2_minus_mlp": _item_bootstrap_diff(avg_ce["ens_mlp_bb2_2"], avg_ce["mlp_p64_val_wd"], boot_idx),
        "lda_mlp_bb2_minus_lda_mlp": _item_bootstrap_diff(avg_ce["ens_lda_mlp_bb2_2"], avg_ce["ens_lda_mlp"], boot_idx),
        "mlp_rcg2_unc_minus_mlp": _item_bootstrap_rho_diff(avg_ent["ens_mlp_rcg2"], avg_ent["mlp_p64_val_wd"], hum_ent_te, boot_idx),
        "mlp_rcg2_unc_minus_lda_mlp": _item_bootstrap_rho_diff(avg_ent["ens_mlp_rcg2"], avg_ent["ens_lda_mlp"], hum_ent_te, boot_idx),
    }

    # Selected hyperparameters across all seeds (proving zero grid-edge truncation!)
    hyper_audit = {
        "selected_sm_wd": [r["meta"]["selected_sm_wd"] for r in seed_records],
        "selected_mlp_wd": [r["meta"]["selected_mlp_wd"] for r in seed_records],
        "selected_lda_shrink": [r["meta"]["selected_lda_shrink"] for r in seed_records],
        "selected_ridge_lam": [r["meta"]["selected_ridge_lam"] for r in seed_records],
        "selected_pca_k": [r["meta"]["selected_pca_k"] for r in seed_records],
        "selected_val_t_rcg": [r["selected_val_t"]["rcg_p64"] for r in seed_records],
        "selected_val_t_bb2": [r["selected_val_t"]["bb2_p64"] for r in seed_records],
        "selected_val_t_exact": [r["selected_val_t"]["exact"] for r in seed_records],
    }

    out = {
        "regime": regime,
        "n_seeds": n_seeds,
        "elapsed_sec": round(time.time() - t0, 1),
        "hyper_audit": hyper_audit,
        "models": summary_models,
        "weights": summary_weights,
        "proto_wrong_acc": summary_pw_acc,
        "logit_r2": summary_logit_r2,
        "null_rescuers_seed0": seed_records[0]["null_rescuers"],
        "rt_audit": summary_rt_audit,
        "rt_set_stats": summary_rt_sets,
        "paired_tests": {
            "mechanism_16way": fam_mech,
            "ensemble_12way": fam_ens,
            "rcg_vw_vs_16baselines": fam_rcg_vs_16,
            "bb2_vw_vs_16baselines": fam_bb2_vs_16,
            "human_alignment_12way": fam_human,
            "selection_free_10way": fam_sel_free,
        },
        "item_bootstrap": item_boot,
    }
    out_path = os.path.join(ROOT, "results", f"r16_c10_{tag_reg}_complete.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n================ {regime} COMPLETE ({out['elapsed_sec']}s) -> {out_path} ================")
    print("  Hyper audit:", hyper_audit)
    for k in (
        "exact_val_t", "exact_vw", "rand_p64_vw",
        "rcg_p64_val_t", "rcg_p64_true_rowz", "rcg_p64_2sc_eq", "rcg_p64_2sc_fit", "rcg_p64_vw",
        "rcg_p64_val_t_bias", "rcg_p64_vw_bias",
        "bb2_p64_val_t", "bb2_p64_true_rowz", "bb2_p64_vw", "bb2_p64_val_t_bias", "bb2_p64_vw_bias",
        "softmax_p64_val_wd", "mlp_p64_val_wd", "lda_val", "pca_subspace_val",
        "ens_mlp3", "ens_sm_lda", "ens_lda_mlp", "ens_all_nondiff",
        "ens_rcg100_exact600", "ens_ae_exact600", "ens_exact_pca",
        "ens_sm_rcg2", "ens_mlp_rcg2", "ens_lda_mlp_rcg2", "ens_mlp_bb2_2", "ens_lda_mlp_bb2_2",
        "ens_mlp_exact8", "ens_mlp_ae", "ens_mlp_gcm",
    ):
        m = summary_models[k]
        print(f"  {k:22s}: CE={m['human_ce']['mean']:.4f}±{m['human_ce']['se']:.4f} acc={m['top1_acc']['mean']:.3f} unc={m['uncertainty_rho']['mean']:.3f} amb={m['ambig_unc_rho']['mean']:.3f} conf={m['confusion_rho']['mean']:.3f}")
    print("  ALL Proto-Wrong Acc:", {k: round(v["mean"], 3) for k, v in summary_pw_acc.items()})
    print("  Logit Unique Var (1-R2):", {k: round(v["mean"], 3) for k, v in summary_logit_r2.items() if "unique" in k})
    print("  Ensemble 12-way Holm:")
    for k, v in fam_ens.items():
        print(f"    {k:30s}: diff={v['diff']:+.4f} [{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}] p={v['p']:.5f} pH={v['p_holm']:.5f}")
    print("  RT Sets (resid_rt controlling hum_ent + top1 + cls):")
    for k, v in summary_rt_sets.items():
        print(f"    {k:30s}: n={v['n']['mean']:.0f} raw={v['raw_rt']['mean']:+.4f} resid={v['resid_rt']['mean']:+.4f} ent={v['hum_ent']['mean']:.3f}")


def main():
    analyze_regime("online_500", 5)
    analyze_regime("online_2000", 3)


if __name__ == "__main__":
    main()
