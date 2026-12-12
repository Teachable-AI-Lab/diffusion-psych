"""Round 18 Complete CPU Statistical & CogSci Audit (N=5 seeds at BOTH 500 and 2,000 trials!).

Reads:
  - results/r16_scores_{500,2000}_s{0..4}.npz
  - results/r18_scores_{500,2000}_s{0..4}.npz

Computes:
  1. Generative-use vs. Discriminative-use head-to-head on EXACT SAME frozen RCG & BB2 backbones:
       DDAE layer x t linear probes, DDAE PCA-MLP, LoRA+CE fine-tuning (t=0 & t=100), both standalone
       and fused into MLP(z), directly tested against per-class generative score fusion (MLP + RCG/BB2 t=100).
  2. Clean strictly-disjoint 2x2 + Non-Denoising Prior attribution (0 overlap with 5k labeled pool or 10k test):
       {Diffusion, 25%-Dropout DAE, Non-Denoising VAE} x {ImageNet-50k, Disjoint CIFAR-45k, Random} + RCG-1.28M,
       evaluated under BOTH matched 2-weight single-channel AND matched multi-channel readouts.
  3. Label-fit vs. Human-fit fusion control (zero human data for fitting weights & temperatures),
       reducible-gap closure %, and direct tests of residual human uncertainty / RT / non-modal mass beyond label-fit MLP.
  4. Consistent Prototype-wrong & Prototype-right trade-off (with explicit Holm tests of fusion breaking the trade-off),
       and reliability-corrected unique logit variance without 1-NN (reporting BOTH m25 and val_m for DAE, plus CIFAR & VAE).
  5. Six complete seed-level Holm-Bonferroni families with N=5 seeds at BOTH 500 and 2,000 trials, plus
       2,000-resample item-level bootstraps.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import pearsonr, rankdata, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from scripts.analyze_r16_complete import (  # noqa: E402
    _apply_holm,
    _eval_probs_metrics,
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
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    CACHE_PATH,
    CLASS_NAMES,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
    _softmax_np,
)
from scripts.run_r14_cifar10h_mechanisms import (  # noqa: E402
    ALL_T_SUBSET,
    T_CURVE,
    _val_zscore,
)
from scripts.run_r15_multiscale_audit import _partial_spearman, _row_centered_val_zscore  # noqa: E402


def _fit_nonneg_mix_targets(
    score_list: list[np.ndarray],
    targets_all: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    """Identical nonnegative L-BFGS-B fusion fit on arbitrary validation target distribution (e.g., one-hot labels)."""
    S_all = np.stack([_row_centered_val_zscore(sc, val_idx) for sc in score_list], axis=0)
    S_val = S_all[:, val_idx, :].astype(np.float64)
    tgt_val = targets_all[val_idx].astype(np.float64)
    K = len(score_list)

    def loss_and_grad(w: np.ndarray):
        logits = np.tensordot(w, S_val, axes=(0, 0))
        p = _softmax_np(logits)
        ce = float(-np.mean(np.sum(tgt_val * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))
        reg = 1e-5 * float(np.sum(w ** 2))
        diff = (p - tgt_val) / len(tgt_val)
        grad = np.tensordot(S_val, diff, axes=([1, 2], [0, 1])) + 2e-5 * w
        return ce + reg, grad

    w0 = np.full(K, 1.0 / K, dtype=np.float64)
    res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, 20.0)] * K)
    w_opt = res.x
    combined = np.tensordot(w_opt, S_all.astype(np.float64), axes=(0, 0)).astype(np.float32)
    return combined, [round(float(x), 4) for x in w_opt]


def _eval_sc_labelfit(
    sc: np.ndarray,
    p_hum: np.ndarray,
    mean_z_rt: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[dict, np.ndarray]:
    """Fit scalar temperature strictly on ONE-HOT validation labels (ZERO human data!), evaluate on human test metrics."""
    sc_v = sc[val_idx].astype(np.float64)
    sc_v = sc_v - sc_v.mean(axis=1, keepdims=True)
    yv = y_te[val_idx]

    def _nll(log_t: float) -> float:
        tau = math.exp(log_t)
        p = _softmax_np(sc_v * tau)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(yv)), yv], 1e-12, 1.0))))

    res = minimize_scalar(_nll, bounds=(-6.0, 6.0), method="bounded")
    tau = math.exp(float(res.x))
    sc_t = sc[test_idx].astype(np.float64)
    sc_t = sc_t - sc_t.mean(axis=1, keepdims=True)
    p_te = _softmax_np(sc_t * tau)
    m = _eval_probs_metrics(p_te, p_hum[test_idx], y_te[test_idx], mean_z_rt[test_idx])
    m["tau_labelfit"] = round(tau, 5)
    return m, p_te


def _fit_nonmodal_only_test(
    mlp_sc: np.ndarray,
    prior_sc: np.ndarray,
    p_hum: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict:
    """Fit nonnegative weight on non-modal classes only (holding true-class prob fixed to MLP) to test non-modal human confusion signal."""
    s_m = _row_centered_val_zscore(mlp_sc, val_idx).astype(np.float64)
    s_p = _row_centered_val_zscore(prior_sc, val_idx).astype(np.float64)
    # First get MLP baseline probabilities via label-fit temp
    _, p_mlp_v_m = _eval_sc_labelfit(mlp_sc, p_hum, np.zeros(len(y_te)), y_te, val_idx, val_idx)
    _, p_mlp_t = _eval_sc_labelfit(mlp_sc, p_hum, np.zeros(len(y_te)), y_te, val_idx, test_idx)

    def _cond_ce(w_pair, idx, p_base):
        wm, wp = w_pair
        ph = p_hum[idx]
        yt = y_te[idx]
        n = len(idx)
        ar = np.arange(n)
        # Non-true logits only
        logits = wm * s_m[idx] + wp * s_p[idx]
        logits[ar, yt] = -1e9
        q_nt = _softmax_np(logits)
        # Keep true-class probability identical to MLP, redistribute (1 - p_true) over non-true classes
        p_true = np.clip(p_base[ar, yt], 1e-9, 1.0 - 1e-9)
        p_new = q_nt * (1.0 - p_true)[:, None]
        p_new[ar, yt] = p_true
        nontrue_mask = np.ones_like(ph, dtype=bool)
        nontrue_mask[ar, yt] = False
        return float(-np.mean(np.sum(ph * np.log(np.clip(p_new, 1e-12, 1.0)) * nontrue_mask, axis=1)))

    res_base = minimize(lambda x: _cond_ce((x[0], 0.0), val_idx, p_mlp_v_m), [1.0], method="L-BFGS-B", bounds=[(0.0, 20.0)])
    res_both = minimize(lambda x: _cond_ce(x, val_idx, p_mlp_v_m), [float(res_base.x[0]), 0.1], method="L-BFGS-B", bounds=[(0.0, 20.0), (0.0, 20.0)])
    ce_nt_base = _cond_ce((float(res_base.x[0]), 0.0), test_idx, p_mlp_t)
    ce_nt_both = _cond_ce(tuple(float(v) for v in res_both.x), test_idx, p_mlp_t)
    return {
        "nontrue_ce_mlp_only": round(ce_nt_base, 6),
        "nontrue_ce_with_prior": round(ce_nt_both, 6),
        "delta_nontrue_ce": round(ce_nt_both - ce_nt_base, 6),
        "w_prior": round(float(res_both.x[1]), 4),
    }


def analyze_regime(regime: str, n_seeds: int = 5):
    t0 = time.time()
    z = np.load(CACHE_PATH)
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
    val_idx_ref, test_idx_ref = None, None

    for s in range(n_seeds):
        npz16 = np.load(os.path.join(ROOT, "results", f"r16_scores_{tag_reg}_s{s}.npz"))
        npz18 = np.load(os.path.join(ROOT, "results", f"r18_scores_{tag_reg}_s{s}.npz"))
        meta16 = json.load(open(os.path.join(ROOT, "results", f"r16_meta_{tag_reg}_s{s}.json")))
        meta18 = json.load(open(os.path.join(ROOT, "results", f"r18_meta_{tag_reg}_s{s}.json")))
        val_idx = npz16["val_idx"]
        test_idx = npz16["test_idx"]
        val_idx_ref, test_idx_ref = val_idx, test_idx
        y_t = y_te[test_idx]
        p_hum_te = p_hum[test_idx]
        rt_te = mean_z_rt[test_idx]

        def _get(k: str) -> np.ndarray:
            return npz18[k] if k in npz18.files else npz16[k]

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

        # 1. Single controls + Discriminative transfer controls + Non-denoising VAE
        single_keys = [
            "nn1", "prototype", "gcm_val", "lda_val", "lda_unlab_in1k", "lda_unlab_cifar",
            "ridge_val", "perclass_ae_p64", "pca_subspace_val",
            "softmax_p1_val_wd", "softmax_p64_wd1e4", "softmax_p64_val_wd",
            "mlp_p1_val_wd", "mlp_p64_wd1e4", "mlp_p64_val_wd",
            # Non-denoising VAE-In1k
            "vae_in1k_p64_elbo", "vae_in1k_p64_recon",
            # DDAE layer x t probes & LoRA+CE fine-tuning on EXACT SAME frozen RCG & BB2!
            "ddae_rcg_lin_h", "ddae_rcg_lin_zh", "ddae_rcg_mlp_val",
            "lora_ce_rcg_t0", "lora_ce_rcg_t100",
            "ddae_bb2_lin_h", "ddae_bb2_lin_zh", "ddae_bb2_mlp_val",
            "lora_ce_bb2_t0", "lora_ce_bb2_t100",
        ]
        for ck in single_keys:
            _rec(ck, _get(ck))

        # 2. Diffusion denoisers (exact, rand_p64, rcg_p64, bb2_p64, diff_cif45k_p64 + P=1)
        sel_val_t = {}
        for dtag, pref in [
            ("exact", "exact"),
            ("rand_p64", "rand_p64"),
            ("rcg_p64", "rcg_p64"),
            ("bb2_p64", "bb2_p64"),
            ("diff_cif45k_p64", "diff_cif45k_p64"),
            ("rcg_p1", "rcg_p1"),
            ("bb2_p1", "bb2_p1"),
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

            z_all = np.mean([_val_zscore(sc_by_t[tv], val_idx) for tv in ALL_T_SUBSET], axis=0)
            true_rowz = np.mean([_true_per_image_zscore(sc_by_t[tv]) for tv in ALL_T_SUBSET], axis=0)
            two_eq = 0.5 * (_val_zscore(sc_by_t[100], val_idx) + _val_zscore(sc_by_t[600], val_idx))
            two_fit, w_two = _fit_nonneg_mix([sc_by_t[100], sc_by_t[600]], p_hum, val_idx)
            vw_fit, w_all = _fit_nonneg_mix([sc_by_t[tv] for tv in ALL_T_SUBSET], p_hum, val_idx)

            _rec(f"{dtag}_z_all", z_all)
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

        # 3. Feature-Dropout DAEs (dae_in1k & disjoint dae_cif45k)
        sel_val_m = {}
        dae_best_sc = {}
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
            true_rowz_m = np.mean([_true_per_image_zscore(sc_by_m[mv]) for mv in MAE_MASKS], axis=0)
            vw_m, w_m = _fit_nonneg_mix([sc_by_m[mv] for mv in MAE_MASKS], p_hum, val_idx)
            _rec(f"{mtag}_true_rowz", true_rowz_m)
            _rec(f"{mtag}_vw", vw_m)
            weights_s[f"{mtag}_all6"] = w_m

        # 4. Matched Ensembles:
        #    (A) Non-diffusion controls
        #    (B) Generative-use vs. Discriminative-use on EXACT SAME RCG & BB2 backbones!
        #    (C) Clean Disjoint 2x2 + Non-Denoising VAE (BOTH matched 2-weight AND matched multi-channel!)
        mlp_sc = _get("mlp_p64_val_wd")
        sm_sc = _get("softmax_p64_val_wd")
        lda_sc = _get("lda_val")

        ens_specs = {
            # Non-diffusion & hybrid controls
            "ens_exact_pca": [_get("exact_t600"), _get("pca_subspace_val")],
            "ens_ae_exact600": [_get("perclass_ae_p64"), _get("exact_t600")],
            "ens_rcg100_exact600": [_get("rcg_p64_t100"), _get("exact_t600")],
            "ens_mlp3": [_get("mlp_ens_0"), _get("mlp_ens_1"), _get("mlp_ens_2")],
            "ens_sm_lda": [sm_sc, lda_sc],
            "ens_lda_mlp": [lda_sc, mlp_sc],
            "ens_all_nondiff": [
                lda_sc, _get("gcm_val"), _get("nn1"), _get("prototype"),
                sm_sc, mlp_sc, _get("pca_subspace_val"), _get("perclass_ae_p64"),
            ],
            "ens_mlp_exact8": [mlp_sc] + [_get(f"exact_t{tv}") for tv in ALL_T_SUBSET],
            "ens_mlp_ae": [mlp_sc, _get("perclass_ae_p64")],
            "ens_mlp_gcm": [mlp_sc, _get("gcm_val")],
            "ens_mlp_pca": [mlp_sc, _get("pca_subspace_val")],
            "ens_mlp_rand100": [mlp_sc, _get("rand_p64_t100")],
            "ens_mlp_rcg600": [mlp_sc, _get("rcg_p64_t600")],
            # Generative per-class score fusion (2-weight & multi-scale)
            "ens_mlp_rcg100": [mlp_sc, _get("rcg_p64_t100")],
            "ens_mlp_rcg2": [mlp_sc, _get("rcg_p64_t100"), _get("rcg_p64_t600")],
            "ens_mlp_rcg_all8": [mlp_sc] + [_get(f"rcg_p64_t{tv}") for tv in ALL_T_SUBSET],
            "ens_sm_rcg100": [sm_sc, _get("rcg_p64_t100")],
            "ens_lda_mlp_rcg100": [lda_sc, mlp_sc, _get("rcg_p64_t100")],
            # Discriminative-use controls fused into MLP (2 weights each — EXACT match to MLP+RCG100!)
            "ens_mlp_ddae_rcg_lin_h": [mlp_sc, _get("ddae_rcg_lin_h")],
            "ens_mlp_ddae_rcg_lin_zh": [mlp_sc, _get("ddae_rcg_lin_zh")],
            "ens_mlp_ddae_rcg_mlp": [mlp_sc, _get("ddae_rcg_mlp_val")],
            "ens_mlp_lora_ce_rcg_t0": [mlp_sc, _get("lora_ce_rcg_t0")],
            "ens_mlp_lora_ce_rcg_t100": [mlp_sc, _get("lora_ce_rcg_t100")],
            "ens_mlp_lorace_plus_rcg100": [mlp_sc, _get("lora_ce_rcg_t0"), _get("rcg_p64_t100")],
            "ens_mlp_ddae_bb2_lin_zh": [mlp_sc, _get("ddae_bb2_lin_zh")],
            "ens_mlp_ddae_bb2_mlp": [mlp_sc, _get("ddae_bb2_mlp_val")],
            "ens_mlp_lora_ce_bb2_t0": [mlp_sc, _get("lora_ce_bb2_t0")],
            "ens_mlp_lora_ce_bb2_t100": [mlp_sc, _get("lora_ce_bb2_t100")],
            # Clean Disjoint 2x2 + Non-Denoising VAE fused into MLP:
            # (a) Matched 2-weight single-channel
            "ens_mlp_bb2_100": [mlp_sc, _get("bb2_p64_t100")],
            "ens_mlp_diff_cif45k_100": [mlp_sc, _get("diff_cif45k_p64_t100")],
            "ens_mlp_dae_in1k_m25": [mlp_sc, _get("dae_in1k_p64_m25")],
            "ens_mlp_dae_in1k_best": [mlp_sc, dae_best_sc["dae_in1k_p64"]],
            "ens_mlp_dae_cif45k_m25": [mlp_sc, _get("dae_cif45k_p64_m25")],
            "ens_mlp_dae_cif45k_best": [mlp_sc, dae_best_sc["dae_cif45k_p64"]],
            "ens_mlp_vae_in1k_elbo": [mlp_sc, _get("vae_in1k_p64_elbo")],
            "ens_mlp_vae_in1k_recon": [mlp_sc, _get("vae_in1k_p64_recon")],
            # (b) Matched multi-channel (all scales / all masks!)
            "ens_mlp_bb2_all8": [mlp_sc] + [_get(f"bb2_p64_t{tv}") for tv in ALL_T_SUBSET],
            "ens_mlp_diff_cif45k_all8": [mlp_sc] + [_get(f"diff_cif45k_p64_t{tv}") for tv in ALL_T_SUBSET],
            "ens_mlp_dae_in1k_all6": [mlp_sc] + [_get(f"dae_in1k_p64_m{mv}") for mv in MAE_MASKS],
            "ens_mlp_dae_cif45k_all6": [mlp_sc] + [_get(f"dae_cif45k_p64_m{mv}") for mv in MAE_MASKS],
            # LDA+MLP + 2x2/VAE
            "ens_lda_mlp_bb2_100": [lda_sc, mlp_sc, _get("bb2_p64_t100")],
            "ens_lda_mlp_diff_cif45k_100": [lda_sc, mlp_sc, _get("diff_cif45k_p64_t100")],
            "ens_lda_mlp_dae_in1k_m25": [lda_sc, mlp_sc, _get("dae_in1k_p64_m25")],
            "ens_lda_mlp_vae_in1k_elbo": [lda_sc, mlp_sc, _get("vae_in1k_p64_elbo")],
        }
        for ek, slist in ens_specs.items():
            comb, w_e = _fit_nonneg_mix(slist, p_hum, val_idx)
            _rec(ek, comb)
            weights_s[ek] = w_e

        # 5. LABEL-FIT CONTROL (ZERO human data for fitting fusion weights & temperatures!)
        lf_specs = {
            "lf_mlp": [mlp_sc],
            "lf_lda_mlp": [lda_sc, mlp_sc],
            "lf_mlp_rcg100": [mlp_sc, _get("rcg_p64_t100")],
            "lf_mlp_bb2_100": [mlp_sc, _get("bb2_p64_t100")],
            "lf_mlp_diff_cif45k_100": [mlp_sc, _get("diff_cif45k_p64_t100")],
            "lf_mlp_dae_in1k_m25": [mlp_sc, _get("dae_in1k_p64_m25")],
            "lf_mlp_vae_in1k_elbo": [mlp_sc, _get("vae_in1k_p64_elbo")],
            "lf_mlp_lora_ce_rcg_t0": [mlp_sc, _get("lora_ce_rcg_t0")],
            "lf_mlp_ddae_rcg_mlp": [mlp_sc, _get("ddae_rcg_mlp_val")],
        }
        for lfk, slist in lf_specs.items():
            if len(slist) == 1:
                _rec_lf(lfk, slist[0])
            else:
                comb_lf, w_lf = _fit_nonneg_mix_targets(slist, y_oh, val_idx)
                _rec_lf(lfk, comb_lf)
                weights_s[lfk] = w_lf

        # Non-modal-only confusion control (holding MLP true-class prob fixed!)
        nonmodal_ctrl_s = {
            "rcg100": _fit_nonmodal_only_test(mlp_sc, _get("rcg_p64_t100"), p_hum, y_te, val_idx, test_idx),
            "rcg_vw": _fit_nonmodal_only_test(mlp_sc, _fit_nonneg_mix([_get(f"rcg_p64_t{tv}") for tv in ALL_T_SUBSET], p_hum, val_idx)[0], p_hum, y_te, val_idx, test_idx),
            "lda": _fit_nonmodal_only_test(mlp_sc, lda_sc, p_hum, y_te, val_idx, test_idx),
        }

        # 6. Prototype-Wrong & Prototype-Right Trade-Off (consistent val-selected & m25!)
        proto_pred = probs_s["prototype"].argmax(1)
        proto_wrong = (proto_pred != y_t)
        proto_right = ~proto_wrong
        tradeoff_keys = [
            "rcg_p64_t100", "bb2_p64_t100", "diff_cif45k_p64_t100",
            "dae_in1k_p64_m25", "dae_in1k_p64_val_m", "dae_cif45k_p64_m25",
            "vae_in1k_p64_elbo", "rand_p64_t100", "exact_t100", "nn1",
            "perclass_ae_p64", "pca_subspace_val", "lda_val",
            "softmax_p64_val_wd", "mlp_p64_val_wd",
            "lora_ce_rcg_t0", "ddae_rcg_mlp_val",
            "ens_lda_mlp", "ens_mlp_rcg100", "ens_lda_mlp_rcg100",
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

        # 7. Reliability-Corrected Unique Logit Variance WITHOUT 1-NN (ALL priors, both m25 & val_m!)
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
            "lora_ce_rcg_t0": _zflat("lora_ce_rcg_t0"),
            "ddae_rcg_mlp": _zflat("ddae_rcg_mlp_val"),
            "vae_in1k_elbo": _zflat("vae_in1k_p64_elbo"),
            "dae_in1k_m25": _zflat("dae_in1k_p64_m25"),
            "dae_in1k_val_m": _zflat(dae_best_sc["dae_in1k_p64"]),
            "dae_cif45k_m25": _zflat("dae_cif45k_p64_m25"),
            "diff_cif45k_t100": _zflat("diff_cif45k_p64_t100"),
            "bb2_t100": _zflat("bb2_p64_t100"),
            "rcg_t100": _zflat("rcg_p64_t100"),
        }
        logit_uv_s, resid_s = {}, {}
        for tk, yv in uv_targets.items():
            r2_v, rv = _r2_and_resid(yv, X_base5)
            logit_uv_s[tk] = round(1.0 - r2_v, 5)
            resid_s[tk] = rv
            resid_accum.setdefault(tk, []).append(rv)

        cross_resid_s = {}
        for a, b in [
            ("rcg_t100", "bb2_t100"),
            ("rcg_t100", "diff_cif45k_t100"),
            ("rcg_t100", "dae_in1k_m25"),
            ("rcg_t100", "dae_in1k_val_m"),
            ("rcg_t100", "vae_in1k_elbo"),
            ("rcg_t100", "lora_ce_rcg_t0"),
            ("bb2_t100", "diff_cif45k_t100"),
            ("bb2_t100", "dae_in1k_m25"),
            ("bb2_t100", "dae_in1k_val_m"),
            ("bb2_t100", "vae_in1k_elbo"),
            ("diff_cif45k_t100", "dae_cif45k_m25"),
        ]:
            cross_resid_s[f"{a}__vs__{b}"] = float(pearsonr(resid_s[a], resid_s[b]).statistic)

        # 8. Human Breakdown + Residual Human Variance Beyond Label-Fit MLP!
        hum_top1 = p_hum_te.max(axis=1)
        hum_mode = p_hum_te.argmax(axis=1)
        hum_ent = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
        strata_masks = {
            "unanimous": hum_top1 >= (1.0 - 1e-9),
            "high_90_99": (hum_top1 >= (0.90 - 1e-9)) & (hum_top1 < (1.0 - 1e-9)),
            "ambiguous_lt90": hum_top1 < (0.90 - 1e-9),
            "hum_mode_ne_label": hum_mode != y_t,
        }
        p_hum_nt = p_hum_te.copy()
        idx_n = np.arange(len(y_t))
        p_hum_nt[idx_n, y_t] = -1.0
        sec_cls = p_hum_nt.argmax(axis=1)
        sec_mask = p_hum_nt.max(axis=1) >= 0.10

        human_bd_s = {
            "strata_n": {k: int(m.sum()) for k, m in strata_masks.items()},
            "secondary_n": int(sec_mask.sum()),
            "ce_decomp": {},
            "strata_metrics": {},
            "secondary_top1": {},
            "per_class_dce": {},
        }
        lp_mlp = np.log(np.clip(probs_s["mlp_p64_val_wd"], 1e-12, 1.0))
        for mk in ("mlp_p64_val_wd", "ens_lda_mlp", "ens_mlp_rcg100", "lf_mlp_rcg100", "ens_mlp_lora_ce_rcg_t0"):
            pm = probs_s[mk]
            lpm = np.log(np.clip(pm, 1e-12, 1.0))
            ce_vec = -np.sum(p_hum_te * lpm, axis=1)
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
            human_bd_s["strata_metrics"][mk] = {}
            for sk, smask in strata_masks.items():
                human_bd_s["strata_metrics"][mk][sk] = {
                    "human_ce": float(ce_vec[smask].mean()),
                    "modal_acc": float((pm.argmax(1)[smask] == hum_mode[smask]).mean()),
                }
            pm_nt = pm.copy()
            pm_nt[idx_n, y_t] = -1.0
            human_bd_s["secondary_top1"][mk] = float((pm_nt.argmax(1)[sec_mask] == sec_cls[sec_mask]).mean())

        ce_mlp_v = -np.sum(p_hum_te * lp_mlp, axis=1)
        ce_rcg_v = -np.sum(p_hum_te * np.log(np.clip(probs_s["ens_mlp_rcg100"], 1e-12, 1.0)), axis=1)
        for ci, cname in enumerate(CLASS_NAMES):
            cm = (y_t == ci)
            human_bd_s["per_class_dce"][cname] = float((ce_mlp_v[cm] - ce_rcg_v[cm]).mean())

        # Residual human uncertainty & RT partial rho AFTER controlling label-fit MLP entropy + MLP true-class prob + class!
        cls_dum = np.eye(10, dtype=np.float64)[y_t][:, :9]
        p_lf_mlp = probs_s["lf_mlp"]
        ent_lf_mlp = -np.sum(p_lf_mlp * np.log(np.clip(p_lf_mlp, 1e-12, 1.0)), axis=1)
        ptrue_lf_mlp = p_lf_mlp[idx_n, y_t]
        cov_beyond_lf_mlp = np.column_stack([rankdata(ent_lf_mlp), rankdata(ptrue_lf_mlp), cls_dum])

        beyond_lf_mlp_s = {}
        for mk in ("rcg_p64_vw", "rcg_p64_t100", "ens_mlp_rcg100", "lf_mlp_rcg100", "bb2_p64_vw", "lora_ce_rcg_t0", "ddae_rcg_mlp_val", "ens_lda_mlp"):
            pm = probs_s[mk]
            ent_m = -np.sum(pm * np.log(np.clip(pm, 1e-12, 1.0)), axis=1)
            beyond_lf_mlp_s[mk] = {
                "hum_ent_partial_rho": float(_partial_spearman(ent_m, hum_ent, cov_beyond_lf_mlp)),
                "zrt_partial_rho": float(_partial_spearman(ent_m, rt_te, cov_beyond_lf_mlp)),
            }

        # Standard pooled-NLL difficulty-controlled RT partial rho + Direct RT sets
        rt_pool_keys = [
            "exact_val_t", "exact_vw", "rand_p64_val_t", "rand_p64_vw",
            "rcg_p64_val_t", "rcg_p64_vw", "bb2_p64_val_t", "bb2_p64_vw",
            "diff_cif45k_p64_val_t", "diff_cif45k_p64_vw", "dae_in1k_p64_vw", "vae_in1k_p64_elbo",
            "lora_ce_rcg_t0", "ddae_rcg_mlp_val",
            "gcm_val", "prototype", "lda_val", "ridge_val", "perclass_ae_p64", "pca_subspace_val",
            "softmax_p64_val_wd", "mlp_p64_val_wd",
            "ens_lda_mlp", "ens_mlp_rcg100", "ens_lda_mlp_rcg100", "lf_mlp", "lf_mlp_rcg100",
        ]
        nlls = np.stack([-np.log(np.clip(probs_s[k][idx_n, y_t], 1e-12, 1.0)) for k in rt_pool_keys], axis=0)
        cov_common = np.column_stack([rankdata(nlls.mean(axis=0)), cls_dum])
        rt_audit_s = {}
        for mk in rt_pool_keys:
            pm = probs_s[mk]
            ent_m = -np.sum(pm * np.log(np.clip(pm, 1e-12, 1.0)), axis=1)
            rt_audit_s[mk] = {
                "raw_zrt_rho": float(spearmanr(ent_m, rt_te).statistic),
                "common_nll_cls_rho": float(_partial_spearman(ent_m, rt_te, cov_common)),
            }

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
        }
        rt_set_stats = {
            sk: {
                "n": int(sm.sum()),
                "raw_rt": float(rt_te[sm].mean()) if sm.sum() > 0 else 0.0,
                "resid_rt": float(rt_resid[sm].mean()) if sm.sum() > 0 else 0.0,
            }
            for sk, sm in rt_sets.items()
        }

        seed_records.append({
            "seed_idx": s,
            "meta16": meta16,
            "meta18": meta18,
            "selected_val_t": sel_val_t,
            "selected_val_m": sel_val_m,
            "models": models_s,
            "weights": weights_s,
            "nonmodal_ctrl": nonmodal_ctrl_s,
            "tradeoff": tradeoff_s,
            "logit_uv": logit_uv_s,
            "cross_resid": cross_resid_s,
            "human_bd": human_bd_s,
            "beyond_lf_mlp": beyond_lf_mlp_s,
            "rt_audit": rt_audit_s,
            "rt_set_stats": rt_set_stats,
        })

    # ================= AGGREGATE ACROSS ALL 5 SEEDS =================
    summary_models = {}
    for mk in seed_records[0]["models"]:
        summary_models[mk] = {}
        for stat in ("human_ce", "label_ce", "top1_acc", "uncertainty_rho", "ambig_unc_rho", "confusion_rho", "zrt_rho"):
            if stat in seed_records[0]["models"][mk]:
                summary_models[mk][stat] = _mean_se([r["models"][mk][stat] for r in seed_records])

    summary_weights = {}
    for wk in seed_records[0]["weights"]:
        arr = np.array([r["weights"][wk] for r in seed_records], dtype=np.float64)
        summary_weights[wk] = {
            "mean": [round(float(x), 4) for x in arr.mean(axis=0)],
            "se": [round(float(x), 4) for x in (arr.std(axis=0, ddof=1) / math.sqrt(n_seeds))],
        }

    summary_nonmodal = {
        k: {st: _mean_se([r["nonmodal_ctrl"][k][st] for r in seed_records]) for st in ("nontrue_ce_mlp_only", "nontrue_ce_with_prior", "delta_nontrue_ce", "w_prior")}
        for k in seed_records[0]["nonmodal_ctrl"]
    }

    summary_tradeoff = {
        "proto_wrong_n": _mean_se([r["tradeoff"]["proto_wrong_n"] for r in seed_records]),
        "proto_right_n": _mean_se([r["tradeoff"]["proto_right_n"] for r in seed_records]),
        "models": {
            mk: {st: _mean_se([r["tradeoff"][mk][st] for r in seed_records]) for st in ("overall_acc", "proto_wrong_acc", "proto_right_acc", "proto_agree")}
            for mk in seed_records[0]["tradeoff"]
            if mk not in ("proto_wrong_n", "proto_right_n")
        },
    }

    summary_uv = {}
    for tk in seed_records[0]["logit_uv"]:
        uv_ms = _mean_se([r["logit_uv"][tk] for r in seed_records])
        rlist = resid_accum[tk]
        pair_rs = [float(pearsonr(rlist[i], rlist[j]).statistic) for i in range(n_seeds) for j in range(i + 1, n_seeds)]
        r_seed = float(np.mean(pair_rs))
        summary_uv[tk] = {
            "raw_unique_var": uv_ms,
            "r_seed": round(r_seed, 4),
            "reliable_unique_var": round(uv_ms["mean"] * max(r_seed, 0.0), 4),
        }
    summary_cross_resid = {k: _mean_se([r["cross_resid"][k] for r in seed_records]) for k in seed_records[0]["cross_resid"]}

    bd0 = seed_records[0]["human_bd"]
    summary_human_bd = {
        "strata_n": bd0["strata_n"],
        "secondary_n": bd0["secondary_n"],
        "ce_decomp": {
            mk: {st: _mean_se([r["human_bd"]["ce_decomp"][mk][st] for r in seed_records]) for st in ("total_dce_vs_mlp", "true_label_term", "nontrue_conf_term")}
            for mk in bd0["ce_decomp"]
        },
        "strata_metrics": {
            mk: {sk: {st: _mean_se([r["human_bd"]["strata_metrics"][mk][sk][st] for r in seed_records]) for st in ("human_ce", "modal_acc")} for sk in bd0["strata_n"]}
            for mk in bd0["strata_metrics"]
        },
        "secondary_top1": {mk: _mean_se([r["human_bd"]["secondary_top1"][mk] for r in seed_records]) for mk in bd0["secondary_top1"]},
        "per_class_dce": {cn: _mean_se([r["human_bd"]["per_class_dce"][cn] for r in seed_records]) for cn in CLASS_NAMES},
    }

    summary_beyond_lf = {
        mk: {st: _mean_se([r["beyond_lf_mlp"][mk][st] for r in seed_records]) for st in ("hum_ent_partial_rho", "zrt_partial_rho")}
        for mk in seed_records[0]["beyond_lf_mlp"]
    }
    summary_rt_audit = {
        mk: {
            "raw_zrt_rho": _mean_se([r["rt_audit"][mk]["raw_zrt_rho"] for r in seed_records]),
            "common_nll_cls_rho": _mean_se([r["rt_audit"][mk]["common_nll_cls_rho"] for r in seed_records]),
        }
        for mk in seed_records[0]["rt_audit"]
    }
    summary_rt_sets = {
        sk: {m: _mean_se([r["rt_set_stats"][sk][m] for r in seed_records]) for m in ("n", "raw_rt", "resid_rt")}
        for sk in seed_records[0]["rt_set_stats"]
    }

    # --- Item-Level Bootstrap (B=2,000) ---
    rng_b = np.random.default_rng(20261211)
    N_te = len(test_idx_ref)
    B = 2000
    boot_idx = rng_b.integers(0, N_te, size=(B, N_te))
    avg_ce = {mk: np.mean(vs, axis=0) for mk, vs in item_ce_accum.items()}
    avg_ent = {mk: np.mean(vs, axis=0) for mk, vs in item_ent_accum.items()}
    p_hum_te = p_hum[test_idx_ref]
    hum_ent_te = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)

    def _ce(mk):
        return [r["models"][mk]["human_ce"] for r in seed_records]

    def _st(mk, stat):
        return [r["models"][mk][stat] for r in seed_records]

    def _rt(mk):
        return [r["rt_audit"][mk]["common_nll_cls_rho"] for r in seed_records]

    # --- SIX COMPLETE SEED-LEVEL HOLM FAMILIES (N=5 AT BOTH 500 AND 2,000!) ---

    # Family 1: Standalone Multi-Scale Mechanism, Calibration & Objective (16 tests)
    fam_mech = _apply_holm({
        "exact_vw_minus_valt": _paired_ci(_ce("exact_vw"), _ce("exact_val_t")),
        "rand_vw_minus_valt": _paired_ci(_ce("rand_p64_vw"), _ce("rand_p64_val_t")),
        "rcg_truerowz_minus_valt": _paired_ci(_ce("rcg_p64_true_rowz"), _ce("rcg_p64_val_t")),
        "rcg_2sc_eq_minus_valt": _paired_ci(_ce("rcg_p64_2sc_eq"), _ce("rcg_p64_val_t")),
        "rcg_2sc_fit_minus_valt": _paired_ci(_ce("rcg_p64_2sc_fit"), _ce("rcg_p64_val_t")),
        "rcg_vw_minus_valt": _paired_ci(_ce("rcg_p64_vw"), _ce("rcg_p64_val_t")),
        "rcg_vw_bias_minus_valt_bias": _paired_ci(_ce("rcg_p64_vw_bias"), _ce("rcg_p64_val_t_bias")),
        "bb2_vw_minus_valt": _paired_ci(_ce("bb2_p64_vw"), _ce("bb2_p64_val_t")),
        "bb2_vw_bias_minus_valt_bias": _paired_ci(_ce("bb2_p64_vw_bias"), _ce("bb2_p64_val_t_bias")),
        "diff_cif45k_vw_minus_valt": _paired_ci(_ce("diff_cif45k_p64_vw"), _ce("diff_cif45k_p64_val_t")),
        "rcg_p1_vw_minus_valt": _paired_ci(_ce("rcg_p1_vw"), _ce("rcg_p1_val_t")),
        "bb2_p1_vw_minus_valt": _paired_ci(_ce("bb2_p1_vw"), _ce("bb2_p1_val_t")),
        "bb2_vw_minus_dae_in1k_vw": _paired_ci(_ce("bb2_p64_vw"), _ce("dae_in1k_p64_vw")),
        "bb2_vw_minus_vae_in1k_elbo": _paired_ci(_ce("bb2_p64_vw"), _ce("vae_in1k_p64_elbo")),
        "diff_cif45k_vw_minus_dae_cif45k_vw": _paired_ci(_ce("diff_cif45k_p64_vw"), _ce("dae_cif45k_p64_vw")),
        "rcg_vw_minus_lda_mlp": _paired_ci(_ce("rcg_p64_vw"), _ce("ens_lda_mlp")),
    })

    # Family 2: Generative-Use vs. Discriminative-Use Transfer on EXACT SAME Backbones (18 tests — NEW HEADLINE!)
    fam_transfer = _apply_holm({
        # RCG generative score fusion vs MLP, LDA+MLP, All-NonDiff, & negative controls
        "mlp_rcg100_minus_mlp": _paired_ci(_ce("ens_mlp_rcg100"), _ce("mlp_p64_val_wd")),
        "mlp_rcg100_minus_lda_mlp": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_lda_mlp")),
        "mlp_rcg100_minus_all_nondiff": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_all_nondiff")),
        "lda_mlp_rcg100_minus_lda_mlp": _paired_ci(_ce("ens_lda_mlp_rcg100"), _ce("ens_lda_mlp")),
        "lda_mlp_rcg100_minus_all_nondiff": _paired_ci(_ce("ens_lda_mlp_rcg100"), _ce("ens_all_nondiff")),
        # RCG Generative score vs DDAE probes & LoRA+CE fine-tuning (standalone & fused!)
        "mlp_rcg100_minus_ddae_rcg_lin_zh": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ddae_rcg_lin_zh")),
        "mlp_rcg100_minus_ddae_rcg_mlp": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ddae_rcg_mlp_val")),
        "mlp_rcg100_minus_mlp_ddae_rcg_mlp": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_mlp_ddae_rcg_mlp")),
        "mlp_rcg100_minus_lora_ce_rcg_t0": _paired_ci(_ce("ens_mlp_rcg100"), _ce("lora_ce_rcg_t0")),
        "mlp_rcg100_minus_mlp_lora_ce_rcg_t0": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_mlp_lora_ce_rcg_t0")),
        "mlp_rcg100_minus_mlp_lora_ce_rcg_t100": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_mlp_lora_ce_rcg_t100")),
        "mlp_lorace_rcg100_minus_mlp_lorace": _paired_ci(_ce("ens_mlp_lorace_plus_rcg100"), _ce("ens_mlp_lora_ce_rcg_t0")),
        # BB2 Generative score vs BB2 DDAE probe & BB2 LoRA+CE fine-tuning!
        "mlp_bb2_100_minus_mlp_ddae_bb2_mlp": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_ddae_bb2_mlp")),
        "mlp_bb2_100_minus_mlp_lora_ce_bb2_t0": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_lora_ce_bb2_t0")),
        # Negative controls explicitly tested!
        "mlp_rand100_minus_mlp": _paired_ci(_ce("ens_mlp_rand100"), _ce("mlp_p64_val_wd")),
        "mlp_exact8_minus_mlp": _paired_ci(_ce("ens_mlp_exact8"), _ce("mlp_p64_val_wd")),
        "mlp_ae_minus_mlp": _paired_ci(_ce("ens_mlp_ae"), _ce("mlp_p64_val_wd")),
        "mlp_gcm_minus_mlp": _paired_ci(_ce("ens_mlp_gcm"), _ce("mlp_p64_val_wd")),
    })

    # Family 3: Clean Disjoint 2x2 + Non-Denoising VAE Attribution (18 tests, MATCHED 2-weight & multi-channel!)
    fam_2x2 = _apply_holm({
        # Matched 2-weight single-channel fusion into MLP vs MLP
        "mlp_bb2_100_minus_mlp": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("mlp_p64_val_wd")),
        "mlp_dae_in1k_m25_minus_mlp": _paired_ci(_ce("ens_mlp_dae_in1k_m25"), _ce("mlp_p64_val_wd")),
        "mlp_dae_in1k_best_minus_mlp": _paired_ci(_ce("ens_mlp_dae_in1k_best"), _ce("mlp_p64_val_wd")),
        "mlp_vae_in1k_elbo_minus_mlp": _paired_ci(_ce("ens_mlp_vae_in1k_elbo"), _ce("mlp_p64_val_wd")),
        "mlp_diff_cif45k_100_minus_mlp": _paired_ci(_ce("ens_mlp_diff_cif45k_100"), _ce("mlp_p64_val_wd")),
        "mlp_dae_cif45k_m25_minus_mlp": _paired_ci(_ce("ens_mlp_dae_cif45k_m25"), _ce("mlp_p64_val_wd")),
        "mlp_dae_cif45k_best_minus_mlp": _paired_ci(_ce("ens_mlp_dae_cif45k_best"), _ce("mlp_p64_val_wd")),
        # Matched 2-weight objective & data contrasts
        "mlp_bb2_100_minus_dae_in1k_m25": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_dae_in1k_m25")),
        "mlp_bb2_100_minus_dae_in1k_best": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_dae_in1k_best")),
        "mlp_bb2_100_minus_vae_in1k_elbo": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_vae_in1k_elbo")),
        "mlp_dae_in1k_m25_minus_vae_in1k_elbo": _paired_ci(_ce("ens_mlp_dae_in1k_m25"), _ce("ens_mlp_vae_in1k_elbo")),
        "mlp_bb2_100_minus_diff_cif45k_100": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_diff_cif45k_100")),
        "mlp_diff_cif45k_100_minus_dae_cif45k_m25": _paired_ci(_ce("ens_mlp_diff_cif45k_100"), _ce("ens_mlp_dae_cif45k_m25")),
        # Matched multi-channel contrasts (all-8 Diff vs all-6 DAE!)
        "mlp_bb2_all8_minus_dae_in1k_all6": _paired_ci(_ce("ens_mlp_bb2_all8"), _ce("ens_mlp_dae_in1k_all6")),
        "mlp_diff_cif45k_all8_minus_dae_cif45k_all6": _paired_ci(_ce("ens_mlp_diff_cif45k_all8"), _ce("ens_mlp_dae_cif45k_all6")),
        # Scale contrast (RCG 1.28M/63M vs BB2 50k/9M) & Single-scale vs 2-scale / t=600
        "mlp_rcg100_minus_bb2_100": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_mlp_bb2_100")),
        "mlp_rcg100_minus_rcg600": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_mlp_rcg600")),
        "mlp_rcg100_minus_rcg2": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_mlp_rcg2")),
    })

    # Family 4: Standalone RCG & BB2 vs 16 single baselines
    base16 = [
        "exact_val_t", "exact_vw", "rand_p64_vw", "gcm_val", "nn1", "prototype",
        "perclass_ae_p64", "pca_subspace_val", "lda_val", "lda_unlab_in1k", "lda_unlab_cifar",
        "ridge_val", "softmax_p64_wd1e4", "softmax_p64_val_wd", "mlp_p64_wd1e4", "mlp_p64_val_wd",
    ]
    fam_rcg_vs_16 = _apply_holm({bk: _paired_ci(_ce("rcg_p64_vw"), _ce(bk)) for bk in base16})
    fam_bb2_vs_16 = _apply_holm({bk: _paired_ci(_ce("bb2_p64_vw"), _ce(bk)) for bk in base16})

    # Family 5: Human Alignment, Label-Fit Control, & Residual Human Variance Beyond Label-Fit MLP (14 tests)
    fam_human = _apply_holm({
        "lf_mlp_rcg100_minus_lf_mlp_hce": _paired_ci(_ce("lf_mlp_rcg100"), _ce("lf_mlp")),
        "lf_mlp_rcg100_minus_lf_lora_ce_hce": _paired_ci(_ce("lf_mlp_rcg100"), _ce("lf_mlp_lora_ce_rcg_t0")),
        "lf_mlp_rcg100_minus_lf_ddae_mlp_hce": _paired_ci(_ce("lf_mlp_rcg100"), _ce("lf_mlp_ddae_rcg_mlp")),
        "rcg_unc_vw_minus_valt": _paired_ci(_st("rcg_p64_vw", "uncertainty_rho"), _st("rcg_p64_val_t", "uncertainty_rho")),
        "mlp_rcg100_unc_minus_mlp": _paired_ci(_st("ens_mlp_rcg100", "uncertainty_rho"), _st("mlp_p64_val_wd", "uncertainty_rho")),
        "mlp_rcg100_unc_minus_lda_mlp": _paired_ci(_st("ens_mlp_rcg100", "uncertainty_rho"), _st("ens_lda_mlp", "uncertainty_rho")),
        "lf_mlp_rcg100_unc_minus_lf_mlp": _paired_ci(_st("lf_mlp_rcg100", "uncertainty_rho"), _st("lf_mlp", "uncertainty_rho")),
        "mlp_rcg100_rt_minus_mlp": _paired_ci(_rt("ens_mlp_rcg100"), _rt("mlp_p64_val_wd")),
        "lda_mlp_rcg100_rt_minus_lda_mlp": _paired_ci(_rt("ens_lda_mlp_rcg100"), _rt("ens_lda_mlp")),
        "lf_mlp_rcg100_rt_minus_lf_mlp": _paired_ci(_rt("lf_mlp_rcg100"), _rt("lf_mlp")),
        "beyond_lf_ent_rcg100_vs_zero": _paired_ci([r["beyond_lf_mlp"]["lf_mlp_rcg100"]["hum_ent_partial_rho"] for r in seed_records], [0.0] * n_seeds),
        "beyond_lf_zrt_rcg100_vs_zero": _paired_ci([r["beyond_lf_mlp"]["lf_mlp_rcg100"]["zrt_partial_rho"] for r in seed_records], [0.0] * n_seeds),
        "beyond_lf_ent_rcg100_minus_lorace": _paired_ci([r["beyond_lf_mlp"]["lf_mlp_rcg100"]["hum_ent_partial_rho"] for r in seed_records], [r["beyond_lf_mlp"]["lora_ce_rcg_t0"]["hum_ent_partial_rho"] for r in seed_records]),
        "nonmodal_ctrl_rcg100_vs_zero": _paired_ci([r["nonmodal_ctrl"]["rcg100"]["delta_nontrue_ce"] for r in seed_records], [0.0] * n_seeds),
    })

    # Family 6: Selection-Free Prototype Trade-Off (incl. explicit fusion test!) & RT Sets (12 tests)
    fam_sel_free = _apply_holm({
        "pw_rcg100_minus_rand100": _paired_ci([r["tradeoff"]["rcg_p64_t100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["rand_p64_t100"]["proto_wrong_acc"] for r in seed_records]),
        "pw_rcg100_minus_exact100": _paired_ci([r["tradeoff"]["rcg_p64_t100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["exact_t100"]["proto_wrong_acc"] for r in seed_records]),
        "pw_rcg100_minus_mlp": _paired_ci([r["tradeoff"]["rcg_p64_t100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["mlp_p64_val_wd"]["proto_wrong_acc"] for r in seed_records]),
        "pw_bb2100_minus_dae_in1k_m25": _paired_ci([r["tradeoff"]["bb2_p64_t100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["dae_in1k_p64_m25"]["proto_wrong_acc"] for r in seed_records]),
        "pw_bb2100_minus_vae_in1k": _paired_ci([r["tradeoff"]["bb2_p64_t100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["vae_in1k_p64_elbo"]["proto_wrong_acc"] for r in seed_records]),
        "pr_rcg100_minus_rand100": _paired_ci([r["tradeoff"]["rcg_p64_t100"]["proto_right_acc"] for r in seed_records], [r["tradeoff"]["rand_p64_t100"]["proto_right_acc"] for r in seed_records]),
        "pw_mlp_rcg100_minus_mlp": _paired_ci([r["tradeoff"]["ens_mlp_rcg100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["mlp_p64_val_wd"]["proto_wrong_acc"] for r in seed_records]),
        "pr_mlp_rcg100_minus_mlp": _paired_ci([r["tradeoff"]["ens_mlp_rcg100"]["proto_right_acc"] for r in seed_records], [r["tradeoff"]["mlp_p64_val_wd"]["proto_right_acc"] for r in seed_records]),
        "pw_mlp_rcg100_minus_lorace": _paired_ci([r["tradeoff"]["ens_mlp_rcg100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["lora_ce_rcg_t0"]["proto_wrong_acc"] for r in seed_records]),
        "rt_resid_rcg100uniq_minus_nn1uniq": _paired_ci([r["rt_set_stats"]["rcg100_unique_not_nn1_lda"]["resid_rt"] for r in seed_records], [r["rt_set_stats"]["nn1_unique_not_rcg100_lda"]["resid_rt"] for r in seed_records]),
        "rt_resid_only100_minus_only600": _paired_ci([r["rt_set_stats"]["only_rcg100_vs_600"]["resid_rt"] for r in seed_records], [r["rt_set_stats"]["only_rcg600_vs_100"]["resid_rt"] for r in seed_records]),
        "rt_resid_only100_minus_onlynn1": _paired_ci([r["rt_set_stats"]["only_rcg100_vs_600"]["resid_rt"] for r in seed_records], [r["rt_set_stats"]["only_nn1_vs_600"]["resid_rt"] for r in seed_records]),
    })

    item_boot_pairs = [
        ("rcg_vw_minus_valt", "rcg_p64_vw", "rcg_p64_val_t"),
        ("mlp_rcg100_minus_mlp", "ens_mlp_rcg100", "mlp_p64_val_wd"),
        ("mlp_rcg100_minus_mlp_lora_ce_rcg_t0", "ens_mlp_rcg100", "ens_mlp_lora_ce_rcg_t0"),
        ("mlp_rcg100_minus_mlp_ddae_rcg_mlp", "ens_mlp_rcg100", "ens_mlp_ddae_rcg_mlp"),
        ("mlp_bb2_100_minus_mlp_lora_ce_bb2_t0", "ens_mlp_bb2_100", "ens_mlp_lora_ce_bb2_t0"),
        ("mlp_bb2_100_minus_mlp_ddae_bb2_mlp", "ens_mlp_bb2_100", "ens_mlp_ddae_bb2_mlp"),
        ("mlp_bb2_100_minus_mlp", "ens_mlp_bb2_100", "mlp_p64_val_wd"),
        ("mlp_dae_in1k_m25_minus_mlp", "ens_mlp_dae_in1k_m25", "mlp_p64_val_wd"),
        ("mlp_vae_in1k_elbo_minus_mlp", "ens_mlp_vae_in1k_elbo", "mlp_p64_val_wd"),
        ("mlp_diff_cif45k_100_minus_mlp", "ens_mlp_diff_cif45k_100", "mlp_p64_val_wd"),
        ("mlp_dae_cif45k_m25_minus_mlp", "ens_mlp_dae_cif45k_m25", "mlp_p64_val_wd"),
        ("mlp_bb2_100_minus_dae_in1k_m25", "ens_mlp_bb2_100", "ens_mlp_dae_in1k_m25"),
        ("mlp_bb2_100_minus_vae_in1k_elbo", "ens_mlp_bb2_100", "ens_mlp_vae_in1k_elbo"),
        ("mlp_bb2_100_minus_diff_cif45k_100", "ens_mlp_bb2_100", "ens_mlp_diff_cif45k_100"),
        ("lf_mlp_rcg100_minus_lf_mlp", "lf_mlp_rcg100", "lf_mlp"),
    ]
    item_boot = {k: _item_bootstrap_diff_v2(avg_ce[ma], avg_ce[mb], boot_idx) for k, ma, mb in item_boot_pairs}
    item_boot["mlp_rcg100_unc_minus_mlp"] = _item_bootstrap_rho_diff_v2(avg_ent["ens_mlp_rcg100"], avg_ent["mlp_p64_val_wd"], hum_ent_te, boot_idx)
    item_boot["lf_mlp_rcg100_unc_minus_lf_mlp"] = _item_bootstrap_rho_diff_v2(avg_ent["lf_mlp_rcg100"], avg_ent["lf_mlp"], hum_ent_te, boot_idx)

    # Reducible gap closure relative to human entropy floor
    hum_floor = float(-np.mean(np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)))
    mlp_ce = summary_models["mlp_p64_val_wd"]["human_ce"]["mean"]
    red_gap = mlp_ce - hum_floor
    gap_closure = {
        k: round((mlp_ce - summary_models[k]["human_ce"]["mean"]) / red_gap * 100.0, 2)
        for k in (
            "ens_lda_mlp", "ens_mlp_rcg100", "ens_lda_mlp_rcg100", "ens_mlp_bb2_100",
            "ens_mlp_dae_in1k_m25", "ens_mlp_vae_in1k_elbo", "ens_mlp_diff_cif45k_100",
            "ens_mlp_dae_cif45k_m25", "ens_mlp_lora_ce_rcg_t0", "ens_mlp_ddae_rcg_mlp",
        )
    }

    hyper_audit = {
        "selected_sm_wd": [r["meta16"]["selected_sm_wd"] for r in seed_records],
        "selected_mlp_wd": [r["meta16"]["selected_mlp_wd"] for r in seed_records],
        "selected_lda_shrink": [r["meta16"]["selected_lda_shrink"] for r in seed_records],
        "selected_ridge_lam": [r["meta16"]["selected_ridge_lam"] for r in seed_records],
        "selected_pca_k": [r["meta16"]["selected_pca_k"] for r in seed_records],
        "selected_val_m_dae_in1k": [r["selected_val_m"]["dae_in1k_p64"] for r in seed_records],
        "selected_val_m_dae_cif45k": [r["selected_val_m"]["dae_cif45k_p64"] for r in seed_records],
        "ddae_rcg_mlp_cfg": [r["meta18"]["ddae_rcg_mlp_cfg"] for r in seed_records],
        "lora_ce_rcg_t0": [r["meta18"]["lora_ce_rcg_t0"] for r in seed_records],
        "lora_ce_bb2_t0": [r["meta18"]["lora_ce_bb2_t0"] for r in seed_records],
    }

    out = {
        "regime": regime,
        "n_seeds": n_seeds,
        "elapsed_sec": round(time.time() - t0, 1),
        "human_entropy_floor": round(hum_floor, 5),
        "reducible_gap_mlp": round(red_gap, 5),
        "gap_closure_pct": gap_closure,
        "hyper_audit": hyper_audit,
        "models": summary_models,
        "weights": summary_weights,
        "nonmodal_ctrl": summary_nonmodal,
        "tradeoff": summary_tradeoff,
        "unique_var_no1nn": summary_uv,
        "cross_resid_corr": summary_cross_resid,
        "human_breakdown": summary_human_bd,
        "beyond_lf_mlp": summary_beyond_lf,
        "rt_audit": summary_rt_audit,
        "rt_set_stats": summary_rt_sets,
        "paired_tests": {
            "mechanism_16way": fam_mech,
            "transfer_vs_gen_18way": fam_transfer,
            "attribution_2x2_18way": fam_2x2,
            "rcg_vw_vs_16baselines": fam_rcg_vs_16,
            "bb2_vw_vs_16baselines": fam_bb2_vs_16,
            "human_and_labelfit_14way": fam_human,
            "selection_free_12way": fam_sel_free,
        },
        "item_bootstrap": item_boot,
    }
    out_path = os.path.join(ROOT, "results", f"r18_c10_{tag_reg}_complete.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n================ ROUND 18 {regime} (N={n_seeds}, {out['elapsed_sec']}s) -> {out_path} ================")
    print("  === A. GENERATIVE-USE vs. DISCRIMINATIVE-USE ON EXACT SAME BACKBONES ===")
    for k in (
        "mlp_p64_val_wd", "ens_lda_mlp",
        "ddae_rcg_lin_h", "ddae_rcg_lin_zh", "ddae_rcg_mlp_val", "lora_ce_rcg_t0", "lora_ce_rcg_t100",
        "ens_mlp_ddae_rcg_lin_zh", "ens_mlp_ddae_rcg_mlp", "ens_mlp_lora_ce_rcg_t0", "ens_mlp_lora_ce_rcg_t100",
        "ens_mlp_rcg100", "ens_mlp_lorace_plus_rcg100", "ens_lda_mlp_rcg100",
        "ddae_bb2_lin_zh", "ddae_bb2_mlp_val", "lora_ce_bb2_t0", "lora_ce_bb2_t100",
        "ens_mlp_ddae_bb2_mlp", "ens_mlp_lora_ce_bb2_t0", "ens_mlp_bb2_100",
    ):
        m = summary_models[k]
        print(f"  {k:30s}: CE={m['human_ce']['mean']:.4f}±{m['human_ce']['se']:.4f} acc={m['top1_acc']['mean']:.3f} unc={m['uncertainty_rho']['mean']:.3f}")

    print("  === B. CLEAN DISJOINT 2x2 + NON-DENOISING VAE (STANDALONE & FUSED) ===")
    for k in (
        "rand_p64_vw", "vae_in1k_p64_elbo", "vae_in1k_p64_recon",
        "dae_cif45k_p64_m25", "dae_cif45k_p64_val_m", "dae_cif45k_p64_vw",
        "diff_cif45k_p64_t100", "diff_cif45k_p64_vw",
        "dae_in1k_p64_m25", "dae_in1k_p64_val_m", "dae_in1k_p64_vw",
        "bb2_p64_t100", "bb2_p64_vw", "rcg_p64_vw",
        "ens_mlp_rand100", "ens_mlp_vae_in1k_elbo", "ens_mlp_vae_in1k_recon",
        "ens_mlp_dae_cif45k_m25", "ens_mlp_dae_cif45k_best", "ens_mlp_dae_cif45k_all6",
        "ens_mlp_diff_cif45k_100", "ens_mlp_diff_cif45k_all8",
        "ens_mlp_dae_in1k_m25", "ens_mlp_dae_in1k_best", "ens_mlp_dae_in1k_all6",
        "ens_mlp_bb2_100", "ens_mlp_bb2_all8", "ens_mlp_rcg100", "ens_mlp_rcg_all8",
    ):
        m = summary_models[k]
        print(f"  {k:30s}: CE={m['human_ce']['mean']:.4f}±{m['human_ce']['se']:.4f} acc={m['top1_acc']['mean']:.3f} unc={m['uncertainty_rho']['mean']:.3f}")

    print("  === C. TRANSFER vs GEN HOLM (N=5 SEED-LEVEL!) ===")
    for k, v in fam_transfer.items():
        print(f"    {k:40s}: diff={v['diff']:+.4f} [{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}] p={v['p']:.5f} pH={v['p_holm']:.5f}")

    print("  === D. 2x2 + VAE ATTRIBUTION HOLM (N=5 SEED-LEVEL!) ===")
    for k, v in fam_2x2.items():
        print(f"    {k:42s}: diff={v['diff']:+.4f} [{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}] p={v['p']:.5f} pH={v['p_holm']:.5f}")

    print("  === E. LABEL-FIT CONTROL & RESIDUAL HUMAN VARIANCE BEYOND LABEL-FIT MLP ===")
    for k in ("lf_mlp", "lf_lda_mlp", "lf_mlp_rcg100", "lf_mlp_bb2_100", "lf_mlp_diff_cif45k_100", "lf_mlp_dae_in1k_m25", "lf_mlp_vae_in1k_elbo", "lf_mlp_lora_ce_rcg_t0", "lf_mlp_ddae_rcg_mlp"):
        m = summary_models[k]
        print(f"  {k:28s}: humCE={m['human_ce']['mean']:.4f} labCE={m['label_ce']['mean']:.4f} acc={m['top1_acc']['mean']:.3f} unc={m['uncertainty_rho']['mean']:.3f}")
    print("  Beyond label-fit MLP partial rho (hum_ent / zrt):")
    for mk, d in summary_beyond_lf.items():
        print(f"    {mk:22s}: hum_ent={d['hum_ent_partial_rho']['mean']:+.4f}±{d['hum_ent_partial_rho']['se']:.4f} | zrt={d['zrt_partial_rho']['mean']:+.4f}±{d['zrt_partial_rho']['se']:.4f}")
    print("  Non-modal-only confusion control:", {k: round(v["delta_nontrue_ce"]["mean"], 5) for k, v in summary_nonmodal.items()})
    print("  Gap closure %:", gap_closure)


def main():
    analyze_regime("online_500", 5)
    analyze_regime("online_2000", 5)


if __name__ == "__main__":
    main()
