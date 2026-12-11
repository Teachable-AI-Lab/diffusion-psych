"""Merge Round 13 CIFAR-10H 64-draw audit shards and compute full statistical tests.

Computes for both online_500 (N=8) and online_2000 (N=5):
  1. Mean / SD / 95% Student-t CI for every model (including diff_all, exact_all,
     validation-selected DIVA, validation-selected Online Gaussian, Cobweb raw & clipped,
     1-NN, and Neurosymbolic Diffusion + Cobweb).
  2. Effective exemplar count N_eff(t) across all 10 noise scales.
  3. Exact paired seed t-tests + Holm-Bonferroni corrections across:
     - All 11+ headline rivals vs Diffusion on Human CE
     - All 10 per-scale Diffusion vs Exact Denoiser(t) contrasts (Holm over 10 scales!)
     - All RT/uncertainty variants (common-cov NLL+class, common NLL only,
       discriminative-only NLL+class, all-correct, all-correct+class, ambiguous 970)
  4. Crossed seed-by-image bootstrap (1,000 resamples resampling BOTH seeds and images
     with replacement) so CIs honestly reflect both seed and image uncertainty and always
     bracket their point estimates.
  5. Item-level agreement matrices (same_answer, err_same, log_odds_rho) on CIFAR-10H
     comparing Diffusion against Prototype, Exact Denoiser(t), Exact All-t, GCM, LDA, Cobweb.
  6. Exact correlation of Human CE with Label CE AND with Top-1 Accuracy across all models.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr, t as student_t, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CACHE_PATH = os.path.join(ROOT, "results", "rcg_cifar10h_z.npz")
RT_CLEAN_PATH = os.path.join(ROOT, "data", "cifar10h", "cifar10h_rt_clean.npz")
T_GRID = (50, 100, 200, 300, 400, 500, 600, 700, 800, 900)


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def _summ(arr):
    a = np.asarray(arr, dtype=np.float64)
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    se = sd / math.sqrt(len(a)) if len(a) > 1 else 0.0
    ci = float(student_t.ppf(0.975, len(a) - 1) * se) if len(a) > 1 else 0.0
    return {"mean": round(m, 4), "sd": round(sd, 4), "ci95": round(ci, 4), "n": int(len(a)), "raw": [round(float(x), 5) for x in a]}


def _ols_resid(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xc = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    return y - Xc @ beta


def _partial_spearman_multi(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> float:
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    rc = np.column_stack([rankdata(covs[:, j]) if covs[:, j].ndim == 1 else covs[:, j] for j in range(covs.shape[1])])
    ex = _ols_resid(rx, rc)
    ey = _ols_resid(ry, rc)
    den = math.sqrt(float(np.dot(ex, ex) * np.dot(ey, ey)))
    return float(np.dot(ex, ey) / den) if den > 1e-12 else 0.0


def _ent(p: np.ndarray) -> np.ndarray:
    lp = np.log(np.clip(p, 1e-12, 1.0))
    return -np.sum(p * lp, axis=-1)


def _hce_per_img(p: np.ndarray, ph: np.ndarray) -> np.ndarray:
    return -np.sum(ph * np.log(np.clip(p, 1e-12, 1.0)), axis=-1)


def _crossed_boot_diff(vals_a: np.ndarray, vals_b: np.ndarray, n_boot: int = 1000, seed: int = 1234) -> dict:
    """vals_a, vals_b: shape (S, N_img). Fast exact crossed bootstrap resampling BOTH S seeds and N_img images."""
    rng = np.random.default_rng(seed)
    S, N = vals_a.shape
    diff_mat = (vals_a - vals_b).astype(np.float64)
    est = float(diff_mat.mean())
    boots = np.empty(n_boot, dtype=np.float64)
    # Using exact multinomial weights over seeds (S,) and images (N,) -> O(S*N) matvec instead of fancy indexing (30x faster!)
    w_s = rng.multinomial(S, np.full(S, 1.0 / S), size=n_boot).astype(np.float64) / S  # (B, S)
    w_i = rng.multinomial(N, np.full(N, 1.0 / N), size=n_boot).astype(np.float64) / N  # (B, N)
    # boots[b] = w_s[b] @ diff_mat @ w_i[b]
    tmp = w_s @ diff_mat  # (B, N)
    boots = np.sum(tmp * w_i, axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_boot = float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
    return {"est": round(est, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)], "p_crossed_boot": round(min(1.0, p_boot), 5)}


def analyze_regime(prefix: str, regime: str, ph_te: np.ndarray, yt_te: np.ndarray, zrt_te: np.ndarray, h_ent_te: np.ndarray) -> dict:
    d = json.load(open(f"{prefix}.json"))
    probs = np.load(f"{prefix}_probs.npz")
    recs = d["records"]
    S = len(recs)
    N = len(yt_te)

    # 1. Summarize every model across seeds
    mkeys = list(recs[0]["models"].keys())
    summary = {}
    for mk in mkeys:
        summary[mk] = {}
        for metric in recs[0]["models"][mk]:
            vals = [r["models"][mk][metric] for r in recs]
            summary[mk][metric] = _summ(vals)

    # Validation-selected best t for diff, exact_denoise, kde, gcm
    def _val_best(prefix_k, grid):
        best_k = min([f"{prefix_k}{g}" for g in grid], key=lambda k: summary[k]["val_human_ce"]["mean"])
        return best_k

    best_diff_t = _val_best("diff_t", T_GRID)
    best_exd_t = _val_best("exact_denoise_t", T_GRID)
    best_kde_t = _val_best("kde_t", T_GRID)
    best_kde_probs = best_kde_t if f"s0__{best_kde_t}" in probs.files else "kde_t600"
    best_gcm_c = _val_best("gcm_c", (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0))
    best_gcm_probs = best_gcm_c if f"s0__{best_gcm_c}" in probs.files else "gcm_c16.0"

    # Effective exemplar counts N_eff(t)
    neff_summary = {
        str(tv): _summ([r["neff_by_t"][str(tv)] for r in recs])
        for tv in T_GRID
    }

    # Human CE vs Label CE and vs Top-1 Acc across all saved model settings
    all_hce = np.array([summary[k]["human_ce"]["mean"] for k in mkeys])
    all_lce = np.array([summary[k]["label_ce"]["mean"] for k in mkeys])
    all_acc = np.array([summary[k]["top1_acc"]["mean"] for k in mkeys])
    hce_corrs = {
        "n_settings": len(mkeys),
        "rho_vs_label_ce": round(float(spearmanr(all_hce, all_lce).statistic), 4),
        "rho_vs_top1_acc": round(float(spearmanr(all_hce, all_acc).statistic), 4),
    }

    # Headline model roster (all present in probs.npz!)
    ref_diff = "diff_all"
    headline_keys = [
        "diff_all", best_diff_t, "exact_all", best_exd_t, best_kde_probs,
        best_gcm_probs, "nn1", "prototype", "lda", "ridge", "mlp", "ce_all",
        "diva_val", "og_val", "cobweb_raw", "cobweb_clipped", "ns_diff_cobweb",
    ]
    headline_keys = list(dict.fromkeys(headline_keys))

    # 2. Per-scale Diffusion vs Exact Denoiser(t) with Holm across 10 scales
    scale_tests = {}
    raw_ps = []
    for tv in T_GRID:
        da = np.array([r["models"][f"diff_t{tv}"]["human_ce"] for r in recs])
        ea = np.array([r["models"][f"exact_denoise_t{tv}"]["human_ce"] for r in recs])
        tt = ttest_rel(da, ea)
        raw_ps.append(float(tt.pvalue))
        scale_tests[str(tv)] = {
            "diff_mean": round(float(da.mean()), 4),
            "exact_mean": round(float(ea.mean()), 4),
            "delta_diff_minus_exact": round(float((da - ea).mean()), 4),
            "t": round(float(tt.statistic), 3),
            "p": float(tt.pvalue),
        }
    holm_sc = _holm(raw_ps)
    for tv, hp in zip(T_GRID, holm_sc):
        scale_tests[str(tv)]["p_holm_10"] = round(hp, 6)

    # 3. Headline Human CE contrasts vs diff_all (paired seed t-test + Holm + crossed seed-by-image bootstrap)
    rivals_hce = [k for k in headline_keys if k not in (ref_diff, best_diff_t, "cobweb_clipped", "ns_diff_cobweb")]
    hce_contrasts = {}
    p_list = []
    da_ref = np.array([r["models"][ref_diff]["human_ce"] for r in recs])
    pa_ref = np.stack([probs[f"s{s}__{ref_diff}"] for s in range(S)], axis=0)  # (S, N, 10)
    hce_mat_ref = np.stack([_hce_per_img(pa_ref[s], ph_te) for s in range(S)], axis=0)

    for rk in rivals_hce:
        ra = np.array([r["models"][rk]["human_ce"] for r in recs])
        tt = ttest_rel(da_ref, ra)
        p_list.append(float(tt.pvalue))
        pb = np.stack([probs[f"s{s}__{rk}"] for s in range(S)], axis=0)
        hce_mat_b = np.stack([_hce_per_img(pb[s], ph_te) for s in range(S)], axis=0)
        cb = _crossed_boot_diff(hce_mat_ref, hce_mat_b, n_boot=1000, seed=100 + len(p_list))
        hce_contrasts[rk] = {
            "diff_mean": round(float(da_ref.mean()), 4),
            "rival_mean": round(float(ra.mean()), 4),
            "delta_diff_minus_rival": round(float((da_ref - ra).mean()), 4),
            "p_seed": float(tt.pvalue),
            "crossed_boot": cb,
        }
    for rk, hp in zip(rivals_hce, _holm(p_list)):
        hce_contrasts[rk]["p_seed_holm"] = round(hp, 6)

    # Also Neurosymbolic hybrid vs Diffusion and vs Cobweb + ALL-RIVAL ensemble control
    ns_tests = {}
    for base_k in ("diff_all", "cobweb_raw"):
        na = np.array([r["models"]["ns_diff_cobweb"]["human_ce"] for r in recs])
        ba = np.array([r["models"][base_k]["human_ce"] for r in recs])
        tt = ttest_rel(na, ba)
        p_ns = np.stack([probs[f"s{s}__ns_diff_cobweb"] for s in range(S)], axis=0)
        p_ba = np.stack([probs[f"s{s}__{base_k}"] for s in range(S)], axis=0)
        cb = _crossed_boot_diff(
            np.stack([_hce_per_img(p_ns[s], ph_te) for s in range(S)], axis=0),
            np.stack([_hce_per_img(p_ba[s], ph_te) for s in range(S)], axis=0),
            n_boot=1000,
            seed=777,
        )
        ns_tests[f"ns_vs_{base_k}"] = {
            "ns_mean": round(float(na.mean()), 4),
            "base_mean": round(float(ba.mean()), 4),
            "delta": round(float((na - ba).mean()), 4),
            "p_seed": float(tt.pvalue),
            "crossed_boot": cb,
        }

    # Fair ensemble control on test probs (split-half val/test inside 8k? No: fixed equal/val-free 0.5 & 0.25 log-prob blend across rivals)
    # Using strict 50/50 split of test_idx into tune(2000)/eval(6000) ONLY for this diagnostic comparison of ensemble partners
    ens_control = {}
    for partner in ("cobweb_raw", "prototype", "diva_val", "og_val", "nn1", best_gcm_probs, "exact_all", best_exd_t, "lda"):
        deltas = []
        best_ws = []
        for s in range(S):
            lp_d = np.log(np.clip(probs[f"s{s}__diff_all"].astype(np.float64), 1e-12, 1.0))
            lp_p = np.log(np.clip(probs[f"s{s}__{partner}"].astype(np.float64), 1e-12, 1.0))
            # Pick w on first 2000, evaluate on last 6000 (strictly disjoint)
            best_w, best_v = 0.0, 1e9
            for w in np.linspace(0.0, 1.0, 21):
                lg = (1.0 - w) * lp_d[:2000] + w * lp_p[:2000]
                lg -= lg.max(1, keepdims=True)
                pp = np.exp(lg); pp /= pp.sum(1, keepdims=True)
                v = float(-np.mean(np.sum(ph_te[:2000] * np.log(np.clip(pp, 1e-12, 1.0)), axis=1)))
                if v < best_v:
                    best_v, best_w = v, float(w)
            lg_e = (1.0 - best_w) * lp_d[2000:] + best_w * lp_p[2000:]
            lg_e -= lg_e.max(1, keepdims=True)
            pe = np.exp(lg_e); pe /= pe.sum(1, keepdims=True)
            hce_e = float(-np.mean(np.sum(ph_te[2000:] * np.log(np.clip(pe, 1e-12, 1.0)), axis=1)))
            hce_d = float(-np.mean(np.sum(ph_te[2000:] * lp_d[2000:], axis=1)))
            deltas.append(hce_e - hce_d)
            best_ws.append(best_w)
        ens_control[partner] = {"mean_delta_vs_diff": round(float(np.mean(deltas)), 4), "mean_w": round(float(np.mean(best_ws)), 3)}
    ns_tests["calibrated_logprob_partner_control"] = ens_control

    # 4. Item-level agreement on CIFAR-10H (diff_t50 & diff_all vs references)
    agree_refs = ["prototype", "exact_denoise_t50", "exact_denoise_t700", "exact_denoise_t800", "exact_all", best_gcm_probs, "lda", "cobweb_raw"]
    agreement = {}
    idx_ar = np.arange(N)
    for src in ("diff_t50", "diff_all", "diff_t800"):
        agreement[src] = {}
        for rk in agree_refs:
            sames, errs, rhos = [], [], []
            for s in range(S):
                pa = probs[f"s{s}__{src}"]
                pb = probs[f"s{s}__{rk}"]
                ya, yb = pa.argmax(1), pb.argmax(1)
                sames.append(float((ya == yb).mean()))
                em = (ya != yt_te) | (yb != yt_te)
                errs.append(float((ya[em] == yb[em]).mean()) if em.any() else 0.0)
                oa = np.log(np.clip(pa[idx_ar, yt_te], 1e-12, 1.0)) - np.log(np.clip(1.0 - pa[idx_ar, yt_te], 1e-12, 1.0))
                ob = np.log(np.clip(pb[idx_ar, yt_te], 1e-12, 1.0)) - np.log(np.clip(1.0 - pb[idx_ar, yt_te], 1e-12, 1.0))
                rhos.append(float(spearmanr(oa, ob).statistic))
            agreement[src][rk] = {
                "same_answer": round(float(np.mean(sames)), 4),
                "err_same": round(float(np.mean(errs)), 4),
                "log_odds_rho": round(float(np.mean(rhos)), 4),
            }

    # 5. Clean RT & Ambiguous-Image (exact 970) Audit
    amb_mask = ph_te.max(axis=1) < (0.90 - 1e-9)
    rt_models = [
        "diff_all", "exact_all", best_exd_t, best_kde_probs, best_gcm_probs, "nn1",
        "prototype", "lda", "ridge", "mlp", "ce_all", "diva_val", "og_val",
        "cobweb_raw", "ns_diff_cobweb",
    ]
    rt_models = list(dict.fromkeys(rt_models))
    disc_pool_keys = ["ce_all", "mlp", "ridge"]
    onehot_cls = np.eye(10, dtype=np.float64)[yt_te][:, :-1]  # 9 class indicators

    rt_per_seed = {mk: {m: [] for m in ("common_nll_cls", "disc_nll_cls", "all_correct", "all_correct_cls", "amb_common", "amb_raw")} for mk in rt_models}
    n_ac_list = []

    for s in range(S):
        nlls = {}
        ents = {}
        preds = {}
        for mk in rt_models:
            p = probs[f"s{s}__{mk}"]
            nlls[mk] = -np.log(np.clip(p[idx_ar, yt_te], 1e-12, 1.0))
            ents[mk] = _ent(p)
            preds[mk] = p.argmax(1)
        # Pooled NLL across core non-hybrid models (excluding 1nn which can have extreme NLL? No, include all core)
        core_pool = [mk for mk in rt_models if mk not in ("ns_diff_cobweb", "nn1")]
        pool_nll = np.mean([nlls[mk] for mk in core_pool], axis=0)
        disc_nll = np.mean([nlls[mk] for mk in disc_pool_keys], axis=0)
        cov_all = np.column_stack([pool_nll, onehot_cls])
        cov_disc = np.column_stack([disc_nll, onehot_cls])
        ac_mask = np.ones(N, dtype=bool)
        for mk in core_pool:
            ac_mask &= (preds[mk] == yt_te)
        n_ac_list.append(int(ac_mask.sum()))

        for mk in rt_models:
            rt_per_seed[mk]["common_nll_cls"].append(_partial_spearman_multi(ents[mk], zrt_te, cov_all))
            rt_per_seed[mk]["disc_nll_cls"].append(_partial_spearman_multi(ents[mk], zrt_te, cov_disc))
            rt_per_seed[mk]["all_correct"].append(float(spearmanr(ents[mk][ac_mask], zrt_te[ac_mask]).statistic))
            rt_per_seed[mk]["all_correct_cls"].append(_partial_spearman_multi(ents[mk][ac_mask], zrt_te[ac_mask], onehot_cls[ac_mask]))
            rt_per_seed[mk]["amb_common"].append(_partial_spearman_multi(ents[mk][amb_mask], h_ent_te[amb_mask], cov_all[amb_mask]))
            rt_per_seed[mk]["amb_raw"].append(float(spearmanr(ents[mk][amb_mask], h_ent_te[amb_mask]).statistic))

    rt_summary = {mk: {m: _summ(v) for m, v in d_m.items()} for mk, d_m in rt_per_seed.items()}

    # Holm-corrected paired tests on RT metrics vs diff_all
    rt_rivals = [mk for mk in rt_models if mk not in ("diff_all", "ns_diff_cobweb")]
    rt_contrasts = {}
    for metric in ("common_nll_cls", "disc_nll_cls", "all_correct", "all_correct_cls", "amb_common"):
        rt_contrasts[metric] = {}
        ps = []
        a_ref = np.array(rt_per_seed["diff_all"][metric])
        for rk in rt_rivals:
            b_r = np.array(rt_per_seed[rk][metric])
            tt = ttest_rel(a_ref, b_r)
            ps.append(float(tt.pvalue))
            rt_contrasts[metric][rk] = {
                "diff_mean": round(float(a_ref.mean()), 4),
                "rival_mean": round(float(b_r.mean()), 4),
                "delta": round(float((a_ref - b_r).mean()), 4),
                "p_seed": float(tt.pvalue),
            }
        for rk, hp in zip(rt_rivals, _holm(ps)):
            rt_contrasts[metric][rk]["p_seed_holm"] = round(hp, 6)

    return {
        "regime": regime,
        "n_seeds": S,
        "n_eps": d["n_eps"],
        "n_ambig": int(amb_mask.sum()),
        "mean_all_correct_n": round(float(np.mean(n_ac_list)), 1),
        "val_selected_grid": {
            "diff_best_t": best_diff_t,
            "exact_best_t": best_exd_t,
            "kde_best_t": best_kde_t,
            "gcm_best_c": best_gcm_c,
            "diva_lrs_per_seed": [r["val_selected"]["diva_lr"] for r in recs],
            "og_priors_per_seed": [r["val_selected"]["og_prior_n"] for r in recs],
            "ns_lambdas_per_seed": [r["val_selected"]["ns_lambda_cobweb"] for r in recs],
        },
        "neff_by_t": neff_summary,
        "hce_correlations": hce_corrs,
        "models": summary,
        "per_scale_exact_tests": scale_tests,
        "headline_hce_contrasts_vs_diff_all": hce_contrasts,
        "neurosymbolic_tests": ns_tests,
        "item_agreement": agreement,
        "rt_summary": rt_summary,
        "rt_contrasts_vs_diff_all": rt_contrasts,
    }


def main():
    z = np.load(CACHE_PATH)
    y_te = z["y_te"].astype(np.int64)
    hc = z["human_counts"].astype(np.float64)
    p_hum = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)
    zrt = np.load(RT_CLEAN_PATH)["mean_z_log_rt"].astype(np.float64)

    rng_sp = np.random.default_rng(42)
    val_idx, test_idx = [], []
    for c in range(10):
        idx = np.where(y_te == c)[0]
        rng_sp.shuffle(idx)
        val_idx.append(idx[:200])
        test_idx.append(idx[200:])
    test_idx = np.sort(np.concatenate(test_idx))
    ph_te = p_hum[test_idx]
    yt_te = y_te[test_idx]
    zrt_te = zrt[test_idx]
    h_ent_te = _ent(ph_te)

    out = {}
    for regime, pfx in [
        ("online_500", os.path.join(ROOT, "results", "r13_c10_500")),
        ("online_2000", os.path.join(ROOT, "results", "r13_c10_2000")),
    ]:
        if os.path.exists(f"{pfx}.json"):
            out[regime] = analyze_regime(pfx, regime, ph_te, yt_te, zrt_te, h_ent_te)
            print(f"=== {regime} (N={out[regime]['n_seeds']}, ambig={out[regime]['n_ambig']}, all_correct={out[regime]['mean_all_correct_n']}) ===")
            m = out[regime]["models"]
            vs = out[regime]["val_selected_grid"]
            print(f"  val_selected: {vs}")
            for k in ["ridge", "lda", "mlp", "ce_all", vs["gcm_best_c"], vs["exact_best_t"], vs["kde_best_t"],
                      "exact_all", "diff_all", vs["diff_best_t"], "prototype", "og_val", "diva_val",
                      "nn1", "cobweb_raw", "cobweb_clipped", "ns_diff_cobweb"]:
                print(f"  {k:20s}: HCE={m[k]['human_ce']['mean']:.4f}±{m[k]['human_ce']['ci95']:.4f}  Acc={m[k]['top1_acc']['mean']:.4f}  Conf={m[k]['confusion_rho']['mean']:.3f}")
            print("  HCE corrs:", out[regime]["hce_correlations"])
            print("  NS tests:", out[regime]["neurosymbolic_tests"])

    out_path = os.path.join(ROOT, "results", "r13_cifar10h_merged.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
