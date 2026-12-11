"""Round 12 Common-Covariate RT/Uncertainty Reanalysis & Model-Matched Image Bootstrap.

Addresses every Round 9 Review A/B/Lead critique on CIFAR-10H:
  1. Uses clean reproducible RT data (prepare_cifar10h_rt.py) with both raw log-RT
     and within-annotator z-scored log-RT (excluding failed attention checks & outlier RTs).
  2. Evaluates BOTH 500-trial (N=8) and 2,000-trial (N=5) regimes under:
     - Raw RT rho & Raw Uncertainty rho
     - Common-covariate residual RT rho (pooled reference NLL + image class dummies)
     - All-models-correct subset RT rho & Uncertainty rho (zero misclassification confound)
     - Common-covariate ambiguous-image Uncertainty rho & all-correct ambiguous subset
     - Unique incremental RT & uncertainty alignment of Diffusion beyond Exact Denoiser(t)
       (controlling for Exact Denoiser entropy + pooled NLL + image class)
  3. Reports ALL 11 pairwise contrasts with unadjusted AND Holm-Bonferroni adjusted p-values,
     plus 1,000-resample image-level bootstrap 95% CIs on model-matched references
     (diff_t50 at 500 trials; diff_all and diff_t400 at 2,000 trials).
"""
from __future__ import annotations

import collections
import json
import math
import os

import numpy as np
from scipy.stats import rankdata, spearmanr, t as student_t, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CACHE_Z = os.path.join(ROOT, "results", "rcg_cifar10h_z.npz")
RT_CLEAN = os.path.join(ROOT, "data", "cifar10h", "cifar10h_rt_clean.npz")
OUT_JSON = os.path.join(ROOT, "results", "r12_cifar10h_common_cov.json")


def _rk(x: np.ndarray) -> np.ndarray:
    return rankdata(x) - (len(x) + 1.0) / 2.0


def _pcorr(x: np.ndarray, target: np.ndarray, covs: list[np.ndarray] | np.ndarray) -> float:
    if isinstance(covs, np.ndarray):
        A = covs
    else:
        A = np.column_stack([np.ones(len(x))] + [_rk(c) for c in covs])
    q, _ = np.linalg.qr(A)
    rx = _rk(x)
    rt = _rk(target)
    a = rx - q @ (q.T @ rx)
    b = rt - q @ (q.T @ rt)
    denom = math.sqrt(float(a @ a) * float(b @ b))
    return float((a @ b) / denom) if denom > 1e-12 else 0.0


def _ent(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-12, 1.0)
    return -np.sum(pc * np.log(pc), axis=1)


def _nll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))


def _load_probs(files: list[str]) -> dict[str, list[np.ndarray]]:
    P: dict[str, dict[int, np.ndarray]] = collections.defaultdict(dict)
    for fn in files:
        d = np.load(fn)
        for k in d.files:
            s_str, m = k.split("__", 1)
            P[m][int(s_str[1:])] = d[k].astype(np.float64)
    return {m: [v[s] for s in sorted(v)] for m, v in P.items()}


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - i))
        running = max(running, adj)
        out[k] = running
    return out


def main():
    z = np.load(CACHE_Z)
    y_all = z["y_te"].astype(np.int64)
    hc = z["human_counts"].astype(np.float64)
    ph_all = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)
    rt_d = np.load(RT_CLEAN)
    lrt_all = rt_d["mean_log_rt"].astype(np.float64)
    zlrt_all = rt_d["mean_z_log_rt"].astype(np.float64)

    rng_sp = np.random.default_rng(42)
    te_idx = []
    for c in range(10):
        idx = np.where(y_all == c)[0]
        rng_sp.shuffle(idx)
        te_idx.append(idx[200:])
    te_idx = np.sort(np.concatenate(te_idx))
    y = y_all[te_idx]
    ph = ph_all[te_idx]
    lrt = lrt_all[te_idx]
    zlrt = zlrt_all[te_idx]
    hent = _ent(ph)
    amb = ph.max(axis=1) < 0.9
    D_cls = np.eye(10)[y]

    regimes = {
        "online_500": (
            [os.path.join(ROOT, "results", "r11_c10_500_probs.npz")],
            "diff_t50",
            "exact_denoise_t700",
            ["diff_t50", "diff_t800", "diff_all", "exact_denoise_t700", "exact_denoise_t50",
             "kde_t600", "gcm_c12.0", "prototype", "diva_kurtz", "cobweb", "online_gauss", "ce_all", "mlp", "ridge", "lda"],
        ),
        "online_2000": (
            [os.path.join(ROOT, "results", "r11_c10_2k_0_2_probs.npz"),
             os.path.join(ROOT, "results", "r11_c10_2k_2_5_probs.npz")],
            "diff_all",
            "exact_denoise_t700",
            ["diff_all", "diff_t400", "diff_t800", "exact_denoise_t700", "exact_denoise_t50",
             "kde_t600", "gcm_c16.0", "prototype", "diva_kurtz", "cobweb", "online_gauss", "ce_all", "mlp", "ridge", "lda"],
        ),
    }

    out = {"meta": {"n_test": int(len(y)), "n_ambig": int(amb.sum()),
                    "rt_split_half_sb": float(rt_d["rt_split_half_sb"]),
                    "zrt_split_half_sb": float(rt_d["zrt_split_half_sb"])}, "regimes": {}}

    for rname, (files, ref_m, exd_m, models) in regimes.items():
        P = _load_probs(files)
        n_seeds = len(P["lda"])
        t_crit = float(student_t.ppf(0.975, df=max(n_seeds - 1, 1)))

        # Common covariates per seed: mean rank NLL across the 11 distinct non-extreme model families
        core_pool = [m for m in models if m not in ("diff_t800", "diff_t400", "exact_denoise_t50")]
        if rname == "online_500":
            core_pool = [m for m in core_pool if m != "diff_all"]
        pool_nll = [np.mean([_rk(_nll(P[m][s], y)) for m in core_pool], axis=0) for s in range(n_seeds)]
        all_corr = [np.all([P[m][s].argmax(axis=1) == y for m in core_pool], axis=0) for s in range(n_seeds)]

        metrics: dict[str, dict[str, list[float]]] = {m: collections.defaultdict(list) for m in models}
        for s in range(n_seeds):
            A_common = np.column_stack([D_cls, pool_nll[s]])
            A_amb = np.column_stack([D_cls[amb], _rk(pool_nll[s][amb])])
            # Drop zero columns in A_amb if any class absent
            A_amb = A_amb[:, np.any(A_amb != 0, axis=0)]
            ac_mask = all_corr[s]
            amb_ac = amb & ac_mask

            for m in models:
                p = P[m][s]
                e = _ent(p)
                l = _nll(p, y)
                metrics[m]["human_ce"].append(float(-np.mean(np.sum(ph * np.log(np.clip(p, 1e-12, 1.0)), axis=1))))
                metrics[m]["raw_rt_rho"].append(float(spearmanr(e, lrt).statistic))
                metrics[m]["raw_zrt_rho"].append(float(spearmanr(e, zlrt).statistic))
                metrics[m]["common_rt_rho"].append(_pcorr(e, lrt, A_common))
                metrics[m]["common_zrt_rho"].append(_pcorr(e, zlrt, A_common))
                metrics[m]["allcorr_rt_rho"].append(float(spearmanr(e[ac_mask], lrt[ac_mask]).statistic))
                metrics[m]["allcorr_zrt_rho"].append(float(spearmanr(e[ac_mask], zlrt[ac_mask]).statistic))
                metrics[m]["allcorr_unc_rho"].append(float(spearmanr(e[ac_mask], hent[ac_mask]).statistic))
                metrics[m]["common_unc_rho"].append(_pcorr(e, hent, A_common))
                metrics[m]["amb_common_unc_rho"].append(_pcorr(e[amb], hent[amb], A_amb))
                metrics[m]["amb_allcorr_unc_rho"].append(float(spearmanr(e[amb_ac], hent[amb_ac]).statistic))

        # Unique incremental partial correlation of ref_m beyond exact_denoise_t700 (+ pooled NLL + class)
        uniq_rt, uniq_zrt, uniq_unc, uniq_amb = [], [], [], []
        for s in range(n_seeds):
            e_d = _ent(P[ref_m][s])
            e_x = _ent(P[exd_m][s])
            A_ux = np.column_stack([D_cls, pool_nll[s], _rk(e_x)])
            A_uamb = np.column_stack([D_cls[amb], _rk(pool_nll[s][amb]), _rk(e_x[amb])])
            A_uamb = A_uamb[:, np.any(A_uamb != 0, axis=0)]
            uniq_rt.append(_pcorr(e_d, lrt, A_ux))
            uniq_zrt.append(_pcorr(e_d, zlrt, A_ux))
            uniq_unc.append(_pcorr(e_d, hent, A_ux))
            uniq_amb.append(_pcorr(e_d[amb], hent[amb], A_uamb))

        # Aggregate per model
        agg = {}
        for m in models:
            agg[m] = {}
            for k, vals in metrics[m].items():
                a = np.asarray(vals, dtype=np.float64)
                se = float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
                agg[m][k] = {"mean": float(a.mean()), "se": se, "ci95_t": t_crit * se, "per_seed": [float(v) for v in a]}

        # Paired seed tests (ref_m vs ALL 11 distinct baselines) + Holm-Bonferroni
        distinct_rivals = [m for m in core_pool if m != ref_m]
        paired = {}
        for met in ("human_ce", "common_zrt_rho", "allcorr_zrt_rho", "common_unc_rho", "amb_common_unc_rho", "amb_allcorr_unc_rho"):
            raw_ps = {}
            blk = {}
            for m in distinct_rivals:
                a = np.asarray(metrics[ref_m][met])
                b = np.asarray(metrics[m][met])
                tv, pv = ttest_rel(a, b)
                raw_ps[m] = float(pv)
                blk[m] = {"diff": float((a - b).mean()), "t": float(tv), "p": float(pv)}
            adj = _holm(raw_ps)
            for m in distinct_rivals:
                blk[m]["p_holm"] = float(adj[m])
            paired[met] = blk

        # Model-matched 1,000-resample image-level bootstrap for Human CE and unique RT/amb-unc
        rng_b = np.random.default_rng(777)
        B = 1000
        N = len(y)
        b_idx = rng_b.integers(0, N, size=(B, N))
        per_img_ce = {
            m: np.mean([-np.sum(ph * np.log(np.clip(p, 1e-12, 1.0)), axis=1) for p in P[m]], axis=0)
            for m in models
        }
        img_boot_ce = {}
        for m in models:
            if m == ref_m:
                continue
            d_i = per_img_ce[ref_m] - per_img_ce[m]
            db = d_i[b_idx].mean(axis=1)
            img_boot_ce[m] = {
                "ref_model": ref_m,
                "diff": float(d_i.mean()),
                "ci95_lo": float(np.quantile(db, 0.025)),
                "ci95_hi": float(np.quantile(db, 0.975)),
                "p_boot": float(2.0 * min(np.mean(db <= 0), np.mean(db >= 0))),
            }

        # Image bootstrap (B=300) for unique incremental partial corr of Diffusion beyond Exact Denoiser
        B_u = 300
        rng_u = np.random.default_rng(888)
        e_d_bar = np.mean([_rk(_ent(P[ref_m][s])) for s in range(n_seeds)], axis=0)
        e_x_bar = np.mean([_rk(_ent(P[exd_m][s])) for s in range(n_seeds)], axis=0)
        p_nll_bar = np.mean(pool_nll, axis=0)
        ub_zrt, ub_amb = [], []
        for _ in range(B_u):
            ii = rng_u.integers(0, N, size=N)
            A_i = np.column_stack([D_cls[ii], _rk(p_nll_bar[ii]), _rk(e_x_bar[ii])])
            A_i = A_i[:, np.any(A_i != 0, axis=0)]
            ub_zrt.append(_pcorr(e_d_bar[ii], zlrt[ii], A_i))
            jj = rng_u.integers(0, int(amb.sum()), size=int(amb.sum()))
            A_j = np.column_stack([D_cls[amb][jj], _rk(p_nll_bar[amb][jj]), _rk(e_x_bar[amb][jj])])
            A_j = A_j[:, np.any(A_j != 0, axis=0)]
            ub_amb.append(_pcorr(e_d_bar[amb][jj], hent[amb][jj], A_j))

        out["regimes"][rname] = {
            "n_seeds": n_seeds,
            "ref_model": ref_m,
            "n_all_correct_mean": float(np.mean([a.sum() for a in all_corr])),
            "models": agg,
            "paired_vs_ref": paired,
            "image_bootstrap_ce": img_boot_ce,
            "unique_beyond_exact_denoiser": {
                "rt_rho_mean": float(np.mean(uniq_rt)),
                "zrt_rho_mean": float(np.mean(uniq_zrt)),
                "zrt_boot_ci95": [float(np.quantile(ub_zrt, 0.025)), float(np.quantile(ub_zrt, 0.975))],
                "unc_rho_mean": float(np.mean(uniq_unc)),
                "amb_unc_rho_mean": float(np.mean(uniq_amb)),
                "amb_unc_boot_ci95": [float(np.quantile(ub_amb, 0.025)), float(np.quantile(ub_amb, 0.975))],
            },
        }

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED -> {OUT_JSON}")
    for rname, blk in out["regimes"].items():
        print(f"\n=== {rname} (ref={blk['ref_model']}, all_correct={blk['n_all_correct_mean']:.0f}) ===")
        ms = blk["models"]
        print(f"{'Model':20s} | {'HCE':6s} | {'RawZRT':6s} | {'ComZRT':6s} | {'AC_ZRT':6s} | {'ComUnc':6s} | {'AmbCom':6s} | {'AmbAC':6s}")
        for m in ms:
            x = ms[m]
            print(f"{m:20s} | {x['human_ce']['mean']:.3f}  | {x['raw_zrt_rho']['mean']:+.3f}  | "
                  f"{x['common_zrt_rho']['mean']:+.3f}  | {x['allcorr_zrt_rho']['mean']:+.3f}  | "
                  f"{x['common_unc_rho']['mean']:+.3f}  | {x['amb_common_unc_rho']['mean']:+.3f}  | {x['amb_allcorr_unc_rho']['mean']:+.3f}")
        print("  unique_beyond_exact:", blk["unique_beyond_exact_denoiser"])


if __name__ == "__main__":
    main()
