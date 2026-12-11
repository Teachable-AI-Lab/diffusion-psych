"""Merge per-seed / per-pair Round 14 GPU outputs into final committed summary JSONs with full Holm-Bonferroni tests."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.stats import t as student_t, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

T_CURVE = (50, 100, 200, 300, 400, 500, 600, 700, 800)
PAIRS = [("car", "boat"), ("car", "dog"), ("boat", "dog"), ("car", "bird"), ("boat", "bird"), ("dog", "bird")]
PASS_CKPTS = (1, 2, 4, 8, 16, 32, 64)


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


def _mean_ci(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = float(student_t.ppf(0.975, n - 1) * se) if n > 1 else 0.0
    return {"mean": round(m, 6), "sd": round(sd, 6), "se": round(se, 6), "ci95": round(ci, 6), "n": n}


def _paired_summary(a: list[float], b: list[float]) -> dict:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    d = aa - bb
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = float(student_t.ppf(0.975, n - 1) * se) if n > 1 else 0.0
    t_stat, p_val = ttest_rel(aa, bb) if (n > 1 and sd > 0) else (0.0, 1.0)
    return {
        "diff": round(m, 6),
        "se": round(se, 6),
        "ci95": round(ci, 6),
        "t": round(float(t_stat), 4),
        "p": float(p_val),
        "n": n,
    }


def merge_cifar_regime(regime: str, prefix: str, n_seeds: int, out_path: str):
    seed_records = []
    for s in range(n_seeds):
        p = os.path.join(ROOT, "results", f"{prefix}_s{s}.json")
        d = json.load(open(p))
        seed_records.extend(d["seeds"])
    seed_records.sort(key=lambda r: r["seed_idx"])
    assert len(seed_records) == n_seeds, f"Expected {n_seeds}, got {len(seed_records)}"

    summary = {"exact": {}, "controls": {}, "diffusion": {"random": {}, "pretrained": {}}, "diversity": {}, "paired_tests": {}}
    for k in seed_records[0]["exact"].keys():
        summary["exact"][k] = {
            mk: _mean_ci([r["exact"][k][mk] for r in seed_records])
            for mk in ("human_ce", "label_ce", "top1_acc", "confusion_rho", "uncertainty_rho", "ambig_unc_rho", "zrt_rho")
        }
    summary["neff_by_t"] = {str(tv): _mean_ci([r["neff_by_t"][str(tv)] for r in seed_records]) for tv in T_CURVE}

    for k in seed_records[0]["controls"].keys():
        summary["controls"][k] = {
            mk: _mean_ci([r["controls"][k][mk] for r in seed_records])
            for mk in ("human_ce", "label_ce", "top1_acc", "confusion_rho", "uncertainty_rho", "ambig_unc_rho", "zrt_rho")
        }

    for bb in ("random", "pretrained"):
        for p_str in [str(p) for p in PASS_CKPTS]:
            m_keys = list(seed_records[0]["diffusion"][bb]["passes"][p_str]["models"].keys())
            p_sum = {"models": {}, "agreement": {}}
            for k in m_keys:
                p_sum["models"][k] = {
                    mk: _mean_ci([r["diffusion"][bb]["passes"][p_str]["models"][k][mk] for r in seed_records])
                    for mk in ("human_ce", "label_ce", "top1_acc", "confusion_rho", "uncertainty_rho", "ambig_unc_rho", "zrt_rho")
                }
            for probe in ("t50", "all", "all_z"):
                ref_keys = list(seed_records[0]["diffusion"][bb]["passes"][p_str]["agreement"][probe]["refs"].keys())
                p_sum["agreement"][probe] = {
                    "refs": {
                        rk: {
                            ak: _mean_ci([r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["refs"][rk][ak] for r in seed_records])
                            for ak in ("same_answer", "err_same", "log_odds_rho")
                        }
                        for rk in ref_keys
                    },
                    "best_exact_t_same_list": [r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["best_exact_t_same"] for r in seed_records],
                    "best_exact_t_rho_list": [r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["best_exact_t_rho"] for r in seed_records],
                    "best_exact_t_same_mean": _mean_ci([r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["best_exact_t_same"] for r in seed_records]),
                    "best_exact_t_rho_mean": _mean_ci([r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["best_exact_t_rho"] for r in seed_records]),
                    "best_exact_neff_same": _mean_ci([r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["best_exact_neff_same"] for r in seed_records]),
                    "best_exact_neff_rho": _mean_ci([r["diffusion"][bb]["passes"][p_str]["agreement"][probe]["best_exact_neff_rho"] for r in seed_records]),
                }
            summary["diffusion"][bb][p_str] = p_sum

    for name, getter in [
        ("exact", lambda r: r["exact_diversity"]),
        ("random_p64", lambda r: r["diffusion"]["random"]["diversity_p64"]),
        ("pretrained_p64", lambda r: r["diffusion"]["pretrained"]["diversity_p64"]),
    ]:
        divs = [getter(r) for r in seed_records]
        summary["diversity"][name] = {
            "t_grid": list(T_CURVE),
            "err_corr_mat_mean": np.round(np.mean([d["err_corr_mat"] for d in divs], axis=0), 4).tolist(),
            "ce_corr_mat_mean": np.round(np.mean([d["ce_corr_mat"] for d in divs], axis=0), 4).tolist(),
            "disagree_mat_mean": np.round(np.mean([d["disagree_mat"] for d in divs], axis=0), 4).tolist(),
            "err_disagree_mat_mean": np.round(np.mean([d["err_disagree_mat"] for d in divs], axis=0), 4).tolist(),
            "offdiag_err_corr": _mean_ci([d["offdiag_err_corr_mean"] for d in divs]),
            "offdiag_ce_corr": _mean_ci([d["offdiag_ce_corr_mean"] for d in divs]),
            "offdiag_disagree": _mean_ci([d["offdiag_disagree_mean"] for d in divs]),
            "offdiag_err_disagree": _mean_ci([d["offdiag_err_disagree_mean"] for d in divs]),
            "within_fine_err_corr": _mean_ci([d["within_fine_err_corr"] for d in divs]),
            "within_coarse_err_corr": _mean_ci([d["within_coarse_err_corr"] for d in divs]),
            "fine_vs_coarse_err_corr": _mean_ci([d["fine_vs_coarse_err_corr"] for d in divs]),
            "raw_std_ratio_100_to_700": _mean_ci([d["raw_std_ratio_100_to_700"] for d in divs]),
            "raw_std_val_mean": {
                str(tv): round(float(np.mean([d["raw_std_val"][str(tv)] for d in divs])), 5) for tv in T_CURVE
            },
        }

    # Family 1: Multi-scale averaging mechanism
    ms_tests = {}
    for nm, a_fn, b_fn in [
        ("exact_all_minus_val_t", lambda r: r["exact"]["exact_all"]["human_ce"], lambda r: r["exact"]["exact_val_t"]["human_ce"]),
        ("exact_all_z_minus_val_t", lambda r: r["exact"]["exact_all_z"]["human_ce"], lambda r: r["exact"]["exact_val_t"]["human_ce"]),
        ("exact_all_z_minus_all", lambda r: r["exact"]["exact_all_z"]["human_ce"], lambda r: r["exact"]["exact_all"]["human_ce"]),
        ("rand64_all_minus_val_t", lambda r: r["diffusion"]["random"]["passes"]["64"]["models"]["diff_all"]["human_ce"], lambda r: r["diffusion"]["random"]["passes"]["64"]["models"]["diff_val_t"]["human_ce"]),
        ("rand64_all_z_minus_val_t", lambda r: r["diffusion"]["random"]["passes"]["64"]["models"]["diff_all_z"]["human_ce"], lambda r: r["diffusion"]["random"]["passes"]["64"]["models"]["diff_val_t"]["human_ce"]),
        ("pre64_all_minus_val_t", lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_all"]["human_ce"], lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_val_t"]["human_ce"]),
        ("pre64_all_z_minus_val_t", lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_all_z"]["human_ce"], lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_val_t"]["human_ce"]),
        ("pre64_all_z_minus_all", lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_all_z"]["human_ce"], lambda r: r["diffusion"]["pretrained"]["passes"]["64"]["models"]["diff_all"]["human_ce"]),
        ("pre64_minus_exact_offdiag_err_corr", lambda r: r["diffusion"]["pretrained"]["diversity_p64"]["offdiag_err_corr_mean"], lambda r: r["exact_diversity"]["offdiag_err_corr_mean"]),
        ("pre64_minus_rand64_offdiag_err_corr", lambda r: r["diffusion"]["pretrained"]["diversity_p64"]["offdiag_err_corr_mean"], lambda r: r["diffusion"]["random"]["diversity_p64"]["offdiag_err_corr_mean"]),
        ("pre64_minus_exact_disagree", lambda r: r["diffusion"]["pretrained"]["diversity_p64"]["offdiag_disagree_mean"], lambda r: r["exact_diversity"]["offdiag_disagree_mean"]),
    ]:
        ms_tests[nm] = _paired_summary([a_fn(r) for r in seed_records], [b_fn(r) for r in seed_records])
    ms_names = list(ms_tests.keys())
    for nm, hp in zip(ms_names, _holm([ms_tests[k]["p"] for k in ms_names])):
        ms_tests[nm]["p_holm"] = round(hp, 6)
    summary["paired_tests"]["multiscale_mechanism"] = ms_tests

    # Family 2: Pretrained Diff P=64 (raw all-t AND z-scored all-t) vs EVERY baseline
    for target_tag, target_key in [("pre64_all", "diff_all"), ("pre64_all_z", "diff_all_z")]:
        vs_tests = {}
        t_vals = [r["diffusion"]["pretrained"]["passes"]["64"]["models"][target_key]["human_ce"] for r in seed_records]
        cands = [
            ("exact_val_t", [r["exact"]["exact_val_t"]["human_ce"] for r in seed_records]),
            ("exact_all", [r["exact"]["exact_all"]["human_ce"] for r in seed_records]),
            ("exact_all_z", [r["exact"]["exact_all_z"]["human_ce"] for r in seed_records]),
            ("rand64_all", [r["diffusion"]["random"]["passes"]["64"]["models"]["diff_all"]["human_ce"] for r in seed_records]),
            ("rand64_all_z", [r["diffusion"]["random"]["passes"]["64"]["models"]["diff_all_z"]["human_ce"] for r in seed_records]),
            ("gcm_val", [r["controls"]["gcm_val"]["human_ce"] for r in seed_records]),
            ("prototype", [r["controls"]["prototype"]["human_ce"] for r in seed_records]),
            ("nn1", [r["controls"]["nn1"]["human_ce"] for r in seed_records]),
            ("lda_01", [r["controls"]["lda_01"]["human_ce"] for r in seed_records]),
            ("lda_val", [r["controls"]["lda_val"]["human_ce"] for r in seed_records]),
            ("ridge_val", [r["controls"]["ridge_val"]["human_ce"] for r in seed_records]),
            ("mlp_p64_wd1e4", [r["controls"]["mlp_p64_wd1e4"]["human_ce"] for r in seed_records]),
            ("mlp_p64_val_wd", [r["controls"]["mlp_p64_val_wd"]["human_ce"] for r in seed_records]),
            ("softmax_p64", [r["controls"]["softmax_p64"]["human_ce"] for r in seed_records]),
            ("proto_white_in1k", [r["controls"]["proto_white_in1k"]["human_ce"] for r in seed_records]),
            ("proto_white_cifar", [r["controls"]["proto_white_cifar"]["human_ce"] for r in seed_records]),
            ("exact_white_in1k", [r["controls"]["exact_white_in1k"]["human_ce"] for r in seed_records]),
            ("exact_white_cifar", [r["controls"]["exact_white_cifar"]["human_ce"] for r in seed_records]),
            ("lda_unlab_in1k", [r["controls"]["lda_unlab_in1k"]["human_ce"] for r in seed_records]),
            ("lda_unlab_cifar", [r["controls"]["lda_unlab_cifar"]["human_ce"] for r in seed_records]),
        ]
        for cname, cvals in cands:
            vs_tests[cname] = _paired_summary(t_vals, cvals)
        cnames = list(vs_tests.keys())
        for cn, hp in zip(cnames, _holm([vs_tests[k]["p"] for k in cnames])):
            vs_tests[cn]["p_holm"] = round(hp, 6)
        summary["paired_tests"][f"{target_tag}_vs_baselines"] = vs_tests

    # Family 3: Bandwidth narrowing (P=64 vs P=1)
    bw_tests = {}
    for bb in ("random", "pretrained"):
        bw_tests[f"{bb}_p64_minus_p1_val_t_ce"] = _paired_summary(
            [r["diffusion"][bb]["passes"]["64"]["models"]["diff_val_t"]["human_ce"] for r in seed_records],
            [r["diffusion"][bb]["passes"]["1"]["models"]["diff_val_t"]["human_ce"] for r in seed_records],
        )
        bw_tests[f"{bb}_p64_minus_p1_all_z_ce"] = _paired_summary(
            [r["diffusion"][bb]["passes"]["64"]["models"]["diff_all_z"]["human_ce"] for r in seed_records],
            [r["diffusion"][bb]["passes"]["1"]["models"]["diff_all_z"]["human_ce"] for r in seed_records],
        )
        bw_tests[f"{bb}_p64_minus_p1_t50_agree_exact50"] = _paired_summary(
            [r["diffusion"][bb]["passes"]["64"]["agreement"]["t50"]["refs"]["exact_t50"]["same_answer"] for r in seed_records],
            [r["diffusion"][bb]["passes"]["1"]["agreement"]["t50"]["refs"]["exact_t50"]["same_answer"] for r in seed_records],
        )
        bw_tests[f"{bb}_p64_minus_p1_t50_agree_proto"] = _paired_summary(
            [r["diffusion"][bb]["passes"]["64"]["agreement"]["t50"]["refs"]["prototype"]["same_answer"] for r in seed_records],
            [r["diffusion"][bb]["passes"]["1"]["agreement"]["t50"]["refs"]["prototype"]["same_answer"] for r in seed_records],
        )
        bw_tests[f"{bb}_p64_minus_p1_best_exact_t_same"] = _paired_summary(
            [float(r["diffusion"][bb]["passes"]["64"]["agreement"]["t50"]["best_exact_t_same"]) for r in seed_records],
            [float(r["diffusion"][bb]["passes"]["1"]["agreement"]["t50"]["best_exact_t_same"]) for r in seed_records],
        )
    bw_names = list(bw_tests.keys())
    for bn, hp in zip(bw_names, _holm([bw_tests[k]["p"] for k in bw_names])):
        bw_tests[bn]["p_holm"] = round(hp, 6)
    summary["paired_tests"]["bandwidth_narrowing"] = bw_tests

    out = {"regime": regime, "n_seeds": n_seeds, "summary": summary, "seeds": seed_records}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== MERGED {regime} (N={n_seeds}) -> {out_path} ===")
    print("  Exact val_t / all / all_z:", summary["exact"]["exact_val_t"]["human_ce"]["mean"], summary["exact"]["exact_all"]["human_ce"]["mean"], summary["exact"]["exact_all_z"]["human_ce"]["mean"])
    print("  Rand64 val_t / all / all_z:", summary["diffusion"]["random"]["64"]["models"]["diff_val_t"]["human_ce"]["mean"], summary["diffusion"]["random"]["64"]["models"]["diff_all"]["human_ce"]["mean"], summary["diffusion"]["random"]["64"]["models"]["diff_all_z"]["human_ce"]["mean"])
    print("  Pre64 val_t / all / all_z:", summary["diffusion"]["pretrained"]["64"]["models"]["diff_val_t"]["human_ce"]["mean"], summary["diffusion"]["pretrained"]["64"]["models"]["diff_all"]["human_ce"]["mean"], summary["diffusion"]["pretrained"]["64"]["models"]["diff_all_z"]["human_ce"]["mean"])
    print("  MLP64(1e-4 / val) / Softmax64 / LDA01 / Ridge:", summary["controls"]["mlp_p64_wd1e4"]["human_ce"]["mean"], summary["controls"]["mlp_p64_val_wd"]["human_ce"]["mean"], summary["controls"]["softmax_p64"]["human_ce"]["mean"], summary["controls"]["lda_01"]["human_ce"]["mean"], summary["controls"]["ridge_val"]["human_ce"]["mean"])
    print("  Off-diag ErrCorr (Exact / Rand64 / Pre64):", summary["diversity"]["exact"]["offdiag_err_corr"]["mean"], summary["diversity"]["random_p64"]["offdiag_err_corr"]["mean"], summary["diversity"]["pretrained_p64"]["offdiag_err_corr"]["mean"])
    print("  Off-diag Disagree (Exact / Rand64 / Pre64):", summary["diversity"]["exact"]["offdiag_disagree"]["mean"], summary["diversity"]["random_p64"]["offdiag_disagree"]["mean"], summary["diversity"]["pretrained_p64"]["offdiag_disagree"]["mean"])


def merge_sm98(out_path: str):
    pair_results = {}
    kde_mae_audit = None
    for p in range(6):
        d = json.load(open(os.path.join(ROOT, "results", f"r14_sm98_p{p}.json")))
        pair_results.update(d["pairs"])
        if kde_mae_audit is None:
            kde_mae_audit = d["r6_kde_mae_audit"]
    assert len(pair_results) == 6

    agg_passes = {}
    for p_str in [str(p) for p in PASS_CKPTS]:
        mkeys = list(pair_results["car_boat"]["passes"][p_str].keys())
        agg_passes[p_str] = {}
        for mk in mkeys:
            vals_6 = [pair_results[f"{a}_{b}"]["passes"][p_str][mk]["mean"] for a, b in PAIRS]
            agg_passes[p_str][mk] = _mean_ci(vals_6)

    p_tests = {}
    for nm, a_list, b_list in [
        ("exc_p64_minus_p1_6pair", [pair_results[f"{a}_{b}"]["passes"]["64"]["val_exc_all"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["1"]["val_exc_all"]["mean"] for a, b in PAIRS]),
        ("typ_p64_minus_p1_6pair", [pair_results[f"{a}_{b}"]["passes"]["64"]["val_typ_all"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["1"]["val_typ_all"]["mean"] for a, b in PAIRS]),
        ("rho_proto_p64_minus_p1_6pair", [pair_results[f"{a}_{b}"]["passes"]["64"]["rho_proto"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["1"]["rho_proto"]["mean"] for a, b in PAIRS]),
        ("rho_gcm_p64_minus_p1_6pair", [pair_results[f"{a}_{b}"]["passes"]["64"]["rho_gcm"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["1"]["rho_gcm"]["mean"] for a, b in PAIRS]),
        ("gcm_minus_proto_at_p1_6pair", [pair_results[f"{a}_{b}"]["passes"]["1"]["rho_gcm"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["1"]["rho_proto"]["mean"] for a, b in PAIRS]),
        ("gcm_minus_proto_at_p64_6pair", [pair_results[f"{a}_{b}"]["passes"]["64"]["rho_gcm"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["64"]["rho_proto"]["mean"] for a, b in PAIRS]),
    ]:
        p_tests[nm] = _paired_summary(a_list, b_list)
    tnames = list(p_tests.keys())
    for tn, hp in zip(tnames, _holm([p_tests[k]["p"] for k in tnames])):
        p_tests[tn]["p_holm"] = round(hp, 6)

    out = {
        "pairs": pair_results,
        "aggregate_6pair": agg_passes,
        "paired_tests_6pair": p_tests,
        "r6_kde_mae_audit": kde_mae_audit,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== MERGED SM98 6-PAIR CURVE -> {out_path} ===")
    for p_str in [str(p) for p in PASS_CKPTS]:
        ap = agg_passes[p_str]
        print(f"  P={int(p_str):2d}: typ={ap['val_typ_all']['mean']:.3f} exc={ap['val_exc_all']['mean']:.3f} | rho_proto={ap['rho_proto']['mean']:.3f} rho_gcm={ap['rho_gcm']['mean']:.3f} rho_kde100={ap['rho_kde_t100']['mean']:.3f} rho_kde700={ap['rho_kde_t700']['mean']:.3f}")
    print("  KDE MAE audit (exc/typ/both):", kde_mae_audit["mean_mae_exc"], kde_mae_audit["mean_mae_typ"], kde_mae_audit["mean_mae_both"])


if __name__ == "__main__":
    merge_cifar_regime("online_500", "r14_c500", 5, os.path.join(ROOT, "results", "r14_c10_500_mech.json"))
    merge_cifar_regime("online_2000", "r14_c2k", 3, os.path.join(ROOT, "results", "r14_c10_2000_mech.json"))
    merge_sm98(os.path.join(ROOT, "results", "r14_sm98_curve_and_audit.json"))
