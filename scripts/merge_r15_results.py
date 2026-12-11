"""Merge per-seed Round 15 GPU outputs into final committed JSONs with complete CIs and clean Holm-Bonferroni tests."""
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
DIFF_CKPTS = (1, 4, 16, 64)
CURVE_CKPTS = (1, 2, 4, 8, 16, 32, 64)
METRICS = ("human_ce", "label_ce", "top1_acc", "confusion_rho", "uncertainty_rho", "ambig_unc_rho", "zrt_rho")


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


def _paired(a: list[float], b: list[float]) -> dict:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = aa - bb
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = float(student_t.ppf(0.975, n - 1) * se) if n > 1 else 0.0
    t_stat, p_val = ttest_rel(aa, bb) if (n > 1 and sd > 1e-12) else (0.0, 1.0)
    return {
        "diff": round(m, 6),
        "se": round(se, 6),
        "ci95": round(ci, 6),
        "ci_lo": round(m - ci, 6),
        "ci_hi": round(m + ci, 6),
        "t": round(float(t_stat), 4),
        "p": float(p_val),
        "n": n,
    }


def _agg_dict_of_metrics(records_list: list[dict]) -> dict:
    out = {}
    for k in records_list[0].keys():
        out[k] = {mk: _mean_ci([r[k][mk] for r in records_list]) for mk in METRICS if mk in records_list[0][k]}
    return out


def _agg_anatomy(an_list: list[dict]) -> dict:
    out = {}
    for sub in ("only_t100_right", "only_t600_right", "both_right", "both_wrong"):
        keys = [k for k in an_list[0][sub].keys() if k != "count"]
        out[sub] = {
            "count": _mean_ci([a[sub]["count"] for a in an_list]),
            **{k: _mean_ci([a[sub][k] for a in an_list]) for k in keys},
        }
    out["ce_breakdown"] = {}
    for grp in an_list[0]["ce_breakdown"].keys():
        gkeys = [k for k in an_list[0]["ce_breakdown"][grp].keys() if k != "count"]
        out["ce_breakdown"][grp] = {
            "count": _mean_ci([a["ce_breakdown"][grp]["count"] for a in an_list]),
            **{k: _mean_ci([a["ce_breakdown"][grp][k] for a in an_list]) for k in gkeys},
        }
    return out


def _agg_decomp(dec_list: list[dict]) -> dict:
    out = {}
    for k, v in dec_list[0].items():
        if isinstance(v, list):
            arr = np.array([d[k] for d in dec_list], dtype=np.float64)
            out[k] = {"mean": np.round(arr.mean(0), 4).tolist(), "se": np.round(arr.std(0, ddof=1) / math.sqrt(len(arr)), 4).tolist()}
        else:
            out[k] = _mean_ci([d[k] for d in dec_list])
    return out


def _agg_agreement(ag_list: list[dict]) -> dict:
    rks = list(ag_list[0]["refs"].keys())
    return {
        "refs": {
            rk: {ak: _mean_ci([a["refs"][rk][ak] for a in ag_list]) for ak in ("same_answer", "err_same", "log_odds_rho")}
            for rk in rks
        },
        "best_exact_t_same_list": [a["best_exact_t_same"] for a in ag_list],
        "best_exact_t_rho_list": [a["best_exact_t_rho"] for a in ag_list],
        "best_exact_t_same": _mean_ci([a["best_exact_t_same"] for a in ag_list]),
        "best_exact_t_rho": _mean_ci([a["best_exact_t_rho"] for a in ag_list]),
        "best_exact_neff_same": _mean_ci([a["best_exact_neff_same"] for a in ag_list]),
    }


def merge_regime(regime: str, prefix: str, n_seeds: int, out_path: str):
    seeds = [json.load(open(os.path.join(ROOT, "results", f"{prefix}_s{s}.json"))) for s in range(n_seeds)]
    seeds.sort(key=lambda r: r["seed_idx"])

    summary = {
        "neff_by_t": {str(tv): _mean_ci([r["neff_by_t"][str(tv)] for r in seeds]) for tv in T_CURVE},
        "exact": {
            "models": _agg_dict_of_metrics([r["exact"]["models"] for r in seeds]),
            "decomp": _agg_decomp([r["exact"]["decomp"] for r in seeds]),
            "anatomy": _agg_anatomy([r["exact"]["anatomy"] for r in seeds]),
            "per_t_agree": {k: _agg_agreement([r["exact"]["per_t_agree"][k] for r in seeds]) for k in seeds[0]["exact"]["per_t_agree"].keys()},
        },
        "controls": _agg_dict_of_metrics([r["controls"] for r in seeds]),
        "nondiff_curves": {},
        "diffusion": {},
        "diversity": {},
        "rt_audit": {},
        "paired_tests": {},
    }

    for nm in seeds[0]["nondiff_curves"].keys():
        summary["nondiff_curves"][nm] = {}
        for p_str in [str(p) for p in CURVE_CKPTS]:
            summary["nondiff_curves"][nm][p_str] = {
                "metrics": {mk: _mean_ci([r["nondiff_curves"][nm][p_str]["metrics"][mk] for r in seeds]) for mk in METRICS},
                "agreement": _agg_agreement([r["nondiff_curves"][nm][p_str]["agreement"] for r in seeds]),
            }

    for bb in ("random", "pretrained_rcg", "pretrained_bb2"):
        summary["diffusion"][bb] = {
            "passes": {},
            "anatomy_p64": _agg_anatomy([r["diffusion"][bb]["anatomy_p64"] for r in seeds]),
            "per_t_agree_p64": {k: _agg_agreement([r["diffusion"][bb]["per_t_agree_p64"][k] for r in seeds]) for k in seeds[0]["diffusion"][bb]["per_t_agree_p64"].keys()},
        }
        for p_str in [str(p) for p in DIFF_CKPTS]:
            summary["diffusion"][bb]["passes"][p_str] = {
                "models": _agg_dict_of_metrics([r["diffusion"][bb]["passes"][p_str]["models"] for r in seeds]),
                "decomp": _agg_decomp([r["diffusion"][bb]["passes"][p_str]["decomp"] for r in seeds]),
                "agreement": {
                    pr: _agg_agreement([r["diffusion"][bb]["passes"][p_str]["agreement"][pr] for r in seeds])
                    for pr in ("t50", "raw_all", "z_all", "val_weights")
                },
            }

    for nm, getter in [
        ("exact", lambda r: r["exact"]["diversity"]),
        ("random_p64", lambda r: r["diffusion"]["random"]["diversity_p64"]),
        ("pretrained_rcg_p64", lambda r: r["diffusion"]["pretrained_rcg"]["diversity_p64"]),
        ("pretrained_bb2_p64", lambda r: r["diffusion"]["pretrained_bb2"]["diversity_p64"]),
    ]:
        divs = [getter(r) for r in seeds]
        summary["diversity"][nm] = {
            "t_grid": list(T_CURVE),
            "err_corr_mat_mean": np.round(np.mean([d["err_corr_mat"] for d in divs], axis=0), 4).tolist(),
            "offdiag_err_corr": _mean_ci([d["offdiag_err_corr_mean"] for d in divs]),
            "fine_vs_coarse_err_corr": _mean_ci([d["fine_vs_coarse_err_corr"] for d in divs]),
            "offdiag_disagree": _mean_ci([d["offdiag_disagree_mean"] for d in divs]),
            "offdiag_err_disagree": _mean_ci([d["offdiag_err_disagree_mean"] for d in divs]),
            "raw_std_ratio_100_to_700": _mean_ci([d["raw_std_ratio_100_to_700"] for d in divs]),
        }

    for mk in seeds[0]["rt_audit"].keys():
        summary["rt_audit"][mk] = {
            rk: _mean_ci([r["rt_audit"][mk][rk] for r in seeds])
            for rk in ("raw_zrt_rho", "common_nll_cls_rho")
        }

    # Family 1: Multi-scale integration mechanism (including fitted weights, 2-scale, rowz, mid_z, and BOTH pretrained backbones!)
    ms = {}
    for nm, a_fn, b_fn in [
        ("exact_zall_minus_valt", lambda r: r["exact"]["models"]["z_all"]["human_ce"], lambda r: r["exact"]["models"]["val_t"]["human_ce"]),
        ("exact_vw_minus_valt", lambda r: r["exact"]["models"]["val_weights"]["human_ce"], lambda r: r["exact"]["models"]["val_t"]["human_ce"]),
        ("exact_midz_minus_valt", lambda r: r["exact"]["models"]["mid_z"]["human_ce"], lambda r: r["exact"]["models"]["val_t"]["human_ce"]),
        ("rand_vw_minus_valt", lambda r: r["diffusion"]["random"]["passes"]["64"]["models"]["val_weights"]["human_ce"], lambda r: r["diffusion"]["random"]["passes"]["64"]["models"]["val_t"]["human_ce"]),
        ("rcg_zall_minus_valt", lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["z_all"]["human_ce"], lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["val_t"]["human_ce"]),
        ("rcg_rowz_minus_valt", lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["rowz_all"]["human_ce"], lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["val_t"]["human_ce"]),
        ("rcg_vw_minus_valt", lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["val_weights"]["human_ce"], lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["val_t"]["human_ce"]),
        ("rcg_2sc_minus_valt", lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["two_scale_100_600"]["human_ce"], lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["val_t"]["human_ce"]),
        ("bb2_zall_minus_valt", lambda r: r["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"]["z_all"]["human_ce"], lambda r: r["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"]["val_t"]["human_ce"]),
        ("bb2_vw_minus_valt", lambda r: r["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"]["val_weights"]["human_ce"], lambda r: r["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"]["val_t"]["human_ce"]),
        ("bb2_2sc_minus_valt", lambda r: r["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"]["two_scale_100_600"]["human_ce"], lambda r: r["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"]["val_t"]["human_ce"]),
        ("rcg_vw_gain_minus_exact_vw_gain", lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["decomp"]["net_val_weights"], lambda r: r["exact"]["decomp"]["net_val_weights"]),
        ("bb2_vw_gain_minus_exact_vw_gain", lambda r: r["diffusion"]["pretrained_bb2"]["passes"]["64"]["decomp"]["net_val_weights"], lambda r: r["exact"]["decomp"]["net_val_weights"]),
        ("rcg_p1_vw_minus_valt", lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["1"]["models"]["val_weights"]["human_ce"], lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["1"]["models"]["val_t"]["human_ce"]),
        ("rcg_unc_rho_vw_minus_valt", lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["val_weights"]["uncertainty_rho"], lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["val_t"]["uncertainty_rho"]),
        ("rcg_err_disagree_minus_exact", lambda r: r["diffusion"]["pretrained_rcg"]["diversity_p64"]["offdiag_err_disagree_mean"], lambda r: r["exact"]["diversity"]["offdiag_err_disagree_mean"]),
        ("rcg_only100_minus_only600_proto_wrong", lambda r: r["diffusion"]["pretrained_rcg"]["anatomy_p64"]["only_t100_right"]["frac_proto_wrong"], lambda r: r["diffusion"]["pretrained_rcg"]["anatomy_p64"]["only_t600_right"]["frac_proto_wrong"]),
        ("rcg_only100_minus_only600_lda_acc", lambda r: r["diffusion"]["pretrained_rcg"]["anatomy_p64"]["only_t100_right"]["lda_acc"], lambda r: r["diffusion"]["pretrained_rcg"]["anatomy_p64"]["only_t600_right"]["lda_acc"]),
    ]:
        ms[nm] = _paired([a_fn(r) for r in seeds], [b_fn(r) for r in seeds])
    ms_keys = list(ms.keys())
    for k, hp in zip(ms_keys, _holm([ms[x]["p"] for x in ms_keys])):
        ms[k]["p_holm"] = round(hp, 6)
    summary["paired_tests"]["multiscale_mechanism"] = ms

    # Family 2: Clean NON-DUPLICATED baseline comparisons for Pretrained RCG (z_all AND val_weights) and Pretrained BB2 (val_weights)
    baselines = [
        ("exact_val_t", lambda r: r["exact"]["models"]["val_t"]["human_ce"]),
        ("exact_val_weights", lambda r: r["exact"]["models"]["val_weights"]["human_ce"]),
        ("rand64_val_weights", lambda r: r["diffusion"]["random"]["passes"]["64"]["models"]["val_weights"]["human_ce"]),
        ("gcm_val", lambda r: r["controls"]["gcm_val"]["human_ce"]),
        ("nn1", lambda r: r["controls"]["nn1"]["human_ce"]),
        ("prototype", lambda r: r["controls"]["prototype"]["human_ce"]),
        ("perclass_ae_p64", lambda r: r["controls"]["perclass_ae_p64"]["human_ce"]),
        ("lda_val", lambda r: r["controls"]["lda_val"]["human_ce"]),
        ("lda_unlab_in1k", lambda r: r["controls"]["lda_unlab_in1k"]["human_ce"]),
        ("lda_unlab_cifar", lambda r: r["controls"]["lda_unlab_cifar"]["human_ce"]),
        ("ridge_val", lambda r: r["controls"]["ridge_val"]["human_ce"]),
        ("softmax_p64_wd1e4", lambda r: r["controls"]["softmax_p64_wd1e4"]["human_ce"]),
        ("softmax_p64_val_wd", lambda r: r["controls"]["softmax_p64_val_wd"]["human_ce"]),
        ("mlp_p64_wd1e4", lambda r: r["controls"]["mlp_p64_wd1e4"]["human_ce"]),
        ("mlp_p64_val_wd", lambda r: r["controls"]["mlp_p64_val_wd"]["human_ce"]),
    ]
    for tgt_nm, tgt_fn in [
        ("rcg_z_all", lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["z_all"]["human_ce"]),
        ("rcg_val_weights", lambda r: r["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]["val_weights"]["human_ce"]),
        ("bb2_val_weights", lambda r: r["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"]["val_weights"]["human_ce"]),
    ]:
        tvals = [tgt_fn(r) for r in seeds]
        fam = {bn: _paired(tvals, [bfn(r) for r in seeds]) for bn, bfn in baselines}
        bks = list(fam.keys())
        for bk, hp in zip(bks, _holm([fam[x]["p"] for x in bks])):
            fam[bk]["p_holm"] = round(hp, 6)
        summary["paired_tests"][f"{tgt_nm}_vs_15baselines"] = fam

    out = {"regime": regime, "n_seeds": n_seeds, "summary": summary, "seeds": seeds}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n================ MERGED {regime} (N={n_seeds}) -> {out_path} ================")
    for nm, mblk, dblk in [
        ("Exact", summary["exact"]["models"], summary["exact"]["decomp"]),
        ("Random P64", summary["diffusion"]["random"]["passes"]["64"]["models"], summary["diffusion"]["random"]["passes"]["64"]["decomp"]),
        ("Pretr RCG P64", summary["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"], summary["diffusion"]["pretrained_rcg"]["passes"]["64"]["decomp"]),
        ("Pretr BB2 P64", summary["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"], summary["diffusion"]["pretrained_bb2"]["passes"]["64"]["decomp"]),
    ]:
        print(
            f"  {nm:14s}: val_t={mblk['val_t']['human_ce']['mean']:.4f} | z_all={mblk['z_all']['human_ce']['mean']:.4f} "
            f"| rowz={mblk['rowz_all']['human_ce']['mean']:.4f} | mid_z={mblk['mid_z']['human_ce']['mean']:.4f} "
            f"| 2sc={mblk['two_scale_100_600']['human_ce']['mean']:.4f} | vw={mblk['val_weights']['human_ce']['mean']:.4f} "
            f"| Cost={dblk['cost_bad_scales']['mean']:.3f} Gain={dblk['gain_z_all']['mean']:.3f} | w={dblk['fitted_weights_all']['mean']}"
        )
    print("  Controls CE:", {k: round(summary["controls"][k]["human_ce"]["mean"], 4) for k in ("lda_val", "lda_unlab_in1k", "ridge_val", "softmax_p64_wd1e4", "softmax_p64_val_wd", "mlp_p64_wd1e4", "mlp_p64_val_wd", "perclass_ae_p64")})
    for bb in ("pretrained_rcg", "pretrained_bb2"):
        an = summary["diffusion"][bb]["anatomy_p64"]
        print(
            f"  [{bb}] ANATOMY: only100(n={an['only_t100_right']['count']['mean']:.0f}): proto_wrong={an['only_t100_right']['frac_proto_wrong']['mean']:.3f}, lda_acc={an['only_t100_right']['lda_acc']['mean']:.3f}, z_dist={an['only_t100_right']['z_dist_own_centroid']['mean']:+.2f}, vw_acc={an['only_t100_right']['val_weights_acc']['mean']:.3f} | "
            f"only600(n={an['only_t600_right']['count']['mean']:.0f}): proto_wrong={an['only_t600_right']['frac_proto_wrong']['mean']:.3f}, lda_acc={an['only_t600_right']['lda_acc']['mean']:.3f}, z_dist={an['only_t600_right']['z_dist_own_centroid']['mean']:+.2f}, vw_acc={an['only_t600_right']['val_weights_acc']['mean']:.3f}"
        )


if __name__ == "__main__":
    merge_regime("online_500", "r15_c500", 5, os.path.join(ROOT, "results", "r15_c10_500_audit.json"))
    merge_regime("online_2000", "r15_c2k", 3, os.path.join(ROOT, "results", "r15_c10_2000_audit.json"))
