"""Round 14 Track 2 GPU Suite: Direct Smith & Minda (1998) Natural-Photograph Learning-Block Curve + 6-Pair KDE MAE Audit.

Tracks Random Diffusion (exact paper config sep_rand_gen) across training passes P in {1, 2, 4, 8, 16, 32, 64}
on ALL 6 held-out ImageNet exception pairs (N=24 seeds per pair, identical splits 70000+pi*100+s):
  1. Unseen Typical & Exception accuracy across learning blocks P=1 -> 64 (direct Smith & Minda 1998 /
     Johansen & Palmeri 2002 prototype-to-exemplar learning curve on natural photographs!).
  2. Continuous unclamped log-odds Spearman rho & top-1 agreement with Prototype, GCM (c=12), 1-NN, and
     Exact Empirical-Bayes Denoiser(t) at every pass P, showing bandwidth narrowing from Prototype early
     to Exact/Exemplar late!
  3. Exact provenance audit of the 6-pair alpha_bar_t-matched KDE MAE (0.045) from saved r6_sm98_*.json files,
     plus paired t-tests and Holm-Bonferroni corrections saved cleanly to results/r14_sm98_curve_and_audit.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr, t as student_t, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.run_r6_final_suite import BASE_COMMON, make_sm98_trial_data  # noqa: E402

PAIRS = [("car", "boat"), ("car", "dog"), ("boat", "dog"), ("car", "bird"), ("boat", "bird"), ("dog", "bird")]
PASS_CKPTS = (1, 2, 4, 8, 16, 32, 64)
T_REF = (100, 300, 500, 700, 800)


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def _summary(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = float(student_t.ppf(0.975, n - 1) * se) if n > 1 else 0.0
    return {"mean": round(m, 5), "sd": round(sd, 5), "se": round(se, 5), "ci95": round(ci, 5), "n": n}


@torch.no_grad()
def _exact_binary_logodds(Z_tr_a: np.ndarray, Z_tr_b: np.ndarray, Z_q: np.ndarray, ac_np: np.ndarray, t_vals=T_REF) -> dict:
    """Exact binary log-odds (score_B - score_A) for Prototype, GCM(c=12), 1-NN, and KDE(t)."""
    D = Z_q.shape[1]
    ma, mb = Z_tr_a.mean(0), Z_tr_b.mean(0)
    da_p = np.sqrt(((Z_q - ma) ** 2).mean(1))
    db_p = np.sqrt(((Z_q - mb) ** 2).mean(1))
    out = {"prototype": (da_p - db_p).astype(np.float64)}

    d2a = ((Z_q[:, None, :] - Z_tr_a[None, :, :]) ** 2).sum(2)
    d2b = ((Z_q[:, None, :] - Z_tr_b[None, :, :]) ** 2).sum(2)
    rms_a = np.sqrt(d2a / D)
    rms_b = np.sqrt(d2b / D)
    out["nn1"] = (rms_a.min(1) - rms_b.min(1)).astype(np.float64)

    # GCM c=12 log-ratio
    def _lse(x):
        mx = x.max(axis=1, keepdims=True)
        return mx[:, 0] + np.log(np.exp(x - mx).sum(axis=1))

    out["gcm"] = (_lse(-12.0 * rms_b) - _lse(-12.0 * rms_a)).astype(np.float64)
    for tv in t_vals:
        ab = float(ac_np[tv])
        s2 = (1.0 - ab) / max(ab, 1e-8)
        out[f"kde_t{tv}"] = (_lse(-d2b / (2.0 * s2)) - _lse(-d2a / (2.0 * s2))).astype(np.float64)
    return out


@torch.no_grad()
def _diff_binary_scores(learner: ConditionalRDMLearner, Z_q_t: torch.Tensor, t_vals=(100, 400, 700), n_eps: int = 16, seed: int = 0) -> dict:
    """Return unclamped binary score difference (s_B - s_A) per t and averaged across t in [100..800]."""
    B, D = Z_q_t.shape
    learner.adapter.eval()
    g = torch.Generator(device=Z_q_t.device).manual_seed(seed * 997 + 19)
    bf_en = bool(Z_q_t.device.type == "cuda" and torch.cuda.is_bf16_supported())
    all_ts = (100, 200, 300, 400, 500, 600, 700, 800)
    sc_t = {}
    for tv in all_ts:
        ab = learner.ac[tv].float()
        inv_var = float(1.0 / (1.0 - ab).clamp_min(1e-5))
        eps = torch.randn((B, n_eps, D), device=Z_q_t.device, generator=g, dtype=torch.float32)
        zt = (ab.sqrt() * Z_q_t.unsqueeze(1) + (1.0 - ab).sqrt() * eps).reshape(B * n_eps, D)
        t_vec = torch.full((B * n_eps,), tv, device=Z_q_t.device, dtype=torch.long)
        s_ab = []
        for ci in (0, 1):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                pred = learner.adapter(learner.base_mlp, zt, t_vec, ci)
            mse = (pred.float().reshape(B, n_eps, D) - Z_q_t.unsqueeze(1)).pow(2).mean(dim=(1, 2))
            s_ab.append((-inv_var * mse).cpu().numpy().astype(np.float64))
        sc_t[tv] = s_ab[1] - s_ab[0]
    out = {f"t{tv}": sc_t[tv] for tv in t_vals}
    out["all"] = np.mean([sc_t[tv] for tv in all_ts], axis=0)
    return out


def audit_r6_kde_mae() -> dict:
    """Exact reproducible audit of the 6-pair alpha_bar_t-matched KDE MAE from committed r6_sm98_*.json."""
    per_pair = {}
    all_abs_errs = []
    for fa, fb in PAIRS:
        pkey = f"{fa}_{fb}"
        d = json.load(open(os.path.join(ROOT, "results", f"r6_sm98_{pkey}.json")))
        p_d = d["pairs"][pkey]
        kde = p_d["multi_t_kde_rcg_exact"]
        diff = p_d["models"]["sep_rand_gen"]
        t_vals = kde["t_vals"]
        # Compare exception & typical accuracy curves across all 8 scales t=100..800
        pt_d = diff["per_t_fp32_neps32"]
        d_exc = np.asarray(pt_d["exc_mean"], dtype=np.float64)
        k_exc = np.asarray(kde["exc_mean"], dtype=np.float64)
        d_typ = np.asarray(pt_d["typ_mean"], dtype=np.float64)
        k_typ = np.asarray(kde["typ_mean"], dtype=np.float64)
        mae_exc = float(np.mean(np.abs(d_exc - k_exc)))
        mae_typ = float(np.mean(np.abs(d_typ - k_typ)))
        mae_both = float(np.mean(np.concatenate([np.abs(d_exc - k_exc), np.abs(d_typ - k_typ)])))
        all_abs_errs.extend(np.abs(d_exc - k_exc).tolist())
        all_abs_errs.extend(np.abs(d_typ - k_typ).tolist())
        per_pair[pkey] = {
            "t_vals": t_vals,
            "mae_exc": round(mae_exc, 5),
            "mae_typ": round(mae_typ, 5),
            "mae_both": round(mae_both, 5),
            "diff_exc_t100": round(float(d_exc[0]), 4),
            "diff_exc_t800": round(float(d_exc[-1]), 4),
            "kde_exc_t100": round(float(k_exc[0]), 4),
            "kde_exc_t800": round(float(k_exc[-1]), 4),
        }
    return {
        "per_pair": per_pair,
        "mean_mae_exc": round(float(np.mean([v["mae_exc"] for v in per_pair.values()])), 5),
        "mean_mae_typ": round(float(np.mean([v["mae_typ"] for v in per_pair.values()])), 5),
        "mean_mae_both": round(float(np.mean(all_abs_errs)), 5),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair_start", type=int, default=0)
    ap.add_argument("--pair_end", type=int, default=6)
    ap.add_argument("--out_json", default=os.path.join(ROOT, "results", "r14_sm98_curve_and_audit.json"))
    args = ap.parse_args()

    t_start = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdm_eps, enc = load_rcg(dev, verbose=False)
    del enc
    torch.cuda.empty_cache()
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    ac_np = ac.cpu().numpy()
    v5 = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz"), allow_pickle=True))

    cfg = dict(**BASE_COMMON, shared_backbone=False, alpha_diff=1.0, beta_post=0.0, em_temp=0.05)

    pair_results = {}
    selected_pairs = list(enumerate(PAIRS))[args.pair_start:args.pair_end]
    for pi, (fa, fb) in selected_pairs:
        pkey = f"{fa}_{fb}"
        seed_base = 70000 + pi * 100
        # Track per-seed metrics at each checkpoint P
        rec = {
            str(p): {
                "val_typ_all": [], "val_exc_all": [],
                "val_typ_t100": [], "val_exc_t100": [],
                "val_typ_t700": [], "val_exc_t700": [],
                "rho_proto": [], "rho_gcm": [], "rho_nn1": [],
                **{f"rho_kde_t{tv}": [] for tv in T_REF},
                "same_proto": [], "same_gcm": [], "same_nn1": [],
                **{f"same_kde_t{tv}": [] for tv in T_REF},
            }
            for p in PASS_CKPTS
        }
        ref_acc = {"proto_typ": [], "proto_exc": [], "gcm_typ": [], "gcm_exc": [], "nn1_typ": [], "nn1_exc": []}

        for s in range(24):
            rng, block, Z_tr_a, Z_tr_b, _, _, Z_te_t, y_te_t, Z_te_e, y_te_e, _ = make_sm98_trial_data(
                v5, None, fa, fb, seed_base + s
            )
            Z_q = np.concatenate([Z_te_t, Z_te_e], axis=0)
            y_q = np.concatenate([y_te_t, y_te_e], axis=0)
            n_t = len(y_te_t)
            Z_q_t = torch.from_numpy(Z_q).to(dev)

            refs = _exact_binary_logodds(Z_tr_a, Z_tr_b, Z_q, ac_np, t_vals=T_REF)
            for rk, rnm in [("prototype", "proto"), ("gcm", "gcm"), ("nn1", "nn1")]:
                pr = (refs[rk] > 0).astype(np.int64)
                ref_acc[f"{rnm}_typ"].append(float((pr[:n_t] == y_te_t).mean()))
                ref_acc[f"{rnm}_exc"].append(float((pr[n_t:] == y_te_e).mean()))

            mlp_s = make_independent_random_backbone(rdm_eps.mlp, seed_base * 10 + s)
            learner = ConditionalRDMLearner(mlp_s, ac, ["A", "B"], dev, seed=seed_base + 500 + s, **cfg)
            for p_idx in range(1, max(PASS_CKPTS) + 1):
                for idx in rng.permutation(len(block)):
                    learner.study(torch.from_numpy(block[int(idx)][0]), block[int(idx)][1], lab_context=False)
                if p_idx in PASS_CKPTS:
                    d_sc = _diff_binary_scores(learner, Z_q_t, t_vals=(100, 400, 700), n_eps=16, seed=seed_base + s)
                    ck = rec[str(p_idx)]
                    for tag in ("all", "t100", "t700"):
                        pr = (d_sc[tag] > 0).astype(np.int64)
                        ck[f"val_typ_{tag}"].append(float((pr[:n_t] == y_te_t).mean()))
                        ck[f"val_exc_{tag}"].append(float((pr[n_t:] == y_te_e).mean()))
                    # Agreement of all-t score with exact references
                    sc_all = d_sc["all"]
                    pr_all = (sc_all > 0).astype(np.int64)
                    for rk, short in [("prototype", "proto"), ("gcm", "gcm"), ("nn1", "nn1")] + [(f"kde_t{tv}", f"kde_t{tv}") for tv in T_REF]:
                        r_val = float(spearmanr(sc_all, refs[rk]).statistic)
                        if math.isnan(r_val):
                            r_val = 0.0
                        ck[f"rho_{short}"].append(r_val)
                        ck[f"same_{short}"].append(float((pr_all == (refs[rk] > 0).astype(np.int64)).mean()))
            del learner, mlp_s
            torch.cuda.empty_cache()
            if (s + 1) % 6 == 0:
                print(f"  [SM98 {pkey}] seed {s+1}/24 ({time.time()-t_start:.1f}s)", flush=True)

        pair_results[pkey] = {
            "refs": {k: _summary(v) for k, v in ref_acc.items()},
            "passes": {p_str: {mk: _summary(mv) for mk, mv in mdict.items()} for p_str, mdict in rec.items()},
            "raw_passes": {p_str: {k: [round(x, 4) for x in mdict[k]] for k in ("val_typ_all", "val_exc_all", "rho_proto", "rho_gcm", "rho_kde_t100", "rho_kde_t700")} for p_str, mdict in rec.items()},
        }
        print(
            f"[SM98 {pkey}] P1 typ/exc={pair_results[pkey]['passes']['1']['val_typ_all']['mean']:.3f}/{pair_results[pkey]['passes']['1']['val_exc_all']['mean']:.3f} "
            f"(rho_proto={pair_results[pkey]['passes']['1']['rho_proto']['mean']:.3f}, rho_gcm={pair_results[pkey]['passes']['1']['rho_gcm']['mean']:.3f}) -> "
            f"P64 typ/exc={pair_results[pkey]['passes']['64']['val_typ_all']['mean']:.3f}/{pair_results[pkey]['passes']['64']['val_exc_all']['mean']:.3f} "
            f"(rho_proto={pair_results[pkey]['passes']['64']['rho_proto']['mean']:.3f}, rho_gcm={pair_results[pkey]['passes']['64']['rho_gcm']['mean']:.3f})",
            flush=True,
        )

    # Aggregate across selected pairs (full 6-pair tests if all 6 ran)
    agg_passes = {}
    p_tests = {}
    if len(pair_results) == len(PAIRS):
        for p_str in [str(p) for p in PASS_CKPTS]:
            mkeys = list(pair_results["car_boat"]["passes"][p_str].keys())
            agg_passes[p_str] = {}
            for mk in mkeys:
                vals_6 = [pair_results[f"{a}_{b}"]["passes"][p_str][mk]["mean"] for a, b in PAIRS]
                agg_passes[p_str][mk] = _summary(vals_6)

        for nm, a_list, b_list in [
            ("exc_p64_minus_p1_6pair", [pair_results[f"{a}_{b}"]["passes"]["64"]["val_exc_all"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["1"]["val_exc_all"]["mean"] for a, b in PAIRS]),
            ("typ_p64_minus_p1_6pair", [pair_results[f"{a}_{b}"]["passes"]["64"]["val_typ_all"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["1"]["val_typ_all"]["mean"] for a, b in PAIRS]),
            ("rho_proto_p64_minus_p1_6pair", [pair_results[f"{a}_{b}"]["passes"]["64"]["rho_proto"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["1"]["rho_proto"]["mean"] for a, b in PAIRS]),
            ("rho_gcm_p64_minus_p1_6pair", [pair_results[f"{a}_{b}"]["passes"]["64"]["rho_gcm"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["1"]["rho_gcm"]["mean"] for a, b in PAIRS]),
            ("gcm_minus_proto_at_p1_6pair", [pair_results[f"{a}_{b}"]["passes"]["1"]["rho_gcm"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["1"]["rho_proto"]["mean"] for a, b in PAIRS]),
            ("gcm_minus_proto_at_p64_6pair", [pair_results[f"{a}_{b}"]["passes"]["64"]["rho_gcm"]["mean"] for a, b in PAIRS], [pair_results[f"{a}_{b}"]["passes"]["64"]["rho_proto"]["mean"] for a, b in PAIRS]),
        ]:
            aa, bb = np.asarray(a_list), np.asarray(b_list)
            t_v, p_v = ttest_rel(aa, bb)
            p_tests[nm] = {"diff": round(float((aa - bb).mean()), 5), "t": round(float(t_v), 4), "p": float(p_v), "n": len(aa)}
        tnames = list(p_tests.keys())
        for tn, hp in zip(tnames, _holm([p_tests[k]["p"] for k in tnames])):
            p_tests[tn]["p_holm"] = round(hp, 6)

    kde_mae_audit = audit_r6_kde_mae()
    out = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "pairs": pair_results,
        "aggregate_6pair": agg_passes,
        "paired_tests_6pair": p_tests,
        "r6_kde_mae_audit": kde_mae_audit,
    }
    out_path = args.out_json
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("6-pair KDE MAE audit:", kde_mae_audit["mean_mae_exc"], kde_mae_audit["mean_mae_typ"], kde_mae_audit["mean_mae_both"])
    print(f"Saved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
