"""Suite A: Complete 12-Paradigm Classic Cognitive Psychology Benchmark Runner (sharded by model).

Evaluates a single model (or comma-separated list) across ALL 12 classic paradigms on exact matched seeds:
  1. SHJ Types I-VI (vs. Smith, Minda, & Washburn 2004 human CSV)
  2. MS78 Exp 1 & Exp 2 (vs. Medin & Schaffer 1978 human CSVs; 7>4, 10>6)
  3. HR77 (vs. Hayes-Roth & Hayes-Roth 1977 28-item human CSV: classification + recognition)
  4. SM98 Exp 2 NLS (+ LS + Per-t scale transition)
  5. CF82 Exp 1, Exp 3, & Exp 4 (Correlated vs. Uncorrelated)
  6. GB88 (3:1 medical diagnosis: probability matching + base-rate neglect)
  7. ME88 (Inverse Base-Rate Effect: I -> Common, PC+PR -> Rare)
  8. HV76 (Full Size 3/6/9 x Low/Med/High Distortion)
  9. HC84 (Full 2x4 Feedback/No-Feedback x Low/Med/High/Mixed Distortion)
 10. Fan Effect (Anderson 1974 / Reder & Ross 1983: Memory Fan 1/2/3 vs. Categorization)
 11. Basic-Level Advantage (Murphy & Smith 1982: 16-tool verification + unsupervised mode hierarchy)
 12. Posner & Keele (1968, 1970) Prototype Abstraction & Delayed Forgetting (Trace Diffusion)
"""
from __future__ import annotations

import argparse
import json
import os
import time
import torch

from dpsych.classic_suite import (
    run_basic_level_murphy82,
    run_cf82,
    run_fan_effect,
    run_gb88,
    run_hc84_full,
    run_hr77,
    run_hv76_classic,
    run_me88,
    run_ms78,
    run_posner_keele_1970,
    run_shj_all6,
    run_sm98_classic,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, required=True)
    ap.add_argument("--n-seeds", type=int, default=16)
    ap.add_argument("--immse-eta", type=float, default=2.0)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out = {"models": {}, "n_seeds": args.n_seeds, "immse_eta": args.immse_eta}

    for mname in models:
        tm = time.time()
        print(f"\n================ CLASSIC 12-PARADIGM SUITE: {mname} (N={args.n_seeds}, dev={dev}) ================", flush=True)
        kw = {"immse_eta": args.immse_eta, "lr": 3e-3, "k_steps": 2} if mname in ("pure_gen_iso", "pure_gen_immse", "ce_only") else {}
        res = {}
        res["shj"] = run_shj_all6(mname, n_seeds=args.n_seeds, n_blocks=12, device=dev, **kw)
        print(f"  [1/12 SHJ] rho={res['shj']['spearman_vs_human']:.3f} r={res['shj']['pearson_vs_human']:.3f} II>IV={res['shj']['type2_beats_type4']} accs={[round(res['shj']['per_type'][f'type{i}']['acc_mean'],3) for i in range(1,7)]}", flush=True)

        res["ms78"] = run_ms78(mname, n_seeds=args.n_seeds, device=dev, **kw)
        print(f"  [2/12 MS78] E1 rho={res['ms78']['exp1']['spearman_rating']:.3f} (10-6={res['ms78']['exp1']['item10_minus_item6']:+.3f}) | E2 rho={res['ms78']['exp2']['spearman_obs']:.3f} (7-4={res['ms78']['exp2']['item7_minus_item4']:+.3f})", flush=True)

        res["hr77"] = run_hr77(mname, n_seeds=args.n_seeds, device=dev, **kw)
        print(f"  [3/12 HR77] cls_rho={res['hr77']['spearman_cls_vs_human']:.3f} rec_rho={res['hr77']['spearman_rec_vs_human']:.3f} auroc={res['hr77']['proto_vs_1x_auroc_mean']:.3f}", flush=True)

        res["sm98"] = run_sm98_classic(mname, n_seeds=args.n_seeds, n_segs=10, device=dev, **kw)
        print(f"  [4/12 SM98] exc={res['sm98']['exc_seg1_mean']:.3f}->{res['sm98']['exc_final_mean']:.3f} shift={res['sm98']['transition_shift']:+.3f} per_t={bool('per_t' in res['sm98'])}", flush=True)

        res["cf82"] = run_cf82(mname, n_seeds=args.n_seeds, device=dev, **kw)
        print(f"  [5/12 CF82] E1 corr={res['cf82']['exp1_corr_pref']:.3f} unc={res['cf82']['exp1_uncorr_pref']:.3f} | E3={res['cf82']['exp3_pref']:.3f} | E4={res['cf82']['exp4_corr']}/{res['cf82']['exp4_uncorr']}", flush=True)

        res["gb88"] = run_gb88(mname, n_seeds=args.n_seeds, device=dev, **kw)
        print(f"  [6/12 GB88] pm_rho={res['gb88']['prob_matching_spearman']:.3f} lik={[round(x,2) for x in res['gb88']['marginal_lik_mean']]} pri={[round(x,2) for x in res['gb88']['marginal_pri_mean']]}", flush=True)

        res["me88"] = run_me88(mname, n_seeds=args.n_seeds, device=dev, **kw)
        print(f"  [7/12 ME88] pri(C|I={res['me88']['pC_given_I_pri']:.3f}, R|PCPR={res['me88']['pR_given_PCPR_pri']:.3f}) lik(C|I={res['me88']['pC_given_I_lik']:.3f}, R|PCPR={res['me88']['pR_given_PCPR_lik']:.3f})", flush=True)

        res["hv76"] = run_hv76_classic(mname, n_seeds=args.n_seeds, dim=12, device=dev, **kw)
        print(f"  [8/12 HV76] sz={res['hv76']['size3']:.3f}/{res['hv76']['size6']:.3f}/{res['hv76']['size9']:.3f} dist={res['hv76']['proto']:.3f}/{res['hv76']['low']:.3f}/{res['hv76']['med']:.3f}/{res['hv76']['high']:.3f}", flush=True)

        res["hc84"] = run_hc84_full(mname, n_seeds=args.n_seeds, dim=12, device=dev, **kw)
        print(f"  [9/12 HC84] low={res['hc84']['low']['nofb_mean']} med={res['hc84']['med']['nofb_mean']} high={res['hc84']['high']['nofb_mean']} mix={res['hc84']['mixed']['nofb_mean']}", flush=True)

        res["fan"] = run_fan_effect(mname, n_seeds=args.n_seeds, device=dev, **kw)
        print(f"  [10/12 FAN] mem_margin={[round(x,3) for x in res['fan']['mem_margin_fan123']]} mono={res['fan']['fan_effect_monotonic_margin']} rr={res['fan']['reder_ross_cat_reversal_or_flatten']}", flush=True)

        res["basic"] = run_basic_level_murphy82(mname, n_seeds=args.n_seeds, device=dev, **kw)
        print(f"  [11/12 BASIC] sup={res['basic']['verify_sup']:.3f} bas={res['basic']['verify_bas']:.3f} sub={res['basic']['verify_sub']:.3f} mode_ari={res['basic'].get('unsupervised_mode_basic_ari')}", flush=True)

        res["pk70"] = run_posner_keele_1970(mname, n_seeds=args.n_seeds, dim=12, device=dev, **kw)
        print(f"  [12/12 PK70] imm(old={res['pk70']['imm_old']:.3f},pro={res['pk70']['imm_proto']:.3f}) -> del(old={res['pk70']['del_old']:.3f},pro={res['pk70']['del_proto']:.3f}) resists={res['pk70']['proto_resists_forgetting']}", flush=True)

        res["elapsed_s"] = round(time.time() - tm, 1)
        out["models"][mname] = res

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSAVED {out_path} in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
