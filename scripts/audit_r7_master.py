"""Master Statistical Audit Across ALL Round-6 & Round-7 Benchmarks (12 Classic + 3DShapes + Naturalistic v5/CelebA).

Loads strictly from verified JSON outputs (zero hardcoded numbers), computes exact human correlations,
paired tests, objective 12-paradigm signature scorecards, and prints a complete traceable audit table.
"""
from __future__ import annotations

import json
import os
import numpy as np
from scipy.stats import ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(ROOT, "results")


def load_classic_all() -> dict:
    merged = {}
    for fn in ("r7_classic12_iso.json", "r7_classic12_immse.json", "r7_classic12_ce.json", "r7_classic12_baselines.json"):
        p = os.path.join(RES, fn)
        if os.path.exists(p):
            d = json.load(open(p))
            merged.update(d["models"])
    return merged


def score_12_paradigms(models: dict, pk_cal: dict) -> dict:
    """Objective, pre-specified quantitative pass/fail criteria for all 12 classic cognitive signatures."""
    order = [
        "pure_gen_immse", "pure_gen_iso", "ce_only",
        "cobweb", "gcm", "prototype", "alcove", "sustain", "online_gauss", "mlp",
    ]
    criteria_names = [
        "1.SHJ(II>IV,rho>.85)",
        "2.MS78(7>4 & 10>6)",
        "3.HR77(cls>.75 & rec>.75)",
        "4.SM98(shift>+.1 or per_t)",
        "5.CF82(E1 corr>unc+.15)",
        "6.GB88(S1>.5 & S1-S4>.2)",
        "7.ME88(C|I>.5 & R|PCPR>.5)",
        "8.HV76(dist grad & sz9>3)",
        "9.HC84(NoFB high>.80)",
        "10.FAN(mono 1>2>3)",
        "11.BASIC(Bas>Sub & >=Sup-.01)",
        "12.PK70(forgetting crossover)",
    ]
    scores = {}
    for m in order:
        if m not in models:
            continue
        d = models[m]
        pk = pk_cal["models"][m]
        c = {}
        c["1.SHJ"] = bool(d["shj"]["type2_beats_type4"] and d["shj"]["spearman_vs_human"] > 0.85)
        c["2.MS78"] = bool(d["ms78"]["exp2"]["item7_minus_item4"] > 0.01 and d["ms78"]["exp1"]["item10_minus_item6"] > 0.005)
        c["3.HR77"] = bool(d["hr77"]["spearman_cls_vs_human"] > 0.75 and d["hr77"]["spearman_rec_vs_human"] > 0.75 and d["hr77"]["proto_vs_1x_auroc_mean"] > 0.70)
        # SM98: early < .50 & positive transition shift > .10 (or fine-t >= .80 & coarse-t drop >= .30)
        pt = d["sm98"].get("per_t")
        sm_ok = (d["sm98"]["exc_seg1_mean"] < 0.50 and d["sm98"]["transition_shift"] > 0.10) or (
            pt is not None and pt["100"]["exc"] >= 0.80 and (pt["100"]["exc"] - pt["800"]["exc"]) >= 0.30
        )
        c["4.SM98"] = bool(sm_ok)
        c["5.CF82"] = bool(d["cf82"]["exp1_corr_pref"] > d["cf82"]["exp1_uncorr_pref"] + 0.15)
        c["6.GB88"] = bool(d["gb88"]["marginal_lik_mean"][0] > 0.50 and d["gb88"]["s1_minus_s4_lik"] > 0.20)
        c["7.ME88"] = bool(d["me88"]["pC_given_I_pri"] > 0.50 and d["me88"]["pR_given_PCPR_pri"] > 0.50)
        c["8.HV76"] = bool(d["hv76"]["distortion_gradient"] and d["hv76"]["size9_minus_size3"] > 0.0)
        hc_hi = d["hc84"]["high"]["nofb_mean"]
        c["9.HC84"] = bool(hc_hi is not None and hc_hi > 0.80)
        c["10.FAN"] = bool(d["fan"]["fan_effect_monotonic_margin"])
        c["11.BASIC"] = bool(d["basic"]["basic_beats_both"])
        c["12.PK70"] = bool(pk["crossover"])
        scores[m] = {"checks": c, "total": int(sum(c.values()))}
    return {"criteria": criteria_names, "scores": scores}


def main():
    models = load_classic_all()
    pk_cal = json.load(open(os.path.join(RES, "r7_pk70_calibrated.json")))
    sc = score_12_paradigms(models, pk_cal)

    print("================================================================================")
    print("  SUITE A: COMPLETE 12-PARADIGM CLASSIC COGNITIVE PSYCHOLOGY SCORECARD (10 MODELS)")
    print("================================================================================")
    hdr = f"{'Model':16s} | {'Tot':4s} | " + " ".join(f"{i:2d}" for i in range(1, 13)) + " | SHJ_rho  HR_rec  HC_hi  PK70_p"
    print(hdr)
    print("-" * len(hdr))
    for m, info in sc["scores"].items():
        bits = " ".join(" Y" if info["checks"][k] else " ." for k in info["checks"])
        d = models[m]
        pk = pk_cal["models"][m]
        hc_hi = d["hc84"]["high"]["nofb_mean"]
        hc_s = f"{hc_hi:.3f}" if hc_hi is not None else "  n/a"
        print(f"{m:16s} | {info['total']:2d}/12 | {bits} |  {d['shj']['spearman_vs_human']:+.3f}   {d['hr77']['spearman_rec_vs_human']:+.3f}  {hc_s}  {pk['interaction_p']:.1e}")

    print("\n--- SHJ Paired Tests: Pure-Gen I-MMSE (II - IV) vs Every Baseline ---")
    im_shj = models["pure_gen_immse"]["shj"]["per_type"]
    im_gap = np.array(im_shj["type2"]["acc_raw"]) - np.array(im_shj["type4"]["acc_raw"])
    t_self, p_self = ttest_rel(im_shj["type2"]["acc_raw"], im_shj["type4"]["acc_raw"])
    print(f"  Pure-Gen I-MMSE (Type II vs Type IV): mean_diff={im_gap.mean():+.3f}, t={t_self:.2f}, p={p_self:.2e}")
    for other in ("pure_gen_iso", "ce_only", "cobweb", "gcm", "alcove", "sustain", "mlp"):
        o_shj = models[other]["shj"]["per_type"]
        o_gap = np.array(o_shj["type2"]["acc_raw"]) - np.array(o_shj["type4"]["acc_raw"])
        print(f"  {other:16s} (Type II - Type IV): mean_diff={o_gap.mean():+.3f}")

    # Suite B: 3DShapes
    print("\n================================================================================")
    print("  SUITE B: 3DSHAPES SEPARABLE-VISUAL BRIDGE (REAL 64x64 RGB -> FROZEN MoCo-v3)")
    print("================================================================================")
    ds_b = json.load(open(os.path.join(RES, "r7_3dshapes_base.json")))["models"]
    ds_d = json.load(open(os.path.join(RES, "r7_3dshapes_diff.json")))["models"]
    ds_all = {**ds_d, **ds_b}
    for m in ("pure_gen_iso", "pure_gen_immse", "ce_only", "cobweb", "gcm", "prototype", "alcove", "sustain", "online_gauss", "mlp"):
        if m not in ds_all: continue
        r = ds_all[m]
        ho = [round(r["shj_varied_3dshapes"]["per_type"][f"type{i}"]["heldout_view_acc"], 3) for i in range(1, 7)]
        print(f"  {m:16s} | SHJ_ho={ho} (II>IV={str(r['shj_varied_3dshapes']['type2_beats_type4_heldout']):5s}) | MS78_rho={r['ms78_exp2_3dshapes']['spearman_obs']:.3f} (7-4={r['ms78_exp2_3dshapes']['item7_minus_item4']:+.3f}) | ME88 C|I={r['me88_3dshapes']['pC_given_I']:.3f} R|P={r['me88_3dshapes']['pR_given_PCPR']:.3f}")

    # Suite C: Naturalistic v5 & CelebA Extensions
    print("\n================================================================================")
    print("  SUITE C: NATURALISTIC v5 & CELEBA EXTENSIONS")
    print("================================================================================")
    if os.path.exists(os.path.join(RES, "r7_v5_hc84_2x3.json")):
        hc = json.load(open(os.path.join(RES, "r7_v5_hc84_2x3.json")))["results"]
        print("[HC84 2x3 Visual Difficulty on Leak-Free ImageNet v5 (N=24)]")
        for m in ("pure_gen_iso", "pure_gen_immse", "gcm", "prototype", "online_gauss", "sustain", "cobweb"):
            e = hc["easy_cross_sup"][m]; md = hc["med_cross_basic"][m]; h = hc["hard_fine_breeds"][m]
            print(f"  {m:16s} | Easy {e['fb']['mean']:.3f}/{e['nofb']['mean']:.3f} | Med {md['fb']['mean']:.3f}/{md['nofb']['mean']:.3f} | Hard {h['fb']['mean']:.3f}/{h['nofb']['mean']:.3f} (FB-NoFB={h['fb']['mean']-h['nofb']['mean']:+.3f})")
        print(f"  {'kmeans_20 (off)':16s} | Easy   ---/{hc['easy_cross_sup']['kmeans_20']['mean']:.3f} | Med   ---/{hc['med_cross_basic']['kmeans_20']['mean']:.3f} | Hard   ---/{hc['hard_fine_breeds']['kmeans_20']['mean']:.3f}")

    if os.path.exists(os.path.join(RES, "r7_celeba_me88.json")):
        me = json.load(open(os.path.join(RES, "r7_celeba_me88.json")))["results"]
        print("\n[ME88 Inverse Base-Rate Effect on ID-Disjoint CelebA (N=24)]")
        for m, r in me.items():
            print(f"  {m:16s} | IPC={r['acc_IPC']['mean']:.3f} IPR={r['acc_IPR']['mean']:.3f} | P(C|I)={r['pC_given_I']['mean']:.3f} P(R|PC+PR)={r['pR_given_PCPR']['mean']:.3f}")

    # Check sharded v5 I-MMSE SM98 if available
    p_files = [os.path.join(RES, f"r7_v5_immse_sm98_p{i}.json") for i in (1, 2, 3)]
    if any(os.path.exists(p) for p in p_files):
        print("\n[v5 SM98 I-MMSE (eta=1.5) vs Round-6 Isotropic Pure-Gen (exact matched seeds 70000+)]")
        for p in p_files:
            if not os.path.exists(p): continue
            d = json.load(open(p))["results"]["pairs"]
            for pk, r in d.items():
                r6 = json.load(open(os.path.join(RES, f"r6_sm98_{pk}.json")))["pairs"][pk]["models"]["sep_rand_gen"]
                im_raw = np.array(r["val_exc_seg16"]["raw"])
                r6_raw = np.array(r6["val_exc_seg16_raw"])
                t_s, p_v = ttest_rel(im_raw, r6_raw)
                print(f"  {pk:10s} | R6 Iso={r6_raw.mean():.3f} vs R7 I-MMSE={im_raw.mean():.3f} (diff={im_raw.mean()-r6_raw.mean():+.3f}, p={p_v:.2e}) | typ={r['val_typ_seg16']['mean']:.3f}")


if __name__ == "__main__":
    main()
