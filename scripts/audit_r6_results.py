"""Complete statistical & paired-test audit of all Round-6 v5 JSON results."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.stats import ttest_1samp, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def pt(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    t, p = ttest_rel(a, b)
    return float(d.mean()), float(t), float(p)


def main():
    b = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))
    hh = json.load(open(os.path.join(ROOT, "results", "r6_hr_hv_hc.json")))
    cel = json.load(open(os.path.join(ROOT, "results", "r6_celeba_all.json")))

    print("=== 1. SM98 ALL 6 PAIRS (v5, N=24, seeds 70000+) ===")
    pairs = ["car_boat", "car_dog", "boat_dog", "car_bird", "boat_bird", "dog_bird"]
    sm_data = {}
    for pk in pairs:
        p = os.path.join(ROOT, "results", f"r6_sm98_{pk}.json")
        if os.path.exists(p):
            sm_data[pk] = json.load(open(p))["pairs"][pk]

    for pk, pd in sm_data.items():
        print(f"\n--- Pair: {pk} ---")
        kde = pd["multi_t_kde_rcg_exact"]
        print(f"  Multi-t KDE t100..800 typ={[round(x,3) for x in kde['typ_mean']]} | exc={[round(x,3) for x in kde['exc_mean']]}")
        for m, md in pd["models"].items():
            t100_t, t100_e = md["per_t_fp32_neps32"]["typ_mean"][0], md["per_t_fp32_neps32"]["exc_mean"][0]
            t800_t, t800_e = md["per_t_fp32_neps32"]["typ_mean"][-1], md["per_t_fp32_neps32"]["exc_mean"][-1]
            bal100 = 0.5 * (t100_t + t100_e)
            kbal100 = 0.5 * (kde["typ_mean"][0] + kde["exc_mean"][0])
            pb = md["pixel_blur"]
            bt = [round(x["mean"], 3) for x in pb["typ"]]
            be = [round(x["mean"], 3) for x in pb["exc"]]
            dm = ""
            if "dynamic_modes_t200" in md:
                dm = f" | modes t200 exc={md['dynamic_modes_t200']['exc']['mean']:+.3f} t500 exc={md['dynamic_modes_t500']['exc']['mean']:+.3f}"
            print(
                f"  {m:16s} trn={md['trn_exc_curve'][0]:.3f}->{md['trn_exc_curve'][-1]:.3f} "
                f"val={md['val_exc_curve'][0]:.3f}(p={md['val_exc_seg1_vs50']['p']:.2g})->{md['val_exc_curve'][-1]:.3f} "
                f"typ={md['val_typ_curve'][-1]:.3f} | t100=({t100_t:.3f},{t100_e:.3f},bal={bal100:.3f} vs KDE {kbal100:.3f}) "
                f"t800=({t800_t:.3f},{t800_e:.3f}) | blur_typ={bt} blur_exc={be}{dm}"
            )
        # Paired tests: sep_rand_gen vs key baselines on unseen exc seg16 & studied exc seg16
        if "sep_rand_gen" in pd["models"]:
            srg_v = pd["models"]["sep_rand_gen"]["val_exc_seg16_raw"]
            srg_t = pd["models"]["sep_rand_gen"]["trn_exc_seg16_raw"]
            print("  Paired sep_rand_gen vs baselines (val_exc seg16):")
            for bm in ["gcm_c16", "rising_c_gcm", "alcove", "sustain", "online_gauss", "cobweb", "proto_c16", "mlp_1e3", "slow_mlp_1e4"]:
                bv = b["models"][bm]["sm98"][pk]["val_exc_seg16_raw"]
                d, t, p = pt(srg_v, bv)
                print(f"    vs {bm:12s}: {np.mean(srg_v):.3f} vs {np.mean(bv):.3f} (diff={d:+.3f}, t={t:+.2f}, p={p:.3g})")
            # Denoising MSE audit on car_boat / car_dog
            if pk in ("car_boat", "car_dog"):
                print("  Denoising MSE audit (mean over 6 seeds):")
                for m in ["sep_rand_gen", "shared_rand_gen", "shared_pre_gen", "sep_pre_gen", "shared_rand_hyb", "shared_rand_ce"]:
                    if m in pd["models"]:
                        da = pd["models"][m]["denoise_mse_mean6"]
                        print(f"    {m:16s} model={[round(x,3) for x in da['model_mse']]}")
                da0 = pd["models"]["sep_rand_gen"]["denoise_mse_mean6"]
                print(f"    {'linear_zt':16s} ref  ={[round(x,3) for x in da0['linear_zt_mse']]}")
                print(f"    {'class_mean':16s} ref  ={[round(x,3) for x in da0['class_mean_mse']]}")

    print("\n=== 2. HR77 / HV76 / HC84 (v5, N=24) ===")
    for m, d in hh["models"].items():
        hr, hv, hc = d["hr77"], d["hv76"], d["hc84"]
        print(
            f"{m:16s} | HR UC={hr['acc_uc']['mean']:.3f} Rec={hr['rec_auroc_uc_vs_1x']['mean']:.3f}"
            f"(ind={hr['rec_auroc_uc_indep_vs_1x']['mean']:.3f}, c={hr['rec_auroc_coarse500_700']['mean']:.3f}/f={hr['rec_auroc_fine100_300']['mean']:.3f}, p={hr['paired_coarse_vs_fine']['p']:.2g}) | "
            f"HV 3/6/9={hv['size3']['mean']:.3f}/{hv['size6']['mean']:.3f}/{hv['size9']['mean']:.3f} "
            f"d'={hv['dprime3']['mean']:.2f}/{hv['dprime6']['mean']:.2f}/{hv['dprime9']['mean']:.2f}(p={hv['paired_dprime_9_vs_3']['p']:.3g}) "
            f"Lo/Hi={hv['low']['mean']:.3f}/{hv['high']['mean']:.3f}(p={hv['paired_lo_vs_hi']['p']:.2g}) rates={[round(x,3) for x in hv['pred_rates_by_size369']]} | "
            f"HC FB={hc['fb']['mean']:.3f} NoFB={hc['nofb']['mean']:.3f}(deg={hc['n_deg']}, >p95={hc['frac_gt_p95']:.2f}, lstd={hc['logit_std_mean']:.2f})"
        )
    # Paired HC84 NoFB tests: sep_rand_gen vs all baselines
    srg_hc = hh["models"]["sep_rand_gen"]["hc84"]["nofb"]["raw"]
    print("  Paired HC84 No-FB (sep_rand_gen .729 vs baselines):")
    for bm in ["cobweb", "gcm_c16", "proto_c16", "sustain", "online_gauss"]:
        bv = b["models"][bm]["hc84"]["nofb"]["raw"]
        d, t, p = pt(srg_hc, bv)
        print(f"    vs {bm:16s}: {np.mean(srg_hc):.3f} vs {np.mean(bv):.3f} (diff={d:+.3f}, t={t:+.2f}, p={p:.3g})")
    for ck in ["kmeans_20", "kmeans_1", "online_soft_proto"]:
        bv = b["hc84_clustering_controls"][ck]["raw"]
        d, t, p = pt(srg_hc, bv)
        print(f"    vs {ck:16s}: {np.mean(srg_hc):.3f} vs {np.mean(bv):.3f} (diff={d:+.3f}, t={t:+.2f}, p={p:.3g})")

    print("\n=== 3. CELEBA GB88 / MS78 / CF82 / SHJ (ID-disjoint, N=24 / SHJ N=16) ===")
    print(f"  Normative 25% Bayes : {[round(x,3) for x in cel['gb88_reference']['normative_25_marginal']]}")
    print(f"  Equal-Prior Ideal   : {[round(x,3) for x in cel['gb88_reference']['equal_prior_ideal_marginal']]}")
    for m, d in cel["models"].items():
        gbl = d["gb88"]["marginal_lik_only"]
        gbp = d["gb88"]["marginal_with_prior"]
        mso = d["ms78_exp2"]["original_5A4B"]
        msb = d["ms78_exp2"]["balanced_5A5B"]
        cf = d["cf82"]
        shj = d["shj"]["varied_faces"]
        shjc = d["shj"]["canonical_8faces"]
        print(
            f"{m:16s} | GB Lik={[round(x,3) for x in gbl['mean']]}(S1-S4={gbl['spread_s1_minus_s4']:.3f}, p={gbl['paired_s1_vs_s4']['p']:.2g}) "
            f"+Pri={[round(x,3) for x in gbp['mean']]} | MS E1={d['ms78_exp1']['spearman_human']:.3f} E2o={mso['spearman_human']:.3f} E2b={msb['spearman_human']:.3f} "
            f"rng={[round(x,2) for x in msb['p_range']]} 7v4=({msb['item7']['mean']:.3f},{msb['item4']['mean']:.3f},p={msb['paired_7_vs_4']['p']:.2g}) | "
            f"CF E1={cf['exp1_correlated']['prop_consistent']['mean']:.3f}/{cf['exp1_uncorrelated']['prop_consistent']['mean']:.3f}(p={cf['exp1_corr_vs_uncorr']['p']:.2g}) "
            f"E4={cf['exp4']['new_corr_pT']['mean']:.3f}/{cf['exp4']['new_inc_pT']['mean']:.3f}(p={cf['exp4']['paired']['p']:.2g}) | "
            f"SHJ Var={shj['shj_type1']['mean']:.2f}/{shj['shj_type2']['mean']:.2f}/{shj['shj_type4']['mean']:.2f}/{shj['shj_type6']['mean']:.2f} "
            f"Can8={shjc['shj_type1']['mean']:.2f}/{shjc['shj_type2']['mean']:.2f}"
        )


if __name__ == "__main__":
    main()
