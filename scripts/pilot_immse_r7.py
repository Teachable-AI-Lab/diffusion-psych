"""Fast Pilot: Verify I-MMSE Attentional Pure-Gen Diffusion on SHJ I-VI, ME88, SM98, Fan, PK70!

Strictly a development pilot (zero touch of ImageNet v5 confirmatory splits!).
Tests whether pure generative I-MMSE attention (beta=0, zero cross-entropy) unlocks:
  1. Classic human SHJ ordering: Type I > Type II > Type IV > Type VI!
  2. SM98 early-below-chance -> late-mastery + coarse-to-fine per-t reversal!
  3. Fan Effect monotonic retrieval margin (Fan 1 > Fan 2 > Fan 3) & Reder-Ross plausibility!
  4. Posner & Keele (1970) prototype resistance to forgetting under coarse-t trace diffusion!
  5. ME88 Inverse Base-Rate Effect!
"""
from __future__ import annotations

import json
import os
import time
import torch

from dpsych.classic_suite import (
    run_basic_level_murphy82,
    run_fan_effect,
    run_me88,
    run_ms78,
    run_posner_keele_1970,
    run_shj_all6,
    run_sm98_classic,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== PILOT I-MMSE DIFFUSION (device={dev}) ===", flush=True)
    t0 = time.time()
    out = {}

    # 1. Pilot SHJ I-VI across eta in {0, 2, 4, 6} and lr/k_steps (N=8 seeds fast pilot)
    out["shj_sweep"] = {}
    for eta in (0.0, 2.0, 4.0, 6.0):
        name = "pure_gen_iso" if eta == 0.0 else "pure_gen_immse"
        r = run_shj_all6(name, n_seeds=8, n_blocks=12, device=dev, immse_eta=eta, lr=3e-3, k_steps=2)
        accs = [round(r["per_type"][f"type{i}"]["acc_mean"], 3) for i in range(1, 7)]
        print(f"SHJ eta={eta:.1f} | accs I..VI = {accs} | rho={r['spearman_vs_human']:.3f} | II>IV={r['type2_beats_type4']} | 1>2>4>6={r['classic_order_1_2_4_6']}", flush=True)
        out["shj_sweep"][f"eta_{eta}"] = {
            "accs": accs, "rho": r["spearman_vs_human"], "r": r["pearson_vs_human"],
            "ii_gt_iv": r["type2_beats_type4"], "order": r["classic_order_1_2_4_6"],
        }

    # Also test immse_train_weight=True (does weighting training loss by I-MMSE accelerate SHJ Type II even more?)
    for eta in (3.0, 5.0):
        # Quick check via monkey-patched kw? PureGenDiffusionLearner accepts immse_train_weight via custom test
        from dpsych.classic_suite import _bits_to_pm1, load_human_csvs
        from dpsych.designs import shj
        from dpsych.immse_diffusion import PureGenDiffusionLearner
        import numpy as np
        from scipy.stats import spearmanr
        human = load_human_csvs()["shj_human_acc"]
        accs = []
        for t_idx in range(1, 7):
            des = shj(t_idx)
            a_s = []
            for s in range(8):
                rng = np.random.default_rng(10000 + t_idx * 100 + s)
                perm = rng.permutation(3); flips = rng.choice([-1.0, 1.0], size=3)
                m = PureGenDiffusionLearner(des.labels, dim=3, device=dev, immse_eta=eta, immse_train_weight=True,
                                            lr=3e-3, k_steps=2, seed=10000 + t_idx * 100 + s)
                b_acc = []
                for _blk in range(12):
                    cor = 0
                    for idx in rng.permutation(len(des.train)):
                        it = des.train[int(idx)]
                        x = _bits_to_pm1(it.code, perm, flips)
                        cor += int(des.labels[int(np.argmax(m.classify(x)[0]))] == it.label)
                        m.study(x, it.label)
                    b_acc.append(cor / len(des.train))
                a_s.append(float(np.mean(b_acc)))
            accs.append(round(float(np.mean(a_s)), 3))
        rho = float(spearmanr(accs, [human[f"type{i}"] for i in range(1, 7)]).statistic)
        print(f"SHJ train_wt eta={eta:.1f} | accs I..VI = {accs} | rho={rho:.3f} | II>IV={accs[1]>accs[3]}", flush=True)
        out["shj_sweep"][f"trainwt_eta_{eta}"] = {"accs": accs, "rho": rho, "ii_gt_iv": accs[1] > accs[3]}

    # 2. Quick pilot of SM98, MS78, ME88, Fan, Basic-Level, PK70 at eta=0 vs eta=4.0 (N=8)
    for tag, mname, kw in [
        ("iso", "pure_gen_iso", {"lr": 3e-3, "k_steps": 2}),
        ("immse_4", "pure_gen_immse", {"lr": 3e-3, "k_steps": 2, "immse_eta": 4.0}),
        ("alcove", "alcove", {}),
        ("cobweb", "cobweb", {}),
    ]:
        sm = run_sm98_classic(mname, n_seeds=8, n_segs=10, device=dev, **kw)
        ms = run_ms78(mname, n_seeds=8, device=dev, **kw)
        me = run_me88(mname, n_seeds=8, device=dev, **kw)
        fn = run_fan_effect(mname, n_seeds=8, device=dev, **kw)
        bl = run_basic_level_murphy82(mname, n_seeds=8, device=dev, **kw)
        pk = run_posner_keele_1970(mname, n_seeds=8, device=dev, **kw)
        print(f"\n[{tag}]", flush=True)
        print(f"  SM98: exc seg1={sm['exc_seg1_mean']:.3f} -> fin={sm['exc_final_mean']:.3f} | per_t100/800={sm.get('per_t',{}).get('100')}/{sm.get('per_t',{}).get('800')}", flush=True)
        print(f"  MS78: E1 rho={ms['exp1']['spearman_rating']:.3f} (10-6={ms['exp1']['item10_minus_item6']:+.3f}) | E2 rho={ms['exp2']['spearman_obs']:.3f} (7-4={ms['exp2']['item7_minus_item4']:+.3f})", flush=True)
        print(f"  ME88: P(C|I)={me['pC_given_I_pri']:.3f} P(R|PC+PR)={me['pR_given_PCPR_pri']:.3f} (lik: {me['pC_given_I_lik']:.3f}, {me['pR_given_PCPR_lik']:.3f})", flush=True)
        print(f"  FAN : mem_margin={ [round(x,3) for x in fn['mem_margin_fan123']] } mono={fn['fan_effect_monotonic_margin']} | cat_margin={ [round(x,3) for x in fn['cat_margin_fan123']] } rr={fn['reder_ross_cat_reversal_or_flatten']}", flush=True)
        print(f"  BASC: sup={bl['verify_sup']:.3f} bas={bl['verify_bas']:.3f} sub={bl['verify_sub']:.3f} | mode_bas_ari={bl.get('unsupervised_mode_basic_ari')}", flush=True)
        print(f"  PK70: imm(old={pk['imm_old']:.3f}, pro={pk['imm_proto']:.3f}) -> del(old={pk['del_old']:.3f}, pro={pk['del_proto']:.3f}) resists={pk['proto_resists_forgetting']}", flush=True)
        out[tag] = {"sm98": sm, "ms78": ms, "me88": me, "fan": fn, "basic": bl, "pk70": pk}

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "pilot_immse_r7.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDONE pilot_immse_r7 in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
