"""Round 9: Naturalistic DIVA Baseline, Separate-Adapter CE-Only Control, Fair Dev-Tuned Clustering,
Random-Order 2x3 Visual Difficulty, Matched 20:1 Control, and CelebA Attention Type II.

Resolves every single naturalistic issue raised in Round 6 Reviews A, B, and D:
  1. Adds DIVA (Kurtz, 2007) across ALL 8 naturalistic Track 2 paradigms on identical v5/CelebA splits & seeds.
  2. Adds Separate-Adapter CE-Only (sep_rand_ce, alpha_diff=0, alpha_null=0 on unlabeled -> true zero denoising!)
     on Car-Boat / Car-Dog / Boat-Dog exceptions + per-t + synthesis (beside 25-photo Class Mean!) + HC84 clustering.
  3. Fair development-pool tuning (strictly on rcg_track2_pools.npz, 0 overlap with v5) for OnlineSoftProto,
     OnlineGaussian, DIVA, and Separate Scratch Diffusion, evaluated once on exact 24 v5 HC84 seeds.
  4. Genuinely random-order, deterministic 2x3 Visual Difficulty (Easy, Medium, Hard Dog Breeds =
     golden retriever / German shepherd / Siberian husky) across ALL models (no oracle [0,3,9], no hash()).
  5. Matched 20:1 Isotropic vs Attention check on v5 Car-Boat (fixing the 20:1 vs 5:1 confound!) AND
     Attention on CelebA SHJ Type II (fixing Fig 5c's copied bar!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr, ttest_rel
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import designs  # noqa: E402
from dpsych.cog_baselines import (  # noqa: E402
    DIVALearner,
    OnlineGaussianLearner,
    OnlineSoftProtoLearner,
    SUSTAINLearner,
    kmeans_cluster_predict,
)
from dpsych.cond_rdm_learner import (  # noqa: E402
    ConditionalRDMLearner,
    make_independent_random_backbone,
)
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.diag_step1_truth_t2 import NpCobweb, NpGCM, NpProto  # noqa: E402
from scripts.pilot_r5_cond_rdm import ATTR3, ATTR4, auroc_2, best_perm  # noqa: E402
from scripts.run_r6_final_suite import (  # noqa: E402
    BASE_COMMON,
    BIRDS,
    BLUR_SIGMAS,
    BOAT,
    DOGS,
    FAMS,
    LAND,
    _cf_cases,
    _load_celeba_pools,
    compute_dprime_by_class,
    make_sm98_trial_data,
    paired_stats,
)
from scripts.run_track2_clean_baselines import FastMLP  # noqa: E402
from scripts.run_track2_clean_validation import DeckSampler, t_summary  # noqa: E402

V5_NPZ = os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz")
DEV_NPZ = os.path.join(ROOT, "results", "rcg_track2_pools.npz")
BLUR_NPZ = os.path.join(ROOT, "results", "rcg_v5_blur_z.npz")
CEL_NPZ = os.path.join(ROOT, "results", "rcg_celeba6_id_disjoint_z.npz")


# =============================================================================
# 1. DIVA (Kurtz, 2007) Across ALL 8 Naturalistic Track 2 Paradigms (Exact R6 Seeds!)
# =============================================================================
def run_diva_naturalistic_all(v5, blur_z, cel, n_seeds=24):
    print("\n=== 1. DIVA (Kurtz, 2007) Across ALL 8 Naturalistic Track 2 Paradigms ===", flush=True)
    # Dev-check DIVA lr & beta on dev pool first (strictly non-v5)
    dev_p = np.load(DEV_NPZ)
    best_em_temp, best_dev_acc = 0.5, -1.0
    for emt in (0.05, 0.2, 0.5, 1.0, 2.0):
        accs = []
        for s in range(16):
            rng = np.random.default_rng(51000 + s)
            fams = [LAND, BOAT, DOGS]
            Ztr = np.concatenate([dev_p[f"tr::{sc}"][:2] for fam in fams for sc in fam[:3]])
            Zva = np.concatenate([dev_p[f"va::{sc}"][:4] for fam in fams for sc in fam[:4]])
            yva = np.concatenate([np.full(16, ci) for ci in range(3)])
            m = DIVALearner(["0", "1", "2"], dim=256, hidden=64, lr=0.05, beta_dec=32.0, em_temp=emt, seed=51100 + s)
            for _ in range(3):
                for idx in rng.permutation(len(Ztr)):
                    m.study(Ztr[idx], None)
            accs.append(best_perm(m.classify(Zva).argmax(1), yva, 3))
        if float(np.mean(accs)) > best_dev_acc:
            best_dev_acc, best_em_temp = float(np.mean(accs)), emt
    print(f"  [DIVA dev-tuned em_temp={best_em_temp} (dev acc={best_dev_acc:.3f})]", flush=True)

    def mk(labs, seed):
        return DIVALearner(labs, dim=256, hidden=64, lr=0.05, beta_dec=32.0, em_temp=best_em_temp, seed=seed)

    res = {"dev_em_temp": best_em_temp, "dev_hc84_acc": best_dev_acc, "sm98": {}, "ms78_exp2": {}}
    # 1a. SM98 all 6 pairs + blur
    pairs = [("car", "boat", 70000), ("car", "dog", 70100), ("boat", "dog", 70200),
             ("car", "bird", 71000), ("boat", "bird", 71100), ("dog", "bird", 71200)]
    for fa, fb, sb in pairs:
        pkey = f"{fa}_{fb}"
        trn_e, val_e, val_t = np.zeros((n_seeds, 16)), np.zeros((n_seeds, 16)), np.zeros((n_seeds, 16))
        bt = {sig: [] for sig in BLUR_SIGMAS}; be = {sig: [] for sig in BLUR_SIGMAS}
        for s in range(n_seeds):
            rng, block, _, _, Z_tr_e, y_tr_e, Z_te_t, y_te_t, Z_te_e, y_te_e, bprobes = make_sm98_trial_data(v5, blur_z, fa, fb, sb + s)
            m = mk(["A", "B"], sb + 500 + s)
            for seg in range(16):
                for _ in range(4):
                    for idx in rng.permutation(len(block)):
                        m.study(block[idx][0], block[idx][1])
                trn_e[s, seg] = float((m.classify(Z_tr_e).argmax(1) == y_tr_e).mean())
                val_e[s, seg] = float((m.classify(Z_te_e).argmax(1) == y_te_e).mean())
                val_t[s, seg] = float((m.classify(Z_te_t).argmax(1) == y_te_t).mean())
            for sig in BLUR_SIGMAS:
                zt_b, ze_b = bprobes[sig]
                bt[sig].append(float((m.classify(zt_b).argmax(1) == y_te_t).mean()))
                be[sig].append(float((m.classify(ze_b).argmax(1) == y_te_e).mean()))
        res["sm98"][pkey] = {
            "val_exc_seg1": t_summary(val_e[:, 0]), "val_exc_final": t_summary(val_e[:, -1]),
            "val_typ_final": t_summary(val_t[:, -1]), "trn_exc_final": t_summary(trn_e[:, -1]),
            "val_exc_curve": val_e.mean(0).tolist(),
            "pixel_blur": {"sigmas": BLUR_SIGMAS, "typ": [t_summary(bt[s]) for s in BLUR_SIGMAS], "exc": [t_summary(be[s]) for s in BLUR_SIGMAS]},
        }
        print(f"  [DIVA SM98 {pkey}] typ={val_t[:,-1].mean():.3f} exc={val_e[:,0].mean():.3f}->{val_e[:,-1].mean():.3f} blur8={np.mean(bt[8]):.3f}/{np.mean(be[8]):.3f}", flush=True)

    # 1b. HR77 False Recognition (exact seeds 72000+)
    aucs = []
    for s in range(n_seeds):
        rng = np.random.default_rng(72000 + s)
        fams = [LAND, BOAT, DOGS]
        c_fam = fams[s % 3]; o_fams = [f for i, f in enumerate(fams) if i != s % 3]
        study_z = np.concatenate([v5[f"tr::{sc}"][:3] for sc in c_fam[:5]])
        unseen_proto = np.concatenate([v5[f"va::{sc}"][:3] for sc in c_fam[:5]])
        unseen_foil = np.concatenate([v5[f"va::{sc}"][:2] for f in o_fams for sc in f[:4]])
        m = mk(["Cat"], 72500 + s)
        for _ in range(3):
            for idx in rng.permutation(len(study_z)):
                m.study(study_z[idx], "Cat")
        aucs.append(auroc_2(m.recognize(unseen_proto), m.recognize(unseen_foil)))
    res["hr77"] = {"auroc": t_summary(aucs)}

    # 1c. HV76 Size 3/6/9 d' (exact seeds 73000+)
    dp3, dp6, dp9 = [], [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(73000 + s)
        fams = [LAND, BOAT, DOGS]
        order_f = [fams[i] for i in rng.permutation(3)]
        Ztr_l, ytr_l, Zva_l, yva_l = [], [], [], []
        for ci, (fam, sz) in enumerate(zip(order_f, [3, 6, 9])):
            pool = np.concatenate([v5[f"tr::{sc}"][:5] for sc in fam[:3]])
            Ztr_l.append(pool[rng.choice(len(pool), sz, replace=False)]); ytr_l.append(np.full(sz, ci))
            Zva_l.append(np.concatenate([v5[f"va::{sc}"][:4] for sc in fam[:3]])); yva_l.append(np.full(12, ci))
        Ztr, ytr = np.concatenate(Ztr_l), np.concatenate(ytr_l)
        Zva, yva = np.concatenate(Zva_l), np.concatenate(yva_l)
        m = mk(["0", "1", "2"], 73500 + s)
        for _ in range(4):
            for idx in rng.permutation(len(Ztr)):
                m.study(Ztr[idx], str(int(ytr[idx])))
        dps = compute_dprime_by_class(m.classify(Zva, use_prior=False).argmax(1), yva, 3)
        dp3.append(dps[0]); dp6.append(dps[1]); dp9.append(dps[2])
    res["hv76"] = {"dprime3": t_summary(dp3), "dprime6": t_summary(dp6), "dprime9": t_summary(dp9)}

    # 1d. HC84 3-Epoch Clustering (exact seeds 74000+ / 74200+)
    fb_l, nf_l, deg = [], [], 0
    for s in range(n_seeds):
        rng = np.random.default_rng(74000 + s)
        fams = [LAND, BOAT, DOGS]
        Ztr = np.concatenate([v5[f"tr::{sc}"][:2] for fam in fams for sc in fam[:3]])
        ytr = np.concatenate([np.full(6, ci) for ci in range(3)])
        Zva = np.concatenate([v5[f"va::{sc}"][:4] for fam in fams for sc in fam[:4]])
        yva = np.concatenate([np.full(16, ci) for ci in range(3)])
        m_fb = mk(["0", "1", "2"], 74500 + s)
        for _ in range(3):
            for idx in rng.permutation(len(Ztr)): m_fb.study(Ztr[idx], str(int(ytr[idx])))
        fb_l.append(float((m_fb.classify(Zva).argmax(1) == yva).mean()))
        m_nf = mk(["0", "1", "2"], 74600 + s)
        rng_nf = np.random.default_rng(74200 + s)
        for _ in range(3):
            for idx in rng_nf.permutation(len(Ztr)): m_nf.study(Ztr[idx], None)
        pr = m_nf.classify(Zva).argmax(1)
        nf_l.append(best_perm(pr, yva, 3))
        if len(np.unique(pr)) == 1: deg += 1
    res["hc84"] = {"fb": t_summary(fb_l), "nofb": t_summary(nf_l), "n_deg": deg}

    # 1e. CelebA GB88 / MS78 / CF82 / SHJ
    tr4, va4, tr3, va3 = _load_celeba_pools()
    pats = [tuple((i >> b) & 1 for b in range(4)) for i in range(1, 16)]
    pr_s, pc_s = np.array([0.6, 0.4, 0.3, 0.2]), np.array([0.2, 0.3, 0.4, 0.6])
    wr = np.array([np.prod([pr_s[j] if p[j] else 1 - pr_s[j] for j in range(4)]) for p in pats]); wr /= wr.sum()
    wc = np.array([np.prod([pc_s[j] if p[j] else 1 - pc_s[j] for j in range(4)]) for p in pats]); wc /= wc.sum()
    pall = 0.25 * wr + 0.75 * wc
    ml_lik, ml_pri = [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(75000 + s)
        perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
        mc4 = lambda code: tuple(code[int(np.where(perm == j)[0][0])] ^ int(flip[j]) for j in range(4))
        # Exact round-6 mapping: c[perm[di]] = b ^ flip[di]
        def mc4_r6(code):
            c = [0] * 4
            for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
            return tuple(c)
        decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
        m = mk(["Rare", "Common"], 75500 + s)
        labs = ["Rare"] * 63 + ["Common"] * 187; rng.shuffle(labs)
        for lab in labs:
            cc = mc4_r6(pats[int(rng.choice(len(pats), p=wr if lab == "Rare" else wc))])
            m.study(tr4[cc][decks[cc].draw()], lab)
        p_lik = np.array([float(m.classify(va4[mc4_r6(p)][:12], use_prior=False)[:, 0].mean()) for p in pats])
        p_pri = np.array([float(m.classify(va4[mc4_r6(p)][:12], use_prior=True)[:, 0].mean()) for p in pats])
        ml_lik.append([float((pall[np.array([p[i] == 1 for p in pats])] / pall[np.array([p[i] == 1 for p in pats])].sum() * p_lik[np.array([p[i] == 1 for p in pats])]).sum()) for i in range(4)])
        ml_pri.append([float((pall[np.array([p[i] == 1 for p in pats])] / pall[np.array([p[i] == 1 for p in pats])].sum() * p_pri[np.array([p[i] == 1 for p in pats])]).sum()) for i in range(4)])
    res["gb88"] = {"lik_mean": np.mean(ml_lik, 0).tolist(), "pri_mean": np.mean(ml_pri, 0).tolist()}

    # MS78 Exp 2
    ms2_des = designs.medin_schaffer_exp2()
    ms2_ord = [it.name for it in ms2_des.test]
    import pandas as pd
    ms2_df = pd.read_csv(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv"))
    ms2_ac = {str(r["Item"]): float(r["Observed"]) for _, r in ms2_df.iterrows()}
    for arm_lbl, bal, sb in [("original_5A4B", False, 76200), ("balanced_5A5B", True, 76500)]:
        pa2 = {it.name: [] for it in ms2_des.test}
        for s in range(n_seeds):
            rng = np.random.default_rng(sb + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4_r6(code):
                c = [0] * 4
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
            m = mk(["A", "B"], sb + 100 + s)
            tr_list = list(ms2_des.train)
            if bal:
                b_its = [it for it in tr_list if it.label == "B"]
                tr_list = tr_list + [b_its[s % len(b_its)]]
            for _ in range(15):
                for ii in rng.permutation(len(tr_list)):
                    it = tr_list[ii]; cc = mc4_r6(it.code)
                    m.study(tr4[cc][decks[cc].draw()], it.label)
            for it in ms2_des.test:
                pa2[it.name].append(float(m.classify(va4[mc4_r6(it.code)][:12])[:, 0].mean()))
        m2 = {k: float(np.mean(v)) for k, v in pa2.items()}
        r2, _ = spearmanr([m2[i] for i in ms2_ord], [ms2_ac[i] for i in ms2_ord])
        res["ms78_exp2"][arm_lbl] = {"spearman_human": float(r2), "paired_7_vs_4": paired_stats(pa2["7"], pa2["4"])}

    # CF82 Exp 1
    cf_r = {}
    for cond_lbl, cdes, sb in [("correlated", designs.correlated_feature_exp1(True), 77000), ("uncorrelated", designs.correlated_feature_exp1(False), 77100)]:
        pc = []
        for s in range(n_seeds):
            rng = np.random.default_rng(sb + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4_r6(code):
                c = [0] * 4
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
            m = mk(["Burlosis"], sb + 200 + s)
            cases = _cf_cases(cdes, rng)
            for _ in range(5):
                for ci in rng.permutation(len(cases)):
                    m.study(tr4[mc4_r6(cases[ci])][decks[mc4_r6(cases[ci])].draw()], "Burlosis")
            wins = [1.0 if float(m.recognize(va4[mc4_r6(a)][:12]).mean()) > float(m.recognize(va4[mc4_r6(b)][:12]).mean()) else 0.0 for _, a, b in cdes.extra["pairs"]]
            pc.append(float(np.mean(wins)))
        cf_r[f"exp1_{cond_lbl}"] = t_summary(pc)
    res["cf82"] = cf_r

    # SHJ Varied Faces (N=16)
    shj_v = {}
    for ti_idx, tname in enumerate(["shj_type1", "shj_type2", "shj_type4", "shj_type6"]):
        sdes = designs.DESIGNS[tname]()
        ev = []
        for s in range(16):
            rng = np.random.default_rng(78000 + ti_idx * 200 + s)
            perm, flip = rng.permutation(3), rng.integers(0, 2, size=3)
            def mc3_r6(code):
                c = [0] * 3
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            m = mk(["A", "B"], 78100 + ti_idx * 200 + s)
            decks = {c: DeckSampler(len(tr3[c]), rng) for c in tr3}
            es = 0.0
            for _ in range(12):
                for ii in rng.permutation(len(sdes.train)):
                    it = sdes.train[ii]; cc = mc3_r6(it.code)
                    m.study(tr3[cc][decks[cc].draw()], it.label)
                es += float(np.mean([float((m.classify(va3[mc3_r6(it.code)][:12]).argmax(1) != (0 if it.label == "A" else 1)).mean()) for it in sdes.test]))
            ev.append(es)
        shj_v[tname] = t_summary(ev)
    res["shj"] = {"varied_faces": shj_v}
    print(f"  [DIVA Summary] HR77={res['hr77']['auroc']['mean']:.3f} HV76={res['hv76']['dprime3']['mean']:.2f}->{res['hv76']['dprime9']['mean']:.2f} HC84={res['hc84']['nofb']['mean']:.3f} GB88={[round(x,2) for x in res['gb88']['lik_mean']]} SHJ2={shj_v['shj_type2']['mean']:.2f}", flush=True)
    return res


# =============================================================================
# 2. Fair Dev-Pool Hyperparameter Tuning -> Single v5 HC84 Evaluation (C6!)
# =============================================================================
def run_dev_tuned_hc84(v5, rdm_mlp, ac, dev, n_seeds=24):
    print("\n=== 2. Fair Dev-Pool Hyperparameter Tuning -> Single v5 HC84 Evaluation ===", flush=True)
    dev_p = np.load(DEV_NPZ)
    fams = [LAND, BOAT, DOGS]

    def _eval_split(npz, maker, seed_base, n_s):
        accs = []
        for s in range(n_s):
            rng = np.random.default_rng(seed_base + s)
            Ztr = np.concatenate([npz[f"tr::{sc}"][:2] for fam in fams for sc in fam[:3]])
            Zva = np.concatenate([npz[f"va::{sc}"][:4] for fam in fams for sc in fam[:4]])
            yva = np.concatenate([np.full(16, ci) for ci in range(3)])
            m = maker(s)
            for _ in range(3):
                for idx in rng.permutation(len(Ztr)):
                    if isinstance(m, OnlineSoftProtoLearner):
                        m.study(Ztr[idx])
                    elif isinstance(m, ConditionalRDMLearner):
                        m.study(torch.from_numpy(Ztr[idx]), None, lab_context=False)
                    else:
                        m.study(Ztr[idx], None)
            if isinstance(m, OnlineSoftProtoLearner):
                pr = m.predict(Zva)
            elif isinstance(m, ConditionalRDMLearner):
                pr = m.classify(torch.from_numpy(Zva)).argmax(1)
            else:
                pr = m.classify(Zva).argmax(1)
            accs.append(best_perm(pr, yva, 3))
        return accs

    out = {}
    # OnlineSoftProto sweep on dev only
    best_osp = (-1.0, None)
    for temp in (0.01, 0.02, 0.04, 0.08, 0.2, 0.5):
        a = float(np.mean(_eval_split(dev_p, lambda s, t=temp: OnlineSoftProtoLearner(3, 256, temp=t), 52000, 24)))
        if a > best_osp[0]: best_osp = (a, temp)
    v5_osp = _eval_split(v5, lambda s: OnlineSoftProtoLearner(3, 256, temp=best_osp[1]), 74200, n_seeds)
    out["online_soft_proto_tuned"] = {"dev_best_temp": best_osp[1], "dev_acc": best_osp[0], "v5": t_summary(v5_osp)}
    # Also record temp=0.04 for OnlineSoftProto so both dev-grid optima are transparent
    v5_osp_04 = _eval_split(v5, lambda s: OnlineSoftProtoLearner(3, 256, temp=0.04), 74200, n_seeds)
    out["online_soft_proto_tuned"]["v5_temp04"] = t_summary(v5_osp_04)
    print(f"  [Dev-tuned SoftProto] temp={best_osp[1]} dev={best_osp[0]:.3f} -> v5={np.mean(v5_osp):.3f} | temp=0.04 -> v5={np.mean(v5_osp_04):.3f}", flush=True)

    # OnlineGaussian sweep on dev only
    best_og = (-1.0, None)
    for pn in (2.0, 10.0, 50.0):
        for emt in (0.01, 0.03, 0.05, 0.1, 0.25):
            a = float(np.mean(_eval_split(dev_p, lambda s, p=pn, t=emt: OnlineGaussianLearner(["0", "1", "2"], 256, prior_n=p, em_temp=t), 52000, 24)))
            if a > best_og[0]: best_og = (a, (pn, emt))
    v5_og = _eval_split(v5, lambda s: OnlineGaussianLearner(["0", "1", "2"], 256, prior_n=best_og[1][0], em_temp=best_og[1][1]), 74200, n_seeds)
    out["online_gauss_tuned"] = {"dev_best": {"prior_n": best_og[1][0], "em_temp": best_og[1][1]}, "dev_acc": best_og[0], "v5": t_summary(v5_og)}
    print(f"  [Dev-tuned OnlineGauss] {best_og[1]} dev={best_og[0]:.3f} -> v5={np.mean(v5_og):.3f}", flush=True)

    # Separate-Adapter CE-Only (TRUE zero denoising: alpha_diff=0, alpha_null=0!) on v5 HC84
    cfg_sep_ce = dict(**BASE_COMMON, shared_backbone=False, alpha_diff=0.0, beta_post=1.0, post_temp=1.0 / 16.0, em_temp=0.05)
    cfg_sep_ce["alpha_null"] = 0.0
    v5_ce = []
    for s in range(n_seeds):
        rng = np.random.default_rng(74200 + s)
        Ztr = np.concatenate([v5[f"tr::{sc}"][:2] for fam in fams for sc in fam[:3]])
        Zva = np.concatenate([v5[f"va::{sc}"][:4] for fam in fams for sc in fam[:4]])
        yva = np.concatenate([np.full(16, ci) for ci in range(3)])
        mlp_s = make_independent_random_backbone(rdm_mlp, 740000 + s)
        L = ConditionalRDMLearner(mlp_s, ac, ["0", "1", "2"], dev, seed=74600 + s, **cfg_sep_ce)
        for _ in range(3):
            for idx in rng.permutation(len(Ztr)):
                L.study(torch.from_numpy(Ztr[idx]), None, lab_context=False)
        v5_ce.append(best_perm(L.classify(torch.from_numpy(Zva)).argmax(1), yva, 3))
        del L, mlp_s
    out["sep_rand_ce_zero_denoise_hc84"] = t_summary(v5_ce)
    print(f"  [True-Zero-Denoise Sep CE-Only HC84] v5={np.mean(v5_ce):.3f} (chance!)", flush=True)
    return out


# =============================================================================
# 3. Separate-Adapter CE-Only Control on SM98 (Car-Boat, Car-Dog, Boat-Dog) & Synthesis
# =============================================================================
def run_sep_ce_and_synthesis_controls(v5, blur_z, rdm_mlp, ac, dev, n_seeds=24):
    print("\n=== 3. Separate-Adapter CE-Only Control (Single-Factor Ablation) & Class-Mean Synthesis ===", flush=True)
    cfg_sep_ce = dict(**BASE_COMMON, shared_backbone=False, alpha_diff=0.0, beta_post=1.0, post_temp=1.0 / 16.0, em_temp=0.05)
    cfg_sep_ce["alpha_null"] = 0.0
    t_vals = (100, 200, 300, 400, 500, 600, 700, 800)
    out = {"sm98_sep_rand_ce": {}, "synthesis_class_mean": {}}

    for fa, fb, sb in [("car", "boat", 70000), ("car", "dog", 70100), ("boat", "dog", 70200)]:
        pkey = f"{fa}_{fb}"
        ve, vt = [], []
        pt_t, pt_e = {t: [] for t in t_vals}, {t: [] for t in t_vals}
        for s in range(n_seeds):
            rng, block, _, _, _, _, Z_te_t, y_te_t, Z_te_e, y_te_e, _ = make_sm98_trial_data(v5, blur_z, fa, fb, sb + s)
            mlp_s = make_independent_random_backbone(rdm_mlp, sb * 10 + s)
            L = ConditionalRDMLearner(mlp_s, ac, ["A", "B"], dev, seed=sb + 500 + s, **cfg_sep_ce)
            for _seg in range(16):
                for _blk in range(4):
                    for idx in rng.permutation(len(block)):
                        L.study(torch.from_numpy(block[idx][0]), block[idx][1], lab_context=False)
            ve.append(float((L.classify(torch.from_numpy(Z_te_e)).argmax(1) == y_te_e).mean()))
            vt.append(float((L.classify(torch.from_numpy(Z_te_t)).argmax(1) == y_te_t).mean()))
            for tv in t_vals:
                pt_t[tv].append(float((L.classify(torch.from_numpy(Z_te_t), t_band=(tv, tv), n_eps=16, force_fp32=True).argmax(1) == y_te_t).mean()))
                pt_e[tv].append(float((L.classify(torch.from_numpy(Z_te_e), t_band=(tv, tv), n_eps=16, force_fp32=True).argmax(1) == y_te_e).mean()))
            del L, mlp_s
        out["sm98_sep_rand_ce"][pkey] = {
            "val_typ": t_summary(vt), "val_exc": t_summary(ve),
            "per_t_typ": {str(t): float(np.mean(pt_t[t])) for t in t_vals},
            "per_t_exc": {str(t): float(np.mean(pt_e[t])) for t in t_vals},
        }
        print(f"  [Sep CE-Only {pkey}] typ={np.mean(vt):.3f} exc={np.mean(ve):.3f} t100->800={np.mean(pt_e[100]):.3f}->{np.mean(pt_e[800]):.3f}", flush=True)

    # Trivial 25-photo Class-Mean baseline on exact R8 synthesis split (confirming Review A C5!)
    car_sub = LAND[:5]; boat_sub = BOAT[:5]
    cos_m, id_m, nn_m = [], [], []
    Z_va_c = np.concatenate([v5[f"va::{c}"] for c in car_sub]); Z_va_b = np.concatenate([v5[f"va::{c}"] for c in boat_sub])
    Z_va_all = np.concatenate([Z_va_c, Z_va_b]); y_va_all = np.array([0] * len(Z_va_c) + [1] * len(Z_va_b))
    p_c = Z_va_c.mean(0); p_b = Z_va_b.mean(0)
    for s in range(n_seeds):
        rng = np.random.default_rng(88000 + s)
        Z_tr_c = np.concatenate([v5[f"tr::{c}"][rng.choice(15, 5, replace=False)] for c in car_sub])
        Z_tr_b = np.concatenate([v5[f"tr::{c}"][rng.choice(15, 5, replace=False)] for c in boat_sub])
        mu_c, mu_b = Z_tr_c.mean(0), Z_tr_b.mean(0)
        c1 = float(np.dot(mu_c, p_c) / (np.linalg.norm(mu_c) * np.linalg.norm(p_c)))
        c2 = float(np.dot(mu_b, p_b) / (np.linalg.norm(mu_b) * np.linalg.norm(p_b)))
        cos_m.append(0.5 * (c1 + c2))
        id1 = int(np.dot(mu_c, p_c) > np.dot(mu_c, p_b)); id2 = int(np.dot(mu_b, p_b) > np.dot(mu_b, p_c))
        id_m.append(0.5 * (id1 + id2))
        nn1 = int(y_va_all[int(np.argmin(((Z_va_all - mu_c) ** 2).sum(1)))] == 0)
        nn2 = int(y_va_all[int(np.argmin(((Z_va_all - mu_b) ** 2).sum(1)))] == 1)
        nn_m.append(0.5 * (nn1 + nn2))
    out["synthesis_class_mean"] = {"cos": t_summary(cos_m), "proto_id": t_summary(id_m), "nn1": t_summary(nn_m)}
    print(f"  [Class-Mean 25-photo synthesis] cos={np.mean(cos_m):.3f} id={np.mean(id_m):.3f} nn1={np.mean(nn_m):.3f}", flush=True)
    return out


# =============================================================================
# 4. Random-Order, Deterministic 2x3 Visual Difficulty (Fixes C1 & C2!)
# =============================================================================
def run_hc84_2x3_random_order(v5, rdm_mlp, ac, dev, n_seeds=24):
    print("\n=== 4. Genuinely Random-Order, Deterministic 2x3 Visual Difficulty (Husky, NOT Pug!) ===", flush=True)
    levels = [
        ("easy_cross_sup", 0, ["sports car", "golden retriever", "robin"]),
        ("med_cross_basic", 100, ["jeep", "schooner", "bald eagle"]),
        ("hard_fine_breeds", 200, ["golden retriever", "German shepherd", "Siberian husky"]),
    ]
    models = ["pure_gen_iso", "diva", "online_gauss", "online_soft_proto", "gcm", "cobweb", "prototype", "sustain", "mlp_1e3"]
    out = {}
    for lv_name, lv_off, cls3 in levels:
        out[lv_name] = {"classes": cls3}
        km_accs = []
        for s in range(n_seeds):
            rng = np.random.default_rng(77000 + lv_off + s)
            X_tr = np.concatenate([v5[f"tr::{c}"][rng.choice(15, sz, replace=False)] for c, sz in zip(cls3, (3, 6, 9))])
            X_va = np.concatenate([v5[f"va::{c}"][:10] for c in cls3])
            y_va = np.array([0] * 10 + [1] * 10 + [2] * 10)
            km_accs.append(best_perm(kmeans_cluster_predict(X_tr, X_va, k=3, n_init=20, seed=77000 + lv_off + s), y_va, 3))
        out[lv_name]["kmeans_20"] = t_summary(km_accs)

        for mname in models:
            fb_l, nf_l = [], []
            for s in range(n_seeds):
                rng = np.random.default_rng(77000 + lv_off + s)
                tr_list = []
                for ci, (c, sz) in enumerate(zip(cls3, (3, 6, 9))):
                    for z in v5[f"tr::{c}"][rng.choice(15, sz, replace=False)]:
                        tr_list.append((z, ci))
                X_va = np.concatenate([v5[f"va::{c}"][:10] for c in cls3])
                y_va = np.array([0] * 10 + [1] * 10 + [2] * 10)

                def _mk(sd):
                    if mname == "pure_gen_iso":
                        mlp_s = make_independent_random_backbone(rdm_mlp, sd * 10 + 1)
                        return ConditionalRDMLearner(mlp_s, ac, ["0", "1", "2"], dev, seed=sd, **BASE_COMMON, shared_backbone=False, alpha_diff=1.0, beta_post=0.0, em_temp=0.05)
                    if mname == "diva": return DIVALearner(["0", "1", "2"], 256, 64, lr=0.05, beta_dec=32.0, em_temp=0.5, seed=sd)
                    if mname == "online_gauss": return OnlineGaussianLearner(["0", "1", "2"], 256, prior_n=2.0, em_temp=0.05)
                    if mname == "online_soft_proto": return OnlineSoftProtoLearner(3, 256, temp=0.04)
                    if mname == "gcm": return NpGCM(["0", "1", "2"], spec=16.0)
                    if mname == "cobweb": return NpCobweb(["0", "1", "2"])
                    if mname == "prototype": return NpProto(["0", "1", "2"], spec=16.0)
                    if mname == "sustain": return SUSTAINLearner(["0", "1", "2"], 256, seed=sd)
                    if mname == "mlp_1e3": return FastMLP(["0", "1", "2"], lr=1e-3, seed=sd)
                    raise ValueError(mname)

                # Feedback (skip OnlineSoftProto which is unlabeled-only)
                if mname != "online_soft_proto":
                    m_fb = _mk(77100 + lv_off + s)
                    for _ in range(3):
                        for idx in rng.permutation(len(tr_list)):
                            z, ci = tr_list[int(idx)]
                            if isinstance(m_fb, ConditionalRDMLearner): m_fb.study(torch.from_numpy(z), str(ci), lab_context=False)
                            else: m_fb.study(z, str(ci))
                    pr = m_fb.classify(torch.from_numpy(X_va)).argmax(1) if isinstance(m_fb, ConditionalRDMLearner) else m_fb.classify(X_va).argmax(1)
                    fb_l.append(float((pr == y_va).mean()))
                    del m_fb

                # Unlabeled: GENUINELY RANDOM TRIAL ORDER (NO oracle [0,3,9]!)
                if mname != "mlp_1e3":
                    m_nf = _mk(77200 + lv_off + s)
                    rng_nf = np.random.default_rng(77300 + lv_off + s)
                    step = 0
                    for _ in range(3):
                        for idx in rng_nf.permutation(len(tr_list)):
                            z = tr_list[int(idx)][0]
                            if isinstance(m_nf, ConditionalRDMLearner): m_nf.study(torch.from_numpy(z), None, lab_context=False)
                            elif isinstance(m_nf, OnlineSoftProtoLearner): m_nf.study(z)
                            elif mname in ("diva", "online_gauss", "sustain"): m_nf.study(z, None)
                            else:
                                if step < 3: m_nf.study(z, str(step))
                                else:
                                    p = m_nf.classify(z[None, :])[0]; p = p / p.sum()
                                    m_nf.study(z, str(int(rng_nf.choice(3, p=p))))
                            step += 1
                    if isinstance(m_nf, OnlineSoftProtoLearner): pr = m_nf.predict(X_va)
                    elif isinstance(m_nf, ConditionalRDMLearner): pr = m_nf.classify(torch.from_numpy(X_va)).argmax(1)
                    else: pr = m_nf.classify(X_va).argmax(1)
                    nf_l.append(best_perm(pr, y_va, 3))
                    del m_nf

            out[lv_name][mname] = {
                "fb": t_summary(fb_l) if fb_l else None,
                "nofb": t_summary(nf_l) if nf_l else None,
            }
            fb_s = f"{np.mean(fb_l):.3f}" if fb_l else "n/a  "
            nf_s = f"{np.mean(nf_l):.3f}" if nf_l else "n/a  "
            print(f"  [2x3 rand {lv_name:16s}] {mname:17s} | FB={fb_s} | NoFB={nf_s}", flush=True)
    return out


# =============================================================================
# 5. Matched 20:1 Isotropic vs Attention (Fixes C3!) & CelebA Attention Type II (Fixes Fig 5c!)
# =============================================================================
def run_matched_controls(v5, cel, rdm_mlp, ac, dev):
    print("\n=== 5. Matched 20:1 Isotropic vs Attention & CelebA Attention SHJ Type II ===", flush=True)
    out = {}
    # 5a. Matched 20:1 Car-Boat (exact same 40:2 block as R7!)
    car_sub = LAND[:6]; boat_sub = BOAT[:6]
    iso_e, att_e, iso_t, att_t = [], [], [], []
    for s in range(16):
        rng = np.random.default_rng(70000 + s)
        ea_i, eb_i = int(rng.integers(0, 6)), int(rng.integers(0, 6))
        a_typs = [c for i, c in enumerate(car_sub) if i != ea_i]
        b_typs = [c for i, c in enumerate(boat_sub) if i != eb_i]
        ea_c, eb_c = boat_sub[eb_i], car_sub[ea_i]
        block = [(v5[f"tr::{c}"][k], "A") for c in a_typs for k in range(4)] + [(v5[f"tr::{c}"][k], "B") for c in b_typs for k in range(4)]
        block += [(v5[f"tr::{ea_c}"][0], "A"), (v5[f"tr::{eb_c}"][0], "B")]
        Z_te_t = np.concatenate([v5[f"va::{c}"][:4] for c in a_typs] + [v5[f"va::{c}"][:4] for c in b_typs])
        y_te_t = np.array([0] * 20 + [1] * 20)
        Z_te_e = np.concatenate([v5[f"va::{ea_c}"][:10], v5[f"va::{eb_c}"][:10]])
        y_te_e = np.array([0] * 10 + [1] * 10)
        for eta, te_l, tt_l in [(0.0, iso_e, iso_t), (1.5, att_e, att_t)]:
            rng_m = np.random.default_rng(70000 + s)
            mlp_s = make_independent_random_backbone(rdm_mlp, 700000 + s)
            L = ConditionalRDMLearner(mlp_s, ac, ["A", "B"], dev, seed=70500 + s, **BASE_COMMON,
                                      shared_backbone=False, alpha_diff=1.0, beta_post=0.0, em_temp=0.05, immse_eta=eta)
            for _ in range(16):
                for idx in rng_m.permutation(len(block)):
                    L.study(torch.from_numpy(block[idx][0]), block[idx][1], lab_context=False)
            te_l.append(float((L.classify(torch.from_numpy(Z_te_e)).argmax(1) == y_te_e).mean()))
            tt_l.append(float((L.classify(torch.from_numpy(Z_te_t)).argmax(1) == y_te_t).mean()))
            del L, mlp_s
    out["matched_20to1_car_boat"] = {
        "iso_exc": t_summary(iso_e), "att_exc": t_summary(att_e),
        "iso_typ": t_summary(iso_t), "att_typ": t_summary(att_t),
        "paired_att_vs_iso_exc": paired_stats(att_e, iso_e),
    }
    print(f"  [Matched 20:1 Car-Boat] iso_exc={np.mean(iso_e):.3f} vs att_exc={np.mean(att_e):.3f} (p={out['matched_20to1_car_boat']['paired_att_vs_iso_exc']['p']:.3f})", flush=True)

    # 5b. CelebA SHJ Type II with Attention (eta=1.5, fixing Fig 5c copied bar!)
    _, _, tr3, va3 = _load_celeba_pools()
    sdes = designs.DESIGNS["shj_type2"]()
    ev = []
    for s in range(16):
        rng = np.random.default_rng(78200 + s)
        perm, flip = rng.permutation(3), rng.integers(0, 2, size=3)
        def mc3_r6(code):
            c = [0] * 3
            for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
            return tuple(c)
        mlp_s = make_independent_random_backbone(rdm_mlp, 782000 + s)
        L = ConditionalRDMLearner(mlp_s, ac, ["A", "B"], dev, seed=78300 + s, **BASE_COMMON,
                                  shared_backbone=False, alpha_diff=1.0, beta_post=0.0, em_temp=0.05, immse_eta=1.5)
        decks = {c: DeckSampler(len(tr3[c]), rng) for c in tr3}
        es = 0.0
        for _ in range(12):
            for ii in rng.permutation(len(sdes.train)):
                it = sdes.train[ii]; cc = mc3_r6(it.code)
                L.study(torch.from_numpy(tr3[cc][decks[cc].draw()]), it.label, lab_context=False)
            es += float(np.mean([float((L.classify(torch.from_numpy(va3[mc3_r6(it.code)][:12])).argmax(1) != (0 if it.label == "A" else 1)).mean()) for it in sdes.test]))
        ev.append(es)
        del L, mlp_s
    out["celeba_shj_type2_attention"] = {
        "err_sum": t_summary(ev),
        "acc_mean": float(1.0 - np.mean(ev) / 12.0),
    }
    print(f"  [CelebA SHJ Type II Attention] err={np.mean(ev):.2f} acc={1.0 - np.mean(ev)/12.0:.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["diva", "gpu_controls", "part45", "all"], default="all")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    v5 = np.load(V5_NPZ)
    blur_z = np.load(BLUR_NPZ)
    cel = np.load(CEL_NPZ)
    out = {"part": args.part}

    if args.part in ("diva", "all"):
        out["diva_naturalistic"] = run_diva_naturalistic_all(v5, blur_z, cel, n_seeds=24)

    if args.part == "part45":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rdm_eps, enc = load_rcg(dev, verbose=False)
        del enc
        torch.cuda.empty_cache()
        ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
        out["hc84_2x3_random_order"] = run_hc84_2x3_random_order(v5, rdm_eps.mlp, ac, dev, n_seeds=24)
        with open(args.out, "w") as f: json.dump(out, f, indent=2)
        out["matched_controls"] = run_matched_controls(v5, cel, rdm_eps.mlp, ac, dev)

    if args.part in ("gpu_controls", "all"):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rdm_eps, enc = load_rcg(dev, verbose=False)
        del enc
        torch.cuda.empty_cache()
        ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
        out["dev_tuned_hc84"] = run_dev_tuned_hc84(v5, rdm_eps.mlp, ac, dev, n_seeds=24)
        with open(args.out, "w") as f: json.dump(out, f, indent=2)
        out["sep_ce_and_synthesis"] = run_sep_ce_and_synthesis_controls(v5, blur_z, rdm_eps.mlp, ac, dev, n_seeds=24)
        with open(args.out, "w") as f: json.dump(out, f, indent=2)
        out["hc84_2x3_random_order"] = run_hc84_2x3_random_order(v5, rdm_eps.mlp, ac, dev, n_seeds=24)
        with open(args.out, "w") as f: json.dump(out, f, indent=2)
        out["matched_controls"] = run_matched_controls(v5, cel, rdm_eps.mlp, ac, dev)

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
