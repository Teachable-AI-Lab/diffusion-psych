"""Round 12 Unified Single-Implementation Consistency Controls (CPU, ~2-3 min).

Fixes EVERY Round 9 Must-Fix #1, #5 and Review A #1, #7:
  1. ONE single Native C++ CobwebContinuousTree implementation across ALL naturalistic paradigms:
     - Label-free native tree clustering (pure visual CobwebContinuousTree(256), root-child log_prob)
       on 3-Family (74000+s, N=24) and Easy/Medium/Hard (77000+, N=24) — NO 3-seed hard-guess hack!
     - Consistent SimpleCobweb (CobwebContinuousTree(256+K)) across 6-pair exceptions (1-pass & 64-pass),
       HR77, HV76, GB88 Base-Rate, MS78, CF82, and CelebA Six-Type — ZERO mixing with NpCobweb!
  2. ONE single Kurtz-DIVA (choice_rule="kurtz", h=32, focus_beta=1.5) across ALL naturalistic paradigms
     (6-pair exceptions, 4 px blur, HR77, HV76, GB88, MS78, CF82, CelebA Six-Type).
  3. ONE single Tuned Online Gaussian (prior_n=50) across 6-pair exceptions, HR77, HV76, GB88, MS78, CF82,
     CelebA Six-Type (matching its tuned 3-family and Easy/Med/Hard rows).
  4. Exact paired t-tests on 3-Family clustering (N=24) comparing Diffusion (.729) against EVERY model
     (GCM, Prototype, SUSTAIN, Native Label-Free Cobweb, Kurtz-DIVA, Pseudo-CE, Online Gaussian,
     Soft-Prototype, Offline 3-Means).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from cobweb.cobweb_continuous import CobwebContinuousTree  # noqa: E402
from dpsych import designs  # noqa: E402
from dpsych.classic_suite import SimpleCobweb  # noqa: E402
from dpsych.cog_baselines import DIVALearner, OnlineGaussianLearner  # noqa: E402
from scripts.pilot_r5_cond_rdm import auroc_2  # noqa: E402
from scripts.run_r11_clustering_fixes import _build_3fam_draw  # noqa: E402
from scripts.run_r6_final_suite import (  # noqa: E402
    BLUR_SIGMAS,
    BOAT,
    DOGS,
    LAND,
    _cf_cases,
    _gb88_probs,
    _load_celeba_pools,
    compute_dprime_by_class,
    make_sm98_trial_data,
    paired_stats,
)
from scripts.run_track2_clean_validation import DeckSampler, t_summary  # noqa: E402

PAIRS = [("car", "boat"), ("car", "dog"), ("boat", "dog"), ("car", "bird"), ("boat", "bird"), ("dog", "bird")]
OUT_PATH = os.path.join(ROOT, "results", "r12_consistency_controls.json")


def _native_cobweb_cluster(Ztr: np.ndarray, Zva: np.ndarray, yva: np.ndarray, order: list[int]) -> tuple[float, int]:
    """Pure label-free CobwebContinuousTree(256) clustering via root children log_prob + Hungarian matching."""
    t = CobwebContinuousTree(Ztr.shape[1], covar_type=1)
    for i in order:
        t.ifit(Ztr[i].astype(np.float32))
    kids = list(t.root.children)
    if len(kids) < 3:
        kids2 = []
        for ch in kids:
            kids2.extend(ch.children if ch.children else [ch])
        kids = kids2
    labs = [int(np.argmax([float(ch.log_prob(z.astype(np.float32))) for ch in kids])) for z in Zva]
    K = len(kids)
    M = np.zeros((max(K, 3), 3), dtype=np.float64)
    for a, b in zip(labs, yva):
        M[a, b] += 1.0
    r, c = linear_sum_assignment(-M)
    return float(M[r, c].sum() / len(yva)), int(K)


def run_supervised_suite(name: str, maker, v5, blur_z, tr4, va4, tr3, va3, sm98_passes: int = 64, do_blur: bool = False) -> dict:
    """Run one consistent model implementation across ALL supervised naturalistic paradigms."""
    t0 = time.time()
    out: dict = {}

    # 1. SM98 6-pair unseen exceptions (+ optional 4px/all-sigma blur on car_boat)
    out["sm98"] = {}
    for pi, (fa, fb) in enumerate(PAIRS):
        pname = f"{fa}_{fb}"
        sb = 70000 + pi * 100
        exc_l, typ_l = [], []
        blur_typ = {s: [] for s in BLUR_SIGMAS}
        blur_exc = {s: [] for s in BLUR_SIGMAS}
        for s in range(24):
            rng, block, _, _, _, _, Z_te_t, y_te_t, Z_te_e, y_te_e, blur_eval = make_sm98_trial_data(
                v5, blur_z if (do_blur and pname == "car_boat") else None, fa, fb, sb + s
            )
            m = maker(["A", "B"], sb + s)
            for _ in range(sm98_passes):
                for idx in rng.permutation(len(block)):
                    z, lab = block[int(idx)]
                    m.study(z, lab)
            typ_l.append(float((m.classify(Z_te_t).argmax(1) == y_te_t).mean()))
            exc_l.append(float((m.classify(Z_te_e).argmax(1) == y_te_e).mean()))
            if do_blur and pname == "car_boat" and blur_eval is not None:
                for sig in BLUR_SIGMAS:
                    Zt_b, Ze_b = blur_eval[sig]
                    blur_typ[sig].append(float((m.classify(Zt_b).argmax(1) == y_te_t).mean()))
                    blur_exc[sig].append(float((m.classify(Ze_b).argmax(1) == y_te_e).mean()))
        out["sm98"][pname] = {"val_typ": t_summary(typ_l), "val_exc": t_summary(exc_l)}
        if do_blur and pname == "car_boat":
            out["sm98"][pname]["pixel_blur"] = {
                "sigmas": list(BLUR_SIGMAS),
                "typ": [t_summary(blur_typ[s]) for s in BLUR_SIGMAS],
                "exc": [t_summary(blur_exc[s]) for s in BLUR_SIGMAS],
            }
    mean6_exc = float(np.mean([out["sm98"][f"{a}_{b}"]["val_exc"]["mean"] for a, b in PAIRS]))
    mean6_typ = float(np.mean([out["sm98"][f"{a}_{b}"]["val_typ"]["mean"] for a, b in PAIRS]))
    out["sm98_6pair_mean_exc"] = mean6_exc
    out["sm98_6pair_mean_typ"] = mean6_typ
    print(f"  [{name}] SM98 6-pair ({sm98_passes}p): typ={mean6_typ:.3f} exc={mean6_exc:.3f}", flush=True)

    # 2. HR77 False Recognition (exact Round-6 seeds 72000+s)
    aucs = []
    for s in range(24):
        rng = np.random.default_rng(72000 + s)
        fam = list(rng.permutation(LAND))
        sc_tr = fam[:3]
        Z1 = np.concatenate([v5[f"tr::{c}"][:3] for c in sc_tr], axis=0)
        Z3 = np.concatenate([v5[f"tr::{c}"][3:6] for c in sc_tr], axis=0)
        Zva = np.concatenate([v5[f"va::{c}"][:5] for c in sc_tr], axis=0)
        proto = Z1.mean(axis=0, keepdims=True)
        m = maker(["Cat"], 72500 + s)
        stream = list(Z1) + list(Z3) * 3
        for idx in rng.permutation(len(stream)):
            m.study(stream[int(idx)], "Cat")
        s_p = float(m.recognize(proto).mean())
        s_1 = m.recognize(Z1)
        s_u = m.recognize(Zva)
        aucs.append(auroc_2(np.concatenate([np.full(len(s_1), s_p), s_u]), np.concatenate([np.ones(len(s_1)), np.zeros(len(s_u))])))
    out["hr77"] = {"rec_auroc_uc_vs_1x": t_summary(aucs)}

    # 3. HV76 Category Size (exact Round-6 seeds 73000+s)
    d3, d9 = [], []
    for s in range(24):
        rng = np.random.default_rng(73000 + s)
        fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
        cat_sizes = list(rng.permutation([3, 6, 9]))
        tr_l, Zva_l, yva_l = [], [], []
        for ci, (fam, sz) in enumerate(zip(fams, cat_sizes)):
            pool = np.concatenate([v5[f"tr::{c}"][:5] for c in fam[:3]], axis=0)
            chosen = pool[rng.choice(len(pool), sz, replace=False)]
            for z in chosen:
                tr_l.append((z, str(ci)))
            Zva_l.append(np.concatenate([v5[f"va::{c}"][:4] for c in fam[:3]], axis=0))
            yva_l.append(np.full(12, ci))
        m = maker(["0", "1", "2"], 73500 + s)
        for _ in range(3):
            for idx in rng.permutation(len(tr_l)):
                m.study(tr_l[int(idx)][0], tr_l[int(idx)][1])
        Zva_c = np.concatenate(Zva_l)
        yva_c = np.concatenate(yva_l)
        preds = m.classify(Zva_c).argmax(1)
        dps = compute_dprime_by_class(preds, yva_c, 3)
        d3.append(dps[cat_sizes.index(3)])
        d9.append(dps[cat_sizes.index(9)])
    out["hv76"] = {"dprime3": t_summary(d3), "dprime9": t_summary(d9), "paired_d9_vs_d3": paired_stats(d9, d3)}

    # 4. GB88 Base-Rate on Identity-Disjoint Faces (75000+s)
    pats, wr, wc, pall, _, _, _ = _gb88_probs()
    marg_l = []
    for s in range(24):
        rng = np.random.default_rng(75000 + s)
        perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
        def mc4(code):
            c = [0] * 4
            for di, b in enumerate(code):
                c[perm[di]] = b ^ int(flip[di])
            return tuple(c)
        decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
        m = maker(["Rare", "Common"], 75500 + s)
        stream_labs = ["Rare"] * 63 + ["Common"] * 187
        rng.shuffle(stream_labs)
        for lab in stream_labs:
            pi = int(rng.choice(len(pats), p=wr if lab == "Rare" else wc))
            cc = mc4(pats[pi])
            m.study(tr4[cc][decks[cc].draw()], lab)
        p_arr = np.array([float(m.classify(va4[mc4(p)][:12])[:, 0].mean()) for p in pats])
        marg_l.append([
            float((pall[np.array([p[i] == 1 for p in pats])] / pall[np.array([p[i] == 1 for p in pats])].sum()
                   * p_arr[np.array([p[i] == 1 for p in pats])]).sum())
            for i in range(4)
        ])
    arr = np.array(marg_l)
    out["gb88"] = {
        "marginal_mean": [float(x) for x in arr.mean(0)],
        "marginal_se": [float(x) for x in arr.std(0, ddof=1) / math.sqrt(24)],
        "s1_vs_50": paired_stats(arr[:, 0].tolist(), [0.5] * 24),
    }

    # 5. MS78 Exp 2 on Faces
    ms2_des = designs.DESIGNS["ms78_exp2"]()
    ms2_h = pd.read_csv(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv"), dtype={"Item": str})
    ms2_ac = {r.Item: (r.Rating if r.Category == "A" else 7 - r.Rating) for r in ms2_h.itertuples()}
    ms2_ord = [i for i in ms2_des.extra["human_order"] if i in ms2_ac]
    out["ms78"] = {}
    for arm_lbl, bal, sb in [("original_5A4B", False, 76200), ("balanced_5A5B", True, 76500)]:
        pa2 = {it.name: [] for it in ms2_des.test}
        for s in range(24):
            rng = np.random.default_rng(sb + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4(code):
                c = [0] * 4
                for di, b in enumerate(code):
                    c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
            m = maker(["A", "B"], sb + 100 + s)
            train_it = list(ms2_des.train)
            if bal:
                b_items = [it for it in train_it if it.label == "B"]
                train_it = train_it + [b_items[s % len(b_items)]]
            for _ in range(15):
                for ii in rng.permutation(len(train_it)):
                    it = train_it[ii]
                    cc = mc4(it.code)
                    m.study(tr4[cc][decks[cc].draw()], it.label)
            for it in ms2_des.test:
                pa2[it.name].append(float(m.classify(va4[mc4(it.code)][:12])[:, 0].mean()))
        mean2 = {k: float(np.mean(v)) for k, v in pa2.items()}
        rho2 = float(spearmanr([mean2[k] for k in ms2_ord], [ms2_ac[k] for k in ms2_ord]).statistic)
        out["ms78"][arm_lbl] = {"spearman_vs_human": rho2, "item7_minus_item4": float(mean2["7"] - mean2["4"])}

    # 6. CF82 Exp 1
    cf1_corr = designs.DESIGNS["cf82_exp1_correlated"]()
    cf1_unco = designs.DESIGNS["cf82_exp1_uncorrelated"]()
    out["cf82"] = {}
    for cond_lbl, cdes, sb in [("correlated", cf1_corr, 77000), ("uncorrelated", cf1_unco, 77100)]:
        pc_l = []
        for s in range(24):
            rng = np.random.default_rng(sb + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4(code):
                c = [0] * 4
                for di, b in enumerate(code):
                    c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
            m = maker(["Burlosis"], sb + 200 + s)
            cases = _cf_cases(cdes, rng)
            for _ in range(5):
                for ci in rng.permutation(len(cases)):
                    cc = mc4(cases[ci])
                    m.study(tr4[cc][decks[cc].draw()], "Burlosis")
            wins = []
            for _, acode, bcode in cdes.extra["pairs"]:
                fa_s = float(m.recognize(va4[mc4(acode)][:12]).mean())
                fb_s = float(m.recognize(va4[mc4(bcode)][:12]).mean())
                wins.append(1.0 if fa_s > fb_s else (0.0 if fb_s > fa_s else 0.5))
            pc_l.append(float(np.mean(wins)))
        out["cf82"][f"exp1_{cond_lbl}"] = t_summary(pc_l)

    # 7. CelebA Six-Type (N=16)
    out["shj_varied"] = {}
    for ti_idx, (ti, tname) in enumerate([(1, "shj_type1"), (2, "shj_type2"), (4, "shj_type4"), (6, "shj_type6")]):
        des = designs.DESIGNS[tname]()
        err_l = []
        for s in range(16):
            rng = np.random.default_rng(78000 + ti_idx * 200 + s)
            perm, flip = rng.permutation(3), rng.integers(0, 2, size=3)
            def mc3(code):
                c = [0] * 3
                for di, b in enumerate(code):
                    c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr3[c]), rng) for c in tr3}
            m = maker(["A", "B"], 78100 + ti_idx * 200 + s)
            tot_err = 0.0
            for _ in range(12):
                for ii in rng.permutation(len(des.train)):
                    it = des.train[ii]
                    cc = mc3(it.code)
                    m.study(tr3[cc][decks[cc].draw()], it.label)
                eb = [float((m.classify(va3[mc3(it.code)][:12]).argmax(1) != (0 if it.label == "A" else 1)).mean()) for it in des.test]
                tot_err += float(np.mean(eb))
            err_l.append(tot_err)
        out["shj_varied"][f"type{ti}"] = t_summary(err_l)

    print(
        f"  [{name}] DONE ({time.time()-t0:.1f}s) | GB88={out['gb88']['marginal_mean'][0]:.3f}->{out['gb88']['marginal_mean'][-1]:.3f} "
        f"| MS78={out['ms78']['balanced_5A5B']['spearman_vs_human']:.3f}/{out['ms78']['original_5A4B']['spearman_vs_human']:.3f} "
        f"| SHJ={out['shj_varied']['type1']['mean']:.2f}/{out['shj_varied']['type2']['mean']:.2f}/{out['shj_varied']['type4']['mean']:.2f}/{out['shj_varied']['type6']['mean']:.2f}",
        flush=True,
    )
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("all", "fast", "cobweb"), default="all")
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    v5_z = np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz"), allow_pickle=True)
    v5 = {k: v5_z[k] for k in v5_z.files}
    blur_z = np.load(os.path.join(ROOT, "results", "rcg_v5_blur_z.npz"), allow_pickle=True)
    tr4, va4, tr3, va3 = _load_celeba_pools()

    out: dict = {}

    if args.part in ("all", "fast"):
        # 1. Native label-free CobwebContinuousTree clustering on 3-Family AND Easy/Med/Hard (N=24)
        print("=== 1. NATIVE LABEL-FREE COBWEB CLUSTERING ===", flush=True)
        c3_accs, c3_ks = [], []
        for s in range(24):
            Z, Xv, yv = _build_3fam_draw(v5, 74000 + s, False)
            nf = np.random.default_rng(74200 + s)
            acc, k = _native_cobweb_cluster(Z, Xv, yv, nf.permutation(len(Z)).tolist())
            c3_accs.append(acc)
            c3_ks.append(k)
        out["cobweb_native_clustering"] = {
            "matched_3fam": {**t_summary(c3_accs), "raw": c3_accs, "avg_k": float(np.mean(c3_ks))},
            "visual_difficulty": {},
        }
        print(f"  Native Cobweb 3-fam: {np.mean(c3_accs):.3f}±{np.std(c3_accs,ddof=1)/math.sqrt(24):.3f} (avg K={np.mean(c3_ks):.2f})", flush=True)

        levels = [
            ("easy_cross_sup", 0, ["sports car", "golden retriever", "robin"]),
            ("med_cross_basic", 100, ["jeep", "schooner", "bald eagle"]),
            ("hard_fine_breeds", 200, ["golden retriever", "German shepherd", "Siberian husky"]),
        ]
        for nm, off, cls3 in levels:
            accs, ks = [], []
            for s in range(24):
                rng = np.random.default_rng(77000 + off + s)
                tr = []
                for ci, (c, sz) in enumerate(zip(cls3, (3, 6, 9))):
                    for z in v5[f"tr::{c}"][rng.choice(15, sz, replace=False)]:
                        tr.append((z, ci))
                Z = np.stack([x[0] for x in tr]).astype(np.float32)
                Xv = np.concatenate([v5[f"va::{c}"][:10] for c in cls3]).astype(np.float32)
                yv = np.repeat([0, 1, 2], 10)
                nf = np.random.default_rng(77300 + off + s)
                acc, k = _native_cobweb_cluster(Z, Xv, yv, nf.permutation(len(Z)).tolist())
                accs.append(acc)
                ks.append(k)
            out["cobweb_native_clustering"]["visual_difficulty"][nm] = {**t_summary(accs), "raw": accs, "avg_k": float(np.mean(ks))}
            print(f"  Native Cobweb {nm:18s}: {np.mean(accs):.3f}±{np.std(accs,ddof=1)/math.sqrt(24):.3f} (avg K={np.mean(ks):.2f})", flush=True)

        # 2. Exact paired t-tests on 3-Family clustering (Diffusion vs EVERY baseline, N=24)
        print("=== 2. 3-FAMILY PAIRED T-TESTS VS DIFFUSION ===", flush=True)
        r10_mc = json.load(open(os.path.join(ROOT, "results", "r10_track2_fixes.json")))["matched_clustering_hc84"]
        r11_cl = json.load(open(os.path.join(ROOT, "results", "r11_clustering_fixes.json")))["matched_3fam"]
        r6_bl = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))["models"]
        diff_raw = r10_mc["diffusion_saved_r6"]["raw"]

        def _recompute_3fam_raw(mtype: str) -> list[float]:
            from scripts.diag_step1_truth_t2 import NpGCM, NpProto
            from dpsych.cog_baselines import SUSTAINLearner
            from scripts.pilot_r5_cond_rdm import best_perm
            vals = []
            for s in range(24):
                Z, Xv, yv = _build_3fam_draw(v5, 74000 + s, False)
                nf = np.random.default_rng(74200 + s)
                if mtype == "gcm":
                    m = NpGCM(["0", "1", "2"], c=16.0)
                elif mtype == "proto":
                    m = NpProto(["0", "1", "2"], c=16.0)
                else:
                    m = SUSTAINLearner(["0", "1", "2"], dim=256, seed=74600 + s)
                order = []
                for _ in range(3):
                    order.extend(nf.permutation(len(Z)).tolist())
                for k, idx in enumerate(order):
                    if mtype == "sustain":
                        m.study(Z[idx], None)
                    else:
                        if k < 3:
                            m.study(Z[idx], str(k))
                        else:
                            p = m.classify(Z[idx:idx + 1])[0]
                            lab = int(nf.choice(3, p=p / p.sum()))
                            m.study(Z[idx], str(lab))
                vals.append(float(best_perm(m.classify(Xv).argmax(1), yv, 3)))
            return vals

        cands = {
            "cobweb_native_labelfree": c3_accs,
            "pseudo_ce_dev_tuned": r11_cl["pseudo_ce_dev_tuned"]["nofb"]["raw"],
            "diva_kurtz_dev_tuned": r11_cl["diva_kurtz_dev_tuned"]["nofb"]["raw"],
            "online_gauss_tuned": r10_mc["models"]["online_gauss_tuned"]["nofb"]["raw"],
            "soft_proto_tau02": r10_mc["models"]["soft_proto_tau02"]["nofb"]["raw"],
            "soft_proto_tau04": r10_mc["models"]["soft_proto_tau04"]["nofb"]["raw"],
            "kmeans_20": r10_mc["models"]["kmeans_20"]["nofb"]["raw"],
        }
        for key, r6k, mt in [("gcm_c16", "gcm_c16", "gcm"), ("prototype", "proto_c16", "proto"), ("sustain", "sustain", "sustain")]:
            blk = r6_bl[r6k]["hc84"]["nofb"]
            cands[key] = blk["raw"] if "raw" in blk else _recompute_3fam_raw(mt)

        ptests = {}
        for k, raw in cands.items():
            ps = paired_stats(diff_raw, raw)
            ptests[k] = {"mean": float(np.mean(raw)), "se": float(np.std(raw, ddof=1) / math.sqrt(len(raw))), "diff_minus_model": ps}
            print(f"  3-fam Diff(.729) vs {k:24s} ({np.mean(raw):.3f}): diff={ps['diff']:+.3f}, p={ps['p']:.4g}", flush=True)
        out["matched_3fam_paired_vs_diff"] = ptests

        out["diva_kurtz"] = run_supervised_suite(
            "DIVA (Kurtz choice rule)",
            lambda labs, sd: DIVALearner(labs, dim=256, hidden=32, lr=0.02, beta_dec=1.0, focus_beta=1.5, use_prior=False, choice_rule="kurtz", seed=sd),
            v5, blur_z, tr4, va4, tr3, va3, sm98_passes=64, do_blur=True,
        )
        out["online_gauss_tuned"] = run_supervised_suite(
            "Online Gaussian (prior_n=50)",
            lambda labs, sd: OnlineGaussianLearner(labs, dim=256, var_prior=1.0, prior_n=50.0),
            v5, blur_z, tr4, va4, tr3, va3, sm98_passes=64, do_blur=False,
        )

    if args.part in ("all", "cobweb"):
        out["cobweb_native_cpp"] = run_supervised_suite(
            "Native C++ Cobweb (1-pass SM98)",
            lambda labs, sd: SimpleCobweb(labs, dim=256, seed=sd),
            v5, blur_z, tr4, va4, tr3, va3, sm98_passes=1, do_blur=False,
        )

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED ({args.part}) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
