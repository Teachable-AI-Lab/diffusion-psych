"""Next Step 1: Uniform Zero-Hack Candidate Sweep across ALL 5 Track 2 Benchmarks
(SM98 + controls + per-t + dynamic modes, HR77, HV76 on varied ImageNet; MS78 & SHJ on varied CelebA-6).

Compares two zero-hack, single-configuration candidates with exact -dSNR ELBO readout:
  1. direct_ft: ZERO added parameters (direct fine-tuning of pretrained unconditional RCG theta_0 + L2 anchor)
  2. lora:      Zero-init per-concept rank-2 LoRA (k_steps=4) + L2 anchor (arXiv:2605.07078)
Uses the exact same data pools, seeds, and evaluation protocols as run_track2_imagenet.py & run_track2_celeba.py.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import designs, zw_core  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from dpsych.rdm_learner import DirectFTRDMLearner, EndToEndRDMLearner  # noqa: E402

dev = torch.device("cuda")


def mean_ci(arr):
    a = np.asarray(arr, dtype=np.float64)
    m = a.mean(axis=0)
    se = a.std(axis=0, ddof=1) / math.sqrt(len(a)) if len(a) > 1 else np.zeros_like(m)
    return {"mean": m.tolist(), "ci95": (1.96 * se).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["direct_ft", "lora"], required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--prior_wd", type=float, default=1e-4)
    ap.add_argument("--k_steps", type=int, default=1)
    ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--readout", choices=["elbo", "eps", "x0", "x0_norm"], default="x0_norm")
    ap.add_argument("--tag", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    cfg = vars(args)
    print(f"=== Track 2 Step 1 Uniform Candidate Run: {args.tag} ===", flush=True)
    print("Config:", cfg, flush=True)

    rdm_eps, _ = load_rcg(dev, verbose=True)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    t_eval = (100, 200, 300, 400, 500, 600, 700, 800)

    def make_learner(base_mlp, seed, labels, with_lab=False):
        if args.mode == "direct_ft":
            return DirectFTRDMLearner(
                base_mlp, ac, labels, dev,
                lr=args.lr, k_steps=args.k_steps, n_noise=32, prior_wd=args.prior_wd,
                t_min=50, t_max=900, t_eval=t_eval, readout=args.readout, n_eps=3,
                with_lab=with_lab, seed=seed,
            )
        return EndToEndRDMLearner(
            base_mlp, ac, labels, dev,
            rank=args.rank, lr=args.lr, k_steps=args.k_steps, n_noise=32, prior_wd=args.prior_wd,
            optim="adam", t_min=50, t_max=900, t_eval=t_eval, readout=args.readout, n_eps=3,
            seed=seed,
        )

    # Random-init SimpleMLP for Untrained-Prior control
    untrained_mlp = copy.deepcopy(rdm_eps.mlp).to(dev)
    for m in untrained_mlp.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    untrained_mlp.eval().requires_grad_(False)

    # Load cached ImageNet Track 2 pools & CelebA-6 embeddings
    pools = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_pools.npz")))
    cz = np.load(os.path.join(ROOT, "results", "rcg_celeba6_128_z.npz"))
    Z_cel, B_cel = cz["Z"], cz["B"]
    print(f"Loaded pools ({len(pools)} keys) & CelebA ({Z_cel.shape})", flush=True)

    LAND = ["sports car", "jeep", "cab", "limousine", "convertible", "minivan", "pickup"]
    BOAT = ["schooner", "canoe", "speedboat", "catamaran", "yawl", "lifeboat", "container ship"]
    DOGS = ["German shepherd", "beagle", "golden retriever", "Chihuahua", "Siberian husky", "pug"]
    CATS = ["Siamese cat", "Persian cat", "tabby", "Egyptian cat", "lion", "tiger"]

    out = {"config": cfg}

    # ==========================================================================
    # EXP 2.1: SM98 (N=16) + Controls + Per-t + Dynamic Modes @ t=500
    # ==========================================================================
    print("\n=== EXP 2.1: SM98 Varied ImageNet ===", flush=True)

    def run_sm98(name, base_mlp, n_subj=16, condition="nls", track_per_t=False, track_modes=False):
        t_s = time.time()
        all_typ, all_exc = [], []
        ts_diag = torch.tensor(t_eval, device=dev, dtype=torch.long)
        per_t_typ = np.zeros((10, len(ts_diag))) if track_per_t else None
        per_t_exc = np.zeros((10, len(ts_diag))) if track_per_t else None
        dyn_modes = {sg: {"exc_to_own": [], "exc_to_other": [], "typ_to_own": [], "typ_to_other": []} for sg in (1, 5, 10)}

        for s in range(n_subj):
            rng = np.random.default_rng(5000 + s)
            fA, fB = (list(rng.permutation(LAND)), list(rng.permutation(BOAT))) if s % 2 == 0 else (list(rng.permutation(DOGS)), list(rng.permutation(CATS)))
            n_per = min(len(fA), len(fB)) - 1
            if condition == "nls":
                items = ([(c, "A", "typ") for c in fA[:n_per]] + [(fB[n_per], "A", "exc")] +
                         [(c, "B", "typ") for c in fB[:n_per]] + [(fA[n_per], "B", "exc")])
            elif condition == "ls":
                items = [(c, "A", "typ") for c in fA[:n_per]] + [(c, "B", "typ") for c in fB[:n_per]]
            elif condition == "shuf":
                raw_c = fA[:n_per + 1] + fB[:n_per + 1]
                labs = ["A"] * (n_per + 1) + ["B"] * (n_per + 1)
                rng.shuffle(labs)
                items = [(c, lab, "typ") for c, lab in zip(raw_c, labs)]
            else:
                raise ValueError(condition)

            L = make_learner(base_mlp, s, ("A", "B"), with_lab=False)
            pr_z, pr_y, pr_k = [], [], []
            for cname, lab, kind in items:
                vz = pools[f"va::{cname}"][:6]
                pr_z.append(vz); pr_y.extend([0 if lab == "A" else 1] * len(vz)); pr_k.extend([kind] * len(vz))
            Z_pr = torch.from_numpy(np.concatenate(pr_z, 0)).to(dev, dtype=torch.float32)
            pr_y = np.array(pr_y)
            tm = np.array([k == "typ" for k in pr_k]); em = np.array([k == "exc" for k in pr_k])

            st_t, st_e = [], []
            for seg in range(10):
                for _ in range(4):
                    for idx_it in rng.permutation(len(items)):
                        cname, lab, _ = items[idx_it]
                        tp = pools[f"tr::{cname}"]
                        z = torch.from_numpy(tp[rng.integers(len(tp))]).to(dev, dtype=torch.float32)
                        L.study(z, lab, lab_context=False)
                probs = L.classify(Z_pr)
                corr = probs[np.arange(len(pr_y)), pr_y]
                st_t.append(float(corr[tm].mean()))
                st_e.append(float(corr[em].mean()) if em.any() else float("nan"))

                if track_per_t:
                    for ti, tv in enumerate(ts_diag):
                        tv_i = int(tv)
                        p_t = L.classify(Z_pr, t_band=(tv_i, tv_i), n_eps=2)[np.arange(len(pr_y)), pr_y]
                        per_t_typ[seg, ti] += p_t[tm].mean() / n_subj
                        if em.any():
                            per_t_exc[seg, ti] += p_t[em].mean() / n_subj

                if track_modes and s < 4 and (seg + 1) in (1, 5, 10):
                    sg = seg + 1
                    tr_t = 500
                    ab_t = float(ac[tr_t])
                    Z4 = Z_pr[:, :, None, None]
                    clamp = (float(Z4.min()), float(Z4.max()))
                    g_m = torch.Generator(device=dev).manual_seed(900 + sg)
                    x_st = math.sqrt(ab_t) * Z4 + math.sqrt(1 - ab_t) * torch.randn(Z4.shape, device=dev, generator=g_m)
                    t_lab = torch.full((len(Z4),), tr_t, dtype=torch.long, device=dev)
                    modes_c = {}
                    for ci, lab in enumerate(("A", "B")):
                        ew = L.eps_adapter(lab)
                        mc, _, _ = zw_core.batched_adam_ascent(
                            ew, ew.scheduler, x_st, t_lab,
                            zw_core.make_lr_fn("adaptive", 0.3, ew.scheduler), 100,
                            batch_size=128, return_trace=True, clamp_range=clamp,
                        )
                        modes_c[ci] = mc.reshape(len(Z4), -1)
                    Z_clean = Z_pr * math.sqrt(ab_t)
                    d_own = torch.norm(Z_clean - torch.where(torch.from_numpy(pr_y == 0).to(dev)[:, None], modes_c[0], modes_c[1]), dim=1).cpu().numpy()
                    d_oth = torch.norm(Z_clean - torch.where(torch.from_numpy(pr_y == 0).to(dev)[:, None], modes_c[1], modes_c[0]), dim=1).cpu().numpy()
                    dyn_modes[sg]["exc_to_own"].append(float(d_own[em].mean()))
                    dyn_modes[sg]["exc_to_other"].append(float(d_oth[em].mean()))
                    dyn_modes[sg]["typ_to_own"].append(float(d_own[tm].mean()))
                    dyn_modes[sg]["typ_to_other"].append(float(d_oth[tm].mean()))

            all_typ.append(st_t); all_exc.append(st_e)
            del L
            torch.cuda.empty_cache()

        mt = mean_ci(all_typ)
        me = mean_ci(all_exc) if condition == "nls" else None
        print(f"  [{name:26s} | {condition:4s}] ({time.time()-t_s:5.1f}s, N={n_subj})", flush=True)
        print("    typ:", " ".join(f"{v:.2f}" for v in mt["mean"]), flush=True)
        if me is not None:
            print("    exc:", " ".join(f"{v:.2f}" for v in me["mean"]), flush=True)
            print(f"    gains: typ(1->4)={mt['mean'][3]-mt['mean'][0]:+.3f} | exc(1->4)={me['mean'][3]-me['mean'][0]:+.3f} | exc(4->10)={me['mean'][9]-me['mean'][3]:+.3f}", flush=True)
        rec = {"typ": mt, "exc": me, "n_subj": n_subj, "condition": condition}
        if track_per_t:
            rec["per_t"] = {"ts": ts_diag.cpu().tolist(), "typ": per_t_typ.tolist(), "exc": per_t_exc.tolist()}
        if track_modes:
            rec["dynamic_modes_t500"] = {sg: {k: float(np.mean(v)) for k, v in d.items()} for sg, d in dyn_modes.items()}
            for sg in (1, 5, 10):
                dm = rec["dynamic_modes_t500"][sg]
                print(f"      mode@500 seg {sg:2d}: exc own={dm['exc_to_own']:.2f} vs oth={dm['exc_to_other']:.2f} (gap={dm['exc_to_other']-dm['exc_to_own']:+.2f})", flush=True)
        return rec

    out["exp2_1_sm98"] = {
        "rdm_nls": run_sm98(args.tag, rdm_eps.mlp, n_subj=16, condition="nls", track_per_t=True, track_modes=True),
        "rdm_ls": run_sm98(args.tag + " LS", rdm_eps.mlp, n_subj=16, condition="ls"),
        "rdm_shuf": run_sm98(args.tag + " Shuf", rdm_eps.mlp, n_subj=16, condition="shuf"),
        "rdm_untrained": run_sm98(args.tag + " Untrained", untrained_mlp, n_subj=8, condition="nls"),
    }

    # ==========================================================================
    # EXP 2.2: HR77 (N=24, ImageNet)
    # ==========================================================================
    print("\n=== EXP 2.2: HR77 Frequency x Centrality Dissociation (N=24) ===", flush=True)
    t_s = time.time()
    c_10, c_1, c_unseen, r_10, r_1, r_unseen = [], [], [], [], [], []
    for s in range(24):
        rng = np.random.default_rng(7000 + s)
        L = make_learner(rdm_eps.mlp, s, ("Cars", "Boats", "Dogs"), with_lab=True)
        fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
        tr_seq = []
        z10_l, y10_l, z1_l, y1_l, zun_l, yun_l = [], [], [], [], [], []
        for yi, (fam, lab) in enumerate(zip(fams, ("Cars", "Boats", "Dogs"))):
            for j in range(2):
                zp = pools[f"tr::{fam[j]}"][rng.integers(20)]
                z10_l.append(zp); y10_l.append(yi)
                for _ in range(10):
                    tr_seq.append((zp, lab))
            for j in range(2, 4):
                zp = pools[f"tr::{fam[j]}"][rng.integers(20)]
                z1_l.append(zp); y1_l.append(yi)
                tr_seq.append((zp, lab))
            all_va = np.concatenate([pools[f"va::{c}"][:10] for c in fam], 0)
            cat_mean = all_va.mean(0)
            top_cen = np.argsort(((all_va - cat_mean) ** 2).sum(1))[:4]
            for idx_c in top_cen:
                zun_l.append(all_va[idx_c]); yun_l.append(yi)
        for idx_t in rng.permutation(len(tr_seq)):
            zt, lab = tr_seq[idx_t]
            L.study(torch.from_numpy(zt).to(dev, dtype=torch.float32), lab, lab_context=True)
        for Zl, yl, cl, rl in [(z10_l, y10_l, c_10, r_10), (z1_l, y1_l, c_1, r_1), (zun_l, yun_l, c_unseen, r_unseen)]:
            Zt = torch.from_numpy(np.stack(Zl, 0)).to(dev, dtype=torch.float32)
            p = L.classify(Zt)
            cl.append(float(p[np.arange(len(yl)), yl].mean()))
            rl.append(float(L.recognize(Zt).mean()))
        del L
        torch.cuda.empty_cache()
    r_std = float(np.std(r_10 + r_1 + r_unseen) + 1e-8)
    out["exp2_2_hr77"] = {
        "cls_10x": mean_ci(c_10), "cls_1x": mean_ci(c_1), "cls_unseen_proto": mean_ci(c_unseen),
        "rec_10x": mean_ci(r_10), "rec_1x": mean_ci(r_1), "rec_unseen_proto": mean_ci(r_unseen),
        "freq_cls_diff": float(np.mean(c_10) - np.mean(c_1)),
        "freq_rec_diff": float(np.mean(r_10) - np.mean(r_1)),
        "freq_rec_z": float((np.mean(r_10) - np.mean(r_1)) / r_std),
    }
    r = out["exp2_2_hr77"]
    print(f"  [{args.tag}] ({time.time()-t_s:5.1f}s) CLS: unseen={r['cls_unseen_proto']['mean']:.3f} "
          f"10x={r['cls_10x']['mean']:.3f} 1x={r['cls_1x']['mean']:.3f} (d={r['freq_cls_diff']:+.3f}) | "
          f"REC: 10x={r['rec_10x']['mean']:.2f} 1x={r['rec_1x']['mean']:.2f} unseen={r['rec_unseen_proto']['mean']:.2f} "
          f"(z={r['freq_rec_z']:+.2f})", flush=True)

    # ==========================================================================
    # EXP 2.3: HV76 (N=24, Varied ImageNet)
    # ==========================================================================
    print("\n=== EXP 2.3: HV76 Size (3/6/9) x Distortion (N=24) ===", flush=True)
    t_s = time.time()
    acc_by_size = {3: [], 6: [], 9: []}
    acc_low, acc_high = [], []
    for s in range(24):
        rng = np.random.default_rng(8000 + s)
        L = make_learner(rdm_eps.mlp, s, ("Cars", "Boats", "Dogs"), with_lab=False)
        fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
        sizes = [3, 6, 9]
        shift = s % 3
        cat_sizes = [sizes[(i + shift) % 3] for i in range(3)]
        tr_items, lo_z, lo_y, hi_z, hi_y = [], [], [], [], []
        by_sz_z = {3: [], 6: [], 9: []}
        by_sz_y = {3: [], 6: [], 9: []}
        for yi, (fam, lab, sz) in enumerate(zip(fams, ("Cars", "Boats", "Dogs"), cat_sizes)):
            studied_subs, unseen_subs = fam[:4], fam[4:6]
            for k_i in range(sz):
                sub_c = studied_subs[k_i % len(studied_subs)]
                tr_items.append((pools[f"tr::{sub_c}"][rng.integers(40)], lab))
            for sub_c in studied_subs[:2]:
                for v_i in range(3):
                    vz = pools[f"va::{sub_c}"][v_i]
                    lo_z.append(vz); lo_y.append(yi); by_sz_z[sz].append(vz); by_sz_y[sz].append(yi)
            for sub_c in unseen_subs:
                for v_i in range(3):
                    vz = pools[f"va::{sub_c}"][v_i]
                    hi_z.append(vz); hi_y.append(yi); by_sz_z[sz].append(vz); by_sz_y[sz].append(yi)
        for _ in range(8):
            for idx_t in rng.permutation(len(tr_items)):
                zt, lab = tr_items[idx_t]
                L.study(torch.from_numpy(zt).to(dev, dtype=torch.float32), lab, lab_context=False)
        p_lo = L.classify(torch.from_numpy(np.stack(lo_z, 0)).to(dev, dtype=torch.float32))
        p_hi = L.classify(torch.from_numpy(np.stack(hi_z, 0)).to(dev, dtype=torch.float32))
        acc_low.append(float(p_lo[np.arange(len(lo_y)), lo_y].mean()))
        acc_high.append(float(p_hi[np.arange(len(hi_y)), hi_y].mean()))
        for sz in (3, 6, 9):
            ps = L.classify(torch.from_numpy(np.stack(by_sz_z[sz], 0)).to(dev, dtype=torch.float32))
            acc_by_size[sz].append(float(ps[np.arange(len(by_sz_y[sz])), by_sz_y[sz]].mean()))
        del L
        torch.cuda.empty_cache()
    out["exp2_3_hv76"] = {
        "low_dist": mean_ci(acc_low), "high_dist": mean_ci(acc_high),
        "size3": mean_ci(acc_by_size[3]), "size6": mean_ci(acc_by_size[6]), "size9": mean_ci(acc_by_size[9]),
    }
    r = out["exp2_3_hv76"]
    print(f"  [{args.tag}] ({time.time()-t_s:5.1f}s) Dist: Low={r['low_dist']['mean']:.3f} > High={r['high_dist']['mean']:.3f} | "
          f"Size: 3={r['size3']['mean']:.3f}, 6={r['size6']['mean']:.3f}, 9={r['size9']['mean']:.3f}", flush=True)

    # ==========================================================================
    # EXP 2.4a & 2.4b: CelebA-6 MS78 (N=24) & SHJ Types I, II, IV, VI (N=12)
    # ==========================================================================
    ATTR4, ATTR3 = [4, 5, 2, 1], [4, 5, 1]

    def build_pools(attr_cols):
        subB = B_cel[:, attr_cols]
        tr_p, va_p = {}, {}
        for code in itertools.product((0, 1), repeat=len(attr_cols)):
            idx = np.flatnonzero(np.all(subB == np.array(code), axis=1))
            mid = max(1, int(0.7 * len(idx)))
            tr_p[code], va_p[code] = Z_cel[idx[:mid]], Z_cel[idx[mid:]]
        return tr_p, va_p

    print("\n=== EXP 2.4a: MS78 Exp 2 on Varied CelebA-6 Faces (N=24) ===", flush=True)
    t_s = time.time()
    ms_des = designs.DESIGNS["ms78_exp2"]()
    ms_h = pd.read_csv(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv"), dtype={"Item": str})
    human_aconf = {r.Item: (r.Rating if r.Category == "A" else 7 - r.Rating) for r in ms_h.itertuples()}
    order = [i for i in ms_des.extra["human_order"] if i in human_aconf]
    tr4, va4 = build_pools(ATTR4)
    pa_items = {it.name: [] for it in ms_des.test}
    for s in range(24):
        rng = np.random.default_rng(6000 + s)
        perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
        L = make_learner(rdm_eps.mlp, s, ("A", "B"), with_lab=False)

        def map_code(code):
            c = [0] * 4
            for d_i, b in enumerate(code):
                c[perm[d_i]] = b ^ int(flip[d_i])
            return tuple(c)

        for _ in range(16):
            for it_i in rng.permutation(len(ms_des.train)):
                it = ms_des.train[it_i]
                pool = tr4[map_code(it.code)]
                L.study(torch.from_numpy(pool[rng.integers(len(pool))]).to(dev, dtype=torch.float32), it.label, lab_context=False)
        for it in ms_des.test:
            vp = va4[map_code(it.code)]
            Zt = torch.from_numpy(vp[rng.integers(len(vp), size=8)]).to(dev, dtype=torch.float32)
            pa_items[it.name].append(float(L.classify(Zt)[:, 0].mean()))
        del L
        torch.cuda.empty_cache()
    means = {k: float(np.mean(v)) for k, v in pa_items.items()}
    r_h = float(spearmanr([means[i] for i in order], [human_aconf[i] for i in order])[0])
    out["exp2_4a_ms78_exp2"] = {
        "spearman_human": r_h, "pA_7": means["7"], "pA_4": means["4"],
        "check_7_gt_4": bool(means["7"] > means["4"]),
        "pA_items": {k: mean_ci(v) for k, v in pa_items.items()},
    }
    print(f"  [{args.tag}] ({time.time()-t_s:5.1f}s) MS78 Spearman={r_h:.3f} | P(A)7={means['7']:.3f} vs P(A)4={means['4']:.3f}", flush=True)

    print("\n=== EXP 2.4b: SHJ Types I, II, IV, VI on Varied CelebA-6 Faces (N=12) ===", flush=True)
    t_s = time.time()
    shj_h = pd.read_csv(os.path.join(ROOT, "data_human", "shj_smith2004_human.csv"))
    tr3, va3 = build_pools(ATTR3)
    shj_types = ["shj_type1", "shj_type2", "shj_type4", "shj_type6"]
    m_out = {}
    for tname in shj_types:
        des = designs.DESIGNS[tname]()
        curves = []
        for s in range(12):
            rng = np.random.default_rng(9000 + s)
            perm, flip = rng.permutation(3), rng.integers(0, 2, size=3)
            L = make_learner(rdm_eps.mlp, s, ("A", "B"), with_lab=False)

            def map3(code):
                c = [0] * 3
                for d_i, b in enumerate(code):
                    c[perm[d_i]] = b ^ int(flip[d_i])
                return tuple(c)

            pr_z, pr_y = [], []
            for it in des.train:
                vp = va3[map3(it.code)]
                pr_z.append(vp[:4]); pr_y.extend([0 if it.label == "A" else 1] * len(vp[:4]))
            Z_pr = torch.from_numpy(np.concatenate(pr_z, 0)).to(dev, dtype=torch.float32)
            pr_y = np.array(pr_y)
            acc_curve = []
            for blk in range(24):
                seq = [i for i in range(8) for _ in range(2)]
                for idx_i in rng.permutation(seq):
                    it = des.train[idx_i]
                    pool = tr3[map3(it.code)]
                    L.study(torch.from_numpy(pool[rng.integers(len(pool))]).to(dev, dtype=torch.float32), it.label, lab_context=False)
                if (blk + 1) % 2 == 0:
                    p = L.classify(Z_pr)
                    acc_curve.append(float(p[np.arange(len(pr_y)), pr_y].mean()))
            curves.append(acc_curve)
            del L
            torch.cuda.empty_cache()
        mc = mean_ci(curves)
        err_sum = float(sum(1.0 - v for v in mc["mean"]))
        h_col = f"Type{tname[-1]}"
        r_sh = float(spearmanr(mc["mean"], shj_h[h_col].values[:len(mc["mean"])])[0]) if h_col in shj_h.columns else float("nan")
        m_out[tname] = {"curve": mc, "error_sum": err_sum, "spearman_human": r_sh}
    out["exp2_4b_shj"] = m_out
    e1, e2, e4, e6 = [m_out[t]["error_sum"] for t in shj_types]
    print(f"  [{args.tag}] ({time.time()-t_s:5.1f}s) SHJ Errors: I={e1:.2f}, II={e2:.2f}, IV={e4:.2f}, VI={e6:.2f}", flush=True)

    out_p = os.path.join(ROOT, "results", f"track2_step1_{args.tag}.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
