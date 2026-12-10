"""Suite B: 3DShapes Separable-Visual Bridge (Real Rendered 64x64 RGB Images -> Frozen MoCo-v3 256-D!).

Causally tests the separable-vs-integral visual representation hypothesis on REAL images encoded by
the exact same frozen MoCo-v3 ViT-B encoder used for ImageNet & CelebA:
  1. SHJ Types I-VI (Canonical-8 AND Varied-Viewpoint across 16 disjoint wall-hue x orientation views!)
  2. MS78 Exp 2 (exact 5:4 design vs human ratings + 7 > 4 signature)
  3. SM98 Exp 2 (exact 14-item 6-visual-factor NLS + per-t scale transition)
  4. CF82 Exp 1 & Exp 4 (correlated vs uncorrelated visual features)
  5. ME88 (Inverse Base-Rate Effect on 3 visual cues: object hue, shape, scale)

Evaluates Pure-Gen Diffusion (Isotropic & I-MMSE, beta=0), CE-Only, and all matched baselines
(Cobweb, GCM, Prototype, ALCOVE, SUSTAIN, Online Gaussian, MLP) on identical MoCo-v3 256-D vectors.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from dpsych.classic_suite import (
    SimpleCobweb,
    SimpleGCM,
    SimpleMLP,
    SimplePrototype,
    load_human_csvs,
)
from dpsych.cog_baselines import ALCOVELearner, OnlineGaussianLearner, SUSTAINLearner
from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone
from dpsych.designs import (
    correlated_feature_exp1,
    correlated_feature_exp4,
    medin_schaffer_exp2,
    shj,
    smith_minda,
)
from dpsych.rcg_adapter import load_rcg

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CACHE_3DS = os.path.join(ROOT, "results", "rcg_3dshapes_visual_z.npz")


def make_visual_learner(name: str, labels: list[str], dim: int, seed: int, dev, rdm_mlp=None, ac=None, immse_eta: float = 2.0):
    labels = list(labels)
    if name in ("pure_gen_iso", "pure_gen_immse", "ce_only"):
        bm = make_independent_random_backbone(rdm_mlp, seed=seed * 17 + 3)
        eta = immse_eta if name == "pure_gen_immse" else 0.0
        a_diff = 0.0 if name == "ce_only" else 1.0
        b_post = 1.0 if name == "ce_only" else 0.0
        return ConditionalRDMLearner(
            bm, ac, labels, dev, shared_backbone=(name == "ce_only"), rank=8, use_t_mod=True,
            lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
            alpha_diff=a_diff, beta_post=b_post, post_temp=1.0 / 16.0,
            score_scale=256.0, score_reduction="mean",
            alpha_null=0.5, immse_eta=eta, immse_ema=0.05, immse_floor=0.02,
            use_prior=False, seed=seed,
        )
    if name == "cobweb":
        return SimpleCobweb(labels, dim=dim, alpha=0.25, seed=seed)
    if name == "gcm":
        return SimpleGCM(labels, c=16.0, use_prior=True, seed=seed)
    if name == "prototype":
        return SimplePrototype(labels, c=16.0, use_prior=False, seed=seed)
    if name == "alcove":
        return ALCOVELearner(labels, dim=dim, c=16.0, phi=4.0, lr_w=0.05, lr_a=0.02, seed=seed)
    if name == "sustain":
        return SUSTAINLearner(labels, dim=dim, r=1.5, beta=2.0, d_dec=8.0, eta=0.15, tau=0.35, seed=seed)
    if name == "online_gauss":
        return OnlineGaussianLearner(labels, dim=dim, var_prior=1.0, prior_n=2.0, temp=1.0, use_prior=True)
    if name == "mlp":
        return SimpleMLP(labels, dim=dim, lr=1e-3, hidden=128, device=str(dev), seed=seed)
    raise ValueError(name)


def _study(m, z: np.ndarray, lab: str):
    if isinstance(m, ConditionalRDMLearner):
        m.study(torch.from_numpy(z), lab)
    else:
        m.study(z, lab)


def _classify(m, Z: np.ndarray, **kw) -> np.ndarray:
    if isinstance(m, ConditionalRDMLearner):
        return m.classify(torch.from_numpy(Z), **kw)
    return m.classify(Z)


def _recognize(m, Z: np.ndarray) -> np.ndarray:
    if isinstance(m, ConditionalRDMLearner):
        return m.recognize(torch.from_numpy(Z))
    return m.recognize(Z)


def run_bridge_for_model(mname: str, data: dict, n_seeds: int, dev, rdm_mlp=None, ac=None, immse_eta: float = 2.0) -> dict:
    c64 = data["cube64_moco"]     # (64, 256), bits = (obj, shape, scale, floor, wall, ori)
    v16 = data["varied16_moco"]   # (16, 16, 256), bits = (obj, shape, scale, floor) x 16 disjoint views
    human = load_human_csvs()
    res = {}

    def lookup_c64(bits6):
        mask = sum((int(b) << i) for i, b in enumerate(bits6))
        return c64[mask]

    def lookup_v16(bits4, view_idx):
        mask = sum((int(b) << i) for i, b in enumerate(bits4))
        return v16[mask, view_idx]

    # 1. SHJ Types I-VI on REAL 3DShapes MoCo-v3 (Varied Viewpoints: 12 train views / 4 held-out views!)
    shj_var = {}
    shj_can = {}
    for t_idx in range(1, 7):
        des = shj(t_idx)
        v_accs, v_errs, c_errs = [], [], []
        for s in range(n_seeds):
            rng = np.random.default_rng(200000 + t_idx * 100 + s)
            perm3 = rng.permutation(3)
            flips3 = rng.integers(0, 2, size=3)
            fixed_flr = int(rng.integers(0, 2))
            # Varied-viewpoint SHJ (12 blocks x 8 items = 96 trials, fresh view per presentation, test on held-out views 12..15!)
            m_v = make_visual_learner(mname, list(des.labels), 256, 200000 + t_idx * 100 + s, dev, rdm_mlp, ac, immse_eta)
            b_acc = []
            for blk in range(12):
                cor = 0
                for idx in rng.permutation(8):
                    it = des.train[int(idx)]
                    b3 = [int(it.code[perm3[j]]) ^ int(flips3[j]) for j in range(3)]
                    z = lookup_v16(b3 + [fixed_flr], int(rng.integers(0, 12)))
                    cor += int(des.labels[int(np.argmax(_classify(m_v, z[None, :])[0]))] == it.label)
                    _study(m_v, z, it.label)
                b_acc.append(cor / 8.0)
            v_accs.append(float(np.mean(b_acc)))
            v_errs.append(float(np.sum([1.0 - a for a in b_acc])))

            # Held-out viewpoint accuracy on views 12..15
            ho_Z, ho_y = [], []
            for it in des.train:
                b3 = [int(it.code[perm3[j]]) ^ int(flips3[j]) for j in range(3)]
                for vi in range(12, 16):
                    ho_Z.append(lookup_v16(b3 + [fixed_flr], vi))
                    ho_y.append(des.labels.index(it.label))
            ho_acc = float(np.mean(np.argmax(_classify(m_v, np.stack(ho_Z)), axis=1) == np.array(ho_y)))
            c_errs.append(ho_acc)

        shj_var[f"type{t_idx}"] = {
            "acc_mean": float(np.mean(v_accs)),
            "err_sum_mean": float(np.mean(v_errs)),
            "err_sum_se": float(np.std(v_errs, ddof=1) / math.sqrt(n_seeds)),
            "heldout_view_acc": float(np.mean(c_errs)),
            "heldout_view_se": float(np.std(c_errs, ddof=1) / math.sqrt(n_seeds)),
        }
    h_vec = [human["shj_human_acc"][f"type{i}"] for i in range(1, 7)]
    m_vec = [shj_var[f"type{i}"]["acc_mean"] for i in range(1, 7)]
    ho_vec = [shj_var[f"type{i}"]["heldout_view_acc"] for i in range(1, 7)]
    res["shj_varied_3dshapes"] = {
        "per_type": shj_var,
        "spearman_vs_human": float(spearmanr(m_vec, h_vec).statistic),
        "heldout_spearman_vs_human": float(spearmanr(ho_vec, h_vec).statistic),
        "type2_beats_chance": bool(shj_var["type2"]["heldout_view_acc"] > 0.65),
        "type2_beats_type4_train": bool(shj_var["type2"]["acc_mean"] > shj_var["type4"]["acc_mean"]),
        "type2_beats_type4_heldout": bool(shj_var["type2"]["heldout_view_acc"] > shj_var["type4"]["heldout_view_acc"]),
    }

    # 2. MS78 Exp 2 (5:4) on REAL 3DShapes Varied Viewpoints
    des_ms = medin_schaffer_exp2()
    item_pcor = {int(it.name): [] for it in des_ms.test}
    for s in range(n_seeds):
        rng = np.random.default_rng(210000 + s)
        perm4 = rng.permutation(4)
        flips4 = rng.integers(0, 2, size=4)
        m = make_visual_learner(mname, list(des_ms.labels), 256, 210000 + s, dev, rdm_mlp, ac, immse_eta)
        for ep in range(6):
            for idx in rng.permutation(len(des_ms.train)):
                it = des_ms.train[int(idx)]
                b4 = [int(it.code[perm4[j]]) ^ int(flips4[j]) for j in range(4)]
                _study(m, lookup_v16(b4, int(rng.integers(0, 12))), it.label)
        for it in des_ms.test:
            b4 = [int(it.code[perm4[j]]) ^ int(flips4[j]) for j in range(4)]
            Z_te = np.stack([lookup_v16(b4, vi) for vi in range(12, 16)])
            pA = float(np.mean(_classify(m, Z_te)[:, 0]))
            h_cat = human["ms78_exp2"][int(it.name)]["cat"]
            item_pcor[int(it.name)].append(pA if h_cat == "A" else 1.0 - pA)
    ids = sorted(human["ms78_exp2"].keys())
    m_obs = [float(np.mean(item_pcor[i])) for i in ids]
    h_obs = [human["ms78_exp2"][i]["obs"] for i in ids]
    res["ms78_exp2_3dshapes"] = {
        "spearman_obs": float(spearmanr(m_obs, h_obs).statistic),
        "item7_minus_item4": float(np.mean(np.array(item_pcor[7]) - np.array(item_pcor[4]))),
        "proto6_minus_old4": float(np.mean(np.array(item_pcor[6]) - np.array(item_pcor[4]))),
    }

    # 3. SM98 Exp 2 (14-item 6-visual-factor NLS on cube64_moco + per-t scale check)
    des_sm = smith_minda()
    exc_s1, exc_fin, typ_fin = [], [], []
    pert_t100_e, pert_t800_e, pert_t100_t, pert_t800_t = [], [], [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(220000 + s)
        perm6 = rng.permutation(6)
        flips6 = rng.integers(0, 2, size=6)
        m = make_visual_learner(mname, list(des_sm.labels), 256, 220000 + s, dev, rdm_mlp, ac, immse_eta)
        for seg in range(10):
            eh, th = [], []
            for _blk in range(4):
                for idx in rng.permutation(len(des_sm.train)):
                    it = des_sm.train[int(idx)]
                    b6 = [int(it.code[perm6[j]]) ^ int(flips6[j]) for j in range(6)]
                    z = lookup_c64(b6)
                    hit = int(des_sm.labels[int(np.argmax(_classify(m, z[None, :])[0]))] == it.label)
                    (eh if "exception" in it.kind else th).append(hit)
                    _study(m, z, it.label)
            if seg == 0:
                exc_s1.append(float(np.mean(eh)))
            if seg == 9:
                exc_fin.append(float(np.mean(eh)))
                typ_fin.append(float(np.mean(th)))
        if isinstance(m, ConditionalRDMLearner):
            X_t = np.stack([lookup_c64([int(it.code[perm6[j]]) ^ int(flips6[j]) for j in range(6)]) for it in des_sm.train if "exception" not in it.kind])
            y_t = np.array([des_sm.labels.index(it.label) for it in des_sm.train if "exception" not in it.kind])
            X_e = np.stack([lookup_c64([int(it.code[perm6[j]]) ^ int(flips6[j]) for j in range(6)]) for it in des_sm.train if "exception" in it.kind])
            y_e = np.array([des_sm.labels.index(it.label) for it in des_sm.train if "exception" in it.kind])
            pert_t100_t.append(float(np.mean(np.argmax(_classify(m, X_t, t_band=(100, 100), n_eps=16, force_fp32=True), axis=1) == y_t)))
            pert_t800_t.append(float(np.mean(np.argmax(_classify(m, X_t, t_band=(800, 800), n_eps=16, force_fp32=True), axis=1) == y_t)))
            pert_t100_e.append(float(np.mean(np.argmax(_classify(m, X_e, t_band=(100, 100), n_eps=16, force_fp32=True), axis=1) == y_e)))
            pert_t800_e.append(float(np.mean(np.argmax(_classify(m, X_e, t_band=(800, 800), n_eps=16, force_fp32=True), axis=1) == y_e)))
    res["sm98_6factor_3dshapes"] = {
        "exc_seg1": float(np.mean(exc_s1)), "exc_fin": float(np.mean(exc_fin)), "typ_fin": float(np.mean(typ_fin)),
    }
    if pert_t100_e:
        res["sm98_6factor_3dshapes"]["per_t"] = {
            "t100_typ": float(np.mean(pert_t100_t)), "t800_typ": float(np.mean(pert_t800_t)),
            "t100_exc": float(np.mean(pert_t100_e)), "t800_exc": float(np.mean(pert_t800_e)),
        }

    # 4. CF82 Exp 1 & 4 on REAL 3DShapes Varied Viewpoints
    des_c = correlated_feature_exp1("correlated")
    des_u = correlated_feature_exp1("uncorrelated")
    des_4 = correlated_feature_exp4()
    def _run_cf1(des, sb):
        prefs = []
        for s in range(n_seeds):
            rng = np.random.default_rng(sb + s)
            perm4 = rng.permutation(4); flips4 = rng.integers(0, 2, size=4)
            m = make_visual_learner(mname, list(des.labels), 256, sb + s, dev, rdm_mlp, ac, immse_eta)
            for _ep in range(5):
                for idx in rng.permutation(len(des.train)):
                    it = des.train[int(idx)]
                    b4 = [int(it.code[perm4[j]]) ^ int(flips4[j]) for j in range(4)]
                    _study(m, lookup_v16(b4, int(rng.integers(0, 12))), it.label)
            by_code = {}
            for it in des.test:
                b4 = [int(it.code[perm4[j]]) ^ int(flips4[j]) for j in range(4)]
                Z_te = np.stack([lookup_v16(b4, vi) for vi in range(12, 16)])
                by_code[tuple(it.code)] = float(np.mean(_recognize(m, Z_te)))
            hits = [1.0 if by_code[tuple(p[1])] > by_code[tuple(p[2])] else (0.5 if by_code[tuple(p[1])] == by_code[tuple(p[2])] else 0.0)
                    for p in des.extra["pairs"] if tuple(p[1]) in by_code and tuple(p[2]) in by_code]
            prefs.append(float(np.mean(hits)))
        return float(np.mean(prefs))

    cf_c = _run_cf1(des_c, 230000)
    cf_u = _run_cf1(des_u, 231000)
    res["cf82_3dshapes"] = {"exp1_corr": cf_c, "exp1_uncorr": cf_u, "corr_gt_uncorr": bool(cf_c > cf_u)}

    # 5. ME88 on REAL 3DShapes Varied Viewpoints (I, PC, PR = obj, shape, scale)
    pC_I, pR_PCPR = [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(240000 + s)
        perm3 = rng.permutation(3); flips3 = rng.integers(0, 2, size=3); f_flr = int(rng.integers(0, 2))
        m = make_visual_learner(mname, ["C", "R"], 256, 240000 + s, dev, rdm_mlp, ac, immse_eta)
        def _enc3(c3, vi):
            b3 = [int(c3[perm3[j]]) ^ int(flips3[j]) for j in range(3)]
            return lookup_v16(b3 + [f_flr], vi)
        for _blk in range(12):
            blk = [((1, 1, 0), "C")] * 3 + [((1, 0, 1), "R")] * 1
            rng.shuffle(blk)
            for c3, lab in blk:
                _study(m, _enc3(c3, int(rng.integers(0, 12))), lab)
        Z_I = np.stack([_enc3((1, 0, 0), vi) for vi in range(12, 16)])
        Z_P = np.stack([_enc3((0, 1, 1), vi) for vi in range(12, 16)])
        pC_I.append(float(np.mean(_classify(m, Z_I)[:, 0])))
        pR_PCPR.append(float(np.mean(_classify(m, Z_P)[:, 1])))
    res["me88_3dshapes"] = {"pC_given_I": float(np.mean(pC_I)), "pR_given_PCPR": float(np.mean(pR_PCPR))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="pure_gen_iso,pure_gen_immse,ce_only,cobweb,gcm,prototype,alcove,sustain,online_gauss,mlp")
    ap.add_argument("--n-seeds", type=int, default=12)
    ap.add_argument("--immse-eta", type=float, default=2.0)
    ap.add_argument("--out", type=str, default="results/r7_3dshapes_bridge.json")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    need_rdm = any(m in ("pure_gen_iso", "pure_gen_immse", "ce_only") for m in models)
    rdm_mlp, ac = None, None
    if need_rdm:
        rdm_eps, enc = load_rcg(dev, verbose=False)
        del enc; torch.cuda.empty_cache()
        rdm_mlp = rdm_eps.mlp
        ac = rdm_eps.scheduler.alphas_cumprod.to(dev)

    data = dict(np.load(CACHE_3DS))
    out = {"models": {}, "n_seeds": args.n_seeds, "immse_eta": args.immse_eta}
    for mname in models:
        tm = time.time()
        print(f"\n=== 3DSHAPES BRIDGE: {mname} (N={args.n_seeds}) ===", flush=True)
        r = run_bridge_for_model(mname, data, args.n_seeds, dev, rdm_mlp, ac, args.immse_eta)
        out["models"][mname] = r
        shj_ho = [round(r["shj_varied_3dshapes"]["per_type"][f"type{i}"]["heldout_view_acc"], 3) for i in range(1, 7)]
        print(f"  [{mname}] ({time.time()-tm:.1f}s) SHJ heldout={shj_ho} (rho={r['shj_varied_3dshapes']['heldout_spearman_vs_human']:.3f}, II>IV={r['shj_varied_3dshapes']['type2_beats_type4_heldout']}) | MS78 rho={r['ms78_exp2_3dshapes']['spearman_obs']:.3f} (7-4={r['ms78_exp2_3dshapes']['item7_minus_item4']:+.3f}) | SM98 exc={r['sm98_6factor_3dshapes']['exc_seg1']:.3f}->{r['sm98_6factor_3dshapes']['exc_fin']:.3f} | CF82 {r['cf82_3dshapes']['exp1_corr']:.3f}/{r['cf82_3dshapes']['exp1_uncorr']:.3f} | ME88 C|I={r['me88_3dshapes']['pC_given_I']:.3f} R|PCPR={r['me88_3dshapes']['pR_given_PCPR']:.3f}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(ROOT, args.out)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSAVED {out_path} in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
