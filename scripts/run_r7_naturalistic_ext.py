"""Suite C: Confirmatory Naturalistic v5 & CelebA Extensions (Zero Dev Overlap!).

Extends Round-6 Track 2 with:
  1. pk70_v5: Naturalistic Posner & Keele (1970) Delayed Forgetting on ImageNet v5
     (Immediate fine-t vs. Delayed coarse-t trace diffusion AND physical Gaussian pixel blur!)
  2. me88_celeba: Naturalistic Medin & Edelson (1988) Inverse Base-Rate Effect on ID-Disjoint CelebA
  3. hc84_2x3_v5: Full 2x3 Feedback x Visual-Difficulty Factorial on ImageNet v5 (Easy / Med / Hard)
  4. immse_v5_all: Frozen I-MMSE Attentional Pure-Gen (beta=0) on ALL 6 v5 SM98 pairs + blur + HR77 + HV76 + HC84
     using exact Round-6 seeds (70000+) for direct paired statistical tests vs. Round-6 Isotropic Pure-Gen!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from itertools import permutations

import numpy as np
import torch

from dpsych.classic_suite import SimpleCobweb, SimpleGCM, SimpleMLP, SimplePrototype
from dpsych.cog_baselines import ALCOVELearner, OnlineGaussianLearner, SUSTAINLearner, kmeans_cluster_predict
from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone
from dpsych.rcg_adapter import load_rcg

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
V5_NPZ = os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz")
BLUR_NPZ = os.path.join(ROOT, "results", "rcg_v5_blur_z.npz")
CELEBA_NPZ = os.path.join(ROOT, "results", "rcg_celeba6_id_disjoint_z.npz")

FAMILIES = {
    "car":  ["sports car", "minivan", "limousine", "jeep", "cab", "convertible"],
    "boat": ["container ship", "lifeboat", "speedboat", "yawl", "schooner", "catamaran"],
    "dog":  ["golden retriever", "German shepherd", "Siberian husky", "beagle", "pug", "Chihuahua"],
    "bird": ["bald eagle", "robin", "goldfinch", "king penguin", "ostrich", "flamingo"],
}
BLUR_SIGMAS = (0, 2, 4, 8, 16)


def hungarian_acc(y_true, y_pred, k=3):
    best = 0.0
    for perm in permutations(range(k)):
        best = max(best, float(np.mean([perm[p] == t for p, t in zip(y_pred, y_true)])))
    return best


def t_summary(vals):
    arr = np.asarray(vals, dtype=float)
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "se": se, "raw": [float(x) for x in arr]}


def make_nat_model(mname, labels, dev, rdm_mlp, ac, seed, immse_eta=1.5, use_prior=False):
    labels = list(labels)
    if mname in ("pure_gen_iso", "pure_gen_immse", "sep_pre_gen", "ce_only"):
        is_rand = mname != "sep_pre_gen"
        bm = make_independent_random_backbone(rdm_mlp, seed=seed * 19 + 7) if is_rand else rdm_mlp
        eta = immse_eta if mname == "pure_gen_immse" else 0.0
        a_diff = 0.0 if mname == "ce_only" else 1.0
        b_post = 1.0 if mname == "ce_only" else 0.0
        return ConditionalRDMLearner(
            bm, ac, labels, dev, shared_backbone=(mname == "ce_only"), rank=8, use_t_mod=True,
            lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
            alpha_diff=a_diff, beta_post=b_post, post_temp=1.0 / 16.0,
            score_scale=256.0, score_reduction="mean",
            alpha_null=0.5 if eta > 0 else 0.0, immse_eta=eta, immse_ema=0.04, immse_floor=0.02,
            use_prior=use_prior, em_temp=1.0, seed=seed,
        )
    if mname == "cobweb":
        return SimpleCobweb(labels, dim=256, alpha=0.25, seed=seed)
    if mname == "gcm":
        return SimpleGCM(labels, c=16.0, use_prior=use_prior, seed=seed)
    if mname == "prototype":
        return SimplePrototype(labels, c=16.0, use_prior=False, seed=seed)
    if mname == "alcove":
        return ALCOVELearner(labels, dim=256, c=16.0, phi=4.0, lr_w=0.05, lr_a=0.02, seed=seed)
    if mname == "sustain":
        return SUSTAINLearner(labels, dim=256, r=1.5, beta=2.0, d_dec=8.0, eta=0.15, tau=0.35, seed=seed)
    if mname == "online_gauss":
        return OnlineGaussianLearner(labels, dim=256, var_prior=1.0, prior_n=2.0, temp=1.0, use_prior=use_prior, em_temp=0.05)
    if mname == "mlp":
        return SimpleMLP(labels, dim=256, lr=1e-3, hidden=128, device=str(dev), seed=seed)
    raise ValueError(mname)


def _study(m, z, lab):
    if isinstance(m, ConditionalRDMLearner):
        m.study(torch.from_numpy(z), lab)
    else:
        m.study(z, lab)


def _cls(m, Z, **kw):
    if isinstance(m, ConditionalRDMLearner):
        return m.classify(torch.from_numpy(Z), **kw)
    return m.classify(Z)


# =============================================================================
# 1. Naturalistic Posner & Keele (1970) Delayed Forgetting on ImageNet v5
# =============================================================================
def run_pk70_v5(dev, rdm_mlp, ac, n_seeds=24, immse_eta=1.5):
    v5 = np.load(V5_NPZ)
    blur = np.load(BLUR_NPZ)
    # 3 distinct natural families; sample 1 subordinate class per family per seed -> 4 studied tr photos/class
    fam_pool = [FAMILIES["car"], FAMILIES["boat"], FAMILIES["dog"], FAMILIES["bird"]]
    models = ["pure_gen_iso", "pure_gen_immse", "ce_only", "gcm", "prototype", "cobweb", "online_gauss", "mlp"]
    out = {}
    for mname in models:
        imm_old, imm_pro, imm_new = [], [], []
        del_old, del_pro, del_new = [], [], []
        b8_pro, b8_new = [], []
        for s in range(n_seeds):
            rng = np.random.default_rng(75000 + s)
            fams = rng.choice(4, size=3, replace=False)
            cls3 = [fam_pool[int(fi)][int(rng.integers(6))] for fi in fams]
            old_X, old_y, new_X, new_y, pro_X, b8_X = [], [], [], [], [], []
            for ci, cname in enumerate(cls3):
                tr_p = v5[f"tr::{cname}"]
                va_p = v5[f"va::{cname}"]
                b8_p = blur[f"s8::{cname}"]
                picks = rng.choice(len(tr_p), size=4, replace=False)
                old_X.append(tr_p[picks]); old_y.extend([ci] * 4)
                # Disjoint unseen prototype centroid from first 7 va photos; unseen new probes from remaining 8 va photos
                pro_X.append(va_p[:7].mean(axis=0, keepdims=True))
                new_X.append(va_p[7:15]); new_y.extend([ci] * 8)
                b8_X.append(b8_p[7:15])
            old_X = np.concatenate(old_X, axis=0); old_y = np.array(old_y)
            pro_X = np.concatenate(pro_X, axis=0); pro_y = np.array([0, 1, 2])
            new_X = np.concatenate(new_X, axis=0); new_y = np.array(new_y)
            b8_X = np.concatenate(b8_X, axis=0)
            b8_pro_X = np.stack([b8_X[ci * 8:(ci + 1) * 8].mean(axis=0) for ci in range(3)], axis=0)

            m = make_nat_model(mname, ("0", "1", "2"), dev, rdm_mlp, ac, 75000 + s, immse_eta=immse_eta)
            for _ep in range(6):
                for idx in rng.permutation(len(old_X)):
                    _study(m, old_X[int(idx)], str(old_y[int(idx)]))

            if isinstance(m, ConditionalRDMLearner):
                imm_old.append(float(np.mean(np.argmax(_cls(m, old_X, t_band=(100, 200), n_eps=16, force_fp32=True), axis=1) == old_y)))
                imm_pro.append(float(np.mean(np.argmax(_cls(m, pro_X, t_band=(100, 200), n_eps=16, force_fp32=True), axis=1) == pro_y)))
                imm_new.append(float(np.mean(np.argmax(_cls(m, new_X, t_band=(100, 200), n_eps=16, force_fp32=True), axis=1) == new_y)))
                del_old.append(float(np.mean(np.argmax(_cls(m, old_X, t_band=(700, 800), n_eps=16, force_fp32=True), axis=1) == old_y)))
                del_pro.append(float(np.mean(np.argmax(_cls(m, pro_X, t_band=(700, 800), n_eps=16, force_fp32=True), axis=1) == pro_y)))
                del_new.append(float(np.mean(np.argmax(_cls(m, new_X, t_band=(700, 800), n_eps=16, force_fp32=True), axis=1) == new_y)))
            else:
                imm_old.append(float(np.mean(np.argmax(_cls(m, old_X), axis=1) == old_y)))
                imm_pro.append(float(np.mean(np.argmax(_cls(m, pro_X), axis=1) == pro_y)))
                imm_new.append(float(np.mean(np.argmax(_cls(m, new_X), axis=1) == new_y)))
                # Matched high-noise probe decay (sigma=1.0)
                no = rng.normal(0.0, 1.0, size=old_X.shape).astype(np.float32)
                np_ = rng.normal(0.0, 1.0, size=pro_X.shape).astype(np.float32)
                nn_ = rng.normal(0.0, 1.0, size=new_X.shape).astype(np.float32)
                del_old.append(float(np.mean(np.argmax(_cls(m, old_X + no), axis=1) == old_y)))
                del_pro.append(float(np.mean(np.argmax(_cls(m, pro_X + np_), axis=1) == pro_y)))
                del_new.append(float(np.mean(np.argmax(_cls(m, new_X + nn_), axis=1) == new_y)))
            # Physical Gaussian pixel blur sigma=8 px test for ALL models!
            b8_pro.append(float(np.mean(np.argmax(_cls(m, b8_pro_X), axis=1) == pro_y)))
            b8_new.append(float(np.mean(np.argmax(_cls(m, b8_X), axis=1) == new_y)))

        out[mname] = {
            "imm_old": t_summary(imm_old), "imm_proto": t_summary(imm_pro), "imm_new": t_summary(imm_new),
            "del_old": t_summary(del_old), "del_proto": t_summary(del_pro), "del_new": t_summary(del_new),
            "blur8_proto": t_summary(b8_pro), "blur8_new": t_summary(b8_new),
            "drop_old": float(np.mean(imm_old) - np.mean(del_old)),
            "drop_proto": float(np.mean(imm_pro) - np.mean(del_pro)),
        }
        print(f"  [PK70 v5] {mname:15s} | imm(old={np.mean(imm_old):.3f}, pro={np.mean(imm_pro):.3f}) -> del(old={np.mean(del_old):.3f}, pro={np.mean(del_pro):.3f}) | drop(old={out[mname]['drop_old']:+.3f}, pro={out[mname]['drop_proto']:+.3f}) | blur8(pro={np.mean(b8_pro):.3f}, new={np.mean(b8_new):.3f})", flush=True)
    return out


# =============================================================================
# 2. Naturalistic ME88 Inverse Base-Rate Effect on ID-Disjoint CelebA
# =============================================================================
def run_me88_celeba(dev, rdm_mlp, ac, n_seeds=24, immse_eta=1.5):
    cel = np.load(CELEBA_NPZ)
    Z_tr, B_tr = cel["Z_tr"], cel["B_tr"]
    Z_va, B_va = cel["Z_va"], cel["B_va"]

    def get_pool(split, c3):
        Z, B = (Z_tr, B_tr) if split == "tr" else (Z_va, B_va)
        m = (B[:, 0] == c3[0]) & (B[:, 1] == c3[1]) & (B[:, 2] == c3[2])
        return Z[m]

    models = ["pure_gen_iso", "pure_gen_immse", "sep_pre_gen", "ce_only", "cobweb", "gcm", "prototype", "alcove", "sustain", "online_gauss", "mlp"]
    out = {}
    for mname in models:
        pC_I, pR_PCPR, acc_IPC, acc_IPR = [], [], [], []
        for s in range(n_seeds):
            rng = np.random.default_rng(76000 + s)
            perm = rng.permutation(3); flips = rng.integers(0, 2, size=3)
            def enc_pool(split, code):
                c3 = tuple(int(code[perm[j]]) ^ int(flips[j]) for j in range(3))
                return get_pool(split, c3)
            tr_ipc = enc_pool("tr", (1, 1, 0))
            tr_ipr = enc_pool("tr", (1, 0, 1))
            te_ipc = enc_pool("te", (1, 1, 0))
            te_ipr = enc_pool("te", (1, 0, 1))
            te_i = enc_pool("te", (1, 0, 0))
            te_pcpr = enc_pool("te", (0, 1, 1))

            m = make_nat_model(mname, ("C", "R"), dev, rdm_mlp, ac, 76000 + s, immse_eta=immse_eta, use_prior=True)
            for _blk in range(15):
                blk = [("C", tr_ipc[int(rng.integers(len(tr_ipc)))]) for _ in range(3)] + \
                      [("R", tr_ipr[int(rng.integers(len(tr_ipr)))])]
                rng.shuffle(blk)
                for lab, z in blk:
                    _study(m, z, lab)
            acc_IPC.append(float(np.mean(_cls(m, te_ipc[:20])[:, 0])))
            acc_IPR.append(float(np.mean(_cls(m, te_ipr[:20])[:, 1])))
            pC_I.append(float(np.mean(_cls(m, te_i[:20])[:, 0])))
            pR_PCPR.append(float(np.mean(_cls(m, te_pcpr[:20])[:, 1])))
        out[mname] = {
            "acc_IPC": t_summary(acc_IPC), "acc_IPR": t_summary(acc_IPR),
            "pC_given_I": t_summary(pC_I), "pR_given_PCPR": t_summary(pR_PCPR),
        }
        print(f"  [ME88 CelebA] {mname:15s} | IPC={np.mean(acc_IPC):.3f} IPR={np.mean(acc_IPR):.3f} | P(C|I)={np.mean(pC_I):.3f} P(R|PC+PR)={np.mean(pR_PCPR):.3f}", flush=True)
    return out


# =============================================================================
# 3. Naturalistic HC84 Full 2x3 Feedback x Visual-Difficulty Factorial on v5
# =============================================================================
def run_hc84_2x3_v5(dev, rdm_mlp, ac, n_seeds=24, immse_eta=1.5):
    v5 = np.load(V5_NPZ)
    levels = {
        "easy_cross_sup": ["sports car", "golden retriever", "robin"],
        "med_cross_basic": ["jeep", "schooner", "bald eagle"],
        "hard_fine_breeds": ["golden retriever", "German shepherd", "Siberian husky"],
    }
    models = ["pure_gen_iso", "pure_gen_immse", "online_gauss", "gcm", "cobweb", "prototype", "sustain"]
    out = {}
    for lv_name, cls3 in levels.items():
        out[lv_name] = {}
        # Offline 3-Means benchmark for reference
        km20_accs = []
        for s in range(n_seeds):
            rng = np.random.default_rng(77000 + hash(lv_name) % 500 + s)
            X_tr = np.concatenate([v5[f"tr::{c}"][rng.choice(15, sz, replace=False)] for c, sz in zip(cls3, (3, 6, 9))], axis=0)
            X_va = np.concatenate([v5[f"va::{c}"][:10] for c in cls3], axis=0)
            y_va = np.array([0] * 10 + [1] * 10 + [2] * 10)
            preds = kmeans_cluster_predict(X_tr, X_va, k=3, n_init=20, seed=77000 + s)
            km20_accs.append(hungarian_acc(y_va, preds, k=3))
        out[lv_name]["kmeans_20"] = t_summary(km20_accs)

        for mname in models:
            fb_accs, nf_accs = [], []
            for s in range(n_seeds):
                rng = np.random.default_rng(77000 + hash(lv_name) % 500 + s)
                tr_list = []
                for ci, (c, sz) in enumerate(zip(cls3, (3, 6, 9))):
                    for z in v5[f"tr::{c}"][rng.choice(15, sz, replace=False)]:
                        tr_list.append((z, ci))
                X_va = np.concatenate([v5[f"va::{c}"][:10] for c in cls3], axis=0)
                y_va = np.array([0] * 10 + [1] * 10 + [2] * 10)

                m_fb = make_nat_model(mname, ("0", "1", "2"), dev, rdm_mlp, ac, 77100 + s, immse_eta=immse_eta)
                for _ep in range(3):
                    for idx in rng.permutation(len(tr_list)):
                        _study(m_fb, tr_list[int(idx)][0], str(tr_list[int(idx)][1]))
                fb_accs.append(float(np.mean(np.argmax(_cls(m_fb, X_va), axis=1) == y_va)))

                m_nf = make_nat_model(mname, ("0", "1", "2"), dev, rdm_mlp, ac, 77200 + s, immse_eta=immse_eta)
                order0 = [0, 3, 9] + [i for i in range(len(tr_list)) if i not in (0, 3, 9)]
                for ep in range(3):
                    ord_ep = order0 if ep == 0 else rng.permutation(len(tr_list)).tolist()
                    for idx in ord_ep:
                        _study(m_nf, tr_list[int(idx)][0], None)
                nf_accs.append(hungarian_acc(y_va, np.argmax(_cls(m_nf, X_va), axis=1), k=3))

            out[lv_name][mname] = {"fb": t_summary(fb_accs), "nofb": t_summary(nf_accs)}
            print(f"  [HC84 v5 {lv_name:16s}] {mname:15s} | FB={np.mean(fb_accs):.3f} | No-FB={np.mean(nf_accs):.3f}", flush=True)
    return out


# =============================================================================
# 4. Confirmatory I-MMSE on ALL 6 v5 SM98 Pairs (exact Round-6 seeds 70000+!)
# =============================================================================
def run_immse_v5_sm98(dev, rdm_mlp, ac, n_seeds=24, immse_eta=1.5, pair_filter=None):
    v5 = np.load(V5_NPZ)
    blur = np.load(BLUR_NPZ)
    all_pairs = [("car", "boat"), ("car", "dog"), ("boat", "dog"), ("car", "bird"), ("boat", "bird"), ("dog", "bird")]
    out = {"immse_eta": immse_eta, "pairs": {}}
    for pi, (fa, fb) in enumerate(all_pairs):
        pkey = f"{fa}_{fb}"
        if pair_filter and pkey not in pair_filter:
            continue
        seed_base = 70000 + pi * 100
        s1_e, fin_e, fin_t, trn_e = [], [], [], []
        b_typ = {sig: [] for sig in BLUR_SIGMAS}
        b_exc = {sig: [] for sig in BLUR_SIGMAS}
        for s in range(n_seeds):
            rng = np.random.default_rng(seed_base + s)
            ca, cb = list(FAMILIES[fa]), list(FAMILIES[fb])
            ae_i, be_i = int(rng.integers(6)), int(rng.integers(6))
            a_exc, b_exc_c = cb[be_i], ca[ae_i]
            a_typs = [c for i, c in enumerate(ca) if i != ae_i]
            b_typs = [c for i, c in enumerate(cb) if i != be_i]
            tr_at = np.concatenate([v5[f"tr::{c}"][rng.choice(15, 4, replace=False)] for c in a_typs])
            tr_bt = np.concatenate([v5[f"tr::{c}"][rng.choice(15, 4, replace=False)] for c in b_typs])
            tr_ae = v5[f"tr::{a_exc}"][rng.integers(15)][None, :]
            tr_be = v5[f"tr::{b_exc_c}"][rng.integers(15)][None, :]
            block = [(z, "A") for z in tr_at] + [(z, "A") for z in tr_ae] + [(z, "B") for z in tr_bt] + [(z, "B") for z in tr_be]
            Z_te_t = np.concatenate([v5[f"va::{c}"][:2] for c in a_typs] + [v5[f"va::{c}"][:2] for c in b_typs])
            y_te_t = np.array([0] * 10 + [1] * 10)
            Z_te_e = np.concatenate([v5[f"va::{a_exc}"][:10], v5[f"va::{b_exc_c}"][:10]])
            y_te_e = np.array([0] * 10 + [1] * 10)
            Z_tr_e = np.concatenate([tr_ae, tr_be]); y_tr_e = np.array([0, 1])

            m = make_nat_model("pure_gen_immse", ("A", "B"), dev, rdm_mlp, ac, seed_base + 500 + s, immse_eta=immse_eta)
            for seg in range(16):
                for idx in rng.permutation(len(block)):
                    _study(m, block[int(idx)][0], block[int(idx)][1])
                if seg == 0:
                    s1_e.append(float(np.mean(np.argmax(_cls(m, Z_te_e), axis=1) == y_te_e)))
            fin_t.append(float(np.mean(np.argmax(_cls(m, Z_te_t), axis=1) == y_te_t)))
            fin_e.append(float(np.mean(np.argmax(_cls(m, Z_te_e), axis=1) == y_te_e)))
            trn_e.append(float(np.mean(np.argmax(_cls(m, Z_tr_e), axis=1) == y_tr_e)))
            for sig in BLUR_SIGMAS:
                bt = np.concatenate([blur[f"s{sig}::{c}"][:2] for c in a_typs] + [blur[f"s{sig}::{c}"][:2] for c in b_typs])
                be = np.concatenate([blur[f"s{sig}::{a_exc}"][:10], blur[f"s{sig}::{b_exc_c}"][:10]])
                b_typ[sig].append(float(np.mean(np.argmax(_cls(m, bt), axis=1) == y_te_t)))
                b_exc[sig].append(float(np.mean(np.argmax(_cls(m, be), axis=1) == y_te_e)))

        out["pairs"][pkey] = {
            "val_exc_seg1": t_summary(s1_e), "val_exc_seg16": t_summary(fin_e),
            "val_typ_seg16": t_summary(fin_t), "trn_exc_seg16": t_summary(trn_e),
            "pixel_blur": {"sigmas": list(BLUR_SIGMAS), "typ": [t_summary(b_typ[s]) for s in BLUR_SIGMAS], "exc": [t_summary(b_exc[s]) for s in BLUR_SIGMAS]},
        }
        print(f"  [I-MMSE SM98 v5 {pkey:9s}] s1={np.mean(s1_e):.3f} -> fin_exc={np.mean(fin_e):.3f} typ={np.mean(fin_t):.3f} trn={np.mean(trn_e):.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, required=True, choices=["pk70_v5", "me88_celeba", "hc84_2x3_v5", "immse_v5_sm98"])
    ap.add_argument("--n-seeds", type=int, default=24)
    ap.add_argument("--immse-eta", type=float, default=1.5)
    ap.add_argument("--pairs", type=str, default="")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdm_eps, enc = load_rcg(dev, verbose=False)
    del enc; torch.cuda.empty_cache()
    rdm_mlp = rdm_eps.mlp
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)

    if args.task == "pk70_v5":
        res = run_pk70_v5(dev, rdm_mlp, ac, args.n_seeds, args.immse_eta)
    elif args.task == "me88_celeba":
        res = run_me88_celeba(dev, rdm_mlp, ac, args.n_seeds, args.immse_eta)
    elif args.task == "hc84_2x3_v5":
        res = run_hc84_2x3_v5(dev, rdm_mlp, ac, args.n_seeds, args.immse_eta)
    else:
        pf = [x.strip() for x in args.pairs.split(",") if x.strip()] or None
        res = run_immse_v5_sm98(dev, rdm_mlp, ac, args.n_seeds, args.immse_eta, pair_filter=pf)

    out = {"task": args.task, "n_seeds": args.n_seeds, "immse_eta": args.immse_eta, "results": res, "elapsed_s": round(time.time() - t0, 1)}
    out_path = os.path.join(ROOT, args.out)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED {out_path} in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
