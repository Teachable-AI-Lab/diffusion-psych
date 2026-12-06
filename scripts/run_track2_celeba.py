"""Track 2B: Classic Factorial Categorization Experiments on Varied Real Human Faces (CelebA-6)
with the EXACT SAME fixed End-to-End RDM learner (RDM_KW; never retuned!) + 4 Baselines:

  Exp 2.4a: Medin & Schaffer (1978) Experiment 2 (4 binary facial attributes, VARIED fresh faces, N=24)
            Compared directly against human data (data_human/ms78_exp2_human.csv): Spearman rho + Item 7 > Item 4!
  Exp 2.4b: Shepard, Hovland & Jenkins (1961) Types I, II, IV, VI (3 binary facial attributes, VARIED fresh faces, N=16)
            Compared directly against human learning curves (data_human/shj_smith2004_human.csv)!
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import designs  # noqa: E402
from dpsych.rcg_adapter import load_rcg, rcg_reps  # noqa: E402
from dpsych.rdm_learner import EndToEndRDMLearner  # noqa: E402
from scripts.run_track2_imagenet import (  # noqa: E402
    RDM_KW,
    ContinuousCobwebEmb,
    EmbGCM,
    EmbMLP,
    EmbProto,
    mean_ci,
)

dev = torch.device("cuda")


def load_or_encode_celeba6(enc, max_per_cell=40):
    cp = os.path.join(ROOT, "results", "rcg_celeba6_128_z.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return z["Z"], z["B"]
    cz = np.load("/coc/flash10/ksingara3/data/celeba/cache_celeba6_c1200_img128_sh19_s0.npz")
    cF = np.asarray(cz["F"])
    cB = np.stack([
        (cF[:, 0] >= 2).astype(int),  # light hair
        (cF[:, 1] >= 2).astype(int),  # smiling
        (cF[:, 2] >= 1).astype(int),  # accessory (hat/glasses)
        (cF[:, 3] >= 1).astype(int),  # styled hair (wavy/bangs)
        cF[:, 4],                     # male
        cF[:, 5],                     # old
    ], axis=1)
    codes = (cB * (1 << np.arange(6))).sum(1)
    rng = np.random.default_rng(2027)
    picks = []
    for ci in range(64):
        pool = np.flatnonzero(codes == ci)
        take = rng.choice(pool, min(max_per_cell, len(pool)), replace=False)
        picks.extend(take.tolist())
    picks = np.array(picks)
    imgs = np.asarray(cz["X"][picks]).reshape(-1, 128, 128, 3)
    B_sel = cB[picks]
    del cz
    Z = rcg_reps(enc, imgs, dev, batch=128).squeeze(-1).squeeze(-1).cpu().numpy()
    np.savez(cp, Z=Z, B=B_sel)
    return Z, B_sel


def main():
    t0 = time.time()
    print("=== Track 2B: MS78 Exp 2 & SHJ Types I/II/IV/VI on Varied Real Human Faces (CelebA-6) ===", flush=True)
    rdm_eps, enc = load_rcg(dev, verbose=True)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    Z_all, B_all = load_or_encode_celeba6(enc, max_per_cell=40)
    print(f"Loaded CelebA-6 RCG embeddings: {Z_all.shape}", flush=True)

    # Use the 4 most salient, well-separated real-face attributes (from Part 2 audit: male, old, accessory, smiling)
    ATTR4 = [4, 5, 2, 1]  # male, old, accessory, smiling
    ATTR3 = [4, 5, 1]     # male, old, smiling

    def build_pools(attr_cols):
        """Returns train_pools, val_pools dicts mapping binary code tuple -> (N_k, 256) embeddings."""
        subB = B_all[:, attr_cols]
        tr_p, va_p = {}, {}
        for code in itertools.product((0, 1), repeat=len(attr_cols)):
            m = np.all(subB == np.array(code), axis=1)
            idx = np.flatnonzero(m)
            mid = max(1, int(0.7 * len(idx)))
            tr_p[code] = Z_all[idx[:mid]]
            va_p[code] = Z_all[idx[mid:]]
        return tr_p, va_p

    out = {"rdm_config": RDM_KW}

    # ==========================================================================
    # EXP 2.4a: Medin & Schaffer (1978) Exp 2 — Varied Real Human Faces (N=24)
    # ==========================================================================
    print("\n=== EXP 2.4a: Medin & Schaffer (1978) Exp 2 on Varied CelebA Real Faces (N=24) ===", flush=True)
    ms_des = designs.DESIGNS["ms78_exp2"]()
    ms_h = pd.read_csv(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv"), dtype={"Item": str})
    human_aconf = {r.Item: (r.Rating if r.Category == "A" else 7 - r.Rating) for r in ms_h.itertuples()}
    order = [i for i in ms_des.extra["human_order"] if i in human_aconf]
    tr4, va4 = build_pools(ATTR4)

    ms_res = {}
    for mname, mk in [
        ("rdm", lambda s, l: EndToEndRDMLearner(rdm_eps.mlp, ac, l, dev, seed=s, **RDM_KW)),
        ("cobweb", lambda s, l: ContinuousCobwebEmb(l)),
        ("gcm", lambda s, l: EmbGCM(l, 8.0)),
        ("prototype", lambda s, l: EmbProto(l, 8.0)),
        ("mlp", lambda s, l: EmbMLP(l, 3e-3, s)),
    ]:
        t_s = time.time()
        n_s = 24
        pa_items = {it.name: [] for it in ms_des.test}
        for s in range(n_s):
            rng = np.random.default_rng(6000 + s)
            perm = rng.permutation(4)
            flip = rng.integers(0, 2, size=4)
            L = mk(s, ("A", "B"))

            def map_code(code):
                c = [0] * 4
                for d_i, b in enumerate(code):
                    c[perm[d_i]] = b ^ int(flip[d_i])
                return tuple(c)

            # 16 training runs of the 9 training items (fresh real human face every trial!)
            for _ in range(16):
                for it_i in rng.permutation(len(ms_des.train)):
                    it = ms_des.train[it_i]
                    pool = tr4[map_code(it.code)]
                    z = torch.from_numpy(pool[rng.integers(len(pool))]).to(dev, dtype=torch.float32)
                    L.study(z, it.label, lab_context=False)
            # Test on held-out never-seen real human faces for all 16 test items (8 faces/item)
            for it in ms_des.test:
                vp = va4[map_code(it.code)]
                picks = rng.integers(len(vp), size=8)
                Zt = torch.from_numpy(vp[picks]).to(dev, dtype=torch.float32)
                pA = L.classify(Zt)[:, 0].mean()
                pa_items[it.name].append(float(pA))
        means = {k: float(np.mean(v)) for k, v in pa_items.items()}
        r_h = float(spearmanr([means[i] for i in order], [human_aconf[i] for i in order])[0])
        ms_res[mname] = {
            "spearman_human": r_h,
            "pA_7": means["7"], "pA_4": means["4"],
            "check_7_gt_4": bool(means["7"] > means["4"]),
            "pA_items": {k: mean_ci(v) for k, v in pa_items.items()},
        }
        print(f"  [{mname:10s}] ({time.time()-t_s:5.1f}s) Spearman vs human={r_h:.3f} | "
              f"P(A)7={means['7']:.3f} vs P(A)4={means['4']:.3f} (7>4: {means['7'] > means['4']})", flush=True)
    out["exp2_4a_ms78_exp2"] = ms_res

    # ==========================================================================
    # EXP 2.4b: SHJ (1961) Types I, II, IV, VI — Varied Real Human Faces (N=16)
    # ==========================================================================
    print("\n=== EXP 2.4b: Shepard, Hovland & Jenkins (1961) Types I, II, IV, VI on Varied CelebA (N=16) ===", flush=True)
    shj_h = pd.read_csv(os.path.join(ROOT, "data_human", "shj_smith2004_human.csv"))
    tr3, va3 = build_pools(ATTR3)
    shj_types = ["shj_type1", "shj_type2", "shj_type4", "shj_type6"]
    shj_res = {}

    for mname, mk in [
        ("rdm", lambda s, l: EndToEndRDMLearner(rdm_eps.mlp, ac, l, dev, seed=s, **RDM_KW)),
        ("cobweb", lambda s, l: ContinuousCobwebEmb(l)),
        ("gcm", lambda s, l: EmbGCM(l, 8.0)),
        ("prototype", lambda s, l: EmbProto(l, 8.0)),
        ("mlp", lambda s, l: EmbMLP(l, 3e-3, s)),
    ]:
        t_s = time.time()
        m_out = {}
        n_s = 12
        for tname in shj_types:
            des = designs.DESIGNS[tname]()
            curves = []
            for s in range(n_s):
                rng = np.random.default_rng(9000 + s)
                perm = rng.permutation(3)
                flip = rng.integers(0, 2, size=3)
                L = mk(s, ("A", "B"))

                def map3(code):
                    c = [0] * 3
                    for d_i, b in enumerate(code):
                        c[perm[d_i]] = b ^ int(flip[d_i])
                    return tuple(c)

                # Pre-build held-out probe batch (4 unseen faces per item = 32 faces)
                pr_z, pr_y = [], []
                for it in des.train:
                    vp = va3[map3(it.code)]
                    pr_z.append(vp[:4])
                    pr_y.extend([0 if it.label == "A" else 1] * len(vp[:4]))
                Z_pr = torch.from_numpy(np.concatenate(pr_z, 0)).to(dev, dtype=torch.float32)
                pr_y = np.array(pr_y)

                # 24 blocks of 16 trials (2 reps of 8 items) -> probe every 2 blocks (12 points matching Smith 2004!)
                acc_curve = []
                for blk in range(24):
                    seq = [i for i in range(8) for _ in range(2)]
                    for idx_i in rng.permutation(seq):
                        it = des.train[idx_i]
                        pool = tr3[map3(it.code)]
                        z = torch.from_numpy(pool[rng.integers(len(pool))]).to(dev, dtype=torch.float32)
                        L.study(z, it.label, lab_context=False)
                    if (blk + 1) % 2 == 0:
                        p = L.classify(Z_pr)
                        acc_curve.append(float(p[np.arange(len(pr_y)), pr_y].mean()))
                curves.append(acc_curve)
            mc = mean_ci(curves)
            err_sum = float(sum(1.0 - v for v in mc["mean"]))
            h_col = f"Type{tname[-1]}"
            r_h = float(spearmanr(mc["mean"], shj_h[h_col].values[:len(mc["mean"])])[0]) if h_col in shj_h.columns else float("nan")
            m_out[tname] = {"curve": mc, "error_sum": err_sum, "spearman_human": r_h}
        shj_res[mname] = m_out
        e1, e2, e4, e6 = [m_out[t]["error_sum"] for t in shj_types]
        print(f"  [{mname:10s}] ({time.time()-t_s:5.1f}s) Errors: I={e1:.2f}, II={e2:.2f}, IV={e4:.2f}, VI={e6:.2f} | "
              f"I<IV<VI: {e1 < e4 < e6} | II<IV: {e2 < e4}", flush=True)
    out["exp2_4b_shj"] = shj_res

    out_p = os.path.join(ROOT, "results", "track2_celeba_suite.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
