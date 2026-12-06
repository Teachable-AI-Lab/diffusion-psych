"""Fast CPU-only scientific runner (0 GPUs, ~40s):
  1. Continuous Cobweb <-> Unconditional RCG Depth-vs-Noise Alignment Matrix on 1,040 ImageNet val photos (5 seeds)
  2. Bootstrap & Mann-Whitney U significance tests for Track 1 Exp 1.1 (Corter-Gluck) & Exp 1.3 (Jolicoeur)
  3. Non-RDM Selective-Attention Causal SHJ check (Prototype, GCM, Cobweb +/- 256-d ALCOVE attention)
     on CelebA-6 real faces (canonical 8-face & varied-face regimes), plus attn_lr sensitivity check!
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from math import comb

import numpy as np
import torch
from scipy.stats import mannwhitneyu, spearmanr, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import designs  # noqa: E402
from scripts.run_track1_cobweb_bridge import (  # noqa: E402
    UnsupervisedCobwebTree,
    ari,
    heldout_cu_and_d,
)
from scripts.run_shj_attention_causal import (  # noqa: E402
    AttnContinuousCobweb,
    AttnGCM,
    AttnProto,
    mean_ci,
)


def main():
    t0 = time.time()
    print("=== CPU Neurosymbolic Check: Track 1 Cobweb Bridge + SHJ Attention (Non-RDM) ===", flush=True)

    # ---- PART 1: Track 1 Continuous Cobweb <-> RDM Alignment Matrix ----
    zf = np.load(os.path.join(ROOT, "results", "zw_basic_rcg_fine.npz"), allow_pickle=True)
    jf = json.load(open(os.path.join(ROOT, "results", "zw_basic_rcg_fine.json")))
    groups_fine = zf["groups"]
    lab_sub, lab_basic, lab_sup = zf["labels_sub"], zf["labels_basic"], zf["labels_sup"]
    t_ref = jf["t_ref"]
    Z_val = np.load(os.path.join(ROOT, "results", "rcg_taxo52_val_z.npy"))

    depths = list(range(0, 9))
    cob_seeds = 5
    cob_curve = {d: {"n_concepts": [], "CU_ho": [], "ari_sub": [], "ari_basic": [], "ari_sup": []} for d in depths}
    align_mat = np.zeros((len(depths), len(t_ref)), dtype=np.float64)
    BIRD_TYP = ["bald eagle", "robin", "goldfinch"]
    BIRD_ATYP = ["king penguin", "ostrich", "flamingo"]
    bird_mask = (lab_basic == "bird")
    cob_bird_merge = {b: [] for b in BIRD_TYP + BIRD_ATYP}

    for sd in range(cob_seeds):
        tree = UnsupervisedCobwebTree(D=Z_val.shape[1], prior_n=4.0, max_children=6, max_depth=8).fit(Z_val, seed=100 + sd)
        parts = []
        for di, d in enumerate(depths):
            part = tree.partition_at_depth(Z_val, d)
            parts.append(part)
            st = heldout_cu_and_d(Z_val, part, prior_n=2.0, seed=42)
            cob_curve[d]["n_concepts"].append(int(len(np.unique(part))))
            cob_curve[d]["CU_ho"].append(st["CU"])
            cob_curve[d]["ari_sub"].append(ari(part, lab_sub))
            cob_curve[d]["ari_basic"].append(ari(part, lab_basic))
            cob_curve[d]["ari_sup"].append(ari(part, lab_sup))
            for ti in range(len(t_ref)):
                align_mat[di, ti] += ari(part, groups_fine[ti]) / cob_seeds
        best_bd = max(depths[1:], key=lambda d: cob_curve[d]["ari_basic"][-1])
        pb = parts[best_bd]
        for b in BIRD_TYP + BIRD_ATYP:
            bm = (lab_sub == b)
            mrg = sum(1.0 for idx in np.flatnonzero(bm) if ((pb == pb[idx]) & bird_mask & (lab_sub != b)).sum() > 0)
            cob_bird_merge[b].append(mrg / bm.sum())

    cob_summary = []
    print("\n--- Continuous Cobweb Depth vs Unconditional RCG Noise Alignment (1,040 ImageNet Val) ---", flush=True)
    for di, d in enumerate(depths):
        row = {
            "depth": d,
            "n_concepts": float(np.mean(cob_curve[d]["n_concepts"])),
            "CU_ho": float(np.mean(cob_curve[d]["CU_ho"])),
            "ari_sub": float(np.mean(cob_curve[d]["ari_sub"])),
            "ari_basic": float(np.mean(cob_curve[d]["ari_basic"])),
            "ari_sup": float(np.mean(cob_curve[d]["ari_sup"])),
            "best_rdm_t": int(t_ref[int(np.argmax(align_mat[di]))]),
            "best_rdm_ari": float(np.max(align_mat[di])),
        }
        cob_summary.append(row)
        print(f"  depth={d}: K={row['n_concepts']:5.1f}  CU={row['CU_ho']:.3f}  "
              f"ARI_sub={row['ari_sub']:.3f}  ARI_bas={row['ari_basic']:.3f}  "
              f"best_RDM_t={row['best_rdm_t']:3d} (ARI={row['best_rdm_ari']:.3f})", flush=True)

    d_nz = [r["depth"] for r in cob_summary if r["depth"] >= 1]
    t_best = [r["best_rdm_t"] for r in cob_summary if r["depth"] >= 1]
    rho_dt, p_dt = spearmanr(d_nz, t_best)
    print(f"  Spearman(Cobweb depth, best-matching RDM t) = {rho_dt:.3f} (p={p_dt:.4f})", flush=True)
    print("  Cobweb Jolicoeur bird merge @ basic depth:", {k: round(float(np.mean(v)), 3) for k, v in cob_bird_merge.items()}, flush=True)

    # ---- PART 2: Exp 1.1 & 1.3 Bootstrap & Mann-Whitney Stats ----
    pmi_sub = heldout_cu_and_d(Z_val, lab_sub)["pmi_per_item"]
    pmi_bas = heldout_cu_and_d(Z_val, lab_basic)["pmi_per_item"]
    pmi_sup = heldout_cu_and_d(Z_val, lab_sup)["pmi_per_item"]
    def cg_from_pmi(pmi_arr, part, idxs):
        p_sub, v_sub = part[idxs], pmi_arr[idxs]
        N_s = len(idxs)
        uniq, cnts = np.unique(p_sub, return_counts=True)
        return float(np.mean([(c / N_s) * float(v_sub[p_sub == g].mean()) for g, c in zip(uniq, cnts) if c >= 2]))
    rng_b = np.random.default_rng(2027)
    d_bsup, d_bsub = [], []
    for _ in range(1000):
        bi = rng_b.integers(0, len(Z_val), size=len(Z_val))
        cb, cs, cu = cg_from_pmi(pmi_bas, lab_basic, bi), cg_from_pmi(pmi_sup, lab_sup, bi), cg_from_pmi(pmi_sub, lab_sub, bi)
        d_bsup.append(cb - cs); d_bsub.append(cb - cu)
    print(f"\n  Exp 1.1 Corter-Gluck bootstrap (n=1000): P(Basic<=Sup)={np.mean(np.array(d_bsup)<=0):.4f}, P(Basic<=Sub)={np.mean(np.array(d_bsub)<=0):.4f}", flush=True)
    item_gap = pmi_sub - pmi_bas
    u_it, p_uit = mannwhitneyu(item_gap[np.isin(lab_sub, BIRD_ATYP)], item_gap[np.isin(lab_sub, BIRD_TYP)], alternative="greater")
    print(f"  Exp 1.3 Jolicoeur photo-level (60 vs 60) MWU U={u_it:.1f}, p={p_uit:.2e}", flush=True)

    # ---- PART 3: Non-RDM SHJ Selective Attention Causal Check ----
    print("\n--- Part 3: SHJ Selective Attention (Non-RDM Models on CelebA-6) ---", flush=True)
    cz = np.load(os.path.join(ROOT, "results", "rcg_celeba6_128_z.npz"))
    Z_all, B_all = cz["Z"], cz["B"]
    ATTR3 = [4, 2, 1]  # Male, Accessory, Smiling
    subB = B_all[:, ATTR3]
    tr3, va3 = {}, {}
    for code in itertools.product((0, 1), repeat=3):
        idx = np.flatnonzero(np.all(subB == np.array(code), axis=1))
        mid = max(1, int(0.7 * len(idx)))
        tr3[code] = Z_all[idx[:mid]]
        va3[code] = Z_all[idx[mid:]]

    shj_types = ["shj_type1", "shj_type2", "shj_type4", "shj_type6"]
    n_subj, n_blocks, probe_every = 12, 24, 2
    models = [
        ("prototype_iso",  lambda s, l: AttnProto(l, attn_lr=0.0)),
        ("prototype_attn", lambda s, l: AttnProto(l, attn_lr=0.20, attn_wd=1e-2)),
        ("gcm_iso",        lambda s, l: AttnGCM(l, c_sens=8.0, attn_lr=0.0)),
        ("gcm_attn",       lambda s, l: AttnGCM(l, c_sens=8.0, attn_lr=0.20, attn_wd=1e-2)),
        ("gcm_attn_hi",    lambda s, l: AttnGCM(l, c_sens=12.0, attn_lr=0.50, attn_wd=5e-3)),
        ("cobweb_iso",     lambda s, l: AttnContinuousCobweb(l, attn_lr=0.0)),
        ("cobweb_attn",    lambda s, l: AttnContinuousCobweb(l, attn_lr=0.20, attn_wd=1e-2)),
        ("cobweb_attn_hi", lambda s, l: AttnContinuousCobweb(l, attn_lr=0.50, attn_wd=5e-3)),
    ]

    shj_out = {}
    for regime in ("canonical_8faces", "varied_faces"):
        print(f"\n  [Regime: {regime}]", flush=True)
        shj_out[regime] = {}
        for mname, mk in models:
            subj_errs = {}
            for tname in shj_types:
                des = designs.DESIGNS[tname]()
                es = []
                for s in range(n_subj):
                    rng = np.random.default_rng(9000 + s + 100 * shj_types.index(tname))
                    perm = rng.permutation(3); flip = rng.integers(0, 2, size=3)
                    L = mk(s, ("A", "B"))
                    def map3(code):
                        c = [0, 0, 0]
                        for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                        return tuple(c)
                    canon_map = {it.code: tr3[map3(it.code)][rng.integers(len(tr3[map3(it.code)]))] for it in des.train} if regime == "canonical_8faces" else {}
                    pr_z, pr_y = [], []
                    for it in des.test:
                        if regime == "canonical_8faces":
                            pr_z.append(canon_map[it.code][None, :]); pr_y.append(0 if it.label == "A" else 1)
                        else:
                            vp = va3[map3(it.code)]; pr_z.append(vp[rng.integers(len(vp), size=6)]); pr_y.extend([0 if it.label == "A" else 1] * 6)
                    Z_pr = torch.from_numpy(np.concatenate(pr_z, 0).astype(np.float32))
                    pr_y = np.array(pr_y)
                    sc = []
                    for blk in range(n_blocks):
                        for it_i in rng.permutation(len(des.train)):
                            it = des.train[it_i]
                            z_np = canon_map[it.code] if regime == "canonical_8faces" else tr3[map3(it.code)][rng.integers(len(tr3[map3(it.code)]))]
                            L.study(torch.from_numpy(z_np.astype(np.float32)), it.label)
                        if (blk + 1) % probe_every == 0:
                            probs = L.classify(Z_pr)
                            sc.append(float(probs[np.arange(len(pr_y)), pr_y].mean()))
                    es.append(float(np.sum(1.0 - np.array(sc))))
                subj_errs[tname] = np.array(es)
            t24, p24 = ttest_rel(subj_errs["shj_type2"], subj_errs["shj_type4"])
            e1, e2, e4, e6 = [float(subj_errs[k].mean()) for k in shj_types]
            shj_out[regime][mname] = {"I": e1, "II": e2, "IV": e4, "VI": e6, "t_II_IV": float(t24), "p_II_IV": float(p24)}
            print(f"    {mname:15s}: I={e1:.2f}  II={e2:.2f}  IV={e4:.2f}  VI={e6:.2f}  | II<IV={e2<e4} (t={t24:+.2f}, p={p24:.4f})", flush=True)

    res = {
        "cobweb_depth_curve": cob_summary,
        "cobweb_rdm_ari_matrix": align_mat.tolist(),
        "depth_vs_noise_spearman": {"rho": float(rho_dt), "p": float(p_dt)},
        "cobweb_jolicoeur_merge": {k: float(np.mean(v)) for k, v in cob_bird_merge.items()},
        "shj_non_rdm": shj_out,
    }
    out_p = os.path.join(ROOT, "results", "cpu_neurosymbolic_checks.json")
    json.dump(res, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
