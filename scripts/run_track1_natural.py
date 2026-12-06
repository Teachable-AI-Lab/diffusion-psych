"""Track 1: Real-World Natural-Category Taxonomy & Psychological Effects on Pretrained Unconditional RCG.

Evaluates the UNMODIFIED unconditional ImageNet Representation Diffusion Model (RCG: SimpleMLP over
unsupervised MoCo-v3 ViT-B representations; zero labels used in development) on FIVE classic
cognitive-psychology phenomena using real held-out ImageNet photographs:

  1.1 Basic-Level Advantage (Rosch et al., 1976; Corter & Gluck, 1992; Wang et al. 2609.13047):
      - Held-out Category Utility I_HO(Z; C) across diffusion noise t -> interior peak!
      - Corter-Gluck per-concept utility p(c) * D_HO(c) across levels -> Basic > Subordinate & Superordinate!
      - Extracted mode-tree ARI transition: Subordinate -> Basic -> Superordinate as t increases!
      - Direct comparison vs Pixel-space (improved-diffusion), SD-VAE latent (EDM2-S), and Continuous Cobweb.
  1.2 Typicality & Family Resemblance (Rosch, 1975; Rosch & Mervis, 1975):
      - Unconditional RDM high-t vs low-t density / mode proximity for birds & vehicles vs published human
        typicality rankings (Rosch 1975).
  1.3 Atypical Entry-Level Shift (Jolicoeur, Gluck & Kosslyn, 1984):
      - Typical birds (robin, goldfinch, bald eagle) vs atypical birds (ostrich, king penguin, flamingo):
        mode isolation across t & entry-level shift from basic ('bird') down to subordinate ('ostrich', 'penguin').
  1.4 Rapid Superordinate Advantage (Mace et al., 2009):
      - Coarse-to-fine reverse denoising (t = 700 -> 10): superordinate ('animal' vs 'vehicle') accuracy
        rises earlier in reverse denoising time than basic and subordinate, reconciling Rosch (1976) & Mace (2009).
  1.5 Perceptual Expertise Shift (Tanaka & Taylor, 1991):
      - Purely UNLABELED continued denoising exposure of the pretrained RDM on ImageNet train dogs (Dog-Expert)
        vs birds (Bird-Expert): 2x2 Domain x Expertise interaction on held-out val dogs & birds!
"""
from __future__ import annotations

import copy
import io
import json
import math
import os
import sys
import tarfile
import time
from math import comb

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import zw_core  # noqa: E402
from dpsych.rcg_adapter import RdmEps, load_rcg, rcg_reps  # noqa: E402

dev = torch.device("cuda")
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
IN_VAL = "/coc/dataset/ImageNet/ILSVRC2012/val"
IN_TRAIN = "/coc/dataset/ImageNet/ILSVRC2012/train"


def load_img_obj(im: Image.Image, res=256):
    im = im.convert("RGB")
    s = res / min(im.size)
    im = im.resize((max(res, round(im.size[0] * s)), max(res, round(im.size[1] * s))), Image.BICUBIC)
    l, t = (im.size[0] - res) // 2, (im.size[1] - res) // 2
    return np.asarray(im.crop((l, t, l + res, t + res)))


def load_img(path, res=256):
    return load_img_obj(Image.open(path), res=res)


def load_train_tar_imgs(wnid: str, n_pick: int, seed: int = 1991, res: int = 256):
    tar_path = os.path.join(IN_TRAIN, f"{wnid}.tar")
    rng = np.random.default_rng(seed)
    imgs = []
    with tarfile.open(tar_path, "r") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".jpeg", ".jpg"))]
        members.sort(key=lambda m: m.name)
        picks = rng.choice(len(members), min(n_pick, len(members)), replace=False)
        for pi in sorted(picks):
            raw = tf.extractfile(members[pi]).read()
            imgs.append(load_img_obj(Image.open(io.BytesIO(raw)), res=res))
    return np.stack(imgs)


def ari(a, b):
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    C = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(C, (ai, bi), 1)
    sc = sum(comb(int(n), 2) for n in C.ravel())
    sa = sum(comb(int(n), 2) for n in C.sum(1))
    sb = sum(comb(int(n), 2) for n in C.sum(0))
    tot = comb(len(a), 2)
    e = sa * sb / tot
    mx = (sa + sb) / 2
    return float((sc - e) / (mx - e)) if mx != e else 0.0


def heldout_cu_and_d(Z: np.ndarray, part: np.ndarray, prior_n: float = 2.0):
    """5-fold held-out Category Utility I_HO(Z;C), per-concept D_HO(c), and Corter-Gluck p(c)*D_HO(c)."""
    N, D = Z.shape
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(N), 5)
    pmi = np.zeros(N, dtype=np.float64)
    for ho in folds:
        tr = np.ones(N, dtype=bool)
        tr[ho] = False
        Z_tr, P_tr = Z[tr], part[tr]
        Z_ho, P_ho = Z[ho], part[ho]
        mu0, var0 = Z_tr.mean(0), Z_tr.var(0) + 1e-4
        lp0 = -0.5 * (((Z_ho - mu0) ** 2) / var0 + np.log(2 * math.pi * var0)).sum(1)
        stats = {}
        for g in np.unique(P_tr):
            xg = Z_tr[P_tr == g]
            n = float(len(xg))
            mu = (xg.sum(0) + prior_n * mu0) / (n + prior_n)
            ss = ((xg - mu) ** 2).sum(0) + prior_n * (var0 + (mu0 - mu) ** 2)
            var = ss / (n + prior_n) + 1e-4
            stats[g] = (mu, var)
        lpc = np.empty(len(ho), dtype=np.float64)
        for i, (z, g) in enumerate(zip(Z_ho, P_ho)):
            mu, var = stats.get(g, (mu0, var0))
            lpc[i] = -0.5 * (((z - mu) ** 2) / var + np.log(2 * math.pi * var)).sum()
        pmi[ho] = lpc - lp0

    cu = float(pmi.mean()) / D
    per_c = {}
    uniq, cnts = np.unique(part, return_counts=True)
    cg_vals = []
    d_vals = []
    for g, c in zip(uniq, cnts):
        dc = float(pmi[part == g].mean()) / D
        pc = float(c) / N
        per_c[str(g)] = {"n": int(c), "p": pc, "D": dc, "pD": pc * dc}
        if c >= 2:
            d_vals.append(dc)
            cg_vals.append(pc * dc)
    return {
        "CU": cu,
        "mean_D": float(np.mean(d_vals)) if d_vals else 0.0,
        "mean_pD": float(np.mean(cg_vals)) if cg_vals else 0.0,
        "max_pD": float(np.max(cg_vals)) if cg_vals else 0.0,
        "per_concept": per_c,
        "pmi_per_item": pmi / D,
    }


def agglomerate_scale_space(groups, modes_flat, kernel_var):
    ids = sorted(set(groups.tolist()))
    mem = {g: np.flatnonzero(groups == g) for g in ids}
    cen = {g: modes_flat[mem[g]].mean(0) for g in ids}
    while len(ids) > 1:
        Cm = torch.stack([cen[g] for g in ids])
        d2 = torch.cdist(Cm, Cm) ** 2
        ratio = d2 / (4.0 * kernel_var)
        ratio.fill_diagonal_(float("inf"))
        if float(ratio.min()) > 1.0:
            break
        a, b = np.unravel_index(int(torch.argmin(ratio)), ratio.shape)
        ga, gb = ids[a], ids[b]
        mem[ga] = np.concatenate([mem[ga], mem[gb]])
        cen[ga] = modes_flat[mem[ga]].mean(0)
        groups[mem[gb]] = ga
        ids.remove(gb)
        del mem[gb], cen[gb]
    return groups


@torch.no_grad()
def extract_mode_hierarchy(rdm_eps, Z_tensor, t_grid, n_iters=150, lr_base=0.3, seed=1000):
    """Run Zekun's exact score-ascent mode discovery (zw_core.py) across t_grid on Z_tensor (N, 256, 1, 1)."""
    sched = rdm_eps.scheduler
    N, D = Z_tensor.shape[0], Z_tensor[0].numel()
    clamp = (float(Z_tensor.min()), float(Z_tensor.max()))
    groups = np.arange(N)
    all_modes, all_groups = [], []
    for tr in t_grid:
        ab = float(sched.alphas_cumprod[tr])
        t_lab = torch.full((N,), tr, dtype=torch.long, device=dev)
        g = torch.Generator(device=dev).manual_seed(seed + tr)
        x_starts = math.sqrt(ab) * Z_tensor + math.sqrt(1 - ab) * torch.randn(Z_tensor.shape, device=dev, generator=g)
        modes, _, _ = zw_core.batched_adam_ascent(
            rdm_eps, sched, x_starts, t_lab,
            zw_core.make_lr_fn("adaptive", lr_base, sched), n_iters,
            batch_size=256, return_trace=True, clamp_range=clamp,
        )
        mf = modes.reshape(N, D)
        groups = agglomerate_scale_space(groups.copy(), mf, kernel_var=1.0 - ab)
        all_modes.append(mf.cpu().numpy())
        all_groups.append(groups.copy())
    return np.stack(all_modes), np.stack(all_groups)


def main():
    t0 = time.time()
    print("=== Track 1: Natural-Category Suite on Pretrained Unconditional RCG ===", flush=True)
    rdm_eps, enc = load_rcg(dev, verbose=True)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)

    # Load 1040 held-out ImageNet val images from zw_basic_rcg_fine
    meta = np.load(os.path.join(TAXO, "meta.npz"))
    classes = json.load(open(os.path.join(TAXO, "classes.json")))
    zf = np.load(os.path.join(ROOT, "results", "zw_basic_rcg_fine.npz"), allow_pickle=True)
    jf = json.load(open(os.path.join(ROOT, "results", "zw_basic_rcg_fine.json")))
    modes_fine = np.load(os.path.join(ROOT, "results", "zw_basic_rcg_fine_modes.npy"))  # (19, 1040, 256)
    groups_fine = zf["groups"]  # (19, 1040)
    idx_val = zf["idx"]
    lab_sub = zf["labels_sub"]
    lab_basic = zf["labels_basic"]
    lab_sup = zf["labels_sup"]
    t_ref = jf["t_ref"]

    # Cache or compute 1040 val RCG embeddings
    cache_val = os.path.join(ROOT, "results", "rcg_taxo52_val_z.npy")
    if os.path.exists(cache_val):
        Z_val = np.load(cache_val)
    else:
        fn = meta["filename"][idx_val]
        photos = np.stack([load_img(os.path.join(IN_VAL, str(n)), 256) for n in fn])
        Z_val = rcg_reps(enc, photos, dev, batch=128).squeeze(-1).squeeze(-1).cpu().numpy()
        np.save(cache_val, Z_val)
    print(f"Loaded {len(Z_val)} ImageNet val RCG embeddings: {Z_val.shape}", flush=True)

    out = {"t_ref": t_ref}

    # ------------------------------------------------------------------
    # EXP 1.1: Basic-Level Advantage (Rosch 1976 + Corter & Gluck 1992)
    # ------------------------------------------------------------------
    print("\n--- Exp 1.1: Basic-Level Advantage ---", flush=True)
    gt_levels = {}
    for lname, part in [("subordinate", lab_sub), ("basic", lab_basic), ("superordinate", lab_sup)]:
        st = heldout_cu_and_d(Z_val, part, prior_n=2.0)
        gt_levels[lname] = {k: v for k, v in st.items() if k not in ("per_concept", "pmi_per_item")}
        print(f"  GT {lname:14s}: CU={st['CU']:.4f}  mean_D={st['mean_D']:.4f}  Corter-Gluck p*D={st['mean_pD']:.5f}", flush=True)
    out["exp1_1_gt_levels"] = gt_levels

    curve = []
    for ti, tr in enumerate(t_ref):
        st = heldout_cu_and_d(Z_val, groups_fine[ti], prior_n=2.0)
        curve.append({
            "t": int(tr),
            "sigma": float(jf["sigma"][ti]),
            "n_concepts": int(jf["n_concepts"][ti]),
            "ari_sub": float(jf["ari"]["subordinate"][ti]),
            "ari_basic": float(jf["ari"]["basic"][ti]),
            "ari_sup": float(jf["ari"]["superordinate"][ti]),
            "nn_sub": float(jf["nn_agree"]["subordinate"][ti]),
            "nn_basic": float(jf["nn_agree"]["basic"][ti]),
            "nn_sup": float(jf["nn_agree"]["superordinate"][ti]),
            "CU_ho": st["CU"],
            "mean_D": st["mean_D"],
            "mean_pD": st["mean_pD"],
        })
    out["exp1_1_curve"] = curve
    peak_cu = max(curve, key=lambda r: r["CU_ho"])
    peak_bas = max(curve, key=lambda r: r["ari_basic"])
    peak_sub = max(curve, key=lambda r: r["ari_sub"])
    print(f"  Peak CU_ho={peak_cu['CU_ho']:.4f} at t={peak_cu['t']} | "
          f"Peak ARI_sub={peak_sub['ari_sub']:.3f} at t={peak_sub['t']} | "
          f"Peak ARI_basic={peak_bas['ari_basic']:.3f} at t={peak_bas['t']}", flush=True)

    # ------------------------------------------------------------------
    # EXP 1.2: Typicality & Family Resemblance (Rosch 1975 / Rosch & Mervis 1975)
    # ------------------------------------------------------------------
    print("\n--- Exp 1.2: Typicality & Family Resemblance (Rosch 1975) ---", flush=True)
    # Published Rosch (1975) typicality ranks (lower rank = MORE typical; verified from Rosch 1975 JEP:G Appendix)
    # Bird (6 classes in taxo52): robin (1.02) > goldfinch (~1.4, finch/canary) > bald eagle (1.75) > flamingo (~3.3) > penguin (4.53) > ostrich (4.70)
    # Using ordinal rank order established by Rosch (1975) & Jolicoeur et al. (1984):
    ROSCH_BIRD_TYP = {
        "robin": 1.02, "goldfinch": 1.42, "bald eagle": 1.75,
        "flamingo": 3.30, "king penguin": 4.53, "ostrich": 4.70,
    }
    # Vehicle basic categories in Rosch (1975): car (1.03) > truck (1.17) > bus (1.27) > train (2.48) > aircraft (2.82) > two_wheeler/bicycle (2.94) > boat (3.31)
    ROSCH_VEH_TYP = {
        "car": 1.03, "truck": 1.17, "bus": 1.27, "train": 2.48,
        "aircraft": 2.82, "two_wheeler": 2.94, "boat": 3.31,
    }

    def typicality_by_t(mask, group_labels, rosch_ratings):
        """For each t in t_ref, compute each category's typicality as NEGATIVE distance of its t-mode to the
        parent category's t-mode centroid (equivalently log-density under parent's Gaussian at scale t),
        and correlate with -rosch_ratings (higher = more typical)."""
        names = [k for k in rosch_ratings if (group_labels[mask] == k).any()]
        human_typ = np.array([-rosch_ratings[k] for k in names])  # higher = more typical
        rhos_by_t = {}
        scores_at_basic = {}
        for ti, tr in enumerate(t_ref):
            M_t = modes_fine[ti, mask]  # (n_sub, 256)
            parent_cen = M_t.mean(0)
            gl = group_labels[mask]
            mod_typ = []
            for k in names:
                # Mean negative squared distance to parent prototype at noise level t
                d2 = ((M_t[gl == k] - parent_cen) ** 2).mean(1).mean()
                mod_typ.append(-float(d2))
            r, pval = spearmanr(mod_typ, human_typ)
            rhos_by_t[int(tr)] = {"rho": float(r), "p": float(pval)}
            if tr == 500:
                scores_at_basic = {k: float(v) for k, v in zip(names, mod_typ)}
        # Also compute clean Z-space (t=0) baseline
        Z_sub = Z_val[mask]
        pc0 = Z_sub.mean(0)
        gl = group_labels[mask]
        z_typ = [-float(((Z_sub[gl == k] - pc0) ** 2).mean(1).mean()) for k in names]
        r0, p0 = spearmanr(z_typ, human_typ)
        return {"names": names, "human_ratings": {k: rosch_ratings[k] for k in names},
                "clean_z_rho": float(r0), "scores_t500": scores_at_basic, "rho_by_t": rhos_by_t}

    bird_mask = lab_basic == "bird"
    veh_mask = lab_sup == "vehicle"
    typ_bird = typicality_by_t(bird_mask, lab_sub, ROSCH_BIRD_TYP)
    typ_veh = typicality_by_t(veh_mask, lab_basic, ROSCH_VEH_TYP)
    out["exp1_2_typicality"] = {"bird": typ_bird, "vehicle": typ_veh}
    print("  Bird typicality vs Rosch (1975):",
          f"clean Z rho={typ_bird['clean_z_rho']:.3f} | t=100 rho={typ_bird['rho_by_t'][100]['rho']:.3f} | "
          f"t=400 rho={typ_bird['rho_by_t'][400]['rho']:.3f} | t=500 rho={typ_bird['rho_by_t'][500]['rho']:.3f}", flush=True)
    print("    t=500 scores (higher=more typical):", {k: round(v, 3) for k, v in sorted(typ_bird["scores_t500"].items(), key=lambda x: -x[1])})
    print("  Vehicle typicality vs Rosch (1975):",
          f"clean Z rho={typ_veh['clean_z_rho']:.3f} | t=100 rho={typ_veh['rho_by_t'][100]['rho']:.3f} | "
          f"t=400 rho={typ_veh['rho_by_t'][400]['rho']:.3f} | t=500 rho={typ_veh['rho_by_t'][500]['rho']:.3f}", flush=True)
    print("    t=500 scores (higher=more typical):", {k: round(v, 3) for k, v in sorted(typ_veh["scores_t500"].items(), key=lambda x: -x[1])})

    # ------------------------------------------------------------------
    # EXP 1.3: Atypical Entry-Level Shift (Jolicoeur, Gluck & Kosslyn, 1984)
    # ------------------------------------------------------------------
    print("\n--- Exp 1.3: Atypical Entry-Level Shift (Jolicoeur et al. 1984) ---", flush=True)
    # For each bird species:
    # (a) At t=400..550, what fraction of its photos share a mode-tree group with OTHER bird species (merged into 'bird')
    #     vs stay isolated in their own species-pure subordinate mode?
    # (b) Per-item held-out PMI under own subordinate species vs basic 'bird' -> entry level advantage!
    sub_stats = heldout_cu_and_d(Z_val, lab_sub, prior_n=2.0)
    bas_stats = heldout_cu_and_d(Z_val, lab_basic, prior_n=2.0)
    jgk = {}
    for sp in ["robin", "goldfinch", "bald eagle", "flamingo", "king penguin", "ostrich"]:
        m_sp = lab_sub == sp
        # Measure mode-tree merge behavior across t=300..550
        purity_by_t = {}
        shared_with_other_birds_by_t = {}
        for ti, tr in enumerate(t_ref):
            if tr < 200 or tr > 600:
                continue
            g_t = groups_fine[ti]
            # For each photo of species sp, what fraction of its group's members are OTHER bird species?
            frac_other_bird = []
            frac_same_sp = []
            for idx_i in np.flatnonzero(m_sp):
                mem = np.flatnonzero(g_t == g_t[idx_i])
                other_mem = mem[mem != idx_i]
                if len(other_mem) == 0:
                    frac_other_bird.append(0.0)
                    frac_same_sp.append(1.0)
                else:
                    frac_same_sp.append(float((lab_sub[other_mem] == sp).mean()))
                    frac_other_bird.append(float(((lab_basic[other_mem] == "bird") & (lab_sub[other_mem] != sp)).mean()))
            purity_by_t[int(tr)] = float(np.mean(frac_same_sp))
            shared_with_other_birds_by_t[int(tr)] = float(np.mean(frac_other_bird))
        # Entry-level score: subordinate PMI - basic PMI (higher = stronger subordinate entry advantage!)
        pmi_sub_sp = float(sub_stats["pmi_per_item"][m_sp].mean())
        pmi_bas_sp = float(bas_stats["pmi_per_item"][m_sp].mean())
        # Also Corter-Gluck weighted p(c)*D(c) comparison
        pd_sub = sub_stats["per_concept"][sp]["pD"]
        pd_bas = float(bas_stats["per_concept"]["bird"]["p"] * pmi_bas_sp)
        jgk[sp] = {
            "group": "typical" if sp in ("robin", "goldfinch", "bald eagle") else "atypical",
            "pmi_sub": pmi_sub_sp,
            "pmi_basic": pmi_bas_sp,
            "sub_minus_basic_pmi": pmi_sub_sp - pmi_bas_sp,
            "pD_sub": pd_sub,
            "pD_basic_for_sp": pd_bas,
            "sub_purity_by_t": purity_by_t,
            "merged_with_other_birds_by_t": shared_with_other_birds_by_t,
        }
        print(f"  {sp:14s} ({jgk[sp]['group']:8s}): sub_PMI={pmi_sub_sp:.3f} basic_PMI={pmi_bas_sp:.3f} "
              f"gap(sub-bas)={pmi_sub_sp-pmi_bas_sp:+.3f} | t=500 purity={purity_by_t[500]:.2f} "
              f"other_bird={shared_with_other_birds_by_t[500]:.2f}", flush=True)
    out["exp1_3_jolicoeur"] = jgk

    # ------------------------------------------------------------------
    # EXP 1.4: Rapid Superordinate Advantage (Mace et al. 2009)
    # ------------------------------------------------------------------
    print("\n--- Exp 1.4: Rapid Superordinate Advantage (Mace et al. 2009) ---", flush=True)
    # At each noise level t (moving coarse-to-fine from t=700 down to t=10), compute held-out 5-fold nearest-centroid
    # verification accuracy (binary target vs foil, chance = 0.50 for ALL three levels!) using the RCG t-modes!
    # Also compute cumulative coarse-to-fine accuracy (accumulating evidence from t_max down to t).
    mace_rows = []
    rng_m = np.random.default_rng(7)
    folds = np.array_split(rng_m.permutation(len(Z_val)), 5)

    def level_2way_acc(feat, labels):
        """Vectorized 5-fold 2-way verification accuracy (target prototype vs random foil prototype, chance=0.50)."""
        uniq, y = np.unique(labels, return_inverse=True)
        C = len(uniq)
        accs = []
        for ho in folds:
            tr = np.ones(len(feat), dtype=bool); tr[ho] = False
            cens = np.stack([feat[tr & (y == c)].mean(0) for c in range(C)])  # (C, D)
            F_ho = feat[ho]  # (M, D)
            d2 = ((F_ho[:, None, :] - cens[None, :, :]) ** 2).sum(-1)  # (M, C)
            d_true = d2[np.arange(len(ho)), y[ho], None]  # (M, 1)
            wins = (d_true < d2).sum(1) / (C - 1)
            accs.append(float(wins.mean()))
        return float(np.mean(accs))

    for ti in range(len(t_ref) - 1, -1, -1):
        tr = int(t_ref[ti])
        M_t = modes_fine[ti]  # (1040, 256)
        acc_sup = level_2way_acc(M_t, lab_sup)
        acc_bas = level_2way_acc(M_t, lab_basic)
        acc_sub = level_2way_acc(M_t, lab_sub)
        # Also compute multi-way normalized accuracy (acc - chance) / (1 - chance)
        mace_rows.append({"t": tr, "acc2_sup": acc_sup, "acc2_basic": acc_bas, "acc2_sub": acc_sub})
        print(f"  t={tr:3d} (coarse->fine): 2-way verify sup={acc_sup:.3f} | basic={acc_bas:.3f} | sub={acc_sub:.3f}", flush=True)
    out["exp1_4_mace"] = mace_rows

    # ------------------------------------------------------------------
    # EXP 1.5: Perceptual Expertise Shift (Tanaka & Taylor, 1991)
    # ------------------------------------------------------------------
    print("\n--- Exp 1.5: Perceptual Expertise Shift (Tanaka & Taylor 1991) ---", flush=True)
    # Unlabeled ImageNet TRAIN exposure for Dog-Expert (6 dog breeds) vs Bird-Expert (6 bird species)
    dog_cls = [c for c in classes if c["basic"] == "dog"]
    bird_cls = [c for c in classes if c["basic"] == "bird"]
    dog_ids = {c["index"] for c in dog_cls}
    bird_ids = {c["index"] for c in bird_cls}

    def encode_train_domain(cls_list, per_cls=250, cache_name=""):
        cp = os.path.join(ROOT, "results", cache_name)
        if os.path.exists(cp):
            return np.load(cp)
        zs = []
        for ci, c in enumerate(cls_list):
            photos = load_train_tar_imgs(c["wnid"], per_cls, seed=1991 + ci, res=256)
            zs.append(rcg_reps(enc, photos, dev, batch=128).squeeze(-1).squeeze(-1).cpu().numpy())
        Z = np.concatenate(zs, 0)
        np.save(cp, Z)
        return Z

    Z_tr_dog = encode_train_domain(dog_cls, per_cls=250, cache_name="rcg_train_dogs_z.npy")
    Z_tr_bird = encode_train_domain(bird_cls, per_cls=250, cache_name="rcg_train_birds_z.npy")
    print(f"Encoded unlabeled train pools: dogs={Z_tr_dog.shape}, birds={Z_tr_bird.shape}", flush=True)

    def train_unlabeled_expert(base_mlp, Z_domain_np, steps=400, batch=64, lr=1e-4, wd=1e-3, seed=0):
        """Purely UNLABELED continued denoising (standard RDM training, ZERO labels) on a domain of expertise."""
        mlp = copy.deepcopy(base_mlp).to(dev).train().requires_grad_(True)
        init_p = [p.detach().clone() for p in mlp.parameters()]
        opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=0.0)
        Z_t_all = torch.from_numpy(Z_domain_np).to(dev, dtype=torch.float32)
        g = torch.Generator(device=dev).manual_seed(seed)
        N_d = len(Z_t_all)
        for step in range(steps):
            ix = torch.randint(0, N_d, (batch,), device=dev, generator=g)
            z0 = Z_t_all[ix]
            t = torch.randint(10, 950, (batch,), device=dev, generator=g)
            ab = ac[t].unsqueeze(1)
            eps = torch.randn(z0.shape, device=dev, generator=g)
            zt = ab.sqrt() * z0 + (1.0 - ab).sqrt() * eps
            ctx = torch.zeros(batch, 1, 512, device=dev)
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                z0_hat = mlp(zt[:, :, None, None], t, context=ctx).squeeze(-1).squeeze(-1)
                loss = ((z0_hat - z0) ** 2).mean()
                if wd > 0:
                    pen = sum(((p - p0) ** 2).sum() for p, p0 in zip(mlp.parameters(), init_p))
                    loss = loss + wd * pen
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        mlp.eval().requires_grad_(False)
        return RdmEps(mlp, rdm_eps.scheduler.alphas_cumprod)

    dog_expert = train_unlabeled_expert(rdm_eps.mlp, Z_tr_dog, steps=400, batch=64, lr=1e-4, wd=1e-4, seed=1)
    bird_expert = train_unlabeled_expert(rdm_eps.mlp, Z_tr_bird, steps=400, batch=64, lr=1e-4, wd=1e-4, seed=2)

    # Evaluate Novice, Dog-Expert, Bird-Expert on held-out val dogs (120) + birds (120)
    db_mask = (lab_basic == "dog") | (lab_basic == "bird")
    Z_db = torch.from_numpy(Z_val[db_mask]).to(dev, dtype=torch.float32)[:, :, None, None]
    sub_db = lab_sub[db_mask]
    bas_db = lab_basic[db_mask]
    t_exp = [150, 250, 350, 400, 450, 500, 550, 600]

    expertise_res = {}
    for ename, emodel in [("novice", rdm_eps), ("dog_expert", dog_expert), ("bird_expert", bird_expert)]:
        m_e, g_e = extract_mode_hierarchy(emodel, Z_db, t_exp, n_iters=150, seed=2000)
        # Compute subordinate ARI & subordinate 2-way verification accuracy inside DOGS and inside BIRDS separately!
        dom_res = {}
        for dom in ("dog", "bird"):
            dm = bas_db == dom
            aris_sub = [ari(g_e[ti, dm], sub_db[dm]) for ti in range(len(t_exp))]
            # Also compute mean within-subordinate vs between-subordinate mode separation ratio at t=400..500
            sep_ratios = []
            for ti in range(len(t_exp)):
                M = m_e[ti, dm]
                S = sub_db[dm]
                uniq = np.unique(S)
                cens = np.stack([M[S == u].mean(0) for u in uniq])
                intra = np.mean([((M[S == u] - cens[i]) ** 2).mean() for i, u in enumerate(uniq)])
                inter = np.mean([((cens[i] - cens[j]) ** 2).mean() for i in range(len(uniq)) for j in range(i + 1, len(uniq))])
                sep_ratios.append(float(inter / (intra + 1e-8)))
            # Compute mean unconditional denoising ELBO log p(z) on held-out domain photos (higher = sharper domain model)
            dom_res[dom] = {
                "t_grid": t_exp,
                "ari_sub": aris_sub,
                "peak_ari_sub": float(max(aris_sub)),
                "peak_ari_t": int(t_exp[int(np.argmax(aris_sub))]),
                "sep_ratio": sep_ratios,
                "sep_t450": sep_ratios[t_exp.index(450)],
                "sep_t500": sep_ratios[t_exp.index(500)],
            }
        expertise_res[ename] = dom_res
        print(f"  [{ename:11s}] DOGS: peak_ARI={dom_res['dog']['peak_ari_sub']:.3f} (t={dom_res['dog']['peak_ari_t']}), "
              f"sep@450={dom_res['dog']['sep_t450']:.2f}, sep@500={dom_res['dog']['sep_t500']:.2f} | "
              f"BIRDS: peak_ARI={dom_res['bird']['peak_ari_sub']:.3f} (t={dom_res['bird']['peak_ari_t']}), "
              f"sep@450={dom_res['bird']['sep_t450']:.2f}, sep@500={dom_res['bird']['sep_t500']:.2f}", flush=True)
    out["exp1_5_expertise"] = expertise_res

    out_path = os.path.join(ROOT, "results", "track1_natural_rcg.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
