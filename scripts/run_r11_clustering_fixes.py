"""Round 11 Clustering Controls & Honest Visual-Difficulty Evaluation (EXACT Round-6 / r9_nat_p45 draws).

Fixes Round 8 Review A #5, #6, #11:
  1. Dev-pool tunes tau_em for Pseudo-Label CE-Only across {0.05, 0.10, 0.20, 0.25, 0.40, 0.60, 1.0}
     on the disjoint development pool (rcg_dev_z.npz, seeds 84000+s), fixing the tau_em=0.05 < 1/16 bug!
  2. Dev-pool tunes Kurtz-DIVA (choice_rule='kurtz') on the disjoint development pool.
  3. Evaluates dev-tuned Pseudo-Label CE-Only, Kurtz-DIVA, and Native C++ Cobweb on:
     - Matched Round-6 3-family permuted draws (74000+s / 74200+s, N=24)
     - Random-order Easy (sports car / golden retriever / robin), Medium (jeep / schooner / bald eagle),
       and Hard (golden retriever / German shepherd / Siberian husky) streams (77000+lv_off+s, N=24,
       BOTH unlabeled AND labeled!).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import t as student_t, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.classic_suite import SimpleCobweb  # noqa: E402
from dpsych.cog_baselines import DIVALearner, OnlineGaussianLearner  # noqa: E402
from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.pilot_r5_cond_rdm import best_perm  # noqa: E402
from scripts.run_r6_final_suite import BOAT, DOGS, LAND  # noqa: E402

OUT_PATH = os.path.join(ROOT, "results", "r11_clustering_fixes.json")


def _agg(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    se = float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    tc = float(student_t.ppf(0.975, df=max(n - 1, 1)))
    return {"mean": float(a.mean()), "se": se, "ci95_t": tc * se, "n": n, "raw": [float(x) for x in a]}


def _pstats(a: list[float], b: list[float]) -> dict:
    xa, xb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = xa - xb
    tv, pv = ttest_rel(xa, xb)
    return {"diff": float(d.mean()), "t": float(tv), "p": float(pv), "n": int(len(d))}


def _build_3fam_draw(pool, seed: int, is_dev: bool):
    rng = np.random.default_rng(seed)
    fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
    Ztr_l, Zva_l, yva_l = [], [], []
    for ci, fam in enumerate(fams):
        for sc in fam[:3]:
            Ztr_l.append(pool[f"tr::{sc}"][:2])
        for sc in fam[:4]:
            if is_dev:
                Zva_l.append(pool[f"tr::{sc}"][2:6])
            else:
                Zva_l.append(pool[f"va::{sc}"][:4])
            yva_l.append(np.full(4, ci, dtype=np.int64))
    Ztr = np.concatenate(Ztr_l).astype(np.float32)
    Zva = np.concatenate(Zva_l).astype(np.float32)
    yva = np.concatenate(yva_l).astype(np.int64)
    return Ztr, Zva, yva


def _eval_pseudo_ce(Ztr, Zva, yva, order, rdm_mlp, ac, dev, tau_em: float, b_seed: int, l_seed: int) -> float:
    base = make_independent_random_backbone(rdm_mlp, b_seed)
    L = ConditionalRDMLearner(
        base, ac, ["0", "1", "2"], dev,
        shared_backbone=False, rank=8, use_t_mod=True,
        lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
        alpha_diff=0.0, beta_post=1.0, post_temp=1.0 / 16.0, alpha_null=0.0,
        score_scale=256.0, score_reduction="mean", eval_fp32=True,
        em_temp=tau_em, unsup_pseudo_ce=True, seed=l_seed,
    )
    for idx in order:
        L.study(torch.from_numpy(Ztr[idx]).to(dev), None, lab_context=False)
    pr = np.asarray(L.classify(torch.from_numpy(Zva).to(dev))).argmax(1)
    del L, base
    torch.cuda.empty_cache()
    return float(best_perm(pr, yva, 3))


def _eval_diva_kurtz(Ztr, Zva, yva, order, lr: float, em_temp: float, seed: int) -> float:
    m = DIVALearner(
        ["0", "1", "2"], dim=256, hidden=32, lr=lr, beta_dec=1.0, focus_beta=1.5,
        use_prior=False, em_temp=em_temp, choice_rule="kurtz", seed=seed,
    )
    for idx in order:
        m.study(Ztr[idx], None)
    pr = m.classify(Zva).argmax(1)
    return float(best_perm(pr, yva, 3))


def _eval_cobweb_unsup(Ztr, Zva, yva, order, seed: int) -> float:
    cw = SimpleCobweb(["0", "1", "2"], dim=256, seed=seed)
    # Seed first 3 distinct items to 3 cluster labels (matching Cond-RDM/DIVA/OG seeding), then self-label
    for k, idx in enumerate(order):
        if k < 3:
            cw.study(Ztr[idx], str(k))
        else:
            p = cw.classify(Ztr[idx:idx + 1])[0]
            cw.study(Ztr[idx], str(int(np.argmax(p))))
    pr = cw.classify(Zva).argmax(1)
    return float(best_perm(pr, yva, 3))


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_pool = np.load(os.path.join(ROOT, "results", "rcg_track2_pools.npz"), allow_pickle=True)
    v5 = np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz"), allow_pickle=True)
    rdm_eps, _ = load_rcg(dev, verbose=False)
    rdm_mlp = rdm_eps.mlp
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)

    t0 = time.time()
    out = {"meta": {"dev": str(dev)}}

    # 1. Dev-pool tuning (disjoint dev_pool, seeds 84000+s, N=12 for Pseudo-CE, N=16 for Kurtz-DIVA)
    print("=== 1. DEV-POOL TUNING (rcg_dev_z.npz) ===", flush=True)
    ce_grid = (0.05, 0.10, 0.20, 0.25, 0.40, 0.60, 1.0)
    ce_dev = {}
    for tau in ce_grid:
        accs = []
        for s in range(12):
            Ztr, Zva, yva = _build_3fam_draw(dev_pool, 84000 + s, is_dev=True)
            rng_nf = np.random.default_rng(84200 + s)
            order = []
            for _ in range(3):
                order.extend(rng_nf.permutation(len(Ztr)).tolist())
            accs.append(_eval_pseudo_ce(Ztr, Zva, yva, order, rdm_mlp, ac, dev, tau, 840000 + s, 84600 + s))
        ce_dev[str(tau)] = float(np.mean(accs))
        print(f"  dev Pseudo-CE tau={tau:4.2f}: {ce_dev[str(tau)]:.3f}", flush=True)
    best_ce_tau = max(ce_grid, key=lambda t_: ce_dev[str(t_)])

    diva_dev = {}
    for lr in (0.01, 0.02, 0.05, 0.10):
        for emt in (0.5, 2.0, 5.0, 10.0):
            accs = []
            for s in range(16):
                Ztr, Zva, yva = _build_3fam_draw(dev_pool, 84000 + s, is_dev=True)
                rng_nf = np.random.default_rng(84200 + s)
                order = []
                for _ in range(3):
                    order.extend(rng_nf.permutation(len(Ztr)).tolist())
                accs.append(_eval_diva_kurtz(Ztr, Zva, yva, order, lr, emt, 84600 + s))
            diva_dev[f"lr={lr},em={emt}"] = float(np.mean(accs))
    best_dv_key = max(diva_dev, key=lambda k: diva_dev[k])
    best_dv_lr = float(best_dv_key.split(",")[0].split("=")[1])
    best_dv_em = float(best_dv_key.split(",")[1].split("=")[1])
    print(f"  Selected dev Pseudo-CE tau={best_ce_tau} ({ce_dev[str(best_ce_tau)]:.3f}) | Kurtz-DIVA {best_dv_key} ({diva_dev[best_dv_key]:.3f})", flush=True)
    out["dev_tuning"] = {
        "pseudo_ce_grid": ce_dev, "best_pseudo_ce_tau": best_ce_tau,
        "diva_kurtz_grid": diva_dev, "best_diva_kurtz": {"lr": best_dv_lr, "em_temp": best_dv_em, "dev_acc": diva_dev[best_dv_key]},
    }

    # 2. Matched Round-6 3-Family Permuted Clustering (74000+s / 74200+s, N=24)
    print("\n=== 2. MATCHED 3-FAMILY CLUSTERING (74000+s, N=24) ===", flush=True)
    r6_hc = json.load(open(os.path.join(ROOT, "results", "r6_hr_hv_hc.json")))["models"]["sep_rand_gen"]["hc84"]["nofb"]["raw"]
    ce_sc, ce_seed3_sc, dv_sc, cw_sc = [], [], [], []
    for s in range(24):
        Ztr, Zva, yva = _build_3fam_draw(v5, 74000 + s, is_dev=False)
        rng_nf = np.random.default_rng(74200 + s)
        order = []
        for _ in range(3):
            order.extend(rng_nf.permutation(len(Ztr)).tolist())
        ce_sc.append(_eval_pseudo_ce(Ztr, Zva, yva, order, rdm_mlp, ac, dev, best_ce_tau, 740000 + s, 74600 + s))
        # Also evaluate 3-seeded-trials-only baseline (to check whether Pseudo-CE improves over 3 seeded trials!)
        ce_seed3_sc.append(_eval_pseudo_ce(Ztr, Zva, yva, order[:3], rdm_mlp, ac, dev, best_ce_tau, 740000 + s, 74600 + s))
        dv_sc.append(_eval_diva_kurtz(Ztr, Zva, yva, order, best_dv_lr, best_dv_em, 74600 + s))
        cw_sc.append(_eval_cobweb_unsup(Ztr, Zva, yva, order, 74600 + s))

    out["matched_3fam"] = {
        "diffusion_saved_r6": _agg(r6_hc),
        "pseudo_ce_dev_tuned": {"tau_em": best_ce_tau, "nofb": _agg(ce_sc), "vs_diff": _pstats(r6_hc, ce_sc), "vs_seed3": _pstats(ce_sc, ce_seed3_sc)},
        "pseudo_ce_seed3_only": {"nofb": _agg(ce_seed3_sc)},
        "diva_kurtz_dev_tuned": {"lr": best_dv_lr, "em_temp": best_dv_em, "nofb": _agg(dv_sc), "vs_diff": _pstats(r6_hc, dv_sc)},
        "cobweb_native": {"nofb": _agg(cw_sc), "vs_diff": _pstats(r6_hc, cw_sc)},
    }
    for k in ("pseudo_ce_dev_tuned", "pseudo_ce_seed3_only", "diva_kurtz_dev_tuned", "cobweb_native"):
        v = out["matched_3fam"][k]
        msg = f"  3-fam {k:22s}: {v['nofb']['mean']:.3f} ± {v['nofb']['se']:.3f}"
        if "vs_diff" in v:
            msg += f" | diff-m={v['vs_diff']['diff']:+.3f} (p={v['vs_diff']['p']:.3g})"
        print(msg, flush=True)

    # 3. Random-Order Visual Difficulty (EXACT r9_nat_p45 seeds 77000+lv_off+s, N=24)
    print("\n=== 3. VISUAL DIFFICULTY (Easy / Medium / Hard, EXACT 77000+ seeds, N=24) ===", flush=True)
    r9_p45 = json.load(open(os.path.join(ROOT, "results", "r9_nat_p45.json")))["hc84_2x3_random_order"]
    levels = [
        ("easy_cross_sup", 0, ["sports car", "golden retriever", "robin"]),
        ("med_cross_basic", 100, ["jeep", "schooner", "bald eagle"]),
        ("hard_fine_breeds", 200, ["golden retriever", "German shepherd", "Siberian husky"]),
    ]
    out["visual_difficulty"] = {}
    for lv_name, lv_off, cls3 in levels:
        diff_nofb = r9_p45[lv_name]["pure_gen_iso"]["nofb"]["raw"]
        diff_fb = r9_p45[lv_name]["pure_gen_iso"]["fb"]["raw"]
        ce_u, dv_u, dv_l, cw_u, cw_l, og_l = [], [], [], [], [], []
        for s in range(24):
            rng = np.random.default_rng(77000 + lv_off + s)
            tr_list = []
            for ci, (c, sz) in enumerate(zip(cls3, (3, 6, 9))):
                for z in v5[f"tr::{c}"][rng.choice(15, sz, replace=False)]:
                    tr_list.append((z, ci))
            Ztr = np.stack([x[0] for x in tr_list]).astype(np.float32)
            X_va = np.concatenate([v5[f"va::{c}"][:10] for c in cls3]).astype(np.float32)
            y_va = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=np.int64)

            rng_nf = np.random.default_rng(77300 + lv_off + s)
            order = []
            for _ in range(3):
                order.extend(rng_nf.permutation(len(tr_list)).tolist())

            ce_u.append(_eval_pseudo_ce(Ztr, X_va, y_va, order, rdm_mlp, ac, dev, best_ce_tau, 770000 + lv_off * 10 + s, 77300 + lv_off + s))
            dv_u.append(_eval_diva_kurtz(Ztr, X_va, y_va, order, best_dv_lr, best_dv_em, 77300 + lv_off + s))
            cw_u.append(_eval_cobweb_unsup(Ztr, X_va, y_va, order, 77300 + lv_off + s))

            # Labeled counterparts (exact same rng permutation as r10_track2_all_fixes)
            m_dv = DIVALearner(["0", "1", "2"], dim=256, hidden=32, lr=0.02, beta_dec=1.0, focus_beta=1.5, use_prior=False, choice_rule="kurtz", seed=77100 + lv_off + s)
            m_og = OnlineGaussianLearner(["0", "1", "2"], dim=256, var_prior=1.0, prior_n=50.0, temp=1.0, use_prior=False, em_temp=0.03)
            m_cw = SimpleCobweb(["0", "1", "2"], dim=256, seed=77100 + lv_off + s)
            for ep in range(3):
                for idx in rng.permutation(len(tr_list)):
                    z, ci = tr_list[int(idx)]
                    m_dv.study(z, str(ci))
                    m_og.study(z, str(ci))
                    if ep == 0:
                        m_cw.study(z, str(ci))
            dv_l.append(float((m_dv.classify(X_va).argmax(1) == y_va).mean()))
            og_l.append(float((m_og.classify(X_va).argmax(1) == y_va).mean()))
            cw_l.append(float((m_cw.classify(X_va).argmax(1) == y_va).mean()))

        out["visual_difficulty"][lv_name] = {
            "classes": cls3,
            "diff_nofb": _agg(diff_nofb),
            "diff_fb": _agg(diff_fb),
            "pseudo_ce_dev_tuned": {"tau_em": best_ce_tau, "nofb": _agg(ce_u), "vs_diff": _pstats(diff_nofb, ce_u)},
            "diva_kurtz_dev_tuned": {"nofb": _agg(dv_u), "fb": _agg(dv_l), "vs_diff_nofb": _pstats(diff_nofb, dv_u)},
            "cobweb_native": {"nofb": _agg(cw_u), "fb": _agg(cw_l), "vs_diff_nofb": _pstats(diff_nofb, cw_u), "vs_diff_fb": _pstats(diff_fb, cw_l)},
            "online_gauss_tuned_fb": {"fb": _agg(og_l), "vs_diff_fb": _pstats(diff_fb, og_l)},
        }
        print(
            f"  {lv_name:18s}: Diff={np.mean(diff_nofb):.3f}/{np.mean(diff_fb):.3f} | "
            f"PseudoCE(dev)={np.mean(ce_u):.3f} (p={_pstats(diff_nofb, ce_u)['p']:.3g}) | "
            f"DIVA_K={np.mean(dv_u):.3f}/{np.mean(dv_l):.3f} | "
            f"Cobweb={np.mean(cw_u):.3f}/{np.mean(cw_l):.3f} | OG_fb={np.mean(og_l):.3f}",
            flush=True,
        )

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDONE R11 clustering fixes in {time.time()-t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
