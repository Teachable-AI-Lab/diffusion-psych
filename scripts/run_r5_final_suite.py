"""Round-5 Pre-Registered Track 2 Suite on 0%-Pilot-Overlap ImageNet-Val (v4) & ID-Disjoint CelebA-6.

PRE-REGISTERED BEFORE EXECUTION IN docs/REGISTRY.md (git commit recorded before first launch).
Single frozen ConditionalRDMLearner configuration across ALL 8 Track 2 paradigms:
  rank=8, use_t_mod=True, lr=2e-4, cond_lr_mult=2.0, k_steps=1, n_noise=16, prior_wd=1e-4,
  beta_post=0.2, score_scale=2.0, prior_factor_train=True, loss_weight="inv_var", n_eps=4, eval_fp32=True.

Fresh seed ranges (never used in any pilot or earlier round):
  60000+ SM98 Car-vs-Boat (N=24) | 61000+ SM98 Car-vs-Dog (N=24) | 61500+ SM98 Boat-vs-Dog (N=24)
  62000+ HR77 (N=24)             | 63000+ HV76 (N=24)            | 64000+ HC84 (N=24)
  65000+ GB88 (N=24)             | 66000+ MS78 E1/E2 (N=24)      | 67000+ CF82 E1/E4 (N=24)
  68000+ SHJ Varied/Can8 (N=16)

Parts (launch once in parallel on homogeneous L40S GPUs + CPU baselines):
  --part sm98_all       -> results/r5_sm98_all.json
  --part hr_hv_hc       -> results/r5_hr_hv_hc.json
  --part track2b_celeba -> results/r5_track2b_celeba.json
  --part baselines_v5   -> results/r5_baselines.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, ttest_1samp, ttest_ind

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import designs, zw_core  # noqa: E402
from dpsych.cond_rdm_learner import ConditionalRDMLearner  # noqa: E402
from dpsych.procedures import _cf_cases  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.diag_r3_track2_gpu import make_truly_untrained  # noqa: E402
from scripts.diag_step1_truth_t1 import sqdist_fast  # noqa: E402
from scripts.diag_step1_truth_t2 import NpCobweb, NpGCM, NpProto  # noqa: E402
from scripts.run_r4_track2_suite import FixedEmptyGCM, auroc_2groups, best_perm_acc  # noqa: E402
from scripts.run_track2_clean_baselines import FastMLP  # noqa: E402
from scripts.run_track2_clean_validation import DeckSampler, paired_stats, t_summary  # noqa: E402
from scripts.run_track2_v3_final import RisingGCM  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LAND = ["sports car", "jeep", "cab", "limousine", "convertible", "minivan", "pickup"]
BOAT = ["schooner", "canoe", "speedboat", "catamaran", "yawl", "lifeboat", "container ship"]
DOGS = ["German shepherd", "beagle", "golden retriever", "Chihuahua", "Siberian husky", "pug"]
BIRDS = ["bald eagle", "flamingo", "goldfinch", "king penguin", "ostrich", "robin"]
ALL_CLS = LAND + BOAT + DOGS + BIRDS
ATTR4, ATTR3 = [4, 5, 2, 1], [4, 5, 1]

COND_CFG = dict(
    rank=8,
    use_t_mod=True,
    lr=2.0e-4,
    cond_lr_mult=2.0,
    k_steps=1,
    n_noise=16,
    prior_wd=1e-4,
    beta_post=0.2,
    score_scale=2.0,
    prior_factor_train=True,
    loss_weight="inv_var",
    n_eps=4,
    eval_fp32=True,
)


def exact_rcg_alphas_cumprod() -> np.ndarray:
    betas = np.linspace(0.0015 ** 0.5, 0.0195 ** 0.5, 1000, dtype=np.float64) ** 2
    return np.cumprod(1.0 - betas)


def logsumexp_np(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def _sm98_pair_run(mlp, ac, v4, famA, famB, seed_base, N=24, n_segs=16,
                   do_modes_n=0, mode_segs=(0, 4, 9, 15), ls_ctrl=False, shuf_ctrl=False,
                   cfg_override=None):
    cfg = dict(COND_CFG)
    if cfg_override:
        cfg.update(cfg_override)
    t_grid = [100, 200, 300, 400, 500, 600, 700, 800]
    val_typ = np.zeros((N, n_segs))
    val_exc = np.zeros((N, n_segs))
    trn_exc = np.zeros((N, n_segs))
    per_t_typ = np.zeros((N, len(t_grid)))
    per_t_exc_va = np.zeros((N, len(t_grid)))
    per_t_exc_tr = np.zeros((N, len(t_grid)))
    mode_exc_gaps = {str(ms + 1): [] for ms in mode_segs}
    mode_typ_gaps = {str(ms + 1): [] for ms in mode_segs}

    n_typ = min(len(famA), len(famB)) - 1
    for s in range(N):
        rng = np.random.default_rng(seed_base + s)
        deck_rng = np.random.default_rng(seed_base + 500 + s)
        decks = {c: DeckSampler(len(v4[f"tr::{c}"]), deck_rng) for c in famA + famB}
        clsA = list(rng.permutation(famA))
        clsB = list(rng.permutation(famB))
        if ls_ctrl:
            catA_typ, catA_exc = clsA[:n_typ], clsA[n_typ]
            catB_typ, catB_exc = clsB[:n_typ], clsB[n_typ]
        else:
            catA_typ, catA_exc = clsA[:n_typ], clsB[n_typ]
            catB_typ, catB_exc = clsB[:n_typ], clsA[n_typ]
        if shuf_ctrl:
            all_p = clsA[:n_typ + 1] + clsB[:n_typ + 1]
            rng.shuffle(all_p)
            catA_typ, catA_exc = all_p[:n_typ], all_p[n_typ]
            catB_typ, catB_exc = all_p[n_typ + 1:2 * n_typ + 1], all_p[2 * n_typ + 1]

        L = ConditionalRDMLearner(mlp, ac, ["A", "B"], dev, seed=seed_base + 1000 + s, **cfg)
        tr_eA, tr_eB = [], []
        Z_tA = np.concatenate([v4[f"va::{c}"][:5] for c in catA_typ])
        Z_tB = np.concatenate([v4[f"va::{c}"][:5] for c in catB_typ])
        Z_eA = v4[f"va::{catA_exc}"][:10]
        Z_eB = v4[f"va::{catB_exc}"][:10]

        for seg in range(n_segs):
            for _ in range(4):
                items = (
                    [(c, "A", False) for c in catA_typ] + [(catA_exc, "A", True)]
                    + [(c, "B", False) for c in catB_typ] + [(catB_exc, "B", True)]
                )
                for idx in rng.permutation(len(items)):
                    c, lab, is_e = items[idx]
                    z = v4[f"tr::{c}"][decks[c].draw()]
                    if is_e:
                        (tr_eA if lab == "A" else tr_eB).append(z)
                    L.study(torch.from_numpy(z), lab, lab_context=False)

            pA = L.classify(torch.from_numpy(Z_tA))
            pB = L.classify(torch.from_numpy(Z_tB))
            peA = L.classify(torch.from_numpy(Z_eA))
            peB = L.classify(torch.from_numpy(Z_eB))
            val_typ[s, seg] = 0.5 * ((pA.argmax(1) == 0).mean() + (pB.argmax(1) == 1).mean())
            val_exc[s, seg] = 0.5 * ((peA.argmax(1) == 0).mean() + (peB.argmax(1) == 1).mean())
            Z_trA = np.stack(tr_eA[-10:]); Z_trB = np.stack(tr_eB[-10:])
            ptA = L.classify(torch.from_numpy(Z_trA)); ptB = L.classify(torch.from_numpy(Z_trB))
            trn_exc[s, seg] = 0.5 * ((ptA.argmax(1) == 0).mean() + (ptB.argmax(1) == 1).mean())

            if do_modes_n > 0 and s < do_modes_n and seg in mode_segs:
                # Dynamic mode carving at t=500 (distance gap: own-class mode closer than opp-class mode)
                epsA = L.eps_adapter("A"); epsB = L.eps_adapter("B")
                def _gap(Z_q, own_eps, opp_eps):
                    Zt = torch.from_numpy(Z_q).to(dev, dtype=torch.float32)[:, :, None, None]
                    ab5 = own_eps.scheduler.alphas_cumprod[500].to(dev)
                    g_m = torch.Generator(device=dev).manual_seed(seed_base + s * 17 + seg)
                    x0_s = ab5.sqrt() * Zt + (1.0 - ab5).sqrt() * torch.randn(Zt.shape, device=dev, generator=g_m)
                    t_lab = torch.full((len(Z_q),), 500, device=dev, dtype=torch.long)
                    m_own = zw_core.batched_adam_ascent(
                        own_eps, own_eps.scheduler, x0_s.clone(), t_lab,
                        zw_core.make_lr_fn("adaptive", 0.3, own_eps.scheduler), 100, clamp_range=None,
                    )
                    m_opp = zw_core.batched_adam_ascent(
                        opp_eps, opp_eps.scheduler, x0_s.clone(), t_lab,
                        zw_core.make_lr_fn("adaptive", 0.3, opp_eps.scheduler), 100, clamp_range=None,
                    )
                    d_own = (m_own.reshape(len(Z_q), -1) - Zt.reshape(len(Z_q), -1)).norm(dim=1)
                    d_opp = (m_opp.reshape(len(Z_q), -1) - Zt.reshape(len(Z_q), -1)).norm(dim=1)
                    return float((d_opp - d_own).mean().item())
                eg = 0.5 * (_gap(Z_eA[:6], epsA, epsB) + _gap(Z_eB[:6], epsB, epsA))
                tg = 0.5 * (_gap(Z_tA[:6], epsA, epsB) + _gap(Z_tB[:6], epsB, epsA))
                mode_exc_gaps[str(seg + 1)].append(eg)
                mode_typ_gaps[str(seg + 1)].append(tg)

            if seg == n_segs - 1 and not ls_ctrl and not shuf_ctrl:
                # Exact fp32 / n_eps=32 per-t readout across ALL N=24 subjects!
                for ti, tv in enumerate(t_grid):
                    pa = L.classify(torch.from_numpy(Z_tA), t_band=(tv, tv), n_eps=32, force_fp32=True)
                    pb = L.classify(torch.from_numpy(Z_tB), t_band=(tv, tv), n_eps=32, force_fp32=True)
                    ea = L.classify(torch.from_numpy(Z_eA), t_band=(tv, tv), n_eps=32, force_fp32=True)
                    eb = L.classify(torch.from_numpy(Z_eB), t_band=(tv, tv), n_eps=32, force_fp32=True)
                    ta = L.classify(torch.from_numpy(Z_trA), t_band=(tv, tv), n_eps=32, force_fp32=True)
                    tb = L.classify(torch.from_numpy(Z_trB), t_band=(tv, tv), n_eps=32, force_fp32=True)
                    per_t_typ[s, ti] = 0.5 * ((pa.argmax(1) == 0).mean() + (pb.argmax(1) == 1).mean())
                    per_t_exc_va[s, ti] = 0.5 * ((ea.argmax(1) == 0).mean() + (eb.argmax(1) == 1).mean())
                    per_t_exc_tr[s, ti] = 0.5 * ((ta.argmax(1) == 0).mean() + (tb.argmax(1) == 1).mean())
        del L; torch.cuda.empty_cache()

    def _curve_summ(mat):
        means = [float(x) for x in mat.mean(0)]
        ses = [float(x) for x in mat.std(0, ddof=1) / math.sqrt(N)]
        vs50 = []
        for j in range(mat.shape[1]):
            t_s, p_s = ttest_1samp(mat[:, j], 0.5)
            vs50.append({"mean": means[j], "se": ses[j], "t": float(t_s), "p": float(p_s)})
        return {"mean": means, "se": ses, "vs50": vs50}

    res = {
        "N": N,
        "val_typ": _curve_summ(val_typ),
        "val_exc": _curve_summ(val_exc),
        "trn_exc": _curve_summ(trn_exc),
    }
    if not ls_ctrl and not shuf_ctrl:
        res["per_t_fp32_neps32"] = {
            "t_grid": t_grid,
            "typ_mean": [float(x) for x in per_t_typ.mean(0)],
            "typ_se": [float(x) for x in per_t_typ.std(0, ddof=1) / math.sqrt(N)],
            "exc_val_mean": [float(x) for x in per_t_exc_va.mean(0)],
            "exc_val_se": [float(x) for x in per_t_exc_va.std(0, ddof=1) / math.sqrt(N)],
            "exc_trn_mean": [float(x) for x in per_t_exc_tr.mean(0)],
            "exc_trn_se": [float(x) for x in per_t_exc_tr.std(0, ddof=1) / math.sqrt(N)],
        }
    if do_modes_n > 0:
        res["dynamic_modes_t500"] = {
            "exc": {k: t_summary(v) for k, v in mode_exc_gaps.items()},
            "typ": {k: t_summary(v) for k, v in mode_typ_gaps.items()},
        }
    return res


def _run_exact_rcg_multiscale(v4, famA, famB, seed_base, N=24):
    ac = exact_rcg_alphas_cumprod()
    t_grid = [100, 200, 300, 400, 500, 600, 700, 800]
    c_grid = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    kde_typ, kde_eva, kde_etr = np.zeros((N, len(t_grid))), np.zeros((N, len(t_grid))), np.zeros((N, len(t_grid)))
    gcm_typ, gcm_eva = np.zeros((N, len(c_grid))), np.zeros((N, len(c_grid)))
    n_typ = min(len(famA), len(famB)) - 1
    for s in range(N):
        rng = np.random.default_rng(seed_base + s)
        deck_rng = np.random.default_rng(seed_base + 500 + s)
        decks = {c: DeckSampler(len(v4[f"tr::{c}"]), deck_rng) for c in famA + famB}
        clsA, clsB = list(rng.permutation(famA)), list(rng.permutation(famB))
        catA_typ, catA_exc = clsA[:n_typ], clsB[n_typ]
        catB_typ, catB_exc = clsB[:n_typ], clsA[n_typ]
        XA, XB, tr_eA, tr_eB = [], [], [], []
        for _ in range(16 * 4):
            items = [(c, "A", False) for c in catA_typ] + [(catA_exc, "A", True)] + [(c, "B", False) for c in catB_typ] + [(catB_exc, "B", True)]
            for idx in rng.permutation(len(items)):
                c, lab, is_e = items[idx]
                z = v4[f"tr::{c}"][decks[c].draw()]
                (XA if lab == "A" else XB).append(z)
                if is_e:
                    (tr_eA if lab == "A" else tr_eB).append(z)
        XA, XB = np.stack(XA), np.stack(XB)
        Z_tA = np.concatenate([v4[f"va::{c}"][:5] for c in catA_typ])
        Z_tB = np.concatenate([v4[f"va::{c}"][:5] for c in catB_typ])
        Z_eA, Z_eB = v4[f"va::{catA_exc}"][:10], v4[f"va::{catB_exc}"][:10]
        Z_trA, Z_trB = np.stack(tr_eA[-10:]), np.stack(tr_eB[-10:])
        for ti, tv in enumerate(t_grid):
            ab = ac[tv]
            scale = ab / (2.0 * (1.0 - ab))
            def _sc(Z):
                lA = logsumexp_np(-sqdist_fast(Z, XA) * scale, axis=1) - np.log(len(XA))
                lB = logsumexp_np(-sqdist_fast(Z, XB) * scale, axis=1) - np.log(len(XB))
                return (lA > lB).astype(np.float64)
            kde_typ[s, ti] = 0.5 * (_sc(Z_tA).mean() + (1.0 - _sc(Z_tB)).mean())
            kde_eva[s, ti] = 0.5 * (_sc(Z_eA).mean() + (1.0 - _sc(Z_eB)).mean())
            kde_etr[s, ti] = 0.5 * (_sc(Z_trA).mean() + (1.0 - _sc(Z_trB)).mean())
        for ci_idx, cv in enumerate(c_grid):
            def _scg(Z):
                dA = np.sqrt(np.maximum(sqdist_fast(Z, XA), 0.0) / 256.0)
                dB = np.sqrt(np.maximum(sqdist_fast(Z, XB), 0.0) / 256.0)
                return (np.exp(-cv * dA).sum(1) > np.exp(-cv * dB).sum(1)).astype(np.float64)
            gcm_typ[s, ci_idx] = 0.5 * (_scg(Z_tA).mean() + (1.0 - _scg(Z_tB)).mean())
            gcm_eva[s, ci_idx] = 0.5 * (_scg(Z_eA).mean() + (1.0 - _scg(Z_eB)).mean())
    return {
        "multi_t_kde_rcg_exact": {
            "t_grid": t_grid,
            "typ_mean": [float(x) for x in kde_typ.mean(0)],
            "exc_val_mean": [float(x) for x in kde_eva.mean(0)],
            "exc_trn_mean": [float(x) for x in kde_etr.mean(0)],
        },
        "multi_c_gcm": {
            "c_grid": c_grid,
            "typ_mean": [float(x) for x in gcm_typ.mean(0)],
            "exc_val_mean": [float(x) for x in gcm_eva.mean(0)],
        },
    }


def part_sm98_all():
    t0 = time.time()
    rdm_eps, enc = load_rcg(dev, verbose=True)
    del enc; torch.cuda.empty_cache()
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    untrained_mlp = make_truly_untrained(rdm_eps.mlp)
    v4 = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v4.npz")))

    out = {"hygiene": "val_only_0pct_pilot_tr_and_va_v4", "config": COND_CFG, "pairs": {}}
    pairs = [
        ("car_boat", LAND, BOAT, 60000, True),
        ("car_dog",  LAND, DOGS, 61000, True),
        ("boat_dog", BOAT, DOGS, 61500, False),
    ]
    for pname, famA, famB, sb, run_pre in pairs:
        print(f"\n=== SM98 Pair: {pname} (seeds {sb}+, N=24) ===", flush=True)
        pr = {}
        pr["tabula_cond_rdm"] = _sm98_pair_run(
            untrained_mlp, ac, v4, famA, famB, sb, N=24,
            do_modes_n=12 if pname in ("car_boat", "car_dog") else 0,
        )
        print(f"  [Tabula {pname}] typ S1/S16={pr['tabula_cond_rdm']['val_typ']['mean'][0]:.3f}/{pr['tabula_cond_rdm']['val_typ']['mean'][-1]:.3f} | "
              f"exc_trn={pr['tabula_cond_rdm']['trn_exc']['mean'][0]:.3f}(p={pr['tabula_cond_rdm']['trn_exc']['vs50'][0]['p']:.3g})->"
              f"{pr['tabula_cond_rdm']['trn_exc']['mean'][-1]:.3f}(p={pr['tabula_cond_rdm']['trn_exc']['vs50'][-1]['p']:.3g}) | "
              f"exc_val={pr['tabula_cond_rdm']['val_exc']['mean'][0]:.3f}->{pr['tabula_cond_rdm']['val_exc']['mean'][-1]:.3f}", flush=True)
        print(f"    per-t fp32 typ={[round(x,3) for x in pr['tabula_cond_rdm']['per_t_fp32_neps32']['typ_mean']]} | "
              f"exc_val={[round(x,3) for x in pr['tabula_cond_rdm']['per_t_fp32_neps32']['exc_val_mean']]}", flush=True)
        if pname == "car_boat":
            pr["tabula_ls_ctrl"] = _sm98_pair_run(untrained_mlp, ac, v4, famA, famB, sb + 300, N=16, ls_ctrl=True)
            pr["tabula_shuf_ctrl"] = _sm98_pair_run(untrained_mlp, ac, v4, famA, famB, sb + 400, N=16, shuf_ctrl=True)
            print(f"  [Tabula CB ctrls] LS={pr['tabula_ls_ctrl']['val_typ']['mean'][-1]:.3f} | Shuf={pr['tabula_shuf_ctrl']['val_typ']['mean'][-1]:.3f}", flush=True)
        if run_pre:
            pr["pre_cond_rdm"] = _sm98_pair_run(rdm_eps.mlp, ac, v4, famA, famB, sb, N=24)
            print(f"  [Pre    {pname}] typ S16={pr['pre_cond_rdm']['val_typ']['mean'][-1]:.3f} | "
                  f"exc_trn={pr['pre_cond_rdm']['trn_exc']['mean'][0]:.3f}->{pr['pre_cond_rdm']['trn_exc']['mean'][-1]:.3f} | "
                  f"exc_val={pr['pre_cond_rdm']['val_exc']['mean'][0]:.3f}->{pr['pre_cond_rdm']['val_exc']['mean'][-1]:.3f}", flush=True)
        pr["multiscale_controls"] = _run_exact_rcg_multiscale(v4, famA, famB, sb, N=24)
        out["pairs"][pname] = pr

    p = os.path.join(ROOT, "results", "r5_sm98_all.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nSaved {p} in {time.time()-t0:.1f}s", flush=True)


def part_hr_hv_hc():
    t0 = time.time()
    rdm_eps, enc = load_rcg(dev, verbose=True)
    del enc; torch.cuda.empty_cache()
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    untrained_mlp = make_truly_untrained(rdm_eps.mlp)
    v4 = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v4.npz")))

    out = {"hygiene": "val_only_0pct_pilot_tr_and_va_v4", "config": COND_CFG, "models": {}}
    for mname, mlp in [("tabula_cond_rdm", untrained_mlp), ("pre_cond_rdm", rdm_eps.mlp)]:
        print(f"\n=== HR77 / HV76 / HC84: {mname} ===", flush=True)
        mr = {}

        # 1. HR77 (seeds 62000+, N=24) — BOTH studied-centroid AND independent class-mean unseen prototypes + coarse/fine fuzzy trace!
        uc_st_acc, uc_ind_acc, x1_acc, x10_acc, un_acc = [], [], [], [], []
        auc_uc1x_full, auc_uc1x_ind, auc_101x, auc_ucun = [], [], [], []
        auc_uc1x_coarse, auc_uc1x_fine, margins = [], [], []
        for s in range(24):
            rng = np.random.default_rng(62000 + s)
            cats = list(rng.choice(ALL_CLS, size=3, replace=False))
            L = ConditionalRDMLearner(mlp, ac, ["0", "1", "2"], dev, seed=62500 + s, **COND_CFG)
            z10, z1, zuc_st, zuc_ind, zun = [], [], [], [], []
            y10, y1, yuc_st, yuc_ind, yun, trials = [], [], [], [], [], []
            for ci, c in enumerate(cats):
                Ztr = v4[f"tr::{c}"][rng.choice(len(v4[f'tr::{c}']), 8, replace=False)]
                Zva = v4[f"va::{c}"]
                for j in range(2):
                    z10.append(Ztr[j]); y10.append(ci)
                    for _ in range(10):
                        trials.append((Ztr[j], str(ci)))
                for j in range(2, 8):
                    z1.append(Ztr[j]); y1.append(ci)
                    trials.append((Ztr[j], str(ci)))
                ord_st = np.argsort(np.linalg.norm(Zva - Ztr.mean(0, keepdims=True), axis=1))
                for j in ord_st[:4]:
                    zuc_st.append(Zva[j]); yuc_st.append(ci)
                for j in ord_st[-4:]:
                    zun.append(Zva[j]); yun.append(ci)
                # Independent class-mean prototype (using all 30 tr+va class photos)
                mu_ind = np.concatenate([v4[f"tr::{c}"], Zva]).mean(0, keepdims=True)
                ord_ind = np.argsort(np.linalg.norm(Zva - mu_ind, axis=1))
                for j in ord_ind[:4]:
                    zuc_ind.append(Zva[j]); yuc_ind.append(ci)
            for idx in rng.permutation(len(trials)):
                z, lab = trials[idx]
                L.study(torch.from_numpy(z), lab, lab_context=True)

            Z10, Z1, Zst, Zind, Zun = map(np.stack, (z10, z1, zuc_st, zuc_ind, zun))
            ll_st = L.loglik(torch.from_numpy(Zst)).cpu().numpy().T
            s_sorted = np.sort(ll_st, axis=1)
            margins.append(float((s_sorted[:, -1] - s_sorted[:, -2]).mean()))
            uc_st_acc.append(float((ll_st.argmax(1) == np.array(yuc_st)).mean()))
            uc_ind_acc.append(float((L.classify(torch.from_numpy(Zind)).argmax(1) == np.array(yuc_ind)).mean()))
            x1_acc.append(float((L.classify(torch.from_numpy(Z1)).argmax(1) == np.array(y1)).mean()))
            x10_acc.append(float((L.classify(torch.from_numpy(Z10)).argmax(1) == np.array(y10)).mean()))
            un_acc.append(float((L.classify(torch.from_numpy(Zun)).argmax(1) == np.array(yun)).mean()))

            r10 = L.recognize(torch.from_numpy(Z10)); r1 = L.recognize(torch.from_numpy(Z1))
            rst = L.recognize(torch.from_numpy(Zst)); rind = L.recognize(torch.from_numpy(Zind))
            run = L.recognize(torch.from_numpy(Zun))
            auc_uc1x_full.append(auroc_2groups(rst, r1))
            auc_uc1x_ind.append(auroc_2groups(rind, r1))
            auc_101x.append(auroc_2groups(r10, r1))
            auc_ucun.append(auroc_2groups(rst, run))
            # Fuzzy-trace coarse (500..700) vs fine (100..300) recognition AUROC!
            rst_c = L.recognize(torch.from_numpy(Zst), t_band=(500, 700))
            r1_c = L.recognize(torch.from_numpy(Z1), t_band=(500, 700))
            rst_f = L.recognize(torch.from_numpy(Zst), t_band=(100, 300))
            r1_f = L.recognize(torch.from_numpy(Z1), t_band=(100, 300))
            auc_uc1x_coarse.append(auroc_2groups(rst_c, r1_c))
            auc_uc1x_fine.append(auroc_2groups(rst_f, r1_f))
            del L; torch.cuda.empty_cache()

        mr["hr77"] = {
            "hard_uc_studied": t_summary(uc_st_acc), "hard_uc_indep": t_summary(uc_ind_acc),
            "hard_1x": t_summary(x1_acc), "hard_10x": t_summary(x10_acc), "hard_un": t_summary(un_acc),
            "paired_uc_vs_1x": paired_stats(uc_st_acc, x1_acc),
            "rec_auroc_uc_vs_1x": t_summary(auc_uc1x_full),
            "rec_auroc_uc_indep_vs_1x": t_summary(auc_uc1x_ind),
            "rec_auroc_10x_vs_1x": t_summary(auc_101x),
            "rec_auroc_uc_vs_un": t_summary(auc_ucun),
            "rec_auroc_uc_vs_1x_coarse500_700": t_summary(auc_uc1x_coarse),
            "rec_auroc_uc_vs_1x_fine100_300": t_summary(auc_uc1x_fine),
            "rec_pct_uc_gt_1x": float(np.mean([1.0 if x > 0.5 else 0.0 for x in auc_uc1x_full])),
            "logit_margin": t_summary(margins),
        }
        print(f"  HR77: UC={mr['hr77']['hard_uc_studied']['mean']:.3f} (ind={mr['hr77']['hard_uc_indep']['mean']:.3f}) / "
              f"1x={mr['hr77']['hard_1x']['mean']:.3f} / UN={mr['hr77']['hard_un']['mean']:.3f} | "
              f"Rec AUROC UC>1x={mr['hr77']['rec_auroc_uc_vs_1x']['mean']:.3f} (coarse={mr['hr77']['rec_auroc_uc_vs_1x_coarse500_700']['mean']:.3f}, "
              f"fine={mr['hr77']['rec_auroc_uc_vs_1x_fine100_300']['mean']:.3f}), 10x>1x={mr['hr77']['rec_auroc_10x_vs_1x']['mean']:.3f}", flush=True)

        # 2. HV76 (seeds 63000+, N=24) — exact standard 3/6/9 categories from 3 distinct families (Cars, Boats, Dogs)
        s3, s6, s9, lo, hi, rates = [], [], [], [], [], []
        for s in range(24):
            rng = np.random.default_rng(63000 + s)
            fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
            sizes = [3, 6, 9]; shift = s % 3
            cat_sizes = [sizes[(i + shift) % 3] for i in range(3)]
            L = ConditionalRDMLearner(mlp, ac, ["0", "1", "2"], dev, seed=63500 + s, **COND_CFG)
            trials, Zva_all, yva_all, is_lo_all, sz_all = [], [], [], [], []
            for ci, (fam, sz) in enumerate(zip(fams, cat_sizes)):
                studied_subs, unseen_subs = fam[:4], fam[4:6]
                used = {c: 0 for c in studied_subs}
                cat_tr = []
                for ki in range(sz):
                    sc = studied_subs[ki % 4]
                    z = v4[f"tr::{sc}"][used[sc]]; used[sc] += 1
                    cat_tr.append(z)
                    for _ in range(3):
                        trials.append((z, str(ci)))
                # Low-distortion: unseen val photos from studied subordinate classes; High: unseen subordinate classes
                Z_lo = np.concatenate([v4[f"va::{c}"][:2] for c in studied_subs])
                Z_hi = np.concatenate([v4[f"va::{c}"][:4] for c in unseen_subs])
                Zva_all.extend([Z_lo, Z_hi])
                yva_all.extend([np.full(len(Z_lo), ci), np.full(len(Z_hi), ci)])
                is_lo_all.extend([np.ones(len(Z_lo), dtype=bool), np.zeros(len(Z_hi), dtype=bool)])
                sz_all.extend([np.full(len(Z_lo) + len(Z_hi), sz)])
            for idx in rng.permutation(len(trials)):
                z, lab = trials[idx]
                L.study(torch.from_numpy(z), lab, lab_context=False)
            Zva_c = np.concatenate(Zva_all); yva_c = np.concatenate(yva_all)
            is_lo = np.concatenate(is_lo_all); sz_c = np.concatenate(sz_all)
            preds = L.classify(torch.from_numpy(Zva_c)).argmax(1)
            s3.append(float((preds[sz_c == 3] == yva_c[sz_c == 3]).mean()))
            s6.append(float((preds[sz_c == 6] == yva_c[sz_c == 6]).mean()))
            s9.append(float((preds[sz_c == 9] == yva_c[sz_c == 9]).mean()))
            lo.append(float((preds[is_lo] == yva_c[is_lo]).mean()))
            hi.append(float((preds[~is_lo] == yva_c[~is_lo]).mean()))
            # Response rates ordered by category size 3, 6, 9
            r_by_sz = [float((preds == cat_sizes.index(szv)).mean()) for szv in (3, 6, 9)]
            rates.append(r_by_sz)
            del L; torch.cuda.empty_cache()

        mr["hv76"] = {
            "size3": t_summary(s3), "size6": t_summary(s6), "size9": t_summary(s9),
            "low": t_summary(lo), "high": t_summary(hi),
            "paired_9_vs_3": paired_stats(s9, s3),
            "paired_lo_vs_hi": paired_stats(lo, hi),
            "pred_rates_by_size369": [float(x) for x in np.mean(rates, axis=0)],
        }
        print(f"  HV76: 3/6/9={mr['hv76']['size3']['mean']:.3f}/{mr['hv76']['size6']['mean']:.3f}/{mr['hv76']['size9']['mean']:.3f} "
              f"(9v3 p={mr['hv76']['paired_9_vs_3']['p']:.4g}) | Lo={mr['hv76']['low']['mean']:.3f} > Hi={mr['hv76']['high']['mean']:.3f} "
              f"(p={mr['hv76']['paired_lo_vs_hi']['p']:.4g}) | rates={[round(x,3) for x in mr['hv76']['pred_rates_by_size369']]}", flush=True)

        # 3. HC84 (seeds 64000+, N=24) — Feedback vs Soft-EM No-Feedback
        fb_all, nf_all, degs, logit_stds = [], [], [], []
        for s in range(24):
            rng = np.random.default_rng(64000 + s)
            fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
            sizes = [3, 6, 9]; shift = s % 3
            cat_sizes = [sizes[(i + shift) % 3] for i in range(3)]
            tr_items, Zva_all, yva_all = [], [], []
            for ci, (fam, sz) in enumerate(zip(fams, cat_sizes)):
                studied_subs, unseen_subs = fam[:4], fam[4:6]
                used = {c: 0 for c in studied_subs}
                for ki in range(sz):
                    sc = studied_subs[ki % 4]
                    z = v4[f"tr::{sc}"][used[sc]]; used[sc] += 1
                    tr_items.append((z, str(ci)))
                Zva_all.append(np.concatenate([v4[f"va::{c}"][:2] for c in studied_subs] + [v4[f"va::{c}"][:4] for c in unseen_subs]))
                yva_all.append(np.full(len(Zva_all[-1]), ci))
            Zva_c = np.concatenate(Zva_all); yva_c = np.concatenate(yva_all)

            # Feedback (3 epochs)
            L_fb = ConditionalRDMLearner(mlp, ac, ["0", "1", "2"], dev, seed=64500 + s, **COND_CFG)
            for _ in range(3):
                for idx in rng.permutation(len(tr_items)):
                    z, lab = tr_items[idx]
                    L_fb.study(torch.from_numpy(z), lab, lab_context=False)
            fb_all.append(float((L_fb.classify(torch.from_numpy(Zva_c)).argmax(1) == yva_c).mean()))
            del L_fb

            # No-Feedback (soft EM, 3 epochs)
            L_nf = ConditionalRDMLearner(mlp, ac, ["0", "1", "2"], dev, seed=64700 + s, **COND_CFG)
            for _ in range(3):
                for idx in rng.permutation(len(tr_items)):
                    z, _ = tr_items[idx]
                    L_nf.study(torch.from_numpy(z), None, lab_context=False)
            ll_nf = L_nf.loglik(torch.from_numpy(Zva_c)).cpu().numpy().T
            logit_stds.append(float(ll_nf.std(axis=1).mean()))
            preds_nf = ll_nf.argmax(1)
            nf_all.append(best_perm_acc(preds_nf, yva_c, 3))
            degs.append(1 if len(np.unique(preds_nf)) == 1 else 0)
            del L_nf; torch.cuda.empty_cache()

        mr["hc84"] = {
            "feedback": t_summary(fb_all),
            "nofeedback": t_summary(nf_all),
            "paired_fb_vs_nofb": paired_stats(fb_all, nf_all),
            "nofb_deg_count": int(sum(degs)),
            "nofb_pct_above_p95_50": float(np.mean([1.0 if x > 0.50 else 0.0 for x in nf_all])),
            "nofb_measured_logit_std": t_summary(logit_stds),
        }
        print(f"  HC84: FB={mr['hc84']['feedback']['mean']:.3f} > NoFB={mr['hc84']['nofeedback']['mean']:.3f} "
              f"(deg={mr['hc84']['nofb_deg_count']}/24, >p95={mr['hc84']['nofb_pct_above_p95_50']*100:.0f}%, "
              f"logit_std={mr['hc84']['nofb_measured_logit_std']['mean']:.3f})", flush=True)
        out["models"][mname] = mr

    p = os.path.join(ROOT, "results", "r5_hr_hv_hc.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nSaved {p} in {time.time()-t0:.1f}s", flush=True)


def part_track2b_celeba():
    t0 = time.time()
    rdm_eps, enc = load_rcg(dev, verbose=True)
    del enc; torch.cuda.empty_cache()
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    untrained_mlp = make_truly_untrained(rdm_eps.mlp)
    cz = np.load(os.path.join(ROOT, "results", "rcg_celeba6_id_disjoint_z.npz"))
    Z_tr, B_tr, Z_va, B_va = cz["Z_tr"].astype(np.float32), cz["B_tr"], cz["Z_va"].astype(np.float32), cz["B_va"]

    def bpools(cols):
        tp, vp = {}, {}
        for code in itertools.product((0, 1), repeat=len(cols)):
            tp[code] = Z_tr[np.all(B_tr[:, cols] == np.array(code), axis=1)]
            vp[code] = Z_va[np.all(B_va[:, cols] == np.array(code), axis=1)]
        return tp, vp
    tr4, va4 = bpools(ATTR4); tr3, va3 = bpools(ATTR3)

    # Exact GB88 normative values
    p_rare_s = np.array([0.6, 0.4, 0.3, 0.2]); p_comm_s = np.array([0.2, 0.3, 0.4, 0.6])
    pats = [tuple((k >> b) & 1 for b in range(4)) for k in range(1, 16)]
    pat_pr = np.array([np.prod([p_rare_s[i] if p[i] else 1 - p_rare_s[i] for i in range(4)]) for p in pats])
    pat_pc = np.array([np.prod([p_comm_s[i] if p[i] else 1 - p_comm_s[i] for i in range(4)]) for p in pats])
    pat_pall = 0.25 * pat_pr + 0.75 * pat_pc
    pat_post = (0.25 * pat_pr) / pat_pall
    s_pats = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    norm_single = [float(pat_post[pats.index(sp)]) for sp in s_pats]
    norm_marginal = [float(((pat_pall[[p[i] == 1 for p in pats]] / pat_pall[[p[i] == 1 for p in pats]].sum()) * pat_post[[p[i] == 1 for p in pats]]).sum()) for i in range(4)]

    ms1_des = designs.DESIGNS["ms78_exp1"]()
    ms1_h = pd.read_csv(os.path.join(ROOT, "data_human", "ms78_exp1_human.csv"), dtype={"Item": str})
    ms1_ac = {r.Item: (r.Rating if r.Category == "A" else 7 - r.Rating) for r in ms1_h.itertuples()}
    ms1_ord = [i for i in ms1_des.extra["human_order"] if i in ms1_ac]

    ms2_des = designs.DESIGNS["ms78_exp2"]()
    ms2_h = pd.read_csv(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv"), dtype={"Item": str})
    ms2_ac = {r.Item: (r.Rating if r.Category == "A" else 7 - r.Rating) for r in ms2_h.itertuples()}
    ms2_ord = [i for i in ms2_des.extra["human_order"] if i in ms2_ac]

    cf1_corr = designs.DESIGNS["cf82_exp1_correlated"]()
    cf1_unco = designs.DESIGNS["cf82_exp1_uncorrelated"]()
    cf4_des = designs.DESIGNS["cf82_exp4"]()

    out = {
        "hygiene": "celeb_id_disjoint_r5",
        "config": COND_CFG,
        "gb88_normative_marginal": norm_marginal,
        "gb88_normative_single": norm_single,
        "models": {},
        "gb88_ablations": {},
    }

    for mname, mlp in [("tabula_cond_rdm", untrained_mlp), ("pre_cond_rdm", rdm_eps.mlp)]:
        print(f"\n=== Track 2B CelebA: {mname} ===", flush=True)
        mr = {}

        # 1. GB88 (seeds 65000+, N=24)
        marg_np_l, marg_wp_l, sing_np_l, sing_wp_l = [], [], [], []
        for s in range(24):
            rng = np.random.default_rng(65000 + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4(code):
                c = [0] * 4
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
            L = ConditionalRDMLearner(mlp, ac, ["Rare", "Common"], dev, seed=65500 + s, **COND_CFG)
            for _ in range(250):
                is_r = rng.random() < 0.25
                ps = p_rare_s if is_r else p_comm_s
                while True:
                    pat = tuple(int(rng.random() < p) for p in ps)
                    if sum(pat) > 0:
                        break
                cc = mc4(pat)
                L.study(torch.from_numpy(tr4[cc][decks[cc].draw()]), "Rare" if is_r else "Common", lab_context=False)
            p_np, p_wp = [], []
            for pat in pats:
                Zp = va4[mc4(pat)][:12]
                L.use_prior = False
                p_np.append(float(L.classify(torch.from_numpy(Zp))[:, 0].mean()))
                L.use_prior = True
                p_wp.append(float(L.classify(torch.from_numpy(Zp))[:, 0].mean()))
            p_np, p_wp = np.array(p_np), np.array(p_wp)
            m_np, m_wp = [], []
            for i in range(4):
                msk = np.array([p[i] == 1 for p in pats])
                w = pat_pall[msk] / pat_pall[msk].sum()
                m_np.append(float((w * p_np[msk]).sum()))
                m_wp.append(float((w * p_wp[msk]).sum()))
            marg_np_l.append(m_np); marg_wp_l.append(m_wp)
            sing_np_l.append([float(p_np[pats.index(sp)]) for sp in s_pats])
            sing_wp_l.append([float(p_wp[pats.index(sp)]) for sp in s_pats])
            del L; torch.cuda.empty_cache()

        def _gb_sum(mat):
            arr = np.array(mat)
            means = [float(x) for x in arr.mean(0)]
            t_s1, p_s1 = ttest_1samp(arr[:, 0], 0.5)
            return {
                "mean": means, "se": [float(x) for x in arr.std(0, ddof=1) / math.sqrt(len(arr))],
                "monotone": bool(all(means[i] > means[i + 1] for i in range(3))),
                "s1_vs_50": {"t": float(t_s1), "p": float(p_s1)},
                "paired_s1_vs_s4": paired_stats(arr[:, 0], arr[:, 3]),
            }
        mr["gb88"] = {
            "marginal_lik_only": _gb_sum(marg_np_l),
            "marginal_with_prior": _gb_sum(marg_wp_l),
            "single_lik_only": _gb_sum(sing_np_l),
            "single_with_prior": _gb_sum(sing_wp_l),
        }
        print(f"  GB88: Marg Lik={[round(x,3) for x in mr['gb88']['marginal_lik_only']['mean']]} "
              f"(S1>S4 p={mr['gb88']['marginal_lik_only']['paired_s1_vs_s4']['p']:.3g}) | "
              f"Prior={[round(x,3) for x in mr['gb88']['marginal_with_prior']['mean']]}", flush=True)

        # 2. MS78 Exp 1 (66000+, N=24) & Exp 2 Balanced 5:5 (66500+) & Original 5:4 (66200+)
        pa1 = {it.name: [] for it in ms1_des.test}
        for s in range(24):
            rng = np.random.default_rng(66000 + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4(code):
                c = [0] * 4
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
            L = ConditionalRDMLearner(mlp, ac, ["A", "B"], dev, seed=66050 + s, **COND_CFG)
            for _ in range(20):
                for ii in rng.permutation(len(ms1_des.train)):
                    it = ms1_des.train[ii]; cc = mc4(it.code)
                    L.study(torch.from_numpy(tr4[cc][decks[cc].draw()]), it.label, lab_context=False)
            for it in ms1_des.test:
                pa1[it.name].append(float(L.classify(torch.from_numpy(va4[mc4(it.code)][:12]))[:, 0].mean()))
            del L; torch.cuda.empty_cache()
        m1 = {k: float(np.mean(v)) for k, v in pa1.items()}
        r1, p1 = spearmanr([m1[i] for i in ms1_ord], [ms1_ac[i] for i in ms1_ord])
        mr["ms78_exp1"] = {"spearman_human": float(r1), "spearman_p": float(p1)}

        ms2_res = {}
        for arm_lbl, bal, sb in [("balanced_5A5B", True, 66500), ("original_5A4B", False, 66200)]:
            pa2 = {it.name: [] for it in ms2_des.test}
            for s in range(24):
                rng = np.random.default_rng(sb + s)
                perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
                def mc4(code):
                    c = [0] * 4
                    for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                    return tuple(c)
                decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
                L = ConditionalRDMLearner(mlp, ac, ["A", "B"], dev, seed=sb + 100 + s, **COND_CFG)
                tr_list = list(ms2_des.train)
                if bal:
                    b_its = [it for it in tr_list if it.label == "B"]
                    tr_list = tr_list + [b_its[s % len(b_its)]]
                for _ in range(15):
                    for ii in rng.permutation(len(tr_list)):
                        it = tr_list[ii]; cc = mc4(it.code)
                        L.study(torch.from_numpy(tr4[cc][decks[cc].draw()]), it.label, lab_context=False)
                for it in ms2_des.test:
                    pa2[it.name].append(float(L.classify(torch.from_numpy(va4[mc4(it.code)][:12]))[:, 0].mean()))
                del L; torch.cuda.empty_cache()
            m2 = {k: float(np.mean(v)) for k, v in pa2.items()}
            r2, p2 = spearmanr([m2[i] for i in ms2_ord], [ms2_ac[i] for i in ms2_ord])
            ms2_res[arm_lbl] = {
                "spearman_human": float(r2), "spearman_p": float(p2),
                "item7": t_summary(pa2["7"]), "item4": t_summary(pa2["4"]),
                "paired_7_vs_4": paired_stats(pa2["7"], pa2["4"]),
                "all_items_mean": m2,
            }
        mr["ms78_exp2"] = ms2_res
        print(f"  MS78: E1 rho={r1:.3f} | E2 Bal rho={ms2_res['balanced_5A5B']['spearman_human']:.3f}, "
              f"7={ms2_res['balanced_5A5B']['item7']['mean']:.3f} vs 4={ms2_res['balanced_5A5B']['item4']['mean']:.3f} "
              f"(p={ms2_res['balanced_5A5B']['paired_7_vs_4']['p']:.4g})", flush=True)

        # 3. CF82 Exp 1 (67000+, N=24) & Exp 4 (67500+, N=24)
        cf_out = {}
        for cond_lbl, cdes, sb in [("correlated", cf1_corr, 67000), ("uncorrelated", cf1_unco, 67100)]:
            prop_c = []
            for s in range(24):
                rng = np.random.default_rng(sb + s)
                perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
                def mc4(code):
                    c = [0] * 4
                    for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                    return tuple(c)
                decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
                L = ConditionalRDMLearner(mlp, ac, ["Burlosis"], dev, seed=sb + 200 + s, **COND_CFG)
                cases = _cf_cases(cdes, rng)
                for _ in range(5):
                    for ci in rng.permutation(len(cases)):
                        cc = mc4(cases[ci])
                        L.study(torch.from_numpy(tr4[cc][decks[cc].draw()]), "Burlosis", lab_context=True)
                wins = []
                for _, acode, bcode in cdes.extra["pairs"]:
                    fa = float(L.recognize(torch.from_numpy(va4[mc4(acode)][:12])).mean())
                    fb = float(L.recognize(torch.from_numpy(va4[mc4(bcode)][:12])).mean())
                    wins.append(1.0 if fa > fb else (0.0 if fb > fa else 0.5))
                prop_c.append(float(np.mean(wins)))
                del L; torch.cuda.empty_cache()
            t_st, p_st = ttest_1samp(prop_c, 0.5)
            cf_out[f"exp1_{cond_lbl}"] = {"prop_consistent": t_summary(prop_c), "vs_50": {"t": float(t_st), "p": float(p_st)}}
        t_cu, p_cu = ttest_ind(cf_out["exp1_correlated"]["prop_consistent"]["raw"],
                               cf_out["exp1_uncorrelated"]["prop_consistent"]["raw"], equal_var=False)
        cf_out["exp1_corr_vs_uncorr"] = {"t": float(t_cu), "p": float(p_cu)}

        nc_p, ni_p = [], []
        for s in range(24):
            rng = np.random.default_rng(67500 + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4(code):
                c = [0] * 4
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
            L = ConditionalRDMLearner(mlp, ac, ["Terrigitis", "Midosis"], dev, seed=67600 + s, **COND_CFG)
            for _ in range(10):
                for ii in rng.permutation(len(cf4_des.train)):
                    it = cf4_des.train[ii]; cc = mc4(it.code)
                    L.study(torch.from_numpy(tr4[cc][decks[cc].draw()]), it.label, lab_context=False)
            c_l, i_l = [], []
            for it in cf4_des.test:
                if it.kind != "Old":
                    pT = float(L.classify(torch.from_numpy(va4[mc4(it.code)][:12]))[:, 0].mean())
                    (c_l if (it.code[2] == it.code[3]) else i_l).append(pT)
            nc_p.append(float(np.mean(c_l))); ni_p.append(float(np.mean(i_l)))
            del L; torch.cuda.empty_cache()
        cf_out["exp4"] = {"new_corr_pT": t_summary(nc_p), "new_inc_pT": t_summary(ni_p), "paired": paired_stats(nc_p, ni_p)}
        mr["cf82"] = cf_out
        print(f"  CF82: E1 corr={cf_out['exp1_correlated']['prop_consistent']['mean']:.3f} vs "
              f"uncorr={cf_out['exp1_uncorrelated']['prop_consistent']['mean']:.3f} (p={p_cu:.4g}) | "
              f"E4 corr={np.mean(nc_p):.3f} vs inc={np.mean(ni_p):.3f}", flush=True)

        # 4. SHJ (seeds 68000+, N=16, Varied & Canonical-8)
        shj_out = {"varied_faces": {}, "canonical_8faces": {}}
        for ti_idx, tname in enumerate(["shj_type1", "shj_type2", "shj_type4", "shj_type6"]):
            sdes = designs.DESIGNS[tname]()
            errs_v, errs_c = [], []
            for s in range(16):
                rng = np.random.default_rng(68000 + ti_idx * 200 + s)
                perm, flip = rng.permutation(3), rng.integers(0, 2, size=3)
                def mc3(code):
                    c = [0] * 3
                    for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                    return tuple(c)
                L_v = ConditionalRDMLearner(mlp, ac, ["A", "B"], dev, seed=68100 + ti_idx * 200 + s, **COND_CFG)
                decks = {c: DeckSampler(len(tr3[c]), rng) for c in tr3}
                es_v = 0.0
                for _ in range(12):
                    for ii in rng.permutation(len(sdes.train)):
                        it = sdes.train[ii]; cc = mc3(it.code)
                        L_v.study(torch.from_numpy(tr3[cc][decks[cc].draw()]), it.label, lab_context=False)
                    eb = [float((L_v.classify(torch.from_numpy(va3[mc3(it.code)][:12])).argmax(1) != (0 if it.label == "A" else 1)).mean()) for it in sdes.test]
                    es_v += float(np.mean(eb))
                errs_v.append(es_v); del L_v

                # Canonical-8
                canon = {c: tr3[c][rng.integers(len(tr3[c]))] for c in tr3}
                L_c = ConditionalRDMLearner(mlp, ac, ["A", "B"], dev, seed=68150 + ti_idx * 200 + s, **COND_CFG)
                es_c = 0.0
                for _ in range(12):
                    for ii in rng.permutation(len(sdes.train)):
                        it = sdes.train[ii]
                        L_c.study(torch.from_numpy(canon[mc3(it.code)]), it.label, lab_context=False)
                    Zc = np.stack([canon[mc3(it.code)] for it in sdes.test])
                    yc = np.array([0 if it.label == "A" else 1 for it in sdes.test])
                    es_c += float((L_c.classify(torch.from_numpy(Zc)).argmax(1) != yc).mean())
                errs_c.append(es_c); del L_c; torch.cuda.empty_cache()
            shj_out["varied_faces"][tname] = t_summary(errs_v)
            shj_out["canonical_8faces"][tname] = t_summary(errs_c)
        mr["shj"] = shj_out
        print(f"  SHJ Varied: I={shj_out['varied_faces']['shj_type1']['mean']:.2f} / "
              f"II={shj_out['varied_faces']['shj_type2']['mean']:.2f} / "
              f"IV={shj_out['varied_faces']['shj_type4']['mean']:.2f} / "
              f"VI={shj_out['varied_faces']['shj_type6']['mean']:.2f}", flush=True)
        out["models"][mname] = mr

    # Clean GB88 mechanistic ablations on Tabula-Rasa Cond-RDM (unfactored CE vs gen-only b=0)
    for ab_name, ab_ov in [
        ("tabula_unfactored_ce", dict(prior_factor_train=False)),
        ("tabula_gen_only_b0", dict(beta_post=0.0, prior_factor_train=False)),
    ]:
        marg_np_l, marg_wp_l = [], []
        for s in range(24):
            rng = np.random.default_rng(65000 + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4(code):
                c = [0] * 4
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
            cfg_ab = dict(COND_CFG); cfg_ab.update(ab_ov)
            L = ConditionalRDMLearner(untrained_mlp, ac, ["Rare", "Common"], dev, seed=65500 + s, **cfg_ab)
            for _ in range(250):
                is_r = rng.random() < 0.25
                ps = p_rare_s if is_r else p_comm_s
                while True:
                    pat = tuple(int(rng.random() < p) for p in ps)
                    if sum(pat) > 0:
                        break
                cc = mc4(pat)
                L.study(torch.from_numpy(tr4[cc][decks[cc].draw()]), "Rare" if is_r else "Common", lab_context=False)
            p_np, p_wp = [], []
            for pat in pats:
                Zp = va4[mc4(pat)][:12]
                L.use_prior = False; p_np.append(float(L.classify(torch.from_numpy(Zp))[:, 0].mean()))
                L.use_prior = True; p_wp.append(float(L.classify(torch.from_numpy(Zp))[:, 0].mean()))
            p_np, p_wp = np.array(p_np), np.array(p_wp)
            m_np, m_wp = [], []
            for i in range(4):
                msk = np.array([p[i] == 1 for p in pats])
                w = pat_pall[msk] / pat_pall[msk].sum()
                m_np.append(float((w * p_np[msk]).sum())); m_wp.append(float((w * p_wp[msk]).sum()))
            marg_np_l.append(m_np); marg_wp_l.append(m_wp)
            del L; torch.cuda.empty_cache()
        out["gb88_ablations"][ab_name] = {
            "marginal_lik_only": [float(x) for x in np.mean(marg_np_l, axis=0)],
            "marginal_with_prior": [float(x) for x in np.mean(marg_wp_l, axis=0)],
        }
        print(f"  [GB88 Ablation {ab_name}] Lik={[round(x,3) for x in out['gb88_ablations'][ab_name]['marginal_lik_only']]}", flush=True)

    p = os.path.join(ROOT, "results", "r5_track2b_celeba.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nSaved {p} in {time.time()-t0:.1f}s", flush=True)


def part_baselines_v5():
    """Matched non-diffusion baselines on the EXACT SAME Round-5 fresh seeds (60000-68000)."""
    t0 = time.time()
    v4 = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v4.npz")))
    cz = np.load(os.path.join(ROOT, "results", "rcg_celeba6_id_disjoint_z.npz"))
    Z_tr, B_tr, Z_va, B_va = cz["Z_tr"].astype(np.float32), cz["B_tr"], cz["Z_va"].astype(np.float32), cz["B_va"]

    def bpools(cols):
        tp, vp = {}, {}
        for code in itertools.product((0, 1), repeat=len(cols)):
            tp[code] = Z_tr[np.all(B_tr[:, cols] == np.array(code), axis=1)]
            vp[code] = Z_va[np.all(B_va[:, cols] == np.array(code), axis=1)]
        return tp, vp
    tr4, va4 = bpools(ATTR4); tr3, va3 = bpools(ATTR3)

    p_rare_s = np.array([0.6, 0.4, 0.3, 0.2]); p_comm_s = np.array([0.2, 0.3, 0.4, 0.6])
    pats = [tuple((k >> b) & 1 for b in range(4)) for k in range(1, 16)]
    pat_pr = np.array([np.prod([p_rare_s[i] if p[i] else 1 - p_rare_s[i] for i in range(4)]) for p in pats])
    pat_pc = np.array([np.prod([p_comm_s[i] if p[i] else 1 - p_comm_s[i] for i in range(4)]) for p in pats])
    pat_pall = 0.25 * pat_pr + 0.75 * pat_pc

    ms2_des = designs.DESIGNS["ms78_exp2"]()
    ms2_h = pd.read_csv(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv"), dtype={"Item": str})
    ms2_ac = {r.Item: (r.Rating if r.Category == "A" else 7 - r.Rating) for r in ms2_h.itertuples()}
    ms2_ord = [i for i in ms2_des.extra["human_order"] if i in ms2_ac]
    cf1_corr = designs.DESIGNS["cf82_exp1_correlated"]()
    cf1_unco = designs.DESIGNS["cf82_exp1_uncorrelated"]()

    def mk_base(mname, labels, seed):
        if mname == "cobweb": return NpCobweb(labels)
        if mname == "gcm_c16": return FixedEmptyGCM(labels, spec=16.0)
        if mname == "proto_c16": return NpProto(labels, spec=16.0)
        if mname == "mlp_1e3": return FastMLP(labels, lr=1e-3, seed=seed)
        if mname == "slow_mlp_1e4": return FastMLP(labels, lr=1e-4, seed=seed)
        if mname == "rising_c_gcm": return RisingGCM(labels, c0=0.5, c1=16.0)
        raise ValueError(mname)

    def b_study(m, mname, z, lab):
        if mname == "gcm_c16" and lab is None:
            # Soft/argmax self-labeling with neutral empty-class fallback
            p = m.classify(z[None])[0]
            lab = m.labels[int(np.argmax(p))]
        elif mname in ("cobweb", "proto_c16") and lab is None:
            p = m.classify(z[None])[0]
            lab = m.labels[int(np.argmax(p))]
        m.study(z, lab)

    out = {"hygiene": "v4_and_celeb_id_disjoint_r5", "models": {}, "hr77_gcm_csweep": {}}
    base_list = ["cobweb", "gcm_c16", "proto_c16", "mlp_1e3", "slow_mlp_1e4", "rising_c_gcm"]
    for mname in base_list:
        print(f"\n=== Baseline: {mname} ===", flush=True)
        mr = {"sm98": {}}
        # SM98 all 3 passing pairs
        for pname, famA, famB, sb in [("car_boat", LAND, BOAT, 60000), ("car_dog", LAND, DOGS, 61000), ("boat_dog", BOAT, DOGS, 61500)]:
            n_typ = min(len(famA), len(famB)) - 1
            vt, ve, te = np.zeros((24, 16)), np.zeros((24, 16)), np.zeros((24, 16))
            for s in range(24):
                rng = np.random.default_rng(sb + s)
                deck_rng = np.random.default_rng(sb + 500 + s)
                decks = {c: DeckSampler(len(v4[f"tr::{c}"]), deck_rng) for c in famA + famB}
                clsA, clsB = list(rng.permutation(famA)), list(rng.permutation(famB))
                catA_typ, catA_exc = clsA[:n_typ], clsB[n_typ]
                catB_typ, catB_exc = clsB[:n_typ], clsA[n_typ]
                M = mk_base(mname, ["A", "B"], sb + 1000 + s)
                tr_eA, tr_eB = [], []
                Z_tA = np.concatenate([v4[f"va::{c}"][:5] for c in catA_typ])
                Z_tB = np.concatenate([v4[f"va::{c}"][:5] for c in catB_typ])
                Z_eA, Z_eB = v4[f"va::{catA_exc}"][:10], v4[f"va::{catB_exc}"][:10]
                for seg in range(16):
                    if mname == "rising_c_gcm":
                        M.set_progress(seg / 15.0)
                    for _ in range(4):
                        items = [(c, "A", False) for c in catA_typ] + [(catA_exc, "A", True)] + [(c, "B", False) for c in catB_typ] + [(catB_exc, "B", True)]
                        for idx in rng.permutation(len(items)):
                            c, lab, is_e = items[idx]
                            z = v4[f"tr::{c}"][decks[c].draw()]
                            if is_e: (tr_eA if lab == "A" else tr_eB).append(z)
                            M.study(z, lab)
                    vt[s, seg] = 0.5 * ((M.classify(Z_tA).argmax(1) == 0).mean() + (M.classify(Z_tB).argmax(1) == 1).mean())
                    ve[s, seg] = 0.5 * ((M.classify(Z_eA).argmax(1) == 0).mean() + (M.classify(Z_eB).argmax(1) == 1).mean())
                    te[s, seg] = 0.5 * ((M.classify(np.stack(tr_eA[-10:])).argmax(1) == 0).mean() + (M.classify(np.stack(tr_eB[-10:])).argmax(1) == 1).mean())
            mr["sm98"][pname] = {
                "val_typ": [float(x) for x in vt.mean(0)],
                "val_exc": [float(x) for x in ve.mean(0)],
                "trn_exc": [float(x) for x in te.mean(0)],
            }
        print(f"  SM98 CB trn/val={mr['sm98']['car_boat']['trn_exc'][-1]:.3f}/{mr['sm98']['car_boat']['val_exc'][-1]:.3f} | "
              f"CD={mr['sm98']['car_dog']['trn_exc'][-1]:.3f}/{mr['sm98']['car_dog']['val_exc'][-1]:.3f} | "
              f"BD={mr['sm98']['boat_dog']['trn_exc'][-1]:.3f}/{mr['sm98']['boat_dog']['val_exc'][-1]:.3f}", flush=True)

        # HR77 (62000+, N=24)
        uc_a, x1_a, un_a, auc_u1, auc_101 = [], [], [], [], []
        for s in range(24):
            rng = np.random.default_rng(62000 + s)
            cats = list(rng.choice(ALL_CLS, size=3, replace=False))
            M = mk_base(mname, ["0", "1", "2"], 62500 + s)
            z10, z1, zuc, zun, yuc, y1, yun, trials = [], [], [], [], [], [], [], []
            for ci, c in enumerate(cats):
                Ztr = v4[f"tr::{c}"][rng.choice(len(v4[f'tr::{c}']), 8, replace=False)]
                Zva = v4[f"va::{c}"]
                for j in range(2):
                    z10.append(Ztr[j])
                    for _ in range(10): trials.append((Ztr[j], str(ci)))
                for j in range(2, 8):
                    z1.append(Ztr[j]); y1.append(ci); trials.append((Ztr[j], str(ci)))
                ord_st = np.argsort(np.linalg.norm(Zva - Ztr.mean(0, keepdims=True), axis=1))
                for j in ord_st[:4]: zuc.append(Zva[j]); yuc.append(ci)
                for j in ord_st[-4:]: zun.append(Zva[j]); yun.append(ci)
            for idx in rng.permutation(len(trials)):
                z, lab = trials[idx]; M.study(z, lab)
            if mname == "rising_c_gcm": M.set_progress(1.0)
            Z10, Z1, Zuc, Zun = map(np.stack, (z10, z1, zuc, zun))
            uc_a.append(float((M.classify(Zuc).argmax(1) == np.array(yuc)).mean()))
            x1_a.append(float((M.classify(Z1).argmax(1) == np.array(y1)).mean()))
            un_a.append(float((M.classify(Zun).argmax(1) == np.array(yun)).mean()))
            r10, r1, ruc = M.recognize(Z10), M.recognize(Z1), M.recognize(Zuc)
            auc_u1.append(auroc_2groups(ruc, r1)); auc_101.append(auroc_2groups(r10, r1))
        mr["hr77"] = {"uc": float(np.mean(uc_a)), "1x": float(np.mean(x1_a)), "un": float(np.mean(un_a)),
                      "rec_uc_1x": float(np.mean(auc_u1)), "rec_10_1x": float(np.mean(auc_101))}

        # HV76 (63000+, N=24)
        s3, s6, s9, lo, hi = [], [], [], [], []
        for s in range(24):
            rng = np.random.default_rng(63000 + s)
            fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
            sizes = [3, 6, 9]; shift = s % 3
            cat_sizes = [sizes[(i + shift) % 3] for i in range(3)]
            M = mk_base(mname, ["0", "1", "2"], 63500 + s)
            trials, Zva_all, yva_all, is_lo_all, sz_all = [], [], [], [], []
            for ci, (fam, sz) in enumerate(zip(fams, cat_sizes)):
                studied_subs, unseen_subs = fam[:4], fam[4:6]
                used = {c: 0 for c in studied_subs}
                for ki in range(sz):
                    sc = studied_subs[ki % 4]; z = v4[f"tr::{sc}"][used[sc]]; used[sc] += 1
                    for _ in range(3): trials.append((z, str(ci)))
                Z_lo = np.concatenate([v4[f"va::{c}"][:2] for c in studied_subs])
                Z_hi = np.concatenate([v4[f"va::{c}"][:4] for c in unseen_subs])
                Zva_all.extend([Z_lo, Z_hi]); yva_all.extend([np.full(len(Z_lo), ci), np.full(len(Z_hi), ci)])
                is_lo_all.extend([np.ones(len(Z_lo), dtype=bool), np.zeros(len(Z_hi), dtype=bool)])
                sz_all.extend([np.full(len(Z_lo) + len(Z_hi), sz)])
            for idx in rng.permutation(len(trials)):
                z, lab = trials[idx]; M.study(z, lab)
            if mname == "rising_c_gcm": M.set_progress(1.0)
            Zva_c, yva_c, is_lo, sz_c = np.concatenate(Zva_all), np.concatenate(yva_all), np.concatenate(is_lo_all), np.concatenate(sz_all)
            pr = M.classify(Zva_c).argmax(1)
            s3.append(float((pr[sz_c == 3] == yva_c[sz_c == 3]).mean()))
            s6.append(float((pr[sz_c == 6] == yva_c[sz_c == 6]).mean()))
            s9.append(float((pr[sz_c == 9] == yva_c[sz_c == 9]).mean()))
            lo.append(float((pr[is_lo] == yva_c[is_lo]).mean()))
            hi.append(float((pr[~is_lo] == yva_c[~is_lo]).mean()))
        mr["hv76"] = {"369": [float(np.mean(s3)), float(np.mean(s6)), float(np.mean(s9))], "lo_hi": [float(np.mean(lo)), float(np.mean(hi))]}

        # HC84 (64000+, N=24)
        fb_l, nf_l, degs = [], [], []
        for s in range(24):
            rng = np.random.default_rng(64000 + s)
            fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
            sizes = [3, 6, 9]; shift = s % 3
            cat_sizes = [sizes[(i + shift) % 3] for i in range(3)]
            tr_items, Zva_all, yva_all = [], [], []
            for ci, (fam, sz) in enumerate(zip(fams, cat_sizes)):
                studied_subs, unseen_subs = fam[:4], fam[4:6]
                used = {c: 0 for c in studied_subs}
                for ki in range(sz):
                    sc = studied_subs[ki % 4]; z = v4[f"tr::{sc}"][used[sc]]; used[sc] += 1
                    tr_items.append((z, str(ci)))
                Zva_all.append(np.concatenate([v4[f"va::{c}"][:2] for c in studied_subs] + [v4[f"va::{c}"][:4] for c in unseen_subs]))
                yva_all.append(np.full(len(Zva_all[-1]), ci))
            Zva_c, yva_c = np.concatenate(Zva_all), np.concatenate(yva_all)
            M_fb = mk_base(mname, ["0", "1", "2"], 64500 + s)
            for _ in range(3):
                for idx in rng.permutation(len(tr_items)): M_fb.study(*tr_items[idx])
            fb_l.append(float((M_fb.classify(Zva_c).argmax(1) == yva_c).mean()))
            if mname not in ("mlp_1e3", "slow_mlp_1e4", "rising_c_gcm"):
                M_nf = mk_base(mname, ["0", "1", "2"], 64700 + s)
                for _ in range(3):
                    for idx in rng.permutation(len(tr_items)):
                        b_study(M_nf, mname, tr_items[idx][0], None)
                pnf = M_nf.classify(Zva_c).argmax(1)
                nf_l.append(best_perm_acc(pnf, yva_c, 3))
                degs.append(1 if len(np.unique(pnf)) == 1 else 0)
        mr["hc84"] = {"fb": float(np.mean(fb_l)), "nofb": float(np.mean(nf_l)) if nf_l else None, "deg": int(sum(degs)) if nf_l else None}

        # Track 2B CelebA baselines for main 4 models (cobweb, gcm_c16, proto_c16, mlp_1e3)
        if mname in ("cobweb", "gcm_c16", "proto_c16", "mlp_1e3"):
            # GB88 (65000+, N=24)
            marg_l = []
            for s in range(24):
                rng = np.random.default_rng(65000 + s)
                perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
                def mc4(code):
                    c = [0] * 4
                    for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                    return tuple(c)
                decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
                M = mk_base(mname, ["Rare", "Common"], 65500 + s)
                for _ in range(250):
                    is_r = rng.random() < 0.25
                    ps = p_rare_s if is_r else p_comm_s
                    while True:
                        pat = tuple(int(rng.random() < p) for p in ps)
                        if sum(pat) > 0: break
                    cc = mc4(pat); M.study(tr4[cc][decks[cc].draw()], "Rare" if is_r else "Common")
                pp = np.array([float(M.classify(va4[mc4(pat)][:12])[:, 0].mean()) for pat in pats])
                marg_l.append([float(((pat_pall[[p[i] == 1 for p in pats]] / pat_pall[[p[i] == 1 for p in pats]].sum()) * pp[[p[i] == 1 for p in pats]]).sum()) for i in range(4)])
            mr["gb88_marginal"] = [float(x) for x in np.mean(marg_l, axis=0)]

            # MS78 Exp 2 Bal 5:5 (66500+, N=24)
            pa2 = {it.name: [] for it in ms2_des.test}
            for s in range(24):
                rng = np.random.default_rng(66500 + s)
                perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
                def mc4(code):
                    c = [0] * 4
                    for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                    return tuple(c)
                decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
                M = mk_base(mname, ["A", "B"], 66600 + s)
                tr_list = list(ms2_des.train) + [[it for it in ms2_des.train if it.label == "B"][s % 4]]
                for _ in range(15):
                    for ii in rng.permutation(len(tr_list)):
                        it = tr_list[ii]; cc = mc4(it.code); M.study(tr4[cc][decks[cc].draw()], it.label)
                for it in ms2_des.test:
                    pa2[it.name].append(float(M.classify(va4[mc4(it.code)][:12])[:, 0].mean()))
            m2 = {k: float(np.mean(v)) for k, v in pa2.items()}
            r2, _ = spearmanr([m2[i] for i in ms2_ord], [ms2_ac[i] for i in ms2_ord])
            mr["ms78_bal"] = {"rho": float(r2), "7": float(np.mean(pa2["7"])), "4": float(np.mean(pa2["4"])),
                              "p7v4": paired_stats(pa2["7"], pa2["4"])["p"]}

            # CF82 E1 (67000+, N=24, non-MLP)
            if mname != "mlp_1e3":
                cf_e1 = {}
                for cond_lbl, cdes, sb in [("corr", cf1_corr, 67000), ("uncorr", cf1_unco, 67100)]:
                    pc = []
                    for s in range(24):
                        rng = np.random.default_rng(sb + s)
                        perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
                        def mc4(code):
                            c = [0] * 4
                            for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                            return tuple(c)
                        decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
                        M = mk_base(mname, ["Burlosis"], sb + 200 + s)
                        cases = _cf_cases(cdes, rng)
                        for _ in range(5):
                            for ci in rng.permutation(len(cases)): M.study(tr4[mc4(cases[ci])][decks[mc4(cases[ci])].draw()], "Burlosis")
                        wins = [1.0 if float(M.recognize(va4[mc4(a)][:12]).mean()) > float(M.recognize(va4[mc4(b)][:12]).mean()) else 0.0 for _, a, b in cdes.extra["pairs"]]
                        pc.append(float(np.mean(wins)))
                    cf_e1[cond_lbl] = float(np.mean(pc))
                mr["cf82_e1"] = cf_e1

            # SHJ Varied (68000+, N=16)
            shj_v = {}
            for ti_idx, tname in enumerate(["shj_type1", "shj_type2", "shj_type4", "shj_type6"]):
                sdes = designs.DESIGNS[tname]()
                ev = []
                for s in range(16):
                    rng = np.random.default_rng(68000 + ti_idx * 200 + s)
                    perm, flip = rng.permutation(3), rng.integers(0, 2, size=3)
                    def mc3(code):
                        c = [0] * 3
                        for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                        return tuple(c)
                    M = mk_base(mname, ["A", "B"], 68100 + ti_idx * 200 + s)
                    decks = {c: DeckSampler(len(tr3[c]), rng) for c in tr3}
                    es = 0.0
                    for _ in range(12):
                        for ii in rng.permutation(len(sdes.train)):
                            it = sdes.train[ii]; cc = mc3(it.code); M.study(tr3[cc][decks[cc].draw()], it.label)
                        es += float(np.mean([float((M.classify(va3[mc3(it.code)][:12]).argmax(1) != (0 if it.label == "A" else 1)).mean()) for it in sdes.test]))
                    ev.append(es)
                shj_v[tname] = float(np.mean(ev))
            mr["shj_varied"] = shj_v

        out["models"][mname] = mr
        print(f"  HR={mr['hr77']['rec_uc_1x']:.2f} | HV={mr['hv76']['369']} | HC={mr['hc84']}", flush=True)

    # HR77 GCM c-sweep on seeds 62000+ (N=24)
    for cv in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
        au_ex, au_in, au_ns = [], [], []
        for s in range(24):
            rng = np.random.default_rng(62000 + s)
            cats = list(rng.choice(ALL_CLS, size=3, replace=False))
            Xm, z1, zst, zin = [], [], [], []
            for c in cats:
                Ztr = v4[f"tr::{c}"][rng.choice(len(v4[f'tr::{c}']), 8, replace=False)]
                Zva = v4[f"va::{c}"]
                for j in range(2):
                    for _ in range(10): Xm.append(Ztr[j])
                for j in range(2, 8): Xm.append(Ztr[j]); z1.append(Ztr[j])
                for j in np.argsort(np.linalg.norm(Zva - Ztr.mean(0, keepdims=True), axis=1))[:4]: zst.append(Zva[j])
                mu_i = np.concatenate([v4[f"tr::{c}"], Zva]).mean(0, keepdims=True)
                for j in np.argsort(np.linalg.norm(Zva - mu_i, axis=1))[:4]: zin.append(Zva[j])
            M = np.stack(Xm); Z1, Zst, Zin = map(np.stack, (z1, zst, zin))
            def _r(Z):
                return np.log(np.exp(-cv * np.sqrt(np.maximum(sqdist_fast(Z, M), 0.0) / 256.0)).sum(1) + 1e-30)
            au_ex.append(auroc_2groups(_r(Zst), _r(Z1)))
            au_in.append(auroc_2groups(_r(Zin), _r(Z1)))
            Z1n = Z1 + rng.normal(0, 0.25, size=Z1.shape).astype(np.float32)
            au_ns.append(auroc_2groups(_r(Zst), _r(Z1n)))
        out["hr77_gcm_csweep"][str(cv)] = {
            "exact_studied_cen": float(np.mean(au_ex)),
            "exact_indep_cen": float(np.mean(au_in)),
            "noisy_enc025": float(np.mean(au_ns)),
        }

    p = os.path.join(ROOT, "results", "r5_baselines.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nSaved {p} in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["sm98_all", "hr_hv_hc", "track2b_celeba", "baselines_v5"])
    args = ap.parse_args()
    if args.part == "sm98_all":
        part_sm98_all()
    elif args.part == "hr_hv_hc":
        part_hr_hv_hc()
    elif args.part == "track2b_celeba":
        part_track2b_celeba()
    elif args.part == "baselines_v5":
        part_baselines_v5()


if __name__ == "__main__":
    main()
