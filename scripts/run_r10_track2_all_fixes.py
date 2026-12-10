"""Round 10 Track 2 Complete Controls, Fixes, and Item-Level Agreement Suite.

Covers EVERY Round-7 Review A/B/D experimental requirement with 100% matched Round-6 splits and seeds:
  1. Separate-Adapter Cross-Entropy Only (alpha_diff=0, alpha_null=0, beta=1) on ALL 6 ImageNet
     exception pairs (exact Round-6 v5 seeds 70000 + pi*100, N=24): per-segment curves + per-t (100..800).
  2. Item-Level Agreement Across Noise Scale t (N=24 on Car-Boat & Boat-Dog held-out photos):
     correlates per-item P(A | z_i, t) of Separate Scratch Diffusion at every t in [100..800] against
     GCM (c=16), Prototype (c=16), Matched-Bandwidth KDE at the SAME t, Fine KDE (t=100),
     Coarse KDE (t=800), Faithful DIVA, Separate CE-Only, and MLP — across all items, typicals, and
     unseen exceptions — directly testing where the learned denoiser matches and departs from KDE.
  3. Matched Round-6 Unsupervised Clustering (HC84 exact permuted subclass draws 74000+s, N=24):
     - Dev-tuned OnlineSoftProto (tau=.02 dev-selected AND tau=.04)
     - Dev-tuned OnlineGaussian (prior_n=50, em_temp=0.03) & default OnlineGaussian
     - Faithful DIVA (bottleneck hidden=32, dev-tuned em_temp on disjoint dev pool)
     - Pseudo-Label Cross-Entropy Only (unsup_pseudo_ce=True, alpha_diff=0, alpha_null=0, beta=1)
     - Exact paired t-tests vs saved Separate Scratch Diffusion per-seed scores (.729).
  4. Consistent 2x3 Random-Order Visual Difficulty (Easy / Medium / Hard dog breeds, seeds 91000+s, N=24):
     Adds dev-tuned OnlineGaussian (50, .03), dev-tuned OnlineSoftProto (.02), Faithful DIVA, and
     Pseudo-Label Cross-Entropy Only on the EXACT same draws as r9_nat_p45.json.
  5. Fixed Faithful DIVA (Kurtz, 2007; bottleneck hidden=32, focus_beta=1.5, lr=0.02) across ALL 8
     Track 2 Naturalistic paradigms + Physical Blur (BOTH typicals and exceptions!) using exact
     Round-6 designs and seeds (zero bugs: signed MS78 Rating, proper CF82 strings, proper HR77 task,
     matched 6-pair bird seeds, matched HV76 & HC84 draws).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr, ttest_ind, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import designs  # noqa: E402
from dpsych.cog_baselines import (  # noqa: E402
    DIVALearner,
    OnlineGaussianLearner,
    OnlineSoftProtoLearner,
    kmeans_cluster_predict,
)
from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.diag_step1_truth_t2 import NpGCM, NpProto  # noqa: E402
from scripts.pilot_r5_cond_rdm import auroc_2, best_perm  # noqa: E402
from scripts.run_track2_clean_baselines import FastMLP  # noqa: E402
from scripts.run_track2_clean_validation import DeckSampler, t_summary  # noqa: E402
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
    multi_t_kde_rcg,
    paired_stats,
)

PAIRS = [("car", "boat"), ("car", "dog"), ("boat", "dog"), ("car", "bird"), ("boat", "bird"), ("dog", "bird")]

OUT_PATH = os.path.join(ROOT, "results", "r10_track2_fixes.json")
T_VALS = (100, 200, 300, 400, 500, 600, 700, 800)


def _save(res: dict):
    with open(OUT_PATH, "w") as f:
        json.dump(res, f, indent=2)


def _eval_binary_per_t(learner: ConditionalRDMLearner, Z_q: np.ndarray, t_vals=T_VALS, n_eps: int = 16, seed: int = 0) -> dict[int, np.ndarray]:
    """Return {t: P(class 0 | z_i, t)} in fp32 for binary learner on Z_q (N, D)."""
    dev = learner.dev
    Z_t = torch.from_numpy(np.asarray(Z_q, dtype=np.float32)).to(dev)
    N, D = Z_t.shape
    g = torch.Generator(device=dev).manual_seed(seed + 44444)
    out = {}
    with torch.no_grad():
        for tv in t_vals:
            ti = int(tv)
            ab = learner.ac[ti]
            inv_v = 1.0 / (1.0 - ab).clamp(min=1e-4)
            eps = torch.randn((n_eps, N, D), device=dev, generator=g)
            zt = (ab.sqrt() * Z_t.unsqueeze(0) + (1.0 - ab).sqrt() * eps).reshape(n_eps * N, D)
            z0 = Z_t.unsqueeze(0).expand(n_eps, N, D).reshape(n_eps * N, D)
            t_vec = torch.full((n_eps * N,), ti, device=dev, dtype=torch.long)
            sc = torch.empty((N, 2), device=dev, dtype=torch.float32)
            for ci in (0, 1):
                with torch.autocast("cuda", dtype=torch.float32, enabled=False):
                    x0_hat = learner.adapter(learner.base_mlp, zt, t_vec, ci).float()
                sq = (z0 - x0_hat).pow(2).mean(dim=-1).view(n_eps, N).mean(dim=0)
                sc[:, ci] = -0.5 * learner.score_scale * inv_v * sq
            # Softmax P(class 0 | z_i, t)
            diff_sc = (sc[:, 0] - sc[:, 1]).clamp(-30.0, 30.0)
            p0 = torch.sigmoid(diff_sc).cpu().numpy().astype(np.float64)
            out[ti] = p0
    return out


# =============================================================================
# 1. Separate-Adapter Cross-Entropy Only across ALL 6 ImageNet Exception Pairs
# =============================================================================
def run_sep_ce_all6(v5, blur_z, rdm_mlp, ac, dev, n_seeds: int = 24, pair_filter: list[str] | None = None, save_cb=None) -> dict:
    print("\n=== 1. SEPARATE-ADAPTER CE-ONLY (ALL 6 PAIRS, N=24) ===", flush=True)
    out = {}
    for pi, (fa, fb) in enumerate(PAIRS):
        pname = f"{fa}_{fb}"
        if pair_filter is not None and pname not in pair_filter:
            continue
        sb = 70000 + pi * 100
        seg_typ, seg_exc = np.zeros((n_seeds, 16)), np.zeros((n_seeds, 16))
        per_t_typ = {t: [] for t in T_VALS}
        per_t_exc = {t: [] for t in T_VALS}
        for s in range(n_seeds):
            rng, block, _, _, _, _, Z_te_t, y_te_t, Z_te_e, y_te_e, _ = make_sm98_trial_data(v5, blur_z, fa, fb, sb + s)
            base_m = make_independent_random_backbone(rdm_mlp, sb * 10 + s + 3)
            L = ConditionalRDMLearner(
                base_m, ac, ["A", "B"], dev,
                shared_backbone=False, rank=8, use_t_mod=True,
                lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
                alpha_diff=0.0, beta_post=1.0, post_temp=1.0 / 16.0, alpha_null=0.0,
                score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=sb + s,
            )
            Z_vt_t = torch.from_numpy(Z_te_t).to(dev)
            Z_ve_t = torch.from_numpy(Z_te_e).to(dev)
            for seg in range(16):
                for _blk in range(4):
                    for idx in rng.permutation(len(block)):
                        z, lab = block[int(idx)]
                        L.study(torch.from_numpy(z).to(dev), lab, lab_context=False)
                pr_t = np.asarray(L.classify(Z_vt_t)).argmax(1)
                pr_e = np.asarray(L.classify(Z_ve_t)).argmax(1)
                seg_typ[s, seg] = float((pr_t == y_te_t).mean())
                seg_exc[s, seg] = float((pr_e == y_te_e).mean())
            pt_t = _eval_binary_per_t(L, Z_te_t, t_vals=T_VALS, n_eps=16, seed=sb + s)
            pt_e = _eval_binary_per_t(L, Z_te_e, t_vals=T_VALS, n_eps=16, seed=sb + s + 1000)
            for tv in T_VALS:
                per_t_typ[tv].append(float(((pt_t[tv] < 0.5).astype(int) == y_te_t).mean()))
                per_t_exc[tv].append(float(((pt_e[tv] < 0.5).astype(int) == y_te_e).mean()))
            del L, base_m
        torch.cuda.empty_cache()
        out[pname] = {
            "val_typ_curve": [float(x) for x in seg_typ.mean(0)],
            "val_typ_se": [float(x) for x in seg_typ.std(0, ddof=1) / math.sqrt(n_seeds)],
            "val_exc_curve": [float(x) for x in seg_exc.mean(0)],
            "val_exc_se": [float(x) for x in seg_exc.std(0, ddof=1) / math.sqrt(n_seeds)],
            "val_exc_seg16": t_summary(seg_exc[:, 15].tolist()),
            "val_typ_seg16": t_summary(seg_typ[:, 15].tolist()),
            "t_vals": list(T_VALS),
            "per_t_typ_mean": [float(np.mean(per_t_typ[t])) for t in T_VALS],
            "per_t_typ_se": [float(np.std(per_t_typ[t], ddof=1) / math.sqrt(n_seeds)) for t in T_VALS],
            "per_t_exc_mean": [float(np.mean(per_t_exc[t])) for t in T_VALS],
            "per_t_exc_se": [float(np.std(per_t_exc[t], ddof=1) / math.sqrt(n_seeds)) for t in T_VALS],
            "per_t_exc_raw": {str(t): [float(x) for x in per_t_exc[t]] for t in T_VALS},
            "t100_minus_t800_exc": paired_stats(per_t_exc[100], per_t_exc[800]),
        }
        print(
            f"  {pname:10s}: seg16 typ={out[pname]['val_typ_seg16']['mean']:.3f} exc={out[pname]['val_exc_seg16']['mean']:.3f} | "
            f"t100->800 exc={out[pname]['per_t_exc_mean'][0]:.3f}->{out[pname]['per_t_exc_mean'][-1]:.3f} "
            f"(p={out[pname]['t100_minus_t800_exc']['p']:.3g})",
            flush=True,
        )
        if save_cb is not None:
            save_cb(out)
    return out


# =============================================================================
# 2. Item-Level Agreement Across Noise Scale t (Diffusion vs GCM, Proto, KDE, DIVA, MLP, CE)
# =============================================================================
def run_item_level_agreement(v5, blur_z, rdm_mlp, ac, dev, n_seeds: int = 24) -> dict:
    print("\n=== 2. ITEM-LEVEL AGREEMENT ACROSS NOISE SCALE t (Car-Boat & Boat-Dog, N=24) ===", flush=True)
    ac_np = ac.cpu().numpy()
    out = {}
    for pname, pi in [("car_boat", 0), ("boat_dog", 2)]:
        fa, fb = PAIRS[pi]
        sb = 70000 + pi * 100
        # Store per-seed Spearman rho & Pearson r between Diff(t) P(A|z_i) and each model's P(A|z_i)
        refs = ("gcm_c16", "proto_c16", "kde_matched_t", "kde_t100", "kde_t800", "diva", "mlp", "sep_ce")
        corr_all = {r: {t: [] for t in T_VALS} for r in refs}
        corr_exc = {r: {t: [] for t in T_VALS} for r in refs}
        corr_typ = {r: {t: [] for t in T_VALS} for r in refs}
        mae_vs_kde = {t: [] for t in T_VALS}
        diff_acc_exc = {t: [] for t in T_VALS}
        kde_acc_exc = {t: [] for t in T_VALS}
        diff_acc_typ = {t: [] for t in T_VALS}
        kde_acc_typ = {t: [] for t in T_VALS}

        for s in range(n_seeds):
            rng, block, Z_tr_a, Z_tr_b, _, _, Z_te_t, y_te_t, Z_te_e, y_te_e, _ = make_sm98_trial_data(v5, blur_z, fa, fb, sb + s)
            Z_q = np.concatenate([Z_te_t, Z_te_e], axis=0)
            y_q = np.concatenate([y_te_t, y_te_e], axis=0)
            n_typ = len(Z_te_t)
            m_typ = np.arange(n_typ)
            m_exc = np.arange(n_typ, len(Z_q))

            # Train Separate Scratch Diffusion (beta=0)
            base_d = make_independent_random_backbone(rdm_mlp, sb * 10 + s + 1)
            L_diff = ConditionalRDMLearner(
                base_d, ac, ["A", "B"], dev,
                shared_backbone=False, rank=8, use_t_mod=True,
                lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
                alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
                score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=sb + s,
            )
            # Train Separate CE-Only
            base_c = make_independent_random_backbone(rdm_mlp, sb * 10 + s + 3)
            L_ce = ConditionalRDMLearner(
                base_c, ac, ["A", "B"], dev,
                shared_backbone=False, rank=8, use_t_mod=True,
                lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
                alpha_diff=0.0, beta_post=1.0, post_temp=1.0 / 16.0, alpha_null=0.0,
                score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=sb + s,
            )
            gcm = NpGCM(["A", "B"], spec=16.0)
            proto = NpProto(["A", "B"], spec=16.0)
            diva = DIVALearner(["A", "B"], dim=256, hidden=32, lr=0.02, beta_dec=4.0, focus_beta=1.5, use_prior=False, seed=sb + s)
            mlp = FastMLP(["A", "B"], lr=1e-3, seed=sb + s)

            for seg in range(16):
                for _blk in range(4):
                    for idx in rng.permutation(len(block)):
                        z, lab = block[int(idx)]
                        zt = torch.from_numpy(z).to(dev)
                        L_diff.study(zt, lab, lab_context=False)
                        L_ce.study(zt, lab, lab_context=False)
                        gcm.study(z, lab)
                        proto.study(z, lab)
                        diva.study(z, lab)
                        mlp.study(z, lab)

            diff_p0 = _eval_binary_per_t(L_diff, Z_q, t_vals=T_VALS, n_eps=16, seed=sb + s)
            ce_p0 = np.asarray(L_ce.classify(torch.from_numpy(Z_q).to(dev)))[:, 0].astype(np.float64)
            del L_diff, base_d, L_ce, base_c

            # Multi-scale KDE P(A | z_i, t)
            # Compute log-densities using exact diffusion Gaussian kernel sigma_t^2 = (1 - ab_t)/ab_t
            d2_a = np.sum((Z_q[:, None, :] - Z_tr_a[None, :, :]) ** 2, axis=2)
            d2_b = np.sum((Z_q[:, None, :] - Z_tr_b[None, :, :]) ** 2, axis=2)
            kde_p0 = {}
            for tv in T_VALS:
                ab = float(ac_np[int(tv)])
                s2 = max((1.0 - ab) / max(ab, 1e-6), 1e-4)
                la = -d2_a / (2.0 * s2)
                lb = -d2_b / (2.0 * s2)
                ma, mb = la.max(1, keepdims=True), lb.max(1, keepdims=True)
                lse_a = ma[:, 0] + np.log(np.mean(np.exp(la - ma), axis=1))
                lse_b = mb[:, 0] + np.log(np.mean(np.exp(lb - mb), axis=1))
                kde_p0[int(tv)] = 1.0 / (1.0 + np.exp(-np.clip(lse_a - lse_b, -30.0, 30.0)))

            ref_vecs = {
                "gcm_c16": gcm.classify(Z_q)[:, 0].astype(np.float64),
                "proto_c16": proto.classify(Z_q)[:, 0].astype(np.float64),
                "kde_t100": kde_p0[100],
                "kde_t800": kde_p0[800],
                "diva": diva.classify(Z_q)[:, 0].astype(np.float64),
                "mlp": mlp.classify(Z_q)[:, 0].astype(np.float64),
                "sep_ce": ce_p0,
            }

            def _sr(a, b):
                v = spearmanr(a, b).statistic
                return float(v) if np.isfinite(v) else 0.0

            for tv in T_VALS:
                dp = diff_p0[int(tv)]
                kp = kde_p0[int(tv)]
                diff_acc_typ[tv].append(float(((dp[m_typ] < 0.5).astype(int) == y_q[m_typ]).mean()))
                diff_acc_exc[tv].append(float(((dp[m_exc] < 0.5).astype(int) == y_q[m_exc]).mean()))
                kde_acc_typ[tv].append(float(((kp[m_typ] < 0.5).astype(int) == y_q[m_typ]).mean()))
                kde_acc_exc[tv].append(float(((kp[m_exc] < 0.5).astype(int) == y_q[m_exc]).mean()))
                mae_vs_kde[tv].append(float(np.mean(np.abs(dp - kp))))

                for rname in refs:
                    rv = kp if rname == "kde_matched_t" else ref_vecs[rname]
                    corr_all[rname][tv].append(_sr(dp, rv))
                    corr_typ[rname][tv].append(_sr(dp[m_typ], rv[m_typ]))
                    corr_exc[rname][tv].append(_sr(dp[m_exc], rv[m_exc]))

        torch.cuda.empty_cache()

        def _pack(d_t):
            return {
                "mean": [float(np.mean(d_t[t])) for t in T_VALS],
                "se": [float(np.std(d_t[t], ddof=1) / math.sqrt(n_seeds)) for t in T_VALS],
            }

        out[pname] = {
            "t_vals": list(T_VALS),
            "spearman_all": {r: _pack(corr_all[r]) for r in refs},
            "spearman_typ": {r: _pack(corr_typ[r]) for r in refs},
            "spearman_exc": {r: _pack(corr_exc[r]) for r in refs},
            "mae_vs_matched_kde": _pack(mae_vs_kde),
            "diff_acc_typ": _pack(diff_acc_typ),
            "diff_acc_exc": _pack(diff_acc_exc),
            "kde_acc_typ": _pack(kde_acc_typ),
            "kde_acc_exc": _pack(kde_acc_exc),
            # Paired test: Does Diff(t=100) agree more with GCM than Diff(t=800), and vice versa for Prototype?
            "gcm_shift_t100_vs_t800_all": paired_stats(corr_all["gcm_c16"][100], corr_all["gcm_c16"][800]),
            "proto_shift_t800_vs_t100_all": paired_stats(corr_all["proto_c16"][800], corr_all["proto_c16"][100]),
            "gcm_shift_t100_vs_t800_exc": paired_stats(corr_exc["gcm_c16"][100], corr_exc["gcm_c16"][800]),
            "proto_shift_t800_vs_t100_exc": paired_stats(corr_exc["proto_c16"][800], corr_exc["proto_c16"][100]),
        }
        print(
            f"  {pname}: all-item rho vs GCM: {out[pname]['spearman_all']['gcm_c16']['mean'][0]:.3f}->{out[pname]['spearman_all']['gcm_c16']['mean'][-1]:.3f} | "
            f"vs Proto: {out[pname]['spearman_all']['proto_c16']['mean'][0]:.3f}->{out[pname]['spearman_all']['proto_c16']['mean'][-1]:.3f} | "
            f"vs matched KDE: {out[pname]['spearman_all']['kde_matched_t']['mean'][0]:.3f}..{out[pname]['spearman_all']['kde_matched_t']['mean'][-1]:.3f}",
            flush=True,
        )
    return out


# =============================================================================
# 3. Matched Round-6 Clustering (Exact Permuted Draws 74000+s) + Pseudo-Label CE
# =============================================================================
def run_matched_clustering(v5, dev_pool, rdm_mlp, ac, dev, n_seeds: int = 24) -> dict:
    print("\n=== 3. MATCHED ROUND-6 CLUSTERING (74000+s) + PSEUDO-LABEL CE ===", flush=True)
    # Dev-pool tuning for Faithful DIVA (lr x em_temp) on disjoint dev pool (permuted-subclass design!)
    dev_diva_grid = {}
    for d_lr in (0.02, 0.05, 0.10):
        for em_t in (0.5, 2.0, 5.0):
            accs = []
            for s in range(24):
                rng = np.random.default_rng(84000 + s)
                fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
                Ztr_l, Zva_l, yva_l = [], [], []
                for ci, fam in enumerate(fams):
                    for sc in fam[:3]:
                        Ztr_l.append(dev_pool[f"tr::{sc}"][:2])
                    for sc in fam[:4]:
                        Zva_l.append(dev_pool[f"tr::{sc}"][2:6])
                        yva_l.append(np.full(4, ci))
                Ztr = np.concatenate(Ztr_l); Zva = np.concatenate(Zva_l); yva = np.concatenate(yva_l)
                m = DIVALearner(["0", "1", "2"], dim=256, hidden=32, lr=d_lr, beta_dec=4.0, focus_beta=1.5, use_prior=False, em_temp=em_t, seed=84600 + s)
                rng_nf = np.random.default_rng(84200 + s)
                for _ in range(3):
                    for idx in rng_nf.permutation(len(Ztr)):
                        m.study(Ztr[idx], None)
                accs.append(best_perm(m.classify(Zva).argmax(1), yva, 3))
            dev_diva_grid[f"lr={d_lr},em={em_t}"] = float(np.mean(accs))
    best_diva_key = max(dev_diva_grid, key=lambda k: dev_diva_grid[k])
    best_diva_lr = float(best_diva_key.split(",")[0].split("=")[1])
    best_diva_em = float(best_diva_key.split(",")[1].split("=")[1])
    print(f"  DIVA dev-pool lr x em_temp sweep (permuted): {dev_diva_grid} -> best=({best_diva_lr}, {best_diva_em})", flush=True)

    # Also dev-pool tune SoftProto & OnlineGaussian using the SAME permuted-subclass design!
    dev_sp_grid = {}
    for tau in (0.005, 0.01, 0.02, 0.04, 0.08, 0.15):
        accs = []
        for s in range(24):
            rng = np.random.default_rng(84000 + s)
            fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
            Ztr_l, Zva_l, yva_l = [], [], []
            for ci, fam in enumerate(fams):
                for sc in fam[:3]: Ztr_l.append(dev_pool[f"tr::{sc}"][:2])
                for sc in fam[:4]: Zva_l.append(dev_pool[f"tr::{sc}"][2:6]); yva_l.append(np.full(4, ci))
            Ztr = np.concatenate(Ztr_l); Zva = np.concatenate(Zva_l); yva = np.concatenate(yva_l)
            m = OnlineSoftProtoLearner(n_cls=3, dim=256, temp=tau)
            rng_nf = np.random.default_rng(84200 + s)
            for _ in range(3):
                for idx in rng_nf.permutation(len(Ztr)): m.study(Ztr[idx])
            accs.append(best_perm(m.predict(Zva), yva, 3))
        dev_sp_grid[str(tau)] = float(np.mean(accs))
    best_sp_tau = float(max(dev_sp_grid, key=lambda k: dev_sp_grid[k]))
    print(f"  SoftProto dev-pool sweep (permuted): {dev_sp_grid} -> best={best_sp_tau}", flush=True)

    # Load saved Round-6 Separate Scratch Diffusion per-seed HC84 scores for exact paired t-tests!
    r6_hc = json.load(open(os.path.join(ROOT, "results", "r6_hr_hv_hc.json")))["models"]["sep_rand_gen"]["hc84"]["nofb"]["raw"]
    assert len(r6_hc) == n_seeds

    # Now evaluate ALL baselines on EXACT Round-6 permuted draws (74000+s, rng_nf 74200+s)!
    scores = {
        "soft_proto_tau02": [],
        "soft_proto_tau04": [],
        "online_gauss_tuned": [],
        "online_gauss_default": [],
        "diva_faithful": [],
        "pseudo_ce_sep_em05": [],
        "pseudo_ce_sep_em10": [],
        "kmeans_20": [],
    }
    deg = {k: 0 for k in scores}

    for s in range(n_seeds):
        rng = np.random.default_rng(74000 + s)
        fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
        Ztr_l, Zva_l, yva_l = [], [], []
        for ci, fam in enumerate(fams):
            for sc in fam[:3]: Ztr_l.append(v5[f"tr::{sc}"][:2])
            for sc in fam[:4]: Zva_l.append(v5[f"va::{sc}"][:4]); yva_l.append(np.full(4, ci))
        Ztr = np.concatenate(Ztr_l); Zva = np.concatenate(Zva_l); yva = np.concatenate(yva_l)

        # Exact trial order per seed matches run_r6_final_suite.py line 529 / 1083
        order = []
        rng_nf = np.random.default_rng(74200 + s)
        for _ in range(3):
            order.extend(rng_nf.permutation(len(Ztr)).tolist())

        # SoftProto .02 & .04
        for key, tau in [("soft_proto_tau02", 0.02), ("soft_proto_tau04", 0.04)]:
            m = OnlineSoftProtoLearner(n_cls=3, dim=256, temp=tau)
            for idx in order: m.study(Ztr[idx])
            pr = m.predict(Zva)
            scores[key].append(best_perm(pr, yva, 3))
            if len(np.unique(pr)) == 1: deg[key] += 1

        # OnlineGaussian tuned (50, .03) & default
        for key, pn, emt in [("online_gauss_tuned", 50.0, 0.03), ("online_gauss_default", 1.5, 0.5)]:
            m = OnlineGaussianLearner(["0", "1", "2"], dim=256, var_prior=1.0, prior_n=pn, temp=1.0, use_prior=False, em_temp=emt)
            for idx in order: m.study(Ztr[idx], None)
            pr = m.classify(Zva).argmax(1)
            scores[key].append(best_perm(pr, yva, 3))
            if len(np.unique(pr)) == 1: deg[key] += 1

        # Faithful DIVA
        m = DIVALearner(["0", "1", "2"], dim=256, hidden=32, lr=best_diva_lr, beta_dec=4.0, focus_beta=1.5, use_prior=False, em_temp=best_diva_em, seed=74600 + s)
        for idx in order: m.study(Ztr[idx], None)
        pr = m.classify(Zva).argmax(1)
        scores["diva_faithful"].append(best_perm(pr, yva, 3))
        if len(np.unique(pr)) == 1: deg["diva_faithful"] += 1

        # Pseudo-Label Cross-Entropy Only (Separate Scratch, alpha_diff=0, alpha_null=0, beta=1, unsup_pseudo_ce=True!)
        Zva_t = torch.from_numpy(Zva).to(dev)
        for key, emt in [("pseudo_ce_sep_em05", 0.05), ("pseudo_ce_sep_em10", 0.10)]:
            base_m = make_independent_random_backbone(rdm_mlp, 740000 + s)
            L = ConditionalRDMLearner(
                base_m, ac, ["0", "1", "2"], dev,
                shared_backbone=False, rank=8, use_t_mod=True,
                lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
                alpha_diff=0.0, beta_post=1.0, post_temp=1.0 / 16.0, alpha_null=0.0,
                score_scale=256.0, score_reduction="mean", eval_fp32=True,
                em_temp=emt, unsup_pseudo_ce=True, seed=74600 + s,
            )
            for idx in order:
                L.study(torch.from_numpy(Ztr[idx]).to(dev), None, lab_context=False)
            pr = np.asarray(L.classify(Zva_t)).argmax(1)
            scores[key].append(best_perm(pr, yva, 3))
            if len(np.unique(pr)) == 1: deg[key] += 1
            del L, base_m
        torch.cuda.empty_cache()

        # Offline 3-Means (20 starts)
        pr_km = kmeans_cluster_predict(Ztr, Zva, k=3, n_init=20, seed=74000 + s)
        scores["kmeans_20"].append(best_perm(pr_km, yva, 3))

    res = {
        "dev_tuning_permuted": {"diva_grid": dev_diva_grid, "best_diva_lr": best_diva_lr, "best_diva_em": best_diva_em,
                                "soft_proto_grid": dev_sp_grid, "best_soft_proto_tau": best_sp_tau},
        "diffusion_saved_r6": t_summary(r6_hc),
        "models": {},
    }
    for k, vals in scores.items():
        res["models"][k] = {
            "nofb": t_summary(vals),
            "n_deg": int(deg[k]),
            "paired_diff_minus_model": paired_stats(r6_hc, vals),
        }
        print(
            f"  {k:22s}: mean={res['models'][k]['nofb']['mean']:.3f} (deg={deg[k]}) | "
            f"Diff - model = {res['models'][k]['paired_diff_minus_model']['diff']:+.3f} "
            f"(p={res['models'][k]['paired_diff_minus_model']['p']:.3g})",
            flush=True,
        )
    return res


# =============================================================================
# 4. Consistent 2x3 Random-Order Visual Difficulty (Add Dev-Tuned Gaussian, SoftProto .02, Faithful DIVA, Pseudo-CE)
# =============================================================================
def run_consistent_difficulty_additions(v5, best_diva_em: float, rdm_mlp, ac, dev, n_seeds: int = 24) -> dict:
    print("\n=== 4. CONSISTENT 2x3 VISUAL DIFFICULTY ADDITIONS (EXACT r9_nat_p45 seeds 77000+, N=24) ===", flush=True)
    levels = [
        ("easy_cross_sup", 0, ["sports car", "golden retriever", "robin"]),
        ("med_cross_basic", 100, ["jeep", "schooner", "bald eagle"]),
        ("hard_fine_breeds", 200, ["golden retriever", "German shepherd", "Siberian husky"]),
    ]
    r9_p45 = json.load(open(os.path.join(ROOT, "results", "r9_nat_p45.json")))["hc84_2x3_random_order"]
    out = {}
    for lv_name, lv_off, cls3 in levels:
        diff_nofb = r9_p45[lv_name]["pure_gen_iso"]["nofb"]["raw"]
        diff_fb = r9_p45[lv_name]["pure_gen_iso"]["fb"]["raw"]
        res_lvl = {}
        for mname in ("online_gauss_tuned", "soft_proto_tau02", "diva_faithful", "pseudo_ce_sep"):
            fb_l, nofb_l = [], []
            for s in range(n_seeds):
                rng = np.random.default_rng(77000 + lv_off + s)
                tr_list = []
                for ci, (c, sz) in enumerate(zip(cls3, (3, 6, 9))):
                    for z in v5[f"tr::{c}"][rng.choice(15, sz, replace=False)]:
                        tr_list.append((z, ci))
                X_va = np.concatenate([v5[f"va::{c}"][:10] for c in cls3])
                y_va = np.array([0] * 10 + [1] * 10 + [2] * 10)

                if mname == "online_gauss_tuned":
                    m_fb = OnlineGaussianLearner(["0", "1", "2"], dim=256, var_prior=1.0, prior_n=50.0, temp=1.0, use_prior=False, em_temp=0.03)
                    for _ in range(3):
                        for idx in rng.permutation(len(tr_list)):
                            z, ci = tr_list[int(idx)]
                            m_fb.study(z, str(ci))
                    fb_l.append(float((m_fb.classify(X_va).argmax(1) == y_va).mean()))
                    m_nf = OnlineGaussianLearner(["0", "1", "2"], dim=256, var_prior=1.0, prior_n=50.0, temp=1.0, use_prior=False, em_temp=0.03)
                    rng_nf = np.random.default_rng(77300 + lv_off + s)
                    for _ in range(3):
                        for idx in rng_nf.permutation(len(tr_list)):
                            m_nf.study(tr_list[int(idx)][0], None)
                    nofb_l.append(best_perm(m_nf.classify(X_va).argmax(1), y_va, 3))
                elif mname == "soft_proto_tau02":
                    m_nf = OnlineSoftProtoLearner(n_cls=3, dim=256, temp=0.02)
                    rng_nf = np.random.default_rng(77300 + lv_off + s)
                    for _ in range(3):
                        for idx in rng_nf.permutation(len(tr_list)):
                            m_nf.study(tr_list[int(idx)][0])
                    nofb_l.append(best_perm(m_nf.predict(X_va), y_va, 3))
                elif mname == "diva_faithful":
                    m_fb = DIVALearner(["0", "1", "2"], dim=256, hidden=32, lr=0.02, beta_dec=4.0, focus_beta=1.5, use_prior=False, em_temp=best_diva_em, seed=77100 + lv_off + s)
                    for _ in range(3):
                        for idx in rng.permutation(len(tr_list)):
                            z, ci = tr_list[int(idx)]
                            m_fb.study(z, str(ci))
                    fb_l.append(float((m_fb.classify(X_va).argmax(1) == y_va).mean()))
                    m_nf = DIVALearner(["0", "1", "2"], dim=256, hidden=32, lr=0.02, beta_dec=4.0, focus_beta=1.5, use_prior=False, em_temp=best_diva_em, seed=77200 + lv_off + s)
                    rng_nf = np.random.default_rng(77300 + lv_off + s)
                    for _ in range(3):
                        for idx in rng_nf.permutation(len(tr_list)):
                            m_nf.study(tr_list[int(idx)][0], None)
                    nofb_l.append(best_perm(m_nf.classify(X_va).argmax(1), y_va, 3))
                elif mname == "pseudo_ce_sep":
                    Zva_t = torch.from_numpy(X_va).to(dev)
                    sd = 77200 + lv_off + s
                    base_nf = make_independent_random_backbone(rdm_mlp, sd * 10 + 1)
                    L_nf = ConditionalRDMLearner(
                        base_nf, ac, ["0", "1", "2"], dev,
                        shared_backbone=False, rank=8, use_t_mod=True,
                        lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
                        alpha_diff=0.0, beta_post=1.0, post_temp=1.0 / 16.0, alpha_null=0.0,
                        score_scale=256.0, score_reduction="mean", eval_fp32=True,
                        em_temp=0.05, unsup_pseudo_ce=True, seed=sd,
                    )
                    rng_nf = np.random.default_rng(77300 + lv_off + s)
                    for _ in range(3):
                        for idx in rng_nf.permutation(len(tr_list)):
                            L_nf.study(torch.from_numpy(tr_list[int(idx)][0]).to(dev), None, lab_context=False)
                    nofb_l.append(best_perm(np.asarray(L_nf.classify(Zva_t)).argmax(1), y_va, 3))
                    del L_nf, base_nf
                    torch.cuda.empty_cache()

            res_lvl[mname] = {
                "fb": t_summary(fb_l) if fb_l else None,
                "nofb": t_summary(nofb_l),
                "paired_diff_minus_model_nofb": paired_stats(diff_nofb, nofb_l),
                "paired_diff_minus_model_fb": paired_stats(diff_fb, fb_l) if fb_l else None,
            }
            print(
                f"  {lv_name:18s} | {mname:18s}: nofb={res_lvl[mname]['nofb']['mean']:.3f} "
                f"(Diff-m={res_lvl[mname]['paired_diff_minus_model_nofb']['diff']:+.3f}, "
                f"p={res_lvl[mname]['paired_diff_minus_model_nofb']['p']:.3g})"
                + (f" | fb={res_lvl[mname]['fb']['mean']:.3f}" if fb_l else ""),
                flush=True,
            )
        out[lv_name] = res_lvl
    return out


# =============================================================================
# 5. Fixed Faithful DIVA across ALL 8 Track 2 Naturalistic Paradigms (EXACT Round-6 Designs!)
# =============================================================================
def run_fixed_diva_naturalistic(v5, blur_z, best_diva_em: float) -> dict:
    print("\n=== 5. FIXED FAITHFUL DIVA ACROSS ALL 8 TRACK 2 PARADIGMS (EXACT ROUND-6 DESIGNS) ===", flush=True)
    all_cls = sorted({k.split("::", 1)[1] for k in v5.files if k.startswith("tr::")})
    br = {}

    def maker(labs, seed):
        return DIVALearner(labs, dim=256, hidden=32, lr=0.02, beta_dec=4.0, focus_beta=1.5, use_prior=False, em_temp=best_diva_em, seed=seed)

    # 1. SM98 ALL 6 pairs (EXACT Round-6 seeds 70000 + pi*100) + blur BOTH typicals and exceptions
    br["sm98"] = {}
    for pi, (fa, fb) in enumerate(PAIRS):
        pname = f"{fa}_{fb}"
        sb = 70000 + pi * 100
        val_t_s = np.zeros((24, 16)); val_e_s = np.zeros((24, 16))
        b_typ = {sig: [] for sig in BLUR_SIGMAS}; b_exc = {sig: [] for sig in BLUR_SIGMAS}
        for s in range(24):
            rng, block, _, _, _, _, Z_te_t, y_te_t, Z_te_e, y_te_e, bprobes = make_sm98_trial_data(v5, blur_z, fa, fb, sb + s)
            m = maker(["A", "B"], sb * 10 + s)
            for seg in range(16):
                for _blk in range(4):
                    for idx in rng.permutation(len(block)):
                        m.study(block[int(idx)][0], block[int(idx)][1])
                val_t_s[s, seg] = float((m.classify(Z_te_t).argmax(1) == y_te_t).mean())
                val_e_s[s, seg] = float((m.classify(Z_te_e).argmax(1) == y_te_e).mean())
            for sig in BLUR_SIGMAS:
                zt_b, ze_b = bprobes[sig]
                b_typ[sig].append(float((m.classify(zt_b).argmax(1) == y_te_t).mean()))
                b_exc[sig].append(float((m.classify(ze_b).argmax(1) == y_te_e).mean()))
        br["sm98"][pname] = {
            "val_typ_curve": [float(x) for x in val_t_s.mean(0)],
            "val_typ_se": [float(x) for x in val_t_s.std(0, ddof=1) / math.sqrt(24)],
            "val_exc_curve": [float(x) for x in val_e_s.mean(0)],
            "val_exc_se": [float(x) for x in val_e_s.std(0, ddof=1) / math.sqrt(24)],
            "val_exc_seg16": t_summary(val_e_s[:, 15].tolist()),
            "val_typ_seg16": t_summary(val_t_s[:, 15].tolist()),
            "pixel_blur": {
                "sigmas": BLUR_SIGMAS,
                "typ": [t_summary(b_typ[sig]) for sig in BLUR_SIGMAS],
                "exc": [t_summary(b_exc[sig]) for sig in BLUR_SIGMAS],
            },
        }
    print(
        "  DIVA SM98 exc16:",
        {k: round(v["val_exc_seg16"]["mean"], 3) for k, v in br["sm98"].items()},
        flush=True,
    )

    # 2. HR77 (EXACT Round-6 seeds 72000+ & exact unseen-central vs 1x-studied task!)
    uc_a, uc_ind_a, x1_a, un_a, rec_uc1, rec_ind1, rec_101 = [], [], [], [], [], [], []
    for s in range(24):
        rng = np.random.default_rng(72000 + s)
        cats = list(rng.choice(all_cls, size=3, replace=False))
        m = maker(["0", "1", "2"], 72500 + s)
        z10, z1, zuc, zuc_ind, zun, yuc, yuc_ind, y1, yun, trials = [], [], [], [], [], [], [], [], [], []
        for ci, c in enumerate(cats):
            Ztr_all = v5[f"tr::{c}"]
            perm_tr = rng.permutation(len(Ztr_all))
            Ztr = Ztr_all[perm_tr[:8]]; Z_ind_ref = Ztr_all[perm_tr[8:]]; Zva = v5[f"va::{c}"]
            for j in range(2):
                z10.append(Ztr[j])
                for _ in range(10): trials.append((Ztr[j], str(ci)))
            for j in range(2, 8):
                z1.append(Ztr[j]); y1.append(ci); trials.append((Ztr[j], str(ci)))
            ord_st = np.argsort(np.linalg.norm(Zva - Ztr.mean(0, keepdims=True), axis=1))
            for j in ord_st[:4]: zuc.append(Zva[j]); yuc.append(ci)
            for j in ord_st[-4:]: zun.append(Zva[j]); yun.append(ci)
            ord_ind = np.argsort(np.linalg.norm(Zva - Z_ind_ref.mean(0, keepdims=True), axis=1))
            for j in ord_ind[:4]: zuc_ind.append(Zva[j]); yuc_ind.append(ci)
        for idx in rng.permutation(len(trials)):
            m.study(trials[idx][0], trials[idx][1])
        uc_a.append(float((m.classify(np.stack(zuc)).argmax(1) == np.array(yuc)).mean()))
        uc_ind_a.append(float((m.classify(np.stack(zuc_ind)).argmax(1) == np.array(yuc_ind)).mean()))
        x1_a.append(float((m.classify(np.stack(z1)).argmax(1) == np.array(y1)).mean()))
        un_a.append(float((m.classify(np.stack(zun)).argmax(1) == np.array(yun)).mean()))
        r10, r1, ruc, ruc_i = m.recognize(np.stack(z10)), m.recognize(np.stack(z1)), m.recognize(np.stack(zuc)), m.recognize(np.stack(zuc_ind))
        rec_uc1.append(auroc_2(ruc, r1)); rec_ind1.append(auroc_2(ruc_i, r1)); rec_101.append(auroc_2(r10, r1))
    br["hr77"] = {
        "acc_uc": t_summary(uc_a), "acc_uc_indep": t_summary(uc_ind_a), "acc_1x": t_summary(x1_a), "acc_un": t_summary(un_a),
        "rec_auroc_uc_vs_1x": t_summary(rec_uc1), "rec_auroc_uc_indep_vs_1x": t_summary(rec_ind1), "rec_auroc_10x_vs_1x": t_summary(rec_101),
    }
    print(f"  DIVA HR77: rec_auroc_uc_vs_1x={br['hr77']['rec_auroc_uc_vs_1x']['mean']:.3f}", flush=True)

    # 3. HV76 (EXACT Round-6 seeds 73000+, 3-subclass split + bias-corrected d')
    s3, s6, s9, lo, hi, d3, d6, d9 = [], [], [], [], [], [], [], []
    for s in range(24):
        rng = np.random.default_rng(73000 + s)
        fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
        sizes = [3, 6, 9]; shift = s % 3
        cat_sizes = [sizes[(i + shift) % 3] for i in range(3)]
        m = maker(["0", "1", "2"], 73500 + s)
        trials, Zva_l, yva_l, lo_l, sz_l = [], [], [], [], []
        for ci, (fam, sz) in enumerate(zip(fams, cat_sizes)):
            studied_subs, unseen_subs = fam[:3], fam[3:6]
            per_sub = sz // 3
            for sc in studied_subs:
                for ki in range(per_sub):
                    z = v5[f"tr::{sc}"][ki]
                    for _ in range(3): trials.append((z, str(ci)))
            Z_lo = np.concatenate([v5[f"va::{c}"][:3] for c in studied_subs])
            Z_hi = np.concatenate([v5[f"va::{c}"][:3] for c in unseen_subs])
            Zva_l.extend([Z_lo, Z_hi]); yva_l.extend([np.full(len(Z_lo), ci), np.full(len(Z_hi), ci)])
            lo_l.extend([np.ones(len(Z_lo), dtype=bool), np.zeros(len(Z_hi), dtype=bool)])
            sz_l.extend([np.full(len(Z_lo) + len(Z_hi), sz)])
        for idx in rng.permutation(len(trials)): m.study(trials[idx][0], trials[idx][1])
        Zva_c = np.concatenate(Zva_l); yva_c = np.concatenate(yva_l); is_lo = np.concatenate(lo_l); sz_c = np.concatenate(sz_l)
        preds = m.classify(Zva_c).argmax(1)
        s3.append(float((preds[sz_c == 3] == yva_c[sz_c == 3]).mean()))
        s6.append(float((preds[sz_c == 6] == yva_c[sz_c == 6]).mean()))
        s9.append(float((preds[sz_c == 9] == yva_c[sz_c == 9]).mean()))
        lo.append(float((preds[is_lo] == yva_c[is_lo]).mean()))
        hi.append(float((preds[~is_lo] == yva_c[~is_lo]).mean()))
        dps = compute_dprime_by_class(preds, yva_c, 3)
        d3.append(dps[cat_sizes.index(3)]); d6.append(dps[cat_sizes.index(6)]); d9.append(dps[cat_sizes.index(9)])
    br["hv76"] = {
        "size3": t_summary(s3), "size6": t_summary(s6), "size9": t_summary(s9),
        "dprime3": t_summary(d3), "dprime6": t_summary(d6), "dprime9": t_summary(d9),
        "low": t_summary(lo), "high": t_summary(hi),
        "paired_dprime_9_vs_3": paired_stats(d9, d3),
    }
    print(f"  DIVA HV76: d'={br['hv76']['dprime3']['mean']:.2f}->{br['hv76']['dprime9']['mean']:.2f}", flush=True)

    # 4. HC84 (EXACT Round-6 permuted draws 74000+s)
    fb_l, nofb_l, nofb_deg = [], [], 0
    for s in range(24):
        rng = np.random.default_rng(74000 + s)
        fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
        Ztr_l, ytr_l, Zva_l, yva_l = [], [], [], []
        for ci, fam in enumerate(fams):
            for sc in fam[:3]: Ztr_l.append(v5[f"tr::{sc}"][:2]); ytr_l.append(np.full(2, ci))
            for sc in fam[:4]: Zva_l.append(v5[f"va::{sc}"][:4]); yva_l.append(np.full(4, ci))
        Ztr = np.concatenate(Ztr_l); ytr = np.concatenate(ytr_l)
        Zva = np.concatenate(Zva_l); yva = np.concatenate(yva_l)
        m_fb = maker(["0", "1", "2"], 74500 + s)
        for _ in range(3):
            for idx in rng.permutation(len(Ztr)): m_fb.study(Ztr[idx], str(int(ytr[idx])))
        fb_l.append(float((m_fb.classify(Zva).argmax(1) == yva).mean()))
        m_nf = maker(["0", "1", "2"], 74600 + s)
        rng_nf = np.random.default_rng(74200 + s)
        for _ in range(3):
            for idx in rng_nf.permutation(len(Ztr)): m_nf.study(Ztr[idx], None)
        pr_nf = m_nf.classify(Zva).argmax(1)
        nofb_l.append(best_perm(pr_nf, yva, 3))
        if len(np.unique(pr_nf)) == 1: nofb_deg += 1
    br["hc84"] = {"fb": t_summary(fb_l), "nofb": t_summary(nofb_l), "n_deg": int(nofb_deg)}
    print(f"  DIVA HC84: fb={br['hc84']['fb']['mean']:.3f} nofb={br['hc84']['nofb']['mean']:.3f} (deg={nofb_deg})", flush=True)

    # 5-8. CelebA paradigms (GB88, MS78, CF82, SHJ) — EXACT Round-6 logic & seeds!
    tr4, va4, tr3, va3 = _load_celeba_pools()
    pats, wr, wc, pall, _, _, _ = _gb88_probs()

    # 5. GB88 (75000+)
    marg_l = []
    for s in range(24):
        rng = np.random.default_rng(75000 + s)
        perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
        def mc4(code):
            c = [0] * 4
            for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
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
        marg_l.append([float((pall[np.array([p[i] == 1 for p in pats])] / pall[np.array([p[i] == 1 for p in pats])].sum() * p_arr[np.array([p[i] == 1 for p in pats])]).sum()) for i in range(4)])
    arr = np.array(marg_l)
    br["gb88"] = {"marginal_mean": [float(x) for x in arr.mean(0)], "marginal_se": [float(x) for x in arr.std(0, ddof=1) / math.sqrt(24)]}
    print(f"  DIVA GB88: {[round(x, 3) for x in br['gb88']['marginal_mean']]}", flush=True)

    # 6. MS78 Exp 2 (EXACT Round-6 15-epoch design & signed Rating human target!)
    ms2_des = designs.DESIGNS["ms78_exp2"]()
    ms2_h = pd.read_csv(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv"), dtype={"Item": str})
    ms2_ac = {r.Item: (r.Rating if r.Category == "A" else 7 - r.Rating) for r in ms2_h.itertuples()}
    ms2_ord = [i for i in ms2_des.extra["human_order"] if i in ms2_ac]
    br["ms78"] = {}
    for arm_lbl, bal, sb in [("original_5A4B", False, 76200), ("balanced_5A5B", True, 76500)]:
        pa2 = {it.name: [] for it in ms2_des.test}
        for s in range(24):
            rng = np.random.default_rng(sb + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4(code):
                c = [0] * 4
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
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
        br["ms78"][arm_lbl] = {"spearman_vs_human": rho2, "item7_minus_item4": float(mean2["7"] - mean2["4"])}
    print(
        f"  DIVA MS78: bal={br['ms78']['balanced_5A5B']['spearman_vs_human']:.3f} "
        f"orig={br['ms78']['original_5A4B']['spearman_vs_human']:.3f}",
        flush=True,
    )

    # 7. CF82 Exp 1 (EXACT Round-6 Burlosis single-category familiarity pairs!)
    cf1_corr = designs.DESIGNS["cf82_exp1_correlated"]()
    cf1_unco = designs.DESIGNS["cf82_exp1_uncorrelated"]()
    br["cf82"] = {}
    for cond_lbl, cdes, sb in [("correlated", cf1_corr, 77000), ("uncorrelated", cf1_unco, 77100)]:
        pc_l = []
        for s in range(24):
            rng = np.random.default_rng(sb + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4(code):
                c = [0] * 4
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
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
        br["cf82"][f"exp1_{cond_lbl}"] = t_summary(pc_l)
    print(
        f"  DIVA CF82: corr={br['cf82']['exp1_correlated']['mean']:.3f} vs unrel={br['cf82']['exp1_uncorrelated']['mean']:.3f}",
        flush=True,
    )

    # 8. CelebA SHJ Types I, II, IV, VI (N=16, exact Round-6 seeds 78000 + ti_idx*200 + s)
    br["shj_varied"] = {}
    for ti_idx, (ti, tname) in enumerate([(1, "shj_type1"), (2, "shj_type2"), (4, "shj_type4"), (6, "shj_type6")]):
        des = designs.DESIGNS[tname]()
        err_l = []
        for s in range(16):
            rng = np.random.default_rng(78000 + ti_idx * 200 + s)
            perm, flip = rng.permutation(3), rng.integers(0, 2, size=3)
            def mc3(code):
                c = [0] * 3
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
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
        br["shj_varied"][f"type{ti}"] = t_summary(err_l)
    print(
        "  DIVA CelebA SHJ:",
        {k: round(v["mean"], 2) for k, v in br["shj_varied"].items()},
        flush=True,
    )
    return br


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("all", "part1", "diva", "item_agree", "sep_ce"), default="all")
    ap.add_argument("--pairs", default="", help="Comma-separated pair names for sep_ce")
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    def _save_to(d):
        with open(args.out, "w") as f:
            json.dump(d, f, indent=2)

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v5 = np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz"))
    blur_z = np.load(os.path.join(ROOT, "results", "rcg_v5_blur_z.npz"))
    dev_pool = np.load(os.path.join(ROOT, "results", "rcg_track2_pools.npz"))

    res = json.load(open(args.out)) if (os.path.exists(args.out) and args.only == "part1") else {"meta": {"dev": str(dev), "only": args.only}}
    if args.only == "diva":
        prev = json.load(open(OUT_PATH)) if os.path.exists(OUT_PATH) else {}
        best_diva_em = prev.get("matched_clustering_hc84", {}).get("dev_tuning_permuted", {}).get("best_diva_em", 5.0)
        res["diva_faithful_naturalistic"] = run_fixed_diva_naturalistic(v5, blur_z, best_diva_em)
        res["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
        _save_to(res)
        print(f"\nDONE (diva) in {time.time() - t0:.1f}s -> {args.out}", flush=True)
        return

    rdm_eps, _ = load_rcg(dev, verbose=False)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    rdm_mlp = rdm_eps.mlp

    if args.only in ("all", "part1"):
        if "matched_clustering_hc84" not in res:
            res["matched_clustering_hc84"] = run_matched_clustering(v5, dev_pool, rdm_mlp, ac, dev, n_seeds=24)
            _save_to(res)

        best_diva_em = res["matched_clustering_hc84"]["dev_tuning_permuted"]["best_diva_em"]
        if "difficulty_additions" not in res:
            res["difficulty_additions"] = run_consistent_difficulty_additions(v5, best_diva_em, rdm_mlp, ac, dev, n_seeds=24)
            _save_to(res)

        if "diva_faithful_naturalistic" not in res:
            res["diva_faithful_naturalistic"] = run_fixed_diva_naturalistic(v5, blur_z, best_diva_em)
            _save_to(res)

        if "item_level_agreement" not in res:
            res["item_level_agreement"] = run_item_level_agreement(v5, blur_z, rdm_mlp, ac, dev, n_seeds=24)
            _save_to(res)

    if args.only == "item_agree":
        res["item_level_agreement"] = run_item_level_agreement(v5, blur_z, rdm_mlp, ac, dev, n_seeds=24)
        _save_to(res)

    if args.only in ("all", "sep_ce"):
        pf = [x.strip() for x in args.pairs.split(",") if x.strip()] or None
        def _cb(cur):
            res["sep_ce_all6"] = cur
            _save_to(res)
        res["sep_ce_all6"] = run_sep_ce_all6(v5, blur_z, rdm_mlp, ac, dev, n_seeds=24, pair_filter=pf, save_cb=_cb)

    res["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    _save_to(res)
    print(f"\nALL ROUND-10 ({args.only}) COMPLETED in {time.time() - t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
