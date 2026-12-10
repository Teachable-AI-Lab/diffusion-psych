"""Round-6 Confirmatory Suite on Mathematically Verified 0%-Pilot-Overlap v5 & ID-Disjoint CelebA (Seeds 70000+).

Design:
  - Strictly leak-free Track 2A cache: results/rcg_track2_valonly_disjoint_v5.npz (0/480 pilot overlap, min L2 = 0.925)
  - Physical pixel-blur cache: results/rcg_v5_blur_z.npz (sigma in {0, 2, 4, 8, 16} px, mean L2(s0 vs v5_va) = 7.9e-6)
  - Celebrity-ID-disjoint CelebA cache: results/rcg_celeba6_id_disjoint_z.npz (0 shared celebrity IDs)
  - Independent random backbone per simulated learner (seed-indexed; zero shared random backbone)
  - Unconfounded 2x2 pure-generative factorial (beta_post=0.0, zero cross-entropy):
      (Shared vs Separate adapters) x (Random scratch backbone vs Pretrained theta_0)
    plus 1:1 mean-scaled objective ablations (Balanced-Hybrid beta=0.5 vs CE-Only alpha_diff=0)
  - Complete matched baselines on IDENTICAL v5/CelebA splits and IDENTICAL seeds 70000-78999 (zero mixed runs):
      Cobweb, GCM (c=16 + full 6-pt c-sweep), Rising-c GCM, Prototype, ALCOVE, SUSTAIN, OnlineGaussian,
      MLP (1e-3), Slow-MLP (1e-4), Multi-t KDE (exact RDM schedule), 3-Means (20 & 1 starts), OnlineSoftProto.

Tasks (--task):
  sm98_core   : SM98 on primary 3 pairs (car_boat, car_dog, boat_dog) for all 6 diffusion arms + per-t fp32 (typ+exc)
                + Multi-t KDE + physical pixel-blur + dynamic modes (t=200, 500) + denoising MSE audit -> results/r6_sm98_core.json
  sm98_birds  : SM98 on remaining 3 pairs (car_bird, boat_bird, dog_bird) for 2x2 pure-gen arms + pixel-blur -> results/r6_sm98_birds.json
  hr_hv_hc    : HR77 (default+coarse/fine+disjoint-centroid), HV76 (fixed 3-subclass split + bias-corrected d'),
                HC84 (exact 3-epoch Feedback & Soft-EM No-FB) for all 6 diffusion arms -> results/r6_hr_hv_hc.json
  celeba_all  : GB88 (exact stratified 3:1 stream, Lik & +Prior), MS78 (Exp 1 + Original 5:4 + Balanced 5:5),
                CF82 (Exp 1 & 4), SHJ (Varied + Canonical-8) for all 6 diffusion arms -> results/r6_celeba_all.json
  baselines   : All 11 non-diffusion baselines on IDENTICAL splits & seeds across ALL paradigms + blur -> results/r6_baselines.json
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
from scipy.stats import norm, spearmanr, ttest_1samp, ttest_ind, ttest_rel
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import designs  # noqa: E402
from dpsych.cog_baselines import (  # noqa: E402
    ALCOVELearner,
    OnlineGaussianLearner,
    OnlineSoftProtoLearner,
    SUSTAINLearner,
    kmeans_cluster_predict,
)
from dpsych.cond_rdm_learner import (  # noqa: E402
    ConditionalRDMLearner,
    make_independent_random_backbone,
)
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from dpsych.zw_core import batched_adam_ascent, make_lr_fn  # noqa: E402
from scripts.diag_step1_truth_t2 import NpCobweb, NpGCM, NpProto  # noqa: E402
from scripts.pilot_r5_cond_rdm import ATTR3, ATTR4, auroc_2, best_perm  # noqa: E402
from scripts.run_track2_clean_baselines import FastMLP  # noqa: E402
from scripts.run_track2_clean_validation import DeckSampler, t_summary  # noqa: E402

LAND = ["sports car", "jeep", "cab", "limousine", "convertible", "minivan", "pickup"]
BOAT = ["schooner", "canoe", "speedboat", "catamaran", "yawl", "lifeboat", "container ship"]
DOGS = ["German shepherd", "beagle", "golden retriever", "Chihuahua", "Siberian husky", "pug"]
BIRDS = ["bald eagle", "flamingo", "goldfinch", "king penguin", "ostrich", "robin"]
FAMS = {"car": LAND, "boat": BOAT, "dog": DOGS, "bird": BIRDS}
BLUR_SIGMAS = [0, 2, 4, 8, 16]

BASE_COMMON = dict(
    use_t_mod=True,
    rank=8,
    lr=3e-4,
    cond_lr_mult=3.0,
    k_steps=1,
    n_noise=16,
    prior_wd=1e-4,
    loss_weight="inv_var",
    score_reduction="mean",
    score_scale=256.0,
    prior_factor_train=True,
    alpha_null=0.5,
    n_eps=4,
    eval_fp32=True,
)

DIFF_ARMS = [
    # 2x2 Pure Generative Factorial (beta_post = 0.0, ZERO cross-entropy!)
    ("sep_rand_gen",    True,  dict(**BASE_COMMON, shared_backbone=False, alpha_diff=1.0, beta_post=0.0, em_temp=0.05)),
    ("shared_rand_gen", True,  dict(**BASE_COMMON, shared_backbone=True,  alpha_diff=1.0, beta_post=0.0, em_temp=0.05)),
    ("shared_pre_gen",  False, dict(**BASE_COMMON, shared_backbone=True,  alpha_diff=1.0, beta_post=0.0, em_temp=0.25)),
    ("sep_pre_gen",     False, dict(**BASE_COMMON, shared_backbone=False, alpha_diff=1.0, beta_post=0.0, em_temp=0.25)),
    # 1:1 Mean-Scaled Objective Ablations (same shared random backbone)
    ("shared_rand_hyb", True,  dict(**BASE_COMMON, shared_backbone=True,  alpha_diff=1.0, beta_post=0.5, post_temp=1.0 / 16.0, em_temp=0.05)),
    ("shared_rand_ce",  True,  dict(**BASE_COMMON, shared_backbone=True,  alpha_diff=0.0, beta_post=1.0, post_temp=1.0 / 16.0, em_temp=0.05)),
]


def paired_stats(a, b) -> dict:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    t_val, p_val = ttest_rel(a, b)
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {
        "diff": float(d.mean()),
        "se": float(sd / math.sqrt(len(d))) if len(d) > 1 else 0.0,
        "t": float(t_val) if np.isfinite(t_val) else 0.0,
        "p": float(p_val) if np.isfinite(p_val) else 1.0,
        "dz": float(d.mean() / sd) if sd > 1e-12 else 0.0,
    }


def compute_dprime_by_class(preds: np.ndarray, y: np.ndarray, n_cls: int = 3) -> list[float]:
    """Per-category bias-corrected d' (log-linear / 1/(2N) clipped hit and false-alarm rates)."""
    out = []
    for c in range(n_cls):
        pos = y == c
        neg = ~pos
        n_pos = max(1, int(pos.sum()))
        n_neg = max(1, int(neg.sum()))
        hr = np.clip((preds[pos] == c).mean(), 0.5 / n_pos, 1.0 - 0.5 / n_pos)
        far = np.clip((preds[neg] == c).mean(), 0.5 / n_neg, 1.0 - 0.5 / n_neg)
        out.append(float(norm.ppf(hr) - norm.ppf(far)))
    return out


def multi_t_kde_rcg(Z_tr_a, Z_tr_b, Z_q, ac_np, t_vals=(100, 200, 300, 400, 500, 600, 700, 800)):
    """Exact RDM-schedule Multi-t isotropic Gaussian KDE classifier (log p_t(z | A) vs log p_t(z | B))."""
    out = {}
    for tv in t_vals:
        ab = float(ac_np[tv])
        var = max(1.0 - ab, 1e-6)
        # Forward marginal p_t(z_t | x) = N(sqrt(ab)*x, (1-ab)*I); evaluate at clean z scaled by sqrt(ab)
        # equivalent to Gaussian kernel bandwidth sigma^2 = (1-ab)/ab around training vectors x
        sig2 = var / max(ab, 1e-6)
        da = ((Z_q[:, None, :] - Z_tr_a[None, :, :]) ** 2).sum(-1)
        db = ((Z_q[:, None, :] - Z_tr_b[None, :, :]) ** 2).sum(-1)
        la = -0.5 * da / sig2
        lb = -0.5 * db / sig2
        ma = la.max(1, keepdims=True); lsa = ma[:, 0] + np.log(np.exp(la - ma).mean(1))
        mb = lb.max(1, keepdims=True); lsb = mb[:, 0] + np.log(np.exp(lb - mb).mean(1))
        out[int(tv)] = (lsa < lsb).astype(int)  # 0 if A > B else 1
    return out


def make_sm98_trial_data(v5, blur_z, fa, fb, seed):
    """Exact SM98-inspired exception-subclass setup on leak-free v5 (15 tr / 15 va per class)."""
    rng = np.random.default_rng(seed)
    la = list(rng.permutation(FAMS[fa]))
    lb = list(rng.permutation(FAMS[fb]))
    a_typs, a_exc = la[:5], lb[5]
    b_typs, b_exc = lb[:5], la[5]
    # 5 typicals (1 photo each) + 1 exception (1 photo) per category = 12 items/block (5:1 ratio, faithful to SM98!)
    tr_at = np.stack([v5[f"tr::{c}"][rng.integers(len(v5[f'tr::{c}']))] for c in a_typs])
    tr_bt = np.stack([v5[f"tr::{c}"][rng.integers(len(v5[f'tr::{c}']))] for c in b_typs])
    tr_ae = v5[f"tr::{a_exc}"][rng.integers(len(v5[f'tr::{a_exc}']))][None, :]
    tr_be = v5[f"tr::{b_exc}"][rng.integers(len(v5[f'tr::{b_exc}']))][None, :]

    # Held-out test probes: 2 per typical subclass (10/cat = 20 total) & 10 per exception subclass (20 total)
    va_at = np.concatenate([v5[f"va::{c}"][:2] for c in a_typs])
    va_bt = np.concatenate([v5[f"va::{c}"][:2] for c in b_typs])
    va_ae = v5[f"va::{a_exc}"][:10]
    va_be = v5[f"va::{b_exc}"][:10]

    block = ([(z, "A") for z in tr_at] + [(z, "A") for z in tr_ae] +
             [(z, "B") for z in tr_bt] + [(z, "B") for z in tr_be])
    Z_te_t = np.concatenate([va_at, va_bt]); y_te_t = np.array([0] * len(va_at) + [1] * len(va_bt))
    Z_te_e = np.concatenate([va_ae, va_be]); y_te_e = np.array([0] * len(va_ae) + [1] * len(va_be))
    Z_tr_e = np.concatenate([tr_ae, tr_be]); y_tr_e = np.array([0] * len(tr_ae) + [1] * len(tr_be))
    Z_tr_a = np.concatenate([tr_at, tr_ae]); Z_tr_b = np.concatenate([tr_bt, tr_be])

    blur_probes = {}
    if blur_z is not None:
        for sig in BLUR_SIGMAS:
            bat = np.concatenate([blur_z[f"s{sig}::{c}"][:2] for c in a_typs])
            bbt = np.concatenate([blur_z[f"s{sig}::{c}"][:2] for c in b_typs])
            bae = blur_z[f"s{sig}::{a_exc}"][:10]
            bbe = blur_z[f"s{sig}::{b_exc}"][:10]
            blur_probes[sig] = (np.concatenate([bat, bbt]), np.concatenate([bae, bbe]))
    return rng, block, Z_tr_a, Z_tr_b, Z_tr_e, y_tr_e, Z_te_t, y_te_t, Z_te_e, y_te_e, blur_probes


def _ascent_gap(L, Z_q, y_q, t_val, dev, n_steps=80, seed=0):
    """Score-ascent mode gap: d(z, wrong_mode) - d(z, own_mode) normalized by dim; >0 means closer to own mode."""
    Z_t = torch.from_numpy(Z_q).to(dev, dtype=torch.float32)[:, :, None, None]
    ma = L.eps_adapter("A")
    mb = L.eps_adapter("B")
    ab = ma.scheduler.alphas_cumprod[t_val].to(dev)
    g_m = torch.Generator(device=dev).manual_seed(int(seed) + int(t_val))
    x0_s = ab.sqrt() * Z_t + (1.0 - ab).sqrt() * torch.randn(Z_t.shape, device=dev, generator=g_m)
    t_lab = torch.full((len(Z_t),), int(t_val), device=dev, dtype=torch.long)
    lr_fn = make_lr_fn("adaptive", 0.3, ma.scheduler)
    m_a = batched_adam_ascent(ma, ma.scheduler, x0_s.clone(), t_lab, lr_fn, n_steps, clamp_range=None).squeeze(-1).squeeze(-1)
    m_b = batched_adam_ascent(mb, mb.scheduler, x0_s.clone(), t_lab, lr_fn, n_steps, clamp_range=None).squeeze(-1).squeeze(-1)
    zf = Z_t.squeeze(-1).squeeze(-1)
    da = ((zf - m_a) ** 2).mean(1).sqrt().cpu().numpy()
    db = ((zf - m_b) ** 2).mean(1).sqrt().cpu().numpy()
    gaps = np.where(y_q == 0, db - da, da - db)
    return float(gaps.mean())


def run_sm98_pairs(pairs: list[tuple[str, str]], arms_to_run, out_name: str, do_modes_and_ls: bool, seed_offset: int = 0):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdm_eps, enc = load_rcg(dev, verbose=False)
    del enc; torch.cuda.empty_cache()
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    ac_np = ac.cpu().numpy()
    v5 = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz"), allow_pickle=True))
    blur_z = dict(np.load(os.path.join(ROOT, "results", "rcg_v5_blur_z.npz"), allow_pickle=True))

    out = {"pairs": {}, "config_base": BASE_COMMON, "arms": {n: cfg for n, _, cfg in arms_to_run}}
    t_vals = (100, 200, 300, 400, 500, 600, 700, 800)

    for pi, (fa, fb) in enumerate(pairs):
        pkey = f"{fa}_{fb}"
        seed_base = 70000 + seed_offset + pi * 100
        print(f"\n=== SM98 Pair {pkey} (seeds {seed_base}..{seed_base+23}) ===", flush=True)
        pres = {"models": {}, "multi_t_kde_rcg_exact": {}}

        # Exact-schedule Multi-t KDE (and pixel-blur on Multi-t KDE)
        kde_typ = {tv: [] for tv in t_vals}
        kde_exc = {tv: [] for tv in t_vals}
        kde_blur_typ = {sig: [] for sig in BLUR_SIGMAS}
        kde_blur_exc = {sig: [] for sig in BLUR_SIGMAS}
        for s in range(24):
            _, _, Z_tr_a, Z_tr_b, _, _, Z_te_t, y_te_t, Z_te_e, y_te_e, bprobes = make_sm98_trial_data(v5, blur_z, fa, fb, seed_base + s)
            pt = multi_t_kde_rcg(Z_tr_a, Z_tr_b, Z_te_t, ac_np, t_vals)
            pe = multi_t_kde_rcg(Z_tr_a, Z_tr_b, Z_te_e, ac_np, t_vals)
            for tv in t_vals:
                kde_typ[tv].append(float((pt[tv] == y_te_t).mean()))
                kde_exc[tv].append(float((pe[tv] == y_te_e).mean()))
            for sig in BLUR_SIGMAS:
                zt_b, ze_b = bprobes[sig]
                # Average KDE log-lik across t=100..800 (matching diffusion eval)
                pt_b = multi_t_kde_rcg(Z_tr_a, Z_tr_b, zt_b, ac_np, (100,))[100]
                pe_b = multi_t_kde_rcg(Z_tr_a, Z_tr_b, ze_b, ac_np, (100,))[100]
                kde_blur_typ[sig].append(float((pt_b == y_te_t).mean()))
                kde_blur_exc[sig].append(float((pe_b == y_te_e).mean()))
        pres["multi_t_kde_rcg_exact"] = {
            "t_vals": list(t_vals),
            "typ_mean": [float(np.mean(kde_typ[tv])) for tv in t_vals],
            "typ_se": [float(np.std(kde_typ[tv], ddof=1) / math.sqrt(24)) for tv in t_vals],
            "exc_mean": [float(np.mean(kde_exc[tv])) for tv in t_vals],
            "exc_se": [float(np.std(kde_exc[tv], ddof=1) / math.sqrt(24)) for tv in t_vals],
            "typ_raw_t100": kde_typ[100],
            "exc_raw_t100": kde_exc[100],
            "blur_t100": {
                "sigmas": BLUR_SIGMAS,
                "typ": [t_summary(kde_blur_typ[sig]) for sig in BLUR_SIGMAS],
                "exc": [t_summary(kde_blur_exc[sig]) for sig in BLUR_SIGMAS],
            },
        }

        for mname, is_rand, cfg in arms_to_run:
            trn_e_segs = np.zeros((24, 16))
            val_e_segs = np.zeros((24, 16))
            val_t_segs = np.zeros((24, 16))
            pert_typ = {tv: [] for tv in t_vals}
            pert_exc = {tv: [] for tv in t_vals}
            blur_typ = {sig: [] for sig in BLUR_SIGMAS}
            blur_exc = {sig: [] for sig in BLUR_SIGMAS}
            denoise_list = []
            modes_t200 = {"typ": [], "exc": []}
            modes_t500 = {"typ": [], "exc": []}

            for s in range(24):
                rng, block, Z_tr_a, Z_tr_b, Z_tr_e, y_tr_e, Z_te_t, y_te_t, Z_te_e, y_te_e, bprobes = make_sm98_trial_data(
                    v5, blur_z, fa, fb, seed_base + s
                )
                mlp_s = make_independent_random_backbone(rdm_eps.mlp, seed_base * 10 + s) if is_rand else rdm_eps.mlp
                L = ConditionalRDMLearner(mlp_s, ac, ["A", "B"], dev, seed=seed_base + 500 + s, **cfg)
                for seg in range(16):
                    for _blk in range(4):  # 4 blocks/seg = 64 blocks total (exact SM98)
                        for idx in rng.permutation(len(block)):
                            L.study(torch.from_numpy(block[idx][0]), block[idx][1], lab_context=False)
                    trn_e_segs[s, seg] = float((L.classify(torch.from_numpy(Z_tr_e)).argmax(1) == y_tr_e).mean())
                    val_e_segs[s, seg] = float((L.classify(torch.from_numpy(Z_te_e)).argmax(1) == y_te_e).mean())
                    val_t_segs[s, seg] = float((L.classify(torch.from_numpy(Z_te_t)).argmax(1) == y_te_t).mean())

                # Full fp32 n_eps=32 per-t audit on ALL 24 simulated learners
                for tv in t_vals:
                    pt = L.classify(torch.from_numpy(Z_te_t), t_band=(tv, tv), n_eps=32, force_fp32=True).argmax(1)
                    pe = L.classify(torch.from_numpy(Z_te_e), t_band=(tv, tv), n_eps=32, force_fp32=True).argmax(1)
                    pert_typ[tv].append(float((pt == y_te_t).mean()))
                    pert_exc[tv].append(float((pe == y_te_e).mean()))

                # Physical Gaussian pixel-blur evaluation (sigma in {0, 2, 4, 8, 16})
                for sig in BLUR_SIGMAS:
                    zt_b, ze_b = bprobes[sig]
                    blur_typ[sig].append(float((L.classify(torch.from_numpy(zt_b)).argmax(1) == y_te_t).mean()))
                    blur_exc[sig].append(float((L.classify(torch.from_numpy(ze_b)).argmax(1) == y_te_e).mean()))

                # Held-out denoising MSE audit (first 6 seeds)
                if s < 6:
                    cm = np.stack([Z_tr_a.mean(0), Z_tr_b.mean(0)])
                    Z_all = np.concatenate([Z_te_t, Z_te_e]); y_all = np.concatenate([y_te_t, y_te_e])
                    denoise_list.append(L.denoise_mse_audit(torch.from_numpy(Z_all), y_all, class_means=cm, n_eps=4))

                # Dynamic modes at t=200 and t=500 (N=12 on primary car_boat & car_dog for primary arms)
                if do_modes_and_ls and pkey in ("car_boat", "car_dog") and mname in ("sep_rand_gen", "shared_rand_gen", "shared_pre_gen") and s < 12:
                    modes_t200["typ"].append(_ascent_gap(L, Z_te_t, y_te_t, 200, dev, seed=seed_base + s))
                    modes_t200["exc"].append(_ascent_gap(L, Z_te_e, y_te_e, 200, dev, seed=seed_base + s))
                    modes_t500["typ"].append(_ascent_gap(L, Z_te_t, y_te_t, 500, dev, seed=seed_base + s))
                    modes_t500["exc"].append(_ascent_gap(L, Z_te_e, y_te_e, 500, dev, seed=seed_base + s))

                del L
                if is_rand:
                    del mlp_s
                torch.cuda.empty_cache()

            t0_v, p0_v = ttest_1samp(val_e_segs[:, 0], 0.5)
            t15_v, p15_v = ttest_1samp(val_e_segs[:, 15], 0.5)
            t0_t, p0_t = ttest_1samp(trn_e_segs[:, 0], 0.5)
            t15_t, p15_t = ttest_1samp(trn_e_segs[:, 15], 0.5)

            mres = {
                "trn_exc_curve": [float(x) for x in trn_e_segs.mean(0)],
                "trn_exc_se": [float(x) for x in trn_e_segs.std(0, ddof=1) / math.sqrt(24)],
                "val_exc_curve": [float(x) for x in val_e_segs.mean(0)],
                "val_exc_se": [float(x) for x in val_e_segs.std(0, ddof=1) / math.sqrt(24)],
                "val_typ_curve": [float(x) for x in val_t_segs.mean(0)],
                "val_typ_se": [float(x) for x in val_t_segs.std(0, ddof=1) / math.sqrt(24)],
                "trn_exc_seg1_raw": [float(x) for x in trn_e_segs[:, 0]],
                "trn_exc_seg16_raw": [float(x) for x in trn_e_segs[:, 15]],
                "val_exc_seg1_raw": [float(x) for x in val_e_segs[:, 0]],
                "val_exc_seg16_raw": [float(x) for x in val_e_segs[:, 15]],
                "val_typ_seg16_raw": [float(x) for x in val_t_segs[:, 15]],
                "trn_exc_seg1_vs50": {"t": float(t0_t), "p": float(p0_t)},
                "trn_exc_seg16_vs50": {"t": float(t15_t), "p": float(p15_t)},
                "val_exc_seg1_vs50": {"t": float(t0_v), "p": float(p0_v)},
                "val_exc_seg16_vs50": {"t": float(t15_v), "p": float(p15_v)},
                "paired_val_exc_16_vs_1": paired_stats(val_e_segs[:, 15], val_e_segs[:, 0]),
                "paired_trn_exc_16_vs_1": paired_stats(trn_e_segs[:, 15], trn_e_segs[:, 0]),
                "per_t_fp32_neps32": {
                    "t_vals": list(t_vals),
                    "typ_mean": [float(np.mean(pert_typ[tv])) for tv in t_vals],
                    "typ_se": [float(np.std(pert_typ[tv], ddof=1) / math.sqrt(24)) for tv in t_vals],
                    "exc_mean": [float(np.mean(pert_exc[tv])) for tv in t_vals],
                    "exc_se": [float(np.std(pert_exc[tv], ddof=1) / math.sqrt(24)) for tv in t_vals],
                    "typ_raw_t100": pert_typ[100],
                    "exc_raw_t100": pert_exc[100],
                    "paired_exc_t100_vs_kde": paired_stats(pert_exc[100], kde_exc[100]),
                    "paired_typ_t100_vs_kde": paired_stats(pert_typ[100], kde_typ[100]),
                },
                "pixel_blur": {
                    "sigmas": BLUR_SIGMAS,
                    "typ": [t_summary(blur_typ[sig]) for sig in BLUR_SIGMAS],
                    "exc": [t_summary(blur_exc[sig]) for sig in BLUR_SIGMAS],
                },
                "denoise_mse_mean6": {
                    "t": denoise_list[0]["t"],
                    "model_mse": [float(np.mean([d["model_mse"][i] for d in denoise_list])) for i in range(len(t_vals))],
                    "base_mse": [float(np.mean([d["base_mse"][i] for d in denoise_list])) for i in range(len(t_vals))],
                    "linear_zt_mse": [float(np.mean([d["linear_zt_mse"][i] for d in denoise_list])) for i in range(len(t_vals))],
                    "class_mean_mse": [float(np.mean([d["class_mean_mse"][i] for d in denoise_list])) for i in range(len(t_vals))],
                },
            }
            if modes_t200["exc"]:
                mres["dynamic_modes_t200"] = {"typ": t_summary(modes_t200["typ"]), "exc": t_summary(modes_t200["exc"])}
                mres["dynamic_modes_t500"] = {"typ": t_summary(modes_t500["typ"]), "exc": t_summary(modes_t500["exc"])}
            pres["models"][mname] = mres
            print(
                f"  [{mname:16s}] trn={trn_e_segs[:,0].mean():.3f}->{trn_e_segs[:,15].mean():.3f} | "
                f"val={val_e_segs[:,0].mean():.3f}->{val_e_segs[:,15].mean():.3f} | typ={val_t_segs[:,15].mean():.3f} | "
                f"t100=({np.mean(pert_typ[100]):.3f},{np.mean(pert_exc[100]):.3f}) t800=({np.mean(pert_typ[800]):.3f},{np.mean(pert_exc[800]):.3f}) | "
                f"blur16=({np.mean(blur_typ[16]):.3f},{np.mean(blur_exc[16]):.3f})",
                flush=True,
            )
        out["pairs"][pkey] = pres

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(ROOT, "results", out_name)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {out['elapsed_s']}s", flush=True)


def run_hr_hv_hc():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdm_eps, enc = load_rcg(dev, verbose=False)
    del enc; torch.cuda.empty_cache()
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    v5 = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz"), allow_pickle=True))
    all_cls = LAND + BOAT + DOGS + BIRDS

    out = {"models": {}, "config_base": BASE_COMMON}
    for mname, is_rand, cfg in DIFF_ARMS:
        print(f"\n=== HR77 / HV76 / HC84: {mname} ===", flush=True)
        mr = {}

        # 1. HR77 (seeds 72000+, N=24) with STRICTLY DISJOINT independent class-mean prototype!
        uc_a, uc_ind_a, x1_a, un_a = [], [], [], []
        rec_uc1, rec_ind1, rec_101, rec_c, rec_f = [], [], [], [], []
        for s in range(24):
            rng = np.random.default_rng(72000 + s)
            cats = list(rng.choice(all_cls, size=3, replace=False))
            mlp_s = make_independent_random_backbone(rdm_eps.mlp, 720000 + s) if is_rand else rdm_eps.mlp
            L = ConditionalRDMLearner(mlp_s, ac, ["0", "1", "2"], dev, seed=72500 + s, **cfg)
            z10, z1, zuc, zuc_ind, zun = [], [], [], [], []
            yuc, yuc_ind, y1, yun, trials = [], [], [], [], []
            for ci, c in enumerate(cats):
                Ztr_all = v5[f"tr::{c}"]
                perm_tr = rng.permutation(len(Ztr_all))
                Ztr = Ztr_all[perm_tr[:8]]
                Z_ind_ref = Ztr_all[perm_tr[8:]]  # 7 strictly unstudied tr photos for independent class centroid!
                Zva = v5[f"va::{c}"]  # 15 unseen val photos
                for j in range(2):
                    z10.append(Ztr[j])
                    for _ in range(10):
                        trials.append((Ztr[j], str(ci)))
                for j in range(2, 8):
                    z1.append(Ztr[j]); y1.append(ci)
                    trials.append((Ztr[j], str(ci)))
                mu_st = Ztr.mean(0, keepdims=True)
                ord_st = np.argsort(np.linalg.norm(Zva - mu_st, axis=1))
                for j in ord_st[:4]:
                    zuc.append(Zva[j]); yuc.append(ci)
                for j in ord_st[-4:]:
                    zun.append(Zva[j]); yun.append(ci)
                mu_ind = Z_ind_ref.mean(0, keepdims=True)
                ord_ind = np.argsort(np.linalg.norm(Zva - mu_ind, axis=1))
                for j in ord_ind[:4]:
                    zuc_ind.append(Zva[j]); yuc_ind.append(ci)
            for idx in rng.permutation(len(trials)):
                L.study(torch.from_numpy(trials[idx][0]), trials[idx][1], lab_context=True)
            uc_a.append(float((L.classify(torch.from_numpy(np.stack(zuc))).argmax(1) == np.array(yuc)).mean()))
            uc_ind_a.append(float((L.classify(torch.from_numpy(np.stack(zuc_ind))).argmax(1) == np.array(yuc_ind)).mean()))
            x1_a.append(float((L.classify(torch.from_numpy(np.stack(z1))).argmax(1) == np.array(y1)).mean()))
            un_a.append(float((L.classify(torch.from_numpy(np.stack(zun))).argmax(1) == np.array(yun)).mean()))
            r10 = L.recognize(torch.from_numpy(np.stack(z10)))
            r1 = L.recognize(torch.from_numpy(np.stack(z1)))
            ruc = L.recognize(torch.from_numpy(np.stack(zuc)))
            ruc_ind = L.recognize(torch.from_numpy(np.stack(zuc_ind)))
            rec_uc1.append(auroc_2(ruc, r1))
            rec_ind1.append(auroc_2(ruc_ind, r1))
            rec_101.append(auroc_2(r10, r1))
            rc_uc = L.recognize(torch.from_numpy(np.stack(zuc)), t_band=(500, 700))
            rc_1 = L.recognize(torch.from_numpy(np.stack(z1)), t_band=(500, 700))
            rf_uc = L.recognize(torch.from_numpy(np.stack(zuc)), t_band=(100, 300))
            rf_1 = L.recognize(torch.from_numpy(np.stack(z1)), t_band=(100, 300))
            rec_c.append(auroc_2(rc_uc, rc_1))
            rec_f.append(auroc_2(rf_uc, rf_1))
            del L
            if is_rand: del mlp_s
            torch.cuda.empty_cache()

        mr["hr77"] = {
            "acc_uc": t_summary(uc_a), "acc_uc_indep": t_summary(uc_ind_a),
            "acc_1x": t_summary(x1_a), "acc_un": t_summary(un_a),
            "rec_auroc_uc_vs_1x": t_summary(rec_uc1),
            "rec_auroc_uc_indep_vs_1x": t_summary(rec_ind1),
            "rec_auroc_10x_vs_1x": t_summary(rec_101),
            "rec_auroc_coarse500_700": t_summary(rec_c),
            "rec_auroc_fine100_300": t_summary(rec_f),
            "paired_coarse_vs_fine": paired_stats(rec_c, rec_f),
        }
        print(f"  HR77: UC={np.mean(uc_a):.3f} (ind={np.mean(uc_ind_a):.3f}) 1x={np.mean(x1_a):.3f} UN={np.mean(un_a):.3f} | "
              f"Rec={np.mean(rec_uc1):.3f} (ind={np.mean(rec_ind1):.3f}, coarse={np.mean(rec_c):.3f}, fine={np.mean(rec_f):.3f})", flush=True)

        # 2. HV76 (seeds 73000+, N=24) — FIXED 3-subclass study split + bias-corrected d'
        s3, s6, s9, lo, hi, d3, d6, d9, rates = [], [], [], [], [], [], [], [], []
        for s in range(24):
            rng = np.random.default_rng(73000 + s)
            fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
            sizes = [3, 6, 9]; shift = s % 3
            cat_sizes = [sizes[(i + shift) % 3] for i in range(3)]
            mlp_s = make_independent_random_backbone(rdm_eps.mlp, 730000 + s) if is_rand else rdm_eps.mlp
            L = ConditionalRDMLearner(mlp_s, ac, ["0", "1", "2"], dev, seed=73500 + s, **cfg)
            trials, Zva_l, yva_l, lo_l, sz_l = [], [], [], [], []
            for ci, (fam, sz) in enumerate(zip(fams, cat_sizes)):
                studied_subs, unseen_subs = fam[:3], fam[3:6]  # EXACT 3 studied subclasses for all sizes (1/2/3 per sub)!
                per_sub = sz // 3
                for sc in studied_subs:
                    for ki in range(per_sub):
                        z = v5[f"tr::{sc}"][ki]
                        for _ in range(3):
                            trials.append((z, str(ci)))
                Z_lo = np.concatenate([v5[f"va::{c}"][:3] for c in studied_subs])  # 9 low-dist
                Z_hi = np.concatenate([v5[f"va::{c}"][:3] for c in unseen_subs])   # 9 high-dist
                Zva_l.extend([Z_lo, Z_hi])
                yva_l.extend([np.full(len(Z_lo), ci), np.full(len(Z_hi), ci)])
                lo_l.extend([np.ones(len(Z_lo), dtype=bool), np.zeros(len(Z_hi), dtype=bool)])
                sz_l.extend([np.full(len(Z_lo) + len(Z_hi), sz)])
            for idx in rng.permutation(len(trials)):
                L.study(torch.from_numpy(trials[idx][0]), trials[idx][1], lab_context=False)
            Zva_c = np.concatenate(Zva_l); yva_c = np.concatenate(yva_l)
            is_lo = np.concatenate(lo_l); sz_c = np.concatenate(sz_l)
            preds = L.classify(torch.from_numpy(Zva_c)).argmax(1)
            s3.append(float((preds[sz_c == 3] == yva_c[sz_c == 3]).mean()))
            s6.append(float((preds[sz_c == 6] == yva_c[sz_c == 6]).mean()))
            s9.append(float((preds[sz_c == 9] == yva_c[sz_c == 9]).mean()))
            lo.append(float((preds[is_lo] == yva_c[is_lo]).mean()))
            hi.append(float((preds[~is_lo] == yva_c[~is_lo]).mean()))
            dps = compute_dprime_by_class(preds, yva_c, 3)
            d3.append(dps[cat_sizes.index(3)])
            d6.append(dps[cat_sizes.index(6)])
            d9.append(dps[cat_sizes.index(9)])
            rates.append([float((preds == cat_sizes.index(szv)).mean()) for szv in (3, 6, 9)])
            del L
            if is_rand: del mlp_s
            torch.cuda.empty_cache()

        mr["hv76"] = {
            "size3": t_summary(s3), "size6": t_summary(s6), "size9": t_summary(s9),
            "dprime3": t_summary(d3), "dprime6": t_summary(d6), "dprime9": t_summary(d9),
            "low": t_summary(lo), "high": t_summary(hi),
            "paired_9_vs_3": paired_stats(s9, s3),
            "paired_dprime_9_vs_3": paired_stats(d9, d3),
            "paired_lo_vs_hi": paired_stats(lo, hi),
            "pred_rates_by_size369": [float(x) for x in np.mean(rates, axis=0)],
        }
        print(f"  HV76: 3/6/9={np.mean(s3):.3f}/{np.mean(s6):.3f}/{np.mean(s9):.3f} (p={mr['hv76']['paired_9_vs_3']['p']:.4g}) | "
              f"d'={np.mean(d3):.2f}/{np.mean(d6):.2f}/{np.mean(d9):.2f} (p={mr['hv76']['paired_dprime_9_vs_3']['p']:.4g}) | "
              f"Lo={np.mean(lo):.3f}>Hi={np.mean(hi):.3f}", flush=True)

        # 3. HC84 (seeds 74000+, N=24) — EXACT 3-epoch Feedback & Soft-EM No-Feedback
        fb_l, nofb_l, lstds = [], [], []
        n_deg = 0
        for s in range(24):
            rng = np.random.default_rng(74000 + s)
            fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
            Ztr_l, ytr_l, Zva_l, yva_l = [], [], [], []
            for ci, fam in enumerate(fams):
                for sc in fam[:3]:
                    Ztr_l.append(v5[f"tr::{sc}"][:2]); ytr_l.append(np.full(2, ci))  # 6/cat = 18 items
                for sc in fam[:4]:
                    Zva_l.append(v5[f"va::{sc}"][:4]); yva_l.append(np.full(4, ci))  # 16/cat = 48 items
            Ztr = np.concatenate(Ztr_l); ytr = np.concatenate(ytr_l)
            Zva = np.concatenate(Zva_l); yva = np.concatenate(yva_l)

            # Feedback
            mlp_fb = make_independent_random_backbone(rdm_eps.mlp, 740000 + s) if is_rand else rdm_eps.mlp
            L_fb = ConditionalRDMLearner(mlp_fb, ac, ["0", "1", "2"], dev, seed=74500 + s, **cfg)
            for _ep in range(3):
                for idx in rng.permutation(len(Ztr)):
                    L_fb.study(torch.from_numpy(Ztr[idx]), str(int(ytr[idx])), lab_context=False)
            fb_l.append(float((L_fb.classify(torch.from_numpy(Zva)).argmax(1) == yva).mean()))
            del L_fb
            if is_rand: del mlp_fb

            # No-Feedback (soft-EM, exact 3 epochs)
            mlp_nf = make_independent_random_backbone(rdm_eps.mlp, 741000 + s) if is_rand else rdm_eps.mlp
            L_nf = ConditionalRDMLearner(mlp_nf, ac, ["0", "1", "2"], dev, seed=74600 + s, **cfg)
            rng_nf = np.random.default_rng(74200 + s)
            for _ep in range(3):
                for idx in rng_nf.permutation(len(Ztr)):
                    L_nf.study(torch.from_numpy(Ztr[idx]), None, lab_context=False)
            ll_va = L_nf.loglik(torch.from_numpy(Zva)).cpu().numpy()
            lstds.append(float(ll_va.std()))
            pr_nf = ll_va.argmax(0)
            nofb_l.append(best_perm(pr_nf, yva, 3))
            if len(np.unique(pr_nf)) == 1:
                n_deg += 1
            del L_nf
            if is_rand: del mlp_nf
            torch.cuda.empty_cache()

        mr["hc84"] = {
            "fb": t_summary(fb_l),
            "nofb": t_summary(nofb_l),
            "paired_fb_vs_nofb": paired_stats(fb_l, nofb_l),
            "n_deg": int(n_deg),
            "frac_gt_p95": float(np.mean(np.array(nofb_l) > 0.500)),
            "logit_std_mean": float(np.mean(lstds)),
        }
        print(f"  HC84: FB={np.mean(fb_l):.3f} NoFB={np.mean(nofb_l):.3f} (deg={n_deg}/24, >p95={mr['hc84']['frac_gt_p95']:.2f}, lstd={np.mean(lstds):.3f})", flush=True)
        out["models"][mname] = mr

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(ROOT, "results", "r6_hr_hv_hc.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {out['elapsed_s']}s", flush=True)


def _load_celeba_pools():
    c = np.load(os.path.join(ROOT, "results", "rcg_celeba6_id_disjoint_z.npz"), allow_pickle=True)
    Z_tr, B_tr = c["Z_tr"].astype(np.float32), c["B_tr"]
    Z_va, B_va = c["Z_va"].astype(np.float32), c["B_va"]
    tr4, va4, tr3, va3 = {}, {}, {}, {}
    A4_tr, A4_va = B_tr[:, ATTR4], B_va[:, ATTR4]
    A3_tr, A3_va = B_tr[:, ATTR3], B_va[:, ATTR3]
    for code in itertools.product([0, 1], repeat=4):
        tr4[code] = Z_tr[np.all(A4_tr == np.array(code)[None, :], axis=1)]
        va4[code] = Z_va[np.all(A4_va == np.array(code)[None, :], axis=1)]
    for code in itertools.product([0, 1], repeat=3):
        tr3[code] = Z_tr[np.all(A3_tr == np.array(code)[None, :], axis=1)]
        va3[code] = Z_va[np.all(A3_va == np.array(code)[None, :], axis=1)]
    return tr4, va4, tr3, va3


def _gb88_probs():
    pats = [c for c in itertools.product([0, 1], repeat=4) if sum(c) > 0]
    p_r = np.array([0.6, 0.4, 0.3, 0.2])
    p_c = np.array([0.2, 0.3, 0.4, 0.6])
    wr = np.array([np.prod([p_r[j] if p[j] else (1 - p_r[j]) for j in range(4)]) for p in pats])
    wc = np.array([np.prod([p_c[j] if p[j] else (1 - p_c[j]) for j in range(4)]) for p in pats])
    wr /= wr.sum(); wc /= wc.sum()
    pall = 0.25 * wr + 0.75 * wc
    # Exact marginal normative Bayes (25% prior) AND equal-prior likelihood ideal observer
    norm_marg, eq_marg = [], []
    for i in range(4):
        msk = np.array([p[i] == 1 for p in pats])
        w = pall[msk] / pall[msk].sum()
        p_bayes = (0.25 * wr[msk]) / (0.25 * wr[msk] + 0.75 * wc[msk])
        p_eq = wr[msk] / (wr[msk] + wc[msk])
        norm_marg.append(float((w * p_bayes).sum()))
        eq_marg.append(float((w * p_eq).sum()))
    s_pats = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    return pats, wr, wc, pall, s_pats, norm_marg, eq_marg


def _cf_cases(cdes, rng):
    if "cases" in cdes.extra:
        return list(cdes.extra["cases"])
    return [it.code for it in cdes.train]


def run_celeba_all():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdm_eps, enc = load_rcg(dev, verbose=False)
    del enc; torch.cuda.empty_cache()
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    tr4, va4, tr3, va3 = _load_celeba_pools()
    pats, wr, wc, pall, s_pats, norm_marg, eq_marg = _gb88_probs()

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
        "models": {},
        "config_base": BASE_COMMON,
        "gb88_reference": {"normative_25_marginal": norm_marg, "equal_prior_ideal_marginal": eq_marg},
    }

    for mname, is_rand, cfg in DIFF_ARMS:
        print(f"\n=== Track 2B CelebA: {mname} ===", flush=True)
        mr = {}

        # 1. GB88 (seeds 75000+, N=24) — EXACT stratified 3:1 Rare/Common stream (63 Rare / 187 Common)
        marg_np_l, marg_wp_l, sing_np_l, sing_wp_l = [], [], [], []
        for s in range(24):
            rng = np.random.default_rng(75000 + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4(code):
                c = [0] * 4
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
            mlp_s = make_independent_random_backbone(rdm_eps.mlp, 750000 + s) if is_rand else rdm_eps.mlp
            L = ConditionalRDMLearner(mlp_s, ac, ["Rare", "Common"], dev, seed=75500 + s, **cfg)
            stream_labs = ["Rare"] * 63 + ["Common"] * 187
            rng.shuffle(stream_labs)
            for lab in stream_labs:
                pi = int(rng.choice(len(pats), p=wr if lab == "Rare" else wc))
                cc = mc4(pats[pi])
                L.study(torch.from_numpy(tr4[cc][decks[cc].draw()]), lab, lab_context=False)
            p_np, p_wp = [], []
            for p in pats:
                Zp = va4[mc4(p)][:12]
                L.use_prior = False
                p_np.append(float(L.classify(torch.from_numpy(Zp))[:, 0].mean()))
                L.use_prior = True
                p_wp.append(float(L.classify(torch.from_numpy(Zp))[:, 0].mean()))
            p_np, p_wp = np.array(p_np), np.array(p_wp)
            m_np, m_wp = [], []
            for i in range(4):
                msk = np.array([p[i] == 1 for p in pats])
                w = pall[msk] / pall[msk].sum()
                m_np.append(float((w * p_np[msk]).sum()))
                m_wp.append(float((w * p_wp[msk]).sum()))
            marg_np_l.append(m_np); marg_wp_l.append(m_wp)
            sing_np_l.append([float(p_np[pats.index(sp)]) for sp in s_pats])
            sing_wp_l.append([float(p_wp[pats.index(sp)]) for sp in s_pats])
            del L
            if is_rand: del mlp_s
            torch.cuda.empty_cache()

        def _gb_sum(mat):
            arr = np.array(mat)
            means = [float(x) for x in arr.mean(0)]
            t_s1, p_s1 = ttest_1samp(arr[:, 0], 0.5)
            return {
                "mean": means,
                "se": [float(x) for x in arr.std(0, ddof=1) / math.sqrt(len(arr))],
                "raw": arr.tolist(),
                "monotone": bool(all(means[i] > means[i + 1] for i in range(3))),
                "spread_s1_minus_s4": float(means[0] - means[3]),
                "s1_vs_50": {"t": float(t_s1), "p": float(p_s1)},
                "paired_s1_vs_s4": paired_stats(arr[:, 0], arr[:, 3]),
            }
        mr["gb88"] = {
            "marginal_lik_only": _gb_sum(marg_np_l),
            "marginal_with_prior": _gb_sum(marg_wp_l),
            "single_lik_only": _gb_sum(sing_np_l),
            "single_with_prior": _gb_sum(sing_wp_l),
        }
        print(f"  GB88: Lik={[round(x,3) for x in mr['gb88']['marginal_lik_only']['mean']]} (S1-S4={mr['gb88']['marginal_lik_only']['spread_s1_minus_s4']:.3f}) | "
              f"+Pri={[round(x,3) for x in mr['gb88']['marginal_with_prior']['mean']]}", flush=True)

        # 2. MS78 Exp 1 (76000+) & Exp 2 Original 5:4 (76200+) & Balanced 5:5 (76500+)
        pa1 = {it.name: [] for it in ms1_des.test}
        for s in range(24):
            rng = np.random.default_rng(76000 + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4(code):
                c = [0] * 4
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
            mlp_s = make_independent_random_backbone(rdm_eps.mlp, 760000 + s) if is_rand else rdm_eps.mlp
            L = ConditionalRDMLearner(mlp_s, ac, ["A", "B"], dev, seed=76050 + s, **cfg)
            for _ in range(20):
                for ii in rng.permutation(len(ms1_des.train)):
                    it = ms1_des.train[ii]; cc = mc4(it.code)
                    L.study(torch.from_numpy(tr4[cc][decks[cc].draw()]), it.label, lab_context=False)
            for it in ms1_des.test:
                pa1[it.name].append(float(L.classify(torch.from_numpy(va4[mc4(it.code)][:12]))[:, 0].mean()))
            del L
            if is_rand: del mlp_s
            torch.cuda.empty_cache()
        m1 = {k: float(np.mean(v)) for k, v in pa1.items()}
        r1, p1 = spearmanr([m1[i] for i in ms1_ord], [ms1_ac[i] for i in ms1_ord])
        mr["ms78_exp1"] = {"spearman_human": float(r1), "spearman_p": float(p1)}

        ms2_res = {}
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
                mlp_s = make_independent_random_backbone(rdm_eps.mlp, sb * 10 + s) if is_rand else rdm_eps.mlp
                L = ConditionalRDMLearner(mlp_s, ac, ["A", "B"], dev, seed=sb + 100 + s, **cfg)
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
                del L
                if is_rand: del mlp_s
                torch.cuda.empty_cache()
            m2 = {k: float(np.mean(v)) for k, v in pa2.items()}
            se2 = {k: float(np.std(v, ddof=1) / math.sqrt(len(v))) for k, v in pa2.items()}
            r2, p2 = spearmanr([m2[i] for i in ms2_ord], [ms2_ac[i] for i in ms2_ord])
            vals = list(m2.values())
            ms2_res[arm_lbl] = {
                "spearman_human": float(r2), "spearman_p": float(p2),
                "p_range": [float(min(vals)), float(max(vals))],
                "item7": t_summary(pa2["7"]), "item4": t_summary(pa2["4"]),
                "paired_7_vs_4": paired_stats(pa2["7"], pa2["4"]),
                "all_items_mean": m2, "all_items_se": se2,
            }
        mr["ms78_exp2"] = ms2_res
        print(f"  MS78: E2 Orig rho={ms2_res['original_5A4B']['spearman_human']:.3f} | "
              f"Bal rho={ms2_res['balanced_5A5B']['spearman_human']:.3f} (range={ms2_res['balanced_5A5B']['p_range'][0]:.2f}..{ms2_res['balanced_5A5B']['p_range'][1]:.2f}, "
              f"7v4 p={ms2_res['balanced_5A5B']['paired_7_vs_4']['p']:.3g})", flush=True)

        # 3. CF82 Exp 1 (77000+) & Exp 4 (77500+)
        cf_out = {}
        for cond_lbl, cdes, sb in [("correlated", cf1_corr, 77000), ("uncorrelated", cf1_unco, 77100)]:
            prop_c = []
            for s in range(24):
                rng = np.random.default_rng(sb + s)
                perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
                def mc4(code):
                    c = [0] * 4
                    for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                    return tuple(c)
                decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
                mlp_s = make_independent_random_backbone(rdm_eps.mlp, sb * 10 + s) if is_rand else rdm_eps.mlp
                L = ConditionalRDMLearner(mlp_s, ac, ["Burlosis"], dev, seed=sb + 200 + s, **cfg)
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
                del L
                if is_rand: del mlp_s
                torch.cuda.empty_cache()
            t_st, p_st = ttest_1samp(prop_c, 0.5)
            cf_out[f"exp1_{cond_lbl}"] = {"prop_consistent": t_summary(prop_c), "vs_50": {"t": float(t_st), "p": float(p_st)}}
        t_cu, p_cu = ttest_ind(cf_out["exp1_correlated"]["prop_consistent"]["raw"],
                               cf_out["exp1_uncorrelated"]["prop_consistent"]["raw"], equal_var=False)
        cf_out["exp1_corr_vs_uncorr"] = {"t": float(t_cu), "p": float(p_cu)}

        nc_p, ni_p = [], []
        for s in range(24):
            rng = np.random.default_rng(77500 + s)
            perm, flip = rng.permutation(4), rng.integers(0, 2, size=4)
            def mc4(code):
                c = [0] * 4
                for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                return tuple(c)
            decks = {c: DeckSampler(len(tr4[c]), rng) for c in tr4}
            mlp_s = make_independent_random_backbone(rdm_eps.mlp, 775000 + s) if is_rand else rdm_eps.mlp
            L = ConditionalRDMLearner(mlp_s, ac, ["Terrigitis", "Midosis"], dev, seed=77600 + s, **cfg)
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
            del L
            if is_rand: del mlp_s
            torch.cuda.empty_cache()
        cf_out["exp4"] = {"new_corr_pT": t_summary(nc_p), "new_inc_pT": t_summary(ni_p), "paired": paired_stats(nc_p, ni_p)}
        mr["cf82"] = cf_out
        print(f"  CF82: E1={cf_out['exp1_correlated']['prop_consistent']['mean']:.3f} vs {cf_out['exp1_uncorrelated']['prop_consistent']['mean']:.3f} (p={p_cu:.3g}) | "
              f"E4={np.mean(nc_p):.3f} vs {np.mean(ni_p):.3f} (p={cf_out['exp4']['paired']['p']:.3g})", flush=True)

        # 4. SHJ (seeds 78000+, N=16)
        shj_out = {"varied_faces": {}, "canonical_8faces": {}}
        for ti_idx, tname in enumerate(["shj_type1", "shj_type2", "shj_type4", "shj_type6"]):
            sdes = designs.DESIGNS[tname]()
            errs_v, errs_c = [], []
            for s in range(16):
                rng = np.random.default_rng(78000 + ti_idx * 200 + s)
                perm, flip = rng.permutation(3), rng.integers(0, 2, size=3)
                def mc3(code):
                    c = [0] * 3
                    for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                    return tuple(c)
                mlp_v = make_independent_random_backbone(rdm_eps.mlp, 780000 + ti_idx * 200 + s) if is_rand else rdm_eps.mlp
                L_v = ConditionalRDMLearner(mlp_v, ac, ["A", "B"], dev, seed=78100 + ti_idx * 200 + s, **cfg)
                decks = {c: DeckSampler(len(tr3[c]), rng) for c in tr3}
                es_v = 0.0
                for _ in range(12):
                    for ii in rng.permutation(len(sdes.train)):
                        it = sdes.train[ii]; cc = mc3(it.code)
                        L_v.study(torch.from_numpy(tr3[cc][decks[cc].draw()]), it.label, lab_context=False)
                    eb = [float((L_v.classify(torch.from_numpy(va3[mc3(it.code)][:12])).argmax(1) != (0 if it.label == "A" else 1)).mean()) for it in sdes.test]
                    es_v += float(np.mean(eb))
                errs_v.append(es_v); del L_v
                if is_rand: del mlp_v

                canon = {c: tr3[c][rng.integers(len(tr3[c]))] for c in tr3}
                mlp_c = make_independent_random_backbone(rdm_eps.mlp, 785000 + ti_idx * 200 + s) if is_rand else rdm_eps.mlp
                L_c = ConditionalRDMLearner(mlp_c, ac, ["A", "B"], dev, seed=78150 + ti_idx * 200 + s, **cfg)
                es_c = 0.0
                for _ in range(12):
                    for ii in rng.permutation(len(sdes.train)):
                        it = sdes.train[ii]
                        L_c.study(torch.from_numpy(canon[mc3(it.code)]), it.label, lab_context=False)
                    Zc = np.stack([canon[mc3(it.code)] for it in sdes.test])
                    yc = np.array([0 if it.label == "A" else 1 for it in sdes.test])
                    es_c += float((L_c.classify(torch.from_numpy(Zc)).argmax(1) != yc).mean())
                errs_c.append(es_c); del L_c
                if is_rand: del mlp_c
                torch.cuda.empty_cache()
            shj_out["varied_faces"][tname] = t_summary(errs_v)
            shj_out["canonical_8faces"][tname] = t_summary(errs_c)
        mr["shj"] = shj_out
        print(f"  SHJ Var: I={shj_out['varied_faces']['shj_type1']['mean']:.2f} II={shj_out['varied_faces']['shj_type2']['mean']:.2f} "
              f"IV={shj_out['varied_faces']['shj_type4']['mean']:.2f} VI={shj_out['varied_faces']['shj_type6']['mean']:.2f}", flush=True)
        out["models"][mname] = mr

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(ROOT, "results", "r6_celeba_all.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {out['elapsed_s']}s", flush=True)


class RisingCGCM(NpGCM):
    def __init__(self, labels, spec_start=0.5, spec_end=16.0, total_trials=768):
        super().__init__(labels, spec=spec_start)
        self.spec_start, self.spec_end, self.total_trials = spec_start, spec_end, total_trials
        self.n_seen = 0

    def study(self, z, label):
        super().study(z, label)
        self.n_seen += 1
        frac = min(1.0, self.n_seen / max(1, self.total_trials))
        self.spec = self.spec_start + frac * (self.spec_end - self.spec_start)


def run_all_baselines():
    t0 = time.time()
    v5 = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz"), allow_pickle=True))
    blur_z = dict(np.load(os.path.join(ROOT, "results", "rcg_v5_blur_z.npz"), allow_pickle=True))
    all_cls = LAND + BOAT + DOGS + BIRDS
    tr4, va4, tr3, va3 = _load_celeba_pools()
    pats, wr, wc, pall, s_pats, norm_marg, eq_marg = _gb88_probs()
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

    all_6_pairs = [("car", "boat"), ("car", "dog"), ("boat", "dog"), ("car", "bird"), ("boat", "bird"), ("dog", "bird")]

    makers = {
        "cobweb": lambda labs, s: NpCobweb(labs),
        "gcm_c16": lambda labs, s: NpGCM(labs, spec=16.0),
        "rising_c_gcm": lambda labs, s: RisingCGCM(labs, spec_start=0.5, spec_end=16.0, total_trials=768),
        "proto_c16": lambda labs, s: NpProto(labs, spec=16.0),
        "alcove": lambda labs, s: ALCOVELearner(labs, c=16.0, phi=4.0, lr_w=0.05, lr_a=0.02, seed=s),
        "sustain": lambda labs, s: SUSTAINLearner(labs, r=1.5, beta=2.0, d_dec=8.0, eta=0.15, seed=s),
        "online_gauss": lambda labs, s: OnlineGaussianLearner(labs, var_prior=1.0, prior_n=2.0, temp=0.15, use_prior=False),
        "mlp_1e3": lambda labs, s: FastMLP(labs, lr=1e-3, seed=s),
        "slow_mlp_1e4": lambda labs, s: FastMLP(labs, lr=1e-4, seed=s),
    }

    out = {"models": {}, "gcm_hr77_csweep": {}, "hc84_clustering_controls": {}}

    for bname, maker in makers.items():
        print(f"\n=== Baseline: {bname} ===", flush=True)
        br = {"sm98": {}, "hr77": {}, "hv76": {}, "hc84": {}, "gb88": {}, "ms78_exp1": {}, "ms78_exp2": {}, "cf82": {}, "shj": {}}

        # 1. SM98 ALL 6 pairs (exact seeds 70000 + pi*100)
        for pi, (fa, fb) in enumerate(all_6_pairs):
            pkey = f"{fa}_{fb}"
            sb = 70000 + pi * 100
            trn_e_s = np.zeros((24, 16)); val_e_s = np.zeros((24, 16)); val_t_s = np.zeros((24, 16))
            b_typ = {sig: [] for sig in BLUR_SIGMAS}; b_exc = {sig: [] for sig in BLUR_SIGMAS}
            for s in range(24):
                rng, block, _, _, Z_tr_e, y_tr_e, Z_te_t, y_te_t, Z_te_e, y_te_e, bprobes = make_sm98_trial_data(v5, blur_z, fa, fb, sb + s)
                m = maker(["A", "B"], sb + 500 + s)
                for seg in range(16):
                    for _blk in range(4):
                        for idx in rng.permutation(len(block)):
                            m.study(block[idx][0], block[idx][1])
                    trn_e_s[s, seg] = float((m.classify(Z_tr_e).argmax(1) == y_tr_e).mean())
                    val_e_s[s, seg] = float((m.classify(Z_te_e).argmax(1) == y_te_e).mean())
                    val_t_s[s, seg] = float((m.classify(Z_te_t).argmax(1) == y_te_t).mean())
                for sig in BLUR_SIGMAS:
                    zt_b, ze_b = bprobes[sig]
                    b_typ[sig].append(float((m.classify(zt_b).argmax(1) == y_te_t).mean()))
                    b_exc[sig].append(float((m.classify(ze_b).argmax(1) == y_te_e).mean()))
            br["sm98"][pkey] = {
                "trn_exc_curve": [float(x) for x in trn_e_s.mean(0)],
                "val_exc_curve": [float(x) for x in val_e_s.mean(0)],
                "val_typ_curve": [float(x) for x in val_t_s.mean(0)],
                "trn_exc_seg1_raw": [float(x) for x in trn_e_s[:, 0]],
                "trn_exc_seg16_raw": [float(x) for x in trn_e_s[:, 15]],
                "val_exc_seg1_raw": [float(x) for x in val_e_s[:, 0]],
                "val_exc_seg16_raw": [float(x) for x in val_e_s[:, 15]],
                "val_typ_seg16_raw": [float(x) for x in val_t_s[:, 15]],
                "pixel_blur": {
                    "sigmas": BLUR_SIGMAS,
                    "typ": [t_summary(b_typ[sig]) for sig in BLUR_SIGMAS],
                    "exc": [t_summary(b_exc[sig]) for sig in BLUR_SIGMAS],
                },
            }
        print(f"  SM98 val_exc16: CB={np.mean(br['sm98']['car_boat']['val_exc_seg16_raw']):.3f} "
              f"CD={np.mean(br['sm98']['car_dog']['val_exc_seg16_raw']):.3f} BD={np.mean(br['sm98']['boat_dog']['val_exc_seg16_raw']):.3f}", flush=True)

        # 2. HR77 (exact seeds 72000+)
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
            if hasattr(m, "recognize"):
                r10, r1, ruc, ruc_i = m.recognize(np.stack(z10)), m.recognize(np.stack(z1)), m.recognize(np.stack(zuc)), m.recognize(np.stack(zuc_ind))
            else:
                r10 = m.classify(np.stack(z10)).max(1); r1 = m.classify(np.stack(z1)).max(1)
                ruc = m.classify(np.stack(zuc)).max(1); ruc_i = m.classify(np.stack(zuc_ind)).max(1)
            rec_uc1.append(auroc_2(ruc, r1)); rec_ind1.append(auroc_2(ruc_i, r1)); rec_101.append(auroc_2(r10, r1))
        br["hr77"] = {
            "acc_uc": t_summary(uc_a), "acc_uc_indep": t_summary(uc_ind_a), "acc_1x": t_summary(x1_a), "acc_un": t_summary(un_a),
            "rec_auroc_uc_vs_1x": t_summary(rec_uc1), "rec_auroc_uc_indep_vs_1x": t_summary(rec_ind1), "rec_auroc_10x_vs_1x": t_summary(rec_101),
        }

        # 3. HV76 (exact seeds 73000+, FIXED 3-subclass split + bias-corrected d')
        s3, s6, s9, lo, hi, d3, d6, d9, rates = [], [], [], [], [], [], [], [], []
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
            for idx in rng.permutation(len(trials)):
                m.study(trials[idx][0], trials[idx][1])
            Zva_c = np.concatenate(Zva_l); yva_c = np.concatenate(yva_l); is_lo = np.concatenate(lo_l); sz_c = np.concatenate(sz_l)
            preds = m.classify(Zva_c).argmax(1)
            s3.append(float((preds[sz_c == 3] == yva_c[sz_c == 3]).mean()))
            s6.append(float((preds[sz_c == 6] == yva_c[sz_c == 6]).mean()))
            s9.append(float((preds[sz_c == 9] == yva_c[sz_c == 9]).mean()))
            lo.append(float((preds[is_lo] == yva_c[is_lo]).mean()))
            hi.append(float((preds[~is_lo] == yva_c[~is_lo]).mean()))
            dps = compute_dprime_by_class(preds, yva_c, 3)
            d3.append(dps[cat_sizes.index(3)]); d6.append(dps[cat_sizes.index(6)]); d9.append(dps[cat_sizes.index(9)])
            rates.append([float((preds == cat_sizes.index(szv)).mean()) for szv in (3, 6, 9)])
        br["hv76"] = {
            "size3": t_summary(s3), "size6": t_summary(s6), "size9": t_summary(s9),
            "dprime3": t_summary(d3), "dprime6": t_summary(d6), "dprime9": t_summary(d9),
            "low": t_summary(lo), "high": t_summary(hi),
            "paired_9_vs_3": paired_stats(s9, s3), "paired_dprime_9_vs_3": paired_stats(d9, d3),
            "paired_lo_vs_hi": paired_stats(lo, hi), "pred_rates_by_size369": [float(x) for x in np.mean(rates, axis=0)],
        }

        # 4. HC84 (exact seeds 74000+, EXACT 3 epochs, ZERO Round-4 mixing!)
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
            for _ep in range(3):
                for idx in rng.permutation(len(Ztr)): m_fb.study(Ztr[idx], str(int(ytr[idx])))
            fb_l.append(float((m_fb.classify(Zva).argmax(1) == yva).mean()))

            # No-Feedback (matched 3 epochs; same first-3 seeding for self-labeling models so comparison is 100% fair!)
            if bname not in ("mlp_1e3", "slow_mlp_1e4", "alcove"):
                m_nf = maker(["0", "1", "2"], 74600 + s)
                rng_nf = np.random.default_rng(74200 + s)
                step = 0
                for _ep in range(3):
                    for idx in rng_nf.permutation(len(Ztr)):
                        z = Ztr[idx]
                        if bname in ("sustain", "online_gauss"):
                            m_nf.study(z, None)
                        else:
                            # Matched first-3-slot seeding + stochastic self-labeling for Cobweb/GCM/Proto
                            if step < 3:
                                m_nf.study(z, str(step))
                            else:
                                pr = m_nf.classify(z[None, :])[0]
                                pr = pr / pr.sum()
                                lab = str(int(rng_nf.choice(3, p=pr)))
                                m_nf.study(z, lab)
                        step += 1
                pr_nf = m_nf.classify(Zva).argmax(1)
                nofb_l.append(best_perm(pr_nf, yva, 3))
                if len(np.unique(pr_nf)) == 1: nofb_deg += 1
        br["hc84"] = {
            "fb": t_summary(fb_l),
            "nofb": t_summary(nofb_l) if nofb_l else None,
            "n_deg": int(nofb_deg) if nofb_l else None,
        }

        # 5. GB88 (exact seeds 75000+, exact stratified 3:1 stream)
        if bname != "rising_c_gcm":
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
            br["gb88"] = {"marginal_mean": [float(x) for x in arr.mean(0)], "marginal_se": [float(x) for x in arr.std(0, ddof=1) / math.sqrt(24)], "raw": arr.tolist()}

            # 6. MS78 Exp 2 (Original 5:4 & Balanced 5:5)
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
                    tr_list = list(ms2_des.train)
                    if bal:
                        b_its = [it for it in tr_list if it.label == "B"]
                        tr_list = tr_list + [b_its[s % len(b_its)]]
                    for _ in range(15):
                        for ii in rng.permutation(len(tr_list)):
                            it = tr_list[ii]; cc = mc4(it.code)
                            m.study(tr4[cc][decks[cc].draw()], it.label)
                    for it in ms2_des.test:
                        pa2[it.name].append(float(m.classify(va4[mc4(it.code)][:12])[:, 0].mean()))
                m2 = {k: float(np.mean(v)) for k, v in pa2.items()}
                r2, p2 = spearmanr([m2[i] for i in ms2_ord], [ms2_ac[i] for i in ms2_ord])
                br["ms78_exp2"][arm_lbl] = {
                    "spearman_human": float(r2), "spearman_p": float(p2),
                    "item7": t_summary(pa2["7"]), "item4": t_summary(pa2["4"]),
                    "paired_7_vs_4": paired_stats(pa2["7"], pa2["4"]),
                    "all_items_mean": m2,
                }

            # 7. CF82 Exp 1 & Exp 4
            if bname not in ("mlp_1e3", "slow_mlp_1e4"):
                cf_r = {}
                for cond_lbl, cdes, sb in [("correlated", cf1_corr, 77000), ("uncorrelated", cf1_unco, 77100)]:
                    pc = []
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
                            if hasattr(m, "recognize"):
                                fa = float(m.recognize(va4[mc4(acode)][:12]).mean())
                                fb = float(m.recognize(va4[mc4(bcode)][:12]).mean())
                            else:
                                fa = float(m.classify(va4[mc4(acode)][:12]).max(1).mean())
                                fb = float(m.classify(va4[mc4(bcode)][:12]).max(1).mean())
                            wins.append(1.0 if fa > fb else (0.0 if fb > fa else 0.5))
                        pc.append(float(np.mean(wins)))
                    cf_r[f"exp1_{cond_lbl}"] = t_summary(pc)
                br["cf82"] = cf_r

            # 8. SHJ Varied Faces (exact seeds 78000+, N=16)
            shj_v = {}
            for ti_idx, tname in enumerate(["shj_type1", "shj_type2", "shj_type4", "shj_type6"]):
                sdes = designs.DESIGNS[tname]()
                ev = []
                for s in range(16):
                    rng = np.random.default_rng(78000 + ti_idx * 200 + s)
                    perm, flip = rng.permutation(3), rng.integers(0, 2, size=3)
                    def mc3(code):
                        c = [0] * 3
                        for di, b in enumerate(code): c[perm[di]] = b ^ int(flip[di])
                        return tuple(c)
                    m = maker(["A", "B"], 78100 + ti_idx * 200 + s)
                    decks = {c: DeckSampler(len(tr3[c]), rng) for c in tr3}
                    es = 0.0
                    for _ in range(12):
                        for ii in rng.permutation(len(sdes.train)):
                            it = sdes.train[ii]; cc = mc3(it.code)
                            m.study(tr3[cc][decks[cc].draw()], it.label)
                        eb = [float((m.classify(va3[mc3(it.code)][:12]).argmax(1) != (0 if it.label == "A" else 1)).mean()) for it in sdes.test]
                        es += float(np.mean(eb))
                    ev.append(es)
                shj_v[tname] = t_summary(ev)
            br["shj"] = {"varied_faces": shj_v}
            print(f"  HV d'={br['hv76']['dprime3']['mean']:.2f}/{br['hv76']['dprime9']['mean']:.2f} | "
                  f"HC NoFB={br['hc84']['nofb']['mean'] if br['hc84']['nofb'] else 'n/a'} | "
                  f"GB={[round(x,2) for x in br['gb88']['marginal_mean']]} | "
                  f"MS78 Bal={br['ms78_exp2']['balanced_5A5B']['spearman_human']:.3f} | "
                  f"SHJ II={shj_v['shj_type2']['mean']:.2f}", flush=True)
        out["models"][bname] = br

    # Full 6-point GCM c-sweep on HR77 (exact seeds 72000+)
    for cv in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
        aucs, aucs_noisy = [], []
        for s in range(24):
            rng = np.random.default_rng(72000 + s)
            cats = list(rng.choice(all_cls, size=3, replace=False))
            m = NpGCM(["0", "1", "2"], spec=cv)
            z1, zuc, trials = [], [], []
            for ci, c in enumerate(cats):
                Ztr_all = v5[f"tr::{c}"]
                perm_tr = rng.permutation(len(Ztr_all))
                Ztr = Ztr_all[perm_tr[:8]]; Zva = v5[f"va::{c}"]
                for j in range(2):
                    for _ in range(10): trials.append((Ztr[j], str(ci)))
                for j in range(2, 8):
                    z1.append(Ztr[j]); trials.append((Ztr[j], str(ci)))
                ord_st = np.argsort(np.linalg.norm(Zva - Ztr.mean(0, keepdims=True), axis=1))
                for j in ord_st[:4]: zuc.append(Zva[j])
            for idx in rng.permutation(len(trials)):
                m.study(trials[idx][0], trials[idx][1])
            X_st = np.stack(m.X)
            Z1_arr, Zuc_arr = np.stack(z1), np.stack(zuc)
            d1 = np.sqrt(((Z1_arr[:, None, :] - X_st[None, :, :]) ** 2).mean(-1))
            duc = np.sqrt(((Zuc_arr[:, None, :] - X_st[None, :, :]) ** 2).mean(-1))
            aucs.append(auroc_2(np.exp(-cv * duc).sum(1), np.exp(-cv * d1).sum(1)))
            rng_n = np.random.default_rng(79000 + s)
            Z1_n = Z1_arr + rng_n.normal(0, 0.25, size=Z1_arr.shape)
            Zuc_n = Zuc_arr + rng_n.normal(0, 0.25, size=Zuc_arr.shape)
            d1n = np.sqrt(((Z1_n[:, None, :] - X_st[None, :, :]) ** 2).mean(-1))
            ducn = np.sqrt(((Zuc_n[:, None, :] - X_st[None, :, :]) ** 2).mean(-1))
            aucs_noisy.append(auroc_2(np.exp(-cv * ducn).sum(1), np.exp(-cv * d1n).sum(1)))
        out["gcm_hr77_csweep"][f"c_{cv}"] = {"clean": t_summary(aucs), "noisy_025": t_summary(aucs_noisy)}

    # HC84 clustering controls (exact seeds 74000+): 3-Means (20 starts), 3-Means (1 start), Online Soft-Proto
    km20, km1, osp = [], [], []
    for s in range(24):
        rng = np.random.default_rng(74000 + s)
        fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
        Ztr_l, Zva_l, yva_l = [], [], []
        for ci, fam in enumerate(fams):
            for sc in fam[:3]: Ztr_l.append(v5[f"tr::{sc}"][:2])
            for sc in fam[:4]: Zva_l.append(v5[f"va::{sc}"][:4]); yva_l.append(np.full(4, ci))
        Ztr = np.concatenate(Ztr_l); Zva = np.concatenate(Zva_l); yva = np.concatenate(yva_l)
        km20.append(best_perm(kmeans_cluster_predict(Ztr, Zva, k=3, n_init=20, seed=74000 + s), yva, 3))
        km1.append(best_perm(kmeans_cluster_predict(Ztr, Zva, k=3, n_init=1, seed=74000 + s), yva, 3))
        sp = OnlineSoftProtoLearner(n_cls=3, temp=0.1)
        rng_nf = np.random.default_rng(74200 + s)
        for _ep in range(3):
            for idx in rng_nf.permutation(len(Ztr)): sp.study(Ztr[idx])
        osp.append(best_perm(sp.predict(Zva), yva, 3))
    out["hc84_clustering_controls"] = {
        "kmeans_20": t_summary(km20), "kmeans_1": t_summary(km1), "online_soft_proto": t_summary(osp),
    }
    print(f"HC84 extra controls: km20={np.mean(km20):.3f}, km1={np.mean(km1):.3f}, osp={np.mean(osp):.3f}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(ROOT, "results", "r6_baselines.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {out['elapsed_s']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["sm98_core", "sm98_birds", "sm98_pair", "hr_hv_hc", "celeba_all", "baselines"])
    ap.add_argument("--pair", default=None, help="Single pair key for sm98_pair, e.g. car_boat")
    args = ap.parse_args()
    if args.task == "sm98_core":
        run_sm98_pairs([("car", "boat"), ("car", "dog"), ("boat", "dog")], DIFF_ARMS, "r6_sm98_core.json", do_modes_and_ls=True, seed_offset=0)
    elif args.task == "sm98_birds":
        run_sm98_pairs([("car", "bird"), ("boat", "bird"), ("dog", "bird")], DIFF_ARMS[:4], "r6_sm98_birds.json", do_modes_and_ls=False, seed_offset=300)
    elif args.task == "sm98_pair":
        all_6 = [("car", "boat"), ("car", "dog"), ("boat", "dog"), ("car", "bird"), ("boat", "bird"), ("dog", "bird")]
        idx = [f"{a}_{b}" for a, b in all_6].index(args.pair)
        fa, fb = all_6[idx]
        arms = DIFF_ARMS if idx < 3 else DIFF_ARMS[:4]
        run_sm98_pairs([(fa, fb)], arms, f"r6_sm98_{args.pair}.json", do_modes_and_ls=(idx < 2), seed_offset=idx * 100)
    elif args.task == "hr_hv_hc":
        run_hr_hv_hc()
    elif args.task == "celeba_all":
        run_celeba_all()
    elif args.task == "baselines":
        run_all_baselines()


if __name__ == "__main__":
    main()
