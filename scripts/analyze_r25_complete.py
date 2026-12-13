"""Round 25 Complete Analysis: Adds Decisive Single-Sigma Gaussian DAE Control (sigma_100 ONLY),
Full All-Learned-Readouts Joint Control (EB + all 4 DAE masks + both VAE readouts [+ GDAE]),
Committed Score Rank Correlations (1-NN cos, EB, DAE, VAE, GDAE, 3-seed), Single-Estimator Entropy CI,
and Complete DAE Mask Sweep & Clean-DAE Contrast.

Writes:
  - results/r25_c10_500_complete.json
  - results/r25_c10_2000_complete.json
  - results/r25_fig2_exact_paired_se.json
  - results/r25_case_studies.json
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
import time
import zipfile
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from scipy.special import logsumexp
from scipy.stats import norm, pearsonr, rankdata, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from scripts.analyze_r16_complete import (  # noqa: E402
    _apply_holm,
    _eval_sc,
    _fit_nonneg_mix,
    _mean_se,
    _paired_ci,
    _true_per_image_zscore,
)
from scripts.analyze_r17_complete import (  # noqa: E402
    MAE_MASKS,
    _item_bootstrap_diff_v2,
)
from scripts.analyze_r18_complete import (  # noqa: E402
    _eval_sc_labelfit,
    _fit_nonmodal_only_test,
    _fit_nonneg_mix_targets,
)
from scripts.analyze_r19_complete import _jsd_rows, _val_ce_of_mix  # noqa: E402
from scripts.analyze_r20_complete import (  # noqa: E402
    _item_boot_partial_rho,
    _item_boot_partial_rho_diff,
    _p_margin,
    _raw_margin,
    _raw_max,
)
from scripts.analyze_r21_complete import (  # noqa: E402
    _compute_seed_perclass_gauss,
    _compute_static_familiarity_baselines,
    _two_way_boot_ce_diff,
    _two_way_boot_partial_rho,
)
from scripts.analyze_r22_complete import (  # noqa: E402
    CIFAR_CLASS_NAMES,
    _compute_classic_density_scores,
    _compute_low_level_image_stats,
    _compute_same45k_familiarity,
)
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    CACHE_PATH,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
)
from scripts.run_r14_cifar10h_mechanisms import ALL_T_SUBSET, T_CURVE, _val_zscore  # noqa: E402
from scripts.run_r15_multiscale_audit import _partial_spearman  # noqa: E402

RAW_RT_ZIP = os.path.join(ROOT, "data", "cifar10h", "cifar10h-raw.zip")
COUNTS_NPY = os.path.join(ROOT, "data", "cifar10h", "cifar10h-counts.npy")


def _roc_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Fast exact Mann-Whitney ROC-AUC without sklearn dependency."""
    y = y_bin.astype(bool)
    n1 = int(y.sum())
    n0 = int((~y).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = rankdata(scores)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _load_annotator_rt_trials() -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load exact valid (ann_id_0..A-1, img_idx_0..9999, z_log_rt) trials matching prepare_cifar10h_rt.py."""
    ref_counts = np.load(COUNTS_NPY).astype(np.int64)
    attn_correct = defaultdict(int)
    attn_total = defaultdict(int)
    trials = []
    with zipfile.ZipFile(RAW_RT_ZIP) as zf:
        with zf.open("cifar10h-raw.csv") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
            for row in reader:
                ann = int(row["annotator_id"])
                is_attn = int(row["is_attn_check"])
                img_idx = int(row["cifar10_test_test_idx"])
                chosen = int(row["chosen_label"])
                corr = int(row["correct_guess"])
                rt = float(row["reaction_time"])
                if is_attn == 1 or img_idx < 0:
                    attn_total[ann] += 1
                    attn_correct[ann] += corr
                else:
                    trials.append((ann, img_idx, chosen, rt))

    all_anns = sorted({t[0] for t in trials})
    best_thresh, best_diff = 0.75, 10**18
    for thresh in (0.70, 0.75, 0.80, 0.85, 0.90):
        keep = {a for a in all_anns if attn_total[a] == 0 or (attn_correct[a] / attn_total[a]) >= thresh}
        cnt = np.zeros_like(ref_counts)
        for ann, idx, ch, _ in trials:
            if ann in keep:
                cnt[idx, ch] += 1
        diff = int(np.abs(cnt - ref_counts).sum())
        if diff < best_diff:
            best_diff, best_thresh = diff, thresh

    keep_anns = sorted(a for a in all_anns if attn_total[a] == 0 or (attn_correct[a] / attn_total[a]) >= best_thresh)
    ann_map = {a: i for i, a in enumerate(keep_anns)}
    ann_logs = defaultdict(list)
    valid_raw = []
    for ann, idx, _, rt in trials:
        if ann in ann_map and 0.0 < rt <= 30000.0:
            lrt = math.log(rt)
            aid = ann_map[ann]
            ann_logs[aid].append(lrt)
            valid_raw.append((aid, idx, lrt))
    ann_stats = {a: (float(np.mean(v)), max(float(np.std(v, ddof=1)), 1e-6)) for a, v in ann_logs.items()}
    ann_arr = np.empty(len(valid_raw), dtype=np.int32)
    img_arr = np.empty(len(valid_raw), dtype=np.int32)
    zrt_arr = np.empty(len(valid_raw), dtype=np.float64)
    for k, (aid, idx, lrt) in enumerate(valid_raw):
        mu, sd = ann_stats[aid]
        ann_arr[k] = aid
        img_arr[k] = idx
        zrt_arr[k] = (lrt - mu) / sd
    return ann_arr, img_arr, zrt_arr, len(keep_anns)


def _item_annotator_boot(
    specs: dict[str, tuple[np.ndarray, np.ndarray]],
    diff_specs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    test_idx: np.ndarray,
    ann_arr: np.ndarray,
    img_arr: np.ndarray,
    zrt_arr: np.ndarray,
    n_anns: int,
    B: int = 500,
    seed: int = 20261223,
) -> dict[str, dict]:
    """Two-way Item x Annotator bootstrap resampling BOTH the 2,555 annotators AND the 8,000 test items!"""
    # Filter trials strictly to test_idx and map to 0..N_te-1
    N_te = len(test_idx)
    g2l = np.full(10000, -1, dtype=np.int32)
    g2l[test_idx] = np.arange(N_te, dtype=np.int32)
    loc = g2l[img_arr]
    keep = loc >= 0
    ann_t = ann_arr[keep]
    loc_t = loc[keep]
    zrt_t = zrt_arr[keep]

    # Point estimate from exact mean z-RT
    cnt0 = np.bincount(loc_t, minlength=N_te).astype(np.float64)
    rt0 = np.bincount(loc_t, weights=zrt_t, minlength=N_te) / np.maximum(cnt0, 1.0)

    # Pre-residualize x vectors once against each covariate matrix? No — refit OLS on each resample's item indices!
    # For speed, precompute rank(x) and cov matrix for every spec, and on each bootstrap resample:
    # 1) draw annotator multiplicities w_ann ~ Multinomial(n_anns, 1/n_anns) -> recompute rt_b per test image
    # 2) draw N_te item indices i_idx with replacement -> recompute partial Spearman on (x[i_idx], rt_b[i_idx], cov[i_idx])!
    rng = np.random.default_rng(seed)
    res_single = {k: np.empty(B, dtype=np.float64) for k in specs}
    res_diff = {k: np.empty(B, dtype=np.float64) for k in diff_specs}

    # Group single specs by covariate matrix id(cmat) so lstsq runs ONCE per unique cmat per resample!
    # Also map diff_specs whose (xa, xb, cmat) already appear in specs by array identity to avoid redundant work.
    cov_groups: dict[int, tuple[np.ndarray, list[tuple[str, np.ndarray]]]] = {}
    spec_lookup: dict[tuple[int, int], str] = {}
    for k, (xv, cmat) in specs.items():
        cid = id(cmat)
        if cid not in cov_groups:
            cov_groups[cid] = (cmat, [])
        cov_groups[cid][1].append((k, xv))
        spec_lookup[(id(xv), cid)] = k

    diff_fast: list[tuple[str, str, str]] = []
    diff_slow: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for k, (xa, xb, cmat) in diff_specs.items():
        ka = spec_lookup.get((id(xa), id(cmat)))
        kb = spec_lookup.get((id(xb), id(cmat)))
        if ka is not None and kb is not None:
            diff_fast.append((k, ka, kb))
        else:
            diff_slow.append((k, xa, xb, cmat))

    ones_N = np.ones((N_te, 1), dtype=np.float64)
    for b in range(B):
        w_ann = np.bincount(rng.integers(0, n_anns, size=n_anns), minlength=n_anns).astype(np.float64)
        tw = w_ann[ann_t]
        num = np.bincount(loc_t, weights=tw * zrt_t, minlength=N_te)
        den = np.bincount(loc_t, weights=tw, minlength=N_te)
        rt_b = np.where(den > 0, num / np.maximum(den, 1e-12), rt0)
        i_idx = rng.integers(0, N_te, size=N_te)
        rt_bi = rt_b[i_idx]
        ry = rankdata(rt_bi).astype(np.float64)

        for cmat, items in cov_groups.values():
            X = np.hstack([ones_N, cmat[i_idx]])
            # Rank all predictors in this group + ry in one batched matrix solve
            Y = np.empty((N_te, 1 + len(items)), dtype=np.float64)
            Y[:, 0] = ry
            for j, (_, xv) in enumerate(items, start=1):
                Y[:, j] = rankdata(xv[i_idx])
            coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
            E = Y - X @ coef
            ey = E[:, 0]
            ny = float(np.linalg.norm(ey))
            if ny > 1e-12:
                EX = E[:, 1:]
                nx = np.linalg.norm(EX, axis=0)
                dots = ey @ EX
                for j, (k, _) in enumerate(items):
                    res_single[k][b] = float(dots[j] / (ny * nx[j])) if nx[j] > 1e-12 else 0.0
            else:
                for k, _ in items:
                    res_single[k][b] = 0.0

        for k, ka, kb in diff_fast:
            res_diff[k][b] = res_single[ka][b] - res_single[kb][b]
        for k, xa, xb, cmat in diff_slow:
            res_diff[k][b] = _partial_spearman(xa[i_idx], rt_bi, cmat[i_idx]) - _partial_spearman(xb[i_idx], rt_bi, cmat[i_idx])

    def _bc_ci(obs_v: float, bv_arr: np.ndarray) -> tuple[float, float]:
        """Efron bias-corrected (BC) 95% CI, removing annotator-resampling attenuation shift."""
        prop = float(np.mean(bv_arr < obs_v))
        prop = min(max(prop, 1.0 / (2.0 * len(bv_arr))), 1.0 - 1.0 / (2.0 * len(bv_arr)))
        z0 = float(norm.ppf(prop))
        a_lo = float(norm.cdf(2.0 * z0 - 1.959963984540054)) * 100.0
        a_hi = float(norm.cdf(2.0 * z0 + 1.959963984540054)) * 100.0
        return float(np.percentile(bv_arr, a_lo)), float(np.percentile(bv_arr, a_hi))

    out = {}
    for k, (xv, cmat) in specs.items():
        obs = float(_partial_spearman(xv, rt0, cmat))
        bv = res_single[k]
        se = float(np.std(bv, ddof=1))
        bc_lo, bc_hi = _bc_ci(obs, bv)
        out[k] = {
            "obs": round(obs, 5),
            "ia_boot_se": round(se, 5),
            "se_ci_lo": round(obs - 1.96 * se, 5),
            "se_ci_hi": round(obs + 1.96 * se, 5),
            "bc_ci_lo": round(bc_lo, 5),
            "bc_ci_hi": round(bc_hi, 5),
            "raw_ci_lo": round(float(np.percentile(bv, 2.5)), 5),
            "raw_ci_hi": round(float(np.percentile(bv, 97.5)), 5),
            "ci_lo": round(bc_lo, 5),
            "ci_hi": round(bc_hi, 5),
            "ia_z": round(obs / max(se, 1e-12), 2),
        }
    for k, (xa, xb, cmat) in diff_specs.items():
        obs = float(_partial_spearman(xa, rt0, cmat) - _partial_spearman(xb, rt0, cmat))
        bv = res_diff[k]
        se = float(np.std(bv, ddof=1))
        bc_lo, bc_hi = _bc_ci(obs, bv)
        out[k] = {
            "obs": round(obs, 5),
            "ia_boot_se": round(se, 5),
            "se_ci_lo": round(obs - 1.96 * se, 5),
            "se_ci_hi": round(obs + 1.96 * se, 5),
            "bc_ci_lo": round(bc_lo, 5),
            "bc_ci_hi": round(bc_hi, 5),
            "raw_ci_lo": round(float(np.percentile(bv, 2.5)), 5),
            "raw_ci_hi": round(float(np.percentile(bv, 97.5)), 5),
            "ci_lo": round(bc_lo, 5),
            "ci_hi": round(bc_hi, 5),
            "ia_z": round(obs / max(se, 1e-12), 2),
        }
    return out


def _compute_max_cos_45k(Z_te_all: np.ndarray) -> np.ndarray:
    """Exact maximum cosine similarity of each test embedding to the 45,000 disjoint CIFAR-10 embeddings."""
    cif45k_path = os.path.join(ROOT, "results", "cifar10_disjoint45k_moco_z.npy")
    Z_45k = np.load(cif45k_path).astype(np.float32)
    Z_45k /= np.maximum(np.linalg.norm(Z_45k, axis=1, keepdims=True), 1e-12)
    Z_te = Z_te_all.astype(np.float32)
    Z_te /= np.maximum(np.linalg.norm(Z_te, axis=1, keepdims=True), 1e-12)
    max_cos = np.full(len(Z_te), -2.0, dtype=np.float32)
    for j in range(0, len(Z_45k), 5000):
        sims = Z_te @ Z_45k[j:j + 5000].T
        max_cos = np.maximum(max_cos, sims.max(axis=1))
    return max_cos.astype(np.float64)


def _compute_same45k_eb_and_kde(Z_te_all: np.ndarray, val_idx: np.ndarray, cache_npz: str) -> dict[str, np.ndarray]:
    """Compute exact empirical-Bayes (Tweedie) denoiser MSE (t=100, 200; 16 noise draws) AND
    matched-bandwidth Gaussian KDE (h=sigma_100) + val-selected KDE on the IDENTICAL 45k CIFAR embeddings."""
    if os.path.exists(cache_npz):
        print(f"Loading cached same-45k exact EB & KDE densities from {cache_npz}")
        return dict(np.load(cache_npz))

    t0 = time.time()
    cif45k_path = os.path.join(ROOT, "results", "cifar10_disjoint45k_moco_z.npy")
    Z_45k = np.load(cif45k_path).astype(np.float32)  # (45000, 256)
    Z_te = Z_te_all.astype(np.float32)               # (10000, 256)
    N_te, D = Z_te.shape

    # Exact scaled-linear schedule matching Li et al. (2024) RCG & Diff-CIFAR-45k
    betas = np.linspace(np.sqrt(0.0015), np.sqrt(0.0195), 1000, dtype=np.float64) ** 2
    ac = np.cumprod(1.0 - betas)
    sq_45k = np.sum(Z_45k ** 2, axis=1).astype(np.float32)  # (45000,)
    sq_te = np.sum(Z_te ** 2, axis=1).astype(np.float32)    # (10000,)

    # 1. Matched-bandwidth KDE (h = sigma_100) + bandwidth grid relative to median 1-NN distance
    ab100 = float(ac[100])
    sig100 = float(np.sqrt((1.0 - ab100) / ab100))
    # First get exact 1-NN distances on val_idx to set median 1-NN
    nn1_d = np.full(N_te, np.inf, dtype=np.float32)
    # Chunked exact KDE log-density accumulation
    kde_matched_100 = np.full(N_te, -np.inf, dtype=np.float64)
    # Also test bandwidths h = {0.25, 0.5, 1.0} * median_1nn after finding median_1nn
    for j in range(0, len(Z_45k), 5000):
        Z_ref = Z_45k[j:j + 5000]
        s_ref = sq_45k[j:j + 5000][None, :]
        for i in range(0, N_te, 1000):
            zb = Z_te[i:i + 1000]
            d2 = np.maximum(sq_te[i:i + 1000, None] + s_ref - 2.0 * (zb @ Z_ref.T), 0.0)
            nn1_d[i:i + 1000] = np.minimum(nn1_d[i:i + 1000], np.sqrt(d2.min(axis=1)))
            lse_b = logsumexp((-d2 / (2.0 * sig100 * sig100)).astype(np.float64), axis=1)
            kde_matched_100[i:i + 1000] = np.logaddexp(kde_matched_100[i:i + 1000], lse_b)
    # Negative log-density = atypicality (higher = more atypical)
    kde_matched_100_atyp = -kde_matched_100

    med_1nn = float(np.median(nn1_d[val_idx]))
    # Val-selected bandwidth KDE over h = {0.15, 0.25, 0.40, 0.70, 1.00} * med_1nn (proper log-density with -D*log(h))
    h_grid = [m * med_1nn for m in (0.15, 0.25, 0.40, 0.70, 1.00)]
    kde_grid_lse = [np.full(N_te, -np.inf, dtype=np.float64) for _ in h_grid]
    for j in range(0, len(Z_45k), 5000):
        Z_ref = Z_45k[j:j + 5000]
        s_ref = sq_45k[j:j + 5000][None, :]
        for i in range(0, N_te, 1000):
            zb = Z_te[i:i + 1000]
            d2 = np.maximum(sq_te[i:i + 1000, None] + s_ref - 2.0 * (zb @ Z_ref.T), 0.0).astype(np.float64)
            for hi, hval in enumerate(h_grid):
                lse_b = logsumexp(-d2 / (2.0 * hval * hval), axis=1)
                kde_grid_lse[hi][i:i + 1000] = np.logaddexp(kde_grid_lse[hi][i:i + 1000], lse_b)
    val_lls = [float(np.mean(kde_grid_lse[hi][val_idx] - D * np.log(h_grid[hi]))) for hi in range(len(h_grid))]
    best_hi = int(np.argmax(val_lls))
    kde_val_best_atyp = -kde_grid_lse[best_hi]
    print(f"  KDE 45k done ({time.time()-t0:.1f}s): sig100={sig100:.4f}, med_1nn={med_1nn:.4f}, best_h={h_grid[best_hi]:.4f} (mult={[0.15,0.25,0.40,0.70,1.00][best_hi]})", flush=True)

    # 2. Exact empirical-Bayes (Tweedie) denoiser MSE on identical 45k at t=100 and t=200 (16 shared draws, fast float32 torch!)
    torch.set_num_threads(16)
    Z45_t = torch.from_numpy(Z_45k)
    sq45_t = torch.from_numpy(sq_45k)
    Zte_t = torch.from_numpy(Z_te)
    eb_results = {}
    for t_val in (100, 200):
        t_eb = time.time()
        ab = float(ac[t_val])
        sq_a = float(np.sqrt(ab))
        sq_1ma = float(np.sqrt(1.0 - ab))
        inv_2var = float(1.0 / (2.0 * (1.0 - ab)))
        w_t = float(1.0 / max(1.0 - ab, 1e-3))
        Z_ref_scaled = (sq_a * Z45_t).contiguous()               # (45000, 256)
        sq_ref_scaled = (ab * sq45_t).unsqueeze(0).contiguous()  # (1, 45000)

        g = torch.Generator().manual_seed(20261223 + t_val * 17)
        n_draws = 16
        mse_acc = np.zeros(N_te, dtype=np.float64)
        eff_n_acc = np.zeros(N_te, dtype=np.float64)

        with torch.no_grad():
            for i in range(0, N_te, 1000):
                zb = Zte_t[i:i + 1000]
                B_sz = len(zb)
                for _ in range(n_draws):
                    eps = torch.randn((B_sz, D), generator=g, dtype=torch.float32)
                    zt = sq_a * zb + sq_1ma * eps
                    sq_zt = (zt * zt).sum(dim=1, keepdim=True)
                    logits = -(sq_zt + sq_ref_scaled - 2.0 * (zt @ Z_ref_scaled.T)) * inv_2var
                    w = torch.softmax(logits, dim=1)             # (B_sz, 45000)
                    z_hat = w @ Z45_t                            # (B_sz, 256)
                    mse_acc[i:i + 1000] += ((z_hat - zb) ** 2).mean(dim=1).double().numpy()
                    eff_n_acc[i:i + 1000] += (1.0 / (w * w).sum(dim=1).clamp_min(1e-12)).double().numpy()

        eb_atyp = w_t * (mse_acc / n_draws)
        eff_n = eff_n_acc / n_draws
        eb_results[f"exact_eb_t{t_val}_atyp"] = eb_atyp
        eb_results[f"exact_eb_t{t_val}_eff_n"] = eff_n
        print(f"  Exact EB denoiser t={t_val} ({n_draws} draws) done ({time.time()-t_eb:.1f}s): median eff_N={np.median(eff_n):.2f}", flush=True)

    out_dict = {
        "kde_matched_t100_atyp": kde_matched_100_atyp,
        "kde_val_best_atyp": kde_val_best_atyp,
        "kde_val_best_h": np.array([h_grid[best_hi]], dtype=np.float64),
        "sig100": np.array([sig100], dtype=np.float64),
        "med_1nn": np.array([med_1nn], dtype=np.float64),
        **eb_results,
    }
    np.savez_compressed(cache_npz, **out_dict)
    print(f"Saved {cache_npz} ({time.time()-t0:.1f}s total)", flush=True)
    return out_dict


def _fit_faithful_diva(
    Z_pool: np.ndarray,
    y_pool: np.ndarray,
    Z_te_all: np.ndarray,
    p_hum: np.ndarray,
    val_idx: np.ndarray,
    regime: str,
    seed_idx: int,
) -> np.ndarray:
    """Faithful DIVA baseline (Kurtz, 2007) on MoCo embeddings: shared hidden layer + 10 per-class linear decoders,
    trained strictly by per-class reconstruction MSE (zero CE) on the exact 500/2,000 seed subsample."""
    n_per_class, seed_base = (50, 95000) if regime == "online_500" else (200, 96000)
    rng = np.random.default_rng(seed_base + seed_idx)
    sel = np.concatenate([rng.choice(np.where(y_pool == c)[0], size=n_per_class, replace=False) for c in range(10)])
    rng.shuffle(sel)
    Z_tr = torch.from_numpy(Z_pool[sel].astype(np.float32))
    y_tr = torch.from_numpy(y_pool[sel].astype(np.int64))
    Z_te = torch.from_numpy(Z_te_all.astype(np.float32))
    D = Z_tr.shape[1]

    best_vc, best_sc = 1e9, None
    for h_dim in (64, 128):
        torch.manual_seed(20261223 + seed_idx * 31 + h_dim)
        enc = nn.Sequential(nn.Linear(D, h_dim), nn.Tanh())
        decs = nn.ModuleList([nn.Linear(h_dim, D) for _ in range(10)])
        opt = torch.optim.AdamW(list(enc.parameters()) + list(decs.parameters()), lr=1e-3, weight_decay=1e-4)
        N_tr = len(Z_tr)
        bs = 64
        for ep in range(64):
            perm = torch.randperm(N_tr)
            for start in range(0, N_tr, bs):
                idx = perm[start:start + bs]
                xb, yb = Z_tr[idx], y_tr[idx]
                h = enc(xb)
                loss = 0.0
                for c in range(10):
                    m = (yb == c)
                    if m.any():
                        rec = decs[c](h[m])
                        loss = loss + ((rec - xb[m]) ** 2).sum()
                loss = loss / (len(idx) * D)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            h_te = enc(Z_te)
            sc = np.empty((len(Z_te), 10), dtype=np.float64)
            for c in range(10):
                rec = decs[c](h_te)
                sc[:, c] = -((rec - Z_te) ** 2).mean(dim=1).numpy()
        vc, _, _ = _val_ce_of_mix([sc], p_hum, val_idx)
        if vc < best_vc:
            best_vc, best_sc = vc, sc
    # Luce 1/SSE readout sensitivity check: softmax(-beta * log(MSE)) = MSE^(-beta) / sum MSE^(-beta)
    best_sc_luce = -np.log(np.maximum(-best_sc, 1e-12))
    return best_sc, best_sc_luce


def _audit_grid_edges_fixed(hyper_audit_500: dict, hyper_audit_2000: dict) -> dict:
    """Fix ALL grid-edge audit counts INCLUDING c1_geninit_rcg lr grid {1e-4, 3e-4} (Review A item 7!)."""
    def _pool(k):
        return hyper_audit_500[k] + hyper_audit_2000[k]

    def _edge_float(vals, lo, hi, tol=1e-9):
        fs = [float(v) for v in vals]
        return {
            "n": len(fs), "lo_val": lo, "hi_val": hi,
            "at_lo": int(sum(abs(x - lo) <= tol * max(1.0, abs(lo)) for x in fs)),
            "at_hi": int(sum(abs(x - hi) <= tol * max(1.0, abs(hi)) for x in fs)),
        }

    def _c1_edges(key, lo_lr=3e-4, hi_lr=1e-3, lo_wd=1e-5, hi_wd=1e-2, lo_p=8, hi_p=64):
        cfgs = _pool(key)
        cfgs_500 = hyper_audit_500[key]
        cfgs_2k = hyper_audit_2000[key]
        return {
            "n": len(cfgs),
            "lr": _edge_float([c["lr"] for c in cfgs], lo_lr, hi_lr),
            "wd": _edge_float([c["wd"] for c in cfgs], lo_wd, hi_wd),
            "passes": _edge_float([c["pass"] for c in cfgs], lo_p, hi_p),
            "at_500_corners": {
                "lr_lo": int(sum(abs(float(c["lr"]) - lo_lr) < 1e-9 for c in cfgs_500)),
                "wd_hi": int(sum(abs(float(c["wd"]) - hi_wd) < 1e-9 for c in cfgs_500)),
                "passes_hi": int(sum(int(c["pass"]) == hi_p for c in cfgs_500)),
            },
            "at_2000_corners": {
                "lr_lo": int(sum(abs(float(c["lr"]) - lo_lr) < 1e-9 for c in cfgs_2k)),
                "wd_hi": int(sum(abs(float(c["wd"]) - hi_wd) < 1e-9 for c in cfgs_2k)),
                "passes_hi": int(sum(int(c["pass"]) == hi_p for c in cfgs_2k)),
            },
        }

    ddae_all = _pool("ddae_wide_rcg_cfg") + _pool("ddae_wide_bb2_cfg")
    lora_all = _pool("lorace_wide_rcg_cfg") + _pool("lorace_wide_bb2_cfg")
    return {
        "softmax_wd": _edge_float(_pool("selected_sm_wd"), 1e-4, 1.0),
        "mlp_wd": _edge_float(_pool("selected_mlp_wd"), 1e-4, 1.0),
        "lda_shrink": _edge_float(_pool("selected_lda_shrink"), 0.01, 0.6),
        "pca_k": _edge_float(_pool("selected_pca_k"), 4, 48),
        "ddae_wide": {
            "n": len(ddae_all),
            "wd": _edge_float([c["wd"] for c in ddae_all], 1e-3, 0.3),
            "pca_k": _edge_float([c["pca_k"] for c in ddae_all], 16, 128),
            "passes": _edge_float([c["pass"] for c in ddae_all], 8, 64),
        },
        "lorace_wide": {
            "n": len(lora_all),
            "wd": _edge_float([c["wd"] for c in lora_all], 1e-4, 0.3),
            "lr": _edge_float([c["lr"] for c in lora_all], 3e-4, 1e-3),
            "passes": _edge_float([c["pass"] for c in lora_all], 8, 64),
        },
        "c1_rcg_stand": _c1_edges("c1_rcg_stand_cfg"),
        "c1_rcg_fused": _c1_edges("c1_rcg_fused_cfg"),
        "c1_bb2_fused": _c1_edges("c1_bb2_fused_cfg"),
        "c1_cif45k_stand": _c1_edges("c1_cif45k_stand_cfg"),
        "c1_cif45k_fused": _c1_edges("c1_cif45k_fused_cfg"),
        "c1_rand_stand": _c1_edges("c1_rand_stand_cfg"),
        "c1_rand_fused": _c1_edges("c1_rand_fused_cfg"),
        # Review A item 7 fixed: true lr grid is {1e-4, 3e-4} -> 2/8!
        "c1_geninit_rcg": _c1_edges("c1_geninit_rcg_cfg", lo_lr=1e-4, hi_lr=3e-4, lo_p=4, hi_p=32),
    }


def _matched_conf_proto_diff(p_mlp: np.ndarray, p_hyb: np.ndarray, proto_ok: np.ndarray, y_t: np.ndarray) -> dict:
    """Compute decile-matched MLP confidence gain on prototype-misclassified vs prototype-correct photos."""
    idx_n = np.arange(len(y_t))
    conf = p_mlp[idx_n, y_t]
    ok_m = (p_mlp.argmax(1) == y_t).astype(np.float64)
    ok_h = (p_hyb.argmax(1) == y_t).astype(np.float64)
    gain = ok_h - ok_m
    proto_bad = ~proto_ok

    # Error repair rates
    err_m_bad = (ok_m == 0) & proto_bad
    err_m_ok = (ok_m == 0) & proto_ok
    rep_bad = float((ok_h[err_m_bad] == 1).mean()) if err_m_bad.any() else 0.0
    rep_ok = float((ok_h[err_m_ok] == 1).mean()) if err_m_ok.any() else 0.0

    # Decile-matched difference (weighted by min count or proto_bad count across deciles containing both)
    edges = np.quantile(conf, np.linspace(0.0, 1.0, 11))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    w_sum, d_sum = 0.0, 0.0
    for d in range(10):
        in_d = (conf >= edges[d]) & (conf < edges[d + 1])
        m_b = in_d & proto_bad
        m_o = in_d & proto_ok
        nb, no = int(m_b.sum()), int(m_o.sum())
        if nb >= 5 and no >= 5:
            w = float(nb * no / (nb + no))
            w_sum += w
            d_sum += w * float(gain[m_b].mean() - gain[m_o].mean())
    matched_diff = float(d_sum / max(w_sum, 1e-12))
    return {
        "matched_conf_proto_diff": matched_diff,
        "err_repair_proto_wrong": rep_bad,
        "err_repair_proto_right": rep_ok,
    }


def analyze_regime(
    regime: str,
    static_fam: dict,
    same45k_fam: dict,
    eb_kde: dict,
    low_stats: dict,
    uncond_npz: dict,
    r24_uncond: dict,
    r25_gdae: dict,
    max_cos_45k: np.ndarray,
    ann_data: tuple,
    n_seeds: int = 5,
    extract_case_studies: bool = False,
):
    t0 = time.time()
    z = np.load(CACHE_PATH)
    Z_pool = z["Z_tr"].astype(np.float64)
    y_pool = z["y_tr"].astype(np.int64)
    Z_te_all = z["Z_te"].astype(np.float64)
    znorm_all = np.linalg.norm(Z_te_all, axis=1)
    y_te = z["y_te"].astype(np.int64)
    y_oh = np.eye(10, dtype=np.float64)[y_te]
    hc = z["human_counts"].astype(np.float64)
    p_hum = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)
    rt_npz = np.load(RT_CLEAN_PATH)
    mean_z_rt = rt_npz["mean_z_log_rt"].astype(np.float64)
    geom_mean_rt_ms = np.exp(rt_npz["mean_log_rt"].astype(np.float64))

    tag_reg = "500" if regime == "online_500" else "2000"
    seed_records = []
    item_ce_accum: dict[str, list[np.ndarray]] = {}
    resid_accum: dict[str, list[np.ndarray]] = {}
    atyp_vec_accum: dict[str, list[np.ndarray]] = {}
    jsd_vec_accum: dict[str, list[np.ndarray]] = {}
    cov_eq_accum: list[np.ndarray] = []
    cov_eq_hum_accum: list[np.ndarray] = []
    cov_eq_low_accum: list[np.ndarray] = []
    cov_eq_hum_low_accum: list[np.ndarray] = []
    cov_eq_eb100_accum: list[np.ndarray] = []
    cov_eq_kde100_accum: list[np.ndarray] = []
    cov_eq_joint_all_accum: list[np.ndarray] = []
    cov_eq_dae0_accum: list[np.ndarray] = []
    cov_eq_dae25_accum: list[np.ndarray] = []
    cov_eq_vae_cif_accum: list[np.ndarray] = []
    cov_eq_eb_dae_vae_accum: list[np.ndarray] = []
    cov_eq_all_learned_accum: list[np.ndarray] = []
    cov_eq_gdae100_accum: list[np.ndarray] = []
    cov_eq_all_learned_gdae_accum: list[np.ndarray] = []
    cov_eq_same45k_accum: list[np.ndarray] = []
    cov_eq_plus_uncond_accum: list[np.ndarray] = []
    cov_strict_accum: list[np.ndarray] = []
    cov_disagree_accum: list[np.ndarray] = []
    val_idx_ref, test_idx_ref = None, None

    cs_probs_mlp, cs_probs_hyb, cs_probs_proto, cs_probs_c1f = [], [], [], []

    for s in range(n_seeds):
        npz16 = np.load(os.path.join(ROOT, "results", f"r16_scores_{tag_reg}_s{s}.npz"))
        npz18 = np.load(os.path.join(ROOT, "results", f"r18_scores_{tag_reg}_s{s}.npz"))
        npz19 = np.load(os.path.join(ROOT, "results", f"r19_scores_{tag_reg}_s{s}.npz"))
        npz20r = np.load(os.path.join(ROOT, "results", f"r20_rand_scores_{tag_reg}_s{s}.npz"))
        npz20f = np.load(os.path.join(ROOT, "results", f"r20_fused_scores_{tag_reg}_s{s}.npz"))
        npz21c = np.load(os.path.join(ROOT, "results", f"r21_cif45k_scores_{tag_reg}_s{s}.npz"))
        meta16 = json.load(open(os.path.join(ROOT, "results", f"r16_meta_{tag_reg}_s{s}.json")))
        meta18 = json.load(open(os.path.join(ROOT, "results", f"r18_meta_{tag_reg}_s{s}.json")))
        meta19 = json.load(open(os.path.join(ROOT, "results", f"r19_meta_{tag_reg}_s{s}.json")))
        meta20r = json.load(open(os.path.join(ROOT, "results", f"r20_rand_meta_{tag_reg}_s{s}.json")))
        meta20f = json.load(open(os.path.join(ROOT, "results", f"r20_fused_meta_{tag_reg}_s{s}.json")))
        meta21c = json.load(open(os.path.join(ROOT, "results", f"r21_cif45k_meta_{tag_reg}_s{s}.json")))

        val_idx = npz16["val_idx"]
        test_idx = npz16["test_idx"]
        val_idx_ref, test_idx_ref = val_idx, test_idx
        y_t = y_te[test_idx]
        p_hum_te = p_hum[test_idx]
        rt_te = mean_z_rt[test_idx]
        zn_te = znorm_all[test_idx]

        def _get(k: str) -> np.ndarray:
            for d_arr in (npz21c, npz20f, npz20r, npz19, npz18, npz16):
                if k in d_arr.files:
                    return d_arr[k]
            raise KeyError(k)

        models_s: dict[str, dict] = {}
        probs_s: dict[str, np.ndarray] = {}
        weights_s: dict[str, list[float]] = {}

        def _rec(name: str, sc: np.ndarray, add_bias: bool = False):
            m, p_te = _eval_sc(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx, add_class_bias=add_bias)
            models_s[name] = {k: v for k, v in m.items() if not k.startswith("_")}
            probs_s[name] = p_te
            item_ce_accum.setdefault(name, []).append(m["_h_ce_vec"])

        def _rec_lf(name: str, sc: np.ndarray):
            m, p_te = _eval_sc_labelfit(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
            models_s[name] = {k: v for k, v in m.items() if not k.startswith("_")}
            probs_s[name] = p_te
            item_ce_accum.setdefault(name, []).append(m["_h_ce_vec"])

        single_keys = [
            "nn1", "prototype", "gcm_val", "lda_val", "lda_unlab_in1k", "lda_unlab_cifar",
            "ridge_val", "perclass_ae_p64", "pca_subspace_val",
            "softmax_p1_val_wd", "softmax_p64_wd1e4", "softmax_p64_val_wd",
            "mlp_p1_val_wd", "mlp_p64_wd1e4", "mlp_p64_val_wd", "mlp_ens_1", "mlp_ens_2",
            "vae_in1k_p64_elbo", "vae_in1k_p64_recon",
            "ddae_rcg_lin_h", "ddae_rcg_lin_zh", "ddae_rcg_mlp_val",
            "lora_ce_rcg_t0", "lora_ce_rcg_t100",
            "ddae_bb2_lin_h", "ddae_bb2_lin_zh", "ddae_bb2_mlp_val",
            "lora_ce_bb2_t0", "lora_ce_bb2_t100",
            "c1_rcg_val", "c1_rcg_lr3e4", "c1_geninit_rcg_val",
            "ddae_wide_rcg_mlp", "lorace_wide_rcg",
            "c1_bb2_val", "c1_bb2_lr3e4", "c1_geninit_bb2_val",
            "ddae_wide_bb2_mlp", "lorace_wide_bb2",
            "c1_rand_val", "c1_rand_fused", "c1_rand_lr3e4", "c1_rand_lr3e4_fused",
            "c1_rcg_fused", "c1_rcg_lr3e4_fused", "c1_bb2_fused", "c1_bb2_lr3e4_fused",
            "c1_cif45k_val", "c1_cif45k_fused", "c1_cif45k_lr3e4", "c1_cif45k_lr3e4_fused",
        ]
        for ck in single_keys:
            _rec(ck, _get(ck))

        classic_dens = _compute_classic_density_scores(Z_pool, y_pool, Z_te_all, p_hum, val_idx, regime, s)
        for dk, dsc in classic_dens.items():
            _rec(dk, dsc)
        diva_sc, diva_sc_luce = _fit_faithful_diva(Z_pool, y_pool, Z_te_all, p_hum, val_idx, regime, s)
        _rec("diva_cifar_val", diva_sc)
        _rec("diva_cifar_luce", diva_sc_luce)

        sel_val_t = {}
        for dtag, pref in [
            ("exact", "exact"), ("rand_p64", "rand_p64"),
            ("rcg_p64", "rcg_p64"), ("bb2_p64", "bb2_p64"),
            ("diff_cif45k_p64", "diff_cif45k_p64"),
            ("rcg_p1", "rcg_p1"), ("bb2_p1", "bb2_p1"),
        ]:
            sc_by_t = {tv: _get(f"{pref}_t{tv}") for tv in T_CURVE}
            best_tv, best_vce = None, 1e9
            for tv in T_CURVE:
                m_tv, _, _ = _calibrate_and_metrics(sc_by_t[tv], p_hum, mean_z_rt, y_te, val_idx, test_idx)
                if tv in (100, 600):
                    _rec(f"{dtag}_t{tv}", sc_by_t[tv])
                if m_tv["val_human_ce"] < best_vce:
                    best_vce, best_tv = m_tv["val_human_ce"], tv
            sel_val_t[dtag] = int(best_tv)
            _rec(f"{dtag}_val_t", sc_by_t[best_tv])

            true_rowz = np.mean([_true_per_image_zscore(sc_by_t[tv]) for tv in ALL_T_SUBSET], axis=0)
            two_eq = 0.5 * (_val_zscore(sc_by_t[100], val_idx) + _val_zscore(sc_by_t[600], val_idx))
            two_fit, w_two = _fit_nonneg_mix([sc_by_t[100], sc_by_t[600]], p_hum, val_idx)
            vw_fit, w_all = _fit_nonneg_mix([sc_by_t[tv] for tv in ALL_T_SUBSET], p_hum, val_idx)
            _rec(f"{dtag}_true_rowz", true_rowz)
            _rec(f"{dtag}_2sc_eq", two_eq)
            _rec(f"{dtag}_2sc_fit", two_fit)
            _rec(f"{dtag}_vw", vw_fit)
            weights_s[f"{dtag}_all8"] = w_all
            weights_s[f"{dtag}_2sc"] = w_two
            if dtag in ("exact", "rand_p64", "rcg_p64", "bb2_p64", "diff_cif45k_p64"):
                _rec(f"{dtag}_val_t_bias", sc_by_t[best_tv], add_bias=True)
                vw_b, _ = _fit_nonneg_mix([sc_by_t[tv] for tv in ALL_T_SUBSET], p_hum, val_idx, add_class_bias=True)
                _rec(f"{dtag}_vw_bias", vw_b)

        sel_val_m, dae_best_sc = {}, {}
        for mtag in ("dae_in1k_p64", "dae_cif45k_p64"):
            sc_by_m = {mv: _get(f"{mtag}_m{mv}") for mv in MAE_MASKS}
            best_mv, best_vce = None, 1e9
            for mv in MAE_MASKS:
                m_mv, _, _ = _calibrate_and_metrics(sc_by_m[mv], p_hum, mean_z_rt, y_te, val_idx, test_idx)
                _rec(f"{mtag}_m{mv}", sc_by_m[mv])
                if m_mv["val_human_ce"] < best_vce:
                    best_vce, best_mv = m_mv["val_human_ce"], mv
            sel_val_m[mtag] = int(best_mv)
            dae_best_sc[mtag] = sc_by_m[best_mv]
            _rec(f"{mtag}_val_m", sc_by_m[best_mv])
            vw_m, w_m = _fit_nonneg_mix([sc_by_m[mv] for mv in MAE_MASKS], p_hum, val_idx)
            _rec(f"{mtag}_vw", vw_m)
            weights_s[f"{mtag}_all6"] = w_m

        mlp_sc = _get("mlp_p64_val_wd")
        mlp_fw_sc = _get("mlp_p64_wd1e4")
        sm_sc = _get("softmax_p64_val_wd")
        lda_sc = _get("lda_val")

        best_fuse_rcg = (1e9, None, None, None)
        best_fuse_bb2 = (1e9, None, None, None)
        for tv in ALL_T_SUBSET:
            vc, cb, ww = _val_ce_of_mix([mlp_sc, _get(f"rcg_p64_t{tv}")], p_hum, val_idx)
            if vc < best_fuse_rcg[0]:
                best_fuse_rcg = (vc, int(tv), cb, ww)
            vcb, cbb, wwb = _val_ce_of_mix([mlp_sc, _get(f"bb2_p64_t{tv}")], p_hum, val_idx)
            if vcb < best_fuse_bb2[0]:
                best_fuse_bb2 = (vcb, int(tv), cbb, wwb)
        sel_fuse_t = {"rcg_hum": best_fuse_rcg[1], "bb2_hum": best_fuse_bb2[1]}
        _rec("ens_mlp_rcg_valt", best_fuse_rcg[2])
        weights_s["ens_mlp_rcg_valt"] = best_fuse_rcg[3]
        _rec("ens_mlp_bb2_valt", best_fuse_bb2[2])
        weights_s["ens_mlp_bb2_valt"] = best_fuse_bb2[3]

        c1_std = _get("c1_rcg_val")
        c1_fus = _get("c1_rcg_fused")
        ens_specs = {
            "ens_mlp2_seed": [mlp_sc, _get("mlp_ens_2")],
            "ens_mlp3": [mlp_sc, _get("mlp_ens_1"), _get("mlp_ens_2")],
            "ens_lda_mlp": [lda_sc, mlp_sc],
            "ens_all8_discrim": [
                mlp_sc, lda_sc, _get("ddae_wide_rcg_mlp"), _get("ddae_rcg_lin_zh"),
                _get("lorace_wide_rcg"), _get("lora_ce_rcg_t100"), _get("mlp_ens_1"), _get("mlp_ens_2"),
            ],
            "ens_all_nondiff": [
                lda_sc, _get("gcm_val"), _get("nn1"), _get("prototype"),
                sm_sc, mlp_sc, _get("pca_subspace_val"), _get("perclass_ae_p64"),
            ],
            "ens_mlp_qda": [mlp_sc, classic_dens["qda_shrunk_val"]],
            "ens_mlp_diag_gauss": [mlp_sc, classic_dens["diag_gauss"]],
            "ens_mlp_knn_dens": [mlp_sc, classic_dens["knn_dens_val"]],
            "ens_mlp_diva": [mlp_sc, diva_sc],
            "ens_mlp_diva_luce": [mlp_sc, diva_sc_luce],
            "ens_mlp_exact8": [mlp_sc] + [_get(f"exact_t{tv}") for tv in ALL_T_SUBSET],
            "ens_mlp_ae": [mlp_sc, _get("perclass_ae_p64")],
            "ens_mlp_gcm": [mlp_sc, _get("gcm_val")],
            "ens_mlp_rand100": [mlp_sc, _get("rand_p64_t100")],
            "ens_mlp_rcg600": [mlp_sc, _get("rcg_p64_t600")],
            "ens_mlp_rcg100": [mlp_sc, _get("rcg_p64_t100")],
            "ens_mlp_rcg2": [mlp_sc, _get("rcg_p64_t100"), _get("rcg_p64_t600")],
            "ens_mlp_rcg_all8": [mlp_sc] + [_get(f"rcg_p64_t{tv}") for tv in ALL_T_SUBSET],
            "ens_lda_mlp_rcg100": [lda_sc, mlp_sc, _get("rcg_p64_t100")],
            "ens_mlp_ddae_wide_rcg": [mlp_sc, _get("ddae_wide_rcg_mlp")],
            "ens_mlp_lorace_wide_rcg": [mlp_sc, _get("lorace_wide_rcg")],
            "ens_mlp_ddae_wide_bb2": [mlp_sc, _get("ddae_wide_bb2_mlp")],
            "ens_mlp_lorace_wide_bb2": [mlp_sc, _get("lorace_wide_bb2")],
            "ens_mlp_c1_rcg_stand": [mlp_sc, c1_std],
            "ens_mlp_c1_rcg_fused": [mlp_sc, c1_fus],
            "ens_mlp_c1_rcg_lr3e4": [mlp_sc, _get("c1_rcg_lr3e4")],
            "ens_mlp_c1_geninit_rcg": [mlp_sc, _get("c1_geninit_rcg_val")],
            "ens_mlp_c1_bb2_stand": [mlp_sc, _get("c1_bb2_val")],
            "ens_mlp_c1_bb2_fused": [mlp_sc, _get("c1_bb2_fused")],
            "ens_mlp_c1_bb2_lr3e4": [mlp_sc, _get("c1_bb2_lr3e4")],
            "ens_mlp_c1_geninit_bb2": [mlp_sc, _get("c1_geninit_bb2_val")],
            "ens_mlp_c1_cif45k_stand": [mlp_sc, _get("c1_cif45k_val")],
            "ens_mlp_c1_cif45k_fused": [mlp_sc, _get("c1_cif45k_fused")],
            "ens_mlp_c1_cif45k_lr3e4": [mlp_sc, _get("c1_cif45k_lr3e4")],
            "ens_mlp_c1_rand_stand": [mlp_sc, _get("c1_rand_val")],
            "ens_mlp_c1_rand_fused": [mlp_sc, _get("c1_rand_fused")],
            "ens_mlp_c1_rand_lr3e4": [mlp_sc, _get("c1_rand_lr3e4")],
            "ens3_c1s_rcg100": [mlp_sc, c1_std, _get("rcg_p64_t100")],
            "ens3_c1s_geninit": [mlp_sc, c1_std, _get("c1_geninit_rcg_val")],
            "ens3_c1s_lda": [mlp_sc, c1_std, lda_sc],
            "ens3_c1s_bb2": [mlp_sc, c1_std, _get("bb2_p64_t100")],
            "ens3_c1s_ddae": [mlp_sc, c1_std, _get("ddae_wide_rcg_mlp")],
            "ens3_c1s_lorace": [mlp_sc, c1_std, _get("lorace_wide_rcg")],
            "ens3_c1s_mlp2": [mlp_sc, c1_std, _get("mlp_ens_2")],
            "ens3_c1s_sm": [mlp_sc, c1_std, sm_sc],
            "ens3_c1s_c1rand": [mlp_sc, c1_std, _get("c1_rand_fused")],
            "ens3_c1f_rcg100": [mlp_sc, c1_fus, _get("rcg_p64_t100")],
            "ens3_c1f_geninit": [mlp_sc, c1_fus, _get("c1_geninit_rcg_val")],
            "ens3_c1f_lda": [mlp_sc, c1_fus, lda_sc],
            "ens3_c1f_ddae": [mlp_sc, c1_fus, _get("ddae_wide_rcg_mlp")],
            "ens3_c1f_mlp2": [mlp_sc, c1_fus, _get("mlp_ens_2")],
            "ens3_c1f_c1rand": [mlp_sc, c1_fus, _get("c1_rand_fused")],
            "ens3_c1f_c1cif45k": [mlp_sc, c1_fus, _get("c1_cif45k_fused")],
            "ens_mlp_bb2_100": [mlp_sc, _get("bb2_p64_t100")],
            "ens_mlp_diff_cif45k_100": [mlp_sc, _get("diff_cif45k_p64_t100")],
            "ens_mlp_dae_in1k_m25": [mlp_sc, _get("dae_in1k_p64_m25")],
            "ens_mlp_dae_in1k_best": [mlp_sc, dae_best_sc["dae_in1k_p64"]],
            "ens_mlp_dae_cif45k_m25": [mlp_sc, _get("dae_cif45k_p64_m25")],
            "ens_mlp_dae_cif45k_best": [mlp_sc, dae_best_sc["dae_cif45k_p64"]],
            "ens_mlp_vae_in1k_elbo": [mlp_sc, _get("vae_in1k_p64_elbo")],
            "ens_mlp_bb2_all8": [mlp_sc] + [_get(f"bb2_p64_t{tv}") for tv in ALL_T_SUBSET],
            "ens_mlp_diff_cif45k_all8": [mlp_sc] + [_get(f"diff_cif45k_p64_t{tv}") for tv in ALL_T_SUBSET],
            "ens_mlp_dae_in1k_all6": [mlp_sc] + [_get(f"dae_in1k_p64_m{mv}") for mv in MAE_MASKS],
            "ens_mlp_dae_cif45k_all6": [mlp_sc] + [_get(f"dae_cif45k_p64_m{mv}") for mv in MAE_MASKS],
        }
        for ek, slist in ens_specs.items():
            comb, w_e = _fit_nonneg_mix(slist, p_hum, val_idx)
            _rec(ek, comb)
            weights_s[ek] = w_e

        if extract_case_studies:
            cs_probs_mlp.append(probs_s["mlp_p64_val_wd"])
            cs_probs_hyb.append(probs_s["ens_mlp_rcg_valt"])
            cs_probs_proto.append(probs_s["prototype"])
            cs_probs_c1f.append(probs_s["ens_mlp_c1_rcg_fused"])

        # Zero-Human-Data Pipeline
        best_zh_rcg = (1e9, None, None, None)
        for tv in ALL_T_SUBSET:
            vc, cb, ww = _val_ce_of_mix([mlp_fw_sc, _get(f"rcg_p64_t{tv}")], y_oh, val_idx)
            if vc < best_zh_rcg[0]:
                best_zh_rcg = (vc, int(tv), cb, ww)
        sel_fuse_t["rcg_zero_human"] = best_zh_rcg[1]
        _rec_lf("zh_mlp_rcg_valt", best_zh_rcg[2])
        weights_s["zh_mlp_rcg_valt"] = best_zh_rcg[3]

        zh_specs = {
            "zh_mlp": [mlp_fw_sc],
            "zh_mlp_rcg100": [mlp_fw_sc, _get("rcg_p64_t100")],
            "zh_mlp_bb2_100": [mlp_fw_sc, _get("bb2_p64_t100")],
            "zh_mlp_c1_rcg_stand": [mlp_fw_sc, _get("c1_rcg_lbl")],
            "zh_mlp_c1_rcg_fused": [mlp_fw_sc, _get("c1_rcg_fused_lbl")],
            "zh_mlp_c1_cif45k_fused": [mlp_fw_sc, _get("c1_cif45k_fused_lbl")],
            "zh_mlp_c1_rand_fused": [mlp_fw_sc, _get("c1_rand_fused_lbl")],
            "zh_mlp_c1_geninit_rcg": [mlp_fw_sc, _get("c1_geninit_rcg_lbl")],
            "zh_mlp_lorace_wide": [mlp_fw_sc, _get("lorace_wide_rcg_lbl")],
            "zh_mlp_ddae_wide": [mlp_fw_sc, _get("ddae_wide_rcg_lbl")],
            "lf_mlp": [mlp_sc],
            "lf_mlp_rcg100": [mlp_sc, _get("rcg_p64_t100")],
            "lf_mlp_lorace_wide": [mlp_sc, _get("lorace_wide_rcg_lbl")],
        }
        for zhk, slist in zh_specs.items():
            if len(slist) == 1:
                _rec_lf(zhk, slist[0])
            else:
                comb_zh, w_zh = _fit_nonneg_mix_targets(slist, y_oh, val_idx)
                _rec_lf(zhk, comb_zh)
                weights_s[zhk] = w_zh

        nonmodal_ctrl_s = {
            "rcg100": _fit_nonmodal_only_test(mlp_sc, _get("rcg_p64_t100"), p_hum, y_te, val_idx, test_idx),
            "c1_rcg_fused": _fit_nonmodal_only_test(mlp_sc, c1_fus, p_hum, y_te, val_idx, test_idx),
        }

        # Prototype-Misclassified Trade-Off (expanded with LDA, 2nd MLP, QDA, kNN, AE, DIVA, 3-wt!) + Matched Confidence
        proto_ok = (probs_s["prototype"].argmax(1) == y_t)
        proto_bad = ~proto_ok
        tradeoff_s = {"proto_wrong_n": int(proto_bad.sum()), "proto_right_n": int(proto_ok.sum())}
        for mk in (
            "mlp_p64_val_wd", "ens_all8_discrim", "ens_lda_mlp", "ens_mlp2_seed",
            "ens_mlp_qda", "ens_mlp_knn_dens", "ens_mlp_ae", "ens_mlp_diva",
            "ddae_wide_rcg_mlp", "lorace_wide_rcg",
            "c1_rcg_fused", "c1_cif45k_fused", "c1_rand_fused",
            "rcg_p64_t100", "bb2_p64_t100", "vae_in1k_p64_elbo", "dae_in1k_p64_m25", "rand_p64_t100",
            "ens_mlp_rcg100", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_cif45k_fused", "ens_mlp_c1_rand_fused",
            "ens_mlp_ddae_wide_rcg", "ens_mlp_lorace_wide_rcg", "ens_mlp_bb2_100", "ens_mlp_vae_in1k_elbo",
            "ens3_c1f_rcg100",
        ):
            ok = (probs_s[mk].argmax(1) == y_t)
            tradeoff_s[mk] = {
                "overall_acc": float(ok.mean()),
                "proto_wrong_acc": float(ok[proto_bad].mean()),
                "proto_right_acc": float(ok[proto_ok].mean()),
            }

        uncond_cif45k_te = -uncond_npz["uncond_diff_cif45k_t100"][test_idx].astype(np.float64)
        idx_n = np.arange(len(y_t))
        hum_modal_acc_bad = float((p_hum_te[proto_bad].argmax(1) == y_t[proto_bad]).mean())
        auc_mlp_conf = _roc_auc(proto_bad, -probs_s["mlp_p64_val_wd"][idx_n, y_t])
        auc_fam = _roc_auc(proto_bad, uncond_cif45k_te)
        mc_rcg = _matched_conf_proto_diff(probs_s["mlp_p64_val_wd"], probs_s["ens_mlp_rcg100"], proto_ok, y_t)
        mc_c1 = _matched_conf_proto_diff(probs_s["mlp_p64_val_wd"], probs_s["ens_mlp_c1_rcg_fused"], proto_ok, y_t)
        proto_audit_s = {
            "human_modal_acc_proto_wrong": hum_modal_acc_bad,
            "auc_low_mlp_conf": auc_mlp_conf,
            "auc_uncond_fam": auc_fam,
            "rcg_matched_conf_diff": mc_rcg["matched_conf_proto_diff"],
            "rcg_err_repair_pw": mc_rcg["err_repair_proto_wrong"],
            "rcg_err_repair_pr": mc_rcg["err_repair_proto_right"],
            "c1_matched_conf_diff": mc_c1["matched_conf_proto_diff"],
        }

        def _center_std(arr):
            x = arr[test_idx].astype(np.float64)
            x = x - x.mean(axis=1, keepdims=True)
            return x / (float(x.std()) + 1e-8)

        base_names = ["prototype", "lda_val", "softmax_p64_val_wd", "mlp_p64_val_wd", "perclass_ae_p64"]
        X_b = np.column_stack([_center_std(_get(bn)).reshape(-1) for bn in base_names])
        X_b = np.column_stack([np.ones(len(X_b)), X_b])
        logit_uv_s = {}
        for tk, arr in [
            ("exact_t100", _get("exact_t100")),
            ("rand_t100", _get("rand_p64_t100")),
            ("rcg_t600", _get("rcg_p64_t600")),
            ("ddae_wide_rcg", _get("ddae_wide_rcg_mlp")),
            ("lorace_wide_rcg", _get("lorace_wide_rcg")),
            ("c1_rand_fused", _get("c1_rand_fused")),
            ("c1_cif45k_fused", _get("c1_cif45k_fused")),
            ("c1_rcg_fused", c1_fus),
            ("c1_geninit_rcg", _get("c1_geninit_rcg_val")),
            ("vae_in1k_elbo", _get("vae_in1k_p64_elbo")),
            ("dae_in1k_val_m", dae_best_sc["dae_in1k_p64"]),
            ("dae_in1k_m25", _get("dae_in1k_p64_m25")),
            ("bb2_t100", _get("bb2_p64_t100")),
            ("rcg_t100", _get("rcg_p64_t100")),
            ("diff_cif45k_t100", _get("diff_cif45k_p64_t100")),
            ("dae_cif45k_val_m", dae_best_sc["dae_cif45k_p64"]),
            ("dae_cif45k_m25", _get("dae_cif45k_p64_m25")),
        ]:
            yv = _center_std(arr).reshape(-1)
            beta, _, _, _ = np.linalg.lstsq(X_b, yv, rcond=None)
            res = yv - X_b @ beta
            logit_uv_s[tk] = float(np.var(res) / (np.var(yv) + 1e-12))
            resid_accum.setdefault(tk, []).append(res.astype(np.float32))

        p_m1 = probs_s["mlp_p64_val_wd"]
        p_m2 = probs_s["mlp_ens_2"]
        p_lda = probs_s["lda_val"]
        p_sm = probs_s["softmax_p64_val_wd"]
        e_m1 = -np.sum(p_m1 * np.log(np.clip(p_m1, 1e-12, 1.0)), axis=1)
        e_m2 = -np.sum(p_m2 * np.log(np.clip(p_m2, 1e-12, 1.0)), axis=1)
        e_lda = -np.sum(p_lda * np.log(np.clip(p_lda, 1e-12, 1.0)), axis=1)
        e_sm = -np.sum(p_sm * np.log(np.clip(p_sm, 1e-12, 1.0)), axis=1)
        c_m1 = p_m1.max(axis=1)
        pred_m1 = p_m1.argmax(axis=1)
        corr_m1 = (pred_m1 == y_t).astype(np.float64)
        hum_ent = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
        hum_ptrue = p_hum_te[idx_n, y_t]
        cls_dum = np.eye(10, dtype=np.float64)[y_t][:, :-1]

        cov_dis_rank = np.column_stack([rankdata(e_m1), rankdata(c_m1), corr_m1, cls_dum])
        cov_disagree_accum.append(cov_dis_rank)

        disagree_s = {}
        for dm in (
            "rcg_p64_t100", "rcg_p64_vw", "bb2_p64_t100", "vae_in1k_p64_elbo",
            "c1_geninit_rcg_val", "c1_rcg_fused", "c1_cif45k_fused", "c1_rand_fused",
            "mlp_ens_2", "lorace_wide_rcg", "ddae_wide_rcg_mlp", "lda_val", "rand_p64_t100",
        ):
            pm = probs_s[dm]
            jsd = _jsd_rows(p_m1, pm)
            jsd_vec_accum.setdefault(dm, []).append(jsd)
            disagree_s[dm] = {
                "disagree_rate": float((pm.argmax(1) != pred_m1).mean()),
                "jsd_partial_rho_ent": float(_partial_spearman(jsd, hum_ent, cov_dis_rank)),
                "jsd_partial_rho_zrt": float(_partial_spearman(jsd, rt_te, cov_dis_rank)),
            }

        # RT Atypicality + Exact EB Denoiser, Matched KDE, & Learned Non-Diffusion Controls on IDENTICAL 45k!
        # Note: ||z||_2 is constant across L2-normalized MoCo embeddings (15.9687 +/- 6e-7), so dropped from cov_eq.
        cov_eq = np.column_stack([
            rankdata(_p_margin(p_m1)), rankdata(e_m1), corr_m1,
            rankdata(_p_margin(p_m2)), rankdata(e_m2), rankdata(e_lda), rankdata(e_sm),
            cls_dum,
        ])
        cov_eq_hum = np.column_stack([cov_eq, rankdata(hum_ent), rankdata(hum_ptrue)])
        low_cols = np.column_stack([
            rankdata(low_stats[k][test_idx])
            for k in ("zlib_size", "luminance", "rms_contrast", "grad_energy", "colorfulness")
        ])
        cov_eq_low = np.column_stack([cov_eq, low_cols])
        cov_eq_hum_low = np.column_stack([cov_eq_hum, low_cols])

        nn1_45k_te = same45k_fam["nn1_cif45k"][test_idx]
        nn10_45k_te = same45k_fam["nn10_cif45k"][test_idx]
        gauss_45k_te = same45k_fam["gauss_uncond_45k"][test_idx]
        eb100_te = eb_kde["exact_eb_t100_atyp"][test_idx]
        eb200_te = eb_kde["exact_eb_t200_atyp"][test_idx]
        kde100_te = eb_kde["kde_matched_t100_atyp"][test_idx]
        kde_val_te = eb_kde["kde_val_best_atyp"][test_idx]

        # Round 24 learned non-diffusion same-45k controls + 3-checkpoint & t-sweep scores (negated so higher = more atypical)
        dae45_m0_te = -r24_uncond["uncond_dae_cif45k_m0"][test_idx].astype(np.float64)
        dae45_m15_te = -r24_uncond["uncond_dae_cif45k_m15"][test_idx].astype(np.float64)
        dae45_m25_te = -r24_uncond["uncond_dae_cif45k_m25"][test_idx].astype(np.float64)
        dae45_m40_te = -r24_uncond["uncond_dae_cif45k_m40"][test_idx].astype(np.float64)
        vae45_elbo_te = -r24_uncond["uncond_vae_cif45k_elbo"][test_idx].astype(np.float64)
        vae45_rec_te = -r24_uncond["uncond_vae_cif45k_recon"][test_idx].astype(np.float64)
        gdae100_te = -r25_gdae["uncond_gdae_cif45k_t100"][test_idx].astype(np.float64)
        gdae_clean_te = -r25_gdae["uncond_gdae_cif45k_clean"][test_idx].astype(np.float64)
        vae_in1k_elbo_te = -r24_uncond["uncond_vae_in1k_elbo"][test_idx].astype(np.float64) if "uncond_vae_in1k_elbo" in r24_uncond else np.zeros(len(test_idx))
        dae_in1k_m25_te = -r24_uncond["uncond_dae_in1k_m25"][test_idx].astype(np.float64) if "uncond_dae_in1k_m25" in r24_uncond else np.zeros(len(test_idx))
        diff_s1_t = {tv: -r24_uncond[f"uncond_diff_cif45k_s1_t{tv}"][test_idx].astype(np.float64) for tv in (25, 50, 100, 200, 400, 600)}
        diff_s2_t = {tv: -r24_uncond[f"uncond_diff_cif45k_s2_t{tv}"][test_idx].astype(np.float64) for tv in (50, 100, 200, 400)}
        diff_s3_t = {tv: -r24_uncond[f"uncond_diff_cif45k_s3_t{tv}"][test_idx].astype(np.float64) for tv in (50, 100, 200, 400)}
        diff_3seed_t100_te = (diff_s1_t[100] + diff_s2_t[100] + diff_s3_t[100]) / 3.0
        bb2_uncond_t = {tv: -r24_uncond[f"uncond_bb2_t{tv}"][test_idx].astype(np.float64) for tv in (50, 100, 200, 400)}

        cov_eq_same45k = np.column_stack([cov_eq, rankdata(nn1_45k_te), rankdata(nn10_45k_te), rankdata(gauss_45k_te)])
        cov_eq_same45k_hum = np.column_stack([cov_eq_hum, rankdata(nn1_45k_te), rankdata(nn10_45k_te), rankdata(gauss_45k_te)])
        cov_eq_plus_eb100 = np.column_stack([cov_eq, rankdata(eb100_te)])
        cov_eq_plus_eb200 = np.column_stack([cov_eq, rankdata(eb200_te)])
        cov_eq_plus_kde100 = np.column_stack([cov_eq, rankdata(kde100_te)])
        cov_eq_plus_eb100_hum = np.column_stack([cov_eq_hum, rankdata(eb100_te)])
        cov_eq_joint_all = np.column_stack([cov_eq_hum_low, rankdata(eb100_te)])
        cov_eq_plus_dae0 = np.column_stack([cov_eq, rankdata(dae45_m0_te)])
        cov_eq_plus_dae25 = np.column_stack([cov_eq, rankdata(dae45_m25_te)])
        cov_eq_plus_vae_cif = np.column_stack([cov_eq, rankdata(vae45_elbo_te)])
        cov_eq_plus_eb_dae_vae = np.column_stack([cov_eq, rankdata(eb100_te), rankdata(dae45_m25_te), rankdata(vae45_elbo_te)])
        cov_eq_plus_all_learned = np.column_stack([
            cov_eq, rankdata(eb100_te),
            rankdata(dae45_m0_te), rankdata(dae45_m15_te), rankdata(dae45_m25_te), rankdata(dae45_m40_te),
            rankdata(vae45_elbo_te), rankdata(vae45_rec_te),
        ])
        cov_eq_plus_gdae100 = np.column_stack([cov_eq, rankdata(gdae100_te)])
        cov_eq_plus_all_learned_gdae = np.column_stack([cov_eq_plus_all_learned, rankdata(gdae100_te), rankdata(gdae_clean_te)])
        cov_eq_plus_uncond_cif45k = np.column_stack([cov_eq, rankdata(uncond_cif45k_te)])

        cov_strict = np.column_stack([
            cov_eq,
            rankdata(_raw_max(_get("prototype")[test_idx])),
            rankdata(_raw_max(_get("gcm_val")[test_idx])),
        ])
        cov_base_m1 = np.column_stack([rankdata(_p_margin(p_m1)), rankdata(e_m1), corr_m1, cls_dum])
        cov_eq_accum.append(cov_eq)
        cov_eq_hum_accum.append(cov_eq_hum)
        cov_eq_low_accum.append(cov_eq_low)
        cov_eq_hum_low_accum.append(cov_eq_hum_low)
        cov_eq_eb100_accum.append(cov_eq_plus_eb100)
        cov_eq_kde100_accum.append(cov_eq_plus_kde100)
        cov_eq_joint_all_accum.append(cov_eq_joint_all)
        cov_eq_dae0_accum.append(cov_eq_plus_dae0)
        cov_eq_dae25_accum.append(cov_eq_plus_dae25)
        cov_eq_vae_cif_accum.append(cov_eq_plus_vae_cif)
        cov_eq_eb_dae_vae_accum.append(cov_eq_plus_eb_dae_vae)
        cov_eq_all_learned_accum.append(cov_eq_plus_all_learned)
        cov_eq_gdae100_accum.append(cov_eq_plus_gdae100)
        cov_eq_all_learned_gdae_accum.append(cov_eq_plus_all_learned_gdae)
        cov_eq_same45k_accum.append(cov_eq_same45k)
        cov_eq_plus_uncond_accum.append(cov_eq_plus_uncond_cif45k)
        cov_strict_accum.append(cov_strict)

        nn1_cif5k_te = static_fam["nn1_cif5k"][test_idx]
        gauss_un_5k_te = static_fam["gauss_uncond_5k"][test_idx]
        gauss_pc_5k_te = static_fam["gauss_perclass_5k"][test_idx]
        nn1_in1k_te = static_fam["nn1_in1k50k"][test_idx] if static_fam["nn1_in1k50k"] is not None else np.zeros(len(test_idx))
        gauss_un_seed_te, gauss_pc_seed_te = _compute_seed_perclass_gauss(Z_pool, y_pool, Z_te_all[test_idx], regime, s)

        uncond_rcg_te = -uncond_npz["uncond_rcg_t100"][test_idx].astype(np.float64)
        uncond_bb2_te = -uncond_npz["uncond_bb2_t100"][test_idx].astype(np.float64)
        uncond_rand_te = -uncond_npz["uncond_rand_t100"][test_idx].astype(np.float64)

        cov_eq_plus_nn1 = np.column_stack([cov_eq, rankdata(nn1_cif5k_te)])
        cov_eq_plus_cif45k = np.column_stack([cov_eq, rankdata(-_raw_max(_get("diff_cif45k_p64_t100")[test_idx]))])
        cov_eq_plus_uncond_rcg = np.column_stack([cov_eq, rankdata(uncond_rcg_te)])

        sc_rcg100 = _get("rcg_p64_t100")[test_idx].astype(np.float64)
        sc_bb2100 = _get("bb2_p64_t100")[test_idx].astype(np.float64)
        sc_cif45k = _get("diff_cif45k_p64_t100")[test_idx].astype(np.float64)
        sc_vae = _get("vae_in1k_p64_elbo")[test_idx].astype(np.float64)
        sc_c1f = _get("c1_rcg_fused")[test_idx].astype(np.float64)
        sc_c1lr = _get("c1_rcg_lr3e4")[test_idx].astype(np.float64)
        sc_c1c45 = _get("c1_cif45k_fused")[test_idx].astype(np.float64)
        sc_c1r = _get("c1_rand_fused")[test_idx].astype(np.float64)
        sc_rand = _get("rand_p64_t100")[test_idx].astype(np.float64)
        sc_ex100 = _get("exact_t100")[test_idx].astype(np.float64)
        sc_ex400 = _get("exact_t400")[test_idx].astype(np.float64)
        sc_ae = _get("perclass_ae_p64")[test_idx].astype(np.float64)
        sc_gcm = _get("gcm_val")[test_idx].astype(np.float64)
        sc_proto = _get("prototype")[test_idx].astype(np.float64)

        atyp_cands = {
            "eq_diff_cif45k_atyp": (-_raw_max(sc_cif45k), cov_eq),
            "eq_uncond_cif45k_atyp": (uncond_cif45k_te, cov_eq),
            "eq_exact_eb_t100_atyp": (eb100_te, cov_eq),
            "eq_exact_eb_t200_atyp": (eb200_te, cov_eq),
            "eq_kde_matched_t100_atyp": (kde100_te, cov_eq),
            "eq_kde_val_best_atyp": (kde_val_te, cov_eq),
            "eq_uncond_cif45k_given_eb100": (uncond_cif45k_te, cov_eq_plus_eb100),
            "eq_uncond_cif45k_given_eb200": (uncond_cif45k_te, cov_eq_plus_eb200),
            "eq_uncond_cif45k_given_kde100": (uncond_cif45k_te, cov_eq_plus_kde100),
            "eq_uncond_cif45k_given_eb100_hum": (uncond_cif45k_te, cov_eq_plus_eb100_hum),
            "eq_uncond_cif45k_joint_all": (uncond_cif45k_te, cov_eq_joint_all),
            "eq_eb100_given_uncond_cif45k": (eb100_te, cov_eq_plus_uncond_cif45k),
            "eq_kde100_given_uncond_cif45k": (kde100_te, cov_eq_plus_uncond_cif45k),
            "eq_dae45_m0_atyp": (dae45_m0_te, cov_eq),
            "eq_dae45_m15_atyp": (dae45_m15_te, cov_eq),
            "eq_dae45_m25_atyp": (dae45_m25_te, cov_eq),
            "eq_dae45_m40_atyp": (dae45_m40_te, cov_eq),
            "eq_vae45_elbo_atyp": (vae45_elbo_te, cov_eq),
            "eq_vae45_rec_atyp": (vae45_rec_te, cov_eq),
            "eq_uncond_vae_in1k_atyp": (vae_in1k_elbo_te, cov_eq),
            "eq_uncond_dae_in1k_m25_atyp": (dae_in1k_m25_te, cov_eq),
            "eq_uncond_cif45k_given_dae0": (uncond_cif45k_te, cov_eq_plus_dae0),
            "eq_dae0_given_uncond_cif45k": (dae45_m0_te, cov_eq_plus_uncond_cif45k),
            "eq_uncond_cif45k_given_dae25": (uncond_cif45k_te, cov_eq_plus_dae25),
            "eq_dae25_given_uncond_cif45k": (dae45_m25_te, cov_eq_plus_uncond_cif45k),
            "eq_uncond_cif45k_given_vae45": (uncond_cif45k_te, cov_eq_plus_vae_cif),
            "eq_vae45_given_uncond_cif45k": (vae45_elbo_te, cov_eq_plus_uncond_cif45k),
            "eq_uncond_cif45k_given_eb_dae_vae": (uncond_cif45k_te, cov_eq_plus_eb_dae_vae),
            "eq_uncond_cif45k_given_all_learned": (uncond_cif45k_te, cov_eq_plus_all_learned),
            "eq_gdae100_atyp": (gdae100_te, cov_eq),
            "eq_gdae_clean_atyp": (gdae_clean_te, cov_eq),
            "eq_uncond_cif45k_given_gdae100": (uncond_cif45k_te, cov_eq_plus_gdae100),
            "eq_gdae100_given_uncond_cif45k": (gdae100_te, cov_eq_plus_uncond_cif45k),
            "eq_uncond_cif45k_given_all_learned_gdae": (uncond_cif45k_te, cov_eq_plus_all_learned_gdae),
            "eq_diff_s1_t25": (diff_s1_t[25], cov_eq),
            "eq_diff_s1_t50": (diff_s1_t[50], cov_eq),
            "eq_diff_s1_t100": (diff_s1_t[100], cov_eq),
            "eq_diff_s1_t200": (diff_s1_t[200], cov_eq),
            "eq_diff_s1_t400": (diff_s1_t[400], cov_eq),
            "eq_diff_s1_t600": (diff_s1_t[600], cov_eq),
            "eq_diff_s2_t50": (diff_s2_t[50], cov_eq),
            "eq_diff_s2_t100": (diff_s2_t[100], cov_eq),
            "eq_diff_s2_t200": (diff_s2_t[200], cov_eq),
            "eq_diff_s2_t400": (diff_s2_t[400], cov_eq),
            "eq_diff_s3_t50": (diff_s3_t[50], cov_eq),
            "eq_diff_s3_t100": (diff_s3_t[100], cov_eq),
            "eq_diff_s3_t200": (diff_s3_t[200], cov_eq),
            "eq_diff_s3_t400": (diff_s3_t[400], cov_eq),
            "eq_diff_3seed_mean_t100": (diff_3seed_t100_te, cov_eq),
            "eq_uncond_bb2_t50": (bb2_uncond_t[50], cov_eq),
            "eq_uncond_bb2_t100_r24": (bb2_uncond_t[100], cov_eq),
            "eq_uncond_bb2_t200": (bb2_uncond_t[200], cov_eq),
            "eq_uncond_bb2_t400": (bb2_uncond_t[400], cov_eq),
            "eq_nn1_cif45k_atyp": (nn1_45k_te, cov_eq),
            "eq_nn10_cif45k_atyp": (nn10_45k_te, cov_eq),
            "eq_gauss_uncond_45k_atyp": (gauss_45k_te, cov_eq),
            "eq_nn1_cif5k_atyp": (nn1_cif5k_te, cov_eq),
            "eq_gauss_uncond_5k_atyp": (gauss_un_5k_te, cov_eq),
            "eq_gauss_perclass_5k_atyp": (gauss_pc_5k_te, cov_eq),
            "eq_gauss_uncond_seed_atyp": (gauss_un_seed_te, cov_eq),
            "eq_gauss_perclass_seed_atyp": (gauss_pc_seed_te, cov_eq),
            "eq_ae_atyp": (-_raw_max(sc_ae), cov_eq),
            "eq_vae_elbo_atyp": (-_raw_max(sc_vae), cov_eq),
            "eq_rcg100_atyp": (-_raw_max(sc_rcg100), cov_eq),
            "eq_bb2_atyp": (-_raw_max(sc_bb2100), cov_eq),
            "eq_exact400_atyp": (-_raw_max(sc_ex400), cov_eq),
            "eq_exact100_atyp": (-_raw_max(sc_ex100), cov_eq),
            "eq_gcm_atyp": (-_raw_max(sc_gcm), cov_eq),
            "eq_proto_atyp": (-_raw_max(sc_proto), cov_eq),
            "eq_rand100_atyp": (-_raw_max(sc_rand), cov_eq),
            "eq_c1_fused_atyp": (-_raw_max(sc_c1f), cov_eq),
            "eq_c1_lr3e4_atyp": (-_raw_max(sc_c1lr), cov_eq),
            "eq_c1_cif45k_atyp": (-_raw_max(sc_c1c45), cov_eq),
            "eq_c1_rand_atyp": (-_raw_max(sc_c1r), cov_eq),
            "eq_uncond_rcg_atyp": (uncond_rcg_te, cov_eq),
            "eq_uncond_bb2_atyp": (uncond_bb2_te, cov_eq),
            "eq_uncond_rand_atyp": (uncond_rand_te, cov_eq),
            "eq_rcg100_lse_atyp": (-logsumexp(sc_rcg100, axis=1), cov_eq),
            "eq_rcg100_mean_atyp": (-sc_rcg100.mean(axis=1), cov_eq),
            "eq_nn1_in1k50k_atyp": (nn1_in1k_te, cov_eq),
            "eq_rcg100_given_nn1": (-_raw_max(sc_rcg100), cov_eq_plus_nn1),
            "eq_rcg100_given_cif45k": (-_raw_max(sc_rcg100), cov_eq_plus_cif45k),
            "eq_rcg100_given_uncond_rcg": (-_raw_max(sc_rcg100), cov_eq_plus_uncond_rcg),
            "eq_uncond_cif45k_hum": (uncond_cif45k_te, cov_eq_hum),
            "eq_uncond_cif45k_low": (uncond_cif45k_te, cov_eq_low),
            "eq_uncond_cif45k_hum_low": (uncond_cif45k_te, cov_eq_hum_low),
            "eq_uncond_cif45k_given_same45k": (uncond_cif45k_te, cov_eq_same45k),
            "eq_uncond_cif45k_given_same45k_hum": (uncond_cif45k_te, cov_eq_same45k_hum),
            "eq_nn1_45k_given_uncond_cif45k": (nn1_45k_te, cov_eq_plus_uncond_cif45k),
            "eq_rcg100_marg": (-_raw_margin(sc_rcg100), cov_eq),
            "eq_c1_fused_marg": (-_raw_margin(sc_c1f), cov_eq),
            "eq_c1_cif45k_marg": (-_raw_margin(sc_c1c45), cov_eq),
            "eq_lorace_w_marg": (-_p_margin(probs_s["lorace_wide_rcg"]), cov_eq),
            "eq_ddae_w_marg": (-_p_margin(probs_s["ddae_wide_rcg_mlp"]), cov_eq),
            "base_mlp2_marg": (-_p_margin(p_m2), cov_base_m1),
            "base_rcg100_marg": (-_raw_margin(sc_rcg100), cov_base_m1),
            "base_c1_fused_marg": (-_raw_margin(sc_c1f), cov_base_m1),
            "strict_uncond_rcg_atyp": (uncond_rcg_te, cov_strict),
            "strict_rcg100_atyp": (-_raw_max(sc_rcg100), cov_strict),
            "strict_c1_fused_atyp": (-_raw_max(sc_c1f), cov_strict),
            "strict_c1_cif45k_atyp": (-_raw_max(sc_c1c45), cov_strict),
        }

        h_even = (np.arange(len(test_idx)) % 2 == 0)
        h_odd = ~h_even
        atyp_s = {}
        for ak, (vec, cmat) in atyp_cands.items():
            atyp_vec_accum.setdefault(ak, []).append(vec)
            atyp_s[ak] = {
                "zrt_rho": float(_partial_spearman(vec, rt_te, cmat)),
                "ent_rho": float(_partial_spearman(vec, hum_ent, cmat)),
                "zrt_even": float(_partial_spearman(vec[h_even], rt_te[h_even], cmat[h_even])),
                "zrt_odd": float(_partial_spearman(vec[h_odd], rt_te[h_odd], cmat[h_odd])),
            }

        decomp_s = {}
        for dk, sc_m in [
            ("rcg100", sc_rcg100), ("c1_fused", sc_c1f), ("c1_lr3e4", sc_c1lr),
            ("c1_cif45k", sc_c1c45), ("bb2", sc_bb2100), ("vae", sc_vae), ("diff_cif45k", sc_cif45k),
        ]:
            lvl = -sc_m.mean(axis=1)
            rel = -(_raw_max(sc_m) - sc_m.mean(axis=1))
            mrg = -_raw_margin(sc_m)
            cov_own_rel = np.column_stack([cov_strict, rankdata(mrg), rankdata(rel)])
            cov_own_rel_eq = np.column_stack([cov_eq, rankdata(mrg), rankdata(rel)])
            decomp_s[dk] = {
                "max_strict": float(_partial_spearman(-_raw_max(sc_m), rt_te, cov_strict)),
                "level_strict": float(_partial_spearman(lvl, rt_te, cov_strict)),
                "rel_strict": float(_partial_spearman(rel, rt_te, cov_strict)),
                "level_given_own_rel_strict": float(_partial_spearman(lvl, rt_te, cov_own_rel)),
                "max_eq": float(_partial_spearman(-_raw_max(sc_m), rt_te, cov_eq)),
                "level_eq": float(_partial_spearman(lvl, rt_te, cov_eq)),
                "rel_eq": float(_partial_spearman(rel, rt_te, cov_eq)),
                "level_given_own_rel_eq": float(_partial_spearman(lvl, rt_te, cov_own_rel_eq)),
                "sd_level_over_sd_rel": float(np.std(lvl) / max(float(np.std(rel)), 1e-12)),
            }

        rt_pool_keys = [
            "rcg_p64_vw", "bb2_p64_vw", "c1_rcg_fused", "c1_cif45k_fused", "c1_rand_fused",
            "lorace_wide_rcg", "ddae_wide_rcg_mlp", "lda_val", "mlp_p64_val_wd",
            "ens_all8_discrim", "ens_mlp_c1_rcg_fused", "ens_mlp_rcg100",
            "ens_lda_mlp_rcg100", "zh_mlp", "zh_mlp_rcg_valt",
        ]
        nlls = np.stack([-np.log(np.clip(probs_s[k][idx_n, y_t], 1e-12, 1.0)) for k in rt_pool_keys], axis=0)
        cov_common = np.column_stack([rankdata(nlls.mean(axis=0)), cls_dum])
        rt_audit_s = {}
        for mk in rt_pool_keys:
            pm = probs_s[mk]
            em = -np.sum(pm * np.log(np.clip(pm, 1e-12, 1.0)), axis=1)
            rt_audit_s[mk] = {
                "raw_zrt_rho": float(spearmanr(em, rt_te).statistic),
                "common_nll_cls_rho": float(_partial_spearman(em, rt_te, cov_common)),
            }

        X_rt_ctrl = np.column_stack([np.ones(len(y_t)), hum_ent, p_hum_te.max(axis=1), cls_dum])
        b_rt, _, _, _ = np.linalg.lstsq(X_rt_ctrl, rt_te, rcond=None)
        rt_resid = rt_te - X_rt_ctrl @ b_rt
        c_r100 = (probs_s["rcg_p64_t100"].argmax(1) == y_t)
        c_r600 = (probs_s["rcg_p64_t600"].argmax(1) == y_t)
        rt_set_stats = {
            "only_rcg100_vs_600": {"resid_rt": float(rt_resid[c_r100 & (~c_r600)].mean())},
            "only_rcg600_vs_100": {"resid_rt": float(rt_resid[c_r600 & (~c_r100)].mean())},
        }

        seed_records.append({
            "seed_idx": s,
            "meta16": meta16, "meta18": meta18, "meta19": meta19,
            "meta20r": meta20r, "meta20f": meta20f, "meta21c": meta21c,
            "selected_fuse_t": sel_fuse_t,
            "models": models_s, "weights": weights_s, "nonmodal_ctrl": nonmodal_ctrl_s,
            "tradeoff": tradeoff_s, "proto_audit": proto_audit_s,
            "logit_uv": logit_uv_s, "disagree": disagree_s,
            "atypicality": atyp_s, "decomposition": decomp_s,
            "rt_audit": rt_audit_s, "rt_set_stats": rt_set_stats,
        })

    uncond_c45_te = -uncond_npz["uncond_diff_cif45k_t100"][test_idx_ref].astype(np.float64)
    low_level_corrs = {
        k: round(float(spearmanr(uncond_c45_te, low_stats[k][test_idx_ref]).statistic), 4)
        for k in ("zlib_size", "luminance", "rms_contrast", "grad_energy", "colorfulness")
    }
    score_rank_corrs = {
        "uncond_cif45k_vs_nn1_cos_45k": round(float(spearmanr(uncond_c45_te, 1.0 - max_cos_45k[test_idx_ref]).statistic), 4),
        "uncond_cif45k_vs_nn1_l2_45k": round(float(spearmanr(uncond_c45_te, same45k_fam["nn1_cif45k"][test_idx_ref]).statistic), 4),
        "uncond_cif45k_vs_exact_eb_t100": round(float(spearmanr(uncond_c45_te, eb_kde["exact_eb_t100_atyp"][test_idx_ref]).statistic), 4),
        "uncond_cif45k_vs_kde_matched_t100": round(float(spearmanr(uncond_c45_te, eb_kde["kde_matched_t100_atyp"][test_idx_ref]).statistic), 4),
        "uncond_cif45k_vs_dae45_m0": round(float(spearmanr(uncond_c45_te, -r24_uncond["uncond_dae_cif45k_m0"][test_idx_ref]).statistic), 4),
        "uncond_cif45k_vs_dae45_m25": round(float(spearmanr(uncond_c45_te, -r24_uncond["uncond_dae_cif45k_m25"][test_idx_ref]).statistic), 4),
        "uncond_cif45k_vs_vae45_elbo": round(float(spearmanr(uncond_c45_te, -r24_uncond["uncond_vae_cif45k_elbo"][test_idx_ref]).statistic), 4),
        "uncond_cif45k_vs_vae45_rec": round(float(spearmanr(uncond_c45_te, -r24_uncond["uncond_vae_cif45k_recon"][test_idx_ref]).statistic), 4),
        "uncond_cif45k_vs_gdae100": round(float(spearmanr(uncond_c45_te, -r25_gdae["uncond_gdae_cif45k_t100"][test_idx_ref]).statistic), 4),
        "uncond_cif45k_vs_gdae_clean": round(float(spearmanr(uncond_c45_te, -r25_gdae["uncond_gdae_cif45k_clean"][test_idx_ref]).statistic), 4),
        "diff_s1_vs_s2_t100": round(float(spearmanr(-r24_uncond["uncond_diff_cif45k_s1_t100"][test_idx_ref], -r24_uncond["uncond_diff_cif45k_s2_t100"][test_idx_ref]).statistic), 4),
        "diff_s1_vs_s3_t100": round(float(spearmanr(-r24_uncond["uncond_diff_cif45k_s1_t100"][test_idx_ref], -r24_uncond["uncond_diff_cif45k_s3_t100"][test_idx_ref]).statistic), 4),
        "diff_s2_vs_s3_t100": round(float(spearmanr(-r24_uncond["uncond_diff_cif45k_s2_t100"][test_idx_ref], -r24_uncond["uncond_diff_cif45k_s3_t100"][test_idx_ref]).statistic), 4),
        "diff_s1_vs_r21_t100": round(float(spearmanr(-r24_uncond["uncond_diff_cif45k_s1_t100"][test_idx_ref], uncond_c45_te).statistic), 4),
        "gdae100_vs_dae45_m25": round(float(spearmanr(-r25_gdae["uncond_gdae_cif45k_t100"][test_idx_ref], -r24_uncond["uncond_dae_cif45k_m25"][test_idx_ref]).statistic), 4),
        "gdae100_vs_dae45_m0": round(float(spearmanr(-r25_gdae["uncond_gdae_cif45k_t100"][test_idx_ref], -r24_uncond["uncond_dae_cif45k_m0"][test_idx_ref]).statistic), 4),
    }

    summary_models = {
        mk: {st: _mean_se([r["models"][mk][st] for r in seed_records])
             for st in ("human_ce", "label_ce", "top1_acc", "uncertainty_rho", "confusion_rho", "zrt_rho")
             if st in seed_records[0]["models"][mk]}
        for mk in seed_records[0]["models"]
    }
    summary_tradeoff = {
        "proto_wrong_n": _mean_se([r["tradeoff"]["proto_wrong_n"] for r in seed_records]),
        "proto_right_n": _mean_se([r["tradeoff"]["proto_right_n"] for r in seed_records]),
        "models": {
            mk: {st: _mean_se([r["tradeoff"][mk][st] for r in seed_records]) for st in ("overall_acc", "proto_wrong_acc", "proto_right_acc")}
            for mk in seed_records[0]["tradeoff"] if mk not in ("proto_wrong_n", "proto_right_n")
        },
        "proto_audit": {
            k: _mean_se([r["proto_audit"][k] for r in seed_records]) for k in seed_records[0]["proto_audit"]
        },
        "proto_audit_tests": {
            "rcg_matched_conf_diff_vs_zero": _paired_ci([r["proto_audit"]["rcg_matched_conf_diff"] for r in seed_records], [0.0] * n_seeds),
            "c1_matched_conf_diff_vs_zero": _paired_ci([r["proto_audit"]["c1_matched_conf_diff"] for r in seed_records], [0.0] * n_seeds),
            "rcg_err_repair_pw_minus_pr": _paired_ci(
                [r["proto_audit"]["rcg_err_repair_pw"] for r in seed_records],
                [r["proto_audit"]["rcg_err_repair_pr"] for r in seed_records],
            ),
        },
    }
    summary_uv = {}
    for tk in seed_records[0]["logit_uv"]:
        uv_ms = _mean_se([r["logit_uv"][tk] for r in seed_records])
        rlist = resid_accum[tk]
        r_seed = float(np.mean([float(pearsonr(rlist[i], rlist[j]).statistic) for i in range(n_seeds) for j in range(i + 1, n_seeds)]))
        summary_uv[tk] = {"raw_unique_var": uv_ms, "r_seed": round(r_seed, 4), "reliable_unique_var": round(uv_ms["mean"] * max(r_seed, 0.0), 4)}
    summary_disagree = {
        dm: {st: _mean_se([r["disagree"][dm][st] for r in seed_records]) for st in ("disagree_rate", "jsd_partial_rho_ent", "jsd_partial_rho_zrt")}
        for dm in seed_records[0]["disagree"]
    }
    summary_atyp = {
        ak: {st: _mean_se([r["atypicality"][ak][st] for r in seed_records]) for st in ("zrt_rho", "ent_rho", "zrt_even", "zrt_odd")}
        for ak in seed_records[0]["atypicality"]
    }
    summary_decomp = {
        dk: {st: _mean_se([r["decomposition"][dk][st] for r in seed_records]) for st in seed_records[0]["decomposition"][dk]}
        for dk in seed_records[0]["decomposition"]
    }
    summary_nonmodal = {
        k: {st: _mean_se([r["nonmodal_ctrl"][k][st] for r in seed_records]) for st in ("delta_nontrue_ce", "w_prior")}
        for k in seed_records[0]["nonmodal_ctrl"]
    }

    def _ce(mk): return [r["models"][mk]["human_ce"] for r in seed_records]
    def _st(mk, st): return [r["models"][mk][st] for r in seed_records]
    def _rt(mk): return [r["rt_audit"][mk]["common_nll_cls_rho"] for r in seed_records]
    def _at(ak, st="zrt_rho"): return [r["atypicality"][ak][st] for r in seed_records]
    def _dg(dm, st): return [r["disagree"][dm][st] for r in seed_records]

    fam1 = _apply_holm({
        "exact_vw_minus_valt": _paired_ci(_ce("exact_vw"), _ce("exact_val_t")),
        "rand_vw_minus_valt": _paired_ci(_ce("rand_p64_vw"), _ce("rand_p64_val_t")),
        "rcg_truerowz_minus_valt": _paired_ci(_ce("rcg_p64_true_rowz"), _ce("rcg_p64_val_t")),
        "rcg_2sc_eq_minus_valt": _paired_ci(_ce("rcg_p64_2sc_eq"), _ce("rcg_p64_val_t")),
        "rcg_vw_minus_valt": _paired_ci(_ce("rcg_p64_vw"), _ce("rcg_p64_val_t")),
        "rcg_vw_bias_minus_valt_bias": _paired_ci(_ce("rcg_p64_vw_bias"), _ce("rcg_p64_val_t_bias")),
        "bb2_vw_minus_valt": _paired_ci(_ce("bb2_p64_vw"), _ce("bb2_p64_val_t")),
        "diff_cif45k_vw_minus_valt": _paired_ci(_ce("diff_cif45k_p64_vw"), _ce("diff_cif45k_p64_val_t")),
        "bb2_vw_minus_dae_in1k_vw": _paired_ci(_ce("bb2_p64_vw"), _ce("dae_in1k_p64_vw")),
        "bb2_vw_minus_vae_in1k_elbo": _paired_ci(_ce("bb2_p64_vw"), _ce("vae_in1k_p64_elbo")),
        "diff_cif45k_vw_minus_dae_cif45k_vw": _paired_ci(_ce("diff_cif45k_p64_vw"), _ce("dae_cif45k_p64_vw")),
        "rcg_vw_minus_ddae_wide": _paired_ci(_ce("rcg_p64_vw"), _ce("ddae_wide_rcg_mlp")),
        "rcg_vw_minus_lorace_wide": _paired_ci(_ce("rcg_p64_vw"), _ce("lorace_wide_rcg")),
        "rcg_vw_minus_c1_fused": _paired_ci(_ce("rcg_p64_vw"), _ce("c1_rcg_fused")),
        "bb2_vw_minus_ddae_wide_bb2": _paired_ci(_ce("bb2_p64_vw"), _ce("ddae_wide_bb2_mlp")),
        "rcg_vw_minus_lda_mlp": _paired_ci(_ce("rcg_p64_vw"), _ce("ens_lda_mlp")),
    })

    fam2 = _apply_holm({
        "mlp_rcg_valt_minus_mlp": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("mlp_p64_val_wd")),
        "mlp_rcg_valt_minus_all8_discrim": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_all8_discrim")),
        "lda_mlp_rcg100_minus_all8_discrim": _paired_ci(_ce("ens_lda_mlp_rcg100"), _ce("ens_all8_discrim")),
        "mlp_rcg_valt_minus_mlp_ddae_wide": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_ddae_wide_rcg")),
        "mlp_rcg_valt_minus_mlp_lorace_wide": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_lorace_wide_rcg")),
        "mlp_rcg_valt_minus_mlp_qda": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_qda")),
        "mlp_rcg_valt_minus_mlp_knn_dens": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_knn_dens")),
        "mlp_rcg_valt_minus_mlp_diva": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_diva")),
        "mlp_c1_rand_fused_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rand_fused"), _ce("mlp_p64_val_wd")),
        "mlp_c1_cif45k_fused_minus_mlp": _paired_ci(_ce("ens_mlp_c1_cif45k_fused"), _ce("mlp_p64_val_wd")),
        "mlp_c1_cif45k_fused_minus_c1_rand_fused": _paired_ci(_ce("ens_mlp_c1_cif45k_fused"), _ce("ens_mlp_c1_rand_fused")),
        "mlp_c1_bb2_fused_minus_c1_cif45k_fused": _paired_ci(_ce("ens_mlp_c1_bb2_fused"), _ce("ens_mlp_c1_cif45k_fused")),
        "mlp_c1_rcg_fused_minus_c1_bb2_fused": _paired_ci(_ce("ens_mlp_c1_rcg_fused"), _ce("ens_mlp_c1_bb2_fused")),
        "mlp_c1_rcg_fused_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rcg_fused"), _ce("mlp_p64_val_wd")),
        "mlp_c1_rcg_fused_minus_c1_rand_fused": _paired_ci(_ce("ens_mlp_c1_rcg_fused"), _ce("ens_mlp_c1_rand_fused")),
        "mlp_c1_bb2_fused_minus_c1_rand_fused": _paired_ci(_ce("ens_mlp_c1_bb2_fused"), _ce("ens_mlp_c1_rand_fused")),
        "mlp_c1_rcg_lr3e4_minus_mlp": _paired_ci(_ce("ens_mlp_c1_rcg_lr3e4"), _ce("mlp_p64_val_wd")),
        "mlp_rcg_valt_minus_c1_rcg_fused": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_c1_rcg_fused")),
        "mlp_rcg_valt_minus_c1_geninit": _paired_ci(_ce("ens_mlp_rcg_valt"), _ce("ens_mlp_c1_geninit_rcg")),
        "mlp_bb2_100_minus_c1_bb2_fused": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_c1_bb2_fused")),
        "ens3_c1s_rcg_minus_c1s": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens_mlp_c1_rcg_stand")),
        "ens3_c1s_rcg_minus_c1s_lda": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens3_c1s_lda")),
        "ens3_c1s_rcg_minus_c1s_ddae": _paired_ci(_ce("ens3_c1s_rcg100"), _ce("ens3_c1s_ddae")),
        "ens3_c1f_rcg_minus_c1f": _paired_ci(_ce("ens3_c1f_rcg100"), _ce("ens_mlp_c1_rcg_fused")),
        "ens3_c1f_rcg_minus_c1f_lda": _paired_ci(_ce("ens3_c1f_rcg100"), _ce("ens3_c1f_lda")),
        "ens3_c1f_rcg_minus_c1f_c1rand": _paired_ci(_ce("ens3_c1f_rcg100"), _ce("ens3_c1f_c1rand")),
        "ens3_c1f_c1rand_minus_c1f": _paired_ci(_ce("ens3_c1f_c1rand"), _ce("ens_mlp_c1_rcg_fused")),
    })

    fam3 = _apply_holm({
        "mlp_bb2_100_minus_mlp": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("mlp_p64_val_wd")),
        "mlp_dae_in1k_m25_minus_mlp": _paired_ci(_ce("ens_mlp_dae_in1k_m25"), _ce("mlp_p64_val_wd")),
        "mlp_vae_in1k_elbo_minus_mlp": _paired_ci(_ce("ens_mlp_vae_in1k_elbo"), _ce("mlp_p64_val_wd")),
        "mlp_diff_cif45k_100_minus_mlp": _paired_ci(_ce("ens_mlp_diff_cif45k_100"), _ce("mlp_p64_val_wd")),
        "mlp_dae_cif45k_m25_minus_mlp": _paired_ci(_ce("ens_mlp_dae_cif45k_m25"), _ce("mlp_p64_val_wd")),
        "mlp_bb2_100_minus_dae_in1k_m25": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_dae_in1k_m25")),
        "mlp_bb2_100_minus_dae_in1k_best": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_dae_in1k_best")),
        "mlp_bb2_100_minus_vae_in1k_elbo": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_vae_in1k_elbo")),
        "mlp_bb2_100_minus_diff_cif45k_100": _paired_ci(_ce("ens_mlp_bb2_100"), _ce("ens_mlp_diff_cif45k_100")),
        "mlp_bb2_all8_minus_diff_cif45k_all8": _paired_ci(_ce("ens_mlp_bb2_all8"), _ce("ens_mlp_diff_cif45k_all8")),
        "mlp_bb2_all8_minus_dae_in1k_all6": _paired_ci(_ce("ens_mlp_bb2_all8"), _ce("ens_mlp_dae_in1k_all6")),
        "mlp_rcg100_minus_bb2_100": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_mlp_bb2_100")),
        "mlp_rcg100_minus_rcg600": _paired_ci(_ce("ens_mlp_rcg100"), _ce("ens_mlp_rcg600")),
        "mlp_rand100_minus_mlp": _paired_ci(_ce("ens_mlp_rand100"), _ce("mlp_p64_val_wd")),
        "mlp_exact8_minus_mlp": _paired_ci(_ce("ens_mlp_exact8"), _ce("mlp_p64_val_wd")),
        "mlp_ae_minus_mlp": _paired_ci(_ce("ens_mlp_ae"), _ce("mlp_p64_val_wd")),
    })

    fam4 = _apply_holm({
        "zh_mlp_rcg_valt_minus_zh_mlp": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp")),
        "zh_mlp_rcg_valt_minus_zh_c1_fused": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp_c1_rcg_fused")),
        "zh_mlp_c1_fused_minus_zh_c1_rand": _paired_ci(_ce("zh_mlp_c1_rcg_fused"), _ce("zh_mlp_c1_rand_fused")),
        "zh_mlp_c1_cif45k_minus_zh_mlp": _paired_ci(_ce("zh_mlp_c1_cif45k_fused"), _ce("zh_mlp")),
        "zh_mlp_c1_cif45k_minus_zh_c1_rand": _paired_ci(_ce("zh_mlp_c1_cif45k_fused"), _ce("zh_mlp_c1_rand_fused")),
        "zh_mlp_c1_rcg_minus_zh_c1_cif45k": _paired_ci(_ce("zh_mlp_c1_rcg_fused"), _ce("zh_mlp_c1_cif45k_fused")),
        "zh_mlp_rcg_valt_minus_zh_lorace_wide": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp_lorace_wide")),
        "zh_mlp_rcg_valt_minus_zh_ddae_wide": _paired_ci(_ce("zh_mlp_rcg_valt"), _ce("zh_mlp_ddae_wide")),
        "mlp_rcg100_unc_minus_mlp": _paired_ci(_st("ens_mlp_rcg100", "uncertainty_rho"), _st("mlp_p64_val_wd", "uncertainty_rho")),
        "zh_mlp_rcg_valt_unc_minus_zh_mlp": _paired_ci(_st("zh_mlp_rcg_valt", "uncertainty_rho"), _st("zh_mlp", "uncertainty_rho")),
        "mlp_rcg100_rt_minus_mlp": _paired_ci(_rt("ens_mlp_rcg100"), _rt("mlp_p64_val_wd")),
        "zh_mlp_rcg_valt_rt_minus_zh_mlp": _paired_ci(_rt("zh_mlp_rcg_valt"), _rt("zh_mlp")),
        "nonmodal_ctrl_rcg100_vs_zero": _paired_ci([r["nonmodal_ctrl"]["rcg100"]["delta_nontrue_ce"] for r in seed_records], [0.0] * n_seeds),
        "pw_mlp_rcg100_minus_mlp": _paired_ci([r["tradeoff"]["ens_mlp_rcg100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["mlp_p64_val_wd"]["proto_wrong_acc"] for r in seed_records]),
        "pw_mlp_rcg100_minus_all8": _paired_ci([r["tradeoff"]["ens_mlp_rcg100"]["proto_wrong_acc"] for r in seed_records], [r["tradeoff"]["ens_all8_discrim"]["proto_wrong_acc"] for r in seed_records]),
        "pr_mlp_rcg100_minus_mlp": _paired_ci([r["tradeoff"]["ens_mlp_rcg100"]["proto_right_acc"] for r in seed_records], [r["tradeoff"]["mlp_p64_val_wd"]["proto_right_acc"] for r in seed_records]),
        "rt_resid_only100_minus_only600": _paired_ci([r["rt_set_stats"]["only_rcg100_vs_600"]["resid_rt"] for r in seed_records], [r["rt_set_stats"]["only_rcg600_vs_100"]["resid_rt"] for r in seed_records]),
    })

    # Family 5 (22-way): keep seed-level for retrained models; note seed-invariant predictors use item & item x annotator CIs!
    fam5_atyp = _apply_holm({
        "eq_uncond_cif45k_vs_zero_zrt": _paired_ci(_at("eq_uncond_cif45k_atyp"), [0.0] * n_seeds),
        "eq_uncond_cif45k_hum_vs_zero_zrt": _paired_ci(_at("eq_uncond_cif45k_hum"), [0.0] * n_seeds),
        "eq_uncond_cif45k_low_vs_zero_zrt": _paired_ci(_at("eq_uncond_cif45k_low"), [0.0] * n_seeds),
        "eq_uncond_cif45k_given_eb100_vs_zero_zrt": _paired_ci(_at("eq_uncond_cif45k_given_eb100"), [0.0] * n_seeds),
        "eq_uncond_cif45k_given_kde100_vs_zero_zrt": _paired_ci(_at("eq_uncond_cif45k_given_kde100"), [0.0] * n_seeds),
        "eq_diff_cif45k_vs_zero_zrt": _paired_ci(_at("eq_diff_cif45k_atyp"), [0.0] * n_seeds),
        "eq_nn1_cif5k_vs_zero_zrt": _paired_ci(_at("eq_nn1_cif5k_atyp"), [0.0] * n_seeds),
        "eq_gauss_uncond_5k_vs_zero_zrt": _paired_ci(_at("eq_gauss_uncond_5k_atyp"), [0.0] * n_seeds),
        "eq_rcg100_vs_zero_zrt": _paired_ci(_at("eq_rcg100_atyp"), [0.0] * n_seeds),
        "eq_bb2_vs_zero_zrt": _paired_ci(_at("eq_bb2_atyp"), [0.0] * n_seeds),
        "eq_vae_vs_zero_zrt": _paired_ci(_at("eq_vae_elbo_atyp"), [0.0] * n_seeds),
        "eq_gcm_vs_zero_zrt": _paired_ci(_at("eq_gcm_atyp"), [0.0] * n_seeds),
        "eq_ae_vs_zero_zrt": _paired_ci(_at("eq_ae_atyp"), [0.0] * n_seeds),
        "eq_diff_cif45k_minus_rcg100_zrt": _paired_ci(_at("eq_diff_cif45k_atyp"), _at("eq_rcg100_atyp")),
        "eq_rcg100_given_nn1_vs_zero_zrt": _paired_ci(_at("eq_rcg100_given_nn1"), [0.0] * n_seeds),
        "eq_rcg100_given_cif45k_vs_zero_zrt": _paired_ci(_at("eq_rcg100_given_cif45k"), [0.0] * n_seeds),
        "eq_rcg100_minus_gcm_zrt": _paired_ci(_at("eq_rcg100_atyp"), _at("eq_gcm_atyp")),
        "eq_rcg100_marg_minus_c1_fused_zrt": _paired_ci(_at("eq_rcg100_marg"), _at("eq_c1_fused_marg")),
        "eq_rcg100_marg_minus_lorace_w_zrt": _paired_ci(_at("eq_rcg100_marg"), _at("eq_lorace_w_marg")),
        "eq_c1_fused_marg_minus_lorace_w_zrt": _paired_ci(_at("eq_c1_fused_marg"), _at("eq_lorace_w_marg")),
        "base_rcg100_marg_minus_mlp2_zrt": _paired_ci(_at("base_rcg100_marg"), _at("base_mlp2_marg")),
        "base_c1_fused_marg_minus_mlp2_zrt": _paired_ci(_at("base_c1_fused_marg"), _at("base_mlp2_marg")),
    })

    fam6_jsd = _apply_holm({
        "jsd_ent_rcg100_vs_zero": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_ent"), [0.0] * n_seeds),
        "jsd_rt_rcg100_vs_zero": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_zrt"), [0.0] * n_seeds),
        "jsd_ent_rcg100_minus_mlp2": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_ent"), _dg("mlp_ens_2", "jsd_partial_rho_ent")),
        "jsd_rt_rcg100_minus_mlp2": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_zrt"), _dg("mlp_ens_2", "jsd_partial_rho_zrt")),
        "jsd_ent_rcg100_minus_c1_fused": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_ent"), _dg("c1_rcg_fused", "jsd_partial_rho_ent")),
        "jsd_rt_rcg100_minus_c1_fused": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_zrt"), _dg("c1_rcg_fused", "jsd_partial_rho_zrt")),
        "jsd_ent_rcg100_minus_lda": _paired_ci(_dg("rcg_p64_t100", "jsd_partial_rho_ent"), _dg("lda_val", "jsd_partial_rho_ent")),
        "jsd_ent_rcg8_vs_zero": _paired_ci(_dg("rcg_p64_vw", "jsd_partial_rho_ent"), [0.0] * n_seeds),
    })

    print(f"  [{regime}] finished 5 seeds in {time.time()-t0:.1f}s; starting item & two-way bootstraps...", flush=True)
    # ================= ITEM BOOTSTRAP (B=2,000), TWO-WAY SEEDxITEM, AND TWO-WAY ITEMxANNOTATOR (B=500)! =================
    rng_b = np.random.default_rng(20261212)
    N_te = len(test_idx_ref)
    B = 2000
    boot_idx = rng_b.integers(0, N_te, size=(B, N_te))
    avg_ce = {mk: np.mean(vs, axis=0) for mk, vs in item_ce_accum.items()}
    p_hum_te = p_hum[test_idx_ref]
    hum_ent_te = -np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)
    rt_te_ref = mean_z_rt[test_idx_ref]
    avg_cov_eq = np.mean(cov_eq_accum, axis=0)
    avg_cov_eq_hum = np.mean(cov_eq_hum_accum, axis=0)
    avg_cov_eq_low = np.mean(cov_eq_low_accum, axis=0)
    avg_cov_eq_hum_low = np.mean(cov_eq_hum_low_accum, axis=0)
    avg_cov_eq_eb100 = np.mean(cov_eq_eb100_accum, axis=0)
    avg_cov_eq_kde100 = np.mean(cov_eq_kde100_accum, axis=0)
    avg_cov_eq_joint_all = np.mean(cov_eq_joint_all_accum, axis=0)
    avg_cov_eq_dae0 = np.mean(cov_eq_dae0_accum, axis=0)
    avg_cov_eq_dae25 = np.mean(cov_eq_dae25_accum, axis=0)
    avg_cov_eq_vae_cif = np.mean(cov_eq_vae_cif_accum, axis=0)
    avg_cov_eq_eb_dae_vae = np.mean(cov_eq_eb_dae_vae_accum, axis=0)
    avg_cov_eq_all_learned = np.mean(cov_eq_all_learned_accum, axis=0)
    avg_cov_eq_gdae100 = np.mean(cov_eq_gdae100_accum, axis=0)
    avg_cov_eq_all_learned_gdae = np.mean(cov_eq_all_learned_gdae_accum, axis=0)
    avg_cov_eq_same45k = np.mean(cov_eq_same45k_accum, axis=0)
    avg_cov_plus_uncond = np.mean(cov_eq_plus_uncond_accum, axis=0)
    avg_cov_dis = np.mean(cov_disagree_accum, axis=0)

    item_boot = {}
    twoway_boot = {}
    for k, ma, mb in [
        ("mlp_rcg_valt_minus_mlp", "ens_mlp_rcg_valt", "mlp_p64_val_wd"),
        ("mlp_rcg_valt_minus_all8", "ens_mlp_rcg_valt", "ens_all8_discrim"),
        ("mlp_c1_rcg_fused_minus_c1_rand", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_rand_fused"),
        ("mlp_c1_cif45k_fused_minus_c1_rand", "ens_mlp_c1_cif45k_fused", "ens_mlp_c1_rand_fused"),
        ("mlp_c1_bb2_fused_minus_c1_cif45k", "ens_mlp_c1_bb2_fused", "ens_mlp_c1_cif45k_fused"),
        ("mlp_c1_rcg_fused_minus_c1_bb2", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_bb2_fused"),
        ("mlp_rcg_valt_minus_c1_fused", "ens_mlp_rcg_valt", "ens_mlp_c1_rcg_fused"),
        ("ens3_c1s_rcg_minus_c1s", "ens3_c1s_rcg100", "ens_mlp_c1_rcg_stand"),
        ("ens3_c1f_rcg_minus_c1f", "ens3_c1f_rcg100", "ens_mlp_c1_rcg_fused"),
        ("zh_mlp_rcg_valt_minus_zh_mlp", "zh_mlp_rcg_valt", "zh_mlp"),
    ]:
        item_boot[k] = _item_bootstrap_diff_v2(avg_ce[ma], avg_ce[mb], boot_idx)
        twoway_boot[k] = _two_way_boot_ce_diff(np.stack(item_ce_accum[ma], axis=0), np.stack(item_ce_accum[mb], axis=0))

    avg_atyp = {ak: np.mean(vs, axis=0) for ak, vs in atyp_vec_accum.items()}
    avg_jsd = {dm: np.mean(vs, axis=0) for dm, vs in jsd_vec_accum.items()}
    boot_single_specs = [
        ("eq_uncond_cif45k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_uncond_cif45k_hum", avg_cov_eq_hum, cov_eq_hum_accum),
        ("eq_uncond_cif45k_low", avg_cov_eq_low, cov_eq_low_accum),
        ("eq_uncond_cif45k_hum_low", avg_cov_eq_hum_low, cov_eq_hum_low_accum),
        ("eq_uncond_cif45k_given_eb100", avg_cov_eq_eb100, cov_eq_eb100_accum),
        ("eq_uncond_cif45k_given_kde100", avg_cov_eq_kde100, cov_eq_kde100_accum),
        ("eq_uncond_cif45k_joint_all", avg_cov_eq_joint_all, cov_eq_joint_all_accum),
        ("eq_uncond_cif45k_given_dae0", avg_cov_eq_dae0, cov_eq_dae0_accum),
        ("eq_uncond_cif45k_given_dae25", avg_cov_eq_dae25, cov_eq_dae25_accum),
        ("eq_uncond_cif45k_given_vae45", avg_cov_eq_vae_cif, cov_eq_vae_cif_accum),
        ("eq_uncond_cif45k_given_eb_dae_vae", avg_cov_eq_eb_dae_vae, cov_eq_eb_dae_vae_accum),
        ("eq_uncond_cif45k_given_all_learned", avg_cov_eq_all_learned, cov_eq_all_learned_accum),
        ("eq_uncond_cif45k_given_gdae100", avg_cov_eq_gdae100, cov_eq_gdae100_accum),
        ("eq_uncond_cif45k_given_all_learned_gdae", avg_cov_eq_all_learned_gdae, cov_eq_all_learned_gdae_accum),
        ("eq_uncond_cif45k_given_same45k", avg_cov_eq_same45k, cov_eq_same45k_accum),
        ("eq_eb100_given_uncond_cif45k", avg_cov_plus_uncond, cov_eq_plus_uncond_accum),
        ("eq_kde100_given_uncond_cif45k", avg_cov_plus_uncond, cov_eq_plus_uncond_accum),
        ("eq_dae0_given_uncond_cif45k", avg_cov_plus_uncond, cov_eq_plus_uncond_accum),
        ("eq_dae25_given_uncond_cif45k", avg_cov_plus_uncond, cov_eq_plus_uncond_accum),
        ("eq_vae45_given_uncond_cif45k", avg_cov_plus_uncond, cov_eq_plus_uncond_accum),
        ("eq_gdae100_given_uncond_cif45k", avg_cov_plus_uncond, cov_eq_plus_uncond_accum),
        ("eq_gdae100_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_gdae_clean_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_exact_eb_t100_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_exact_eb_t200_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_kde_matched_t100_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_kde_val_best_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_dae45_m0_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_dae45_m15_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_dae45_m25_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_dae45_m40_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_vae45_elbo_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_vae45_rec_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_uncond_vae_in1k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_uncond_dae_in1k_m25_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s1_t25", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s1_t50", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s1_t100", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s1_t200", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s1_t400", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s1_t600", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s2_t50", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s2_t100", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s2_t200", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s2_t400", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s3_t50", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s3_t100", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s3_t200", avg_cov_eq, cov_eq_accum),
        ("eq_diff_s3_t400", avg_cov_eq, cov_eq_accum),
        ("eq_diff_3seed_mean_t100", avg_cov_eq, cov_eq_accum),
        ("eq_diff_cif45k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_c1_cif45k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_nn1_cif45k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_nn10_cif45k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_gauss_uncond_45k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_nn1_cif5k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_gauss_uncond_5k_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_rcg100_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_c1_fused_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_bb2_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_uncond_rcg_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_uncond_bb2_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_uncond_rand_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_vae_elbo_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_gcm_atyp", avg_cov_eq, cov_eq_accum),
        ("eq_ae_atyp", avg_cov_eq, cov_eq_accum),
    ]
    twoway_keys = {
        "eq_uncond_cif45k_atyp", "eq_uncond_cif45k_hum", "eq_uncond_cif45k_low",
        "eq_uncond_cif45k_given_eb100", "eq_uncond_cif45k_joint_all",
        "eq_uncond_cif45k_given_dae25", "eq_uncond_cif45k_given_vae45",
        "eq_exact_eb_t100_atyp", "eq_kde_matched_t100_atyp", "eq_dae45_m25_atyp",
        "eq_vae45_elbo_atyp", "eq_diff_cif45k_atyp", "eq_c1_cif45k_atyp",
        "eq_nn1_cif5k_atyp", "eq_gauss_uncond_5k_atyp", "eq_rcg100_atyp",
    }
    for ak, cov_avg, cov_list in boot_single_specs:
        item_boot[ak] = _item_boot_partial_rho(avg_atyp[ak], rt_te_ref, cov_avg, boot_idx)
        if ak in twoway_keys:
            twoway_boot[ak] = _two_way_boot_partial_rho(atyp_vec_accum[ak], rt_te_ref, cov_list)

    # Direct paired differences (item bootstrap B=2,000) under SINGLE consistent avg_cov_eq estimator!
    diff_boot_pairs = [
        ("diff_uncond_minus_eb100", "eq_uncond_cif45k_atyp", "eq_exact_eb_t100_atyp"),
        ("diff_uncond_minus_kde100", "eq_uncond_cif45k_atyp", "eq_kde_matched_t100_atyp"),
        ("diff_uncond_minus_nn1_45k", "eq_uncond_cif45k_atyp", "eq_nn1_cif45k_atyp"),
        ("diff_uncond_minus_nn10_45k", "eq_uncond_cif45k_atyp", "eq_nn10_cif45k_atyp"),
        ("diff_uncond_minus_dae25", "eq_uncond_cif45k_atyp", "eq_dae45_m25_atyp"),
        ("diff_uncond_minus_dae0", "eq_uncond_cif45k_atyp", "eq_dae45_m0_atyp"),
        ("diff_uncond_minus_vae45", "eq_uncond_cif45k_atyp", "eq_vae45_elbo_atyp"),
        ("diff_uncond_minus_gdae100", "eq_uncond_cif45k_atyp", "eq_gdae100_atyp"),
        ("diff_uncond_minus_gdae_clean", "eq_uncond_cif45k_atyp", "eq_gdae_clean_atyp"),
        ("diff_gdae100_minus_eb100", "eq_gdae100_atyp", "eq_exact_eb_t100_atyp"),
        ("diff_gdae100_minus_dae25", "eq_gdae100_atyp", "eq_dae45_m25_atyp"),
        ("diff_uncond_minus_adapted", "eq_uncond_cif45k_atyp", "eq_diff_cif45k_atyp"),
        ("diff_uncond_minus_c1_cif45k", "eq_uncond_cif45k_atyp", "eq_c1_cif45k_atyp"),
        ("eq_diff_cif45k_minus_rcg100", "eq_diff_cif45k_atyp", "eq_rcg100_atyp"),
    ]
    for dk, ka, kb in diff_boot_pairs:
        item_boot[dk] = _item_boot_partial_rho_diff(avg_atyp[ka], avg_atyp[kb], rt_te_ref, avg_cov_eq, boot_idx)

    # Near-duplicate-filtered sensitivity check (max cosine similarity to 45k <= 0.95)
    cos_te = max_cos_45k[test_idx_ref]
    nd_mask = cos_te <= 0.95
    n_nd = int(nd_mask.sum())
    rng_nd = np.random.default_rng(20261224)
    boot_nd = rng_nd.integers(0, n_nd, size=(2000, n_nd))
    nodup_cos95 = {
        "threshold_max_cos": 0.95,
        "n_items_kept": n_nd,
        "n_items_total": int(len(cos_te)),
        "eq_uncond_cif45k_atyp": _item_boot_partial_rho(avg_atyp["eq_uncond_cif45k_atyp"][nd_mask], rt_te_ref[nd_mask], avg_cov_eq[nd_mask], boot_nd),
        "eq_exact_eb_t100_atyp": _item_boot_partial_rho(avg_atyp["eq_exact_eb_t100_atyp"][nd_mask], rt_te_ref[nd_mask], avg_cov_eq[nd_mask], boot_nd),
        "eq_uncond_cif45k_given_eb100": _item_boot_partial_rho(avg_atyp["eq_uncond_cif45k_atyp"][nd_mask], rt_te_ref[nd_mask], avg_cov_eq_eb100[nd_mask], boot_nd),
        "eq_uncond_cif45k_joint_all": _item_boot_partial_rho(avg_atyp["eq_uncond_cif45k_atyp"][nd_mask], rt_te_ref[nd_mask], avg_cov_eq_joint_all[nd_mask], boot_nd),
        "diff_uncond_minus_eb100": _item_boot_partial_rho_diff(avg_atyp["eq_uncond_cif45k_atyp"][nd_mask], avg_atyp["eq_exact_eb_t100_atyp"][nd_mask], rt_te_ref[nd_mask], avg_cov_eq[nd_mask], boot_nd),
    }

    item_boot["eq_uncond_cif45k_ent"] = _item_boot_partial_rho(avg_atyp["eq_uncond_cif45k_atyp"], hum_ent_te, avg_cov_eq, boot_idx)
    item_boot["jsd_rcg100_ent"] = _item_boot_partial_rho(avg_jsd["rcg_p64_t100"], hum_ent_te, avg_cov_dis, boot_idx)
    item_boot["jsd_rcg100_minus_mlp2_ent"] = _item_boot_partial_rho_diff(
        avg_jsd["rcg_p64_t100"], avg_jsd["mlp_ens_2"], hum_ent_te, avg_cov_dis, boot_idx
    )

    print(f"  [{regime}] finished item & seedxitem bootstraps in {time.time()-t0:.1f}s; starting itemxannotator (B=500)...", flush=True)
    # Two-way Item x Annotator Bootstrap (B=500, BC + SE intervals) on EVERY Table S4 & Fig 3 RT row!
    ann_arr, img_arr, zrt_arr, n_anns = ann_data
    ia_single_specs = {
        "eq_uncond_cif45k_atyp": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq),
        "eq_uncond_cif45k_hum": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_hum),
        "eq_uncond_cif45k_low": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_low),
        "eq_uncond_cif45k_given_eb100": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_eb100),
        "eq_uncond_cif45k_given_kde100": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_kde100),
        "eq_uncond_cif45k_joint_all": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_joint_all),
        "eq_uncond_cif45k_given_dae0": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_dae0),
        "eq_uncond_cif45k_given_dae25": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_dae25),
        "eq_uncond_cif45k_given_vae45": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_vae_cif),
        "eq_uncond_cif45k_given_eb_dae_vae": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_eb_dae_vae),
        "eq_uncond_cif45k_given_all_learned": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_all_learned),
        "eq_uncond_cif45k_given_gdae100": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_gdae100),
        "eq_uncond_cif45k_given_all_learned_gdae": (avg_atyp["eq_uncond_cif45k_atyp"], avg_cov_eq_all_learned_gdae),
        "eq_eb100_given_uncond_cif45k": (avg_atyp["eq_exact_eb_t100_atyp"], avg_cov_plus_uncond),
        "eq_kde100_given_uncond_cif45k": (avg_atyp["eq_kde_matched_t100_atyp"], avg_cov_plus_uncond),
        "eq_dae0_given_uncond_cif45k": (avg_atyp["eq_dae45_m0_atyp"], avg_cov_plus_uncond),
        "eq_dae25_given_uncond_cif45k": (avg_atyp["eq_dae45_m25_atyp"], avg_cov_plus_uncond),
        "eq_vae45_given_uncond_cif45k": (avg_atyp["eq_vae45_elbo_atyp"], avg_cov_plus_uncond),
        "eq_gdae100_given_uncond_cif45k": (avg_atyp["eq_gdae100_atyp"], avg_cov_plus_uncond),
        "eq_exact_eb_t100_atyp": (avg_atyp["eq_exact_eb_t100_atyp"], avg_cov_eq),
        "eq_kde_matched_t100_atyp": (avg_atyp["eq_kde_matched_t100_atyp"], avg_cov_eq),
        "eq_dae45_m0_atyp": (avg_atyp["eq_dae45_m0_atyp"], avg_cov_eq),
        "eq_dae45_m15_atyp": (avg_atyp["eq_dae45_m15_atyp"], avg_cov_eq),
        "eq_dae45_m25_atyp": (avg_atyp["eq_dae45_m25_atyp"], avg_cov_eq),
        "eq_dae45_m40_atyp": (avg_atyp["eq_dae45_m40_atyp"], avg_cov_eq),
        "eq_vae45_elbo_atyp": (avg_atyp["eq_vae45_elbo_atyp"], avg_cov_eq),
        "eq_vae45_rec_atyp": (avg_atyp["eq_vae45_rec_atyp"], avg_cov_eq),
        "eq_gdae100_atyp": (avg_atyp["eq_gdae100_atyp"], avg_cov_eq),
        "eq_gdae_clean_atyp": (avg_atyp["eq_gdae_clean_atyp"], avg_cov_eq),
        "eq_diff_3seed_mean_t100": (avg_atyp["eq_diff_3seed_mean_t100"], avg_cov_eq),
        "eq_diff_cif45k_atyp": (avg_atyp["eq_diff_cif45k_atyp"], avg_cov_eq),
        "eq_c1_cif45k_atyp": (avg_atyp["eq_c1_cif45k_atyp"], avg_cov_eq),
        "eq_nn1_cif45k_atyp": (avg_atyp["eq_nn1_cif45k_atyp"], avg_cov_eq),
        "eq_nn10_cif45k_atyp": (avg_atyp["eq_nn10_cif45k_atyp"], avg_cov_eq),
        "eq_gauss_uncond_45k_atyp": (avg_atyp["eq_gauss_uncond_45k_atyp"], avg_cov_eq),
        "eq_nn1_cif5k_atyp": (avg_atyp["eq_nn1_cif5k_atyp"], avg_cov_eq),
        "eq_gauss_uncond_5k_atyp": (avg_atyp["eq_gauss_uncond_5k_atyp"], avg_cov_eq),
        "eq_rcg100_atyp": (avg_atyp["eq_rcg100_atyp"], avg_cov_eq),
        "eq_c1_fused_atyp": (avg_atyp["eq_c1_fused_atyp"], avg_cov_eq),
        "eq_bb2_atyp": (avg_atyp["eq_bb2_atyp"], avg_cov_eq),
        "eq_uncond_rcg_atyp": (avg_atyp["eq_uncond_rcg_atyp"], avg_cov_eq),
        "eq_uncond_bb2_atyp": (avg_atyp["eq_uncond_bb2_atyp"], avg_cov_eq),
        "eq_uncond_rand_atyp": (avg_atyp["eq_uncond_rand_atyp"], avg_cov_eq),
        "eq_vae_elbo_atyp": (avg_atyp["eq_vae_elbo_atyp"], avg_cov_eq),
        "eq_gcm_atyp": (avg_atyp["eq_gcm_atyp"], avg_cov_eq),
        "eq_ae_atyp": (avg_atyp["eq_ae_atyp"], avg_cov_eq),
    }
    ia_diff_specs = {
        dk: (avg_atyp[ka], avg_atyp[kb], avg_cov_eq)
        for dk, ka, kb in diff_boot_pairs
    }
    item_ann_boot = _item_annotator_boot(
        specs=ia_single_specs,
        diff_specs=ia_diff_specs,
        test_idx=test_idx_ref, ann_arr=ann_arr, img_arr=img_arr, zrt_arr=zrt_arr, n_anns=n_anns, B=500,
    )

    print(f"  [{regime}] finished itemxannotator in {time.time()-t0:.1f}s!", flush=True)
    hum_floor = float(-np.mean(np.sum(p_hum_te * np.log(np.clip(p_hum_te, 1e-12, 1.0)), axis=1)))
    mlp_ce = summary_models["mlp_p64_val_wd"]["human_ce"]["mean"]
    red_gap = mlp_ce - hum_floor
    gap_closure = {
        k: round((mlp_ce - summary_models[k]["human_ce"]["mean"]) / red_gap * 100.0, 2)
        for k in (
            "ens_lda_mlp", "ens_all8_discrim", "ens_mlp_ddae_wide_rcg", "ens_mlp_lorace_wide_rcg",
            "ens_mlp_qda", "ens_mlp_diag_gauss", "ens_mlp_knn_dens", "ens_mlp_diva",
            "ens_mlp_c1_rand_fused", "ens_mlp_c1_cif45k_fused", "ens_mlp_c1_bb2_fused",
            "ens_mlp_c1_rcg_stand", "ens_mlp_c1_rcg_fused", "ens_mlp_c1_rcg_lr3e4",
            "ens_mlp_c1_geninit_rcg", "ens_mlp_rcg_valt", "ens3_c1s_rcg100", "ens3_c1f_rcg100",
            "ens_lda_mlp_rcg100", "ens_mlp_bb2_100",
        )
    }

    # Exact paired SEs for ALL Fig 2 bars AND Fig 2b prototype-misclassified deltas!
    fig2_se = {}
    for mk in (
        "ens_mlp_lorace_wide_rcg", "ens_mlp_ddae_wide_rcg", "ens_all8_discrim",
        "ens_mlp_qda", "ens_mlp_diag_gauss", "ens_mlp_knn_dens", "ens_mlp_diva",
        "ens_mlp_c1_rand_fused", "ens_mlp_c1_cif45k_fused", "ens_mlp_c1_bb2_fused",
        "ens_mlp_c1_geninit_rcg", "ens_mlp_rcg_valt", "ens_mlp_c1_rcg_fused", "ens3_c1f_rcg100",
        "ens_mlp_rand100", "ens_mlp_rcg600", "ens_mlp_dae_cif45k_m25", "ens_mlp_diff_cif45k_100",
        "ens_mlp_vae_in1k_elbo", "ens_mlp_dae_in1k_m25", "ens_mlp_bb2_100", "ens_mlp_rcg100",
    ):
        diffs = [r["models"]["mlp_p64_val_wd"]["human_ce"] - r["models"][mk]["human_ce"] for r in seed_records]
        fig2_se[mk] = _mean_se(diffs)
    for mk in (
        "ens_lda_mlp", "ens_mlp2_seed", "ens_all8_discrim", "ens_mlp_qda", "ens_mlp_knn_dens",
        "ens_mlp_diva", "ens_mlp_ae", "ens_mlp_ddae_wide_rcg", "ens_mlp_vae_in1k_elbo",
        "ens_mlp_c1_rand_fused", "ens_mlp_bb2_100", "ens_mlp_rcg100", "ens_mlp_c1_rcg_fused", "ens3_c1f_rcg100",
    ):
        pw_d = [(r["tradeoff"][mk]["proto_wrong_acc"] - r["tradeoff"]["mlp_p64_val_wd"]["proto_wrong_acc"]) * 100.0 for r in seed_records]
        pr_d = [(r["tradeoff"][mk]["proto_right_acc"] - r["tradeoff"]["mlp_p64_val_wd"]["proto_right_acc"]) * 100.0 for r in seed_records]
        fig2_se[f"pw_delta_{mk}"] = _mean_se(pw_d)
        fig2_se[f"pr_delta_{mk}"] = _mean_se(pr_d)
    zh_diffs = [r["models"]["zh_mlp"]["human_ce"] - r["models"]["zh_mlp_rcg_valt"]["human_ce"] for r in seed_records]
    fig2_se["zh_mlp_rcg_valt_vs_zh_mlp"] = _mean_se(zh_diffs)

    hyper_audit = {
        "selected_fuse_t": [r["selected_fuse_t"] for r in seed_records],
        "selected_sm_wd": [r["meta16"]["selected_sm_wd"] for r in seed_records],
        "selected_mlp_wd": [r["meta16"]["selected_mlp_wd"] for r in seed_records],
        "selected_lda_shrink": [r["meta16"]["selected_lda_shrink"] for r in seed_records],
        "selected_pca_k": [r["meta16"]["selected_pca_k"] for r in seed_records],
        "ddae_wide_rcg_cfg": [r["meta19"]["ddae_wide_rcg_cfg"] for r in seed_records],
        "lorace_wide_rcg_cfg": [r["meta19"]["lorace_wide_rcg_cfg"] for r in seed_records],
        "ddae_wide_bb2_cfg": [r["meta19"]["ddae_wide_bb2_cfg"] for r in seed_records],
        "lorace_wide_bb2_cfg": [r["meta19"]["lorace_wide_bb2_cfg"] for r in seed_records],
        "c1_rcg_stand_cfg": [r["meta19"]["c1_rcg_val_cfg"] for r in seed_records],
        "c1_geninit_rcg_cfg": [r["meta19"]["c1_geninit_rcg_cfg"] for r in seed_records],
        "c1_rcg_fused_cfg": [r["meta20f"]["c1_rcg_fused_cfg"] for r in seed_records],
        "c1_bb2_fused_cfg": [r["meta20f"]["c1_bb2_fused_cfg"] for r in seed_records],
        "c1_cif45k_stand_cfg": [r["meta21c"]["c1_cif45k_val_cfg"] for r in seed_records],
        "c1_cif45k_fused_cfg": [r["meta21c"]["c1_cif45k_fused_cfg"] for r in seed_records],
        "c1_rand_stand_cfg": [r["meta20r"]["c1_rand_val_cfg"] for r in seed_records],
        "c1_rand_fused_cfg": [r["meta20r"]["c1_rand_fused_cfg"] for r in seed_records],
    }

    # ================= 100% REPRODUCIBLE, UNBIASED CASE STUDIES (ZERO SELECTION ON RT!) =================
    case_studies = None
    if extract_case_studies:
        pm_stack = np.stack(cs_probs_mlp, axis=0)    # (5, 8000, 10)
        ph_stack = np.stack(cs_probs_hyb, axis=0)
        pp_stack = np.stack(cs_probs_proto, axis=0)
        pc1_stack = np.stack(cs_probs_c1f, axis=0)
        pm_mean = pm_stack.mean(axis=0)
        ph_mean = ph_stack.mean(axis=0)
        pp_mean = pp_stack.mean(axis=0)
        pc1_mean = pc1_stack.mean(axis=0)
        y_t_ref = y_te[test_idx_ref]
        p_hum_t = p_hum[test_idx_ref]
        idx_te_arr = np.arange(len(y_t_ref))
        hum_agree = p_hum_t[idx_te_arr, y_t_ref]

        # Exact base rates on seed-averaged predictions (both strictly within proto-misclassified AND overall!)
        proto_wrong_avg = (pp_mean.argmax(1) != y_t_ref)
        mlp_wrong_avg = (pm_mean.argmax(1) != y_t_ref)
        hyb_right_avg = (ph_mean.argmax(1) == y_t_ref)
        n_proto_wrong_total = int(proto_wrong_avg.sum())
        n_proto_mlp_wrong = int((proto_wrong_avg & mlp_wrong_avg).sum())
        n_fixed_proto_mlp = int((proto_wrong_avg & mlp_wrong_avg & hyb_right_avg).sum())
        n_broken_in_proto_wrong = int((proto_wrong_avg & (~mlp_wrong_avg) & (~hyb_right_avg)).sum())
        n_fixed_all = int((mlp_wrong_avg & hyb_right_avg).sum())
        n_broken_all = int(((~mlp_wrong_avg) & (~hyb_right_avg)).sum())

        # Per-seed counts: pure rule with ZERO hidden C1 filter!
        mlp_wrong_seeds = (pm_stack.argmax(2) != y_t_ref[None, :]).sum(axis=0)   # 0..5
        hyb_right_seeds = (ph_stack.argmax(2) == y_t_ref[None, :]).sum(axis=0)   # 0..5
        c1_right_seeds = (pc1_stack.argmax(2) == y_t_ref[None, :]).sum(axis=0)
        gain_p = ph_mean[idx_te_arr, y_t_ref] - pm_mean[idx_te_arr, y_t_ref]

        rescued = []
        used_cls = set()
        cand = np.where(proto_wrong_avg & (mlp_wrong_seeds == 5) & (hyb_right_seeds == 5) & (hum_agree >= 0.85))[0]
        cand = cand[np.argsort(-gain_p[cand])]
        for li in cand:
            c = int(y_t_ref[li])
            if c in used_cls:
                continue
            used_cls.add(c)
            gi = int(test_idx_ref[li])
            rescued.append({
                "global_test_idx": gi,
                "true_class": CIFAR_CLASS_NAMES[c],
                "mlp_pred": CIFAR_CLASS_NAMES[int(pm_mean[li].argmax())],
                "proto_pred": CIFAR_CLASS_NAMES[int(pp_mean[li].argmax())],
                "human_agree_pct": round(float(hum_agree[li] * 100.0), 1),
                "mlp_p_true": round(float(pm_mean[li, c]), 3),
                "hyb_p_true": round(float(ph_mean[li, c]), 3),
                "mlp_wrong_seeds": int(mlp_wrong_seeds[li]),
                "hyb_right_seeds": int(hyb_right_seeds[li]),
                "c1_right_seeds": int(c1_right_seeds[li]),
                "z_rt": round(float(rt_te_ref[li]), 2),
                "geom_mean_rt_ms": round(float(geom_mean_rt_ms[gi]), 0),
            })
            if len(rescued) == 4:
                break

        # Panel (b): High-confidence THRESHOLDED pool (MLP p_true >= 0.92 AND human agreement >= 95%)
        # with ZERO selection on RT, confidence-adjusted pool RT gap + bootstrap CIs, and ALL 10 classes!
        atyp_pct = rankdata(uncond_c45_te) / len(uncond_c45_te)
        mlp_ptrue_all = pm_mean[idx_te_arr, y_t_ref]
        pool_mask = (mlp_ptrue_all >= 0.92) & (hum_agree >= 0.95)
        rt_pool = rt_te_ref[pool_mask]
        at_pool = atyp_pct[pool_mask]
        mp_pool = mlp_ptrue_all[pool_mask]
        yc_pool = y_t_ref[pool_mask]
        lo_mask = at_pool <= 0.12
        hi_mask = at_pool >= 0.88
        rt_lo = rt_pool[lo_mask]
        rt_hi = rt_pool[hi_mask]

        # Residualize z_rt inside the thresholded pool on MLP p_true, log(1 - p_true), and class dummies
        cls_pool = np.eye(10, dtype=np.float64)[yc_pool][:, :-1]
        X_conf = np.column_stack([np.ones(len(rt_pool)), mp_pool, np.log(np.clip(1.0 - mp_pool, 1e-6, 1.0)), cls_pool])
        b_conf, _, _, _ = np.linalg.lstsq(X_conf, rt_pool, rcond=None)
        rt_pool_adj = rt_pool - (X_conf @ b_conf)
        rt_lo_adj = rt_pool_adj[lo_mask]
        rt_hi_adj = rt_pool_adj[hi_mask]

        p_atyp_slower = float(np.mean(rt_hi[:, None] > rt_lo[None, :]))
        p_atyp_slower_adj = float(np.mean(rt_hi_adj[:, None] > rt_lo_adj[None, :]))

        # Item-bootstrap 95% CIs (B=2,000) for raw & confidence-adjusted pool RT gaps and P(slower)
        rng_p = np.random.default_rng(20261224)
        n_lo_p, n_hi_p = len(rt_lo), len(rt_hi)
        gap_raw_b = np.empty(2000, dtype=np.float64)
        gap_adj_b = np.empty(2000, dtype=np.float64)
        pslow_raw_b = np.empty(2000, dtype=np.float64)
        pslow_adj_b = np.empty(2000, dtype=np.float64)
        for bi in range(2000):
            ilo = rng_p.integers(0, n_lo_p, size=n_lo_p)
            ihi = rng_p.integers(0, n_hi_p, size=n_hi_p)
            gap_raw_b[bi] = rt_hi[ihi].mean() - rt_lo[ilo].mean()
            gap_adj_b[bi] = rt_hi_adj[ihi].mean() - rt_lo_adj[ilo].mean()
            pslow_raw_b[bi] = np.mean(rt_hi[ihi, None] > rt_lo[None, ilo])
            pslow_adj_b[bi] = np.mean(rt_hi_adj[ihi, None] > rt_lo_adj[None, ilo])

        pool_stats = {
            "threshold_mlp_p": 0.92,
            "threshold_human_agree": 0.95,
            "unit": "trial-level within-annotator log-RT SD (z-RT)",
            "item_level_sd_zrt_in_pool": round(float(np.std(rt_pool, ddof=1)), 4),
            "n_thresholded_pool": int(pool_mask.sum()),
            "n_low_atyp_12pct": int(lo_mask.sum()),
            "n_high_atyp_12pct": int(hi_mask.sum()),
            "mean_mlp_p_low_atyp": round(float(mp_pool[lo_mask].mean()), 4),
            "mean_mlp_p_high_atyp": round(float(mp_pool[hi_mask].mean()), 4),
            "mean_zrt_low_atyp": round(float(rt_lo.mean()), 3),
            "mean_zrt_high_atyp": round(float(rt_hi.mean()), 3),
            "mean_zrt_gap_trial_sd": round(float(rt_hi.mean() - rt_lo.mean()), 3),
            "mean_zrt_gap_ci_lo": round(float(np.percentile(gap_raw_b, 2.5)), 3),
            "mean_zrt_gap_ci_hi": round(float(np.percentile(gap_raw_b, 97.5)), 3),
            "prob_high_atyp_slower": round(p_atyp_slower, 3),
            "prob_high_atyp_slower_ci_lo": round(float(np.percentile(pslow_raw_b, 2.5)), 3),
            "prob_high_atyp_slower_ci_hi": round(float(np.percentile(pslow_raw_b, 97.5)), 3),
            "conf_adj_zrt_gap_trial_sd": round(float(rt_hi_adj.mean() - rt_lo_adj.mean()), 3),
            "conf_adj_zrt_gap_ci_lo": round(float(np.percentile(gap_adj_b, 2.5)), 3),
            "conf_adj_zrt_gap_ci_hi": round(float(np.percentile(gap_adj_b, 97.5)), 3),
            "conf_adj_prob_slower": round(p_atyp_slower_adj, 3),
            "conf_adj_prob_slower_ci_lo": round(float(np.percentile(pslow_adj_b, 2.5)), 3),
            "conf_adj_prob_slower_ci_hi": round(float(np.percentile(pslow_adj_b, 97.5)), 3),
        }

        # Compute ALL 10 CIFAR-10 classes strictly by extreme atypicality (ZERO RT selection!)
        all_10_pairs = []
        for target_cls in range(10):
            idx_c = np.where(pool_mask & (y_t_ref == target_cls))[0]
            if len(idx_c) < 2:
                continue
            i_typ = idx_c[int(np.argmin(atyp_pct[idx_c]))]
            i_atyp = idx_c[int(np.argmax(atyp_pct[idx_c]))]
            def _pack(li, tc=target_cls):
                gi = int(test_idx_ref[li])
                return {
                    "global_test_idx": gi,
                    "true_class": CIFAR_CLASS_NAMES[tc],
                    "mlp_p_true": round(float(pm_mean[li, tc]), 3),
                    "human_agree_pct": round(float(hum_agree[li] * 100.0), 1),
                    "atyp_percentile": round(float(atyp_pct[li] * 100.0), 1),
                    "z_rt": round(float(rt_te_ref[li]), 2),
                    "geom_mean_rt_ms": round(float(geom_mean_rt_ms[gi]), 0),
                }
            p_low = _pack(i_typ)
            p_hi = _pack(i_atyp)
            all_10_pairs.append({
                "class_idx": target_cls,
                "class": CIFAR_CLASS_NAMES[target_cls],
                "n_pool_c": int(len(idx_c)),
                "lowest_atyp": p_low,
                "highest_atyp": p_hi,
                "diff_zrt": round(float(rt_te_ref[i_atyp] - rt_te_ref[i_typ]), 3),
                "atyp_slower": bool(rt_te_ref[i_atyp] > rt_te_ref[i_typ]),
            })

        # Objective, non-RT display selection for Fig. 4b: the 3 classes with the largest thresholded-pool counts n_pool_c!
        top3_by_pool = sorted(all_10_pairs, key=lambda d: (-d["n_pool_c"], d["class_idx"]))[:3]
        n_slower_10 = int(sum(1 for d in all_10_pairs if d["atyp_slower"]))

        case_studies = {
            "selection_rule_a": "Prototype-misclassified (seed-avg), MLP-wrong on 5/5 seeds, Hybrid-right on 5/5 seeds, human agreement >=85%, top probability gain per class across distinct classes (top 3 displayed in Fig. 4a; no auxiliary model filter).",
            "selection_rule_b": "High-confidence thresholded pool (MLP p_true >= 0.92, human agreement >= 95%): single lowest- vs. highest-atypicality photograph per class selected strictly on unconditional in-domain diffusion atypicality (ZERO selection on RT); Fig. 4b displays the 3 classes with the largest thresholded-pool counts n_c (all 10 classes reported in Supplement).",
            "base_rates_rescued": {
                "n_proto_wrong_total": n_proto_wrong_total,
                "n_proto_and_mlp_wrong": n_proto_mlp_wrong,
                "n_fixed_in_proto_wrong": n_fixed_proto_mlp,
                "n_broken_in_proto_wrong": n_broken_in_proto_wrong,
                "net_gain_in_proto_wrong": n_fixed_proto_mlp - n_broken_in_proto_wrong,
                "pct_fixed_in_proto_wrong": round(100.0 * n_fixed_proto_mlp / max(n_proto_mlp_wrong, 1), 1),
                "n_fixed_all_8000": n_fixed_all,
                "n_broken_all_8000": n_broken_all,
                "net_gain_all_8000": n_fixed_all - n_broken_all,
            },
            "thresholded_pool_rt_stats": pool_stats,
            "all_10_classes_n_slower": n_slower_10,
            "all_10_classes_total": len(all_10_pairs),
            "all_10_classes_pairs": all_10_pairs,
            "rescued_prototype_misclassified": rescued,
            "unbiased_familiarity_pairs": top3_by_pool,
        }

    out = {
        "regime": regime, "n_seeds": n_seeds, "elapsed_sec": round(time.time() - t0, 1),
        "human_entropy_floor": round(hum_floor, 5), "reducible_gap_mlp": round(red_gap, 5),
        "gap_closure_pct": gap_closure, "hyper_audit": hyper_audit,
        "low_level_corrs_uncond_cif45k": low_level_corrs,
        "score_rank_corrs_uncond_cif45k": score_rank_corrs,
        "same45k_eb_eff_n_median": {
            "t100": round(float(np.median(eb_kde["exact_eb_t100_eff_n"][test_idx_ref])), 2),
            "t200": round(float(np.median(eb_kde["exact_eb_t200_eff_n"][test_idx_ref])), 2),
        },
        "models": summary_models, "tradeoff": summary_tradeoff, "unique_var_no1nn": summary_uv,
        "nonmodal_ctrl": summary_nonmodal, "disagree": summary_disagree,
        "atypicality": summary_atyp, "decomposition": summary_decomp,
        "paired_tests": {
            "f1_mechanism_16way": fam1,
            "f2_complementarity_27way": fam2,
            "f3_attribution_16way": fam3,
            "f4_zerohuman_and_tradeoff_17way": fam4,
            "f5_atypicality_and_margins_22way": fam5_atyp,
            "f6_jsd_specificity_8way": fam6_jsd,
        },
        "item_bootstrap": item_boot,
        "twoway_bootstrap": twoway_boot,
        "item_annotator_bootstrap": item_ann_boot,
        "nodup_cos95": nodup_cos95,
    }
    return out, fig2_se, case_studies


def main():
    z = np.load(CACHE_PATH)
    Z_pool = z["Z_tr"].astype(np.float64)
    y_pool = z["y_tr"].astype(np.int64)
    Z_te_all = z["Z_te"].astype(np.float64)
    y_te = z["y_te"].astype(np.int64)
    val_idx_0 = np.load(os.path.join(ROOT, "results", "r16_scores_2000_s0.npz"))["val_idx"]

    print("1. Computing static familiarity, same-45k kNN/Gauss/max-cos, low-level stats, and raw annotator RT trials...", flush=True)
    static_fam = _compute_static_familiarity_baselines(Z_pool, y_pool, Z_te_all)
    same45k_fam = _compute_same45k_familiarity(Z_te_all)
    max_cos_45k = _compute_max_cos_45k(Z_te_all)
    low_stats, _ = _compute_low_level_image_stats(y_te)
    ann_data = _load_annotator_rt_trials()
    print(f"   Loaded {len(ann_data[0])} valid RT trials across {ann_data[3]} annotators.", flush=True)

    print("2. Loading exact EB/KDE densities & Round 24/25 learned non-diffusion / GDAE / multi-seed / t-sweep controls...", flush=True)
    eb_kde = _compute_same45k_eb_and_kde(Z_te_all, val_idx_0, os.path.join(ROOT, "results", "r23_same45k_densities.npz"))
    uncond_npz = dict(np.load(os.path.join(ROOT, "results", "r21_uncond_scores.npz")))
    r24_uncond = dict(np.load(os.path.join(ROOT, "results", "r24_uncond_controls.npz")))
    r25_gdae = dict(np.load(os.path.join(ROOT, "results", "r25_gdae_controls.npz")))

    out5, se5, _ = analyze_regime("online_500", static_fam, same45k_fam, eb_kde, low_stats, uncond_npz, r24_uncond, r25_gdae, max_cos_45k, ann_data, 5, extract_case_studies=False)
    out2, se2, case_studies = analyze_regime("online_2000", static_fam, same45k_fam, eb_kde, low_stats, uncond_npz, r24_uncond, r25_gdae, max_cos_45k, ann_data, 5, extract_case_studies=True)

    grid_edges = _audit_grid_edges_fixed(out5["hyper_audit"], out2["hyper_audit"])
    out5["grid_edge_audit_pooled"] = grid_edges
    out2["grid_edge_audit_pooled"] = grid_edges

    for tag, obj in (("500", out5), ("2000", out2)):
        p = os.path.join(ROOT, "results", f"r25_c10_{tag}_complete.json")
        with open(p, "w") as f:
            json.dump(obj, f, indent=2)
        print(f"Saved {p} ({obj['elapsed_sec']}s)", flush=True)

    with open(os.path.join(ROOT, "results", "r25_fig2_exact_paired_se.json"), "w") as f:
        json.dump({"500": se5, "2000": se2}, f, indent=2)
    with open(os.path.join(ROOT, "results", "r25_case_studies.json"), "w") as f:
        json.dump(case_studies, f, indent=2)

    print("\n=== KEY ROUND 25 VERIFICATION SUMMARY ===")
    for tag, o in (("500", out5), ("2000", out2)):
        print(f"\n--- Regime {tag} ---")
        print("  Score rank corrs:", o["score_rank_corrs_uncond_cif45k"])
        print("  Single-estimator human entropy rho:", o["item_bootstrap"]["eq_uncond_cif45k_ent"])
        print("  Same-45k Learned Non-Diffusion + GDAE(sigma_100) + Joint Controls (single avg_cov_eq estimator):")
        for k in (
            "eq_uncond_cif45k_atyp", "eq_gdae100_atyp", "eq_gdae_clean_atyp",
            "eq_dae45_m0_atyp", "eq_dae45_m15_atyp", "eq_dae45_m25_atyp", "eq_dae45_m40_atyp",
            "eq_vae45_elbo_atyp", "eq_vae45_rec_atyp", "eq_exact_eb_t100_atyp",
            "eq_uncond_cif45k_given_eb100", "eq_uncond_cif45k_given_dae0", "eq_uncond_cif45k_given_dae25",
            "eq_uncond_cif45k_given_gdae100", "eq_gdae100_given_uncond_cif45k",
            "eq_uncond_cif45k_given_eb_dae_vae", "eq_uncond_cif45k_given_all_learned",
            "eq_uncond_cif45k_given_all_learned_gdae",
            "diff_uncond_minus_gdae100", "diff_uncond_minus_dae0", "diff_uncond_minus_dae25",
            "diff_gdae100_minus_eb100", "diff_gdae100_minus_dae25",
        ):
            ib = o["item_bootstrap"].get(k)
            iab = o["item_annotator_bootstrap"].get(k)
            print(f"    {k:40s} | item: {ib} | ia: {iab}")
    print("\nCase Studies Summary:", json.dumps({
        "base_rates": case_studies["base_rates_rescued"],
        "pool_stats": case_studies["thresholded_pool_rt_stats"],
        "all_10_n_slower": f"{case_studies['all_10_classes_n_slower']}/{case_studies['all_10_classes_total']}",
        "top3_classes": [d["class"] for d in case_studies["unbiased_familiarity_pairs"]],
        "rescued": [(d["true_class"], d["mlp_pred"], d["mlp_p_true"], d["hyb_p_true"]) for d in case_studies["rescued_prototype_misclassified"]],
    }, indent=2))


if __name__ == "__main__":
    main()
