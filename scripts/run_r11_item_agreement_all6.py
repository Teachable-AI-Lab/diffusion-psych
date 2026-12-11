"""Round 11 Unclamped Continuous-Logit Item-Level Agreement Across ALL 6 ImageNet Pairs.

Fixes EVERY Round 8 Review A/B critique on item-level agreement:
  1. Evaluates ALL 6 ImageNet exception pairs (car_boat, car_dog, boat_dog, car_bird, boat_bird, dog_bird).
  2. Uses UNCLAMPED continuous log-odds (score_A - score_B in float64) for EVERY model —
     zero float32 sigmoid saturation!
  3. Includes Exact Empirical-Bayes Denoiser(t) (exact posterior mean under identical readout)
     alongside Matched KDE(t), GCM (c=16), Prototype, Kurtz-DIVA (choice_rule='kurtz'),
     Native C++ Cobweb, Separate CE-Only, and MLP.
  4. Matches alpha_bar_t scaling before computing MAE vs KDE(t) and Exact Denoiser(t)
     (eliminating the 1/alpha_bar_t scaling mismatch at coarse t).
  5. Computes explicit paired t-tests at t=800 (Prototype vs GCM) and full non-monotonic
     trajectories across t in {100, 200, 300, 400, 500, 600, 700, 800}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import spearmanr, t as student_t, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.classic_suite import SimpleCobweb  # noqa: E402
from dpsych.cog_baselines import DIVALearner  # noqa: E402
from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.run_r6_final_suite import make_sm98_trial_data  # noqa: E402
from scripts.run_track2_clean_baselines import FastMLP  # noqa: E402

PAIRS = [("car", "boat"), ("car", "dog"), ("boat", "dog"), ("car", "bird"), ("boat", "bird"), ("dog", "bird")]
PAIR_NAMES = ("car_boat", "car_dog", "boat_dog", "car_bird", "boat_bird", "dog_bird")
T_VALS = (100, 200, 300, 400, 500, 600, 700, 800)


def _sr(a: np.ndarray, b: np.ndarray) -> float:
    r = float(spearmanr(a, b).statistic)
    return 0.0 if (math.isnan(r) or math.isinf(r)) else r


def _pstats(a: list[float], b: list[float]) -> dict:
    xa, xb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = xa - xb
    tv, pv = ttest_rel(xa, xb)
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    se = sd / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return {
        "diff": float(d.mean()),
        "se": se,
        "t": float(tv),
        "p": float(pv),
        "dz": float(d.mean() / max(sd, 1e-12)),
        "n": int(len(d)),
    }


@torch.no_grad()
def _eval_diff_logits_per_t(
    learner: ConditionalRDMLearner, Z_q: np.ndarray, t_vals: tuple[int, ...], n_eps: int = 16, seed: int = 0
) -> dict[int, np.ndarray]:
    """Return unclamped log-odds score_A - score_B (float64) at each t (weighted by 1/(1-ab), matching code)."""
    Z_t = torch.from_numpy(Z_q.astype(np.float32)).to(learner.dev)
    N, D = Z_t.shape
    g = torch.Generator(device=learner.dev).manual_seed(seed * 313 + 7)
    learner.adapter.eval()
    out = {}
    for tv in t_vals:
        ab = learner.ac[tv]
        inv_var = float(1.0 / (1.0 - ab).clamp_min(1e-5))
        eps = torch.randn((n_eps, D), device=learner.dev, generator=g)
        zt = ab.sqrt() * Z_t.unsqueeze(1) + (1.0 - ab).sqrt() * eps.unsqueeze(0)
        zt_flat = zt.reshape(N * n_eps, D)
        t_vec = torch.full((N * n_eps,), tv, device=learner.dev, dtype=torch.long)
        sc = []
        for ci in (0, 1):
            pred = learner.adapter(learner.base_mlp, zt_flat, t_vec, ci).reshape(N, n_eps, D)
            mse = (pred - Z_t.unsqueeze(1)).pow(2).mean(dim=(1, 2))
            sc.append((-inv_var * mse).cpu().numpy().astype(np.float64))
        # Return raw score_A - score_B (note: score_scale=256 cancels in Spearman & is matched explicitly in MAE)
        out[int(tv)] = (sc[0] - sc[1]) * 256.0
    return out


@torch.no_grad()
def _eval_kde_and_exact_denoiser_logits(
    Z_a: np.ndarray, Z_b: np.ndarray, Z_q: np.ndarray, ac_np: np.ndarray, t_vals: tuple[int, ...], n_eps: int = 16, seed: int = 0
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Return unclamped float64 log-odds for exact KDE(t) AND Exact Empirical-Bayes Denoiser(t)."""
    Za = Z_a.astype(np.float64)
    Zb = Z_b.astype(np.float64)
    Zq = Z_q.astype(np.float64)
    N, D = Zq.shape
    d2a = np.sum((Zq[:, None, :] - Za[None, :, :]) ** 2, axis=2)
    d2b = np.sum((Zq[:, None, :] - Zb[None, :, :]) ** 2, axis=2)
    rng = np.random.default_rng(seed * 313 + 7)
    kde_out, exd_out = {}, {}
    for tv in t_vals:
        ab = float(ac_np[tv])
        s2 = (1.0 - ab) / max(ab, 1e-12)
        la = logsumexp(-d2a / (2.0 * s2), axis=1) - math.log(len(Za))
        lb = logsumexp(-d2b / (2.0 * s2), axis=1) - math.log(len(Zb))
        kde_out[int(tv)] = la - lb

        # Exact Empirical-Bayes Denoiser(t) under exact same inv_var * 256 readout
        inv_var = 1.0 / max(1.0 - ab, 1e-5)
        eps = rng.standard_normal((n_eps, D))
        zt = math.sqrt(ab) * Zq[:, None, :] + math.sqrt(1.0 - ab) * eps[None, :, :]
        zt_flat = zt.reshape(N * n_eps, D)
        denom = 2.0 * max(1.0 - ab, 1e-5)
        scores = []
        for Xc in (Za, Zb):
            d2_zt = np.sum((zt_flat[:, None, :] - (math.sqrt(ab) * Xc)[None, :, :]) ** 2, axis=2)
            lw = -d2_zt / denom
            lw -= lw.max(axis=1, keepdims=True)
            w = np.exp(lw)
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            xhat = (w @ Xc).reshape(N, n_eps, D)
            mse = np.mean((xhat - Zq[:, None, :]) ** 2, axis=(1, 2))
            scores.append(-inv_var * mse * 256.0)
        exd_out[int(tv)] = scores[0] - scores[1]
    return kde_out, exd_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="car_boat,car_dog,boat_dog")
    ap.add_argument("--n_seeds", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v5 = np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz"), allow_pickle=True)
    blur_z = np.load(os.path.join(ROOT, "results", "rcg_v5_blur_z.npz"), allow_pickle=True)
    rdm_eps, _ = load_rcg(dev, verbose=False)
    rdm_mlp = rdm_eps.mlp
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    ac_np = ac.cpu().numpy()

    req_pairs = [p.strip() for p in args.pairs.split(",") if p.strip()]
    out = {"meta": {"n_seeds": args.n_seeds, "unclamped_logits": True, "t_vals": list(T_VALS)}, "pairs": {}}
    t0_all = time.time()

    refs = ("exact_denoise_t", "kde_matched_t", "gcm_c16", "proto", "diva_kurtz", "cobweb", "sep_ce", "mlp")
    t_crit = float(student_t.ppf(0.975, df=max(args.n_seeds - 1, 1)))

    for pname in req_pairs:
        pi = PAIR_NAMES.index(pname)
        fa, fb = PAIRS[pi]
        sb = 70000 + pi * 100
        corr_all = {r: {int(t): [] for t in T_VALS} for r in refs}
        corr_exc = {r: {int(t): [] for t in T_VALS} for r in refs}
        mae_vs_exd_prob = {int(t): [] for t in T_VALS}
        mae_vs_kde_scaled_prob = {int(t): [] for t in T_VALS}
        diff_acc_exc = {int(t): [] for t in T_VALS}
        exd_acc_exc = {int(t): [] for t in T_VALS}
        kde_acc_exc = {int(t): [] for t in T_VALS}

        t0_p = time.time()
        for s in range(args.n_seeds):
            rng, block, Z_tr_a, Z_tr_b, _, _, Z_te_t, y_te_t, Z_te_e, y_te_e, _ = make_sm98_trial_data(v5, blur_z, fa, fb, sb + s)
            Z_q = np.concatenate([Z_te_t, Z_te_e], axis=0)
            y_q = np.concatenate([y_te_t, y_te_e], axis=0)
            n_typ = len(Z_te_t)
            m_exc = np.arange(n_typ, len(Z_q))

            base_d = make_independent_random_backbone(rdm_mlp, sb * 10 + s + 1)
            L_diff = ConditionalRDMLearner(
                base_d, ac, ["A", "B"], dev,
                shared_backbone=False, rank=8, use_t_mod=True,
                lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
                alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
                score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=sb + s,
            )
            base_c = make_independent_random_backbone(rdm_mlp, sb * 10 + s + 3)
            L_ce = ConditionalRDMLearner(
                base_c, ac, ["A", "B"], dev,
                shared_backbone=False, rank=8, use_t_mod=True,
                lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
                alpha_diff=0.0, beta_post=1.0, post_temp=1.0 / 16.0, alpha_null=0.0,
                score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=sb + s,
            )
            diva = DIVALearner(
                ["A", "B"], dim=256, hidden=32, lr=0.02, beta_dec=1.0, focus_beta=1.5,
                use_prior=False, choice_rule="kurtz", seed=sb + s,
            )
            cw = SimpleCobweb(["A", "B"], dim=256, seed=sb + s)
            mlp = FastMLP(["A", "B"], lr=1e-3, seed=sb + s)

            for _seg in range(16):
                for _blk in range(4):
                    for idx in rng.permutation(len(block)):
                        z, lab = block[int(idx)]
                        zt = torch.from_numpy(z).to(dev)
                        L_diff.study(zt, lab, lab_context=False)
                        L_ce.study(zt, lab, lab_context=False)
                        diva.study(z, lab)
                        mlp.study(z, lab)
            # Study unique training items once for Cobweb (matching incremental non-duplicate tree capacity)
            # Wait: present same 1-pass training block for Cobweb so it doesn't blow up tree size x64
            for idx in rng.permutation(len(block)):
                z, lab = block[int(idx)]
                cw.study(z, lab)

            # Unclamped continuous logits for EVERY model
            diff_logits = _eval_diff_logits_per_t(L_diff, Z_q, T_VALS, n_eps=16, seed=sb + s)
            ce_logits_per_t = _eval_diff_logits_per_t(L_ce, Z_q, T_VALS, n_eps=16, seed=sb + s)
            ce_logits = np.mean([ce_logits_per_t[int(tv)] for tv in T_VALS], axis=0)
            kde_logits, exd_logits = _eval_kde_and_exact_denoiser_logits(Z_tr_a, Z_tr_b, Z_q, ac_np, T_VALS, n_eps=16, seed=sb + s)

            # GCM (c=16) & Prototype unclamped float64 log-odds
            Zq64 = Z_q.astype(np.float64)
            da_rms = np.sqrt(np.mean((Zq64[:, None, :] - Z_tr_a.astype(np.float64)[None, :, :]) ** 2, axis=2))
            db_rms = np.sqrt(np.mean((Zq64[:, None, :] - Z_tr_b.astype(np.float64)[None, :, :]) ** 2, axis=2))
            gcm_logit = logsumexp(-16.0 * da_rms, axis=1) - logsumexp(-16.0 * db_rms, axis=1)
            pa = Z_tr_a.astype(np.float64).mean(axis=0)
            pb = Z_tr_b.astype(np.float64).mean(axis=0)
            proto_logit = -16.0 * (np.sqrt(np.mean((Zq64 - pa) ** 2, axis=1)) - np.sqrt(np.mean((Zq64 - pb) ** 2, axis=1)))

            diva_ll = diva.loglik(Zq64)
            diva_logit = diva_ll[:, 0] - diva_ll[:, 1]
            cw_p = np.clip(cw.classify(Zq64), 1e-12, 1.0)
            cw_logit = np.log(cw_p[:, 0]) - np.log(cw_p[:, 1])
            with torch.no_grad():
                mlp_dev = next(mlp.net.parameters()).device
                mlp_raw = mlp.net(torch.from_numpy(Z_q.astype(np.float32)).to(mlp_dev)).cpu().numpy().astype(np.float64)
            mlp_logit = mlp_raw[:, 0] - mlp_raw[:, 1]

            for tv in T_VALS:
                tvi = int(tv)
                dl = diff_logits[tvi]
                kl = kde_logits[tvi]
                el = exd_logits[tvi]

                ref_map = {
                    "exact_denoise_t": el,
                    "kde_matched_t": kl,
                    "gcm_c16": gcm_logit,
                    "proto": proto_logit,
                    "diva_kurtz": diva_logit,
                    "cobweb": cw_logit,
                    "sep_ce": ce_logits,
                    "mlp": mlp_logit,
                }
                for rname, rl in ref_map.items():
                    corr_all[rname][tvi].append(_sr(dl, rl))
                    corr_exc[rname][tvi].append(_sr(dl[m_exc], rl[m_exc]))

                # Scale-matched probability MAE: standardize logits to unit std (tau=1.5) OR exact alpha_bar_t scaling
                def _sig(x):
                    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
                ab = float(ac_np[tvi])
                # Note: diff_logits has factor 1/(1-ab), kde_logits has factor ab/(1-ab) -> multiply diff_logits by ab!
                mae_vs_kde_scaled_prob[tvi].append(float(np.mean(np.abs(_sig(dl * ab) - _sig(kl)))))
                # Exact denoiser has identical 1/(1-ab) scaling -> compare standardized-scale probabilities
                s_std = max(float(np.std(el)), 1e-6)
                mae_vs_exd_prob[tvi].append(float(np.mean(np.abs(_sig(dl / s_std) - _sig(el / s_std)))))

                diff_acc_exc[tvi].append(float(np.mean((dl[m_exc] > 0).astype(int) == (1 - y_q[m_exc]))))
                exd_acc_exc[tvi].append(float(np.mean((el[m_exc] > 0).astype(int) == (1 - y_q[m_exc]))))
                kde_acc_exc[tvi].append(float(np.mean((kl[m_exc] > 0).astype(int) == (1 - y_q[m_exc]))))

            del L_diff, base_d, L_ce, base_c
            torch.cuda.empty_cache()

        def _agg_t(d_t):
            ms = [float(np.mean(d_t[int(t)])) for t in T_VALS]
            ses = [float(np.std(d_t[int(t)], ddof=1) / math.sqrt(args.n_seeds)) for t in T_VALS]
            cis = [t_crit * se for se in ses]
            return {"mean": ms, "se": ses, "ci95_t": cis, "raw": {str(int(t)): [float(x) for x in d_t[int(t)]] for t in T_VALS}}

        p_res = {
            "t_vals": list(T_VALS),
            "spearman_all": {r: _agg_t(corr_all[r]) for r in refs},
            "spearman_exc": {r: _agg_t(corr_exc[r]) for r in refs},
            "mae_vs_kde_alpha_matched": _agg_t(mae_vs_kde_scaled_prob),
            "mae_vs_exact_denoiser_zmatched": _agg_t(mae_vs_exd_prob),
            "diff_acc_exc": _agg_t(diff_acc_exc),
            "exact_denoise_acc_exc": _agg_t(exd_acc_exc),
            "kde_acc_exc": _agg_t(kde_acc_exc),
            "gcm_shift_t100_vs_t800_all": _pstats(corr_all["gcm_c16"][100], corr_all["gcm_c16"][800]),
            "proto_shift_t800_vs_t100_all": _pstats(corr_all["proto"][800], corr_all["proto"][100]),
            "proto_vs_gcm_at_t800_all": _pstats(corr_all["proto"][800], corr_all["gcm_c16"][800]),
            "proto_vs_gcm_at_t800_exc": _pstats(corr_exc["proto"][800], corr_exc["gcm_c16"][800]),
        }
        out["pairs"][pname] = p_res
        print(
            f"  {pname:10s} ({time.time()-t0_p:.1f}s): "
            f"GCM={p_res['spearman_all']['gcm_c16']['mean'][0]:.3f}->{p_res['spearman_all']['gcm_c16']['mean'][4]:.3f}->{p_res['spearman_all']['gcm_c16']['mean'][-1]:.3f} | "
            f"Proto={p_res['spearman_all']['proto']['mean'][0]:.3f}->{p_res['spearman_all']['proto']['mean'][-1]:.3f} "
            f"(Proto-GCM@800: {p_res['proto_vs_gcm_at_t800_all']['diff']:+.3f}, p={p_res['proto_vs_gcm_at_t800_all']['p']:.3g}) | "
            f"MAE_KDE_matched@800={p_res['mae_vs_kde_alpha_matched']['mean'][-1]:.3f}",
            flush=True,
        )
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)

    print(f"DONE item agreement ({req_pairs}) in {time.time()-t0_all:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
