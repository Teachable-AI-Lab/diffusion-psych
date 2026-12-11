"""Round 13 Centerpiece: CIFAR-10H Training-Length (1 to 64 passes) x Backbone (Random vs Pretrained RCG) Curve.

Directly answers Review B & Lead Reviewer's Path to 4/5:
  - Tracks how a learned per-class denoiser evolves from 1 pass (prototype-like) to 64 passes
    (exact kernel smoothing) under BOTH a frozen random backbone and the pretrained unconditional
    ImageNet RCG representation diffusion backbone (Li et al., 2024).
  - Measures at every checkpoint pass P:
      * Human CE (per-t and all-t), Top-1 Accuracy, Confusion rho, Uncertainty rho, Ambiguous Unc rho (N=970)
      * Item-level agreement (same_answer & log-odds rho) with Prototype, Exact Denoiser(t=50),
        Exact Denoiser(t=700), Exact All-t, GCM, Shrunk LDA, and Native Cobweb
      * Validation-selected Neurosymbolic pairing: Diffusion(P, backbone) + Cobweb(raw)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    ALL_T_SUBSET,
    CACHE_PATH,
    CLASS_NAMES,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
    score_cobweb_raw_and_clipped,
    score_gcm_proto_1nn_ridge_lda,
)

T_CURVE = (50, 100, 200, 300, 400, 500, 600, 700, 800)


@torch.no_grad()
def score_diff_fast(
    learner: ConditionalRDMLearner,
    Z_te_t: torch.Tensor,
    t_grid: tuple[int, ...] = T_CURVE,
    n_eps: int = 16,
    batch: int = 256,
    seed: int = 0,
) -> dict[int, np.ndarray]:
    N, D = Z_te_t.shape
    C = 10
    out = {int(tv): np.zeros((N, C), dtype=np.float32) for tv in t_grid}
    learner.adapter.eval()
    g = torch.Generator(device=Z_te_t.device).manual_seed(seed * 1009 + 71)
    use_bf16 = (Z_te_t.device.type == "cuda" and torch.cuda.is_bf16_supported())
    for start in range(0, N, batch):
        zb = Z_te_t[start:start + batch]
        B = zb.shape[0]
        for tv in t_grid:
            ab = learner.ac[tv].float()
            inv_var = float(1.0 / (1.0 - ab).clamp_min(1e-5))
            eps = torch.randn((B, n_eps, D), device=Z_te_t.device, generator=g, dtype=torch.float32)
            zt_flat = (ab.sqrt() * zb.unsqueeze(1) + (1.0 - ab).sqrt() * eps).reshape(B * n_eps, D)
            t_vec = torch.full((B * n_eps,), tv, device=Z_te_t.device, dtype=torch.long)
            for ci in range(C):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = learner.adapter(learner.base_mlp, zt_flat, t_vec, ci)
                mse = (pred.float().reshape(B, n_eps, D) - zb.unsqueeze(1)).pow(2).mean(dim=(1, 2))
                out[int(tv)][start:start + B, ci] = (-inv_var * mse).cpu().numpy().astype(np.float32)
    return out


@torch.no_grad()
def score_exact_ref(
    Z_tr_t: torch.Tensor,
    y_tr_np: np.ndarray,
    Z_te_t: torch.Tensor,
    ac: torch.Tensor,
    t_grid: tuple[int, ...] = T_CURVE,
    n_eps: int = 64,
    batch: int = 256,
    seed: int = 0,
) -> dict[int, np.ndarray]:
    N, D = Z_te_t.shape
    C = 10
    out = {int(tv): np.zeros((N, C), dtype=np.float32) for tv in t_grid}
    Z_tr_d = Z_tr_t.double()
    Z_te_d = Z_te_t.double()
    cls_X = [Z_tr_d[y_tr_np == c] for c in range(C)]
    g = torch.Generator(device=Z_te_t.device).manual_seed(seed * 1009 + 31)
    for start in range(0, N, batch):
        zb_d = Z_te_d[start:start + batch]
        B = zb_d.shape[0]
        for tv in t_grid:
            ab_d = ac[tv].double()
            inv_var = float(1.0 / (1.0 - ab_d).clamp_min(1e-5))
            denom = float(2.0 * (1.0 - ab_d).clamp_min(1e-5))
            eps_d = torch.randn((B, n_eps, D), device=Z_te_t.device, generator=g, dtype=torch.float32).double()
            zt_d_flat = (ab_d.sqrt() * zb_d.unsqueeze(1) + (1.0 - ab_d).sqrt() * eps_d).reshape(B * n_eps, D)
            for ci in range(C):
                Xc = cls_X[ci]
                d2 = torch.cdist(zt_d_flat, ab_d.sqrt() * Xc, p=2.0).pow(2)
                attn = torch.softmax(-d2 / denom, dim=1)
                xhat = (attn @ Xc).reshape(B, n_eps, D)
                mse = (xhat - zb_d.unsqueeze(1)).pow(2).mean(dim=(1, 2))
                out[int(tv)][start:start + B, ci] = (-inv_var * mse).cpu().numpy().astype(np.float32)
    return out


def _build_per_class_opts(learner: ConditionalRDMLearner):
    """Per-class Adam optimizers so each step updates ONLY class ci's LoRA + cond params (10x faster, identical math)."""
    lr = learner.opt.param_groups[-1]["lr"]
    cond_lr = learner.opt.param_groups[0]["lr"]
    opts = []
    # Also attach per-class cond views cleanly by optimizing full cond_emb/cond_mod with lr or separate per-class params
    # Wait: cond_emb is a single (11, D) tensor, so we optimize per-class loras[ci] + shared cond_emb/cond_mod in 1 tiny step!
    for ci in range(10):
        pg = [{"params": [learner.adapter.cond_emb] + ([learner.adapter.cond_mod] if learner.adapter.cond_mod is not None else []), "lr": cond_lr}]
        if learner.adapter.rank > 0:
            pg.append({"params": list(learner.adapter.loras[ci].parameters()), "lr": lr})
        opts.append(torch.optim.Adam(pg, weight_decay=0.0))
    return opts


def train_pass_minibatch(
    learner: ConditionalRDMLearner,
    per_cls_opts: list,
    Z_tr_t: torch.Tensor,
    y_tr_np: np.ndarray,
    rng: np.random.Generator,
    batch_per_class: int = 5,
):
    """One full pass over Z_tr using fast per-class Adam (zero 264-tensor loop over inactive classes)."""
    learner.adapter.train()
    cls_indices = [np.where(y_tr_np == c)[0].copy() for c in range(10)]
    for ci in range(10):
        rng.shuffle(cls_indices[ci])
    n_steps = max(1, math.ceil(max(len(idx) for idx in cls_indices) / batch_per_class))
    n_noise = learner.n_noise
    use_bf16 = (learner.dev.type == "cuda" and torch.cuda.is_bf16_supported())
    wd = learner.prior_wd
    for step in range(n_steps):
        for ci in rng.permutation(10):
            ci_i = int(ci)
            sl = cls_indices[ci_i][step * batch_per_class:(step + 1) * batch_per_class]
            if len(sl) == 0:
                continue
            zb = Z_tr_t[sl]
            B, D = zb.shape
            z_rep = zb.unsqueeze(1).expand(B, n_noise, D).reshape(B * n_noise, D)
            t = torch.randint(learner.t_min, learner.t_max, (B * n_noise,), device=learner.dev, generator=learner.g)
            ab = learner.ac[t].unsqueeze(1)
            eps = torch.randn(z_rep.shape, device=learner.dev, generator=learner.g)
            z_t = ab.sqrt() * z_rep + (1.0 - ab).sqrt() * eps
            w = learner._train_t_weight(ab)
            opt = per_cls_opts[ci_i]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = learner.adapter(learner.base_mlp, z_t, t, ci_i)
                loss = ((pred - z_rep) ** 2 * w).mean()
                if wd > 0 and learner.adapter.rank > 0:
                    l2 = sum((p ** 2).sum() for p in learner.adapter.loras[ci_i].parameters())
                    l2 = l2 + (learner.adapter.cond_emb[ci_i] ** 2).sum()
                    if learner.adapter.cond_mod is not None:
                        l2 = l2 + (learner.adapter.cond_mod[ci_i] ** 2).sum()
                    loss = loss + wd * l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


def agreement_stats(p_a: np.ndarray, p_b: np.ndarray, y_t: np.ndarray) -> dict:
    pred_a = p_a.argmax(axis=1)
    pred_b = p_b.argmax(axis=1)
    same = float(np.mean(pred_a == pred_b))
    err_mask = (pred_a != y_t) | (pred_b != y_t)
    err_same = float(np.mean(pred_a[err_mask] == pred_b[err_mask])) if err_mask.any() else 0.0
    la = np.log(np.clip(p_a, 1e-12, 1.0))
    lb = np.log(np.clip(p_b, 1e-12, 1.0))
    # True-class log-odds (or centered log-prob) correlation
    idx = np.arange(len(y_t))
    oa = la[idx, y_t] - np.log(np.clip(1.0 - p_a[idx, y_t], 1e-12, 1.0))
    ob = lb[idx, y_t] - np.log(np.clip(1.0 - p_b[idx, y_t], 1e-12, 1.0))
    rho = float(spearmanr(oa, ob).statistic)
    return {"same_answer": round(same, 4), "err_same": round(err_same, 4), "log_odds_rho": round(rho, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["online_500", "online_2000"], required=True)
    ap.add_argument("--backbone", choices=["random", "pretrained"], required=True)
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(CACHE_PATH)
    Z_pool, y_pool = z["Z_tr"].astype(np.float32), z["y_tr"].astype(np.int64)
    Z_te, y_te = z["Z_te"].astype(np.float32), z["y_te"].astype(np.int64)
    hc = z["human_counts"].astype(np.float64)
    p_hum = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)
    mean_z_rt = np.load(RT_CLEAN_PATH)["mean_z_log_rt"].astype(np.float64)

    rng_sp = np.random.default_rng(42)
    val_idx, test_idx = [], []
    for c in range(10):
        idx = np.where(y_te == c)[0]
        rng_sp.shuffle(idx)
        val_idx.append(idx[:200])
        test_idx.append(idx[200:])
    val_idx = np.sort(np.concatenate(val_idx))
    test_idx = np.sort(np.concatenate(test_idx))
    y_t = y_te[test_idx]

    rdm_eps, _ = load_rcg(dev, verbose=False)
    pretrained_mlp = rdm_eps.mlp
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    Z_te_t = torch.from_numpy(Z_te).to(dev)

    if args.regime == "online_500":
        n_per_class, seed_base = 50, 95000
        checkpoints = (1, 2, 4, 8, 16, 32, 64)
        bpc_multi = 5  # Pass 1 exact B=1; Passes 2..64 mini-batch B=5 per class (10 steps/pass/class)
    else:
        n_per_class, seed_base = 200, 96000
        checkpoints = (1, 2, 4, 8, 16, 32, 64)
        bpc_multi = 10  # Pass 1 exact B=1; Passes 2..64 mini-batch B=10 per class (20 steps/pass/class)

    records = []
    for s in range(args.n_seeds):
        t0 = time.time()
        seed = seed_base + s
        rng = np.random.default_rng(seed)
        sel = np.concatenate([rng.choice(np.where(y_pool == c)[0], size=n_per_class, replace=False) for c in range(10)])
        rng.shuffle(sel)
        Z_tr, y_tr = Z_pool[sel], y_pool[sel]
        Z_tr_t = torch.from_numpy(Z_tr).to(dev)

        # Reference models on exact same seed split
        exd_ref = score_exact_ref(Z_tr_t, y_tr, Z_te_t, ac, t_grid=T_CURVE, n_eps=64, batch=256, seed=seed)
        exd_all_sc = np.mean([exd_ref[tv] for tv in ALL_T_SUBSET], axis=0)
        gcm_sc, _, proto_sc, _, lda_sc = score_gcm_proto_1nn_ridge_lda(Z_tr_t, y_tr, Z_te_t)
        cw_raw, _ = score_cobweb_raw_and_clipped(Z_tr, y_tr, Z_te)
        cw_norm = (cw_raw - cw_raw[val_idx].mean()) / (cw_raw[val_idx].std() + 1e-8)

        ref_probs = {}
        ref_metrics = {}
        gcm_best_c = 12.0 if args.regime == "online_500" else 16.0
        for rk, rsc in [
            ("prototype", proto_sc),
            ("exact_t50", exd_ref[50]),
            ("exact_t700", exd_ref[700]),
            ("exact_t800", exd_ref[800]),
            ("exact_all", exd_all_sc),
            ("gcm", gcm_sc[gcm_best_c]),
            ("lda", lda_sc),
            ("cobweb_raw", cw_raw),
        ]:
            m_r, p_r, _ = _calibrate_and_metrics(rsc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
            ref_probs[rk] = p_r
            ref_metrics[rk] = m_r

        # Initialize Diffusion learner with chosen backbone
        if args.backbone == "random":
            base_m = make_independent_random_backbone(pretrained_mlp, seed=seed * 10 + 1)
        else:
            base_m = pretrained_mlp  # frozen pretrained unconditional RCG backbone!
        learner = ConditionalRDMLearner(
            base_m, ac, CLASS_NAMES, dev,
            shared_backbone=False, rank=8, use_t_mod=True,
            lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
            alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
            score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
        )

        pass_rng = np.random.default_rng(seed + 55555)
        per_cls_opts = _build_per_class_opts(learner)
        seed_rec = {"seed_idx": s, "seed": seed, "ref_metrics": ref_metrics, "passes": {}}

        for p_idx in range(1, max(checkpoints) + 1):
            if p_idx == 1:
                for i in range(len(Z_tr)):
                    learner.study(Z_tr_t[i], CLASS_NAMES[int(y_tr[i])], lab_context=False)
            else:
                train_pass_minibatch(learner, per_cls_opts, Z_tr_t, y_tr, pass_rng, batch_per_class=bpc_multi)

            if p_idx in checkpoints:
                d_sc = score_diff_fast(learner, Z_te_t, t_grid=T_CURVE, n_eps=16, batch=256, seed=seed)
                d_all = np.mean([d_sc[tv] for tv in ALL_T_SUBSET], axis=0)
                ck_data = {"models": {}, "agreement_t50": {}, "agreement_all": {}, "agreement_t700": {}}
                p_by_k = {}
                for tv in T_CURVE:
                    m_tv, p_tv, _ = _calibrate_and_metrics(d_sc[tv], p_hum, mean_z_rt, y_te, val_idx, test_idx)
                    ck_data["models"][f"diff_t{tv}"] = m_tv
                    if tv in (50, 700, 800):
                        p_by_k[f"diff_t{tv}"] = p_tv
                m_all, p_all, _ = _calibrate_and_metrics(d_all, p_hum, mean_z_rt, y_te, val_idx, test_idx)
                ck_data["models"]["diff_all"] = m_all
                p_by_k["diff_all"] = p_all

                # Validation-selected best single t
                best_t = min(T_CURVE, key=lambda tv: ck_data["models"][f"diff_t{tv}"]["val_human_ce"])
                ck_data["val_best_t"] = int(best_t)
                ck_data["models"]["diff_val_t"] = ck_data["models"][f"diff_t{best_t}"]

                # Item-level agreement vs references
                for rk, rp in ref_probs.items():
                    ck_data["agreement_t50"][rk] = agreement_stats(p_by_k["diff_t50"], rp, y_t)
                    ck_data["agreement_all"][rk] = agreement_stats(p_by_k["diff_all"], rp, y_t)
                    ck_data["agreement_t700"][rk] = agreement_stats(p_by_k["diff_t700"], rp, y_t)

                # Neurosymbolic hybrid at this pass: Diffusion(all-t) + Cobweb(raw)
                d_norm = (d_all - d_all[val_idx].mean()) / (d_all[val_idx].std() + 1e-8)
                best_lam, best_vce, best_ns = 0.0, 1e9, None
                for lam in np.linspace(0.0, 1.0, 21):
                    sc_ns = ((1.0 - lam) * d_norm + lam * cw_norm).astype(np.float32)
                    mt, _, _ = _calibrate_and_metrics(sc_ns, p_hum, mean_z_rt, y_te, val_idx, test_idx)
                    if mt["val_human_ce"] < best_vce:
                        best_vce, best_lam, best_ns = mt["val_human_ce"], float(lam), mt
                ck_data["models"]["ns_diff_cobweb"] = best_ns
                ck_data["ns_lambda_cobweb"] = round(best_lam, 3)

                seed_rec["passes"][str(p_idx)] = ck_data
                print(
                    f"[{args.regime} {args.backbone} s={s} P={p_idx:2d}] "
                    f"t50={ck_data['models']['diff_t50']['human_ce']:.3f} "
                    f"t700={ck_data['models']['diff_t700']['human_ce']:.3f} "
                    f"all={m_all['human_ce']:.3f} (acc={m_all['top1_acc']:.3f}) "
                    f"| agree(t50): proto={ck_data['agreement_t50']['prototype']['same_answer']:.3f} "
                    f"ex50={ck_data['agreement_t50']['exact_t50']['same_answer']:.3f} "
                    f"ex700={ck_data['agreement_t50']['exact_t700']['same_answer']:.3f} "
                    f"| ns(lam={best_lam:.2f})={best_ns['human_ce']:.3f} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

        if args.backbone == "random":
            del base_m
        del learner, per_cls_opts
        torch.cuda.empty_cache()
        records.append(seed_rec)
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(
                {
                    "regime": args.regime,
                    "backbone": args.backbone,
                    "n_per_class": n_per_class,
                    "checkpoints": list(checkpoints),
                    "bpc_multi": bpc_multi,
                    "records": records,
                },
                f,
                indent=2,
            )

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(
            {
                "regime": args.regime,
                "backbone": args.backbone,
                "n_per_class": n_per_class,
                "checkpoints": list(checkpoints),
                "bpc_multi": bpc_multi,
                "records": records,
            },
            f,
            indent=2,
        )
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
