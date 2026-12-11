"""Round 15 Track 2 Controls: Side-by-side 6-Pair ImageNet Learning Curves for Softmax, MLP, and Per-Class Autoencoder.

Uses IDENTICAL 6 pairs, 24 seeds/pair, and training orders as r14_sm98_curve_and_audit.json so we can
compare Diffusion, Per-Class Autoencoder (pure reconstruction, no noise), Softmax (zero-init & default),
and MLP directly on the same natural-photograph prototype-to-exception benchmark.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr, t as student_t, ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.run_r14_sm98_curve_and_audit import PAIRS, PASS_CKPTS, T_REF, _exact_binary_logodds, _holm, _summary  # noqa: E402
from scripts.run_r6_final_suite import make_sm98_trial_data  # noqa: E402


def _eval_binary_scores(sc: np.ndarray, refs: dict, y_te_t: np.ndarray, y_te_e: np.ndarray) -> dict:
    n_t = len(y_te_t)
    pr = (sc > 0).astype(np.int64)
    out = {
        "val_typ": float((pr[:n_t] == y_te_t).mean()),
        "val_exc": float((pr[n_t:] == y_te_e).mean()),
    }
    for rk, short in [("prototype", "proto"), ("gcm", "gcm"), ("nn1", "nn1")] + [(f"kde_t{tv}", f"kde_t{tv}") for tv in T_REF]:
        r_v = float(spearmanr(sc, refs[rk]).statistic)
        out[f"rho_{short}"] = 0.0 if math.isnan(r_v) else r_v
    return out


def _run_model_seed(kind: str, block, Z_q: np.ndarray, y_te_t, y_te_e, refs: dict, rng: np.random.Generator, dev: torch.device, seed: int) -> dict:
    torch.manual_seed(seed)
    X_q = torch.from_numpy(Z_q.astype(np.float32)).to(dev)
    res_p = {}
    if kind in ("softmax_zero", "softmax_rand", "mlp"):
        if kind == "mlp":
            net = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2)).to(dev)
            lr = 1e-3
        elif kind == "softmax_zero":
            net = nn.Linear(256, 2).to(dev)
            nn.init.zeros_(net.weight); nn.init.zeros_(net.bias)
            lr = 1e-3
        else:
            net = nn.Linear(256, 2).to(dev)
            lr = 3e-3
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()
        for p_idx in range(1, max(PASS_CKPTS) + 1):
            net.train()
            for idx in rng.permutation(len(block)):
                z, lab = block[int(idx)]
                xt = torch.from_numpy(np.asarray(z, dtype=np.float32)).unsqueeze(0).to(dev)
                yt = torch.tensor([0 if lab == "A" else 1], device=dev, dtype=torch.long)
                opt.zero_grad(set_to_none=True)
                loss_fn(net(xt), yt).backward()
                opt.step()
            if p_idx in PASS_CKPTS:
                net.eval()
                with torch.no_grad():
                    lg = net(X_q).cpu().numpy()
                res_p[str(p_idx)] = _eval_binary_scores(lg[:, 1] - lg[:, 0], refs, y_te_t, y_te_e)
    elif kind == "perclass_ae":
        # Two independent per-class autoencoders (256 -> 64 -> 256, zero noise, pure MSE reconstruction)
        aes = [nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 256)).to(dev) for _ in range(2)]
        opts = [torch.optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-4) for ae in aes]
        for p_idx in range(1, max(PASS_CKPTS) + 1):
            for ae in aes:
                ae.train()
            for idx in rng.permutation(len(block)):
                z, lab = block[int(idx)]
                ci = 0 if lab == "A" else 1
                xt = torch.from_numpy(np.asarray(z, dtype=np.float32)).unsqueeze(0).to(dev)
                opts[ci].zero_grad(set_to_none=True)
                ((aes[ci](xt) - xt) ** 2).mean().backward()
                opts[ci].step()
            if p_idx in PASS_CKPTS:
                mses = []
                for ci in range(2):
                    aes[ci].eval()
                    with torch.no_grad():
                        mses.append(((aes[ci](X_q) - X_q) ** 2).mean(dim=1).cpu().numpy())
                # Higher score for lower MSE: s_B - s_A = (-mse_B) - (-mse_A) = mse_A - mse_B
                res_p[str(p_idx)] = _eval_binary_scores(mses[0] - mses[1], refs, y_te_t, y_te_e)
    return res_p


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdm_eps, enc = load_rcg(dev, verbose=False)
    del enc
    ac_np = rdm_eps.scheduler.alphas_cumprod.cpu().numpy()
    del rdm_eps
    torch.cuda.empty_cache()

    v5 = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz"), allow_pickle=True))
    models = ("softmax_zero", "softmax_rand", "mlp", "perclass_ae")
    out = {"models": {}}

    for mname in models:
        pair_res = {}
        for pi, (fa, fb) in enumerate(PAIRS):
            pkey = f"{fa}_{fb}"
            seed_base = 70000 + pi * 100
            mkeys = ("val_typ", "val_exc", "rho_proto", "rho_gcm", "rho_nn1", "rho_kde_t100", "rho_kde_t700", "rho_kde_t800")
            rec = {str(p): {mk: [] for mk in mkeys} for p in PASS_CKPTS}
            for s in range(24):
                rng, block, Z_tr_a, Z_tr_b, _, _, Z_te_t, y_te_t, Z_te_e, y_te_e, _ = make_sm98_trial_data(v5, None, fa, fb, seed_base + s)
                Z_q = np.concatenate([Z_te_t, Z_te_e], axis=0)
                refs = _exact_binary_logodds(Z_tr_a, Z_tr_b, Z_q, ac_np, t_vals=T_REF)
                r_s = _run_model_seed(mname, block, Z_q, y_te_t, y_te_e, refs, rng, dev, seed_base + 500 + s)
                for p_str in [str(p) for p in PASS_CKPTS]:
                    for mk in mkeys:
                        rec[p_str][mk].append(r_s[p_str][mk])
            pair_res[pkey] = {p_str: {mk: _summary(mv) for mk, mv in md.items()} for p_str, md in rec.items()}

        agg = {}
        for p_str in [str(p) for p in PASS_CKPTS]:
            agg[p_str] = {
                mk: _summary([pair_res[f"{a}_{b}"][p_str][mk]["mean"] for a, b in PAIRS])
                for mk in ("val_typ", "val_exc", "rho_proto", "rho_gcm", "rho_nn1", "rho_kde_t100", "rho_kde_t700", "rho_kde_t800")
            }
        out["models"][mname] = {"pairs": pair_res, "aggregate_6pair": agg}
        print(f"\n=== [{mname}] 6-PAIR AGGREGATE ({time.time()-t0:.1f}s) ===", flush=True)
        for p_str in [str(p) for p in PASS_CKPTS]:
            a = agg[p_str]
            print(f"  P={int(p_str):2d}: typ={a['val_typ']['mean']:.3f} exc={a['val_exc']['mean']:.3f} | rho_proto={a['rho_proto']['mean']:.3f} rho_gcm={a['rho_gcm']['mean']:.3f} rho_kde100={a['rho_kde_t100']['mean']:.3f} rho_kde700={a['rho_kde_t700']['mean']:.3f}", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = os.path.join(ROOT, "results", "r15_sm98_controls.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
