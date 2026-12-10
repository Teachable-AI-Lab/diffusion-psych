"""STRICTLY DEV-ONLY Pilot: Test Pure-Gen I-MMSE Attention on 256-D MoCo-v3 ImageNet Dev Pool.

Uses ONLY the old pilot pool (rcg_track2_pools.npz — strictly 0/480 overlap with v5 confirmatory!).
Tests immse_eta in {0.0, 1.0, 2.0, 3.0} on SM98 Car-Boat + HC84 No-FB (N=8 seeds) to check whether
pure generative I-MMSE dimension attention boosts naturalistic 256-D performance before freezing!
"""
from __future__ import annotations

import json
import os
import time
from itertools import permutations

import numpy as np
import torch

from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone
from dpsych.rcg_adapter import load_rcg

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PILOT_NPZ = os.path.join(ROOT, "results", "rcg_track2_pools.npz")


def hungarian_acc(y_true, y_pred, k=3):
    best = 0.0
    for perm in permutations(range(k)):
        best = max(best, float(np.mean([perm[p] == t for p, t in zip(y_pred, y_true)])))
    return best


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdm_eps, _ = load_rcg(dev, verbose=False)
    base_mlp = rdm_eps.mlp
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    pool = np.load(PILOT_NPZ)

    cars = ["sports car", "minivan", "limousine", "jeep", "cab"]
    boats = ["container ship", "lifeboat", "speedboat", "yawl", "schooner"]
    hc_cls = ["sports car", "golden retriever", "Persian cat"]

    out = {"sm98_dev_cb": {}, "hc84_dev": {}}
    for eta in (0.0, 1.0, 2.0, 3.5):
        # 1. SM98 Car-Boat dev (N=8 seeds)
        exc_fin, typ_fin, exc_s1 = [], [], []
        for s in range(8):
            rng = np.random.default_rng(700 + s)
            bm = make_independent_random_backbone(base_mlp, seed=9000 + s)
            m = ConditionalRDMLearner(
                bm, ac, ("A", "B"), dev, shared_backbone=False, rank=8, use_t_mod=True,
                lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
                alpha_diff=1.0, beta_post=0.0, score_scale=256.0, score_reduction="mean",
                alpha_null=0.5 if eta > 0 else 0.0, immse_eta=eta, immse_ema=0.04, immse_floor=0.02,
                use_prior=False, seed=700 + s,
            )
            # Car typicals (4 classes) + Boat exception (schooner); Boat typicals (4) + Car exception (cab)
            tr_a_typ = np.concatenate([pool[f"tr::{c}"][:5] for c in cars[:4]], axis=0)
            tr_a_exc = pool[f"tr::{boats[4]}"][:4]
            tr_b_typ = np.concatenate([pool[f"tr::{c}"][:5] for c in boats[:4]], axis=0)
            tr_b_exc = pool[f"tr::{cars[4]}"][:4]
            va_typ_X = np.concatenate([pool[f"va::{c}"][:5] for c in cars[:4] + boats[:4]], axis=0)
            va_typ_y = np.array([0] * 20 + [1] * 20)
            va_exc_X = np.concatenate([pool[f"va::{boats[4]}"][:10], pool[f"va::{cars[4]}"][:10]], axis=0)
            va_exc_y = np.array([0] * 10 + [1] * 10)
            items = [(x, "A") for x in tr_a_typ] + [(x, "A") for x in tr_a_exc] + [(x, "B") for x in tr_b_typ] + [(x, "B") for x in tr_b_exc]
            for seg in range(16):
                for idx in rng.permutation(len(items)):
                    m.study(torch.from_numpy(items[int(idx)][0]), items[int(idx)][1])
                if seg == 0:
                    pe = np.argmax(m.classify(torch.from_numpy(va_exc_X)), axis=1)
                    exc_s1.append(float(np.mean(pe == va_exc_y)))
            pt = np.argmax(m.classify(torch.from_numpy(va_typ_X)), axis=1)
            pe = np.argmax(m.classify(torch.from_numpy(va_exc_X)), axis=1)
            typ_fin.append(float(np.mean(pt == va_typ_y)))
            exc_fin.append(float(np.mean(pe == va_exc_y)))

        # 2. HC84 No-FB dev (N=8 seeds, 3 epochs)
        hc_accs = []
        for s in range(8):
            rng = np.random.default_rng(800 + s)
            bm = make_independent_random_backbone(base_mlp, seed=9500 + s)
            m = ConditionalRDMLearner(
                bm, ac, ("0", "1", "2"), dev, shared_backbone=False, rank=8, use_t_mod=True,
                lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
                alpha_diff=1.0, beta_post=0.0, score_scale=256.0, score_reduction="mean",
                alpha_null=0.5 if eta > 0 else 0.0, immse_eta=eta, immse_ema=0.05, immse_floor=0.02,
                use_prior=False, em_temp=1.0, seed=800 + s,
            )
            X_tr = np.concatenate([pool[f"tr::{c}"][:6] for c in hc_cls], axis=0)
            X_va = np.concatenate([pool[f"va::{c}"][:10] for c in hc_cls], axis=0)
            y_va = np.array([0] * 10 + [1] * 10 + [2] * 10)
            order0 = [0, 6, 12] + [i for i in range(18) if i not in (0, 6, 12)]
            for ep in range(3):
                ord_ep = order0 if ep == 0 else rng.permutation(18).tolist()
                for idx in ord_ep:
                    m.study(torch.from_numpy(X_tr[idx]), None)
            preds = np.argmax(m.classify(torch.from_numpy(X_va)), axis=1)
            hc_accs.append(hungarian_acc(y_va, preds, k=3))

        print(f"DEV 256-D eta={eta:.1f} | SM98 exc s1={np.mean(exc_s1):.3f} fin={np.mean(exc_fin):.3f} typ={np.mean(typ_fin):.3f} | HC84 nofb={np.mean(hc_accs):.3f}", flush=True)
        out["sm98_dev_cb"][f"eta_{eta}"] = {"s1": float(np.mean(exc_s1)), "exc_fin": float(np.mean(exc_fin)), "typ_fin": float(np.mean(typ_fin))}
        out["hc84_dev"][f"eta_{eta}"] = {"nofb": float(np.mean(hc_accs))}

    with open(os.path.join(ROOT, "results", "pilot_immse_imagenet_dev.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"DONE pilot_immse_imagenet_dev in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
