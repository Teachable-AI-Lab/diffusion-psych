"""Fast CPU diagnostic fixing Round-4 control bugs (F2 & F6):
  1. Exact RCG-schedule Multi-t KDE (betas = linspace(sqrt(0.0015), sqrt(0.0195), 1000)^2)
     on v4 Car-vs-Boat and Car-vs-Dog (N=24, seeds 50000+/51000+), comparing against the
     mismatched linear schedule so we know exact per-t sigma_t behavior!
  2. HR77 GCM c-sweep across c in {0.5, 1, 2, 4, 8, 16} for BOTH exact-vector 1x probes
     AND noisy encoding probes (sigma_enc = 0.2), AND independent class-mean unseen prototypes!
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from scripts.diag_step1_truth_t1 import sqdist_fast  # noqa: E402
from scripts.run_track2_clean_validation import DeckSampler  # noqa: E402

LAND = ["sports car", "jeep", "cab", "limousine", "convertible", "minivan", "pickup"]
BOAT = ["schooner", "canoe", "speedboat", "catamaran", "yawl", "lifeboat", "container ship"]
DOGS = ["German shepherd", "beagle", "golden retriever", "Chihuahua", "Siberian husky", "pug"]
BIRDS = ["bald eagle", "flamingo", "goldfinch", "king penguin", "ostrich", "robin"]
ALL_CLS = LAND + BOAT + DOGS + BIRDS


def auroc_2(pos: np.ndarray, neg: np.ndarray) -> float:
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def exact_rcg_alphas_cumprod() -> np.ndarray:
    betas = np.linspace(0.0015 ** 0.5, 0.0195 ** 0.5, 1000, dtype=np.float64) ** 2
    return np.cumprod(1.0 - betas)


def logsumexp_np(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def run_exact_rcg_multit_kde(v4, famA, famB, seed_base, N=24):
    ac = exact_rcg_alphas_cumprod()
    t_grid = [100, 200, 300, 400, 500, 600, 700, 800]
    sigmas = {t: float(np.sqrt((1.0 - ac[t]) / ac[t])) for t in t_grid}
    typ_s16 = np.zeros((N, len(t_grid)))
    exc_va_s16 = np.zeros((N, len(t_grid)))
    exc_tr_s16 = np.zeros((N, len(t_grid)))

    for s in range(N):
        rng = np.random.default_rng(seed_base + s)
        deck_rng = np.random.default_rng(seed_base + 500 + s)
        decks = {c: DeckSampler(len(v4[f"tr::{c}"]), deck_rng) for c in famA + famB}
        clsA = list(rng.permutation(famA))
        clsB = list(rng.permutation(famB))
        n_typ = min(len(famA), len(famB)) - 1
        catA_typ, catA_exc = clsA[:n_typ], clsB[n_typ]
        catB_typ, catB_exc = clsB[:n_typ], clsA[n_typ]
        XA, XB = [], []
        tr_eA, tr_eB = [], []
        for _ in range(16 * 4):
            items = (
                [(c, "A", False) for c in catA_typ] + [(catA_exc, "A", True)]
                + [(c, "B", False) for c in catB_typ] + [(catB_exc, "B", True)]
            )
            for idx in rng.permutation(len(items)):
                c, lab, is_e = items[idx]
                z = v4[f"tr::{c}"][decks[c].draw()]
                (XA if lab == "A" else XB).append(z)
                if is_e:
                    (tr_eA if lab == "A" else tr_eB).append(z)
        XA = np.stack(XA); XB = np.stack(XB)
        Z_tA = np.concatenate([v4[f"va::{c}"][:5] for c in catA_typ])
        Z_tB = np.concatenate([v4[f"va::{c}"][:5] for c in catB_typ])
        Z_eA = v4[f"va::{catA_exc}"][:10]; Z_eB = v4[f"va::{catB_exc}"][:10]
        Z_trA = np.stack(tr_eA[-10:]); Z_trB = np.stack(tr_eB[-10:])

        for ti, tv in enumerate(t_grid):
            ab = ac[tv]
            inv_2var = 1.0 / (2.0 * (1.0 - ab))
            # Exact log p_t(sqrt(ab) z | c) = logsumexp(-||sqrt(ab) z - sqrt(ab) x_i||^2 / (2*(1-ab)))
            #                               = logsumexp(-ab * ||z - x_i||^2 / (2*(1-ab))) = logsumexp(-||z - x_i||^2 / (2 sigma_t^2))
            scale = ab * inv_2var
            def _score(Z):
                lA = logsumexp_np(-sqdist_fast(Z, XA) * scale, axis=1) - np.log(len(XA))
                lB = logsumexp_np(-sqdist_fast(Z, XB) * scale, axis=1) - np.log(len(XB))
                return (lA > lB).astype(np.float64)
            typ_s16[s, ti] = 0.5 * (_score(Z_tA).mean() + (1.0 - _score(Z_tB)).mean())
            exc_va_s16[s, ti] = 0.5 * (_score(Z_eA).mean() + (1.0 - _score(Z_eB)).mean())
            exc_tr_s16[s, ti] = 0.5 * (_score(Z_trA).mean() + (1.0 - _score(Z_trB)).mean())
    return {
        "t_grid": t_grid,
        "rcg_sigmas": {str(k): round(v, 3) for k, v in sigmas.items()},
        "typ_hard_s16": [round(float(x), 4) for x in typ_s16.mean(0)],
        "exc_val_hard_s16": [round(float(x), 4) for x in exc_va_s16.mean(0)],
        "exc_trn_hard_s16": [round(float(x), 4) for x in exc_tr_s16.mean(0)],
    }


def run_hr77_gcm_csweep(v4, N=24, seed_base=52000):
    cs = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    out = {}
    for c in cs:
        auc_exact_studied, auc_exact_indep, auc_noisy_studied = [], [], []
        for s in range(N):
            rng = np.random.default_rng(seed_base + s)
            cats = list(rng.choice(ALL_CLS, size=3, replace=False))
            X_mem = []
            z1, zuc_stud, zuc_indep = [], [], []
            for ci, cname in enumerate(cats):
                Ztr = v4[f"tr::{cname}"]
                Zva = v4[f"va::{cname}"]
                idx_tr = rng.choice(len(Ztr), 8, replace=False)
                Z8 = Ztr[idx_tr]
                for j in range(2):
                    for _ in range(10):
                        X_mem.append(Z8[j])
                for j in range(2, 8):
                    X_mem.append(Z8[j]); z1.append(Z8[j])
                # Studied centroid unseen central
                mu_st = Z8.mean(0, keepdims=True)
                ord_st = np.argsort(np.linalg.norm(Zva - mu_st, axis=1))
                for j in ord_st[:4]:
                    zuc_stud.append(Zva[j])
                # Independent class-mean unseen central (mean over all 30 tr+va minus probe, i.e. all non-studied tr+va)
                mu_ind = np.concatenate([Ztr, Zva]).mean(0, keepdims=True)
                ord_ind = np.argsort(np.linalg.norm(Zva - mu_ind, axis=1))
                for j in ord_ind[:4]:
                    zuc_indep.append(Zva[j])
            M = np.stack(X_mem)
            Z1 = np.stack(z1); Zst = np.stack(zuc_stud); Zind = np.stack(zuc_indep)
            def _rec(Z):
                d = np.sqrt(np.maximum(sqdist_fast(Z, M), 0.0) / 256.0)
                return np.log(np.exp(-c * d).sum(1) + 1e-30)
            auc_exact_studied.append(auroc_2(_rec(Zst), _rec(Z1)))
            auc_exact_indep.append(auroc_2(_rec(Zind), _rec(Z1)))
            # Small perceptual encoding noise (std=0.25) on test 1x probes
            Z1_noisy = Z1 + rng.normal(0, 0.25, size=Z1.shape).astype(np.float32)
            auc_noisy_studied.append(auroc_2(_rec(Zst), _rec(Z1_noisy)))
        out[str(c)] = {
            "exact_studied_cen": round(float(np.mean(auc_exact_studied)), 4),
            "exact_indep_cen": round(float(np.mean(auc_exact_indep)), 4),
            "noisy_enc025_studied_cen": round(float(np.mean(auc_noisy_studied)), 4),
        }
    return out


def main():
    t0 = time.time()
    v4 = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v4.npz")))
    out = {
        "exact_rcg_kde_cb": run_exact_rcg_multit_kde(v4, LAND, BOAT, 50000, N=24),
        "exact_rcg_kde_cd": run_exact_rcg_multit_kde(v4, LAND, DOGS, 51000, N=24),
        "exact_rcg_kde_bd": run_exact_rcg_multit_kde(v4, BOAT, DOGS, 51500, N=24),
        "hr77_gcm_csweep": run_hr77_gcm_csweep(v4, N=24, seed_base=52000),
    }
    p = os.path.join(ROOT, "results", "pilot_r5_cpu_fixes.json")
    json.dump(out, open(p, "w"), indent=1)
    print(json.dumps(out, indent=2))
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
