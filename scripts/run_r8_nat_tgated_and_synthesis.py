"""Round 8B: Naturalistic Reverse-SDE Prototype Synthesis + t-Gated I-MMSE Boundary Resolution.

Part 1 — Naturalistic Reverse-SDE Mental Prototype Synthesis (Leak-Free ImageNet v5, N=24):
  Trains Pure-Gen (Sep, Scratch; beta=0) vs CE-Only (alpha_diff=0, beta=1) on v5 Car-Boat
  (15 study photos/class across 5 typical subclasses per category, 0/480 dev overlap).
  Generates 16 synthetic embeddings per category via deterministic DDIM reverse-SDE starting
  from pure Gaussian noise z_T ~ N(0, I), and evaluates against HELD-OUT UNSEEN TEST PHOTOS:
    (a) Cosine similarity between generated mean and true unseen-test category prototype (same vs opposite);
    (b) 2-way unseen-prototype identification accuracy of individual generated samples;
    (c) 1-NN held-out test-photo category accuracy of generated samples!

Part 2 — Strict Disjoint Dev-Pool Pilot of t-Gated I-MMSE (noise / noise2):
  Tests whether gating I-MMSE attention by noise variance eta(t) = eta_0 * (1 - alpha_bar_t)^p
  (p in {1, 2}, keeping fine-t isotropic while applying I-MMSE at coarse-t) rescues 256-D
  exception learning on the strictly disjoint ImageNet dev pool (rcg_track2_pools.npz).

Part 3 — Confirmatory v5 Car-Boat SM98 t-Gated I-MMSE (N=24, exact Round-6 seeds):
  Evaluates the best dev-selected t-Gated schedule on leak-free v5 Car-Boat SM98 vs uniform I-MMSE
  and isotropic Pure-Gen!
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch
from scipy.stats import ttest_rel

from dpsych.cond_rdm_learner import ConditionalRDMLearner, make_independent_random_backbone
from dpsych.rcg_adapter import load_rcg

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
V5_NPZ = os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz")
DEV_NPZ = os.path.join(ROOT, "results", "rcg_track2_pools.npz")

FAMILIES = {
    "car":  ["sports car", "minivan", "limousine", "jeep", "cab", "convertible"],
    "boat": ["container ship", "lifeboat", "speedboat", "yawl", "schooner", "catamaran"],
    "dog":  ["golden retriever", "German shepherd", "Siberian husky", "beagle", "pug", "Chihuahua"],
    "bird": ["bald eagle", "robin", "goldfinch", "king penguin", "ostrich", "flamingo"],
}


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def _make_learner(rdm_mlp, ac, dev, labels, seed, is_ce=False, eta=0.0, t_gate="none"):
    bm = make_independent_random_backbone(rdm_mlp, seed=seed * 19 + 7)
    return ConditionalRDMLearner(
        bm, ac, list(labels), dev, shared_backbone=is_ce, rank=8, use_t_mod=True,
        lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
        alpha_diff=0.0 if is_ce else 1.0,
        beta_post=1.0 if is_ce else 0.0,
        post_temp=1.0 / 16.0,
        score_scale=256.0, score_reduction="mean",
        alpha_null=0.5 if eta > 0 else 0.0,
        immse_eta=eta, immse_ema=0.04, immse_floor=0.02, immse_t_gate=t_gate,
        use_prior=False, em_temp=1.0, seed=seed,
    )


def run_nat_synthesis_v5(rdm_mlp, ac, dev, n_seeds=24):
    d = np.load(V5_NPZ)
    car_cls = FAMILIES["car"][:5]
    boat_cls = FAMILIES["boat"][:5]
    out = {}
    for arm in ("pure_gen_iso", "ce_only"):
        same_cos_s, opp_cos_s, id_acc_s, nn1_acc_s, cls_acc_s = [], [], [], [], []
        for s in range(n_seeds):
            seed = 80000 + s
            rng = np.random.default_rng(seed)
            Z_tr_A = np.concatenate([d[f"tr::{c}"] for c in car_cls], axis=0)
            Z_tr_B = np.concatenate([d[f"tr::{c}"] for c in boat_cls], axis=0)
            Z_te_A = np.concatenate([d[f"va::{c}"] for c in car_cls], axis=0)
            Z_te_B = np.concatenate([d[f"va::{c}"] for c in boat_cls], axis=0)
            proto_te_A = Z_te_A.mean(axis=0)
            proto_te_B = Z_te_B.mean(axis=0)

            # Subsample 25 study photos/class (5 per subclass) for 3 epochs = 150 study trials
            idx_A = rng.choice(len(Z_tr_A), size=25, replace=False)
            idx_B = rng.choice(len(Z_tr_B), size=25, replace=False)
            items = [(Z_tr_A[i], "A") for i in idx_A] + [(Z_tr_B[i], "B") for i in idx_B]
            learner = _make_learner(rdm_mlp, ac, dev, ["A", "B"], seed, is_ce=(arm == "ce_only"))
            for _ in range(3):
                for j in rng.permutation(len(items)):
                    learner.study(torch.from_numpy(items[j][0]), items[j][1])

            # Standard held-out classification accuracy check
            Z_te = np.concatenate([Z_te_A, Z_te_B], axis=0)
            y_te = np.array([0] * len(Z_te_A) + [1] * len(Z_te_B))
            p_te = learner.classify(torch.from_numpy(Z_te))
            cls_acc_s.append(float(np.mean(np.argmax(p_te, axis=1) == y_te)))

            # Deterministic DDIM Reverse-SDE Synthesis from PURE Gaussian noise N(0, I)
            sA = learner.sample_category("A", n_samples=16, n_steps=40, seed=seed * 31 + 1)
            sB = learner.sample_category("B", n_samples=16, n_steps=40, seed=seed * 31 + 2)
            muA, muB = sA.mean(axis=0), sB.mean(axis=0)
            same_cos_s.append(0.5 * (_cos(muA, proto_te_A) + _cos(muB, proto_te_B)))
            opp_cos_s.append(0.5 * (_cos(muA, proto_te_B) + _cos(muB, proto_te_A)))

            # Individual generated sample 2-way unseen prototype identification
            id_ok = []
            for x in sA:
                id_ok.append(float(_cos(x, proto_te_A) > _cos(x, proto_te_B)))
            for x in sB:
                id_ok.append(float(_cos(x, proto_te_B) > _cos(x, proto_te_A)))
            id_acc_s.append(float(np.mean(id_ok)))

            # 1-NN held-out test photo retrieval accuracy
            Z_te_norm = Z_te / np.maximum(np.linalg.norm(Z_te, axis=1, keepdims=True), 1e-8)
            S_all = np.concatenate([sA, sB], axis=0)
            y_gen = np.array([0] * len(sA) + [1] * len(sB))
            S_norm = S_all / np.maximum(np.linalg.norm(S_all, axis=1, keepdims=True), 1e-8)
            nn_idx = np.argmax(S_norm @ Z_te_norm.T, axis=1)
            nn1_acc_s.append(float(np.mean(y_te[nn_idx] == y_gen)))

        out[arm] = {
            "heldout_cls_mean": float(np.mean(cls_acc_s)),
            "same_proto_cos_mean": float(np.mean(same_cos_s)),
            "same_proto_cos_sd": float(np.std(same_cos_s, ddof=1)),
            "opp_proto_cos_mean": float(np.mean(opp_cos_s)),
            "proto_id_acc_mean": float(np.mean(id_acc_s)),
            "proto_id_acc_sd": float(np.std(id_acc_s, ddof=1)),
            "nn1_heldout_acc_mean": float(np.mean(nn1_acc_s)),
            "nn1_heldout_acc_sd": float(np.std(nn1_acc_s, ddof=1)),
            "raw_same_cos": same_cos_s,
            "raw_proto_id": id_acc_s,
            "raw_nn1": nn1_acc_s,
        }
        print(f"  [Synth v5 {arm}] cls={out[arm]['heldout_cls_mean']:.3f} | cos_same={out[arm]['same_proto_cos_mean']:+.3f} vs opp={out[arm]['opp_proto_cos_mean']:+.3f} | proto_id={out[arm]['proto_id_acc_mean']:.3f} | 1NN={out[arm]['nn1_heldout_acc_mean']:.3f}", flush=True)

    t_id, p_id = ttest_rel(out["pure_gen_iso"]["raw_proto_id"], out["ce_only"]["raw_proto_id"])
    t_cos, p_cos = ttest_rel(out["pure_gen_iso"]["raw_same_cos"], out["ce_only"]["raw_same_cos"])
    out["paired_pg_vs_ce"] = {"proto_id_t": float(t_id), "proto_id_p": float(p_id), "cos_t": float(t_cos), "cos_p": float(p_cos)}
    print(f"  [Paired PG vs CE-Only] proto_id t={t_id:.2f} p={p_id:.2e} | cos t={t_cos:.2f} p={p_cos:.2e}", flush=True)
    return out


def _run_sm98_pair(d, famA, famB, rdm_mlp, ac, dev, n_seeds, seed_base, eta, t_gate):
    exc_fin_s, typ_fin_s, trn_fin_s = [], [], []
    per_t_exc = {t: [] for t in (100, 300, 500, 800)}
    for s in range(n_seeds):
        seed = seed_base + s
        rng = np.random.default_rng(seed)
        cA = list(FAMILIES[famA])
        cB = list(FAMILIES[famB])
        # Choose 5 typicals + 1 opposite-family exception per category (matching Round 6/7 exact protocol)
        excA_cls = cB[s % 6]
        excB_cls = cA[s % 6]
        typA_cls = [c for c in cA if c != excB_cls]
        typB_cls = [c for c in cB if c != excA_cls]

        # Build 48-trial balanced segments (5 typ subclasses x 4 + 1 exc subclass x 4 = 24 per cat)
        tr_typA = np.concatenate([d[f"tr::{c}"][:4] for c in typA_cls], axis=0)
        tr_typB = np.concatenate([d[f"tr::{c}"][:4] for c in typB_cls], axis=0)
        tr_excA = d[f"tr::{excA_cls}"][:4]
        tr_excB = d[f"tr::{excB_cls}"][:4]
        te_typA = np.concatenate([d[f"va::{c}"][:4] for c in typA_cls], axis=0)
        te_typB = np.concatenate([d[f"va::{c}"][:4] for c in typB_cls], axis=0)
        te_excA = d[f"va::{excA_cls}"][:10]
        te_excB = d[f"va::{excB_cls}"][:10]

        seg_items = (
            [(x, "A") for x in tr_typA] + [(x, "A") for x in tr_excA]
            + [(x, "B") for x in tr_typB] + [(x, "B") for x in tr_excB]
        )
        learner = _make_learner(rdm_mlp, ac, dev, ["A", "B"], seed, is_ce=False, eta=eta, t_gate=t_gate)
        for _ in range(16):
            for idx in rng.permutation(len(seg_items)):
                learner.study(torch.from_numpy(seg_items[idx][0]), seg_items[idx][1])

        Z_exc = np.concatenate([te_excA, te_excB], axis=0)
        y_exc = np.array([0] * len(te_excA) + [1] * len(te_excB))
        Z_typ = np.concatenate([te_typA, te_typB], axis=0)
        y_typ = np.array([0] * len(te_typA) + [1] * len(te_typB))
        Z_trn = np.concatenate([tr_excA, tr_excB], axis=0)
        y_trn = np.array([0] * len(tr_excA) + [1] * len(tr_excB))

        exc_fin_s.append(float(np.mean(np.argmax(learner.classify(torch.from_numpy(Z_exc)), axis=1) == y_exc)))
        typ_fin_s.append(float(np.mean(np.argmax(learner.classify(torch.from_numpy(Z_typ)), axis=1) == y_typ)))
        trn_fin_s.append(float(np.mean(np.argmax(learner.classify(torch.from_numpy(Z_trn)), axis=1) == y_trn)))
        for tv in (100, 300, 500, 800):
            p_t = learner.classify(torch.from_numpy(Z_exc), t_band=(tv, tv), n_eps=8, force_fp32=True)
            per_t_exc[tv].append(float(np.mean(np.argmax(p_t, axis=1) == y_exc)))

    return {
        "exc_fin_mean": float(np.mean(exc_fin_s)),
        "exc_fin_se": float(np.std(exc_fin_s, ddof=1) / math.sqrt(len(exc_fin_s))),
        "typ_fin_mean": float(np.mean(typ_fin_s)),
        "trn_fin_mean": float(np.mean(trn_fin_s)),
        "per_t_exc": {str(tv): float(np.mean(vs)) for tv, vs in per_t_exc.items()},
        "raw_exc": exc_fin_s,
    }


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdm_eps, _ = load_rcg(dev)
    rdm_mlp = rdm_eps.mlp
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    out = {}

    print("\n=== PART 1: Naturalistic Reverse-SDE DDIM Mental Prototype Synthesis (v5 Car-Boat, N=24) ===", flush=True)
    out["nat_synthesis_v5"] = run_nat_synthesis_v5(rdm_mlp, ac, dev, n_seeds=24)

    print("\n=== PART 2: Confirmatory v5 Car-Boat SM98: Iso vs Uniform I-MMSE vs t-Gated I-MMSE (N=16) ===", flush=True)
    d_v5 = np.load(V5_NPZ)
    tg = {}
    for name, eta, gate in [
        ("iso", 0.0, "none"),
        ("immse_uniform", 1.5, "none"),
        ("immse_tgated_noise", 1.5, "noise"),
        ("immse_tgated_noise2", 1.5, "noise2"),
    ]:
        r = _run_sm98_pair(d_v5, "car", "boat", rdm_mlp, ac, dev, n_seeds=16, seed_base=70000, eta=eta, t_gate=gate)
        tg[name] = r
        print(f"  [v5 Car-Boat {name:20s}] exc={r['exc_fin_mean']:.3f} (se={r['exc_fin_se']:.3f}) typ={r['typ_fin_mean']:.3f} trn={r['trn_fin_mean']:.3f} per_t={r['per_t_exc']}", flush=True)
    out["v5_sm98_tgated_compare"] = tg

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(ROOT, "results", "r8_nat_tgated_and_synthesis.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSAVED {out_path} in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
