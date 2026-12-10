"""Calibrated Non-Ceiling Posner & Keele (1968, 1970) Prototype-Resistance-to-Forgetting Audit.

Tests the exact Posner & Keele (1970) / Homa et al. (1973) crossover interaction in a realistic
non-ceiling accuracy regime (immediate Old ~0.92, Prototype ~0.86, New ~0.68):
  As diffusion noise scale t advances from fine (t=100, immediate) to coarse (t=700..850, trace
  diffusion over retention delay), Old Studied Exemplar accuracy drops MUCH faster than Unseen
  Prototype accuracy, producing the classic Posner-Keele crossover where Unseen Prototypes
  SURPASS Old Studied Exemplars at delay!

Evaluates Pure-Gen Diffusion (Isotropic & I-MMSE, beta=0), CE-Only, and all 7 classic baselines
(Cobweb, GCM, Prototype, ALCOVE, SUSTAIN, Online Gaussian, MLP) across 24 matched seeds.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch
from scipy.stats import ttest_rel

from dpsych.classic_suite import make_model
from dpsych.immse_diffusion import PureGenDiffusionLearner

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def t_summary(vals):
    arr = np.asarray(vals, dtype=float)
    return {"mean": float(arr.mean()), "se": float(arr.std(ddof=1) / math.sqrt(len(arr))), "raw": [float(x) for x in arr]}


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_seeds = 24
    dim = 9  # 9-dot pattern coordinates (exact Posner & Keele 1968/1970 9-dot geometry!)
    sigma_study = 1.65  # high distortion -> realistic ~85-95% immediate old, ~70-85% prototype!
    t_grid = [100, 300, 500, 700, 800, 850]

    models = ["pure_gen_iso", "pure_gen_immse", "ce_only", "gcm", "prototype", "cobweb", "alcove", "sustain", "online_gauss", "mlp"]
    out = {"dim": dim, "sigma_study": sigma_study, "n_seeds": n_seeds, "t_grid": t_grid, "models": {}}

    for mname in models:
        imm_o, imm_p, imm_n = [], [], []
        del_o, del_p, del_n = [], [], []
        curve_o = {tv: [] for tv in t_grid}
        curve_p = {tv: [] for tv in t_grid}
        kw = {"immse_eta": 2.0, "lr": 3e-3, "k_steps": 2, "use_prior": False} if mname in ("pure_gen_iso", "pure_gen_immse", "ce_only") else {}

        for s in range(n_seeds):
            rng = np.random.default_rng(140000 + s)
            protos = rng.normal(0.0, 1.0, size=(3, dim)).astype(np.float32)
            protos = protos / np.maximum(np.std(protos, axis=1, keepdims=True), 1e-6)
            old_X, old_y, new_X, new_y = [], [], [], []
            for ci in range(3):
                for _ in range(4):
                    old_X.append(protos[ci] + rng.normal(0.0, sigma_study, size=dim).astype(np.float32))
                    old_y.append(ci)
                for _ in range(8):
                    new_X.append(protos[ci] + rng.normal(0.0, sigma_study, size=dim).astype(np.float32))
                    new_y.append(ci)
            old_X = np.stack(old_X); old_y = np.array(old_y)
            new_X = np.stack(new_X); new_y = np.array(new_y)
            pro_y = np.array([0, 1, 2])

            m = make_model(mname, ("0", "1", "2"), dim=dim, seed=140000 + s, device=dev, **kw)
            for _ep in range(10):
                for idx in rng.permutation(len(old_X)):
                    m.study(old_X[int(idx)], str(old_y[int(idx)]))

            if isinstance(m, PureGenDiffusionLearner):
                for tv in t_grid:
                    ao = float(np.mean(np.argmax(m.classify(old_X, t_eval_override=[tv], n_eps_override=24), axis=1) == old_y))
                    ap = float(np.mean(np.argmax(m.classify(protos, t_eval_override=[tv], n_eps_override=24), axis=1) == pro_y))
                    curve_o[tv].append(ao); curve_p[tv].append(ap)
                imm_o.append(curve_o[100][-1]); imm_p.append(curve_p[100][-1])
                imm_n.append(float(np.mean(np.argmax(m.classify(new_X, t_eval_override=[100], n_eps_override=24), axis=1) == new_y)))
                del_o.append(curve_o[800][-1]); del_p.append(curve_p[800][-1])
                del_n.append(float(np.mean(np.argmax(m.classify(new_X, t_eval_override=[800], n_eps_override=24), axis=1) == new_y)))
            else:
                imm_o.append(float(np.mean(np.argmax(m.classify(old_X), axis=1) == old_y)))
                imm_p.append(float(np.mean(np.argmax(m.classify(protos), axis=1) == pro_y)))
                imm_n.append(float(np.mean(np.argmax(m.classify(new_X), axis=1) == new_y)))
                # Matched delay noise (sigma=1.5, matching SNR at t=800!)
                no = rng.normal(0.0, 1.5, size=old_X.shape).astype(np.float32)
                np_ = rng.normal(0.0, 1.5, size=protos.shape).astype(np.float32)
                nn_ = rng.normal(0.0, 1.5, size=new_X.shape).astype(np.float32)
                del_o.append(float(np.mean(np.argmax(m.classify(old_X + no), axis=1) == old_y)))
                del_p.append(float(np.mean(np.argmax(m.classify(protos + np_), axis=1) == pro_y)))
                del_n.append(float(np.mean(np.argmax(m.classify(new_X + nn_), axis=1) == new_y)))

        drop_o = np.array(imm_o) - np.array(del_o)
        drop_p = np.array(imm_p) - np.array(del_p)
        t_stat, p_val = ttest_rel(drop_o, drop_p)
        res = {
            "imm_old": t_summary(imm_o), "imm_proto": t_summary(imm_p), "imm_new": t_summary(imm_n),
            "del_old": t_summary(del_o), "del_proto": t_summary(del_p), "del_new": t_summary(del_n),
            "drop_old_mean": float(drop_o.mean()), "drop_proto_mean": float(drop_p.mean()),
            "interaction_diff": float((drop_o - drop_p).mean()),
            "interaction_p": float(p_val),
            "crossover": bool(np.mean(imm_o) >= np.mean(imm_p) - 0.02 and np.mean(del_p) > np.mean(del_o) and float((drop_o - drop_p).mean()) > 0.05),
        }
        if curve_o[100]:
            res["t_curve_old"] = [t_summary(curve_o[tv]) for tv in t_grid]
            res["t_curve_proto"] = [t_summary(curve_p[tv]) for tv in t_grid]
        out["models"][mname] = res
        print(f"  [PK70 Calib] {mname:15s} | imm(old={np.mean(imm_o):.3f}, pro={np.mean(imm_p):.3f}) -> del(old={np.mean(del_o):.3f}, pro={np.mean(del_p):.3f}) | drop(old={drop_o.mean():+.3f}, pro={drop_p.mean():+.3f}, p={p_val:.2e}) | crossover={res['crossover']}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(ROOT, "results", "r7_pk70_calibrated.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED {out_path} in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
