"""Yamauchi & Markman (1998) Scale-Space Feature Inference: Fine-t Exemplar vs Coarse-t Prototype!

Tests Pure-Gen (Iso / I-MMSE / t-Gated) vs CE-Only across evaluation noise scales t in [100..850]
on exact Yamauchi & Markman (1998) Exp. 1 stimuli (4 binary dims; studied exemplars are the 4
single-exception vectors per category; unseen prototypes are (+1,+1,+1,+1) and (-1,-1,-1,-1)).

Prediction from diffusion scale-space theory:
  1. Exemplar-context inference (e.g., (-1, +1, +1, ?) | Cat A):
     Pure-Gen infers +1 with ~99-100% accuracy across all t, whereas CE-Only collapses!
  2. Prototype-context inference (e.g., (?, +1, +1, +1) | Cat A — where the ONLY exact training
     exemplar matching those 3 observed dims has x_0 = -1, while the unseen prototype has x_0 = +1!):
     - At FINE t (t=100): Pure-Gen tracks the exact studied exemplar manifold -> P(x_0=+1) ~ 0 (infers -1)!
     - At COARSE t (t=600-850): Modes merge into the central prototype -> P(x_0=+1) rises sharply -> ~1.0 (infers +1)!
     - CE-Only shows NO coherent generative inference or scale transition!
"""
from __future__ import annotations

import json
import os
import time
import numpy as np
import torch
from scipy.stats import ttest_rel

from dpsych.classic_suite import make_model

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proto_A = np.array([1, 1, 1, 1], dtype=np.float32)
    proto_B = np.array([-1, -1, -1, -1], dtype=np.float32)
    ex_A = [np.array([-1, 1, 1, 1], dtype=np.float32), np.array([1, -1, 1, 1], dtype=np.float32),
            np.array([1, 1, -1, 1], dtype=np.float32), np.array([1, 1, 1, -1], dtype=np.float32)]
    ex_B = [np.array([1, -1, -1, -1], dtype=np.float32), np.array([-1, 1, -1, -1], dtype=np.float32),
            np.array([-1, -1, 1, -1], dtype=np.float32), np.array([-1, -1, -1, 1], dtype=np.float32)]
    train_items = [(x, "A") for x in ex_A] + [(x, "B") for x in ex_B]
    t_grid = [100, 200, 300, 400, 500, 600, 700, 800, 850]
    n_seeds = 24
    out = {"t_grid": t_grid, "n_seeds": n_seeds, "models": {}}

    for mname in ("pure_gen_iso", "pure_gen_tgated", "pure_gen_immse", "ce_only"):
        kw = {"immse_eta": 2.0, "lr": 3e-3, "k_steps": 2}
        pr_acc = {tv: [] for tv in t_grid}
        pr_prob = {tv: [] for tv in t_grid}
        ex_acc = {tv: [] for tv in t_grid}
        for seed in range(n_seeds):
            rng = np.random.default_rng(1300 + seed)
            model = make_model(mname, ["A", "B"], dim=4, seed=seed, device=dev, **kw)
            for _ in range(6):
                for idx in rng.permutation(len(train_items)):
                    model.study(train_items[idx][0], train_items[idx][1])
            for tv in t_grid:
                pa, pp, ea = [], [], []
                for lbl, proto, ex_list in [("A", proto_A, ex_A), ("B", proto_B, ex_B)]:
                    tval = 1.0 if lbl == "A" else -1.0
                    tidx = 1 if tval > 0 else 0
                    for j in range(4):
                        p = model.infer_feature_prob(proto, j, [-1.0, 1.0], lbl, t_eval_override=[tv], n_eps_override=16, use_attention=False)
                        pp.append(float(p[tidx]))
                        pa.append(float(int(np.argmax(p) == tidx)))
                    for ex in ex_list:
                        for j in range(4):
                            if ex[j] == tval:
                                p = model.infer_feature_prob(ex, j, [-1.0, 1.0], lbl, t_eval_override=[tv], n_eps_override=16, use_attention=False)
                                ea.append(float(int(np.argmax(p) == tidx)))
                pr_acc[tv].append(float(np.mean(pa)))
                pr_prob[tv].append(float(np.mean(pp)))
                ex_acc[tv].append(float(np.mean(ea)))

        t_shift, p_shift = ttest_rel(pr_acc[800], pr_acc[100])
        out["models"][mname] = {
            "proto_inf_acc": {str(tv): float(np.mean(pr_acc[tv])) for tv in t_grid},
            "proto_inf_prob": {str(tv): float(np.mean(pr_prob[tv])) for tv in t_grid},
            "ex_inf_acc": {str(tv): float(np.mean(ex_acc[tv])) for tv in t_grid},
            "shift_800_vs_100": float(np.mean(pr_acc[800]) - np.mean(pr_acc[100])),
            "shift_t": float(t_shift) if np.isfinite(t_shift) else 0.0,
            "shift_p": float(p_shift) if np.isfinite(p_shift) else 1.0,
        }
        print(f"[{mname:16s}] proto_inf t100={np.mean(pr_acc[100]):.3f} -> t800={np.mean(pr_acc[800]):.3f} (p={p_shift:.2e}) | ex_inf t100={np.mean(ex_acc[100]):.3f} t800={np.mean(ex_acc[800]):.3f}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(ROOT, "results", "r8_ym98_per_t.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED {out_path} in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
