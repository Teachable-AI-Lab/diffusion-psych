"""Diagnostic (rule1d only, never a reported design): after a short lab phase, where across noise levels does the
class evidence live? For A and B test photographs, dump the per-sigma ELBO term difference
term(wrong label) - term(right label) (positive = evidence for the right label), unweighted and ELBO-weighted.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data, designs, edm  # noqa: E402
from dpsych.learner import DiffusionLearner, load_developed  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="/coc/flash10/ksingara3/diffusion-psych/runs/dev_snap/ckpt.pt")
p.add_argument("--factor", default="background")
p.add_argument("--configs", default="emb:1e-2:4,emb:3e-2:4,all:1e-5:4,all:1e-4:4")
p.add_argument("--trials", type=int, default=32)
p.add_argument("--n_test", type=int, default=16)
p.add_argument("--out", default="/coc/flash10/ksingara3/diffusion-psych/results/diag_sigma")
args = p.parse_args()

dev = torch.device("cuda")
developed = load_developed(args.ckpt, dev)
design = designs.DESIGNS[f"rule1d_{args.factor}"]()
real = designs.realize(design, 0)
imgs = data.images()
study, test = data.ItemSampler(pool="study", seed=1), data.ItemSampler(pool="test", seed=2)
sig = edm.sigma_grid(24)
os.makedirs(args.out, exist_ok=True)
summary = {}
for cfg in args.configs.split(","):
    params, lr, k = cfg.split(":")
    L = DiffusionLearner(developed, ["A", "B"], dev, lr=float(lr), k_steps=int(k), params=params,
                         optim="adam_reset", n_sigma=24, n_eps=1, seed=0)
    rng = np.random.default_rng(0)
    for t in range(args.trials):
        it = design.train[rng.integers(2)]
        x = data.to_tensor_batch(imgs[np.sort(study.draw(real.spec(it.code), 1))])
        L.study(x, it.label)
    diffs = []
    for ci, it in enumerate(design.train):
        x = data.to_tensor_batch(imgs[np.sort(test.draw(real.spec(it.code), args.n_test))])
        terms = edm.elbo_terms(L.model, x.to(dev), [L.tok["A"], L.tok["B"]], sig, n_eps=1, seed=5)  # (2,B,S)
        right, wrong = terms[ci], terms[1 - ci]
        diffs.append((wrong - right).cpu().numpy())
    d = np.concatenate(diffs)  # (2*n_test, S) evidence for the right label per sigma (eps-MSE units)
    dlog = float((sig[-1].log() - sig[0].log()) / (len(sig) - 1))
    ll = d.sum(1) * dlog
    summary[cfg] = {"sigma": sig.tolist(), "mean_evidence_per_sigma": d.mean(0).tolist(),
                    "sd_evidence_per_sigma": d.std(0).tolist(), "acc": float((ll > 0).mean()),
                    "mean_llr": float(ll.mean()),
                    "emb_dist_AB": float((L.model.net.label.weight[2] - L.model.net.label.weight[3]).norm())}
    s = summary[cfg]
    print(cfg, "acc", round(s["acc"], 3), "mean LLR", round(s["mean_llr"], 2), "emb dist", round(s["emb_dist_AB"], 3))
    for j in range(0, 24, 3):
        print(f"   sigma {sig[j]:.3f}  evidence {s['mean_evidence_per_sigma'][j]:+.3f} +- {s['sd_evidence_per_sigma'][j]:.3f}")
json.dump(summary, open(os.path.join(args.out, f"{args.factor}.json"), "w"), indent=1)
