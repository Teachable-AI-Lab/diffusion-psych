"""Registry R8: choose the perceptual (glimpse) noise sigma_p ONCE, on the rule1d calibration task only.

Rationale: the original experiments used stimulus values chosen to be clearly discriminable. sigma_p is the coarsest
perceptual noise at which a single glimpse of each of two canonical stimuli that differ in one object factor
supports >= 90% discrimination of fresh glimpses (median over the 5 object factors, mean over 4 participants).
Never uses a reported design.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data, designs, modes  # noqa: E402
from dpsych.learner import build, load_developed  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="/coc/flash10/ksingara3/diffusion-psych/runs/dev/ckpt.pt")
p.add_argument("--candidates", default="0.05,0.081,0.131,0.212,0.343,0.556,0.9,1.456")
p.add_argument("--subjects", type=int, default=4)
p.add_argument("--n_test", type=int, default=16)
p.add_argument("--out", default="/coc/flash10/ksingara3/diffusion-psych/results/calib_sigma_p.json")
p.add_argument("--feature", default="pixel", choices=["pixel", "bottleneck"])
p.add_argument("--bandwidth", default="mmse", choices=["mmse", "spread"])
args = p.parse_args()

dev = torch.device("cuda")
developed = load_developed(args.ckpt, dev)
model = build(developed, dev).requires_grad_(False)
imgs = data.images()
sig = modes.level_grid()
dev_idx = np.sort(np.random.default_rng(7).choice(np.flatnonzero(~data.holdout_mask()), 64, replace=False))
var = modes.posterior_variance(model, data.to_tensor_batch(imgs[dev_idx]), sig)
factors = ["color", "shape", "size", "horizontal", "vertical"]
res = {"step": developed["step"], "acc": {}}
ref_idx = np.sort(np.random.default_rng(8).choice(np.flatnonzero(~data.holdout_mask()), 512, replace=False))
x_ref = data.to_tensor_batch(imgs[ref_idx])
for sp in [float(c) for c in args.candidates.split(",")]:
    ref = modes.reference_prototypes(model, x_ref, sp, sig, feature=args.feature)
    if args.bandwidth == "spread":  # R12: bandwidth depends on sigma_p
        var = modes.glimpse_spread(model, data.to_tensor_batch(imgs[dev_idx]), sp, sig, args.feature)
    accs = {}
    for f in factors:
        d = designs.DESIGNS[f"rule1d_{f}"]()
        a = []
        for s in range(args.subjects):
            real = designs.realize(d, s)
            nrng = np.random.default_rng(5000 + s)
            fixed = {g: int(nrng.integers(10, 30)) if g in ("horizontal", "vertical") else
                     int(nrng.choice(designs.COLORS4)) if g == "color" else
                     int(nrng.choice(designs.SHAPES4)) if g == "shape" else
                     int(nrng.integers(2)) if g == "size" else int(nrng.integers(3))
                     for g in data.FACTORS if g not in real.dim_factor}
            photos = {}
            for it in d.train:
                spec = dict(real.spec(it.code), **fixed)
                spec = {k: (v[len(v) // 2] if isinstance(v, tuple) else v) for k, v in spec.items()}
                photos[it.label] = imgs[data.factor_index(**spec)]
            L = modes.ModeLearner(model, ["A", "B"], sig, var, sigma_p=sp, seed=s, ref=ref, feature=args.feature)
            for lab in ("A", "B"):
                L.study(photos[lab], lab)
            correct = 0
            for ci, lab in enumerate(("A", "B")):
                post = L.classify(np.repeat(photos[lab], args.n_test, axis=0), "test")
                correct += int((post.argmax(1) == ci).sum())
            a.append(correct / (2 * args.n_test))
        accs[f] = float(np.mean(a))
    res["acc"][str(sp)] = accs
    print(f"sigma_p {sp}: " + " ".join(f"{f}={accs[f]:.2f}" for f in factors) +
          f"  median={np.median(list(accs.values())):.2f}", flush=True)
ok = [float(k) for k, v in res["acc"].items() if np.median(list(v.values())) >= 0.9]
res["sigma_p"] = max(ok) if ok else None
print("CHOSEN sigma_p", res["sigma_p"], flush=True)
json.dump(res, open(args.out, "w"), indent=1)
