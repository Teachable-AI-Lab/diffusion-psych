"""Registry R11: choose the comparison learners' free parameter ONCE, on the rule1d calibration task only, by the
same rule as the diffusion learner's sigma_p (R8).

GCM / Prototype specificity: the smallest specificity (= broadest generalisation, the analogue of the coarsest
sigma_p) on a log grid at which one exposure to each of two canonical stimuli that differ in one object factor gives
>= 90% correct choices (Luce probability of the correct label, the response rule used in every reported design),
median over the 5 object factors, mean over 4 participants. With one exemplar per category the prototype equals the
exemplar, so one value serves both. The canonical stimuli and per-participant nuisance draws are exactly those of
scripts/calib_sigma_p.py. CobwebPhoto keeps the cobweb-psych default alpha (not tuned). Runs in the cobweb env (CPU).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data, designs  # noqa: E402
from dpsych.baselines import GCM  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--candidates", default="1,2,5,10,20,50,100,200,500,1000")
p.add_argument("--subjects", type=int, default=4)
p.add_argument("--out", default="/coc/flash10/ksingara3/diffusion-psych/results/calib_baselines.json")
args = p.parse_args()

imgs = data.images(mmap=True)
factors = ["color", "shape", "size", "horizontal", "vertical"]
pairs = {}  # (factor, subject) -> {label: photo}; identical construction to calib_sigma_p.py
for f in factors:
    d = designs.DESIGNS[f"rule1d_{f}"]()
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
            photos[it.label] = np.asarray(imgs[data.factor_index(**spec)])
        pairs[f, s] = photos

res = {"acc": {}}
for sp in [float(c) for c in args.candidates.split(",")]:
    accs = {}
    for f in factors:
        a = []
        for s in range(args.subjects):
            photos = pairs[f, s]
            L = GCM(["A", "B"], spec=sp)
            for lab in ("A", "B"):
                L.study(photos[lab], lab)
            a.append(np.mean([L.classify(photos[lab], "test")[0, ci] for ci, lab in enumerate(("A", "B"))]))
        accs[f] = float(np.mean(a))
    res["acc"][str(sp)] = accs
    print(f"spec {sp}: " + " ".join(f"{f}={accs[f]:.3f}" for f in factors) +
          f"  median={np.median(list(accs.values())):.3f}", flush=True)
ok = [float(k) for k, v in res["acc"].items() if np.median(list(v.values())) >= 0.9]
res["spec"] = min(ok) if ok else None
print("CHOSEN spec", res["spec"], flush=True)
json.dump(res, open(args.out, "w"), indent=1)
