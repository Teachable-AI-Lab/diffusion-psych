"""Taxonomy-track feasibility (registry T1): does the developed ImageNet-subset model support a taxonomy with the
right level structure, read out by the same mode learner (dpsych/modes.py) as the MPI3D experiments?

For each level (superordinate / basic / subordinate) of the toy hierarchy (8 core classes), a fresh learner studies
n_study labelled training photographs per core class (labels at that level), then classifies n_test held-out (val)
photographs per core class. Reports accuracy per level (go criteria: sup >= .90, basic >= .75, sub above chance and
below basic) and accuracy when only one noise level is read (band = that level), giving each level's peak noise.
sigma_p is the perceiver's, carried over from the MPI3D calibration (results/calib_sigma_p.json) unless given.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data, modes  # noqa: E402
from dpsych.learner import build, load_developed  # noqa: E402

TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="/coc/flash10/ksingara3/diffusion-psych/runs/taxo_dev/ckpt.pt")
p.add_argument("--sigma_p", type=float, default=None)
p.add_argument("--n_study", type=int, default=20)
p.add_argument("--n_test", type=int, default=50)
p.add_argument("--subjects", type=int, default=4)
p.add_argument("--feature", default="pixel", choices=["pixel", "bottleneck"])
p.add_argument("--bandwidth", default="mmse", choices=["mmse", "spread"])
p.add_argument("--calib", default="/coc/flash10/ksingara3/diffusion-psych/results/calib_sigma_p.json")
p.add_argument("--out", default="/coc/flash10/ksingara3/diffusion-psych/results/taxo_feasibility.json")
args = p.parse_args()

if args.sigma_p is None:
    args.sigma_p = json.load(open(args.calib))["sigma_p"]
dev = torch.device("cuda")
developed = load_developed(args.ckpt, dev)
model = build(developed, dev).requires_grad_(False)
imgs = np.load(os.path.join(TAXO, "images.npy"), mmap_mode="r")
meta = np.load(os.path.join(TAXO, "meta.npz"))
classes = json.load(open(os.path.join(TAXO, "classes.json")))
classes = classes["classes"] if isinstance(classes, dict) and "classes" in classes else classes
core = [c for c in classes if c.get("role") == "core"]
assert len(core) == 8, [c.get("name") for c in core]
label_of = {"superordinate": lambda c: c["superordinate"], "basic": lambda c: c["basic"], "subordinate": lambda c: c["name"]}
sig = modes.level_grid()
train_all = np.flatnonzero(meta["split"] == 0)
x_var = data.to_tensor_batch(imgs[np.sort(np.random.default_rng(7).choice(train_all, 64, replace=False))])
var = modes.glimpse_spread(model, x_var, args.sigma_p, sig, args.feature) if args.bandwidth == "spread" else \
    modes.posterior_variance(model, x_var, sig)
ref = modes.reference_prototypes(model, data.to_tensor_batch(imgs[np.sort(np.random.default_rng(8).choice(train_all, 512, replace=False))]), args.sigma_p, sig, feature=args.feature)
usable = [i for i, s in enumerate(sig.tolist()) if s > args.sigma_p]
res = {"step": developed["step"], "sigma_p": args.sigma_p, "levels": sig.tolist(), "acc": {}, "band_acc": {}}
for level in ("superordinate", "basic", "subordinate"):
    labs = sorted({label_of[level](c) for c in core})
    accs, band = [], np.zeros((args.subjects, len(sig)))
    for s in range(args.subjects):
        rng = np.random.default_rng(100 + s)
        L = modes.ModeLearner(model, labs, sig, var, sigma_p=args.sigma_p, seed=s, ref=ref, feature=args.feature)
        study = []
        for c in core:
            ci = c["index"]
            pool = np.flatnonzero((meta["class_idx"] == ci) & (meta["split"] == 0))
            study += [(int(i), label_of[level](c)) for i in rng.choice(pool, args.n_study, replace=False)]
        for j in rng.permutation(len(study)):
            i, lab = study[j]
            L.study(np.asarray(imgs[[i]]), lab)
        correct, bcorrect, n = 0, np.zeros(len(sig)), 0
        for c in core:
            ci = c["index"]
            pool = np.flatnonzero((meta["class_idx"] == ci) & (meta["split"] == 1))
            idx = np.sort(rng.choice(pool, min(args.n_test, len(pool)), replace=False))
            post, w, p_sc, _ = L.evidence(np.asarray(imgs[idx]))
            y = labs.index(label_of[level](c))
            correct += int((post.argmax(1) == y).sum())
            bcorrect += (p_sc.argmax(-1) == y).sum(1).numpy()  # per-level readout (S,)
            n += len(idx)
        accs.append(correct / n)
        band[s] = bcorrect / n
        print(f"{level} subject {s}: acc {accs[-1]:.3f}", flush=True)
    res["acc"][level] = {"mean": float(np.mean(accs)), "per_subject": accs, "chance": 1 / len(labs)}
    bm = band.mean(0)
    res["band_acc"][level] = bm.tolist()
    peak = max(usable, key=lambda i: bm[i])
    res.setdefault("peak_sigma", {})[level] = float(sig[peak])
    print(f"== {level}: acc {np.mean(accs):.3f} (chance {1 / len(labs):.3f}); per-level " +
          " ".join(f"{sig[i]:.2f}:{bm[i]:.2f}" for i in usable) + f"; peak sigma {sig[peak]:.3f}", flush=True)
a = {k: v["mean"] for k, v in res["acc"].items()}
pk = res["peak_sigma"]
res["go"] = {"sup>=.90": a["superordinate"] >= .90, "basic>=.75": a["basic"] >= .75,
             "chance<sub<basic": res["acc"]["subordinate"]["chance"] < a["subordinate"] < a["basic"],
             "peak sup>=basic>=sub": pk["superordinate"] >= pk["basic"] >= pk["subordinate"]}
print("GO CRITERIA", res["go"], flush=True)
json.dump(res, open(args.out, "w"), indent=1)
