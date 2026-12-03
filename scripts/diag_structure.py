"""Diagnostic (no learner, no reported design): does the developed model's representation carry the dimensional
structure that SHJ-type learning needs?

For 8 canonical stimuli built from 3 binary object factors (values and nuisance exactly as in calib_sigma_p.py),
at each noise level s > sigma_p we compute (a) Tweedie prototypes D(x + s eps) in pixel space, the quantity the mode
learner compares (dpsych/modes.py), and (b) the U-Net bottleneck activations (output of net.mid, 8x8), averaged over
the same shared noise draws. Distances between stimulus pairs are grouped by Hamming distance (1, 2, 3 differing
dimensions). Without structure, d(H=3)/d(H=1) is near 1 and every SHJ type looks alike to an item-wise learner;
the human ordering needs d to grow with H (and one dimension to be separable).
"""
from __future__ import annotations

import argparse
import itertools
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
p.add_argument("--subjects", type=int, default=4)
p.add_argument("--n_draws", type=int, default=8)
p.add_argument("--out", default="/coc/flash10/ksingara3/diffusion-psych/results/diag_structure.json")
p.add_argument("--calib", default="/coc/flash10/ksingara3/diffusion-psych/results/calib_sigma_p.json")
args = p.parse_args()

dev = torch.device("cuda")
model = build(load_developed(args.ckpt, dev), dev).requires_grad_(False)
sp = json.load(open(args.calib))["sigma_p"]
sig = [s for s in modes.level_grid().tolist() if s > sp]
imgs = data.images(mmap=True)
OBJ = ["color", "shape", "size", "horizontal", "vertical"]

feat = {}
model.net.mid[2].register_forward_hook(lambda m, i, o: feat.__setitem__("mid", o.detach().float()))


def two_values(f, s):
    d = designs.DESIGNS[f"rule1d_{f}"]()
    real = designs.realize(d, s)
    vals = []
    for it in d.train:
        v = real.spec(it.code)[f]
        vals.append(v[len(v) // 2] if isinstance(v, tuple) else v)
    return vals


def nuisance(s, keep):
    nrng = np.random.default_rng(5000 + s)
    fixed = {g: int(nrng.integers(10, 30)) if g in ("horizontal", "vertical") else
             int(nrng.choice(designs.COLORS4)) if g == "color" else
             int(nrng.choice(designs.SHAPES4)) if g == "shape" else
             int(nrng.integers(2)) if g == "size" else int(nrng.integers(3))
             for g in data.FACTORS}
    return {g: v for g, v in fixed.items() if g not in keep}


@torch.no_grad()
def reps(x, s, gen):
    """Mean over shared noise draws of pixel prototypes and bottleneck activations, each (8, d)."""
    pix, mid = 0, 0
    for _ in range(args.n_draws):
        eps = torch.randn(x[:1].shape, device=dev, generator=gen).expand_as(x)  # same noise for all 8 stimuli
        D = model(x + s * eps, torch.full((x.shape[0],), s, device=dev), torch.zeros(x.shape[0], dtype=torch.long, device=dev))
        pix = pix + D.float().reshape(8, -1)
        mid = mid + feat["mid"].reshape(8, -1)
    return pix / args.n_draws, mid / args.n_draws


codes = list(itertools.product((0, 1), repeat=3))
H = np.array([[sum(a != b for a, b in zip(c1, c2)) for c2 in codes] for c1 in codes])
iu = np.triu_indices(8, 1)
res = {"sigma_p": sp, "levels": sig, "pixel": {}, "bottleneck": {}, "raw": []}
acc = {k: {s: {1: [], 2: [], 3: []} for s in sig} for k in ("pixel", "bottleneck")}
raw = {1: [], 2: [], 3: []}
for s_id in range(args.subjects):
    for trip in itertools.combinations(OBJ, 3):
        vals = {f: two_values(f, s_id) for f in trip}
        fixed = nuisance(s_id, trip)
        photos = []
        for c in codes:
            spec = dict(fixed, **{f: vals[f][b] for f, b in zip(trip, c)})
            photos.append(np.asarray(imgs[data.factor_index(**spec)[0]]))
        x = data.to_tensor_batch(np.stack(photos)).to(dev)
        d0 = torch.cdist(x.reshape(8, -1), x.reshape(8, -1)).pow(2).cpu().numpy()
        for h in (1, 2, 3):
            raw[h].append(float(d0[iu][H[iu] == h].mean()))
        for s in sig:
            gen = torch.Generator(device=dev).manual_seed(1000 * s_id + int(100 * s))
            pix, mid = reps(x, s, gen)
            for k, r in (("pixel", pix), ("bottleneck", mid)):
                d = torch.cdist(r, r).pow(2).cpu().numpy()
                for h in (1, 2, 3):
                    acc[k][s][h].append(float(d[iu][H[iu] == h].mean()))
dev_idx = np.sort(np.random.default_rng(7).choice(np.flatnonzero(~data.holdout_mask()), 64, replace=False))
var = modes.posterior_variance(model, data.to_tensor_batch(imgs[dev_idx]), torch.tensor(sig)).tolist()
res["var"] = var
# R12 bandwidth: glimpse spread, per feature space (nats of an H-neighbour under each)
spread = {k: modes.glimpse_spread(model, data.to_tensor_batch(imgs[dev_idx]), sp, torch.tensor(sig), k).tolist()
          for k in ("pixel", "bottleneck")}
res["spread"] = spread
res["raw"] = {h: float(np.mean(v)) for h, v in raw.items()}
print(f"raw pixels: d(H2)/d(H1)={res['raw'][2] / res['raw'][1]:.3f} d(H3)/d(H1)={res['raw'][3] / res['raw'][1]:.3f}")
for k in ("pixel", "bottleneck"):
    for s in sig:
        m = {h: float(np.mean(acc[k][s][h])) for h in (1, 2, 3)}
        res[k][str(s)] = {"d": m, "r2": m[2] / m[1], "r3": m[3] / m[1]}
        vs = spread[k][sig.index(s)]
        res[k][str(s)]["nats_spread"] = {h: m[h] / (2 * vs) for h in (1, 2, 3)}
        extra = f"  [spread kernel: H1 {m[1] / (2 * vs):.2f}, H2 {m[2] / (2 * vs):.2f}, H3 {m[3] / (2 * vs):.2f} nats]"
        if k == "pixel":  # the learner's log kernel: -d^2 / (2 v_s); nats by which an H-neighbour is down-weighted
            v = var[sig.index(s)]
            res[k][str(s)]["nats"] = {h: m[h] / (2 * v) for h in (1, 2, 3)}
            extra += f"  MMSE kernel: H1 {m[1] / (2 * v):.1f} nats, H3 {m[3] / (2 * v):.1f} nats"
        print(f"{k:10s} sigma {s:6.3f}: d(H2)/d(H1)={m[2] / m[1]:.3f} d(H3)/d(H1)={m[3] / m[1]:.3f}{extra}", flush=True)
json.dump(res, open(args.out, "w"), indent=1)
