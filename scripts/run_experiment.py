"""Simulate participants of one classic design with the developed diffusion learner.

Procedures follow the original studies (and cobweb-psych):
  ms78_exp1/2  runs of the training items until criterion (error-free runs) or max runs, then transfer test.
  hr77         132 shuffled feedback trials (Either items get a random Club 1/2 label), then test:
               classification (Club 1 vs 2) + recognition (PMI with the lab context).
  sm98         40 shuffled blocks of 14; after each 4-block segment every item is classified.
  shj_typeN    blocks of the 8 items x block_reps; per-trial accuracy per block.
Each trial shows a fresh photograph from the held-out pool. One JSON per participant.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data, designs, edm  # noqa: E402
from dpsych.learner import DiffusionLearner, load_developed  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--design", required=True)
p.add_argument("--ckpt", default="/coc/flash10/ksingara3/diffusion-psych/runs/dev/ckpt.pt")
p.add_argument("--tag", default="default")
p.add_argument("--subjects", default="", help="e.g. 0:8 (python slice of participant ids); default all")
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--k", type=int, default=4)
p.add_argument("--params", default="all")
p.add_argument("--n_test_photos", type=int, default=4)
p.add_argument("--n_sigma", type=int, default=24)
p.add_argument("--n_eps", type=int, default=2)
p.add_argument("--train_n_sigma", type=int, default=12, help="cheaper estimate for responses during training")
p.add_argument("--max_runs", type=int, default=0, help="override design max runs/blocks (pilots)")
args = p.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type != "cuda":
    print("WARNING: running on CPU", flush=True)
design = designs.DESIGNS[args.design]()
out_dir = f"/coc/flash10/ksingara3/diffusion-psych/results/{args.design}/{args.tag}"
os.makedirs(out_dir, exist_ok=True)
json.dump(vars(args), open(os.path.join(out_dir, "args.json"), "w"), indent=1)
imgs = data.images(mmap=True)
developed = load_developed(args.ckpt, dev)
print(f"developed model step {developed['step']}", flush=True)
labels = list(design.labels)

subj_ids = list(range(design.n_subjects))
if args.subjects:
    a, b = (int(v) for v in args.subjects.split(":"))
    subj_ids = subj_ids[a:b]


def photo(sampler, spec, n=1):
    idx = np.sort(sampler.draw(spec, n))
    return data.to_tensor_batch(imgs[idx]), idx


def classify(L, x, n_sigma):
    L.sigmas = edm.sigma_grid(n_sigma)
    return L.classify(x).cpu().numpy()


def test_items(L, sampler, real, items, recog=False):
    rows = []
    for it in items:
        x, idx = photo(sampler, real.spec(it.code), args.n_test_photos)
        post = classify(L, x, args.n_sigma)
        row = {"item": it.name, "kind": it.kind, "label": it.label, "freq": it.freq,
               "post": post.tolist(), "photos": idx.tolist()}
        if recog:
            row["pmi"] = L.recognize(x).cpu().numpy().tolist()
        rows.append(row)
    return rows


for s in subj_ids:
    f_out = os.path.join(out_dir, f"subj_{s:03d}.json")
    if os.path.exists(f_out):
        continue
    t0 = time.time()
    real = designs.realize(design, seed=1000 + s)
    sampler = data.ItemSampler(pool="holdout", seed=2000 + s)
    rng = np.random.default_rng(3000 + s)
    L = DiffusionLearner(developed, labels, dev, lr=args.lr, k_steps=args.k, params=args.params,
                         n_sigma=args.n_sigma, n_eps=args.n_eps, seed=s)
    rec = {"subject": s, "design": args.design, "dim_factor": real.dim_factor,
           "values": [[list(v) if isinstance(v, tuple) else v for v in vals] for vals in real.values],
           "trials": [], "tests": {}}

    def trial(it, label_given, block):
        x, idx = photo(sampler, real.spec(it.code), 1)
        post = classify(L, x, args.train_n_sigma)[0]
        L.study(x, label_given)
        rec["trials"].append({"block": block, "item": it.name, "label": label_given,
                              "p_correct": float(post[labels.index(label_given)]),
                              "correct": int(np.argmax(post) == labels.index(label_given)), "photo": int(idx[0])})
        return rec["trials"][-1]["correct"]

    if design.name.startswith("ms78"):
        max_runs = args.max_runs or design.extra["max_runs"]
        streak = 0
        for run in range(max_runs):
            order = rng.permutation(len(design.train))
            errs = sum(1 - trial(design.train[i], design.train[i].label, run) for i in order)
            streak = streak + 1 if errs == 0 else 0
            if streak >= design.extra["criterion_runs"]:
                break
        rec["n_runs"] = run + 1
        rec["tests"]["transfer"] = test_items(L, sampler, real, design.test)
    elif design.name == "hr77":
        seq = [it for it in design.train for _ in range(it.freq)]
        for i in rng.permutation(len(seq)):
            it = seq[i]
            lab = it.label if it.label != "Either" else ("1" if rng.random() < 0.5 else "2")
            trial(it, lab, 0)
        rec["tests"]["final"] = test_items(L, sampler, real, design.test, recog=True)
    elif design.name == "sm98":
        blocks = args.max_runs or design.extra["blocks"]
        bps = design.extra["blocks_per_segment"]
        rec["tests"]["segments"] = []
        for b in range(blocks):
            for i in rng.permutation(len(design.train)):
                trial(design.train[i], design.train[i].label, b)
            if (b + 1) % bps == 0:
                rec["tests"]["segments"].append(test_items(L, sampler, real, design.test))
    elif design.name.startswith("shj"):
        blocks = args.max_runs or design.extra["blocks"]
        for b in range(blocks):
            seq = [i for i in range(len(design.train)) for _ in range(design.extra["block_reps"])]
            for i in rng.permutation(seq):
                trial(design.train[i], design.train[i].label, b)
    rec["seconds"] = time.time() - t0
    json.dump(rec, open(f_out + ".tmp", "w"))
    os.replace(f_out + ".tmp", f_out)
    acc = np.mean([t["correct"] for t in rec["trials"]])
    print(f"subject {s} done in {rec['seconds']:.0f}s, training accuracy {acc:.3f}", flush=True)
