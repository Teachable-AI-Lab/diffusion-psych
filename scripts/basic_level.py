"""Basic level of a developed diffusion model, by the procedure of Diffusion Models and Concept Formation
(arXiv 2609.13047v2, Sec. 3.2, 3.4, 4.2), on the everyday-objects taxonomy (ImageNet val photographs).

For every held-out photograph x0 and every noise level sigma (EDM convention x_sigma = x0 + sigma eps):
  mode path   x <- x_sigma; repeat x <- x + gamma (D(x; sigma) - x)   (score ascent, s = (D - x) / sigma^2, Eq. 6)
              until the fixed point D(x*) = x*: the concept c the photograph falls into at this level, prototype m_c = x*
  local cov   isotropic per concept, v_c I (Cobweb's node Gaussian N(mu_c, sigma_c^2 I), 2609.13047 Sec. 2.1), with
              v_c = sigma^2 tr(dD/dx) / d at the NOISY OBSERVATION: the Tweedie posterior variance Cov[x0 | x_sigma] of the
              photograph (Hutchinson trace, exact JVPs). Eq. 9 evaluates the Jacobian at the mode instead; for both
              trained networks its trace there is NEGATIVE at every level (scripts/debug_modevar.py, -0.29 to -0.02 per
              dim), not a covariance, so it cannot be used. Modes are clamped to [-1, 1] (the data range): true modes
              of the smoothed data density lie in its convex hull, and unclamped ascent drifts outside at high noise.
  log p(x0 | c) = -1/2 sum_j (x0_j - m_j)^2 / v_j - 1/2 sum_j log(2 pi v_j)   (Eq. 15)
Distinctiveness D(sigma) = mean over photographs of log p(x0 | c) (+ a constant, Eq. 14-16); the basic level is the
interior peak sigma*. Not in the paper, added to read the taxonomy: at each sigma, the share of photographs whose
nearest other mode (Euclidean) carries the same superordinate / basic / subordinate label, and the per-photograph
argmax level of Eq. 13. The modes at sigma* are saved as the basic-level prototypes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data  # noqa: E402

TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
p = argparse.ArgumentParser()
p.add_argument("--model", default="idiff", choices=["idiff", "taxo_dev", "mnist_dev", "fmnist_dev"])
p.add_argument("--classes", default="all", choices=["all", "core", "filler"])
p.add_argument("--per_class", type=int, default=20)
p.add_argument("--n_levels", type=int, default=16)
p.add_argument("--smin", type=float, default=0.02)
p.add_argument("--smax", type=float, default=20.0)
p.add_argument("--steps", type=int, default=60)
p.add_argument("--gamma", type=float, default=0.5)
p.add_argument("--probes", type=int, default=8)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--out", default="")
args = p.parse_args()
dataset = {"mnist_dev": "mnist", "fmnist_dev": "fmnist"}.get(args.model, "taxo")
out = args.out or f"/coc/flash10/ksingara3/diffusion-psych/results/basic_level_{args.model}_{args.classes}.json"

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False  # exact JVPs / small differences
torch.backends.cudnn.allow_tf32 = False
if args.model == "idiff":
    from dpsych.pretrained import load_idiff
    model = load_idiff(dev)
else:
    from dpsych.learner import build, load_developed
    model = build(load_developed(f"/coc/flash10/ksingara3/diffusion-psych/runs/{args.model}/ckpt.pt", dev), dev)
    model = model.eval().requires_grad_(False)


def D(x, s):
    return model(x, torch.full((x.shape[0],), s, device=dev), torch.zeros(x.shape[0], dtype=torch.long, device=dev)).float()


rng = np.random.default_rng(0)
idx, lab = [], {"superordinate": [], "basic": [], "subordinate": []}
if dataset == "taxo":
    imgs = np.load(os.path.join(TAXO, "images.npy"), mmap_mode="r")
    meta = np.load(os.path.join(TAXO, "meta.npz"))
    classes = json.load(open(os.path.join(TAXO, "classes.json")))
    classes = classes["classes"] if isinstance(classes, dict) and "classes" in classes else classes
    use = [c for c in classes if args.classes == "all" or c["role"] == args.classes]
    for c in use:
        pool = np.flatnonzero((meta["class_idx"] == c["index"]) & (meta["split"] == 1))
        pick = np.sort(rng.choice(pool, min(args.per_class, len(pool)), replace=False))
        idx += pick.tolist()
        for _ in pick:
            lab["superordinate"].append(c["superordinate"]); lab["basic"].append(c["basic"]); lab["subordinate"].append(c["name"])
else:  # MNIST / Fashion-MNIST test split (the paper's setting): one label level, copied into all three slots
    from dpsych import mnistlike
    imgs, y = mnistlike.load(dataset, "test")
    use = mnistlike.CLASSES[dataset]
    for ci, name in enumerate(use):
        pick = np.sort(rng.choice(np.flatnonzero(y == ci), args.per_class, replace=False))
        idx += pick.tolist()
        for _ in pick:
            for k in lab:
                lab[k].append(name)
idx = np.array(idx)
X = data.to_tensor_batch(np.asarray(imgs[idx])).to(dev)
N, d = X.shape[0], X[0].numel()
print(f"model {args.model}; {len(use)} classes, {N} held-out images", flush=True)

# sanity: denoising MSE per pixel (should be << sigma^2 at small sigma, ~data variance at large sigma)
with torch.no_grad():
    g = torch.Generator(device=dev).manual_seed(1)
    xs = X[:64]
    msg = []
    for s in (0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0):
        e = torch.randn(xs.shape, device=dev, generator=g)
        msg.append(f"{s}:{float(((D(xs + s * e, s) - xs) ** 2).mean()):.4f}")
    print("denoising MSE", " ".join(msg), f"(data var {float(xs.var()):.3f})", flush=True)

sig = torch.exp(torch.linspace(math.log(args.smin), math.log(args.smax), args.n_levels)).tolist()
res = {"model": args.model, "classes": args.classes, "N": N, "levels": sig, "logp": [], "resid": [], "nn_agree": {},
       "chance": {}}
for k, v in lab.items():
    a = np.array(v)
    res["chance"][k] = float(np.mean([(a == a[i]).sum() - 1 for i in range(N)]) / (N - 1))
    res["nn_agree"][k] = []
logp_all = np.zeros((len(sig), N))
modes_at = {}
D2_all, trV_all = [], []
gen =torch.Generator(device=dev).manual_seed(2)
for li, s in enumerate(sig):
    M = torch.empty_like(X)
    V = torch.empty_like(X)
    resid = []
    for i in range(0, N, args.batch):
        x0 = X[i:i + args.batch]
        with torch.no_grad():
            x = x0 + s * torch.randn(x0.shape, device=dev, generator=gen)
            xobs = x.clone()  # the noisy observation (the glimpse at this level)
            for _ in range(args.steps):
                x = (x + args.gamma * (D(x, s) - x)).clamp(-1, 1)  # modes lie in the convex hull of the data
            resid.append(float(((D(x, s) - x) ** 2).mean()))
        tr = torch.zeros(x.shape[0], device=dev)
        for _ in range(args.probes):
            v = (torch.randint(0, 2, x.shape, device=dev, generator=gen) * 2 - 1).float()
            _, jv = torch.func.jvp(lambda z: D(z, s), (xobs,), (v,))
            tr += (v * jv).flatten(1).sum(1)
        vc = (s ** 2) * (tr / args.probes) / d  # isotropic variance per concept
        M[i:i + args.batch] = x
        V[i:i + args.batch] = vc.clamp(min=1e-8)[:, None, None, None].expand_as(x)
    lp = (-0.5 * ((X - M) ** 2 / V).flatten(1).sum(1) - 0.5 * torch.log(2 * math.pi * V).flatten(1).sum(1)) / d
    logp_all[li] = lp.cpu().numpy()
    res["logp"].append(float(lp.mean()))
    res["resid"].append(float(np.mean(resid)))
    res.setdefault("fit", []).append(float(((X - M) ** 2).mean()))  # mean squared distance photo -> mode
    res.setdefault("vc", []).append(float(V[:, 0, 0, 0].mean()))  # mean concept variance
    # nearest other mode shares the label?
    Mf = M.flatten(1)
    dist = torch.cdist(Mf, Mf)
    dist.fill_diagonal_(float("inf"))
    nn_ = dist.argmin(1).cpu().numpy()
    for k, v in lab.items():
        a = np.array(v)
        res["nn_agree"][k].append(float((a[nn_] == a).mean()))
    modes_at[li] = M.cpu().numpy()
    D2_all.append((dist.masked_fill(torch.isinf(dist), 0.0) ** 2).cpu().numpy().astype(np.float32))
    trV_all.append(V.flatten(1).sum(1).cpu().numpy())
    print(f"sigma {s:7.3f}: mean log p(x|c) {res['logp'][-1]:8.4f} nats/dim (resid {res['resid'][-1]:.2e}; fit {res['fit'][-1]:.4f}, v_c {res['vc'][-1]:.4f}); "
          f"NN-mode same label: sup {res['nn_agree']['superordinate'][-1]:.2f} basic {res['nn_agree']['basic'][-1]:.2f} "
          f"sub {res['nn_agree']['subordinate'][-1]:.2f}", flush=True)
peak = int(np.argmax(res["logp"]))
res["peak_sigma"] = sig[peak]
res["entry_level_hist"] = np.bincount(logp_all.argmax(0), minlength=len(sig)).tolist()  # Eq. 13 per photograph
print(f"chance (same label, random other photo): {res['chance']}")
print(f"BASIC LEVEL (peak of mean log p): sigma* = {sig[peak]:.3f} (index {peak}); per-photo argmax histogram "
      f"{res['entry_level_hist']}", flush=True)


# ---- taxonomy extraction by the merge path (2609.13047v2 Sec. 4.1) --------------------------------------------
# Bottom-up: at the lowest level every photograph's mode is its own concept; at each level, two concepts merge when
# any of their members' modes lie within the variance threshold d^2(m_i, m_j) < tr Sigma_i + tr Sigma_j (the two
# modes are within the spread of one local Gaussian); merges persist to coarser levels, so parents contain children.
def ari(a, b):
    from math import comb
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    C = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(C, (ai, bi), 1)
    sc = sum(comb(int(n), 2) for n in C.ravel())
    sa = sum(comb(int(n), 2) for n in C.sum(1))
    sb = sum(comb(int(n), 2) for n in C.sum(0))
    tot = comb(len(a), 2)
    exp = sa * sb / tot
    mx = (sa + sb) / 2
    return float((sc - exp) / (mx - exp)) if mx != exp else 0.0


parent = np.arange(N)


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


res["tree"] = {"n_concepts": [], "ari": {k: [] for k in lab}}
groups_at = []
for li in range(len(sig)):
    thr = trV_all[li][:, None] + trV_all[li][None, :]
    ii, jj = np.nonzero(np.triu(D2_all[li] < thr, 1))
    for i, j in zip(ii, jj):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    g = np.array([find(i) for i in range(N)])
    groups_at.append(g)
    res["tree"]["n_concepts"].append(int(len(np.unique(g))))
    for k, v in lab.items():
        res["tree"]["ari"][k].append(ari(g, np.array(v)))
    print(f"tree sigma {sig[li]:7.3f}: {res['tree']['n_concepts'][-1]:5d} concepts; ARI sup "
          f"{res['tree']['ari']['superordinate'][-1]:.3f} basic {res['tree']['ari']['basic'][-1]:.3f} "
          f"sub {res['tree']['ari']['subordinate'][-1]:.3f}", flush=True)
res["tree"]["best_sigma"] = {k: sig[int(np.argmax(v))] for k, v in res["tree"]["ari"].items()}
res["tree"]["level_at_peak"] = {k: res["tree"]["ari"][k][peak] for k in lab}
print("TREE: sigma of best match per human level", res["tree"]["best_sigma"], "; ARI at the basic level sigma*:",
      res["tree"]["level_at_peak"], flush=True)
json.dump(res, open(out, "w"), indent=1)
np.savez_compressed(out.replace(".json", "_tree.npz"), groups=np.stack(groups_at), D2=np.stack(D2_all),
                    trV=np.stack(trV_all), logp=logp_all)
np.savez_compressed(out.replace(".json", "_modes.npz"), modes_peak=modes_at[peak], labels_sub=np.array(lab["subordinate"]),
                    labels_basic=np.array(lab["basic"]), levels=np.array(sig),
                    modes_all=np.stack([modes_at[i][::args.per_class] for i in range(len(sig))]))
