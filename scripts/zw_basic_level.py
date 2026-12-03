"""Basic level and taxonomy with Zekun Wang's discovery code, verbatim (dpsych/zw_core.py = dccg/_core_discovery.py of
Teachable-AI-Lab/diffusion-concept-decomposition @ paper/4d87098), applied to held-out images as in 2609.13047 Sec. 4.

Per noise level t (a grid on the DDPM linear 1000-step schedule; other schedules use the step of nearest alpha_bar):
  starts   x_t = sqrt(ab) x0 + sqrt(1 - ab) eps                       (dccg build_noisy_starts, init_mode="query")
  modes    batched_adam_ascent, lr = 0.3 (1 - ab_t) ("adaptive"), 150 iterations, clamp [-1, 1]   (dccg defaults)
  var      diagonal Laplace covariance in x_t space (batched_diag_jx0: 8 Hutchinson probes, FD step 5e-3;
           batched_cluster_var_xt)                                     (dccg defaults)
  LL       log p(x0 | c) under N(sqrt(ab) x0; m, sigma_c^2 + (1 - ab)), MI = LL - 1/2 sum log sigma_c^2 (score_clusters)
  display  Tweedie decode of the mode (decode_tweedie)
Readouts (ours): mean LL and MI per dimension by level (basic level = interior peak, 2609.13047 Sec. 3.4/4.2);
hierarchy by the merge path of 2609.13047 Sec. 4.1 with centroid grouping: a group's centroid is the mean of its
members' modes; two groups merge when their centroids are closer than their variance threshold
||c_a - c_b||^2 <= (V_a + V_b) / 2, V = mean over members of sum_d sigma_c,d^2 (one concept's own spread); merges
persist to coarser levels. Alignment: ARI of the groups with each label level; nearest-other-mode label agreement.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from math import comb

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data, zw_core  # noqa: E402
from dpsych.zw_adapters import EdmEps, IdiffEps, ddpm_linear_alphas_cumprod, nearest_step  # noqa: E402

TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
p = argparse.ArgumentParser()
p.add_argument("--model", default="mnist_dev", choices=["idiff", "edm2", "rcg", "taxo_dev", "mnist_dev", "fmnist_dev"])
p.add_argument("--per_class", type=int, default=50)
p.add_argument("--t_grid", default="10,25,50,75,100,150,200,250,300,400,500,600,800")
p.add_argument("--n_iters", type=int, default=150)
p.add_argument("--lr_base", type=float, default=0.3)
p.add_argument("--n_probes", type=int, default=8)
p.add_argument("--fd_step", type=float, default=5e-3)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--out", default="")
args = p.parse_args()
dataset = {"mnist_dev": "mnist", "fmnist_dev": "fmnist"}.get(args.model, "taxo")
out = args.out or f"/coc/flash10/ksingara3/diffusion-psych/results/zw_basic_{args.model}"
dev = torch.device("cuda")

enc = None
if args.model == "rcg":  # pretrained unconditional representation diffusion (RCG RDM over MoCo v3 ViT-B reps)
    from dpsych.rcg_adapter import load_rcg
    model, rcg_enc = load_rcg(dev)
elif args.model == "edm2":  # pretrained unconditional latent model (EDM2-S, ImageNet-512, SD-VAE latents)
    from dpsych.zw_adapters import load_edm2
    den, enc = load_edm2(dev)
    model = EdmEps(den).to(dev).eval()
elif args.model == "idiff":
    from dpsych.pretrained import load_idiff
    model = IdiffEps(load_idiff(dev)).to(dev).eval()
else:
    from dpsych.learner import build, load_developed
    edm = build(load_developed(f"/coc/flash10/ksingara3/diffusion-psych/runs/{args.model}/ckpt.pt", dev), dev)
    model = EdmEps(edm.eval().requires_grad_(False)).to(dev).eval()
sched = model.scheduler

# ---- held-out images and labels (three label levels; MNIST-like: the class in all three) ----
rng = np.random.default_rng(0)
idx, lab = [], {"superordinate": [], "basic": [], "subordinate": []}
if dataset == "taxo":
    imgs = np.load(os.path.join(TAXO, "images.npy"), mmap_mode="r")
    meta = np.load(os.path.join(TAXO, "meta.npz"))
    classes = json.load(open(os.path.join(TAXO, "classes.json")))
    classes = classes["classes"] if isinstance(classes, dict) and "classes" in classes else classes
    for c in classes:
        pool = np.flatnonzero((meta["class_idx"] == c["index"]) & (meta["split"] == 1))
        pick = np.sort(rng.choice(pool, min(args.per_class, len(pool)), replace=False))
        idx += pick.tolist()
        for _ in pick:
            lab["superordinate"].append(c["superordinate"]); lab["basic"].append(c["basic"]); lab["subordinate"].append(c["name"])
else:
    from dpsych import mnistlike
    imgs, y = mnistlike.load(dataset, "test")
    for ci, name in enumerate(mnistlike.CLASSES[dataset]):
        pick = np.sort(rng.choice(np.flatnonzero(y == ci), args.per_class, replace=False))
        idx += pick.tolist()
        for _ in pick:
            for k in lab:
                lab[k].append(name)
idx = np.array(idx)
if args.model in ("edm2", "rcg"):  # the same val photographs, re-read at full resolution and encoded
    RES = 512 if args.model == "edm2" else 256
    from PIL import Image
    from dpsych.zw_adapters import edm2_latents
    fn = meta["filename"][idx]
    def load512(name):
        im = Image.open(os.path.join("/coc/dataset/ImageNet/ILSVRC2012/val", str(name))).convert("RGB")
        s = RES / min(im.size)
        im = im.resize((max(RES, round(im.size[0] * s)), max(RES, round(im.size[1] * s))), Image.BICUBIC)
        l, t = (im.size[0] - RES) // 2, (im.size[1] - RES) // 2
        return np.asarray(im.crop((l, t, l + RES, t + RES)))
    photos = np.stack([load512(n) for n in fn])
    if args.model == "edm2":
        X = edm2_latents(enc, photos, dev)
    else:
        from dpsych.rcg_adapter import rcg_reps
        X = rcg_reps(rcg_enc, photos, dev)
else:
    X = data.to_tensor_batch(np.asarray(imgs[idx])).to(dev)
clamp = (float(X.min()), float(X.max())) if args.model in ("edm2", "rcg") else (-1.0, 1.0)  # modes in the data hull
N, D = X.shape[0], X[0].numel()
L = {k: np.array(v) for k, v in lab.items()}
reps = np.array([np.flatnonzero(L["subordinate"] == n)[0] for n in dict.fromkeys(L["subordinate"])])
print(f"model {args.model}; {N} held-out images, {len(reps)} classes", flush=True)


def ari(a, b):
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    C = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(C, (ai, bi), 1)
    sc = sum(comb(int(n), 2) for n in C.ravel())
    sa = sum(comb(int(n), 2) for n in C.sum(1))
    sb = sum(comb(int(n), 2) for n in C.sum(0))
    tot = comb(len(a), 2)
    e = sa * sb / tot
    mx = (sa + sb) / 2
    return float((sc - e) / (mx - e)) if mx != e else 0.0


def agglomerate(groups, modes_flat, vsum, kernel_var=None):
    """Merge groups (persisting from finer levels) by centroid distance. Default (2026-12-03, registered in PLAN_TAXONOMY
    T4): scale-space rule, two concepts are one mode of the smoothed density when their centroids are within twice the
    kernel width, ||c_a - c_b|| <= 2 sqrt(1 - ab) (a two-component Gaussian mixture is unimodal along the line joining
    its means iff their separation <= 2 sd). kernel_var=None: the earlier Laplace-variance threshold (V_a + V_b) / 2."""
    """Merge groups (persisting from finer levels) by centroid distance vs. mean variance threshold."""
    ids = sorted(set(groups.tolist()))
    mem = {g: np.flatnonzero(groups == g) for g in ids}
    cen = {g: modes_flat[mem[g]].mean(0) for g in ids}
    V = {g: float(vsum[mem[g]].mean()) for g in ids}
    while len(ids) > 1:
        Cm = torch.stack([cen[g] for g in ids])
        d2 = torch.cdist(Cm, Cm) ** 2
        Vt = torch.tensor([V[g] for g in ids], device=Cm.device)
        ratio = d2 / (4 * kernel_var) if kernel_var is not None else d2 / ((Vt[:, None] + Vt[None, :]) / 2)
        ratio.fill_diagonal_(float("inf"))
        r = float(ratio.min())
        if r > 1.0:
            break
        a, b = np.unravel_index(int(torch.argmin(ratio)), ratio.shape)
        ga, gb = ids[a], ids[b]
        mem[ga] = np.concatenate([mem[ga], mem[gb]])
        cen[ga] = modes_flat[mem[ga]].mean(0)
        V[ga] = float(vsum[mem[ga]].mean())
        groups[mem[gb]] = ga
        ids.remove(gb)
        del mem[gb], cen[gb], V[gb]
    return groups


ab_lin = ddpm_linear_alphas_cumprod()
t_ref = [int(t) for t in args.t_grid.split(",")]
res = {"model": args.model, "N": N, "t_ref": t_ref, "ab": [], "sigma": [], "t_model": [], "ll": [], "mi": [],
       "nn_agree": {k: [] for k in L}, "ari": {k: [] for k in L}, "n_concepts": [], "grad_norm_end": []}
groups = np.arange(N)
dec_reps, ll_all, mi_all, groups_all = [], [], [], []
modes_save, vsum_save = [], []
for tr in t_ref:
    ab_target = float(ab_lin[tr])
    tm = tr if args.model != "idiff" else nearest_step(sched.alphas_cumprod, ab_target)
    ab = float(sched.alphas_cumprod[tm])
    t_labels = torch.full((N,), tm, dtype=torch.long, device=dev)
    g = torch.Generator(device=dev).manual_seed(1000 + tr)
    with torch.no_grad():
        x_starts = math.sqrt(ab) * X + math.sqrt(1 - ab) * torch.randn(X.shape, device=dev, generator=g)
        modes, gtr, _ = zw_core.batched_adam_ascent(model, sched, x_starts, t_labels,
                                                    zw_core.make_lr_fn("adaptive", args.lr_base, sched), args.n_iters,
                                                    batch_size=args.batch, return_trace=True, clamp_range=clamp)
        djx = zw_core.batched_diag_jx0(model, sched, modes, t_labels, n_probes=args.n_probes, fd_step=args.fd_step,
                                       batch_size=args.batch, seed=7 + tr)
        var = zw_core.batched_cluster_var_xt(djx, t_labels, sched)            # (N, D) in x_t space
        diff = (math.sqrt(ab) * X - modes).reshape(N, D)
        marg = var + (1 - ab)
        ll = -0.5 * ((diff * diff / marg) + torch.log(marg)).sum(1)          # score_clusters, per own image
        mi = ll - 0.5 * torch.log(var).sum(1)
        # x0-space concept Gaussian (dccg README, PoE section: mu = m / sqrt(ab), sigma0^2 = sigma_c^2 / ab); 2609.13047
        # Eq. 15 scores held-out x0 under it, without the convolution, so fit and log-variance trade off over levels
        v0 = var / ab
        ll0 = -0.5 * (((X.reshape(N, D) - modes.reshape(N, D) / math.sqrt(ab)) ** 2) / v0 + torch.log(2 * math.pi * v0)).sum(1)
        if args.model == "rcg":  # representations have no image decoder; prototypes are shown as nearest photos
            dec = torch.zeros(N, 3, 8, 8, device=dev)
        elif enc is None:
            dec = zw_core.decode_tweedie(model, sched, modes, t_labels, batch_size=args.batch)
        else:  # Tweedie x0 in latent space (no pixel clamp), shown for the class representatives only, via the VAE
            eps_r = model(modes[reps], t_labels[reps]).sample
            x0r = (modes[reps] - math.sqrt(1 - ab) * eps_r) / math.sqrt(ab)
            pix = enc.decode(x0r).float()
            dec = torch.zeros(N, 3, 128, 128, device=dev)
            dec[reps] = torch.nn.functional.interpolate(pix, size=(128, 128), mode="area") / 127.5 - 1
    mf = modes.reshape(N, D)
    groups = agglomerate(groups.copy(), mf, var.sum(1), kernel_var=1 - ab)
    modes_save.append(mf.half().cpu().numpy()); vsum_save.append(var.sum(1).cpu().numpy())
    d2 = torch.cdist(mf, mf); d2.fill_diagonal_(float("inf")); nn_ = d2.argmin(1).cpu().numpy()
    res["ab"].append(ab); res["sigma"].append(math.sqrt((1 - ab) / ab)); res["t_model"].append(tm)
    res["ll"].append(float(ll.mean()) / D); res["mi"].append(float(mi.mean()) / D)
    res.setdefault("ll0", []).append(float(ll0.mean()) / D)
    res["grad_norm_end"].append(float(gtr[-1]))
    res["n_concepts"].append(int(len(np.unique(groups))))
    for k, v in L.items():
        res["nn_agree"][k].append(float((v[nn_] == v).mean()))
        res["ari"][k].append(ari(groups, v))
    dec_reps.append(dec[reps].cpu().numpy()); ll_all.append(ll.cpu().numpy()); mi_all.append(mi.cpu().numpy())
    groups_all.append(groups.copy())
    print(f"t {tr:4d} (model t {tm}, sigma {res['sigma'][-1]:.3f}): LL/D {res['ll'][-1]:.4f} LL0/D {res['ll0'][-1]:.4f} MI/D {res['mi'][-1]:.4f} "
          f"|score| end {gtr[-1]:.1f}; {res['n_concepts'][-1]} concepts; ARI sup {res['ari']['superordinate'][-1]:.3f} "
          f"basic {res['ari']['basic'][-1]:.3f} sub {res['ari']['subordinate'][-1]:.3f}; NN-mode same "
          f"{res['nn_agree']['basic'][-1]:.2f} (basic)", flush=True)
for k, v in L.items():
    res.setdefault("chance", {})[k] = float(np.mean([(v == v[i]).sum() - 1 for i in range(N)]) / (N - 1))
res["peak_ll_t"] = t_ref[int(np.argmax(res["ll"]))]
res["peak_mi_t"] = t_ref[int(np.argmax(res["mi"]))]
res["peak_ll0_t"] = t_ref[int(np.argmax(res["ll0"]))]
print("chance", res["chance"], "\nPEAK LL at t", res["peak_ll_t"], "; PEAK MI at t", res["peak_mi_t"], flush=True)
json.dump(res, open(out + ".json", "w"), indent=1)
np.save(out + "_modes.npy", np.stack(modes_save)); np.save(out + "_vsum.npy", np.stack(vsum_save))
np.savez_compressed(out + ".npz", dec_reps=np.stack(dec_reps), groups=np.stack(groups_all), ll=np.stack(ll_all),
                    mi=np.stack(mi_all), idx=idx, labels_sub=L["subordinate"], labels_basic=L["basic"],
                    labels_sup=L["superordinate"])
