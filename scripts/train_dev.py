"""Development phase: unconditional (null-label) EDM training on the MPI3D-real development split.

Self-resumes from <out>/ckpt.pt; leaves a finished run alone. Refuses to run without CUDA.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data  # noqa: E402
from dpsych.edm import edm_loss  # noqa: E402
from dpsych.unet import EDMPrecond, UNet  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", default="/coc/flash10/ksingara3/diffusion-psych/runs/dev")
p.add_argument("--steps", type=int, default=120_000)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--ema", type=float, default=0.9995)
p.add_argument("--ch", type=int, default=128)
p.add_argument("--ckpt_every", type=int, default=2000)
p.add_argument("--max_minutes", type=float, default=225.0, help="exit cleanly before the job time limit")
p.add_argument("--smoke", action="store_true", help="tiny run on a slice, for testing")
p.add_argument("--dataset", default="mpi3d", choices=["mpi3d", "taxo64", "mnist", "fmnist"],
               help="taxo64 = ImageNet taxonomy subset (train split); mnist/fmnist = sanity check of 2609.13047")
p.add_argument("--flip", action="store_true", help="random horizontal flips (natural images only; never for MPI3D)")
args = p.parse_args()

if not torch.cuda.is_available():
    print("NO CUDA - refusing to train on CPU", flush=True)
    sys.exit(97)
dev = torch.device("cuda")
os.makedirs(args.out, exist_ok=True)
ck = os.path.join(args.out, "ckpt.pt")
done = os.path.join(args.out, "FINISHED")
if os.path.exists(done):
    print("already finished", flush=True)
    sys.exit(0)

t0 = time.time()
if args.dataset == "mpi3d":
    imgs = data.images(mmap=True)
    dev_idx = np.flatnonzero(~data.holdout_mask())
elif args.dataset in ("mnist", "fmnist"):  # basic-level sanity check: train split only, test split held out
    from dpsych import mnistlike
    imgs, _ = mnistlike.load(args.dataset, "train")
    dev_idx = np.arange(len(imgs))
else:  # ImageNet taxonomy subset: development = train split only; val split is the held-out pool
    TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
    imgs = np.load(os.path.join(TAXO, "images.npy"), mmap_mode="r")
    dev_idx = np.flatnonzero(np.load(os.path.join(TAXO, "meta.npz"))["split"] == 0)
if args.smoke:
    dev_idx = dev_idx[:20000]
    args.steps, args.ckpt_every = 200, 100
print(f"loading {len(dev_idx)} development photographs into RAM", flush=True)
X = np.empty((len(dev_idx), 64, 64, 3), dtype=np.uint8)
CH = 50_000
for i in range(0, len(dev_idx), CH):
    X[i:i + CH] = imgs[dev_idx[i:i + CH]]
print(f"loaded in {time.time() - t0:.0f}s", flush=True)

net = UNet(ch=args.ch)
model = EDMPrecond(net).to(dev)
ema = copy.deepcopy(model).eval().requires_grad_(False)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
opt = torch.optim.Adam(model.parameters(), lr=args.lr, fused=True)
ema_p, model_p = list(ema.parameters()), list(model.parameters())
step = 0
if os.path.exists(ck):
    s = torch.load(ck, map_location=dev)
    model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
    step = s["step"]
    print(f"resumed at step {step}", flush=True)
print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)

rng = np.random.default_rng(step + 1)
null = torch.zeros(args.batch, dtype=torch.long, device=dev)


def save():
    tmp = ck + ".tmp"
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                "args": vars(args)}, tmp)
    os.replace(tmp, ck)


tl, losses, tdata = time.time(), [], 0.0
while step < args.steps:
    td = time.time()
    b = np.sort(rng.integers(0, len(X), args.batch))
    x = torch.from_numpy(X[b]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 127.5 - 1
    if args.flip:
        fl = torch.rand(x.shape[0], device=dev) < 0.5
        x = torch.where(fl[:, None, None, None], x.flip(-1), x)
    tdata += time.time() - td
    # no flip augmentation: horizontal position is a category-relevant physical factor
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = edm_loss(model, x, null).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    for g in opt.param_groups:
        g["lr"] = args.lr * min(1.0, (step + 1) / 2000)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        torch._foreach_lerp_(ema_p, model_p, 1 - args.ema)
    step += 1
    losses.append(loss.item())
    if step % 200 == 0:
        print(f"step {step} loss {np.mean(losses):.4f} {200 / (time.time() - tl):.2f} it/s (data {tdata:.1f}s)", flush=True)
        tl, losses, tdata = time.time(), [], 0.0
    if step % args.ckpt_every == 0:
        save()
    if (time.time() - t0) / 60 > args.max_minutes:
        save()
        print("time budget reached; exiting for resubmission", flush=True)
        sys.exit(3)
save()
open(done, "w").write(str(step))
print("FINISHED", flush=True)
