"""Debug (not reported): Jacobian trace at the converged mode vs at the noisy observation, and log p(x0|c) per level
under (C) Laplace covariance at the mode (2609.13047 Eq. 9) and (A) Tweedie posterior covariance at the observation."""
import os, sys, math
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data
from dpsych.pretrained import load_idiff
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
imgs = np.load("/coc/flash10/ksingara3/data/imagenet_taxo64/images.npy", mmap_mode="r")
meta = np.load("/coc/flash10/ksingara3/data/imagenet_taxo64/meta.npz")
val = np.flatnonzero(meta["split"] == 1)
X = data.to_tensor_batch(np.asarray(imgs[np.sort(np.random.default_rng(0).choice(val, 64, replace=False))])).to(dev)
d = X[0].numel()
model = load_idiff(dev)
g = torch.Generator(device=dev).manual_seed(3)
def trJ(D, x, k=4):
    t = 0
    for _ in range(k):
        v = (torch.randint(0, 2, x.shape, device=dev, generator=g) * 2 - 1).float()
        _, jv = torch.func.jvp(D, (x,), (v,)); t = t + (v * jv).flatten(1).sum(1)
    return t / k / d
for s in np.exp(np.linspace(np.log(0.02), np.log(20), 16)):
    s = float(s)
    D = lambda z: model(z, torch.full((z.shape[0],), s, device=dev), None).float()
    with torch.no_grad():
        xs = X + s * torch.randn(X.shape, device=dev, generator=g)
        x = xs.clone()
        for _ in range(60): x = x + 0.5 * (D(x) - x)
        res = float(((D(x) - x) ** 2).mean())
    tm, to = trJ(D, x), trJ(D, xs)
    fit = ((X - x) ** 2).flatten(1).mean(1)
    def lp(v): v = v.clamp(min=1e-12); return float((-0.5 * fit / v - 0.5 * torch.log(2 * math.pi * v)).mean())
    vC, vA = s ** 2 * tm, s ** 2 * to
    print(f"sigma {s:7.3f}: fit {float(fit.mean()):.4f} | trJ/d mode {float(tm.mean()):+.5f} (min {float(tm.min()):+.5f}) obs {float(to.mean()):.4f} | "
          f"logp C {lp(vC):12.2f}  A {lp(vA):8.3f} | resid {res:.1e}", flush=True)
