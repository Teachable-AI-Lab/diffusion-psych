"""Debug (not a reported run): Jacobian trace of D via torch.func.jvp vs finite differences."""
import os, sys, math, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data
from dpsych.pretrained import load_idiff
from dpsych.learner import build, load_developed
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
imgs = np.load("/coc/flash10/ksingara3/data/imagenet_taxo64/images.npy", mmap_mode="r")
X = data.to_tensor_batch(np.asarray(imgs[:8])).to(dev)
d = X[0].numel()
for name, model in (("idiff", load_idiff(dev)), ("taxo_dev", build(load_developed("/coc/flash10/ksingara3/diffusion-psych/runs/taxo_dev/ckpt.pt", dev), dev).eval().requires_grad_(False))):
    for s in (0.02, 0.2, 1.0, 5.0):
        D = lambda z: model(z, torch.full((z.shape[0],), s, device=dev), torch.zeros(z.shape[0], dtype=torch.long, device=dev)).float()
        x = X + s * torch.randn_like(X)
        v = (torch.randint(0, 2, x.shape, device=dev) * 2 - 1).float()
        out, jv = torch.func.jvp(D, (x,), (v,))
        tr_jvp = float((v * jv).flatten(1).sum(1).mean()) / d
        h = 1e-3 * max(s, 0.05)
        with torch.no_grad():
            fd = (D(x + h * v) - D(x - h * v)) / (2 * h)
        tr_fd = float((v * fd).flatten(1).sum(1).mean()) / d
        print(f"{name} sigma {s}: tr/d jvp {tr_jvp:.4f}  fd {tr_fd:.4f}  |jv| {float(jv.abs().mean()):.3e}  out-D {float((out - D(x)).abs().max()):.2e}", flush=True)
