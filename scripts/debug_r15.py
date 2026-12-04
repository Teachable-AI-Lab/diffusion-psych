"""Debug (not reported): one SM98 participant with the R15 learner; per level: basins, mean PMI weight, label purity."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import basins, data, designs, procedures
from dpsych.learner import build, load_developed
from dpsych.zw_adapters import EdmEps
dev = torch.device("cuda")
developed = load_developed("/coc/flash10/ksingara3/diffusion-psych/runs/dev/ckpt.pt", dev)
meps = EdmEps(build(developed, dev).eval().requires_grad_(False)).to(dev).eval()
ref = torch.load(f"/coc/flash10/ksingara3/diffusion-psych/results/r15_ref_modes_step{developed['step']}.pt", map_location=dev)
imgs = data.images(mmap=True)
d = designs.DESIGNS["sm98"]()
L = basins.BasinLearner(meps, list(d.labels), ref, seed=0)
rec = procedures.run_subject(d, L, 0, imgs, condition="canonical", n_test_photos=4, max_runs=8)
print("trials", len(rec["trials"]))
for li, t in enumerate(L.t_grid):
    nb = len(L.reps[li]); c = np.array(L.counts[li]); rc = np.array(L.rcount[li])
    purity = (c.max(1).sum() / c.sum()) if len(c) else float("nan")
    print(f"t {t:3d}: {nb:3d} basins; studied per basin {c.sum(1).astype(int).tolist()[:12]}; ref per basin {rc.tolist()[:12]}; label purity {purity:.2f}")
keys = list(L.cache)[:14]
W = np.stack([L._evidence(L.cache[k])[1] for k in keys]); P = np.stack([L._evidence(L.cache[k])[2] for k in keys])
print("mean level weight", np.round(W.mean(0), 3).tolist()); print("mean PMI", np.round(P.mean(0), 2).tolist())
