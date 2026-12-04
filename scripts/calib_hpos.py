"""Calibration (R17 stimulus design, fixed before any SM98 run): salience of a horizontal-position change of distance
DELTA to the developed model, measured as the number of noise levels (T_GRID, 10) at which two canonical photos
(all other factors fixed, drawn as in procedures.run_subject canonical) share a basin (modes within 2 sqrt(1 - ab), the
basin rule). 16 random fixed settings x start positions. Reference: one-feature changes of the five object factors share
2.9-3.4 levels (REGISTRY, SM98 salience)."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import basins, data, designs
from dpsych.learner import build, load_developed
from dpsych.zw_adapters import EdmEps
dev = torch.device("cuda")
developed = load_developed("/coc/flash10/ksingara3/diffusion-psych/runs/dev/ckpt.pt", dev)
meps = EdmEps(build(developed, dev).eval().requires_grad_(False)).to(dev).eval()
imgs = data.images(mmap=True)
ab = meps.scheduler.alphas_cumprod[list(basins.T_GRID)].double()
thr2 = (4 * (1 - ab)).float().to(dev)
rng = np.random.default_rng(17)
DELTAS = (2, 4, 6, 8, 10, 12, 15, 20, 25)
res = {d: [] for d in DELTAS}
for s in range(16):
    fixed = dict(color=int(rng.choice(designs.COLORS4)), shape=int(rng.choice(designs.SHAPES4)), size=int(rng.integers(2)),
                 camera=int(rng.integers(3)), background=int(rng.integers(3)), vertical=int(rng.integers(10, 30)))
    pos = sorted({p for d in DELTAS for p0 in (2, 8, 14) for p in (p0, p0 + d) if p < 40})
    idx = [int(data.factor_index(horizontal=p, **fixed)[0]) for p in pos]
    x = data.to_tensor_batch(np.stack([np.asarray(imgs[i]) for i in idx])).to(dev)
    M = basins.modes_of(meps, x, basins.T_GRID, seed=1000 + s)  # (L, B, D)
    P = {p: b for b, p in enumerate(pos)}
    for d in DELTAS:
        for p0 in (2, 8, 14):
            if p0 + d < 40:
                a, b = P[p0], P[p0 + d]
                res[d].append(int((((M[:, a] - M[:, b]) ** 2).sum(1) <= thr2).sum()))
for d in DELTAS:
    print(f"delta {d:2d}: levels shared {np.mean(res[d]):.2f} (n {len(res[d])})")
