"""Overview figure: the 14 SM98 training photographs one simulated participant sees (canonical condition), with codes."""
import os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data, designs

d = designs.DESIGNS["sm98"]()
imgs = data.images(mmap=True)
s = int(sys.argv[1]) if len(sys.argv) > 1 else 0
real = designs.realize(d, s)
nrng = np.random.default_rng(5000 + s)
fixed = {}
for f in data.FACTORS:
    if f in real.dim_factor or (f == "horizontal" and {"hhalf", "hoff"} & set(real.dim_factor)):
        continue
    if f in ("horizontal", "vertical"):
        fixed[f] = int(nrng.integers(10, 30))
    elif f == "color":
        fixed[f] = int(nrng.choice(designs.COLORS4))
    elif f == "shape":
        fixed[f] = int(nrng.choice(designs.SHAPES4))
    elif f == "size":
        fixed[f] = int(nrng.integers(2))
    else:
        fixed[f] = int(nrng.integers(3))
fig, axs = plt.subplots(2, 7, figsize=(12, 4.2))
for k, it in enumerate(d.train):
    spec = dict(real.spec(it.code), **fixed)
    spec = {a: (v[len(v) // 2] if isinstance(v, tuple) else v) for a, v in spec.items()}
    ix = int(data.factor_index(**spec)[0])
    ax = axs[k // 7, k % 7]
    ax.imshow(np.asarray(imgs[ix])); ax.set_xticks([]); ax.set_yticks([])
    code = "".join(map(str, it.code))
    ax.set_title(f"{it.label}: {code}" + (" (exception)" if k % 7 == 6 else " (prototype)" if k % 7 == 0 else ""), fontsize=8)
fig.suptitle(f"SM98 training photographs, participant {s} (features: {', '.join(real.dim_factor)})", fontsize=9)
fig.tight_layout()
fig.savefig("docs/overview/stimuli_sm98.png", dpi=150)
print("saved", real.dim_factor)
