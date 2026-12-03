"""Mode paths of one representative photograph per class (rows) across noise levels (columns), from
scripts/basic_level.py output (modes_all); first column = the photograph. 2609.13047 Fig. 3 style."""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
run = sys.argv[1] if len(sys.argv) > 1 else "/coc/flash10/ksingara3/diffusion-psych/results/basic_level_idiff_all"
out = sys.argv[2] if len(sys.argv) > 2 else "/coc/flash10/ksingara3/diffusion-psych/figures/taxonomy_idiff_modepaths.png"
TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
res = json.load(open(run + ".json")); mz = np.load(run + "_modes.npz")
M = mz["modes_all"]; sig = res["levels"]  # (L, R, 3, 64, 64)
imgs = np.load(os.path.join(TAXO, "images.npy"), mmap_mode="r"); meta = np.load(os.path.join(TAXO, "meta.npz"))
classes = json.load(open(os.path.join(TAXO, "classes.json")))
classes = classes["classes"] if isinstance(classes, dict) and "classes" in classes else classes
rng = np.random.default_rng(0); first, names = [], []
for c in classes:
    pool = np.flatnonzero((meta["class_idx"] == c["index"]) & (meta["split"] == 1))
    pick = np.sort(rng.choice(pool, min(20, len(pool)), replace=False)); first.append(pick[0]); names.append(f'{c["name"]} ({c["basic"]})')
rows = [i for i, c in enumerate(classes) if c["role"] == "core"] + [i for i, c in enumerate(classes) if c["role"] != "core"][:8]
cols = list(range(0, len(sig), 1))
fig, axs = plt.subplots(len(rows), len(cols) + 1, figsize=(1.0 * (len(cols) + 1), 1.05 * len(rows)))
for r, ci in enumerate(rows):
    axs[r, 0].imshow(np.asarray(imgs[first[ci]])); axs[r, 0].set_ylabel(names[ci], fontsize=6, rotation=0, ha="right", va="center")
    for k, li in enumerate(cols):
        axs[r, k + 1].imshow(((np.transpose(M[li, ci], (1, 2, 0)) + 1) / 2).clip(0, 1))
        if r == 0: axs[r, k + 1].set_title(f"{sig[li]:.2f}", fontsize=6)
for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
axs[0, 0].set_title("photo", fontsize=6)
fig.suptitle("Modes of the pretrained ImageNet-64 model along each photograph's path (columns: noise level sigma)", fontsize=8)
fig.tight_layout(); fig.savefig(out, dpi=150); print("wrote", out)
