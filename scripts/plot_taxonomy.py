"""Draw the taxonomy extracted from a developed model by scripts/basic_level.py (merge path, 2609.13047 Sec. 4.1).

(a) Dendrogram of one representative photograph per class: two leaves join at the lowest noise level at which they fall
    in the same concept (merges persist upward, so the tree is exact). Leaves show the photograph, coloured by
    superordinate; labels give class (basic).
(b) The concepts at one chosen level: for each, a prototype (the mode of a representative member at that level, when one
    is available), its size, and its three most frequent classes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
p = argparse.ArgumentParser()
p.add_argument("--run", default="/coc/flash10/ksingara3/diffusion-psych/results/basic_level_idiff_all")
p.add_argument("--per_class", type=int, default=20)
p.add_argument("--level_sigma", type=float, default=0.8, help="level shown in panel (b): nearest grid level")
p.add_argument("--out", default="/coc/flash10/ksingara3/diffusion-psych/figures/taxonomy_idiff")
args = p.parse_args()

res = json.load(open(args.run + ".json"))
tree = np.load(args.run + "_tree.npz")
mz = np.load(args.run + "_modes.npz")
groups = tree["groups"]  # (L, N)
sig = np.array(res["levels"])
L, N = groups.shape

# photographs in the same order as basic_level.py (same rng, same loop)
imgs = np.load(os.path.join(TAXO, "images.npy"), mmap_mode="r")
meta = np.load(os.path.join(TAXO, "meta.npz"))
classes = json.load(open(os.path.join(TAXO, "classes.json")))
classes = classes["classes"] if isinstance(classes, dict) and "classes" in classes else classes
rng = np.random.default_rng(0)
idx, name, basic, sup = [], [], [], []
for c in classes:
    pool = np.flatnonzero((meta["class_idx"] == c["index"]) & (meta["split"] == 1))
    pick = np.sort(rng.choice(pool, min(args.per_class, len(pool)), replace=False))
    idx += pick.tolist(); name += [c["name"]] * len(pick); basic += [c["basic"]] * len(pick); sup += [c["superordinate"]] * len(pick)
assert len(idx) == N, (len(idx), N)
idx = np.array(idx)
reps = np.arange(0, N, args.per_class)  # first photograph of each class (modes_all holds exactly these)
R = len(reps)

# (a) exact ultrametric: merge level of every pair of representatives
H = np.full((R, R), float(L))
for a in range(R):
    for b in range(a + 1, R):
        same = np.flatnonzero(groups[:, reps[a]] == groups[:, reps[b]])
        H[a, b] = H[b, a] = same[0] if len(same) else L
np.fill_diagonal(H, 0)
Z = linkage(squareform(H), "single")
col = {"animal": "#1b7837", "vehicle": "#2166ac"}

fig = plt.figure(figsize=(16, 9.5))
ax = fig.add_axes([0.05, 0.36, 0.93, 0.58])
dn = dendrogram(Z, ax=ax, no_labels=True, color_threshold=0, above_threshold_color="0.35")
ax.set_ylabel("noise level $\\sigma$ at which the classes merge")
ticks = [i for i in range(L) if i % 2 == 0]
ax.set_yticks(ticks + [L])
ax.set_yticklabels([f"{sig[i]:.2f}" for i in ticks] + ["never"])
ax.set_ylim(-0.3, min(L, H[H < L].max() + 1.5) if (H < L).any() else L)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("Taxonomy recovered from the pretrained ImageNet-64 diffusion model by the merge path "
             f"(one photograph per class, {R} classes; leaves coloured by superordinate: animal green, vehicle blue)",
             fontsize=10)
order = dn["leaves"]
xs = np.array(dn["icoord"]).min() if dn["icoord"] else 5
w = 0.93 / R
for k, li in enumerate(order):
    i = reps[li]
    a2 = fig.add_axes([0.05 + k * w, 0.22, w * 0.95, w * 0.95 * 16 / 9.5])
    a2.imshow(np.asarray(imgs[idx[i]]))
    a2.set_xticks([]); a2.set_yticks([])
    for s in a2.spines.values():
        s.set_edgecolor(col[sup[i]]); s.set_linewidth(2)
    fig.text(0.05 + k * w + w * 0.47, 0.205, f"{name[i]} ({basic[i]})", rotation=90, ha="center", va="top",
             fontsize=6.5, color=col[sup[i]])
fig.savefig(args.out + "_tree.png", dpi=170)
fig.savefig(args.out + "_tree.pdf")
plt.close(fig)

# (b) concepts at the chosen level
li = int(np.argmin(np.abs(np.log(sig) - np.log(args.level_sigma))))
g = groups[li]
ids, counts = np.unique(g, return_counts=True)
ids = ids[np.argsort(-counts)]
show = ids[:16]
modes_all = mz["modes_all"]  # (L, R, 3, 64, 64) modes of the representatives
fig, axs = plt.subplots(2, len(show), figsize=(1.25 * len(show), 3.6), squeeze=False)
for k, gid in enumerate(show):
    mem = np.flatnonzero(g == gid)
    rep_in = [r for r in range(R) if reps[r] in set(mem)]
    proto = modes_all[li, rep_in[0]] if rep_in else None
    first = mem[0]
    axs[0, k].imshow(np.asarray(imgs[idx[first]]))
    if proto is not None:
        axs[1, k].imshow(((np.transpose(proto, (1, 2, 0)) + 1) / 2).clip(0, 1))
    for a in axs[:, k]:
        a.set_xticks([]); a.set_yticks([])
    top = Counter(name[m] for m in mem).most_common(3)
    axs[0, k].set_title(f"n={len(mem)}", fontsize=7)
    axs[1, k].set_xlabel("\n".join(f"{n} {c}" for n, c in top), fontsize=5.5)
axs[0, 0].set_ylabel("member", fontsize=7)
axs[1, 0].set_ylabel("prototype", fontsize=7)
fig.suptitle(f"Concepts at $\\sigma$ = {sig[li]:.2f} ({len(ids)} concepts; largest {len(show)} shown): a member, the "
             "prototype (mode) where a class representative belongs, and the three most frequent classes", fontsize=8)
fig.tight_layout()
fig.savefig(args.out + f"_level{li}.png", dpi=170)
plt.close(fig)
print("wrote", args.out + "_tree.png", args.out + f"_level{li}.png", "; concepts at that level:", len(ids))
