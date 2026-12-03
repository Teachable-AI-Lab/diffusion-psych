"""Taxonomy figure for a scripts/zw_basic_level.py run on the ImageNet taxonomy (any model; representation models have
no decoder, so concepts are shown by member photographs).
(a) Dendrogram of one photograph per class: two leaves join at the lowest noise level at which their concepts merge
    (merges persist, so the tree is exact); leaves coloured by superordinate, labelled class (basic).
(b) The largest concepts at a chosen level: up to 6 member photographs each, size, and the most frequent classes.
Usage: plot_zw_taxonomy.py <run prefix> <level t for panel b> <out prefix>
"""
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

run, t_show, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
res = json.load(open(run + ".json"))
z = np.load(run + ".npz")
groups, idx = z["groups"], z["idx"]
sub, basic, sup = z["labels_sub"], z["labels_basic"], z["labels_sup"]
t_ref = res["t_ref"]
L, N = groups.shape
imgs = np.load(os.path.join(TAXO, "images.npy"), mmap_mode="r")
names = list(dict.fromkeys(sub.tolist()))
reps = np.array([np.flatnonzero(sub == n)[0] for n in names])
R = len(reps)
H = np.full((R, R), float(L))
for a in range(R):
    for b in range(a + 1, R):
        same = np.flatnonzero(groups[:, reps[a]] == groups[:, reps[b]])
        H[a, b] = H[b, a] = same[0] if len(same) else L
np.fill_diagonal(H, 0)
Z = linkage(squareform(H), "single")
col = {"animal": "#1b7837", "vehicle": "#2166ac"}

fig = plt.figure(figsize=(16, 9.5))
ax = fig.add_axes([0.05, 0.36, 0.93, 0.56])
dn = dendrogram(Z, ax=ax, no_labels=True, color_threshold=0, above_threshold_color="0.35")
ax.set_yticks(range(L + 1))
ax.set_yticklabels([str(t) for t in t_ref] + ["never"], fontsize=7)
ax.set_ylabel("diffusion timestep t at which the classes merge")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title(f"Taxonomy recovered from {res['model']} by mode ascent (dccg) and the merge path; one photograph per class "
             f"({R} classes; leaves: animal green, vehicle blue). ARI peaks: "
             f"sub t={t_ref[int(np.argmax(res['ari']['subordinate']))]}, basic t={t_ref[int(np.argmax(res['ari']['basic']))]}",
             fontsize=9)
w = 0.93 / R
for k, li in enumerate(dn["leaves"]):
    i = reps[li]
    a2 = fig.add_axes([0.05 + k * w, 0.22, w * 0.95, w * 0.95 * 16 / 9.5])
    a2.imshow(np.asarray(imgs[idx[i]])); a2.set_xticks([]); a2.set_yticks([])
    for s in a2.spines.values():
        s.set_edgecolor(col.get(sup[i], "k")); s.set_linewidth(2)
    fig.text(0.05 + k * w + w * 0.47, 0.205, f"{sub[i]} ({basic[i]})", rotation=90, ha="center", va="top", fontsize=6.5,
             color=col.get(sup[i], "k"))
fig.savefig(out + "_tree.png", dpi=160); fig.savefig(out + "_tree.pdf"); plt.close(fig)

li = t_ref.index(t_show)
g = groups[li]
ids, counts = np.unique(g, return_counts=True)
order = ids[np.argsort(-counts)][:12]
fig, axs = plt.subplots(len(order), 7, figsize=(7 * 1.05, len(order) * 1.1))
for r, gid in enumerate(order):
    mem = np.flatnonzero(g == gid)
    top = Counter(sub[m] for m in mem).most_common(3)
    tb = Counter(basic[m] for m in mem).most_common(1)[0]
    axs[r, 0].axis("off")
    axs[r, 0].text(1.0, 0.5, f"n={len(mem)}\nbasic: {tb[0]} {tb[1] / len(mem):.0%}\n" + "\n".join(f"{n} {c}" for n, c in top),
                   ha="right", va="center", fontsize=5.5, transform=axs[r, 0].transAxes)
    pick = np.random.default_rng(gid).choice(mem, min(6, len(mem)), replace=False)
    for c in range(6):
        a = axs[r, c + 1]; a.set_xticks([]); a.set_yticks([])
        if c < len(pick):
            a.imshow(np.asarray(imgs[idx[pick[c]]]))
        else:
            a.axis("off")
fig.suptitle(f"{res['model']}: the {len(order)} largest of {len(ids)} concepts at t = {t_show}", fontsize=8)
fig.tight_layout(); fig.savefig(out + f"_t{t_show}.png", dpi=160); plt.close(fig)
print("wrote", out + "_tree.png", out + f"_t{t_show}.png")
