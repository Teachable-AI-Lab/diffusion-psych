"""SM98 comparison figure, laid out like Rational Account Fig. 5c (P(Category A) per stimulus per segment; A white,
B black; exceptions triangles, prototypes squares, standards circles, standards thinner; mean over participants):
(a) Cobweb's own run (alpha 2, max_nodes 100); (b) R18 learner on the photographs' physical factors (pipeline, posterior
on training trials); (c) R18 on six-slot photo arrays, canonical (one fixed photo per slot value), pixel tiles;
(d) same, varied (fresh photos every exposure)."""
import json, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KIND = {s: ("exception" if s in (7, 14) else "prototype" if s in (1, 8) else "standard") for s in range(1, 15)}


def cobweb():
    df = pd.read_csv("runs/cobweb_sm98_check/results/exp_smith-minda.csv")
    return np.stack([df[df.stimulus == s].groupby("block").pred_A.mean().values for s in range(1, 15)], 1)  # (10, 14)


def pipeline(d):
    names = [f"A{i}" for i in range(1, 8)] + [f"B{i}" for i in range(1, 8)]
    acc = np.zeros((10, 14)); cnt = np.zeros((10, 14))
    for f in glob.glob(d + "/subj_*.json"):
        for t in json.load(open(f))["trials"]:
            i = names.index(t["item"]); sg = t["block"] // 4
            acc[sg, i] += t["post"][0]; cnt[sg, i] += 1
    return acc / cnt


def slots(key):
    r = np.load("runs/r18/slots_results.npy", allow_pickle=True).item()[key].mean(0)  # (10, 14) P(correct)
    pa = r.copy(); pa[:, 7:] = 1 - r[:, 7:]
    return pa


panels = [("(a) Cobweb (published code, alpha = 2)", cobweb()),
          ("(b) Ours: physical factors of the photographs", pipeline("results/sm98/gausscobweb_canonical_r18_oracle")),
          ("(c) Ours: six-slot photo arrays, fixed photos", slots("('pixel', True, False, '')")),
          ("(d) Ours: six-slot photo arrays, fresh photos", slots("('pixel', True, True, '')"))]
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
x = np.arange(1, 11)
for ax, (title, P) in zip(axs, panels):
    for s in range(1, 15):
        k = KIND[s]; mk = {"exception": "^", "prototype": "s", "standard": "o"}[k]
        ax.plot(x, P[:, s - 1], color="k", lw=1.4 if k != "standard" else 0.7, alpha=1 if k != "standard" else 0.5,
                marker=mk, ms=5 if k != "standard" else 3, mfc="white" if s <= 7 else "black", mec="k")
    ax.axhline(0.5, color="0.6", lw=0.5, ls=":")
    ax.set_ylim(0, 1); ax.set_xticks(x); ax.set_xlabel("Segment"); ax.set_title(title, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].set_ylabel("Probability of Category A")
fig.text(0.5, -0.02, "white = category A, black = category B; triangles = exceptions (A7 = 111101, B7 = 000100), squares = "
         "prototypes, circles = standards", ha="center", fontsize=8)
fig.tight_layout(); fig.savefig("figures/sm98_compare.png", dpi=170, bbox_inches="tight")
print("wrote figures/sm98_compare.png")
