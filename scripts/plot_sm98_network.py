"""SM98 figure for the network-as-participant model (Rational Account Fig. 5c layout: P(Category A) per stimulus per
segment; white = A, black = B; triangles = exceptions, squares = prototypes, circles = standards):
(a) Cobweb (published code, alpha 2); (b) the network, one token per category (R19 setting D); (c) the network with
per-band tokens, fine-token ratio .01 (R19d); (d) inside the trained network (R19 structure read-out, 4 participants):
P(correct) of the exceptions read from the high-noise band (sigma > 1, prototype route) and the low-noise band (sigma < .1,
exemplar route), with prototypes for reference."""
import json, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KIND = {s: ("exception" if s in (7, 14) else "prototype" if s in (1, 8) else "standard") for s in range(1, 15)}
NAMES = [f"A{i}" for i in range(1, 8)] + [f"B{i}" for i in range(1, 8)]


def cobweb():
    df = pd.read_csv("runs/cobweb_sm98_check/results/exp_smith-minda.csv")
    return np.stack([df[df.stimulus == s].groupby("block").pred_A.mean().values for s in range(1, 15)], 1)


def pipeline(d):
    acc = np.zeros((10, 14)); cnt = np.zeros((10, 14))
    for f in glob.glob(d + "/subj_*.json"):
        for t in json.load(open(f))["trials"]:
            i = NAMES.index(t["item"]); sg = t["block"] // 4
            acc[sg, i] += t["post"][0]; cnt[sg, i] += 1
    return acc / cnt


def items_panel(ax, P, title):
    x = np.arange(1, 11)
    for s in range(1, 15):
        k = KIND[s]; mk = {"exception": "^", "prototype": "s", "standard": "o"}[k]
        ax.plot(x, P[:, s - 1], color="k", lw=1.4 if k != "standard" else 0.7, alpha=1 if k != "standard" else 0.5,
                marker=mk, ms=5 if k != "standard" else 3, mfc="white" if s <= 7 else "black", mec="k")
    ax.axhline(0.5, color="0.6", lw=0.5, ls=":"); ax.set_ylim(0, 1); ax.set_xticks(x); ax.set_xlabel("Segment")
    ax.set_title(title, fontsize=9)


fig, axs = plt.subplots(1, 4, figsize=(15.5, 3.6))
items_panel(axs[0], cobweb(), "(a) Cobweb (published code)")
items_panel(axs[1], pipeline("results/sm98/diffusion_canonical_r19_D"), "(b) Network, one token per category")
items_panel(axs[2], pipeline("results/sm98/diffusion_canonical_r19d_f0.01"), "(c) Network, per-band tokens (rho = .01)")
for a in axs[:3]:
    a.set_ylabel("Probability of Category A")
z = np.load("runs/r19/structure_lr1e-2_0-4.npz"); ev, sig = z["evid"], z["sigmas"]
ec = ev * np.array([1] * 7 + [-1] * 7)[None, None, :, None]
x = np.arange(1, 11)
for band, m, ls in (("high noise (prototype route)", sig > 1, "-"), ("low noise (exemplar route)", sig < 0.1, "--")):
    c = (ec[..., m].sum(-1) > 0).astype(float)
    axs[3].plot(x, c[:, :, [6, 13]].mean((0, 2)), "k" + ls, marker="^", ms=5, label=f"exceptions, {band}")
    axs[3].plot(x, c[:, :, [0, 7]].mean((0, 2)), color="0.5", ls=ls, marker="s", ms=4, label=f"prototypes, {band}")
axs[3].axhline(0.5, color="0.6", lw=0.5, ls=":"); axs[3].set_ylim(0, 1.05); axs[3].set_xticks(x); axs[3].set_xlabel("Segment")
axs[3].set_ylabel("P(correct) from one noise band"); axs[3].set_title("(d) Inside the network: two classifiers", fontsize=9)
axs[3].legend(fontsize=6.5, frameon=False, loc="lower left")
for a in axs:
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig("figures/sm98_network.png", dpi=170, bbox_inches="tight"); fig.savefig("figures/sm98_network.pdf", bbox_inches="tight")
print("wrote figures/sm98_network.png")
