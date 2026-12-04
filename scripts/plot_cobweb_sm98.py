"""Figure of Cobweb's own SM98 run (cobweb-psych main exp_smith_minda.py, alpha 2, max_nodes 100, 16 seeds; job 4926000),
laid out like Rational Account Fig. 5c: P(Category A) per stimulus per segment; A white, B black; exceptions triangles,
prototypes squares, standards circles; mean over seeds and the 4 snapshots per segment, 95% bootstrap CIs."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
df = pd.read_csv(sys.argv[1])
fig, ax = plt.subplots(figsize=(4.2, 3.4))
rng = np.random.default_rng(0)
for s in range(1, 15):
    cat = "A" if s <= 7 else "B"
    kind = "exception" if s in (7, 14) else ("prototype" if s in (1, 8) else "standard")
    mk = {"exception": "^", "prototype": "s", "standard": "o"}[kind]
    d = df[df.stimulus == s].groupby(["seed", "block"]).pred_A.mean().unstack()  # seeds x segments
    m = d.mean(0).values
    boots = np.array([d.values[rng.integers(0, len(d), len(d))].mean(0) for _ in range(1000)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    x = np.arange(1, len(m) + 1)
    ax.errorbar(x, m, yerr=[m - lo, hi - m], color="k", lw=0.8 if kind == "standard" else 1.4, marker=mk,
                mfc="white" if cat == "A" else "black", mec="k", ms=5 if kind != "standard" else 3.5, capsize=1.5,
                alpha=1.0 if kind != "standard" else 0.55)
ax.axhline(0.5, color="0.6", lw=0.5, ls=":")
ax.set_ylim(0, 1); ax.set_xlim(0.5, 10.5); ax.set_xticks(range(1, 11))
ax.set_xlabel("Segment"); ax.set_ylabel("Probability of Category A")
ax.set_title("Cobweb rerun (alpha = 2, max_nodes = 100)", fontsize=9)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=200)
print("wrote", sys.argv[2])
