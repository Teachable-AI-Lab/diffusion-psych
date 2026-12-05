"""Summarise runs/r19/structure_*.npz: per-noise-band evidence for the CORRECT category (nats; + = correct), for
exceptions (A7, B7), prototypes (A1, B1) and standards, by segment; bands: low sigma < .1, mid .1-1, high > 1."""
import glob, sys
import numpy as np
for f in sorted(glob.glob("runs/r19/structure_*.npz")):
    z = np.load(f); ev, sig = z["evid"], z["sigmas"]  # (P, 10, 14, S)
    sign = np.array([1] * 7 + [-1] * 7)[None, None, :, None]
    ec = ev * sign  # evidence for the correct category
    bands = {"low<.1": sig < 0.1, "mid.1-1": (sig >= 0.1) & (sig <= 1), "high>1": sig > 1}
    groups = {"exceptions": [6, 13], "prototypes": [0, 7], "standards": [1, 2, 3, 4, 5, 8, 9, 10, 11, 12]}
    print(f"== {f}  (mean over {ev.shape[0]} participants; evidence for the correct category, summed over sigmas in band)")
    for g, ii in groups.items():
        for b, m in bands.items():
            v = ec[:, :, ii][..., m].sum(-1).mean((0, 2))
            print(f"  {g:10s} {b:8s}: " + " ".join(f"{x:7.1f}" for x in v))
