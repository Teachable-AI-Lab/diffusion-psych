"""From runs/r19/structure_*.npz: classification read from ONE noise band only (sign of the band's summed class evidence,
fraction correct over participants), by item type and segment. high band = prototype route, low band = exemplar route."""
import glob
import numpy as np
for f in sorted(glob.glob("runs/r19/structure_*.npz")):
    z = np.load(f); ev, sig = z["evid"], z["sigmas"]
    sign = np.array([1] * 7 + [-1] * 7)[None, None, :, None]
    ec = ev * sign
    print(f"== {f}: P(correct) from one band (4 participants x items)")
    for b, m in {"high sigma>1 ": sig > 1, "mid .1-1     ": (sig >= .1) & (sig <= 1), "low sigma<.1 ": sig < .1}.items():
        c = (ec[..., m].sum(-1) > 0).astype(float)  # (P, 10, 14)
        for g, ii in {"exc": [6, 13], "proto": [0, 7], "std": [1, 2, 3, 4, 5, 8, 9, 10, 11, 12]}.items():
            print(f"  {b} {g:5s}: " + " ".join(f"{x:.2f}" for x in c[:, :, ii].mean((0, 2))))
