"""R18 step 1d: as 1b/1c, with the hierarchy built over [features, label] (Cobweb trains on the label as one more
attribute; label_weight 1 = one attribute of the same unit scale as a binary feature; label proportions per item)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import itertools
from dpsych.gausscobweb import GaussCobweb
A = ["000000", "100000", "010000", "001000", "000010", "000001", "111101"]
B = ["111111", "011111", "101111", "110111", "111011", "111110", "000100"]
ITEMS = [(np.array([int(c) for c in s], float), "A") for s in A] + [(np.array([int(c) for c in s], float), "B") for s in B]
SIG = [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
REF = np.array(list(itertools.product((0., 1.), repeat=6)))
print("Cobweb discrete reference: exceptions .36 .34 .34 .42 .47 .51 .53 .55 .56 .57; proto .77->.98; std .71->.96")
for lik, kappa, lw in (("discrete", 2, 1.0), ("mix", 4, 1.0), ("mix", 2, 1.0), ("mix", 8, 1.0), ("mix", 4, 0.5), ("mix", 4, 2.0)):
    out = np.zeros((16, 10, 14))
    for seed in range(16):
        rng = np.random.default_rng(seed)
        m = GaussCobweb(("A", "B"), None, kappa, SIG, likelihood=lik, kernel_bw=0.1, ref=REF, label_alpha=2.0, label_weight=lw)
        for blk in range(10):
            acc = np.zeros(14)
            for _ in range(4):
                for i in rng.permutation(14):
                    m.study(i, ITEMS[i][0], ITEMS[i][1])
                for i in range(14):
                    p = m.evidence(ITEMS[i][0])[0]
                    acc[i] += p[0] if ITEMS[i][1] == "A" else p[1]
            out[seed, blk] = acc / 4
    o = out.mean(0)
    E, P, S = o[:, [6, 13]].mean(1), o[:, [0, 7]].mean(1), o[:, [1, 2, 3, 4, 5, 8, 9, 10, 11, 12]].mean(1)
    print(f"{lik:8s} kappa {kappa} label_w {lw}: exc " + " ".join(f"{x:.2f}" for x in E) + f" | proto {P[0]:.2f}->{P[-1]:.2f} std {S[0]:.2f}->{S[-1]:.2f}", flush=True)
