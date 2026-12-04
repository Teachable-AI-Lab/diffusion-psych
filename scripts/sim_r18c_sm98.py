"""R18 step 1c (diagnostic): Cobweb's exact discrete likelihood (n_v + 2) / (n + 6) on OUR mean-shift hierarchy, Cobweb's
SM98 stimuli and procedure. Separates likelihood from hierarchy: if this matches Cobweb (.36 .34 .34 .42 ...), the
remaining gap of the mixture form is the likelihood; if not, it is the hierarchy (mean shift vs category utility)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych.gausscobweb import GaussCobweb
A = ["000000", "100000", "010000", "001000", "000010", "000001", "111101"]
B = ["111111", "011111", "101111", "110111", "111011", "111110", "000100"]
ITEMS = [(np.array([int(c) for c in s], float), "A") for s in A] + [(np.array([int(c) for c in s], float), "B") for s in B]
SIG = [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]

for sig, name in ((SIG, "mean-shift grid"), ([0.3, 3.0], "leaves + root only"), ([], "leaves + root (no sigma)")):
    out = np.zeros((16, 10, 14))
    for seed in range(16):
        rng = np.random.default_rng(seed)
        m = GaussCobweb(("A", "B"), None, 2.0, sig, likelihood="discrete", label_alpha=2.0)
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
    print(f"discrete on {name:26s}: exc " + " ".join(f"{x:.2f}" for x in E) + f" | proto {P[0]:.2f}->{P[-1]:.2f} std {S[0]:.2f}->{S[-1]:.2f}", flush=True)
