"""R18 step 1 (mechanism check, no diffusion): GaussCobweb on Cobweb's own SM98 stimuli (six binary features), Cobweb's
procedure (cobweb-psych main exp_smith_minda.py: 16 seeds, 10 blocks x 4 shuffled passes, predictions for all 14
items after every pass, averaged per block). Primary: kappa = 2 (= Cobweb alpha, paper), prior_var = .25 (variance of
uniform binary features). Sweep for sensitivity; kappa = inf is the count-independent control (continuous Cobweb)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych.gausscobweb import GaussCobweb

A = ["000000", "100000", "010000", "001000", "000010", "000001", "111101"]
B = ["111111", "011111", "101111", "110111", "111011", "111110", "000100"]
ITEMS = [(np.array([int(c) for c in s], float), "A") for s in A] + [(np.array([int(c) for c in s], float), "B") for s in B]
SIG = [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def run(kappa, pv):
    out = np.zeros((16, 10, 14))
    for seed in range(16):
        rng = np.random.default_rng(seed)
        m = GaussCobweb(("A", "B"), pv, kappa, SIG)
        if np.isinf(kappa):  # count-independent control: v = s^2 + prior_var
            m.kappa = 1e12
        for blk in range(10):
            acc = np.zeros(14)
            for _ in range(4):
                for i in rng.permutation(14):
                    m.study(i, ITEMS[i][0], ITEMS[i][1])
                for i in range(14):
                    p = m.evidence(ITEMS[i][0])[0]
                    acc[i] += p[0] if ITEMS[i][1] == "A" else p[1]
            out[seed, blk] = acc / 4
    o = out.mean(0)  # (10, 14)
    return o[:, [0, 7]].mean(1), o[:, [1, 2, 3, 4, 5, 8, 9, 10, 11, 12]].mean(1), o[:, [6, 13]].mean(1)


f = lambda v: " ".join(f"{x:.2f}" for x in v)  # noqa: E731
print("Cobweb discrete reference: exceptions .36 .34 .34 .42 .47 .51 .53 .55 .56 .57; proto .77->.98; std .71->.96")
for kappa, pv in [(2, .25)] + [(k, .25) for k in (0.5, 1, 4, 8, np.inf)] + [(2, p) for p in (.1, .5, 1.0)]:
    P, S, E = run(kappa, pv)
    print(f"kappa {kappa:>4} prior_var {pv:<4}: exc {f(E)} | proto {P[0]:.2f}->{P[-1]:.2f} std {S[0]:.2f}->{S[-1]:.2f}", flush=True)
