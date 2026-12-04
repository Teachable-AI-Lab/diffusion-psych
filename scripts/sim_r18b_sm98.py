"""R18 step 1b (mechanism check, no diffusion): GaussCobweb with the per-dimension mixture likelihood
p(x_d|c) = [sum_i w_i K(x_d - x_id) + kappa p0(x_d)] / (n_c + kappa) on Cobweb's SM98 stimuli and procedure (as
sim_r18_sm98.py). p0 = kernel over the 64 binary feature vectors (uniform population). On binary features this is
c (n_v + kappa/2) / (n + kappa) per attribute vs Cobweb's (n_v + alpha) / (n + 3 alpha): kappa = 2 alpha = 4 matches the
paper's alpha = 2 in the numerator; label smoothing alpha = 2 (Cobweb). Sweep kappa for sensitivity."""
import itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych.gausscobweb import GaussCobweb

A = ["000000", "100000", "010000", "001000", "000010", "000001", "111101"]
B = ["111111", "011111", "101111", "110111", "111011", "111110", "000100"]
ITEMS = [(np.array([int(c) for c in s], float), "A") for s in A] + [(np.array([int(c) for c in s], float), "B") for s in B]
SIG = [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
REF = np.array(list(itertools.product((0., 1.), repeat=6)))


def run(kappa, bw=0.1):
    out = np.zeros((16, 10, 14))
    for seed in range(16):
        rng = np.random.default_rng(seed)
        m = GaussCobweb(("A", "B"), None, kappa, SIG, likelihood="mix", kernel_bw=bw, ref=REF, label_alpha=2.0)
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
    return o[:, [0, 7]].mean(1), o[:, [1, 2, 3, 4, 5, 8, 9, 10, 11, 12]].mean(1), o[:, [6, 13]].mean(1)


f = lambda v: " ".join(f"{x:.2f}" for x in v)  # noqa: E731
print("Cobweb discrete reference: exceptions .36 .34 .34 .42 .47 .51 .53 .55 .56 .57; proto .77->.98; std .71->.96")
for kappa in (4, 1, 2, 8, 16):
    P, S, E = run(kappa)
    print(f"mix kappa {kappa:>3}: exc {f(E)} | proto {P[0]:.2f}->{P[-1]:.2f} std {S[0]:.2f}->{S[-1]:.2f}", flush=True)
