"""Debug (not reported): R16 on SM98 canonical, participants 0-3, after segment 1 (4 blocks). Per level: the partition of
the 14 items into basins (items named A1..A7, B1..B7; A7/B7 = exceptions); then, for each exception probe, the
expanded concepts with the largest weights (members, n, log p(x|c), p(A|c)). Also Hamming distance vs basin sharing."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import basins, data, designs, procedures
from dpsych.learner import build, load_developed
from dpsych.zw_adapters import EdmEps
dev = torch.device("cuda")
developed = load_developed("/coc/flash10/ksingara3/diffusion-psych/runs/dev/ckpt.pt", dev)
meps = EdmEps(build(developed, dev).eval().requires_grad_(False)).to(dev).eval()
ref = torch.load(f"/coc/flash10/ksingara3/diffusion-psych/results/r15_ref_modes_step{developed['step']}.pt", map_location=dev)
imgs = data.images(mmap=True)
d = designs.DESIGNS["sm98"]()
code = {it.name: "".join(str(int(b)) for b in it.code) for it in d.train}
for s in range(4):
    L = basins.CobwebBasinLearner(meps, list(d.labels), ref, alpha=2.0, seed=s)
    seen = []
    orig = L.study
    L.study = lambda photo, label, _o=orig: (seen.append(basins._key(photo[0] if photo.ndim == 4 else photo)), _o(photo, label))[1]
    rec = procedures.run_subject(d, L, s, imgs, condition="canonical", n_test_photos=1, max_runs=4)
    items = [t["item"] for t in rec["trials"]]
    k2item = {}
    for k, it in zip(seen, items):
        k2item[k] = it
    names = [k2item[k] for k in L.keys]
    codes = np.array(L.codes)
    print(f"\n=== participant {s}: {len(L.keys)} items, N={L.N}")
    for li, t in enumerate(L.t_grid):
        groups = {}
        for i, b in enumerate(codes[:, li]):
            groups.setdefault(int(b), []).append(names[i])
        print(f"t {t:3d}: " + " | ".join(" ".join(sorted(g)) for g in groups.values()))
    same = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            h = sum(a != b for a, b in zip(code[names[i]], code[names[j]]))
            same.append((h, int((codes[i] == codes[j]).sum())))
    same = np.array(same)
    print("Hamming -> mean # levels sharing a basin:", {int(h): round(float(same[same[:, 0] == h, 1].mean()), 2) for h in np.unique(same[:, 0])})
    if s == 0:
        L._build()
        cds, mem, children, _ = L._tree
        for ex in ("A7", "B7", "A1"):
            i = names.index(ex)
            probe_modes = L.cache[L.keys[i]]
            post, w, ll = L._evidence(probe_modes)
            print(f"probe {ex} ({d.train[[it.name for it in d.train].index(ex)].label}): P(A)={post[0]:.3f}, {len(w)} nodes expanded")
            # recompute node table for the top weights
            Lc = len(L.labels); w_item = np.array([c.sum() for c in L.lab]); n = mem @ w_item
            lab = np.stack(L.lab); pA = (mem @ lab + L.alpha)[:, 0] / (n + Lc * L.alpha)
            probe = [L._basin(li, probe_modes[li], create=False) for li in range(len(L.t_grid))]
            llf = np.zeros(len(n))
            for li in range(len(L.t_grid)):
                V = len(L.reps[li]); match = (cds[:, li] == probe[li]).astype(float)
                llf += np.log(mem @ (match * w_item) + L.alpha) - np.log(n + (V + 1) * L.alpha)
            ww = np.exp(llf - llf.max()); ww /= ww.sum()
            for a in np.argsort(-ww)[:6]:
                print(f"   w {ww[a]:.3f} ll {llf[a]:8.2f} n {n[a]:4.0f} p(A) {pA[a]:.2f} members {sorted(names[m] for m in np.flatnonzero(mem[a]))}")
