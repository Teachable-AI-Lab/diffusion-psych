import json, glob, sys, numpy as np
d = sys.argv[1]
rows = []
for f in sorted(glob.glob(d + "/subj_*.json")):
    r = json.load(open(f))
    E = np.zeros((10, 2)); P = np.zeros((10, 2))
    for t in r["trials"]:
        sg = t["block"] // 4
        pc = t["post"][0] if t["label"] == "A" else t["post"][1]
        tgt = E if t["item"] in ("A7", "B7") else P
        tgt[sg] += (pc, 1)
    e, p = E[:, 0] / E[:, 1], P[:, 0] / P[:, 1]
    rows.append((e, p))
    print(f"s{r['subject']:02d} exc " + " ".join(f"{v:.2f}" for v in e) + " | others " + " ".join(f"{v:.2f}" for v in p[[0, 2, 9]]))
E = np.mean([r[0] for r in rows], 0); P = np.mean([r[1] for r in rows], 0)
print("MEAN exc " + " ".join(f"{v:.2f}" for v in E) + " | others " + " ".join(f"{v:.2f}" for v in P))
