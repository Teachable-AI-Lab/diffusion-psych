"""Diagnostic (not reported): SM98 canonical, all 16 participants. For each pair of studied items differing in exactly ONE
abstract factor, the number of noise levels (of 10) at which the two photos share a basin, by which factor differs; and
the pixel distance between the two photos. Tests whether the 6 binary features are equally salient to the model."""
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
share, pix = {}, {}
for s in range(16):
    L = basins.CobwebBasinLearner(meps, list(d.labels), ref, alpha=2.0, seed=s)
    seen = []
    orig = L.study
    L.study = lambda photo, label, _o=orig: (seen.append((basins._key(photo[0] if photo.ndim == 4 else photo),
                                                           np.asarray(photo[0] if photo.ndim == 4 else photo, dtype=np.float32))), _o(photo, label))[1]
    rec = procedures.run_subject(d, L, s, imgs, condition="canonical", n_test_photos=1, max_runs=1)
    items = [t["item"] for t in rec["trials"]]
    k2 = {k: (it, ph) for (k, ph), it in zip(seen, items)}
    names = [k2[k][0] for k in L.keys]; phot = [k2[k][1] for k in L.keys]
    codes = np.array(L.codes)
    fac = rec["dim_factor"]
    cam = tuple(sorted(rec["values"][fac.index("camera")])) if "camera" in fac else None
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            diff = [f for f, a, b in zip(fac, code[names[i]], code[names[j]]) if a != b]
            if len(diff) == 1 and diff[0] == "camera":
                diff = [f"camera{cam}"]
            if len(diff) == 1:
                share.setdefault(diff[0], []).append(int((codes[i] == codes[j]).sum()))
                pix.setdefault(diff[0], []).append(float(np.sqrt(((phot[i] - phot[j]) ** 2).mean())))
for f in share:
    print(f"{f:10s} pairs {len(share[f]):3d}  levels shared {np.mean(share[f]):.2f}  pixel RMS diff {np.mean(pix[f]):.1f}")
