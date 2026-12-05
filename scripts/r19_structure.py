"""R19 structure read-out (analysis, not a reported design): the diffusion network as participant on SM98 (R17 canonical
stimuli), setting D (frozen developed network, learned category tokens, Adam lr, k 8). After every segment (4 blocks),
for all 14 items: per-noise-level class evidence e_s(x) = -(term_A - term_B) (per-sigma ELBO error contrast between the two
category tokens, shared noise, n_eps 8; positive = evidence for A), and the full-ELBO posterior. This is the network's own
prototype route (high sigma) vs exemplar route (low sigma) over training. Usage: r19_structure.py <lr> <participants a:b>
Saves runs/r19/structure_lr<lr>_<a>-<b>.npz: evid (P, 10, 14, S), post (P, 10, 14), sigmas."""
import itertools, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data, designs, edm
from dpsych.learner import DiffusionLearner, load_developed

lr = float(sys.argv[1]); a, b = (int(v) for v in sys.argv[2].split(":"))
FR = float(sys.argv[3]) if len(sys.argv) > 3 else None  # R19d fine_ratio (per-band tokens, split sigma 1)
dev = torch.device("cuda")
imgs = data.images(mmap=True)
developed = load_developed("/coc/flash10/ksingara3/diffusion-psych/runs/dev/ckpt.pt", dev)
d = designs.DESIGNS["sm98"]()
SIG = edm.sigma_grid(24)


def canon_idx(s):
    """The participant's canonical photograph per SM98 item, exactly as procedures.run_subject (canonical)."""
    real = designs.realize(d, s)
    nrng = np.random.default_rng(5000 + s)
    fixed = {}
    for f in data.FACTORS:
        if f in real.dim_factor or (f == "horizontal" and {"hhalf", "hoff"} & set(real.dim_factor)):
            continue
        if f in ("horizontal", "vertical"):
            fixed[f] = int(nrng.integers(10, 30))
        elif f == "color":
            fixed[f] = int(nrng.choice(designs.COLORS4))
        elif f == "shape":
            fixed[f] = int(nrng.choice(designs.SHAPES4))
        elif f == "size":
            fixed[f] = int(nrng.integers(2))
        else:
            fixed[f] = int(nrng.integers(3))
    out = []
    for it in d.train:
        spec = dict(real.spec(it.code), **fixed)
        spec = {k: (v[len(v) // 2] if isinstance(v, tuple) else v) for k, v in spec.items()}
        out.append(int(data.factor_index(**spec)[0]))
    return out


EV, PO = [], []
for s in range(a, b):
    L = DiffusionLearner(developed, list(d.labels), dev, lr=lr, k_steps=8, n_noise=16, params="emb", optim="adam_reset", seed=s,
                         **({"split_sigma": 1.0, "fine_ratio": FR} if FR is not None else {}))
    X = data.to_tensor_batch(np.stack([np.asarray(imgs[i]) for i in canon_idx(s)])).to(dev)
    rng = np.random.default_rng(3000 + s)
    ev = np.zeros((10, 14, len(SIG))); po = np.zeros((10, 14))
    for blk in range(40):
        for i in rng.permutation(14):
            L.study(X[i:i + 1], d.train[i].label)
        if blk % 4 == 3:
            toks = [L.tok[l] for l in L.labels]
            T = edm.elbo_terms(L.fmodel, X, toks, SIG, n_eps=8, seed=777)  # (2, 14, S)
            ev[blk // 4] = (-(T[0] - T[1])).cpu().numpy()
            po[blk // 4] = edm.class_posterior(edm.log_lik_from_terms(T, SIG.to(T.device)))[:, 0].cpu().numpy()
    EV.append(ev); PO.append(po)
    print("participant", s, "P(A) exceptions A7/B7 by segment:", np.round(po[:, 6], 2).tolist(), np.round(po[:, 13], 2).tolist(), flush=True)
os.makedirs("runs/r19", exist_ok=True)
tag = f"_f{sys.argv[3]}" if FR is not None else ""
np.savez_compressed(f"runs/r19/structure_lr{sys.argv[1]}{tag}_{a}-{b}.npz", evid=np.array(EV), post=np.array(PO), sigmas=SIG.numpy())
print("saved")
