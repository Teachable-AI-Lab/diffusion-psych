"""R18 adapted SM98 test (docs/PLAN_SM98.md "Adaptation"): six-SLOT photo arrays, the naturalistic counterpart of Smith &
Minda's six-letter words. Slot k shows one object photograph; its binary feature is one physical factor of that object
(color / shape / size / horizontal / vertical half, assignment rotated over participants), every other factor of the slot's
object is fixed per participant x slot. VARIED: every exposure draws a fresh photograph for each slot (position jitter, or
a fresh position within the value's band for position features), so the learner must treat different photographs as the
same slot value from its own representation; CANONICAL: one fixed photograph per slot value.
Representation per tile: the developed model's bottleneck at sigma .2 (mean of 4 noise draws) | pixels | the bottleneck of
an UNTRAINED network of the same architecture (control C11); per slot, PCA-8 fitted on that slot's photograph pool.
Learner (R18, as dpsych/gausslearner.py, on GPU): attributes = slots; per slot kernel K = exp(-|x - x_i|^2 / 2h^2),
h = .2 x RMS per-dim std of the slot's studied traces; count smoothing toward the slot's population density with
kappa = 2 alpha = 4; concepts = mean-shift modes over [traces, label] at a scale grid of pairwise-distance quantiles
(.02 .05 .1 .2 .35 .5 .7), one node per distinct member set, parent = majority node one level coarser; read-out =
best-first (max_nodes 100) with weights n_c p(x|c); p(label|c) = (n_c(label) + 2) / (n_c + 4). Ablation "whole": one
attribute for the whole array (C8). Procedure = Cobweb's (16 participants, 10 blocks x 4 passes; probe all 14 items after
every block, 4 fresh draws each in the varied condition)."""
import os, sys, hashlib
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data, designs
from dpsych.learner import build, load_developed

dev = torch.device("cuda")
imgs = data.images(mmap=True)
A = ["000000", "100000", "010000", "001000", "000010", "000001", "111101"]
B = ["111111", "011111", "101111", "110111", "111011", "111110", "000100"]
CODES = [[int(c) for c in s] for s in A + B]
LAB = np.array([0] * 7 + [1] * 7)
OBJ = ("color", "shape", "size", "horizontal", "vertical")
QS = None  # replaced by the d1 grid (see Learner.build)
ALPHA, KAPPA, MAXN, NPC = 2.0, 4.0, 100, 8
developed = load_developed("/coc/flash10/ksingara3/diffusion-psych/runs/dev/ckpt.pt", dev)


def make_net(trained):
    net = build(developed, dev).eval().requires_grad_(False)
    if not trained:
        torch.manual_seed(0)
        for m in net.modules():
            if hasattr(m, "reset_parameters") and m is not net:
                m.reset_parameters()
    return net


@torch.no_grad()
def embed(net, idx, kind):
    photos = np.stack([np.asarray(imgs[i]) for i in idx])
    if kind == "pixel":
        return photos.reshape(len(photos), -1).astype(np.float32) / 127.5 - 1
    x = data.to_tensor_batch(photos).to(dev)
    g = torch.Generator(device=dev).manual_seed(4242)
    grab = {}
    h = net.net.mid[2].register_forward_hook(lambda m, i, o: grab.__setitem__("f", o))
    out = []
    for b in range(0, len(x), 128):
        xb = x[b:b + 128]; lab = torch.zeros(len(xb), dtype=torch.long, device=dev); acc = 0
        for _ in range(4):
            net(xb + 0.2 * torch.randn(xb.shape, device=dev, generator=g), torch.full((len(xb),), 0.2, device=dev), lab)
            acc = acc + grab["f"].float()
        out.append((acc / 4).reshape(len(xb), -1).cpu().numpy())
    h.remove()
    return np.concatenate(out)


def slot_pools(s):
    """-> pools[k][v] = photo indices (varied pool, 24) and canon[k][v] (one index)."""
    rng = np.random.default_rng(7000 + s)
    pools, canon = [], []
    for k in range(6):
        f = OBJ[(k + s) % 5]
        base = dict(color=int(rng.choice(designs.COLORS4)), shape=int(rng.choice(designs.SHAPES4)), size=int(rng.integers(2)),
                    camera=int(rng.integers(3)), background=int(rng.integers(3)))
        if f == "color":
            vals = [dict(color=int(c)) for c in rng.choice(designs.COLORS4, 2, replace=False)]
        elif f == "shape":
            vals = [dict(shape=int(c)) for c in rng.choice(designs.SHAPES4, 2, replace=False)]
        elif f == "size":
            vals = [dict(size=0), dict(size=1)]
        else:
            vals = [dict(band=designs.H_HALVES[0]), dict(band=designs.H_HALVES[1])]
        pk, ck = [], []
        for v in vals:
            spec = dict(base, **{kk: vv for kk, vv in v.items() if kk != "band"})
            ids = []
            for _ in range(24):
                h_ = int(rng.integers(18, 23)); v_ = int(rng.integers(18, 23))  # +-2 position jitter (photo-to-photo variation)
                if f == "horizontal":
                    h_ = int(rng.choice(v["band"]))
                if f == "vertical":
                    v_ = int(rng.choice(v["band"]))
                ids.append(int(data.factor_index(horizontal=h_, vertical=v_, **spec)[0]))
            hc = int(np.median(v["band"])) if f == "horizontal" else 20
            vc = int(np.median(v["band"])) if f == "vertical" else 20
            pk.append(ids); ck.append(int(data.factor_index(horizontal=hc, vertical=vc, **spec)[0]))
        pools.append(pk); canon.append(ck)
    return pools, canon


def slot_features(net, kind, pools, canon):
    """-> P[k][v] (24, NPC) varied features and C[k][v] (NPC,) canonical, per slot PCA on the slot's pool."""
    P, C = [], []
    for k in range(6):
        ids = pools[k][0] + pools[k][1] + [canon[k][0], canon[k][1]]
        E = embed(net, ids, kind).astype(np.float64)
        mu = E.mean(0); U = np.linalg.svd(E - mu, full_matrices=False)[2][:NPC]
        Z = (E - mu) @ U.T
        P.append([Z[:24], Z[24:48]]); C.append([Z[48], Z[49]])
    return P, C


def mean_shift(Xt, w, sig, iters=60):
    M = Xt.clone()
    for _ in range(iters):
        d2 = torch.cdist(M, Xt) ** 2
        K = w[None] * torch.exp(-(d2 - d2.min(1, keepdim=True).values) / (2 * sig * sig))
        M = K @ Xt / K.sum(1, keepdim=True)
    g = -np.ones(len(Xt), dtype=int); reps = []
    Mn = M.cpu().numpy()
    for i in range(len(Mn)):
        for j, r in enumerate(reps):
            if np.linalg.norm(Mn[i] - r) < 0.05 * sig:
                g[i] = j; break
        else:
            reps.append(Mn[i]); g[i] = len(reps) - 1
    return g


class Learner:
    def __init__(self, groups, ablate=""):
        self.groups, self.ablate = groups, ablate
        self.X, self.y = [], []
        self.tree = None

    def study(self, x, y):
        self.X.append(x); self.y.append(y); self.tree = None

    def build(self):
        X = np.array(self.X); y = np.array(self.y); I = len(X)
        Xt = torch.tensor(X, device=dev, dtype=torch.float32)
        D = torch.cdist(Xt, Xt).cpu().numpy()
        iu = np.triu_indices(I, 1)
        Dd = D.copy(); Dd[Dd < 1e-6] = np.inf  # nearest DISTINCT trace (identical copies excluded)
        nn = Dd.min(1); nn = nn[np.isfinite(nn)]
        d1 = float(np.median(nn)) if len(nn) else 1.0  # unit = median nearest-distinct-neighbour distance (as gausslearner)
        qs = [q * d1 for q in (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)]
        H = torch.cat([Xt, torch.tensor(d1 * np.eye(2)[y], device=dev, dtype=torch.float32)], 1)
        w = torch.ones(I, device=dev)
        levels = [np.zeros(I, dtype=int)]  # level 0: every trace its own group (leaves)
        levels[0] = np.arange(I)
        for q in qs:
            levels.append(mean_shift(H, w, float(q)) if I > 1 else np.zeros(I, dtype=int))
        levels.append(np.zeros(I, dtype=int))  # root
        node_of, members, parent = {}, [], []
        key_to_node = {}
        for L in range(len(levels) - 1, -1, -1):
            for b in np.unique(levels[L]):
                m = np.flatnonzero(levels[L] == b)
                key = hashlib.sha1(m.tobytes()).hexdigest()
                if L < len(levels) - 1:
                    up = levels[L + 1][m]
                    pb = np.bincount(up).argmax()
                    pnode = node_of[(L + 1, pb)]
                else:
                    pnode = -1
                if key in key_to_node:
                    node_of[(L, b)] = key_to_node[key]
                    continue
                key_to_node[key] = len(members); node_of[(L, b)] = len(members)
                members.append(m); parent.append(pnode)
        N = len(members)
        children = [[] for _ in range(N)]
        for a in range(1, N):
            if parent[a] >= 0 and parent[a] != a:
                children[parent[a]].append(a)
        mem = np.zeros((N, I), dtype=np.float32)
        for a, m in enumerate(members):
            mem[a, m] = 1
        n = mem.sum(1)
        p_lab = (mem @ np.eye(2)[y] + ALPHA) / (n[:, None] + 2 * ALPHA)
        hs = []
        hs = [0.2 * np.sqrt(X[:, g].var(0).mean()) + 1e-9 for g in self.groups]
        self.tree = (torch.tensor(mem, device=dev), n, p_lab, children, Xt, hs)

    def predict(self, x):
        if not self.X:
            return np.array([0.5, 0.5])
        if self.tree is None:
            self.build()
        mem, n, p_lab, children, Xt, hs = self.tree
        xt = torch.tensor(x, device=dev, dtype=torch.float32)
        ll = torch.zeros(len(n), device=dev, dtype=torch.float64)
        for g, h in zip(self.groups, hs):
            K = torch.exp(-((Xt[:, g] - xt[g]) ** 2).sum(1) / (2 * h * h)).double()
            p0 = K.mean()
            ll += torch.log((mem.double() @ K + KAPPA * p0) / (torch.tensor(n, device=dev, dtype=torch.float64) + KAPPA) + 1e-300)
        ll = ll.cpu().numpy()
        import heapq
        heap, order = [(-ll[0], 0)], []
        while heap and len(order) < MAXN:
            _, a = heapq.heappop(heap); order.append(a)
            for c in children[a]:
                heapq.heappush(heap, (-ll[c], c))
        order = np.array(order)
        lw = ll[order] + np.log(n[order])
        wt = np.exp(lw - lw.max()); wt /= wt.sum()
        return (wt[:, None] * p_lab[order]).sum(0)


def run(P, C, varied, ablate, s):
    rng = np.random.default_rng(11 + s)
    groups = [np.arange(6 * NPC)] if ablate == "whole" else [np.arange(k * NPC, (k + 1) * NPC) for k in range(6)]
    L = Learner(groups, ablate)

    def draw(code, fresh=True):
        if varied and fresh:
            return np.concatenate([P[k][code[k]][rng.integers(24)] for k in range(6)])
        return np.concatenate([C[k][code[k]] for k in range(6)])

    out = np.zeros((10, 14))
    for blk in range(10):
        for _ in range(4):
            for i in rng.permutation(14):
                L.study(draw(CODES[i]), LAB[i])
        for i in range(14):
            reps = 4 if varied else 1
            out[blk, i] = np.mean([L.predict(draw(CODES[i]))[LAB[i]] for _ in range(reps)])
    return out


def summary(name, outs):
    o = np.mean(outs, 0)
    E, Pp, S = o[:, [6, 13]].mean(1), o[:, [0, 7]].mean(1), o[:, [1, 2, 3, 4, 5, 8, 9, 10, 11, 12]].mean(1)
    print(f"{name:34s}: exc " + " ".join(f"{x:.2f}" for x in E) + f" | proto {Pp[0]:.2f}->{Pp[-1]:.2f} std {S[0]:.2f}->{S[-1]:.2f}", flush=True)


if os.environ.get("SLOTS_IMPORT_ONLY"):  # imported as a library (scripts/invariance_slots.py)
    pass
elif os.environ.get("SLOTS_DEBUG"):
    net = make_net(True); pools, canon = slot_pools(0); P, C = slot_features(net, "bottleneck", pools, canon)
    for k in range(6):
        same = np.linalg.norm(P[k][0][:, None] - P[k][0][None], axis=-1); other = np.linalg.norm(P[k][0][:, None] - P[k][1][None], axis=-1)
        print(f"slot {k} ({OBJ[k % 5]}): within-value dist {np.median(same[np.triu_indices(24, 1)]):.2f}, between-value {np.median(other):.2f}, canon gap {np.linalg.norm(C[k][0] - C[k][1]):.2f}, rms std {np.sqrt(np.concatenate(P[k]).var(0).mean()):.2f}")
    rng = np.random.default_rng(11); L = Learner([np.arange(k * NPC, (k + 1) * NPC) for k in range(6)])
    for blk in range(2):
        for _ in range(4):
            for i in rng.permutation(14):
                L.study(np.concatenate([P[k][CODES[i][k]][rng.integers(24)] for k in range(6)]), LAB[i])
    x = np.concatenate([P[k][CODES[6][k]][rng.integers(24)] for k in range(6)])
    print("p(A|A7 probe)", L.predict(x)); mem, n, p_lab, children, Xt, hs = L.tree
    print("kernel widths", np.round(hs, 3), "nodes", len(n), "root children", len(children[0]))
    sys.exit(0)
def main():
    print("Cobweb discrete reference: exceptions .36 .34 .34 .42 .47 .51 .53 .55 .56 .57; proto .77->.98; std .71->.96")
    VARIANTS = [(k, t, v, "") for k, t in (("bottleneck", True), ("pixel", True), ("bottleneck", False)) for v in (True, False)] + [("bottleneck", True, True, "whole")]
    nets = {True: make_net(True), False: make_net(False)}
    res = {v: [] for v in VARIANTS}
    for s in range(16):
        pools, canon = slot_pools(s)
        feats = {}
        for kind, trained, varied, ablate in VARIANTS:
            if (kind, trained) not in feats:
                feats[(kind, trained)] = slot_features(nets[trained], kind, pools, canon)
            P, C = feats[(kind, trained)]
            res[(kind, trained, varied, ablate)].append(run(P, C, varied, ablate, s))
        print("participant", s, "done", flush=True)
    for (kind, trained, varied, ablate), outs in res.items():
        summary(f"{kind}{'' if trained else ' UNTRAINED'} {'varied' if varied else 'canonical'} {ablate or 'per-slot'}", outs)
    np.save("runs/r18/slots_results.npy", {str(k): np.array(v) for k, v in res.items()}, allow_pickle=True)


if not os.environ.get("SLOTS_IMPORT_ONLY") and not os.environ.get("SLOTS_DEBUG"):
    main()
