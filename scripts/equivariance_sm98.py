"""Analysis (not reported): how factor changes act on candidate representation spaces, for the SM98 stimuli (R17
split-position features). Per participant: canonical photos of all 64 combinations of the six binary features (other
factors fixed exactly as procedures.run_subject canonical). Per space:
  additivity   Spearman rho between Hamming distance and representation distance over the 2016 pairs
  salience     mean distance of one-feature pairs per feature; CV across the six features
  equivariance per feature, mean cosine between the 32 displacement vectors f(x with feature=1) - f(x with feature=0)
  SM98         among the 7 items of each category: prototype most central (closest to the category centroid);
               Spearman(-distance to own centroid, features shared with the prototype); exception closer to the
               other category's centroid than to its own.
Cobweb's discrete features score 1.0 / 0 / 1.0 / 1.0 / 1.0 / 1.0 on these by construction."""
import itertools, os, sys
import numpy as np, torch
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import basins, data, designs
from dpsych.learner import build, load_developed
from dpsych.zw_adapters import EdmEps

dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
imgs = data.images(mmap=True)
d = designs.DESIGNS["sm98"]()
CODES = [tuple(c) for c in itertools.product((0, 1), repeat=6)]
SM_A = [it.code for it in d.train if it.label == "A"]  # A1 (prototype) .. A7 (exception)
SM_B = [it.code for it in d.train if it.label == "B"]


def canon_photos(s):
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
    idx = []
    for c in CODES:
        spec = dict(real.spec(c), **fixed)
        spec = {k: (v[len(v) // 2] if isinstance(v, tuple) else v) for k, v in spec.items()}
        ii = data.factor_index(**spec)
        assert len(ii) == 1, spec
        idx.append(int(ii[0]))
    return np.stack([np.asarray(imgs[i]) for i in idx]), real.dim_factor


def metrics(F, dim_factor):
    F = F.reshape(len(CODES), -1).double()
    D = torch.cdist(F, F).cpu().numpy()
    C = np.array(CODES)
    H = (C[:, None, :] != C[None, :, :]).sum(-1)
    iu = np.triu_indices(len(C), 1)
    rho = spearmanr(H[iu], D[iu])[0]
    sal, eqv = [], []
    for k in range(6):
        lo = [i for i, c in enumerate(CODES) if c[k] == 0]
        hi = [CODES.index(c[:k] + (1,) + c[k + 1:]) for c in (CODES[i] for i in lo)]
        disp = (F[hi] - F[lo]).cpu().numpy()
        sal.append(np.linalg.norm(disp, axis=1).mean())
        u = disp / (np.linalg.norm(disp, axis=1, keepdims=True) + 1e-12)
        cos = u @ u.T
        eqv.append(cos[np.triu_indices(len(u), 1)].mean())
    sal = np.array(sal)
    out = dict(add=rho, cv=sal.std() / sal.mean(), eqv=float(np.mean(eqv)))
    proto, typ, exc = [], [], []
    for own, other in ((SM_A, SM_B), (SM_B, SM_A)):
        Fo = F[[CODES.index(tuple(c)) for c in own]]
        Fx = F[[CODES.index(tuple(c)) for c in other]]
        co, cx = Fo.mean(0), Fx.mean(0)
        do = torch.norm(Fo - co, dim=1).cpu().numpy()
        proto.append(float(np.argmin(do) == 0))
        shared = [6 - sum(a != b for a, b in zip(c, own[0])) for c in own]
        typ.append(spearmanr(-do, shared)[0])
        exc.append(float(torch.norm(Fo[6] - cx) < torch.norm(Fo[6] - co)))
    out.update(proto=np.mean(proto), typ=np.nanmean(typ), exc=np.mean(exc), sal=dict(zip(dim_factor, sal / sal.mean())))
    return out


@torch.no_grad()
def spaces(photos_uint8, s):
    """Yields (name, features (64, ...)) for every candidate space."""
    x = data.to_tensor_batch(photos_uint8).to(dev)
    yield "pixel", x
    g = torch.Generator(device=dev).manual_seed(77 + s)
    grab = {}
    hook = EDM.net.mid[2].register_forward_hook(lambda m, i, o: grab.__setitem__("f", o))
    lab = torch.zeros(len(x), dtype=torch.long, device=dev)
    for sig in (0.2, 0.5, 1.0, 2.0, 5.0):
        Ds, Bs = [], []
        for _ in range(4):
            xs = x + sig * torch.randn(x.shape, device=dev, generator=g)
            Ds.append(EDM(xs, torch.full((len(x),), sig, device=dev), lab).float())
            Bs.append(grab["f"].float())
        yield f"tweedie_s{sig}", torch.stack(Ds).mean(0)
        yield f"bottleneck_s{sig}", torch.stack(Bs).mean(0)
    hook.remove()
    t_sub = (200, 400, 600)
    M = basins.modes_of(MEPS, x, t_sub, seed=1000 + s)  # (L, B, D)
    for li, t in enumerate(t_sub):
        yield f"mode_t{t}", M[li]
    if RCG is not None:
        rdm, enc = RCG
        r = rcg_reps(enc, photos_uint8, dev)
        yield "rcg_rep", r
        ac = rdm.scheduler.alphas_cumprod.to(dev)
        for t in (200, 500, 800):
            ab = ac[t]
            xh = []
            for _ in range(4):
                e = torch.randn(r.shape, device=dev, generator=g)
                xt = ab.sqrt() * r + (1 - ab).sqrt() * e
                eps = rdm(xt, torch.full((len(r),), t, device=dev, dtype=torch.long)).sample
                xh.append((xt - (1 - ab).sqrt() * eps) / ab.sqrt())
            yield f"rcg_x0hat_t{t}", torch.stack(xh).mean(0)
    if VAE is not None:
        up = torch.nn.functional.interpolate(torch.from_numpy(photos_uint8).permute(0, 3, 1, 2).float(), 256,
                                             mode="bilinear", align_corners=False).round().clamp(0, 255).byte()
        yield "sdvae_latent", edm2_latents(VAE, up.permute(0, 2, 3, 1).numpy(), dev)


developed = load_developed("/coc/flash10/ksingara3/diffusion-psych/runs/dev/ckpt.pt", dev)
EDM = build(developed, dev).eval().requires_grad_(False)
MEPS = EdmEps(EDM).to(dev).eval()
try:
    from dpsych.rcg_adapter import load_rcg, rcg_reps
    RCG = load_rcg(dev, verbose=False)
except Exception as e:  # noqa: BLE001
    print("RCG unavailable:", repr(e)[:200]); RCG = None
try:
    from dpsych.zw_adapters import load_edm2, edm2_latents
    VAE = load_edm2(dev)[1]
except Exception as e:  # noqa: BLE001
    print("SD-VAE unavailable:", repr(e)[:200]); VAE = None

res = {}
for s in range(16):
    ph, dimf = canon_photos(s)
    for name, F in spaces(ph, s):
        res.setdefault(name, []).append(metrics(F, dimf))
    print("participant", s, "done", flush=True)
print(f"\n{'space':22s} {'additive':>8s} {'sal CV':>7s} {'equivar':>7s} {'proto1st':>8s} {'typical':>8s} {'exc->other':>10s}")
for name, rs in res.items():
    m = {k: np.mean([r[k] for r in rs]) for k in ("add", "cv", "eqv", "proto", "typ", "exc")}
    print(f"{name:22s} {m['add']:8.2f} {m['cv']:7.2f} {m['eqv']:7.2f} {m['proto']:8.2f} {m['typ']:8.2f} {m['exc']:10.2f}")
facs = sorted({f for rs in res.values() for r in rs for f in r["sal"]})
print("\nrelative salience per feature (1 = mean):")
for name, rs in res.items():
    print(f"{name:22s} " + " ".join(f"{f}={np.mean([r['sal'][f] for r in rs if f in r['sal']]):.2f}" for f in facs))
