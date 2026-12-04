"""Analysis (not reported): which representation treats different photographs of the same slot value as the same?
For the six-slot pools of 8 participants (scripts/sim_r18_slots.py slot_pools, +-2 position jitter): per slot, median
within-value vs between-value distance; ratio = within / between (Cobweb's discrete features: 0). Spaces: pixel, the
developed model's bottleneck and Tweedie mean at sigma .2 / 1 / 2 (low-pass: high noise blurs position), RCG's MoCo-v3
representation, SD-VAE latent."""
import os, sys, runpy
import numpy as np, torch
os.environ["SLOTS_IMPORT_ONLY"] = "1"
ns = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_r18_slots.py"), run_name="lib")
from dpsych import data
from dpsych.rcg_adapter import load_rcg, rcg_reps
from dpsych.zw_adapters import load_edm2, edm2_latents
dev = torch.device("cuda"); imgs = data.images(mmap=True)
edm = ns["make_net"](True)
rdm, enc = load_rcg(dev, verbose=False)
vae = load_edm2(dev)[1]


@torch.no_grad()
def feats(ids):
    ph = np.stack([np.asarray(imgs[i]) for i in ids]); out = {"pixel": ph.reshape(len(ph), -1) / 127.5 - 1}
    x = data.to_tensor_batch(ph).to(dev); g = torch.Generator(device=dev).manual_seed(1); grab = {}
    h = edm.net.mid[2].register_forward_hook(lambda m, i, o: grab.__setitem__("f", o)); lab = torch.zeros(len(x), dtype=torch.long, device=dev)
    for s in (0.2, 1.0, 2.0):
        B = 0; T = 0
        for _ in range(4):
            T = T + edm(x + s * torch.randn(x.shape, device=dev, generator=g), torch.full((len(x),), s, device=dev), lab).float(); B = B + grab["f"].float()
        out[f"bottleneck_s{s}"] = (B / 4).reshape(len(x), -1).cpu().numpy(); out[f"tweedie_s{s}"] = (T / 4).reshape(len(x), -1).cpu().numpy()
    h.remove()
    out["rcg_rep"] = rcg_reps(enc, ph, dev).reshape(len(ph), -1).cpu().numpy()
    up = torch.nn.functional.interpolate(torch.from_numpy(ph).permute(0, 3, 1, 2).float(), 256, mode="bilinear").round().clamp(0, 255).byte()
    out["sdvae_latent"] = edm2_latents(vae, up.permute(0, 2, 3, 1).numpy(), dev).reshape(len(ph), -1).cpu().numpy()
    return out


ratios = {}
for s in range(8):
    pools, canon = ns["slot_pools"](s)
    for k in range(6):
        F = feats(pools[k][0] + pools[k][1])
        for name, E in F.items():
            D = np.linalg.norm(E[:, None] - E[None], axis=-1)
            w = np.median(np.concatenate([D[:24, :24][np.triu_indices(24, 1)], D[24:, 24:][np.triu_indices(24, 1)]]))
            b = np.median(D[:24, 24:])
            ratios.setdefault(name, {}).setdefault(ns["OBJ"][(k + s) % 5], []).append(w / b)
print(f"{'space':18s} " + " ".join(f"{f:>10s}" for f in ns["OBJ"]) + "      mean   (within/between distance; 0 = invariant)")
for name, d in ratios.items():
    print(f"{name:18s} " + " ".join(f"{np.mean(d[f]):10.2f}" for f in ns["OBJ"]) + f"   {np.mean([np.mean(v) for v in d.values()]):6.2f}")
