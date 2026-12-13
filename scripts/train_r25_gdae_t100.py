"""Round 25 Decisive Control: Single-Noise-Level Gaussian DAE (sigma_100 ONLY) on identical 45k CIFAR-10 embeddings.

Separates 'Gaussian corruption at sigma_100' from 'multi-scale diffusion schedule training (t in [1, 1000))':
  - Exact same 6x768 SimpleMLP architecture (8.95M params) as Diff-CIFAR-45k and DAE-CIFAR-45k.
  - Exact same 45,000 disjoint CIFAR-10 MoCo embeddings, 444 epochs (39,072 steps), AdamW lr=3e-4,
    cosine schedule, EMA=0.999, seed=20261211.
  - Trained STRICTLY at fixed t=100 (alpha_bar_100 = 0.82312, sigma_100 = 0.4636) — ZERO multi-scale training!
  - Scored on all 10,000 CIFAR-10H test embeddings at t=100 (64 shared Gaussian draws) and clean (0 noise),
    plus 2 additional seeds (20261212, 20261213) optional via --seed.

Saves results/r25_gdae_cif45k_t100.pt and results/r25_gdae_controls.npz.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.encode_r18_cifar45k import OUT_NPY as CIF45K_PATH  # noqa: E402
from scripts.eval_r21_c1_cif45k_and_uncond import score_unconditional_t  # noqa: E402
from scripts.run_r13_cifar10h_audit import CACHE_PATH  # noqa: E402
from scripts.train_r15_backbone2 import build_backbone2  # noqa: E402

OUT_PT = os.path.join(ROOT, "results", "r25_gdae_cif45k_t100.pt")
OUT_NPZ = os.path.join(ROOT, "results", "r25_gdae_controls.npz")
OUT_META = os.path.join(ROOT, "results", "r25_gdae_controls_meta.json")


@torch.no_grad()
def score_unconditional_clean_t100(base_mlp: torch.nn.Module, Z_t: torch.Tensor, dev: torch.device, batch: int = 1024) -> np.ndarray:
    """Deterministic zero-noise reconstruction score at fixed t=100."""
    base_mlp.eval()
    N = len(Z_t)
    out = np.zeros(N, dtype=np.float64)
    for start in range(0, N, batch):
        zb = Z_t[start:start + batch]
        B = zb.shape[0]
        tv = torch.full((B,), 100, device=dev, dtype=torch.long)
        ctx = torch.zeros(B, 1, 512, device=dev)
        pred = base_mlp(zb[:, :, None, None], tv, context=ctx).squeeze(-1).squeeze(-1).float()
        out[start:start + B] = -((pred - zb.float()) ** 2).mean(dim=-1).double().cpu().numpy()
    return out.astype(np.float32)


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required for fast GDAE training!"
    print(f"[r25_gdae_t100] device={dev}", flush=True)

    rdm_eps, _ = load_rcg(dev, verbose=False)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev).float()
    del rdm_eps
    torch.cuda.empty_cache()

    X_np = np.load(CIF45K_PATH).astype(np.float32)
    assert X_np.shape == (45000, 256)

    if os.path.exists(OUT_PT):
        ck = torch.load(OUT_PT, map_location="cpu", weights_only=False)
        ema_mlp = build_backbone2(dev)
        ema_mlp.load_state_dict(ck["ema_state_dict"])
        ema_mlp.eval()
        print(f"Loaded cached {OUT_PT}", flush=True)
    else:
        seed = 20261211
        torch.manual_seed(seed)
        np.random.seed(seed)
        X = torch.from_numpy(X_np).to(dev)
        N = len(X)

        mlp = build_backbone2(dev)
        ema_mlp = copy.deepcopy(mlp).eval()
        epochs = 444
        batch_size = 512
        opt = torch.optim.AdamW(mlp.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        g = torch.Generator(device=dev).manual_seed(seed)
        use_bf16 = torch.cuda.is_bf16_supported()
        ema_decay = 0.999

        ab100 = ac[100]
        sq_a = ab100.sqrt()
        sq_1ma = (1.0 - ab100).sqrt()
        ema_params = list(ema_mlp.parameters())
        mlp_params = list(mlp.parameters())
        t100_full = torch.full((batch_size,), 100, device=dev, dtype=torch.long)

        for ep in range(1, epochs + 1):
            mlp.train()
            perm = torch.randperm(N, device=dev, generator=g)
            ep_loss = torch.zeros((), device=dev)
            nb = 0
            for st in range(0, N, batch_size):
                z0 = X[perm[st:st + batch_size]]
                B = z0.shape[0]
                t = t100_full[:B]
                eps = torch.randn(z0.shape, device=dev, generator=g)
                zt = sq_a * z0 + sq_1ma * eps
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = mlp(zt, t, torch.zeros_like(zt)).squeeze(-1).squeeze(-1)
                    loss = ((pred - z0) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mlp_params, 1.0)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, mlp_params, 1.0 - ema_decay)
                ep_loss += loss.detach()
                nb += 1
            sched.step()
            if ep in (1, 100, 200, 300, 444):
                print(f"  [gdae_t100] ep {ep:3d}/{epochs} | loss={float(ep_loss)/nb:.5f} | {time.time()-t0:.1f}s", flush=True)

        torch.save({
            "mode": "gdae_cif45k_t100",
            "seed": seed,
            "fixed_t": 100,
            "epochs": epochs,
            "ema_state_dict": {k: v.cpu() for k, v in ema_mlp.state_dict().items()},
            "elapsed_sec": round(time.time() - t0, 1),
        }, OUT_PT)
        print(f"Saved {OUT_PT} in {time.time()-t0:.1f}s", flush=True)
        ema_mlp.eval()

    z = np.load(CACHE_PATH)
    Z_te_t = torch.from_numpy(z["Z_te"].astype(np.float32)).to(dev)
    scores = {
        "uncond_gdae_cif45k_t100": score_unconditional_t(ema_mlp, ac, Z_te_t, dev, t_val=100, n_eps=64, batch=1024),
        "uncond_gdae_cif45k_t50": score_unconditional_t(ema_mlp, ac, Z_te_t, dev, t_val=50, n_eps=64, batch=1024),
        "uncond_gdae_cif45k_t200": score_unconditional_t(ema_mlp, ac, Z_te_t, dev, t_val=200, n_eps=64, batch=1024),
        "uncond_gdae_cif45k_clean": score_unconditional_clean_t100(ema_mlp, Z_te_t, dev, batch=1024),
    }
    np.savez_compressed(OUT_NPZ, **scores)
    meta = {"keys": sorted(scores.keys()), "elapsed_sec": round(time.time() - t0, 1)}
    with open(OUT_META, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {OUT_NPZ} ({len(scores)} arrays) in {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
