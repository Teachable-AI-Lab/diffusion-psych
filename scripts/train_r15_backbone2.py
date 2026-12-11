"""Train an independent second unconditional representation diffusion backbone (6 blocks, width 768, ~8.5M params)
on 50,000 unlabeled ImageNet self-supervised ViT embeddings (zero labels, zero CIFAR-10 images).

Used as an independent second pretrained checkpoint (different depth, width, data subset, and training run
from Li et al., 2024's 12-block width-1536 62.7M RCG checkpoint) to test whether pretrained multi-scale
score integration and bimodal fine+coarse weighting replicate across architectures.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.rcg_adapter import RCG_CODE, _shim_timm, load_rcg  # noqa: E402

IN1K_PATH = os.path.join(ROOT, "results", "in1k_train50k_moco_z.npy")
OUT_PT = os.path.join(ROOT, "results", "r15_uncond_backbone2_6x768.pt")


def build_backbone2(device: torch.device):
    _shim_timm()
    if RCG_CODE not in sys.path:
        sys.path.insert(0, RCG_CODE)
    from rdm.modules.diffusionmodules.latentmlp import SimpleMLP

    return SimpleMLP(
        in_channels=256,
        time_embed_dim=256,
        model_channels=768,
        bottleneck_channels=768,
        out_channels=256,
        num_res_blocks=6,
    ).to(device)


def main():
    t0 = time.time()
    torch.manual_seed(20261211)
    np.random.seed(20261211)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Borrow exact 1,000-step scaled-linear schedule alphas_cumprod from RCG scheduler
    rdm_eps, _ = load_rcg(dev, verbose=False)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev).float()
    del rdm_eps
    torch.cuda.empty_cache()

    X_np = np.load(IN1K_PATH).astype(np.float32)
    N, D = X_np.shape
    print(f"Loaded unlabeled ImageNet embeddings: {X_np.shape}, mean={X_np.mean():.4f}, std={X_np.std():.4f}", flush=True)
    X = torch.from_numpy(X_np).to(dev)

    mlp = build_backbone2(dev)
    ema_mlp = copy.deepcopy(mlp).eval()
    n_params = sum(p.numel() for p in mlp.parameters())
    print(f"Backbone-2 SimpleMLP (6 blocks, width 768): {n_params/1e6:.2f}M params", flush=True)

    epochs = 400
    batch_size = 512
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    g = torch.Generator(device=dev).manual_seed(20261211)
    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())

    ema_decay = 0.999
    losses_log = []
    for ep in range(1, epochs + 1):
        mlp.train()
        perm = torch.randperm(N, device=dev, generator=g)
        ep_loss = 0.0
        n_b = 0
        for st in range(0, N, batch_size):
            idx = perm[st:st + batch_size]
            z0 = X[idx]
            B = z0.shape[0]
            t = torch.randint(1, 1000, (B,), device=dev, generator=g)
            ab = ac[t].unsqueeze(1)
            eps = torch.randn(z0.shape, device=dev, generator=g)
            zt = ab.sqrt() * z0 + (1.0 - ab).sqrt() * eps
            # Variance-balanced x0 denoising loss (matching RCG x0 parameterization)
            w = 1.0 / (1.0 - ab).clamp_min(1e-3)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = mlp(zt, t, torch.zeros_like(zt)).squeeze(-1).squeeze(-1)
                loss = ((pred - z0) ** 2 * w).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for p_e, p_m in zip(ema_mlp.parameters(), mlp.parameters()):
                    p_e.mul_(ema_decay).add_(p_m, alpha=1.0 - ema_decay)
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        if ep in (1, 50, 100, 200, 300, 400):
            avg_l = ep_loss / max(n_b, 1)
            losses_log.append((ep, round(avg_l, 5)))
            print(f"  epoch {ep:3d}/{epochs} | inv_var_mse={avg_l:.5f} | elapsed={time.time()-t0:.1f}s", flush=True)

    # Quick unweighted x0 MSE sanity check across t=100, 400, 700
    ema_mlp.eval()
    eval_mse = {}
    with torch.no_grad():
        zq = X[:2048]
        for tv in (100, 400, 700):
            ab = ac[tv]
            eps = torch.randn(zq.shape, device=dev, generator=g)
            zt = ab.sqrt() * zq + (1.0 - ab).sqrt() * eps
            tvec = torch.full((len(zq),), tv, device=dev, dtype=torch.long)
            pred = ema_mlp(zt, tvec, torch.zeros_like(zt)).squeeze(-1).squeeze(-1)
            eval_mse[str(tv)] = round(float(((pred - zq) ** 2).mean().item()), 5)
    print("EMA x0 MSE on ImageNet subset (t=100/400/700):", eval_mse, flush=True)

    torch.save({
        "arch": {"in_channels": 256, "time_embed_dim": 256, "model_channels": 768, "bottleneck_channels": 768, "out_channels": 256, "num_res_blocks": 6},
        "n_params": n_params,
        "train_data": "in1k_train50k_moco_z.npy (50,000 unlabeled ImageNet ViT embeddings, 0 labels)",
        "epochs": epochs,
        "ema_state_dict": {k: v.cpu() for k, v in ema_mlp.state_dict().items()},
        "losses_log": losses_log,
        "eval_x0_mse": eval_mse,
        "elapsed_sec": round(time.time() - t0, 1),
    }, OUT_PT)
    print(f"Saved {OUT_PT} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
