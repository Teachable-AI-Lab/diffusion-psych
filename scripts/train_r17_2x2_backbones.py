"""Round 17 2x2 Pretraining Attribution Backbones (exact same 6x768 8.95M SimpleMLP as BB2).

Modes:
  - mae_in1k: Non-diffusion Masked-Feature Autoencoder (25% random dim masking, fixed t=0,
    ZERO Gaussian diffusion noise) trained 400 epochs on the EXACT SAME 50,000 unlabeled
    ImageNet embeddings (in1k_train50k_moco_z.npy) with identical AdamW/cosine/EMA/seed.
  - diff_cifar: Gaussian Diffusion denoiser (identical schedule & loss as BB2) trained
    400 epochs on the 50,000 unlabeled CIFAR-10 training embeddings (Z_tr from
    rcg_cifar10h_z.npz; ZERO labels, ZERO ImageNet, ZERO CIFAR-10H test images).
  - mae_cifar: Non-diffusion Masked-Feature Autoencoder (25% random dim masking, fixed t=0)
    trained 400 epochs on the 50,000 unlabeled CIFAR-10 training embeddings (Z_tr).
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.run_r13_cifar10h_audit import CACHE_PATH  # noqa: E402
from scripts.train_r15_backbone2 import IN1K_PATH, build_backbone2  # noqa: E402

MAE_IN1K_PT = os.path.join(ROOT, "results", "r17_mae_in1k_6x768.pt")
DIFF_CIFAR_PT = os.path.join(ROOT, "results", "r17_diff_cifar_6x768.pt")
MAE_CIFAR_PT = os.path.join(ROOT, "results", "r17_mae_cifar_6x768.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mae_in1k", "diff_cifar", "mae_cifar"], required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(20261211)
    np.random.seed(20261211)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_mae = args.mode.startswith("mae_")
    if args.mode == "mae_in1k":
        X_np = np.load(IN1K_PATH).astype(np.float32)
        out_pt = MAE_IN1K_PT
        data_desc = "in1k_train50k_moco_z.npy (50,000 unlabeled ImageNet ViT embeddings, 0 labels)"
        ac = None
    elif args.mode == "mae_cifar":
        X_np = np.load(CACHE_PATH)["Z_tr"].astype(np.float32)
        out_pt = MAE_CIFAR_PT
        data_desc = "rcg_cifar10h_z.npz Z_tr (50,000 unlabeled CIFAR-10 train ViT embeddings, 0 labels, 0 ImageNet, 0 test)"
        ac = None
    else:
        X_np = np.load(CACHE_PATH)["Z_tr"].astype(np.float32)
        out_pt = DIFF_CIFAR_PT
        data_desc = "rcg_cifar10h_z.npz Z_tr (50,000 unlabeled CIFAR-10 train ViT embeddings, 0 labels, 0 ImageNet, 0 test)"
        rdm_eps, _ = load_rcg(dev, verbose=False)
        ac = rdm_eps.scheduler.alphas_cumprod.to(dev).float()
        del rdm_eps
        torch.cuda.empty_cache()

    N, D = X_np.shape
    print(f"[{args.mode}] Loaded embeddings: {X_np.shape}, mean={X_np.mean():.4f}, std={X_np.std():.4f}", flush=True)
    X = torch.from_numpy(X_np).to(dev)

    mlp = build_backbone2(dev)
    ema_mlp = copy.deepcopy(mlp).eval()
    n_params = sum(p.numel() for p in mlp.parameters())
    print(f"[{args.mode}] SimpleMLP (6x768): {n_params/1e6:.2f}M params", flush=True)

    epochs = 400
    batch_size = 512
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    g = torch.Generator(device=dev).manual_seed(20261211)
    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    ema_decay = 0.999
    mask_prob = 0.25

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
            if is_mae:
                # Non-diffusion: 25% random feature masking, fixed t=0
                keep = (torch.rand(z0.shape, device=dev, generator=g) >= mask_prob).float()
                zin = z0 * keep
                t_zero = torch.zeros((B,), device=dev, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = mlp(zin, t_zero, torch.zeros_like(zin)).squeeze(-1).squeeze(-1)
                    loss = ((pred - z0) ** 2).mean()
            else:
                # Diffusion: identical schedule & inv-var loss to BB2
                t = torch.randint(1, 1000, (B,), device=dev, generator=g)
                ab = ac[t].unsqueeze(1)
                eps = torch.randn(z0.shape, device=dev, generator=g)
                zt = ab.sqrt() * z0 + (1.0 - ab).sqrt() * eps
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
            print(f"  [{args.mode}] epoch {ep:3d}/{epochs} | loss={avg_l:.5f} | elapsed={time.time()-t0:.1f}s", flush=True)

    ema_mlp.eval()
    eval_mse = {}
    with torch.no_grad():
        zq = X[:2048]
        if is_mae:
            for mp in (0.0, 0.25, 0.50):
                keep = (torch.rand(zq.shape, device=dev, generator=g) >= mp).float()
                t0v = torch.zeros((len(zq),), device=dev, dtype=torch.long)
                pred = ema_mlp(zq * keep, t0v, torch.zeros_like(zq)).squeeze(-1).squeeze(-1)
                eval_mse[f"mask_{int(mp*100)}"] = round(float(((pred - zq) ** 2).mean().item()), 5)
        else:
            for tv in (100, 400, 700):
                ab = ac[tv]
                eps = torch.randn(zq.shape, device=dev, generator=g)
                zt = ab.sqrt() * zq + (1.0 - ab).sqrt() * eps
                tvec = torch.full((len(zq),), tv, device=dev, dtype=torch.long)
                pred = ema_mlp(zt, tvec, torch.zeros_like(zt)).squeeze(-1).squeeze(-1)
                eval_mse[str(tv)] = round(float(((pred - zq) ** 2).mean().item()), 5)
    print(f"[{args.mode}] EMA eval MSE:", eval_mse, flush=True)

    torch.save({
        "mode": args.mode,
        "arch": {"in_channels": 256, "time_embed_dim": 256, "model_channels": 768, "bottleneck_channels": 768, "out_channels": 256, "num_res_blocks": 6},
        "n_params": n_params,
        "train_data": data_desc,
        "epochs": epochs,
        "ema_state_dict": {k: v.cpu() for k, v in ema_mlp.state_dict().items()},
        "losses_log": losses_log,
        "eval_mse": eval_mse,
        "elapsed_sec": round(time.time() - t0, 1),
    }, out_pt)
    print(f"Saved {out_pt} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
