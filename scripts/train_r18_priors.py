"""Round 18 Matched Unsupervised Priors (~8.95M params, ~39k optimizer steps, 0 labels, 0 test/labeled overlap):

  - diff_cif45k: 6x768 SimpleMLP Gaussian diffusion on 45,000 strictly disjoint unlabeled CIFAR-10
    train embeddings (444 epochs = 39,072 steps, matching BB2-In1k's 39,200 steps).
  - dae_cif45k: 6x768 SimpleMLP 25%-feature-dropout DAE (fixed t=0) on the exact same 45,000
    strictly disjoint unlabeled CIFAR-10 train embeddings (444 epochs = 39,072 steps).
  - vae_in1k: Non-denoising Variational Autoencoder (~8.9M params, ZERO input noise/masking)
    on the exact same 50,000 unlabeled ImageNet embeddings (400 epochs = 39,200 steps).
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.encode_r18_cifar45k import OUT_NPY as CIF45K_PATH  # noqa: E402
from scripts.train_r15_backbone2 import IN1K_PATH, build_backbone2  # noqa: E402

DIFF_CIF45K_PT = os.path.join(ROOT, "results", "r18_diff_cif45k_6x768.pt")
DAE_CIF45K_PT = os.path.join(ROOT, "results", "r18_dae_cif45k_6x768.pt")
VAE_IN1K_PT = os.path.join(ROOT, "results", "r18_vae_in1k.pt")


class ResBlockPlain(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.lin1 = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.lin2 = nn.Linear(width, width)
        self.act = nn.SiLU()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = self.lin1(self.act(self.norm1(h)))
        u = self.lin2(self.act(self.norm2(u)))
        return h + u


class ResidualVAE(nn.Module):
    """Non-denoising Residual VAE (3 enc blocks + 3 dec blocks, width 768, latent 128; ~8.0M params)."""

    def __init__(self, in_dim: int = 256, width: int = 768, latent_dim: int = 128, n_blocks: int = 3):
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.latent_dim = latent_dim
        self.enc_in = nn.Linear(in_dim, width)
        self.enc_blocks = nn.ModuleList([ResBlockPlain(width) for _ in range(n_blocks)])
        self.enc_norm = nn.LayerNorm(width)
        self.fc_mu = nn.Linear(width, latent_dim)
        self.fc_logvar = nn.Linear(width, latent_dim)

        self.dec_in = nn.Linear(latent_dim, width)
        self.dec_blocks = nn.ModuleList([ResBlockPlain(width) for _ in range(n_blocks)])
        self.dec_norm = nn.LayerNorm(width)
        self.dec_out = nn.Linear(width, in_dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc_in(x)
        for blk in self.enc_blocks:
            h = blk(h)
        h = nn.functional.silu(self.enc_norm(h))
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10.0, 4.0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_in(z)
        for blk in self.dec_blocks:
            h = blk(h)
        return self.dec_out(nn.functional.silu(self.dec_norm(h)))

    def forward(self, x: torch.Tensor, eps: torch.Tensor | None = None):
        mu, logvar = self.encode(x)
        if eps is None:
            eps = torch.randn_like(mu)
        z = mu + torch.exp(0.5 * logvar) * eps
        x_hat = self.decode(z)
        return x_hat, mu, logvar


def train_vae_in1k(dev: torch.device):
    t0 = time.time()
    torch.manual_seed(20261211)
    np.random.seed(20261211)
    X_np = np.load(IN1K_PATH).astype(np.float32)
    X = torch.from_numpy(X_np).to(dev)
    N = len(X)

    vae = ResidualVAE(in_dim=256, width=768, latent_dim=128, n_blocks=3).to(dev)
    ema_vae = copy.deepcopy(vae).eval()
    n_params = sum(p.numel() for p in vae.parameters())
    print(f"[vae_in1k] ResidualVAE: {n_params/1e6:.2f}M params, data={X_np.shape}", flush=True)

    epochs = 400
    batch_size = 512
    beta_kl = 1e-3
    opt = torch.optim.AdamW(vae.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    g = torch.Generator(device=dev).manual_seed(20261211)
    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    ema_decay = 0.999

    for ep in range(1, epochs + 1):
        vae.train()
        perm = torch.randperm(N, device=dev, generator=g)
        ep_rec, ep_kl, nb = 0.0, 0.0, 0
        for st in range(0, N, batch_size):
            x0 = X[perm[st:st + batch_size]]
            eps = torch.randn((x0.shape[0], vae.latent_dim), device=dev, generator=g)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                x_hat, mu, logvar = vae(x0, eps)
                rec = ((x_hat.float() - x0.float()) ** 2).mean()
                kl = -0.5 * (1.0 + logvar.float() - mu.float().pow(2) - logvar.float().exp()).mean()
                loss = rec + beta_kl * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema_vae.parameters(), vae.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
            ep_rec += float(rec.item())
            ep_kl += float(kl.item())
            nb += 1
        sched.step()
        if ep in (1, 50, 100, 200, 300, 400):
            print(f"  [vae_in1k] ep {ep:3d}/{epochs} | rec={ep_rec/nb:.5f} kl={ep_kl/nb:.4f} | {time.time()-t0:.1f}s", flush=True)

    torch.save({
        "mode": "vae_in1k",
        "n_params": n_params,
        "beta_kl": beta_kl,
        "latent_dim": 128,
        "epochs": epochs,
        "ema_state_dict": {k: v.cpu() for k, v in ema_vae.state_dict().items()},
        "elapsed_sec": round(time.time() - t0, 1),
    }, VAE_IN1K_PT)
    print(f"Saved {VAE_IN1K_PT} in {time.time()-t0:.1f}s", flush=True)


def train_cif45k(mode: str, dev: torch.device):
    t0 = time.time()
    torch.manual_seed(20261211)
    np.random.seed(20261211)
    X_np = np.load(CIF45K_PATH).astype(np.float32)
    assert X_np.shape == (45000, 256), f"Unexpected shape {X_np.shape}"
    X = torch.from_numpy(X_np).to(dev)
    N = len(X)

    is_dae = (mode == "dae_cif45k")
    out_pt = DAE_CIF45K_PT if is_dae else DIFF_CIF45K_PT
    if not is_dae:
        rdm_eps, _ = load_rcg(dev, verbose=False)
        ac = rdm_eps.scheduler.alphas_cumprod.to(dev).float()
        del rdm_eps
        torch.cuda.empty_cache()
    else:
        ac = None

    mlp = build_backbone2(dev)
    ema_mlp = copy.deepcopy(mlp).eval()
    n_params = sum(p.numel() for p in mlp.parameters())
    # 444 epochs x 88 steps/epoch = 39,072 steps (matching BB2-In1k's 400 x 98 = 39,200 steps!)
    epochs = 444
    batch_size = 512
    print(f"[{mode}] SimpleMLP (6x768): {n_params/1e6:.2f}M, data={X_np.shape}, epochs={epochs}", flush=True)

    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    g = torch.Generator(device=dev).manual_seed(20261211)
    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    ema_decay = 0.999
    mask_prob = 0.25

    for ep in range(1, epochs + 1):
        mlp.train()
        perm = torch.randperm(N, device=dev, generator=g)
        ep_loss, nb = 0.0, 0
        for st in range(0, N, batch_size):
            z0 = X[perm[st:st + batch_size]]
            B = z0.shape[0]
            if is_dae:
                keep = (torch.rand(z0.shape, device=dev, generator=g) >= mask_prob).float()
                t0v = torch.zeros((B,), device=dev, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = mlp(z0 * keep, t0v, torch.zeros_like(z0)).squeeze(-1).squeeze(-1)
                    loss = ((pred - z0) ** 2).mean()
            else:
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
                for pe, pm in zip(ema_mlp.parameters(), mlp.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep in (1, 100, 200, 300, 444):
            print(f"  [{mode}] ep {ep:3d}/{epochs} | loss={ep_loss/nb:.5f} | {time.time()-t0:.1f}s", flush=True)

    torch.save({
        "mode": mode,
        "n_params": n_params,
        "data": "cifar10_disjoint45k_moco_z.npy (45,000 strictly disjoint CIFAR-10 train embeddings, 0 overlap with 5k labeled pool or 10k test)",
        "epochs": epochs,
        "ema_state_dict": {k: v.cpu() for k, v in ema_mlp.state_dict().items()},
        "elapsed_sec": round(time.time() - t0, 1),
    }, out_pt)
    print(f"Saved {out_pt} in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["diff_cif45k", "dae_cif45k", "vae_in1k"], required=True)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "vae_in1k":
        train_vae_in1k(dev)
    else:
        train_cif45k(args.mode, dev)


if __name__ == "__main__":
    main()
