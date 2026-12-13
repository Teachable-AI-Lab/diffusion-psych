"""Round 24 Unconditional In-Domain Familiarity Controls (GPU, 0 labels, 0 test overlap):

Tests whether the unconditional in-domain CIFAR-45k RT familiarity effect (+0.09 beyond
exact empirical-Bayes denoising) is diffusion-specific, noise-scale robust, and seed-robust:
  1. Frozen unconditional DAE-CIFAR-45k (existing results/r18_dae_cif45k_6x768.pt, exact same 45k,
     8.95M params, 39,072 steps) at mask probabilities m in {0, 0.15, 0.25, 0.40} (64 draws).
  2. Newly trained non-denoising VAE-CIFAR-45k (ResidualVAE, ~8.0M params, 444 epochs = 39,072 steps
     on the exact same 45,000 disjoint CIFAR-10 embeddings), scored by ELBO and -MSE (64 draws).
     Also scores existing VAE-In1k (results/r18_vae_in1k.pt).
  3. Full noise-level t-sweep on existing Diff-CIFAR-45k (seed 1): t in {25, 50, 100, 200, 400, 600}.
  4. Two additional independent training seeds of Diff-CIFAR-45k (seed 2 = 20261212, seed 3 = 20261213,
     same 45k, 444 epochs = 39,072 steps), scored at t in {50, 100, 200, 400}.
  5. Also t-sweep on BB2-In1k (t in {50, 100, 200, 400}) and DAE-In1k (m in {0, 0.25}).

Saves results/r24_uncond_controls.npz and results/r24_uncond_controls_meta.json.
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
from scripts.train_r15_backbone2 import OUT_PT as BB2_PT, build_backbone2  # noqa: E402
from scripts.train_r17_2x2_backbones import MAE_IN1K_PT  # noqa: E402
from scripts.train_r18_priors import (  # noqa: E402
    DAE_CIF45K_PT,
    DIFF_CIF45K_PT,
    VAE_IN1K_PT,
    ResidualVAE,
)

OUT_NPZ = os.path.join(ROOT, "results", "r24_uncond_controls.npz")
OUT_META = os.path.join(ROOT, "results", "r24_uncond_controls_meta.json")
VAE_CIF45K_PT = os.path.join(ROOT, "results", "r24_vae_cif45k.pt")
DIFF_S2_PT = os.path.join(ROOT, "results", "r24_diff_cif45k_s2.pt")
DIFF_S3_PT = os.path.join(ROOT, "results", "r24_diff_cif45k_s3.pt")


@torch.no_grad()
def score_unconditional_dae(
    base_mlp: torch.nn.Module,
    Z_t: torch.Tensor,
    dev: torch.device,
    mask_prob: float,
    n_draws: int = 64,
    batch: int = 1024,
    seed: int = 20261213,
) -> np.ndarray:
    """Unconditional frozen DAE score: -E_mask[||z_hat(z * keep, t=0) - z||_2^2]."""
    base_mlp.eval()
    N, D = Z_t.shape
    draws = 1 if mask_prob <= 0.0 else n_draws
    g = torch.Generator(device=dev).manual_seed(seed + int(round(mask_prob * 1000)))
    out = np.zeros(N, dtype=np.float64)
    for start in range(0, N, batch):
        zb = Z_t[start:start + batch]
        B = zb.shape[0]
        t0v = torch.zeros((B,), device=dev, dtype=torch.long)
        ctx = torch.zeros((B, 1, 512), device=dev)
        mse_acc = torch.zeros(B, device=dev, dtype=torch.float64)
        for _ in range(draws):
            if mask_prob <= 0.0:
                zin = zb
            else:
                keep = (torch.rand((B, D), device=dev, generator=g) >= mask_prob).float()
                zin = zb * keep
            pred = base_mlp(zin[:, :, None, None], t0v, context=ctx).squeeze(-1).squeeze(-1).float()
            mse_acc += ((pred - zb.float()) ** 2).mean(dim=-1).double()
        out[start:start + B] = -(mse_acc / draws).cpu().numpy()
    return out.astype(np.float32)


@torch.no_grad()
def score_unconditional_vae(
    vae: ResidualVAE,
    Z_t: torch.Tensor,
    dev: torch.device,
    beta_kl: float = 1e-3,
    n_draws: int = 64,
    batch: int = 1024,
    seed: int = 20261213,
) -> tuple[np.ndarray, np.ndarray]:
    """Unconditional frozen VAE scores: ELBO = -256*(rec + beta*kl) and -256*rec."""
    vae.eval()
    N, D = Z_t.shape
    g = torch.Generator(device=dev).manual_seed(seed + 777)
    out_elbo = np.zeros(N, dtype=np.float64)
    out_rec = np.zeros(N, dtype=np.float64)
    for start in range(0, N, batch):
        zb = Z_t[start:start + batch]
        B = zb.shape[0]
        mu, logvar = vae.encode(zb)
        std = torch.exp(0.5 * logvar)
        kl = (-0.5 * (1.0 + logvar.float() - mu.float().pow(2) - logvar.float().exp())).mean(dim=-1).double()
        rec_acc = torch.zeros(B, device=dev, dtype=torch.float64)
        for _ in range(n_draws):
            eps = torch.randn((B, vae.latent_dim), device=dev, generator=g)
            xh = vae.decode(mu + std * eps)
            rec_acc += ((xh.float() - zb.float()) ** 2).mean(dim=-1).double()
        rec_mean = rec_acc / n_draws
        out_rec[start:start + B] = (-256.0 * rec_mean).cpu().numpy()
        out_elbo[start:start + B] = (-256.0 * (rec_mean + beta_kl * kl)).cpu().numpy()
    return out_elbo.astype(np.float32), out_rec.astype(np.float32)


def train_vae_cif45k(X_np: np.ndarray, dev: torch.device, seed: int = 20261211) -> ResidualVAE:
    if os.path.exists(VAE_CIF45K_PT):
        ck = torch.load(VAE_CIF45K_PT, map_location="cpu", weights_only=False)
        vae = ResidualVAE(in_dim=256, width=768, latent_dim=128, n_blocks=3).to(dev)
        vae.load_state_dict(ck["ema_state_dict"])
        vae.eval()
        print(f"[vae_cif45k] Loaded cached {VAE_CIF45K_PT}", flush=True)
        return vae

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = torch.from_numpy(X_np).to(dev)
    N = len(X)
    vae = ResidualVAE(in_dim=256, width=768, latent_dim=128, n_blocks=3).to(dev)
    ema_vae = copy.deepcopy(vae).eval()
    epochs = 444
    batch_size = 512
    beta_kl = 1e-3
    opt = torch.optim.AdamW(vae.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    g = torch.Generator(device=dev).manual_seed(seed)
    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    ema_decay = 0.999

    ema_params = list(ema_vae.parameters())
    vae_params = list(vae.parameters())
    for ep in range(1, epochs + 1):
        vae.train()
        perm = torch.randperm(N, device=dev, generator=g)
        ep_rec = torch.zeros((), device=dev)
        ep_kl = torch.zeros((), device=dev)
        nb = 0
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
            torch.nn.utils.clip_grad_norm_(vae_params, 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, vae_params, 1.0 - ema_decay)
            ep_rec += rec.detach()
            ep_kl += kl.detach()
            nb += 1
        sched.step()
        if ep in (1, 100, 200, 300, 444):
            print(f"  [vae_cif45k] ep {ep:3d}/{epochs} | rec={float(ep_rec)/nb:.5f} kl={float(ep_kl)/nb:.4f} | {time.time()-t0:.1f}s", flush=True)

    torch.save({
        "mode": "vae_cif45k",
        "seed": seed,
        "beta_kl": beta_kl,
        "latent_dim": 128,
        "epochs": epochs,
        "ema_state_dict": {k: v.cpu() for k, v in ema_vae.state_dict().items()},
        "elapsed_sec": round(time.time() - t0, 1),
    }, VAE_CIF45K_PT)
    print(f"Saved {VAE_CIF45K_PT} in {time.time()-t0:.1f}s", flush=True)
    ema_vae.eval()
    return ema_vae


def train_diff_cif45k_seed(X_np: np.ndarray, ac: torch.Tensor, dev: torch.device, seed: int, out_pt: str):
    if os.path.exists(out_pt):
        ck = torch.load(out_pt, map_location="cpu", weights_only=False)
        bb = build_backbone2(dev)
        bb.load_state_dict(ck["ema_state_dict"])
        bb.eval()
        print(f"[diff_cif45k seed={seed}] Loaded cached {out_pt}", flush=True)
        return bb

    t0 = time.time()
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
    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    ema_decay = 0.999

    ema_params = list(ema_mlp.parameters())
    mlp_params = list(mlp.parameters())
    for ep in range(1, epochs + 1):
        mlp.train()
        perm = torch.randperm(N, device=dev, generator=g)
        ep_loss = torch.zeros((), device=dev)
        nb = 0
        for st in range(0, N, batch_size):
            z0 = X[perm[st:st + batch_size]]
            B = z0.shape[0]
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
            torch.nn.utils.clip_grad_norm_(mlp_params, 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, mlp_params, 1.0 - ema_decay)
            ep_loss += loss.detach()
            nb += 1
        sched.step()
        if ep in (1, 100, 200, 300, 444):
            print(f"  [diff_cif45k seed={seed}] ep {ep:3d}/{epochs} | loss={float(ep_loss)/nb:.5f} | {time.time()-t0:.1f}s", flush=True)

    torch.save({
        "mode": f"diff_cif45k_seed{seed}",
        "seed": seed,
        "epochs": epochs,
        "ema_state_dict": {k: v.cpu() for k, v in ema_mlp.state_dict().items()},
        "elapsed_sec": round(time.time() - t0, 1),
    }, out_pt)
    print(f"Saved {out_pt} in {time.time()-t0:.1f}s", flush=True)
    ema_mlp.eval()
    return ema_mlp


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[r24_uncond_controls] device={dev}", flush=True)

    z = np.load(CACHE_PATH)
    Z_te = z["Z_te"].astype(np.float32)
    Z_te_t = torch.from_numpy(Z_te).to(dev)
    X_cif45k = np.load(CIF45K_PATH).astype(np.float32)
    assert X_cif45k.shape == (45000, 256)

    rdm_eps, _ = load_rcg(dev, verbose=False)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev).float()
    del rdm_eps
    torch.cuda.empty_cache()

    scores: dict[str, np.ndarray] = {}

    # 1. Existing DAE-CIFAR-45k (exact same 45k, 8.95M params, 39,072 steps)
    ck = torch.load(DAE_CIF45K_PT, map_location="cpu", weights_only=False)
    dae = build_backbone2(dev)
    dae.load_state_dict(ck["ema_state_dict"])
    dae.eval()
    for m_pct, mp in ((0, 0.0), (15, 0.15), (25, 0.25), (40, 0.40)):
        scores[f"uncond_dae_cif45k_m{m_pct}"] = score_unconditional_dae(dae, Z_te_t, dev, mp)
    del dae
    torch.cuda.empty_cache()
    print(f"  [1/5] DAE-CIFAR-45k done ({time.time()-t0:.1f}s)", flush=True)

    # 2. Existing DAE-In1k (if available) + Existing VAE-In1k + New VAE-CIFAR-45k
    if os.path.exists(MAE_IN1K_PT):
        ck = torch.load(MAE_IN1K_PT, map_location="cpu", weights_only=False)
        dae_in = build_backbone2(dev)
        dae_in.load_state_dict(ck["ema_state_dict"])
        dae_in.eval()
        for m_pct, mp in ((0, 0.0), (25, 0.25)):
            scores[f"uncond_dae_in1k_m{m_pct}"] = score_unconditional_dae(dae_in, Z_te_t, dev, mp)
        del dae_in
        torch.cuda.empty_cache()

    if os.path.exists(VAE_IN1K_PT):
        ck_v = torch.load(VAE_IN1K_PT, map_location="cpu", weights_only=False)
        vae_in = ResidualVAE(in_dim=256, width=768, latent_dim=128, n_blocks=3).to(dev)
        vae_in.load_state_dict(ck_v["ema_state_dict"])
        vae_in.eval()
        e_in, r_in = score_unconditional_vae(vae_in, Z_te_t, dev)
        scores["uncond_vae_in1k_elbo"] = e_in
        scores["uncond_vae_in1k_recon"] = r_in
        del vae_in
        torch.cuda.empty_cache()

    vae_cif = train_vae_cif45k(X_cif45k, dev, seed=20261211)
    e_cif, r_cif = score_unconditional_vae(vae_cif, Z_te_t, dev)
    scores["uncond_vae_cif45k_elbo"] = e_cif
    scores["uncond_vae_cif45k_recon"] = r_cif
    del vae_cif
    torch.cuda.empty_cache()
    print(f"  [2/5] VAE-CIFAR-45k + In1k controls done ({time.time()-t0:.1f}s)", flush=True)

    # 3. Full t-sweep on existing Diff-CIFAR-45k (seed 1 = 20261211)
    ck = torch.load(DIFF_CIF45K_PT, map_location="cpu", weights_only=False)
    diff_s1 = build_backbone2(dev)
    diff_s1.load_state_dict(ck["ema_state_dict"])
    diff_s1.eval()
    for tv in (25, 50, 100, 200, 400, 600):
        scores[f"uncond_diff_cif45k_s1_t{tv}"] = score_unconditional_t(diff_s1, ac, Z_te_t, dev, t_val=tv, batch=1024)
    del diff_s1
    torch.cuda.empty_cache()
    print(f"  [3/5] Diff-CIFAR-45k s1 t-sweep done ({time.time()-t0:.1f}s)", flush=True)

    # 4. Two additional independent Diff-CIFAR-45k training seeds (s2, s3)
    for stag, seed, pt_path in (("s2", 20261212, DIFF_S2_PT), ("s3", 20261213, DIFF_S3_PT)):
        diff_s = train_diff_cif45k_seed(X_cif45k, ac, dev, seed=seed, out_pt=pt_path)
        for tv in (50, 100, 200, 400):
            scores[f"uncond_diff_cif45k_{stag}_t{tv}"] = score_unconditional_t(diff_s, ac, Z_te_t, dev, t_val=tv, batch=1024)
        del diff_s
        torch.cuda.empty_cache()
    print(f"  [4/5] Diff-CIFAR-45k s2 & s3 trained and scored ({time.time()-t0:.1f}s)", flush=True)

    # 5. BB2-In1k t-sweep
    ck = torch.load(BB2_PT, map_location="cpu", weights_only=False)
    bb2 = build_backbone2(dev)
    bb2.load_state_dict(ck["ema_state_dict"])
    bb2.eval()
    for tv in (50, 100, 200, 400):
        scores[f"uncond_bb2_t{tv}"] = score_unconditional_t(bb2, ac, Z_te_t, dev, t_val=tv, batch=1024)
    del bb2
    torch.cuda.empty_cache()
    print(f"  [5/5] BB2-In1k t-sweep done ({time.time()-t0:.1f}s)", flush=True)

    np.savez_compressed(OUT_NPZ, **scores)
    meta = {
        "keys": sorted(scores.keys()),
        "n_keys": len(scores),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_META, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {OUT_NPZ} ({len(scores)} arrays) in {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
