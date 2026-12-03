"""Pretrained developed model for the taxonomy track (user approval 2026-12-03, docs/PLAN_TAXONOMY.md T2):
OpenAI improved-diffusion, unconditional ImageNet-64, L_hybrid, cosine schedule, 4000 steps
(Nichol & Dhariwal 2021; checkpoint imagenet64_uncond_100M_1500K.pt; code vendored in dpsych/idiff, MIT license).
Trained without labels on ImageNet-1k train; our test photographs are ImageNet val.

IDiffEDM exposes the repo's denoiser interface D(x; sigma) in the EDM convention x_sigma = x0 + sigma * eps:
the VP model sees x_t = sqrt(abar) x0 + sqrt(1 - abar) eps = x_sigma / sqrt(1 + sigma^2) with abar = 1 / (1 + sigma^2),
at the (fractional) discrete step whose abar matches, passed as t * 1000 / 4000 (rescale_timesteps=True); it predicts
eps (first 3 of 6 output channels), so D = x_sigma - sigma * eps. `.net.mid[2]` is the last block of the middle block.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .idiff.unet import UNetModel

CKPT = "/coc/flash10/ksingara3/data/pretrained/imagenet64_uncond_100M_1500K.pt"
STEPS = 4000


def cosine_alphas_cumprod(T: int = STEPS) -> np.ndarray:
    """Exactly improved_diffusion.gaussian_diffusion: betas_for_alpha_bar with the cosine alpha_bar, max_beta .999."""
    f = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2  # noqa: E731
    betas = np.array([min(1 - f((i + 1) / T) / f(i / T), 0.999) for i in range(T)], dtype=np.float64)
    return np.cumprod(1.0 - betas)


class IDiffEDM(nn.Module):
    def __init__(self, net: UNetModel):
        super().__init__()
        self.net = net
        ac = cosine_alphas_cumprod()
        self.register_buffer("log_sig", torch.tensor(np.log(np.sqrt((1 - ac) / ac)), dtype=torch.float64))

    def timestep(self, sigma: torch.Tensor) -> torch.Tensor:
        """Fractional step index i with sigma_i = sigma (linear interpolation in log sigma), rescaled to [0, 1000)."""
        ls = sigma.double().clamp(min=1e-6).log()
        grid = self.log_sig
        j = torch.searchsorted(grid, ls).clamp(1, len(grid) - 1)
        lo, hi = grid[j - 1], grid[j]
        frac = ((ls - lo) / (hi - lo)).clamp(0, 1)
        idx = (j - 1).double() + frac
        return (idx * 1000.0 / STEPS).float()

    def forward(self, x, sigma, labels=None):
        sigma = sigma.reshape(-1).float().to(x.device)
        if sigma.numel() == 1:
            sigma = sigma.expand(x.shape[0])
        s = sigma.reshape(-1, 1, 1, 1)
        out = self.net(x / torch.sqrt(1 + s ** 2), self.timestep(sigma))
        eps = out[:, :3].float()
        return x - s * eps


def load_idiff(device) -> IDiffEDM:
    net = UNetModel(in_channels=3, model_channels=128, out_channels=6, num_res_blocks=3,
                    attention_resolutions=(64 // 16, 64 // 8), dropout=0.0, channel_mult=(1, 2, 3, 4),
                    num_classes=None, use_checkpoint=False, num_heads=4, num_heads_upsample=-1,
                    use_scale_shift_norm=True)
    sd = torch.load(CKPT, map_location="cpu")
    net.load_state_dict(sd)
    net.mid = net.middle_block  # alias after loading, so modes.py can hook net.mid[2]
    m = IDiffEDM(net).to(device).eval().requires_grad_(False)
    return m
