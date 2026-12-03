"""Adapters exposing our models through the interface of the vendored dccg code (dpsych/zw_core.py):
`model(x_t, t_long).sample` = eps prediction in the DDPM (variance-preserving) convention, and
`scheduler.alphas_cumprod` (a 1-D tensor indexed by the integer timestep).

  idiff : OpenAI improved-diffusion ImageNet-64 (native eps-prediction, cosine schedule, 4000 steps; the network
          receives t * 1000 / 4000 because the checkpoint was trained with rescale_timesteps=True).
  edm   : our EDM-preconditioned denoisers D(x_sigma; sigma) on the standard DDPM linear schedule (1000 steps,
          beta 1e-4 .. 0.02, as in Ho et al. 2020 and the DDPMs of 2609.13047): sigma_t = sqrt((1 - ab) / ab),
          x_sigma = x_t / sqrt(ab), eps = (x_sigma - D(x_sigma; sigma_t)) / sigma_t.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn


class _Out(SimpleNamespace):
    pass


def ddpm_linear_alphas_cumprod(T: int = 1000, b0: float = 1e-4, b1: float = 0.02) -> torch.Tensor:
    return torch.cumprod(1.0 - torch.linspace(b0, b1, T, dtype=torch.float64), 0).float()


class IdiffEps(nn.Module):
    def __init__(self, wrapped):  # wrapped = dpsych.pretrained.IDiffEDM
        super().__init__()
        self.net = wrapped.net
        from .pretrained import cosine_alphas_cumprod
        self.scheduler = SimpleNamespace(alphas_cumprod=torch.tensor(cosine_alphas_cumprod(), dtype=torch.float32))

    def forward(self, x_t, t):
        t = t.reshape(-1).to(x_t.device)
        if t.numel() == 1:
            t = t.expand(x_t.shape[0])
        out = self.net(x_t, t.float() * 1000.0 / 4000.0)
        return _Out(sample=out[:, :3].float())


class EdmEps(nn.Module):
    def __init__(self, edm_model):
        super().__init__()
        self.edm = edm_model
        self.scheduler = SimpleNamespace(alphas_cumprod=ddpm_linear_alphas_cumprod())

    def forward(self, x_t, t):
        t = t.reshape(-1).to(x_t.device)
        if t.numel() == 1:
            t = t.expand(x_t.shape[0])
        ab = self.scheduler.alphas_cumprod.to(x_t.device)[t].view(-1, 1, 1, 1)
        sig = torch.sqrt((1 - ab) / ab)
        xs = x_t / torch.sqrt(ab)
        D = self.edm(xs, sig.reshape(-1), torch.zeros(x_t.shape[0], dtype=torch.long, device=x_t.device)).float()
        return _Out(sample=(xs - D) / sig)


def nearest_step(alphas_cumprod: torch.Tensor, ab_target: float) -> int:
    """Timestep of a schedule whose alpha_bar is closest to ab_target (to compare models on equal noise levels)."""
    return int(torch.argmin((alphas_cumprod.double() - ab_target).abs()).item())
