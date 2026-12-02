"""EDM training loss and the diffusion-classifier / ELBO scores used as the learner's responses.

ELBO in the sigma parameterisation (variance-exploding, SNR = 1/sigma^2):
  -log p(x) = const + 1/2 * int ||x - D(x + sigma eps; sigma)||^2 dSNR
            = const + int ||x - D||^2 / sigma^2 d(log sigma)
so on a log-spaced sigma grid each term is weighted by delta(log sigma) / sigma^2.
"""
from __future__ import annotations

import math

import torch

P_MEAN, P_STD, SIGMA_DATA = -1.2, 1.2, 0.5


def edm_loss(model, x, labels, generator=None):
    """Per-example EDM denoising loss (Karras et al. 2022 weighting)."""
    rnd = torch.randn(x.shape[0], device=x.device, generator=generator)
    sigma = (rnd * P_STD + P_MEAN).exp()
    noise = torch.randn(x.shape, device=x.device, generator=generator) * sigma.reshape(-1, 1, 1, 1)
    D = model(x + noise, sigma, labels)
    w = (sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2
    return (w.reshape(-1, 1, 1, 1) * (D - x) ** 2).mean(dim=(1, 2, 3))


def sigma_grid(n: int = 24, smin: float = 0.01, smax: float = 20.0) -> torch.Tensor:
    return torch.exp(torch.linspace(math.log(smin), math.log(smax), n))


@torch.no_grad()
def elbo_terms(model, x, labels_list, sigmas, n_eps: int = 4, seed: int | None = 0, batch: int = 512,
               amp: bool = False):
    """Per-sigma ELBO error terms for each candidate label, with shared noise across labels.

    x: (B,3,H,W). labels_list: list of int labels to score. Returns tensor (L, B, S) of
    E_eps ||x - D(x + sigma eps; sigma, label)||^2 / sigma^2 (summed over pixels), where L = len(labels_list),
    S = len(sigmas). Shared eps across labels makes the class contrast low-variance.
    """
    dev = x.device
    B, S, L = x.shape[0], len(sigmas), len(labels_list)
    g = torch.Generator(device=dev).manual_seed(0 if seed is None else seed)
    out = torch.zeros(L, B, S, device=dev)
    sig = sigmas.to(dev)
    for e in range(n_eps):
        eps = torch.randn((B, S) + x.shape[1:], device=dev, generator=g)  # (B,S,C,H,W)
        xs = x[:, None] + sig.reshape(1, S, 1, 1, 1) * eps
        flat_x = xs.reshape(B * S, *x.shape[1:])
        flat_s = sig.repeat(B)
        clean = x[:, None].expand(B, S, *x.shape[1:]).reshape(B * S, *x.shape[1:])
        for li, lab in enumerate(labels_list):
            errs = []
            for i in range(0, B * S, batch):
                xb = flat_x[i:i + batch]
                lb = torch.full((xb.shape[0],), lab, device=dev, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                    D = model(xb, flat_s[i:i + batch], lb)
                errs.append(((D.float() - clean[i:i + batch]) ** 2).sum(dim=(1, 2, 3)))
            err = torch.cat(errs).reshape(B, S)
            out[li] += err / sig.reshape(1, S) ** 2
    return out / n_eps


def log_lik_from_terms(terms: torch.Tensor, sigmas: torch.Tensor, band=None) -> torch.Tensor:
    """Relative log p(x | label) from elbo_terms: -sum_s dlogsigma * term (constant dropped).

    band: optional (lo, hi) sigma range restricting the integral (abstraction-band analysis).
    """
    dlog = (sigmas[-1].log() - sigmas[0].log()) / (len(sigmas) - 1)
    w = torch.full((len(sigmas),), float(dlog), device=terms.device)
    if band is not None:
        keep = (sigmas >= band[0]) & (sigmas <= band[1])
        w = w * keep.to(terms.device).float()
    return -(terms * w).sum(-1)


def class_posterior(loglik: torch.Tensor, log_prior: torch.Tensor | None = None) -> torch.Tensor:
    """loglik (L, B) -> p(label | x) (B, L)."""
    z = loglik.T
    if log_prior is not None:
        z = z + log_prior.to(z.device)
    return torch.softmax(z, dim=-1)
