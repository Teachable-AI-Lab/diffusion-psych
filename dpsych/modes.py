"""Lab learning by attaching labels to the developed diffusion model's own concept hierarchy (user decision 2026-12-02).

Correspondence (Wang, Singaravadivelan & MacLellan, arXiv 2609.13047; CogSci-26 Cobweb inference, arXiv 2603.29895):
  sort an instance root-to-leaf          <->  map photo x to its prototypes m_s(x) = E[x0 | x_s] at every noise level s
                                              (Tweedie posterior mean, Eq. 5; fixed shared noise draws, so the map is a
                                              deterministic function of the photo; optional score-ascent refinement)
  a node stores its instances' labels     <->  study stores (m_s(x_i) for all s, y_i); the network is NOT trained in the lab
  node Gaussian N(mu_c, sigma_c^2)        <->  kernel N(m; m_s(x_i), v_s I), v_s = the model's own posterior variance at s
                                              (MMSE identity: v_s = E||x0 - D(x0+s eps)||^2 / d), estimated once per model; no free bandwidth
  best-first expansion by log p(x|c),     <->  level weights w_s(x) = softmax_s log p_s(x | studied)  (Eq. 14: the level that
  PMI-weighted label prediction               best explains x is its basic level); p(c|x) = sum_s w_s(x) p_s(c|x)
  recognition = weighted log p(x|c)       <->  familiarity = sum_s w_s(x) log p_s(x | studied)
At low noise v_s is tiny and each stored photo is its own concept (exemplar behaviour); at high noise prototypes of many
photos merge and v_s is broad (prototype behaviour). Band-limited readouts restrict s to a range.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .unet import EDMPrecond


def level_grid(n: int = 12, smin: float = 0.05, smax: float = 10.0) -> torch.Tensor:
    return torch.exp(torch.linspace(math.log(smin), math.log(smax), n))


@torch.no_grad()
def prototypes(model: EDMPrecond, x: torch.Tensor, sigmas: torch.Tensor, n_draws: int = 2, seed: int = 1234,
               batch: int = 256) -> torch.Tensor:
    """x (B,3,64,64) in [-1,1] -> (S, B, d) Tweedie posterior means, averaged over n_draws fixed noise draws."""
    dev = next(model.parameters()).device
    x = x.to(dev)
    B, d = x.shape[0], x[0].numel()
    out = torch.zeros(len(sigmas), B, d, device=dev)
    for j in range(n_draws):
        g = torch.Generator(device=dev).manual_seed(seed + j)
        eps = torch.randn((1,) + x.shape[1:], device=dev, generator=g)  # same draw for every photo
        for si, s in enumerate(sigmas.tolist()):
            for i in range(0, B, batch):
                xb = x[i:i + batch]
                xs = xb + s * eps
                lab = torch.zeros(xb.shape[0], dtype=torch.long, device=dev)
                D = model(xs, torch.full((xb.shape[0],), s, device=dev), lab)
                out[si, i:i + batch] += D.float().reshape(xb.shape[0], -1)
    return out / n_draws


@torch.no_grad()
def posterior_variance(model: EDMPrecond, x: torch.Tensor, sigmas: torch.Tensor, n_draws: int = 4,
                       seed: int = 99) -> torch.Tensor:
    """Per-pixel posterior variance at each level, v_s = E||x0 - D(x0 + s eps; s)||^2 / d (the MMSE identity:
    for a Bayes-optimal denoiser the expected denoising error equals the expected trace of Cov[x0 | x_s]),
    averaged over the photos in x (development photographs). Returns (S,)."""
    dev = next(model.parameters()).device
    x = x.to(dev)
    B = x.shape[0]
    g = torch.Generator(device=dev).manual_seed(seed)
    lab = torch.zeros(B, dtype=torch.long, device=dev)
    v = []
    for s in sigmas.tolist():
        err = 0.0
        for _ in range(n_draws):
            xs = x + s * torch.randn(x.shape, device=dev, generator=g)
            err += float(((model(xs, torch.full((B,), s, device=dev), lab).float() - x) ** 2).mean())
        v.append(err / n_draws)
    return torch.tensor(v)


class ModeLearner:
    """Learner interface for dpsych.procedures: classify / study / recognize (uint8 photos in, numpy out)."""

    def __init__(self, model: EDMPrecond, labels, sigmas: torch.Tensor, var: torch.Tensor, n_draws: int = 2,
                 band=None):
        self.model, self.labels = model, list(labels)
        self.sigmas, self.var, self.n_draws = sigmas, var.to(next(model.parameters()).device), n_draws
        self.band = band
        self.mem: list[torch.Tensor] = []  # each (S, d)
        self.y: list[int] = []

    def _protos(self, photos):
        from .data import to_tensor_batch

        return prototypes(self.model, to_tensor_batch(photos), self.sigmas, self.n_draws)  # (S,B,d)

    def _level_logliks(self, P):
        """P (S,B,d) -> per-level log kernel densities (S,B,N) against memory (log N(.) per stored photo)."""
        M = torch.stack(self.mem, 1)  # (S,N,d)
        d = P.shape[-1]
        d2 = torch.cdist(P, M) ** 2  # (S,B,N)
        v = self.var.reshape(-1, 1, 1)
        return -0.5 * d2 / v - 0.5 * d * torch.log(2 * math.pi * v)

    def _keep(self):
        if self.band is None:
            return torch.ones(len(self.sigmas), dtype=torch.bool)
        return (self.sigmas >= self.band[0]) & (self.sigmas <= self.band[1])

    @torch.no_grad()
    def evidence(self, photos):
        """Returns p(c|x) (B,L), level weights (B,S), per-level p_s(c|x) (S,B,L), per-level log p_s(x|studied) (S,B)."""
        B, L = len(photos), len(self.labels)
        if not self.mem:
            u = torch.full((B, L), 1.0 / L)
            return u, None, None, None
        P = self._protos(photos)
        ll = self._level_logliks(P)  # (S,B,N)
        y = torch.tensor(self.y, device=ll.device)
        lse_all = torch.logsumexp(ll, -1) - math.log(ll.shape[-1])  # (S,B) log p_s(x | studied)
        per_c = torch.full((ll.shape[0], B, L), -float("inf"), device=ll.device)
        for c in range(L):
            if (y == c).any():
                per_c[:, :, c] = torch.logsumexp(ll[:, :, y == c], -1) + math.log((y == c).float().mean())
        p_sc = torch.softmax(per_c, -1)  # (S,B,L) = p_s(c | x), base rates included via counts
        keep = self._keep().to(ll.device)
        logw = lse_all.masked_fill(~keep[:, None], -float("inf"))
        w = torch.softmax(logw, 0)  # (S,B)
        post = (w[:, :, None] * p_sc).sum(0)
        return post.cpu(), w.T.cpu(), p_sc.cpu(), lse_all.cpu()

    def classify(self, photos, phase):
        return self.evidence(photos)[0].numpy()

    def study(self, photo, label):
        P = self._protos(photo)  # (S,1,d)
        self.mem.append(P[:, 0])
        self.y.append(self.labels.index(label))

    @torch.no_grad()
    def recognize(self, photos):
        if not self.mem:
            return np.zeros(len(photos))
        _, w, _, lse = self.evidence(photos)
        return (w.T * lse).sum(0).numpy()
