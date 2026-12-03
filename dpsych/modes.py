"""Lab learning by attaching labels to the developed diffusion model's own concept hierarchy (user decision 2026-12-02).

Correspondence (Wang, Singaravadivelan & MacLellan, arXiv 2609.13047; CogSci-26 Cobweb inference, arXiv 2603.29895):
  perceive an instance                    <->  a GLIMPSE: the photo observed at perceptual noise sigma_p with fresh noise,
                                              x~ = x + sigma_p eps (the diffusion forward process); repeated glimpses of
                                              the same stimulus average to noise sigma_p / sqrt(n) (Bayesian combination)
  sort an instance root-to-leaf          <->  prototypes m_s = E[x0 | x_s] at every level s above the observation's noise,
                                              x_s = x~ + sqrt(s^2 - sigma_obs^2) eps' (Tweedie posterior mean, Eq. 5);
                                              detail finer than the glimpse is not available
  a node stores its instances' labels     <->  study stores the stimulus trace (mean glimpse, n, label counts); the network
                                              is NOT trained in the lab
  node Gaussian N(mu_c, sigma_c^2)        <->  kernel N(m; m_s(trace), v_s I), v_s = the model's own posterior variance at s
                                              (MMSE identity: v_s = E||x0 - D(x0+s eps)||^2 / d), estimated once per model
  best-first expansion by log p(x|c),     <->  level weights w_s(x) = softmax_s log p_s(x | studied) over usable levels;
  PMI-weighted label prediction               p(c|x) = sum_s w_s(x) p_s(c|x); traces weighted by exposure counts
  recognition = weighted log p(x|c)       <->  familiarity = sum_s w_s(x) log p_s(x | studied)
sigma_p is set once on the rule1d calibration task (registry R8), never on a reported design.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

from .unet import EDMPrecond


def level_grid(n: int = 12, smin: float = 0.05, smax: float = 10.0) -> torch.Tensor:
    return torch.exp(torch.linspace(math.log(smin), math.log(smax), n))


@torch.no_grad()
def prototypes_from_obs(model: EDMPrecond, obs: torch.Tensor, sigma_obs: torch.Tensor, sigmas: torch.Tensor,
                        gen: torch.Generator, n_draws: int = 1, batch: int = 256):
    """obs (B,3,64,64): noisy observations with per-item noise sigma_obs (B,). Returns prototypes (S,B,d) and a mask
    (S,B) of usable levels (s > sigma_obs). Fresh noise is added to reach each level s."""
    dev = next(model.parameters()).device
    obs, sigma_obs = obs.to(dev), sigma_obs.to(dev).float()
    B, d = obs.shape[0], obs[0].numel()
    out = torch.zeros(len(sigmas), B, d, device=dev)
    mask = torch.zeros(len(sigmas), B, dtype=torch.bool, device=dev)
    for si, s in enumerate(sigmas.tolist()):
        ok = sigma_obs < s
        mask[si] = ok
        if not ok.any():
            continue
        add = torch.sqrt((s ** 2 - sigma_obs ** 2).clamp(min=0)).reshape(-1, 1, 1, 1)
        for _ in range(n_draws):
            for i in range(0, B, batch):
                ob = obs[i:i + batch]
                xs = ob + add[i:i + batch] * torch.randn(ob.shape, device=dev, generator=gen)
                lab = torch.zeros(ob.shape[0], dtype=torch.long, device=dev)
                D = model(xs, torch.full((ob.shape[0],), s, device=dev), lab)
                out[si, i:i + batch] += D.float().reshape(ob.shape[0], -1)
    return out / n_draws, mask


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

    def __init__(self, model: EDMPrecond, labels, sigmas: torch.Tensor, var: torch.Tensor, sigma_p: float,
                 n_draws: int = 1, band=None, seed: int = 0):
        self.model, self.labels = model, list(labels)
        self.dev = next(model.parameters()).device
        self.sigmas, self.var, self.n_draws = sigmas, var.to(self.dev), n_draws
        self.sigma_p, self.band = float(sigma_p), band
        self.gen = torch.Generator(device=self.dev).manual_seed(10007 + seed)
        # memory: one trace per distinct stimulus (photo hash)
        self.keys: dict[str, int] = {}
        self.obs_sum: list[torch.Tensor] = []
        self.n: list[int] = []
        self.counts: list[np.ndarray] = []
        self.P: list[torch.Tensor] = []  # (S,d) prototypes of the trace
        self.M: list[torch.Tensor] = []  # (S,) usable-level mask of the trace

    @staticmethod
    def _key(photo_uint8) -> str:
        return hashlib.sha1(np.ascontiguousarray(photo_uint8).tobytes()).hexdigest()

    def _glimpse(self, photos):
        from .data import to_tensor_batch

        x = to_tensor_batch(photos).to(self.dev)
        return x + self.sigma_p * torch.randn(x.shape, device=self.dev, generator=self.gen)

    def study(self, photo, label):
        k = self._key(photo)
        g = self._glimpse(photo)[0]
        if k not in self.keys:
            self.keys[k] = len(self.n)
            self.obs_sum.append(torch.zeros_like(g)); self.n.append(0); self.counts.append(np.zeros(len(self.labels)))
            self.P.append(None); self.M.append(None)
        i = self.keys[k]
        self.obs_sum[i] += g
        self.n[i] += 1
        self.counts[i][self.labels.index(label)] += 1
        mean_obs = (self.obs_sum[i] / self.n[i])[None]
        so = torch.tensor([self.sigma_p / math.sqrt(self.n[i])])
        P, M = prototypes_from_obs(self.model, mean_obs, so, self.sigmas, self.gen, self.n_draws)
        self.P[i], self.M[i] = P[:, 0], M[:, 0]

    def _usable(self):
        keep = self.sigmas > self.sigma_p  # the probe is a single glimpse
        if self.band is not None:
            keep &= (self.sigmas >= self.band[0]) & (self.sigmas <= self.band[1])
        return keep.to(self.dev)

    @torch.no_grad()
    def evidence(self, photos):
        """Returns p(c|x) (B,L), level weights (B,S), per-level p_s(c|x) (S,B,L), per-level log p_s(x|studied) (S,B)."""
        B, L = len(photos), len(self.labels)
        if not self.n:
            return torch.full((B, L), 1.0 / L), None, None, None
        g = self._glimpse(photos)
        P, Mp = prototypes_from_obs(self.model, g, torch.full((B,), self.sigma_p), self.sigmas, self.gen, self.n_draws)
        T = torch.stack(self.P, 1)  # (S,N,d)
        d = P.shape[-1]
        v = self.var.reshape(-1, 1, 1)
        ll = -0.5 * torch.cdist(P, T) ** 2 / v - 0.5 * d * torch.log(2 * math.pi * v)  # (S,B,N)
        n = torch.tensor(self.n, dtype=torch.float32, device=self.dev)
        C = torch.tensor(np.stack(self.counts), dtype=torch.float32, device=self.dev)  # (N,L)
        Ntot = n.sum()
        lse_all = torch.logsumexp(ll + n.log(), -1) - Ntot.log()  # (S,B) log p_s(x | studied)
        logC = torch.where(C > 0, C.log(), torch.full_like(C, -float("inf")))
        per_c = torch.logsumexp(ll[..., None] + logC[None, None], 2) - Ntot.log()  # (S,B,L)
        p_sc = torch.softmax(per_c, -1)
        keep = self._usable()
        logw = lse_all.masked_fill(~keep[:, None], -float("inf"))
        w = torch.softmax(logw, 0)
        post = (w[:, :, None] * torch.nan_to_num(p_sc, nan=1.0 / L)).sum(0)
        return post.cpu(), w.T.cpu(), p_sc.cpu(), lse_all.cpu()

    def classify(self, photos, phase):
        return self.evidence(photos)[0].numpy()

    @torch.no_grad()
    def recognize(self, photos):
        if not self.n:
            return np.zeros(len(photos))
        _, w, _, lse = self.evidence(photos)
        lse = torch.nan_to_num(lse, neginf=0.0)
        return (w.T * lse).sum(0).numpy()
