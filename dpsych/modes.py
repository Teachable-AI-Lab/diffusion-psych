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
  best-first expansion, nodes weighted    <->  level weights = positive PMI_s(x) normalised to sum 1, PMI_s = log p_s(x|studied)
  by normalised PMI; alpha-smoothed labels     - log p_s(x|everyday photos); p_s(c|x) = alpha-smoothed kernel label counts
  recognition = weighted log p(x|c)       <->  familiarity = sum_s w_s(x) PMI_s(x)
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
                        gen: torch.Generator, n_draws: int = 1, batch: int = 256, feature: str = "pixel"):
    """obs (B,3,64,64): noisy observations with per-item noise sigma_obs (B,). Returns prototypes (S,B,d) and a mask
    (S,B) of usable levels (s > sigma_obs). Fresh noise is added to reach each level s.
    feature="pixel": the Tweedie mean D(x_s; s) (R6-R10). feature="bottleneck" (R12): the denoiser's own
    representation of x_s at its 8x8 bottleneck (output of net.mid), computed in the same forward pass."""
    dev = next(model.parameters()).device
    obs, sigma_obs = obs.to(dev), sigma_obs.to(dev).float()
    B = obs.shape[0]
    grab = {}
    hook = model.net.mid[2].register_forward_hook(lambda m, i, o: grab.__setitem__("f", o)) \
        if feature == "bottleneck" else None
    out, mask = None, torch.zeros(len(sigmas), B, dtype=torch.bool, device=dev)
    try:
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
                    f = (grab["f"] if feature == "bottleneck" else D).float().reshape(ob.shape[0], -1)
                    if out is None:
                        out = torch.zeros(len(sigmas), B, f.shape[1], device=dev)
                    out[si, i:i + batch] += f
    finally:
        if hook is not None:
            hook.remove()
    return out / n_draws, mask


@torch.no_grad()
def glimpse_spread(model: EDMPrecond, x: torch.Tensor, sigma_p: float, sigmas: torch.Tensor, feature: str,
                   seed: int = 99) -> torch.Tensor:
    """Registry R12 bandwidth: v_s = E||f(g1) - f(g2)||^2 / 2 over development photos, g1, g2 two independent
    glimpses of the same photo. Used as exp(-||f - f'||^2 / (2 v_s)): two looks at one stimulus are ~1 nat apart,
    so a neighbour's weight measures its distance in units of perceptual noise. Parameter-free. Returns (S,)."""
    dev = next(model.parameters()).device
    x = x.to(dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    so = torch.full((x.shape[0],), sigma_p)
    P1, _ = prototypes_from_obs(model, x + sigma_p * torch.randn(x.shape, device=dev, generator=g), so, sigmas, g,
                                feature=feature)
    P2, _ = prototypes_from_obs(model, x + sigma_p * torch.randn(x.shape, device=dev, generator=g), so, sigmas, g,
                                feature=feature)
    v = ((P1 - P2) ** 2).sum(-1).mean(-1) / 2  # (S,)
    v[sigmas.to(dev) <= sigma_p] = 1.0  # unusable levels: masked out by the learner; finite to keep 0 * K finite
    return v.cpu()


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
                 n_draws: int = 1, band=None, seed: int = 0, ref: torch.Tensor | None = None, alpha: float = 1.0,
                 feature: str = "pixel"):
        self.model, self.labels = model, list(labels)
        self.dev = next(model.parameters()).device
        self.sigmas, self.var, self.n_draws = sigmas, var.to(self.dev), n_draws
        self.sigma_p, self.band = float(sigma_p), band
        assert ref is not None, "reference prototypes (everyday experience) are required for PMI"
        self.ref, self.alpha, self.feature = ref.to(self.dev), float(alpha), feature
        self.gen = torch.Generator(device=self.dev).manual_seed(10007 + seed)
        self.rng = np.random.default_rng(20011 + seed)  # self-labelling choices (no-feedback learning)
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
        """Store one glimpse under `label`. label=None (no-feedback learning, e.g. Homa & Cultice 1984): the trace is
        stored under the learner's own response, sampled from its current posterior (self-labelling)."""
        if label is None:
            p = self.classify(photo, "train")[0]
            label = self.labels[int(self.rng.choice(len(p), p=p / p.sum()))]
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
        P, M = prototypes_from_obs(self.model, mean_obs, so, self.sigmas, self.gen, self.n_draws, feature=self.feature)
        self.P[i], self.M[i] = P[:, 0], M[:, 0]

    def _usable(self):
        keep = self.sigmas > self.sigma_p  # the probe is a single glimpse
        if self.band is not None:
            keep &= (self.sigmas >= self.band[0]) & (self.sigmas <= self.band[1])
        return keep.to(self.dev)

    @torch.no_grad()
    def evidence(self, photos):
        """Cobweb's CogSci-26 inference rule on the diffusion hierarchy (registry R10).
        Level s is a concept layer: PMI_s(x) = log p_s(x | studied) - log p_s(x | everyday experience), the second
        term a kernel density over reference development photos. Level weights = positive PMI normalised to sum to
        1 (Cobweb: 'weighted by each node's PMI score ... normalized'); label prediction at level s = Laplace-smoothed
        (alpha) label counts of the concept x falls into, n_eff_c = sigmoid(PMI_s) * sum_i counts_ic * K_i / max_j K_j, so a
        single exposure gives (1 + alpha) / (1 + L alpha) and exemplar knowledge sharpens with repetition.
        Returns p(c|x) (B,L), level weights (B,S), per-level p_s(c|x) (S,B,L), per-level PMI (S,B)."""
        B, L = len(photos), len(self.labels)
        if not self.n:
            return torch.full((B, L), 1.0 / L), None, None, None
        g = self._glimpse(photos)
        P, _ = prototypes_from_obs(self.model, g, torch.full((B,), self.sigma_p), self.sigmas, self.gen, self.n_draws,
                                   feature=self.feature)
        T = torch.stack(self.P, 1)  # (S,N,d)
        v = self.var.reshape(-1, 1, 1)
        logK = -0.5 * torch.cdist(P, T) ** 2 / v  # (S,B,N) log kernel relative to an exact match
        logKr = -0.5 * torch.cdist(P, self.ref) ** 2 / v  # (S,B,R)
        n = torch.tensor(self.n, dtype=torch.float32, device=self.dev)
        C = torch.tensor(np.stack(self.counts), dtype=torch.float32, device=self.dev)  # (N,L)
        pmi = (torch.logsumexp(logK + n.log(), -1) - n.sum().log()) - \
              (torch.logsumexp(logKr, -1) - math.log(self.ref.shape[1]))  # (S,B); normalisers cancel
        keep = self._usable()[:, None].expand_as(pmi)
        w = torch.where(keep, pmi.clamp(min=0), torch.zeros_like(pmi))
        tot = w.sum(0, keepdim=True)
        w = torch.where(tot > 0, w / tot.clamp(min=1e-30), keep.float() / keep.float().sum(0, keepdim=True))
        # the concept x falls into at level s: traces as close as the best-matching one (relative comparison, as Cobweb
        # sorts an instance to its best child; absolute kernels vanish in 12288 dimensions), scaled by the probability
        # that x belongs to the studied set rather than everyday experience (sigmoid of PMI, equal prior odds)
        rel = (logK - logK.max(-1, keepdim=True).values).exp()
        n_eff = torch.sigmoid(pmi)[..., None] * torch.einsum("sbn,nl->sbl", rel, C)
        p_sc = (n_eff + self.alpha) / (n_eff.sum(-1, keepdim=True) + L * self.alpha)
        post = (w[:, :, None] * p_sc).sum(0)
        return post.cpu(), w.T.cpu(), p_sc.cpu(), pmi.cpu()

    def classify(self, photos, phase):
        return self.evidence(photos)[0].numpy()

    @torch.no_grad()
    def recognize(self, photos):
        """Familiarity = PMI-weighted PMI of the photograph with the studied set (Cobweb: weighted log-likelihood)."""
        if not self.n:
            return np.zeros(len(photos))
        _, w, _, pmi = self.evidence(photos)
        return (w.T * pmi).sum(0).numpy()


@torch.no_grad()
def reference_prototypes(model: EDMPrecond, x_dev: torch.Tensor, sigma_p: float, sigmas: torch.Tensor,
                         seed: int = 4242, feature: str = "pixel") -> torch.Tensor:
    """Prototypes (S,R,d) of reference development photographs seen as glimpses: 'everyday experience' for PMI."""
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = x_dev.to(dev)
    obs = x + sigma_p * torch.randn(x.shape, device=dev, generator=gen)
    P, _ = prototypes_from_obs(model, obs, torch.full((x.shape[0],), sigma_p), sigmas, gen, feature=feature)
    return P
