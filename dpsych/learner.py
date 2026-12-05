"""The lab-phase learner: a developed diffusion model that learns categories trial by trial.

Tokens: 0 = null (development), 1 = lab context, 2.. = category labels. New tokens start as copies of the null
row, so before learning every p(x | c) equals p(x | null) and responses are exactly at chance.
Learning: plain SGD (no momentum, so a token with zero gradient on a trial does not move) for k steps per
feedback trial on the denoising loss of the trial's photograph under its label token and the lab-context token.
Responses use only densities:
  classification  p(c | x) = softmax_c log p(x | c)  (diffusion classifier: ELBO, shared noise, fp32)
  recognition     log p_theta(x | lab) - log p_theta0(x | null), theta0 = the frozen developed model, i.e. how much
                  more probable the photograph is under the study context than it was before the experiment.
"""
from __future__ import annotations

import copy

import torch

from . import edm
from .unet import EDMPrecond, UNet

NULL, LAB = 0, 1


def load_developed(ckpt: str, device, ch: int = 128) -> dict:
    s = torch.load(ckpt, map_location="cpu")
    return {"ema": s["ema"], "ch": s.get("args", {}).get("ch", ch), "step": s["step"]}


def build(developed: dict, device) -> EDMPrecond:
    m = EDMPrecond(UNet(ch=developed["ch"])).to(device)
    m.load_state_dict(developed["ema"])
    return m.eval()


class DiffusionLearner:
    def __init__(self, developed: dict, labels, device, lr=1e-3, k_steps=4, n_noise=16, params="all",
                 n_sigma=24, n_eps=2, seed=0, optim="sgd", reference: EDMPrecond | None = None,
                 split_sigma: float | None = None, fine_ratio: float = 1.0):
        self.dev = device
        self.model = build(developed, device)
        with torch.no_grad():
            W = self.model.net.label.weight
            W[1:] = W[0]
        self.ref = reference  # frozen developed model (shared, never trained); needed only for recognition
        # R19d: per-band tokens (coarse above split_sigma, fine below) and a slower fine-token update (fine_ratio)
        self.fmodel = BandTokenModel(self.model, split_sigma) if split_sigma else self.model
        self.fine_ratio = float(fine_ratio)
        self.tok = {lab: 2 + i for i, lab in enumerate(labels)}
        self.labels = list(labels)
        if params == "all":
            ps = list(self.model.parameters())
        elif params == "emb":
            self.model.requires_grad_(False)
            self.model.net.label.weight.requires_grad_(True)
            ps = [self.model.net.label.weight]
        else:
            raise ValueError(params)
        # sgd: raw gradient steps. adam_reset: Adam whose state is rebuilt every trial, so each trial moves each
        # parameter by about lr (scale-free; no momentum across trials). adam: persistent Adam (not used).
        self.ps, self.lr, self.optim = ps, lr, optim
        self.opt = torch.optim.SGD(ps, lr=lr) if optim == "sgd" else torch.optim.Adam(ps, lr=lr)
        self.k, self.n_noise = k_steps, n_noise
        self.sigmas = edm.sigma_grid(n_sigma)
        self.n_eps = n_eps
        self.g = torch.Generator(device=device).manual_seed(seed)
        self.seed = seed
        self.n_calls = 0

    # ------------------------------------------------------------------ learning
    def study(self, x: torch.Tensor, label: str | None, lab_context: bool = True, glimpse: float = 0.0):
        """One feedback trial: k optimizer steps on the denoising loss of photograph x (1,3,64,64) under its
        label token (and the lab-context token), each step averaging n_noise noise draws."""
        self.model.eval()  # lab updates without dropout (gradients still flow in eval mode)
        x = x.to(self.dev)
        if glimpse > 0:  # R19b: one exposure = one noisy glimpse x + sigma_p eps (fresh per trial; R8 imperfect perception)
            x = x + glimpse * torch.randn(x.shape, device=self.dev, generator=self.g)
        xs = x.expand(self.n_noise, -1, -1, -1)
        toks = ([self.tok[label]] if label is not None else []) + ([LAB] if lab_context else [])
        if self.optim == "adam_reset":
            self.opt = torch.optim.Adam(self.ps, lr=self.lr)
        for _ in range(self.k):
            loss = 0.0
            for t in toks:
                lab = torch.full((self.n_noise,), t, device=self.dev, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                    loss = loss + edm.edm_loss(self.fmodel, xs, lab, generator=self.g).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            if self.fine_ratio != 1.0:  # R19d: fine tokens move fine_ratio of the Adam step (Adam ignores gradient scale)
                W = self.model.net.label.weight
                old = W.data[18:].clone()
                self.opt.step()
                W.data[18:] = old + self.fine_ratio * (W.data[18:] - old)
            else:
                self.opt.step()

    # ------------------------------------------------------------------ responses
    def _ll(self, model, x, toks, band=None, seed=None):
        terms = edm.elbo_terms(model, x.to(self.dev), toks, self.sigmas, n_eps=self.n_eps, seed=seed, amp=False)
        return edm.log_lik_from_terms(terms, self.sigmas.to(terms.device), band)

    def _seed(self):
        self.n_calls += 1
        return self.seed * 100003 + self.n_calls

    @torch.no_grad()
    def classify(self, x: torch.Tensor, band=None):
        """p(label | x) for each photograph: (B, L) in the order of self.labels."""
        ll = self._ll(self.fmodel, x, [self.tok[l] for l in self.labels], band, self._seed())
        return edm.class_posterior(ll)

    @torch.no_grad()
    def loglik(self, x: torch.Tensor, band=None):
        """Relative log p(x | label) for each label: (L, B)."""
        return self._ll(self.fmodel, x, [self.tok[l] for l in self.labels], band, self._seed())

    @torch.no_grad()
    def recognize(self, x: torch.Tensor, band=None):
        """Familiarity of each photograph (B,): log p_theta(x | lab) - log p_theta0(x | null), shared noise."""
        sd = self._seed()
        a = self._ll(self.model, x, [LAB], band, sd)[0]
        ref = self.ref if self.ref is not None else self.model
        b = self._ll(ref, x, [NULL], band, sd)[0]
        return a - b


@torch.no_grad()
def band_loglik(learner: DiffusionLearner, x: torch.Tensor, bands) -> torch.Tensor:
    """R19c: relative log p(x | label) restricted to each noise band, from ONE set of ELBO terms (shared noise):
    (n_bands, L, B)."""
    terms = edm.elbo_terms(learner.fmodel, x.to(learner.dev), [learner.tok[l] for l in learner.labels], learner.sigmas,
                           n_eps=learner.n_eps, seed=learner._seed(), amp=False)
    sg = learner.sigmas.to(terms.device)
    return torch.stack([edm.log_lik_from_terms(terms, sg, b) for b in bands])


class BandTokenModel(torch.nn.Module):
    """R19d: per-band category tokens. Category token t (>= 2) is replaced by its FINE twin t + 16 wherever the noise level
    is below split_sigma (the exemplar route, R19 structure analysis), and kept (COARSE) above it. Null (0) and lab-context
    (1) tokens are unchanged. Exposes the wrapped EDMPrecond's call signature."""

    def __init__(self, model, split_sigma: float):
        super().__init__()
        self.m, self.split = model, float(split_sigma)

    def forward(self, x, sigma, labels):
        lab = labels.clone()
        fine = (lab >= 2) & (sigma.reshape(-1).to(lab.device) < self.split)
        lab[fine] = lab[fine] + 16
        return self.m(x, sigma, lab)
