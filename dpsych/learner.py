"""The lab-phase learner: a developed diffusion model that learns categories trial by trial.

Tokens: 0 = null (development), 1 = lab context, 2.. = category labels. New tokens start as copies of the null
row, so before learning every p(x | c) equals p(x | null) and responses are at chance.
Responses use only the model's own density:
  classification  p(c | x) = softmax_c log p(x | c)  (diffusion classifier, ELBO estimate, shared noise)
  recognition     PMI(x; lab) = log p(x | lab) - log p(x | null)
"""
from __future__ import annotations

import torch

from . import edm
from .unet import EDMPrecond, UNet

NULL, LAB = 0, 1


def load_developed(ckpt: str, device, ch: int = 128) -> dict:
    s = torch.load(ckpt, map_location="cpu")
    return {"ema": s["ema"], "ch": s.get("args", {}).get("ch", ch), "step": s["step"]}


class DiffusionLearner:
    def __init__(self, developed: dict, labels, device, lr=1e-4, k_steps=4, n_noise=16, params="all",
                 n_sigma=24, n_eps=2, seed=0):
        self.dev = device
        self.model = EDMPrecond(UNet(ch=developed["ch"])).to(device)
        self.model.load_state_dict(developed["ema"])
        with torch.no_grad():
            W = self.model.net.label.weight
            W[1:] = W[0]
        self.tok = {lab: 2 + i for i, lab in enumerate(labels)}
        self.labels = list(labels)
        if params == "all":
            ps = list(self.model.parameters())
        elif params == "emb":
            ps = [self.model.net.label.weight]
        else:
            raise ValueError(params)
        self.opt = torch.optim.Adam(ps, lr=lr)
        self.k, self.n_noise = k_steps, n_noise
        self.sigmas = edm.sigma_grid(n_sigma)
        self.n_eps = n_eps
        self.g = torch.Generator(device=device).manual_seed(seed)
        self.seed = seed
        self.n_calls = 0

    # ------------------------------------------------------------------ learning
    def study(self, x: torch.Tensor, label: str | None, lab_context: bool = True):
        """One feedback trial: k Adam steps on the denoising loss of photograph x under its label token
        (and the lab-context token). x: (1,3,64,64)."""
        self.model.train()
        xs = x.to(self.dev).expand(self.n_noise, -1, -1, -1)
        toks = []
        if label is not None:
            toks.append(self.tok[label])
        if lab_context:
            toks.append(LAB)
        for _ in range(self.k):
            loss = 0.0
            for t in toks:
                lab = torch.full((self.n_noise,), t, device=self.dev, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                    loss = loss + edm.edm_loss(self.model, xs, lab, generator=self.g).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        self.model.eval()

    # ------------------------------------------------------------------ responses
    def _terms(self, x, toks):
        self.n_calls += 1
        return edm.elbo_terms(self.model, x.to(self.dev), toks, self.sigmas, n_eps=self.n_eps,
                              seed=self.seed * 100003 + self.n_calls)

    @torch.no_grad()
    def classify(self, x: torch.Tensor, band=None, return_terms=False):
        """p(label | x) for each photograph: (B, L) in the order of self.labels."""
        self.model.eval()
        terms = self._terms(x, [self.tok[l] for l in self.labels])
        ll = edm.log_lik_from_terms(terms, self.sigmas.to(terms.device), band)
        post = edm.class_posterior(ll)
        return (post, terms) if return_terms else post

    @torch.no_grad()
    def recognize(self, x: torch.Tensor, band=None):
        """PMI of each photograph with the lab context (B,)."""
        self.model.eval()
        terms = self._terms(x, [LAB, NULL])
        ll = edm.log_lik_from_terms(terms, self.sigmas.to(terms.device), band)
        return ll[0] - ll[1]
