"""End-to-end Representation Diffusion Learner (RDM) for cognitive modeling.

Built directly on pretrained unconditional RCG (SimpleMLP over 256-d unsupervised MoCo-v3 ViT-B
representations of ImageNet photographs), following Wang et al. (2605.07078 & 2609.13047):
  - Developmental prior: pretrained unconditional RCG SimpleMLP (theta_0), trained label-free on ImageNet.
  - Per-concept adaptation (2605.07078): each learned category c (and the lab-context concept for recognition)
    gets a zero-initialized low-rank adapter Delta_theta_c (LoRA) + zero-init label embedding on the shared
    frozen base RDM. At trial 0, Delta_theta_c == 0 so p(z | c) == p_theta0(z) strictly (exact chance).
  - NO BandTokenModel, NO split coarse/fine tokens, NO hand-tuned per-band learning rates.
  - Learning: standard x0-prediction denoising loss ||z - D(z_t, t; theta_0 + Delta_theta_c)||^2 with L2
    prior anchor lambda ||Delta_theta_c||^2 toward the developmental prior theta_0.
    Native x0-loss naturally learns coarse (high-t prototype) structure before fine (low-t exemplar) detail!
  - Inference (pure diffusion classifier, Li et al. 2023; Kingma et al. 2021; 2609.13047 Eq. 10):
      log p(z | c) = -0.5 * sum_k w_k ||z - D_c(z_{t_k}, t_k)||^2   (exact -dSNR ELBO or uniform eps-MSE)
      classification: p(c | z) = softmax_c(prior_w * log pi_c + log p(z | c))
      recognition:    PMI(z; lab) = log p(z | lab) - log p_theta0(z)
  - Direct score-ascent mode extraction (zw_core.py) on any concept c's conditional score field at any trial!
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn


def _amp_dtype(device: torch.device):
    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    cap = torch.cuda.get_device_capability(device)
    return torch.float16 if cap[0] >= 7 else torch.float32


class ConceptAdapter(nn.Module):
    """Lightweight zero-initialized LoRA + embedding offset for ONE concept c on top of frozen base SimpleMLP.
    At init, forward(z_t, t) == base_mlp(z_t, t) identically.
    When rank == 0, ONLY the 256-d emb_offset is trainable (single shared frozen 56M denoiser; 256 scalars/class)."""

    def __init__(self, base_mlp: nn.Module, rank: int = 8):
        super().__init__()
        self.rank = int(rank)
        emb_dim = base_mlp.time_embed[-1].out_features  # 256
        self.emb_offset = nn.Parameter(torch.zeros(emb_dim))
        self.loras = nn.ModuleList()
        if self.rank > 0:
            for blk in base_mlp.res_blocks:
                for lin in (blk.in_layers[2], blk.out_layers[3]):
                    la = nn.Linear(lin.in_features, self.rank, bias=False)
                    lb = nn.Linear(self.rank, lin.out_features, bias=False)
                    nn.init.normal_(la.weight, std=0.02)
                    nn.init.zeros_(lb.weight)
                    self.loras.append(nn.ModuleList([la, lb]))

    def forward(self, base_mlp: nn.Module, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        from rdm.modules.diffusionmodules.util import timestep_embedding
        h = base_mlp.input_proj(z_t)
        t_emb = timestep_embedding(t, base_mlp.model_channels, repeat_only=False)
        emb = base_mlp.time_embed(t_emb) + self.emb_offset.unsqueeze(0)
        for i, blk in enumerate(base_mlp.res_blocks):
            x_in = blk.in_layers[1](blk.in_layers[0](h))
            if self.rank > 0:
                la_in, lb_in = self.loras[2 * i]
                la_out, lb_out = self.loras[2 * i + 1]
                u = blk.in_layers[2](x_in) + lb_in(la_in(x_in))
                u = u + blk.emb_layers(emb)
                u_mid = blk.out_layers[2](blk.out_layers[1](blk.out_layers[0](u)))
                u_out = blk.out_layers[3](u_mid) + lb_out(la_out(u_mid))
            else:
                u = blk.in_layers[2](x_in) + blk.emb_layers(emb)
                u_mid = blk.out_layers[2](blk.out_layers[1](blk.out_layers[0](u)))
                u_out = blk.out_layers[3](u_mid)
            h = h + u_out
        return base_mlp.out(h)

    def l2_norm_sq(self) -> torch.Tensor:
        return sum((p ** 2).sum() for p in self.parameters())


class EndToEndRDMLearner:
    """Trial-by-trial category learner using per-concept LoRA adaptation of a frozen pretrained RDM prior."""

    def __init__(
        self,
        base_mlp: nn.Module,
        alphas_cumprod: torch.Tensor,
        labels: list[str] | tuple[str, ...],
        device: torch.device,
        rank: int = 8,
        lr: float = 1e-3,
        k_steps: int = 1,
        n_noise: int = 32,
        prior_wd: float = 1e-3,
        optim: str = "sgd",
        t_min: int = 20,
        t_max: int = 900,
        t_eval: tuple[int, ...] = (50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 700, 800),
        readout: str = "eps",  # "eps" (standard Li et al. 2023 diffusion classifier) or "elbo" (exact -dSNR)
        n_eps: int = 4,
        elbo_scale: float = 1.0,
        use_prior: bool = False,
        attn_lr: float = 0.0,
        attn_wd: float = 1e-2,
        seed: int = 0,
    ):
        self.dev = device
        self.amp_dtype = _amp_dtype(device)
        self.base_mlp = base_mlp.eval().requires_grad_(False)
        self.ac = alphas_cumprod.to(device)
        self.labels = list(labels)
        self.k_steps = k_steps
        self.n_noise = n_noise
        self.prior_wd = prior_wd
        self.t_min, self.t_max = t_min, t_max
        self.t_eval = torch.tensor(t_eval, device=device, dtype=torch.long)
        self.readout = readout
        self.n_eps = n_eps
        self.elbo_scale = elbo_scale
        self.use_prior = use_prior
        self.counts = np.zeros(len(self.labels), dtype=np.float64)

        # Precompute exact ELBO / eps-MSE per-timestep weights on t_eval
        ab_e = self.ac[self.t_eval]
        snr_e = ab_e / (1.0 - ab_e)
        if readout == "eps":
            # Standard diffusion classifier (Li et al. 2023): -E_t[||eps - eps_hat||^2] = -E_t[SNR(t) ||x0 - x0_hat||^2]
            # Normalize by 1/(2*S) so logits are well-scaled across any grid size S
            self.t_weights = 0.5 * snr_e / len(self.t_eval)
        elif readout == "elbo":
            # Exact continuous-time ELBO: -0.5 * int (-dSNR) ||x0 - x0_hat||^2 dt (trapezoidal in SNR)
            # dSNR_k = 0.5 * (snr_{k-1} - snr_{k+1}) > 0 (since snr decreases with t)
            dsnr = torch.zeros_like(snr_e)
            dsnr[0] = snr_e[0] - snr_e[1]
            dsnr[-1] = snr_e[-2] - snr_e[-1]
            dsnr[1:-1] = 0.5 * (snr_e[:-2] - snr_e[2:])
            self.t_weights = 0.5 * dsnr.clamp(min=0.0)
        elif readout == "x0":
            # Native x0-space denoising score (matching RCG's exact training objective, equal weight across t)
            self.t_weights = torch.full_like(snr_e, 0.5 / len(self.t_eval))
        elif readout == "x0_norm":
            # Normalized x0-space: weight by 1 / (1 - ab_t) = inverse noise variance (matches Tweedie precision)
            self.t_weights = 0.5 / (1.0 - ab_e) / len(self.t_eval)
        else:
            raise ValueError(readout)

        # Per-concept adapters (one per category + one for lab context) — independent optimizers so
        # updating concept A never touches concept B's optimizer moments or weights!
        self.adapters = {lab: ConceptAdapter(base_mlp, rank=rank).to(device) for lab in self.labels}
        self.lab_adapter = ConceptAdapter(base_mlp, rank=rank).to(device)
        mk_opt = (lambda ps: torch.optim.SGD(ps, lr=lr)) if optim == "sgd" else (lambda ps: torch.optim.Adam(ps, lr=lr))
        self.opts = {lab: mk_opt(list(ad.parameters())) for lab, ad in self.adapters.items()}
        self.lab_opt = mk_opt(list(self.lab_adapter.parameters()))

        # Optional Nosofsky/ALCOVE diagonal dimensional attention a = D * softmax(phi) (default inactive: attn_lr=0)
        self.attn_lr = float(attn_lr)
        self.attn_wd = float(attn_wd)
        dim = base_mlp.in_channels if hasattr(base_mlp, "in_channels") else 256
        self.attn_logits = nn.Parameter(torch.zeros(dim, device=device)) if self.attn_lr > 0 else None
        self.attn_opt = torch.optim.Adam([self.attn_logits], lr=self.attn_lr) if self.attn_lr > 0 else None

        self.g = torch.Generator(device=device).manual_seed(seed)
        self.seed = seed
        self.n_calls = 0

    def _attn_weights(self) -> torch.Tensor | None:
        if self.attn_logits is None:
            return None
        D = self.attn_logits.numel()
        return D * torch.softmax(self.attn_logits, dim=0)

    def _step_attention(self, z: torch.Tensor, label: str):
        """1 trial-by-trial ALCOVE-style attention update minimizing classification CE over per-dim denoising error."""
        if self.attn_logits is None or self.counts.sum() < len(self.labels):
            return
        yi = self.labels.index(label)
        ts = self.t_eval
        S = len(ts)
        ab = self.ac[ts].view(S, 1)
        eps = torch.randn((S, z.numel()), device=self.dev, generator=self.g)
        zt = ab.sqrt() * z.unsqueeze(0) + (1.0 - ab).sqrt() * eps
        flat_z = z.unsqueeze(0).expand(S, -1)
        # Compute per-dim weighted squared error (C, D) with adapters frozen (no grad through adapters)
        dim_errs = []
        with torch.no_grad():
            for lab in self.labels:
                with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype != torch.float32):
                    z0_hat = self.adapters[lab](self.base_mlp, zt, ts).float()
                e_sd = ((z0_hat - flat_z) ** 2) * self.t_weights.unsqueeze(1)  # (S, D)
                dim_errs.append(e_sd.sum(0))  # (D,)
        dim_errs_t = torch.stack(dim_errs, dim=0)  # (C, D)
        a = self._attn_weights()  # (D,)
        logits = -(dim_errs_t * a.unsqueeze(0)).sum(1) * self.elbo_scale  # (C,)
        loss = nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([yi], device=self.dev))
        if self.attn_wd > 0:
            loss = loss + self.attn_wd * (self.attn_logits ** 2).mean()
        self.attn_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.attn_opt.step()

    def _step_adapter(self, adapter: ConceptAdapter, opt: torch.optim.Optimizer, z: torch.Tensor):
        z_b = z.unsqueeze(0).expand(self.n_noise, -1)
        a = self._attn_weights().detach().unsqueeze(0) if self.attn_logits is not None else None
        for _ in range(self.k_steps):
            t = torch.randint(self.t_min, self.t_max, (self.n_noise,), device=self.dev, generator=self.g)
            ab = self.ac[t].unsqueeze(1)
            eps = torch.randn(z_b.shape, device=self.dev, generator=self.g)
            z_t = ab.sqrt() * z_b + (1.0 - ab).sqrt() * eps
            with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype != torch.float32):
                z0_hat = adapter(self.base_mlp, z_t, t)
                sq = (z0_hat - z_b) ** 2
                # Standard native RCG x0-prediction denoising loss (optionally attention-weighted)
                loss = (sq * a).mean() if a is not None else sq.mean()
                if self.prior_wd > 0:
                    loss = loss + self.prior_wd * adapter.l2_norm_sq()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    def study(self, z: torch.Tensor, label: str | None, lab_context: bool = True):
        if z.dim() == 2:
            z = z[0]
        z = z.to(self.dev, dtype=torch.float32)
        if label is None:
            p = self.classify(z.unsqueeze(0))[0]
            rng = np.random.default_rng(self.seed * 10007 + self.n_calls)
            label = self.labels[int(rng.choice(len(p), p=p / p.sum()))]
        if self.attn_logits is not None:
            self._step_attention(z, label)
        self.counts[self.labels.index(label)] += 1.0
        self._step_adapter(self.adapters[label], self.opts[label], z)
        if lab_context:
            self._step_adapter(self.lab_adapter, self.lab_opt, z)

    @torch.no_grad()
    def _scores(self, Z: torch.Tensor, adapters: list[ConceptAdapter | None],
                t_band: tuple[int, int] | None = None, n_eps: int | None = None) -> torch.Tensor:
        """Shared-noise relative log-likelihood for each adapter (None = frozen developmental prior theta_0).
        Returns (len(adapters), B)."""
        self.n_calls += 1
        g = torch.Generator(device=self.dev).manual_seed(self.seed * 100003 + self.n_calls)
        Z = Z.to(self.dev, dtype=torch.float32)
        if Z.dim() == 1:
            Z = Z.unsqueeze(0)
        mask = torch.ones(len(self.t_eval), dtype=torch.bool, device=self.dev)
        if t_band is not None:
            mask = (self.t_eval >= t_band[0]) & (self.t_eval <= t_band[1])
        ts = self.t_eval[mask]
        ws = self.t_weights[mask]
        # Keep band magnitude comparable when restricting to a sub-band
        if t_band is not None:
            ws = ws * (len(self.t_eval) / max(1, len(ts)))
        B, S = Z.shape[0], len(ts)
        ab = self.ac[ts].view(1, S, 1)
        ne = self.n_eps if n_eps is None else n_eps
        scores = torch.zeros(len(adapters), B, device=self.dev)
        for _ in range(ne):
            eps = torch.randn((B, S, Z.shape[1]), device=self.dev, generator=g)
            zt = ab.sqrt() * Z.unsqueeze(1) + (1.0 - ab).sqrt() * eps
            flat_zt = zt.reshape(B * S, -1)
            flat_t = ts.repeat(B)
            flat_z = Z.unsqueeze(1).expand(B, S, -1).reshape(B * S, -1)
            for li, ad in enumerate(adapters):
                with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype != torch.float32):
                    if ad is None:
                        ctx = torch.zeros(B * S, 1, 512, device=self.dev)
                        z0_hat = self.base_mlp(flat_zt[:, :, None, None], flat_t, context=ctx).squeeze(-1).squeeze(-1).float()
                    else:
                        z0_hat = ad(self.base_mlp, flat_zt, flat_t).float()
                sq = (z0_hat - flat_z) ** 2
                if self.attn_logits is not None:
                    sq = sq * self._attn_weights().unsqueeze(0)
                err = sq.sum(1).reshape(B, S)  # (B, S)
                scores[li] -= (err * ws.unsqueeze(0)).sum(1)
        return (scores / ne) * self.elbo_scale

    @torch.no_grad()
    def loglik(self, Z: torch.Tensor, t_band: tuple[int, int] | None = None, n_eps: int | None = None) -> torch.Tensor:
        return self._scores(Z, [self.adapters[l] for l in self.labels], t_band=t_band, n_eps=n_eps)

    @torch.no_grad()
    def classify(self, Z: torch.Tensor, t_band: tuple[int, int] | None = None, n_eps: int | None = None) -> np.ndarray:
        ll = self.loglik(Z, t_band=t_band, n_eps=n_eps)
        logits = ll.T
        if self.use_prior and self.counts.sum() > 0:
            pi = (self.counts + 1.0) / (self.counts.sum() + len(self.labels))
            logits = logits + torch.tensor(np.log(pi), device=self.dev, dtype=logits.dtype)
        return torch.softmax(logits, dim=-1).cpu().numpy()

    @torch.no_grad()
    def recognize(self, Z: torch.Tensor, t_band: tuple[int, int] | None = None, n_eps: int | None = None) -> np.ndarray:
        sc = self._scores(Z, [self.lab_adapter, None], t_band=t_band, n_eps=n_eps)
        return (sc[0] - sc[1]).cpu().numpy()

    def eps_adapter(self, label: str | None = None):
        """Return dccg-compatible epsilon-predictor wrapper for Zekun's mode-finding (zw_core.py)."""
        ad = None if label is None else self.adapters[label]
        base = self.base_mlp
        ac = self.ac

        class _EpsWrap(nn.Module):
            def __init__(self):
                super().__init__()
                self.scheduler = SimpleNamespace(alphas_cumprod=ac)

            def forward(self, x_t, t):
                t = t.reshape(-1).to(x_t.device)
                if t.numel() == 1:
                    t = t.expand(x_t.shape[0])
                ab = ac.to(x_t.device)[t].view(-1, 1, 1, 1)
                flat = x_t.reshape(x_t.shape[0], -1)
                if ad is None:
                    ctx = torch.zeros(flat.shape[0], 1, 512, device=x_t.device)
                    x0 = base(x_t, t, context=ctx).float().reshape(x_t.shape)
                else:
                    x0 = ad(base, flat, t).float().reshape(x_t.shape)
                return SimpleNamespace(sample=(x_t - torch.sqrt(ab) * x0) / torch.sqrt(1 - ab))

        return _EpsWrap()


class DirectFTRDMLearner:
    """Zero-added-parameter End-to-End RDM learner:
    Each category c (and optional lab context for recognition) starts as an exact copy of the
    pretrained unconditional developmental prior theta_0, fine-tuned trial-by-trial on native
    x0-prediction denoising loss + L2 prior anchor lambda ||theta_c - theta_0||^2.
    Supports exact -dSNR ELBO / eps / x0 density readout, recognition PMI, and score-ascent modes."""

    def __init__(
        self,
        base_mlp: nn.Module,
        alphas_cumprod: torch.Tensor,
        labels: list[str] | tuple[str, ...],
        device: torch.device,
        lr: float = 1e-4,
        k_steps: int = 1,
        n_noise: int = 32,
        prior_wd: float = 1e-4,
        t_min: int = 50,
        t_max: int = 900,
        t_eval: tuple[int, ...] = (100, 200, 300, 400, 500, 600, 700, 800),
        readout: str = "elbo",
        n_eps: int = 3,
        elbo_scale: float = 1.0,
        use_prior: bool = False,
        with_lab: bool = True,
        seed: int = 0,
    ):
        import copy
        self.dev = device
        self.amp_dtype = _amp_dtype(device)
        self.base_mlp = base_mlp.eval().requires_grad_(False)
        self.ac = alphas_cumprod.to(device)
        self.labels = list(labels)
        self.k_steps = k_steps
        self.n_noise = n_noise
        self.prior_wd = prior_wd
        self.t_min, self.t_max = t_min, t_max
        self.t_eval = torch.tensor(t_eval, device=device, dtype=torch.long)
        self.readout = readout
        self.n_eps = n_eps
        self.elbo_scale = elbo_scale
        self.use_prior = use_prior
        self.counts = np.zeros(len(self.labels), dtype=np.float64)

        ab_e = self.ac[self.t_eval]
        snr_e = ab_e / (1.0 - ab_e)
        if readout == "eps":
            self.t_weights = 0.5 * snr_e / len(self.t_eval)
        elif readout == "elbo":
            dsnr = torch.zeros_like(snr_e)
            dsnr[0] = snr_e[0] - snr_e[1]
            dsnr[-1] = snr_e[-2] - snr_e[-1]
            dsnr[1:-1] = 0.5 * (snr_e[:-2] - snr_e[2:])
            self.t_weights = 0.5 * dsnr.clamp(min=0.0)
        elif readout == "x0":
            self.t_weights = torch.full_like(snr_e, 0.5 / len(self.t_eval))
        elif readout == "x0_norm":
            self.t_weights = 0.5 / (1.0 - ab_e) / len(self.t_eval)
        else:
            raise ValueError(readout)

        self.init_params = [p.detach().clone().to(device) for p in base_mlp.parameters()]
        self.models = {l: copy.deepcopy(base_mlp).to(device).train().requires_grad_(True) for l in self.labels}
        self.opts = {l: torch.optim.Adam(m.parameters(), lr=lr) for l, m in self.models.items()}
        self.lab_model = copy.deepcopy(base_mlp).to(device).train().requires_grad_(True) if with_lab else None
        self.lab_opt = torch.optim.Adam(self.lab_model.parameters(), lr=lr) if with_lab else None
        self.g = torch.Generator(device=device).manual_seed(seed)
        self.seed = seed
        self.n_calls = 0

    def _step_model(self, model: nn.Module, opt: torch.optim.Optimizer, z: torch.Tensor):
        z_b = z.unsqueeze(0).expand(self.n_noise, -1)
        ctx = torch.zeros(self.n_noise, 1, 512, device=self.dev)
        for _ in range(self.k_steps):
            t = torch.randint(self.t_min, self.t_max, (self.n_noise,), device=self.dev, generator=self.g)
            ab = self.ac[t].unsqueeze(1)
            eps = torch.randn(z_b.shape, device=self.dev, generator=self.g)
            zt = ab.sqrt() * z_b + (1.0 - ab).sqrt() * eps
            with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype != torch.float32):
                z0_hat = model(zt[:, :, None, None], t, context=ctx).squeeze(-1).squeeze(-1)
                loss = ((z0_hat - z_b) ** 2).mean()
                if self.prior_wd > 0:
                    loss = loss + self.prior_wd * sum(((p - p0) ** 2).sum() for p, p0 in zip(model.parameters(), self.init_params))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    def study(self, z: torch.Tensor, label: str | None, lab_context: bool = True):
        if z.dim() == 2:
            z = z[0]
        z = z.to(self.dev, dtype=torch.float32)
        if label is None:
            p = self.classify(z.unsqueeze(0))[0]
            rng = np.random.default_rng(self.seed * 10007 + self.n_calls)
            label = self.labels[int(rng.choice(len(p), p=p / p.sum()))]
        self.counts[self.labels.index(label)] += 1.0
        self._step_model(self.models[label], self.opts[label], z)
        if lab_context and self.lab_model is not None:
            self._step_model(self.lab_model, self.lab_opt, z)

    @torch.no_grad()
    def _scores(self, Z: torch.Tensor, models: list[nn.Module],
                t_band: tuple[int, int] | None = None, n_eps: int | None = None) -> torch.Tensor:
        self.n_calls += 1
        g = torch.Generator(device=self.dev).manual_seed(self.seed * 100003 + self.n_calls)
        Z = Z.to(self.dev, dtype=torch.float32)
        if Z.dim() == 1:
            Z = Z.unsqueeze(0)
        mask = torch.ones(len(self.t_eval), dtype=torch.bool, device=self.dev)
        if t_band is not None:
            mask = (self.t_eval >= t_band[0]) & (self.t_eval <= t_band[1])
        ts = self.t_eval[mask]
        ws = self.t_weights[mask]
        if t_band is not None:
            ws = ws * (len(self.t_eval) / max(1, len(ts)))
        B, S = Z.shape[0], len(ts)
        ab = self.ac[ts].view(1, S, 1)
        ne = self.n_eps if n_eps is None else n_eps
        scores = torch.zeros(len(models), B, device=self.dev)
        ctx = torch.zeros(B * S, 1, 512, device=self.dev)
        for _ in range(ne):
            eps = torch.randn((B, S, Z.shape[1]), device=self.dev, generator=g)
            zt = ab.sqrt() * Z.unsqueeze(1) + (1.0 - ab).sqrt() * eps
            flat_zt = zt.reshape(B * S, -1)
            flat_t = ts.repeat(B)
            flat_z = Z.unsqueeze(1).expand(B, S, -1).reshape(B * S, -1)
            for li, m in enumerate(models):
                with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype != torch.float32):
                    z0_hat = m(flat_zt[:, :, None, None], flat_t, context=ctx).squeeze(-1).squeeze(-1).float()
                err = ((z0_hat - flat_z) ** 2).sum(1).reshape(B, S)
                scores[li] -= (err * ws.unsqueeze(0)).sum(1)
        return (scores / ne) * self.elbo_scale

    @torch.no_grad()
    def loglik(self, Z: torch.Tensor, t_band: tuple[int, int] | None = None, n_eps: int | None = None) -> torch.Tensor:
        return self._scores(Z, [self.models[l] for l in self.labels], t_band=t_band, n_eps=n_eps)

    @torch.no_grad()
    def classify(self, Z: torch.Tensor, t_band: tuple[int, int] | None = None, n_eps: int | None = None) -> np.ndarray:
        ll = self.loglik(Z, t_band=t_band, n_eps=n_eps)
        logits = ll.T
        if self.use_prior and self.counts.sum() > 0:
            pi = (self.counts + 1.0) / (self.counts.sum() + len(self.labels))
            logits = logits + torch.tensor(np.log(pi), device=self.dev, dtype=logits.dtype)
        return torch.softmax(logits, dim=-1).cpu().numpy()

    @torch.no_grad()
    def recognize(self, Z: torch.Tensor, t_band: tuple[int, int] | None = None, n_eps: int | None = None) -> np.ndarray:
        assert self.lab_model is not None, "with_lab=True required for recognize()"
        sc = self._scores(Z, [self.lab_model, self.base_mlp], t_band=t_band, n_eps=n_eps)
        return (sc[0] - sc[1]).cpu().numpy()

    def eps_adapter(self, label: str | None = None):
        m = self.base_mlp if label is None else self.models[label]
        ac = self.ac

        class _EpsWrap(nn.Module):
            def __init__(self):
                super().__init__()
                self.scheduler = SimpleNamespace(alphas_cumprod=ac)

            def forward(self, x_t, t):
                t = t.reshape(-1).to(x_t.device)
                if t.numel() == 1:
                    t = t.expand(x_t.shape[0])
                ab = ac.to(x_t.device)[t].view(-1, 1, 1, 1)
                ctx = torch.zeros(x_t.shape[0], 1, 512, device=x_t.device)
                x0 = m(x_t, t, context=ctx).float().reshape(x_t.shape)
                return SimpleNamespace(sample=(x_t - torch.sqrt(ab) * x0) / torch.sqrt(1 - ab))

        return _EpsWrap()
