"""Pure-Generative Tweedie Diffusion Learner with I-MMSE Selective Dimension Attention.

Implements the exact same mathematical model as ConditionalRDMLearner (separate zero-initialized
per-category adapters + null lab context on a frozen random residual backbone, trained by 100% pure
generative Tweedie inverse-variance-weighted denoising, beta=0, zero cross-entropy), generalized to
arbitrary stimulus dimension D (D=3..256).

Key theoretical mechanism (I-MMSE Attention; Guo, Shamai, & Verdu, 2005):
    I(Z_j; C) = 0.5 * integral [ MMSE_j(Z_j | Z_t) - MMSE_j(Z_j | Z_t, C) ] d snr(t).
Purely from the per-dimension denoising gap between the unconditional null denoiser and the
class-conditional denoiser (zero discriminative loss or cross-entropy gradient), the learner tracks
an exponential moving average of each dimension's category mutual information I_hat_j and derives
scale-invariant selective attention weights w_j (mean(w) == 1, w_j == 1 at Trial 0):
    w_j = D * softmax(eta * relu(I_hat_j) / max(mean(relu(I_hat)), floor))_j.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn


def make_ddpm_alphas_cumprod(n_steps: int = 1000, b_start: float = 0.0015, b_end: float = 0.0195) -> torch.Tensor:
    """Exact scaled-linear schedule matching RDM (Li et al., 2024)."""
    betas = torch.linspace(b_start ** 0.5, b_end ** 0.5, n_steps, dtype=torch.float64) ** 2
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0).to(torch.float32)


def sinusoidal_time_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1))
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class _ResBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.act1 = nn.SiLU()
        self.fc1 = nn.Linear(width, width)
        self.emb_proj = nn.Sequential(nn.SiLU(), nn.Linear(width, width))
        self.norm2 = nn.LayerNorm(width)
        self.act2 = nn.SiLU()
        self.fc2 = nn.Linear(width, width)


class SmallDiffusionBackbone(nn.Module):
    """Frozen random residual MLP backbone (exact scaled-down counterpart of RDM SimpleMLP)."""

    def __init__(self, in_dim: int, width: int = 128, depth: int = 3, seed: int = 0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.width = int(width)
        self.depth = int(depth)
        cpu_state = torch.random.get_rng_state()
        torch.manual_seed(int(seed))
        self.input_proj = nn.Linear(self.in_dim, self.width)
        self.time_embed = nn.Sequential(
            nn.Linear(self.width, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
        )
        self.res_blocks = nn.ModuleList([_ResBlock(self.width) for _ in range(self.depth)])
        self.out_norm = nn.LayerNorm(self.width)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(self.width, self.in_dim)
        torch.random.set_rng_state(cpu_state)

    def forward_base(self, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(z_t)
        te = self.time_embed(sinusoidal_time_emb(t, self.width))
        for blk in self.res_blocks:
            u = blk.fc1(blk.act1(blk.norm1(h))) + blk.emb_proj(te)
            h = h + blk.fc2(blk.act2(blk.norm2(u)))
        return self.out_proj(self.out_act(self.out_norm(h)))


class SeparateSmallAdapter(nn.Module):
    """Per-category zero-initialized LoRAs + (t, c) tokens + output residual adapter."""

    def __init__(self, backbone: SmallDiffusionBackbone, n_classes: int, rank: int = 8):
        super().__init__()
        self.n_classes = int(n_classes)
        self.null_idx = self.n_classes
        self.rank = int(rank)
        w = backbone.width
        d = backbone.in_dim
        # Strictly zero-initialized so Trial 0 is exact chance & zero familiarity
        self.cond_emb = nn.Parameter(torch.zeros(self.n_classes + 1, w))
        self.cond_mod = nn.Parameter(torch.zeros(self.n_classes + 1, w))
        self.out_delta_a = nn.Parameter(torch.randn(self.n_classes + 1, w, self.rank) * 0.02)
        self.out_delta_b = nn.Parameter(torch.zeros(self.n_classes + 1, self.rank, d))
        self.out_bias = nn.Parameter(torch.zeros(self.n_classes + 1, d))
        # Per-block LoRAs vectorized across all C+1 classes: (C+1, depth, 2, w, r) and (C+1, depth, 2, r, w)
        self.lora_a = nn.Parameter(torch.randn(self.n_classes + 1, backbone.depth, 2, w, self.rank) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(self.n_classes + 1, backbone.depth, 2, self.rank, w))

    def forward_all_classes(
        self, backbone: SmallDiffusionBackbone, z_t: torch.Tensor, t: torch.Tensor, cond_indices: list[int]
    ) -> torch.Tensor:
        """Vectorized forward pass over K classes simultaneously.
        z_t: (N, D), t: (N,), cond_indices: len K -> returns (K, N, D).
        """
        idx = torch.tensor(cond_indices, device=z_t.device, dtype=torch.long)
        K = len(cond_indices)
        h0 = backbone.input_proj(z_t)  # (N, W)
        te = backbone.time_embed(sinusoidal_time_emb(t, backbone.width))  # (N, W)
        # Expand to (K, N, W)
        h = h0.unsqueeze(0).expand(K, -1, -1)
        emb = te.unsqueeze(0) * (1.0 + self.cond_mod[idx].unsqueeze(1)) + self.cond_emb[idx].unsqueeze(1)
        la_all = self.lora_a[idx]  # (K, depth, 2, W, R)
        lb_all = self.lora_b[idx]  # (K, depth, 2, R, W)

        for bi, blk in enumerate(backbone.res_blocks):
            x_in = blk.act1(blk.norm1(h))  # (K, N, W)
            u = blk.fc1(x_in) + torch.einsum("knw,kwr,kru->knu", x_in, la_all[:, bi, 0], lb_all[:, bi, 0])
            u = u + blk.emb_proj(emb)
            u_mid = blk.act2(blk.norm2(u))
            u_out = blk.fc2(u_mid) + torch.einsum("knw,kwr,kru->knu", u_mid, la_all[:, bi, 1], lb_all[:, bi, 1])
            h = h + u_out
        h_fin = backbone.out_act(backbone.out_norm(h))
        out = backbone.out_proj(h_fin)
        out = out + torch.einsum("knw,kwr,krd->knd", h_fin, self.out_delta_a[idx], self.out_delta_b[idx])
        out = out + self.out_bias[idx].unsqueeze(1)
        return out

    def l2_norm_sq(self) -> torch.Tensor:
        return sum((p ** 2).sum() for p in self.parameters())


class PureGenDiffusionLearner:
    """Arbitrary-D Pure-Generative Tweedie Diffusion Learner with optional I-MMSE Attention.

    Supports:
      - Pure generative training (alpha_diff=1.0, beta_post=0.0)
      - Optional CE-Only ablation (alpha_diff=0.0, beta_post=1.0)
      - Optional I-MMSE per-dimension selective attention (immse_eta > 0, 100% pure generative!)
      - Unsupervised soft-EM (label=None) with first-C slot seeding
      - Per-t scale-space evaluation & Posner-Keele trace diffusion (evaluating at coarse t)
      - Familiarity / recognition PMI(z) = s_theta(z, null) - s_{theta_init}(z)
      - Score-ascent mode discovery at any noise level t
    """

    def __init__(
        self,
        labels: list[str] | tuple[str, ...],
        dim: int,
        device: torch.device | str = "cuda",
        width: int = 128,
        depth: int = 3,
        rank: int = 8,
        lr: float = 3e-3,
        cond_lr_mult: float = 2.0,
        k_steps: int = 2,
        n_noise: int = 16,
        prior_wd: float = 1e-4,
        alpha_diff: float = 1.0,
        alpha_null: float = 0.5,
        beta_post: float = 0.0,
        post_temp: float = 1.0,
        score_scale: float | None = None,
        immse_eta: float = 0.0,
        immse_ema: float = 0.08,
        immse_floor: float = 0.08,
        immse_train_weight: bool = False,
        immse_t_gate: str = "none",
        t_min: int = 50,
        t_max: int = 900,
        t_eval: tuple[int, ...] = (100, 200, 300, 400, 500, 600, 700, 800),
        n_eps: int = 4,
        use_prior: bool = True,
        em_temp: float = 1.0,
        seed: int = 0,
    ):
        self.dev = torch.device(device)
        self.labels = list(labels)
        self.n_cls = len(self.labels)
        self.dim = int(dim)
        self.k_steps = int(k_steps)
        self.n_noise = int(n_noise)
        self.prior_wd = float(prior_wd)
        self.alpha_diff = float(alpha_diff)
        self.alpha_null = float(alpha_null)
        self.beta_post = float(beta_post)
        self.post_temp = float(post_temp)
        # Scale ELBO linearly with D (exact Gaussian log-density scaling)
        self.score_scale = float(self.dim if score_scale is None else score_scale)
        self.immse_eta = float(immse_eta)
        self.immse_ema = float(immse_ema)
        self.immse_floor = float(immse_floor)
        self.immse_train_weight = bool(immse_train_weight)
        self.immse_t_gate = str(immse_t_gate)
        self.t_min, self.t_max = int(t_min), int(t_max)
        self.t_eval = torch.tensor(t_eval, device=self.dev, dtype=torch.long)
        self.n_eps = int(n_eps)
        self.use_prior = bool(use_prior)
        self.em_temp = float(em_temp)
        self.seed = int(seed)

        self.ac = make_ddpm_alphas_cumprod().to(self.dev)
        ab_e = self.ac[self.t_eval]
        self.t_weights = (0.5 * self.score_scale) / (1.0 - ab_e) / len(self.t_eval)

        self.backbone = SmallDiffusionBackbone(self.dim, width=width, depth=depth, seed=seed * 997 + 13).to(self.dev)
        self.backbone.eval().requires_grad_(False)
        self.adapter = SeparateSmallAdapter(self.backbone, n_classes=self.n_cls, rank=rank).to(self.dev)

        cond_p = [self.adapter.cond_emb, self.adapter.cond_mod]
        lora_p = [self.adapter.lora_a, self.adapter.lora_b, self.adapter.out_delta_a, self.adapter.out_delta_b, self.adapter.out_bias]
        self.opt = torch.optim.Adam([
            {"params": cond_p, "lr": lr * cond_lr_mult},
            {"params": lora_p, "lr": lr},
        ])

        self.g = torch.Generator(device=self.dev).manual_seed(seed)
        self.counts = np.zeros(self.n_cls, dtype=np.float64)
        self.n_unsup = 0
        self.n_study = 0
        # I-MMSE running per-dimension mutual information estimate (strictly 0 at Trial 0)
        self.immse_mi = torch.zeros(self.dim, device=self.dev, dtype=torch.float32)

    def attention_weights(self, ab_t: torch.Tensor | None = None) -> torch.Tensor:
        """Return (D,) or (T, D) positive I-MMSE attention weights with mean == 1.0 (uniform at Trial 0)."""
        if self.immse_eta <= 0.0:
            if ab_t is None:
                return torch.ones(self.dim, device=self.dev, dtype=torch.float32)
            return torch.ones(len(ab_t), self.dim, device=self.dev, dtype=torch.float32)
        pos = torch.clamp(self.immse_mi, min=0.0)
        scale = torch.clamp(pos.mean(), min=self.immse_floor)
        norm_mi = pos / scale
        if ab_t is None or self.immse_t_gate == "none":
            w = self.dim * torch.softmax(self.immse_eta * norm_mi, dim=0)
            return w if ab_t is None else w.unsqueeze(0).expand(len(ab_t), -1)
        if self.immse_t_gate == "noise":
            gate = (1.0 - ab_t).unsqueeze(1)
        elif self.immse_t_gate == "noise2":
            gate = ((1.0 - ab_t) ** 2).unsqueeze(1)
        else:
            raise ValueError(f"Unknown immse_t_gate={self.immse_t_gate}")
        return self.dim * torch.softmax(self.immse_eta * gate * norm_mi.unsqueeze(0), dim=1)

    def _update_immse(self, sq_per_dim: torch.Tensor, inv_v: torch.Tensor, class_idx_in_cond: int | torch.Tensor, null_idx_in_cond: int):
        """Update pure-generative I-MMSE EMA from per-dimension Tweedie error gap e_null - e_class.
        sq_per_dim: (K, N, D), inv_v: (N, 1).
        """
        if self.immse_eta <= 0.0:
            return
        with torch.no_grad():
            # Per-dimension Tweedie-weighted MSE: (K, D)
            e_kd = (sq_per_dim * inv_v.unsqueeze(0)).mean(dim=1)
            e_null = e_kd[null_idx_in_cond]  # (D,)
            if isinstance(class_idx_in_cond, int):
                e_cls = e_kd[class_idx_in_cond]
            else:
                # Soft-EM responsibility weighted class error
                e_cls = (class_idx_in_cond.unsqueeze(1) * e_kd[:self.n_cls]).sum(dim=0)
            delta = e_null - e_cls  # (D,)
            self.immse_mi.mul_(1.0 - self.immse_ema).add_(delta, alpha=self.immse_ema)

    def study(self, z: np.ndarray | torch.Tensor, label: str | None, lab_context: bool = True):
        if isinstance(z, np.ndarray):
            z_t0 = torch.as_tensor(z, device=self.dev, dtype=torch.float32).reshape(-1)
        else:
            z_t0 = z.to(self.dev, dtype=torch.float32).reshape(-1)

        if label is None:
            if self.n_unsup < self.n_cls:
                q = torch.zeros(self.n_cls, device=self.dev)
                q[self.n_unsup] = 1.0
            else:
                ll = self.loglik(z_t0.unsqueeze(0))[:, 0]
                q = torch.softmax(ll * self.em_temp, dim=0).detach()
            self.n_unsup += 1
            self.counts += q.cpu().numpy()
            use_null = lab_context and (self.alpha_null > 0)
            conds = list(range(self.n_cls)) + ([self.adapter.null_idx] if use_null else [])
            z_b = z_t0.unsqueeze(0).expand(self.n_noise, -1)
            for _ in range(self.k_steps):
                t = torch.randint(self.t_min, self.t_max + 1, (self.n_noise,), generator=self.g, device=self.dev)
                eps = torch.randn(z_b.shape, generator=self.g, device=self.dev)
                ab = self.ac[t].unsqueeze(1)
                z_noisy = ab.sqrt() * z_b + (1.0 - ab).sqrt() * eps
                inv_v = 1.0 / (1.0 - ab)
                z0_hat = self.adapter.forward_all_classes(self.backbone, z_noisy, t, conds)
                sq = (z0_hat - z_b.unsqueeze(0)) ** 2  # (K, N, D)
                # Note: I(Z_j; C) requires category labels C, so unsupervised EM keeps isotropic weights (w_j = 1).
                losses = (sq * inv_v.unsqueeze(0)).mean(dim=(1, 2))
                loss = self.alpha_diff * (q * losses[:self.n_cls]).sum()
                if use_null and self.alpha_null > 0:
                    loss = loss + self.alpha_null * losses[-1]
                if self.prior_wd > 0:
                    loss = loss + self.prior_wd * self.adapter.l2_norm_sq()
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), 1.0)
                self.opt.step()
            self.n_study += 1
            return

        yi = self.labels.index(label)
        self.counts[yi] += 1.0
        z_b = z_t0.unsqueeze(0).expand(self.n_noise, -1)
        use_null = (lab_context and self.alpha_null > 0) or (self.immse_eta > 0)
        if self.beta_post > 0:
            conds = list(range(self.n_cls)) + ([self.adapter.null_idx] if use_null else [])
            yi_pos = yi
        else:
            conds = [yi] + ([self.adapter.null_idx] if use_null else [])
            yi_pos = 0
        null_pos = len(conds) - 1 if use_null else -1

        for _ in range(self.k_steps):
            t = torch.randint(self.t_min, self.t_max + 1, (self.n_noise,), generator=self.g, device=self.dev)
            eps = torch.randn(z_b.shape, generator=self.g, device=self.dev)
            ab = self.ac[t].unsqueeze(1)
            z_noisy = ab.sqrt() * z_b + (1.0 - ab).sqrt() * eps
            inv_v = 1.0 / (1.0 - ab)
            z0_hat = self.adapter.forward_all_classes(self.backbone, z_noisy, t, conds)
            sq = (z0_hat - z_b.unsqueeze(0)) ** 2  # (K, N, D)

            if use_null:
                self._update_immse(sq, inv_v, yi_pos, null_pos)

            w_dim = self.attention_weights() if self.immse_train_weight else None
            if w_dim is not None:
                losses = (sq * inv_v.unsqueeze(0) * w_dim.view(1, 1, -1)).mean(dim=(1, 2))
            else:
                losses = (sq * inv_v.unsqueeze(0)).mean(dim=(1, 2))

            loss = torch.zeros((), device=self.dev)
            if self.alpha_diff > 0:
                loss = loss + self.alpha_diff * losses[yi_pos]
            if use_null:
                eff_null = self.alpha_null if self.alpha_null > 0 else 0.5
                loss = loss + eff_null * losses[null_pos]
            if self.beta_post > 0:
                w_sc = self.attention_weights().view(1, 1, -1)
                scores = -0.5 * self.score_scale * ((sq[:self.n_cls] * w_sc).mean(dim=2) * inv_v.squeeze(1).unsqueeze(0)).mean(dim=1)
                logits = scores * self.post_temp
                if self.use_prior and self.counts.sum() > 0:
                    pi = (self.counts + 1.0) / (self.counts.sum() + self.n_cls)
                    logits = logits + torch.tensor(np.log(pi), device=self.dev, dtype=torch.float32)
                loss = loss + self.beta_post * nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([yi], device=self.dev))
            if self.prior_wd > 0:
                loss = loss + self.prior_wd * self.adapter.l2_norm_sq()
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), 1.0)
            self.opt.step()
        self.n_study += 1

    @torch.no_grad()
    def loglik(
        self,
        Z: np.ndarray | torch.Tensor,
        t_eval_override: list[int] | tuple[int, ...] | None = None,
        n_eps_override: int | None = None,
        use_attention: bool = True,
        eval_seed: int = 12345,
    ) -> torch.Tensor:
        """Exact shared-noise conditional Tweedie log-likelihood scores (C, B)."""
        if isinstance(Z, np.ndarray):
            Z_t = torch.as_tensor(Z, device=self.dev, dtype=torch.float32)
        else:
            Z_t = Z.to(self.dev, dtype=torch.float32)
        if Z_t.dim() == 1:
            Z_t = Z_t.unsqueeze(0)
        B, D = Z_t.shape
        t_vec = self.t_eval if t_eval_override is None else torch.tensor(t_eval_override, device=self.dev, dtype=torch.long)
        n_ep = self.n_eps if n_eps_override is None else int(n_eps_override)
        T = len(t_vec)
        ab = self.ac[t_vec]
        tw = (0.5 * self.score_scale) / (1.0 - ab) / T  # (T,)
        if use_attention:
            w_dim = self.attention_weights(ab).view(1, 1, T, 1, D)
        else:
            w_dim = torch.ones(1, 1, 1, 1, D, device=self.dev)

        g_eval = torch.Generator(device=self.dev).manual_seed(eval_seed)
        eps = torch.randn(n_ep, T, B, D, generator=g_eval, device=self.dev)
        z_noisy = ab.sqrt().view(1, T, 1, 1) * Z_t.view(1, 1, B, D) + (1.0 - ab).sqrt().view(1, T, 1, 1) * eps
        N = n_ep * T * B
        zt_flat = z_noisy.reshape(N, D)
        t_flat = t_vec.view(1, T, 1).expand(n_ep, T, B).reshape(N)
        z0_hat = self.adapter.forward_all_classes(self.backbone, zt_flat, t_flat, list(range(self.n_cls)))  # (C, N, D)
        z0_hat = z0_hat.view(self.n_cls, n_ep, T, B, D)
        sq = ((z0_hat - Z_t.view(1, 1, 1, B, D)) ** 2 * w_dim).mean(dim=-1)  # (C, n_ep, T, B)
        scores = -(sq.mean(dim=1) * tw.view(1, T, 1)).sum(dim=1)  # (C, B)
        return scores

    @torch.no_grad()
    def classify(
        self,
        Z: np.ndarray | torch.Tensor,
        use_prior: bool | None = None,
        t_eval_override: list[int] | tuple[int, ...] | None = None,
        n_eps_override: int | None = None,
        temp: float = 1.0,
    ) -> np.ndarray:
        ll = self.loglik(Z, t_eval_override=t_eval_override, n_eps_override=n_eps_override)  # (C, B)
        up = self.use_prior if use_prior is None else use_prior
        if up and self.counts.sum() > 0:
            pi = (self.counts + 1.0) / (self.counts.sum() + self.n_cls)
            ll = ll + torch.tensor(np.log(pi), device=self.dev, dtype=torch.float32).unsqueeze(1)
        probs = torch.softmax(ll * temp, dim=0).T  # (B, C)
        return probs.cpu().numpy()

    @torch.no_grad()
    def recognize(
        self,
        Z: np.ndarray | torch.Tensor,
        t_eval_override: list[int] | tuple[int, ...] | None = None,
        n_eps_override: int | None = None,
        eval_seed: int = 54321,
    ) -> np.ndarray:
        """Familiarity PMI(z) = s_theta(z, null) - s_{theta_init}(z)."""
        if isinstance(Z, np.ndarray):
            Z_t = torch.as_tensor(Z, device=self.dev, dtype=torch.float32)
        else:
            Z_t = Z.to(self.dev, dtype=torch.float32)
        if Z_t.dim() == 1:
            Z_t = Z_t.unsqueeze(0)
        B, D = Z_t.shape
        t_vec = self.t_eval if t_eval_override is None else torch.tensor(t_eval_override, device=self.dev, dtype=torch.long)
        n_ep = self.n_eps if n_eps_override is None else int(n_eps_override)
        T = len(t_vec)
        ab = self.ac[t_vec]
        tw = (0.5 * self.score_scale) / (1.0 - ab) / T

        g_eval = torch.Generator(device=self.dev).manual_seed(eval_seed)
        eps = torch.randn(n_ep, T, B, D, generator=g_eval, device=self.dev)
        z_noisy = ab.sqrt().view(1, T, 1, 1) * Z_t.view(1, 1, B, D) + (1.0 - ab).sqrt().view(1, T, 1, 1) * eps
        N = n_ep * T * B
        zt_flat = z_noisy.reshape(N, D)
        t_flat = t_vec.view(1, T, 1).expand(n_ep, T, B).reshape(N)
        z0_null = self.adapter.forward_all_classes(self.backbone, zt_flat, t_flat, [self.adapter.null_idx])[0].view(n_ep, T, B, D)
        z0_init = self.backbone.forward_base(zt_flat, t_flat).view(n_ep, T, B, D)
        sq_null = ((z0_null - Z_t.view(1, 1, B, D)) ** 2).mean(dim=-1)
        sq_init = ((z0_init - Z_t.view(1, 1, B, D)) ** 2).mean(dim=-1)
        s_null = -(sq_null.mean(dim=0) * tw.view(T, 1)).sum(dim=0)
        s_init = -(sq_init.mean(dim=0) * tw.view(T, 1)).sum(dim=0)
        return (s_null - s_init).cpu().numpy()

    @torch.no_grad()
    def score_ascent_modes(
        self,
        Z: np.ndarray | torch.Tensor,
        t_val: int,
        cond_idx: int | None = None,
        n_steps: int = 80,
        lr: float = 0.08,
    ) -> np.ndarray:
        """Deterministic score-ascent to modes of p_t(z_t | c) (or unconditional null)."""
        if isinstance(Z, np.ndarray):
            z_cur = torch.as_tensor(Z, device=self.dev, dtype=torch.float32).clone()
        else:
            z_cur = Z.to(self.dev, dtype=torch.float32).clone()
        if z_cur.dim() == 1:
            z_cur = z_cur.unsqueeze(0)
        B = z_cur.shape[0]
        c_idx = self.adapter.null_idx if cond_idx is None else int(cond_idx)
        t_vec = torch.full((B,), int(t_val), device=self.dev, dtype=torch.long)
        ab = self.ac[t_vec[0]]
        sqrt_ab = ab.sqrt()
        # Tweedie score direction: grad log p_t(z_t) = (sqrt(ab) * D(z_t, t) - z_t) / (1 - ab)
        for _ in range(n_steps):
            z0_hat = self.adapter.forward_all_classes(self.backbone, z_cur, t_vec, [c_idx])[0]
            step = sqrt_ab * z0_hat - z_cur
            z_cur = z_cur + lr * step
        return (z_cur / sqrt_ab).cpu().numpy()

    @torch.no_grad()
    def infer_feature_prob(
        self,
        z_obs: np.ndarray,
        missing_dim: int,
        candidate_vals: list[float] | tuple[float, ...],
        label: str,
        t_eval_override: list[int] | tuple[int, ...] | None = None,
        n_eps_override: int | None = None,
        use_attention: bool = False,
        eval_seed: int = 24680,
    ) -> np.ndarray:
        """Pure-generative missing-feature posterior P(x_j = v | x_{-j}, c) via exact Tweedie ELBO."""
        ci = self.labels.index(label)
        cands = []
        for v in candidate_vals:
            z_c = np.array(z_obs, dtype=np.float32, copy=True).reshape(-1)
            z_c[int(missing_dim)] = float(v)
            cands.append(z_c)
        Z_c = np.stack(cands, axis=0)  # (V, D)
        # Shared-noise generative likelihood across candidate feature values under class c
        ll = self.loglik(
            Z_c, t_eval_override=t_eval_override, n_eps_override=n_eps_override,
            use_attention=use_attention, eval_seed=eval_seed
        )[ci]  # (V,)
        return torch.softmax(ll, dim=0).cpu().numpy()

    @torch.no_grad()
    def sample_category(
        self,
        label: str | None = None,
        n_samples: int = 16,
        n_steps: int = 40,
        seed: int = 0,
    ) -> np.ndarray:
        """Deterministic DDIM reverse-SDE synthesis z_0 ~ p_theta(z | c) from pure Gaussian noise."""
        c_idx = self.adapter.null_idx if label is None else self.labels.index(label)
        g_s = torch.Generator(device=self.dev).manual_seed(int(seed))
        z = torch.randn((n_samples, self.dim), generator=g_s, device=self.dev, dtype=torch.float32)
        ts = np.linspace(self.t_max, max(1, self.t_min // 2), n_steps).astype(int)
        for i, t_cur in enumerate(ts):
            t_vec = torch.full((n_samples,), int(t_cur), device=self.dev, dtype=torch.long)
            ab_t = self.ac[int(t_cur)]
            z0_hat = self.adapter.forward_all_classes(self.backbone, z, t_vec, [c_idx])[0]
            if i == len(ts) - 1:
                z = z0_hat
            else:
                ab_prev = self.ac[int(ts[i + 1])]
                eps_hat = (z - ab_t.sqrt() * z0_hat) / torch.clamp((1.0 - ab_t).sqrt(), min=1e-5)
                z = ab_prev.sqrt() * z0_hat + (1.0 - ab_prev).sqrt() * eps_hat
        return z.cpu().numpy()
