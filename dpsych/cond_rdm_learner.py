"""Unified Shared-Backbone Class-Conditional Representation Diffusion Learner.

Principled diffusion-native category learner on top of frozen unconditional RCG SimpleMLP (theta_0):
  1. ONE shared low-rank backbone adapter Delta_theta_shared (zero-initialized, shared across all
     categories c and unconditional lab context null) adapts the developmental prior to the stimulus
     domain equally for all categories, eliminating the per-category update-count-as-likelihood confound.
  2. Per-category conditioning embeddings cond_emb[c] (plus optional t-modulated cond_mod[c] and
     unconditional lab token null), strictly zero-initialized so at Trial 0 D_theta(z_t, t, c) == D_{theta_0}(z_t, t).
  3. Variance-balanced denoising objective (inv_var = 1/(1-ab), min_snr, or x0) across t in [50, 900].
  4. Joint generative + error-driven Bayes-posterior objective (beta_post >= 0):
       L(z, c) = L_diff(z, c) + alpha_null * L_diff(z, null) + beta_post * CE(s_theta(z, .), c) + wd * ||phi||^2
     where s_theta(z, c') is the exact shared-noise diffusion denoising score (zero external classifier head).
  5. Unlabeled trials (label=None) perform soft-responsibility gradient EM over the shared-backbone
     diffusion mixture (seeding the first C slots to break exact zero-init symmetry).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn


def _amp_dtype(device: torch.device, use_amp: bool = True):
    if not use_amp or device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    cap = torch.cuda.get_device_capability(device)
    return torch.float16 if cap[0] >= 7 else torch.float32


class SharedConditionalAdapter(nn.Module):
    """Shared zero-initialized backbone LoRA + per-class conditioning embeddings (incl. null lab token)."""

    def __init__(self, base_mlp: nn.Module, n_classes: int, rank: int = 8, use_t_mod: bool = True):
        super().__init__()
        self.n_classes = int(n_classes)
        self.null_idx = self.n_classes
        self.rank = int(rank)
        self.use_t_mod = bool(use_t_mod)
        emb_dim = base_mlp.time_embed[-1].out_features
        # Strictly zero-initialized conditioning embeddings for classes 0..C-1 and null (index C)
        self.cond_emb = nn.Parameter(torch.zeros(self.n_classes + 1, emb_dim))
        if self.use_t_mod:
            # Multiplicative (t, c) modulation: strictly 0 at Trial 0 so D_theta == D_{theta_0} identically!
            self.cond_mod = nn.Parameter(torch.zeros(self.n_classes + 1, emb_dim))
        else:
            self.cond_mod = None
        self.loras = nn.ModuleList()
        if self.rank > 0:
            for blk in base_mlp.res_blocks:
                for lin in (blk.in_layers[2], blk.out_layers[3]):
                    la = nn.Linear(lin.in_features, self.rank, bias=False)
                    lb = nn.Linear(self.rank, lin.out_features, bias=False)
                    nn.init.normal_(la.weight, std=0.02)
                    nn.init.zeros_(lb.weight)
                    self.loras.append(nn.ModuleList([la, lb]))

    def forward(
        self,
        base_mlp: nn.Module,
        z_t: torch.Tensor,
        t: torch.Tensor,
        cond_idx: int | torch.Tensor,
    ) -> torch.Tensor:
        from rdm.modules.diffusionmodules.util import timestep_embedding

        h = base_mlp.input_proj(z_t)
        t_emb = timestep_embedding(t, base_mlp.model_channels, repeat_only=False)
        te = base_mlp.time_embed(t_emb)
        if isinstance(cond_idx, int):
            c_vec = self.cond_emb[cond_idx].unsqueeze(0)
            if self.cond_mod is not None:
                m_vec = self.cond_mod[cond_idx].unsqueeze(0)
                emb = te * (1.0 + m_vec) + c_vec
            else:
                emb = te + c_vec
        else:
            c_vec = self.cond_emb[cond_idx]
            if self.cond_mod is not None:
                m_vec = self.cond_mod[cond_idx]
                emb = te * (1.0 + m_vec) + c_vec
            else:
                emb = te + c_vec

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


class SeparateConditionalAdapter(nn.Module):
    """Per-category independent zero-initialized LoRAs + (t, c) tokens (clean 1-factor control vs Shared)."""

    def __init__(self, base_mlp: nn.Module, n_classes: int, rank: int = 8, use_t_mod: bool = True):
        super().__init__()
        self.n_classes = int(n_classes)
        self.null_idx = self.n_classes
        self.rank = int(rank)
        self.use_t_mod = bool(use_t_mod)
        emb_dim = base_mlp.time_embed[-1].out_features
        self.cond_emb = nn.Parameter(torch.zeros(self.n_classes + 1, emb_dim))
        self.cond_mod = nn.Parameter(torch.zeros(self.n_classes + 1, emb_dim)) if self.use_t_mod else None
        self.loras = nn.ModuleList()
        if self.rank > 0:
            for _ in range(self.n_classes + 1):
                cls_loras = nn.ModuleList()
                for blk in base_mlp.res_blocks:
                    for lin in (blk.in_layers[2], blk.out_layers[3]):
                        la = nn.Linear(lin.in_features, self.rank, bias=False)
                        lb = nn.Linear(self.rank, lin.out_features, bias=False)
                        nn.init.normal_(la.weight, std=0.02)
                        nn.init.zeros_(lb.weight)
                        cls_loras.append(nn.ModuleList([la, lb]))
                self.loras.append(cls_loras)

    def _forward_single_class(
        self, base_mlp: nn.Module, z_t: torch.Tensor, t: torch.Tensor, ci: int
    ) -> torch.Tensor:
        from rdm.modules.diffusionmodules.util import timestep_embedding

        h = base_mlp.input_proj(z_t)
        t_emb = timestep_embedding(t, base_mlp.model_channels, repeat_only=False)
        te = base_mlp.time_embed(t_emb)
        c_vec = self.cond_emb[ci].unsqueeze(0)
        emb = te * (1.0 + self.cond_mod[ci].unsqueeze(0)) + c_vec if self.cond_mod is not None else te + c_vec
        cls_loras = self.loras[ci] if self.rank > 0 else None
        for i, blk in enumerate(base_mlp.res_blocks):
            x_in = blk.in_layers[1](blk.in_layers[0](h))
            if cls_loras is not None:
                la_in, lb_in = cls_loras[2 * i]
                la_out, lb_out = cls_loras[2 * i + 1]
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

    def forward(
        self,
        base_mlp: nn.Module,
        z_t: torch.Tensor,
        t: torch.Tensor,
        cond_idx: int | torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(cond_idx, int):
            return self._forward_single_class(base_mlp, z_t, t, cond_idx)
        out = None
        for ci in torch.unique(cond_idx).tolist():
            m = cond_idx == ci
            y_ci = self._forward_single_class(base_mlp, z_t[m], t[m], int(ci))
            if out is None:
                out = torch.empty(z_t.shape, device=z_t.device, dtype=y_ci.dtype)
            out[m] = y_ci
        return out

    def l2_norm_sq(self) -> torch.Tensor:
        return sum((p ** 2).sum() for p in self.parameters())


def make_independent_random_backbone(base_mlp: nn.Module, seed: int) -> nn.Module:
    """Create an independently re-initialized copy of base_mlp with its own RNG seed."""
    import copy

    dev = next(base_mlp.parameters()).device
    m = copy.deepcopy(base_mlp).cpu()
    cpu_state = torch.random.get_rng_state()
    torch.manual_seed(int(seed))
    for mod in m.modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    torch.random.set_rng_state(cpu_state)
    return m.to(dev).eval().requires_grad_(False)


class ConditionalRDMLearner:
    """Trial-by-trial category learner using a class-conditional diffusion model."""

    def __init__(
        self,
        base_mlp: nn.Module,
        alphas_cumprod: torch.Tensor,
        labels: list[str] | tuple[str, ...],
        device: torch.device,
        shared_backbone: bool = True,
        rank: int = 8,
        use_t_mod: bool = True,
        lr: float = 3e-4,
        cond_lr_mult: float = 3.0,
        k_steps: int = 2,
        n_noise: int = 16,
        prior_wd: float = 1e-4,
        alpha_diff: float = 1.0,
        beta_post: float = 0.0,
        post_temp: float = 1.0,
        score_scale: float = 1.0,
        score_reduction: str = "mean",
        prior_factor_train: bool = True,
        alpha_null: float = 0.5,
        loss_weight: str = "inv_var",
        t_min: int = 50,
        t_max: int = 900,
        t_eval: tuple[int, ...] = (100, 200, 300, 400, 500, 600, 700, 800),
        n_eps: int = 4,
        eval_fp32: bool = True,
        use_prior: bool = False,
        em_temp: float = 1.0,
        immse_eta: float = 0.0,
        immse_ema: float = 0.05,
        immse_floor: float = 0.05,
        immse_t_gate: str = "none",
        unsup_pseudo_ce: bool = False,
        seed: int = 0,
    ):
        self.dev = device
        self.train_amp = _amp_dtype(device, use_amp=True)
        self.eval_amp = torch.float32 if eval_fp32 else self.train_amp
        self.base_mlp = base_mlp.eval().requires_grad_(False)
        self.ac = alphas_cumprod.to(device)
        self.labels = list(labels)
        self.n_cls = len(self.labels)
        self.shared_backbone = bool(shared_backbone)
        self.k_steps = int(k_steps)
        self.n_noise = int(n_noise)
        self.prior_wd = float(prior_wd)
        self.alpha_diff = float(alpha_diff)
        self.beta_post = float(beta_post)
        self.post_temp = float(post_temp)
        self.score_scale = float(score_scale)
        assert score_reduction in ("mean", "sum"), f"Unknown score_reduction={score_reduction}"
        self.score_reduction = str(score_reduction)
        self.prior_factor_train = bool(prior_factor_train)
        self.alpha_null = float(alpha_null)
        self.loss_weight = str(loss_weight)
        self.t_min, self.t_max = int(t_min), int(t_max)
        self.t_eval = torch.tensor(t_eval, device=device, dtype=torch.long)
        self.n_eps = int(n_eps)
        self.use_prior = bool(use_prior)
        self.em_temp = float(em_temp)
        self.immse_eta = float(immse_eta)
        self.unsup_pseudo_ce = bool(unsup_pseudo_ce)
        self.immse_ema = float(immse_ema)
        self.immse_floor = float(immse_floor)
        self.immse_t_gate = str(immse_t_gate)
        self.immse_mi = torch.zeros(base_mlp.input_proj.in_features, device=device, dtype=torch.float32)
        self.counts = np.zeros(self.n_cls, dtype=np.float64)
        self.n_unsup = 0

        ab_e = self.ac[self.t_eval]
        self.t_weights = (0.5 * self.score_scale) / (1.0 - ab_e) / len(self.t_eval)

        AdapterCls = SharedConditionalAdapter if self.shared_backbone else SeparateConditionalAdapter
        self.adapter = AdapterCls(
            base_mlp, n_classes=self.n_cls, rank=rank, use_t_mod=use_t_mod
        ).to(device)
        cond_params = [self.adapter.cond_emb]
        if self.adapter.cond_mod is not None:
            cond_params.append(self.adapter.cond_mod)
        lora_params = list(self.adapter.loras.parameters())
        param_groups = [{"params": cond_params, "lr": lr * cond_lr_mult}]
        if lora_params:
            param_groups.append({"params": lora_params, "lr": lr})
        self.opt = torch.optim.Adam(param_groups)

        self.g = torch.Generator(device=device).manual_seed(seed)
        self.seed = int(seed)
        self.n_calls = 0

    def _train_t_weight(self, ab: torch.Tensor) -> torch.Tensor:
        if self.loss_weight == "inv_var":
            return 1.0 / (1.0 - ab)
        if self.loss_weight == "min_snr":
            snr = ab / (1.0 - ab)
            return torch.clamp(snr, max=5.0)
        return torch.ones_like(ab)

    def attention_weights(self, ab_t: torch.Tensor | None = None) -> torch.Tensor:
        D = self.immse_mi.shape[0]
        if self.immse_eta <= 0.0:
            if ab_t is None:
                return torch.ones(D, device=self.dev, dtype=torch.float32)
            return torch.ones(len(ab_t), D, device=self.dev, dtype=torch.float32)
        pos = torch.clamp(self.immse_mi, min=0.0)
        scale = torch.clamp(pos.mean(), min=self.immse_floor)
        norm_mi = pos / scale
        if ab_t is None or self.immse_t_gate == "none":
            w = D * torch.softmax(self.immse_eta * norm_mi, dim=0)
            return w if ab_t is None else w.unsqueeze(0).expand(len(ab_t), -1)
        if self.immse_t_gate == "noise":
            gate = (1.0 - ab_t).unsqueeze(1)
        elif self.immse_t_gate == "noise2":
            gate = ((1.0 - ab_t) ** 2).unsqueeze(1)
        else:
            raise ValueError(f"Unknown immse_t_gate={self.immse_t_gate}")
        return D * torch.softmax(self.immse_eta * gate * norm_mi.unsqueeze(0), dim=1)

    def _batched_losses_and_scores(
        self, z_b: torch.Tensor, z_t: torch.Tensor, t: torch.Tensor, ab: torch.Tensor, cond_list: list[int],
        return_sq: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single batched GPU pass over all cond_list entries. Returns losses (K,), scores (K,)."""
        K = len(cond_list)
        N, D = z_b.shape
        zt_cat = z_t.repeat(K, 1)
        t_cat = t.repeat(K)
        ci_cat = torch.tensor(cond_list, device=self.dev, dtype=torch.long).repeat_interleave(N)
        z0_hat = self.adapter(self.base_mlp, zt_cat, t_cat, ci_cat).view(K, N, D)
        sq = (z0_hat - z_b.unsqueeze(0)) ** 2  # (K, N, D)
        w = self._train_t_weight(ab).unsqueeze(0)  # (1, N, 1)
        losses = (sq * w).mean(dim=(1, 2))  # (K,)
        inv_v = (1.0 / (1.0 - ab)).squeeze(1).unsqueeze(0)  # (1, N)
        w_dim = self.attention_weights().view(1, 1, D).to(sq.dtype)
        red = (sq * w_dim).mean(dim=2) if self.score_reduction == "mean" else (sq * w_dim).sum(dim=2)
        scores = -0.5 * self.score_scale * (red * inv_v).mean(dim=1)  # (K,)
        if return_sq:
            return losses, scores, sq
        return losses, scores

    def study(self, z: torch.Tensor, label: str | None, lab_context: bool = True):
        if z.dim() == 2:
            z = z[0]
        z = z.to(self.dev, dtype=torch.float32)

        if label is None:
            if self.n_unsup < self.n_cls:
                q = torch.zeros(self.n_cls, device=self.dev)
                q[self.n_unsup] = 1.0
            else:
                ll = self.loglik(z.unsqueeze(0))[:, 0]
                q = torch.softmax(ll * self.em_temp, dim=0).detach()
            self.n_unsup += 1
            self.counts += q.cpu().numpy()
            z_b = z.unsqueeze(0).expand(self.n_noise, -1)
            # Respect alpha_diff on unlabeled trials:
            # - If unsup_pseudo_ce=True and beta_post>0, train via soft pseudo-label CE using exact same EM q!
            # - Otherwise CE-Only (alpha_diff=0, alpha_null=0) has zero unsupervised loss.
            use_null = lab_context and (self.alpha_null > 0)
            use_pseudo_ce = self.unsup_pseudo_ce and (self.beta_post > 0.0)
            if self.alpha_diff <= 0.0 and not use_null and not use_pseudo_ce:
                return
            conds = list(range(self.n_cls)) + ([self.adapter.null_idx] if use_null else [])
            for _ in range(self.k_steps):
                t = torch.randint(self.t_min, self.t_max, (self.n_noise,), device=self.dev, generator=self.g)
                ab = self.ac[t].unsqueeze(1)
                eps = torch.randn(z_b.shape, device=self.dev, generator=self.g)
                z_t = ab.sqrt() * z_b + (1.0 - ab).sqrt() * eps
                with torch.autocast("cuda", dtype=self.train_amp, enabled=self.train_amp != torch.float32):
                    losses, scores = self._batched_losses_and_scores(z_b, z_t, t, ab, conds)
                    loss = self.alpha_diff * (q * losses[:self.n_cls]).sum()
                    if use_pseudo_ce:
                        logits = self.post_temp * scores[:self.n_cls]
                        log_p = torch.log_softmax(logits, dim=0)
                        loss = loss + self.beta_post * (-(q * log_p).sum())
                    if use_null:
                        loss = loss + self.alpha_null * losses[-1]
                    if self.prior_wd > 0:
                        loss = loss + self.prior_wd * self.adapter.l2_norm_sq()
                if loss.requires_grad:
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    self.opt.step()
            return

        yi = self.labels.index(label)
        self.counts[yi] += 1.0
        z_b = z.unsqueeze(0).expand(self.n_noise, -1)
        include_null = (lab_context and self.alpha_null > 0) or (self.immse_eta > 0)
        if self.beta_post > 0:
            conds = list(range(self.n_cls)) + ([self.adapter.null_idx] if include_null else [])
            yi_pos = yi
        else:
            conds = [yi] + ([self.adapter.null_idx] if include_null else [])
            yi_pos = 0

        for _ in range(self.k_steps):
            t = torch.randint(self.t_min, self.t_max, (self.n_noise,), device=self.dev, generator=self.g)
            ab = self.ac[t].unsqueeze(1)
            eps = torch.randn(z_b.shape, device=self.dev, generator=self.g)
            z_t = ab.sqrt() * z_b + (1.0 - ab).sqrt() * eps
            with torch.autocast("cuda", dtype=self.train_amp, enabled=self.train_amp != torch.float32):
                if self.immse_eta > 0:
                    losses, scores, sq = self._batched_losses_and_scores(z_b, z_t, t, ab, conds, return_sq=True)
                    with torch.no_grad():
                        inv_v = (1.0 / (1.0 - ab)).unsqueeze(0)
                        e_kd = (sq.float() * inv_v).mean(dim=1)
                        delta = e_kd[-1] - e_kd[yi_pos]
                        self.immse_mi.mul_(1.0 - self.immse_ema).add_(delta, alpha=self.immse_ema)
                else:
                    losses, scores = self._batched_losses_and_scores(z_b, z_t, t, ab, conds)
                if self.beta_post > 0:
                    logits = scores[:self.n_cls] * self.post_temp
                    if self.prior_factor_train and self.counts.sum() > 0:
                        pi = (self.counts + 1.0) / (self.counts.sum() + self.n_cls)
                        logits = logits + torch.tensor(np.log(pi), device=self.dev, dtype=logits.dtype)
                    loss_post = nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([yi], device=self.dev))
                    loss = self.alpha_diff * losses[yi] + self.beta_post * loss_post
                else:
                    loss = self.alpha_diff * losses[0]
                if include_null:
                    eff_null = self.alpha_null if self.alpha_null > 0 else 0.5
                    loss = loss + eff_null * losses[-1]
                if self.prior_wd > 0:
                    loss = loss + self.prior_wd * self.adapter.l2_norm_sq()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()

    @torch.no_grad()
    def _scores(
        self,
        Z: torch.Tensor,
        cond_indices: list[int | None],
        t_band: tuple[int, int] | None = None,
        n_eps: int | None = None,
        force_fp32: bool | None = None,
    ) -> torch.Tensor:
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
        amp_dt = torch.float32 if force_fp32 else self.eval_amp
        scores = torch.zeros(len(cond_indices), B, device=self.dev)
        int_pos = [(li, ci) for li, ci in enumerate(cond_indices) if ci is not None]
        none_pos = [li for li, ci in enumerate(cond_indices) if ci is None]
        # Apply I-MMSE attention only for class scores (not unconditional PMI recognition)
        use_w = (self.immse_eta > 0) and all((ci is not None and ci < self.n_cls) for ci in cond_indices)
        w_dim = self.attention_weights(self.ac[ts]).view(1, 1, S, -1) if use_w else None

        for _ in range(ne):
            eps = torch.randn((B, S, Z.shape[1]), device=self.dev, generator=g)
            zt = ab.sqrt() * Z.unsqueeze(1) + (1.0 - ab).sqrt() * eps
            flat_zt = zt.reshape(B * S, -1)
            flat_t = ts.repeat(B)
            flat_z = Z.unsqueeze(1).expand(B, S, -1).reshape(B * S, -1)
            with torch.autocast("cuda", dtype=amp_dt, enabled=amp_dt != torch.float32):
                if int_pos:
                    K = len(int_pos)
                    ci_cat = torch.tensor([ci for _, ci in int_pos], device=self.dev, dtype=torch.long).repeat_interleave(B * S)
                    z0_hat = self.adapter(self.base_mlp, flat_zt.repeat(K, 1), flat_t.repeat(K), ci_cat).float()
                    z0_hat = z0_hat.view(K, B, S, -1)
                    err = ((z0_hat - Z.unsqueeze(0).unsqueeze(2)) ** 2)
                    if w_dim is not None:
                        err = err * w_dim
                    err = err.mean(-1) if self.score_reduction == "mean" else err.sum(-1)  # (K, B, S)
                    sc = -(err * ws.view(1, 1, S)).sum(-1)  # (K, B)
                    for k_idx, (li, _) in enumerate(int_pos):
                        scores[li] += sc[k_idx]
                if none_pos:
                    ctx = torch.zeros(B * S, 1, 512, device=self.dev)
                    z0_hat = self.base_mlp(flat_zt[:, :, None, None], flat_t, context=ctx).squeeze(-1).squeeze(-1).float()
                    err = ((z0_hat - flat_z) ** 2)
                    err = (err.mean(1) if self.score_reduction == "mean" else err.sum(1)).reshape(B, S)
                    sc = -(err * ws.unsqueeze(0)).sum(1)
                    for li in none_pos:
                        scores[li] += sc
        return scores / ne

    @torch.no_grad()
    def denoise_mse_audit(
        self, Z: torch.Tensor, y: np.ndarray, class_means: np.ndarray | None = None, n_eps: int = 8
    ) -> dict[str, list[float]]:
        """Measure held-out per-dim denoising MSE at each t_eval vs trivial predictors."""
        Z = Z.to(self.dev, dtype=torch.float32)
        y_t = torch.as_tensor(y, device=self.dev, dtype=torch.long)
        B, D = Z.shape
        S = len(self.t_eval)
        g = torch.Generator(device=self.dev).manual_seed(self.seed * 100019 + 77)
        mse_model = torch.zeros(S, device=self.dev)
        mse_base = torch.zeros(S, device=self.dev)
        mse_linear = torch.zeros(S, device=self.dev)
        mse_zero = torch.zeros(S, device=self.dev)
        mse_mean = torch.zeros(S, device=self.dev) if class_means is not None else None
        cm_t = torch.as_tensor(class_means, device=self.dev, dtype=torch.float32)[y_t] if class_means is not None else None
        for si, tv in enumerate(self.t_eval):
            ab = self.ac[tv]
            t_vec = tv.expand(B)
            for _ in range(n_eps):
                eps = torch.randn((B, D), device=self.dev, generator=g)
                zt = ab.sqrt() * Z + (1.0 - ab).sqrt() * eps
                z0_m = self.adapter(self.base_mlp, zt, t_vec, y_t).float()
                ctx = torch.zeros(B, 1, 512, device=self.dev)
                z0_b = self.base_mlp(zt[:, :, None, None], t_vec, context=ctx).squeeze(-1).squeeze(-1).float()
                mse_model[si] += ((z0_m - Z) ** 2).mean()
                mse_base[si] += ((z0_b - Z) ** 2).mean()
                mse_linear[si] += ((ab.sqrt() * zt - Z) ** 2).mean()
                mse_zero[si] += (Z ** 2).mean()
                if cm_t is not None:
                    mse_mean[si] += ((cm_t - Z) ** 2).mean()
        out = {
            "t": [int(x) for x in self.t_eval.cpu().tolist()],
            "model_mse": [float(x) for x in (mse_model / n_eps).cpu().tolist()],
            "base_mse": [float(x) for x in (mse_base / n_eps).cpu().tolist()],
            "linear_zt_mse": [float(x) for x in (mse_linear / n_eps).cpu().tolist()],
            "zero_mse": [float(x) for x in (mse_zero / n_eps).cpu().tolist()],
        }
        if mse_mean is not None:
            out["class_mean_mse"] = [float(x) for x in (mse_mean / n_eps).cpu().tolist()]
        return out

    @torch.no_grad()
    def loglik(self, Z: torch.Tensor, t_band: tuple[int, int] | None = None,
               n_eps: int | None = None, force_fp32: bool | None = None) -> torch.Tensor:
        return self._scores(Z, list(range(self.n_cls)), t_band=t_band, n_eps=n_eps, force_fp32=force_fp32)

    @torch.no_grad()
    def classify(self, Z: torch.Tensor, t_band: tuple[int, int] | None = None,
                 n_eps: int | None = None, force_fp32: bool | None = None) -> np.ndarray:
        ll = self.loglik(Z, t_band=t_band, n_eps=n_eps, force_fp32=force_fp32)
        logits = ll.T
        if self.use_prior and self.counts.sum() > 0:
            pi = (self.counts + 1.0) / (self.counts.sum() + self.n_cls)
            logits = logits + torch.tensor(np.log(pi), device=self.dev, dtype=logits.dtype)
        return torch.softmax(logits, dim=-1).cpu().numpy()

    @torch.no_grad()
    def recognize(self, Z: torch.Tensor, t_band: tuple[int, int] | None = None,
                  n_eps: int | None = None, force_fp32: bool | None = None) -> np.ndarray:
        sc = self._scores(Z, [self.adapter.null_idx, None], t_band=t_band, n_eps=n_eps, force_fp32=force_fp32)
        return (sc[0] - sc[1]).cpu().numpy()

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
        D = self.immse_mi.shape[0]
        g_s = torch.Generator(device=self.dev).manual_seed(int(seed))
        z = torch.randn((n_samples, D), generator=g_s, device=self.dev, dtype=torch.float32)
        ts = np.linspace(self.t_max, max(1, self.t_min // 2), n_steps).astype(int)
        for i, t_cur in enumerate(ts):
            t_vec = torch.full((n_samples,), int(t_cur), device=self.dev, dtype=torch.long)
            ab_t = self.ac[int(t_cur)]
            z0_hat = self.adapter(self.base_mlp, z, t_vec, c_idx).float()
            if i == len(ts) - 1:
                z = z0_hat
            else:
                ab_prev = self.ac[int(ts[i + 1])]
                eps_hat = (z - ab_t.sqrt() * z0_hat) / torch.clamp((1.0 - ab_t).sqrt(), min=1e-5)
                z = ab_prev.sqrt() * z0_hat + (1.0 - ab_prev).sqrt() * eps_hat
        return z.cpu().numpy()

    def eps_adapter(self, label: str | None = None):
        ci = None if label is None else (self.adapter.null_idx if label == "__null__" else self.labels.index(label))
        adapter = self.adapter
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
                if ci is None:
                    ctx = torch.zeros(flat.shape[0], 1, 512, device=x_t.device)
                    x0 = base(x_t, t, context=ctx).float().reshape(x_t.shape)
                else:
                    x0 = adapter(base, flat, t, ci).float().reshape(x_t.shape)
                return SimpleNamespace(sample=(x_t - torch.sqrt(ab) * x0) / torch.sqrt(1 - ab))

        return _EpsWrap()
