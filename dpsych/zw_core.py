# VENDORED VERBATIM from Teachable-AI-Lab/diffusion-concept-decomposition, branch "paper", commit 4d87098,
# ddpm-composition-generalization/dccg/_core_discovery.py (Zekun Wang et al.; code of arXiv 2605.07078). Do not edit;
# adapters live in dpsych/zw_adapters.py.
"""
Lightweight prototype discovery for continuous diffusion models.

Pipeline (single query x_q):
    build_noisy_starts        -> (M, C, H, W) noised query at M = |T| * n_per_t levels
    batched_adam_ascent       -> converged modes m_t^{(k)} of p_t, per start
    batched_cluster_var_xt    -> diagonal Laplace covariance Sigma_c in x_t space
    score_clusters            -> {LL, MI} per cluster
    rank_and_summarize        -> top-K across (t, start); best-per-t

All clusters live in x_t space. The Laplace covariance at a mode m_t is
    Sigma_c = (1 - ab_t) * (I - sqrt(ab_t) * J_x0hat(m_t, t))^{-1},
derived from Tweedie's 2nd-order identity. Only the diagonal is kept; the
Jacobian diag is estimated via Hutchinson + finite-difference JVPs through
eps_theta (K+1 forward passes per mini-batch).

Metrics (uniform p(c)):
    LL(c; x_q) = log p(x_q | c)     with convolved marginal covariance
                                    sigma_c^2 + (1 - ab_t)
    MI(c; x_q) = LL(c; x_q) - 0.5 * sum_d log sigma_c_d^2
                 (adds the cluster information content I(X;C=c) = -H(X|c) + const)

See PROTOTYPE_DISCOVERY.md for the derivation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm.auto import tqdm


# =============================================================================
# Learning-rate schedules
# =============================================================================
def lr_fixed(lr_base: float) -> Callable[[int], float]:
    def fn(t: int) -> float:
        return float(lr_base)
    return fn


def lr_adaptive(lr_base: float, scheduler) -> Callable[[int], float]:
    ab = scheduler.alphas_cumprod
    def fn(t: int) -> float:
        return float(lr_base) * float(1.0 - ab[int(t)].item())
    return fn


def make_lr_fn(mode: str, lr_base: float, scheduler) -> Callable[[int], float]:
    if mode == "fixed":
        return lr_fixed(lr_base)
    if mode == "adaptive":
        return lr_adaptive(lr_base, scheduler)
    raise ValueError(f"unknown lr mode {mode!r}")


# =============================================================================
# Step 1: Build noisy starts
# =============================================================================
def build_noisy_starts(
    x_query: torch.Tensor,            # (C, H, W) in [-1, 1]
    scheduler,
    timesteps: Sequence[int],
    n_per_t: int,
    seed: int = 0,
    device: str = "cuda",
    init_mode: str = "query",         # "query" | "random"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build starting points for mode ascent.

    init_mode:
      "query"  — standard: x_t = sqrt(ab_t) * x_q + sqrt(1-ab_t) * eps
      "random" — pure random: x_t = eps  (explore diverse basins)

    Returns:
        x_starts  : (M, C, H, W)   where M = len(timesteps) * n_per_t
        t_labels  : (M,) long
    """
    x_q = x_query.to(device)
    C, H, W = x_q.shape
    T = len(timesteps)
    M = T * int(n_per_t)

    t_labels = torch.tensor(
        [int(t) for t in timesteps for _ in range(n_per_t)],
        dtype=torch.long, device=device,
    )

    gen = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn(M, C, H, W, generator=gen, device=device, dtype=x_q.dtype)

    if init_mode == "random":
        x_starts = noise
    elif init_mode == "hybrid":
        # Half query-centered, half random. Per-timestep interleaved.
        ab = scheduler.alphas_cumprod.to(device=device, dtype=x_q.dtype)
        ab_row = ab[t_labels].view(-1, 1, 1, 1)
        sqrt_ab = torch.sqrt(ab_row)
        sqrt_1mab = torch.sqrt(1.0 - ab_row)
        x_query_starts = sqrt_ab * x_q.unsqueeze(0) + sqrt_1mab * noise
        # For each timestep block, first half = query-centered, second half = random
        x_starts = torch.empty_like(noise)
        half = n_per_t // 2
        for ti, t in enumerate(timesteps):
            base = ti * n_per_t
            x_starts[base : base + half] = x_query_starts[base : base + half]
            x_starts[base + half : base + n_per_t] = noise[base + half : base + n_per_t]
    else:
        ab = scheduler.alphas_cumprod.to(device=device, dtype=x_q.dtype)
        ab_row = ab[t_labels].view(-1, 1, 1, 1)
        sqrt_ab = torch.sqrt(ab_row)
        sqrt_1mab = torch.sqrt(1.0 - ab_row)
        x_starts = sqrt_ab * x_q.unsqueeze(0) + sqrt_1mab * noise

    return x_starts, t_labels


# =============================================================================
# Step 2: Batched Adam ascent on the score field
# =============================================================================
def batched_adam_ascent(
    model,
    scheduler,
    x_starts: torch.Tensor,           # (M, C, H, W) on device
    t_labels: torch.Tensor,           # (M,) long on device
    lr_fn: Callable[[int], float],
    n_iters: int,
    batch_size: int = 512,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    clamp_range: Optional[Tuple[float, float]] = (-1.0, 1.0),
    log_every: int = 10,
    pbar_desc: str = "ascent",
    return_trace: bool = False,
) -> torch.Tensor:
    """
    Runs Adam ascent on log p_t for all M starts, chunked into mini-batches.
    Each row has its own timestep from t_labels. Returns the converged modes.

    If ``return_trace=True``, also returns two (n_iters,) tensors:
      - per-step mean ||score|| (||−ε_θ / √(1−ᾱ_t)||) — gradient norm
      - per-step mean ||ε_θ||   — the noise-prediction norm (the loss being
                                   descended; under DDPM training, target is
                                   ||ε_target||~√D so this is the residual norm)
    """
    device = x_starts.device
    dtype = x_starts.dtype
    M = x_starts.shape[0]
    alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=dtype)

    x = x_starts.clone()
    m = torch.zeros_like(x)
    v = torch.zeros_like(x)

    # Per-row LR
    per_row_lr = torch.tensor(
        [lr_fn(int(t.item())) for t in t_labels.cpu()],
        device=device, dtype=dtype,
    ).view(-1, 1, 1, 1)

    # Per-row sigma = sqrt((1-ab)/ab) used to convert eps -> score, but
    # actually score = -eps / sqrt(1-ab). We use that directly.
    alphas_row = alphas_cumprod[t_labels].view(-1, 1, 1, 1)
    sqrt_1mab_row = torch.sqrt((1.0 - alphas_row).clamp_min(1e-12))

    pbar = tqdm(range(1, n_iters + 1), desc=pbar_desc, dynamic_ncols=True)
    last_grad_norm = float("nan")
    last_eps_norm  = float("nan")
    grad_trace = [] if return_trace else None
    eps_trace  = [] if return_trace else None        # ||ε_θ|| per step (the loss being descended)
    for step in pbar:
        # Single pass over all M rows, mini-batched.
        grad_norm_sum = 0.0
        eps_norm_sum  = 0.0
        norm_count    = 0
        for i0 in range(0, M, batch_size):
            i1 = min(i0 + batch_size, M)
            x_chunk = x[i0:i1]
            t_chunk = t_labels[i0:i1]
            with torch.no_grad():
                eps_pred = model(x_chunk, t_chunk).sample
            score = -eps_pred / sqrt_1mab_row[i0:i1]

            # Adam update on -log p_t (ascent: we move along +score)
            m_chunk = m[i0:i1]
            v_chunk = v[i0:i1]
            m_chunk.mul_(beta1).add_(score, alpha=1.0 - beta1)
            v_chunk.mul_(beta2).addcmul_(score, score, value=1.0 - beta2)
            m_hat = m_chunk / (1.0 - beta1 ** step)
            v_hat = v_chunk / (1.0 - beta2 ** step)
            update = m_hat / (torch.sqrt(v_hat) + eps)
            x[i0:i1] = x_chunk + per_row_lr[i0:i1] * update
            if clamp_range is not None:
                x[i0:i1].clamp_(clamp_range[0], clamp_range[1])
            m[i0:i1] = m_chunk
            v[i0:i1] = v_chunk

            grad_norm_sum += float(score.detach().flatten(1).norm(dim=1).mean().item())
            eps_norm_sum  += float(eps_pred.detach().flatten(1).norm(dim=1).mean().item())
            norm_count    += 1
        last_grad_norm = grad_norm_sum / max(norm_count, 1)
        last_eps_norm  = eps_norm_sum  / max(norm_count, 1)
        if grad_trace is not None:
            grad_trace.append(last_grad_norm)
            eps_trace.append(last_eps_norm)
        if step % log_every == 0 or step == n_iters:
            pbar.set_postfix(grad_norm=f"{last_grad_norm:.3f}", eps_norm=f"{last_eps_norm:.2f}")
    pbar.close()
    if return_trace:
        return x.detach(), torch.tensor(grad_trace), torch.tensor(eps_trace)
    return x.detach()


# =============================================================================
# Step 3: Tweedie diag(J_x0hat) and cluster variance
# =============================================================================
@torch.no_grad()
def batched_diag_jx0(
    model,
    scheduler,
    modes: torch.Tensor,              # (M, C, H, W) on device
    t_labels: torch.Tensor,           # (M,) long on device
    n_probes: int = 8,
    fd_step: float = 5e-3,
    batch_size: int = 512,
    seed: int = 0,
    pbar_desc: str = "hutchinson",
) -> torch.Tensor:
    """
    Hutchinson diagonal estimate of J_x0hat = d x0hat / d x_t, per row.

    diag(J_x0hat)_d = (1 - sqrt(1-ab) * diag(J_eps)_d) / sqrt(ab)
    diag(J_eps)_d   ~ E_v [ v_d * (J_eps v)_d ],  v ~ Rademacher
    J_eps v         ~ (eps(x_t + h*v, t) - eps(x_t, t)) / h

    Total cost: (K + 1) forward passes per mini-batch.
    Returns: (M, C*H*W) diagonal.
    """
    device = modes.device
    dtype = modes.dtype
    M = modes.shape[0]
    D_shape = modes.shape[1:]
    D = int(np.prod(D_shape))

    alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=dtype)
    ab_row = alphas_cumprod[t_labels].view(-1, 1, 1, 1)
    sqrt_ab_row = torch.sqrt(ab_row)
    sqrt_1mab_row = torch.sqrt((1.0 - ab_row).clamp_min(1e-12))

    diag_eps_acc = torch.zeros_like(modes)
    gen = torch.Generator(device=device).manual_seed(int(seed))

    # Precompute eps0 once, mini-batched, to avoid recomputing per probe.
    eps0_full = torch.empty_like(modes)
    pbar_eps0 = tqdm(range(0, M, batch_size), desc=f"{pbar_desc}: base", dynamic_ncols=True)
    for i0 in pbar_eps0:
        i1 = min(i0 + batch_size, M)
        eps0_full[i0:i1] = model(modes[i0:i1], t_labels[i0:i1]).sample
    pbar_eps0.close()

    pbar_probes = tqdm(range(n_probes), desc=f"{pbar_desc}: probes", dynamic_ncols=True)
    for _probe in pbar_probes:
        v = torch.empty_like(modes).bernoulli_(0.5, generator=gen).mul_(2).sub_(1)
        for i0 in range(0, M, batch_size):
            i1 = min(i0 + batch_size, M)
            x_pert = modes[i0:i1] + fd_step * v[i0:i1]
            eps_p = model(x_pert, t_labels[i0:i1]).sample
            Jv = (eps_p - eps0_full[i0:i1]) / fd_step
            diag_eps_acc[i0:i1] += v[i0:i1] * Jv
    pbar_probes.close()
    diag_eps = diag_eps_acc / float(n_probes)

    diag_jx0 = (1.0 - sqrt_1mab_row * diag_eps) / sqrt_ab_row
    return diag_jx0.reshape(M, D)


@torch.no_grad()
def batched_cluster_var_xt(
    diag_jx0: torch.Tensor,           # (M, D)
    t_labels: torch.Tensor,           # (M,) long
    scheduler,
    var_floor: float = 1e-6,
) -> torch.Tensor:
    """
    sigma_c,d^2 = (1 - ab_t) / clamp_min(1 - sqrt(ab_t) * diag(J_x0hat)_d, var_floor)
    Returns: (M, D)  diagonal variances of the Laplace cluster in x_t space.
    """
    device = diag_jx0.device
    dtype = diag_jx0.dtype
    alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=dtype)
    ab = alphas_cumprod[t_labels].view(-1, 1)
    sqrt_ab = torch.sqrt(ab)
    one_mab = (1.0 - ab).clamp_min(var_floor)

    denom = (1.0 - sqrt_ab * diag_jx0).clamp_min(var_floor)
    diag_var = (one_mab / denom).clamp_min(var_floor)
    return diag_var


# =============================================================================
# Step 4: Score clusters (LL and MI)
# =============================================================================
@torch.no_grad()
def score_clusters(
    modes: torch.Tensor,              # (M, C, H, W)
    diag_var: torch.Tensor,           # (M, D)
    t_labels: torch.Tensor,           # (M,) long
    x_query: torch.Tensor,            # (C, H, W)
    scheduler,
) -> Dict[str, torch.Tensor]:
    """
    Returns dict with keys:
        ll       : (M,)   marginal log-likelihood log p(x_q | c) with convolved cov
        mi       : (M,)   ll - 0.5 * sum_d log sigma_c,d^2
        entropy  : (M,)   0.5 * sum_d log sigma_c,d^2        (cluster entropy, const dropped)
        mahal    : (M,)   weighted bias term with convolved cov
        logdet_marg : (M,)
        logdet_c : (M,)
    """
    device = modes.device
    dtype = modes.dtype
    M = modes.shape[0]
    D = diag_var.shape[1]

    alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=dtype)
    ab = alphas_cumprod[t_labels].view(-1, 1)             # (M,1)
    sqrt_ab = torch.sqrt(ab)
    one_mab = (1.0 - ab)

    xq_flat = x_query.to(device=device, dtype=dtype).reshape(1, D).expand(M, D)
    m_flat = modes.reshape(M, D)
    diff = sqrt_ab * xq_flat - m_flat                      # (M, D)

    marg_var = diag_var + one_mab                          # convolved cov
    inv_marg = 1.0 / marg_var
    mahal = (diff * diff * inv_marg).sum(dim=1)            # (M,)
    logdet_marg = torch.log(marg_var).sum(dim=1)           # (M,)
    logdet_c = torch.log(diag_var).sum(dim=1)              # (M,)

    ll = -0.5 * (mahal + logdet_marg)
    entropy = 0.5 * logdet_c
    mi = ll - entropy                                      # = ll - 0.5 logdet_c

    # Per-dimension MI decomposition: mi_d(c) = ll_d(c) - entropy_d(c)
    # This is the key to principled diverse selection and composition weights.
    per_dim_ll = -0.5 * (diff * diff * inv_marg + torch.log(marg_var))   # (M, D)
    per_dim_entropy = 0.5 * torch.log(diag_var)                          # (M, D)
    per_dim_mi = per_dim_ll - per_dim_entropy                            # (M, D)

    return {
        "ll": ll.cpu(),
        "mi": mi.cpu(),
        "entropy": entropy.cpu(),
        "mahal": mahal.cpu(),
        "logdet_marg": logdet_marg.cpu(),
        "logdet_c": logdet_c.cpu(),
        "per_dim_mi": per_dim_mi.cpu(),
    }


# =============================================================================
# Step 5: Rank and summarize
# =============================================================================
@dataclass
class PrototypeRun:
    timesteps: List[int]
    n_per_t: int
    t_labels: torch.Tensor            # (M,) long cpu
    modes: torch.Tensor               # (M, C, H, W) cpu
    x0_decoded: torch.Tensor          # (M, C, H, W) cpu — Tweedie decode for display
    diag_var: torch.Tensor            # (M, D) cpu
    scores: Dict[str, torch.Tensor]   # metric -> (M,) cpu
    grad_trace: Optional[torch.Tensor] = None   # (n_iters,) mean ||score|| per ascent step (if return_trace)
    eps_trace:  Optional[torch.Tensor] = None   # (n_iters,) mean ||ε_θ|| per ascent step (the loss being descended)


@torch.no_grad()
def decode_tweedie(
    model, scheduler,
    modes: torch.Tensor,              # (M, C, H, W) on device
    t_labels: torch.Tensor,           # (M,) long on device
    batch_size: int = 512,
) -> torch.Tensor:
    """Return x0_hat for every mode (on same device as modes)."""
    M = modes.shape[0]
    out = torch.empty_like(modes)
    alphas_cumprod = scheduler.alphas_cumprod.to(device=modes.device, dtype=modes.dtype)
    for i0 in range(0, M, batch_size):
        i1 = min(i0 + batch_size, M)
        x_chunk = modes[i0:i1]
        t_chunk = t_labels[i0:i1]
        eps_pred = model(x_chunk, t_chunk).sample
        ab = alphas_cumprod[t_chunk].view(-1, 1, 1, 1)
        out[i0:i1] = (x_chunk - torch.sqrt(1.0 - ab) * eps_pred) / torch.sqrt(ab)
    return out.clamp(-1.0, 1.0)


def best_per_timestep(run: PrototypeRun, metric: str) -> Dict[int, int]:
    """Return {timestep: row_index} where row_index has the max score at that t."""
    scores = run.scores[metric]
    t_cpu = run.t_labels
    out: Dict[int, int] = {}
    for idx in range(scores.numel()):
        t = int(t_cpu[idx].item())
        if t not in out or scores[idx].item() > scores[out[t]].item():
            out[t] = idx
    return out


def top_k(run: PrototypeRun, metric: str, k: int = 8) -> List[int]:
    order = torch.argsort(run.scores[metric], descending=True)
    return order[:k].tolist()


# =============================================================================
# Diverse prototype selection via per-dimension MI (submodular greedy)
# =============================================================================
def select_diverse_prototypes(
    run: PrototypeRun,
    K: int = 3,
    mi_top_frac: float = 0.25,
) -> Tuple[List[int], torch.Tensor]:
    """
    Select K diverse prototypes using greedy submodular maximization on
    per-dimension MI coverage. No dataset-specific heuristics.

    The coverage function is:
        coverage(S) = sum_d max_{c in S} mi_d(c; x_q)

    This is monotone submodular, so greedy gives (1 - 1/e) approximation.

    Args:
        run: PrototypeRun with per_dim_mi in scores
        K: number of prototypes to select
        mi_top_frac: only consider modes in top fraction by total MI

    Returns:
        selected: list of K mode indices
        weights: (K, D) per-dimension composition weights (softmax across K)
    """
    per_dim_mi = run.scores["per_dim_mi"]  # (M, D)
    total_mi = run.scores["mi"]            # (M,)
    M, D = per_dim_mi.shape

    # Pre-filter: only consider top modes by total MI
    n_candidates = max(K, int(M * mi_top_frac))
    top_indices = torch.argsort(total_mi, descending=True)[:n_candidates].tolist()

    # Candidate per_dim_mi
    cand_pdmi = per_dim_mi[top_indices]  # (n_cand, D)

    # Greedy submodular: maximize sum_d max_{c in S} mi_d(c)
    selected_local = []   # indices into top_indices
    current_max = torch.full((D,), -float("inf"))  # best MI per dim so far

    for _ in range(K):
        best_gain = -float("inf")
        best_idx = -1
        for j in range(len(top_indices)):
            if j in selected_local:
                continue
            # Marginal gain: how much each dim improves
            new_max = torch.maximum(current_max, cand_pdmi[j])
            gain = (new_max - current_max).sum().item()
            if gain > best_gain:
                best_gain = gain
                best_idx = j
        if best_idx < 0:
            break
        selected_local.append(best_idx)
        current_max = torch.maximum(current_max, cand_pdmi[best_idx])

    selected = [top_indices[j] for j in selected_local]

    # Composition weights: softmax of per_dim_mi across selected prototypes
    selected_pdmi = per_dim_mi[selected]  # (K, D)
    weights = torch.softmax(selected_pdmi, dim=0)  # (K, D)

    return selected, weights


def derive_composition_weights(
    run: PrototypeRun,
    selected_indices: List[int],
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Derive per-dimension composition weights for selected prototypes
    from the per-dimension MI decomposition.

    Returns: (K, D) weight tensor, summing to 1 across K for each dim d.
    Higher temperature → more uniform; lower → winner-take-all.
    """
    per_dim_mi = run.scores["per_dim_mi"]  # (M, D)
    selected_pdmi = per_dim_mi[selected_indices]  # (K, D)
    weights = torch.softmax(selected_pdmi / temperature, dim=0)
    return weights


# =============================================================================
# End-to-end driver
# =============================================================================
def run_discovery(
    model,
    scheduler,
    x_query: torch.Tensor,            # (C, H, W) in [-1, 1]
    timesteps: Sequence[int],
    n_per_t: int = 32,
    n_iters: int = 150,
    batch_size: int = 512,
    lr_mode: str = "adaptive",
    lr_base: float = 0.3,
    n_probes: int = 8,
    fd_step: float = 5e-3,
    var_floor: float = 1e-6,
    seed: int = 0,
    device: str = "cuda",
    init_mode: str = "query",
    return_trace: bool = False,
) -> PrototypeRun:
    model = model.to(device).eval()
    lr_fn = make_lr_fn(lr_mode, lr_base, scheduler)

    x_starts, t_labels = build_noisy_starts(
        x_query=x_query, scheduler=scheduler,
        timesteps=timesteps, n_per_t=n_per_t,
        seed=seed, device=device,
        init_mode=init_mode,
    )

    if return_trace:
        modes, grad_trace, eps_trace = batched_adam_ascent(
            model=model, scheduler=scheduler,
            x_starts=x_starts, t_labels=t_labels,
            lr_fn=lr_fn, n_iters=n_iters,
            batch_size=batch_size,
            return_trace=True,
        )
    else:
        modes = batched_adam_ascent(
            model=model, scheduler=scheduler,
            x_starts=x_starts, t_labels=t_labels,
            lr_fn=lr_fn, n_iters=n_iters,
            batch_size=batch_size,
        )
        grad_trace = None
        eps_trace = None

    diag_jx0 = batched_diag_jx0(
        model=model, scheduler=scheduler,
        modes=modes, t_labels=t_labels,
        n_probes=n_probes, fd_step=fd_step,
        batch_size=batch_size, seed=seed + 1234,
    )
    diag_var = batched_cluster_var_xt(
        diag_jx0=diag_jx0, t_labels=t_labels,
        scheduler=scheduler, var_floor=var_floor,
    )

    scores = score_clusters(
        modes=modes, diag_var=diag_var, t_labels=t_labels,
        x_query=x_query, scheduler=scheduler,
    )

    x0_decoded = decode_tweedie(model, scheduler, modes, t_labels, batch_size=batch_size)

    return PrototypeRun(
        timesteps=list(timesteps),
        n_per_t=int(n_per_t),
        t_labels=t_labels.detach().cpu(),
        modes=modes.detach().cpu(),
        x0_decoded=x0_decoded.detach().cpu(),
        diag_var=diag_var.detach().cpu(),
        scores=scores,
        grad_trace=grad_trace,
        eps_trace=eps_trace,
    )
