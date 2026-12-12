"""Round 18 Complete GPU Evaluation: Disjoint 45k CIFAR 2x2 + Non-Denoising VAE + DDAE Probes + LoRA+CE Fine-Tuning.

Saves results/r18_scores_{500,2000}_s{s}.npz and results/r18_meta_{500,2000}_s{s}.json for ALL 5+5 seeds:
  1. Disjoint 45k CIFAR-10 priors (0 overlap with 5k labeled pool or 10k test):
       - diff_cif45k_p64_t{50..800}
       - dae_cif45k_p64_m{0,15,25,40,50,75}
  2. ImageNet-50k priors (all 5+5 seeds):
       - dae_in1k_p64_m{0,15,25,40,50,75}
       - vae_in1k_p64_elbo, vae_in1k_p64_recon (NON-DENOISING learned prior, 0 input noise/masking!)
  3. Generative-use vs. Discriminative-use controls on the EXACT SAME frozen RCG & BB2 backbones:
       - DDAE intermediate-layer x noise-level linear probes (Xiang et al., ICCV 2023):
           ddae_rcg_lin_h, ddae_rcg_lin_zh, ddae_bb2_lin_h, ddae_bb2_lin_zh
       - DDAE PCA-reduced MLP on [z, PCA_k(h)]:
           ddae_rcg_mlp_val, ddae_bb2_mlp_val
       - Discriminative LoRA + CE fine-tuning on frozen RCG & BB2 (at t=0 and t=100):
           lora_ce_rcg_t0, lora_ce_rcg_t100, lora_ce_bb2_t0, lora_ce_bb2_t100
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.cond_rdm_learner import ConditionalRDMLearner  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.eval_r17_2x2_scores import train_and_score_mae_lora  # noqa: E402
from scripts.run_r13_cifar10h_audit import (  # noqa: E402
    CACHE_PATH,
    CLASS_NAMES,
    RT_CLEAN_PATH,
    _calibrate_and_metrics,
)
from scripts.run_r13_training_curve import _build_per_class_opts, train_pass_minibatch  # noqa: E402
from scripts.run_r14_cifar10h_mechanisms import T_CURVE, score_diff_matched  # noqa: E402
from scripts.train_r15_backbone2 import OUT_PT as BB2_PT, build_backbone2  # noqa: E402
from scripts.train_r17_2x2_backbones import MAE_IN1K_PT  # noqa: E402
from scripts.train_r18_priors import (  # noqa: E402
    DAE_CIF45K_PT,
    DIFF_CIF45K_PT,
    VAE_IN1K_PT,
    ResidualVAE,
)


# -------------------- 1. Non-Denoising VAE Per-Class Rank-8 LoRA --------------------
class PerClassVAELoRA(nn.Module):
    def __init__(self, vae: ResidualVAE, n_classes: int = 10, rank: int = 8):
        super().__init__()
        self.n_classes = n_classes
        self.rank = rank
        w = vae.width
        n_blks = len(vae.enc_blocks) + len(vae.dec_blocks)
        self.loras = nn.ModuleList()
        for _ in range(n_classes):
            cl = nn.ModuleList()
            for _b in range(n_blks * 2):
                la = nn.Linear(w, rank, bias=False)
                lb = nn.Linear(rank, w, bias=False)
                nn.init.normal_(la.weight, std=0.02)
                nn.init.zeros_(lb.weight)
                cl.append(nn.ModuleList([la, lb]))
            self.loras.append(cl)

    def forward_class(self, vae: ResidualVAE, x: torch.Tensor, ci: int, eps: torch.Tensor):
        cl = self.loras[ci]
        h = vae.enc_in(x)
        idx = 0
        for blk in vae.enc_blocks:
            u1_in = blk.act(blk.norm1(h))
            la1, lb1 = cl[idx]; idx += 1
            u1 = blk.lin1(u1_in) + lb1(la1(u1_in))
            u2_in = blk.act(blk.norm2(u1))
            la2, lb2 = cl[idx]; idx += 1
            u2 = blk.lin2(u2_in) + lb2(la2(u2_in))
            h = h + u2
        h = nn.functional.silu(vae.enc_norm(h))
        mu = vae.fc_mu(h)
        logvar = vae.fc_logvar(h).clamp(-10.0, 4.0)
        z = mu + torch.exp(0.5 * logvar) * eps
        hd = vae.dec_in(z)
        for blk in vae.dec_blocks:
            u1_in = blk.act(blk.norm1(hd))
            la1, lb1 = cl[idx]; idx += 1
            u1 = blk.lin1(u1_in) + lb1(la1(u1_in))
            u2_in = blk.act(blk.norm2(u1))
            la2, lb2 = cl[idx]; idx += 1
            u2 = blk.lin2(u2_in) + lb2(la2(u2_in))
            hd = hd + u2
        x_hat = vae.dec_out(nn.functional.silu(vae.dec_norm(hd)))
        return x_hat, mu, logvar


def train_and_score_vae_lora(
    vae: ResidualVAE,
    Z_tr_t: torch.Tensor,
    y_tr: np.ndarray,
    Z_te_t: torch.Tensor,
    dev: torch.device,
    seed: int,
    bpc: int,
) -> dict[str, np.ndarray]:
    adapter = PerClassVAELoRA(vae, n_classes=10, rank=8).to(dev)
    opts = [torch.optim.AdamW(adapter.loras[c].parameters(), lr=3e-4, weight_decay=0.0) for c in range(10)]
    g = torch.Generator(device=dev).manual_seed(seed + 888)
    pass_rng = np.random.default_rng(seed + 55555)
    cls_idx = [np.where(y_tr == c)[0].copy() for c in range(10)]
    bf_en = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    n_draws = 16
    beta_kl = 1e-3
    wd = 1e-4

    def _step(xb: torch.Tensor, ci: int):
        B, D = xb.shape
        x_rep = xb.unsqueeze(1).expand(B, n_draws, D).reshape(B * n_draws, D)
        eps = torch.randn((B * n_draws, vae.latent_dim), device=dev, generator=g)
        opts[ci].zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
            x_hat, mu, logvar = adapter.forward_class(vae, x_rep, ci, eps)
            rec = ((x_hat.float() - x_rep.float()) ** 2).mean()
            kl = -0.5 * (1.0 + logvar.float() - mu.float().pow(2) - logvar.float().exp()).mean()
            l2 = sum((p ** 2).sum() for p in adapter.loras[ci].parameters())
            loss = rec + beta_kl * kl + wd * l2
        loss.backward()
        opts[ci].step()

    adapter.train()
    for p_idx in range(1, 65):
        if p_idx == 1:
            for i in range(len(Z_tr_t)):
                _step(Z_tr_t[i:i + 1], int(y_tr[i]))
        else:
            for ci in range(10):
                pass_rng.shuffle(cls_idx[ci])
            n_steps = max(1, math.ceil(max(len(ix) for ix in cls_idx) / bpc))
            for st in range(n_steps):
                for ci in pass_rng.permutation(10):
                    ci_i = int(ci)
                    sl = cls_idx[ci_i][st * bpc:(st + 1) * bpc]
                    if len(sl) == 0:
                        continue
                    _step(Z_tr_t[sl], ci_i)

    # Score with 64 shared latent draws (ZERO input noise/masking!)
    adapter.eval()
    N, D = Z_te_t.shape
    sc_elbo = np.zeros((N, 10), dtype=np.float32)
    sc_rec = np.zeros((N, 10), dtype=np.float32)
    ge = torch.Generator(device=dev).manual_seed(seed * 1009 + 41)
    batch = 256
    with torch.no_grad():
        for start in range(0, N, batch):
            zb = Z_te_t[start:start + batch]
            B = zb.shape[0]
            eps64 = torch.randn((B, 64, vae.latent_dim), device=dev, generator=ge)
            for ci in range(10):
                rec_acc = torch.zeros((B,), device=dev, dtype=torch.float32)
                kl_acc = torch.zeros((B,), device=dev, dtype=torch.float32)
                for ck in range(2):
                    ep_c = eps64[:, ck * 32:(ck + 1) * 32, :].reshape(B * 32, vae.latent_dim)
                    x_in = zb.unsqueeze(1).expand(B, 32, D).reshape(B * 32, D)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                        xh, mu, lv = adapter.forward_class(vae, x_in, ci, ep_c)
                    rec_c = ((xh.float() - x_in.float()) ** 2).reshape(B, 32, D).mean(dim=(1, 2))
                    kl_c = (-0.5 * (1.0 + lv.float() - mu.float().pow(2) - lv.float().exp())).reshape(B, 32, vae.latent_dim).mean(dim=(1, 2))
                    rec_acc += 0.5 * rec_c
                    kl_acc += 0.5 * kl_c
                sc_rec[start:start + B, ci] = (-256.0 * rec_acc).cpu().numpy()
                sc_elbo[start:start + B, ci] = (-256.0 * (rec_acc + beta_kl * kl_acc)).cpu().numpy()
    del adapter
    torch.cuda.empty_cache()
    return {"vae_in1k_p64_elbo": sc_elbo, "vae_in1k_p64_recon": sc_rec}


# -------------------- 2. DDAE Intermediate-Layer x t Probes (Xiang et al., ICCV 2023) --------------------
@torch.no_grad()
def extract_ddae_hidden(
    base_mlp: nn.Module,
    ac: torch.Tensor,
    Z_t: torch.Tensor,
    t_val: int,
    block_indices: list[int],
    n_draws: int,
    seed: int,
) -> dict[int, np.ndarray]:
    """Extract frozen unconditional SimpleMLP intermediate hidden states at block_indices and timestep t_val."""
    from rdm.modules.diffusionmodules.util import timestep_embedding

    dev = Z_t.device
    N, D = Z_t.shape
    width = base_mlp.model_channels
    out = {bi: np.zeros((N, width), dtype=np.float32) for bi in block_indices}
    bf_en = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    g = torch.Generator(device=dev).manual_seed(seed + t_val * 31)
    draws = 1 if t_val == 0 else n_draws
    batch = 512

    for start in range(0, N, batch):
        zb = Z_t[start:start + batch]
        B = zb.shape[0]
        acc = {bi: torch.zeros((B, width), device=dev, dtype=torch.float32) for bi in block_indices}
        for _ in range(draws):
            if t_val == 0:
                zin = zb
            else:
                ab = ac[t_val]
                eps = torch.randn(zb.shape, device=dev, generator=g)
                zin = ab.sqrt() * zb + (1.0 - ab).sqrt() * eps
            tvec = torch.full((B,), t_val, device=dev, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                h = base_mlp.input_proj(zin)
                te = base_mlp.time_embed(timestep_embedding(tvec, width, repeat_only=False))
                for bi, blk in enumerate(base_mlp.res_blocks):
                    x_in = blk.in_layers[1](blk.in_layers[0](h))
                    u = blk.in_layers[2](x_in) + blk.emb_layers(te)
                    u_out = blk.out_layers[3](blk.out_layers[2](blk.out_layers[1](blk.out_layers[0](u))))
                    h = h + u_out
                    if bi in acc:
                        acc[bi] += h.float() / draws
        for bi in block_indices:
            out[bi][start:start + B] = acc[bi].cpu().numpy()
    return out


def _ridge_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float) -> np.ndarray:
    """Closed-form standardized Ridge linear probe (10-way one-hot targets)."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    A = ((X_tr - mu) / sd).astype(np.float64)
    B = ((X_te - mu) / sd).astype(np.float64)
    Y = np.eye(10, dtype=np.float64)[y_tr]
    N, F = A.shape
    # Dual solve when F > N (faster & exact!)
    if F > N:
        K = A @ A.T + lam * np.eye(N)
        alpha = np.linalg.solve(K, Y)
        W = A.T @ alpha
    else:
        W = np.linalg.solve(A.T @ A + lam * np.eye(F), A.T @ Y)
    return (B @ W).astype(np.float32)


def _train_pca_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    wd: float,
    dev: torch.device,
    seed: int,
    bpc: int,
) -> np.ndarray:
    """Train 64-pass 1-hidden-layer MLP (in -> 128 -> 10, exact same protocol as baseline MLP)."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    A = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(dev)
    B = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(dev)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(dev)

    torch.manual_seed(seed + 19)
    net = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()
    pass_rng = np.random.default_rng(seed + 55555)
    cls_idx = [np.where(y_tr == c)[0].copy() for c in range(10)]

    net.train()
    for p_idx in range(1, 65):
        if p_idx == 1:
            for i in range(len(A)):
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(net(A[i:i + 1]), yt[i:i + 1])
                loss.backward()
                opt.step()
        else:
            for ci in range(10):
                pass_rng.shuffle(cls_idx[ci])
            n_steps = max(1, math.ceil(max(len(ix) for ix in cls_idx) / bpc))
            for st in range(n_steps):
                batch_ix = []
                for ci in pass_rng.permutation(10):
                    sl = cls_idx[int(ci)][st * bpc:(st + 1) * bpc]
                    if len(sl) > 0:
                        batch_ix.append(sl)
                if not batch_ix:
                    continue
                ix = np.concatenate(batch_ix)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(net(A[ix]), yt[ix])
                loss.backward()
                opt.step()
    net.eval()
    with torch.no_grad():
        logits = net(B).cpu().numpy().astype(np.float32)
    del net
    return logits


def run_ddae_probes(
    base_mlp: nn.Module,
    ac: torch.Tensor,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te: np.ndarray,
    block_indices: list[int],
    p_hum: np.ndarray,
    mean_z_rt: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    dev: torch.device,
    seed: int,
    bpc: int,
    tag: str,
) -> tuple[dict[str, np.ndarray], dict]:
    Z_tr_t = torch.from_numpy(Z_tr).to(dev)
    Z_te_t = torch.from_numpy(Z_te).to(dev)
    t_grid = (0, 20, 100, 300)
    lam_grid = (10.0, 100.0, 1000.0, 10000.0)

    best_h = (1e9, None, None)
    best_zh = (1e9, None, None)
    saved_h_tr, saved_h_te = {}, {}

    for tv in t_grid:
        htr_map = extract_ddae_hidden(base_mlp, ac, Z_tr_t, tv, block_indices, n_draws=8, seed=seed)
        hte_map = extract_ddae_hidden(base_mlp, ac, Z_te_t, tv, block_indices, n_draws=8, seed=seed + 7)
        for bi in block_indices:
            Htr, Hte = htr_map[bi], hte_map[bi]
            saved_h_tr[(bi, tv)] = Htr
            saved_h_te[(bi, tv)] = Hte
            ZHtr = np.concatenate([Z_tr, Htr], axis=1)
            ZHte = np.concatenate([Z_te, Hte], axis=1)
            for lam in lam_grid:
                sc_h = _ridge_probe(Htr, y_tr, Hte, lam)
                mh, _, _ = _calibrate_and_metrics(sc_h, p_hum, mean_z_rt, y_te, val_idx, test_idx)
                if mh["val_human_ce"] < best_h[0]:
                    best_h = (mh["val_human_ce"], (bi, tv, lam), sc_h)
                sc_zh = _ridge_probe(ZHtr, y_tr, ZHte, lam)
                mzh, _, _ = _calibrate_and_metrics(sc_zh, p_hum, mean_z_rt, y_te, val_idx, test_idx)
                if mzh["val_human_ce"] < best_zh[0]:
                    best_zh = (mzh["val_human_ce"], (bi, tv, lam), sc_zh)

    # PCA-reduced MLP on [z, PCA_k(h)] over top (block, t) candidates (val-best zh, val-best h, and (last, t=100))
    cand_bt = list(dict.fromkeys([best_zh[1][:2], best_h[1][:2], (block_indices[-1], 100)]))
    best_mlp = (1e9, None, None)
    for bi, tv in cand_bt:
        Htr = saved_h_tr[(bi, tv)].astype(np.float64)
        Hte = saved_h_te[(bi, tv)].astype(np.float64)
        mu = Htr.mean(axis=0, keepdims=True)
        sd = Htr.std(axis=0, keepdims=True) + 1e-6
        Htr_s, Hte_s = (Htr - mu) / sd, (Hte - mu) / sd
        _, _, Vt = np.linalg.svd(Htr_s, full_matrices=False)
        for k in (64, 128, 256):
            kk = min(k, Vt.shape[0])
            Ptr = (Htr_s @ Vt[:kk].T).astype(np.float32)
            Pte = (Hte_s @ Vt[:kk].T).astype(np.float32)
            Xtr_c = np.concatenate([Z_tr, Ptr], axis=1)
            Xte_c = np.concatenate([Z_te, Pte], axis=1)
            for wd in (1e-3, 1e-2, 3e-2, 1e-1, 3e-1):
                sc_m = _train_pca_mlp(Xtr_c, y_tr, Xte_c, wd, dev, seed, bpc)
                mm, _, _ = _calibrate_and_metrics(sc_m, p_hum, mean_z_rt, y_te, val_idx, test_idx)
                if mm["val_human_ce"] < best_mlp[0]:
                    best_mlp = (mm["val_human_ce"], (bi, tv, k, wd), sc_m)

    scores = {
        f"ddae_{tag}_lin_h": best_h[2],
        f"ddae_{tag}_lin_zh": best_zh[2],
        f"ddae_{tag}_mlp_val": best_mlp[2],
    }
    meta = {
        f"ddae_{tag}_lin_h_cfg": {"block": best_h[1][0], "t": best_h[1][1], "lam": best_h[1][2], "val_ce": round(best_h[0], 5)},
        f"ddae_{tag}_lin_zh_cfg": {"block": best_zh[1][0], "t": best_zh[1][1], "lam": best_zh[1][2], "val_ce": round(best_zh[0], 5)},
        f"ddae_{tag}_mlp_cfg": {"block": best_mlp[1][0], "t": best_mlp[1][1], "pca_k": best_mlp[1][2], "wd": best_mlp[1][3], "val_ce": round(best_mlp[0], 5)},
    }
    return scores, meta


# -------------------- 3. Discriminative LoRA + CE Fine-Tuning on Frozen Backbone --------------------
class SharedDiscrimLoRAHead(nn.Module):
    """Exact discriminative twin: shared rank-8 LoRA on frozen SimpleMLP + 10-way linear CE head."""

    def __init__(self, base_mlp: nn.Module, n_classes: int = 10, rank: int = 8):
        super().__init__()
        self.rank = rank
        self.loras = nn.ModuleList()
        for blk in base_mlp.res_blocks:
            for lin in (blk.in_layers[2], blk.out_layers[3]):
                la = nn.Linear(lin.in_features, rank, bias=False)
                lb = nn.Linear(rank, lin.out_features, bias=False)
                nn.init.normal_(la.weight, std=0.02)
                nn.init.zeros_(lb.weight)
                self.loras.append(nn.ModuleList([la, lb]))
        self.head_norm = nn.LayerNorm(base_mlp.model_channels)
        self.head = nn.Linear(base_mlp.model_channels, n_classes)

    def forward(self, base_mlp: nn.Module, z_in: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        from rdm.modules.diffusionmodules.util import timestep_embedding

        h = base_mlp.input_proj(z_in)
        te = base_mlp.time_embed(timestep_embedding(t, base_mlp.model_channels, repeat_only=False))
        for i, blk in enumerate(base_mlp.res_blocks):
            x_in = blk.in_layers[1](blk.in_layers[0](h))
            la_in, lb_in = self.loras[2 * i]
            la_out, lb_out = self.loras[2 * i + 1]
            u = blk.in_layers[2](x_in) + lb_in(la_in(x_in)) + blk.emb_layers(te)
            u_mid = blk.out_layers[2](blk.out_layers[1](blk.out_layers[0](u)))
            u_out = blk.out_layers[3](u_mid) + lb_out(la_out(u_mid))
            h = h + u_out
        return self.head(nn.functional.silu(self.head_norm(h)))


def run_lora_ce_finetune(
    base_mlp: nn.Module,
    ac: torch.Tensor,
    Z_tr_t: torch.Tensor,
    y_tr: np.ndarray,
    Z_te_t: torch.Tensor,
    t_val: int,
    p_hum: np.ndarray,
    mean_z_rt: np.ndarray,
    y_te: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    dev: torch.device,
    seed: int,
    bpc: int,
) -> tuple[np.ndarray, dict]:
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(dev)
    bf_en = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    loss_fn = nn.CrossEntropyLoss()
    best = (1e9, None, None)

    for wd in (1e-3, 1e-2, 3e-2, 1e-1):
        torch.manual_seed(seed + 101 + t_val)
        model = SharedDiscrimLoRAHead(base_mlp, n_classes=10, rank=8).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=wd)
        g = torch.Generator(device=dev).manual_seed(seed + 303 + t_val)
        pass_rng = np.random.default_rng(seed + 55555)
        cls_idx = [np.where(y_tr == c)[0].copy() for c in range(10)]

        def _step_ix(ix_np):
            xb = Z_tr_t[ix_np]
            yb = yt[ix_np]
            B = xb.shape[0]
            if t_val == 0:
                zin = xb
            else:
                ab = ac[t_val]
                zin = ab.sqrt() * xb + (1.0 - ab).sqrt() * torch.randn(xb.shape, device=dev, generator=g)
            tv = torch.full((B,), t_val, device=dev, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                logits = model(base_mlp, zin, tv)
                loss = loss_fn(logits.float(), yb)
            loss.backward()
            opt.step()

        model.train()
        for p_idx in range(1, 65):
            if p_idx == 1:
                for i in range(len(Z_tr_t)):
                    _step_ix(np.array([i]))
            else:
                for ci in range(10):
                    pass_rng.shuffle(cls_idx[ci])
                n_steps = max(1, math.ceil(max(len(ix) for ix in cls_idx) / bpc))
                for st in range(n_steps):
                    bix = []
                    for ci in pass_rng.permutation(10):
                        sl = cls_idx[int(ci)][st * bpc:(st + 1) * bpc]
                        if len(sl) > 0:
                            bix.append(sl)
                    if bix:
                        _step_ix(np.concatenate(bix))

        model.eval()
        N = len(Z_te_t)
        sc = np.zeros((N, 10), dtype=np.float32)
        ge = torch.Generator(device=dev).manual_seed(seed * 1009 + 61 + t_val)
        n_eval = 1 if t_val == 0 else 16
        with torch.no_grad():
            for start in range(0, N, 512):
                zb = Z_te_t[start:start + 512]
                B = zb.shape[0]
                acc = torch.zeros((B, 10), device=dev, dtype=torch.float32)
                tv = torch.full((B,), t_val, device=dev, dtype=torch.long)
                for _ in range(n_eval):
                    if t_val == 0:
                        zin = zb
                    else:
                        ab = ac[t_val]
                        zin = ab.sqrt() * zb + (1.0 - ab).sqrt() * torch.randn(zb.shape, device=dev, generator=ge)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf_en):
                        acc += model(base_mlp, zin, tv).float() / n_eval
                sc[start:start + B] = acc.cpu().numpy()

        m, _, _ = _calibrate_and_metrics(sc, p_hum, mean_z_rt, y_te, val_idx, test_idx)
        if m["val_human_ce"] < best[0]:
            best = (m["val_human_ce"], wd, sc)
        del model
        torch.cuda.empty_cache()

    return best[2], {"t": t_val, "best_wd": best[1], "val_ce": round(best[0], 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["online_500", "online_2000"], required=True)
    ap.add_argument("--seed_idx", type=int, required=True)
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--out_meta", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z = np.load(CACHE_PATH)
    Z_pool, y_pool = z["Z_tr"].astype(np.float32), z["y_tr"].astype(np.int64)
    Z_te, y_te = z["Z_te"].astype(np.float32), z["y_te"].astype(np.int64)
    hc = z["human_counts"].astype(np.float64)
    p_hum = hc / np.maximum(hc.sum(axis=1, keepdims=True), 1.0)
    mean_z_rt = np.load(RT_CLEAN_PATH)["mean_z_log_rt"].astype(np.float64)

    rng_sp = np.random.default_rng(42)
    val_idx, test_idx = [], []
    for c in range(10):
        idx = np.where(y_te == c)[0]
        rng_sp.shuffle(idx)
        val_idx.append(idx[:200])
        test_idx.append(idx[200:])
    val_idx = np.concatenate(val_idx)
    test_idx = np.concatenate(test_idx)

    if args.regime == "online_500":
        n_per_class, seed_base, bpc = 50, 95000, 5
    else:
        n_per_class, seed_base, bpc = 200, 96000, 10

    s = args.seed_idx
    seed = seed_base + s
    rng = np.random.default_rng(seed)
    sel = np.concatenate([rng.choice(np.where(y_pool == c)[0], size=n_per_class, replace=False) for c in range(10)])
    rng.shuffle(sel)
    Z_tr, y_tr = Z_pool[sel], y_pool[sel]
    Z_tr_t = torch.from_numpy(Z_tr).to(dev)
    Z_te_t = torch.from_numpy(Z_te).to(dev)

    rdm_eps, _ = load_rcg(dev, verbose=False)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    rcg_mlp = rdm_eps.mlp.eval()
    for p in rcg_mlp.parameters():
        p.requires_grad_(False)

    scores: dict[str, np.ndarray] = {}
    meta: dict = {"regime": args.regime, "seed_idx": s, "seed": seed}

    # --- A. RCG Discriminative Controls (DDAE Probes + LoRA+CE Fine-Tuning) ---
    ta = time.time()
    sc_ddae_rcg, m_ddae_rcg = run_ddae_probes(
        rcg_mlp, ac, Z_tr, y_tr, Z_te, [2, 5, 8, 11],
        p_hum, mean_z_rt, y_te, val_idx, test_idx, dev, seed, bpc, "rcg",
    )
    scores.update(sc_ddae_rcg)
    meta.update(m_ddae_rcg)
    for tv in (0, 100):
        sc_lc, m_lc = run_lora_ce_finetune(
            rcg_mlp, ac, Z_tr_t, y_tr, Z_te_t, tv,
            p_hum, mean_z_rt, y_te, val_idx, test_idx, dev, seed, bpc,
        )
        scores[f"lora_ce_rcg_t{tv}"] = sc_lc
        meta[f"lora_ce_rcg_t{tv}"] = m_lc
    del rdm_eps, rcg_mlp
    torch.cuda.empty_cache()
    print(f"  [{args.regime} s{s}] RCG DDAE + LoRA+CE done ({time.time()-ta:.1f}s)", flush=True)

    # --- B. BB2 Discriminative Controls (DDAE Probes + LoRA+CE Fine-Tuning) ---
    tb = time.time()
    ck_bb2 = torch.load(BB2_PT, map_location="cpu", weights_only=False)
    bb2_mlp = build_backbone2(dev)
    bb2_mlp.load_state_dict(ck_bb2["ema_state_dict"])
    bb2_mlp.eval()
    for p in bb2_mlp.parameters():
        p.requires_grad_(False)
    sc_ddae_bb2, m_ddae_bb2 = run_ddae_probes(
        bb2_mlp, ac, Z_tr, y_tr, Z_te, [1, 3, 5],
        p_hum, mean_z_rt, y_te, val_idx, test_idx, dev, seed, bpc, "bb2",
    )
    scores.update(sc_ddae_bb2)
    meta.update(m_ddae_bb2)
    for tv in (0, 100):
        sc_lc, m_lc = run_lora_ce_finetune(
            bb2_mlp, ac, Z_tr_t, y_tr, Z_te_t, tv,
            p_hum, mean_z_rt, y_te, val_idx, test_idx, dev, seed, bpc,
        )
        scores[f"lora_ce_bb2_t{tv}"] = sc_lc
        meta[f"lora_ce_bb2_t{tv}"] = m_lc
    del bb2_mlp
    torch.cuda.empty_cache()
    print(f"  [{args.regime} s{s}] BB2 DDAE + LoRA+CE done ({time.time()-tb:.1f}s)", flush=True)

    # --- C. Disjoint 45k CIFAR Diffusion ---
    tc = time.time()
    ck_dc = torch.load(DIFF_CIF45K_PT, map_location="cpu", weights_only=False)
    bb_dc = build_backbone2(dev)
    bb_dc.load_state_dict(ck_dc["ema_state_dict"])
    bb_dc.eval()
    for p in bb_dc.parameters():
        p.requires_grad_(False)
    learner = ConditionalRDMLearner(
        bb_dc, ac, CLASS_NAMES, dev,
        shared_backbone=False, rank=8, use_t_mod=True,
        lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4,
        alpha_diff=1.0, beta_post=0.0, alpha_null=0.0,
        score_scale=256.0, score_reduction="mean", eval_fp32=True, seed=seed,
    )
    pass_rng = np.random.default_rng(seed + 55555)
    per_cls_opts = _build_per_class_opts(learner)
    for p_idx in range(1, 65):
        if p_idx == 1:
            for i in range(len(Z_tr)):
                learner.study(Z_tr_t[i], CLASS_NAMES[int(y_tr[i])], lab_context=False)
        else:
            train_pass_minibatch(learner, per_cls_opts, Z_tr_t, y_tr, pass_rng, batch_per_class=bpc)
    d_sc = score_diff_matched(learner, Z_te_t, t_grid=T_CURVE, n_eps=64, batch=256, seed=seed, use_bf16=True)
    for tv in T_CURVE:
        scores[f"diff_cif45k_p64_t{tv}"] = d_sc[tv].astype(np.float32)
    del learner, bb_dc
    torch.cuda.empty_cache()
    print(f"  [{args.regime} s{s}] diff_cif45k P=64 done ({time.time()-tc:.1f}s)", flush=True)

    # --- D. Disjoint 45k CIFAR DAE & ImageNet-50k DAE (all 5+5 seeds) ---
    td = time.time()
    for pref, pt_path in (("dae_cif45k", DAE_CIF45K_PT), ("dae_in1k", MAE_IN1K_PT)):
        ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        bb = build_backbone2(dev)
        bb.load_state_dict(ck["ema_state_dict"])
        bb.eval()
        for p in bb.parameters():
            p.requires_grad_(False)
        scores.update(train_and_score_mae_lora(bb, ac, Z_tr_t, y_tr, Z_te_t, dev, seed, bpc, prefix=pref))
        del bb
        torch.cuda.empty_cache()
    print(f"  [{args.regime} s{s}] dae_cif45k + dae_in1k P=64 done ({time.time()-td:.1f}s)", flush=True)

    # --- E. Non-Denoising VAE-In1k (0 input noise/masking!) ---
    te = time.time()
    ck_v = torch.load(VAE_IN1K_PT, map_location="cpu", weights_only=False)
    vae = ResidualVAE(in_dim=256, width=768, latent_dim=128, n_blocks=3).to(dev)
    vae.load_state_dict(ck_v["ema_state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    scores.update(train_and_score_vae_lora(vae, Z_tr_t, y_tr, Z_te_t, dev, seed, bpc))
    del vae
    torch.cuda.empty_cache()
    print(f"  [{args.regime} s{s}] vae_in1k P=64 done ({time.time()-te:.1f}s)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez_compressed(args.out_npz, **scores)
    meta["elapsed_sec"] = round(time.time() - t0, 1)
    with open(args.out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {args.out_npz} ({len(scores)} arrays) in {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
