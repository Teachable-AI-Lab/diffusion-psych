"""Track 2A: Flagship Naturalistic Category-Learning Suite on Varied ImageNet Photographs.

Evaluates ONE SINGLE fixed, unhacked End-to-End Representation Diffusion Model
(pretrained unconditional RCG prior theta_0 + per-concept LoRA rank=2, lr=3e-4, prior_wd=1e-3,
native x0-denoising loss, pure density readout; ZERO BandTokenModel, ZERO split tokens)
side-by-side with Continuous Cobweb (neurosymbolic counterpart), GCM, Prototype, and
Discriminative MLP on the EXACT SAME 256-d RCG embeddings of never-repeated ImageNet photographs:

  Exp 2.1: Smith & Minda (1998) Prototype-to-Exemplar Transition (N=16, VARIED ImageNet)
           + Controls: LS (no exceptions), Shuffled labels, Untrained prior, Zero-added-param direct_ft
           + Glass-box: Per-noise-level spectral wave + Dynamic mode-hierarchy extraction (seg 1, 5, 10)
  Exp 2.2: Hayes-Roth & Hayes-Roth (1977) Central Tendency & Frequency Dissociation (N=24, ImageNet)
           (Classification accuracy vs Recognition PMI = log p(z|lab) - log p_theta0(z))
  Exp 2.3: Homa & Vosburgh (1976) Category Size (3/6/9) x Distortion Gradient (N=24, VARIED ImageNet)
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import zw_core  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from dpsych.rdm_learner import EndToEndRDMLearner, _amp_dtype  # noqa: E402

dev = torch.device("cuda")
AMP = _amp_dtype(dev)

# Registered single learner hyperparameters — NEVER tuned per experiment!
RDM_KW = dict(
    rank=2,
    lr=3e-4,
    k_steps=1,
    n_noise=32,
    prior_wd=1e-3,
    optim="adam",
    t_min=50,
    t_max=900,
    t_eval=(100, 200, 300, 400, 500, 600, 700, 800),
    readout="x0",
    n_eps=3,
)


# ---------------- Direct-FT (zero added params) control for SM98 ----------------
class DirectFTRDMLearner:
    """Zero added parameters: direct copy of pretrained unconditional RDM per category,
    fine-tuned with native x0-loss + L2 prior anchor lambda ||theta - theta_0||^2."""

    def __init__(self, base_mlp, ac, labels, lr=3e-5, prior_wd=1e-4, n_noise=32,
                 t_eval=(100, 200, 300, 400, 500, 600, 700, 800), n_eps=3, seed=0):
        self.labels = list(labels)
        self.ac = ac.to(dev)
        self.n_noise = n_noise
        self.prior_wd = prior_wd
        self.t_eval = torch.tensor(t_eval, device=dev, dtype=torch.long)
        self.n_eps = n_eps
        self.models = {l: copy.deepcopy(base_mlp).to(dev).train().requires_grad_(True) for l in self.labels}
        self.inits = {l: [p.detach().clone() for p in m.parameters()] for l, m in self.models.items()}
        self.opts = {l: torch.optim.Adam(m.parameters(), lr=lr) for l, m in self.models.items()}
        self.g = torch.Generator(device=dev).manual_seed(seed)
        self.seed = seed
        self.n_calls = 0

    def study(self, z, label, **_):
        z = z.to(dev, dtype=torch.float32).reshape(-1)
        m, opt, init = self.models[label], self.opts[label], self.inits[label]
        z_b = z.unsqueeze(0).expand(self.n_noise, -1)
        t = torch.randint(50, 900, (self.n_noise,), device=dev, generator=self.g)
        ab = self.ac[t].unsqueeze(1)
        eps = torch.randn(z_b.shape, device=dev, generator=self.g)
        zt = ab.sqrt() * z_b + (1.0 - ab).sqrt() * eps
        ctx = torch.zeros(self.n_noise, 1, 512, device=dev)
        with torch.autocast("cuda", dtype=AMP, enabled=AMP != torch.float32):
            z0_hat = m(zt[:, :, None, None], t, context=ctx).squeeze(-1).squeeze(-1)
            loss = ((z0_hat - z_b) ** 2).mean()
            if self.prior_wd > 0:
                loss = loss + self.prior_wd * sum(((p - p0) ** 2).sum() for p, p0 in zip(m.parameters(), init))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    @torch.no_grad()
    def classify(self, Z, **_):
        self.n_calls += 1
        g = torch.Generator(device=dev).manual_seed(self.seed * 100003 + self.n_calls)
        Z = Z.to(dev, dtype=torch.float32)
        B, S = Z.shape[0], len(self.t_eval)
        ab = self.ac[self.t_eval].view(1, S, 1)
        scores = torch.zeros(len(self.labels), B, device=dev)
        for _ in range(self.n_eps):
            eps = torch.randn((B, S, Z.shape[1]), device=dev, generator=g)
            zt = ab.sqrt() * Z.unsqueeze(1) + (1.0 - ab).sqrt() * eps
            flat_zt = zt.reshape(B * S, -1)
            flat_t = self.t_eval.repeat(B)
            flat_z = Z.unsqueeze(1).expand(B, S, -1).reshape(B * S, -1)
            ctx = torch.zeros(B * S, 1, 512, device=dev)
            for li, lab in enumerate(self.labels):
                with torch.autocast("cuda", dtype=AMP, enabled=AMP != torch.float32):
                    z0_hat = self.models[lab](flat_zt[:, :, None, None], flat_t, context=ctx).squeeze(-1).squeeze(-1).float()
                scores[li] -= 0.5 * ((z0_hat - flat_z) ** 2).sum(1).reshape(B, S).mean(1)
        return torch.softmax((scores / self.n_eps).T, dim=-1).cpu().numpy()


# ---------------- Continuous Cobweb (Neurosymbolic Counterpart) ----------------
class ContinuousCobwebEmb:
    """Hierarchical Gaussian Cobweb (McKusick & Thompson 1990; Wang et al. 2609.13047; MacLellan et al. 2603.29895)
    operating on the exact same 256-d RCG embeddings. Incremental tree maximizing continuous Category Utility
    I(Z, L; C), with count-dependent Bayesian prior smoothing (prior_n pseudo-observations toward global prior)
    and best-first PMI expansion readout."""

    class Node:
        __slots__ = ("n", "sum_z", "sum_z2", "lab_counts", "children", "parent")

        def __init__(self, D, L, parent=None):
            self.n = 0.0
            self.sum_z = np.zeros(D, dtype=np.float64)
            self.sum_z2 = np.zeros(D, dtype=np.float64)
            self.lab_counts = np.zeros(L, dtype=np.float64)
            self.children = []
            self.parent = parent

        def update(self, z, yi):
            self.n += 1.0
            self.sum_z += z
            self.sum_z2 += z * z
            self.lab_counts[yi] += 1.0

        def mean_var(self, prior_n, mu0, var0):
            n = self.n
            mu = (self.sum_z + prior_n * mu0) / (n + prior_n)
            # Pooled sum of squares with prior
            ss_data = np.maximum(self.sum_z2 - (self.sum_z ** 2) / max(n, 1e-12), 0.0)
            mean_data = self.sum_z / max(n, 1e-12)
            ss = ss_data + n * (mean_data - mu) ** 2 + prior_n * (var0 + (mu0 - mu) ** 2)
            var = ss / (n + prior_n) + 1e-3
            return mu, var

        def entropy(self, prior_n, mu0, var0, label_w):
            _, var = self.mean_var(prior_n, mu0, var0)
            hz = 0.5 * np.log(2.0 * math.pi * math.e * var).mean()
            p_l = (self.lab_counts + 1.0) / (self.n + len(self.lab_counts))
            hl = -(p_l * np.log(p_l)).sum()
            return hz + label_w * hl

    def __init__(self, labels, D=256, prior_n=8.0, label_w=0.5, max_children=4, max_depth=6, max_nodes=60):
        self.labels = list(labels)
        self.D, self.L = D, len(labels)
        self.prior_n = prior_n
        self.label_w = label_w
        self.max_children = max_children
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.mu0 = np.zeros(D, dtype=np.float64)
        self.var0 = np.ones(D, dtype=np.float64)
        self.root = self.Node(D, self.L)

    def _cu_gain(self, parent, z, yi, target_idx):
        """Approximate Category Utility H(parent) - sum_k p(c_k) H(c_k) after inserting (z, yi)."""
        tot = parent.n + 1.0
        # Compute child entropies
        h_sum = 0.0
        for ci, ch in enumerate(parent.children):
            if ci == target_idx:
                n_new = ch.n + 1.0
                sz = ch.sum_z + z; sz2 = ch.sum_z2 + z * z
                lc = ch.lab_counts.copy(); lc[yi] += 1.0
                mu = (sz + self.prior_n * self.mu0) / (n_new + self.prior_n)
                ss_d = np.maximum(sz2 - (sz ** 2) / n_new, 0.0)
                md = sz / n_new
                var = (ss_d + n_new * (md - mu) ** 2 + self.prior_n * (self.var0 + (self.mu0 - mu) ** 2)) / (n_new + self.prior_n) + 1e-3
                hz = 0.5 * np.log(2.0 * math.pi * math.e * var).mean()
                pl = (lc + 1.0) / (n_new + self.L)
                hl = -(pl * np.log(pl)).sum()
                h_sum += (n_new / tot) * (hz + self.label_w * hl)
            else:
                h_sum += (ch.n / tot) * ch.entropy(self.prior_n, self.mu0, self.var0, self.label_w)
        if target_idx == -1:  # new child
            tmp = self.Node(self.D, self.L)
            tmp.update(z, yi)
            h_sum += (1.0 / tot) * tmp.entropy(self.prior_n, self.mu0, self.var0, self.label_w)
        return -h_sum

    def study(self, z, label, **_):
        zn = z.detach().cpu().numpy().reshape(-1).astype(np.float64)
        yi = self.labels.index(label)
        cur = self.root
        for depth in range(self.max_depth):
            cur.update(zn, yi)
            if cur.n == 1.0:
                break
            if not cur.children:
                if cur.n >= 2.0:
                    # Create two children: existing summary & new
                    c1 = self.Node(self.D, self.L, cur)
                    c1.n = cur.n - 1.0
                    c1.sum_z = cur.sum_z - zn
                    c1.sum_z2 = cur.sum_z2 - zn * zn
                    c1.lab_counts = cur.lab_counts.copy()
                    c1.lab_counts[yi] -= 1.0
                    c2 = self.Node(self.D, self.L, cur)
                    c2.update(zn, yi)
                    cur.children = [c1, c2]
                break
            # Choose best child vs new child by CU
            best_g, best_i = -1e18, 0
            for ci in range(len(cur.children)):
                g = self._cu_gain(cur, zn, yi, ci)
                if g > best_g:
                    best_g, best_i = g, ci
            if len(cur.children) < self.max_children:
                g_new = self._cu_gain(cur, zn, yi, -1)
                if g_new > best_g:
                    nc = self.Node(self.D, self.L, cur)
                    nc.update(zn, yi)
                    cur.children.append(nc)
                    break
            cur = cur.children[best_i]

    def _log_p_z_given_node(self, Z, node):
        mu, var = node.mean_var(self.prior_n, self.mu0, self.var0)
        # Mean per-dim log-likelihood scaled nicely (matches Bayesian Gaussian evidence)
        return -0.5 * (((Z - mu) ** 2) / var + np.log(2.0 * math.pi * var)).mean(1)

    def _collect_nodes(self):
        nodes = []
        q = [self.root]
        while q and len(nodes) < self.max_nodes:
            u = q.pop(0)
            nodes.append(u)
            q.extend(u.children)
        return nodes

    def classify(self, Z, **_):
        Zn = Z.detach().cpu().numpy().astype(np.float64)
        if self.root.n == 0:
            return np.full((len(Zn), self.L), 1.0 / self.L)
        nodes = self._collect_nodes()
        # Weight each node by mass * p(z|c) (scaled by D_eff=16 for smooth posterior matching)
        lps = np.stack([self._log_p_z_given_node(Zn, nd) * 16.0 + np.log(nd.n + 1e-6) for nd in nodes], 1)  # (B, K)
        lps -= lps.max(1, keepdims=True)
        w = np.exp(lps); w /= w.sum(1, keepdims=True)
        # Per-node smoothed label distribution (Cobweb alpha = prior_n / 4)
        alpha_l = 2.0
        P_lab = np.stack([(nd.lab_counts + alpha_l) / (nd.n + self.L * alpha_l) for nd in nodes], 0)  # (K, L)
        out = w @ P_lab
        return out / out.sum(1, keepdims=True)

    def recognize(self, Z, **_):
        Zn = Z.detach().cpu().numpy().astype(np.float64)
        if self.root.n == 0:
            return np.zeros(len(Zn))
        nodes = self._collect_nodes()
        lps = np.stack([self._log_p_z_given_node(Zn, nd) for nd in nodes], 1)
        lp0 = -0.5 * (((Zn - self.mu0) ** 2) / self.var0 + np.log(2.0 * math.pi * self.var0)).mean(1)
        return (lps.max(1) - lp0) * 16.0


# ---------------- GCM, Prototype, Discriminative MLP baselines ----------------
class EmbGCM:
    def __init__(self, labels, spec=8.0):
        self.labels, self.spec = list(labels), spec
        self.X, self.y = [], []

    def study(self, z, label, **_):
        self.X.append(z.detach().cpu().numpy().reshape(-1))
        self.y.append(self.labels.index(label))

    def classify(self, Z, **_):
        Zn = Z.detach().cpu().numpy()
        if not self.X:
            return np.full((len(Zn), len(self.labels)), 1.0 / len(self.labels))
        M = np.stack(self.X); y = np.asarray(self.y)
        d = np.sqrt(((Zn[:, None, :] - M[None]) ** 2).mean(-1))
        S = np.exp(-self.spec * d)
        ev = np.stack([S[:, y == c].sum(1) for c in range(len(self.labels))], 1) + 1e-12
        return ev / ev.sum(1, keepdims=True)

    def recognize(self, Z, **_):
        Zn = Z.detach().cpu().numpy()
        M = np.stack(self.X)
        d = np.sqrt(((Zn[:, None, :] - M[None]) ** 2).mean(-1))
        return np.log(np.exp(-self.spec * d).sum(1) + 1e-12)


class EmbProto(EmbGCM):
    def classify(self, Z, **_):
        Zn = Z.detach().cpu().numpy()
        if not self.X:
            return np.full((len(Zn), len(self.labels)), 1.0 / len(self.labels))
        M = np.stack(self.X); y = np.asarray(self.y)
        P = np.stack([M[y == c].mean(0) if (y == c).any() else np.zeros(M.shape[1]) for c in range(len(self.labels))])
        d = np.sqrt(((Zn[:, None, :] - P[None]) ** 2).mean(-1))
        S = np.exp(-self.spec * d) + 1e-12
        return S / S.sum(1, keepdims=True)

    def recognize(self, Z, **_):
        Zn = Z.detach().cpu().numpy()
        M = np.stack(self.X).mean(0, keepdims=True)
        d = np.sqrt(((Zn[:, None, :] - M[None]) ** 2).mean(-1))[:, 0]
        return -self.spec * d


class EmbMLP:
    def __init__(self, labels, lr=3e-3, seed=0):
        torch.manual_seed(seed)
        self.labels = list(labels)
        self.net = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, len(self.labels))).to(dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)

    def study(self, z, label, **_):
        y = torch.tensor([self.labels.index(label)], device=dev)
        loss = F.cross_entropy(self.net(z.to(dev).reshape(1, -1)), y)
        self.opt.zero_grad(); loss.backward(); self.opt.step()

    @torch.no_grad()
    def classify(self, Z, **_):
        return torch.softmax(self.net(Z.to(dev)), -1).cpu().numpy()

    @torch.no_grad()
    def recognize(self, Z, **_):
        return self.net(Z.to(dev)).logsumexp(-1).cpu().numpy()


def mean_ci(arr):
    arr = np.asarray(arr, dtype=float)
    m = arr.mean(0)
    se = arr.std(0, ddof=1) / math.sqrt(len(arr)) if len(arr) > 1 else np.zeros_like(m)
    return {"mean": m.tolist(), "ci95": (1.96 * se).tolist()}


def main():
    t0 = time.time()
    print("=== Track 2A: Flagship Naturalistic ImageNet Suite (ONE Fixed End-to-End RDM + 4 Baselines) ===", flush=True)
    rdm_eps, _ = load_rcg(dev, verbose=True)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    z_cache = np.load(os.path.join(ROOT, "results", "rcg_track2_pools.npz"), allow_pickle=True)
    pools = {k: z_cache[k] for k in z_cache.files}

    # Random-init SimpleMLP for Untrained-Prior control
    untrained_mlp = copy.deepcopy(rdm_eps.mlp).to(dev)
    for m in untrained_mlp.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    untrained_mlp.eval().requires_grad_(False)

    LAND = ["sports car", "jeep", "cab", "limousine", "convertible", "minivan", "pickup"]
    BOAT = ["schooner", "canoe", "speedboat", "catamaran", "yawl", "lifeboat", "container ship"]
    DOGS = ["German shepherd", "beagle", "golden retriever", "Chihuahua", "Siberian husky", "pug"]
    CATS = ["Siamese cat", "Persian cat", "tabby", "Egyptian cat", "lion", "tiger"]

    out = {"rdm_config": RDM_KW}

    # ==========================================================================
    # EXP 2.1: Smith & Minda (1998) — Varied ImageNet (N=16) + Controls + Dynamic Modes
    # ==========================================================================
    print("\n=== EXP 2.1: Smith & Minda (1998) Naturalistic Varied ImageNet (N=16) ===", flush=True)

    def run_sm98(name, make_L, n_subj=16, condition="nls", track_per_t=False, track_modes=False):
        t_s = time.time()
        all_typ, all_exc = [], []
        ts_diag = torch.tensor([100, 200, 300, 400, 500, 600, 700, 800], device=dev, dtype=torch.long)
        per_t_typ = np.zeros((10, len(ts_diag))) if track_per_t else None
        per_t_exc = np.zeros((10, len(ts_diag))) if track_per_t else None
        dyn_modes = {sg: {"exc_to_own": [], "exc_to_other": [], "typ_to_own": [], "typ_to_other": []} for sg in (1, 5, 10)}

        for s in range(n_subj):
            rng = np.random.default_rng(5000 + s)
            fA, fB = (list(rng.permutation(LAND)), list(rng.permutation(BOAT))) if s % 2 == 0 else (list(rng.permutation(DOGS)), list(rng.permutation(CATS)))
            n_per = min(len(fA), len(fB)) - 1
            if condition == "nls":
                items = ([(c, "A", "typ") for c in fA[:n_per]] + [(fB[n_per], "A", "exc")] +
                         [(c, "B", "typ") for c in fB[:n_per]] + [(fA[n_per], "B", "exc")])
            elif condition == "ls":
                items = [(c, "A", "typ") for c in fA[:n_per]] + [(c, "B", "typ") for c in fB[:n_per]]
            elif condition == "shuf":
                raw_c = fA[:n_per + 1] + fB[:n_per + 1]
                labs = ["A"] * (n_per + 1) + ["B"] * (n_per + 1)
                rng.shuffle(labs)
                items = [(c, lab, "typ") for c, lab in zip(raw_c, labs)]
            else:
                raise ValueError(condition)

            L = make_L(s, ("A", "B"))
            pr_z, pr_y, pr_k = [], [], []
            for cname, lab, kind in items:
                vz = pools[f"va::{cname}"][:6]
                pr_z.append(vz); pr_y.extend([0 if lab == "A" else 1] * len(vz)); pr_k.extend([kind] * len(vz))
            Z_pr = torch.from_numpy(np.concatenate(pr_z, 0)).to(dev, dtype=torch.float32)
            pr_y = np.array(pr_y)
            tm = np.array([k == "typ" for k in pr_k]); em = np.array([k == "exc" for k in pr_k])

            st_t, st_e = [], []
            for seg in range(10):
                for _ in range(4):
                    for idx_it in rng.permutation(len(items)):
                        cname, lab, _ = items[idx_it]
                        tp = pools[f"tr::{cname}"]
                        z = torch.from_numpy(tp[rng.integers(len(tp))]).to(dev, dtype=torch.float32)
                        L.study(z, lab, lab_context=False)
                probs = L.classify(Z_pr)
                corr = probs[np.arange(len(pr_y)), pr_y]
                st_t.append(float(corr[tm].mean()))
                st_e.append(float(corr[em].mean()) if em.any() else float("nan"))

                if track_per_t and isinstance(L, EndToEndRDMLearner):
                    for ti, tv in enumerate(ts_diag):
                        tv_i = int(tv)
                        p_t = L.classify(Z_pr, t_band=(tv_i, tv_i), n_eps=2)[np.arange(len(pr_y)), pr_y]
                        per_t_typ[seg, ti] += p_t[tm].mean() / n_subj
                        if em.any():
                            per_t_exc[seg, ti] += p_t[em].mean() / n_subj

                # Dynamic mode-hierarchy extraction (2605.07078 / 2609.13047) on first 4 subjects at seg 1, 5, 10!
                if track_modes and s < 4 and (seg + 1) in (1, 5, 10) and isinstance(L, EndToEndRDMLearner):
                    sg = seg + 1
                    # Run score ascent at t=500 (basic/subordinate boundary) under Category A & B conditional denoisers
                    tr_t = 500
                    ab_t = float(ac[tr_t])
                    Z4 = Z_pr[:, :, None, None]
                    clamp = (float(Z4.min()), float(Z4.max()))
                    g_m = torch.Generator(device=dev).manual_seed(900 + sg)
                    x_st = math.sqrt(ab_t) * Z4 + math.sqrt(1 - ab_t) * torch.randn(Z4.shape, device=dev, generator=g_m)
                    t_lab = torch.full((len(Z4),), tr_t, dtype=torch.long, device=dev)
                    modes_c = {}
                    for ci, lab in enumerate(("A", "B")):
                        ew = L.eps_adapter(lab)
                        mc, _, _ = zw_core.batched_adam_ascent(
                            ew, ew.scheduler, x_st, t_lab,
                            zw_core.make_lr_fn("adaptive", 0.3, ew.scheduler), 100,
                            batch_size=128, return_trace=True, clamp_range=clamp,
                        )
                        modes_c[ci] = mc.reshape(len(Z4), -1)  # (B, 256)
                    # Measure clean-space distance of x0 to its converged mode under OWN vs OTHER category denoiser!
                    Z_clean = Z_pr * math.sqrt(ab_t)
                    d_own = torch.norm(Z_clean - torch.where(torch.from_numpy(pr_y == 0).to(dev)[:, None], modes_c[0], modes_c[1]), dim=1).cpu().numpy()
                    d_oth = torch.norm(Z_clean - torch.where(torch.from_numpy(pr_y == 0).to(dev)[:, None], modes_c[1], modes_c[0]), dim=1).cpu().numpy()
                    dyn_modes[sg]["exc_to_own"].append(float(d_own[em].mean()))
                    dyn_modes[sg]["exc_to_other"].append(float(d_oth[em].mean()))
                    dyn_modes[sg]["typ_to_own"].append(float(d_own[tm].mean()))
                    dyn_modes[sg]["typ_to_other"].append(float(d_oth[tm].mean()))

            all_typ.append(st_t); all_exc.append(st_e)

        mt = mean_ci(all_typ)
        me = mean_ci(all_exc) if condition == "nls" else None
        print(f"  [{name:28s} | {condition:4s}] ({time.time()-t_s:5.1f}s, N={n_subj})", flush=True)
        print("    typ:", " ".join(f"{v:.2f}" for v in mt["mean"]), flush=True)
        if me is not None:
            print("    exc:", " ".join(f"{v:.2f}" for v in me["mean"]), flush=True)
            e14 = me["mean"][3] - me["mean"][0]
            e410 = me["mean"][9] - me["mean"][3]
            t14 = mt["mean"][3] - mt["mean"][0]
            print(f"    gains: typ(1->4)={t14:+.3f} | exc(1->4)={e14:+.3f} | exc(4->10)={e410:+.3f}", flush=True)
        rec = {"typ": mt, "exc": me, "n_subj": n_subj, "condition": condition}
        if track_per_t:
            rec["per_t"] = {"ts": ts_diag.cpu().tolist(), "typ": per_t_typ.tolist(), "exc": per_t_exc.tolist()}
        if track_modes:
            rec["dynamic_modes_t500"] = {sg: {k: float(np.mean(v)) for k, v in d.items()} for sg, d in dyn_modes.items()}
            print("    dynamic modes @ t=500 (dist to own vs other mode, lower=closer):", flush=True)
            for sg in (1, 5, 10):
                dm = rec["dynamic_modes_t500"][sg]
                print(f"      seg {sg:2d}: exc own={dm['exc_to_own']:.2f} vs other={dm['exc_to_other']:.2f} (gap={dm['exc_to_other']-dm['exc_to_own']:+.2f}) | "
                      f"typ own={dm['typ_to_own']:.2f} vs other={dm['typ_to_other']:.2f}", flush=True)
        return rec

    sm_res = {}
    sm_res["rdm_nls"] = run_sm98("End-to-End RDM", lambda s, l: EndToEndRDMLearner(rdm_eps.mlp, ac, l, dev, seed=s, **RDM_KW),
                                 n_subj=16, condition="nls", track_per_t=True, track_modes=True)
    sm_res["rdm_ls"] = run_sm98("End-to-End RDM (LS ctrl)", lambda s, l: EndToEndRDMLearner(rdm_eps.mlp, ac, l, dev, seed=s, **RDM_KW),
                                n_subj=16, condition="ls")
    sm_res["rdm_shuf"] = run_sm98("End-to-End RDM (Shuf ctrl)", lambda s, l: EndToEndRDMLearner(rdm_eps.mlp, ac, l, dev, seed=s, **RDM_KW),
                                  n_subj=16, condition="shuf")
    sm_res["rdm_untrained"] = run_sm98("RDM (Untrained prior)", lambda s, l: EndToEndRDMLearner(untrained_mlp, ac, l, dev, seed=s, **RDM_KW),
                                       n_subj=8, condition="nls")
    sm_res["rdm_direct_ft"] = run_sm98("RDM Direct-FT (0 params)", lambda s, l: DirectFTRDMLearner(rdm_eps.mlp, ac, l, seed=s),
                                       n_subj=8, condition="nls")
    sm_res["cobweb"] = run_sm98("Continuous Cobweb (z)", lambda s, l: ContinuousCobwebEmb(l), n_subj=16, condition="nls")
    sm_res["gcm"] = run_sm98("GCM (z)", lambda s, l: EmbGCM(l, 8.0), n_subj=16, condition="nls")
    sm_res["prototype"] = run_sm98("Prototype (z)", lambda s, l: EmbProto(l, 8.0), n_subj=16, condition="nls")
    sm_res["mlp"] = run_sm98("Discriminative MLP (z)", lambda s, l: EmbMLP(l, 3e-3, s), n_subj=16, condition="nls")
    out["exp2_1_sm98"] = sm_res

    # ==========================================================================
    # EXP 2.2: Hayes-Roth & Hayes-Roth (1977) — Naturalistic ImageNet (N=24)
    # ==========================================================================
    print("\n=== EXP 2.2: Hayes-Roth & Hayes-Roth (1977) Frequency x Centrality Dissociation (N=24) ===", flush=True)
    # 3 categories: Cars, Boats, Dogs. Per category: 2 subtypes -> specific photos shown 10x, 2 subtypes -> specific
    # photos shown 1x, 2 unseen central subtypes (held-out val = never-seen prototype!), plus fresh novel val of studied.
    hr_res = {}
    for mname, mk in [
        ("rdm", lambda s, l: EndToEndRDMLearner(rdm_eps.mlp, ac, l, dev, seed=s, **RDM_KW)),
        ("cobweb", lambda s, l: ContinuousCobwebEmb(l)),
        ("gcm", lambda s, l: EmbGCM(l, 8.0)),
        ("prototype", lambda s, l: EmbProto(l, 8.0)),
        ("mlp", lambda s, l: EmbMLP(l, 3e-3, s)),
    ]:
        t_s = time.time()
        c_10, c_1, c_unseen, r_10, r_1, r_unseen = [], [], [], [], [], []
        n_s = 24
        for s in range(n_s):
            rng = np.random.default_rng(7000 + s)
            L = mk(s, ("Cars", "Boats", "Dogs"))
            fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
            tr_seq = []
            z10_l, y10_l, z1_l, y1_l, zun_l, yun_l = [], [], [], [], [], []
            for yi, (fam, lab) in enumerate(zip(fams, ("Cars", "Boats", "Dogs"))):
                # 2 specific photos repeated 10x, 2 specific photos seen 1x, 2 unseen subtypes for central unseen test
                for j in range(2):
                    zp = pools[f"tr::{fam[j]}"][rng.integers(20)]
                    z10_l.append(zp); y10_l.append(yi)
                    for _ in range(10):
                        tr_seq.append((zp, lab))
                for j in range(2, 4):
                    zp = pools[f"tr::{fam[j]}"][rng.integers(20)]
                    z1_l.append(zp); y1_l.append(yi)
                    tr_seq.append((zp, lab))
                # Never-seen central prototype: compute closest val photos to the category's overall val mean!
                all_va = np.concatenate([pools[f"va::{c}"][:10] for c in fam], 0)
                cat_mean = all_va.mean(0)
                d_cen = ((all_va - cat_mean) ** 2).sum(1)
                top_cen = np.argsort(d_cen)[:4]
                for idx_c in top_cen:
                    zun_l.append(all_va[idx_c]); yun_l.append(yi)
            for idx_t in rng.permutation(len(tr_seq)):
                zt, lab = tr_seq[idx_t]
                L.study(torch.from_numpy(zt).to(dev, dtype=torch.float32), lab, lab_context=True)
            for Zl, yl, cl, rl in [(z10_l, y10_l, c_10, r_10), (z1_l, y1_l, c_1, r_1), (zun_l, yun_l, c_unseen, r_unseen)]:
                Zt = torch.from_numpy(np.stack(Zl, 0)).to(dev, dtype=torch.float32)
                p = L.classify(Zt)
                cl.append(float(p[np.arange(len(yl)), yl].mean()))
                rl.append(float(L.recognize(Zt).mean()))
        # Standardize recognition differences (Cohen's d / raw diff) for comparison across scales
        r_std = float(np.std(r_10 + r_1 + r_unseen) + 1e-8)
        hr_res[mname] = {
            "cls_10x": mean_ci(c_10), "cls_1x": mean_ci(c_1), "cls_unseen_proto": mean_ci(c_unseen),
            "rec_10x": mean_ci(r_10), "rec_1x": mean_ci(r_1), "rec_unseen_proto": mean_ci(r_unseen),
            "freq_cls_diff": float(np.mean(c_10) - np.mean(c_1)),
            "freq_rec_diff": float(np.mean(r_10) - np.mean(r_1)),
            "freq_rec_z": float((np.mean(r_10) - np.mean(r_1)) / r_std),
        }
        r = hr_res[mname]
        print(f"  [{mname:10s}] ({time.time()-t_s:5.1f}s) CLS: unseen_proto={r['cls_unseen_proto']['mean']:.3f} "
              f"10x={r['cls_10x']['mean']:.3f} 1x={r['cls_1x']['mean']:.3f} (freq d={r['freq_cls_diff']:+.3f}) | "
              f"REC: 10x={r['rec_10x']['mean']:.2f} 1x={r['rec_1x']['mean']:.2f} unseen={r['rec_unseen_proto']['mean']:.2f} "
              f"(freq z={r['freq_rec_z']:+.2f})", flush=True)
    out["exp2_2_hr77"] = hr_res

    # ==========================================================================
    # EXP 2.3: Homa & Vosburgh (1976) — Category Size (3/6/9) x Distortion (N=24)
    # ==========================================================================
    print("\n=== EXP 2.3: Homa & Vosburgh (1976) Category Size (3/6/9) x Distortion Gradient (N=24) ===", flush=True)
    hv_res = {}
    for mname, mk in [
        ("rdm", lambda s, l: EndToEndRDMLearner(rdm_eps.mlp, ac, l, dev, seed=s, **RDM_KW)),
        ("cobweb", lambda s, l: ContinuousCobwebEmb(l)),
        ("gcm", lambda s, l: EmbGCM(l, 8.0)),
        ("prototype", lambda s, l: EmbProto(l, 8.0)),
        ("mlp", lambda s, l: EmbMLP(l, 3e-3, s)),
    ]:
        t_s = time.time()
        # Size 3, 6, 9 -> evaluated on Low distortion (fresh val of studied subtypes) vs High distortion (unseen subtypes)
        acc_by_size = {3: [], 6: [], 9: []}
        acc_low, acc_high = [], []
        n_s = 24
        for s in range(n_s):
            rng = np.random.default_rng(8000 + s)
            L = mk(s, ("Cars", "Boats", "Dogs"))
            fams = [list(rng.permutation(LAND)), list(rng.permutation(BOAT)), list(rng.permutation(DOGS))]
            sizes = [3, 6, 9]
            shift = s % 3
            cat_sizes = [sizes[(i + shift) % 3] for i in range(3)]
            # High-variability / mixed training: each category gets cat_sizes[i] distinct train photos across 4 subtypes,
            # repeated for 8 epochs; test on fresh val of studied subtypes (Low dist) + 2 unseen subtypes (High dist)!
            tr_items = []
            lo_z, lo_y, hi_z, hi_y = [], [], [], []
            by_sz_z = {3: [], 6: [], 9: []}
            by_sz_y = {3: [], 6: [], 9: []}
            for yi, (fam, lab, sz) in enumerate(zip(fams, ("Cars", "Boats", "Dogs"), cat_sizes)):
                studied_subs = fam[:4]
                unseen_subs = fam[4:6]
                for k_i in range(sz):
                    sub_c = studied_subs[k_i % len(studied_subs)]
                    zp = pools[f"tr::{sub_c}"][rng.integers(40)]
                    tr_items.append((zp, lab))
                # Test items: Low dist = fresh val of studied_subs; High dist = val of unseen_subs
                for sub_c in studied_subs[:2]:
                    for v_i in range(3):
                        vz = pools[f"va::{sub_c}"][v_i]
                        lo_z.append(vz); lo_y.append(yi)
                        by_sz_z[sz].append(vz); by_sz_y[sz].append(yi)
                for sub_c in unseen_subs:
                    for v_i in range(3):
                        vz = pools[f"va::{sub_c}"][v_i]
                        hi_z.append(vz); hi_y.append(yi)
                        by_sz_z[sz].append(vz); by_sz_y[sz].append(yi)
            for _ in range(8):
                for idx_t in rng.permutation(len(tr_items)):
                    zt, lab = tr_items[idx_t]
                    L.study(torch.from_numpy(zt).to(dev, dtype=torch.float32), lab, lab_context=False)
            p_lo = L.classify(torch.from_numpy(np.stack(lo_z, 0)).to(dev, dtype=torch.float32))
            p_hi = L.classify(torch.from_numpy(np.stack(hi_z, 0)).to(dev, dtype=torch.float32))
            acc_low.append(float(p_lo[np.arange(len(lo_y)), lo_y].mean()))
            acc_high.append(float(p_hi[np.arange(len(hi_y)), hi_y].mean()))
            for sz in (3, 6, 9):
                ps = L.classify(torch.from_numpy(np.stack(by_sz_z[sz], 0)).to(dev, dtype=torch.float32))
                acc_by_size[sz].append(float(ps[np.arange(len(by_sz_y[sz])), by_sz_y[sz]].mean()))
        hv_res[mname] = {
            "low_dist": mean_ci(acc_low), "high_dist": mean_ci(acc_high),
            "size3": mean_ci(acc_by_size[3]), "size6": mean_ci(acc_by_size[6]), "size9": mean_ci(acc_by_size[9]),
        }
        r = hv_res[mname]
        print(f"  [{mname:10s}] ({time.time()-t_s:5.1f}s) Dist: Low={r['low_dist']['mean']:.3f} > High={r['high_dist']['mean']:.3f} | "
              f"Size: 3={r['size3']['mean']:.3f}, 6={r['size6']['mean']:.3f}, 9={r['size9']['mean']:.3f}", flush=True)
    out["exp2_3_hv76"] = hv_res

    out_p = os.path.join(ROOT, "results", "track2_imagenet_suite.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
