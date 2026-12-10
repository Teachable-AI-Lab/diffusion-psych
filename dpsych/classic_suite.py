"""Complete 12-Paradigm Classic Cognitive Psychology Benchmark Suite (exact cobweb-psych + ME88 + PK70).

Replicates ALL 10 cobweb-psych classic paradigms + Medin & Edelson (1988) IBRE + Posner & Keele (1970)
delayed forgetting on their exact canonical stimulus spaces, with direct human CSV comparison where
available (data_human/shj_smith2004_human.csv, ms78_exp1_human.csv, ms78_exp2_human.csv, hr77_human.csv),
and matched evaluation across 10 model families:
  1. Pure-Gen Diffusion (Isotropic, beta=0)
  2. Pure-Gen Diffusion (I-MMSE Attention, beta=0, zero CE)
  3. CE-Only Diffusion Ablation (alpha_diff=0, beta=1)
  4. Cobweb (Gaussian online tree)
  5. GCM (Exemplar)
  6. Prototype (Centroid)
  7. ALCOVE (Kruschke 1992)
  8. SUSTAIN (Love et al. 2004)
  9. Online Gaussian (Diagonal generative + soft-EM)
 10. MLP (Online discriminative neural baseline)
"""
from __future__ import annotations

import csv
import inspect
import math
import os
from itertools import permutations

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from dpsych.cog_baselines import ALCOVELearner, DIVALearner, OnlineGaussianLearner, SUSTAINLearner
from dpsych.designs import (
    correlated_feature_exp1,
    correlated_feature_exp3,
    correlated_feature_exp4,
    gluck_bower,
    hayes_roth,
    medin_edelson,
    medin_schaffer_exp1,
    medin_schaffer_exp2,
    shj,
    smith_minda,
    smith_minda_ls,
)
from dpsych.immse_diffusion import PureGenDiffusionLearner

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA_HUMAN = os.path.join(ROOT, "data_human")


# =============================================================================
# Lightweight Unified Baselines for Arbitrary-D Continuous Spaces
# =============================================================================
def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def hungarian_acc(y_true: np.ndarray, y_pred: np.ndarray, k: int = 3) -> float:
    best = 0.0
    for perm in permutations(range(k)):
        mapped = np.array([perm[p] for p in y_pred])
        best = max(best, float(np.mean(mapped == y_true)))
    return best


class SimpleGCM:
    def __init__(self, labels, c: float = 3.0, use_prior: bool = True, seed: int = 0):
        self.labels = list(labels)
        self.n_cls = len(self.labels)
        self.c = float(c)
        self.use_prior = bool(use_prior)
        self.X: list[np.ndarray] = []
        self.y: list[int] = []
        self.n_unsup = 0
        self.rng = np.random.default_rng(seed)

    def _sims(self, Z: np.ndarray, M: np.ndarray) -> np.ndarray:
        # L1/L2 normalized by sqrt(D) for dimension stability
        d = np.sqrt(np.mean((Z[:, None, :] - M[None, :, :]) ** 2, axis=-1))
        return np.exp(-self.c * d)

    def study(self, z: np.ndarray, label: str | None):
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        if label is None:
            if self.n_unsup < self.n_cls:
                yi = self.n_unsup
            else:
                p = self.classify(z)[0]
                yi = int(np.argmax(p))
            self.n_unsup += 1
        else:
            yi = self.labels.index(label)
        self.X.append(z.copy())
        self.y.append(yi)

    def classify(self, Z: np.ndarray, use_prior: bool | None = None) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if not self.X:
            return np.full((len(Z), self.n_cls), 1.0 / self.n_cls)
        M = np.stack(self.X)
        y = np.asarray(self.y)
        S = self._sims(Z, M)
        up = self.use_prior if use_prior is None else use_prior
        ev = np.zeros((len(Z), self.n_cls), dtype=np.float64)
        for ci in range(self.n_cls):
            m = y == ci
            if np.any(m):
                ev[:, ci] = S[:, m].sum(axis=1) if up else S[:, m].mean(axis=1)
        ev = ev + 1e-12
        return ev / ev.sum(axis=1, keepdims=True)

    def recognize(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if not self.X:
            return np.zeros(len(Z))
        return np.log(self._sims(Z, np.stack(self.X)).sum(axis=1) + 1e-12)


class SimplePrototype:
    def __init__(self, labels, c: float = 3.0, use_prior: bool = False, seed: int = 0):
        self.labels = list(labels)
        self.n_cls = len(self.labels)
        self.c = float(c)
        self.use_prior = bool(use_prior)
        self.sums: list[np.ndarray | None] = [None] * self.n_cls
        self.counts = np.zeros(self.n_cls, dtype=np.float64)
        self.lab_sum: np.ndarray | None = None
        self.lab_n = 0.0
        self.n_unsup = 0

    def study(self, z: np.ndarray, label: str | None):
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        self.lab_sum = z.copy() if self.lab_sum is None else self.lab_sum + z
        self.lab_n += 1.0
        if label is None:
            if self.n_unsup < self.n_cls:
                yi = self.n_unsup
            else:
                yi = int(np.argmax(self.classify(z)[0]))
            self.n_unsup += 1
        else:
            yi = self.labels.index(label)
        self.sums[yi] = z.copy() if self.sums[yi] is None else self.sums[yi] + z
        self.counts[yi] += 1.0

    def classify(self, Z: np.ndarray, use_prior: bool | None = None) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if self.counts.sum() == 0:
            return np.full((len(Z), self.n_cls), 1.0 / self.n_cls)
        ev = np.zeros((len(Z), self.n_cls), dtype=np.float64)
        up = self.use_prior if use_prior is None else use_prior
        for ci in range(self.n_cls):
            if self.counts[ci] > 0:
                mu = self.sums[ci] / self.counts[ci]
                d = np.sqrt(np.mean((Z - mu[None, :]) ** 2, axis=-1))
                w = self.counts[ci] if up else 1.0
                ev[:, ci] = w * np.exp(-self.c * d)
        ev = ev + 1e-12
        return ev / ev.sum(axis=1, keepdims=True)

    def recognize(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if self.lab_n == 0:
            return np.zeros(len(Z))
        mu = self.lab_sum / self.lab_n
        d = np.sqrt(np.mean((Z - mu[None, :]) ** 2, axis=-1))
        return -self.c * d


class SimpleCobweb:
    """Fast faithful Gaussian Cobweb continuous tree (matching cobweb-psych continuous CU)."""

    def __init__(self, labels, dim: int, alpha: float = 0.2, seed: int = 0):
        self.labels = list(labels)
        self.n_cls = len(self.labels)
        self.dim = int(dim)
        self.alpha = float(alpha)
        self.n_unsup = 0
        # Use native CobwebContinuousTree if available in env, else faithful Python CU tree
        try:
            from cobweb.cobweb_continuous import CobwebContinuousTree
            self._native = CobwebContinuousTree(self.dim, self.n_cls, alpha=self.alpha)
        except Exception:
            self._native = None
            self._nodes: list[dict] = []  # hierarchical clusters
            self._max_clusters = 32
        self.n = 0

    def study(self, z: np.ndarray, label: str | None):
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        if label is None:
            if self.n_unsup < self.n_cls:
                yi = self.n_unsup
            else:
                yi = int(np.argmax(self.classify(z)[0]))
            self.n_unsup += 1
        else:
            yi = self.labels.index(label)
        if self._native is not None:
            y = np.zeros(self.n_cls, dtype=np.float64)
            y[yi] = 1.0
            self._native.ifit(z, y)
            self.n += 1
            return
        # Faithful category-utility incremental partitioning (Gennari et al. 1989)
        if not self._nodes:
            self._nodes.append({"n": 1.0, "sx": z.copy(), "sx2": z ** 2, "y": np.eye(self.n_cls)[yi]})
            self.n += 1
            return
        # Score incorporating into best existing cluster vs creating a new leaf
        best_cu, best_idx = -1e18, -1
        for idx, nd in enumerate(self._nodes):
            mu = nd["sx"] / nd["n"]
            var = np.maximum(nd["sx2"] / nd["n"] - mu ** 2, 0.0) + self.alpha
            ll_x = -0.5 * np.mean(((z - mu) ** 2) / var + np.log(var))
            py = (nd["y"][yi] + self.alpha) / (nd["n"] + self.n_cls * self.alpha)
            score = ll_x + math.log(py)
            if score > best_cu:
                best_cu, best_idx = score, idx
        # Threshold for creating new cluster (mirrors Cobweb new-child CU)
        new_score = -0.5 * (1.0 + math.log(self.alpha + 1.0)) + math.log(1.0 / self.n_cls)
        if best_cu < new_score and len(self._nodes) < self._max_clusters:
            self._nodes.append({"n": 1.0, "sx": z.copy(), "sx2": z ** 2, "y": np.eye(self.n_cls)[yi]})
        else:
            nd = self._nodes[best_idx]
            nd["n"] += 1.0
            nd["sx"] += z
            nd["sx2"] += z ** 2
            nd["y"][yi] += 1.0
        self.n += 1

    def classify(self, Z: np.ndarray, use_prior: bool | None = None) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if self.n == 0:
            return np.full((len(Z), self.n_cls), 1.0 / self.n_cls)
        if self._native is not None:
            out = []
            z0 = np.zeros(self.n_cls, dtype=np.float64)
            for z in Z:
                p = np.asarray(self._native.predict(z, z0, 100, False), dtype=np.float64)
                s = p.sum()
                out.append(p / s if s > 0 else np.full(self.n_cls, 1.0 / self.n_cls))
            return np.stack(out)
        # Posterior predictive mixture over Cobweb concept nodes
        log_w = []
        p_ys = []
        for nd in self._nodes:
            mu = nd["sx"] / nd["n"]
            var = np.maximum(nd["sx2"] / nd["n"] - mu ** 2, 0.0) + self.alpha
            ll = -0.5 * np.sum(((Z - mu[None, :]) ** 2) / var[None, :] + np.log(var[None, :]), axis=1)
            log_w.append(ll + math.log(nd["n"] / self.n))
            p_ys.append((nd["y"] + self.alpha) / (nd["n"] + self.n_cls * self.alpha))
        W = _softmax(np.stack(log_w, axis=1), axis=1)  # (B, K)
        PY = np.stack(p_ys, axis=0)  # (K, C)
        out = W @ PY
        return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)

    def recognize(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if self.n == 0:
            return np.zeros(len(Z))
        if self._native is not None:
            z0 = np.zeros(self.n_cls, dtype=np.float64)
            out = []
            for z in Z:
                try:
                    out.append(float(self._native.log_prob(z, z0, 100, False)))
                except Exception:
                    out.append(0.0)
            return np.asarray(out, dtype=np.float64)
        log_w = []
        for nd in self._nodes:
            mu = nd["sx"] / nd["n"]
            var = np.maximum(nd["sx2"] / nd["n"] - mu ** 2, 0.0) + self.alpha
            ll = -0.5 * np.sum(((Z - mu[None, :]) ** 2) / var[None, :] + np.log(var[None, :]), axis=1)
            log_w.append(ll + math.log(nd["n"] / self.n))
        lw = np.stack(log_w, axis=1)
        m = lw.max(axis=1, keepdims=True)
        return (m[:, 0] + np.log(np.exp(lw - m).sum(axis=1)))


class SimpleMLP:
    def __init__(self, labels, dim: int, lr: float = 5e-3, hidden: int = 64, device: str = "cpu", seed: int = 0):
        self.labels = list(labels)
        self.n_cls = len(self.labels)
        self.dim = int(dim)
        self.dev = torch.device(device)
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(self.dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.n_cls),
        ).to(self.dev)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.n = 0

    def study(self, z: np.ndarray, label: str | None):
        if label is None:
            return
        x = torch.as_tensor(z, device=self.dev, dtype=torch.float32).reshape(1, -1)
        y = torch.tensor([self.labels.index(label)], device=self.dev, dtype=torch.long)
        loss = nn.functional.cross_entropy(self.net(x), y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.n += 1

    @torch.no_grad()
    def classify(self, Z: np.ndarray, use_prior: bool | None = None) -> np.ndarray:
        x = torch.as_tensor(Z, device=self.dev, dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return torch.softmax(self.net(x), dim=-1).cpu().numpy()

    @torch.no_grad()
    def recognize(self, Z: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(Z, device=self.dev, dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return torch.logsumexp(self.net(x), dim=-1).cpu().numpy()


def make_model(name: str, labels: list[str] | tuple[str, ...], dim: int, seed: int, device: str = "cuda", **kw):
    """Unified factory for all 10 model families across all 12 classic paradigms."""
    labels = list(labels)
    if name == "pure_gen_iso":
        return PureGenDiffusionLearner(
            labels=labels, dim=dim, device=device, immse_eta=0.0, alpha_diff=1.0, beta_post=0.0,
            lr=kw.get("lr", 3e-3), k_steps=kw.get("k_steps", 2), use_prior=kw.get("use_prior", True), seed=seed,
        )
    if name == "pure_gen_immse":
        return PureGenDiffusionLearner(
            labels=labels, dim=dim, device=device, immse_eta=kw.get("immse_eta", 3.5),
            immse_ema=kw.get("immse_ema", 0.08), immse_floor=kw.get("immse_floor", 0.05),
            alpha_diff=1.0, beta_post=0.0, lr=kw.get("lr", 3e-3), k_steps=kw.get("k_steps", 2),
            use_prior=kw.get("use_prior", True), seed=seed,
        )
    if name == "pure_gen_tgated":
        return PureGenDiffusionLearner(
            labels=labels, dim=dim, device=device, immse_eta=kw.get("immse_eta", 2.0),
            immse_ema=kw.get("immse_ema", 0.08), immse_floor=kw.get("immse_floor", 0.05),
            immse_t_gate=kw.get("immse_t_gate", "noise"),
            alpha_diff=1.0, beta_post=0.0, lr=kw.get("lr", 3e-3), k_steps=kw.get("k_steps", 2),
            use_prior=kw.get("use_prior", True), seed=seed,
        )
    if name == "ce_only":
        return PureGenDiffusionLearner(
            labels=labels, dim=dim, device=device, immse_eta=0.0, alpha_diff=0.0, beta_post=1.0,
            alpha_null=kw.get("alpha_null", 0.5),
            post_temp=1.0, lr=kw.get("lr", 3e-3), k_steps=kw.get("k_steps", 2),
            use_prior=kw.get("use_prior", True), seed=seed,
        )
    if name == "ce_only_att":
        return PureGenDiffusionLearner(
            labels=labels, dim=dim, device=device, immse_eta=kw.get("immse_eta", 2.0),
            immse_ema=kw.get("immse_ema", 0.08), immse_floor=kw.get("immse_floor", 0.05),
            immse_t_gate=kw.get("immse_t_gate", "noise"),
            alpha_diff=0.0, beta_post=1.0, alpha_null=kw.get("alpha_null", 0.5),
            post_temp=1.0, lr=kw.get("lr", 3e-3), k_steps=kw.get("k_steps", 2),
            use_prior=kw.get("use_prior", True), seed=seed,
        )
    if name == "diva":
        return DIVALearner(
            labels=labels, dim=dim, hidden=kw.get("diva_hidden", 16), lr=kw.get("diva_lr", 0.05),
            beta_dec=kw.get("diva_beta", 4.0), use_prior=kw.get("use_prior", True),
            em_temp=kw.get("diva_em_temp", 1.0), seed=seed,
        )
    if name == "cobweb":
        return SimpleCobweb(labels=labels, dim=dim, alpha=kw.get("cobweb_alpha", 0.25), seed=seed)
    if name == "gcm":
        return SimpleGCM(labels=labels, c=kw.get("gcm_c", 3.5), use_prior=kw.get("use_prior", True), seed=seed)
    if name == "gcm_c2":
        return SimpleGCM(labels=labels, c=2.0, use_prior=kw.get("use_prior", True), seed=seed)
    if name == "prototype":
        return SimplePrototype(labels=labels, c=kw.get("proto_c", 3.5), use_prior=False, seed=seed)
    if name == "alcove":
        return ALCOVELearner(labels=labels, dim=dim, c=kw.get("alcove_c", 3.5), phi=2.5, lr_w=0.15, lr_a=0.08, seed=seed)
    if name == "sustain":
        return SUSTAINLearner(labels=labels, dim=dim, r=1.5, beta=2.0, d_dec=5.0, eta=0.12, tau=0.35, seed=seed)
    if name == "sustain_pub":
        return SUSTAINLearner(labels=labels, dim=dim, r=9.01, beta=1.252, d_dec=16.92, eta=0.092, tau=0.35, seed=seed)
    if name == "online_gauss":
        return OnlineGaussianLearner(labels=labels, dim=dim, var_prior=1.0, prior_n=1.5, temp=1.0,
                                     use_prior=kw.get("use_prior", True), em_temp=0.5)
    if name == "mlp":
        return SimpleMLP(labels=labels, dim=dim, lr=5e-3, hidden=64, device=device, seed=seed)
    raise ValueError(f"Unknown model name: {name}")


# =============================================================================
# Stimulus Encodings & Human Reference Loaders
# =============================================================================
def _bits_to_pm1(code: tuple[int, ...], perm: np.ndarray, flips: np.ndarray) -> np.ndarray:
    v = np.array([1.0 if int(b) == 1 else -1.0 for b in code], dtype=np.float32)
    return (v[perm] * flips).astype(np.float32)


def _onehot_standardized(vals: tuple[int, ...], n_vals: tuple[int, ...]) -> np.ndarray:
    parts = []
    for v, nv in zip(vals, n_vals):
        oh = np.full(nv, -1.0 / math.sqrt(nv), dtype=np.float32)
        oh[int(v)] = (nv - 1.0) / math.sqrt(nv)
        parts.append(oh)
    vec = np.concatenate(parts)
    std = float(vec.std())
    return vec / max(std, 1e-6)


def load_human_csvs() -> dict:
    out = {}
    # 1. SHJ Smith et al. (2004)
    with open(os.path.join(DATA_HUMAN, "shj_smith2004_human.csv")) as f:
        rows = list(csv.DictReader(f))
    all_row = [r for r in rows if r["block"] == "all"][0]
    out["shj_human_acc"] = {f"type{i}": float(all_row[f"type{i}"]) / 100.0 for i in range(1, 7)}
    # 2. MS78 Exp 1
    with open(os.path.join(DATA_HUMAN, "ms78_exp1_human.csv")) as f:
        out["ms78_exp1"] = {int(r["Item"]): {"cat": r["Category"], "rating": float(r["Rating"])} for r in csv.DictReader(f)}
    # 3. MS78 Exp 2
    with open(os.path.join(DATA_HUMAN, "ms78_exp2_human.csv")) as f:
        out["ms78_exp2"] = {
            int(r["Item"]): {"cat": r["Category"], "obs": float(r["Observed"]), "rating": float(r["Rating"])}
            for r in csv.DictReader(f)
        }
    # 4. HR77
    with open(os.path.join(DATA_HUMAN, "hr77_human.csv")) as f:
        out["hr77"] = {
            r["code"].strip(): {"recog": float(r["recog_rating"]), "cls": float(r["classification_rating"])}
            for r in csv.DictReader(f)
        }
    return out


# =============================================================================
# 1. SHJ Types I - VI (All 6 Types!)
# =============================================================================
def run_shj_all6(model_name: str, n_seeds: int = 16, n_blocks: int = 12, device: str = "cuda", **kw) -> dict:
    human = load_human_csvs()["shj_human_acc"]
    per_type = {}
    for t_idx in range(1, 7):
        des = shj(t_idx)
        err_sums = []
        acc_means = []
        pcor_means = []
        block_curves = []
        for s in range(n_seeds):
            rng = np.random.default_rng(10000 + t_idx * 100 + s)
            perm = rng.permutation(3)
            flips = rng.choice([-1.0, 1.0], size=3)
            m = make_model(model_name, des.labels, dim=3, seed=10000 + t_idx * 100 + s, device=device, **kw)
            b_acc = []
            b_pcor = []
            for blk in range(n_blocks):
                order = rng.permutation(len(des.train))
                cor = 0
                pcor = 0.0
                for idx in order:
                    it = des.train[int(idx)]
                    x = _bits_to_pm1(it.code, perm, flips)
                    p = m.classify(x)[0]
                    true_i = des.labels.index(it.label)
                    pred = des.labels[int(np.argmax(p))]
                    cor += int(pred == it.label)
                    pcor += float(p[true_i])
                    m.study(x, it.label)
                b_acc.append(cor / len(des.train))
                b_pcor.append(pcor / len(des.train))
            block_curves.append(b_acc)
            acc_means.append(float(np.mean(b_acc)))
            pcor_means.append(float(np.mean(b_pcor)))
            err_sums.append(float(np.sum([1.0 - a for a in b_acc])))
        per_type[f"type{t_idx}"] = {
            "acc_mean": float(np.mean(acc_means)),
            "acc_se": float(np.std(acc_means, ddof=1) / math.sqrt(n_seeds)),
            "pcor_mean": float(np.mean(pcor_means)),
            "pcor_se": float(np.std(pcor_means, ddof=1) / math.sqrt(n_seeds)),
            "err_sum_mean": float(np.mean(err_sums)),
            "err_sum_se": float(np.std(err_sums, ddof=1) / math.sqrt(n_seeds)),
            "acc_raw": acc_means,
            "pcor_raw": pcor_means,
            "curve_mean": np.mean(block_curves, axis=0).tolist(),
        }
    m_vec = [per_type[f"type{i}"]["acc_mean"] for i in range(1, 7)]
    p_vec = [per_type[f"type{i}"]["pcor_mean"] for i in range(1, 7)]
    h_vec = [human[f"type{i}"] for i in range(1, 7)]
    rho = float(spearmanr(m_vec, h_vec).statistic)
    r_val = float(pearsonr(m_vec, h_vec).statistic)
    rho_pcor = float(spearmanr(p_vec, h_vec).statistic)
    r_pcor = float(pearsonr(p_vec, h_vec).statistic)
    t2_lt_t4 = per_type["type2"]["acc_mean"] > per_type["type4"]["acc_mean"]
    t2_lt_t4_pcor = per_type["type2"]["pcor_mean"] > per_type["type4"]["pcor_mean"]
    full_order = (
        per_type["type1"]["acc_mean"] > per_type["type2"]["acc_mean"]
        and per_type["type2"]["acc_mean"] > per_type["type4"]["acc_mean"]
        and per_type["type4"]["acc_mean"] > per_type["type6"]["acc_mean"]
    )
    return {
        "per_type": per_type,
        "spearman_vs_human": rho,
        "pearson_vs_human": r_val,
        "spearman_pcor_vs_human": rho_pcor,
        "pearson_pcor_vs_human": r_pcor,
        "type2_beats_type4": bool(t2_lt_t4),
        "type2_beats_type4_pcor": bool(t2_lt_t4_pcor),
        "classic_order_1_2_4_6": bool(full_order),
        "human_acc": human,
    }


# =============================================================================
# 2. MS78 Exp 1 & Exp 2 (Medin & Schaffer 1978)
# =============================================================================
def run_ms78(model_name: str, n_seeds: int = 24, device: str = "cuda", **kw) -> dict:
    human = load_human_csvs()
    out = {}
    for exp_key, des, n_epochs in [("exp1", medin_schaffer_exp1(), 8), ("exp2", medin_schaffer_exp2(), 8)]:
        item_pA = {int(it.name): [] for it in des.test}
        item_pcor = {int(it.name): [] for it in des.test}
        for s in range(n_seeds):
            rng = np.random.default_rng(20000 + (0 if exp_key == "exp1" else 500) + s)
            perm = rng.permutation(4)
            flips = rng.choice([-1.0, 1.0], size=4)
            m = make_model(model_name, des.labels, dim=4, seed=20000 + s, device=device, **kw)
            for _ in range(n_epochs):
                for idx in rng.permutation(len(des.train)):
                    it = des.train[int(idx)]
                    m.study(_bits_to_pm1(it.code, perm, flips), it.label)
            for it in des.test:
                x = _bits_to_pm1(it.code, perm, flips)
                p = m.classify(x)[0]
                pA = float(p[0])
                item_pA[int(it.name)].append(pA)
                h_cat = human[f"ms78_{exp_key}"][int(it.name)]["cat"]
                item_pcor[int(it.name)].append(pA if h_cat == "A" else 1.0 - pA)

        h_dict = human[f"ms78_{exp_key}"]
        ids = sorted(h_dict.keys())
        if exp_key == "exp1":
            # Human Rating is signed/unsigned confidence in correct category
            m_rat = [float(np.mean(item_pcor[i])) for i in ids]
            h_rat = [h_dict[i]["rating"] for i in ids]
            rho = float(spearmanr(m_rat, h_rat).statistic)
            p10_gt_6 = float(np.mean(item_pcor[10]) - np.mean(item_pcor[6]))
            out[exp_key] = {
                "spearman_rating": rho,
                "item10_minus_item6": p10_gt_6,
                "item_pcor": {str(i): float(np.mean(item_pcor[i])) for i in ids},
            }
        else:
            m_obs = [float(np.mean(item_pcor[i])) for i in ids]
            h_obs = [h_dict[i]["obs"] for i in ids]
            h_rat = [h_dict[i]["rating"] for i in ids]
            rho_obs = float(spearmanr(m_obs, h_obs).statistic)
            rho_rat = float(spearmanr(m_obs, h_rat).statistic)
            d74 = np.array(item_pcor[7]) - np.array(item_pcor[4])
            d64 = np.array(item_pcor[6]) - np.array(item_pcor[4])
            out[exp_key] = {
                "spearman_obs": rho_obs,
                "spearman_rating": rho_rat,
                "item7_minus_item4": float(np.mean(d74)),
                "item7_gt_4_frac": float(np.mean(d74 > 0)),
                "proto6_minus_old4": float(np.mean(d64)),
                "item_pcor": {str(i): float(np.mean(item_pcor[i])) for i in ids},
            }
    return out


# =============================================================================
# 3. HR77 (Hayes-Roth & Hayes-Roth 1977 — All 28 Items vs. Human Ratings!)
# =============================================================================
def run_hr77(model_name: str, n_seeds: int = 24, device: str = "cuda", **kw) -> dict:
    des = hayes_roth()
    h_hr = load_human_csvs()["hr77"]
    # Build 132-trial stream from design frequencies
    cls_scores = {it.name: [] for it in des.test}
    rec_scores = {it.name: [] for it in des.test}
    proto_auroc = []
    for s in range(n_seeds):
        rng = np.random.default_rng(30000 + s)
        m = make_model(model_name, ("1", "2"), dim=9, seed=30000 + s, device=device, **kw)
        trials = []
        for it in des.train:
            if it.label in ("1", "2"):
                for _ in range(it.freq):
                    trials.append((it.code, it.label))
            elif it.label == "either":
                for _ in range(it.freq):
                    trials.append((it.code, str(rng.choice(["1", "2"]))))
        rng.shuffle(trials)
        for code, lab in trials:
            x = _onehot_standardized(tuple(int(c) - 1 for c in code), (3, 3, 3))
            m.study(x, lab)
        X_test = np.stack([_onehot_standardized(tuple(int(c) - 1 for c in it.code), (3, 3, 3)) for it in des.test])
        P = m.classify(X_test)  # (28, 2) -> P(Club 2) - P(Club 1) matches human sign (-=Club1, +=Club2)!
        R = m.recognize(X_test)
        for i, it in enumerate(des.test):
            cls_scores[it.name].append(float(P[i, 1] - P[i, 0]))
            rec_scores[it.name].append(float(R[i]))
        # Unseen prototypes (111, 222) vs freq-1 studied items AUROC
        proto_idx = [i for i, it in enumerate(des.test) if it.name in ("111", "222")]
        f1_idx = [i for i, it in enumerate(des.test) if it.name in ("133", "313", "331", "233", "323", "332")]
        y_bin = [1] * len(proto_idx) + [0] * len(f1_idx)
        s_bin = [float(R[i]) for i in proto_idx] + [float(R[i]) for i in f1_idx]
        proto_auroc.append(float(roc_auc_score(y_bin, s_bin)))

    codes = [c for c in h_hr.keys() if c in cls_scores]
    m_cls = [float(np.mean(cls_scores[c])) for c in codes]
    h_cls = [h_hr[c]["cls"] for c in codes]
    m_rec = [float(np.mean(rec_scores[c])) for c in codes]
    h_rec = [h_hr[c]["recog"] for c in codes]
    # Prototype vs 1-transform recognition & classification; 10x exemplar vs prototype recognition
    f10_rec = np.mean([np.mean(rec_scores[c]) for c in ("112", "121", "211") if c in rec_scores])
    pro_rec = np.mean([np.mean(rec_scores[c]) for c in ("111", "222") if c in rec_scores])
    f1_rec = np.mean([np.mean(rec_scores[c]) for c in ("133", "313", "331") if c in rec_scores])
    return {
        "spearman_cls_vs_human": float(spearmanr(m_cls, h_cls).statistic),
        "spearman_rec_vs_human": float(spearmanr(m_rec, h_rec).statistic),
        "proto_vs_1x_auroc_mean": float(np.mean(proto_auroc)),
        "proto_vs_1x_auroc_se": float(np.std(proto_auroc, ddof=1) / math.sqrt(n_seeds)),
        "freq10_gt_proto_rec": bool(f10_rec > pro_rec),
        "proto_gt_freq1_rec": bool(pro_rec > f1_rec),
    }


# =============================================================================
# 4. SM98 Exp 2 NLS (+ LS + Per-t Scale Transition!)
# =============================================================================
def run_sm98_classic(model_name: str, n_seeds: int = 24, n_segs: int = 10, device: str = "cuda", **kw) -> dict:
    des = smith_minda()
    des_ls = smith_minda_ls()
    prot_curves, typ_curves, exc_curves = [], [], []
    ls_accs, nls_accs = [], []
    per_t_res = {t: {"typ": [], "exc": []} for t in (100, 200, 300, 400, 500, 600, 700, 800)}

    for s in range(n_seeds):
        rng = np.random.default_rng(40000 + s)
        perm = rng.permutation(6)
        flips = rng.choice([-1.0, 1.0], size=6)
        m = make_model(model_name, des.labels, dim=6, seed=40000 + s, device=device, **kw)
        p_c, t_c, e_c = [], [], []
        for seg in range(n_segs):
            p_hits, t_hits, e_hits = [], [], []
            for _blk in range(4):
                for idx in rng.permutation(len(des.train)):
                    it = des.train[int(idx)]
                    x = _bits_to_pm1(it.code, perm, flips)
                    pred = des.labels[int(np.argmax(m.classify(x)[0]))]
                    hit = int(pred == it.label)
                    if "prototype" in it.kind:
                        p_hits.append(hit)
                    elif "exception" in it.kind:
                        e_hits.append(hit)
                    else:
                        t_hits.append(hit)
                    m.study(x, it.label)
            p_c.append(float(np.mean(p_hits)))
            t_c.append(float(np.mean(t_hits)))
            e_c.append(float(np.mean(e_hits)))
        prot_curves.append(p_c); typ_curves.append(t_c); exc_curves.append(e_c)
        nls_accs.append(float(np.mean(t_c[-1:] + e_c[-1:])))

        # Per-t scale-space evaluation for diffusion models
        if isinstance(m, PureGenDiffusionLearner):
            X_typ = np.stack([_bits_to_pm1(it.code, perm, flips) for it in des.train if "exception" not in it.kind])
            y_typ = np.array([des.labels.index(it.label) for it in des.train if "exception" not in it.kind])
            X_exc = np.stack([_bits_to_pm1(it.code, perm, flips) for it in des.train if "exception" in it.kind])
            y_exc = np.array([des.labels.index(it.label) for it in des.train if "exception" in it.kind])
            for tv in per_t_res:
                pt = np.argmax(m.classify(X_typ, t_eval_override=[tv], n_eps_override=16), axis=1)
                pe = np.argmax(m.classify(X_exc, t_eval_override=[tv], n_eps_override=16), axis=1)
                per_t_res[tv]["typ"].append(float(np.mean(pt == y_typ)))
                per_t_res[tv]["exc"].append(float(np.mean(pe == y_exc)))

        # Quick LS comparison (first 4 segments)
        m_ls = make_model(model_name, des_ls.labels, dim=6, seed=41000 + s, device=device, **kw)
        hits_ls = []
        for _blk in range(16):
            for idx in rng.permutation(len(des_ls.train)):
                it = des_ls.train[int(idx)]
                x = _bits_to_pm1(it.code, perm, flips)
                hits_ls.append(int(des_ls.labels[int(np.argmax(m_ls.classify(x)[0]))] == it.label))
                m_ls.study(x, it.label)
        ls_accs.append(float(np.mean(hits_ls)))

    exc_arr = np.array(exc_curves)
    out = {
        "proto_curve": np.mean(prot_curves, axis=0).tolist(),
        "typ_curve": np.mean(typ_curves, axis=0).tolist(),
        "exc_curve": exc_arr.mean(axis=0).tolist(),
        "exc_seg1_mean": float(exc_arr[:, 0].mean()),
        "exc_seg1_se": float(exc_arr[:, 0].std(ddof=1) / math.sqrt(n_seeds)),
        "exc_final_mean": float(exc_arr[:, -1].mean()),
        "exc_final_se": float(exc_arr[:, -1].std(ddof=1) / math.sqrt(n_seeds)),
        "transition_shift": float(exc_arr[:, -1].mean() - exc_arr[:, 0].mean()),
        "early_below_chance_then_master": bool(exc_arr[:, 0].mean() < 0.50 and exc_arr[:, -1].mean() > 0.80),
        "ls_mean_acc": float(np.mean(ls_accs)),
    }
    if per_t_res[100]["exc"]:
        out["per_t"] = {
            str(tv): {"typ": float(np.mean(d["typ"])), "exc": float(np.mean(d["exc"]))}
            for tv, d in per_t_res.items()
        }
    return out


# =============================================================================
# 5. CF82 Exp 1, Exp 3, & Exp 4 (Medin et al. 1982)
# =============================================================================
def run_cf82(model_name: str, n_seeds: int = 24, device: str = "cuda", **kw) -> dict:
    des_c = correlated_feature_exp1("correlated")
    des_u = correlated_feature_exp1("uncorrelated")
    des_3 = correlated_feature_exp3()
    des_4 = correlated_feature_exp4()

    def _run_pair_fam(des, seed_base):
        prefs = []
        for s in range(n_seeds):
            rng = np.random.default_rng(seed_base + s)
            perm = rng.permutation(des.n_dims)
            flips = rng.choice([-1.0, 1.0], size=des.n_dims)
            m = make_model(model_name, des.labels, dim=des.n_dims, seed=seed_base + s, device=device, **kw)
            for _ in range(5):
                for idx in rng.permutation(len(des.train)):
                    m.study(_bits_to_pm1(des.train[int(idx)].code, perm, flips), des.train[int(idx)].label)
            X_te = np.stack([_bits_to_pm1(it.code, perm, flips) for it in des.test])
            fam = m.recognize(X_te)
            by_code = {tuple(it.code): float(fam[i]) for i, it in enumerate(des.test)}
            p_hits = []
            for p_item in des.extra["pairs"]:
                ca, cb = tuple(p_item[1]), tuple(p_item[2])
                if ca in by_code and cb in by_code:
                    p_hits.append(1.0 if by_code[ca] > by_code[cb] else (0.5 if by_code[ca] == by_code[cb] else 0.0))
            prefs.append(float(np.mean(p_hits)))
        return float(np.mean(prefs)), float(np.std(prefs, ddof=1) / math.sqrt(n_seeds))

    c_m, c_se = _run_pair_fam(des_c, 50000)
    u_m, u_se = _run_pair_fam(des_u, 51000)
    e3_m, e3_se = _run_pair_fam(des_3, 52000)

    # Exp 4: 2-disease supervised transfer (correlated pairs vs uncorrelated pairs)
    e4_corr, e4_unc = [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(53000 + s)
        perm = rng.permutation(4)
        flips = rng.choice([-1.0, 1.0], size=4)
        m = make_model(model_name, des_4.labels, dim=4, seed=53000 + s, device=device, **kw)
        for _ in range(8):
            for idx in rng.permutation(len(des_4.train)):
                it = des_4.train[int(idx)]
                m.study(_bits_to_pm1(it.code, perm, flips), it.label)
        X_te = np.stack([_bits_to_pm1(it.code, perm, flips) for it in des_4.test])
        P = m.classify(X_te)
        # Critical new items in Exp 4: Terrigitis preserves d3==d4, Midosis has d3!=d4
        c_h, u_h = [], []
        ti = des_4.labels.index("Terrigitis")
        for i, it in enumerate(des_4.test):
            if it.kind == "New":
                if it.code[2] == it.code[3]:
                    c_h.append(float(P[i, ti]))
                else:
                    u_h.append(float(P[i, ti]))
        if c_h and u_h:
            e4_corr.append(float(np.mean(c_h)))
            e4_unc.append(float(np.mean(u_h)))

    return {
        "exp1_corr_pref": c_m, "exp1_corr_se": c_se,
        "exp1_uncorr_pref": u_m, "exp1_uncorr_se": u_se,
        "exp1_corr_gt_uncorr": bool(c_m > u_m),
        "exp3_pref": e3_m, "exp3_se": e3_se,
        "exp4_corr": float(np.mean(e4_corr)) if e4_corr else None,
        "exp4_uncorr": float(np.mean(e4_unc)) if e4_unc else None,
    }


# =============================================================================
# 6. GB88 (Gluck & Bower 1988 — 3:1 Base-Rate Stream & Probability Matching)
# =============================================================================
def run_gb88(model_name: str, n_seeds: int = 24, device: str = "cuda", **kw) -> dict:
    des = gluck_bower()
    p_rare_s = np.array([0.6, 0.4, 0.3, 0.2])
    p_comm_s = np.array([0.2, 0.3, 0.4, 0.6])
    # Exact analytic P(Rare | pattern) for all 15 non-zero patterns
    pats = [tuple((i >> b) & 1 for b in range(4)) for i in range(1, 16)]
    pat_vecs = np.array([[1.0 if x == 1 else -1.0 for x in p] for p in pats], dtype=np.float32)
    true_post = []
    for p in pats:
        pr = 0.25 * np.prod([p_rare_s[j] if p[j] else 1 - p_rare_s[j] for j in range(4)])
        pc = 0.75 * np.prod([p_comm_s[j] if p[j] else 1 - p_comm_s[j] for j in range(4)])
        true_post.append(pr / (pr + pc))
    true_post = np.array(true_post)

    marg_lik, marg_pri, rhos_pm = [], [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(60000 + s)
        m = make_model(model_name, ("R", "C"), dim=4, seed=60000 + s, device=device, use_prior=False, **kw)
        # Stratified 3:1 stream: 63 Rare + 187 Common = 250 trials
        labs = ["R"] * 63 + ["C"] * 187
        rng.shuffle(labs)
        studied_pats = []
        for lab in labs:
            ps = p_rare_s if lab == "R" else p_comm_s
            while True:
                bits = tuple(int(rng.random() < ps[j]) for j in range(4))
                if sum(bits) > 0:
                    break
            v = np.array([1.0 if b else -1.0 for b in bits], dtype=np.float32)
            studied_pats.append((bits, v))
            m.study(v, lab)

        # Evaluate on all 15 patterns (likelihood-only AND with prior where supported; inspect.signature works with @torch.no_grad)
        _has_up = "use_prior" in inspect.signature(m.classify).parameters
        P_lik = m.classify(pat_vecs, use_prior=False)[:, 0] if _has_up else m.classify(pat_vecs)[:, 0]
        P_pri = m.classify(pat_vecs, use_prior=True)[:, 0] if _has_up else P_lik
        rhos_pm.append(float(spearmanr(P_pri, true_post).statistic))

        # Exact marginal P(Rare | S_i=1) over participant's studied patterns
        pat_map_lik = {p: float(P_lik[i]) for i, p in enumerate(pats)}
        pat_map_pri = {p: float(P_pri[i]) for i, p in enumerate(pats)}
        ml = [float(np.mean([pat_map_lik[b] for b, _ in studied_pats if b[j] == 1])) for j in range(4)]
        mp = [float(np.mean([pat_map_pri[b] for b, _ in studied_pats if b[j] == 1])) for j in range(4)]
        marg_lik.append(ml); marg_pri.append(mp)

    ml_arr, mp_arr = np.array(marg_lik), np.array(marg_pri)
    return {
        "marginal_lik_mean": ml_arr.mean(axis=0).tolist(),
        "marginal_pri_mean": mp_arr.mean(axis=0).tolist(),
        "prob_matching_spearman": float(np.mean(rhos_pm)),
        "s1_minus_s4_lik": float(ml_arr[:, 0].mean() - ml_arr[:, 3].mean()),
        "s1_minus_s4_pri": float(mp_arr[:, 0].mean() - mp_arr[:, 3].mean()),
    }


# =============================================================================
# 7. ME88 (Medin & Edelson 1988 — Inverse Base-Rate Effect, IBRE!)
# =============================================================================
def run_me88(model_name: str, n_seeds: int = 24, device: str = "cuda", **kw) -> dict:
    # 3 cues (I, PC, PR) coded in {-1, +1} or {0, 1}: use {0, 1} centered -> [-0.5, +0.5] * 2
    # Train: I+PC (1,1,0) -> C (3x), I+PR (1,0,1) -> R (1x), 15 blocks = 60 trials
    des = medin_edelson()
    def enc(code):
        return np.array([1.0 if int(c) == 1 else -1.0 for c in code], dtype=np.float32)

    pC_I, pR_PCPR, pC_IPC, pR_IPR = [], [], [], []
    pC_I_pri, pR_PCPR_pri = [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(70000 + s)
        m = make_model(model_name, ("C", "R"), dim=3, seed=70000 + s, device=device, use_prior=True, **kw)
        for _blk in range(15):
            block = [((1, 1, 0), "C")] * 3 + [((1, 0, 1), "R")] * 1
            rng.shuffle(block)
            for code, lab in block:
                m.study(enc(code), lab)
        X_te = np.stack([enc((1, 1, 0)), enc((1, 0, 1)), enc((1, 0, 0)), enc((0, 1, 1))])
        _has_up = "use_prior" in inspect.signature(m.classify).parameters
        P_pri = m.classify(X_te, use_prior=True) if _has_up else m.classify(X_te)
        P_lik = m.classify(X_te, use_prior=False) if _has_up else P_pri
        pC_IPC.append(float(P_pri[0, 0]))
        pR_IPR.append(float(P_pri[1, 1]))
        pC_I_pri.append(float(P_pri[2, 0]))
        pR_PCPR_pri.append(float(P_pri[3, 1]))
        pC_I.append(float(P_lik[2, 0]))
        pR_PCPR.append(float(P_lik[3, 1]))

    return {
        "acc_IPC": float(np.mean(pC_IPC)),
        "acc_IPR": float(np.mean(pR_IPR)),
        "pC_given_I_pri": float(np.mean(pC_I_pri)),
        "pR_given_PCPR_pri": float(np.mean(pR_PCPR_pri)),
        "pC_given_I_lik": float(np.mean(pC_I)),
        "pR_given_PCPR_lik": float(np.mean(pR_PCPR)),
        "ibre_lik_gap": float(np.mean(pR_PCPR) - (1.0 - np.mean(pC_I))),
        "ibre_pri_shows_both": bool(np.mean(pC_I_pri) > 0.50 and np.mean(pR_PCPR_pri) > 0.50),
    }


# =============================================================================
# 8. HV76 (Homa & Vosburgh 1976 — Full Size 3/6/9 x Low/Med/High Distortion)
# =============================================================================
def run_hv76_classic(model_name: str, n_seeds: int = 24, dim: int = 12, device: str = "cuda", **kw) -> dict:
    sizes = (3, 6, 9)
    sigmas = {"low": 0.45, "med": 0.75, "high": 1.15}
    res = {f"size{sz}": [] for sz in sizes}
    by_dist = {k: [] for k in ("proto", "low", "med", "high")}
    for s in range(n_seeds):
        rng = np.random.default_rng(80000 + s)
        protos = rng.normal(0.0, 1.0, size=(3, dim)).astype(np.float32)
        protos = protos / np.maximum(np.std(protos, axis=1, keepdims=True), 1e-6)
        m = make_model(model_name, ("0", "1", "2"), dim=dim, seed=80000 + s, device=device, use_prior=False, **kw)
        # Mixed distortion study items (sizes 3, 6, 9)
        study_items = []
        for ci, sz in enumerate(sizes):
            for k in range(sz):
                lv = ("low", "med", "high")[k % 3]
                x = protos[ci] + rng.normal(0.0, sigmas[lv], size=dim).astype(np.float32)
                study_items.append((x, str(ci)))
        for _ep in range(4):
            rng.shuffle(study_items)
            for x, lab in study_items:
                m.study(x, lab)
        # Evaluate on unseen prototypes + 9 new items per distortion per category
        for ci, sz in enumerate(sizes):
            p_pro = int(np.argmax(m.classify(protos[ci])[0]) == ci)
            by_dist["proto"].append(p_pro)
            cat_new = []
            for lv, sig in sigmas.items():
                X_new = protos[ci][None, :] + rng.normal(0.0, sig, size=(9, dim)).astype(np.float32)
                acc = float(np.mean(np.argmax(m.classify(X_new), axis=1) == ci))
                by_dist[lv].append(acc)
                cat_new.append(acc)
            res[f"size{sz}"].append(float(np.mean(cat_new)))
    return {
        "size3": float(np.mean(res["size3"])),
        "size6": float(np.mean(res["size6"])),
        "size9": float(np.mean(res["size9"])),
        "size9_minus_size3": float(np.mean(res["size9"]) - np.mean(res["size3"])),
        "proto": float(np.mean(by_dist["proto"])),
        "low": float(np.mean(by_dist["low"])),
        "med": float(np.mean(by_dist["med"])),
        "high": float(np.mean(by_dist["high"])),
        "distortion_gradient": bool(np.mean(by_dist["proto"]) >= np.mean(by_dist["low"]) > np.mean(by_dist["high"])),
    }


# =============================================================================
# 9. HC84 (Homa & Cultice 1984 — Full 2x4 Feedback x Low/Med/High/Mixed!)
# =============================================================================
def run_hc84_full(model_name: str, n_seeds: int = 16, dim: int = 12, device: str = "cuda", **kw) -> dict:
    sigmas = {"low": 0.40, "med": 0.70, "high": 1.05}
    out = {}
    dist_offsets = {"low": 0, "med": 100, "high": 200, "mixed": 300}
    for dist in ("low", "med", "high", "mixed"):
        fb_accs, nofb_accs = [], []
        for s in range(n_seeds):
            rng = np.random.default_rng(90000 + dist_offsets[dist] + s)
            protos = rng.normal(0.0, 1.0, size=(3, dim)).astype(np.float32)
            protos = protos / np.maximum(np.std(protos, axis=1, keepdims=True), 1e-6)
            study_items = []
            for ci, sz in enumerate((3, 6, 9)):
                for k in range(sz):
                    lv = ("low", "med", "high")[k % 3] if dist == "mixed" else dist
                    x = protos[ci] + rng.normal(0.0, sigmas[lv], size=dim).astype(np.float32)
                    study_items.append((x, ci))
            X_te, y_te = [], []
            for ci in range(3):
                for lv in ("low", "med", "high"):
                    for _ in range(5):
                        X_te.append(protos[ci] + rng.normal(0.0, sigmas[lv], size=dim).astype(np.float32))
                        y_te.append(ci)
            X_te = np.stack(X_te); y_te = np.array(y_te)

            # Feedback arm
            m_fb = make_model(model_name, ("0", "1", "2"), dim=dim, seed=91000 + s, device=device, **kw)
            for _ep in range(3):
                for idx in rng.permutation(len(study_items)):
                    x, ci = study_items[int(idx)]
                    m_fb.study(x, str(ci))
            fb_accs.append(float(np.mean(np.argmax(m_fb.classify(X_te), axis=1) == y_te)))

            # No-Feedback arm (skip for purely supervised models like ALCOVE/MLP)
            if model_name in ("alcove", "mlp"):
                nofb_accs.append(float("nan"))
            else:
                m_nf = make_model(model_name, ("0", "1", "2"), dim=dim, seed=92000 + s, device=device, **kw)
                # Genuinely random trial order (NO oracle class-ordered initial trials!)
                for _ep in range(3):
                    for idx in rng.permutation(len(study_items)).tolist():
                        m_nf.study(study_items[int(idx)][0], None)
                preds = np.argmax(m_nf.classify(X_te), axis=1)
                nofb_accs.append(hungarian_acc(y_te, preds, k=3))

        out[dist] = {
            "fb_mean": float(np.mean(fb_accs)),
            "nofb_mean": None if np.isnan(nofb_accs[0]) else float(np.mean(nofb_accs)),
            "nofb_se": None if np.isnan(nofb_accs[0]) else float(np.std(nofb_accs, ddof=1) / math.sqrt(n_seeds)),
        }
    return out


# =============================================================================
# 10. Fan Effect (Anderson 1974 / Reder & Ross 1983 — Exact cobweb-psych Design!)
# =============================================================================
def run_fan_effect(model_name: str, n_seeds: int = 24, device: str = "cuda", **kw) -> dict:
    # Exact tuples (Person 0..5, Theme 0..1, Predicate 0..11) from cobweb-psych/fan-effect
    targets = [
        (0, 0, 0), (0, 0, 1), (0, 0, 2),       # Fan 3
        (1, 0, 3), (1, 0, 4),                   # Fan 2
        (2, 0, 5),                              # Fan 1
        (3, 1, 6), (3, 1, 7), (3, 1, 8),       # Fan 3
        (4, 1, 9), (4, 1, 10),                  # Fan 2
        (5, 1, 11),                             # Fan 1
    ]
    rel_foils = [
        (0, 0, 3), (0, 0, 4), (0, 0, 5),
        (1, 0, 0), (1, 0, 1), (2, 0, 2),
        (3, 1, 9), (3, 1, 10), (3, 1, 11),
        (4, 1, 6), (4, 1, 7), (5, 1, 8),
    ]
    unrel_foils = [
        (0, 1, 9), (0, 1, 10), (0, 1, 11),
        (1, 1, 6), (1, 1, 7), (2, 1, 8),
        (3, 0, 3), (3, 0, 4), (3, 0, 5),
        (4, 0, 0), (4, 0, 1), (5, 0, 2),
    ]
    fan_map = {0: 3, 3: 3, 1: 2, 4: 2, 2: 1, 5: 1}
    dim = 6 + 2 + 12  # 20-D exact one-hot standardized

    def enc(it):
        return _onehot_standardized(it, (6, 2, 12))

    X_tgt = np.stack([enc(it) for it in targets])
    X_rel = np.stack([enc(it) for it in rel_foils])
    X_unr = np.stack([enc(it) for it in unrel_foils])
    fans = [fan_map[it[0]] for it in targets]

    mem_by_fan = {1: [], 2: [], 3: []}
    mem_margin_by_fan = {1: [], 2: [], 3: []}
    cat_by_fan = {1: [], 2: [], 3: []}
    for s in range(n_seeds):
        rng = np.random.default_rng(110000 + s)
        # Train on studied targets (Memory familiarity) + Theme categorization (Theme 0 vs Theme 1)
        m = make_model(model_name, ("T0", "T1"), dim=dim, seed=110000 + s, device=device, **kw)
        for _ep in range(6):
            for idx in rng.permutation(len(targets)):
                it = targets[int(idx)]
                m.study(enc(it), f"T{it[1]}")
        # Memory retrieval strength = familiarity(target) - familiarity(related foil) (higher = faster RT!)
        # Wait: in Anderson (1974), Fan 1 has HIGHER retrieval strength (shorter RT) than Fan 3!
        fam_t = m.recognize(X_tgt)
        fam_r = m.recognize(X_rel)
        fam_u = m.recognize(X_unr)
        # Categorization plausibility = P(Theme matches Person's Theme) on Target vs Unrelated Foil
        P_t = m.classify(X_tgt)
        P_u = m.classify(X_unr)
        for i, fz in enumerate(fans):
            mem_by_fan[fz].append(float(fam_t[i]))
            mem_margin_by_fan[fz].append(float(fam_t[i] - fam_r[i]))
            # Plausibility gap: Target familiarity - Unrelated foil familiarity
            cat_by_fan[fz].append(float(fam_t[i] - fam_u[i]))

    m1, m2, m3 = [float(np.mean(mem_margin_by_fan[k])) for k in (1, 2, 3)]
    r1, r2, r3 = [float(np.mean(mem_by_fan[k])) for k in (1, 2, 3)]
    c1, c2, c3 = [float(np.mean(cat_by_fan[k])) for k in (1, 2, 3)]
    return {
        "mem_fam_fan123": [r1, r2, r3],
        "mem_margin_fan123": [m1, m2, m3],
        "cat_margin_fan123": [c1, c2, c3],
        "fan_effect_monotonic_margin": bool(m1 > m2 > m3),
        "fan_effect_1_gt_3": bool(m1 > m3),
        "reder_ross_cat_reversal_or_flatten": bool((c3 - c1) > (m3 - m1)),
    }


# =============================================================================
# 11. Basic-Level Advantage (Murphy & Smith 1982 / Corter & Gluck 1992 — Exact 16-Tool Taxonomy!)
# =============================================================================
def run_basic_level_murphy82(model_name: str, n_seeds: int = 16, device: str = "cuda", **kw) -> dict:
    # Exact 16 tools from cobweb-psych/basic-level-advantage/smith_and_murphy_exp1.py
    # (Handle 0..4, Shaft 0..4, Head 0..5, Size 0..1) -> (Sup 0..1, Bas 0..3, Sub 0..7)
    tools = [
        (0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 1, 0, 0, 0),
        (0, 0, 1, 0, 0, 0, 1), (0, 0, 1, 1, 0, 0, 1),
        (1, 1, 2, 0, 0, 1, 2), (1, 1, 2, 1, 0, 1, 2),
        (2, 1, 2, 0, 0, 1, 3), (2, 1, 2, 1, 0, 1, 3),
        (3, 2, 3, 0, 1, 2, 4), (3, 2, 3, 1, 1, 2, 4),
        (3, 2, 4, 0, 1, 2, 5), (3, 2, 4, 1, 1, 2, 5),
        (4, 3, 5, 0, 1, 3, 6), (4, 3, 5, 1, 1, 3, 6),
        (4, 4, 5, 0, 1, 3, 7), (4, 4, 5, 1, 1, 3, 7),
    ]
    X = np.stack([_onehot_standardized(t[:4], (5, 5, 6, 2)) for t in tools])  # (16, 18)
    y_sup = np.array([t[4] for t in tools])
    y_bas = np.array([t[5] for t in tools])
    y_sub = np.array([t[6] for t in tools])

    # Part A: Speed of learning (2-epoch online verification accuracy at each taxonomic level!)
    acc_sup, acc_bas, acc_sub = [], [], []
    mode_bas_peak, mode_sub_peak = [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(120000 + s)
        for y_lvl, n_c, acc_list in [(y_sup, 2, acc_sup), (y_bas, 4, acc_bas), (y_sub, 8, acc_sub)]:
            labs = [str(i) for i in range(n_c)]
            m = make_model(model_name, labs, dim=18, seed=120000 + s * 10 + n_c, device=device, **kw)
            # 3 shuffled passes: score 2-way chance-matched verification (true vs random foil label)
            hits = []
            for ep in range(3):
                for idx in rng.permutation(16):
                    p = m.classify(X[idx])[0]
                    true_c = int(y_lvl[idx])
                    foil_c = int(rng.choice([c for c in range(n_c) if c != true_c]))
                    hits.append(1.0 if p[true_c] > p[foil_c] else (0.5 if p[true_c] == p[foil_c] else 0.0))
                    m.study(X[idx], str(true_c))
            acc_list.append(float(np.mean(hits)))

        # Part B: Unsupervised multi-t mode hierarchy ARI for diffusion models!
        if model_name in ("pure_gen_iso", "pure_gen_immse"):
            m_u = make_model(model_name, ("0",), dim=18, seed=125000 + s, device=device, **kw)
            for _ep in range(8):
                for idx in rng.permutation(16):
                    m_u.study(X[idx], "0")
            best_b, best_s = 0.0, 0.0
            for tv in (150, 300, 450, 550, 650, 750):
                modes = m_u.score_ascent_modes(X, t_val=tv, cond_idx=0, n_steps=60, lr=0.10)
                # Connected-component clustering of converged modes
                dists = np.sqrt(np.mean((modes[:, None, :] - modes[None, :, :]) ** 2, axis=-1))
                labels = np.full(16, -1)
                cid = 0
                for i in range(16):
                    if labels[i] == -1:
                        labels[dists[i] < 0.25] = cid
                        cid += 1
                best_b = max(best_b, float(adjusted_rand_score(y_bas, labels)))
                best_s = max(best_s, float(adjusted_rand_score(y_sub, labels)))
            mode_bas_peak.append(best_b); mode_sub_peak.append(best_s)

    out = {
        "verify_sup": float(np.mean(acc_sup)),
        "verify_bas": float(np.mean(acc_bas)),
        "verify_sub": float(np.mean(acc_sub)),
        "basic_beats_sub": bool(np.mean(acc_bas) > np.mean(acc_sub)),
        "basic_beats_both": bool(np.mean(acc_bas) > np.mean(acc_sub) and np.mean(acc_bas) >= np.mean(acc_sup) - 0.005),
    }
    if mode_bas_peak:
        out["unsupervised_mode_basic_ari"] = float(np.mean(mode_bas_peak))
        out["unsupervised_mode_sub_ari"] = float(np.mean(mode_sub_peak))
    return out


# =============================================================================
# 12. Posner & Keele (1968, 1970) — Prototype Abstraction & Delayed Forgetting!
# =============================================================================
def run_posner_keele_1970(model_name: str, n_seeds: int = 24, dim: int = 12, device: str = "cuda", **kw) -> dict:
    """Tests immediate vs. delayed (trace-diffusion coarse-t) accuracy on Old Exemplars vs. Unseen Prototypes."""
    imm_old, imm_pro, imm_new = [], [], []
    del_old, del_pro, del_new = [], [], []
    for s in range(n_seeds):
        rng = np.random.default_rng(130000 + s)
        protos = rng.normal(0.0, 1.0, size=(3, dim)).astype(np.float32)
        protos = protos / np.maximum(np.std(protos, axis=1, keepdims=True), 1e-6)
        # 4 studied high-distortion exemplars per category (exact Posner & Keele 1968/1970!)
        old_X, old_y = [], []
        for ci in range(3):
            for _ in range(4):
                old_X.append(protos[ci] + rng.normal(0.0, 0.95, size=dim).astype(np.float32))
                old_y.append(ci)
        old_X = np.stack(old_X); old_y = np.array(old_y)
        new_X, new_y = [], []
        for ci in range(3):
            for _ in range(6):
                new_X.append(protos[ci] + rng.normal(0.0, 0.95, size=dim).astype(np.float32))
                new_y.append(ci)
        new_X = np.stack(new_X); new_y = np.array(new_y)
        pro_y = np.array([0, 1, 2])

        m = make_model(model_name, ("0", "1", "2"), dim=dim, seed=130000 + s, device=device, use_prior=False, **kw)
        for _ep in range(8):
            for idx in rng.permutation(len(old_X)):
                m.study(old_X[int(idx)], str(old_y[int(idx)]))

        if isinstance(m, PureGenDiffusionLearner):
            # Immediate = fine diffusion scale (t=100,200); Delayed = coarse trace-diffusion scale (t=700,800)!
            imm_old.append(float(np.mean(np.argmax(m.classify(old_X, t_eval_override=[100, 200], n_eps_override=16), axis=1) == old_y)))
            imm_pro.append(float(np.mean(np.argmax(m.classify(protos, t_eval_override=[100, 200], n_eps_override=16), axis=1) == pro_y)))
            imm_new.append(float(np.mean(np.argmax(m.classify(new_X, t_eval_override=[100, 200], n_eps_override=16), axis=1) == new_y)))
            del_old.append(float(np.mean(np.argmax(m.classify(old_X, t_eval_override=[700, 800], n_eps_override=16), axis=1) == old_y)))
            del_pro.append(float(np.mean(np.argmax(m.classify(protos, t_eval_override=[700, 800], n_eps_override=16), axis=1) == pro_y)))
            del_new.append(float(np.mean(np.argmax(m.classify(new_X, t_eval_override=[700, 800], n_eps_override=16), axis=1) == new_y)))
        else:
            # Non-diffusion models: immediate readout; delayed = Gaussian probe noise sigma=0.75 (matched SNR)
            imm_old.append(float(np.mean(np.argmax(m.classify(old_X), axis=1) == old_y)))
            imm_pro.append(float(np.mean(np.argmax(m.classify(protos), axis=1) == pro_y)))
            imm_new.append(float(np.mean(np.argmax(m.classify(new_X), axis=1) == new_y)))
            noise_o = rng.normal(0.0, 0.75, size=old_X.shape).astype(np.float32)
            noise_p = rng.normal(0.0, 0.75, size=protos.shape).astype(np.float32)
            noise_n = rng.normal(0.0, 0.75, size=new_X.shape).astype(np.float32)
            del_old.append(float(np.mean(np.argmax(m.classify(old_X + noise_o), axis=1) == old_y)))
            del_pro.append(float(np.mean(np.argmax(m.classify(protos + noise_p), axis=1) == pro_y)))
            del_new.append(float(np.mean(np.argmax(m.classify(new_X + noise_n), axis=1) == new_y)))

    drop_old = float(np.mean(imm_old) - np.mean(del_old))
    drop_pro = float(np.mean(imm_pro) - np.mean(del_pro))
    return {
        "imm_old": float(np.mean(imm_old)), "imm_proto": float(np.mean(imm_pro)), "imm_new": float(np.mean(imm_new)),
        "del_old": float(np.mean(del_old)), "del_proto": float(np.mean(del_pro)), "del_new": float(np.mean(del_new)),
        "drop_old": drop_old, "drop_proto": drop_pro,
        "proto_resists_forgetting": bool(drop_old > drop_pro + 0.02 and np.mean(del_pro) > np.mean(del_old)),
    }
