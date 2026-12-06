"""Causal Neurosymbolic Test: Selective Dimensional Attention on Shepard, Hovland & Jenkins (1961)
Types I, II, IV, VI with Real Human Faces (CelebA-6).

Directly tests the neurosymbolic prediction from Track 2B:
  - Both isotropic End-to-End RDM and unweighted Continuous Cobweb fail human Type II < Type IV
    (producing I < IV < II < VI) because neither incorporates selective dimensional attention (Nosofsky 1986).
  - Adding the EXACT SAME 256-d Nosofsky/ALCOVE diagonal attention mechanism a = D * softmax(phi)
    updated trial-by-trial by classification feedback is tested across FOUR matched models:
      1. Prototype vs Attn-Prototype (negative control: unimodal -> MUST still fail Type II XOR!)
      2. GCM       vs Attn-GCM       (classic ALCOVE benchmark)
      3. Cobweb    vs Attn-Cobweb    (symbolic neurosymbolic counterpart)
      4. RDM       vs Attn-RDM       (neural diffusion proxy, rank=2, k_steps=2, x0_norm)

Evaluated in TWO real-face regimes (N=12 participants, 24 blocks of 8 trials each):
  - Regime A (canonical_8faces): Classic 8-stimulus SHJ instantiated with 8 real CelebA portraits
    (Male x Accessory x Smiling; freshly sampled per participant). Isolates selective attention cleanly.
  - Regime B (varied_faces): Fresh, never-repeated real human face on every single study & test trial
    (Male x Accessory x Smiling). Tests generalization of selective attention under perceptual variation.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import ttest_rel

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import designs  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from dpsych.rdm_learner import EndToEndRDMLearner  # noqa: E402

dev = torch.device("cuda")


def mean_ci(arr):
    a = np.asarray(arr, dtype=np.float64)
    m = a.mean(axis=0)
    se = a.std(axis=0, ddof=1) / math.sqrt(len(a)) if len(a) > 1 else np.zeros_like(m)
    return {"mean": m.tolist(), "ci95": (1.96 * se).tolist()}


# ---------------- Matched Baseline Models (With Optional 256-d ALCOVE Attention) ----------------
class AttnProto:
    """Unimodal Prototype classifier with optional 256-d ALCOVE diagonal attention (negative control for Type II)."""

    def __init__(self, labels, D=256, scale=8.0, attn_lr=0.0, attn_wd=1e-2):
        self.labels = list(labels)
        self.D, self.L, self.scale = D, len(labels), scale
        self.sum_z = np.zeros((self.L, D), dtype=np.float64)
        self.cnt = np.zeros(self.L, dtype=np.float64)
        self.attn_lr = float(attn_lr)
        self.attn_wd = float(attn_wd)
        self.phi = np.zeros(D, dtype=np.float64)
        self.m_adam = np.zeros(D); self.v_adam = np.zeros(D); self.step_i = 0

    def _a(self):
        if self.attn_lr <= 0:
            return np.ones(self.D, dtype=np.float64)
        e = np.exp(self.phi - self.phi.max())
        return self.D * (e / e.sum())

    def _scores(self, Z, a):
        means = self.sum_z / np.maximum(self.cnt[:, None], 1.0)
        # (B, L) weighted mean squared distance
        d2 = (((Z[:, None, :] - means[None, :, :]) ** 2) * a[None, None, :]).mean(2)
        return -self.scale * d2

    def _step_attn(self, z, yi):
        if self.attn_lr <= 0 or np.any(self.cnt == 0):
            return
        means = self.sum_z / np.maximum(self.cnt[:, None], 1.0)
        sq = ((z[None, :] - means) ** 2) / self.D  # (L, D)
        a = self._a()
        logits = -self.scale * (sq * a[None, :]).sum(1)
        logits -= logits.max()
        p = np.exp(logits); p /= p.sum()
        # dL/da = sum_c (p_c - 1_{c=y}) * (-scale * sq_c)
        target = np.zeros(self.L); target[yi] = 1.0
        dl_da = -self.scale * ((p - target)[:, None] * sq).sum(0)
        # a = D * s, da_j/dphi_k = a_j (delta_jk - s_k) -> dL/dphi = a * (dl_da - (a @ dl_da)/D)
        g = a * (dl_da - float(np.dot(a, dl_da)) / self.D) + self.attn_wd * (2.0 * self.phi / self.D)
        self.step_i += 1
        self.m_adam = 0.9 * self.m_adam + 0.1 * g
        self.v_adam = 0.999 * self.v_adam + 0.001 * (g * g)
        mh = self.m_adam / (1.0 - 0.9 ** self.step_i)
        vh = self.v_adam / (1.0 - 0.999 ** self.step_i)
        self.phi -= self.attn_lr * mh / (np.sqrt(vh) + 1e-8)

    def study(self, z, label, **_):
        zn = z.detach().cpu().numpy().reshape(-1).astype(np.float64)
        yi = self.labels.index(label)
        self._step_attn(zn, yi)
        self.sum_z[yi] += zn
        self.cnt[yi] += 1.0

    def classify(self, Z, **_):
        Zn = Z.detach().cpu().numpy().astype(np.float64)
        if np.any(self.cnt == 0):
            return np.full((len(Zn), self.L), 1.0 / self.L)
        logits = self._scores(Zn, self._a())
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits); return p / p.sum(1, keepdims=True)


class AttnGCM:
    """GCM / ALCOVE exemplar model with optional 256-d diagonal selective attention."""

    def __init__(self, labels, D=256, c_sens=8.0, attn_lr=0.0, attn_wd=1e-2):
        self.labels = list(labels)
        self.D, self.L, self.c = D, len(labels), c_sens
        self.X, self.Y = [], []
        self.attn_lr = float(attn_lr)
        self.attn_wd = float(attn_wd)
        self.phi = np.zeros(D, dtype=np.float64)
        self.m_adam = np.zeros(D); self.v_adam = np.zeros(D); self.step_i = 0

    def _a(self):
        if self.attn_lr <= 0:
            return np.ones(self.D, dtype=np.float64)
        e = np.exp(self.phi - self.phi.max())
        return self.D * (e / e.sum())

    def _step_attn(self, z, yi):
        if self.attn_lr <= 0 or len(self.X) < self.L:
            return
        X = np.stack(self.X)  # (N, D)
        Y = np.array(self.Y)
        if len(np.unique(Y)) < self.L:
            return
        sq = ((z[None, :] - X) ** 2) / self.D  # (N, D)
        a = self._a()
        d2 = (sq * a[None, :]).sum(1)  # (N,)
        log_k = -self.c * d2
        log_k -= log_k.max()
        k = np.exp(log_k)  # (N,)
        # Class similarity S_l = sum_{i in l} k_i; P(l) = S_l / sum S
        S = np.array([k[Y == l].sum() for l in range(self.L)]) + 1e-12
        p = S / S.sum()
        # d log S_l / da = sum_{i in l} (k_i / S_l) * (-c * sq_i)
        dlogS_da = np.zeros((self.L, self.D))
        for l in range(self.L):
            m = (Y == l)
            if m.any():
                w_i = k[m] / S[l]
                dlogS_da[l] = -self.c * (w_i[:, None] * sq[m]).sum(0)
        target = np.zeros(self.L); target[yi] = 1.0
        # L = -log p_y = -log S_y + log sum_l S_l -> dL/da = sum_l (p_l - 1_{l=y}) * dlogS_l/da
        dl_da = ((p - target)[:, None] * dlogS_da).sum(0)
        g = a * (dl_da - float(np.dot(a, dl_da)) / self.D) + self.attn_wd * (2.0 * self.phi / self.D)
        self.step_i += 1
        self.m_adam = 0.9 * self.m_adam + 0.1 * g
        self.v_adam = 0.999 * self.v_adam + 0.001 * (g * g)
        mh = self.m_adam / (1.0 - 0.9 ** self.step_i)
        vh = self.v_adam / (1.0 - 0.999 ** self.step_i)
        self.phi -= self.attn_lr * mh / (np.sqrt(vh) + 1e-8)

    def study(self, z, label, **_):
        zn = z.detach().cpu().numpy().reshape(-1).astype(np.float64)
        yi = self.labels.index(label)
        self._step_attn(zn, yi)
        self.X.append(zn); self.Y.append(yi)

    def classify(self, Z, **_):
        Zn = Z.detach().cpu().numpy().astype(np.float64)
        if not self.X:
            return np.full((len(Zn), self.L), 1.0 / self.L)
        X = np.stack(self.X); Y = np.array(self.Y)
        a = self._a()
        # (B, N)
        d2 = (((Zn[:, None, :] - X[None, :, :]) ** 2) * a[None, None, :]).mean(2)
        lk = -self.c * d2
        lk -= lk.max(1, keepdims=True)
        K = np.exp(lk)
        out = np.zeros((len(Zn), self.L))
        for l in range(self.L):
            m = (Y == l)
            if m.any():
                out[:, l] = K[:, m].sum(1)
        out += 1e-12
        return out / out.sum(1, keepdims=True)


class AttnContinuousCobweb:
    """Continuous Gaussian Cobweb with optional 256-d Nosofsky/ALCOVE selective dimensional attention.
    Attention a = D * softmax(phi) weights BOTH Category Utility splits AND node Gaussian log-likelihoods."""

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
            ss_d = np.maximum(self.sum_z2 - (self.sum_z ** 2) / max(n, 1e-12), 0.0)
            md = self.sum_z / max(n, 1e-12)
            var = (ss_d + n * (md - mu) ** 2 + prior_n * (var0 + (mu0 - mu) ** 2)) / (n + prior_n) + 1e-3
            return mu, var

        def entropy(self, prior_n, mu0, var0, label_w, a_norm):
            _, var = self.mean_var(prior_n, mu0, var0)
            hz = float((0.5 * np.log(2.0 * math.pi * math.e * var) * a_norm).sum())
            p_l = (self.lab_counts + 1.0) / (self.n + len(self.lab_counts))
            hl = float(-(p_l * np.log(p_l)).sum())
            return hz + label_w * hl

    def __init__(self, labels, D=256, prior_n=4.0, label_w=0.5, max_children=4, max_depth=6,
                 max_nodes=80, attn_lr=0.0, attn_wd=1e-2):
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
        self.attn_lr = float(attn_lr)
        self.attn_wd = float(attn_wd)
        self.phi = np.zeros(D, dtype=np.float64)
        self.m_adam = np.zeros(D); self.v_adam = np.zeros(D); self.step_i = 0

    def _a(self):
        if self.attn_lr <= 0:
            return np.ones(self.D, dtype=np.float64)
        e = np.exp(self.phi - self.phi.max())
        return self.D * (e / e.sum())

    def _collect_nodes(self):
        nodes = []
        q = [self.root]
        while q and len(nodes) < self.max_nodes:
            u = q.pop(0)
            nodes.append(u)
            q.extend(u.children)
        return nodes

    def _step_attn(self, z, yi):
        if self.attn_lr <= 0 or self.root.n < self.L + 2:
            return
        nodes = self._collect_nodes()
        if len(nodes) < 2:
            return
        a = self._a()
        alpha_l = 1.0
        # Per-node per-dim log-likelihood term ll_kd = -0.5 * ((z-mu)^2/var + log(2pi*var)) / D
        ll_kd = np.empty((len(nodes), self.D), dtype=np.float64)
        log_n = np.empty(len(nodes), dtype=np.float64)
        P_lab = np.empty((len(nodes), self.L), dtype=np.float64)
        for k, nd in enumerate(nodes):
            mu, var = nd.mean_var(self.prior_n, self.mu0, self.var0)
            ll_kd[k] = -0.5 * (((z - mu) ** 2) / var + np.log(2.0 * math.pi * var)) / self.D
            log_n[k] = math.log(nd.n + 1e-6)
            P_lab[k] = (nd.lab_counts + alpha_l) / (nd.n + self.L * alpha_l)
        logits_k = 16.0 * (ll_kd @ a) + log_n  # (K,)
        logits_k -= logits_k.max()
        w = np.exp(logits_k); w /= w.sum()  # (K,)
        p = w @ P_lab  # (L,)
        py = max(float(p[yi]), 1e-12)
        # L = -log(sum_k w_k P_lab[k, y])
        # dL/dlogits_k = -w_k * (P_lab[k, y] / py - 1)
        dl_dlogk = -w * (P_lab[:, yi] / py - 1.0)
        dl_da = 16.0 * (dl_dlogk @ ll_kd)  # (D,)
        g = a * (dl_da - float(np.dot(a, dl_da)) / self.D) + self.attn_wd * (2.0 * self.phi / self.D)
        self.step_i += 1
        self.m_adam = 0.9 * self.m_adam + 0.1 * g
        self.v_adam = 0.999 * self.v_adam + 0.001 * (g * g)
        mh = self.m_adam / (1.0 - 0.9 ** self.step_i)
        vh = self.v_adam / (1.0 - 0.999 ** self.step_i)
        self.phi -= self.attn_lr * mh / (np.sqrt(vh) + 1e-8)

    def _cu_gain(self, parent, z, yi, target_idx, a_norm):
        tot = parent.n + 1.0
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
                hz = float((0.5 * np.log(2.0 * math.pi * math.e * var) * a_norm).sum())
                pl = (lc + 1.0) / (n_new + self.L)
                hl = float(-(pl * np.log(pl)).sum())
                h_sum += (n_new / tot) * (hz + self.label_w * hl)
            else:
                h_sum += (ch.n / tot) * ch.entropy(self.prior_n, self.mu0, self.var0, self.label_w, a_norm)
        if target_idx == -1:
            tmp = self.Node(self.D, self.L)
            tmp.update(z, yi)
            h_sum += (1.0 / tot) * tmp.entropy(self.prior_n, self.mu0, self.var0, self.label_w, a_norm)
        return -h_sum

    def study(self, z, label, **_):
        zn = z.detach().cpu().numpy().reshape(-1).astype(np.float64)
        yi = self.labels.index(label)
        self._step_attn(zn, yi)
        a_norm = self._a() / self.D
        cur = self.root
        for _ in range(self.max_depth):
            cur.update(zn, yi)
            if cur.n == 1.0:
                break
            if not cur.children:
                if cur.n >= 2.0:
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
            best_g, best_i = -1e18, 0
            for ci in range(len(cur.children)):
                g = self._cu_gain(cur, zn, yi, ci, a_norm)
                if g > best_g:
                    best_g, best_i = g, ci
            if len(cur.children) < self.max_children:
                g_new = self._cu_gain(cur, zn, yi, -1, a_norm)
                if g_new > best_g:
                    nc = self.Node(self.D, self.L, cur)
                    nc.update(zn, yi)
                    cur.children.append(nc)
                    break
            cur = cur.children[best_i]

    def classify(self, Z, **_):
        Zn = Z.detach().cpu().numpy().astype(np.float64)
        if self.root.n == 0:
            return np.full((len(Zn), self.L), 1.0 / self.L)
        nodes = self._collect_nodes()
        a_norm = self._a() / self.D
        lps = []
        for nd in nodes:
            mu, var = nd.mean_var(self.prior_n, self.mu0, self.var0)
            ll = -0.5 * ((((Zn - mu) ** 2) / var + np.log(2.0 * math.pi * var)) * a_norm[None, :]).sum(1)
            lps.append(16.0 * ll + math.log(nd.n + 1e-6))
        lps = np.stack(lps, 1)
        lps -= lps.max(1, keepdims=True)
        w = np.exp(lps); w /= w.sum(1, keepdims=True)
        alpha_l = 1.0
        P_lab = np.stack([(nd.lab_counts + alpha_l) / (nd.n + self.L * alpha_l) for nd in nodes], 0)
        out = w @ P_lab
        return out / out.sum(1, keepdims=True)


def main():
    t0 = time.time()
    print("=== SHJ Selective-Attention Causal Experiment (Real CelebA-6 Faces) ===", flush=True)
    rdm_eps, _ = load_rcg(dev, verbose=True)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    t_eval = (100, 200, 300, 400, 500, 600, 700, 800)

    cz = np.load(os.path.join(ROOT, "results", "rcg_celeba6_128_z.npz"))
    Z_all, B_all = cz["Z"], cz["B"]
    # 3 most salient balanced face attributes: Male (4), Accessory (2), Smiling (1)
    ATTR3 = [4, 2, 1]
    subB = B_all[:, ATTR3]
    tr3, va3 = {}, {}
    for code in itertools.product((0, 1), repeat=3):
        idx = np.flatnonzero(np.all(subB == np.array(code), axis=1))
        mid = max(1, int(0.7 * len(idx)))
        tr3[code] = Z_all[idx[:mid]]
        va3[code] = Z_all[idx[mid:]]

    shj_types = ["shj_type1", "shj_type2", "shj_type4", "shj_type6"]
    n_subj = 12
    n_blocks = 24
    probe_every = 2

    RDM_BASE_KW = dict(
        rank=2, lr=3e-4, k_steps=2, n_noise=32, prior_wd=1e-3,
        optim="adam", t_min=50, t_max=900, t_eval=t_eval, readout="x0_norm", n_eps=3,
    )

    models = [
        ("prototype_iso",  lambda s, l: AttnProto(l, attn_lr=0.0)),
        ("prototype_attn", lambda s, l: AttnProto(l, attn_lr=0.20, attn_wd=1e-2)),
        ("gcm_iso",        lambda s, l: AttnGCM(l, c_sens=8.0, attn_lr=0.0)),
        ("gcm_attn",       lambda s, l: AttnGCM(l, c_sens=8.0, attn_lr=0.20, attn_wd=1e-2)),
        ("cobweb_iso",     lambda s, l: AttnContinuousCobweb(l, attn_lr=0.0)),
        ("cobweb_attn",    lambda s, l: AttnContinuousCobweb(l, attn_lr=0.20, attn_wd=1e-2)),
        ("rdm_iso",        lambda s, l: EndToEndRDMLearner(rdm_eps.mlp, ac, l, dev, seed=s, attn_lr=0.0, **RDM_BASE_KW)),
        ("rdm_attn",       lambda s, l: EndToEndRDMLearner(rdm_eps.mlp, ac, l, dev, seed=s, attn_lr=0.20, attn_wd=1e-2, **RDM_BASE_KW)),
    ]

    out = {"attr3": ["Male", "Accessory", "Smiling"], "n_subj": n_subj, "n_blocks": n_blocks}

    for regime in ("canonical_8faces", "varied_faces"):
        print(f"\n================ REGIME: {regime} ================", flush=True)
        reg_res = {}
        for mname, mk in models:
            ts = time.time()
            m_res = {}
            subj_errs = {}
            for tname in shj_types:
                des = designs.DESIGNS[tname]()
                curves = []
                errs_per_subj = []
                for s in range(n_subj):
                    rng = np.random.default_rng(9000 + s + 100 * shj_types.index(tname))
                    perm = rng.permutation(3)
                    flip = rng.integers(0, 2, size=3)
                    L = mk(s, ("A", "B"))

                    def map3(code):
                        c = [0, 0, 0]
                        for d_i, b in enumerate(code):
                            c[perm[d_i]] = b ^ int(flip[d_i])
                        return tuple(c)

                    # In canonical_8faces: pick 1 real human face per 3-bit corner (8 distinct portraits)
                    canon_map = {}
                    if regime == "canonical_8faces":
                        for it in des.train:
                            pool = tr3[map3(it.code)]
                            canon_map[it.code] = pool[rng.integers(len(pool))]

                    # Probe batch
                    pr_z, pr_y = [], []
                    for it in des.test:
                        if regime == "canonical_8faces":
                            pr_z.append(canon_map[it.code][None, :])
                            pr_y.append(0 if it.label == "A" else 1)
                        else:
                            vp = va3[map3(it.code)]
                            picks = rng.integers(len(vp), size=6)
                            pr_z.append(vp[picks])
                            pr_y.extend([0 if it.label == "A" else 1] * 6)
                    Z_pr = torch.from_numpy(np.concatenate(pr_z, 0)).to(dev, dtype=torch.float32)
                    pr_y = np.array(pr_y)

                    sc = []
                    for blk in range(n_blocks):
                        for it_i in rng.permutation(len(des.train)):
                            it = des.train[it_i]
                            if regime == "canonical_8faces":
                                z_np = canon_map[it.code]
                            else:
                                pool = tr3[map3(it.code)]
                                z_np = pool[rng.integers(len(pool))]
                            z = torch.from_numpy(z_np).to(dev, dtype=torch.float32)
                            L.study(z, it.label, lab_context=False)
                        if (blk + 1) % probe_every == 0:
                            probs = L.classify(Z_pr)
                            sc.append(float(probs[np.arange(len(pr_y)), pr_y].mean()))
                    curves.append(sc)
                    errs_per_subj.append(float(np.sum(1.0 - np.array(sc))))

                subj_errs[tname] = np.array(errs_per_subj)
                m_res[tname] = {
                    "curve": mean_ci(curves),
                    "error_sum": float(np.mean(errs_per_subj)),
                    "error_se": float(np.std(errs_per_subj, ddof=1) / math.sqrt(n_subj)),
                    "subj_errors": errs_per_subj,
                }

            # Paired t-tests: Type II vs Type IV (negative t means II < IV, human ordering!)
            t_24, p_24 = ttest_rel(subj_errs["shj_type2"], subj_errs["shj_type4"])
            t_14, p_14 = ttest_rel(subj_errs["shj_type1"], subj_errs["shj_type4"])
            t_46, p_46 = ttest_rel(subj_errs["shj_type4"], subj_errs["shj_type6"])
            m_res["stats"] = {
                "t_II_vs_IV": float(t_24), "p_II_vs_IV": float(p_24),
                "II_lt_IV": bool(m_res["shj_type2"]["error_sum"] < m_res["shj_type4"]["error_sum"]),
                "t_I_vs_IV": float(t_14), "p_I_vs_IV": float(p_14),
                "t_IV_vs_VI": float(t_46), "p_IV_vs_VI": float(p_46),
            }
            reg_res[mname] = m_res
            print(f"  [{mname:14s}] ({time.time()-ts:5.1f}s) "
                  f"I={m_res['shj_type1']['error_sum']:.2f}  II={m_res['shj_type2']['error_sum']:.2f}  "
                  f"IV={m_res['shj_type4']['error_sum']:.2f}  VI={m_res['shj_type6']['error_sum']:.2f} | "
                  f"II<IV: {m_res['stats']['II_lt_IV']} (t={t_24:+.2f}, p={p_24:.4f})", flush=True)
        out[regime] = reg_res

    out_path = os.path.join(ROOT, "results", "shj_attention_causal.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
