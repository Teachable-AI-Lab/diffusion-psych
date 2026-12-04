"""Registry R18 step 2 (user 2026-12-04: "do what needs to be done", "go in on all of the effects", "start running all of
the tests"): the R18 learner in the experiment pipeline (run_experiment --learner gausscobweb).

Mechanism (validated on Cobweb's SM98 codes, scripts/sim_r18e_sm98.py; docs/PLAN_SM98.md):
  concepts   mean-shift modes of the learner's exposure-weighted memory over a scale grid (Gaussian smoothings of the
             memory = a diffusion model's noisy marginals), formed over [features, label] (Cobweb trains on the label as an
             attribute); one node per distinct member set, parent = smallest strict superset, root = all items.
  likelihood per attribute, count-smoothed toward a uniform prior over the attribute's studied values (Cobweb's alpha):
             categorical  (n_c(v) + alpha) / (n_c + (V + 1) alpha)                (Cobweb's log_prob_instance)
             continuous   [sum_i w_i K(x - x_i) + 2 alpha p0(x)] / (n_c + 2 alpha),  p0 = uniform over studied values
  read-out   Cobweb's predict (best-first by log p(x|c), max_nodes) with mass-weighted posterior n_c p(x|c);
             p(label|c) = (n_c(label) + alpha) / (n_c + L alpha); recognition = sum_c w_c log p(x|c).
Feature modes:
  oracle      the photograph's physical factors as categorical attributes (perfect perception; Cobweb's input) - the
              mechanism control for every design.
  bottleneck  the developed diffusion model's 8x8 bottleneck at sigma .2 (mean of 4 fixed noise draws; the most additive
              space measured, docs/EQUIVALENCE_ANALYSIS.md), projected on the top K principal components of the 512
              reference development photos; one continuous attribute per component.
  pixel       the photograph, same projection.
Scales are carried over from the binary case without tuning: unit d1 = median nearest-neighbour distance among studied
items; scale grid (.3 .5 .75 1 1.5 2 3) d1; label dimension d1; continuous kernel width .2 x per-dimension std of the
studied items."""
from __future__ import annotations

import hashlib
import heapq

import numpy as np
import torch

from . import data
from .gausscobweb import mean_shift_groups

SIG = (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


class GaussCobwebLearner:
    def __init__(self, labels, alpha=1.0, mode="oracle", edm=None, ref_photos=None, n_pc=16, max_nodes=100, seed=0,
                 basis=None, ablate=""):
        self.labels, self.alpha, self.mode, self.max_nodes = list(labels), float(alpha), mode, int(max_nodes)
        self.rng = np.random.default_rng(30011 + seed)
        self.idx = None
        # ablations (PLAN_SM98 C5-C7): noprior = feature alpha -> 1e-6 (label alpha kept); nomass = Cobweb weights p(x|c)
        # without n_c; nolabel = concepts formed over features only
        self.ablate = set(a for a in ablate.split(",") if a)
        self.keys, self.F, self.lab = [], [], []
        self._tree = None
        self._fcache = {}
        if mode != "oracle":
            self.edm = edm
            self.dev = next(edm.parameters()).device
            if basis is not None:  # (mu, U) shared across participants
                self.mu, self.U = basis
                return
            R = self._embed_raw(ref_photos)
            self.mu = R.mean(0)
            self.U = np.linalg.svd(R - self.mu, full_matrices=False)[2][:n_pc]

    # ----------------------------------------------------------------- features
    def tell_index(self, ix):
        self.idx = np.asarray(ix)

    @torch.no_grad()
    def _embed_raw(self, photos):
        photos = np.asarray(photos)
        if self.mode == "pixel":
            return photos.reshape(len(photos), -1).astype(np.float64) / 127.5 - 1.0
        x = data.to_tensor_batch(photos).to(self.dev)
        g = torch.Generator(device=self.dev).manual_seed(4242)
        grab = {}
        h = self.edm.net.mid[2].register_forward_hook(lambda m, i, o: grab.__setitem__("f", o))
        out = []
        try:
            for b in range(0, len(x), 128):
                xb = x[b:b + 128]
                lab = torch.zeros(len(xb), dtype=torch.long, device=self.dev)
                acc = 0
                for _ in range(4):
                    self.edm(xb + 0.2 * torch.randn(xb.shape, device=self.dev, generator=g),
                             torch.full((len(xb),), 0.2, device=self.dev), lab)
                    acc = acc + grab["f"].float()
                out.append((acc / 4).reshape(len(xb), -1).cpu().numpy().astype(np.float64))
        finally:
            h.remove()
        return np.concatenate(out)

    def _features(self, photos):
        """-> (keys, features (B, A)). Oracle: factor values (categorical). Else: PCA projection (continuous)."""
        if self.mode == "oracle":
            assert self.idx is not None and len(self.idx) == len(photos), "oracle mode needs photo indices"
            ix = self.idx
            return [int(i) for i in ix], data.factors_of(ix).astype(np.float64)
        photos = np.asarray(photos)
        keys = [hashlib.sha1(np.ascontiguousarray(p).tobytes()).hexdigest() for p in photos]
        todo = [i for i, k in enumerate(keys) if k not in self._fcache]
        if todo:
            E = (self._embed_raw(photos[todo]) - self.mu) @ self.U.T
            for j, i in enumerate(todo):
                self._fcache[keys[i]] = E[j]
        return keys, np.stack([self._fcache[k] for k in keys])

    # ----------------------------------------------------------------- learning
    def study(self, photo, label):
        if label is None:  # no-feedback learning: the learner's own response
            p = self.classify(photo, "train")[0]
            label = self.labels[int(self.rng.choice(len(p), p=p / p.sum()))]
        ph = photo if photo.ndim == 4 else photo[None]
        keys, F = self._features(ph[:1] if self.mode != "oracle" else ph)
        k = keys[0]
        if k in self.keys:
            i = self.keys.index(k)
        else:
            self.keys.append(k); self.F.append(F[0]); self.lab.append(np.zeros(len(self.labels)))
            i = len(self.keys) - 1
        self.lab[i][self.labels.index(label)] += 1
        self._tree = None

    def _hier_space(self, X):
        """Vectors for concept formation: categorical -> one-hot per attribute scaled so one differing attribute = 1;
        continuous -> as is. Returns (vectors, d1)."""
        if self.mode == "oracle":
            cols = []
            for a in range(X.shape[1]):
                vals = np.unique(X[:, a])
                if len(vals) > 1:
                    cols.append((X[:, a][:, None] == vals[None, :]).astype(float) / np.sqrt(2))
            H = np.concatenate(cols, 1) if cols else np.zeros((len(X), 1))
        else:
            H = X
        if len(H) > 1:
            D = np.sqrt(((H[:, None] - H[None]) ** 2).sum(-1))
            np.fill_diagonal(D, np.inf)
            d1 = float(np.median(D.min(1)))
        else:
            d1 = 1.0
        return H, max(d1, 1e-9)

    def _build(self):
        X, lab = np.stack(self.F), np.stack(self.lab)
        w = lab.sum(1)
        I = len(X)
        H, d1 = self._hier_space(X)
        Hl = H if "nolabel" in self.ablate else np.concatenate([H, d1 * lab / lab.sum(1, keepdims=True)], 1)
        sets = {frozenset(range(I)): None}
        if I > 1:
            for s in SIG:
                g = mean_shift_groups(Hl, w, s * d1)
                for b in np.unique(g):
                    sets.setdefault(frozenset(np.flatnonzero(g == b).tolist()), None)
        for i in range(I):
            sets.setdefault(frozenset([i]), None)
        nodes = sorted(sets, key=len, reverse=True)
        children = [[] for _ in nodes]
        for a in range(1, len(nodes)):
            cands = [b for b in range(len(nodes)) if len(nodes[b]) > len(nodes[a]) and nodes[a] < nodes[b]]
            children[min(cands, key=lambda b: len(nodes[b])) if cands else 0].append(a)
        mem = np.zeros((len(nodes), I))
        for a, s in enumerate(nodes):
            mem[a, list(s)] = 1
        memw = mem * w[None, :]
        n = memw.sum(1)
        p_lab = (mem @ lab + self.alpha) / (n[:, None] + len(self.labels) * self.alpha)
        h = 0.2 * X.std(0) + 1e-9
        self._tree = (children, memw, n, p_lab, X, h)

    def _evidence(self, f):
        Lc = len(self.labels)
        if not self.keys:
            return np.full(Lc, 1.0 / Lc), np.ones(1), np.zeros(1)
        if self._tree is None:
            self._build()
        children, memw, n, p_lab, X, h = self._tree
        a = 1e-6 if "noprior" in self.ablate else self.alpha
        ll = np.zeros(len(n))
        for d in range(X.shape[1]):
            if self.mode == "oracle":
                vals = np.unique(X[:, d])
                match = (X[:, d] == f[d]).astype(float)
                ll += np.log((memw @ match + a) / (n + (len(vals) + 1) * a))
            else:
                K = np.exp(-(f[d] - X[:, d]) ** 2 / (2 * h[d] ** 2))
                vals = np.unique(np.round(X[:, d], 9))
                p0 = np.exp(-(f[d] - vals) ** 2 / (2 * h[d] ** 2)).mean()
                ll += np.log((memw @ K + 2 * a * p0) / (n + 2 * a) + 1e-300)
        heap, order = [(-ll[0], 0)], []
        while heap and len(order) < self.max_nodes:
            _, c = heapq.heappop(heap)
            order.append(c)
            for ch in children[c]:
                heapq.heappush(heap, (-ll[ch], ch))
        order = np.array(order)
        lw = ll[order] + (0.0 if "nomass" in self.ablate else np.log(n[order]))
        wts = np.exp(lw - lw.max())
        wts /= wts.sum()
        return (wts[:, None] * p_lab[order]).sum(0), wts, ll[order]

    def classify(self, photos, phase):
        photos = np.asarray(photos)
        photos = photos if photos.ndim == 4 else photos[None]
        _, F = self._features(photos)
        return np.stack([self._evidence(F[b])[0] for b in range(len(F))])

    def recognize(self, photos):
        photos = np.asarray(photos)
        photos = photos if photos.ndim == 4 else photos[None]
        _, F = self._features(photos)
        out = []
        for b in range(len(F)):
            _, w, ll = self._evidence(F[b])
            out.append(float((w * ll).sum()))
        return np.array(out)
