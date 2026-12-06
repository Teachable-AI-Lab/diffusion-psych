"""Registry R18 (user approved 2026-12-04, "Sure, let's go for it"): Gaussian concepts with count-dependent smoothing, the
continuous counterpart of discrete Cobweb's alpha, over a diffusion (scale-space) concept hierarchy.

Why (docs/EQUIVALENCE_ANALYSIS.md): 2609.13047 maps diffusion onto CONTINUOUS Cobweb, whose node variance s^2 + prior_var
does not depend on the node's count, and which therefore never shows the SM98 prototype -> exemplar transition (Cobweb's
own continuous script at three settings). Discrete Cobweb's alpha is a pseudo-count, so a sparse node is diffuse and
sharpens with exposures. Continuous counterpart: the posterior predictive of a concept's mean with kappa prior
pseudo-observations, i.e. per-dimension variance
    v_c = s_c^2 + prior_var * kappa / (n_c + kappa)
(n_c exposures in c, s_c^2 their within-concept variance). kappa plays Cobweb's alpha; prior_var is the variance of the
population the learner developed on (the counterpart of Cobweb's uniform value prior).

Hierarchy: the noisy marginals of a diffusion model are Gaussian smoothings of the data (2609.13047). The learner's own
memory (studied items, weighted by exposures) smoothed at bandwidth sigma has modes; items whose mean-shift modes coincide
form one concept at that sigma. Concepts over a sigma grid, one node per distinct member set, parent = smallest strict
superset, root = all items (as R16).

Read-out: Cobweb's predict (CobwebDiscreteTree/ContinuousTree::predict): best-first from the root by log p(x|c), up to
max_nodes, prediction = sum_c p(x|c) p(label|c) / sum_c p(x|c), p(label|c) = (n_c(label) + kappa) / (n_c + L kappa).
Recognition = sum_c w_c log p(x|c) (Rational Account)."""
from __future__ import annotations

import heapq

import numpy as np


def mean_shift_groups(X, w, sigma, iters=200, tol=1e-6):
    """Items (I, D) with weights (I,): group index per item by the mode of the weighted Gaussian KDE at bandwidth sigma
    that mean shift reaches from the item."""
    M = X.copy()
    for _ in range(iters):
        d2 = ((M[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        K = w[None, :] * np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * sigma ** 2))
        new = K @ X / K.sum(1, keepdims=True)
        done = np.abs(new - M).max() < tol * max(sigma, 1e-12)
        M = new
        if done:
            break
    g, reps = np.full(len(X), -1), []
    for i in range(len(X)):
        for j, r in enumerate(reps):
            if np.sqrt(((M[i] - r) ** 2).sum()) < 0.05 * sigma:
                g[i] = j
                break
        else:
            reps.append(M[i])
            g[i] = len(reps) - 1
    return g


class GaussCobweb:
    def __init__(self, labels, prior_var, kappa, sigmas, max_nodes=100, likelihood="gauss", kernel_bw=0.1, ref=None, label_alpha=None,
                 label_weight=0.0, mass_weight=False, groups=None, prior="ref"):
        self.labels = list(labels)
        self.prior_var = prior_var  # scalar or (D,)
        self.kappa = float(kappa)
        self.sigmas = list(sigmas)
        self.max_nodes = int(max_nodes)
        # "gauss": v_c = s_c^2 + prior_var kappa / (n_c + kappa) (step 1a, FAILED: unbounded leaf densities).
        # "mix": per dimension p(x_d|c) = [sum_{i in c} w_i K(x_d - x_id) + kappa p0(x_d)] / (n_c + kappa), K Gaussian of
        # width kernel_bw, p0 = the same kernel over the reference (population) values ref (R, D): the continuous form of
        # Cobweb's per-attribute (n_v + alpha) / (n + (V + 1) alpha) (step 1b).
        self.likelihood, self.kernel_bw = likelihood, float(kernel_bw)
        self.ref = None if ref is None else np.asarray(ref, dtype=np.float64)
        self.label_alpha = self.kappa if label_alpha is None else float(label_alpha)  # Cobweb: alpha on the label too
        # Cobweb trains on the category label as one more attribute (cobweb-psych main: label in every training instance,
        # absent at test), so its concepts are formed over features + label. Here: the hierarchy (not the likelihood of a
        # test probe) is built over [features, label * label_weight] (one dimension per label; 0 = features only).
        self.label_weight = float(label_weight)
        # mass_weight: read-out weights p(c|x) ~ n_c p(x|c) (Bayesian posterior; the mixture weights of a diffusion
        # model's denoiser). Cobweb's predict has no p(c) term but stores most exposures as separate leaves, so a
        # well-populated region casts many votes (SM98 tree: 201 leaves for 240 standard exposures, one leaf for the
        # exception), which n_c reproduces.
        self.mass_weight = bool(mass_weight)
        # groups: attributes as groups of dimensions (list of index arrays; None = one attribute per dimension). Per
        # attribute the kernel acts on the group sub-vector. prior: "ref" = p0 from the reference set; "seen" = uniform
        # over the distinct values the attribute has taken among studied items (Cobweb: alpha spread over attr_vals).
        self.groups, self.prior = groups, prior
        self.keys, self.X, self.lab = [], [], []
        self._tree = None

    def study(self, key, f, label):
        f = np.asarray(f, dtype=np.float64).reshape(-1)
        if key in self.keys:
            i = self.keys.index(key)
        else:
            self.keys.append(key)
            self.X.append(f)
            self.lab.append(np.zeros(len(self.labels)))
            i = len(self.keys) - 1
        self.lab[i][self.labels.index(label)] += 1
        self._tree = None

    def _build(self):
        X, lab = np.stack(self.X), np.stack(self.lab)
        w = lab.sum(1)
        I = len(X)
        Xh = X if self.label_weight == 0 else np.concatenate([X, self.label_weight * (lab / lab.sum(1, keepdims=True))], 1)
        sets = {frozenset(range(I)): None}
        for s in self.sigmas:
            g = mean_shift_groups(Xh, w, s)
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
        n = mem @ w
        mu = (mem * w) @ X / n[:, None]
        s2 = np.clip((mem * w) @ (X ** 2) / n[:, None] - mu ** 2, 0, None)
        v = s2 + (np.asarray(self.prior_var) * self.kappa / (n[:, None] + self.kappa) if self.prior_var is not None else 0.0)
        p_lab = (mem @ lab + self.label_alpha) / (n[:, None] + len(self.labels) * self.label_alpha)
        self._tree = (children, mu, v, p_lab, mem * w[None, :], X, n)

    def evidence(self, f):
        """-> (label posterior, weights of expanded nodes, log p(x|c) of expanded nodes)."""
        Lc = len(self.labels)
        if not self.keys:
            return np.full(Lc, 1.0 / Lc), np.ones(1), np.zeros(1)
        if self._tree is None:
            self._build()
        children, mu, v, p_lab, memw, X, n = self._tree
        f = np.asarray(f, dtype=np.float64).reshape(1, -1)
        if self.likelihood == "discrete":  # diagnostic: Cobweb's exact per-attribute (n_v + a) / (n + (V + 1) a), V = 2
            match = (np.abs(f - X) < 1e-9).astype(float)                                       # (I, D)
            a = self.label_alpha
            ll = np.log((memw @ match + a) / (n[:, None] + 3 * a)).sum(1)
        elif self.likelihood == "mix":
            # kernels unnormalised: the normalising constant is common to every node and cancels in the weights
            h = self.kernel_bw
            groups = self.groups if self.groups is not None else [np.array([d]) for d in range(X.shape[1])]
            ll = np.zeros(len(n))
            for gi in groups:
                xg, Xg = f[0, gi], X[:, gi]
                K = np.exp(-((xg - Xg) ** 2).sum(1) / (2 * h * h))                              # (I,)
                if self.prior == "seen":  # uniform over the attribute's distinct studied values
                    vals = np.unique(np.round(Xg, 6), axis=0)
                    p0 = np.exp(-((xg - vals) ** 2).sum(1) / (2 * h * h)).mean()
                else:
                    p0 = np.exp(-((xg - self.ref[:, gi]) ** 2).sum(1) / (2 * h * h)).mean()
                ll += np.log((memw @ K + self.kappa * p0) / (n + self.kappa) + 1e-300)
        else:
            ll = -0.5 * (np.log(2 * np.pi * v) + (f - mu) ** 2 / v).sum(1)
        heap, order = [(-ll[0], 0)], []
        while heap and len(order) < self.max_nodes:
            _, a = heapq.heappop(heap)
            order.append(a)
            for c in children[a]:
                heapq.heappush(heap, (-ll[c], c))
        order = np.array(order)
        lw = ll[order] + (np.log(n[order]) if self.mass_weight else 0.0)
        wts = np.exp(lw - lw.max())
        wts /= wts.sum()
        return (wts[:, None] * p_lab[order]).sum(0), wts, ll[order]
