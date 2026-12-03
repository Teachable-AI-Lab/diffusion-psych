"""Comparison learners on the same photographs and the same procedures (numpy only, run in the cobweb env).

Features: each 64x64 photograph area-averaged to res x res x 3 in [0, 1] (default 16 -> 768 features).
  CobwebPhoto   CobwebContinuousTree (cobweb-private build, as in cobweb-psych) with the label as a one-hot
                vector; prediction by best-first PMI expansion (max_nodes).
  GCM           exemplar model (Nosofsky 1986): p(c|x) prop. to sum_j in c exp(-spec * ||x - x_j|| / sqrt(d)).
  Prototype     same similarity to the running class mean.
Recognition proxy: GCM/Prototype = log summed similarity to all studied photographs; Cobweb = none here.
"""
from __future__ import annotations

import numpy as np


def features(photos_uint8: np.ndarray, res: int = 16) -> np.ndarray:
    x = np.asarray(photos_uint8, dtype=np.float32) / 255.0
    B = x.shape[0]
    f = 64 // res
    return x.reshape(B, res, f, res, f, 3).mean(axis=(2, 4)).reshape(B, -1)


def _own_choice(learner, photo):
    """label=None (no feedback, Homa & Cultice 1984): the learner's own response, sampled from its current posterior,
    exactly as ModeLearner.study does."""
    if not hasattr(learner, "_rng"):
        learner._rng = np.random.default_rng(0)
    p = np.asarray(learner.classify(photo, "train")[0], dtype=float)
    return learner.labels[int(learner._rng.choice(len(p), p=p / p.sum()))]


class CobwebPhoto:
    def __init__(self, labels, res=16, alpha=0.01, max_nodes=100, **_):
        from cobweb.cobweb_continuous import CobwebContinuousTree

        self.labels, self.res, self.max_nodes = list(labels), res, max_nodes
        self.tree = CobwebContinuousTree(3 * res * res, len(self.labels), alpha=alpha)
        self.n = 0

    def classify(self, photos, phase):
        F = features(photos, self.res)
        out = []
        for f in F:
            if self.n == 0:
                out.append(np.full(len(self.labels), 1.0 / len(self.labels)))
                continue
            p = np.asarray(self.tree.predict(f.astype(float), np.zeros(len(self.labels)), self.max_nodes, False),
                           dtype=float)
            s = p.sum()
            out.append(p / s if s > 0 else np.full(len(self.labels), 1.0 / len(self.labels)))
        return np.stack(out)

    def study(self, photo, label):
        if label is None:
            label = _own_choice(self, photo)
        y = np.zeros(len(self.labels))
        y[self.labels.index(label)] = 1.0
        self.tree.ifit(features(photo, self.res)[0].astype(float), y)
        self.n += 1

    def recognize(self, photos):
        return np.full(len(photos), np.nan)


class GCM:
    """Exemplar model; spec = specificity (one free parameter, shared across experiments)."""

    def __init__(self, labels, res=16, spec=20.0, **_):
        self.labels, self.res, self.spec = list(labels), res, spec
        self.X, self.y = [], []

    def _sims(self, F, M):
        d = np.sqrt(((F[:, None, :] - M[None]) ** 2).sum(-1) / F.shape[1])
        return np.exp(-self.spec * d)

    def classify(self, photos, phase):
        F = features(photos, self.res)
        L = len(self.labels)
        if not self.X:
            return np.full((len(F), L), 1.0 / L)
        S = self._sims(F, np.stack(self.X))
        y = np.asarray(self.y)
        ev = np.stack([S[:, y == c].sum(1) for c in range(L)], 1) + 1e-12
        return ev / ev.sum(1, keepdims=True)

    def study(self, photo, label):
        if label is None:
            label = _own_choice(self, photo)
        self.X.append(features(photo, self.res)[0])
        self.y.append(self.labels.index(label))

    def recognize(self, photos):
        if not self.X:
            return np.zeros(len(photos))
        return np.log(self._sims(features(photos, self.res), np.stack(self.X)).sum(1) + 1e-12)


class Prototype(GCM):
    def classify(self, photos, phase):
        F = features(photos, self.res)
        L = len(self.labels)
        if not self.X:
            return np.full((len(F), L), 1.0 / L)
        X, y = np.stack(self.X), np.asarray(self.y)
        protos = np.stack([X[y == c].mean(0) if (y == c).any() else np.full(X.shape[1], np.inf) for c in range(L)])
        S = np.nan_to_num(self._sims(F, protos), nan=0.0) + 1e-12
        return S / S.sum(1, keepdims=True)

    def recognize(self, photos):
        X = np.stack(self.X)
        return np.log(self._sims(features(photos, self.res), X.mean(0, keepdims=True))[:, 0] + 1e-12)


BASELINES = {"cobweb_photo": CobwebPhoto, "gcm": GCM, "prototype": Prototype}
