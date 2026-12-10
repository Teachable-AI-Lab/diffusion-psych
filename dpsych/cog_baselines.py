"""Classic & Generative Cognitive Categorization Baselines on Continuous Embeddings.

Implements matched, faithful online baselines on identical 256-d standardized embeddings:
  1. ALCOVE (Kruschke, 1992): exemplar activations + learned non-negative dimensional attention
     weights alpha_d >= 0 + output association weights trained by online gradient descent.
  2. SUSTAIN (Love, Medin, & Gureckis, 2004): supervised cluster recruitment on prediction errors,
     unsupervised cluster recruitment by similarity threshold, winner-take-all centroid & tuning updates.
  3. OnlineGaussian: online class-conditional diagonal Gaussian generative classifier (running mean,
     diagonal variance with shrinkage prior) + soft-EM for unlabeled trials (non-diffusion generative control).
  4. OnlineSoftProto: online soft-responsibility prototype learner with identical first-C seeding (HC84 control).
  5. kmeans_cluster_predict: multi-start k-means (best of n_init=20 by inertia, and n_init=1) for HC84.
"""
from __future__ import annotations

import numpy as np


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


class ALCOVELearner:
    """ALCOVE (Kruschke, 1992) over continuous D-dimensional visual embeddings.

    Exemplar nodes are added online as unique study items arrive (exact episodic coverage without
    leaking unseen test items). Dimensional attention weights alpha >= 0 and association weights W
    update by online gradient descent on humble-teacher squared error (or cross-entropy).
    """

    def __init__(
        self,
        labels: list[str] | tuple[str, ...],
        dim: int = 256,
        c: float = 16.0,
        phi: float = 4.0,
        lr_w: float = 0.05,
        lr_a: float = 0.02,
        seed: int = 0,
    ):
        self.labels = list(labels)
        self.n_cls = len(self.labels)
        self.dim = int(dim)
        self.c = float(c)
        self.phi = float(phi)
        self.lr_w = float(lr_w)
        self.lr_a = float(lr_a)
        self.alpha = np.ones(self.dim, dtype=np.float64) / self.dim
        self.exemplars: list[np.ndarray] = []
        self.W = np.zeros((0, self.n_cls), dtype=np.float64)

    def _activations(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (a_hid (M,), d_vec (M, D)) for a single vector z (D,)."""
        X = np.asarray(self.exemplars, dtype=np.float64)
        diff = np.abs(X - z[None, :])  # L1 city-block distance as in Kruschke (1992)
        dist = diff @ self.alpha  # (M,)
        a_hid = np.exp(-self.c * dist)
        return a_hid, diff

    def study(self, z: np.ndarray, label: str | None):
        if label is None:
            return
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        yi = self.labels.index(label)
        # Add exemplar node if not an exact duplicate
        if len(self.exemplars) == 0:
            self.exemplars.append(z.copy())
            self.W = np.zeros((1, self.n_cls), dtype=np.float64)
        else:
            X = np.asarray(self.exemplars, dtype=np.float64)
            if np.min(np.sum((X - z[None, :]) ** 2, axis=1)) > 1e-8:
                self.exemplars.append(z.copy())
                self.W = np.vstack([self.W, np.zeros((1, self.n_cls), dtype=np.float64)])

        a_hid, diff = self._activations(z)
        out = a_hid @ self.W  # (C,)
        # Humble teacher targets: +1 for true class (if out < 1), -1 for others (if out > -1)
        t = np.full(self.n_cls, -1.0, dtype=np.float64)
        t[yi] = 1.0
        err = np.where((t > 0) & (out > 1.0), 0.0, np.where((t < 0) & (out < -1.0), 0.0, t - out))

        # Association weight update
        dW = self.lr_w * np.outer(a_hid, err)
        # Attention weight update: dE/dalpha_i = -sum_j (sum_k err_k W_jk) * a_j * c * |x_ji - z_i|
        back = self.W @ err  # (M,)
        grad_a = -self.c * ((back * a_hid) @ diff)  # (D,)
        self.W += dW
        self.alpha = np.maximum(0.0, self.alpha + self.lr_a * grad_a)
        s = self.alpha.sum()
        if s > 0:
            self.alpha /= s

    def classify(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if len(self.exemplars) == 0:
            return np.full((len(Z), self.n_cls), 1.0 / self.n_cls, dtype=np.float64)
        X = np.asarray(self.exemplars, dtype=np.float64)  # (M, D)
        # Batched L1 weighted distance: (B, M)
        dists = np.abs(Z[:, None, :] - X[None, :, :]) @ self.alpha
        A = np.exp(-self.c * dists)  # (B, M)
        out = A @ self.W  # (B, C)
        return _softmax(self.phi * out, axis=1)

    def recognize(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if len(self.exemplars) == 0:
            return np.zeros(len(Z), dtype=np.float64)
        X = np.asarray(self.exemplars, dtype=np.float64)
        dists = np.abs(Z[:, None, :] - X[None, :, :]) @ self.alpha
        return np.exp(-self.c * dists).sum(axis=1)


class SUSTAINLearner:
    """SUSTAIN (Love, Medin, & Gureckis, 2004) over continuous D-dimensional visual embeddings.

    Supervised mode: recruits a new cluster centered on the stimulus whenever the winning cluster
    predicts the wrong category; otherwise updates winning cluster centroid, tuning lambdas, and weights.
    Unsupervised mode (label=None): recruits a new cluster (up to max_clusters=n_cls) when max activation
    falls below tau, otherwise updates the winning cluster.
    """

    def __init__(
        self,
        labels: list[str] | tuple[str, ...],
        dim: int = 256,
        r: float = 1.5,
        beta: float = 2.0,
        d_dec: float = 8.0,
        eta: float = 0.15,
        tau: float = 0.35,
        max_unsup_clusters: int | None = None,
        seed: int = 0,
    ):
        self.labels = list(labels)
        self.n_cls = len(self.labels)
        self.dim = int(dim)
        self.r = float(r)
        self.beta = float(beta)
        self.d_dec = float(d_dec)
        self.eta = float(eta)
        self.tau = float(tau)
        self.max_unsup_clusters = self.n_cls if max_unsup_clusters is None else int(max_unsup_clusters)
        self.lam = np.ones(self.dim, dtype=np.float64)
        self.centers: list[np.ndarray] = []
        self.W = np.zeros((0, self.n_cls), dtype=np.float64)

    def _cluster_act(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (H_act (K,), H_out (K,), mu_dist (K, D)) for a single vector z."""
        C = np.asarray(self.centers, dtype=np.float64)  # (K, D)
        mu = np.abs(C - z[None, :])  # (K, D)
        lam_r = np.power(np.maximum(self.lam, 1e-6), self.r)
        num = np.sum(lam_r[None, :] * np.exp(-self.lam[None, :] * mu), axis=1)
        H_act = num / (np.sum(lam_r) + 1e-12)
        h_b = np.power(np.maximum(H_act, 1e-12), self.beta)
        H_out = (h_b / (np.sum(h_b) + 1e-12)) * H_act
        return H_act, H_out, mu

    def _recruit(self, z: np.ndarray, yi: int | None = None):
        self.centers.append(z.copy())
        row = np.zeros((1, self.n_cls), dtype=np.float64)
        if yi is not None:
            row[0, yi] = 1.0
        else:
            row[0, (len(self.centers) - 1) % self.n_cls] = 1.0
        self.W = np.vstack([self.W, row])

    def study(self, z: np.ndarray, label: str | None):
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        if label is None:
            if len(self.centers) < self.max_unsup_clusters:
                if len(self.centers) == 0:
                    self._recruit(z, None)
                    return
                H_act, _, _ = self._cluster_act(z)
                if float(np.max(H_act)) < self.tau or len(self.centers) < self.n_cls:
                    self._recruit(z, None)
                    return
            H_act, _, mu = self._cluster_act(z)
            win = int(np.argmax(H_act))
            self.centers[win] = self.centers[win] + self.eta * (z - self.centers[win])
            # Update tuning lambdas toward dimensions matching the winner
            d_lam = self.eta * np.exp(-self.lam * mu[win]) * (1.0 - self.lam * mu[win])
            self.lam = np.clip(self.lam + 0.05 * d_lam, 0.05, 10.0)
            return

        yi = self.labels.index(label)
        if len(self.centers) == 0:
            self._recruit(z, yi)
            return

        H_act, H_out, mu = self._cluster_act(z)
        win = int(np.argmax(H_act))
        C_out = H_out @ self.W  # (C,)
        pred = int(np.argmax(C_out))
        if pred != yi:
            # Surprising error -> recruit new cluster centered on stimulus
            self._recruit(z, yi)
            H_act, H_out, mu = self._cluster_act(z)
            win = len(self.centers) - 1
            C_out = H_out @ self.W

        # Update winning cluster centroid, tuning lambdas, and association weights
        self.centers[win] = self.centers[win] + self.eta * (z - self.centers[win])
        d_lam = self.eta * np.exp(-self.lam * mu[win]) * (1.0 - self.lam * mu[win])
        self.lam = np.clip(self.lam + 0.05 * d_lam, 0.05, 10.0)
        t = np.zeros(self.n_cls, dtype=np.float64)
        t[yi] = 1.0
        err = np.where((t > 0.5) & (C_out > 1.0), 0.0, np.where((t < 0.5) & (C_out < 0.0), 0.0, t - C_out))
        self.W[win] += self.eta * err * H_out[win]

    def classify(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if len(self.centers) == 0:
            return np.full((len(Z), self.n_cls), 1.0 / self.n_cls, dtype=np.float64)
        C = np.asarray(self.centers, dtype=np.float64)  # (K, D)
        lam_r = np.power(np.maximum(self.lam, 1e-6), self.r)
        denom = np.sum(lam_r) + 1e-12
        mu = np.abs(Z[:, None, :] - C[None, :, :])  # (B, K, D)
        H_act = np.sum(lam_r[None, None, :] * np.exp(-self.lam[None, None, :] * mu), axis=2) / denom  # (B, K)
        h_b = np.power(np.maximum(H_act, 1e-12), self.beta)
        H_out = (h_b / (np.sum(h_b, axis=1, keepdims=True) + 1e-12)) * H_act
        C_out = H_out @ self.W  # (B, C)
        return _softmax(self.d_dec * C_out, axis=1)

    def recognize(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if len(self.centers) == 0:
            return np.zeros(len(Z), dtype=np.float64)
        C = np.asarray(self.centers, dtype=np.float64)
        lam_r = np.power(np.maximum(self.lam, 1e-6), self.r)
        denom = np.sum(lam_r) + 1e-12
        mu = np.abs(Z[:, None, :] - C[None, :, :])
        H_act = np.sum(lam_r[None, None, :] * np.exp(-self.lam[None, None, :] * mu), axis=2) / denom
        return np.sum(H_act, axis=1)


class OnlineGaussianLearner:
    """Online diagonal Gaussian class-conditional generative classifier (non-diffusion control).

    Supports both supervised trials (running sufficient statistics with shrinkage variance prior)
    and unsupervised trials (soft-EM with identical first-C seeding as Cond-RDM).
    """

    def __init__(
        self,
        labels: list[str] | tuple[str, ...],
        dim: int = 256,
        var_prior: float = 1.0,
        prior_n: float = 2.0,
        temp: float = 1.0,
        use_prior: bool = True,
        em_temp: float = 0.05,
    ):
        self.labels = list(labels)
        self.n_cls = len(self.labels)
        self.dim = int(dim)
        self.var_prior = float(var_prior)
        self.prior_n = float(prior_n)
        self.temp = float(temp)
        self.use_prior = bool(use_prior)
        self.em_temp = float(em_temp)
        self.counts = np.zeros(self.n_cls, dtype=np.float64)
        self.sum_x = np.zeros((self.n_cls, self.dim), dtype=np.float64)
        self.sum_x2 = np.zeros((self.n_cls, self.dim), dtype=np.float64)
        self.n_unsup = 0
        # Unconditional lab Gaussian for recognition familiarity
        self.lab_n = 0.0
        self.lab_sum = np.zeros(self.dim, dtype=np.float64)
        self.lab_sum2 = np.zeros(self.dim, dtype=np.float64)

    def _params(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.counts[:, None]
        mu = self.sum_x / np.maximum(n, 1e-8)
        raw_var = np.maximum(self.sum_x2 / np.maximum(n, 1e-8) - mu ** 2, 0.0)
        var = (n * raw_var + self.prior_n * self.var_prior) / (n + self.prior_n)
        return mu, np.maximum(var, 1e-3)

    def loglik(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        mu, var = self._params()
        # Per-dim average log-likelihood scaled by D * temp (exact diagonal Gaussian log density / D)
        ll = -0.5 * np.mean(((Z[:, None, :] - mu[None, :, :]) ** 2) / var[None, :, :] + np.log(var[None, :, :]), axis=2)
        return ll * self.dim * self.temp

    def study(self, z: np.ndarray, label: str | None):
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        self.lab_n += 1.0
        self.lab_sum += z
        self.lab_sum2 += z ** 2
        if label is None:
            if self.n_unsup < self.n_cls:
                q = np.zeros(self.n_cls, dtype=np.float64)
                q[self.n_unsup] = 1.0
            else:
                ll = self.loglik(z)[0]
                q = _softmax(ll * self.em_temp, axis=0)
            self.n_unsup += 1
            for ci in range(self.n_cls):
                self.counts[ci] += q[ci]
                self.sum_x[ci] += q[ci] * z
                self.sum_x2[ci] += q[ci] * (z ** 2)
            return
        yi = self.labels.index(label)
        self.counts[yi] += 1.0
        self.sum_x[yi] += z
        self.sum_x2[yi] += z ** 2

    def classify(self, Z: np.ndarray, use_prior: bool | None = None) -> np.ndarray:
        ll = self.loglik(Z)
        up = self.use_prior if use_prior is None else use_prior
        if up and self.counts.sum() > 0:
            pi = (self.counts + 1.0) / (self.counts.sum() + self.n_cls)
            ll = ll + np.log(pi)[None, :]
        return _softmax(ll, axis=1)

    def recognize(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if self.lab_n <= 0:
            return np.zeros(len(Z), dtype=np.float64)
        mu = self.lab_sum / self.lab_n
        var = (self.lab_n * np.maximum(self.lab_sum2 / self.lab_n - mu ** 2, 0.0) + self.prior_n * self.var_prior) / (
            self.lab_n + self.prior_n
        )
        return -0.5 * np.mean(((Z - mu[None, :]) ** 2) / np.maximum(var, 1e-3)[None, :] + np.log(np.maximum(var, 1e-3))[None, :], axis=1)


class OnlineSoftProtoLearner:
    """Online soft-responsibility prototype learner with first-C seeding (matched HC84 control)."""

    def __init__(self, n_cls: int = 3, dim: int = 256, temp: float = 0.2):
        self.n_cls = int(n_cls)
        self.dim = int(dim)
        self.temp = float(temp)
        self.counts = np.zeros(self.n_cls, dtype=np.float64)
        self.sum_x = np.zeros((self.n_cls, self.dim), dtype=np.float64)
        self.n_unsup = 0

    def study(self, z: np.ndarray):
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        if self.n_unsup < self.n_cls:
            q = np.zeros(self.n_cls, dtype=np.float64)
            q[self.n_unsup] = 1.0
        else:
            mu = self.sum_x / np.maximum(self.counts[:, None], 1e-8)
            d2 = np.sum((mu - z[None, :]) ** 2, axis=1)
            q = _softmax(-0.5 * self.temp * d2, axis=0)
        self.n_unsup += 1
        for ci in range(self.n_cls):
            self.counts[ci] += q[ci]
            self.sum_x[ci] += q[ci] * z

    def predict(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        mu = self.sum_x / np.maximum(self.counts[:, None], 1e-8)
        d2 = np.sum((Z[:, None, :] - mu[None, :, :]) ** 2, axis=2)
        return np.argmin(d2, axis=1)


def kmeans_cluster_predict(Z_tr: np.ndarray, Z_te: np.ndarray, k: int = 3, n_init: int = 20, seed: int = 0) -> np.ndarray:
    """Standard k-means (best of n_init restarts by inertia) fit on Z_tr, predicting nearest centroid on Z_te."""
    rng = np.random.default_rng(seed)
    X = np.asarray(Z_tr, dtype=np.float64)
    best_inertia = np.inf
    best_C = None
    for _ in range(n_init):
        idx = rng.choice(len(X), size=k, replace=False)
        C = X[idx].copy()
        for _it in range(50):
            d2 = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
            lab = np.argmin(d2, axis=1)
            new_C = C.copy()
            for j in range(k):
                m = lab == j
                if np.any(m):
                    new_C[j] = X[m].mean(axis=0)
            if np.allclose(new_C, C, atol=1e-6):
                break
            C = new_C
        d2 = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        inertia = float(np.sum(np.min(d2, axis=1)))
        if inertia < best_inertia:
            best_inertia = inertia
            best_C = C
    d2_te = np.sum((np.asarray(Z_te, dtype=np.float64)[:, None, :] - best_C[None, :, :]) ** 2, axis=2)
    return np.argmin(d2_te, axis=1)


class DIVALearner:
    """Faithful DIVA (Divergent Autoencoder; Kurtz, 2007) — generative category-conditional reconstruction model.

    Architecture (Kurtz, 2007, Eqs. 1-4): shared bottleneck hidden layer h = sigma(x W_in + b_in)
    feeding separate per-category reconstruction decoders x_hat_c = h W_out[c] + b_out[c] (plus an
    unconditional decoder for recognition familiarity).
    - Uses Kurtz's focusing parameter focus_beta (weighting each feature by inter-channel prediction
      diversity across category decoders) and Kurtz's exponential-similarity choice rule
      S_c = sum_j f_j exp(-beta_dec * (x_j - x_hat_{c,j})^2) (normalized across categories).
    - Gradient is scaled by 1/sqrt(max(D/4, 1)) rather than 1/D, preventing 1/256 undertraining on photos.
    - Supports supervised trials, soft-EM unsupervised trials, and missing-feature inference.
    """

    def __init__(
        self,
        labels: list[str] | tuple[str, ...],
        dim: int = 256,
        hidden: int = 32,
        lr: float = 0.02,
        beta_dec: float = 4.0,
        focus_beta: float = 1.5,
        use_prior: bool = False,
        em_temp: float = 0.5,
        weight_decay: float = 1e-4,
        activation: str = "tanh",
        choice_rule: str = "mse",
        init_range: float = 0.15,
        seed: int = 0,
    ):
        self.labels = list(labels)
        self.n_cls = len(self.labels)
        self.dim = int(dim)
        self.hidden = int(hidden)
        self.lr = float(lr)
        self.beta_dec = float(beta_dec)
        self.focus_beta = float(focus_beta)
        self.use_prior = bool(use_prior)
        self.em_temp = float(em_temp)
        self.weight_decay = float(weight_decay)
        self.activation = str(activation)
        self.choice_rule = str(choice_rule)

        rng = np.random.default_rng(seed)
        scale_in = init_range / np.sqrt(max(self.dim / 4.0, 1.0))
        scale_out = init_range / np.sqrt(max(self.hidden, 1.0))
        self.W_in = rng.uniform(-scale_in, scale_in, size=(self.dim, self.hidden)).astype(np.float64)
        self.b_in = np.zeros(self.hidden, dtype=np.float64)
        # Shared small random init across category channels guarantees Trial-0 symmetry while allowing immediate hidden flow
        base_W = rng.uniform(-scale_out, scale_out, size=(self.hidden, self.dim)).astype(np.float64)
        self.W_out = np.repeat(base_W[None, :, :], self.n_cls, axis=0)
        self.b_out = np.zeros((self.n_cls, self.dim), dtype=np.float64)
        self.W_null = base_W.copy()
        self.b_null = np.zeros(self.dim, dtype=np.float64)
        self.counts = np.zeros(self.n_cls, dtype=np.float64)
        self.n_unsup = 0
        self.n_study = 0

    def _act(self, a: np.ndarray) -> np.ndarray:
        if self.activation == "tanh":
            return np.tanh(a)
        a_c = np.clip(a, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-a_c))

    def _act_deriv(self, h: np.ndarray) -> np.ndarray:
        if self.activation == "tanh":
            return 1.0 - h * h
        return h * (1.0 - h)

    def _forward_all(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (h (B, H), x_hat (B, C, D))."""
        h = self._act(Z @ self.W_in + self.b_in[None, :])
        x_hat = np.einsum("bh,chd->bcd", h, self.W_out) + self.b_out[None, :, :]
        return h, x_hat

    def _focus_weights(self, x_hat: np.ndarray) -> np.ndarray:
        """Kurtz (2007) feature focusing weights (B, D) from cross-channel prediction diversity."""
        if self.focus_beta <= 0.0 or self.n_cls <= 1:
            return np.ones((x_hat.shape[0], self.dim), dtype=np.float64)
        div = np.ptp(x_hat, axis=1)
        w = np.exp(np.clip(self.focus_beta * div, -10.0, 10.0))
        return w / np.maximum(np.mean(w, axis=1, keepdims=True), 1e-8)

    def loglik(self, Z: np.ndarray) -> np.ndarray:
        """Per-category reconstruction match scores (B, C)."""
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        _, x_hat = self._forward_all(Z)
        sq = (Z[:, None, :] - x_hat) ** 2
        fw = self._focus_weights(x_hat)
        if self.choice_rule == "kurtz":
            sim = np.exp(-self.beta_dec * sq)
            S = np.sum(fw[:, None, :] * sim, axis=2)
            return np.log(np.maximum(S, 1e-12))
        wmse = np.mean(fw[:, None, :] * sq, axis=2)
        return -0.5 * self.beta_dec * wmse

    def _step_channel(self, z: np.ndarray, ci: int, weight: float = 1.0):
        h = self._act(z @ self.W_in + self.b_in)
        x_hat = h @ self.W_out[ci] + self.b_out[ci]
        scale = 1.0 / np.sqrt(max(self.dim / 4.0, 1.0))
        err = (x_hat - z) * (weight * scale)
        g_Wout = np.outer(h, err)
        g_bout = err
        g_h = err @ self.W_out[ci].T
        g_pre = g_h * self._act_deriv(h)
        g_Win = np.outer(z, g_pre)
        g_bin = g_pre
        self.W_out[ci] -= self.lr * (g_Wout + self.weight_decay * self.W_out[ci])
        self.b_out[ci] -= self.lr * g_bout
        self.W_in -= self.lr * (g_Win + self.weight_decay * self.W_in)
        self.b_in -= self.lr * g_bin

    def _step_null(self, z: np.ndarray):
        h = self._act(z @ self.W_in + self.b_in)
        x_hat = h @ self.W_null + self.b_null
        scale = 1.0 / np.sqrt(max(self.dim / 4.0, 1.0))
        err = (x_hat - z) * scale
        self.W_null -= self.lr * (np.outer(h, err) + self.weight_decay * self.W_null)
        self.b_null -= self.lr * err

    def study(self, z: np.ndarray, label: str | None):
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        self._step_null(z)
        if label is None:
            if self.n_unsup < self.n_cls:
                q = np.zeros(self.n_cls, dtype=np.float64)
                q[self.n_unsup] = 1.0
            else:
                ll = self.loglik(z)[0]
                q = _softmax(ll * self.em_temp, axis=0)
            self.n_unsup += 1
            for ci in range(self.n_cls):
                self.counts[ci] += q[ci]
                if q[ci] > 1e-4:
                    self._step_channel(z, ci, weight=float(q[ci]))
            self.n_study += 1
            return
        yi = self.labels.index(label)
        self.counts[yi] += 1.0
        self._step_channel(z, yi, weight=1.0)
        self.n_study += 1

    def classify(self, Z: np.ndarray, use_prior: bool | None = None) -> np.ndarray:
        ll = self.loglik(Z)
        up = self.use_prior if use_prior is None else use_prior
        if up and self.counts.sum() > 0:
            pi = (self.counts + 1.0) / (self.counts.sum() + self.n_cls)
            ll = ll + np.log(pi)[None, :]
        return _softmax(ll, axis=1)

    def recognize(self, Z: np.ndarray) -> np.ndarray:
        """Familiarity: reduction in unconditional reconstruction error relative to Trial-0 baseline."""
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z[None, :]
        if self.n_study == 0:
            return np.zeros(len(Z), dtype=np.float64)
        h = self._act(Z @ self.W_in + self.b_in[None, :])
        x_hat = h @ self.W_null + self.b_null[None, :]
        mse_trained = np.mean((Z - x_hat) ** 2, axis=1)
        mse_init = np.mean(Z ** 2, axis=1)
        return 0.5 * self.beta_dec * (mse_init - mse_trained)

