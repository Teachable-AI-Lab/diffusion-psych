"""Registry R15 (user approved 2026-12-03): lab learner whose concepts are the developed model's MODE BASINS, the Cobweb
analogue of sorting an instance into a concept node and inheriting its pooled labels.

At each abstraction level t (DDPM linear schedule grid) a stimulus x falls into the basin of the mode found by Zekun
Wang's dccg ascent (dpsych/zw_core.batched_adam_ascent, lr 0.3 (1 - ab), 150 iterations), started from
x_t = sqrt(ab) x + sqrt(1 - ab) eps with a fixed eps per stimulus. Two modes are one concept when they lie within the
scale-space distance ||m - m'|| <= 2 sqrt(1 - ab) (the rule of the taxonomy track, PLAN_TAXONOMY T4). Each concept stores
label counts; level t predicts p_t(c | x) = (n_c + alpha) / (n + L alpha), alpha = 1 (R10). Level weights = positive
PMI normalised (R10): PMI_t(x) = log[(n_basin + 1) / (N + 1)] - log[(r_basin + 1) / (R + 1)], with n_basin the studied
traces in x's concept and r_basin the reference development photographs (R = 512) whose modes fall in it.
Recognition = PMI-weighted PMI. Coarse levels pool many items (prototype behaviour); fine levels hold single items
(exemplar behaviour); as counts accrue in fine basins their predictions sharpen, so the mixture moves from prototype to
exemplar answers, as in Cobweb. The network is frozen, so each distinct stimulus's modes are computed once (cached).
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

from . import zw_core

T_GRID = (25, 50, 100, 150, 200, 300, 400, 500, 600, 800)


def _canon(col):
    """Partition of items given by one level's basin ids, relabelled by first occurrence (equal partitions -> equal tuples)."""
    m = {}
    return tuple(m.setdefault(int(v), len(m)) for v in col)


def _key(photo):
    return hashlib.sha1(np.ascontiguousarray(photo).tobytes()).hexdigest()


@torch.no_grad()
def modes_of(model_eps, x, t_grid=T_GRID, seed=0, n_iters=150, lr_base=0.3, batch=512):
    """x (B,C,H,W) in data scale -> modes (L, B, D) at each level (x_t space)."""
    sched = model_eps.scheduler
    dev = x.device
    B = x.shape[0]
    L = len(t_grid)
    t_labels = torch.tensor([t for t in t_grid for _ in range(B)], device=dev, dtype=torch.long)
    ab = sched.alphas_cumprod.to(dev)[t_labels].view(-1, 1, 1, 1)
    g = torch.Generator(device=dev).manual_seed(seed)
    eps = torch.randn((L * B,) + tuple(x.shape[1:]), device=dev, generator=g)
    starts = torch.sqrt(ab) * x.repeat(L, 1, 1, 1) + torch.sqrt(1 - ab) * eps
    modes = zw_core.batched_adam_ascent(model_eps, sched, starts, t_labels,
                                        zw_core.make_lr_fn("adaptive", lr_base, sched), n_iters, batch_size=batch)
    return modes.reshape(L, B, -1)


class BasinLearner:
    def __init__(self, model_eps, labels, ref_modes, alpha=1.0, t_grid=T_GRID, seed=0, backoff=False):
        self.m, self.labels, self.alpha, self.t_grid = model_eps, list(labels), float(alpha), tuple(t_grid)
        self.dev = next(model_eps.parameters()).device
        ab = model_eps.scheduler.alphas_cumprod[list(self.t_grid)].double()
        self.thr2 = (4 * (1 - ab)).float().to(self.dev)  # squared scale-space radius per level
        self.ref = ref_modes.to(self.dev)  # (L, R, D)
        self.seed = seed
        self.backoff = backoff  # R15b: smooth each level toward the next coarser level (Cobweb-style alpha)
        self.cache = {}
        self.reps = [[] for _ in self.t_grid]      # per level: basin representative modes
        self.counts = [[] for _ in self.t_grid]    # per level: label counts per basin
        self.rcount = [[] for _ in self.t_grid]    # per level: reference photos per basin
        self.N = 0
        self.rng = np.random.default_rng(20011 + seed)

    def _modes(self, photos):
        from .data import to_tensor_batch
        keys = [_key(p) for p in photos]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            x = to_tensor_batch(np.stack([photos[i] for i in todo])).to(self.dev)
            M = modes_of(self.m, x, self.t_grid, seed=1000 + self.seed)
            for j, i in enumerate(todo):
                self.cache[keys[i]] = M[:, j]
        return torch.stack([self.cache[k] for k in keys], 1)  # (L, B, D)

    def _basin(self, li, mode, create):
        reps = self.reps[li]
        if reps:
            d2 = ((torch.stack(reps) - mode[None]) ** 2).sum(1)
            j = int(torch.argmin(d2))
            if float(d2[j]) <= float(self.thr2[li]):
                return j
        if not create:
            return None
        self.reps[li].append(mode.clone())
        self.counts[li].append(np.zeros(len(self.labels)))
        rd2 = ((self.ref[li] - mode[None]) ** 2).sum(1)
        self.rcount[li].append(int((rd2 <= self.thr2[li]).sum()))
        return len(self.reps[li]) - 1

    def _evidence(self, photo_modes):
        """photo_modes (L, D) -> (posterior over labels, level weights, pmi per level)."""
        Lc, L = len(self.labels), len(self.t_grid)
        R = self.ref.shape[1]
        p_sc = np.full((L, Lc), 1.0 / Lc)
        pmi = np.zeros(L)
        for li in range(L):
            j = self._basin(li, photo_modes[li], create=False)
            if j is None:
                n_b = 0
                rd2 = ((self.ref[li] - photo_modes[li][None]) ** 2).sum(1)
                r_b = int((rd2 <= self.thr2[li]).sum())
            else:
                c = self.counts[li][j]
                n_b, r_b = c.sum(), self.rcount[li][j]
                p_sc[li] = (c + self.alpha) / (c.sum() + Lc * self.alpha)
            pmi[li] = math.log((n_b + 1) / (self.N + 1)) - math.log((r_b + 1) / (R + 1))
        if self.backoff:  # R15b: p_t = (n_c,t + alpha p_{t+1}) / (n_t + alpha), from the coarsest level (uniform base)
            cnt = []
            for li in range(L):
                j = self._basin(li, photo_modes[li], create=False)
                cnt.append(self.counts[li][j] if j is not None else np.zeros(Lc))
            base = np.full(Lc, 1.0 / Lc)
            for li in reversed(range(L)):
                c = cnt[li]
                if li == L - 1 or not np.array_equal(c, cnt[li + 1]):  # a finer basin holding the same items is the same concept
                    base = (c + self.alpha * base) / (c.sum() + self.alpha)
                p_sc[li] = base
        w = np.clip(pmi, 0, None)
        w = w / w.sum() if w.sum() > 0 else np.full(L, 1.0 / L)
        return (w[:, None] * p_sc).sum(0), w, pmi

    def classify(self, photos, phase):
        M = self._modes(list(photos))
        return np.stack([self._evidence(M[:, b])[0] for b in range(M.shape[1])])

    def recognize(self, photos):
        M = self._modes(list(photos))
        out = []
        for b in range(M.shape[1]):
            _, w, pmi = self._evidence(M[:, b])
            out.append(float((w * pmi).sum()))
        return np.array(out)

    def study(self, photo, label):
        if label is None:  # no-feedback learning: the learner's own response (as ModeLearner)
            p = self.classify(photo, "train")[0]
            label = self.labels[int(self.rng.choice(len(p), p=p / p.sum()))]
        M = self._modes([photo[0] if photo.ndim == 4 else photo])
        for li in range(len(self.t_grid)):
            j = self._basin(li, M[li, 0], create=True)
            self.counts[li][j][self.labels.index(label)] += 1
        self.N += 1


def reference_modes(model_eps, x_ref, t_grid=T_GRID, seed=4242):
    return modes_of(model_eps, x_ref, t_grid, seed=seed)


class NoisyTraceBasinLearner(BasinLearner):
    """Registry R15c (user approved 2026-12-03): the diffusion-native analogue of Cobweb's alpha.
    Memory traces are noisy, current perception is not: one study exposure stores a glimpse x + sigma_m eps (EDM scale);
    after n exposures the trace's observation noise is sigma_m / sqrt(n) (a fixed encoding-error direction per
    participant x stimulus, scaled by 1 / sqrt(n); modes recomputed when n reaches 1, 2, 4, 8, ...). A trace takes part
    at level t only when sigma_t > sigma_m / sqrt(n) (R8); its basin there is the dccg mode ascended from the observation
    re-noised to sigma_t. The probe (clean photo) falls into the concept of all traces whose modes lie within
    2 sqrt(1 - ab) of its own mode at t; pooled counts, p_t = (n_c + alpha) / (n + L alpha), alpha = 1; PMI weights (R10).
    Early, an exception is stored noisily and lands in its look-alike prototype's basin; with repetition its trace
    sharpens into its own basin: level t becomes the trace's own after about n = (sigma_m / sigma_t)^2 exposures, the
    pseudo-count that Cobweb's alpha sets by hand."""

    def __init__(self, model_eps, labels, ref_modes, sigma_m, alpha=1.0, t_grid=T_GRID, seed=0):
        super().__init__(model_eps, labels, ref_modes, alpha=alpha, t_grid=t_grid, seed=seed)
        ab = model_eps.scheduler.alphas_cumprod[list(self.t_grid)].double()
        self.sig_t = torch.sqrt((1 - ab) / ab).float().to(self.dev)
        self.sigma_m = float(sigma_m)
        self.traces = {}  # key -> dict(x, eps, n, n_used, counts, modes (L, D) or None per level)

    def _trace_modes(self, tr):
        from .data import to_tensor_batch
        s_obs = self.sigma_m / math.sqrt(tr["n"])
        use = [li for li in range(len(self.t_grid)) if float(self.sig_t[li]) > s_obs]
        tr["modes"] = [None] * len(self.t_grid)
        if not use:
            return
        x = to_tensor_batch(tr["x"][None]).to(self.dev)
        obs = x + s_obs * tr["eps"]
        sched = self.m.scheduler
        tl = torch.tensor([self.t_grid[li] for li in use], device=self.dev, dtype=torch.long)
        ab = sched.alphas_cumprod.to(self.dev)[tl].view(-1, 1, 1, 1)
        sig = torch.sqrt((1 - ab) / ab)
        g = torch.Generator(device=self.dev).manual_seed(int(tr["seed"]))
        extra = torch.sqrt((sig ** 2 - s_obs ** 2).clamp(min=0)) * torch.randn((len(use),) + tuple(x.shape[1:]),
                                                                                device=self.dev, generator=g)
        starts = torch.sqrt(ab) * (obs.expand(len(use), -1, -1, -1) + extra)
        with torch.no_grad():
            M = zw_core.batched_adam_ascent(self.m, sched, starts, tl, zw_core.make_lr_fn("adaptive", 0.3, sched), 150,
                                            batch_size=512)
        for j, li in enumerate(use):
            tr["modes"][li] = M[j].reshape(-1)

    def study(self, photo, label):
        if label is None:
            p = self.classify(photo, "train")[0]
            label = self.labels[int(self.rng.choice(len(p), p=p / p.sum()))]
        ph = photo[0] if photo.ndim == 4 else photo
        k = _key(ph)
        if k not in self.traces:
            g = torch.Generator(device=self.dev).manual_seed(int(hashlib.sha1((k + str(self.seed)).encode()).hexdigest()[:8], 16))
            self.traces[k] = dict(x=np.asarray(ph), eps=torch.randn((1, 3, 64, 64), device=self.dev, generator=g),
                                  n=0, n_used=0, counts=np.zeros(len(self.labels)),
                                  seed=int(hashlib.sha1((k + "s" + str(self.seed)).encode()).hexdigest()[:8], 16))
        tr = self.traces[k]
        tr["n"] += 1
        tr["counts"][self.labels.index(label)] += 1
        if tr["n"] & (tr["n"] - 1) == 0:  # n is a power of two: the trace's noise level changed enough to recompute
            self._trace_modes(tr)
        self.N += 1

    def _evidence(self, photo_modes):
        Lc, L = len(self.labels), len(self.t_grid)
        R = self.ref.shape[1]
        p_sc = np.full((L, Lc), 1.0 / Lc)
        pmi = np.zeros(L)
        trs = list(self.traces.values())
        for li in range(L):
            m = photo_modes[li]
            c = np.zeros(Lc)
            for tr in trs:
                tm = tr["modes"][li] if tr["modes"] is not None else None
                if tm is not None and float(((tm - m) ** 2).sum()) <= float(self.thr2[li]):
                    c += tr["counts"]
            r_b = int((((self.ref[li] - m[None]) ** 2).sum(1) <= self.thr2[li]).sum())
            if c.sum() > 0:
                p_sc[li] = (c + self.alpha) / (c.sum() + Lc * self.alpha)
            pmi[li] = math.log((c.sum() + 1) / (self.N + 1)) - math.log((r_b + 1) / (R + 1))
        w = np.clip(pmi, 0, None)
        w = w / w.sum() if w.sum() > 0 else np.full(L, 1.0 / L)
        return (w[:, None] * p_sc).sum(0), w, pmi


class CobwebBasinLearner(BasinLearner):
    """Registry R16 (user approved 2026-12-03): Cobweb's prediction ported 1:1 onto the diffusion model's basin hierarchy.

    Cobweb (cobweb-private src/cobweb_discrete_tree.cpp CobwebDiscreteTree::predict, used by every cobweb-psych main-branch
    experiment and by the Rational Account paper, arXiv 2603.29895): best-first from the root over concept nodes ordered
    by log p(x|c), up to max_nodes; prediction = sum_c p(x|c) p(label|c) / sum_c p(x|c) over the expanded nodes, with
      log p(x|c)   = sum_attr log[(n_c(attr = x_attr) + alpha) / (n_c + (V_attr + 1) alpha)]   (log_prob_instance)
      p(label|c)   = (n_c(label) + alpha) / (n_c + V_label alpha)                              (predict_probs).
    Port: Cobweb's attributes are the stimulus features; ours are the developed model's mode basins, one attribute per
    noise level t (the basin a photo falls into at t; V_t = basins seen at t). Cobweb's nodes are its concepts; ours are
    the basins of every level (members = studied items whose mode falls into the basin), one node per distinct member
    set (a basin holding exactly the items of a coarser one is the same concept), parent = smallest strictly larger
    node containing the members, root = all studied items. A probe is described by its own basins (an unseen basin at t
    is an unseen value: count 0). Recognition: sum_c w_c log p(x|c) over expanded nodes, w = normalised p(x|c) (paper).
    alpha and max_nodes are Cobweb's per-experiment settings (paper / cobweb-psych scripts)."""

    def __init__(self, model_eps, labels, ref_modes, alpha=2.0, max_nodes=100, t_grid=T_GRID, seed=0, dedupe=False, mass=False):
        super().__init__(model_eps, labels, ref_modes, alpha=alpha, t_grid=t_grid, seed=seed)
        self.max_nodes = int(max_nodes)
        self.dedupe = dedupe  # R16b: one attribute per distinct partition of the studied items (coarsest level of each)
        self.mass = mass  # R16c: read-out weights n_c p(x|c) (the ingredient R18 showed necessary for the flat stretch)
        self.keys, self.codes, self.lab = [], [], []  # studied items: key, basin id per level, label counts
        self._tree = None

    def study(self, photo, label):
        if label is None:  # no-feedback learning: the learner's own response (as ModeLearner)
            p = self.classify(photo, "train")[0]
            label = self.labels[int(self.rng.choice(len(p), p=p / p.sum()))]
        ph = photo[0] if photo.ndim == 4 else photo
        k = _key(ph)
        if k in self.keys:
            i = self.keys.index(k)
        else:
            M = self._modes([ph])
            self.keys.append(k)
            self.codes.append([self._basin(li, M[li, 0], create=True) for li in range(len(self.t_grid))])
            self.lab.append(np.zeros(len(self.labels)))
            i = len(self.keys) - 1
            self._tree = None
        self.lab[i][self.labels.index(label)] += 1
        self.N += 1

    def _build(self):
        """Distinct concepts (member sets) with parent/children links; root first."""
        codes = np.array(self.codes)  # (I, L)
        I = len(self.keys)
        sets = {frozenset(range(I)): None}
        for li in reversed(range(len(self.t_grid))):  # coarse to fine
            for b in np.unique(codes[:, li]):
                s = frozenset(np.flatnonzero(codes[:, li] == b).tolist())
                sets.setdefault(s, None)
        nodes = sorted(sets, key=len, reverse=True)
        parent = [None] * len(nodes)
        for a in range(1, len(nodes)):
            cands = [b for b in range(len(nodes)) if len(nodes[b]) > len(nodes[a]) and nodes[a] < nodes[b]]
            parent[a] = min(cands, key=lambda b: len(nodes[b])) if cands else 0
        children = [[] for _ in nodes]
        for a in range(1, len(nodes)):
            children[parent[a]].append(a)
        mem = np.zeros((len(nodes), I))
        for a, s in enumerate(nodes):
            mem[a, list(s)] = 1
        attrs = list(range(len(self.t_grid)))
        if self.dedupe:  # R16b: identical partitions are one attribute; the probe is read at the coarsest such level
            seen = {}
            for li in reversed(attrs):  # coarse to fine, so the first level kept per partition is the coarsest
                canon = _canon(codes[:, li])
                if max(canon) > 0:  # a partition with one block describes no item (Cobweb has no constant feature)
                    seen.setdefault(canon, li)
            attrs = sorted(seen.values()) or [len(self.t_grid) - 1]
        self._tree = (codes, mem, children, attrs)

    def _evidence(self, photo_modes):
        Lc, L = len(self.labels), len(self.t_grid)
        if not self.keys:
            return np.full(Lc, 1.0 / Lc), np.ones(1), np.zeros(1)
        if self._tree is None:
            self._build()
        codes, mem, children, attrs = self._tree
        w_item = np.array([c.sum() for c in self.lab])           # exposures per item
        lab = np.stack(self.lab)                                  # (I, Lc)
        n = mem @ w_item                                          # (nodes,)
        probe = {li: self._basin(li, photo_modes[li], create=False) for li in attrs}
        ll = np.zeros(len(n))
        for li in attrs:
            V = len(self.reps[li])
            match = (codes[:, li] == probe[li]).astype(float) if probe[li] is not None else np.zeros(len(w_item))
            av = mem @ (match * w_item)
            ll += np.log(av + self.alpha) - np.log(n + (V + 1) * self.alpha)
        p_lab = (mem @ lab + self.alpha) / (n[:, None] + Lc * self.alpha)
        # best-first expansion from the root (CobwebDiscreteTree::predict), up to max_nodes
        import heapq
        heap, order = [(-ll[0], 0)], []
        while heap and len(order) < self.max_nodes:
            _, a = heapq.heappop(heap)
            order.append(a)
            for c in children[a]:
                heapq.heappush(heap, (-ll[c], c))
        order = np.array(order)
        lw = ll[order] + (np.log(n[order]) if self.mass else 0.0)
        w = np.exp(lw - lw.max())
        w = w / w.sum()
        return (w[:, None] * p_lab[order]).sum(0), w, ll[order]

    def recognize(self, photos):
        M = self._modes(list(photos))
        out = []
        for b in range(M.shape[1]):
            _, w, ll = self._evidence(M[:, b])
            out.append(float((w * ll).sum()))
        return np.array(out)
