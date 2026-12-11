"""Round 13 Table 2 / S2 / S3 / S6 Exact 1-NN Baseline + Full Holm-Bonferroni Audit."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from scripts.run_r12_consistency_controls import run_supervised_suite  # noqa: E402
from scripts.run_r6_final_suite import _load_celeba_pools  # noqa: E402
from scripts.run_track2_clean_validation import t_summary  # noqa: E402


class OneNNLearner:
    """Exact 1-Nearest-Neighbor learner matching the .study()/.classify()/.recognize() protocol."""

    def __init__(self, labels):
        self.labels = list(labels)
        self.n_cls = len(self.labels)
        self.xs = []
        self.ys = []

    def study(self, z: np.ndarray, label: str | None):
        if label is None:
            return
        self.xs.append(np.asarray(z, dtype=np.float32).reshape(-1))
        self.ys.append(self.labels.index(label))

    def classify(self, Z: np.ndarray, use_prior: bool | None = None) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float32)
        if Z.ndim == 1:
            Z = Z[None, :]
        if not self.xs:
            return np.full((len(Z), self.n_cls), 1.0 / self.n_cls, dtype=np.float64)
        X = np.stack(self.xs, axis=0)
        y = np.asarray(self.ys, dtype=np.int64)
        d2 = ((Z[:, None, :] - X[None, :, :]) ** 2).sum(axis=-1)
        out = np.zeros((len(Z), self.n_cls), dtype=np.float64)
        for c in range(self.n_cls):
            m = (y == c)
            if m.any():
                # Soft-indicator or exact 1-NN: assign probability 1 to class of overall nearest neighbor
                pass
        nn_cls = y[d2.argmin(axis=1)]
        out[np.arange(len(Z)), nn_cls] = 1.0
        return out

    def recognize(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float32)
        if Z.ndim == 1:
            Z = Z[None, :]
        if not self.xs:
            return np.zeros(len(Z), dtype=np.float64)
        X = np.stack(self.xs, axis=0)
        d2 = ((Z[:, None, :] - X[None, :, :]) ** 2).sum(axis=-1)
        return -np.sqrt(d2.min(axis=1) / Z.shape[1])


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def main():
    v5_z = np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz"), allow_pickle=True)
    v5 = {k: v5_z[k] for k in v5_z.files}
    blur_z = np.load(os.path.join(ROOT, "results", "rcg_v5_blur_z.npz"), allow_pickle=True)
    blur_d = {k: blur_z[k] for k in blur_z.files}
    tr4, va4, tr3, va3 = _load_celeba_pools()

    nn1_sup = run_supervised_suite("1-NN", lambda labels, seed: OneNNLearner(labels), v5, blur_d, tr4, va4, tr3, va3, sm98_passes=1, do_blur=True)

    # Easy / Medium / Hard labeled (N=24, exact same seeds 77000+off+s)
    levels = [
        ("easy_cross_sup", 0, ["sports car", "golden retriever", "robin"]),
        ("med_cross_basic", 100, ["jeep", "schooner", "bald eagle"]),
        ("hard_fine_breeds", 200, ["golden retriever", "German shepherd", "Siberian husky"]),
    ]
    emh = {}
    for nm, off, cl in levels:
        accs = []
        for s in range(24):
            rng = np.random.default_rng(77000 + off + s)
            m = OneNNLearner(["0", "1", "2"])
            tr = []
            for ci, (c, sz) in enumerate(zip(cl, (3, 6, 9))):
                for z in v5[f"tr::{c}"][rng.choice(15, sz, replace=False)]:
                    tr.append((z, str(ci)))
            for idx in rng.permutation(len(tr)):
                m.study(*tr[int(idx)])
            Xv = np.concatenate([v5[f"va::{c}"][:10] for c in cl]).astype(np.float32)
            yv = np.repeat([0, 1, 2], 10)
            accs.append(float((m.classify(Xv).argmax(1) == yv).mean()))
        emh[nm] = t_summary(accs)
    nn1_sup["visual_difficulty_labeled"] = emh

    # Exact Holm-Bonferroni on 3-family clustering (10 comparisons vs Diffusion)
    r12 = json.load(open(os.path.join(ROOT, "results", "r12_consistency_controls.json")))
    p_map = r12["matched_3fam_paired_vs_diff"]
    names = list(p_map.keys())
    holm_ps = _holm([float(p_map[k]["diff_minus_model"]["p"]) for k in names])
    holm_3fam = {k: {**p_map[k], "p": float(p_map[k]["diff_minus_model"]["p"]), "p_holm": round(hp, 6)} for k, hp in zip(names, holm_ps)}

    out = {"nn1": nn1_sup, "holm_3fam_vs_diff": holm_3fam}
    out_path = os.path.join(ROOT, "results", "r13_table2_1nn_holm.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("1-NN E/M/H labeled:", {k: round(v["mean"], 3) for k, v in emh.items()})
    print("3-family Holm vs Diff:", {k: (v["p"], v["p_holm"]) for k, v in holm_3fam.items()})
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
