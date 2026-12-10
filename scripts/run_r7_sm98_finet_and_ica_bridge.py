"""Two High-Leverage Causal Verification Experiments (~8 min on 1 A40 GPU):

1. Classic SM98 Exp 2 NLS Fine-t Learning Curve (t=100 vs t=600 across Segments 1..10, N=16):
   Verifies whether Pure-Gen Diffusion (beta=0, zero CE) evaluated at its low-noise limit (t=100)
   produces the EXACT Smith & Minda (1998) learning curve: early below-chance exceptions -> 1.00 mastery,
   while coarse t=600 remains in the prototype regime throughout!

2. 100% Unsupervised FastICA Unmixing of Frozen MoCo-v3 3DShapes Real RGB Embeddings (N=12):
   Applies purely unsupervised PCA + FastICA (ZERO labels!) to the 256-D MoCo-v3 embeddings of
   3DShapes (results/rcg_3dshapes_visual_z.npz) and evaluates Pure-Gen I-MMSE vs Pure-Gen Iso,
   ALCOVE, SUSTAIN, Cobweb, GCM, Prototype on Varied-Viewpoint SHJ Types I-VI!
   Tests whether unsupervised un-rotation of MoCo-v3 unlocks human SHJ II > IV directly from real images!
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch
from scipy.stats import spearmanr, ttest_rel
from sklearn.decomposition import FastICA, PCA

from dpsych.classic_suite import _bits_to_pm1, load_human_csvs, make_model
from dpsych.designs import shj, smith_minda

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CACHE_3DS = os.path.join(ROOT, "results", "rcg_3dshapes_visual_z.npz")


def run_sm98_finet_curves(dev: str, n_seeds: int = 16) -> dict:
    des = smith_minda()
    out = {}
    for mname, kw in [
        ("pure_gen_iso", {"lr": 3e-3, "k_steps": 2}),
        ("pure_gen_immse", {"lr": 3e-3, "k_steps": 2, "immse_eta": 2.0}),
    ]:
        t100_e, t100_t, t600_e, t600_t = [], [], [], []
        for s in range(n_seeds):
            rng = np.random.default_rng(40000 + s)
            perm = rng.permutation(6); flips = rng.choice([-1.0, 1.0], size=6)
            m = make_model(mname, des.labels, dim=6, seed=40000 + s, device=dev, **kw)
            X_typ = np.stack([_bits_to_pm1(it.code, perm, flips) for it in des.train if "exception" not in it.kind])
            y_typ = np.array([des.labels.index(it.label) for it in des.train if "exception" not in it.kind])
            X_exc = np.stack([_bits_to_pm1(it.code, perm, flips) for it in des.train if "exception" in it.kind])
            y_exc = np.array([des.labels.index(it.label) for it in des.train if "exception" in it.kind])
            c100_e, c100_t, c600_e, c600_t = [], [], [], []
            for seg in range(10):
                for _blk in range(4):
                    for idx in rng.permutation(len(des.train)):
                        it = des.train[int(idx)]
                        m.study(_bits_to_pm1(it.code, perm, flips), it.label)
                c100_t.append(float(np.mean(np.argmax(m.classify(X_typ, t_eval_override=[100], n_eps_override=12), axis=1) == y_typ)))
                c100_e.append(float(np.mean(np.argmax(m.classify(X_exc, t_eval_override=[100], n_eps_override=12), axis=1) == y_exc)))
                c600_t.append(float(np.mean(np.argmax(m.classify(X_typ, t_eval_override=[600], n_eps_override=12), axis=1) == y_typ)))
                c600_e.append(float(np.mean(np.argmax(m.classify(X_exc, t_eval_override=[600], n_eps_override=12), axis=1) == y_exc)))
            t100_e.append(c100_e); t100_t.append(c100_t); t600_e.append(c600_e); t600_t.append(c600_t)
        out[mname] = {
            "t100_exc_curve": np.mean(t100_e, axis=0).tolist(),
            "t100_typ_curve": np.mean(t100_t, axis=0).tolist(),
            "t600_exc_curve": np.mean(t600_e, axis=0).tolist(),
            "t600_typ_curve": np.mean(t600_t, axis=0).tolist(),
            "t100_exc_seg1": float(np.mean(np.array(t100_e)[:, 0])),
            "t100_exc_seg10": float(np.mean(np.array(t100_e)[:, -1])),
            "t600_exc_seg10": float(np.mean(np.array(t600_e)[:, -1])),
        }
        print(f"[SM98 fine-t {mname}] t100 exc={[round(x,2) for x in out[mname]['t100_exc_curve']]} | t600 exc={[round(x,2) for x in out[mname]['t600_exc_curve']]}", flush=True)
    return out


def run_3dshapes_ica_bridge(dev: str, n_seeds: int = 12) -> dict:
    data = np.load(CACHE_3DS)
    v16_moco = data["varied16_moco"]  # (16, 16, 256)
    human = load_human_csvs()["shj_human_acc"]

    # 100% UNSUPERVISED PCA + FastICA fitted ONLY on train views (views 0..11), zero labels!
    X_fit = v16_moco[:, :12, :].reshape(-1, 256)
    pca = PCA(n_components=8, random_state=42).fit(X_fit)
    ica = FastICA(n_components=8, random_state=42, max_iter=1000).fit(pca.transform(X_fit))
    Z_all = ica.transform(pca.transform(v16_moco.reshape(-1, 256)))
    # Standardize per ICA component strictly using train-view stats
    Z_fit_ica = ica.transform(pca.transform(X_fit))
    mu = Z_fit_ica.mean(axis=0, keepdims=True)
    sd = np.maximum(Z_fit_ica.std(axis=0, keepdims=True), 1e-6)
    v16_ica = ((Z_all - mu) / sd).reshape(16, 16, 8).astype(np.float32)

    def lookup(bits4, vi):
        mask = sum((int(b) << i) for i, b in enumerate(bits4))
        return v16_ica[mask, vi]

    models = ["pure_gen_immse", "pure_gen_iso", "alcove", "sustain", "gcm", "cobweb", "prototype"]
    out = {"n_components": 8, "models": {}}
    for mname in models:
        kw = {"immse_eta": 2.5, "lr": 3e-3, "k_steps": 2} if mname in ("pure_gen_immse", "pure_gen_iso") else {}
        per_t = {}
        for t_idx in range(1, 7):
            des = shj(t_idx)
            tr_accs, ho_accs = [], []
            for s in range(n_seeds):
                rng = np.random.default_rng(260000 + t_idx * 100 + s)
                perm3 = rng.permutation(3); flips3 = rng.integers(0, 2, size=3); f_flr = int(rng.integers(0, 2))
                m = make_model(mname, des.labels, dim=8, seed=260000 + t_idx * 100 + s, device=dev, **kw)
                b_acc = []
                for _blk in range(12):
                    cor = 0
                    for idx in rng.permutation(8):
                        it = des.train[int(idx)]
                        b3 = [int(it.code[perm3[j]]) ^ int(flips3[j]) for j in range(3)]
                        z = lookup(b3 + [f_flr], int(rng.integers(0, 12)))
                        cor += int(des.labels[int(np.argmax(m.classify(z)[0]))] == it.label)
                        m.study(z, it.label)
                    b_acc.append(cor / 8.0)
                tr_accs.append(float(np.mean(b_acc)))
                ho_Z, ho_y = [], []
                for it in des.train:
                    b3 = [int(it.code[perm3[j]]) ^ int(flips3[j]) for j in range(3)]
                    for vi in range(12, 16):
                        ho_Z.append(lookup(b3 + [f_flr], vi))
                        ho_y.append(des.labels.index(it.label))
                ho_accs.append(float(np.mean(np.argmax(m.classify(np.stack(ho_Z)), axis=1) == np.array(ho_y))))
            per_t[f"type{t_idx}"] = {
                "train_mean": float(np.mean(tr_accs)), "train_raw": tr_accs,
                "ho_mean": float(np.mean(ho_accs)), "ho_se": float(np.std(ho_accs, ddof=1) / math.sqrt(n_seeds)), "ho_raw": ho_accs,
            }
        h_vec = [human[f"type{i}"] for i in range(1, 7)]
        tr_vec = [per_t[f"type{i}"]["train_mean"] for i in range(1, 7)]
        ho_vec = [per_t[f"type{i}"]["ho_mean"] for i in range(1, 7)]
        t2_ho, p2_ho = ttest_rel(per_t["type2"]["ho_raw"], per_t["type4"]["ho_raw"])
        out["models"][mname] = {
            "per_type": per_t,
            "train_rho": float(spearmanr(tr_vec, h_vec).statistic),
            "ho_rho": float(spearmanr(ho_vec, h_vec).statistic),
            "ho_ii_gt_iv": bool(per_t["type2"]["ho_mean"] > per_t["type4"]["ho_mean"]),
            "ho_ii_vs_iv_p": float(p2_ho),
        }
        print(f"[3DS-ICA-8 {mname:15s}] ho={[round(x,3) for x in ho_vec]} rho={out['models'][mname]['ho_rho']:.3f} II>IV={out['models'][mname]['ho_ii_gt_iv']} (p={p2_ho:.2e}) | tr={[round(x,3) for x in tr_vec]} (rho={out['models'][mname]['train_rho']:.3f})", flush=True)
    return out


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {
        "sm98_finet_curves": run_sm98_finet_curves(dev, n_seeds=16),
        "shapes3d_unsupervised_ica8": run_3dshapes_ica_bridge(dev, n_seeds=12),
    }
    res["elapsed_s"] = round(time.time() - t0, 1)
    out_p = os.path.join(ROOT, "results", "r7_sm98_finet_and_ica8.json")
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"SAVED {out_p} in {res['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
