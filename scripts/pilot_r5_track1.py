"""Round-5 Track 1 Fair Controls & Proper Tanaka et al. (2005) Expertise Audit.

1. Fair ImageNet-1k Train-Fit Density Controls (50,000 train photos = 50/class x 1,000 classes):
   - Encodes 50k stratified ImageNet-1k train photos with exact RCG MoCo-v3 ViT-B preprocessing
     and caches results/in1k_train50k_moco_z.npy.
   - Evaluates on the exact 1,040 Track 1 val photos (rcg_taxo52_val_z.npy):
       * Train-fit MiniBatchKMeans (K=1000) + Ward sweeping K in [2, 120]
       * Train-fit MiniBatchKMeans directly at K in {2, 15, 16, 52}
       * Train-fit GPU-accelerated 60-bandwidth KDE mean-shift (50,000 train support vectors!)
2. Proper Tanaka, Curran, & Sheinberg (2005) Expertise (5 disjoint 1,500-photo pools, Dog & Bird):
   - Compares Novice (unmodified theta_0), Basic-Level Trained (1 basic label, Tanaka 2005 control),
     and Subordinate-Level Trained (6 breed/species labels) using SharedConditionalAdapter with
     variance-balanced Tweedie loss (w_t = 1/(1 - ab_t)).
   - SAME READOUT for all 3 arms: (A) score-ascent mode-space 5-fold verification measuring BOTH
     Basic-level accuracy (across all 16 basic categories, ACTUALLY MEASURED!) and Subordinate
     accuracy across ALL t in {300, 400, 500, 550, 600}; (B) Tanaka-2005 transfer to 2 HELD-OUT
     UNTRAINED breeds/species (trained on 4 breeds, tested on 2 unseen breeds); (C) supervised
     conditional likelihood across ALL t in {300..600} + full spectrum vs. Subordinate-Labeled
     Prototype, GCM (c=16), and MLP on identical 250/class vectors!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score
from scipy.stats import ttest_ind

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import zw_core  # noqa: E402
from dpsych.cond_rdm_learner import SharedConditionalAdapter  # noqa: E402
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.diag_step1_truth_t1 import sqdist_fast  # noqa: E402
from scripts.run_track1_expertise_v2 import extract_modes, verify_2way_for_subset  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
IN1K_TRAIN = "/coc/dataset/ImageNet/train"
CACHE_50K = os.path.join(ROOT, "results", "in1k_train50k_moco_z.npy")


def _load_pil_224(path: str) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    m = min(w, h)
    left, top = (w - m) // 2, (h - m) // 2
    im = im.crop((left, top, left + m, top + m)).resize((224, 224), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


@torch.no_grad()
def get_or_build_in1k_50k(enc, n_per_cls: int = 50, seed: int = 42) -> np.ndarray:
    if os.path.exists(CACHE_50K):
        Z = np.load(CACHE_50K)
        print(f"Loaded cached 50k ImageNet-1k train MoCo vectors: {Z.shape}", flush=True)
        return Z
    t0 = time.time()
    rng = np.random.default_rng(seed)
    wnids = sorted([d for d in os.listdir(IN1K_TRAIN) if d.startswith("n") and os.path.isdir(os.path.join(IN1K_TRAIN, d))])
    paths = []
    for w in wnids:
        wd = os.path.join(IN1K_TRAIN, w)
        fs = sorted([f for f in os.listdir(wd) if f.lower().endswith((".jpeg", ".jpg", ".png"))])
        if not fs:
            continue
        chosen = rng.choice(fs, size=min(n_per_cls, len(fs)), replace=False)
        paths.extend([os.path.join(wd, f) for f in chosen])
    print(f"Encoding {len(paths)} stratified ImageNet-1k train photos across {len(wnids)} synsets...", flush=True)

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    bs = 256
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i in range(0, len(paths), bs):
            batch_paths = paths[i:i + bs]
            imgs = np.stack(list(ex.map(_load_pil_224, batch_paths)))
            x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(dev) / 255.0
            x = (x - mean) / std
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                f = enc.forward_features(x)
                f = f[:, 0] if f.dim() == 3 else f
                r = enc.head(f).float()
            r = (r - r.mean(1, keepdim=True)) / r.std(1, keepdim=True)
            out.append(r.cpu().numpy())
            if (i // bs) % 40 == 0:
                print(f"  encoded {min(i+bs, len(paths))}/{len(paths)} ({time.time()-t0:.1f}s)", flush=True)
    Z = np.concatenate(out, axis=0).astype(np.float32)
    np.save(CACHE_50K, Z)
    print(f"Saved {CACHE_50K} {Z.shape} in {time.time()-t0:.1f}s", flush=True)
    return Z


@torch.no_grad()
def run_trainfit_controls(Z_tr50k: np.ndarray, Z_val: np.ndarray, lab_sub, lab_bas, lab_sup):
    t0 = time.time()
    print("\n=== Part 1: Fair ImageNet-1k Train-Fit Density & Clustering Controls ===", flush=True)
    res = {"n_train": int(len(Z_tr50k))}

    # 1A. Train-fit MiniBatchKMeans (K=1000) -> assign val -> Ward on centroids
    km1000 = MiniBatchKMeans(n_clusters=1000, batch_size=4096, random_state=0, n_init=3).fit(Z_tr50k)
    C1000 = km1000.cluster_centers_
    val_c = km1000.predict(Z_val)
    Z_link = linkage(C1000, method="ward")
    best_bas, best_sub, best_sup = {"ari": -1}, {"ari": -1}, {"ari": -1}
    at_K16, at_K52 = {}, {}
    for K in list(range(2, 65)) + list(range(70, 125, 5)):
        cl = fcluster(Z_link, K, criterion="maxclust")
        pred = cl[val_c]
        ab = float(adjusted_rand_score(lab_bas, pred))
        asub = float(adjusted_rand_score(lab_sub, pred))
        asup = float(adjusted_rand_score(lab_sup, pred))
        if ab > best_bas["ari"]:
            best_bas = {"K": K, "ari": ab, "k_eff": int(len(np.unique(pred)))}
        if asub > best_sub["ari"]:
            best_sub = {"K": K, "ari": asub, "k_eff": int(len(np.unique(pred)))}
        if asup > best_sup["ari"]:
            best_sup = {"K": K, "ari": asup, "k_eff": int(len(np.unique(pred)))}
        if K == 16:
            at_K16 = {"bas": ab, "sub": asub, "sup": asup, "k_eff": int(len(np.unique(pred)))}
        if K == 52:
            at_K52 = {"bas": ab, "sub": asub, "sup": asup, "k_eff": int(len(np.unique(pred)))}
    res["train50k_km1000_ward"] = {
        "best_bas": best_bas, "best_sub": best_sub, "best_sup": best_sup,
        "at_K16": at_K16, "at_K52": at_K52,
    }
    print(f"  Train50k KM1000+Ward: best_bas={best_bas}, K16={at_K16}, best_sub={best_sub}, best_sup={best_sup}", flush=True)

    # 1B. Direct Train-fit KMeans at K in {2, 15, 16, 52}
    km_direct = {}
    for K in (2, 15, 16, 52):
        km = MiniBatchKMeans(n_clusters=K, batch_size=4096, random_state=0, n_init=5).fit(Z_tr50k)
        pred = km.predict(Z_val)
        km_direct[str(K)] = {
            "bas": float(adjusted_rand_score(lab_bas, pred)),
            "sub": float(adjusted_rand_score(lab_sub, pred)),
            "sup": float(adjusted_rand_score(lab_sup, pred)),
            "k_eff": int(len(np.unique(pred))),
        }
    res["train50k_kmeans_direct"] = km_direct
    print(f"  Train50k Direct KMeans: {km_direct}", flush=True)

    # 1C. Train-fit GPU KDE Mean-Shift on 50,000 train support vectors (60 dense bandwidths)
    # Using exact Gaussian KDE mean-shift updates x <- sum_j w_j(x) z_j where w_j propto exp(-||x - z_j||^2 / (2 h^2))
    Z_sup_t = torch.from_numpy(Z_tr50k).to(dev, dtype=torch.float32)  # (50000, 256)
    Z_sup_n2 = (Z_sup_t ** 2).sum(1)  # (50000,)
    Z_val_t = torch.from_numpy(Z_val).to(dev, dtype=torch.float32)  # (1040, 256)
    hs = np.geomspace(2.0, 25.0, 60)
    kde_rows = []
    best_kde_bas = {"ari": -1}
    best_kde_sub = {"ari": -1}
    for h in hs:
        inv_2h2 = 1.0 / (2.0 * float(h) ** 2)
        X = Z_val_t.clone()
        for _ in range(15):
            # Compute weights against 50k train vectors in chunks of 10k
            num = torch.zeros_like(X)
            max_l = torch.full((len(X),), -1e30, device=dev)
            # First pass: max logit for stability
            xn2 = (X ** 2).sum(1, keepdim=True)
            for s0 in range(0, len(Z_sup_t), 10000):
                Zc = Z_sup_t[s0:s0 + 10000]
                d2 = (xn2 + Z_sup_n2[s0:s0 + 10000].unsqueeze(0) - 2.0 * (X @ Zc.T)).clamp(min=0.0)
                logits = -d2 * inv_2h2
                max_l = torch.maximum(max_l, logits.max(dim=1).values)
            den = torch.zeros((len(X), 1), device=dev)
            for s0 in range(0, len(Z_sup_t), 10000):
                Zc = Z_sup_t[s0:s0 + 10000]
                d2 = (xn2 + Z_sup_n2[s0:s0 + 10000].unsqueeze(0) - 2.0 * (X @ Zc.T)).clamp(min=0.0)
                w = torch.exp(-d2 * inv_2h2 - max_l.unsqueeze(1))
                num += w @ Zc
                den += w.sum(dim=1, keepdim=True)
            X_new = num / den.clamp(min=1e-12)
            if (X_new - X).norm(dim=1).max().item() < 1e-3:
                X = X_new
                break
            X = X_new
        # Cluster converged modes using standard merge threshold (same as RDM/KDE: Ward/distance threshold 0.5)
        X_np = X.cpu().numpy()
        dmat = np.sqrt(np.maximum(sqdist_fast(X_np, X_np), 0.0))
        # Connected components at tol = 0.5 (same merge radius as zw_core)
        from scipy.sparse.csgraph import connected_components
        k_m, labels_m = connected_components(dmat < 0.5, directed=False)
        ab = float(adjusted_rand_score(lab_bas, labels_m))
        asub = float(adjusted_rand_score(lab_sub, labels_m))
        asup = float(adjusted_rand_score(lab_sup, labels_m))
        row = {"h": round(float(h), 4), "K": int(k_m), "bas": round(ab, 4), "sub": round(asub, 4), "sup": round(asup, 4)}
        kde_rows.append(row)
        if ab > best_kde_bas["ari"]:
            best_kde_bas = {"h": float(h), "K": int(k_m), "ari": ab}
        if asub > best_kde_sub["ari"]:
            best_kde_sub = {"h": float(h), "K": int(k_m), "ari": asub}
    near16 = sorted(kde_rows, key=lambda r: abs(r["K"] - 16))[:5]
    res["train50k_kde_60bw"] = {
        "best_bas": best_kde_bas, "best_sub": best_kde_sub,
        "near_K16": near16, "k_range": [kde_rows[0]["K"], kde_rows[-1]["K"]],
    }
    print(f"  Train50k 60-bw KDE: best_bas={best_kde_bas}, best_sub={best_kde_sub}, near_K16={near16[:2]} ({time.time()-t0:.1f}s)", flush=True)
    return res


def _wrap_null_eps(base_mlp, adapter, ac):
    class _W(nn.Module):
        def __init__(self):
            super().__init__()
            self.scheduler = type("S", (), {"alphas_cumprod": ac})()
        def forward(self, x_t, t):
            t = t.reshape(-1).to(x_t.device)
            if t.numel() == 1:
                t = t.expand(x_t.shape[0])
            ab = ac.to(x_t.device)[t].view(-1, 1, 1, 1)
            flat = x_t.reshape(x_t.shape[0], -1)
            if adapter is None:
                ctx = torch.zeros(flat.shape[0], 1, 512, device=x_t.device)
                x0 = base_mlp(x_t, t, context=ctx).float().reshape(x_t.shape)
            else:
                x0 = adapter(base_mlp, flat, t, adapter.null_idx).float().reshape(x_t.shape)
            return type("O", (), {"sample": (x_t - torch.sqrt(ab) * x0) / torch.sqrt(1 - ab)})()
    return _W()


@torch.no_grad()
def eval_mode_readout(eps_wrap, Z_all_np, lab_basic, lab_sub, dom, ts=(300, 400, 500, 550, 600),
                      heldout_subs=None, seed=0):
    """Unified mode-space readout (exact extract_modes + verify_2way_for_subset) measuring BOTH Basic & Sub."""
    Z_t = torch.from_numpy(Z_all_np).to(dev, dtype=torch.float32)[:, :, None, None]
    modes_all, _ = extract_modes(eps_wrap, Z_t, list(ts), n_iters=140, seed=5000 + seed * 37)
    m_dom = (lab_basic == dom)
    out_bas, out_sub, out_ho = {}, {}, {}
    for ti, tr in enumerate(ts):
        M = modes_all[ti]
        # Basic verification over ALL 16 basic categories, evaluated on target domain items (matching run_track1_expertise_v2!)
        out_bas[str(tr)] = float(verify_2way_for_subset(M, lab_basic, m_dom))
        # Subordinate verification within target domain
        out_sub[str(tr)] = float(verify_2way_for_subset(M[m_dom], lab_sub[m_dom], np.ones(m_dom.sum(), dtype=bool)))
        if heldout_subs is not None:
            m_ho = np.isin(lab_sub, heldout_subs)
            out_ho[str(tr)] = float(verify_2way_for_subset(M[m_ho], lab_sub[m_ho], np.ones(m_ho.sum(), dtype=bool)))
    return {"basic_all16": out_bas, "sub_dom": out_sub, "sub_heldout": out_ho}


def train_cond_expertise(base_mlp, ac, Z_pool, y_pool, n_classes, steps=200, batch=48,
                         lr=3e-4, wd=1e-3, beta_post=0.25, seed=0):
    ad = SharedConditionalAdapter(base_mlp, n_classes=n_classes, rank=8).to(dev).train()
    opt = torch.optim.Adam([
        {"params": [ad.cond_emb], "lr": lr * 3.0},
        {"params": list(ad.loras.parameters()), "lr": lr},
    ])
    Z_tr = torch.from_numpy(Z_pool).to(dev, dtype=torch.float32)
    y_tr = torch.from_numpy(y_pool).to(dev, dtype=torch.long)
    g = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(Z_tr), (batch,), device=dev, generator=g)
        z0 = Z_tr[idx]
        yb = y_tr[idx]
        t = torch.randint(50, 900, (batch,), device=dev, generator=g)
        ab = ac[t].unsqueeze(1)
        inv_v = 1.0 / (1.0 - ab)
        eps = torch.randn(z0.shape, device=dev, generator=g)
        zt = ab.sqrt() * z0 + (1.0 - ab).sqrt() * eps
        with torch.autocast("cuda", dtype=AMP_DTYPE):
            z0h_c = ad(base_mlp, zt, t, yb)
            loss_c = (((z0h_c - z0) ** 2) * inv_v).mean()
            z0h_n = ad(base_mlp, zt, t, ad.null_idx)
            loss_n = (((z0h_n - z0) ** 2) * inv_v).mean()
            loss = loss_c + 0.5 * loss_n + wd * ad.l2_norm_sq()
            if beta_post > 0 and n_classes > 1:
                # Error-driven Bayes posterior on a sub-batch of 8 items for speed
                sub_b = min(8, batch)
                zt_s, t_s, z0_s, y_s, iv_s = zt[:sub_b], t[:sub_b], z0[:sub_b], yb[:sub_b], inv_v[:sub_b]
                sc = []
                for ci in range(n_classes):
                    z0h_i = ad(base_mlp, zt_s, t_s, ci)
                    sc.append(-0.5 * (((z0h_i - z0_s) ** 2).sum(1) * iv_s.squeeze(1)))
                logits = torch.stack(sc, dim=1)
                loss = loss + beta_post * nn.functional.cross_entropy(logits, y_s)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    ad.eval()
    return ad


@torch.no_grad()
def score_cond_lik(base_mlp, ad, ac, Z_t, n_classes, ts_eval, n_eps=8, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    ts = torch.tensor(ts_eval, dtype=torch.long, device=dev)
    ab = ac[ts].view(1, len(ts), 1)
    ws = 0.5 / (1.0 - ac[ts]) / len(ts)
    B, S = Z_t.shape[0], len(ts)
    scores = torch.zeros(n_classes, B, device=dev)
    for _ in range(n_eps):
        eps = torch.randn((B, S, Z_t.shape[1]), device=dev, generator=g)
        zt = ab.sqrt() * Z_t.unsqueeze(1) + (1.0 - ab).sqrt() * eps
        flat_zt = zt.reshape(B * S, -1)
        flat_t = ts.unsqueeze(0).expand(B, S).reshape(-1)
        flat_z = Z_t.unsqueeze(1).expand(B, S, -1).reshape(B * S, -1)
        for ci in range(n_classes):
            z0h = ad(base_mlp, flat_zt, flat_t, ci).float()
            mse = ((z0h - flat_z) ** 2).sum(1).view(B, S)
            scores[ci] += -(mse * ws.unsqueeze(0)).sum(1)
    return (scores / n_eps).T.cpu().numpy()


def verify_2way_from_scores(S_mat: np.ndarray, y: np.ndarray) -> float:
    C = S_mat.shape[1]
    accs = []
    for i in range(len(y)):
        yi = int(y[i])
        so = S_mat[i, yi]
        foils = [S_mat[i, c] for c in range(C) if c != yi]
        accs.append(float(np.mean([1.0 if so > sf else (0.5 if so == sf else 0.0) for sf in foils])))
    return float(np.mean(accs))


def run_tanaka2005_expertise(base_mlp, ac, Z_val, lab_sub, lab_basic, classes):
    print("\n=== Part 2: Proper Tanaka et al. (2005) Expertise Audit (Unified Readout + Held-Out Transfer + Baselines) ===", flush=True)
    ep = dict(np.load(os.path.join(ROOT, "results", "rcg_exp_v2_disjoint5_pools.npz")))
    ts = (300, 400, 500, 550, 600)
    t_full = (100, 200, 300, 400, 500, 600, 700, 800)

    out = {}
    for dom in ("dog", "bird"):
        dom_cls = [c["name"] for c in classes if c["basic"] == dom]
        n_cls = len(dom_cls)
        m_dom = (lab_basic == dom)
        Z_dom_np = Z_val[m_dom]
        Z_dom_t = torch.from_numpy(Z_dom_np).to(dev, dtype=torch.float32)
        y_dom = np.array([dom_cls.index(str(s)) for s in lab_sub[m_dom]])

        # Novice (same unified readout!)
        nov_modes = eval_mode_readout(_wrap_null_eps(base_mlp, None, ac), Z_val, lab_basic, lab_sub, dom,
                                      ts=ts, heldout_subs=dom_cls[4:], seed=100)

        bas_modes_list, sub_modes_list, ho_bas_list, ho_sub_list = [], [], [], []
        sub_lik_by_t = {str(t): [] for t in ts}
        sub_lik_full = []
        proto_2way, gcm_2way, mlp_2way = [], [], []

        for sd in range(5):
            Z_pool = ep[f"{dom}_{sd}"].astype(np.float32)
            chunk = len(Z_pool) // n_cls
            y_pool = np.repeat(np.arange(n_cls), chunk)

            # Arm 1: Basic-Level Training (1 basic label over all 1,500 photos)
            ad_bas = train_cond_expertise(base_mlp, ac, Z_pool, np.zeros_like(y_pool), n_classes=1,
                                          steps=200, batch=48, beta_post=0.0, seed=7100 + sd)
            bas_modes_list.append(eval_mode_readout(_wrap_null_eps(base_mlp, ad_bas, ac), Z_val, lab_basic, lab_sub, dom,
                                                    ts=ts, seed=100 + sd))
            del ad_bas; torch.cuda.empty_cache()

            # Arm 2: Subordinate-Level Training (6 breed/species labels on same 1,500 photos)
            ad_sub = train_cond_expertise(base_mlp, ac, Z_pool, y_pool, n_classes=n_cls,
                                          steps=200, batch=48, beta_post=0.25, seed=7200 + sd)
            sub_modes_list.append(eval_mode_readout(_wrap_null_eps(base_mlp, ad_sub, ac), Z_val, lab_basic, lab_sub, dom,
                                                    ts=ts, seed=100 + sd))
            # Also evaluate conditional likelihood across ALL t (fp32!)
            for tr in ts:
                S_t = score_cond_lik(base_mlp, ad_sub, ac, Z_dom_t, n_cls, [tr], n_eps=8, seed=8000 + sd * 31 + tr)
                sub_lik_by_t[str(tr)].append(verify_2way_from_scores(S_t, y_dom))
            S_f = score_cond_lik(base_mlp, ad_sub, ac, Z_dom_t, n_cls, t_full, n_eps=8, seed=8500 + sd)
            sub_lik_full.append(verify_2way_from_scores(S_f, y_dom))
            del ad_sub; torch.cuda.empty_cache()

            # Arm 3: Tanaka-2005 Transfer to 2 HELD-OUT UNTRAINED breeds/species (train on first 4 breeds!)
            Z_p4, y_p4 = Z_pool[:4 * chunk], y_pool[:4 * chunk]
            ho_names = dom_cls[4:]
            ad_ho_bas = train_cond_expertise(base_mlp, ac, Z_p4, np.zeros_like(y_p4), n_classes=1,
                                             steps=200, batch=48, beta_post=0.0, seed=7300 + sd)
            ho_bas_list.append(eval_mode_readout(_wrap_null_eps(base_mlp, ad_ho_bas, ac), Z_val, lab_basic, lab_sub, dom,
                                                 ts=ts, heldout_subs=ho_names, seed=100 + sd))
            del ad_ho_bas; torch.cuda.empty_cache()

            ad_ho_sub = train_cond_expertise(base_mlp, ac, Z_p4, y_p4, n_classes=4,
                                             steps=200, batch=48, beta_post=0.25, seed=7400 + sd)
            ho_sub_list.append(eval_mode_readout(_wrap_null_eps(base_mlp, ad_ho_sub, ac), Z_val, lab_basic, lab_sub, dom,
                                                 ts=ts, heldout_subs=ho_names, seed=100 + sd))
            del ad_ho_sub; torch.cuda.empty_cache()

            # Non-diffusion Subordinate-Labeled Baselines (Prototype, GCM c=16, Linear/MLP)
            mus = np.stack([Z_pool[y_pool == ci].mean(0) for ci in range(n_cls)])
            S_proto = -np.sqrt(np.maximum(sqdist_fast(Z_dom_np, mus), 0.0) / 256.0)
            proto_2way.append(verify_2way_from_scores(S_proto, y_dom))

            d_all = np.sqrt(np.maximum(sqdist_fast(Z_dom_np, Z_pool), 0.0) / 256.0)
            sim = np.exp(-16.0 * d_all)
            S_gcm = np.stack([sim[:, y_pool == ci].sum(1) for ci in range(n_cls)], axis=1)
            gcm_2way.append(verify_2way_from_scores(S_gcm, y_dom))

            clf = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, n_cls)).to(dev)
            copt = torch.optim.Adam(clf.parameters(), lr=1e-3)
            Zt_p = torch.from_numpy(Z_pool).to(dev)
            yt_p = torch.from_numpy(y_pool).to(dev)
            for _ in range(100):
                loss_m = nn.functional.cross_entropy(clf(Zt_p), yt_p)
                copt.zero_grad(); loss_m.backward(); copt.step()
            with torch.no_grad():
                S_mlp = clf(Z_dom_t).cpu().numpy()
            mlp_2way.append(verify_2way_from_scores(S_mlp, y_dom))

        def _agg(lst, key):
            return {str(t): round(float(np.mean([x[key][str(t)] for x in lst])), 4) for t in ts}

        dom_res = {
            "novice_mode": nov_modes,
            "basic_trained_mode": {"basic_all16": _agg(bas_modes_list, "basic_all16"), "sub_dom": _agg(bas_modes_list, "sub_dom")},
            "sub_trained_mode": {"basic_all16": _agg(sub_modes_list, "basic_all16"), "sub_dom": _agg(sub_modes_list, "sub_dom")},
            "transfer_heldout2_basic_trained": _agg(ho_bas_list, "sub_heldout"),
            "transfer_heldout2_sub_trained": _agg(ho_sub_list, "sub_heldout"),
            "sub_cond_lik_by_t": {str(t): round(float(np.mean(sub_lik_by_t[str(t)])), 4) for t in ts},
            "sub_cond_lik_full": round(float(np.mean(sub_lik_full)), 4),
            "baselines_sub_labeled_2way": {
                "proto": round(float(np.mean(proto_2way)), 4),
                "gcm_c16": round(float(np.mean(gcm_2way)), 4),
                "mlp": round(float(np.mean(mlp_2way)), 4),
            },
        }
        out[dom] = dom_res
        print(f"  [{dom.upper()}] Novice mode sub: {nov_modes['sub_dom']} | bas: {nov_modes['basic_all16']}", flush=True)
        print(f"  [{dom.upper()}] Basic-Tr mode sub: {dom_res['basic_trained_mode']['sub_dom']} | bas: {dom_res['basic_trained_mode']['basic_all16']}", flush=True)
        print(f"  [{dom.upper()}] Sub-Tr mode sub:   {dom_res['sub_trained_mode']['sub_dom']} | bas: {dom_res['sub_trained_mode']['basic_all16']}", flush=True)
        print(f"  [{dom.upper()}] Held-out 2 breeds transfer: Novice={nov_modes['sub_heldout']} | BasTr={dom_res['transfer_heldout2_basic_trained']} | SubTr={dom_res['transfer_heldout2_sub_trained']}", flush=True)
        print(f"  [{dom.upper()}] Sub-Cond Lik ALL t: {dom_res['sub_cond_lik_by_t']} | full={dom_res['sub_cond_lik_full']} | Baselines={dom_res['baselines_sub_labeled_2way']}", flush=True)
    return out


def main():
    t0 = time.time()
    rdm_eps, enc = load_rcg(dev, verbose=True)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    classes = json.load(open(os.path.join(TAXO, "classes.json")))
    zf = np.load(os.path.join(ROOT, "results", "zw_basic_rcg_fine.npz"), allow_pickle=True)
    Z_val = np.load(os.path.join(ROOT, "results", "rcg_taxo52_val_z.npy")).astype(np.float32)
    lab_sub, lab_basic, lab_sup = zf["labels_sub"], zf["labels_basic"], zf["labels_sup"]

    Z_tr50k = get_or_build_in1k_50k(enc, n_per_cls=50, seed=42)
    del enc; torch.cuda.empty_cache()

    out = {}
    out["trainfit_controls"] = run_trainfit_controls(Z_tr50k, Z_val, lab_sub, lab_basic, lab_sup)
    out["tanaka2005_expertise"] = run_tanaka2005_expertise(rdm_eps.mlp, ac, Z_val, lab_sub, lab_basic, classes)

    out_p = os.path.join(ROOT, "results", "pilot_r5_track1.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nTRACK 1 PILOT DONE in {time.time() - t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
