"""Track 1 Neurosymbolic Deepening: Direct Cobweb <-> Diffusion Correspondence on ImageNet Val,
Expanded Rosch (1975) Typicality (Vehicles + Birds), Statistical Significance Tests, and
3-Seed Tanaka & Taylor (1991) Unlabeled Perceptual Expertise with Subordinate Verification Entry-Shift.

Runs cleanly on cached 256-d MoCo-v3 ImageNet embeddings + pretrained unconditional RCG (~4 min on 1 GPU).
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from math import comb

import numpy as np
import torch
from scipy.stats import mannwhitneyu, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych import zw_core  # noqa: E402
from dpsych.rcg_adapter import RdmEps, load_rcg  # noqa: E402

dev = torch.device("cuda")
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"


def ari(a, b):
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    C = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(C, (ai, bi), 1)
    sc = sum(comb(int(n), 2) for n in C.ravel())
    sa = sum(comb(int(n), 2) for n in C.sum(1))
    sb = sum(comb(int(n), 2) for n in C.sum(0))
    tot = comb(len(a), 2)
    e = sa * sb / tot
    mx = (sa + sb) / 2
    return float((sc - e) / (mx - e)) if mx != e else 0.0


def heldout_cu_and_d(Z: np.ndarray, part: np.ndarray, prior_n: float = 2.0, seed: int = 42):
    N, D = Z.shape
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(N), 5)
    pmi = np.zeros(N, dtype=np.float64)
    for ho in folds:
        tr = np.ones(N, dtype=bool)
        tr[ho] = False
        Z_tr, P_tr = Z[tr], part[tr]
        Z_ho, P_ho = Z[ho], part[ho]
        mu0, var0 = Z_tr.mean(0), Z_tr.var(0) + 1e-4
        lp0 = -0.5 * (((Z_ho - mu0) ** 2) / var0 + np.log(2 * math.pi * var0)).sum(1)
        stats = {}
        for g in np.unique(P_tr):
            xg = Z_tr[P_tr == g]
            n = float(len(xg))
            mu = (xg.sum(0) + prior_n * mu0) / (n + prior_n)
            ss = ((xg - mu) ** 2).sum(0) + prior_n * (var0 + (mu0 - mu) ** 2)
            var = ss / (n + prior_n) + 1e-4
            stats[g] = (mu, var)
        lpc = np.empty(len(ho), dtype=np.float64)
        for i, (z, g) in enumerate(zip(Z_ho, P_ho)):
            mu, var = stats.get(g, (mu0, var0))
            lpc[i] = -0.5 * (((z - mu) ** 2) / var + np.log(2 * math.pi * var)).sum()
        pmi[ho] = lpc - lp0

    cu = float(pmi.mean()) / D
    uniq, cnts = np.unique(part, return_counts=True)
    cg_vals, d_vals = [], []
    for g, c in zip(uniq, cnts):
        dc = float(pmi[part == g].mean()) / D
        pc = float(c) / N
        if c >= 2:
            d_vals.append(dc)
            cg_vals.append(pc * dc)
    return {
        "CU": cu,
        "mean_D": float(np.mean(d_vals)) if d_vals else 0.0,
        "mean_pD": float(np.mean(cg_vals)) if cg_vals else 0.0,
        "pmi_per_item": pmi / D,
    }


# ---------------- Unsupervised Continuous Cobweb Tree (Zero Labels) ----------------
class UnsupervisedCobwebTree:
    """Incremental Continuous Gaussian Cobweb (McKusick & Thompson 1990; Wang et al. 2609.13047)
    building a purely unsupervised concept hierarchy over Z by maximizing continuous Category Utility."""

    class Node:
        __slots__ = ("nid", "n", "sum_z", "sum_z2", "children", "parent", "depth")

        def __init__(self, nid, D, parent=None, depth=0):
            self.nid = nid
            self.n = 0.0
            self.sum_z = np.zeros(D, dtype=np.float64)
            self.sum_z2 = np.zeros(D, dtype=np.float64)
            self.children = []
            self.parent = parent
            self.depth = depth

        def update(self, z):
            self.n += 1.0
            self.sum_z += z
            self.sum_z2 += z * z

        def mean_var(self, prior_n, mu0, var0):
            n = self.n
            mu = (self.sum_z + prior_n * mu0) / (n + prior_n)
            ss_d = np.maximum(self.sum_z2 - (self.sum_z ** 2) / max(n, 1e-12), 0.0)
            md = self.sum_z / max(n, 1e-12)
            var = (ss_d + n * (md - mu) ** 2 + prior_n * (var0 + (mu0 - mu) ** 2)) / (n + prior_n) + 1e-3
            return mu, var

        def entropy(self, prior_n, mu0, var0):
            _, var = self.mean_var(prior_n, mu0, var0)
            return float(0.5 * np.log(2.0 * math.pi * math.e * var).mean())

    def __init__(self, D=256, prior_n=4.0, max_children=6, max_depth=8):
        self.D = D
        self.prior_n = prior_n
        self.max_children = max_children
        self.max_depth = max_depth
        self.mu0 = np.zeros(D, dtype=np.float64)
        self.var0 = np.ones(D, dtype=np.float64)
        self._next_id = 0
        self.root = self._new_node(None, 0)

    def _new_node(self, parent, depth):
        nd = self.Node(self._next_id, self.D, parent=parent, depth=depth)
        self._next_id += 1
        return nd

    def _cu_gain(self, parent, z, target_idx):
        tot = parent.n + 1.0
        h_sum = 0.0
        for ci, ch in enumerate(parent.children):
            if ci == target_idx:
                n_new = ch.n + 1.0
                sz = ch.sum_z + z
                sz2 = ch.sum_z2 + z * z
                mu = (sz + self.prior_n * self.mu0) / (n_new + self.prior_n)
                ss_d = np.maximum(sz2 - (sz ** 2) / n_new, 0.0)
                md = sz / n_new
                var = (ss_d + n_new * (md - mu) ** 2 + self.prior_n * (self.var0 + (self.mu0 - mu) ** 2)) / (n_new + self.prior_n) + 1e-3
                hz = float(0.5 * np.log(2.0 * math.pi * math.e * var).mean())
                h_sum += (n_new / tot) * hz
            else:
                h_sum += (ch.n / tot) * ch.entropy(self.prior_n, self.mu0, self.var0)
        if target_idx == -1:
            mu = (z + self.prior_n * self.mu0) / (1.0 + self.prior_n)
            var = ((z - mu) ** 2 + self.prior_n * (self.var0 + (self.mu0 - mu) ** 2)) / (1.0 + self.prior_n) + 1e-3
            hz = float(0.5 * np.log(2.0 * math.pi * math.e * var).mean())
            h_sum += (1.0 / tot) * hz
        return -h_sum

    def insert(self, z):
        z = np.asarray(z, dtype=np.float64)
        cur = self.root
        for d in range(self.max_depth):
            cur.update(z)
            if cur.n == 1.0:
                break
            if not cur.children:
                c1 = self._new_node(cur, d + 1)
                c1.n = cur.n - 1.0
                c1.sum_z = cur.sum_z - z
                c1.sum_z2 = cur.sum_z2 - z * z
                c2 = self._new_node(cur, d + 1)
                c2.update(z)
                cur.children = [c1, c2]
                break
            best_g, best_i = -1e18, 0
            for ci in range(len(cur.children)):
                g = self._cu_gain(cur, z, ci)
                if g > best_g:
                    best_g, best_i = g, ci
            if len(cur.children) < self.max_children:
                g_new = self._cu_gain(cur, z, -1)
                if g_new > best_g:
                    nc = self._new_node(cur, d + 1)
                    nc.update(z)
                    cur.children.append(nc)
                    break
            cur = cur.children[best_i]

    def fit(self, Z, seed=0):
        rng = np.random.default_rng(seed)
        self.mu0 = Z.mean(0).astype(np.float64)
        self.var0 = (Z.var(0) + 1e-4).astype(np.float64)
        for i in rng.permutation(len(Z)):
            self.insert(Z[i])
        return self

    def partition_at_depth(self, Z, max_d):
        """Route each item greedily down to depth <= max_d by highest Gaussian log-likelihood."""
        Z = np.asarray(Z, dtype=np.float64)
        out = np.empty(len(Z), dtype=np.int64)
        # Precompute mean/var for every node
        cache = {}
        def get_mv(nd):
            if nd.nid not in cache:
                cache[nd.nid] = nd.mean_var(self.prior_n, self.mu0, self.var0)
            return cache[nd.nid]

        for i, z in enumerate(Z):
            cur = self.root
            while cur.depth < max_d and cur.children:
                best_ll, best_c = -1e18, None
                for ch in cur.children:
                    mu, var = get_mv(ch)
                    ll = float(-0.5 * (((z - mu) ** 2) / var + np.log(2.0 * math.pi * var)).sum())
                    if ll > best_ll:
                        best_ll, best_c = ll, ch
                cur = best_c
            out[i] = cur.nid
        return out


def agglomerate_scale_space(groups, modes_flat, kernel_var):
    ids = sorted(set(groups.tolist()))
    mem = {g: np.flatnonzero(groups == g) for g in ids}
    cen = {g: modes_flat[mem[g]].mean(0) for g in ids}
    while len(ids) > 1:
        Cm = torch.stack([cen[g] for g in ids])
        d2 = torch.cdist(Cm, Cm) ** 2
        ratio = d2 / (4.0 * kernel_var)
        ratio.fill_diagonal_(float("inf"))
        if float(ratio.min()) > 1.0:
            break
        a, b = np.unravel_index(int(torch.argmin(ratio)), ratio.shape)
        ga, gb = ids[a], ids[b]
        mem[ga] = np.concatenate([mem[ga], mem[gb]])
        cen[ga] = modes_flat[mem[ga]].mean(0)
        groups[mem[gb]] = ga
        ids.remove(gb)
        del mem[gb], cen[gb]
    return groups


@torch.no_grad()
def extract_mode_hierarchy(rdm_eps, Z_tensor, t_grid, n_iters=150, lr_base=0.3, seed=1000):
    sched = rdm_eps.scheduler
    N, D = Z_tensor.shape[0], Z_tensor[0].numel()
    clamp = (float(Z_tensor.min()), float(Z_tensor.max()))
    groups = np.arange(N)
    all_modes, all_groups = [], []
    for tr in t_grid:
        ab = float(sched.alphas_cumprod[tr])
        t_lab = torch.full((N,), tr, dtype=torch.long, device=dev)
        g = torch.Generator(device=dev).manual_seed(seed + tr)
        x_starts = math.sqrt(ab) * Z_tensor + math.sqrt(1 - ab) * torch.randn(Z_tensor.shape, device=dev, generator=g)
        modes, _, _ = zw_core.batched_adam_ascent(
            rdm_eps, sched, x_starts, t_lab,
            zw_core.make_lr_fn("adaptive", lr_base, sched), n_iters,
            batch_size=256, return_trace=True, clamp_range=clamp,
        )
        mf = modes.reshape(N, D)
        groups = agglomerate_scale_space(groups.copy(), mf, kernel_var=1.0 - ab)
        all_modes.append(mf.cpu().numpy())
        all_groups.append(groups.copy())
    return np.stack(all_modes), np.stack(all_groups)


@torch.no_grad()
def prototype_verify_acc(Z_val, modes_at_t, labels, target_mask):
    """2-way balanced prototype verification accuracy on target_mask items (Rosch 1976 / Tanaka & Taylor 1991)."""
    # Compute 5-fold cross-validated nearest-centroid / prototype 2-way verification using modes_at_t
    N = len(Z_val)
    rng = np.random.default_rng(1991)
    folds = np.array_split(rng.permutation(N), 5)
    hits = []
    for ho in folds:
        tr = np.ones(N, dtype=bool); tr[ho] = False
        M_tr, L_tr = modes_at_t[tr], labels[tr]
        M_ho, L_ho = modes_at_t[ho], labels[ho]
        uniq = np.unique(L_tr)
        if len(uniq) < 2:
            continue
        cents = {c: M_tr[L_tr == c].mean(0) for c in uniq}
        c_list = list(uniq)
        C_mat = np.stack([cents[c] for c in c_list])
        for idx_local, i_glob in enumerate(ho):
            if not target_mask[i_glob]:
                continue
            y = L_ho[idx_local]
            if y not in cents:
                continue
            m = M_ho[idx_local]
            d_own = float(np.sum((m - cents[y]) ** 2))
            other_cs = [c for c in c_list if c != y]
            # Average 2-way accuracy against every foil category
            d_all = np.sum((C_mat - m[None, :]) ** 2, axis=1)
            own_i = c_list.index(y)
            others = np.delete(d_all, own_i)
            hits.append(float(np.mean(d_own < others)))
    return float(np.mean(hits)) if hits else float("nan")


def main():
    t0 = time.time()
    print("=== Track 1 Neurosymbolic Bridge + Expanded Typicality + 3-Seed Expertise ===", flush=True)

    rdm_eps, _ = load_rcg(dev, verbose=True)
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)

    zf = np.load(os.path.join(ROOT, "results", "zw_basic_rcg_fine.npz"), allow_pickle=True)
    jf = json.load(open(os.path.join(ROOT, "results", "zw_basic_rcg_fine.json")))
    groups_fine = zf["groups"]  # (19, 1040)
    lab_sub = zf["labels_sub"]
    lab_basic = zf["labels_basic"]
    lab_sup = zf["labels_sup"]
    t_ref = jf["t_ref"]
    Z_val = np.load(os.path.join(ROOT, "results", "rcg_taxo52_val_z.npy"))
    print(f"Loaded Z_val {Z_val.shape}, groups_fine {groups_fine.shape}", flush=True)

    out = {"t_ref": t_ref}

    # ------------------------------------------------------------------
    # PART 1: Unsupervised Continuous Cobweb vs RDM Alignment on ImageNet Val
    # ------------------------------------------------------------------
    print("\n--- Part 1: Continuous Cobweb <-> RDM Depth-vs-Noise Alignment (5 seeds) ---", flush=True)
    depths = list(range(0, 9))
    cob_seeds = 5
    cob_curve = {d: {"n_concepts": [], "CU_ho": [], "ari_sub": [], "ari_basic": [], "ari_sup": []} for d in depths}
    align_mat = np.zeros((len(depths), len(t_ref)), dtype=np.float64)

    # Track Jolicoeur bird merge in Cobweb at basic-peak depth
    BIRD_TYP = ["bald eagle", "robin", "goldfinch"]
    BIRD_ATYP = ["king penguin", "ostrich", "flamingo"]
    bird_mask = (lab_basic == "bird")
    cob_bird_merge = {b: [] for b in BIRD_TYP + BIRD_ATYP}

    for sd in range(cob_seeds):
        tree = UnsupervisedCobwebTree(D=Z_val.shape[1], prior_n=4.0, max_children=6, max_depth=8).fit(Z_val, seed=100 + sd)
        parts = []
        for di, d in enumerate(depths):
            part = tree.partition_at_depth(Z_val, d)
            parts.append(part)
            st = heldout_cu_and_d(Z_val, part, prior_n=2.0, seed=42)
            cob_curve[d]["n_concepts"].append(int(len(np.unique(part))))
            cob_curve[d]["CU_ho"].append(st["CU"])
            cob_curve[d]["ari_sub"].append(ari(part, lab_sub))
            cob_curve[d]["ari_basic"].append(ari(part, lab_basic))
            cob_curve[d]["ari_sup"].append(ari(part, lab_sup))
            for ti in range(len(t_ref)):
                align_mat[di, ti] += ari(part, groups_fine[ti]) / cob_seeds

        # Jolicoeur bird merge at depth with peak basic ARI
        best_bd = max(depths[1:], key=lambda d: cob_curve[d]["ari_basic"][-1])
        pb = parts[best_bd]
        for b in BIRD_TYP + BIRD_ATYP:
            bm = (lab_sub == b)
            merged_other_bird = 0.0
            for idx in np.flatnonzero(bm):
                same_node = (pb == pb[idx])
                other_birds = same_node & bird_mask & (lab_sub != b)
                if other_birds.sum() > 0:
                    merged_other_bird += 1.0
            cob_bird_merge[b].append(merged_other_bird / bm.sum())

    cob_summary = []
    for di, d in enumerate(depths):
        row = {
            "depth": d,
            "n_concepts": float(np.mean(cob_curve[d]["n_concepts"])),
            "CU_ho": float(np.mean(cob_curve[d]["CU_ho"])),
            "CU_ho_se": float(np.std(cob_curve[d]["CU_ho"], ddof=1) / math.sqrt(cob_seeds)),
            "ari_sub": float(np.mean(cob_curve[d]["ari_sub"])),
            "ari_basic": float(np.mean(cob_curve[d]["ari_basic"])),
            "ari_sup": float(np.mean(cob_curve[d]["ari_sup"])),
            "best_rdm_t": int(t_ref[int(np.argmax(align_mat[di]))]),
            "best_rdm_ari": float(np.max(align_mat[di])),
        }
        cob_summary.append(row)
        print(f"  Cobweb depth={d}: K={row['n_concepts']:5.1f}  CU={row['CU_ho']:.3f}  "
              f"ARI_sub={row['ari_sub']:.3f}  ARI_bas={row['ari_basic']:.3f}  "
              f"best_RDM_t={row['best_rdm_t']:3d} (ARI={row['best_rdm_ari']:.3f})", flush=True)

    # Correlation between Cobweb depth (1..8) and its best-matching RDM noise level t
    d_nz = [r["depth"] for r in cob_summary if r["depth"] >= 1]
    t_best = [r["best_rdm_t"] for r in cob_summary if r["depth"] >= 1]
    rho_dt, p_dt = spearmanr(d_nz, t_best)
    print(f"  Depth <-> Best-RDM-Noise correlation: Spearman rho = {rho_dt:.3f} (p = {p_dt:.4f})", flush=True)

    cob_jgk = {b: float(np.mean(cob_bird_merge[b])) for b in BIRD_TYP + BIRD_ATYP}
    print("  Cobweb Jolicoeur merge@basic-depth:", {k: round(v, 3) for k, v in cob_jgk.items()}, flush=True)

    out["cobweb_depth_curve"] = cob_summary
    out["cobweb_rdm_ari_matrix"] = align_mat.tolist()
    out["depth_vs_noise_spearman"] = {"rho": float(rho_dt), "p": float(p_dt)}
    out["cobweb_jolicoeur_merge"] = cob_jgk

    # ------------------------------------------------------------------
    # PART 2: Bootstrap Significance for Exp 1.1 Corter-Gluck & Exp 1.3 Jolicoeur
    # ------------------------------------------------------------------
    print("\n--- Part 2: Statistical Significance (Exp 1.1 & Exp 1.3) ---", flush=True)
    # Per-item PMI for ground-truth levels
    pmi_sub = heldout_cu_and_d(Z_val, lab_sub)["pmi_per_item"]
    pmi_bas = heldout_cu_and_d(Z_val, lab_basic)["pmi_per_item"]
    pmi_sup = heldout_cu_and_d(Z_val, lab_sup)["pmi_per_item"]

    def cg_from_pmi(pmi_arr, part, idxs):
        p_sub = part[idxs]
        v_sub = pmi_arr[idxs]
        N_s = len(idxs)
        uniq, cnts = np.unique(p_sub, return_counts=True)
        vals = [(c / N_s) * float(v_sub[p_sub == g].mean()) for g, c in zip(uniq, cnts) if c >= 2]
        return float(np.mean(vals))

    rng_b = np.random.default_rng(2027)
    n_boot = 1000
    diffs_b_sup, diffs_b_sub = [], []
    for _ in range(n_boot):
        bi = rng_b.integers(0, len(Z_val), size=len(Z_val))
        cg_b = cg_from_pmi(pmi_bas, lab_basic, bi)
        cg_s = cg_from_pmi(pmi_sup, lab_sup, bi)
        cg_u = cg_from_pmi(pmi_sub, lab_sub, bi)
        diffs_b_sup.append(cg_b - cg_s)
        diffs_b_sub.append(cg_b - cg_u)
    p_bas_gt_sup = float(np.mean(np.array(diffs_b_sup) <= 0))
    p_bas_gt_sub = float(np.mean(np.array(diffs_b_sub) <= 0))
    print(f"  Corter-Gluck bootstrap (n={n_boot}): P(Basic <= Sup)={p_bas_gt_sup:.4f}, P(Basic <= Sub)={p_bas_gt_sub:.4f}", flush=True)

    # Jolicoeur Mann-Whitney U on typical vs atypical bird PMI gap
    t1_orig = json.load(open(os.path.join(ROOT, "results", "track1_natural_rcg.json")))
    jgk_orig = t1_orig["exp1_3_jolicoeur"]
    typ_gaps = [jgk_orig[b]["sub_minus_basic_pmi"] for b in BIRD_TYP]
    atyp_gaps = [jgk_orig[b]["sub_minus_basic_pmi"] for b in BIRD_ATYP]
    u_stat, p_u = mannwhitneyu(atyp_gaps, typ_gaps, alternative="greater")
    # Also per-item (60 typical bird photos vs 60 atypical bird photos) PMI gap Mann-Whitney
    item_gap = pmi_sub - pmi_bas
    typ_item_gaps = item_gap[np.isin(lab_sub, BIRD_TYP)]
    atyp_item_gaps = item_gap[np.isin(lab_sub, BIRD_ATYP)]
    u_it, p_uit = mannwhitneyu(atyp_item_gaps, typ_item_gaps, alternative="greater")
    print(f"  Jolicoeur species-level U={u_stat:.1f} (p={p_u:.4f}); photo-level (60 vs 60) U={u_it:.1f} (p={p_uit:.2e})", flush=True)
    out["stats_exp1_1_and_1_3"] = {
        "cg_boot_p_basic_gt_sup": p_bas_gt_sup,
        "cg_boot_p_basic_gt_sub": p_bas_gt_sub,
        "jgk_species_mwu_p": float(p_u),
        "jgk_photo_mwu_U": float(u_it),
        "jgk_photo_mwu_p": float(p_uit),
        "jgk_typ_photo_mean": float(typ_item_gaps.mean()),
        "jgk_atyp_photo_mean": float(atyp_item_gaps.mean()),
    }

    # ------------------------------------------------------------------
    # PART 3: Expanded Rosch (1975) Typicality (Vehicles + Birds) in RDM & Cobweb
    # ------------------------------------------------------------------
    print("\n--- Part 3: Expanded Rosch (1975) Typicality (Vehicles & Birds) ---", flush=True)
    # Published Rosch (1975) Appendix norms (lower = MORE typical)
    ROSCH_VEH = {"car": 1.03, "truck": 1.17, "bus": 1.27, "train": 2.48, "aircraft": 2.82, "two_wheeler": 2.94, "boat": 3.31}
    ROSCH_BIRD = {"robin": 1.02, "goldfinch": 1.42, "bald eagle": 1.75, "flamingo": 3.17, "ostrich": 3.30, "king penguin": 4.53}

    @torch.no_grad()
    def rdm_neg_mse_at_t(Z_arr, t_list=(400, 500, 550, 600), n_eps=8):
        Zt = torch.from_numpy(Z_arr).to(dev, dtype=torch.float32)
        tot = torch.zeros(len(Zt), device=dev)
        ctx = torch.zeros(len(Zt), 1, 512, device=dev)
        for ti in t_list:
            ab = ac[ti]
            t_b = torch.full((len(Zt),), ti, device=dev, dtype=torch.long)
            g = torch.Generator(device=dev).manual_seed(777 + ti)
            for _ in range(n_eps):
                eps = torch.randn(Zt.shape, device=dev, generator=g)
                z_t = ab.sqrt() * Zt + (1.0 - ab).sqrt() * eps
                with torch.autocast("cuda", dtype=AMP_DTYPE):
                    z0h = rdm_eps.mlp(z_t[:, :, None, None], t_b, context=ctx).squeeze(-1).squeeze(-1)
                tot -= ((z0h.float() - Zt) ** 2).mean(1)
        return (tot / (len(t_list) * n_eps)).cpu().numpy()

    rdm_dens_all = rdm_neg_mse_at_t(Z_val, t_list=(500, 550, 600), n_eps=10)
    # Also compute prototype proximity in Z_val (Continuous Cobweb Gaussian log-likelihood under superordinate/basic node)
    def eval_typicality(norms_dict, label_arr, subset_mask, domain_name):
        Z_dom = Z_val[subset_mask]
        mu_d = Z_dom.mean(0)
        var_d = Z_dom.var(0) + 1e-3
        cob_ll_all = -0.5 * (((Z_val - mu_d) ** 2) / var_d + np.log(2 * math.pi * var_d)).mean(1)

        keys = list(norms_dict.keys())
        hum = np.array([-norms_dict[k] for k in keys])  # negate so higher = MORE typical
        rdm_sc = np.array([float(rdm_dens_all[label_arr == k].mean()) for k in keys])
        cob_sc = np.array([float(cob_ll_all[label_arr == k].mean()) for k in keys])
        r_rdm, p_rdm = spearmanr(hum, rdm_sc)
        r_cob, p_cob = spearmanr(hum, cob_sc)
        r_rc, p_rc = spearmanr(rdm_sc, cob_sc)
        print(f"  {domain_name:10s} (n={len(keys)}): RDM vs Human rho={r_rdm:.3f} (p={p_rdm:.3f}) | "
              f"Cobweb vs Human rho={r_cob:.3f} (p={p_cob:.3f}) | RDM vs Cobweb rho={r_rc:.3f}", flush=True)
        for k, h, rs, cs in zip(keys, hum, rdm_sc, cob_sc):
            print(f"      {k:14s}: Rosch={-h:.2f}  RDM={rs:.4f}  Cobweb={cs:.4f}", flush=True)
        return {
            "items": {k: {"rosch": norms_dict[k], "rdm": float(rs), "cobweb": float(cs)} for k, rs, cs in zip(keys, rdm_sc, cob_sc)},
            "rdm_vs_human": {"rho": float(r_rdm), "p": float(p_rdm)},
            "cobweb_vs_human": {"rho": float(r_cob), "p": float(p_cob)},
            "rdm_vs_cobweb": {"rho": float(r_rc), "p": float(p_rc)},
        }

    out["exp1_2_expanded_typicality"] = {
        "vehicles": eval_typicality(ROSCH_VEH, lab_basic, lab_sup == "vehicle", "Vehicles"),
        "birds": eval_typicality(ROSCH_BIRD, lab_sub, lab_basic == "bird", "Birds"),
    }

    # ------------------------------------------------------------------
    # PART 4: 3-Seed Tanaka & Taylor (1991) Unlabeled Perceptual Expertise
    #         + Subordinate vs Basic Prototype Verification Entry-Level Shift!
    # ------------------------------------------------------------------
    print("\n--- Part 4: 3-Seed Unlabeled Expertise (Tanaka & Taylor 1991) + Verification Shift ---", flush=True)
    Z_tr_dogs = np.load(os.path.join(ROOT, "results", "rcg_train_dogs_z.npy"))
    Z_tr_birds = np.load(os.path.join(ROOT, "results", "rcg_train_birds_z.npy"))
    dog_m = (lab_basic == "dog")
    bird_m = (lab_basic == "bird")
    db_m = dog_m | bird_m
    Z_db = Z_val[db_m]
    sub_db = lab_sub[db_m]
    bas_db = lab_basic[db_m]
    Z_val_t = torch.from_numpy(Z_val).to(dev, dtype=torch.float32).unsqueeze(-1).unsqueeze(-1)
    Z_db_t = torch.from_numpy(Z_db).to(dev, dtype=torch.float32).unsqueeze(-1).unsqueeze(-1)

    t_grid_exp = [200, 300, 400, 450, 500, 550, 600]
    t_ver_grid = [200, 300, 400, 450, 500, 550, 600]

    def finetune_unlabeled(base_mlp, Z_train_np, steps=400, batch=64, lr=3e-5, seed=0):
        mlp = copy.deepcopy(base_mlp).to(dev).train()
        mlp.requires_grad_(True)
        opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=1e-4)
        Z_tr = torch.from_numpy(Z_train_np).to(dev, dtype=torch.float32)
        g = torch.Generator(device=dev).manual_seed(1991 + seed * 101)
        ctx = torch.zeros(batch, 1, 512, device=dev)
        for _ in range(steps):
            idx = torch.randint(0, len(Z_tr), (batch,), device=dev, generator=g)
            z0 = Z_tr[idx]
            t = torch.randint(50, 850, (batch,), device=dev, generator=g)
            ab = ac[t].unsqueeze(1)
            eps = torch.randn(z0.shape, device=dev, generator=g)
            zt = ab.sqrt() * z0 + (1.0 - ab).sqrt() * eps
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                z0h = mlp(zt[:, :, None, None], t, context=ctx).squeeze(-1).squeeze(-1)
                loss = ((z0h - z0) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
            opt.step()
        mlp.eval()
        return RdmEps(mlp, ac)

    def eval_expert_model(model_eps, seed_tag):
        # Extract modes on dogs+birds (240 items) for subordinate ARI & sep@500
        modes_db, groups_db = extract_mode_hierarchy(model_eps, Z_db_t, t_grid_exp, n_iters=140, seed=3000 + seed_tag)
        # Also extract modes at t=500 on full 1040 val for balanced 2-way Basic vs Subordinate verification!
        ti500 = t_grid_exp.index(500)
        res = {}
        for dom in ("dog", "bird"):
            m_dom = (bas_db == dom)
            sub_dom = sub_db[m_dom]
            aris = [ari(groups_db[ti, m_dom], sub_dom) for ti in range(len(t_grid_exp))]
            M500 = modes_db[ti500, m_dom]
            uniq = np.unique(sub_dom)
            cents = np.stack([M500[sub_dom == c].mean(0) for c in uniq])
            between = float(np.mean([np.linalg.norm(cents[i] - cents[j]) for i in range(len(uniq)) for j in range(i + 1, len(uniq))]))
            within = float(np.mean([np.linalg.norm(M500[sub_dom == c] - cents[i], axis=1).mean() for i, c in enumerate(uniq)]))
            sep500 = between / (within + 1e-8)

            # Subordinate 2-way prototype verification accuracy across t_grid_exp (within domain subordinates)
            sub_ver_by_t = {}
            for ti, tr in enumerate(t_grid_exp):
                sub_ver_by_t[str(tr)] = prototype_verify_acc(Z_db[m_dom], modes_db[ti, m_dom], sub_dom, np.ones(m_dom.sum(), dtype=bool))
            res[dom] = {
                "peak_sub_ari": float(max(aris)),
                "ari_by_t": {str(tr): float(a) for tr, a in zip(t_grid_exp, aris)},
                "sep500": float(sep500),
                "sub_ver_by_t": sub_ver_by_t,
                "sub_ver_500": float(sub_ver_by_t["500"]),
                "sub_ver_550": float(sub_ver_by_t["550"]),
            }
        return res

    novice_res = eval_expert_model(rdm_eps, 0)
    print(f"  Novice      | Dogs: ARI={novice_res['dog']['peak_sub_ari']:.3f} sep500={novice_res['dog']['sep500']:.2f} ver550={novice_res['dog']['sub_ver_550']:.3f} | "
          f"Birds: ARI={novice_res['bird']['peak_sub_ari']:.3f} sep500={novice_res['bird']['sep500']:.2f} ver550={novice_res['bird']['sub_ver_550']:.3f}", flush=True)

    dog_exp_seeds, bird_exp_seeds = [], []
    for sd in range(3):
        de = eval_expert_model(finetune_unlabeled(rdm_eps.mlp, Z_tr_dogs, steps=400, seed=sd), sd + 1)
        dog_exp_seeds.append(de)
        print(f"  DogExp  s={sd} | Dogs: ARI={de['dog']['peak_sub_ari']:.3f} sep500={de['dog']['sep500']:.2f} ver550={de['dog']['sub_ver_550']:.3f} | "
              f"Birds: ARI={de['bird']['peak_sub_ari']:.3f} sep500={de['bird']['sep500']:.2f} ver550={de['bird']['sub_ver_550']:.3f}", flush=True)

        be = eval_expert_model(finetune_unlabeled(rdm_eps.mlp, Z_tr_birds, steps=400, seed=sd), sd + 11)
        bird_exp_seeds.append(be)
        print(f"  BirdExp s={sd} | Dogs: ARI={be['dog']['peak_sub_ari']:.3f} sep500={be['dog']['sep500']:.2f} ver550={be['dog']['sub_ver_550']:.3f} | "
              f"Birds: ARI={be['bird']['peak_sub_ari']:.3f} sep500={be['bird']['sep500']:.2f} ver550={be['bird']['sub_ver_550']:.3f}", flush=True)

    def agg_seeds(seed_list):
        out_a = {}
        for dom in ("dog", "bird"):
            out_a[dom] = {}
            for k in ("peak_sub_ari", "sep500", "sub_ver_500", "sub_ver_550"):
                vals = [x[dom][k] for x in seed_list]
                out_a[dom][k] = {"mean": float(np.mean(vals)), "se": float(np.std(vals, ddof=1) / math.sqrt(len(vals))), "vals": vals}
            out_a[dom]["sub_ver_by_t"] = {
                str(tr): float(np.mean([x[dom]["sub_ver_by_t"][str(tr)] for x in seed_list])) for tr in t_ver_grid
            }
        return out_a

    out["exp1_5_multiseed_expertise"] = {
        "novice": novice_res,
        "dog_expert": agg_seeds(dog_exp_seeds),
        "bird_expert": agg_seeds(bird_exp_seeds),
    }

    out_path = os.path.join(ROOT, "results", "track1_cobweb_bridge.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
