"""Round-6 STRICTLY PILOT-ONLY Mechanistic Diagnostic.

Hygiene: Uses ONLY legacy pilot caches (rcg_track2_pools.npz, rcg_celeba6_128_z.npz), seeds 9000+.
NEVER touches v4, v5, or ID-disjoint CelebA!

Tests 5 decisive scientific questions:
  1. Pure Generative Diffusion (beta=0.0, ZERO cross-entropy!) on Pretrained theta_0 vs Random Backbone
     across lr/k/rank settings (giving Pretrained theta_0 fair tuning!).
  2. Clean 2x2 Factorial at IDENTICAL hyperparameters (Shared vs Separate x Pretrained vs Random)
     under pure generative denoising (beta=0) on SM98, HV76, HC84 No-FB, and exact 3:1 GB88.
  3. Clean Objective Ablation (consistent score_reduction='mean', zero hidden 256x factor):
     Pure-Gen (alpha_diff=1, beta=0) vs Balanced-Hybrid (alpha_diff=1, beta=0.5, scale=16) vs CE-Only (alpha_diff=0).
  4. Held-out Denoising MSE audit vs trivial predictors (linear sqrt(ab)*zt, zero, class_mean).
  5. Pilot check of new cognitive baselines: ALCOVE, SUSTAIN, OnlineGaussian, 3-Means (20 starts), OnlineSoftProto.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.cog_baselines import (  # noqa: E402
    ALCOVELearner,
    OnlineGaussianLearner,
    OnlineSoftProtoLearner,
    SUSTAINLearner,
    kmeans_cluster_predict,
)
from dpsych.cond_rdm_learner import (  # noqa: E402
    ConditionalRDMLearner,
    make_independent_random_backbone,
)
from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.pilot_r5_cond_rdm import ATTR4, BOAT, LAND, auroc_2, best_perm  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_gb88_exact_3to1_stream(Z_cel, B_cel, rng, n_trials=250):
    """Exact stratified 3:1 Rare/Common stream (63 Rare / 187 Common = 25.2%, zero Bernoulli drift)."""
    A4 = B_cel[:, ATTR4]
    by_pat = {}
    for pat in range(1, 16):
        bits = [(pat >> (3 - j)) & 1 for j in range(4)]
        m = np.all(A4 == np.array(bits)[None, :], axis=1)
        by_pat[pat] = np.flatnonzero(m)
    p_rare = np.array([0.6, 0.4, 0.3, 0.2])
    p_comm = np.array([0.2, 0.3, 0.4, 0.6])
    pats = np.arange(1, 16)
    w_r = np.array([np.prod([p_rare[j] if ((p >> (3 - j)) & 1) else (1 - p_rare[j]) for j in range(4)]) for p in pats])
    w_c = np.array([np.prod([p_comm[j] if ((p >> (3 - j)) & 1) else (1 - p_comm[j]) for j in range(4)]) for p in pats])
    w_r /= w_r.sum(); w_c /= w_c.sum()
    n_rare = round(0.25 * n_trials)
    n_comm = n_trials - n_rare
    labels = ["Rare"] * n_rare + ["Common"] * n_comm
    rng.shuffle(labels)
    trials = []
    for lab in labels:
        pat = int(rng.choice(pats, p=w_r if lab == "Rare" else w_c))
        pool = by_pat[pat]
        idx = int(rng.choice(pool)) if len(pool) > 0 else int(rng.integers(len(Z_cel)))
        trials.append((Z_cel[idx], lab))
    return trials, by_pat, w_r, w_c, pats


def eval_gb88_marginal(predict_fn, Z_cel, by_pat, w_r, w_c, pats, rng):
    """Exact marginal P(Rare | S_i = 1) matching the 25% Rare / 75% Common joint distribution."""
    w_joint = 0.25 * w_r + 0.75 * w_c
    pat_p_rare = {}
    for p in pats:
        pool = by_pat[p]
        if len(pool) == 0:
            continue
        picks = pool[rng.choice(len(pool), size=min(8, len(pool)), replace=False)]
        pr = predict_fn(Z_cel[picks])[:, 0]  # index 0 = Rare
        pat_p_rare[p] = float(np.mean(pr))
    out = []
    for j in range(4):
        num, den = 0.0, 0.0
        for pi, p in enumerate(pats):
            if ((p >> (3 - j)) & 1) and p in pat_p_rare:
                num += w_joint[pi] * pat_p_rare[p]
                den += w_joint[pi]
        out.append(num / max(den, 1e-12))
    return out


def eval_arm_pilot(name: str, base_mlp, ac, pools, all_cls, Z_cel, B_cel, cfg: dict, is_random: bool, N: int = 6):
    t0 = time.time()
    # 1. SM98 Car-vs-Boat (16 segments, studied + unseen exc, t=100 & t=800 typ/exc, + denoising MSE audit)
    trn_e0, trn_e16, val_e0, val_e16, val_t16 = [], [], [], [], []
    t100_typ, t100_exc, t800_typ, t800_exc = [], [], [], []
    denoise_audits = []
    for s in range(N):
        rng = np.random.default_rng(9100 + s)
        mlp_s = make_independent_random_backbone(base_mlp, 91000 + s) if is_random else base_mlp
        l = ConditionalRDMLearner(mlp_s, ac, ["A", "B"], dev, seed=9150 + s, **cfg)
        a_o = list(rng.permutation(LAND)); b_o = list(rng.permutation(BOAT))
        a_t, a_e = a_o[:5], b_o[5]
        b_t, b_e = b_o[:5], a_o[5]
        tr_at = np.stack([pools[f"tr::{c}"][rng.integers(len(pools[f'tr::{c}']))] for c in a_t])
        tr_bt = np.stack([pools[f"tr::{c}"][rng.integers(len(pools[f'tr::{c}']))] for c in b_t])
        tr_ae = pools[f"tr::{a_e}"][rng.choice(len(pools[f'tr::{a_e}']), 2, replace=False)]
        tr_be = pools[f"tr::{b_e}"][rng.choice(len(pools[f'tr::{b_e}']), 2, replace=False)]
        va_at = np.concatenate([pools[f"va::{c}"][:4] for c in a_t])
        va_bt = np.concatenate([pools[f"va::{c}"][:4] for c in b_t])
        va_ae = pools[f"va::{a_e}"][:8]
        va_be = pools[f"va::{b_e}"][:8]
        block = ([(z, "A") for z in tr_at] + [(z, "A") for z in tr_ae] +
                 [(z, "B") for z in tr_bt] + [(z, "B") for z in tr_be])
        Z_te_t = np.concatenate([va_at, va_bt]); y_te_t = np.array([0] * len(va_at) + [1] * len(va_bt))
        Z_te_e = np.concatenate([va_ae, va_be]); y_te_e = np.array([0] * len(va_ae) + [1] * len(va_be))
        Z_tr_e = np.concatenate([tr_ae, tr_be]); y_tr_e = np.array([0] * len(tr_ae) + [1] * len(tr_be))
        for seg in range(16):
            for _blk in range(2):  # 32 blocks total (fast pilot)
                for idx in rng.permutation(len(block)):
                    z, lab = block[idx]
                    l.study(torch.from_numpy(z), lab, lab_context=False)
            if seg == 0:
                trn_e0.append(float((l.classify(torch.from_numpy(Z_tr_e)).argmax(1) == y_tr_e).mean()))
                val_e0.append(float((l.classify(torch.from_numpy(Z_te_e)).argmax(1) == y_te_e).mean()))
        trn_e16.append(float((l.classify(torch.from_numpy(Z_tr_e)).argmax(1) == y_tr_e).mean()))
        val_e16.append(float((l.classify(torch.from_numpy(Z_te_e)).argmax(1) == y_te_e).mean()))
        val_t16.append(float((l.classify(torch.from_numpy(Z_te_t)).argmax(1) == y_te_t).mean()))
        t100_typ.append(float((l.classify(torch.from_numpy(Z_te_t), t_band=(100, 100), n_eps=8).argmax(1) == y_te_t).mean()))
        t100_exc.append(float((l.classify(torch.from_numpy(Z_te_e), t_band=(100, 100), n_eps=8).argmax(1) == y_te_e).mean()))
        t800_typ.append(float((l.classify(torch.from_numpy(Z_te_t), t_band=(800, 800), n_eps=8).argmax(1) == y_te_t).mean()))
        t800_exc.append(float((l.classify(torch.from_numpy(Z_te_e), t_band=(800, 800), n_eps=8).argmax(1) == y_te_e).mean()))
        if s == 0:
            cm = np.stack([
                np.concatenate([tr_at, tr_ae]).mean(0),
                np.concatenate([tr_bt, tr_be]).mean(0),
            ])
            Z_all_va = np.concatenate([Z_te_t, Z_te_e]); y_all_va = np.concatenate([y_te_t, y_te_e])
            denoise_audits.append(l.denoise_mse_audit(torch.from_numpy(Z_all_va), y_all_va, class_means=cm, n_eps=4))

    # 2. HV76 (3/6/9 sizes, Low vs High, rates)
    hv_369, hv_lohi, hv_rates = [], [], []
    for s in range(N):
        rng = np.random.default_rng(9200 + s)
        mlp_s = make_independent_random_backbone(base_mlp, 92000 + s) if is_random else base_mlp
        l = ConditionalRDMLearner(mlp_s, ac, ["0", "1", "2"], dev, seed=9250 + s, **cfg)
        cats = list(rng.choice(all_cls, size=3, replace=False))
        trials, Zva_l, yva_l, lo_l = [], [], [], []
        for ci, (c, sz) in enumerate(zip(cats, [3, 6, 9])):
            Ztr = pools[f"tr::{c}"][rng.choice(len(pools[f'tr::{c}']), sz, replace=False)]
            for j in range(sz):
                for _ in range(3):
                    trials.append((Ztr[j], str(ci)))
            Zva = pools[f"va::{c}"][:12]
            dist = np.linalg.norm(Zva - Ztr.mean(0, keepdims=True), axis=1)
            Zva_l.append(Zva); yva_l.append(np.full(len(Zva), ci)); lo_l.append(dist <= np.median(dist))
        for idx in rng.permutation(len(trials)):
            l.study(torch.from_numpy(trials[idx][0]), trials[idx][1], lab_context=False)
        Zva_c = np.concatenate(Zva_l); yva_c = np.concatenate(yva_l); is_lo = np.concatenate(lo_l)
        pr = l.classify(torch.from_numpy(Zva_c)).argmax(1)
        hv_369.append([float((pr[yva_c == ci] == ci).mean()) for ci in range(3)])
        hv_lohi.append([float((pr[is_lo] == yva_c[is_lo]).mean()), float((pr[~is_lo] == yva_c[~is_lo]).mean())])
        hv_rates.append([float((pr == ci).mean()) for ci in range(3)])

    # 3. HC84 No-Feedback (soft-EM, 3 epochs)
    hc_nofb, hc_deg = [], 0
    for s in range(N):
        rng = np.random.default_rng(9300 + s)
        mlp_s = make_independent_random_backbone(base_mlp, 93000 + s) if is_random else base_mlp
        l = ConditionalRDMLearner(mlp_s, ac, ["0", "1", "2"], dev, seed=9350 + s, **cfg)
        cats = list(rng.choice(all_cls, size=3, replace=False))
        Ztr_l, Zva_l, yva_l = [], [], []
        for ci, c in enumerate(cats):
            Ztr_l.append(pools[f"tr::{c}"][rng.choice(len(pools[f'tr::{c}']), 6, replace=False)])
            Zva_l.append(pools[f"va::{c}"][:16]); yva_l.append(np.full(16, ci))
        Ztr_c = np.concatenate(Ztr_l); Zva_c = np.concatenate(Zva_l); yva_c = np.concatenate(yva_l)
        for _ep in range(3):
            for idx in rng.permutation(len(Ztr_c)):
                l.study(torch.from_numpy(Ztr_c[idx]), None, lab_context=False)
        pr = l.classify(torch.from_numpy(Zva_c)).argmax(1)
        hc_nofb.append(best_perm(pr, yva_c, 3))
        if len(np.unique(pr)) == 1:
            hc_deg += 1

    # 4. GB88 exact 3:1 stream (likelihood & +prior)
    gb_lik, gb_pri = [], []
    for s in range(N):
        rng = np.random.default_rng(9400 + s)
        mlp_s = make_independent_random_backbone(base_mlp, 94000 + s) if is_random else base_mlp
        l = ConditionalRDMLearner(mlp_s, ac, ["Rare", "Common"], dev, seed=9450 + s, **cfg)
        trials, by_pat, w_r, w_c, pats = make_gb88_exact_3to1_stream(Z_cel, B_cel, rng, n_trials=250)
        for z, lab in trials:
            l.study(torch.from_numpy(z), lab, lab_context=False)
        l.use_prior = False
        gb_lik.append(eval_gb88_marginal(lambda X: l.classify(torch.from_numpy(X)), Z_cel, by_pat, w_r, w_c, pats, rng))
        l.use_prior = True
        gb_pri.append(eval_gb88_marginal(lambda X: l.classify(torch.from_numpy(X)), Z_cel, by_pat, w_r, w_c, pats, rng))

    res = {
        "name": name,
        "elapsed_s": round(time.time() - t0, 1),
        "sm98_trn_e0_e16": [round(float(np.mean(trn_e0)), 3), round(float(np.mean(trn_e16)), 3)],
        "sm98_val_e0_e16": [round(float(np.mean(val_e0)), 3), round(float(np.mean(val_e16)), 3)],
        "sm98_val_t16": round(float(np.mean(val_t16)), 3),
        "sm98_t100_typ_exc": [round(float(np.mean(t100_typ)), 3), round(float(np.mean(t100_exc)), 3)],
        "sm98_t800_typ_exc": [round(float(np.mean(t800_typ)), 3), round(float(np.mean(t800_exc)), 3)],
        "hv76_369": [round(float(x), 3) for x in np.mean(hv_369, axis=0)],
        "hv76_lohi": [round(float(x), 3) for x in np.mean(hv_lohi, axis=0)],
        "hv76_rates": [round(float(x), 3) for x in np.mean(hv_rates, axis=0)],
        "hc84_nofb": round(float(np.mean(hc_nofb)), 3),
        "hc84_deg": f"{hc_deg}/{N}",
        "gb88_lik": [round(float(x), 3) for x in np.mean(gb_lik, axis=0)],
        "gb88_pri": [round(float(x), 3) for x in np.mean(gb_pri, axis=0)],
        "denoise_audit_s0": denoise_audits[0],
    }
    print(
        f"[{name:24s}] {res['elapsed_s']:5.1f}s | SM98 trn={res['sm98_trn_e0_e16']} val={res['sm98_val_e0_e16']} "
        f"t100={res['sm98_t100_typ_exc']} t800={res['sm98_t800_typ_exc']} | "
        f"HV={res['hv76_369']} | HC_nofb={res['hc84_nofb']}({res['hc84_deg']}) | "
        f"GB_lik={res['gb88_lik']} GB_pri={res['gb88_pri']}",
        flush=True,
    )
    return res


def pilot_new_baselines(pools, all_cls, Z_cel, B_cel, N=12):
    out = {}
    for bname, maker in [
        ("alcove", lambda labs, s: ALCOVELearner(labs, c=16.0, phi=4.0, lr_w=0.05, lr_a=0.02, seed=s)),
        ("sustain", lambda labs, s: SUSTAINLearner(labs, r=1.5, beta=2.0, d_dec=8.0, eta=0.15, seed=s)),
        ("online_gauss", lambda labs, s: OnlineGaussianLearner(labs, var_prior=1.0, prior_n=2.0, temp=0.15, use_prior=False)),
    ]:
        # SM98 CB
        e16, t16, te16 = [], [], []
        for s in range(N):
            rng = np.random.default_rng(9100 + s)
            m = maker(["A", "B"], 9100 + s)
            a_o = list(rng.permutation(LAND)); b_o = list(rng.permutation(BOAT))
            a_t, a_e = a_o[:5], b_o[5]; b_t, b_e = b_o[:5], a_o[5]
            tr_at = np.stack([pools[f"tr::{c}"][rng.integers(len(pools[f'tr::{c}']))] for c in a_t])
            tr_bt = np.stack([pools[f"tr::{c}"][rng.integers(len(pools[f'tr::{c}']))] for c in b_t])
            tr_ae = pools[f"tr::{a_e}"][rng.choice(len(pools[f'tr::{a_e}']), 2, replace=False)]
            tr_be = pools[f"tr::{b_e}"][rng.choice(len(pools[f'tr::{b_e}']), 2, replace=False)]
            va_at = np.concatenate([pools[f"va::{c}"][:4] for c in a_t])
            va_bt = np.concatenate([pools[f"va::{c}"][:4] for c in b_t])
            va_ae = pools[f"va::{a_e}"][:8]; va_be = pools[f"va::{b_e}"][:8]
            block = ([(z, "A") for z in tr_at] + [(z, "A") for z in tr_ae] +
                     [(z, "B") for z in tr_bt] + [(z, "B") for z in tr_be])
            for _ in range(32):
                for idx in rng.permutation(len(block)):
                    m.study(block[idx][0], block[idx][1])
            Z_te_t = np.concatenate([va_at, va_bt]); y_te_t = np.array([0] * len(va_at) + [1] * len(va_bt))
            Z_te_e = np.concatenate([va_ae, va_be]); y_te_e = np.array([0] * len(va_ae) + [1] * len(va_be))
            Z_tr_e = np.concatenate([tr_ae, tr_be]); y_tr_e = np.array([0] * len(tr_ae) + [1] * len(tr_be))
            te16.append(float((m.classify(Z_tr_e).argmax(1) == y_tr_e).mean()))
            e16.append(float((m.classify(Z_te_e).argmax(1) == y_te_e).mean()))
            t16.append(float((m.classify(Z_te_t).argmax(1) == y_te_t).mean()))
        # HC84 NoFB (for sustain & online_gauss)
        hc_nf = []
        if bname in ("sustain", "online_gauss"):
            for s in range(N):
                rng = np.random.default_rng(9300 + s)
                m = maker(["0", "1", "2"], 9300 + s)
                cats = list(rng.choice(all_cls, size=3, replace=False))
                Ztr_l, Zva_l, yva_l = [], [], []
                for ci, c in enumerate(cats):
                    Ztr_l.append(pools[f"tr::{c}"][rng.choice(len(pools[f'tr::{c}']), 6, replace=False)])
                    Zva_l.append(pools[f"va::{c}"][:16]); yva_l.append(np.full(16, ci))
                Ztr_c = np.concatenate(Ztr_l); Zva_c = np.concatenate(Zva_l); yva_c = np.concatenate(yva_l)
                for _ep in range(3):
                    for idx in rng.permutation(len(Ztr_c)):
                        m.study(Ztr_c[idx], None)
                pr = m.classify(Zva_c).argmax(1)
                hc_nf.append(best_perm(pr, yva_c, 3))
        # GB88
        gb_l = []
        for s in range(N):
            rng = np.random.default_rng(9400 + s)
            m = maker(["Rare", "Common"], 9400 + s)
            trials, by_pat, w_r, w_c, pats = make_gb88_exact_3to1_stream(Z_cel, B_cel, rng, n_trials=250)
            for z, lab in trials:
                m.study(z, lab)
            gb_l.append(eval_gb88_marginal(lambda X: m.classify(X), Z_cel, by_pat, w_r, w_c, pats, rng))
        out[bname] = {
            "sm98_trn_exc": round(float(np.mean(te16)), 3),
            "sm98_val_exc": round(float(np.mean(e16)), 3),
            "sm98_val_typ": round(float(np.mean(t16)), 3),
            "hc84_nofb": round(float(np.mean(hc_nf)), 3) if hc_nf else None,
            "gb88": [round(float(x), 3) for x in np.mean(gb_l, axis=0)],
        }
        print(f"[BASE:{bname:14s}] {out[bname]}", flush=True)

    # KMeans & OnlineSoftProto on HC84
    km20, km1, osp = [], [], []
    for s in range(N):
        rng = np.random.default_rng(9300 + s)
        cats = list(rng.choice(all_cls, size=3, replace=False))
        Ztr_l, Zva_l, yva_l = [], [], []
        for ci, c in enumerate(cats):
            Ztr_l.append(pools[f"tr::{c}"][rng.choice(len(pools[f'tr::{c}']), 6, replace=False)])
            Zva_l.append(pools[f"va::{c}"][:16]); yva_l.append(np.full(16, ci))
        Ztr_c = np.concatenate(Ztr_l); Zva_c = np.concatenate(Zva_l); yva_c = np.concatenate(yva_l)
        km20.append(best_perm(kmeans_cluster_predict(Ztr_c, Zva_c, k=3, n_init=20, seed=9300 + s), yva_c, 3))
        km1.append(best_perm(kmeans_cluster_predict(Ztr_c, Zva_c, k=3, n_init=1, seed=9300 + s), yva_c, 3))
        sp = OnlineSoftProtoLearner(n_cls=3, temp=0.1)
        for _ep in range(3):
            for idx in rng.permutation(len(Ztr_c)):
                sp.study(Ztr_c[idx])
        osp.append(best_perm(sp.predict(Zva_c), yva_c, 3))
    out["hc84_extra"] = {
        "kmeans_20": round(float(np.mean(km20)), 3),
        "kmeans_1": round(float(np.mean(km1)), 3),
        "online_soft_proto": round(float(np.mean(osp)), 3),
    }
    print(f"[BASE:hc84_extra    ] {out['hc84_extra']}", flush=True)
    return out


def main():
    t0 = time.time()
    rdm_eps, enc = load_rcg(dev, verbose=False)
    del enc; torch.cuda.empty_cache()
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    pools = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_pools.npz")))
    all_cls = sorted([k[4:] for k in pools if k.startswith("tr::")])
    cel = np.load(os.path.join(ROOT, "results", "rcg_celeba6_128_z.npz"))
    Z_cel, B_cel = cel["Z"].astype(np.float32), cel["B"]

    base_common = dict(
        use_t_mod=True, n_noise=16, prior_wd=1e-4, loss_weight="inv_var",
        score_reduction="mean", eval_fp32=True, n_eps=4, prior_factor_train=True,
    )

    # Note: with score_reduction="mean", score_scale=16.0 corresponds to effective per-dim temperature 8/(1-ab),
    # giving O(1-5) logit differences WITHOUT any hidden 256x CE dominance!
    arms = [
        # --- Part 1: Pure Generative Diffusion (beta=0.0, ZERO CE!) on Pretrained theta_0 vs Random ---
        ("pre_gen_lr3e4_k1",   False, dict(**base_common, shared_backbone=True,  rank=8,  lr=3e-4, cond_lr_mult=3.0, k_steps=1, alpha_diff=1.0, beta_post=0.0, score_scale=64.0, em_temp=1.0)),
        ("pre_gen_lr6e4_k2",   False, dict(**base_common, shared_backbone=True,  rank=8,  lr=6e-4, cond_lr_mult=3.0, k_steps=2, alpha_diff=1.0, beta_post=0.0, score_scale=64.0, em_temp=1.0)),
        ("pre_gen_lr1e3_k2r16",False, dict(**base_common, shared_backbone=True,  rank=16, lr=1e-3, cond_lr_mult=3.0, k_steps=2, alpha_diff=1.0, beta_post=0.0, score_scale=64.0, em_temp=1.0)),
        ("rand_gen_lr3e4_k1",  True,  dict(**base_common, shared_backbone=True,  rank=8,  lr=3e-4, cond_lr_mult=3.0, k_steps=1, alpha_diff=1.0, beta_post=0.0, score_scale=16.0, em_temp=1.0)),
        ("rand_gen_lr6e4_k2",  True,  dict(**base_common, shared_backbone=True,  rank=8,  lr=6e-4, cond_lr_mult=3.0, k_steps=2, alpha_diff=1.0, beta_post=0.0, score_scale=16.0, em_temp=1.0)),
        # --- Part 2: Clean 2x2 Separate-Adapter Controls (EXACT same hyperparams as lr6e4_k2 above!) ---
        ("sep_pre_gen_k2",     False, dict(**base_common, shared_backbone=False, rank=8,  lr=6e-4, cond_lr_mult=3.0, k_steps=2, alpha_diff=1.0, beta_post=0.0, score_scale=64.0, em_temp=1.0)),
        ("sep_rand_gen_k2",    True,  dict(**base_common, shared_backbone=False, rank=8,  lr=6e-4, cond_lr_mult=3.0, k_steps=2, alpha_diff=1.0, beta_post=0.0, score_scale=16.0, em_temp=1.0)),
        # --- Part 3: Clean Objective Ablation (Balanced Hybrid vs CE-Only, TRUE 1:1 mean-scaled scores!) ---
        ("pre_hyb_b05_k2",     False, dict(**base_common, shared_backbone=True,  rank=8,  lr=6e-4, cond_lr_mult=3.0, k_steps=2, alpha_diff=1.0, beta_post=0.5, score_scale=64.0, em_temp=1.0)),
        ("pre_ce_only_k2",     False, dict(**base_common, shared_backbone=True,  rank=8,  lr=6e-4, cond_lr_mult=3.0, k_steps=2, alpha_diff=0.0, beta_post=1.0, score_scale=64.0, em_temp=1.0)),
        ("rand_hyb_b05_k2",    True,  dict(**base_common, shared_backbone=True,  rank=8,  lr=6e-4, cond_lr_mult=3.0, k_steps=2, alpha_diff=1.0, beta_post=0.5, score_scale=16.0, em_temp=1.0)),
        ("rand_ce_only_k2",    True,  dict(**base_common, shared_backbone=True,  rank=8,  lr=6e-4, cond_lr_mult=3.0, k_steps=2, alpha_diff=0.0, beta_post=1.0, score_scale=16.0, em_temp=1.0)),
    ]

    results = {"arms": {}, "baselines": {}}
    results["baselines"] = pilot_new_baselines(pools, all_cls, Z_cel, B_cel, N=12)
    for name, is_rand, cfg in arms:
        results["arms"][name] = eval_arm_pilot(name, rdm_eps.mlp, ac, pools, all_cls, Z_cel, B_cel, cfg, is_rand, N=6)
    results["elapsed_s"] = round(time.time() - t0, 1)

    out_path = os.path.join(ROOT, "results", "pilot_r6_mechanisms.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"DONE pilot_r6_mechanisms in {results['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
