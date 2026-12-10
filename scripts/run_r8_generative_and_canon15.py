"""Round 8A: Generative Cognitive Advantage & Classic Canon Expansion (#13-#15) + t-Gated Check.

Evaluates ALL 11 model families on N=24 matched seeds across three iconic cognitive psychology paradigms
that directly test the unique advantages of pure generative diffusion (beta=0):

  #13 Yamauchi & Markman (1998, JML) — Unified Classification + Missing-Feature Inference + Prototype Synthesis
      - Classic 4-D binary family-resemblance structure (Prototypes A=1111, B=0000; 4 single-exception exemplars/cat).
      - Evaluates: (a) Classification accuracy on studied exemplars & unseen prototypes;
                   (b) Missing-feature inference P(x_j | x_{-j}, c) using the EXACT same trained model
                       (zero extra decoder! ALCOVE/MLP are structurally classification-only = N/A;
                        CE-Only ablation destroys generative density);
                   (c) Reverse-SDE DDIM Mental Prototype Synthesis from pure N(0,I) noise (Pure-Gen vs CE-Only).

  #14 Nosofsky (1988, JEP:LMC, Exp. 2) — Exemplar Frequency & Local Typicality Gradient
      - 2-D continuous perceptual space (12 stimuli, 6/category).
      - Manipulates frequency of one boundary-adjacent exemplar E* (Base 1x vs High 5x).
      - Human signatures: (a) Neighboring transfer probe T_near shifts significantly toward E*'s category;
                          (b) Local typicality/familiarity boost for E* exceeds equidistant unboosted control E_ctrl.

  #15 Kruschke (1992) / Garner (1974) — Filtration vs. Condensation Selective-Attention Advantage
      - 4-D binary separable stimuli (2 relevant dims + 2 irrelevant dims for Condensation/XOR;
        1 relevant dim + 3 irrelevant dims for Filtration/Rule).
      - Human signature: Massive early-block Filtration > Condensation advantage + learned selective
        attention ratio w_rel / w_irr >> 1 (derived purely from I-MMSE, zero cross-entropy!).

  + Bonus verification of t-Gated I-MMSE (eta(t) = eta_0 * (1 - alpha_bar_t)) on Classic SHJ I-VI
    and Classic SM98 Exp. 2 per-t phase transition!
"""
from __future__ import annotations

import json
import os
import time
import numpy as np
import torch
from scipy.stats import ttest_rel

from dpsych.classic_suite import make_model, run_shj_all6, run_sm98_classic

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

ALL_MODELS = [
    "pure_gen_immse",
    "pure_gen_tgated",
    "pure_gen_iso",
    "ce_only",
    "cobweb",
    "gcm",
    "prototype",
    "alcove",
    "sustain",
    "online_gauss",
    "mlp",
]


def _model_infer_feature_prob(model, mname: str, z_obs: np.ndarray, dim_j: int, cand_vals: list[float], label: str) -> np.ndarray | None:
    """Compute P(x_j = v | x_{-j}, c) using the exact same trained model (None if discriminative-only)."""
    if mname in ("alcove", "mlp"):
        return None
    if mname in ("pure_gen_iso", "pure_gen_immse", "pure_gen_tgated", "ce_only"):
        return model.infer_feature_prob(z_obs, dim_j, cand_vals, label, n_eps_override=8, use_attention=False)
    ci = model.labels.index(label)
    cands = []
    for v in cand_vals:
        z_c = np.array(z_obs, dtype=np.float64, copy=True)
        z_c[dim_j] = float(v)
        cands.append(z_c)
    Z_c = np.stack(cands, axis=0)  # (V, D)

    if mname == "online_gauss":
        # Exact conditional Gaussian density log p(z | c)
        ll = model.loglik(Z_c)[:, ci]
        ll = ll - np.max(ll)
        p = np.exp(ll)
        return p / p.sum()
    if mname == "prototype":
        mu = model.sums[ci] / max(model.counts[ci], 1.0)
        d = np.sqrt(np.mean((Z_c - mu[None, :]) ** 2, axis=1))
        s = np.exp(-model.c * d)
        return s / np.maximum(s.sum(), 1e-12)
    if mname == "gcm":
        M = np.stack(model.X)
        y = np.asarray(model.y)
        m = y == ci
        S = model._sims(Z_c, M[m]).sum(axis=1)
        return S / np.maximum(S.sum(), 1e-12)
    if mname == "cobweb":
        # p(x, c) proportional to sum_k P(k) P(x | k) P(c | k)
        if getattr(model, "_native", None) is not None:
            # Native cobweb supports predict / log_prob; approximate via P(c|x)*exp(log_prob(x))
            p_c = model.classify(Z_c)[:, ci]
            lp = model.recognize(Z_c)
            lw = lp + np.log(np.maximum(p_c, 1e-12))
            lw = lw - np.max(lw)
            p = np.exp(lw)
            return p / p.sum()
        scores = []
        for z in Z_c:
            tot = 0.0
            for nd in model._nodes:
                mu = nd["sx"] / nd["n"]
                var = np.maximum(nd["sx2"] / nd["n"] - mu ** 2, 0.0) + model.alpha
                ll = -0.5 * np.sum(((z - mu) ** 2) / var + np.log(var))
                pc = (nd["y"][ci] + model.alpha) / (nd["n"] + model.n_cls * model.alpha)
                tot += (nd["n"] / model.n) * math.exp(max(ll, -500.0)) * pc
            scores.append(tot)
        s = np.asarray(scores, dtype=np.float64) + 1e-15
        return s / s.sum()
    if mname == "sustain":
        # Cluster-weighted conditional probability P(x, c) ~ sum_h act_h(x) * max(w_{h,c}, 0)
        if not model.centers:
            return np.full(len(cand_vals), 1.0 / len(cand_vals))
        scores = []
        for z in Z_c:
            H_act, _, _ = model._cluster_act(z)
            w_c = np.maximum(model.W[:, ci], 0.0)
            scores.append(float(np.sum(H_act * w_c)))
        s = np.asarray(scores, dtype=np.float64) + 1e-12
        return s / s.sum()
    return None


import math


# =============================================================================
# #13: Yamauchi & Markman (1998) — Classification + Feature Inference + Synthesis
# =============================================================================
def run_ym98(mname: str, n_seeds: int = 24, device: str = "cuda") -> dict:
    # Exact Yamauchi & Markman (1998) Exp 1 stimuli (4 binary dims in {-1, +1})
    proto_A = np.array([1, 1, 1, 1], dtype=np.float32)
    proto_B = np.array([-1, -1, -1, -1], dtype=np.float32)
    ex_A = [
        np.array([-1, 1, 1, 1], dtype=np.float32),
        np.array([1, -1, 1, 1], dtype=np.float32),
        np.array([1, 1, -1, 1], dtype=np.float32),
        np.array([1, 1, 1, -1], dtype=np.float32),
    ]
    ex_B = [
        np.array([1, -1, -1, -1], dtype=np.float32),
        np.array([-1, 1, -1, -1], dtype=np.float32),
        np.array([-1, -1, 1, -1], dtype=np.float32),
        np.array([-1, -1, -1, 1], dtype=np.float32),
    ]
    train_items = [(x, "A") for x in ex_A] + [(x, "B") for x in ex_B]
    Z_ex = np.stack([x for x, _ in train_items])
    y_ex = np.array([0] * 4 + [1] * 4)
    Z_pr = np.stack([proto_A, proto_B])
    y_pr = np.array([0, 1])

    cls_ex_s, cls_pr_s = [], []
    inf_proto_acc_s, inf_proto_prob_s = [], []
    inf_ex_acc_s = []
    synth_cos_s, synth_sign_acc_s = [], []

    kw = {"immse_eta": 2.0, "lr": 3e-3, "k_steps": 2} if mname in ("pure_gen_iso", "pure_gen_immse", "pure_gen_tgated", "ce_only") else {}
    for seed in range(n_seeds):
        rng = np.random.default_rng(1300 + seed)
        model = make_model(mname, ["A", "B"], dim=4, seed=seed, device=device, **kw)
        # 6 training blocks (48 trials, matching YM98 training criterion)
        for _ in range(6):
            for idx in rng.permutation(len(train_items)):
                x, lbl = train_items[idx]
                model.study(x, lbl)

        # (a) Classification accuracy on studied exemplars & unseen prototypes
        p_ex = model.classify(Z_ex)
        p_pr = model.classify(Z_pr)
        cls_ex_s.append(float(np.mean(np.argmax(p_ex, axis=1) == y_ex)))
        cls_pr_s.append(float(np.mean(np.argmax(p_pr, axis=1) == y_pr)))

        # (b) Missing-feature inference P(x_j | x_{-j}, c)
        # Test 1: Given prototype context (3 prototype features + label c), predict missing 4th prototype feature!
        # Test 2: Given studied exemplar with 1 exception feature observed (e.g. -1,1,1,? under A),
        #         predict missing prototypical feature (should be +1 for A, -1 for B!).
        pr_accs, pr_probs = [], []
        ex_accs = []
        can_infer = True
        for lbl, proto, ex_list in [("A", proto_A, ex_A), ("B", proto_B, ex_B)]:
            target_val = 1.0 if lbl == "A" else -1.0
            t_idx = 1 if target_val > 0 else 0  # cand_vals = [-1.0, +1.0]
            for j in range(4):
                p_v = _model_infer_feature_prob(model, mname, proto, j, [-1.0, 1.0], lbl)
                if p_v is None:
                    can_infer = False
                    break
                pr_probs.append(float(p_v[t_idx]))
                pr_accs.append(float(int(np.argmax(p_v) == t_idx)))
            if not can_infer:
                break
            # Exemplar context: hide one of the 3 prototypical dims while 1 exception dim is visible
            for ex in ex_list:
                for j in range(4):
                    if ex[j] == target_val:
                        p_v = _model_infer_feature_prob(model, mname, ex, j, [-1.0, 1.0], lbl)
                        ex_accs.append(float(int(np.argmax(p_v) == t_idx)))
        if can_infer:
            inf_proto_acc_s.append(float(np.mean(pr_accs)))
            inf_proto_prob_s.append(float(np.mean(pr_probs)))
            inf_ex_acc_s.append(float(np.mean(ex_accs)))

        # (c) Reverse-SDE DDIM Mental Prototype Synthesis (diffusion models only)
        if hasattr(model, "sample_category"):
            sA = model.sample_category("A", n_samples=16, n_steps=40, seed=seed * 17 + 1)
            sB = model.sample_category("B", n_samples=16, n_steps=40, seed=seed * 17 + 2)
            muA, muB = sA.mean(axis=0), sB.mean(axis=0)
            cosA = float(np.dot(muA, proto_A) / (np.linalg.norm(muA) * np.linalg.norm(proto_A) + 1e-8))
            cosB = float(np.dot(muB, proto_B) / (np.linalg.norm(muB) * np.linalg.norm(proto_B) + 1e-8))
            synth_cos_s.append(0.5 * (cosA + cosB))
            sign_acc = 0.5 * (float(np.mean(np.sign(sA) == proto_A[None, :])) + float(np.mean(np.sign(sB) == proto_B[None, :])))
            synth_sign_acc_s.append(sign_acc)

    res = {
        "cls_ex_mean": float(np.mean(cls_ex_s)),
        "cls_proto_mean": float(np.mean(cls_pr_s)),
        "can_infer_features": bool(len(inf_proto_acc_s) > 0),
        "inf_proto_acc_mean": float(np.mean(inf_proto_acc_s)) if inf_proto_acc_s else None,
        "inf_proto_acc_sd": float(np.std(inf_proto_acc_s, ddof=1)) if len(inf_proto_acc_s) > 1 else None,
        "inf_proto_prob_mean": float(np.mean(inf_proto_prob_s)) if inf_proto_prob_s else None,
        "inf_ex_acc_mean": float(np.mean(inf_ex_acc_s)) if inf_ex_acc_s else None,
        "synth_proto_cos_mean": float(np.mean(synth_cos_s)) if synth_cos_s else None,
        "synth_proto_cos_sd": float(np.std(synth_cos_s, ddof=1)) if len(synth_cos_s) > 1 else None,
        "synth_sign_acc_mean": float(np.mean(synth_sign_acc_s)) if synth_sign_acc_s else None,
        "pass_ym98": bool(
            len(inf_proto_acc_s) > 0
            and np.mean(cls_pr_s) >= 0.85
            and np.mean(inf_proto_acc_s) >= 0.75
            and np.mean(inf_ex_acc_s) >= 0.65
        ),
    }
    return res


# =============================================================================
# #14: Nosofsky (1988) Exp. 2 — Exemplar Frequency & Local Typicality Gradient
# =============================================================================
def run_nosofsky88(mname: str, n_seeds: int = 24, device: str = "cuda") -> dict:
    # Classic 2-D perceptual space (brightness x saturation, centered/standardized scale)
    # Cat 1 (left cluster) vs Cat 2 (right cluster), with a boundary-adjacent exemplar E_boost in Cat 2
    # and an equidistant control exemplar E_ctrl in Cat 2, plus a transfer item T_near adjacent to E_boost.
    cat1 = [
        np.array([-1.4, -0.9], dtype=np.float32),
        np.array([-1.2,  0.0], dtype=np.float32),
        np.array([-1.3,  0.9], dtype=np.float32),
        np.array([-0.5, -0.8], dtype=np.float32),
        np.array([-0.4,  0.1], dtype=np.float32),
        np.array([-0.5,  0.9], dtype=np.float32),
    ]
    E_boost = np.array([0.35,  0.85], dtype=np.float32)  # boundary-adjacent upper exemplar of Cat 2
    E_ctrl  = np.array([0.35, -0.85], dtype=np.float32)  # symmetric lower exemplar of Cat 2 (unboosted!)
    cat2 = [
        E_boost,
        E_ctrl,
        np.array([0.45,  0.0], dtype=np.float32),
        np.array([1.25, -0.8], dtype=np.float32),
        np.array([1.30,  0.0], dtype=np.float32),
        np.array([1.25,  0.8], dtype=np.float32),
    ]
    T_near = np.array([-0.05,  0.85], dtype=np.float32)  # transfer item near E_boost
    T_far  = np.array([-0.05, -0.85], dtype=np.float32)  # symmetric transfer item near E_ctrl

    kw = {"immse_eta": 2.0, "lr": 3e-3, "k_steps": 2} if mname in ("pure_gen_iso", "pure_gen_immse", "pure_gen_tgated", "ce_only") else {}
    # Evaluate with equal prior (use_prior=False) so shifts measure pure local exemplar density, NOT global base-rate shift!
    kw_eval = dict(kw)
    kw_eval["use_prior"] = False

    near_base_s, near_high_s = [], []
    far_base_s, far_high_s = [], []
    local_shift_s = []  # (T_near_high - T_near_base) - (T_far_high - T_far_base): pure local exemplar effect!
    typ_diff_s = []     # typicality/familiarity gain of E_boost vs E_ctrl in High minus Base

    for seed in range(n_seeds):
        for cond_name, boost_mult in [("base", 1), ("high", 5)]:
            rng = np.random.default_rng(1400 + seed)
            model = make_model(mname, ["C1", "C2"], dim=2, seed=seed, device=device, **kw_eval)
            items = [(x, "C1") for x in cat1] + [(x, "C2") for x in cat2]
            if boost_mult > 1:
                items = items + [(E_boost, "C2")] * (boost_mult - 1)
            for _ in range(5):
                for idx in rng.permutation(len(items)):
                    x, lbl = items[idx]
                    model.study(x, lbl)
            try:
                p_near = float(model.classify(T_near, use_prior=False)[0, 1])
                p_far = float(model.classify(T_far, use_prior=False)[0, 1])
            except TypeError:
                p_near = float(model.classify(T_near)[0, 1])
                p_far = float(model.classify(T_far)[0, 1])
            # Local familiarity / typicality gap: E_boost vs E_ctrl
            if mname in ("pure_gen_iso", "pure_gen_immse", "pure_gen_tgated", "ce_only"):
                ll = model.loglik(np.stack([E_boost, E_ctrl]))[1].cpu().numpy()
                typ_gap = float(ll[0] - ll[1])
            elif mname == "online_gauss":
                ll = model.loglik(np.stack([E_boost, E_ctrl]))[:, 1]
                typ_gap = float(ll[0] - ll[1])
            else:
                rec = model.recognize(np.stack([E_boost, E_ctrl]))
                typ_gap = float(rec[0] - rec[1])
            if cond_name == "base":
                nb, fb, tb = p_near, p_far, typ_gap
            else:
                nh, fh, th = p_near, p_far, typ_gap
        near_base_s.append(nb)
        near_high_s.append(nh)
        far_base_s.append(fb)
        far_high_s.append(fh)
        local_shift_s.append((nh - nb) - (fh - fb))
        typ_diff_s.append(th - tb)

    t_loc, p_loc = ttest_rel(np.array(near_high_s) - np.array(near_base_s), np.array(far_high_s) - np.array(far_base_s))
    return {
        "T_near_base": float(np.mean(near_base_s)),
        "T_near_high": float(np.mean(near_high_s)),
        "T_far_base": float(np.mean(far_base_s)),
        "T_far_high": float(np.mean(far_high_s)),
        "local_exemplar_shift_mean": float(np.mean(local_shift_s)),
        "local_exemplar_shift_sd": float(np.std(local_shift_s, ddof=1)),
        "local_shift_t": float(t_loc) if np.isfinite(t_loc) else 0.0,
        "local_shift_p": float(p_loc) if np.isfinite(p_loc) else 1.0,
        "typ_boost_gap_mean": float(np.mean(typ_diff_s)),
        "pass_nosofsky88": bool(np.mean(local_shift_s) > 0.03 and (np.isfinite(p_loc) and p_loc < 0.05) and np.mean(typ_diff_s) > 0.0),
    }


# =============================================================================
# #15: Kruschke (1992) / Garner (1974) — Filtration vs. Condensation
# =============================================================================
def run_filtration_condensation(mname: str, n_seeds: int = 24, device: str = "cuda") -> dict:
    # 4-D binary separable stimuli (all 16 vertices of {-1,+1}^4)
    # Filtration: dim 0 alone determines category (dims 1,2,3 irrelevant)
    # Condensation: XOR / diagonal on dims 0 & 1 determines category (dims 2,3 irrelevant)
    verts = np.array([[a, b, c, d] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1) for d in (-1, 1)], dtype=np.float32)
    y_filt = (verts[:, 0] > 0).astype(int)
    y_cond = ((verts[:, 0] * verts[:, 1]) > 0).astype(int)

    kw = {"immse_eta": 2.0, "lr": 3e-3, "k_steps": 2} if mname in ("pure_gen_iso", "pure_gen_immse", "pure_gen_tgated", "ce_only") else {}
    filt_early_s, cond_early_s = [], []
    filt_w_ratio_s, cond_w_ratio_s = [], []

    for seed in range(n_seeds):
        for task_name, y_vec in [("filt", y_filt), ("cond", y_cond)]:
            rng = np.random.default_rng(1500 + seed)
            model = make_model(mname, ["A", "B"], dim=4, seed=seed, device=device, **kw)
            blk_accs = []
            # 6 blocks of 16 trials (online predict-then-study)
            for _ in range(6):
                correct = 0
                for idx in rng.permutation(16):
                    x = verts[idx]
                    lbl = "B" if y_vec[idx] == 1 else "A"
                    p = model.classify(x)[0]
                    pred = int(np.argmax(p)) if p[0] != p[1] else int(rng.integers(0, 2))
                    correct += int(pred == y_vec[idx])
                    model.study(x, lbl)
                blk_accs.append(correct / 16.0)
            mean_acc = float(np.mean(blk_accs[:4]))  # early learning speed (first 4 blocks)
            w_ratio = None
            if hasattr(model, "attention_weights"):
                w = model.attention_weights().cpu().numpy()
                if task_name == "filt":
                    w_ratio = float(w[0] / (np.mean(w[1:]) + 1e-8))
                else:
                    w_ratio = float(np.mean(w[:2]) / (np.mean(w[2:]) + 1e-8))
            if task_name == "filt":
                filt_early_s.append(mean_acc)
                if w_ratio is not None:
                    filt_w_ratio_s.append(w_ratio)
            else:
                cond_early_s.append(mean_acc)
                if w_ratio is not None:
                    cond_w_ratio_s.append(w_ratio)

    t_fc, p_fc = ttest_rel(filt_early_s, cond_early_s)
    adv = float(np.mean(filt_early_s) - np.mean(cond_early_s))
    return {
        "filt_early_mean": float(np.mean(filt_early_s)),
        "cond_early_mean": float(np.mean(cond_early_s)),
        "advantage_mean": adv,
        "advantage_t": float(t_fc) if np.isfinite(t_fc) else 0.0,
        "advantage_p": float(p_fc) if np.isfinite(p_fc) else 1.0,
        "filt_w_rel_over_irr": float(np.mean(filt_w_ratio_s)) if filt_w_ratio_s else None,
        "cond_w_rel_over_irr": float(np.mean(cond_w_ratio_s)) if cond_w_ratio_s else None,
        "pass_filtration": bool(adv > 0.15 and np.mean(filt_early_s) >= 0.78 and p_fc < 1e-4),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default=",".join(ALL_MODELS))
    ap.add_argument("--out", type=str, default="results/r8_generative_and_canon15.json")
    ap.add_argument("--with-bonus", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out = {"device": dev, "n_seeds": 24, "models": {}, "tgated_checks": {}}

    for mname in models:
        tm = time.time()
        print(f"\n=== ROUND 8A [{mname}] (N=24, dev={dev}) ===", flush=True)
        r_ym = run_ym98(mname, n_seeds=24, device=dev)
        print(f"  [#13 YM98] cls_pr={r_ym['cls_proto_mean']:.3f} inf_pr={r_ym['inf_proto_acc_mean']} inf_ex={r_ym['inf_ex_acc_mean']} synth_cos={r_ym['synth_proto_cos_mean']} pass={r_ym['pass_ym98']}", flush=True)
        r_n88 = run_nosofsky88(mname, n_seeds=24, device=dev)
        print(f"  [#14 N88]  T_near={r_n88['T_near_base']:.3f}->{r_n88['T_near_high']:.3f} loc_shift={r_n88['local_exemplar_shift_mean']:+.3f} (p={r_n88['local_shift_p']:.2e}) typ_gap={r_n88['typ_boost_gap_mean']:+.3f} pass={r_n88['pass_nosofsky88']}", flush=True)
        r_fc = run_filtration_condensation(mname, n_seeds=24, device=dev)
        print(f"  [#15 FvC]  filt={r_fc['filt_early_mean']:.3f} cond={r_fc['cond_early_mean']:.3f} adv={r_fc['advantage_mean']:+.3f} w_ratio={r_fc['filt_w_rel_over_irr']} pass={r_fc['pass_filtration']}", flush=True)
        out["models"][mname] = {"ym98": r_ym, "nosofsky88": r_n88, "filtration": r_fc, "elapsed_s": round(time.time() - tm, 1)}

    if args.with_bonus:
        print("\n=== BONUS: t-Gated I-MMSE (noise & noise2) on Classic SHJ I-VI & Classic SM98 per-t ===", flush=True)
        for gate in ("noise", "noise2"):
            kw_g = {"immse_eta": 2.0, "immse_t_gate": gate, "lr": 3e-3, "k_steps": 2}
            shj_r = run_shj_all6("pure_gen_tgated", n_seeds=16, n_blocks=12, device=dev, **kw_g)
            sm_r = run_sm98_classic("pure_gen_tgated", n_seeds=16, n_segs=10, device=dev, **kw_g)
            out["tgated_checks"][gate] = {"shj": shj_r, "sm98": sm_r}
            print(f"  [t-Gated {gate}] SHJ rho={shj_r['spearman_vs_human']:.3f} r={shj_r['pearson_vs_human']:.3f} II>IV={shj_r['type2_beats_type4']} accs={[round(shj_r['per_type'][f'type{i}']['acc_mean'],3) for i in range(1,7)]}", flush=True)
            if "per_t" in sm_r:
                print(f"  [t-Gated {gate}] SM98 per_t exc={ {k: round(v['exc'],3) for k,v in sm_r['per_t'].items()} }", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSAVED {out_path} in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
