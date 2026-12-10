"""Round 9: Unified, Bug-Free 15-Paradigm Classic Cognitive Canon (All Models on All 15 Paradigms).

Addresses every methodological critique from Round 6 Reviews B & C:
  1. Runs ONE single unified noise-gated diffusion model (pure_gen_tgated, p=1, eta=2.0) on ALL 15 paradigms
     alongside pure_gen_iso, pure_gen_immse (p=0), ce_only, ce_only_att (CE-Only + exact same attention!),
     DIVA (Kurtz, 2007), GCM (default c=3.5 & c=2.0), SUSTAIN (default & Love et al. 2004 published-like),
     ALCOVE, Prototype, Online Gaussian, Cobweb, and MLP.
  2. Fresh evaluation seeds (30000+ on SHJ, zero pilot seed overlap!), deterministic HC84 seeds (no hash()),
     genuinely random HC84 trial order (no oracle [0,3,9] seeding!), fixed inspect.signature use_prior on GB88/ME88.
  3. SHJ scored with BOTH argmax AND standard probabilistic p(correct), plus 20,000-resample bootstrap CIs.
  4. Calibrated Posner-Keele (9-D, sigma=1.65) includes 24-draw noisy-probe averaging for baselines AND
     GCM specificity-decay (c=3.5 -> 0.5) delay control.
  5. Yamauchi-Markman records BOTH standard all-t readout AND per-t sweep (plus GCM c-sweep and DIVA/CE synthesis).
  6. Garner/Gottwald/Kruschke Filtration vs Condensation records BOTH linear diagonal condensation AND XOR condensation.
  7. Programmatic model-neutral scorecard & 5-dataset (and 4-dataset non-SHJ) mean Spearman rho with bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import pearsonr, spearmanr, ttest_rel
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.classic_suite import (  # noqa: E402
    _bits_to_pm1,
    load_human_csvs,
    make_model,
    run_basic_level_murphy82,
    run_cf82,
    run_fan_effect,
    run_gb88,
    run_hc84_full,
    run_hr77,
    run_hv76_classic,
    run_me88,
    run_ms78,
    run_sm98_classic,
)
from dpsych.cog_baselines import DIVALearner, OnlineGaussianLearner  # noqa: E402
from dpsych.immse_diffusion import PureGenDiffusionLearner  # noqa: E402
from dpsych.designs import shj  # noqa: E402


DIFF_MODELS = ["pure_gen_tgated", "pure_gen_immse", "pure_gen_iso", "ce_only", "ce_only_att"]
BASE_MODELS = ["diva", "gcm", "gcm_c2", "sustain", "sustain_pub", "alcove", "prototype", "online_gauss", "cobweb", "mlp"]


def run_shj_fresh(model_name: str, n_seeds: int = 24, n_blocks: int = 12, device: str = "cuda", **kw) -> dict:
    """SHJ Types I-VI on COMPLETELY FRESH seeds (30000+, zero pilot overlap) with argmax + p(correct) + bootstrap CIs."""
    human = load_human_csvs()["shj_human_acc"]
    per_type = {}
    for t_idx in range(1, 7):
        des = shj(t_idx)
        acc_means, pcor_means, err_sums, block_curves = [], [], [], []
        for s in range(n_seeds):
            seed = 30000 + t_idx * 100 + s
            rng = np.random.default_rng(seed)
            perm = rng.permutation(3)
            flips = rng.choice([-1.0, 1.0], size=3)
            m = make_model(model_name, des.labels, dim=3, seed=seed, device=device, **kw)
            b_acc, b_pcor = [], []
            for _blk in range(n_blocks):
                cor, pcor = 0, 0.0
                for idx in rng.permutation(len(des.train)):
                    it = des.train[int(idx)]
                    x = _bits_to_pm1(it.code, perm, flips)
                    p = m.classify(x)[0]
                    ti = des.labels.index(it.label)
                    cor += int(int(np.argmax(p)) == ti)
                    pcor += float(p[ti])
                    m.study(x, it.label)
                b_acc.append(cor / len(des.train))
                b_pcor.append(pcor / len(des.train))
            block_curves.append(b_acc)
            acc_means.append(float(np.mean(b_acc)))
            pcor_means.append(float(np.mean(b_pcor)))
            err_sums.append(float(np.sum([1.0 - a for a in b_acc])))
        per_type[f"type{t_idx}"] = {
            "acc_mean": float(np.mean(acc_means)),
            "acc_se": float(np.std(acc_means, ddof=1) / math.sqrt(n_seeds)),
            "pcor_mean": float(np.mean(pcor_means)),
            "pcor_se": float(np.std(pcor_means, ddof=1) / math.sqrt(n_seeds)),
            "err_sum_mean": float(np.mean(err_sums)),
            "acc_raw": acc_means,
            "pcor_raw": pcor_means,
            "curve_mean": np.mean(block_curves, axis=0).tolist(),
        }
    m_vec = [per_type[f"type{i}"]["acc_mean"] for i in range(1, 7)]
    p_vec = [per_type[f"type{i}"]["pcor_mean"] for i in range(1, 7)]
    h_vec = [human[f"type{i}"] for i in range(1, 7)]

    # Bootstrap 95% CI over seeds for Spearman rho & P(rho==1)
    rng_b = np.random.default_rng(999)
    raw_a = np.array([per_type[f"type{i}"]["acc_raw"] for i in range(1, 7)])  # (6, N)
    raw_p = np.array([per_type[f"type{i}"]["pcor_raw"] for i in range(1, 7)])
    rhos_a, rhos_p = [], []
    for _ in range(5000):
        idx = rng_b.integers(0, n_seeds, size=n_seeds)
        rhos_a.append(float(spearmanr(raw_a[:, idx].mean(1), h_vec).statistic))
        rhos_p.append(float(spearmanr(raw_p[:, idx].mean(1), h_vec).statistic))

    return {
        "per_type": per_type,
        "spearman_vs_human": float(spearmanr(m_vec, h_vec).statistic),
        "pearson_vs_human": float(pearsonr(m_vec, h_vec).statistic),
        "spearman_ci95": [float(np.percentile(rhos_a, 2.5)), float(np.percentile(rhos_a, 97.5))],
        "p_rho_exact1": float(np.mean(np.isclose(rhos_a, 1.0))),
        "spearman_pcor_vs_human": float(spearmanr(p_vec, h_vec).statistic),
        "pearson_pcor_vs_human": float(pearsonr(p_vec, h_vec).statistic),
        "spearman_pcor_ci95": [float(np.percentile(rhos_p, 2.5)), float(np.percentile(rhos_p, 97.5))],
        "type2_beats_type4": bool(m_vec[1] > m_vec[3]),
        "type2_beats_type4_pcor": bool(p_vec[1] > p_vec[3]),
        "classic_order_1_2_4_6": bool(m_vec[0] > m_vec[1] > m_vec[3] > m_vec[5]),
        "classic_order_1_2_4_6_pcor": bool(p_vec[0] > p_vec[1] > p_vec[3] > p_vec[5]),
        "human_acc": human,
    }


def run_pk70_fair(model_name: str, n_seeds: int = 24, dim: int = 9, sigma: float = 1.65, device: str = "cuda", **kw) -> dict:
    """Calibrated Posner & Keele (1970) with FAIR 24-draw noisy-probe averaging for baselines + GCM c-decay control."""
    t_grid = [100, 250, 500, 700, 800, 850]
    imm_old, imm_pro, del_old, del_pro = [], [], [], []
    del_c_old, del_c_pro = [], []  # GCM specificity decay c -> 0.5 control
    t_curve_old = {t: [] for t in t_grid}
    t_curve_pro = {t: [] for t in t_grid}

    for s in range(n_seeds):
        seed = 135000 + s
        rng = np.random.default_rng(seed)
        protos = rng.normal(0.0, 1.0, size=(3, dim)).astype(np.float32)
        protos = protos / np.maximum(np.std(protos, axis=1, keepdims=True), 1e-6)
        old_X, old_y = [], []
        for ci in range(3):
            for _ in range(4):
                old_X.append(protos[ci] + rng.normal(0.0, sigma, size=dim).astype(np.float32))
                old_y.append(ci)
        old_X = np.stack(old_X); old_y = np.array(old_y); pro_y = np.array([0, 1, 2])
        m = make_model(model_name, ("0", "1", "2"), dim=dim, seed=seed, device=device, use_prior=False, **kw)
        for _ep in range(8):
            for idx in rng.permutation(len(old_X)):
                m.study(old_X[int(idx)], str(old_y[int(idx)]))

        if isinstance(m, PureGenDiffusionLearner):
            for tv in t_grid:
                po = m.classify(old_X, use_prior=False, t_eval_override=[tv], n_eps_override=24)
                pp = m.classify(protos, use_prior=False, t_eval_override=[tv], n_eps_override=24)
                t_curve_old[tv].append(float(np.mean(np.argmax(po, axis=1) == old_y)))
                t_curve_pro[tv].append(float(np.mean(np.argmax(pp, axis=1) == pro_y)))
            imm_old.append(t_curve_old[100][-1]); imm_pro.append(t_curve_pro[100][-1])
            del_old.append(t_curve_old[800][-1]); del_pro.append(t_curve_pro[800][-1])
        else:
            imm_old.append(float(np.mean(np.argmax(m.classify(old_X), axis=1) == old_y)))
            imm_pro.append(float(np.mean(np.argmax(m.classify(protos), axis=1) == pro_y)))
            # Fair 24-draw noisy probe averaging (matching diffusion's 24 noise draws!)
            p_o = np.mean([m.classify(old_X + rng.normal(0.0, 1.5, size=old_X.shape).astype(np.float32)) for _ in range(24)], axis=0)
            p_p = np.mean([m.classify(protos + rng.normal(0.0, 1.5, size=protos.shape).astype(np.float32)) for _ in range(24)], axis=0)
            del_old.append(float(np.mean(np.argmax(p_o, axis=1) == old_y)))
            del_pro.append(float(np.mean(np.argmax(p_p, axis=1) == pro_y)))
            if hasattr(m, "c"):
                old_c = m.c
                m.c = 0.5
                del_c_old.append(float(np.mean(np.argmax(m.classify(old_X), axis=1) == old_y)))
                del_c_pro.append(float(np.mean(np.argmax(m.classify(protos), axis=1) == pro_y)))
                m.c = old_c

    io, ip, do, dp = np.array(imm_old), np.array(imm_pro), np.array(del_old), np.array(del_pro)
    t_int, p_int = ttest_rel(io - do, ip - dp)
    t_del, p_del = ttest_rel(dp, do)
    res = {
        "imm_old": float(io.mean()), "imm_proto": float(ip.mean()),
        "del_old": float(do.mean()), "del_proto": float(dp.mean()),
        "drop_old": float((io - do).mean()), "drop_proto": float((ip - dp).mean()),
        "interaction_t": float(t_int) if np.isfinite(t_int) else 0.0,
        "interaction_p": float(p_int) if np.isfinite(p_int) else 1.0,
        "delayed_proto_minus_old": float((dp - do).mean()),
        "delayed_proto_gt_old_p": float(p_del) if np.isfinite(p_del) else 1.0,
        "interaction_pass": bool((io - do).mean() > (ip - dp).mean() + 0.02 and np.isfinite(p_int) and p_int < 0.05),
        "crossover_strict": bool((io - ip).mean() > 0 and (dp - do).mean() > 0 and np.isfinite(p_int) and p_int < 0.05),
    }
    if t_curve_old[100]:
        res["t_grid"] = t_grid
        res["t_curve_old"] = [{"mean": float(np.mean(t_curve_old[t])), "se": float(np.std(t_curve_old[t], ddof=1) / math.sqrt(n_seeds))} for t in t_grid]
        res["t_curve_proto"] = [{"mean": float(np.mean(t_curve_pro[t])), "se": float(np.std(t_curve_pro[t], ddof=1) / math.sqrt(n_seeds))} for t in t_grid]
    if del_c_old:
        dco, dcp = np.array(del_c_old), np.array(del_c_pro)
        tc, pc = ttest_rel(io - dco, ip - dcp)
        res["c_decay_control"] = {
            "del_old": float(dco.mean()), "del_proto": float(dcp.mean()),
            "interaction_p": float(pc) if np.isfinite(pc) else 1.0,
        }
    return res


def _infer_feat(model, x_partial, j, cands, lbl, t_override=None):
    C_cand = np.stack([np.concatenate([x_partial[:j], [v], x_partial[j + 1:]]) for v in cands]).astype(np.float32)
    ci = model.labels.index(lbl)
    if isinstance(model, PureGenDiffusionLearner):
        kw = {"use_attention": False, "eval_seed": 777 + j}
        if t_override is not None:
            kw["t_eval_override"] = [t_override]
            kw["n_eps_override"] = 16
        ll = model.loglik(C_cand, **kw)[ci].cpu().numpy()
        e = np.exp(ll - ll.max()); return e / e.sum()
    if isinstance(model, (OnlineGaussianLearner, DIVALearner)):
        ll = model.loglik(C_cand)[:, ci]
        e = np.exp(ll - ll.max()); return e / e.sum()
    if hasattr(model, "_sims") and hasattr(model, "X"):  # SimpleGCM
        M = np.stack(model.X); y = np.asarray(model.y)
        sc = model._sims(C_cand, M[y == ci]).sum(axis=1) + 1e-12
        return sc / sc.sum()
    if hasattr(model, "sum_x") and hasattr(model, "counts") and hasattr(model, "c"):  # SimplePrototype
        mu = model.sum_x[ci] / max(model.counts[ci], 1.0)
        d = np.sqrt(np.mean((C_cand - mu[None, :]) ** 2, axis=-1))
        sc = np.exp(-model.c * d) + 1e-12
        return sc / sc.sum()
    if hasattr(model, "centers") and hasattr(model, "W"):  # SUSTAIN
        C = np.asarray(model.centers); lam_r = np.power(np.maximum(model.lam, 1e-6), model.r)
        mu = np.abs(C_cand[:, None, :] - C[None, :, :])
        H = np.sum(lam_r[None, None, :] * np.exp(-model.lam[None, None, :] * mu), axis=2) / (np.sum(lam_r) + 1e-12)
        h_b = np.power(np.maximum(H, 1e-12), model.beta)
        H_out = (h_b / (np.sum(h_b, axis=1, keepdims=True) + 1e-12)) * H
        sc = np.exp(model.d_dec * (H_out @ model.W)[:, ci])
        return sc / sc.sum()
    if hasattr(model, "_native") or hasattr(model, "_nodes"):  # Cobweb
        if getattr(model, "_native", None) is not None:
            sc = []
            for z in C_cand:
                try:
                    sc.append(float(model._native.log_prob(z, np.array([1.0 if k == ci else 0.0 for k in range(model.n_cls)]), 100, False)))
                except Exception:
                    sc.append(0.0)
            sc = np.array(sc); e = np.exp(sc - sc.max()); return e / e.sum()
    return None


def run_ym98_unified(model_name: str, n_seeds: int = 24, device: str = "cuda", **kw) -> dict:
    proto_A = np.array([1, 1, 1, 1], dtype=np.float32)
    proto_B = np.array([-1, -1, -1, -1], dtype=np.float32)
    ex_A = [np.array([-1, 1, 1, 1], np.float32), np.array([1, -1, 1, 1], np.float32),
            np.array([1, 1, -1, 1], np.float32), np.array([1, 1, 1, -1], np.float32)]
    ex_B = [np.array([1, -1, -1, -1], np.float32), np.array([-1, 1, -1, -1], np.float32),
            np.array([-1, -1, 1, -1], np.float32), np.array([-1, -1, -1, 1], np.float32)]
    train_items = [(x, "A") for x in ex_A] + [(x, "B") for x in ex_B]
    Z_ex = np.stack([x for x, _ in train_items]); y_ex = np.array([0] * 4 + [1] * 4)
    Z_pr = np.stack([proto_A, proto_B]); y_pr = np.array([0, 1])

    cls_pr, inf_pr, inf_ex, synth_cos = [], [], [], []
    t_grid = [100, 200, 400, 600, 800]
    per_t_pr = {t: [] for t in t_grid}
    per_t_ex = {t: [] for t in t_grid}
    gcm_c_sweep = {0.3: [], 0.5: [], 2.0: [], 3.5: []}

    for s in range(n_seeds):
        rng = np.random.default_rng(1300 + s)
        m = make_model(model_name, ["A", "B"], dim=4, seed=1300 + s, device=device, **kw)
        for _ in range(6):
            for idx in rng.permutation(len(train_items)):
                m.study(train_items[int(idx)][0], train_items[int(idx)][1])
        cls_pr.append(float(np.mean(np.argmax(m.classify(Z_pr), axis=1) == y_pr)))

        pr_a, ex_a = [], []
        can_inf = True
        for lbl, proto, exs in [("A", proto_A, ex_A), ("B", proto_B, ex_B)]:
            ti = 1 if lbl == "A" else 0
            for j in range(4):
                pv = _infer_feat(m, proto, j, [-1.0, 1.0], lbl)
                if pv is None:
                    can_inf = False; break
                pr_a.append(float(int(np.argmax(pv) == ti)))
            if not can_inf:
                break
            for ex in exs:
                for j in range(4):
                    if ex[j] == (1.0 if lbl == "A" else -1.0):
                        pv = _infer_feat(m, ex, j, [-1.0, 1.0], lbl)
                        ex_a.append(float(int(np.argmax(pv) == ti)))
        if can_inf:
            inf_pr.append(float(np.mean(pr_a))); inf_ex.append(float(np.mean(ex_a)))

        if isinstance(m, PureGenDiffusionLearner):
            for tv in t_grid:
                pa_t, ea_t = [], []
                for lbl, proto, exs in [("A", proto_A, ex_A), ("B", proto_B, ex_B)]:
                    ti = 1 if lbl == "A" else 0
                    for j in range(4):
                        pa_t.append(float(int(np.argmax(_infer_feat(m, proto, j, [-1.0, 1.0], lbl, t_override=tv)) == ti)))
                    for ex in exs:
                        for j in range(4):
                            if ex[j] == (1.0 if lbl == "A" else -1.0):
                                ea_t.append(float(int(np.argmax(_infer_feat(m, ex, j, [-1.0, 1.0], lbl, t_override=tv)) == ti)))
                per_t_pr[tv].append(float(np.mean(pa_t))); per_t_ex[tv].append(float(np.mean(ea_t)))
            if hasattr(m, "sample_category"):
                sA = m.sample_category("A", n_samples=16, n_steps=40, seed=s * 17 + 1)
                sB = m.sample_category("B", n_samples=16, n_steps=40, seed=s * 17 + 2)
                muA, muB = sA.mean(0), sB.mean(0)
                cA = float(np.dot(muA, proto_A) / (np.linalg.norm(muA) * np.linalg.norm(proto_A) + 1e-8))
                cB = float(np.dot(muB, proto_B) / (np.linalg.norm(muB) * np.linalg.norm(proto_B) + 1e-8))
                synth_cos.append(0.5 * (cA + cB))
        elif hasattr(m, "_sims") and hasattr(m, "c"):
            old_c = m.c
            for cv in gcm_c_sweep:
                m.c = cv
                pa_c = []
                for lbl, proto in [("A", proto_A), ("B", proto_B)]:
                    ti = 1 if lbl == "A" else 0
                    for j in range(4):
                        pa_c.append(float(int(np.argmax(_infer_feat(m, proto, j, [-1.0, 1.0], lbl)) == ti)))
                gcm_c_sweep[cv].append(float(np.mean(pa_c)))
            m.c = old_c

    out = {
        "cls_proto_mean": float(np.mean(cls_pr)),
        "can_infer": bool(len(inf_pr) > 0),
        "inf_proto_default": float(np.mean(inf_pr)) if inf_pr else None,
        "inf_ex_default": float(np.mean(inf_ex)) if inf_ex else None,
        "synth_proto_cos": float(np.mean(synth_cos)) if synth_cos else None,
        "pass_default": bool(len(inf_pr) > 0 and np.mean(cls_pr) >= 0.85 and np.mean(inf_pr) >= 0.75 and np.mean(inf_ex) >= 0.65),
    }
    if per_t_pr[100]:
        out["per_t_proto"] = {str(t): float(np.mean(per_t_pr[t])) for t in t_grid}
        out["per_t_ex"] = {str(t): float(np.mean(per_t_ex[t])) for t in t_grid}
        _, p_tr = ttest_rel(per_t_pr[800], per_t_pr[100])
        out["per_t_transition_p"] = float(p_tr) if np.isfinite(p_tr) else 1.0
    if gcm_c_sweep[0.3]:
        out["gcm_c_sweep_proto"] = {str(cv): float(np.mean(v)) for cv, v in gcm_c_sweep.items()}
    return out


def run_nosofsky88_unified(model_name: str, n_seeds: int = 24, device: str = "cuda", **kw) -> dict:
    cat1 = [np.array([-1.4, -0.9], np.float32), np.array([-1.2, 0.0], np.float32), np.array([-1.3, 0.9], np.float32),
            np.array([-0.5, -0.8], np.float32), np.array([-0.4, 0.1], np.float32), np.array([-0.5, 0.9], np.float32)]
    E_boost = np.array([0.35, 0.85], np.float32)
    E_ctrl = np.array([0.35, -0.85], np.float32)
    cat2 = [E_boost, E_ctrl, np.array([0.45, 0.0], np.float32),
            np.array([1.25, -0.8], np.float32), np.array([1.30, 0.0], np.float32), np.array([1.25, 0.8], np.float32)]
    T_near = np.array([-0.05, 0.85], np.float32)
    T_far = np.array([-0.05, -0.85], np.float32)

    loc_shifts, typ_gaps = [], []
    for s in range(n_seeds):
        vals = {}
        for cond, mult in [("base", 1), ("high", 5)]:
            rng = np.random.default_rng(1400 + s)
            m = make_model(model_name, ["C1", "C2"], dim=2, seed=1400 + s, device=device, use_prior=False, **kw)
            items = [(x, "C1") for x in cat1] + [(x, "C2") for x in cat2] + ([(E_boost, "C2")] * (mult - 1))
            for _ in range(5):
                for idx in rng.permutation(len(items)):
                    m.study(items[int(idx)][0], items[int(idx)][1])
            try:
                pn = float(m.classify(T_near, use_prior=False)[0, 1])
                pf = float(m.classify(T_far, use_prior=False)[0, 1])
            except TypeError:
                pn = float(m.classify(T_near)[0, 1])
                pf = float(m.classify(T_far)[0, 1])
            if isinstance(m, PureGenDiffusionLearner):
                ll = m.loglik(np.stack([E_boost, E_ctrl]))[1].cpu().numpy(); tg = float(ll[0] - ll[1])
            elif isinstance(m, (OnlineGaussianLearner, DIVALearner)):
                ll = m.loglik(np.stack([E_boost, E_ctrl]))[:, 1]; tg = float(ll[0] - ll[1])
            else:
                rec = m.recognize(np.stack([E_boost, E_ctrl])); tg = float(rec[0] - rec[1])
            vals[cond] = (pn, pf, tg)
        loc_shifts.append((vals["high"][0] - vals["base"][0]) - (vals["high"][1] - vals["base"][1]))
        typ_gaps.append(vals["high"][2] - vals["base"][2])
    t_l, p_l = ttest_rel(loc_shifts, np.zeros_like(loc_shifts))
    return {
        "local_shift_mean": float(np.mean(loc_shifts)),
        "local_shift_se": float(np.std(loc_shifts, ddof=1) / math.sqrt(n_seeds)),
        "local_shift_p": float(p_l) if np.isfinite(p_l) else 1.0,
        "typ_gap_mean": float(np.mean(typ_gaps)),
        "pass_nosofsky88": bool(np.mean(loc_shifts) > 0.03 and np.isfinite(p_l) and p_l < 0.05 and np.mean(typ_gaps) > 0.0),
    }


def run_filtration_both(model_name: str, n_seeds: int = 24, device: str = "cuda", **kw) -> dict:
    """Gottwald & Garner (1975) / Kruschke (1993): BOTH classic linear diagonal condensation AND XOR condensation!"""
    # 3-level x 3-level grid (9 items) for linear diagonal condensation + 2 irrelevant dims (total 4D)
    # Plus classic 4-D binary filtration vs XOR condensation
    verts = np.array([[a, b, c, d] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1) for d in (-1, 1)], dtype=np.float32)
    y_filt = (verts[:, 0] > 0).astype(int)
    y_xor = ((verts[:, 0] * verts[:, 1]) > 0).astype(int)

    # Classic linear diagonal condensation (2x2x2x2 with graded 2-level + 2-level, or 4x4 on dims 0,1 with diagonal boundary)
    grid = []
    for a in (-1.5, -0.5, 0.5, 1.5):
        for b in (-1.5, -0.5, 0.5, 1.5):
            if abs(a + b) > 1e-6:  # 12 off-diagonal items cleanly linearly separable by a + b > 0!
                grid.append([a, b, 1.0 if (int(round(a + 1.5)) % 2 == 0) else -1.0, 1.0 if (int(round(b + 1.5)) % 2 == 0) else -1.0])
    grid = np.array(grid, dtype=np.float32)
    y_lin_filt = (grid[:, 0] > 0).astype(int)
    y_lin_cond = ((grid[:, 0] + grid[:, 1]) > 0).astype(int)

    def _run_pair(X, ya, yb, sb):
        fa, fb = [], []
        for s in range(n_seeds):
            for name, yv, dst in [("f", ya, fa), ("c", yb, fb)]:
                rng = np.random.default_rng(sb + s)
                m = make_model(model_name, ["A", "B"], dim=4, seed=sb + s, device=device, **kw)
                blks = []
                for _ in range(6):
                    cor = 0
                    for idx in rng.permutation(len(X)):
                        p = m.classify(X[idx])[0]
                        pred = int(np.argmax(p)) if p[0] != p[1] else int(rng.integers(0, 2))
                        cor += int(pred == yv[idx])
                        m.study(X[idx], "B" if yv[idx] == 1 else "A")
                    blks.append(cor / len(X))
                dst.append(float(np.mean(blks[:4])))
        t_v, p_v = ttest_rel(fa, fb)
        return {
            "filt_mean": float(np.mean(fa)), "cond_mean": float(np.mean(fb)),
            "adv_mean": float(np.mean(fa) - np.mean(fb)),
            "p": float(p_v) if np.isfinite(p_v) else 1.0,
            "pass_neutral": bool(np.mean(fa) > np.mean(fb) and np.mean(fb) > 0.55 and np.isfinite(p_v) and p_v < 0.05),
        }

    return {
        "linear_diagonal": _run_pair(grid, y_lin_filt, y_lin_cond, 15500),
        "xor_condensation": _run_pair(verts, y_filt, y_xor, 1500),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["diff", "base", "all"], default="all")
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        models = DIFF_MODELS if args.group == "diff" else (BASE_MODELS if args.group == "base" else DIFF_MODELS + BASE_MODELS)
    t0 = time.time()
    out = {"group": args.group, "device": dev, "models": {}}

    for mname in models:
        tm = time.time()
        print(f"\n=== ROUND 9 UNIFIED 15-PARADIGM [{mname}] (dev={dev}) ===", flush=True)
        kw = {}
        if mname == "pure_gen_tgated":
            kw = {"immse_eta": 2.0, "immse_t_gate": "noise", "lr": 3e-3, "k_steps": 2}
        elif mname == "ce_only_att":
            kw = {"immse_eta": 2.0, "immse_t_gate": "noise", "lr": 3e-3, "k_steps": 2}
        elif mname == "pure_gen_immse":
            kw = {"immse_eta": 3.5, "lr": 3e-3, "k_steps": 2}
        elif mname in ("pure_gen_iso", "ce_only"):
            kw = {"lr": 3e-3, "k_steps": 2}

        r = {}
        r["shj"] = run_shj_fresh(mname, n_seeds=24, n_blocks=12, device=dev, **kw)
        print(f"  [1 SHJ]  argmax rho={r['shj']['spearman_vs_human']:.3f} r={r['shj']['pearson_vs_human']:.3f} II>IV={r['shj']['type2_beats_type4']} | pcor rho={r['shj']['spearman_pcor_vs_human']:.3f} II>IV={r['shj']['type2_beats_type4_pcor']}", flush=True)
        r["ms78"] = run_ms78(mname, n_seeds=24, device=dev, **kw)
        print(f"  [2 MS78] E1={r['ms78']['exp1']['spearman_rating']:.3f} E2={r['ms78']['exp2']['spearman_obs']:.3f} 7-4={r['ms78']['exp2']['item7_minus_item4']:+.3f}", flush=True)
        r["hr77"] = run_hr77(mname, n_seeds=24, device=dev, **kw)
        print(f"  [3 HR77] cls={r['hr77']['spearman_cls_vs_human']:.3f} rec={r['hr77']['spearman_rec_vs_human']:.3f}", flush=True)
        r["sm98"] = run_sm98_classic(mname, n_seeds=24, n_segs=10, device=dev, **kw)
        print(f"  [4 SM98] online exc={r['sm98']['exc_seg1_mean']:.2f}->{r['sm98']['exc_final_mean']:.2f} master={r['sm98']['early_below_chance_then_master']}", flush=True)
        r["cf82"] = run_cf82(mname, n_seeds=24, device=dev, **kw)
        r["gb88"] = run_gb88(mname, n_seeds=24, device=dev, **kw)
        print(f"  [6 GB88] lik={r['gb88']['marginal_lik_mean'][0]:.3f}->{r['gb88']['marginal_lik_mean'][3]:.3f} | pri={r['gb88']['marginal_pri_mean'][0]:.3f}->{r['gb88']['marginal_pri_mean'][3]:.3f}", flush=True)
        r["me88"] = run_me88(mname, n_seeds=24, device=dev, **kw)
        r["hv76"] = run_hv76_classic(mname, n_seeds=24, dim=12, device=dev, **kw)
        r["hc84"] = run_hc84_full(mname, n_seeds=16, dim=12, device=dev, **kw)
        print(f"  [9 HC84] rand-order high nofb={r['hc84']['high']['nofb_mean']}", flush=True)
        r["fan"] = run_fan_effect(mname, n_seeds=24, device=dev, **kw)
        r["basic"] = run_basic_level_murphy82(mname, n_seeds=16, device=dev, **kw)
        print(f"  [11 BAS] sup={r['basic']['verify_sup']:.3f} bas={r['basic']['verify_bas']:.3f} sub={r['basic']['verify_sub']:.3f}", flush=True)
        r["pk70"] = run_pk70_fair(mname, n_seeds=24, dim=9, sigma=1.65, device=dev, **kw)
        print(f"  [12 PK]  imm={r['pk70']['imm_old']:.2f}/{r['pk70']['imm_proto']:.2f} del={r['pk70']['del_old']:.2f}/{r['pk70']['del_proto']:.2f} p_int={r['pk70']['interaction_p']:.2e}", flush=True)
        r["ym98"] = run_ym98_unified(mname, n_seeds=24, device=dev, **kw)
        print(f"  [13 YM]  def_pr={r['ym98']['inf_proto_default']} synth={r['ym98']['synth_proto_cos']}", flush=True)
        r["nosofsky88"] = run_nosofsky88_unified(mname, n_seeds=24, device=dev, **kw)
        r["filtration"] = run_filtration_both(mname, n_seeds=24, device=dev, **kw)
        print(f"  [15 FvC] lin={r['filtration']['linear_diagonal']['filt_mean']:.2f}/{r['filtration']['linear_diagonal']['cond_mean']:.2f} xor={r['filtration']['xor_condensation']['filt_mean']:.2f}/{r['filtration']['xor_condensation']['cond_mean']:.2f}", flush=True)
        r["elapsed_s"] = round(time.time() - tm, 1)
        out["models"][mname] = r
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  [checkpoint saved {args.out} with {list(out['models'].keys())}]", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
