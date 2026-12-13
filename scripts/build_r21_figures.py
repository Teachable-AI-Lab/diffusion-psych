"""Build ALL Round 21 publication-grade CogSci figures programmatically from r21_c10_*_complete.json.

Fixes every Round 18 Review A & Review B figure item:
  - Fig 1: updated 4-backbone prior ablation label (RCG/BB2/CIF45k/Rand).
  - Fig 2a: '4-Backbone Prior Ablation & C1' including C1-Diff-CIFAR-45k (no 'Prior Proof').
  - Fig 2c: exact paired +/-SEM error bars on EVERY bar including the 500 '+10 bias' bars (fixes F1!).
  - Fig 3b: all 17/17 unique-variance JSON cells (including C1-Diff-CIFAR-45k).
  - Fig 3c: 100% EQUAL-FOOTING post-hoc RT atypicality (-max_c s; positive rho = atypical items slower)
    across 1-NN ImageNet-50k, Frozen Uncond RCG, C1-fus, GCM, BB2, RCG100, VAE, Per-Class AE,
    Class-Agnostic Gaussian (5k), 1-NN (5k), and Diff-CIFAR-45k (zero covariate mixing!).
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
OUT_PDF = os.path.join(ROOT, "paper", "cogsci27", "figures")
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r21")
os.makedirs(OUT_PDF, exist_ok=True)
os.makedirs(OUT_PNG, exist_ok=True)

OI = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "vermilion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "slate": "#64748B", "ink": "#0F172A", "muted": "#475569",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.4, "axes.titlesize": 8.0, "axes.titleweight": "bold",
    "axes.labelsize": 7.2, "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
    "legend.fontsize": 6.0, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def _save(fig, name: str):
    fig.savefig(os.path.join(OUT_PDF, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(OUT_PNG, f"{name}.png"), dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {name}.pdf/.png")


def _paired_se(pdict: dict) -> float:
    return float((pdict["ci_hi"] - pdict["ci_lo"]) / (2.0 * 2.776445105))


def plot_fig1():
    from scripts.build_r14_figures import (
        _find_cifar_vehicle_ambig,
        _load_celeba_thumb,
        _load_cifar_test_img,
        _load_in_img,
    )
    fig = plt.figure(figsize=(7.0, 2.48))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 44.5); ax.axis("off")

    def box(x, y, w, h, fc, ec, title, tc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9", fc=fc, ec=ec, lw=1.15))
        ax.text(x + w / 2, y + h - 1.05, title, ha="center", va="top", fontsize=7.3, fontweight="bold", color=tc)

    def place_img(img, x, y, w, h, border="#CBD5E1"):
        ax.imshow(img, extent=[x, x + w, y, y + h], aspect="auto", zorder=3)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.0, zorder=4))

    ax.text(0.5, 43.9, "(a) Shared Visual Pipeline: Per-Class Denoising Scoring, 4-Backbone C1 Ablation, & Shared Transfer", fontsize=7.6, fontweight="bold", color="#0F172A", va="top")

    box(0.6, 26.8, 14.2, 14.0, "#FFF7ED", OI["vermilion"], "1. Photo $x$", "#9A3412")
    place_img(_load_in_img("jeep", 2), 4.3, 30.8, 6.8, 6.4, OI["vermilion"])
    ax.text(7.7, 28.6, "CIFAR-10H,\nImageNet, CelebA", ha="center", va="center", fontsize=6.8, color="#334155", linespacing=1.08)

    box(16.7, 26.8, 17.8, 14.0, "#EFF6FF", OI["blue"], "2. Frozen ViT", OI["blue"])
    ax.text(25.6, 36.4, "MoCo-v3 (In1k, 0 labels)", ha="center", va="center", fontsize=6.5, color="#334155")
    ax.add_patch(FancyBboxPatch((17.8, 31.3), 15.6, 3.1, boxstyle="round,pad=0.2,rounding_size=0.5", fc="white", ec="#93C5FD", lw=0.85))
    ax.text(25.6, 32.85, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1E3A8A")
    ax.text(25.6, 28.7, "Shared by all models", ha="center", va="center", fontsize=6.7, color="#475569")

    box(36.4, 26.8, 38.6, 14.0, "#EEF2FF", OI["blue"], "3. Priors, 4-Backbone C1, & Transfer", OI["blue"])
    ax.text(55.7, 34.4,
            "RCG (63M) + 5 matched 9M priors (In1k & CIF-45k)\n"
            "Per-class LoRA (-MSE): Gen. vs. C1 (RCG/BB2/CIF45k/Rand)\n"
            "Shared transfer: DDAE-wide (4 pairs) & LoRA+CE-wide",
            ha="center", va="center", fontsize=5.3, color="#1E293B", linespacing=1.26)
    ax.text(55.7, 28.4, "Plus Random-init, Exact Bayes, & Zero-Human pipelines", ha="center", va="center", fontsize=6.3, color="#475569")

    box(76.8, 26.8, 22.6, 14.0, "#F0FDF4", OI["green"], "4. Baselines & Fusion", "#065F46")
    ax.text(88.1, 33.4, "MLP, LDA, All-8 Discrim.\nExact, AE, GCM, 1-NN, Gauss.\nVal-t & Zero-Human Fusion",
            ha="center", va="center", fontsize=6.35, color="#1E293B", linespacing=1.24)

    for x0, x1 in [(15.0, 16.5), (34.7, 36.2), (75.2, 76.6)]:
        ax.annotate("", xy=(x1, 33.8), xytext=(x0, 33.8), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.2, mutation_scale=9))

    ax.text(0.5, 25.0, "(b) Natural-Photograph Stimulus Domains", fontsize=7.7, fontweight="bold", color="#0F172A", va="top")

    panels = [
        (0.6, 23.6, "1. CIFAR-10H Human", OI["blue"]),
        (25.2, 24.6, "2. 6-Pair Exceptions", OI["vermilion"]),
        (50.8, 24.6, "3. Similarity Levels", OI["green"]),
        (76.4, 23.0, "4. Celebrity Faces", OI["purple"]),
    ]
    for x, w, title, col in panels:
        ax.add_patch(FancyBboxPatch((x, 0.7), w, 21.5, boxstyle="round,pad=0.3,rounding_size=0.8", fc="#FAFAFA", ec="#CBD5E1", lw=0.85))
        ax.text(x + w / 2, 21.4, title, ha="center", va="top", fontsize=7.3, fontweight="bold", color=col)

    c_im1, c_lb1 = _load_cifar_test_img(200)
    c_im2, c_lb2 = _load_cifar_test_img(_find_cifar_vehicle_ambig())
    place_img(c_im1, 2.4, 10.6, 8.6, 8.2, OI["blue"])
    ax.text(6.7, 7.2, c_lb1, ha="center", va="center", fontsize=6.9, color="#1E293B", linespacing=1.10)
    place_img(c_im2, 13.8, 10.6, 8.6, 8.2, OI["blue"])
    ax.text(18.1, 7.2, c_lb2, ha="center", va="center", fontsize=6.9, color="#1E293B", linespacing=1.10)
    ax.text(12.4, 2.7, "511k ratings + clean RTs", ha="center", va="center", fontsize=6.9, color="#475569")

    b_imgs = [
        (_load_in_img("schooner", 1, 0), "Boat\nTyp.", OI["blue"]),
        (_load_in_img("schooner", 1, 8), "Boat\n8 px", OI["blue"]),
        (_load_in_img("jeep", 2, 0), "Car\nExc.", OI["vermilion"]),
        (_load_in_img("jeep", 2, 8), "Car\n8 px", OI["vermilion"]),
    ]
    for i, (im, lb, bd) in enumerate(b_imgs):
        xi = 26.2 + i * 5.85
        place_img(im, xi, 11.2, 5.2, 7.4, bd)
        ax.text(xi + 2.6, 7.6, lb, ha="center", va="center", fontsize=6.8, color="#1E293B", linespacing=1.06)
    ax.text(37.5, 2.7, "6 photos/cat x 1-64 passes", ha="center", va="center", fontsize=6.8, color="#475569")

    d_imgs = [
        (_load_in_img("sports_car", 0), "Easy\nCar"),
        (_load_in_img("schooner", 1), "Medium\nBoat"),
        (_load_in_img("siberian_husky", 2), "Hard\nHusky"),
    ]
    for i, (im, lb) in enumerate(d_imgs):
        xi = 51.8 + i * 7.75
        place_img(im, xi, 11.0, 6.9, 7.6, OI["green"])
        ax.text(xi + 3.45, 7.4, lb, ha="center", va="center", fontsize=6.8, color="#1E293B", linespacing=1.06)
    ax.text(63.1, 2.7, "Unlabeled visual streams", ha="center", va="center", fontsize=6.9, color="#475569")

    place_img(_load_celeba_thumb(0), 78.6, 10.8, 7.8, 7.8, OI["purple"])
    ax.text(82.5, 7.4, "Train ID\n(Set A)", ha="center", va="center", fontsize=6.9, color="#1E293B", linespacing=1.06)
    place_img(_load_celeba_thumb(1), 89.2, 10.8, 7.8, 7.8, OI["purple"])
    ax.text(93.1, 7.4, "Held-Out\n(Set B)", ha="center", va="center", fontsize=6.9, color="#1E293B", linespacing=1.06)
    ax.text(87.9, 2.7, "3:1 base rate & six-type", ha="center", va="center", fontsize=6.9, color="#475569")

    fig.savefig(os.path.join(OUT_PDF, "fig1_framework_and_stimuli.pdf"))
    fig.savefig(os.path.join(OUT_PNG, "fig1_framework_and_stimuli.png"), dpi=220)
    plt.close(fig)
    print("Saved fig1_framework_and_stimuli.pdf/.png")


def plot_fig2():
    d5 = json.load(open(os.path.join(ROOT, "results", "r21_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r21_c10_2000_complete.json")))
    ex_se = json.load(open(os.path.join(ROOT, "results", "r21_fig2_exact_paired_se.json")))
    m5, m2 = d5["models"], d2["models"]
    p5_1, p2_1 = d5["paired_tests"]["f1_mechanism_16way"], d2["paired_tests"]["f1_mechanism_16way"]
    p5_2, p2_2 = d5["paired_tests"]["f2_complementarity_22way"], d2["paired_tests"]["f2_complementarity_22way"]
    p5_3, p2_3 = d5["paired_tests"]["f3_attribution_16way"], d2["paired_tests"]["f3_attribution_16way"]
    p5_4, p2_4 = d5["paired_tests"]["f4_zerohuman_and_tradeoff_15way"], d2["paired_tests"]["f4_zerohuman_and_tradeoff_15way"]

    def _diff_se(d, reg_str, mk, bkey="mlp_p64_val_wd", pmap=None, pkey=None):
        val = d["models"][bkey]["human_ce"]["mean"] - d["models"][mk]["human_ce"]["mean"]
        se = _paired_se(pmap[pkey]) if (pmap is not None and pkey in pmap) else float(ex_se[reg_str][mk]["se"])
        return val, se

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.34), gridspec_kw={"width_ratios": [1.36, 1.10, 0.98]})

    # (a) 4-Backbone Prior Ablation & C1 Swap (100% exact paired SEM!)
    ax = axs[0]
    def _t_row(lbl, mk, pk, col, base_k="mlp_p64_val_wd", pm5=p5_2, pm2=p2_2):
        v5, e5 = _diff_se(d5, "500", mk, base_k, pm5, pk)
        v2, e2 = _diff_se(d2, "2000", mk, base_k, pm2, pk)
        return (lbl, v5, e5, v2, e2, col)

    t_items = [
        _t_row("LoRA+CE-wide", "ens_mlp_lorace_wide_rcg", None, OI["vermilion"]),
        _t_row("C1-Random (fus)", "ens_mlp_c1_rand_fused", "mlp_c1_rand_fused_minus_mlp", OI["slate"]),
        _t_row("DDAE-wide", "ens_mlp_ddae_wide_rcg", None, OI["vermilion"]),
        _t_row("All-8 Discrim.", "ens_all8_discrim", None, OI["slate"]),
        _t_row("C1-CIF45k (fus)", "ens_mlp_c1_cif45k_fused", "mlp_c1_cif45k_fused_minus_mlp", OI["purple"]),
        _t_row("C1-BB2 (fus)", "ens_mlp_c1_bb2_fused", None, OI["green"]),
        _t_row("RCG val-t (100)", "ens_mlp_rcg_valt", "mlp_rcg_valt_minus_mlp", OI["blue"]),
        _t_row("Zero-Hum* RCG", "zh_mlp_rcg_valt", "zh_mlp_rcg_valt_minus_zh_mlp", OI["sky"], "zh_mlp", p5_4, p2_4),
        _t_row("C1-RCG (fused)", "ens_mlp_c1_rcg_fused", "mlp_c1_rcg_fused_minus_mlp", OI["orange"]),
        _t_row("C1_fus + RCG100", "ens3_c1f_rcg100", None, "#1D4ED8"),
    ]
    y = np.arange(len(t_items))
    h = 0.37
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, (_, v5, e5, v2, e2, col) in enumerate(t_items):
        ax.barh(i + h / 2, v5, height=h, xerr=e5, color=col, edgecolor="#1E293B", lw=0.5, alpha=0.95,
                error_kw=dict(ecolor="#0F172A", lw=0.7, capsize=1.3))
        ax.barh(i - h / 2, v2, height=h, xerr=e2, color=col, edgecolor="#1E293B", lw=0.5, alpha=0.55, hatch="///",
                error_kw=dict(ecolor="#0F172A", lw=0.7, capsize=1.3))
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in t_items], fontsize=5.6)
    ax.set_xlim(-0.003, 0.046)
    ax.set_xlabel("CE Drop Below MLP (±SEM)")
    ax.set_title("(a) 4-Backbone Prior Ablation", pad=5)

    # (b) Disjoint Priors + VAE (2-wt, 100% exact paired SEM!)
    ax = axs[1]
    a_specs = [
        ("Rand t=100", "ens_mlp_rand100", "mlp_rand100_minus_mlp", p5_3, p2_3, OI["slate"]),
        ("RCG t=600", "ens_mlp_rcg600", None, p5_3, p2_3, OI["slate"]),
        ("DAE CIF-45k", "ens_mlp_dae_cif45k_m25", "mlp_dae_cif45k_m25_minus_mlp", p5_3, p2_3, OI["purple"]),
        ("Diff CIF-45k", "ens_mlp_diff_cif45k_100", "mlp_diff_cif45k_100_minus_mlp", p5_3, p2_3, OI["orange"]),
        ("VAE In1k (0n)", "ens_mlp_vae_in1k_elbo", "mlp_vae_in1k_elbo_minus_mlp", p5_3, p2_3, "#EAB308"),
        ("DAE In1k m25", "ens_mlp_dae_in1k_m25", "mlp_dae_in1k_m25_minus_mlp", p5_3, p2_3, OI["purple"]),
        ("BB2 In1k 100", "ens_mlp_bb2_100", "mlp_bb2_100_minus_mlp", p5_3, p2_3, OI["green"]),
        ("RCG 1.28M 100", "ens_mlp_rcg100", "mlp_rcg_valt_minus_mlp", p5_2, p2_2, OI["blue"]),
    ]
    ya = np.arange(len(a_specs))
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, (_, mk, pk, pm5, pm2, col) in enumerate(a_specs):
        v5, e5 = _diff_se(d5, "500", mk, "mlp_p64_val_wd", pm5, pk)
        v2, e2 = _diff_se(d2, "2000", mk, "mlp_p64_val_wd", pm2, pk)
        ax.barh(i + h / 2, v5, height=h, xerr=e5, color=col, edgecolor="#1E293B", lw=0.5, alpha=0.95,
                error_kw=dict(ecolor="#0F172A", lw=0.7, capsize=1.3))
        ax.barh(i - h / 2, v2, height=h, xerr=e2, color=col, edgecolor="#1E293B", lw=0.5, alpha=0.55, hatch="///",
                error_kw=dict(ecolor="#0F172A", lw=0.7, capsize=1.3))
    ax.set_yticks(ya)
    ax.set_yticklabels([x[0] for x in a_specs], fontsize=5.8)
    ax.set_xlim(-0.003, 0.036)
    ax.set_xlabel("CE Drop Below MLP (2-wt)")
    ax.set_title("(b) Disjoint Priors + VAE", pad=5)

    # (c) Standalone Multi-Scale CE Drop vs val-t (100% exact paired SEM on ALL 3 series incl. +10 bias!)
    ax = axs[2]
    s_labels = ["Exact", "Rand", "Diff\nC45k", "BB2\nIn1k", "RCG\n63M"]
    s_keys = [
        ("exact", "exact_vw_minus_valt"),
        ("rand_p64", "rand_vw_minus_valt"),
        ("diff_cif45k_p64", "diff_cif45k_vw_minus_valt"),
        ("bb2_p64", "bb2_vw_minus_valt"),
        ("rcg_p64", "rcg_vw_minus_valt"),
    ]
    xs = np.arange(len(s_keys))
    w = 0.27
    g5 = [-p5_1[pk]["diff"] for _, pk in s_keys]
    e5s = [_paired_se(p5_1[pk]) for _, pk in s_keys]
    g5b = [float(ex_se["500"][f"{k}_bias_gain"]["mean"]) for k, _ in s_keys]
    e5b = [float(ex_se["500"][f"{k}_bias_gain"]["se"]) for k, _ in s_keys]
    g2 = [-p2_1[pk]["diff"] for _, pk in s_keys]
    e2s = [_paired_se(p2_1[pk]) for _, pk in s_keys]
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.bar(xs - w, g5, width=w, yerr=e5s, color=OI["blue"], edgecolor="#1E293B", lw=0.5, label="500: Fitted",
           error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.1))
    ax.bar(xs, g5b, width=w, yerr=e5b, color=OI["sky"], edgecolor="#1E293B", lw=0.5, label="500: +10 bias",
           error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.1))
    ax.bar(xs + w, g2, width=w, yerr=e2s, color=OI["green"], edgecolor="#1E293B", lw=0.5, hatch="///", label="2,000: Fitted",
           error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.1))
    for i in (2, 3, 4):
        ax.text(xs[i] + w, g2[i] + e2s[i] + 0.003, f".{int(round(g2[i]*1000)):03d}", ha="center", va="bottom", fontsize=5.2, color="#065F46", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_labels, fontsize=5.8)
    ax.set_ylim(-0.01, 0.145)
    ax.set_ylabel("Standalone CE Drop")
    ax.set_title("(c) Standalone Multi-Scale", pad=5)

    h_leg = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.6, label="500 trials (N=5)"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.6, hatch="///", label="2,000 trials (N=5)"),
    ]
    fig.tight_layout(w_pad=0.80)
    axs[0].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.29), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.8)
    axs[1].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.29), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.8)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.29), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=5.6)
    _save(fig, "fig2_multiscale_centerpiece")


def plot_fig3():
    d5 = json.load(open(os.path.join(ROOT, "results", "r21_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r21_c10_2000_complete.json")))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.36), gridspec_kw={"width_ratios": [0.92, 1.38, 1.14]})

    # (a) Prototype-Wrong vs. Prototype-Right Trade-Off (500 trials)
    ax = axs[0]
    td5 = d5["tradeoff"]["models"]
    pts = [
        ("Rand 100", "rand_p64_t100", OI["slate"], "s", (-30, 5)),
        ("VAE", "vae_in1k_p64_elbo", "#EAB308", "P", (-22, -2)),
        ("DAE m25", "dae_in1k_p64_m25", OI["purple"], "D", (5, -5)),
        ("BB2", "bb2_p64_t100", OI["green"], "s", (5, 2)),
        ("C1-Rnd", "c1_rand_fused", OI["slate"], "X", (-34, -10)),
        ("C1_fus", "c1_rcg_fused", OI["orange"], "X", (-26, 6)),
        ("RCG 100", "rcg_p64_t100", OI["blue"], "o", (-34, -3)),
        ("All-8", "ens_all8_discrim", OI["vermilion"], "v", (-22, 4)),
        ("MLP", "mlp_p64_val_wd", OI["vermilion"], "^", (-20, -8)),
        ("+C1_fus", "ens_mlp_c1_rcg_fused", OI["orange"], "D", (-10, -13)),
        ("+RCG", "ens_mlp_rcg100", OI["blue"], "*", (-6, 6)),
    ]
    for lbl, mk, col, mkr, (dx, dy) in pts:
        pw = td5[mk]["proto_wrong_acc"]["mean"]
        pr = td5[mk]["proto_right_acc"]["mean"]
        ms = 7.2 if mkr == "*" else 4.5
        ax.scatter(pw, pr, s=ms**2, marker=mkr, color=col, edgecolor="#0F172A", lw=0.6, zorder=5)
        ax.annotate(lbl, (pw, pr), xytext=(dx, dy), textcoords="offset points", fontsize=5.1,
                    fontweight="bold" if ("RCG" in lbl or lbl in ("MLP", "+C1_fus")) else "normal", color="#0F172A")
    pw0, pr0 = td5["mlp_p64_val_wd"]["proto_wrong_acc"]["mean"], td5["mlp_p64_val_wd"]["proto_right_acc"]["mean"]
    pw1, pr1 = td5["ens_mlp_rcg100"]["proto_wrong_acc"]["mean"], td5["ens_mlp_rcg100"]["proto_right_acc"]["mean"]
    ax.annotate("", xy=(pw1 - 0.005, pr1), xytext=(pw0 + 0.005, pr0),
                arrowprops=dict(arrowstyle="-|>", color=OI["blue"], lw=1.2))
    ax.set_xlim(0.340, 0.518)
    ax.set_ylim(0.862, 0.992)
    ax.set_xlabel("Proto-Wrong Acc. (500)")
    ax.set_ylabel("Proto-Right Acc. (500)")
    ax.set_title("(a) Proto-Wrong vs. Right", pad=5)
    ax.grid(True, ls=":", lw=0.5, alpha=0.5)

    # (b) Descriptive Unique Logit Variance -- ALL 17/17 JSON CELLS!
    ax = axs[1]
    uv_items = [
        ("Ex100", "exact_t100"),
        ("Rnd100", "rand_t100"),
        ("RCG600", "rcg_t600"),
        ("LoRA-w", "lorace_wide_rcg"),
        ("DDAE-w", "ddae_wide_rcg"),
        ("C1-Rnd", "c1_rand_fused"),
        ("C1-C45", "c1_cif45k_fused"),
        ("C1-RCG", "c1_rcg_fused"),
        ("C1-GI", "c1_geninit_rcg"),
        ("VAE", "vae_in1k_elbo"),
        ("DAE vm", "dae_in1k_val_m"),
        ("DAE 25", "dae_in1k_m25"),
        ("BB2", "bb2_t100"),
        ("RCG100", "rcg_t100"),
        ("DiffC45", "diff_cif45k_t100"),
        ("DAE*vm", "dae_cif45k_val_m"),
        ("DAE*25", "dae_cif45k_m25"),
    ]
    assert set(k for _, k in uv_items) == set(d5["unique_var_no1nn"].keys())
    xu = np.arange(len(uv_items))
    rel5 = [d5["unique_var_no1nn"][k]["reliable_unique_var"] for _, k in uv_items]
    rel2 = [d2["unique_var_no1nn"][k]["reliable_unique_var"] for _, k in uv_items]
    w2 = 0.40
    ax.bar(xu - w2 / 2, rel5, width=w2, color=OI["blue"], edgecolor="#1E293B", lw=0.45, label="500: $(1{-}R^2)r_{\\text{seed}}$")
    ax.bar(xu + w2 / 2, rel2, width=w2, color=OI["green"], edgecolor="#1E293B", lw=0.45, hatch="///", label="2,000: $(1{-}R^2)r_{\\text{seed}}$")
    ax.axvline(5.5, color="#64748B", ls="--", lw=0.7)
    ax.axvline(13.5, color="#94A3B8", ls=":", lw=0.7)
    ax.text(2.5, 0.455, "Ctrls/Shared", ha="center", fontsize=5.0, color="#475569", fontweight="bold")
    ax.text(9.5, 0.455, "Pretrained", ha="center", fontsize=5.1, color=OI["blue"], fontweight="bold")
    ax.text(15.0, 0.455, "CIF*", ha="center", fontsize=5.0, color="#9A3412", fontweight="bold")
    ax.set_xticks(xu)
    ax.set_xticklabels([x[0] for x in uv_items], fontsize=4.45, rotation=50, ha="right", rotation_mode="anchor")
    ax.set_ylim(0.0, 0.50)
    ax.set_ylabel("Rel.-Wtd. Unique Var.")
    ax.set_title("(b) Unique Var. (All 17 Cells)", pad=5)

    # (c) HONEST EQUAL-FOOTING POST-HOC RT ATYPICALITY (-max_c s; positive rho = atypical items slower)
    ax = axs[2]
    at_items = [
        ("1NN In1k", "eq_nn1_in1k50k_atyp", OI["slate"]),
        ("Unc.RCG", "eq_uncond_rcg_atyp", OI["slate"]),
        ("C1-fus", "eq_c1_fused_atyp", OI["orange"]),
        ("GCM", "eq_gcm_atyp", OI["purple"]),
        ("BB2", "eq_bb2_atyp", OI["green"]),
        ("RCG100", "eq_rcg100_atyp", OI["blue"]),
        ("VAE", "eq_vae_elbo_atyp", "#EAB308"),
        ("AE", "eq_ae_atyp", OI["sky"]),
        ("Gauss5k", "eq_gauss_uncond_5k_atyp", OI["vermilion"]),
        ("1NN 5k", "eq_nn1_cif5k_atyp", OI["vermilion"]),
        ("DiffC45", "eq_diff_cif45k_atyp", "#B91C1C"),
    ]
    xt = np.arange(len(at_items))
    w3 = 0.39
    r5 = [d5["atypicality"][k]["zrt_rho"]["mean"] for _, k, _ in at_items]
    e5 = [d5["atypicality"][k]["zrt_rho"]["se"] for _, k, _ in at_items]
    r2 = [d2["atypicality"][k]["zrt_rho"]["mean"] for _, k, _ in at_items]
    e2 = [d2["atypicality"][k]["zrt_rho"]["se"] for _, k, _ in at_items]
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axvline(7.5, color="#64748B", ls="--", lw=0.7)
    for i, (_, _, col) in enumerate(at_items):
        ax.bar(xt[i] - w3 / 2, r5[i], width=w3, yerr=e5[i], color=col, edgecolor="#1E293B", lw=0.45, alpha=0.95,
               error_kw=dict(ecolor="#0F172A", lw=0.55, capsize=1.0))
        ax.bar(xt[i] + w3 / 2, r2[i], width=w3, yerr=e2[i], color=col, edgecolor="#1E293B", lw=0.45, alpha=0.55, hatch="///",
               error_kw=dict(ecolor="#0F172A", lw=0.55, capsize=1.0))
    ax.text(3.5, 0.200, "In1k / Per-Class", ha="center", fontsize=4.8, color="#475569", fontweight="bold")
    ax.text(9.0, 0.200, "In-Dom.", ha="center", fontsize=4.9, color="#B91C1C", fontweight="bold")
    ax.set_xticks(xt)
    ax.set_xticklabels([x[0] for x in at_items], fontsize=4.65, rotation=46, ha="right", rotation_mode="anchor")
    ax.set_ylim(-0.105, 0.220)
    ax.set_ylabel("Equal-Footing $z$-RT $\\rho$")
    ax.set_title("(c) Atypicality $\\to$ RT (Post Hoc)", pad=5)

    h_leg = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.55, label="500 trials (N=5)"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.55, hatch="///", label="2,000 trials (N=5)"),
    ]
    fig.tight_layout(w_pad=0.72)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.37), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.4)
    axs[2].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.37), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.4)
    _save(fig, "fig3_selection_free_mechanism")


def plot_fig4():
    from scripts.build_r16_figures import plot_fig4 as _p4
    _p4()
    import shutil
    src = os.path.join(ROOT, "figures", "cogsci27_r16", "fig4_learning_curves_and_clustering.png")
    dst = os.path.join(OUT_PNG, "fig4_learning_curves_and_clustering.png")
    if os.path.exists(src):
        shutil.copy2(src, dst)


def main():
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    print("ALL ROUND 21 FIGURES GENERATED.")


if __name__ == "__main__":
    main()
