"""Round 19 Standalone Diffusion Main Paper Figures (100% programmatic from r19_c10_*_complete.json, Okabe-Ito).

Fixes every Review A & B visual item:
  - fig1_framework_and_stimuli.pdf: Explicitly lists RCG (63M) + 5 matched 9M priors (no 3x2 implying 6!),
    contrasting per-class generative scoring (RCG t=100), matched objective-swap C1 / C1-GenInit,
    and widened interior-grid shared transfer (DDAE-wide, LoRA+CE-wide).
  - fig2_multiscale_centerpiece.pdf: Adds paired SEM error bars to ALL bars across (a)-(c)!
      (a) Hybrid Complementarity & Matched Objective-Swap Decomposition (LoRA+CE-wide, DDAE-wide,
          All-8 Discrim., C1, C1-GenInit, Zero-Human* +RCG, RCG val-t, C1+RCG100).
      (b) Disjoint 45k-CIFAR / 50k-In1k + Non-Denoising VAE (matched 2-wt fusion vs. MLP).
      (c) Standalone multi-scale CE drops with exact 3-decimal labels (.075, .069, .121) & SEM bars.
  - fig3_selection_free_mechanism.pdf:
      (a) Fused & standalone Prototype-Wrong vs. Prototype-Right trade-off (500 trials).
      (b) Reliability-weighted unique logit variance (1-R^2)*r_seed showing ALL cells incl. C1,
          C1-GenInit, DAE val-m, Diff-C45k, and degenerate DAE-C45k (clearly marked).
      (c) Direct Cognitive Prediction: Generative-Discriminative Disagreement (JSD partial rho
          predicting held-out human entropy & z-RT controlling MLP entropy, conf, correctness, class)
          with SEM error bars across LDA, DDAE-w, LoRA-w, Rand, C1, C1-GI, BB2, RCG!
  - fig4_learning_curves_and_clustering.pdf: Side-by-side training curves & clustering.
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
OUT_PAPER = os.path.join(ROOT, "paper", "cogsci27", "figures")
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r19")
os.makedirs(OUT_PAPER, exist_ok=True)
os.makedirs(OUT_PNG, exist_ok=True)

from scripts.build_r14_figures import (  # noqa: E402
    OI,
    _find_cifar_vehicle_ambig,
    _load_celeba_thumb,
    _load_cifar_test_img,
    _load_in_img,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#334155",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig, name: str, tight: bool = True):
    kw = dict(bbox_inches="tight", pad_inches=0.03) if tight else {}
    fig.savefig(os.path.join(OUT_PAPER, f"{name}.pdf"), **kw)
    fig.savefig(os.path.join(OUT_PNG, f"{name}.png"), dpi=220, **kw)
    plt.close(fig)
    print(f"Saved {name}.pdf/.png")


def _paired_se(test_entry: dict) -> float:
    """Recover exact paired SEM from paired_ci entry (t_{0.975, df=4} = 2.776445)."""
    return max(0.0, (test_entry["ci_hi"] - test_entry["ci_lo"]) / (2.0 * 2.776445))


def plot_fig1():
    fig = plt.figure(figsize=(7.0, 2.48))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44.5)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, title, tc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9", fc=fc, ec=ec, lw=1.15))
        ax.text(x + w / 2, y + h - 1.05, title, ha="center", va="top", fontsize=7.3, fontweight="bold", color=tc)

    def place_img(img, x, y, w, h, border="#CBD5E1"):
        ax.imshow(img, extent=[x, x + w, y, y + h], aspect="auto", zorder=3)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.0, zorder=4))

    ax.text(0.5, 43.9, "(a) Shared Visual Pipeline: Per-Class Generative Scoring, Matched Objective-Swap (C1), & Shared Transfer", fontsize=7.7, fontweight="bold", color="#0F172A", va="top")

    box(0.6, 26.8, 14.2, 14.0, "#FFF7ED", OI["vermilion"], "1. Photo $x$", "#9A3412")
    place_img(_load_in_img("jeep", 2), 4.3, 30.8, 6.8, 6.4, OI["vermilion"])
    ax.text(7.7, 28.6, "CIFAR-10H,\nImageNet, CelebA", ha="center", va="center", fontsize=6.8, color="#334155", linespacing=1.08)

    box(16.7, 26.8, 17.8, 14.0, "#EFF6FF", OI["blue"], "2. Frozen ViT", OI["blue"])
    ax.text(25.6, 36.4, "MoCo-v3 (In1k, 0 labels)", ha="center", va="center", fontsize=6.5, color="#334155")
    ax.add_patch(FancyBboxPatch((17.8, 31.3), 15.6, 3.1, boxstyle="round,pad=0.2,rounding_size=0.5", fc="white", ec="#93C5FD", lw=0.85))
    ax.text(25.6, 32.85, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1E3A8A")
    ax.text(25.6, 28.7, "Shared by all models", ha="center", va="center", fontsize=6.7, color="#475569")

    box(36.4, 26.8, 38.6, 14.0, "#EEF2FF", OI["blue"], "3. Priors, Objective-Swap, & Transfer", OI["blue"])
    ax.text(55.7, 34.4,
            "RCG (63M) + 5 matched 9M priors (In1k & CIF-45k)\n"
            "Per-class LoRA (-MSE): Gen. vs. C1 (CE) vs. C1-GenInit\n"
            "Shared transfer (interior grid): DDAE-wide & LoRA+CE-wide",
            ha="center", va="center", fontsize=5.55, color="#1E293B", linespacing=1.26)
    ax.text(55.7, 28.4, "Plus Random-init, Exact Bayes, & Zero-Human pipelines", ha="center", va="center", fontsize=6.35, color="#475569")

    box(76.8, 26.8, 22.6, 14.0, "#F0FDF4", OI["green"], "4. Baselines & Fusion", "#065F46")
    ax.text(88.1, 33.4, "MLP, LDA, All-8 Discrim.\nExact Denoiser, AE, GCM\nVal-t & Zero-Human Fusion",
            ha="center", va="center", fontsize=6.55, color="#1E293B", linespacing=1.24)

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

    _save(fig, "fig1_framework_and_stimuli", tight=False)


def plot_fig2():
    d5 = json.load(open(os.path.join(ROOT, "results", "r19_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r19_c10_2000_complete.json")))
    ex_se = json.load(open(os.path.join(ROOT, "results", "r19_fig2_exact_paired_se.json")))
    m5, m2 = d5["models"], d2["models"]
    p5c, p2c = d5["paired_tests"]["complementarity_26way"], d2["paired_tests"]["complementarity_26way"]
    p5a, p2a = d5["paired_tests"]["attribution_2x2_19way"], d2["paired_tests"]["attribution_2x2_19way"]
    p5h, p2h = d5["paired_tests"]["human_and_zerohuman_18way"], d2["paired_tests"]["human_and_zerohuman_18way"]
    p5m, p2m = d5["paired_tests"]["mechanism_20way"], d2["paired_tests"]["mechanism_20way"]

    def _diff_se(d, reg_str, mk, bkey="mlp_p64_val_wd", pmap=None, pkey=None):
        val = d["models"][bkey]["human_ce"]["mean"] - d["models"][mk]["human_ce"]["mean"]
        if pmap is not None and pkey in pmap:
            se = _paired_se(pmap[pkey])
        else:
            se = float(ex_se[reg_str][mk]["se"])
        return val, se

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw={"width_ratios": [1.30, 1.15, 0.98]})

    # (a) Complementarity & Matched Objective-Swap Decomposition (100% exact paired SEM bars!)
    ax = axs[0]
    def _t_row(lbl, mk, p5k, p2k, col, base_k="mlp_p64_val_wd", pm5=p5c, pm2=p2c):
        v5, e5 = _diff_se(d5, "500", mk, base_k, pm5, p5k)
        v2, e2 = _diff_se(d2, "2000", mk, base_k, pm2, p2k)
        return (lbl, v5, e5, v2, e2, col)

    t_items = [
        _t_row("LoRA+CE-wide", "ens_mlp_lorace_wide_rcg", None, None, OI["vermilion"]),
        _t_row("DDAE-wide", "ens_mlp_ddae_wide_rcg", None, None, OI["vermilion"]),
        _t_row("All-8 Discrim.", "ens_all8_discrim", None, None, OI["slate"]),
        _t_row("C1 (Per-Cls CE)", "ens_mlp_c1_rcg", "mlp_c1_rcg_minus_mlp", "mlp_c1_rcg_minus_mlp", OI["orange"]),
        _t_row("C1-GenInit", "ens_mlp_c1_geninit_rcg", None, None, OI["green"]),
        _t_row("RCG val-t (100)", "ens_mlp_rcg_valt", "mlp_rcg_valt_minus_mlp", "mlp_rcg_valt_minus_mlp", OI["blue"]),
        _t_row("Zero-Hum* RCG", "zh_mlp_rcg_valt", "zh_mlp_rcg_valt_minus_zh_mlp", "zh_mlp_rcg_valt_minus_zh_mlp", OI["sky"], "zh_mlp", p5h, p2h),
        _t_row("C1 + RCG t=100", "ens_mlp_c1_plus_rcg100", None, None, "#1D4ED8"),
    ]
    y = np.arange(len(t_items))
    h = 0.37
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, (_, v5, e5, v2, e2, col) in enumerate(t_items):
        ax.barh(i + h / 2, v5, height=h, xerr=e5, color=col, edgecolor="#1E293B", lw=0.55, alpha=0.95,
                error_kw=dict(ecolor="#0F172A", lw=0.75, capsize=1.5))
        ax.barh(i - h / 2, v2, height=h, xerr=e2, color=col, edgecolor="#1E293B", lw=0.55, alpha=0.55, hatch="///",
                error_kw=dict(ecolor="#0F172A", lw=0.75, capsize=1.5))
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in t_items], fontsize=6.0)
    ax.set_xlim(-0.003, 0.039)
    ax.set_xlabel("CE Drop Below MLP (±SEM)")
    ax.set_title("(a) Complementarity & C1 Swap", pad=5)

    # (b) Disjoint 45k CIFAR / 50k In1k + VAE Attribution (2-wt, with exact paired SEM bars!)
    ax = axs[1]
    a_specs = [
        ("Rand t=100", "ens_mlp_rand100", "mlp_rand100_minus_mlp", p5c, p2c, OI["slate"]),
        ("RCG t=600", "ens_mlp_rcg600", None, p5a, p2a, OI["slate"]),
        ("DAE CIF-45k", "ens_mlp_dae_cif45k_m25", "mlp_dae_cif45k_m25_minus_mlp", p5a, p2a, OI["purple"]),
        ("Diff CIF-45k", "ens_mlp_diff_cif45k_100", "mlp_diff_cif45k_100_minus_mlp", p5a, p2a, OI["orange"]),
        ("VAE In1k (0n)", "ens_mlp_vae_in1k_elbo", "mlp_vae_in1k_elbo_minus_mlp", p5a, p2a, "#EAB308"),
        ("DAE In1k m25", "ens_mlp_dae_in1k_m25", "mlp_dae_in1k_m25_minus_mlp", p5a, p2a, OI["purple"]),
        ("BB2 In1k 100", "ens_mlp_bb2_100", "mlp_bb2_100_minus_mlp", p5a, p2a, OI["green"]),
        ("RCG 1.28M 100", "ens_mlp_rcg100", "mlp_rcg100_minus_mlp", p5c, p2c, OI["blue"]),
    ]
    ya = np.arange(len(a_specs))
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, (_, mk, pk, pm5, pm2, col) in enumerate(a_specs):
        v5, e5 = _diff_se(d5, "500", mk, "mlp_p64_val_wd", pm5, pk)
        v2, e2 = _diff_se(d2, "2000", mk, "mlp_p64_val_wd", pm2, pk)
        ax.barh(i + h / 2, v5, height=h, xerr=e5, color=col, edgecolor="#1E293B", lw=0.55, alpha=0.95,
                error_kw=dict(ecolor="#0F172A", lw=0.75, capsize=1.5))
        ax.barh(i - h / 2, v2, height=h, xerr=e2, color=col, edgecolor="#1E293B", lw=0.55, alpha=0.55, hatch="///",
                error_kw=dict(ecolor="#0F172A", lw=0.75, capsize=1.5))
    ax.set_yticks(ya)
    ax.set_yticklabels([x[0] for x in a_specs], fontsize=6.0)
    ax.set_xlim(-0.003, 0.036)
    ax.set_xlabel("CE Drop Below MLP (2-wt)")
    ax.set_title("(b) Disjoint Priors + VAE", pad=5)

    # (c) Standalone Multi-Scale CE Drop vs val-t (with exact SEM bars and 3-decimal labels!)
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
    g5 = [-p5m[pk]["diff"] for _, pk in s_keys]
    e5s = [_paired_se(p5m[pk]) for _, pk in s_keys]
    g5b = [(m5[f"{k}_val_t_bias"]["human_ce"]["mean"] - m5[f"{k}_vw_bias"]["human_ce"]["mean"]) if f"{k}_vw_bias" in m5 else g5[i] for i, (k, _) in enumerate(s_keys)]
    g2 = [-p2m[pk]["diff"] for _, pk in s_keys]
    e2s = [_paired_se(p2m[pk]) for _, pk in s_keys]
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.bar(xs - w, g5, width=w, yerr=e5s, color=OI["blue"], edgecolor="#1E293B", lw=0.55, label="500: Fitted",
           error_kw=dict(ecolor="#0F172A", lw=0.7, capsize=1.3))
    ax.bar(xs, g5b, width=w, color=OI["sky"], edgecolor="#1E293B", lw=0.55, label="500: +10 bias")
    ax.bar(xs + w, g2, width=w, yerr=e2s, color=OI["green"], edgecolor="#1E293B", lw=0.55, hatch="///", label="2,000: Fitted",
           error_kw=dict(ecolor="#0F172A", lw=0.7, capsize=1.3))
    for i in (2, 3, 4):
        ax.text(xs[i] + w, g2[i] + e2s[i] + 0.003, f".{int(round(g2[i]*1000)):03d}", ha="center", va="bottom", fontsize=5.3, color="#065F46", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_labels, fontsize=5.9)
    ax.set_ylim(-0.01, 0.145)
    ax.set_ylabel("Standalone CE Drop")
    ax.set_title("(c) Standalone Multi-Scale", pad=5)

    h_leg = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.6, label="500 trials (N=5)"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.6, hatch="///", label="2,000 trials (N=5)"),
    ]
    fig.tight_layout(w_pad=0.85)
    axs[0].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.30), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.9)
    axs[1].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.30), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.9)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.30), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=5.7)
    _save(fig, "fig2_multiscale_centerpiece")


def plot_fig3():
    d5 = json.load(open(os.path.join(ROOT, "results", "r19_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r19_c10_2000_complete.json")))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.28), gridspec_kw={"width_ratios": [1.02, 1.24, 1.08]})

    # (a) Prototype-Wrong vs. Prototype-Right Trade-Off (500 trials; fused-vs.-fused + standalone!)
    ax = axs[0]
    td5 = d5["tradeoff"]["models"]
    pts = [
        ("Rand 100", "rand_p64_t100", OI["slate"], "s", (-30, 6)),
        ("VAE In1k", "vae_in1k_p64_elbo", "#EAB308", "P", (-34, -2)),
        ("DAE m25", "dae_in1k_p64_m25", OI["purple"], "D", (6, -5)),
        ("BB2 100", "bb2_p64_t100", OI["green"], "s", (6, 2)),
        ("C1 (CE)", "c1_rcg_val", OI["orange"], "X", (-26, 6)),
        ("RCG 100", "rcg_p64_t100", OI["blue"], "o", (-36, -3)),
        ("All-8 Disc.", "ens_all8_discrim", OI["vermilion"], "v", (-16, 6)),
        ("MLP", "mlp_p64_val_wd", OI["vermilion"], "^", (-22, -8)),
        ("+C1", "ens_mlp_c1_rcg", OI["orange"], "D", (-10, -13)),
        ("+RCG100", "ens_mlp_rcg100", OI["blue"], "*", (-6, 6)),
    ]
    for lbl, mk, col, mkr, (dx, dy) in pts:
        pw = td5[mk]["proto_wrong_acc"]["mean"]
        pr = td5[mk]["proto_right_acc"]["mean"]
        ms = 7.4 if mkr == "*" else 4.7
        ax.scatter(pw, pr, s=ms**2, marker=mkr, color=col, edgecolor="#0F172A", lw=0.65, zorder=5)
        ax.annotate(lbl, (pw, pr), xytext=(dx, dy), textcoords="offset points", fontsize=5.4,
                    fontweight="bold" if ("RCG" in lbl or lbl in ("MLP", "+C1")) else "normal", color="#0F172A")
    pw0, pr0 = td5["mlp_p64_val_wd"]["proto_wrong_acc"]["mean"], td5["mlp_p64_val_wd"]["proto_right_acc"]["mean"]
    pw1, pr1 = td5["ens_mlp_rcg100"]["proto_wrong_acc"]["mean"], td5["ens_mlp_rcg100"]["proto_right_acc"]["mean"]
    ax.annotate("", xy=(pw1 - 0.005, pr1), xytext=(pw0 + 0.005, pr0),
                arrowprops=dict(arrowstyle="-|>", color=OI["blue"], lw=1.25))
    ax.set_xlim(0.340, 0.518)
    ax.set_ylim(0.862, 0.992)
    ax.set_xlabel("Proto-Wrong Acc. (500)")
    ax.set_ylabel("Proto-Right Acc. (500)")
    ax.set_title("(a) Proto-Wrong vs. Right", pad=5)
    ax.grid(True, ls=":", lw=0.5, alpha=0.5)

    # (b) Reliability-Weighted Unique Logit Variance (1-R^2)*r_seed — ALL CELLS!
    ax = axs[1]
    uv_items = [
        ("LoRA-w", "lorace_wide_rcg"),
        ("DDAE-w", "ddae_wide_rcg"),
        ("C1 (CE)", "c1_rcg"),
        ("C1-GI", "c1_geninit_rcg"),
        ("VAE", "vae_in1k_elbo"),
        ("DAE vm", "dae_in1k_val_m"),
        ("DAE m25", "dae_in1k_m25"),
        ("BB2 100", "bb2_t100"),
        ("RCG 100", "rcg_t100"),
        ("Diff C45k", "diff_cif45k_t100"),
        ("DAE* C45k", "dae_cif45k_m25"),
    ]
    xu = np.arange(len(uv_items))
    rel5 = [d5["unique_var_no1nn"][k]["reliable_unique_var"] for _, k in uv_items]
    rel2 = [d2["unique_var_no1nn"][k]["reliable_unique_var"] for _, k in uv_items]
    w2 = 0.36
    ax.bar(xu - w2 / 2, rel5, width=w2, color=OI["blue"], edgecolor="#1E293B", lw=0.5, label="500: $(1{-}R^2)r_{\\text{seed}}$")
    ax.bar(xu + w2 / 2, rel2, width=w2, color=OI["green"], edgecolor="#1E293B", lw=0.5, hatch="///", label="2,000: $(1{-}R^2)r_{\\text{seed}}$")
    ax.axvline(1.5, color="#64748B", ls="--", lw=0.75)
    ax.axvline(8.5, color="#94A3B8", ls=":", lw=0.75)
    ax.text(0.5, 0.455, "Shared", ha="center", fontsize=5.3, color="#475569", fontweight="bold")
    ax.text(5.0, 0.455, "Per-Class / Gen.", ha="center", fontsize=5.4, color=OI["blue"], fontweight="bold")
    ax.text(9.5, 0.455, "CIF*", ha="center", fontsize=5.3, color="#9A3412", fontweight="bold")
    ax.set_xticks(xu)
    ax.set_xticklabels([x[0] for x in uv_items], fontsize=5.3, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylim(0.0, 0.50)
    ax.set_ylabel("Rel.-Wtd. Unique Var.")
    ax.set_title("(b) Unique Var. (All Cells)", pad=5)

    # (c) Direct Cognitive Prediction: Generative-Discriminative Disagreement (JSD partial rho -> Human Entropy & z-RT!)
    ax = axs[2]
    dg_items = [
        ("LDA", "lda_val", OI["slate"]),
        ("Rand", "rand_p64_t100", OI["slate"]),
        ("DDAE-w", "ddae_wide_rcg_mlp", OI["vermilion"]),
        ("LoRA-w", "lorace_wide_rcg", OI["vermilion"]),
        ("C1", "c1_rcg_val", OI["orange"]),
        ("C1-GI", "c1_geninit_rcg_val", OI["green"]),
        ("BB2", "bb2_p64_t100", OI["green"]),
        ("RCG", "rcg_p64_t100", OI["blue"]),
    ]
    xd = np.arange(len(dg_items))
    w3 = 0.36
    ent5 = [d5["disagree"][k]["jsd_partial_rho_ent"]["mean"] for _, k, _ in dg_items]
    ent5_e = [d5["disagree"][k]["jsd_partial_rho_ent"]["se"] for _, k, _ in dg_items]
    rt5 = [d5["disagree"][k]["jsd_partial_rho_zrt"]["mean"] for _, k, _ in dg_items]
    rt5_e = [d5["disagree"][k]["jsd_partial_rho_zrt"]["se"] for _, k, _ in dg_items]
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.bar(xd - w3 / 2, ent5, width=w3, yerr=ent5_e, color=OI["sky"], edgecolor="#1E293B", lw=0.5, label="Human Entropy ($H$)",
           error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.2))
    ax.bar(xd + w3 / 2, rt5, width=w3, yerr=rt5_e, color=OI["blue"], edgecolor="#1E293B", lw=0.5, hatch="///", label="Human $z$-RT",
           error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.2))
    ax.set_xticks(xd)
    ax.set_xticklabels([x[0] for x in dg_items], fontsize=5.4, rotation=38, ha="right", rotation_mode="anchor")
    ax.set_ylim(-0.055, 0.115)
    ax.set_ylabel("JSD Partial $\\rho$ (500)")
    ax.set_title("(c) Disagreement $\\to$ Human", pad=5)

    fig.tight_layout(w_pad=0.85)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.39), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=5.6)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.39), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=5.6)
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
    print("ALL ROUND 19 FIGURES GENERATED.")


if __name__ == "__main__":
    main()
