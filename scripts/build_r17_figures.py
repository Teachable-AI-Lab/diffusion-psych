"""Round 17 Standalone Diffusion Main Paper Figures (100% programmatic from saved JSONs, Okabe-Ito, >=7 pt printed).

  - fig1_framework_and_stimuli.pdf: Shared visual pipeline (RCG 62.7M + 2x2 matched 8.95M Diffusion/MAE backbones;
    single-scale t=100 fusion & multi-scale readouts) + 4 natural-photograph domains.
  - fig2_multiscale_centerpiece.pdf: TWO-PART HEADLINE + 2x2 ATTRIBUTION:
      (a) Standalone multi-scale CE reduction vs best single scale (val-t) WITHOUT and WITH +10 biases
          across Exact, Random, Diff-CIFAR (0 ImageNet), BB2 (In1k-50k), and RCG (In1k-1.28M).
      (b) 2x2 Pretraining Attribution & Single-Scale Fusion vs. Tuned MLP (500 & 2,000 trials):
          Random t=100 & RCG t=600 add zero; MAE-CIFAR, Diff-CIFAR, MAE-In1k, BB2 t=100, and RCG t=100 all improve MLP.
      (c) Standalone normalized validation-fitted scale weights w_t (500 trials; clean ticks 100, 300, 600, 800!).
  - fig3_selection_free_mechanism.pdf: TRADE-OFF, RELIABILITY-CORRECTED UNIQUE VARIANCE, & HUMAN STRATA:
      (a) Prototype-Wrong vs. Prototype-Right Accuracy Trade-Off (500 trials): shows BOTH sides of the trade-off
          for standalone models AND how MLP + RCG t=100 breaks the trade-off (holding P-right .964 while lifting P-wrong +4.2 pts!).
      (b) Reliability-Corrected Unique Logit Variance WITHOUT 1-NN (500 & 2,000 trials): raw 1-R^2 and reliable
          component (1-R^2)*r_seed across Exact t=100, Rand t=100, RCG t=600, MAE-In1k, BB2 t=100, RCG t=100.
      (c) Human-Judgment CE Gains Across Agreement Strata (Unanimous, 90-99%, <90% Ambiguous, Mode!=Label)
          for MLP -> MLP + RCG t=100 at 500 & 2,000 trials, plus modal-accuracy & uncertainty lift.
  - fig4_learning_curves_and_clustering.pdf: Side-by-side training curves & matched 3-family unsupervised clustering.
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
from scipy.stats import t as student_t

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
OUT_PAPER = os.path.join(ROOT, "paper", "cogsci27", "figures")
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r17")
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
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.5,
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


def plot_fig1():
    fig = plt.figure(figsize=(7.0, 2.48))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44.5)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, title, tc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9", fc=fc, ec=ec, lw=1.15))
        ax.text(x + w / 2, y + h - 1.15, title, ha="center", va="top", fontsize=7.5, fontweight="bold", color=tc)

    def place_img(img, x, y, w, h, border="#CBD5E1"):
        ax.imshow(img, extent=[x, x + w, y, y + h], aspect="auto", zorder=3)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.0, zorder=4))

    ax.text(0.5, 43.9, "(a) Shared Visual Pipeline: 2x2 Unsupervised Priors, Single-Scale Fusion, & Matched Controls", fontsize=8.0, fontweight="bold", color="#0F172A", va="top")

    box(0.6, 26.8, 14.6, 14.0, "#FFF7ED", OI["vermilion"], "1. Photo $x$", "#9A3412")
    place_img(_load_in_img("jeep", 2), 4.5, 30.8, 6.8, 6.4, OI["vermilion"])
    ax.text(7.9, 28.6, "CIFAR-10H,\nImageNet, CelebA", ha="center", va="center", fontsize=7.0, color="#334155", linespacing=1.08)

    box(17.3, 26.8, 18.4, 14.0, "#EFF6FF", OI["blue"], "2. Frozen ViT", OI["blue"])
    ax.text(26.5, 36.4, "Self-supervised (0 labels)", ha="center", va="center", fontsize=6.9, color="#334155")
    ax.add_patch(FancyBboxPatch((18.5, 31.3), 16.0, 3.1, boxstyle="round,pad=0.2,rounding_size=0.5", fc="white", ec="#93C5FD", lw=0.85))
    ax.text(26.5, 32.85, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1E3A8A")
    ax.text(26.5, 28.7, "Shared by all models", ha="center", va="center", fontsize=6.9, color="#475569")

    box(37.7, 26.8, 35.8, 14.0, "#EEF2FF", OI["blue"], "3. Category-Conditional Priors (2x2 + RCG)", OI["blue"])
    ax.text(55.6, 34.3, "RCG (62.7M) & 8.95M {Diff, MAE} x {In1k, CIFAR}\nPer-class rank-8 LoRA (0 CE in training, 64 draws)\nStandalone multi-scale & single-scale ($t{=}100$) fusion",
            ha="center", va="center", fontsize=6.3, color="#1E293B", linespacing=1.24)
    ax.text(55.6, 28.5, "Plus Random-init & Exact empirical-Bayes controls", ha="center", va="center", fontsize=6.6, color="#475569")

    box(75.5, 26.8, 23.9, 14.0, "#F0FDF4", OI["green"], "4. Baselines & Fusion", "#065F46")
    ax.text(87.45, 33.4, "Exact Denoiser($t$) & KDE($t$)\nAE, PCA Subspace, GCM, LDA\nSoftmax, MLP, LDA+MLP",
            ha="center", va="center", fontsize=6.8, color="#1E293B", linespacing=1.22)

    for x0, x1 in [(15.4, 17.1), (35.9, 37.5), (73.7, 75.3)]:
        ax.annotate("", xy=(x1, 33.8), xytext=(x0, 33.8), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.2, mutation_scale=9))

    ax.text(0.5, 25.0, "(b) Natural-Photograph Stimulus Domains", fontsize=8.0, fontweight="bold", color="#0F172A", va="top")

    panels = [
        (0.6, 23.6, "1. CIFAR-10H Human", OI["blue"]),
        (25.2, 24.6, "2. 6-Pair Exceptions", OI["vermilion"]),
        (50.8, 24.6, "3. Similarity Levels", OI["green"]),
        (76.4, 23.0, "4. Celebrity Faces", OI["purple"]),
    ]
    for x, w, title, col in panels:
        ax.add_patch(FancyBboxPatch((x, 0.7), w, 21.5, boxstyle="round,pad=0.3,rounding_size=0.8", fc="#FAFAFA", ec="#CBD5E1", lw=0.85))
        ax.text(x + w / 2, 21.4, title, ha="center", va="top", fontsize=7.4, fontweight="bold", color=col)

    c_im1, c_lb1 = _load_cifar_test_img(200)
    c_im2, c_lb2 = _load_cifar_test_img(_find_cifar_vehicle_ambig())
    place_img(c_im1, 2.4, 10.6, 8.6, 8.2, OI["blue"])
    ax.text(6.7, 7.2, c_lb1, ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.10)
    place_img(c_im2, 13.8, 10.6, 8.6, 8.2, OI["blue"])
    ax.text(18.1, 7.2, c_lb2, ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.10)
    ax.text(12.4, 2.7, "511k ratings + clean RTs", ha="center", va="center", fontsize=7.0, color="#475569")

    b_imgs = [
        (_load_in_img("schooner", 1, 0), "Boat\nTyp.", OI["blue"]),
        (_load_in_img("schooner", 1, 8), "Boat\n8 px", OI["blue"]),
        (_load_in_img("jeep", 2, 0), "Car\nExc.", OI["vermilion"]),
        (_load_in_img("jeep", 2, 8), "Car\n8 px", OI["vermilion"]),
    ]
    for i, (im, lb, bd) in enumerate(b_imgs):
        xi = 26.2 + i * 5.85
        place_img(im, xi, 11.2, 5.2, 7.4, bd)
        ax.text(xi + 2.6, 7.6, lb, ha="center", va="center", fontsize=6.9, color="#1E293B", linespacing=1.06)
    ax.text(37.5, 2.7, "6 photos/cat x 1-64 passes", ha="center", va="center", fontsize=6.9, color="#475569")

    d_imgs = [
        (_load_in_img("sports_car", 0), "Easy\nCar"),
        (_load_in_img("schooner", 1), "Medium\nBoat"),
        (_load_in_img("siberian_husky", 2), "Hard\nHusky"),
    ]
    for i, (im, lb) in enumerate(d_imgs):
        xi = 51.8 + i * 7.75
        place_img(im, xi, 11.0, 6.9, 7.6, OI["green"])
        ax.text(xi + 3.45, 7.4, lb, ha="center", va="center", fontsize=6.9, color="#1E293B", linespacing=1.06)
    ax.text(63.1, 2.7, "Unlabeled visual streams", ha="center", va="center", fontsize=7.0, color="#475569")

    place_img(_load_celeba_thumb(0), 78.6, 10.8, 7.8, 7.8, OI["purple"])
    ax.text(82.5, 7.4, "Train ID\n(Set A)", ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.06)
    place_img(_load_celeba_thumb(1), 89.2, 10.8, 7.8, 7.8, OI["purple"])
    ax.text(93.1, 7.4, "Held-Out\n(Set B)", ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.06)
    ax.text(87.9, 2.7, "3:1 base rate & six-type", ha="center", va="center", fontsize=7.0, color="#475569")

    _save(fig, "fig1_framework_and_stimuli", tight=False)


def plot_fig2():
    d5 = json.load(open(os.path.join(ROOT, "results", "r17_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r17_c10_2000_complete.json")))
    m5, m2 = d5["models"], d2["models"]

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.08), gridspec_kw={"width_ratios": [1.08, 1.24, 0.90]})

    # (a) Standalone Multi-Scale CE Drop vs val-t (Exact, Rand, Diff-CIFAR, BB2, RCG)
    ax = axs[0]
    labels = ["Exact", "Rand", "Diff-\nCIF", "BB2\nIn1k", "RCG\n63M"]
    keys = ["exact", "rand_p64", "diff_cifar_p64", "bb2_p64", "rcg_p64"]
    x = np.arange(len(keys))
    w = 0.27
    g5_vw = [m5[f"{k}_val_t"]["human_ce"]["mean"] - m5[f"{k}_vw"]["human_ce"]["mean"] for k in keys]
    g5_bs = [
        (m5[f"{k}_val_t_bias"]["human_ce"]["mean"] - m5[f"{k}_vw_bias"]["human_ce"]["mean"])
        if f"{k}_vw_bias" in m5 else g5_vw[i]
        for i, k in enumerate(keys)
    ]
    g2_vw = [m2[f"{k}_val_t"]["human_ce"]["mean"] - m2[f"{k}_vw"]["human_ce"]["mean"] for k in keys]

    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.bar(x - w, g5_vw, width=w, color=OI["blue"], edgecolor="#1E293B", lw=0.6, label="500: Fitted")
    ax.bar(x, g5_bs, width=w, color=OI["sky"], edgecolor="#1E293B", lw=0.6, label="500: +10 bias")
    ax.bar(x + w, g2_vw, width=w, color=OI["green"], edgecolor="#1E293B", lw=0.6, hatch="///", label="2,000: Fitted")
    for i in (2, 3, 4):
        ax.text(x[i] + w, g2_vw[i] + 0.004, f".{int(round(g2_vw[i]*100)):02d}", ha="center", va="bottom", fontsize=6.1, color="#065F46", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.6)
    ax.set_ylim(-0.012, 0.142)
    ax.set_ylabel("Standalone CE Drop")
    ax.set_title("(a) Standalone Multi-Scale Gain", pad=5)

    # (b) 2x2 Pretraining Attribution & Single-Scale Fusion vs. Tuned MLP
    ax = axs[1]
    ens_items = [
        ("MLP+Rand 100", "ens_mlp_rand100", OI["slate"]),
        ("MLP+RCG 600", "ens_mlp_rcg600", OI["slate"]),
        ("MLP+MAE-CIF", "ens_mlp_mae_cifar_all", OI["purple"]),
        ("MLP+Diff-CIF", "ens_mlp_diff_cifar_100", OI["orange"]),
        ("MLP+MAE-In1k", "ens_mlp_mae_in1k_all", OI["purple"]),
        ("MLP+BB2 100", "ens_mlp_bb2_100", OI["green"]),
        ("MLP+RCG 100", "ens_mlp_rcg100", OI["blue"]),
        ("LDA+MLP+RCG", "ens_lda_mlp_rcg100", OI["blue"]),
    ]
    ye = np.arange(len(ens_items))
    h = 0.37
    base5 = m5["mlp_p64_val_wd"]["human_ce"]["mean"]
    base2 = m2["mlp_p64_val_wd"]["human_ce"]["mean"]
    d5_v = [base5 - m5[k]["human_ce"]["mean"] for _, k, _ in ens_items]
    d2_v = [base2 - m2[k]["human_ce"]["mean"] for _, k, _ in ens_items]
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, (_, _, col) in enumerate(ens_items):
        ax.barh(i + h / 2, d5_v[i], height=h, color=col, edgecolor="#1E293B", lw=0.55, alpha=0.95)
        ax.barh(i - h / 2, d2_v[i], height=h, color=col, edgecolor="#1E293B", lw=0.55, alpha=0.55, hatch="///")
    h_leg2b = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.6, label="500 trials"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.6, hatch="///", label="2,000 trials"),
    ]
    ax.set_yticks(ye)
    ax.set_yticklabels([x[0] for x in ens_items], fontsize=6.4)
    ax.set_xlim(-0.003, 0.039)
    ax.set_xlabel("CE Drop Below Tuned MLP")
    ax.set_title("(b) 2x2 Fusion vs. Tuned MLP", pad=5)

    # (c) Standalone Scale Weights w_t (500 trials) — CLEAN TICKS [100, 300, 600, 800]!
    ax = axs[2]
    xt = np.arange(8)
    for nm, wk, col, fmt in [
        ("RCG (63M)", "rcg_p64_all8", OI["blue"], "-o"),
        ("BB2 (9M)", "bb2_p64_all8", OI["green"], "--s"),
        ("Exact", "exact_all8", OI["slate"], ":^"),
    ]:
        wm = np.array(d5["weights"][wk]["mean"], dtype=float)
        wse = np.array(d5["weights"][wk]["se"], dtype=float)
        s = max(wm.sum(), 1e-8)
        ax.errorbar(xt, wm / s, yerr=wse / s, fmt=fmt, ms=3.3, lw=1.45, color=col, capsize=1.4, label=nm)
    ax.set_xticks([0, 2, 5, 7])
    ax.set_xticklabels(["100", "300", "600", "800"])
    ax.set_ylim(-0.03, 0.56)
    ax.set_xlabel("Noise Scale $t$")
    ax.set_ylabel("Norm. Weight $w_t$")
    ax.set_title("(c) Standalone Weights (500)", pad=5)

    fig.tight_layout(w_pad=0.95)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.48, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.2)
    axs[1].legend(handles=h_leg2b, loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.2)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.2)
    _save(fig, "fig2_multiscale_centerpiece")


def plot_fig3():
    d5 = json.load(open(os.path.join(ROOT, "results", "r17_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r17_c10_2000_complete.json")))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.08), gridspec_kw={"width_ratios": [1.10, 1.05, 1.05]})

    # (a) Prototype-Wrong vs. Prototype-Right Accuracy Trade-Off (500 trials)
    ax = axs[0]
    td5 = d5["tradeoff"]["models"]
    pts = [
        ("MAE-In1k", "mae_in1k_p64_val_m", OI["purple"], "D", (-10, 7)),
        ("Exact 100", "exact_t100", OI["slate"], "v", (5, -9)),
        ("Rand 100", "rand_p64_t100", OI["orange"], "s", (6, -3)),
        ("BB2 100", "bb2_p64_t100", OI["green"], "s", (5, 3)),
        ("RCG 100", "rcg_p64_t100", OI["blue"], "o", (-42, -3)),
        ("MLP", "mlp_p64_val_wd", OI["vermilion"], "^", (-24, -3)),
        ("MLP+RCG100", "ens_mlp_rcg100", OI["blue"], "*", (-32, 7)),
    ]
    for lbl, mk, col, mkr, (dx, dy) in pts:
        pw = td5[mk]["proto_wrong_acc"]["mean"]
        pr = td5[mk]["proto_right_acc"]["mean"]
        ms = 7.5 if mkr == "*" else 5.2
        ax.scatter(pw, pr, s=ms**2, marker=mkr, color=col, edgecolor="#0F172A", lw=0.7, zorder=5)
        ax.annotate(lbl, (pw, pr), xytext=(dx, dy), textcoords="offset points", fontsize=6.1,
                    fontweight="bold" if "RCG" in lbl or lbl == "MLP" else "normal", color="#0F172A")
    # Arrow from MLP -> MLP+RCG100 showing trade-off broken!
    pw0, pr0 = td5["mlp_p64_val_wd"]["proto_wrong_acc"]["mean"], td5["mlp_p64_val_wd"]["proto_right_acc"]["mean"]
    pw1, pr1 = td5["ens_mlp_rcg100"]["proto_wrong_acc"]["mean"], td5["ens_mlp_rcg100"]["proto_right_acc"]["mean"]
    ax.annotate("", xy=(pw1 - 0.006, pr1), xytext=(pw0 + 0.006, pr0),
                arrowprops=dict(arrowstyle="-|>", color=OI["blue"], lw=1.3))
    ax.set_xlim(0.31, 0.525)
    ax.set_ylim(0.858, 0.992)
    ax.set_xlabel("Proto-Wrong Acc. (500)")
    ax.set_ylabel("Proto-Right Acc. (500)")
    ax.set_title("(a) Proto-Wrong vs. Right", pad=5)
    ax.grid(True, ls=":", lw=0.5, alpha=0.5)

    # (b) Reliability-Corrected Unique Logit Variance WITHOUT 1-NN (500 trials)
    ax = axs[1]
    uv_items = [
        ("Exact\n100", "exact_t100"),
        ("Rand\n100", "rand_t100"),
        ("RCG\n600", "rcg_t600"),
        ("MAE\nIn1k", "mae_in1k_m25"),
        ("BB2\n100", "bb2_t100"),
        ("RCG\n100", "rcg_t100"),
    ]
    xu = np.arange(len(uv_items))
    raw5 = [d5["unique_var_no1nn"][k]["raw_unique_var"]["mean"] for _, k in uv_items]
    rel5 = [d5["unique_var_no1nn"][k]["reliable_unique_var"] for _, k in uv_items]
    rel2 = [d2["unique_var_no1nn"][k]["reliable_unique_var"] for _, k in uv_items]
    w2 = 0.27
    ax.bar(xu - w2, raw5, width=w2, color="#CBD5E1", edgecolor="#334155", lw=0.55, label="500: Raw $1{-}R^2$")
    ax.bar(xu, rel5, width=w2, color=OI["blue"], edgecolor="#1E293B", lw=0.6, label="500: Reliable")
    ax.bar(xu + w2, rel2, width=w2, color=OI["green"], edgecolor="#1E293B", lw=0.6, hatch="///", label="2,000: Reliable")
    ax.set_xticks(xu)
    ax.set_xticklabels([x[0] for x in uv_items], fontsize=6.3)
    ax.set_ylim(0.0, 0.68)
    ax.set_ylabel("Unique Logit Var. (No 1-NN)")
    ax.set_title("(b) Reliable Unique Variance", pad=5)

    # (c) Human-Judgment CE Gains Across Agreement Strata (MLP -> MLP+RCG100)
    ax = axs[2]
    strata = [
        ("Unan.\n(100%)", "unanimous"),
        ("High\n(90-99)", "high_90_99"),
        ("Ambig.\n(<90%)", "ambiguous_lt90"),
        ("Mode$\\neq$\nLabel", "hum_mode_ne_label"),
    ]
    xs = np.arange(len(strata))
    w3 = 0.34
    st5 = [
        d5["human_breakdown"]["strata_metrics"]["mlp_p64_val_wd"][sk]["human_ce"]["mean"]
        - d5["human_breakdown"]["strata_metrics"]["ens_mlp_rcg100"][sk]["human_ce"]["mean"]
        for _, sk in strata
    ]
    st2 = [
        d2["human_breakdown"]["strata_metrics"]["mlp_p64_val_wd"][sk]["human_ce"]["mean"]
        - d2["human_breakdown"]["strata_metrics"]["ens_mlp_rcg100"][sk]["human_ce"]["mean"]
        for _, sk in strata
    ]
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.bar(xs - w3 / 2, st5, width=w3, color=OI["blue"], edgecolor="#1E293B", lw=0.6, label="500 trials")
    ax.bar(xs + w3 / 2, st2, width=w3, color=OI["green"], edgecolor="#1E293B", lw=0.6, hatch="///", label="2,000 trials")
    for i in range(len(strata)):
        dx5 = -0.05 if st5[i] < st2[i] else 0.0
        ax.text(xs[i] - w3 / 2 + dx5, st5[i] + 0.0015, f".{int(round(st5[i]*1000)):03d}", ha="center", va="bottom", fontsize=5.3, color=OI["blue"], fontweight="bold")
        ax.text(xs[i] + w3 / 2, st2[i] + 0.0015, f".{int(round(st2[i]*1000)):03d}", ha="center", va="bottom", fontsize=5.3, color="#065F46", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([x[0] for x in strata], fontsize=6.3)
    ax.set_ylim(0.0, 0.068)
    ax.set_ylabel("CE Drop (MLP$\\to$+RCG100)")
    ax.set_title("(c) Gains by Human Agreement", pad=5)

    fig.tight_layout(w_pad=0.98)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.1)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.1)
    _save(fig, "fig3_selection_free_mechanism")


def plot_fig4():
    from scripts.build_r16_figures import plot_fig4 as _p4
    _p4()
    # Copy PNG into r17 folder too for visual inspection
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
    print("ALL ROUND 17 FIGURES GENERATED.")


if __name__ == "__main__":
    main()
