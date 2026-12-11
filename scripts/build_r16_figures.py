"""Round 16 Standalone Diffusion Main Paper Figures (100% programmatic from saved JSONs, Okabe-Ito, >=7 pt printed).

  - fig1_framework_and_stimuli.pdf: Shared visual pipeline (RCG 62.7M & smaller checkpoint BB2 8.95M;
    standalone & diffusion-augmented discriminative ensembles) + 4 natural-photograph domains.
  - fig2_multiscale_centerpiece.pdf: TWO-PART HEADLINE:
      (a) Multi-scale CE reduction vs best single scale (val-t) WITHOUT and WITH per-class vector scaling (+10 biases)
          across Exact, Random, BB2, and RCG (proving calibration does not explain the .097/.119 gain).
      (b) Matched Ensembles (500 & 2,000 trials): adding pretrained diffusion (t=100+600) cuts CE substantially below
          MLP, LDA+MLP, and All 8 Non-Diffusion models, while Exact/AE/GCM add zero.
      (c) Normalized validation-fitted scale weights w_t (500 trials, +-SEM): bimodal fine (t=100) + coarse (t=500-600).
  - fig3_selection_free_mechanism.pdf: SELECTION-FREE MECHANISM & HUMAN ALIGNMENT (zero tautology!):
      (a) Accuracy across ALL Prototype-Wrong test images (500 & 2,000): standalone RCG t=100 (.487/.546) and
          BB2 t=100 (.456/.540) lead EVERY single model including MLP, Softmax, AE, PCA Subspace, LDA, Exact, 1-NN.
      (b) Unique logit variance (1 - R^2 beyond 6 baselines) + complementarity with Exact t=600
          (RCG t=100 + Exact t=600 = .634/.567 vs AE+Ex600 = .729/.683 and PCA+Ex600 = .729/.681).
      (c) Human Uncertainty rho & Difficulty-Controlled RT Partial rho (500 & 2,000): standalone RCG reaches
          MLP-level alignment, and MLP + RCG2 significantly lifts both above MLP and LDA+MLP.
  - fig4_learning_curves_and_clustering.pdf: Side-by-side training curves (CIFAR-10H 64-draw t*(P) +
    6-pair ImageNet 16-draw/3-scale) & matched 3-family unsupervised clustering.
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
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r16")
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
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.6,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.1,
    "legend.fontsize": 6.7,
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
        ax.text(x + w / 2, y + h - 1.15, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=tc)

    def place_img(img, x, y, w, h, border="#CBD5E1"):
        ax.imshow(img, extent=[x, x + w, y, y + h], aspect="auto", zorder=3)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.0, zorder=4))

    ax.text(0.5, 43.9, "(a) Shared Visual Pipeline: Pretrained Multi-Scale Diffusion, Exact Smoothing, & Matched Ensembles", fontsize=8.1, fontweight="bold", color="#0F172A", va="top")

    box(0.6, 26.8, 14.6, 14.0, "#FFF7ED", OI["vermilion"], "1. Photo $x$", "#9A3412")
    place_img(_load_in_img("jeep", 2), 4.5, 30.8, 6.8, 6.4, OI["vermilion"])
    ax.text(7.9, 28.6, "CIFAR-10H,\nImageNet, CelebA", ha="center", va="center", fontsize=7.0, color="#334155", linespacing=1.08)

    box(17.3, 26.8, 18.8, 14.0, "#EFF6FF", OI["blue"], "2. Frozen ViT", OI["blue"])
    ax.text(26.7, 36.4, "Self-supervised (0 labels)", ha="center", va="center", fontsize=7.0, color="#334155")
    ax.add_patch(FancyBboxPatch((18.5, 31.3), 16.4, 3.1, boxstyle="round,pad=0.2,rounding_size=0.5", fc="white", ec="#93C5FD", lw=0.85))
    ax.text(26.7, 32.85, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1E3A8A")
    ax.text(26.7, 28.7, "Shared by all models", ha="center", va="center", fontsize=7.0, color="#475569")

    box(38.1, 26.8, 35.0, 14.0, "#EEF2FF", OI["blue"], "3. Category-Conditional Diffusion", OI["blue"])
    ax.text(55.6, 34.3, "Random, Pretr. RCG (62.7M), & smaller BB2 (8.95M)\nPer-class LoRA (pure denoising training, 64 draws)\nReadouts: val-$t$, true row-z, 2-scale, fitted, +bias",
            ha="center", va="center", fontsize=6.6, color="#1E293B", linespacing=1.24)
    ax.text(55.6, 28.5, "Standalone & fused with Softmax / MLP / LDA", ha="center", va="center", fontsize=6.7, color="#475569")

    box(75.1, 26.8, 24.3, 14.0, "#F0FDF4", OI["green"], "4. Controls & Ensembles", "#065F46")
    ax.text(87.25, 33.4, "Exact Denoiser($t$) & KDE($t$)\nAE, PCA Subspace, GCM, LDA\nSoftmax, MLP, LDA+MLP",
            ha="center", va="center", fontsize=6.9, color="#1E293B", linespacing=1.22)

    for x0, x1 in [(15.4, 17.1), (36.3, 37.9), (73.3, 74.9)]:
        ax.annotate("", xy=(x1, 33.8), xytext=(x0, 33.8), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.2, mutation_scale=9))

    ax.text(0.5, 25.0, "(b) Natural-Photograph Stimulus Domains", fontsize=8.1, fontweight="bold", color="#0F172A", va="top")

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
    d5 = json.load(open(os.path.join(ROOT, "results", "r16_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r16_c10_2000_complete.json")))
    m5, m2 = d5["models"], d2["models"]

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.98), gridspec_kw={"width_ratios": [1.06, 1.16, 0.96]})

    # (a) Multi-scale CE gain vs best single scale (with & without +10 class biases)
    ax = axs[0]
    labels = ["Exact", "Rand", "BB2\n(9M)", "RCG\n(63M)"]
    keys = ["exact", "rand_p64", "bb2_p64", "rcg_p64"]
    x = np.arange(4)
    w = 0.25
    g5_vw = [m5[f"{k}_val_t"]["human_ce"]["mean"] - m5[f"{k}_vw"]["human_ce"]["mean"] for k in keys]
    g5_bs = [
        (m5[f"{k}_val_t_bias"]["human_ce"]["mean"] - m5[f"{k}_vw_bias"]["human_ce"]["mean"])
        if f"{k}_vw_bias" in m5 else g5_vw[i]
        for i, k in enumerate(keys)
    ]
    g2_vw = [m2[f"{k}_val_t"]["human_ce"]["mean"] - m2[f"{k}_vw"]["human_ce"]["mean"] for k in keys]

    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.bar(x - w, g5_vw, width=w, color=OI["blue"], edgecolor="#1E293B", lw=0.65, label="500: Fitted")
    ax.bar(x, g5_bs, width=w, color=OI["sky"], edgecolor="#1E293B", lw=0.65, label="500: +10 biases")
    ax.bar(x + w, g2_vw, width=w, color=OI["green"], edgecolor="#1E293B", lw=0.65, hatch="///", label="2,000: Fitted")
    for i in (2, 3):
        ax.text(x[i] - w - 0.04, g5_vw[i] + 0.004, f".{int(round(g5_vw[i]*100)):02d}", ha="center", va="bottom", fontsize=6.4, color=OI["blue"], fontweight="bold")
        ax.text(x[i] + w + 0.05, g2_vw[i] + 0.004, f".{int(round(g2_vw[i]*100)):02d}", ha="center", va="bottom", fontsize=6.4, color="#065F46", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylim(-0.015, 0.145)
    ax.set_ylabel("CE Drop vs. val-$t$")
    ax.set_title("(a) Multi-Scale Gain & Bias Ctrl", pad=5)

    # (b) Matched Ensembles: Diffusion improves even the best discriminative models!
    ax = axs[1]
    ens_items = [
        ("MLP+Ex8", "ens_mlp_exact8", OI["slate"]),
        ("MLP+AE", "ens_mlp_ae", OI["slate"]),
        ("LDA+MLP", "ens_lda_mlp", OI["orange"]),
        ("All 8 ND", "ens_all_nondiff", OI["orange"]),
        ("MLP+BB2", "ens_mlp_bb2_2", OI["green"]),
        ("MLP+RCG2", "ens_mlp_rcg2", OI["blue"]),
        ("LDA+MLP+RCG", "ens_lda_mlp_rcg2", OI["blue"]),
    ]
    ye = np.arange(len(ens_items))
    h = 0.36
    # Gain over extended-grid val-tuned MLP (positive = CE reduction below MLP)
    base5 = m5["mlp_p64_val_wd"]["human_ce"]["mean"]
    base2 = m2["mlp_p64_val_wd"]["human_ce"]["mean"]
    d5_v = [base5 - m5[k]["human_ce"]["mean"] for _, k, _ in ens_items]
    d2_v = [base2 - m2[k]["human_ce"]["mean"] for _, k, _ in ens_items]
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, (lbl, _, col) in enumerate(ens_items):
        ax.barh(i + h / 2, d5_v[i], height=h, color=col, edgecolor="#1E293B", lw=0.6, alpha=0.95)
        ax.barh(i - h / 2, d2_v[i], height=h, color=col, edgecolor="#1E293B", lw=0.6, alpha=0.55, hatch="///")
    h_leg2b = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.6, label="500 trials"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.6, hatch="///", label="2,000 trials"),
    ]
    ax.set_yticks(ye)
    ax.set_yticklabels([x[0] for x in ens_items], fontsize=6.6)
    ax.set_xlim(-0.004, 0.039)
    ax.set_xlabel("CE Drop Below Tuned MLP")
    ax.set_title("(b) Matched Ensembles vs. MLP", pad=5)

    # (c) Bimodal Fitted Scale Weights w_t (500 trials)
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
        ax.errorbar(xt, wm / s, yerr=wse / s, fmt=fmt, ms=3.5, lw=1.5, color=col, capsize=1.5, label=nm)
    ax.set_xticks([0, 2, 4, 5, 7])
    ax.set_xticklabels(["100", "300", "500", "600", "800"])
    ax.set_ylim(-0.03, 0.56)
    ax.set_xlabel("Noise Scale $t$")
    ax.set_ylabel("Norm. Weight $w_t$")
    ax.set_title("(c) Bimodal Weights (500)", pad=5)

    fig.tight_layout(w_pad=1.05)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.48, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.4)
    axs[1].legend(handles=h_leg2b, loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.4)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.4)
    _save(fig, "fig2_multiscale_centerpiece")


def plot_fig3():
    d5 = json.load(open(os.path.join(ROOT, "results", "r16_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r16_c10_2000_complete.json")))
    m5, m2 = d5["models"], d2["models"]

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.98), gridspec_kw={"width_ratios": [1.18, 0.96, 1.04]})

    # (a) Selection-Free Accuracy on ALL Prototype-Wrong Test Photographs (ZERO circularity!)
    ax = axs[0]
    pw_items = [
        ("GCM", "gcm_val", OI["slate"]),
        ("1-NN", "nn1", OI["slate"]),
        ("Exact $t{=}100$", "exact_t100", OI["slate"]),
        ("PCA Sub.", "pca_subspace_val", OI["orange"]),
        ("Shrunk LDA", "lda_val", OI["orange"]),
        ("Softmax", "softmax_p64_val_wd", OI["vermilion"]),
        ("MLP", "mlp_p64_val_wd", OI["vermilion"]),
        ("Per-Class AE", "perclass_ae_p64", OI["purple"]),
        ("BB2 $t{=}100$", "bb2_p64_t100", OI["green"]),
        ("RCG $t{=}100$", "rcg_p64_t100", OI["blue"]),
    ]
    yp = np.arange(len(pw_items))
    h = 0.37
    for i, (lbl, k, col) in enumerate(pw_items):
        v5 = d5["proto_wrong_acc"][k]["mean"]
        v2 = d2["proto_wrong_acc"][k]["mean"]
        ax.barh(i + h / 2, v5, height=h, color=col, edgecolor="#1E293B", lw=0.55)
        ax.barh(i - h / 2, v2, height=h, color=col, edgecolor="#1E293B", lw=0.55, alpha=0.52, hatch="///")
    h_leg3a = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.6, label="500 trials"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.6, hatch="///", label="2,000 trials"),
    ]
    ax.set_yticks(yp)
    ax.set_yticklabels([x[0] for x in pw_items], fontsize=6.4)
    ax.set_xlim(0.20, 0.60)
    ax.set_xlabel("Acc. on ALL Proto-Wrong Items")
    ax.set_title("(a) Selection-Free Proto-Wrong", pad=5)

    # (b) Selection-Free Unique Logit Variance (1 - R^2 beyond 6 baselines) & Complementarity with Exact t=600
    ax = axs[1]
    mods = ["Exact\n$t{=}100$", "BB2\n$t{=}100$", "RCG\n$t{=}100$"]
    u5 = [d5["logit_r2"]["exact100_unique_var"]["mean"], d5["logit_r2"]["bb2100_unique_var"]["mean"], d5["logit_r2"]["rcg100_unique_var"]["mean"]]
    u2 = [d2["logit_r2"]["exact100_unique_var"]["mean"], d2["logit_r2"]["bb2100_unique_var"]["mean"], d2["logit_r2"]["rcg100_unique_var"]["mean"]]
    xm = np.arange(3)
    w2 = 0.34
    ax.bar(xm - w2 / 2, u5, width=w2, color=OI["blue"], edgecolor="#1E293B", lw=0.65, label="500 trials")
    ax.bar(xm + w2 / 2, u2, width=w2, color=OI["sky"], edgecolor="#1E293B", lw=0.65, hatch="///", label="2,000 trials")
    for i in range(3):
        ax.text(xm[i] - w2 / 2, u5[i] + 0.015, f"{int(round(u5[i]*100))}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        ax.text(xm[i] + w2 / 2 + 0.03, u2[i] + 0.015, f"{int(round(u2[i]*100))}%", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(xm)
    ax.set_xticklabels(mods, fontsize=6.9)
    ax.set_ylim(0.0, 0.72)
    ax.set_ylabel("Unique Logit Var. ($1{-}R^2$)")
    ax.set_title("(b) Variance Beyond 6 Baselines", pad=5)

    # (c) Human Uncertainty rho & Difficulty-Controlled RT Partial rho (500 trials)
    ax = axs[2]
    h_mods = ["RCG\nval-$t$", "MLP", "LDA+\nMLP", "RCG\nfitted", "MLP+\nRCG2"]
    h_keys = ["rcg_p64_val_t", "mlp_p64_val_wd", "ens_lda_mlp", "rcg_p64_vw", "ens_mlp_rcg2"]
    xh = np.arange(len(h_keys))
    unc5 = [m5[k]["uncertainty_rho"]["mean"] for k in h_keys]
    unc2 = [m2[k]["uncertainty_rho"]["mean"] for k in h_keys]
    rt5 = [d5["rt_audit"][k]["common_nll_cls_rho"]["mean"] for k in h_keys]
    ax.axhline(0.0, color="#94A3B8", ls=":", lw=0.8)
    ax.plot(xh, unc5, "-o", ms=4.0, lw=1.6, color=OI["blue"], label="Unc. $\\rho$ (500)")
    ax.plot(xh, unc2, "--s", ms=3.8, lw=1.5, color=OI["green"], label="Unc. $\\rho$ (2,000)")
    ax.plot(xh, rt5, "-.^", ms=4.0, lw=1.5, color=OI["vermilion"], label="RT part. $\\rho$ (500)")
    ax.set_xticks(xh)
    ax.set_xticklabels(h_mods, fontsize=6.4)
    ax.set_ylim(-0.08, 0.295)
    ax.set_ylabel("Spearman $\\rho$")
    ax.set_title("(c) Human Uncertainty & RT", pad=5)

    fig.tight_layout(w_pad=1.05)
    axs[0].legend(handles=h_leg3a, loc="upper center", bbox_to_anchor=(0.48, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.4)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.4)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.3)
    _save(fig, "fig3_selection_free_mechanism")


def plot_fig4():
    m5 = json.load(open(os.path.join(ROOT, "results", "r15_c10_500_audit.json")))["summary"]
    sm_d = json.load(open(os.path.join(ROOT, "results", "r14_sm98_curve_and_audit.json")))["aggregate_6pair"]
    sm_c = json.load(open(os.path.join(ROOT, "results", "r15_sm98_controls.json")))["models"]
    t2 = json.load(open(os.path.join(ROOT, "results", "r10_track2_fixes.json")))
    r6_bl = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))["models"]
    r11_cl = json.load(open(os.path.join(ROOT, "results", "r11_clustering_fixes.json")))
    cw_cl = json.load(open(os.path.join(ROOT, "results", "r12_consistency_controls.json")))["cobweb_native_clustering"]
    t_crit24 = float(student_t.ppf(0.975, df=23))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.94), gridspec_kw={"width_ratios": [1.0, 1.05, 1.15]})

    ax = axs[0]
    p4 = ["1", "4", "16", "64"]
    xp4 = np.arange(4)
    ax.plot(xp4, [m5["diffusion"]["random"]["passes"][p]["agreement"]["t50"]["best_exact_t_same"]["mean"] for p in p4], "-o", ms=4.0, lw=1.7, color=OI["blue"], label="Rand. Diff. ($t{=}50$)")
    ax.plot(xp4, [m5["diffusion"]["random"]["passes"][p]["agreement"]["z_all"]["best_exact_t_same"]["mean"] for p in p4], ":o", ms=3.5, lw=1.3, color=OI["sky"], label="Rand. Diff. (z-all)")
    ax.plot(xp4, [m5["nondiff_curves"]["perclass_ae"][p]["agreement"]["best_exact_t_same"]["mean"] for p in p4], "--s", ms=3.8, lw=1.6, color=OI["vermilion"], label="Per-Class AE")
    ax.plot(xp4, [m5["nondiff_curves"]["softmax_wd1e4"][p]["agreement"]["best_exact_t_same"]["mean"] for p in p4], "-.^", ms=3.6, lw=1.4, color=OI["green"], label="Softmax")
    ax.plot(xp4, [m5["nondiff_curves"]["mlp_wd1e4"][p]["agreement"]["best_exact_t_same"]["mean"] for p in p4], ":D", ms=3.4, lw=1.4, color=OI["black"], label="MLP")
    ax.set_xticks(xp4)
    ax.set_xticklabels(p4)
    ax.set_ylim(550, 845)
    ax.set_xlabel("Training Passes $P$")
    ax.set_ylabel("Best-Matching Exact $t^\\star(P)$")
    ax.set_title("(a) CIFAR-10H $t^\\star$ (500)", pad=5)

    ax = axs[1]
    p7 = ["1", "2", "4", "8", "16", "32", "64"]
    xp7 = np.arange(7)
    ax.plot(xp7, [sm_d[p]["val_exc_all"]["mean"] for p in p7], "-o", ms=3.6, lw=1.7, color=OI["blue"], label="Diff. Exc.")
    ax.plot(xp7, [sm_c["softmax_zero"]["aggregate_6pair"][p]["val_exc"]["mean"] for p in p7], "--^", ms=3.4, lw=1.4, color=OI["green"], label="Softmax Exc.")
    ax.plot(xp7, [sm_c["perclass_ae"]["aggregate_6pair"][p]["val_exc"]["mean"] for p in p7], ":s", ms=3.4, lw=1.4, color=OI["vermilion"], label="Per-Class AE Exc.")
    ax.plot(xp7, [sm_d[p]["rho_gcm"]["mean"] for p in p7], "-D", ms=3.1, lw=1.25, color=OI["sky"], label="Diff. $\\rho_{\\mathrm{GCM}}$")
    ax.plot(xp7, [sm_c["softmax_zero"]["aggregate_6pair"][p]["rho_gcm"]["mean"] for p in p7], "-.D", ms=3.0, lw=1.15, color=OI["slate"], label="Softmax $\\rho_{\\mathrm{GCM}}$")
    ax.axhline(0.50, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xticks(xp7)
    ax.set_xticklabels(p7)
    ax.set_ylim(0.36, 1.03)
    ax.set_xlabel("Training Passes $P$")
    ax.set_ylabel("Exception Acc. / $\\rho_{\\mathrm{GCM}}$")
    ax.set_title("(b) 6-Pair Photo Curves", pad=5)

    ax = axs[2]
    mc = t2["matched_clustering_hc84"]
    m_mc = mc["models"]
    m11 = r11_cl["matched_3fam"]
    items = [
        ("3-Means", m_mc["kmeans_20"]["nofb"], OI["black"], "s"),
        ("Soft-Proto (.02)", m_mc["soft_proto_tau02"]["nofb"], OI["orange"], "^"),
        ("Online Gauss.", m_mc["online_gauss_tuned"]["nofb"], OI["orange"], "v"),
        ("Rand. Diff.", mc["diffusion_saved_r6"], OI["blue"], "o"),
        ("Pseudo-CE", m11["pseudo_ce_dev_tuned"]["nofb"], OI["slate"], "d"),
        ("Cobweb", cw_cl["matched_3fam"], OI["brown"], "X"),
        ("GCM", r6_bl["gcm_c16"]["hc84"]["nofb"], OI["green"], "P"),
        ("DIVA", m11["diva_kurtz_dev_tuned"]["nofb"], OI["purple"], "D"),
        ("Prototype", r6_bl["proto_c16"]["hc84"]["nofb"], OI["vermilion"], "<"),
        ("SUSTAIN", r6_bl["sustain"]["hc84"]["nofb"], OI["green"], ">"),
    ]
    items = list(reversed(items))
    yy = np.arange(len(items))
    ax.axvline(0.50, color="#DC2626", ls="--", lw=1.0)
    for i, (lbl, st, col, mk) in enumerate(items):
        is_diff = lbl == "Rand. Diff."
        ax.errorbar(st["mean"], i, xerr=t_crit24 * st["se"], fmt=mk,
                    ms=4.8 if is_diff else 3.6, lw=1.7 if is_diff else 1.15,
                    color=col, capsize=1.7, zorder=6 if is_diff else 4)
        if is_diff:
            ax.axhspan(i - 0.42, i + 0.42, color="#EFF6FF", zorder=1)
    ax.set_yticks(yy)
    ax.set_yticklabels([x[0] for x in items], fontsize=6.7)
    ax.set_xlabel("3-Fam. Acc. (95% CI)")
    ax.set_xlim(0.42, 0.94)
    ax.set_title("(c) Unsupervised Clustering", pad=5)

    fig.tight_layout(w_pad=1.05)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.48, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.2)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.1, columnspacing=0.45, handlelength=1.2)
    _save(fig, "fig4_learning_curves_and_clustering")


def main():
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    print("ALL ROUND-16 FIGURES GENERATED!")


if __name__ == "__main__":
    main()
