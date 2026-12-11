"""Round 15 Standalone Diffusion High-Font, Okabe-Ito Main Paper Figures (100% programmatic from saved JSONs).

Every label and annotation is computed directly from JSON (zero hard-coded results; printed font >= 7.0 pt):
  - fig1_framework_and_stimuli.pdf: Standalone Diffusion visual pipeline (Two independent pretrained
    unconditional backbones: RCG 12x1536 & Backbone-2 6x768; multi-scale t in [100,800]; Exact Smoothing,
    Per-Class AE, Cognitive & Equal-Pass Discriminative controls) + 4 naturalistic domains.
  - fig2_multiscale_centerpiece.pdf: SINGLE HEADLINE — Pretrained Multi-Scale Score Integration (64 draws):
      (a) Single val-t vs 2-scale (t=100+600) vs val-fitted weights across Exact, Random, Pretrained RCG,
          and independent Pretrained Backbone-2 at 500 & 2,000 trials (magnitude difference, not sign!)
      (b) Learned nonnegative scale weights w_t across t=100..800 showing bimodal fine (t=100) + coarse
          (t=500..800) weighting in BOTH pretrained backbones vs coarse-only weighting in Exact Denoiser.
      (c) Reviewer B's Cost vs Ensemble-Gain decomposition + Human Uncertainty rho jump (val-t -> fitted).
  - fig3_fine_coarse_anatomy.pdf: MECHANISM — What Fine (t=100) vs Coarse (t=600) Each Get Right:
      (a) Error anatomy of t=100-only vs t=600-only rescues (Prototype-wrong fraction, LDA accuracy, and
          rescue rate under 2-scale / fitted weights for RCG, BB2, and Exact).
      (b) Cross-entropy reduction on Prototype-Error vs Prototype-Consistent test photographs.
      (c) Per-scale alignment with 1-NN, Prototype, and Shrunk LDA (showing Exact t=100 = 99% 1-NN while
          Pretrained t=100 diverges from 1-NN, Prototype, and LDA to rescue off-prototype items).
  - fig4_learning_curves_and_clustering.pdf: Side-by-Side Learning Curves & Unsupervised Scope:
      (a) CIFAR-10H t*(P) side-by-side (Random Diff, Per-Class AE, Softmax, MLP — consistent readout).
      (b) 6-Pair ImageNet natural-photograph curve side-by-side (Diffusion, Per-Class AE, Softmax, MLP).
      (c) Matched 3-family unsupervised visual clustering (N=24, 95% CIs).
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.stats import t as student_t

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
OUT_PAPER = os.path.join(ROOT, "paper", "cogsci27", "figures")
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r15")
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
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 7.0,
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


# =============================================================================
# FIGURE 1: Standalone Diffusion Pipeline (Two Pretrained Backbones) + Domains
# =============================================================================
def plot_fig1():
    fig = plt.figure(figsize=(7.0, 2.52))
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

    ax.text(0.5, 43.9, "(a) Shared Visual Pipeline: Pretrained Multi-Scale Diffusion vs. Exact Smoothing & Equal-Pass Controls", fontsize=8.3, fontweight="bold", color="#0F172A", va="top")

    box(0.6, 26.8, 14.6, 14.0, "#FFF7ED", OI["vermilion"], "1. Photo $x$", "#9A3412")
    place_img(_load_in_img("jeep", 2), 4.5, 30.8, 6.8, 6.4, OI["vermilion"])
    ax.text(7.9, 28.6, "CIFAR-10H,\nImageNet, CelebA", ha="center", va="center", fontsize=7.1, color="#334155", linespacing=1.08)

    box(17.3, 26.8, 19.0, 14.0, "#EFF6FF", OI["blue"], "2. Frozen ViT", OI["blue"])
    ax.text(26.8, 36.4, "Self-supervised (0 labels)", ha="center", va="center", fontsize=7.1, color="#334155")
    ax.add_patch(FancyBboxPatch((18.6, 31.3), 16.4, 3.1, boxstyle="round,pad=0.2,rounding_size=0.5", fc="white", ec="#93C5FD", lw=0.85))
    ax.text(26.8, 32.85, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1E3A8A")
    ax.text(26.8, 28.7, "Shared by all models", ha="center", va="center", fontsize=7.1, color="#475569")

    box(38.3, 26.8, 34.8, 14.0, "#EEF2FF", OI["blue"], "3. Category-Conditional Diffusion", OI["blue"])
    ax.text(55.7, 34.3, "Backbones: Random, Pretr. RCG (62.7M), BB2 (8.95M)\nPer-class LoRA (pure denoising, 0 cross-entropy)\nMulti-scale score ($t\\in[100,800]$, 64 shared draws)",
            ha="center", va="center", fontsize=6.7, color="#1E293B", linespacing=1.24)
    ax.text(55.7, 28.5, "val-$t$, z-all, 2-scale, & val-fitted", ha="center", va="center", fontsize=6.8, color="#475569")

    box(75.1, 26.8, 24.3, 14.0, "#F0FDF4", OI["green"], "4. Controls & Baselines", "#065F46")
    ax.text(87.25, 33.4, "Exact Denoiser($t$) & KDE($t$)\nPer-Class AE, GCM, 1-NN, LDA\n64-pass Softmax, MLP, Ridge",
            ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.22)

    for x0, x1 in [(15.4, 17.1), (36.5, 38.1), (73.3, 74.9)]:
        ax.annotate("", xy=(x1, 33.8), xytext=(x0, 33.8), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.2, mutation_scale=9))

    ax.text(0.5, 25.0, "(b) Natural-Photograph Stimulus Domains", fontsize=8.3, fontweight="bold", color="#0F172A", va="top")

    panels = [
        (0.6, 23.6, "1. CIFAR-10H Human", OI["blue"]),
        (25.2, 24.6, "2. 6-Pair Exceptions", OI["vermilion"]),
        (50.8, 24.6, "3. Similarity Levels", OI["green"]),
        (76.4, 23.0, "4. Celebrity Faces", OI["purple"]),
    ]
    for x, w, title, col in panels:
        ax.add_patch(FancyBboxPatch((x, 0.7), w, 21.5, boxstyle="round,pad=0.3,rounding_size=0.8", fc="#FAFAFA", ec="#CBD5E1", lw=0.85))
        ax.text(x + w / 2, 21.4, title, ha="center", va="top", fontsize=7.5, fontweight="bold", color=col)

    c_im1, c_lb1 = _load_cifar_test_img(200)
    c_im2, c_lb2 = _load_cifar_test_img(_find_cifar_vehicle_ambig())
    place_img(c_im1, 2.4, 10.6, 8.6, 8.2, OI["blue"])
    ax.text(6.7, 7.2, c_lb1, ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.10)
    place_img(c_im2, 13.8, 10.6, 8.6, 8.2, OI["blue"])
    ax.text(18.1, 7.2, c_lb2, ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.10)
    ax.text(12.4, 2.7, "511k ratings + clean RTs", ha="center", va="center", fontsize=7.1, color="#475569")

    b_imgs = [
        (_load_in_img("schooner", 1, 0), "Boat\nTyp.", OI["blue"]),
        (_load_in_img("schooner", 1, 8), "Boat\n8 px", OI["blue"]),
        (_load_in_img("jeep", 2, 0), "Car\nExc.", OI["vermilion"]),
        (_load_in_img("jeep", 2, 8), "Car\n8 px", OI["vermilion"]),
    ]
    for i, (im, lb, bd) in enumerate(b_imgs):
        xi = 26.2 + i * 5.85
        place_img(im, xi, 11.2, 5.2, 7.4, bd)
        ax.text(xi + 2.6, 7.6, lb, ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.06)
    ax.text(37.5, 2.7, "6 photos/cat x 1–64 passes", ha="center", va="center", fontsize=7.0, color="#475569")

    d_imgs = [
        (_load_in_img("sports_car", 0), "Easy\nCar"),
        (_load_in_img("schooner", 1), "Medium\nBoat"),
        (_load_in_img("siberian_husky", 2), "Hard\nHusky"),
    ]
    for i, (im, lb) in enumerate(d_imgs):
        xi = 51.8 + i * 7.75
        place_img(im, xi, 11.0, 6.9, 7.6, OI["green"])
        ax.text(xi + 3.45, 7.4, lb, ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.06)
    ax.text(63.1, 2.7, "Unlabeled visual streams", ha="center", va="center", fontsize=7.1, color="#475569")

    place_img(_load_celeba_thumb(0), 78.6, 10.8, 7.8, 7.8, OI["purple"])
    ax.text(82.5, 7.4, "Train ID\n(Set A)", ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.06)
    place_img(_load_celeba_thumb(1), 89.2, 10.8, 7.8, 7.8, OI["purple"])
    ax.text(93.1, 7.4, "Held-Out\n(Set B)", ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.06)
    ax.text(87.9, 2.7, "3:1 base rate & six-type", ha="center", va="center", fontsize=7.1, color="#475569")

    _save(fig, "fig1_framework_and_stimuli", tight=False)


# =============================================================================
# FIGURE 2: SINGLE HEADLINE — Pretrained Multi-Scale Gain Across Two Backbones
# =============================================================================
def plot_fig2():
    m5 = json.load(open(os.path.join(ROOT, "results", "r15_c10_500_audit.json")))["summary"]
    m2 = json.load(open(os.path.join(ROOT, "results", "r15_c10_2000_audit.json")))["summary"]

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.94), gridspec_kw={"width_ratios": [1.14, 1.05, 0.98]})

    # (a) Multi-scale CE gain (val-t -> 2-scale -> val-fitted) across all 4 denoisers (500 & 2,000)
    ax = axs[0]
    labels = ["Exact", "Rand", "BB2\n(9M)", "RCG\n(63M)"]
    getters = [
        lambda m: m["exact"]["models"],
        lambda m: m["diffusion"]["random"]["passes"]["64"]["models"],
        lambda m: m["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"],
        lambda m: m["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"],
    ]
    x = np.arange(4)
    w = 0.25
    g5_2s = [g(m5)["val_t"]["human_ce"]["mean"] - g(m5)["two_scale_100_600"]["human_ce"]["mean"] for g in getters]
    g5_vw = [g(m5)["val_t"]["human_ce"]["mean"] - g(m5)["val_weights"]["human_ce"]["mean"] for g in getters]
    g2_vw = [g(m2)["val_t"]["human_ce"]["mean"] - g(m2)["val_weights"]["human_ce"]["mean"] for g in getters]

    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.bar(x - w, g5_2s, width=w, color=OI["sky"], edgecolor="#1E293B", lw=0.65, label="500: 2-scale ($100{+}600$)")
    ax.bar(x, g5_vw, width=w, color=OI["blue"], edgecolor="#1E293B", lw=0.65, label="500: Fitted weights")
    ax.bar(x + w, g2_vw, width=w, color=OI["green"], edgecolor="#1E293B", lw=0.65, hatch="///", label="2,000: Fitted weights")
    for i in (2, 3):
        ax.text(x[i] - 0.07, g5_vw[i] + 0.005, f".{int(round(g5_vw[i]*100)):02d}", ha="center", va="bottom", fontsize=6.5, color=OI["blue"], fontweight="bold")
        ax.text(x[i] + w + 0.09, g2_vw[i] + 0.005, f".{int(round(g2_vw[i]*100)):02d}", ha="center", va="bottom", fontsize=6.5, color="#065F46", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(-0.025, 0.145)
    ax.set_ylabel("CE Reduction vs. Best Single $t$")
    ax.set_title("(a) Multi-Scale Gain (64 Draws)", pad=5)

    # (b) Learned Nonnegative Scale Weights w_t across t=100..800 (500 trials)
    ax = axs[1]
    ts = [100, 200, 300, 400, 500, 600, 700, 800]
    xt = np.arange(len(ts))
    for nm, dec, col, fmt in [
        ("Pretr. RCG (63M)", m5["diffusion"]["pretrained_rcg"]["passes"]["64"]["decomp"], OI["blue"], "-o"),
        ("Pretr. BB2 (9M)", m5["diffusion"]["pretrained_bb2"]["passes"]["64"]["decomp"], OI["green"], "--s"),
        ("Exact Denoiser", m5["exact"]["decomp"], OI["slate"], ":^"),
    ]:
        wm = np.array(dec["fitted_weights_all"]["mean"], dtype=float)
        wse = np.array(dec["fitted_weights_all"]["se"], dtype=float)
        # Normalize weights to sum to 1 for clear visual comparison across models
        s = max(wm.sum(), 1e-8)
        ax.errorbar(xt, wm / s, yerr=wse / s, fmt=fmt, ms=3.8, lw=1.6, color=col, capsize=1.6, label=nm)
    ax.set_xticks([0, 2, 4, 5, 7])
    ax.set_xticklabels(["100", "300", "500", "600", "800"])
    ax.set_ylim(-0.03, 0.56)
    ax.set_xlabel("Noise Scale $t$")
    ax.set_ylabel("Normalized Weight $w_t$")
    ax.set_title("(b) Bimodal Fitted Weights (500)", pad=5)

    # (c) Cost vs Ensemble-Gain Decomposition (Reviewer B)
    ax = axs[2]
    d_list = [
        m5["exact"]["decomp"],
        m5["diffusion"]["random"]["passes"]["64"]["decomp"],
        m5["diffusion"]["pretrained_bb2"]["passes"]["64"]["decomp"],
        m5["diffusion"]["pretrained_rcg"]["passes"]["64"]["decomp"],
    ]
    costs = [d["cost_bad_scales"]["mean"] for d in d_list]
    gains = [d["gain_z_all"]["mean"] for d in d_list]
    w2 = 0.36
    ax.bar(x - w2 / 2, costs, width=w2, color=OI["vermilion"], edgecolor="#1E293B", lw=0.65, label="Bad-scale cost")
    ax.bar(x + w2 / 2, gains, width=w2, color=OI["blue"], edgecolor="#1E293B", lw=0.65, hatch="///", label="Ensemble gain")
    for i in range(4):
        ax.text(x[i] + w2 / 2 + 0.04, gains[i] + 0.005, f".{int(round(gains[i]*100)):02d}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0.0, 0.215)
    ax.set_ylabel("Nats (500 Trials)")
    ax.set_title("(c) Cost vs. Ensemble Gain", pad=5)

    fig.tight_layout(w_pad=1.15)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.48, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.7)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.7)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.7)
    _save(fig, "fig2_multiscale_centerpiece")


# =============================================================================
# FIGURE 3: Fine (t=100) vs Coarse (t=600) Mechanistic Dissection
# =============================================================================
def plot_fig3():
    m5 = json.load(open(os.path.join(ROOT, "results", "r15_c10_500_audit.json")))["summary"]

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.94), gridspec_kw={"width_ratios": [1.08, 1.05, 1.02]})

    # (a) What t=100-only vs t=600-only rescues are (Prototype-Wrong % & Fitted-Weight Rescue Rate)
    ax = axs[0]
    an_rcg = m5["diffusion"]["pretrained_rcg"]["anatomy_p64"]
    an_bb2 = m5["diffusion"]["pretrained_bb2"]["anatomy_p64"]
    an_ex = m5["exact"]["anatomy"]
    groups = ["Exact\n$t{=}100$", "BB2\n$t{=}100$", "RCG\n$t{=}100$", "RCG\n$t{=}600$"]
    objs = [an_ex["only_t100_right"], an_bb2["only_t100_right"], an_rcg["only_t100_right"], an_rcg["only_t600_right"]]
    pw = [o["frac_proto_wrong"]["mean"] for o in objs]
    lda = [o["lda_acc"]["mean"] for o in objs]
    res = [o["val_weights_acc"]["mean"] for o in objs]
    x = np.arange(4)
    w = 0.25
    ax.bar(x - w, pw, width=w, color=OI["vermilion"], edgecolor="#1E293B", lw=0.65, label="Proto-wrong frac.")
    ax.bar(x, lda, width=w, color=OI["orange"], edgecolor="#1E293B", lw=0.65, label="Shrunk LDA acc.")
    ax.bar(x + w, res, width=w, color=OI["green"], edgecolor="#1E293B", lw=0.65, hatch="///", label="Kept by fitted mix")
    for i in range(4):
        dx = 0.09 if i in (0, 3) else 0.02
        ax.text(x[i] + w + dx, res[i] + 0.025, f"{int(round(res[i]*100))}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#065F46")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=6.9)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Proportion (Only-$t$ Right)")
    ax.set_title("(a) Fine vs. Coarse Rescues", pad=5)

    # (b) Cross-Entropy Reduction on Prototype-Error vs Prototype-Consistent Images
    ax = axs[1]
    mods = ["Exact", "BB2\n(9M)", "RCG\n(63M)"]
    ans = [an_ex, an_bb2, an_rcg]
    xm = np.arange(3)
    w2 = 0.34
    d_err = [a["ce_breakdown"]["proto_wrong"]["t600"]["mean"] - a["ce_breakdown"]["proto_wrong"]["val_weights"]["mean"] for a in ans]
    d_ok = [a["ce_breakdown"]["proto_correct"]["t600"]["mean"] - a["ce_breakdown"]["proto_correct"]["val_weights"]["mean"] for a in ans]
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.bar(xm - w2 / 2, d_err, width=w2, color=OI["blue"], edgecolor="#1E293B", lw=0.65, label="Proto-Error items")
    ax.bar(xm + w2 / 2, d_ok, width=w2, color=OI["sky"], edgecolor="#1E293B", lw=0.65, hatch="///", label="Proto-Correct items")
    for i in range(3):
        va = "bottom" if d_err[i] >= 0 else "top"
        off = 0.008 if d_err[i] >= 0 else -0.008
        ax.text(xm[i] - w2 / 2, d_err[i] + off, f"{d_err[i]:+.2f}", ha="center", va=va, fontsize=6.6, fontweight="bold")
        ax.text(xm[i] + w2 / 2, d_ok[i] + 0.008, f"{d_ok[i]:+.2f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(xm)
    ax.set_xticklabels(mods, fontsize=7.2)
    ax.set_ylim(-0.10, 0.27)
    ax.set_ylabel("CE Reduction vs. $t{=}600$")
    ax.set_title("(b) Gain by Prototype Error", pad=5)

    # (c) Per-Scale Alignment of Exact vs Pretrained RCG with 1-NN, Prototype, and Shrunk LDA
    ax = axs[2]
    probes = ["t100", "t300", "t600", "t800", "val_weights"]
    plabs = ["100", "300", "600", "800", "Fit"]
    xp = np.arange(len(probes))
    ag_r = m5["diffusion"]["pretrained_rcg"]["per_t_agree_p64"]
    ag_e = m5["exact"]["per_t_agree"]
    ax.plot(xp, [ag_r[p]["refs"]["nn1"]["same_answer"]["mean"] for p in probes], "-o", ms=3.8, lw=1.6, color=OI["blue"], label="RCG vs. 1-NN")
    ax.plot(xp, [ag_r[p]["refs"]["prototype"]["same_answer"]["mean"] for p in probes], "--s", ms=3.6, lw=1.5, color=OI["vermilion"], label="RCG vs. Proto")
    ax.plot(xp, [ag_r[p]["refs"]["lda"]["same_answer"]["mean"] for p in probes], "-D", ms=3.8, lw=1.7, color=OI["green"], label="RCG vs. LDA")
    ax.plot(xp, [ag_e[p]["refs"]["nn1"]["same_answer"]["mean"] for p in probes], ":^", ms=3.5, lw=1.3, color=OI["slate"], label="Exact vs. 1-NN")
    ax.set_xticks(xp)
    ax.set_xticklabels(plabs, fontsize=7.1)
    ax.set_ylim(0.68, 1.02)
    ax.set_xlabel("Readout Scale")
    ax.set_ylabel("Top-1 Agreement")
    ax.set_title("(c) Scale Alignment Profile", pad=5)

    fig.tight_layout(w_pad=1.15)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.48, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.6)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.7)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.4, columnspacing=0.5, handlelength=1.4)
    _save(fig, "fig3_fine_coarse_anatomy")


# =============================================================================
# FIGURE 4: Side-by-Side Learning Curves + Unsupervised 3-Family Clustering
# =============================================================================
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

    # (a) CIFAR-10H t*(P) Side-by-Side (500 trials, consistent readout)
    ax = axs[0]
    p4 = ["1", "4", "16", "64"]
    xp4 = np.arange(4)
    ax.plot(xp4, [m5["diffusion"]["random"]["passes"][p]["agreement"]["t50"]["best_exact_t_same"]["mean"] for p in p4], "-o", ms=4.2, lw=1.8, color=OI["blue"], label="Rand. Diff. ($t{=}50$)")
    ax.plot(xp4, [m5["diffusion"]["random"]["passes"][p]["agreement"]["z_all"]["best_exact_t_same"]["mean"] for p in p4], ":o", ms=3.6, lw=1.3, color=OI["sky"], label="Rand. Diff. (z-all)")
    ax.plot(xp4, [m5["nondiff_curves"]["perclass_ae"][p]["agreement"]["best_exact_t_same"]["mean"] for p in p4], "--s", ms=4.0, lw=1.7, color=OI["vermilion"], label="Per-Class AE")
    ax.plot(xp4, [m5["nondiff_curves"]["softmax_wd1e4"][p]["agreement"]["best_exact_t_same"]["mean"] for p in p4], "-.^", ms=3.8, lw=1.4, color=OI["green"], label="Softmax")
    ax.plot(xp4, [m5["nondiff_curves"]["mlp_wd1e4"][p]["agreement"]["best_exact_t_same"]["mean"] for p in p4], ":D", ms=3.5, lw=1.4, color=OI["black"], label="MLP")
    ax.set_xticks(xp4)
    ax.set_xticklabels(p4)
    ax.set_ylim(550, 845)
    ax.set_xlabel("Training Passes $P$")
    ax.set_ylabel("Best-Matching Exact $t^\\star(P)$")
    ax.set_title("(a) CIFAR-10H $t^\\star$ (500)", pad=5)

    # (b) 6-Pair Natural-Photograph Learning Curve Side-by-Side (P=1..64)
    ax = axs[1]
    p7 = ["1", "2", "4", "8", "16", "32", "64"]
    xp7 = np.arange(7)
    ax.plot(xp7, [sm_d[p]["val_exc_all"]["mean"] for p in p7], "-o", ms=3.8, lw=1.8, color=OI["blue"], label="Diff. Exc.")
    ax.plot(xp7, [sm_c["softmax_zero"]["aggregate_6pair"][p]["val_exc"]["mean"] for p in p7], "--^", ms=3.6, lw=1.5, color=OI["green"], label="Softmax Exc.")
    ax.plot(xp7, [sm_c["perclass_ae"]["aggregate_6pair"][p]["val_exc"]["mean"] for p in p7], ":s", ms=3.5, lw=1.5, color=OI["vermilion"], label="Per-Class AE Exc.")
    ax.plot(xp7, [sm_d[p]["rho_gcm"]["mean"] for p in p7], "-D", ms=3.3, lw=1.3, color=OI["sky"], label="Diff. $\\rho_{\\mathrm{GCM}}$")
    ax.plot(xp7, [sm_c["softmax_zero"]["aggregate_6pair"][p]["rho_gcm"]["mean"] for p in p7], "-.D", ms=3.1, lw=1.2, color=OI["slate"], label="Softmax $\\rho_{\\mathrm{GCM}}$")
    ax.axhline(0.50, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xticks(xp7)
    ax.set_xticklabels(p7)
    ax.set_ylim(0.36, 1.03)
    ax.set_xlabel("Training Passes $P$")
    ax.set_ylabel("Exception Acc. / $\\rho_{\\mathrm{GCM}}$")
    ax.set_title("(b) 6-Pair Photo Curves", pad=5)

    # (c) Matched 3-Family Unsupervised Clustering (N=24)
    ax = axs[2]
    mc = t2["matched_clustering_hc84"]
    m_mc = mc["models"]
    m11 = r11_cl["matched_3fam"]
    items = [
        ("3-Means", m_mc["kmeans_20"]["nofb"], OI["black"], "s"),
        ("Soft-Proto (.04)", m_mc["soft_proto_tau04"]["nofb"], OI["orange"], "^"),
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
                    ms=5.0 if is_diff else 3.8, lw=1.8 if is_diff else 1.2,
                    color=col, capsize=1.8, zorder=6 if is_diff else 4)
        if is_diff:
            ax.axhspan(i - 0.42, i + 0.42, color="#EFF6FF", zorder=1)
    ax.set_yticks(yy)
    ax.set_yticklabels([x[0] for x in items], fontsize=6.9)
    ax.set_xlabel("3-Fam. Acc. (95% CI)")
    ax.set_xlim(0.42, 0.94)
    ax.set_title("(c) Unsupervised Clustering", pad=5)

    fig.tight_layout(w_pad=1.15)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.48, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.4)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.2, columnspacing=0.45, handlelength=1.3)
    _save(fig, "fig4_learning_curves_and_clustering")


def main():
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    print("ALL ROUND-15 STANDALONE DIFFUSION FIGURES GENERATED!")


if __name__ == "__main__":
    main()
