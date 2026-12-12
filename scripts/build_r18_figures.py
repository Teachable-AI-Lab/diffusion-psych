"""Round 18 Standalone Diffusion Main Paper Figures (100% programmatic from r18_c10_*_complete.json, Okabe-Ito).

  - fig1_framework_and_stimuli.pdf: Shared visual pipeline contrasting Generative-Use (per-class LoRA score) vs.
    Discriminative-Use (DDAE layer x t probes & shared LoRA+CE) on the exact same frozen backbone + 2x2+VAE priors.
  - fig2_multiscale_centerpiece.pdf: THE NEW CENTERPIECE (N=5 at BOTH 500 and 2,000!):
      (a) Generative Score vs. Discriminative Transfer on EXACT SAME RCG & BB2 backbones (CE drop below tuned MLP),
          including zero-human-data label-fit control!
      (b) Clean Disjoint 45k-CIFAR / 50k-In1k 2x2 + Non-Denoising VAE (matched 2-weight fusion vs. MLP).
      (c) Standalone multi-scale CE drop (Exact, Random, Diff-CIFAR-45k, BB2, RCG) with +10-bias control.
  - fig3_selection_free_mechanism.pdf: MECHANISM & HUMAN JUDGMENTS (consistent DAE m25 across panels!):
      (a) Prototype-Wrong vs. Prototype-Right trade-off (500 trials): LoRA+CE, MLP, Rand, VAE, DAE m25, BB2, RCG,
          and MLP+RCG100 breaking the trade-off (p_Holm=.00012 on P-wrong, zero loss on P-right!).
      (b) Reliability-Corrected Unique Logit Variance WITHOUT 1-NN (500 & 2,000): proves discriminative uses of RCG
          (DDAE MLP 1.2-1.8%, LoRA+CE 4.4-4.8%) collapse into the discriminative subspace while generative scores
          (VAE 27%, DAE m25 31-34%, BB2 22-29%, RCG 33-39%) preserve orthogonal structure!
      (c) Human-Judgment CE Gains Across Agreement Strata (+ overlapping Mode!=Label subset clearly hatched/marked!).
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
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r18")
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
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.4,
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
        ax.text(x + w / 2, y + h - 1.15, title, ha="center", va="top", fontsize=7.4, fontweight="bold", color=tc)

    def place_img(img, x, y, w, h, border="#CBD5E1"):
        ax.imshow(img, extent=[x, x + w, y, y + h], aspect="auto", zorder=3)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.0, zorder=4))

    ax.text(0.5, 43.9, "(a) Shared Visual Pipeline: Generative Use vs. Discriminative Transfer on Identical Pretrained Backbones", fontsize=7.9, fontweight="bold", color="#0F172A", va="top")

    box(0.6, 26.8, 14.4, 14.0, "#FFF7ED", OI["vermilion"], "1. Photo $x$", "#9A3412")
    place_img(_load_in_img("jeep", 2), 4.4, 30.8, 6.8, 6.4, OI["vermilion"])
    ax.text(7.8, 28.6, "CIFAR-10H,\nImageNet, CelebA", ha="center", va="center", fontsize=6.9, color="#334155", linespacing=1.08)

    box(17.0, 26.8, 18.2, 14.0, "#EFF6FF", OI["blue"], "2. Frozen ViT", OI["blue"])
    ax.text(26.1, 36.4, "MoCo-v3 (In1k, 0 labels)", ha="center", va="center", fontsize=6.6, color="#334155")
    ax.add_patch(FancyBboxPatch((18.2, 31.3), 15.8, 3.1, boxstyle="round,pad=0.2,rounding_size=0.5", fc="white", ec="#93C5FD", lw=0.85))
    ax.text(26.1, 32.85, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1E3A8A")
    ax.text(26.1, 28.7, "Shared by all models", ha="center", va="center", fontsize=6.8, color="#475569")

    box(37.2, 26.8, 36.4, 14.0, "#EEF2FF", OI["blue"], "3. Generative vs. Discriminative Use", OI["blue"])
    ax.text(55.4, 34.3, "RCG (63M) & 9M {Diff, DAE, VAE} x {In1k, CIF-45k}\nGenerative: per-class rank-8 LoRA denoising score ($t{=}100$)\nDiscriminative: DDAE layer x $t$ probes & LoRA+CE fine-tune",
            ha="center", va="center", fontsize=6.05, color="#1E293B", linespacing=1.24)
    ax.text(55.4, 28.5, "Plus Random-init, Exact Bayes, & Label-fit controls", ha="center", va="center", fontsize=6.5, color="#475569")

    box(75.6, 26.8, 23.8, 14.0, "#F0FDF4", OI["green"], "4. Baselines & Fusion", "#065F46")
    ax.text(87.5, 33.4, "Exact Denoiser($t$) & KDE($t$)\nAE, PCA Subspace, GCM, LDA\nSoftmax, MLP, LDA+MLP",
            ha="center", va="center", fontsize=6.8, color="#1E293B", linespacing=1.22)

    for x0, x1 in [(15.2, 16.8), (35.4, 37.0), (73.8, 75.4)]:
        ax.annotate("", xy=(x1, 33.8), xytext=(x0, 33.8), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.2, mutation_scale=9))

    ax.text(0.5, 25.0, "(b) Natural-Photograph Stimulus Domains", fontsize=7.9, fontweight="bold", color="#0F172A", va="top")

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
    d5 = json.load(open(os.path.join(ROOT, "results", "r18_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r18_c10_2000_complete.json")))
    m5, m2 = d5["models"], d2["models"]
    base5 = m5["mlp_p64_val_wd"]["human_ce"]["mean"]
    base2 = m2["mlp_p64_val_wd"]["human_ce"]["mean"]
    lf5 = m5["lf_mlp"]["human_ce"]["mean"]
    lf2 = m2["lf_mlp"]["human_ce"]["mean"]

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.12), gridspec_kw={"width_ratios": [1.26, 1.18, 0.96]})

    # (a) Generative Score vs. Discriminative Transfer on EXACT SAME RCG & BB2 Backbones
    ax = axs[0]
    t_items = [
        ("RCG LoRA+CE", base5 - m5["ens_mlp_lora_ce_rcg_t0"]["human_ce"]["mean"], base2 - m2["ens_mlp_lora_ce_rcg_t0"]["human_ce"]["mean"], OI["vermilion"]),
        ("RCG DDAE MLP", base5 - m5["ens_mlp_ddae_rcg_mlp"]["human_ce"]["mean"], base2 - m2["ens_mlp_ddae_rcg_mlp"]["human_ce"]["mean"], OI["vermilion"]),
        ("BB2 LoRA+CE", base5 - m5["ens_mlp_lora_ce_bb2_t0"]["human_ce"]["mean"], base2 - m2["ens_mlp_lora_ce_bb2_t0"]["human_ce"]["mean"], OI["orange"]),
        ("BB2 DDAE MLP", base5 - m5["ens_mlp_ddae_bb2_mlp"]["human_ce"]["mean"], base2 - m2["ens_mlp_ddae_bb2_mlp"]["human_ce"]["mean"], OI["orange"]),
        ("LDA (no pretr.)", base5 - m5["ens_lda_mlp"]["human_ce"]["mean"], base2 - m2["ens_lda_mlp"]["human_ce"]["mean"], OI["slate"]),
        ("BB2 Gen. t=100", base5 - m5["ens_mlp_bb2_100"]["human_ce"]["mean"], base2 - m2["ens_mlp_bb2_100"]["human_ce"]["mean"], OI["green"]),
        ("RCG Gen. (lf)", lf5 - m5["lf_mlp_rcg100"]["human_ce"]["mean"], lf2 - m2["lf_mlp_rcg100"]["human_ce"]["mean"], OI["sky"]),
        ("RCG Gen. t=100", base5 - m5["ens_mlp_rcg100"]["human_ce"]["mean"], base2 - m2["ens_mlp_rcg100"]["human_ce"]["mean"], OI["blue"]),
    ]
    y = np.arange(len(t_items))
    h = 0.37
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, (_, v5, v2, col) in enumerate(t_items):
        ax.barh(i + h / 2, v5, height=h, color=col, edgecolor="#1E293B", lw=0.55, alpha=0.95)
        ax.barh(i - h / 2, v2, height=h, color=col, edgecolor="#1E293B", lw=0.55, alpha=0.55, hatch="///")
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in t_items], fontsize=6.1)
    ax.set_xlim(-0.002, 0.034)
    ax.set_xlabel("CE Drop Below MLP")
    ax.set_title("(a) Gen. vs. Discrim. Transfer", pad=5)

    # (b) Disjoint 45k CIFAR / 50k In1k 2x2 + Non-Denoising VAE (Matched 2-Weight Fusion!)
    ax = axs[1]
    a_items = [
        ("Rand t=100", "ens_mlp_rand100", OI["slate"]),
        ("RCG t=600", "ens_mlp_rcg600", OI["slate"]),
        ("DAE CIF-45k", "ens_mlp_dae_cif45k_m25", OI["purple"]),
        ("Diff CIF-45k", "ens_mlp_diff_cif45k_100", OI["orange"]),
        ("VAE In1k (0n)", "ens_mlp_vae_in1k_elbo", "#EAB308"),
        ("DAE In1k m25", "ens_mlp_dae_in1k_m25", OI["purple"]),
        ("BB2 In1k 100", "ens_mlp_bb2_100", OI["green"]),
        ("RCG 1.28M 100", "ens_mlp_rcg100", OI["blue"]),
    ]
    ya = np.arange(len(a_items))
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, (_, k, col) in enumerate(a_items):
        v5 = base5 - m5[k]["human_ce"]["mean"]
        v2 = base2 - m2[k]["human_ce"]["mean"]
        ax.barh(i + h / 2, v5, height=h, color=col, edgecolor="#1E293B", lw=0.55, alpha=0.95)
        ax.barh(i - h / 2, v2, height=h, color=col, edgecolor="#1E293B", lw=0.55, alpha=0.55, hatch="///")
    ax.set_yticks(ya)
    ax.set_yticklabels([x[0] for x in a_items], fontsize=6.1)
    ax.set_xlim(-0.002, 0.034)
    ax.set_xlabel("CE Drop Below MLP (2-wt)")
    ax.set_title("(b) Disjoint 2x2 + VAE (2-wt)", pad=5)

    # (c) Standalone Multi-Scale CE Drop vs val-t (Exact, Rand, Diff-CIF45k, BB2, RCG)
    ax = axs[2]
    s_labels = ["Exact", "Rand", "Diff\nC45k", "BB2\nIn1k", "RCG\n63M"]
    s_keys = ["exact", "rand_p64", "diff_cif45k_p64", "bb2_p64", "rcg_p64"]
    xs = np.arange(len(s_keys))
    w = 0.27
    g5 = [m5[f"{k}_val_t"]["human_ce"]["mean"] - m5[f"{k}_vw"]["human_ce"]["mean"] for k in s_keys]
    g5b = [(m5[f"{k}_val_t_bias"]["human_ce"]["mean"] - m5[f"{k}_vw_bias"]["human_ce"]["mean"]) if f"{k}_vw_bias" in m5 else g5[i] for i, k in enumerate(s_keys)]
    g2 = [m2[f"{k}_val_t"]["human_ce"]["mean"] - m2[f"{k}_vw"]["human_ce"]["mean"] for k in s_keys]
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.bar(xs - w, g5, width=w, color=OI["blue"], edgecolor="#1E293B", lw=0.55, label="500: Fitted")
    ax.bar(xs, g5b, width=w, color=OI["sky"], edgecolor="#1E293B", lw=0.55, label="500: +10 bias")
    ax.bar(xs + w, g2, width=w, color=OI["green"], edgecolor="#1E293B", lw=0.55, hatch="///", label="2,000: Fitted")
    for i in (2, 3, 4):
        ax.text(xs[i] + w, g2[i] + 0.004, f".{int(round(g2[i]*100)):02d}", ha="center", va="bottom", fontsize=5.9, color="#065F46", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_labels, fontsize=6.1)
    ax.set_ylim(-0.01, 0.145)
    ax.set_ylabel("Standalone CE Drop")
    ax.set_title("(c) Standalone Multi-Scale", pad=5)

    h_leg = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.6, label="500 trials (N=5)"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.6, hatch="///", label="2,000 trials (N=5)"),
    ]
    fig.tight_layout(w_pad=0.85)
    axs[0].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.0)
    axs[1].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.0)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=5.9)
    _save(fig, "fig2_multiscale_centerpiece")


def plot_fig3():
    d5 = json.load(open(os.path.join(ROOT, "results", "r18_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r18_c10_2000_complete.json")))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.12), gridspec_kw={"width_ratios": [1.08, 1.18, 0.98]})

    # (a) Prototype-Wrong vs. Prototype-Right Trade-Off (500 trials; consistent DAE m25 + VAE + LoRA+CE!)
    ax = axs[0]
    td5 = d5["tradeoff"]["models"]
    pts = [
        ("Exact 100", "exact_t100", OI["slate"], "v", (-12, -13)),
        ("Rand 100", "rand_p64_t100", OI["orange"], "s", (-36, 4)),
        ("VAE In1k", "vae_in1k_p64_elbo", "#EAB308", "P", (-36, -3)),
        ("DAE m25", "dae_in1k_p64_m25", OI["purple"], "D", (-8, 12)),
        ("BB2 100", "bb2_p64_t100", OI["green"], "s", (5, 3)),
        ("RCG 100", "rcg_p64_t100", OI["blue"], "o", (-41, -3)),
        ("LoRA+CE", "lora_ce_rcg_t0", OI["vermilion"], "X", (5, -5)),
        ("MLP", "mlp_p64_val_wd", OI["vermilion"], "^", (-24, -3)),
        ("MLP+RCG100", "ens_mlp_rcg100", OI["blue"], "*", (-32, 7)),
    ]
    for lbl, mk, col, mkr, (dx, dy) in pts:
        pw = td5[mk]["proto_wrong_acc"]["mean"]
        pr = td5[mk]["proto_right_acc"]["mean"]
        ms = 7.4 if mkr == "*" else 5.0
        ax.scatter(pw, pr, s=ms**2, marker=mkr, color=col, edgecolor="#0F172A", lw=0.7, zorder=5)
        ax.annotate(lbl, (pw, pr), xytext=(dx, dy), textcoords="offset points", fontsize=5.8,
                    fontweight="bold" if "RCG" in lbl or lbl == "MLP" else "normal", color="#0F172A")
    pw0, pr0 = td5["mlp_p64_val_wd"]["proto_wrong_acc"]["mean"], td5["mlp_p64_val_wd"]["proto_right_acc"]["mean"]
    pw1, pr1 = td5["ens_mlp_rcg100"]["proto_wrong_acc"]["mean"], td5["ens_mlp_rcg100"]["proto_right_acc"]["mean"]
    ax.annotate("", xy=(pw1 - 0.006, pr1), xytext=(pw0 + 0.006, pr0),
                arrowprops=dict(arrowstyle="-|>", color=OI["blue"], lw=1.3))
    ax.set_xlim(0.325, 0.525)
    ax.set_ylim(0.860, 0.992)
    ax.set_xlabel("Proto-Wrong Acc. (500)")
    ax.set_ylabel("Proto-Right Acc. (500)")
    ax.set_title("(a) Proto-Wrong vs. Right", pad=5)
    ax.grid(True, ls=":", lw=0.5, alpha=0.5)

    # (b) Reliability-Corrected Unique Logit Variance WITHOUT 1-NN (Discrim Transfer vs Gen Scores!)
    ax = axs[1]
    uv_items = [
        ("Ex\n100", "exact_t100"),
        ("Rnd\n100", "rand_t100"),
        ("DDAE\nMLP", "ddae_rcg_mlp"),
        ("LoRA\n+CE", "lora_ce_rcg_t0"),
        ("VAE\nIn1k", "vae_in1k_elbo"),
        ("DAE\nm25", "dae_in1k_m25"),
        ("BB2\n100", "bb2_t100"),
        ("RCG\n100", "rcg_t100"),
    ]
    xu = np.arange(len(uv_items))
    raw5 = [d5["unique_var_no1nn"][k]["raw_unique_var"]["mean"] for _, k in uv_items]
    rel5 = [d5["unique_var_no1nn"][k]["reliable_unique_var"] for _, k in uv_items]
    rel2 = [d2["unique_var_no1nn"][k]["reliable_unique_var"] for _, k in uv_items]
    w2 = 0.27
    ax.bar(xu - w2, raw5, width=w2, color="#CBD5E1", edgecolor="#334155", lw=0.5, label="500: Raw $1{-}R^2$")
    ax.bar(xu, rel5, width=w2, color=OI["blue"], edgecolor="#1E293B", lw=0.55, label="500: Reliable")
    ax.bar(xu + w2, rel2, width=w2, color=OI["green"], edgecolor="#1E293B", lw=0.55, hatch="///", label="2,000: Reliable")
    ax.axvline(3.5, color="#64748B", ls="--", lw=0.8)
    ax.text(1.5, 0.62, "Discrim./Ctrl", ha="center", fontsize=5.8, color="#475569", fontweight="bold")
    ax.text(5.5, 0.62, "Gen. Scores", ha="center", fontsize=5.8, color=OI["blue"], fontweight="bold")
    ax.set_xticks(xu)
    ax.set_xticklabels([x[0] for x in uv_items], fontsize=5.8)
    ax.set_ylim(0.0, 0.68)
    ax.set_ylabel("Unique Logit Var. (No 1-NN)")
    ax.set_title("(b) Reliable Unique Variance", pad=5)

    # (c) Human-Judgment CE Gains Across 3 Nested Strata + Mode!=Label Subset
    ax = axs[2]
    strata = [
        ("Unan.\n(100%)", "unanimous"),
        ("High\n(90-99)", "high_90_99"),
        ("Ambig.\n(<90%)", "ambiguous_lt90"),
        ("Mode$\\neq$\nLbl*", "hum_mode_ne_label"),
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
    ax.axvline(2.5, color="#64748B", ls=":", lw=0.8)
    ax.bar(xs - w3 / 2, st5, width=w3, color=OI["blue"], edgecolor="#1E293B", lw=0.55, label="500 (N=5)")
    ax.bar(xs + w3 / 2, st2, width=w3, color=OI["green"], edgecolor="#1E293B", lw=0.55, hatch="///", label="2,000 (N=5)")
    for i in range(len(strata)):
        dx5 = -0.06 if st5[i] < st2[i] else 0.0
        ax.text(xs[i] - w3 / 2 + dx5, st5[i] + 0.0014, f".{int(round(st5[i]*1000)):03d}", ha="center", va="bottom", fontsize=5.1, color=OI["blue"], fontweight="bold")
        ax.text(xs[i] + w3 / 2, st2[i] + 0.0014, f".{int(round(st2[i]*1000)):03d}", ha="center", va="bottom", fontsize=5.1, color="#065F46", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([x[0] for x in strata], fontsize=5.9)
    ax.set_ylim(0.0, 0.066)
    ax.set_ylabel("CE Drop (MLP$\\to$+RCG100)")
    ax.set_title("(c) Human Agreement Strata", pad=5)

    fig.tight_layout(w_pad=0.9)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=5.9)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.9)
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
    print("ALL ROUND 18 FIGURES GENERATED.")


if __name__ == "__main__":
    main()
