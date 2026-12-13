"""Build ALL Round 22 CogSci figures with plain-English role labels, honest RT groupings,
unconditional in-domain diffusion robustness panel, and real CIFAR-10H photograph case studies.

Reads:
  - results/r22_c10_{500,2000}_complete.json
  - results/r22_fig2_exact_paired_se.json
  - results/r22_case_studies.json
  - /coc/dataset/cifar-10-batches-py/test_batch

Writes to paper/cogsci27/figures/*.pdf AND figures/cogsci27_r22/*.png.
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
OUT_PDF = os.path.join(ROOT, "paper", "cogsci27", "figures")
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r22")
os.makedirs(OUT_PDF, exist_ok=True)
os.makedirs(OUT_PNG, exist_ok=True)

CIFAR_TEST_BATCH = "/coc/dataset/cifar-10-batches-py/test_batch"

OI = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "vermilion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "slate": "#64748B", "ink": "#0F172A", "muted": "#475569", "red": "#B91C1C",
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


def _load_cifar_imgs() -> np.ndarray:
    with open(CIFAR_TEST_BATCH, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    return batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)


def plot_fig1():
    """Conceptual diagram: DIVA-like Per-Class Denoising Reconstruction + Two Signals (Relative vs. Familiarity)."""
    imgs = _load_cifar_imgs()
    fig = plt.figure(figsize=(7.0, 2.38))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 42.0); ax.axis("off")

    def box(x, y, w, h, fc, ec, title, tc, tfs=7.1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.32,rounding_size=0.9", fc=fc, ec=ec, lw=1.15))
        ax.text(x + w / 2, y + h - 0.85, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color=tc)

    def place_img(img, x, y, w, h, border="#CBD5E1"):
        ax.imshow(img, extent=[x, x + w, y, y + h], aspect="auto", zorder=3, interpolation="nearest")
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.0, zorder=4))

    ax.text(0.5, 41.4, "(a) Shared Visual Space & Per-Class Denoising Reconstruction (DIVA-Like Channels on a Pretrained Prior)",
            fontsize=7.5, fontweight="bold", color=OI["ink"], va="top")

    box(0.6, 24.4, 13.4, 14.0, "#FFF7ED", OI["vermilion"], "1. Photo $x$", "#9A3412")
    place_img(imgs[200], 4.0, 28.4, 6.6, 6.4, OI["vermilion"])
    ax.text(7.3, 26.2, "CIFAR-10H\n511k judgments", ha="center", va="center", fontsize=6.4, color="#334155", linespacing=1.08)

    box(15.8, 24.4, 17.0, 14.0, "#EFF6FF", OI["blue"], "2. Frozen ViT", OI["blue"])
    ax.text(24.3, 34.0, "MoCo-v3 (0 labels)", ha="center", va="center", fontsize=6.5, color="#334155")
    ax.add_patch(FancyBboxPatch((17.0, 29.0), 14.6, 3.0, boxstyle="round,pad=0.18,rounding_size=0.5", fc="white", ec="#93C5FD", lw=0.85))
    ax.text(24.3, 30.5, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1E3A8A")
    ax.text(24.3, 26.3, "Identical for all models", ha="center", va="center", fontsize=6.4, color="#475569")

    box(34.6, 24.4, 38.6, 14.0, "#EEF2FF", OI["blue"], "3. Pretrained Prior + Per-Class Channels", OI["blue"])
    ax.text(53.9, 32.1,
            "Noisy latent $z_t \\to$ 10 per-class rank-8 LoRA denoisers\n"
            "Score $s(z,c) = -w(t)\\,\\mathbb{E}_\\varepsilon\\|\\hat{z}_0(z_t, c, t) - z\\|_2^2$\n"
            "4-backbone ablation: Random / CIFAR 9M / ImageNet 9M / 63M",
            ha="center", va="center", fontsize=5.8, color="#1E293B", linespacing=1.28)
    ax.text(53.9, 26.0, "Generative denoising vs. cross-entropy twin (identical readout)", ha="center", va="center", fontsize=6.1, color="#475569")

    box(75.0, 24.4, 24.4, 14.0, "#F0FDF4", OI["green"], "4. Baselines & Hybrid", "#065F46")
    ax.text(87.2, 31.0, "Tuned MLP & 8-Model Discrim.\nShared Probes (DDAE / LoRA+CE)\nClassic QDA / kNN / AE / VAE\n2- & 3-Weight Fusion + Zero-Human",
            ha="center", va="center", fontsize=5.8, color="#1E293B", linespacing=1.24)

    for x0, x1 in [(14.2, 15.6), (33.0, 34.4), (73.4, 74.8)]:
        ax.annotate("", xy=(x1, 31.4), xytext=(x0, 31.4), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.2, mutation_scale=9))

    ax.text(0.5, 22.4, "(b) Two Distinct Categorization Signals Extracted from Denoising Reconstruction Scores",
            fontsize=7.5, fontweight="bold", color=OI["ink"], va="top")

    box(0.6, 1.0, 48.2, 18.8, "#F8FAFC", OI["blue"], "Signal 1: Class-Relative Evidence (Softmax Fusion)", OI["blue"], tfs=6.4)
    ax.text(24.7, 9.0,
            "Relative contrast across classes: $s(z, c) - \\bar{s}(z)$\n"
            "$\\bullet$ Fuses into discriminative MLP ($\\Delta$CE = $-.029/-.025$)\n"
            "$\\bullet$ Rescues atypical (prototype-wrong) photos ($+4.2$ to $+4.6$ pts)\n"
            "$\\bullet$ Requires a pretrained prior (Random $-.005/-.003$; QDA/AE $\\approx 0$)\n"
            "$\\bullet$ Both generative and CE twins succeed on pretrained priors",
            ha="center", va="center", fontsize=5.75, color="#1E293B", linespacing=1.42)

    box(51.2, 1.0, 48.2, 18.8, "#FFF7ED", OI["red"], "Signal 2: Class-Agnostic Familiarity (Post-Hoc RT)", OI["red"], tfs=6.4)
    ax.text(75.3, 9.0,
            "Overall item atypicality: $-s_0(z)$ or $-\\max_c s(z, c)$\n"
            "$\\bullet$ Shift-invariant across classes: cannot alter a softmax\n"
            "$\\bullet$ Predicts slower human RTs beyond margins ($\\rho = +.186/+.177$)\n"
            "$\\bullet$ Survives human uncertainty ($+.176/+.171$) & low-level stats\n"
            "$\\bullet$ Beats 1-NN, 10-NN & Gaussian on identical 45k data ($+.131/+.127$)",
            ha="center", va="center", fontsize=5.75, color="#1E293B", linespacing=1.42)

    _save(fig, "fig1_framework_and_stimuli")


def plot_fig2():
    """Centerpiece: (a) 4-Backbone Prior Ablation & Controls, (b) Atypical Rescue Trade-Off, (c) Disjoint 9M Priors."""
    d5 = json.load(open(os.path.join(ROOT, "results", "r22_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r22_c10_2000_complete.json")))
    ex_se = json.load(open(os.path.join(ROOT, "results", "r22_fig2_exact_paired_se.json")))
    p5_2, p2_2 = d5["paired_tests"]["f2_complementarity_26way"], d2["paired_tests"]["f2_complementarity_26way"]
    p5_3, p2_3 = d5["paired_tests"]["f3_attribution_16way"], d2["paired_tests"]["f3_attribution_16way"]
    p5_4, p2_4 = d5["paired_tests"]["f4_zerohuman_and_tradeoff_17way"], d2["paired_tests"]["f4_zerohuman_and_tradeoff_17way"]

    def _diff_se(d, reg_str, mk, bkey="mlp_p64_val_wd", pmap=None, pkey=None):
        val = d["models"][bkey]["human_ce"]["mean"] - d["models"][mk]["human_ce"]["mean"]
        se = _paired_se(pmap[pkey]) if (pmap is not None and pkey in pmap) else float(ex_se[reg_str][mk]["se"])
        return val, se

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.48), gridspec_kw={"width_ratios": [1.46, 1.05, 1.05]})

    # (a) Complementarity & 4-Backbone Prior Ablation (Plain-English role labels!)
    ax = axs[0]
    def _t_row(lbl, mk, pk, col, base_k="mlp_p64_val_wd", pm5=p5_2, pm2=p2_2):
        v5, e5 = _diff_se(d5, "500", mk, base_k, pm5, pk)
        v2, e2 = _diff_se(d2, "2000", mk, base_k, pm2, pk)
        return (lbl, v5, e5, v2, e2, col)

    t_items = [
        _t_row("Shared Adapter (LoRA+CE)", "ens_mlp_lorace_wide_rcg", None, OI["vermilion"]),
        _t_row("Classic QDA Density", "ens_mlp_qda", None, OI["slate"]),
        _t_row("CE Twin: Random (unpretr.)", "ens_mlp_c1_rand_fused", "mlp_c1_rand_fused_minus_mlp", OI["slate"]),
        _t_row("Shared Probe (DDAE-wide)", "ens_mlp_ddae_wide_rcg", None, OI["vermilion"]),
        _t_row("8-Model Discriminative", "ens_all8_discrim", None, OI["slate"]),
        _t_row("CE Twin: In-Dom. CIFAR 9M", "ens_mlp_c1_cif45k_fused", "mlp_c1_cif45k_fused_minus_mlp", OI["purple"]),
        _t_row("CE Twin: ImageNet 9M", "ens_mlp_c1_bb2_fused", None, OI["green"]),
        _t_row("Gen. Denoiser: ImageNet 63M", "ens_mlp_rcg_valt", "mlp_rcg_valt_minus_mlp", OI["blue"]),
        _t_row("Zero-Human* Gen. Denoiser", "zh_mlp_rcg_valt", "zh_mlp_rcg_valt_minus_zh_mlp", OI["sky"], "zh_mlp", p5_4, p2_4),
        _t_row("CE Twin: ImageNet 63M", "ens_mlp_c1_rcg_fused", "mlp_c1_rcg_fused_minus_mlp", OI["orange"]),
        _t_row("3-Wt: CE Twin + Gen. 63M", "ens3_c1f_rcg100", None, "#1D4ED8"),
    ]
    y = np.arange(len(t_items))
    h = 0.37
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, (_, v5, e5, v2, e2, col) in enumerate(t_items):
        ax.barh(i + h / 2, v5, height=h, xerr=e5, color=col, edgecolor="#1E293B", lw=0.45, alpha=0.95,
                error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.2))
        ax.barh(i - h / 2, v2, height=h, xerr=e2, color=col, edgecolor="#1E293B", lw=0.45, alpha=0.55, hatch="///",
                error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.2))
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in t_items], fontsize=5.35)
    ax.set_xlim(-0.003, 0.046)
    ax.set_xlabel("CE Drop Below MLP (±SEM)")
    ax.set_title("(a) Complementarity & Prior Ablation", pad=5)

    # (b) Rescuing Atypical Photographs (Prototype-Wrong vs. Prototype-Right, 2,000 trials)
    ax = axs[1]
    td2 = d2["tradeoff"]["models"]
    pts = [
        ("Random 100", "rand_p64_t100", OI["slate"], "s", (-32, 7)),
        ("VAE (In1k)", "vae_in1k_p64_elbo", "#EAB308", "P", (-28, -11)),
        ("ImageNet 9M", "bb2_p64_t100", OI["green"], "s", (6, -3)),
        ("CE Twin (Rand)", "c1_rand_fused", OI["slate"], "X", (-46, -9)),
        ("CE Twin (63M)", "c1_rcg_fused", OI["orange"], "X", (-26, 7)),
        ("Gen. 63M (100)", "rcg_p64_t100", OI["blue"], "o", (-36, -12)),
        ("8-Model Disc.", "ens_all8_discrim", OI["vermilion"], "v", (-32, 4)),
        ("MLP", "mlp_p64_val_wd", OI["vermilion"], "^", (-20, -10)),
        ("+CE Twin", "ens_mlp_c1_rcg_fused", OI["orange"], "D", (-14, -13)),
        ("+Gen. 63M", "ens_mlp_rcg100", OI["blue"], "*", (-10, 6)),
    ]
    for lbl, mk, col, mkr, (dx, dy) in pts:
        pw = td2[mk]["proto_wrong_acc"]["mean"]
        pr = td2[mk]["proto_right_acc"]["mean"]
        ms = 7.4 if mkr == "*" else 4.5
        ax.scatter(pw, pr, s=ms**2, marker=mkr, color=col, edgecolor="#0F172A", lw=0.6, zorder=5)
        ax.annotate(lbl, (pw, pr), xytext=(dx, dy), textcoords="offset points", fontsize=4.95,
                    fontweight="bold" if ("+Gen." in lbl or lbl in ("MLP", "+CE Twin")) else "normal", color="#0F172A")
    pw0, pr0 = td2["mlp_p64_val_wd"]["proto_wrong_acc"]["mean"], td2["mlp_p64_val_wd"]["proto_right_acc"]["mean"]
    pw1, pr1 = td2["ens_mlp_rcg100"]["proto_wrong_acc"]["mean"], td2["ens_mlp_rcg100"]["proto_right_acc"]["mean"]
    ax.annotate("", xy=(pw1 - 0.005, pr1), xytext=(pw0 + 0.005, pr0),
                arrowprops=dict(arrowstyle="-|>", color=OI["blue"], lw=1.25))
    ax.set_xlim(0.402, 0.594)
    ax.set_ylim(0.900, 0.992)
    ax.set_xlabel("Atypical (Proto-Wrong) Acc.")
    ax.set_ylabel("Typical (Proto-Right) Acc.")
    ax.set_title("(b) Atypical Rescue (2,000)", pad=5)
    ax.grid(True, ls=":", lw=0.5, alpha=0.5)

    # (c) Disjoint 9M Priors & Classic Per-Class Density Controls (2-wt fusion)
    ax = axs[2]
    a_specs = [
        ("Random Diff.", "ens_mlp_rand100", "mlp_rand100_minus_mlp", p5_3, p2_3, OI["slate"]),
        ("k-NN Density", "ens_mlp_knn_dens", None, p5_3, p2_3, OI["slate"]),
        ("Per-Class AE", "ens_mlp_ae", "mlp_ae_minus_mlp", p5_3, p2_3, OI["slate"]),
        ("CIFAR 9M Diff.", "ens_mlp_diff_cif45k_100", "mlp_diff_cif45k_100_minus_mlp", p5_3, p2_3, OI["orange"]),
        ("VAE (In1k, 0n)", "ens_mlp_vae_in1k_elbo", "mlp_vae_in1k_elbo_minus_mlp", p5_3, p2_3, "#EAB308"),
        ("Dropout DAE", "ens_mlp_dae_in1k_m25", "mlp_dae_in1k_m25_minus_mlp", p5_3, p2_3, OI["purple"]),
        ("ImageNet 9M Diff.", "ens_mlp_bb2_100", "mlp_bb2_100_minus_mlp", p5_3, p2_3, OI["green"]),
        ("ImageNet 63M Diff.", "ens_mlp_rcg100", "mlp_rcg_valt_minus_mlp", p5_2, p2_2, OI["blue"]),
    ]
    ya = np.arange(len(a_specs))
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, (_, mk, pk, pm5, pm2, col) in enumerate(a_specs):
        v5, e5 = _diff_se(d5, "500", mk, "mlp_p64_val_wd", pm5, pk)
        v2, e2 = _diff_se(d2, "2000", mk, "mlp_p64_val_wd", pm2, pk)
        ax.barh(i + h / 2, v5, height=h, xerr=e5, color=col, edgecolor="#1E293B", lw=0.45, alpha=0.95,
                error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.2))
        ax.barh(i - h / 2, v2, height=h, xerr=e2, color=col, edgecolor="#1E293B", lw=0.45, alpha=0.55, hatch="///",
                error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.2))
    ax.set_yticks(ya)
    ax.set_yticklabels([x[0] for x in a_specs], fontsize=5.35)
    ax.set_xlim(-0.004, 0.036)
    ax.set_xlabel("CE Drop Below MLP (2-wt)")
    ax.set_title("(c) Priors vs. Classic Density", pad=5)

    h_leg = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.55, label="500 trials (N=5)"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.55, hatch="///", label="2,000 trials (N=5)"),
    ]
    fig.tight_layout(w_pad=0.85)
    axs[0].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.26), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.8)
    axs[2].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.26), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.8)
    _save(fig, "fig2_multiscale_centerpiece")


def plot_fig3():
    """Post-Hoc RT Familiarity Audit: (a) Honest 3-Group Equal-Footing Comparison (incl. Uncond. CIFAR 9M!), (b) Robustness & Same-45k Specificity."""
    d5 = json.load(open(os.path.join(ROOT, "results", "r22_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r22_c10_2000_complete.json")))

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.38), gridspec_kw={"width_ratios": [1.55, 1.05]})

    # (a) Equal-Footing RT Atypicality with HONEST 3-group separation + Unconditional CIFAR 9M INCLUDED!
    ax = axs[0]
    at_items = [
        # Group 1: Out-of-domain (ImageNet, class-agnostic)
        ("1-NN\nIn1k-50k", "eq_nn1_in1k50k_atyp", OI["slate"]),
        ("Uncond.\nIn1k 63M", "eq_uncond_rcg_atyp", OI["slate"]),
        # Group 2: Class-adapted models (5k/63M/In1k)
        ("GCM\n(5k)", "eq_gcm_atyp", OI["purple"]),
        ("CE Twin\nIn1k 63M", "eq_c1_fused_atyp", OI["orange"]),
        ("Per-Class\nAE (5k)", "eq_ae_atyp", OI["sky"]),
        ("In1k 9M\nDiff.", "eq_bb2_atyp", OI["green"]),
        ("VAE\n(In1k)", "eq_vae_elbo_atyp", "#EAB308"),
        ("In1k 63M\nDiff.", "eq_rcg100_atyp", OI["blue"]),
        # Group 3: In-domain familiarity (5k & 45k CIFAR)
        ("Gauss.\n(5k)", "eq_gauss_uncond_5k_atyp", OI["vermilion"]),
        ("1-NN\n(5k)", "eq_nn1_cif5k_atyp", OI["vermilion"]),
        ("10-NN\n(45k)", "eq_nn10_cif45k_atyp", OI["vermilion"]),
        ("1-NN\n(45k)", "eq_nn1_cif45k_atyp", OI["vermilion"]),
        ("Adapted\nCIF 9M", "eq_diff_cif45k_atyp", OI["red"]),
        ("Uncond.\nCIF 9M", "eq_uncond_cif45k_atyp", "#7F1D1D"),
    ]
    xt = np.arange(len(at_items))
    w = 0.39
    r5 = [d5["atypicality"][k]["zrt_rho"]["mean"] for _, k, _ in at_items]
    e5 = [d5["atypicality"][k]["zrt_rho"]["se"] for _, k, _ in at_items]
    r2 = [d2["atypicality"][k]["zrt_rho"]["mean"] for _, k, _ in at_items]
    e2 = [d2["atypicality"][k]["zrt_rho"]["se"] for _, k, _ in at_items]
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axvline(1.5, color="#94A3B8", ls="--", lw=0.7)
    ax.axvline(7.5, color="#94A3B8", ls="--", lw=0.7)
    for i, (_, _, col) in enumerate(at_items):
        ax.bar(xt[i] - w / 2, r5[i], width=w, yerr=e5[i], color=col, edgecolor="#1E293B", lw=0.45, alpha=0.95,
               error_kw=dict(ecolor="#0F172A", lw=0.55, capsize=0.9))
        ax.bar(xt[i] + w / 2, r2[i], width=w, yerr=e2[i], color=col, edgecolor="#1E293B", lw=0.45, alpha=0.55, hatch="///",
               error_kw=dict(ecolor="#0F172A", lw=0.55, capsize=0.9))
    ax.text(0.5, 0.212, "OOD", ha="center", fontsize=5.1, color="#475569", fontweight="bold")
    ax.text(4.5, 0.212, "Class-Adapted", ha="center", fontsize=5.1, color=OI["blue"], fontweight="bold")
    ax.text(10.5, 0.212, "In-Domain Familiarity", ha="center", fontsize=5.1, color=OI["red"], fontweight="bold")
    ax.set_xticks(xt)
    ax.set_xticklabels([x[0] for x in at_items], fontsize=4.65, rotation=42, ha="right", rotation_mode="anchor")
    ax.set_ylim(-0.075, 0.232)
    ax.set_ylabel("Partial Spearman $\\rho$ with $z$-RT")
    ax.set_title("(a) Equal-Footing RT Atypicality (Post Hoc)", pad=5)

    # (b) Robustness & Same-45k Specificity of Unconditional In-Domain Diffusion
    ax = axs[1]
    rob_items = [
        ("Equal-footing\n(margins+ent.)", "eq_uncond_cif45k_atyp", "#7F1D1D"),
        ("+ Human ent.\n& true-class p", "eq_uncond_cif45k_hum", OI["red"]),
        ("+ 5 low-level\nimage stats", "eq_uncond_cif45k_low", OI["vermilion"]),
        ("+ Same-45k\n(1/10-NN+Gauss)", "eq_uncond_cif45k_given_same45k", OI["blue"]),
        ("Reverse:\n10-NN | Diff.", "eq_nn10_45k_given_uncond_cif45k", OI["slate"]),
    ]
    xr = np.arange(len(rob_items))
    rr5 = [d5["atypicality"][k]["zrt_rho"]["mean"] for _, k, _ in rob_items]
    re5 = [d5["atypicality"][k]["zrt_rho"]["se"] for _, k, _ in rob_items]
    rr2 = [d2["atypicality"][k]["zrt_rho"]["mean"] for _, k, _ in rob_items]
    re2 = [d2["atypicality"][k]["zrt_rho"]["se"] for _, k, _ in rob_items]
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axvline(3.5, color="#94A3B8", ls=":", lw=0.8)
    for i, (_, _, col) in enumerate(rob_items):
        ax.bar(xr[i] - w / 2, rr5[i], width=w, yerr=re5[i], color=col, edgecolor="#1E293B", lw=0.45, alpha=0.95,
               error_kw=dict(ecolor="#0F172A", lw=0.6, capsize=1.1))
        ax.bar(xr[i] + w / 2, rr2[i], width=w, yerr=re2[i], color=col, edgecolor="#1E293B", lw=0.45, alpha=0.55, hatch="///",
               error_kw=dict(ecolor="#0F172A", lw=0.6, capsize=1.1))
        val_txt = f"{rr2[i]:+.2f}"
        y_pos = (rr2[i] + re2[i] + 0.008) if rr2[i] >= 0 else (rr2[i] - re2[i] - 0.018)
        ax.text(xr[i] + w / 2, y_pos, val_txt, ha="center", va="bottom" if rr2[i] >= 0 else "top",
                fontsize=5.2, fontweight="bold", color=col if col != OI["slate"] else "#334155")
    ax.set_xticks(xr)
    ax.set_xticklabels([x[0] for x in rob_items], fontsize=4.95, rotation=28, ha="right", rotation_mode="anchor")
    ax.set_ylim(-0.105, 0.232)
    ax.set_ylabel("Partial $\\rho$ with $z$-RT")
    ax.set_title("(b) Robustness & Same-45k Specificity", pad=5)

    h_leg = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.55, label="500 trials (N=5)"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.55, hatch="///", label="2,000 trials (N=5)"),
    ]
    fig.tight_layout(w_pad=0.95)
    axs[0].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.36), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.8)
    axs[1].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.36), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=5.8)
    _save(fig, "fig3_rt_familiarity_and_robustness")


def plot_fig4_case_studies():
    """Real CIFAR-10H Photograph Case Studies: (a) Rescued Atypical Photos, (b) Matched-Confidence Familiarity-RT Pairs."""
    cs = json.load(open(os.path.join(ROOT, "results", "r22_case_studies.json")))
    imgs = _load_cifar_imgs()
    rescued = cs["rescued_atypical"]
    pairs = cs["matched_conf_familiarity_pairs"]

    fig = plt.figure(figsize=(7.0, 2.48))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 44.0); ax.axis("off")

    def place_photo(idx, x, y, w, h, border):
        ax.imshow(imgs[idx], extent=[x, x + w, y, y + h], aspect="auto", zorder=3, interpolation="nearest")
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.35, zorder=4))

    # Left half: Panel (a) Rescued Atypical Photographs (2x2 grid)
    ax.add_patch(FancyBboxPatch((0.4, 0.8), 47.4, 42.2, boxstyle="round,pad=0.3,rounding_size=0.9", fc="#F8FAFC", ec="#CBD5E1", lw=0.9))
    ax.text(24.1, 41.8, "(a) Rescued Atypical Photos (Proto- & MLP-Wrong $\\to$ Hybrid-Right)",
            ha="center", va="top", fontsize=6.05, fontweight="bold", color=OI["blue"])

    positions_a = [(1.8, 22.0), (25.0, 22.0), (1.8, 2.4), (25.0, 2.4)]
    for item, (bx, by) in zip(rescued[:4], positions_a):
        ax.add_patch(FancyBboxPatch((bx, by), 21.8, 17.2, boxstyle="round,pad=0.2,rounding_size=0.6", fc="white", ec="#E2E8F0", lw=0.75))
        place_photo(item["global_test_idx"], bx + 0.9, by + 4.3, 8.6, 11.8, OI["blue"])
        tx = bx + 10.4
        ax.text(tx, by + 15.8, f"True: {item['true_class']}", ha="left", va="top", fontsize=6.0, fontweight="bold", color=OI["ink"])
        ax.text(tx, by + 12.6, f"Human: {item['human_agree_pct']:.0f}%", ha="left", va="top", fontsize=5.5, color="#334155")
        ax.text(tx, by + 9.6, f"MLP: {item['mlp_pred']}", ha="left", va="top", fontsize=5.4, color=OI["vermilion"], fontweight="bold")
        ax.text(tx, by + 6.8, f"($p_\\mathrm{{true}}={item['mlp_p_true']:.2f}$)", ha="left", va="top", fontsize=5.2, color=OI["vermilion"])
        ax.text(tx, by + 3.6, f"Hyb: $p={item['hyb_p_true']:.2f}$", ha="left", va="top", fontsize=5.5, color=OI["green"], fontweight="bold")
        ax.text(bx + 5.2, by + 2.3, f"#{item['global_test_idx']}", ha="center", va="center", fontsize=4.9, color="#64748B")

    # Right half: Panel (b) Matched-Confidence Familiarity-RT Pairs (3 rows x 2 photos)
    ax.add_patch(FancyBboxPatch((49.4, 0.8), 50.2, 42.2, boxstyle="round,pad=0.3,rounding_size=0.9", fc="#FFFBF7", ec="#FED7AA", lw=0.9))
    ax.text(74.5, 41.8, "(b) Matched High MLP Confidence ($p \\geq .90$): Familiar vs. Atypical RT",
            ha="center", va="top", fontsize=6.5, fontweight="bold", color=OI["red"])

    row_ys = [27.4, 14.8, 2.2]
    for pair, ry in zip(pairs[:3], row_ys):
        tf = pair["typical_fast"]
        asw = pair["atypical_slow"]
        ax.add_patch(FancyBboxPatch((50.6, ry), 47.8, 11.4, boxstyle="round,pad=0.18,rounding_size=0.55", fc="white", ec="#E2E8F0", lw=0.75))
        # Fast / typical photo (left)
        place_photo(tf["global_test_idx"], 51.4, ry + 1.1, 7.6, 9.2, OI["green"])
        rt_f = f"{tf['median_rt_ms']:.0f}ms" if tf["median_rt_ms"] else f"z={tf['z_rt']:+.2f}"
        ax.text(59.8, ry + 10.3, f"{pair['class'].title()} (Typical)", ha="left", va="top", fontsize=5.5, fontweight="bold", color=OI["green"])
        ax.text(59.8, ry + 7.5, f"MLP {tf['mlp_p_true']:.2f} | Atyp {tf['atyp_percentile']:.0f}%", ha="left", va="top", fontsize=5.0, color="#334155")
        ax.text(59.8, ry + 4.4, f"RT: {rt_f} (z={tf['z_rt']:+.2f})", ha="left", va="top", fontsize=5.2, fontweight="bold", color="#065F46")
        # Slow / atypical photo (right)
        place_photo(asw["global_test_idx"], 74.8, ry + 1.1, 7.6, 9.2, OI["red"])
        rt_s = f"{asw['median_rt_ms']:.0f}ms" if asw["median_rt_ms"] else f"z={asw['z_rt']:+.2f}"
        ax.text(83.2, ry + 10.3, f"{pair['class'].title()} (Atypical)", ha="left", va="top", fontsize=5.5, fontweight="bold", color=OI["red"])
        ax.text(83.2, ry + 7.5, f"MLP {asw['mlp_p_true']:.2f} | Atyp {asw['atyp_percentile']:.0f}%", ha="left", va="top", fontsize=5.0, color="#334155")
        ax.text(83.2, ry + 4.4, f"RT: {rt_s} (z={asw['z_rt']:+.2f})", ha="left", va="top", fontsize=5.2, fontweight="bold", color="#991B1B")

    _save(fig, "fig4_stimulus_case_studies")


def plot_supp_unique_var():
    """Move dense 17-cell unique-variance bar chart cleanly into Supplement."""
    d5 = json.load(open(os.path.join(ROOT, "results", "r22_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r22_c10_2000_complete.json")))
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    uv_items = [
        ("Exact100", "exact_t100"), ("Rand100", "rand_t100"), ("RCG600", "rcg_t600"),
        ("LoRA-w", "lorace_wide_rcg"), ("DDAE-w", "ddae_wide_rcg"),
        ("C1-Rand", "c1_rand_fused"), ("C1-CIF45k", "c1_cif45k_fused"), ("C1-RCG", "c1_rcg_fused"),
        ("C1-GenInit", "c1_geninit_rcg"), ("VAE-In1k", "vae_in1k_elbo"),
        ("DAE val-m", "dae_in1k_val_m"), ("DAE m25", "dae_in1k_m25"),
        ("BB2 100", "bb2_t100"), ("RCG 100", "rcg_t100"),
        ("Diff*CIF45k", "diff_cif45k_t100"), ("DAE*vm", "dae_cif45k_val_m"), ("DAE*25", "dae_cif45k_m25"),
    ]
    xu = np.arange(len(uv_items))
    rel5 = [d5["unique_var_no1nn"][k]["reliable_unique_var"] for _, k in uv_items]
    rel2 = [d2["unique_var_no1nn"][k]["reliable_unique_var"] for _, k in uv_items]
    w2 = 0.40
    ax.bar(xu - w2 / 2, rel5, width=w2, color=OI["blue"], edgecolor="#1E293B", lw=0.45, label="500 trials: $(1{-}R^2)r_{\\text{seed}}$")
    ax.bar(xu + w2 / 2, rel2, width=w2, color=OI["green"], edgecolor="#1E293B", lw=0.45, hatch="///", label="2,000 trials: $(1{-}R^2)r_{\\text{seed}}$")
    ax.axvline(5.5, color="#64748B", ls="--", lw=0.7)
    ax.axvline(13.5, color="#94A3B8", ls=":", lw=0.7)
    ax.set_xticks(xu)
    ax.set_xticklabels([x[0] for x in uv_items], fontsize=5.8, rotation=38, ha="right", rotation_mode="anchor")
    ax.set_ylim(0.0, 0.50)
    ax.set_ylabel("Reliability-Wtd. Unique Var.")
    ax.set_title("Reliability-Weighted Unique Logit Variance Beyond 5 Baselines (All 17 Cells)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.2)
    fig.tight_layout()
    _save(fig, "fig_supp2_unique_var")


def main():
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4_case_studies()
    plot_supp_unique_var()
    print("ALL ROUND 22 FIGURES GENERATED.")


if __name__ == "__main__":
    main()
