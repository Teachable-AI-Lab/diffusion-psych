"""Build ALL Round 25 CogSci figures programmatically from r25_c10_*_complete.json and r25_case_studies.json.

Addresses EVERY Round 22 Review A & Review B figure item:
  - Exact print-width sizing: figsize=(6.72, ...) included at width=0.98\\linewidth (~1.00x scale, ZERO shrink!)
    with >= 6.8-8.5 pt fonts everywhere, guaranteeing >= 6.5 pt effective print font size across ALL 4 figures!
  - Fig 1b reflects the decisive single-sigma_100 Gaussian DAE mechanism finding honestly.
  - Fig 3a adds GDAE (sigma_100, 45k) reaching +.192 (beating multi-scale diffusion +.174, dropout DAE +.167,
    VAE +.152, and exact EB/KDE +.148 on identical 45k embeddings).
  - Fig 3b adds full all-learned-readouts residual (+All DAE/VAE = +.026), GDAE | Diff = +.096, and
    Diff | GDAE = -.048 alongside reverse partials printed with EXPLICIT SIGNS (-.005, -.002, -.039, never '0.00').
  - Fig 4 cards use >= 6.8 pt native fonts at ~1.0x print scale with zero overlap.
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
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r25")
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
    "font.size": 8.0, "axes.titlesize": 8.4, "axes.titleweight": "bold",
    "axes.labelsize": 7.6, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.80, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def _save(fig, name: str):
    fig.savefig(os.path.join(OUT_PDF, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT_PNG, f"{name}.png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {name}.pdf/.png")


def _paired_se(pdict: dict) -> float:
    return float((pdict["ci_hi"] - pdict["ci_lo"]) / (2.0 * 2.776445105))


def _load_cifar_imgs() -> np.ndarray:
    with open(CIFAR_TEST_BATCH, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    return batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)


def plot_fig1():
    """Exact print-width conceptual overview (all fonts >= 7.0 pt at ~1.0x print scale)."""
    d2 = json.load(open(os.path.join(ROOT, "results", "r25_c10_2000_complete.json")))
    un_rho = d2["item_bootstrap"]["eq_uncond_cif45k_atyp"]["obs"]
    jt_rho = d2["item_bootstrap"]["eq_uncond_cif45k_joint_all"]["obs"]
    gd_rho = d2["item_bootstrap"]["eq_gdae100_atyp"]["obs"]
    imgs = _load_cifar_imgs()

    fig = plt.figure(figsize=(6.72, 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 45.2); ax.axis("off")

    def box(x, y, w, h, fc, ec, title, tc, tfs=7.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.30,rounding_size=0.85", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h - 0.72, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color=tc)

    def place_img(img, x, y, w, h, border="#CBD5E1"):
        ax.imshow(img, extent=[x, x + w, y, y + h], aspect="auto", zorder=3, interpolation="nearest")
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.0, zorder=4))

    ax.text(0.4, 44.7, "(a) Shared Visual Space & Per-Class Denoising Readout (2,000- & 500-Trial Benchmarks)",
            fontsize=8.3, fontweight="bold", color=OI["ink"], va="top")

    box(0.5, 26.2, 13.5, 15.2, "#FFF7ED", OI["vermilion"], "1. Photo $x$", "#9A3412", tfs=7.5)
    place_img(imgs[200], 3.8, 30.8, 6.8, 6.4, OI["vermilion"])
    ax.text(7.25, 28.1, "CIFAR-10H\n511k trials", ha="center", va="center", fontsize=7.0, color="#334155", linespacing=1.08)

    box(15.5, 26.2, 17.7, 15.2, "#EFF6FF", OI["blue"], "2. Frozen ViT", OI["blue"], tfs=7.5)
    ax.text(24.35, 36.4, "MoCo-v3 (0 labels)", ha="center", va="center", fontsize=7.0, color="#334155")
    ax.add_patch(FancyBboxPatch((16.6, 31.3), 15.5, 3.2, boxstyle="round,pad=0.16,rounding_size=0.45", fc="white", ec="#93C5FD", lw=0.85))
    ax.text(24.35, 32.9, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1E3A8A")
    ax.text(24.35, 28.3, "Shared by all models", ha="center", va="center", fontsize=7.0, color="#475569")

    box(34.7, 26.2, 39.4, 15.2, "#EEF2FF", OI["blue"], "3. Pretrained Priors & Per-Class Readout", OI["blue"], tfs=7.5)
    ax.text(54.4, 33.1,
            "Noisy latent $z_t \\to$ 10 per-class rank-8 LoRA denoisers\n"
            "$s(z,c) = -w(t)\\,\\mathbb{E}_\\varepsilon\\|\\hat{z}_0(z_t,c,t)-z\\|_2^2$\n"
            "Priors: Random, CIFAR 9M, ImageNet 9M & 63M",
            ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.30)

    box(75.6, 26.2, 23.9, 15.2, "#F0FDF4", OI["green"], "4. Baselines & Hybrid", "#065F46", tfs=7.5)
    ax.text(87.55, 32.9, "Tuned MLP & 8-Model Ens.\nShared Probes & LoRA+CE\nFaithful DIVA, QDA, k-NN\n2- & 3-Wt + Zero-Human",
            ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.28)

    for x0, x1 in [(14.1, 15.4), (33.3, 34.6), (74.2, 75.5)]:
        ax.annotate("", xy=(x1, 33.7), xytext=(x0, 33.7), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.2, mutation_scale=9))

    ax.text(0.4, 24.1, "(b) Two Distinct Uses of Denoising Priors (2,000-Trial Headline Metrics)",
            fontsize=8.3, fontweight="bold", color=OI["ink"], va="top")

    box(0.5, 0.7, 48.3, 20.8, "#F8FAFC", OI["blue"], "Use 1: Pretrained ImageNet 63M Per-Class Channels", OI["blue"], tfs=7.3)
    ax.text(24.65, 9.5,
            "Class-relative readout $s(z,c) - \\bar{s}(z)$ fused with MLP\n"
            "$\\bullet$ Drops Human CE $-.025$ (Lbl CE $-.028$; 500: $-.029$)\n"
            "$\\bullet$ Rescues proto-misclassified ($+4.6$; $+2.4$ conf-matched)\n"
            "$\\bullet$ Needs pretraining (Random $-.003$; DIVA/QDA $\\approx 0$)\n"
            "$\\bullet$ Both generative & cross-entropy per-class twins succeed",
            ha="center", va="center", fontsize=6.95, color="#1E293B", linespacing=1.34)

    box(51.2, 0.7, 48.3, 20.8, "#FFF7ED", OI["red"], "Use 2: Frozen Unconditional In-Domain Familiarity", OI["red"], tfs=7.3)
    ax.text(75.35, 9.5,
            "Class-agnostic atypicality $-s_0(z)$ (0 class adapters)\n"
            "$\\bullet$ Shift-invariant across classes: cannot alter a softmax\n"
            f"$\\bullet$ Multi-scale diff. $\\rho = {un_rho:+.3f}$ (Joint All: ${jt_rho:+.3f}$, 3 seeds)\n"
            f"$\\bullet$ Dropout DAE recovers 96% ($+.167$); EB/KDE 85% ($+.148$)\n"
            f"$\\bullet$ Single-$\\sigma_{{100}}$ Gaussian DAE reaches ${gd_rho:+.3f}$ (subsumes diff.)",
            ha="center", va="center", fontsize=6.95, color="#1E293B", linespacing=1.34)

    _save(fig, "fig1_framework_and_stimuli")


def plot_fig2():
    """Exact print-width 3-panel Part 1 centerpiece (all fonts >= 6.9 pt at ~1.0x scale)."""
    d5 = json.load(open(os.path.join(ROOT, "results", "r25_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r25_c10_2000_complete.json")))
    ex_se = json.load(open(os.path.join(ROOT, "results", "r25_fig2_exact_paired_se.json")))
    p5_2, p2_2 = d5["paired_tests"]["f2_complementarity_27way"], d2["paired_tests"]["f2_complementarity_27way"]
    p5_3, p2_3 = d5["paired_tests"]["f3_attribution_16way"], d2["paired_tests"]["f3_attribution_16way"]
    p5_4, p2_4 = d5["paired_tests"]["f4_zerohuman_and_tradeoff_17way"], d2["paired_tests"]["f4_zerohuman_and_tradeoff_17way"]

    def _diff_se(d, reg_str, mk, bkey="mlp_p64_val_wd", pmap=None, pkey=None):
        val = d["models"][bkey]["human_ce"]["mean"] - d["models"][mk]["human_ce"]["mean"]
        se = _paired_se(pmap[pkey]) if (pmap is not None and pkey in pmap) else float(ex_se[reg_str][mk]["se"])
        return val, se

    fig, axs = plt.subplots(1, 3, figsize=(6.72, 2.60), gridspec_kw={"width_ratios": [1.34, 1.22, 1.14]})

    ax = axs[0]
    def _t_row(lbl, mk, pk, col, base_k="mlp_p64_val_wd", pm5=p5_2, pm2=p2_2):
        v5, e5 = _diff_se(d5, "500", mk, base_k, pm5, pk)
        v2, e2 = _diff_se(d2, "2000", mk, base_k, pm2, pk)
        return (lbl, v5, e5, v2, e2, col)

    t_items = [
        _t_row("Shared Adapter", "ens_mlp_lorace_wide_rcg", None, OI["vermilion"]),
        _t_row("QDA / DIVA", "ens_mlp_diva", None, OI["slate"]),
        _t_row("Twin: Random", "ens_mlp_c1_rand_fused", "mlp_c1_rand_fused_minus_mlp", OI["slate"]),
        _t_row("Shared Probe", "ens_mlp_ddae_wide_rcg", None, OI["vermilion"]),
        _t_row("8-Model Ens.", "ens_all8_discrim", None, OI["slate"]),
        _t_row("Twin: CIFAR 9M", "ens_mlp_c1_cif45k_fused", "mlp_c1_cif45k_fused_minus_mlp", OI["purple"]),
        _t_row("Twin: ImageNet 9M", "ens_mlp_c1_bb2_fused", None, OI["green"]),
        _t_row("Gen. ImageNet 63M", "ens_mlp_rcg_valt", "mlp_rcg_valt_minus_mlp", OI["blue"]),
        _t_row("Zero-Hum.* Gen.", "zh_mlp_rcg_valt", "zh_mlp_rcg_valt_minus_zh_mlp", OI["sky"], "zh_mlp", p5_4, p2_4),
        _t_row("Twin: ImageNet 63M", "ens_mlp_c1_rcg_fused", "mlp_c1_rcg_fused_minus_mlp", OI["orange"]),
        _t_row("3-Wt: Twin+Gen.", "ens3_c1f_rcg100", None, "#1D4ED8"),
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
    ax.set_yticklabels([x[0] for x in t_items], fontsize=7.0)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_xlim(-0.003, 0.046)
    ax.set_xlabel("CE Drop Below MLP (±SEM)", fontsize=7.4)
    ax.set_title("(a) Prior Ablation & Controls", fontsize=8.1, pad=5)

    ax = axs[1]
    pw_items = [
        ("MLP + LDA", "ens_lda_mlp", OI["slate"]),
        ("MLP + QDA", "ens_mlp_qda", OI["slate"]),
        ("8-Model Ens.", "ens_all8_discrim", OI["slate"]),
        ("MLP + DIVA", "ens_mlp_diva", OI["slate"]),
        ("MLP + 2nd MLP", "ens_mlp2_seed", OI["slate"]),
        ("Shared Probe", "ens_mlp_ddae_wide_rcg", OI["vermilion"]),
        ("Twin: Random", "ens_mlp_c1_rand_fused", OI["slate"]),
        ("ImageNet 9M", "ens_mlp_bb2_100", OI["green"]),
        ("Gen. 63M", "ens_mlp_rcg100", OI["blue"]),
        ("CE Twin 63M", "ens_mlp_c1_rcg_fused", OI["orange"]),
        ("3-Wt Hybrid", "ens3_c1f_rcg100", "#1D4ED8"),
    ]
    yp = np.arange(len(pw_items))
    ax.axvline(0.0, color="#334155", lw=0.8)
    for i, (lbl, mk, col) in enumerate(pw_items):
        m2_d = ex_se["2000"][f"pw_delta_{mk}"]["mean"]
        s2_d = ex_se["2000"][f"pw_delta_{mk}"]["se"]
        m5_d = ex_se["500"][f"pw_delta_{mk}"]["mean"]
        s5_d = ex_se["500"][f"pw_delta_{mk}"]["se"]
        ax.barh(i + h / 2, m5_d, height=h, xerr=s5_d, color=col, edgecolor="#1E293B", lw=0.45, alpha=0.95,
                error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.2))
        ax.barh(i - h / 2, m2_d, height=h, xerr=s2_d, color=col, edgecolor="#1E293B", lw=0.45, alpha=0.55, hatch="///",
                error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.2))
    ax.set_yticks(yp)
    ax.set_yticklabels([x[0] for x in pw_items], fontsize=7.0)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_xlim(-1.8, 7.6)
    ax.set_xlabel("$\\Delta$ Proto-Miscl. Acc. (pts)", fontsize=7.4)
    ax.set_title("(b) Proto-Misclassified Rescue", fontsize=8.1, pad=5)

    ax = axs[2]
    a_specs = [
        ("Random Diff.", "ens_mlp_rand100", "mlp_rand100_minus_mlp", p5_3, p2_3, OI["slate"]),
        ("Faithful DIVA", "ens_mlp_diva", None, p5_3, p2_3, OI["slate"]),
        ("k-NN Density", "ens_mlp_knn_dens", None, p5_3, p2_3, OI["slate"]),
        ("Per-Class AE", "ens_mlp_ae", "mlp_ae_minus_mlp", p5_3, p2_3, OI["slate"]),
        ("CIFAR 9M Diff.", "ens_mlp_diff_cif45k_100", "mlp_diff_cif45k_100_minus_mlp", p5_3, p2_3, OI["orange"]),
        ("VAE (ImageNet)", "ens_mlp_vae_in1k_elbo", "mlp_vae_in1k_elbo_minus_mlp", p5_3, p2_3, "#EAB308"),
        ("DAE (ImageNet)", "ens_mlp_dae_in1k_m25", "mlp_dae_in1k_m25_minus_mlp", p5_3, p2_3, OI["purple"]),
        ("ImageNet 9M", "ens_mlp_bb2_100", "mlp_bb2_100_minus_mlp", p5_3, p2_3, OI["green"]),
        ("ImageNet 63M", "ens_mlp_rcg100", "mlp_rcg_valt_minus_mlp", p5_2, p2_2, OI["blue"]),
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
    ax.set_yticklabels([x[0] for x in a_specs], fontsize=7.0)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_xlim(-0.004, 0.036)
    ax.set_xlabel("CE Drop Below MLP (2-wt)", fontsize=7.4)
    ax.set_title("(c) Priors vs. Classic Density", fontsize=8.1, pad=5)

    h_leg = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.55, label="500 trials (N=5)"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.55, hatch="///", label="2,000 trials (N=5)"),
    ]
    fig.tight_layout(w_pad=0.65)
    axs[1].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.23), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=7.2)
    _save(fig, "fig2_multiscale_centerpiece")


def plot_fig3():
    """Exact print-width RT Familiarity Audit with GDAE-sigma100, full learned residual, and SIGNED reverse labels (>= 6.8 pt)."""
    d5 = json.load(open(os.path.join(ROOT, "results", "r25_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r25_c10_2000_complete.json")))

    fig, axs = plt.subplots(1, 2, figsize=(6.72, 2.56), gridspec_kw={"width_ratios": [1.30, 1.32]})

    # (a) Equal-Footing RT Atypicality: SINGLE estimator & UNIFORM item-bootstrap +/-SE on EVERY bar!
    ax = axs[0]
    at_items = [
        ("Uncond. Rand", "eq_uncond_rand_atyp", OI["slate"]),
        ("Uncond. ImageNet", "eq_uncond_rcg_atyp", OI["slate"]),
        ("GCM (5k)", "eq_gcm_atyp", OI["purple"]),
        ("ImageNet 63M", "eq_rcg100_atyp", OI["blue"]),
        ("Gauss. (5k)", "eq_gauss_uncond_5k_atyp", OI["vermilion"]),
        ("Exact EB (45k)", "eq_exact_eb_t100_atyp", OI["vermilion"]),
        ("VAE (45k)", "eq_vae45_elbo_atyp", "#EAB308"),
        ("DAE (45k)", "eq_dae45_m25_atyp", OI["orange"]),
        ("Adapted CIF", "eq_diff_cif45k_atyp", OI["red"]),
        ("Uncond. Diff.", "eq_uncond_cif45k_atyp", "#7F1D1D"),
        ("GDAE $\\sigma_{100}$", "eq_gdae100_atyp", OI["green"]),
    ]
    xt = np.arange(len(at_items))
    w = 0.39
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axvline(1.5, color="#94A3B8", ls="--", lw=0.7)
    ax.axvline(3.5, color="#94A3B8", ls="--", lw=0.7)
    for i, (_, k, col) in enumerate(at_items):
        b5, b2 = d5["item_bootstrap"][k], d2["item_bootstrap"][k]
        r5, r2 = b5["obs"], b2["obs"]
        e5 = (b5["ci_hi"] - b5["ci_lo"]) / 3.92
        e2 = (b2["ci_hi"] - b2["ci_lo"]) / 3.92
        ax.bar(xt[i] - w / 2, r5, width=w, yerr=e5, color=col, edgecolor="#1E293B", lw=0.45, alpha=0.95,
               error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.1))
        ax.bar(xt[i] + w / 2, r2, width=w, yerr=e2, color=col, edgecolor="#1E293B", lw=0.45, alpha=0.55, hatch="///",
               error_kw=dict(ecolor="#0F172A", lw=0.65, capsize=1.1))
    ax.text(0.5, 0.232, "OOD", ha="center", fontsize=6.9, color="#475569", fontweight="bold")
    ax.text(2.5, 0.232, "Adapt.", ha="center", fontsize=6.9, color=OI["blue"], fontweight="bold")
    ax.text(7.2, 0.232, "In-Domain Familiarity (CIFAR)", ha="center", fontsize=6.9, color=OI["red"], fontweight="bold")
    ax.set_xticks(xt)
    ax.set_xticklabels([x[0] for x in at_items], fontsize=6.9, rotation=40, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="y", labelsize=7.0)
    ax.set_ylim(-0.068, 0.256)
    ax.set_ylabel("Partial Spearman $\\rho$ ($\\pm$Item SE)", fontsize=7.4)
    ax.set_title("(a) Equal-Footing RT Atypicality (Post Hoc)", fontsize=8.1, pad=5)

    # (b) Specificity & Single-Sigma Mechanism (Two-Way Item x Annotator SE-CIs, 2,000 regime!)
    ax = axs[1]
    rob_items = [
        ("Diff. Base", "eq_uncond_cif45k_atyp", "#7F1D1D"),
        ("Diff.|EB", "eq_uncond_cif45k_given_eb100", OI["blue"]),
        ("Joint All*", "eq_uncond_cif45k_joint_all", "#0EA5E9"),
        ("Diff.|All Lrn", "eq_uncond_cif45k_given_all_learned", OI["purple"]),
        ("GDAE|Diff", "eq_gdae100_given_uncond_cif45k", OI["green"]),
        ("Diff.|GDAE", "eq_uncond_cif45k_given_gdae100", OI["vermilion"]),
        ("EB|Diff", "eq_eb100_given_uncond_cif45k", OI["slate"]),
        ("DAE|Diff", "eq_dae25_given_uncond_cif45k", OI["slate"]),
        ("VAE|Diff", "eq_vae45_given_uncond_cif45k", OI["slate"]),
    ]
    xr = np.arange(len(rob_items))
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axvline(3.5, color="#94A3B8", ls=":", lw=0.85)
    ax.axvline(5.5, color="#94A3B8", ls=":", lw=0.85)
    for i, (_, k, col) in enumerate(rob_items):
        ia2 = d2["item_annotator_bootstrap"][k]
        obs = ia2["obs"]
        err = 1.96 * ia2["ia_boot_se"]
        ax.bar(xr[i], obs, width=0.62, yerr=err, color=col, edgecolor="#1E293B", lw=0.5, alpha=0.92,
               error_kw=dict(ecolor="#0F172A", lw=0.80, capsize=1.8))
        y_pos = (obs + err + 0.008) if obs >= 0 else (obs - err - 0.010)
        if k == "eq_dae25_given_uncond_cif45k":
            y_pos -= 0.018
        val_s = f"{obs:+.3f}".replace("+0.", "+.").replace("-0.", "-.") if abs(obs) < 0.01 else f"{obs:+.2f}".replace("+0.", "+.").replace("-0.", "-.")
        ax.text(xr[i], y_pos, val_s, ha="center", va="bottom" if obs >= 0 else "top",
                fontsize=6.8, fontweight="bold", color=col if col != OI["slate"] else "#334155")
    ax.set_xticks(xr)
    ax.set_xticklabels([x[0] for x in rob_items], fontsize=6.9, rotation=40, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="y", labelsize=7.0)
    ax.set_ylim(-0.128, 0.256)
    ax.set_ylabel("Partial $\\rho$ (2,000; 95% Item$\\times$Ann CI)", fontsize=7.4)
    ax.set_title("(b) Specificity & Single-$\\sigma$ Mechanism", fontsize=8.1, pad=5)

    h_leg = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.55, label="500 trials"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.55, hatch="///", label="2,000 trials"),
    ]
    fig.tight_layout(w_pad=0.75)
    axs[0].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.46), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=7.0)
    _save(fig, "fig3_rt_familiarity_and_robustness")


def plot_fig4_case_studies():
    """Exact print-width reproducible case studies (every card label >= 6.8 pt at ~1.0x print scale!)."""
    cs = json.load(open(os.path.join(ROOT, "results", "r25_case_studies.json")))
    imgs = _load_cifar_imgs()
    rescued = cs["rescued_prototype_misclassified"]
    pairs = cs["unbiased_familiarity_pairs"]
    br = cs["base_rates_rescued"]
    ps = cs["thresholded_pool_rt_stats"]

    fig = plt.figure(figsize=(6.72, 2.74))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 47.0); ax.axis("off")

    def place_photo(idx, x, y, w, h, border):
        ax.imshow(imgs[idx], extent=[x, x + w, y, y + h], aspect="auto", zorder=3, interpolation="nearest")
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.3, zorder=4))

    ax.add_patch(FancyBboxPatch((0.4, 0.7), 47.2, 45.4, boxstyle="round,pad=0.28,rounding_size=0.85", fc="#F8FAFC", ec="#CBD5E1", lw=0.9))
    ax.text(24.0, 45.2, f"(a) 5/5-Seed Rescued ({br['n_fixed_in_proto_wrong']} Fixed / {br['n_broken_in_proto_wrong']} Broken)",
            ha="center", va="top", fontsize=7.2, fontweight="bold", color=OI["blue"])

    row_ys = [29.3, 15.7, 2.1]
    for item, ry in zip(rescued[:3], row_ys):
        ax.add_patch(FancyBboxPatch((1.3, ry), 45.4, 12.2, boxstyle="round,pad=0.16,rounding_size=0.5", fc="white", ec="#E2E8F0", lw=0.75))
        place_photo(item["global_test_idx"], 2.0, ry + 1.1, 8.0, 10.0, OI["blue"])
        tx = 11.0
        ax.text(tx, ry + 11.2, f"True: {item['true_class'].title()} (#{item['global_test_idx']}) | Hum: {item['human_agree_pct']:.0f}%",
                ha="left", va="top", fontsize=7.0, fontweight="bold", color=OI["ink"])
        ax.text(tx, ry + 7.5, f"Proto: {item['proto_pred']} | MLP: {item['mlp_pred']} (p={item['mlp_p_true']:.2f})",
                ha="left", va="top", fontsize=6.85, color=OI["vermilion"])
        ax.text(tx, ry + 3.8, f"Hybrid: {item['true_class']} (p={item['hyb_p_true']:.2f}, 5/5 seeds)",
                ha="left", va="top", fontsize=6.9, color=OI["green"], fontweight="bold")

    ax.add_patch(FancyBboxPatch((48.8, 0.7), 50.8, 45.4, boxstyle="round,pad=0.28,rounding_size=0.85", fc="#FFFBF7", ec="#FED7AA", lw=0.9))
    ax.text(74.2, 45.2, f"(b) Atypicality Only (Adj: $+{ps['conf_adj_zrt_gap_trial_sd']:.2f}$ SD, {int(round(ps['conf_adj_prob_slower']*100))}%)",
            ha="center", va="top", fontsize=7.2, fontweight="bold", color=OI["red"])

    for pair, ry in zip(pairs[:3], row_ys):
        lo = pair["lowest_atyp"]
        hi = pair["highest_atyp"]
        ax.add_patch(FancyBboxPatch((49.7, ry), 49.0, 12.2, boxstyle="round,pad=0.16,rounding_size=0.5", fc="white", ec="#E2E8F0", lw=0.75))
        place_photo(lo["global_test_idx"], 50.4, ry + 1.1, 7.2, 10.0, OI["green"])
        ax.text(58.4, ry + 11.2, f"{pair['class'].title()} Min ({pair['n_pool_c']})", ha="left", va="top", fontsize=6.85, fontweight="bold", color=OI["green"])
        ax.text(58.4, ry + 7.5, f"p={lo['mlp_p_true']:.2f} | {lo['atyp_percentile']:.1f}%", ha="left", va="top", fontsize=6.8, color="#334155")
        ax.text(58.4, ry + 3.8, f"{lo['geom_mean_rt_ms']:.0f}ms ({lo['z_rt']:+.2f})", ha="left", va="top", fontsize=6.85, fontweight="bold", color="#065F46")

        place_photo(hi["global_test_idx"], 74.7, ry + 1.1, 7.2, 10.0, OI["red"])
        ax.text(82.7, ry + 11.2, f"{pair['class'].title()} Max", ha="left", va="top", fontsize=6.85, fontweight="bold", color=OI["red"])
        ax.text(82.7, ry + 7.5, f"p={hi['mlp_p_true']:.2f} | {hi['atyp_percentile']:.1f}%", ha="left", va="top", fontsize=6.8, color="#334155")
        ax.text(82.7, ry + 3.8, f"{hi['geom_mean_rt_ms']:.0f}ms ({hi['z_rt']:+.2f})", ha="left", va="top", fontsize=6.85, fontweight="bold", color="#991B1B")

    _save(fig, "fig4_stimulus_case_studies")


def plot_supp_unique_var():
    d5 = json.load(open(os.path.join(ROOT, "results", "r25_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r25_c10_2000_complete.json")))
    fig, ax = plt.subplots(figsize=(6.6, 2.45))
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
    ax.set_xticklabels([x[0] for x in uv_items], fontsize=6.9, rotation=38, ha="right", rotation_mode="anchor")
    ax.set_ylim(0.0, 0.50)
    ax.set_ylabel("Reliability-Wtd. Unique Var.", fontsize=7.4)
    ax.set_title("Reliability-Weighted Unique Logit Variance Beyond 5 Baselines (All 17 Cells)", fontsize=8.1)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=7.0)
    fig.tight_layout()
    _save(fig, "fig_supp2_unique_var")


def main():
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4_case_studies()
    plot_supp_unique_var()
    print("ALL ROUND 25 FIGURES GENERATED.")


if __name__ == "__main__":
    main()
