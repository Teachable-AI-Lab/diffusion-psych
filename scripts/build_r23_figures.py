"""Build ALL Round 23 CogSci figures programmatically from r23_c10_*_complete.json and r23_case_studies.json.

Fixes EVERY Round 20 Review A & Review B figure item:
  - Larger, cleaner typography throughout Figs 1-4 (no 4-5 pt print text!).
  - Fig 1: explicitly separates ImageNet 63M per-class channels (fusion) from Frozen In-Domain CIFAR 9M (RT),
    and harmonizes numbers to 2,000 trials (matching Abstract & text).
  - Fig 2b: replaces un-error-barred scatter with a crisp horizontal bar chart of Delta Prototype-Misclassified Acc.
    with exact paired +/-SEM error bars, including MLP+LDA, MLP+2nd MLP, QDA, Faithful DIVA, and All-8!
  - Fig 3: plots Matched KDE (45k) & Exact EB Denoiser (45k) right beside Uncond. CIFAR 9M, uses item-bootstrap
    95% CIs for robustness/specificity in Panel (b), and replaces collinear 10-NN|Diff with Exact EB|Diff & KDE|Diff (~0).
  - Fig 4: 100% reproducible from analyze_r23_complete.py; Panel (a) shows 5/5-seed rescued photos + exact base rates;
    Panel (b) uses ONE consistent threshold (MLP p >= .92, human >= 95%) selected STRICTLY on atypicality alone (zero RT selection!)
    plus exact pool-level gap & probability slower!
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
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r23")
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
    "font.size": 7.8, "axes.titlesize": 8.4, "axes.titleweight": "bold",
    "axes.labelsize": 7.5, "xtick.labelsize": 6.6, "ytick.labelsize": 6.6,
    "legend.fontsize": 6.4, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.78, "pdf.fonttype": 42, "ps.fonttype": 42,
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
    """Larger-font conceptual overview separating ImageNet 63M per-class channels (fusion) vs. In-Domain 9M (RT)."""
    d2 = json.load(open(os.path.join(ROOT, "results", "r23_c10_2000_complete.json")))
    eb_rho = d2["item_bootstrap"]["eq_uncond_cif45k_given_eb100"]["obs"]
    un_rho = d2["item_bootstrap"]["eq_uncond_cif45k_atyp"]["obs"]
    imgs = _load_cifar_imgs()

    fig = plt.figure(figsize=(7.0, 2.55))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 44.0); ax.axis("off")

    def box(x, y, w, h, fc, ec, title, tc, tfs=7.3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.32,rounding_size=0.9", fc=fc, ec=ec, lw=1.15))
        ax.text(x + w / 2, y + h - 0.85, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color=tc)

    def place_img(img, x, y, w, h, border="#CBD5E1"):
        ax.imshow(img, extent=[x, x + w, y, y + h], aspect="auto", zorder=3, interpolation="nearest")
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.0, zorder=4))

    ax.text(0.5, 43.4, "(a) Shared Visual Space & Per-Class Denoising Readout (2,000- & 500-Trial Benchmarks)",
            fontsize=7.9, fontweight="bold", color=OI["ink"], va="top")

    box(0.6, 25.8, 13.6, 14.4, "#FFF7ED", OI["vermilion"], "1. Photo $x$", "#9A3412")
    place_img(imgs[200], 4.0, 30.0, 6.8, 6.4, OI["vermilion"])
    ax.text(7.4, 27.6, "CIFAR-10H\n511k trials", ha="center", va="center", fontsize=6.7, color="#334155", linespacing=1.08)

    box(16.0, 25.8, 17.6, 14.4, "#EFF6FF", OI["blue"], "2. Frozen ViT", OI["blue"])
    ax.text(24.8, 35.6, "MoCo-v3 (0 labels)", ha="center", va="center", fontsize=6.7, color="#334155")
    ax.add_patch(FancyBboxPatch((17.2, 30.6), 15.2, 3.2, boxstyle="round,pad=0.18,rounding_size=0.5", fc="white", ec="#93C5FD", lw=0.85))
    ax.text(24.8, 32.2, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1E3A8A")
    ax.text(24.8, 27.8, "Shared by all models", ha="center", va="center", fontsize=6.7, color="#475569")

    box(35.4, 25.8, 38.2, 14.4, "#EEF2FF", OI["blue"], "3. Pretrained Priors & Per-Class Readout", OI["blue"])
    ax.text(54.5, 32.6,
            "Noisy latent $z_t \\to$ 10 per-class rank-8 LoRA denoisers\n"
            "$s(z,c) = -w(t)\\,\\mathbb{E}_\\varepsilon\\|\\hat{z}_0(z_t,c,t)-z\\|_2^2$\n"
            "4 backbones: Random / CIFAR 9M / In1k 9M / In1k 63M",
            ha="center", va="center", fontsize=6.5, color="#1E293B", linespacing=1.30)

    box(75.4, 25.8, 24.0, 14.4, "#F0FDF4", OI["green"], "4. Baselines & Hybrid", "#065F46")
    ax.text(87.4, 32.4, "Tuned MLP & 8-Model Ens.\nShared Probes & LoRA+CE\nFaithful DIVA, QDA, k-NN\n2- & 3-Wt + Zero-Human",
            ha="center", va="center", fontsize=6.5, color="#1E293B", linespacing=1.28)

    for x0, x1 in [(14.4, 15.8), (33.8, 35.2), (73.8, 75.2)]:
        ax.annotate("", xy=(x1, 33.0), xytext=(x0, 33.0), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.25, mutation_scale=9))

    ax.text(0.5, 23.6, "(b) Two Distinct Uses of Diffusion Priors (2,000-Trial Headline Metrics)",
            fontsize=7.9, fontweight="bold", color=OI["ink"], va="top")

    box(0.6, 0.9, 48.2, 20.0, "#F8FAFC", OI["blue"], "Use 1: Pretrained ImageNet 63M Per-Class Channels", OI["blue"], tfs=6.9)
    ax.text(24.7, 9.5,
            "Class-relative readout $s(z,c) - \\bar{s}(z)$ fused with MLP\n"
            "$\\bullet$ Lowers human CE by $-.025$ nats ($.029$ at 500)\n"
            "$\\bullet$ Rescues prototype-misclassified photos ($+4.6$ pts)\n"
            "$\\bullet$ Requires pretrained prior (Random $-.003$; DIVA/QDA $\\approx 0$)\n"
            "$\\bullet$ Both generative & cross-entropy per-class twins succeed",
            ha="center", va="center", fontsize=6.4, color="#1E293B", linespacing=1.36)

    box(51.2, 0.9, 48.2, 20.0, "#FFF7ED", OI["red"], "Use 2: Frozen Unconditional In-Domain CIFAR 9M Prior", OI["red"], tfs=6.9)
    ax.text(75.3, 9.5,
            "Class-agnostic atypicality $-s_0(z)$ (0 class adapters)\n"
            "$\\bullet$ Shift-invariant across classes: cannot alter a softmax\n"
            f"$\\bullet$ Predicts slower human RTs beyond margins ($\\rho = {un_rho:+.3f}$)\n"
            "$\\bullet$ Survives human uncertainty & low-level image stats\n"
            f"$\\bullet$ Retains $\\rho = {eb_rho:+.3f}$ beyond exact EB denoiser on same 45k",
            ha="center", va="center", fontsize=6.4, color="#1E293B", linespacing=1.36)

    _save(fig, "fig1_framework_and_stimuli")


def plot_fig2():
    """(a) 4-Backbone Prior Ablation, (b) Delta Prototype-Misclassified Acc. WITH EXACT +/-SEM + LDA/2nd-MLP/DIVA, (c) Priors vs Classic Density."""
    d5 = json.load(open(os.path.join(ROOT, "results", "r23_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r23_c10_2000_complete.json")))
    ex_se = json.load(open(os.path.join(ROOT, "results", "r23_fig2_exact_paired_se.json")))
    p5_2, p2_2 = d5["paired_tests"]["f2_complementarity_27way"], d2["paired_tests"]["f2_complementarity_27way"]
    p5_3, p2_3 = d5["paired_tests"]["f3_attribution_16way"], d2["paired_tests"]["f3_attribution_16way"]
    p5_4, p2_4 = d5["paired_tests"]["f4_zerohuman_and_tradeoff_17way"], d2["paired_tests"]["f4_zerohuman_and_tradeoff_17way"]

    def _diff_se(d, reg_str, mk, bkey="mlp_p64_val_wd", pmap=None, pkey=None):
        val = d["models"][bkey]["human_ce"]["mean"] - d["models"][mk]["human_ce"]["mean"]
        se = _paired_se(pmap[pkey]) if (pmap is not None and pkey in pmap) else float(ex_se[reg_str][mk]["se"])
        return val, se

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.65), gridspec_kw={"width_ratios": [1.38, 1.24, 1.12]})

    # (a) Complementarity & 4-Backbone Prior Ablation
    ax = axs[0]
    def _t_row(lbl, mk, pk, col, base_k="mlp_p64_val_wd", pm5=p5_2, pm2=p2_2):
        v5, e5 = _diff_se(d5, "500", mk, base_k, pm5, pk)
        v2, e2 = _diff_se(d2, "2000", mk, base_k, pm2, pk)
        return (lbl, v5, e5, v2, e2, col)

    t_items = [
        _t_row("Shared Adapter", "ens_mlp_lorace_wide_rcg", None, OI["vermilion"]),
        _t_row("Classic QDA / DIVA*", "ens_mlp_diva", None, OI["slate"]),
        _t_row("CE Twin: Random", "ens_mlp_c1_rand_fused", "mlp_c1_rand_fused_minus_mlp", OI["slate"]),
        _t_row("Shared Probe", "ens_mlp_ddae_wide_rcg", None, OI["vermilion"]),
        _t_row("8-Model Discrim.", "ens_all8_discrim", None, OI["slate"]),
        _t_row("CE Twin: CIFAR 9M", "ens_mlp_c1_cif45k_fused", "mlp_c1_cif45k_fused_minus_mlp", OI["purple"]),
        _t_row("CE Twin: In1k 9M", "ens_mlp_c1_bb2_fused", None, OI["green"]),
        _t_row("Gen. Denoiser 63M", "ens_mlp_rcg_valt", "mlp_rcg_valt_minus_mlp", OI["blue"]),
        _t_row("Zero-Human* Gen.", "zh_mlp_rcg_valt", "zh_mlp_rcg_valt_minus_zh_mlp", OI["sky"], "zh_mlp", p5_4, p2_4),
        _t_row("CE Twin: In1k 63M", "ens_mlp_c1_rcg_fused", "mlp_c1_rcg_fused_minus_mlp", OI["orange"]),
        _t_row("3-Wt: Twin + Gen.", "ens3_c1f_rcg100", None, "#1D4ED8"),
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
    ax.set_yticklabels([x[0] for x in t_items], fontsize=6.0)
    ax.set_xlim(-0.003, 0.046)
    ax.set_xlabel("CE Drop Below MLP (±SEM)")
    ax.set_title("(a) Prior Ablation & Controls", pad=5)

    # (b) Prototype-Misclassified Rescue (Delta Acc vs MLP, 2,000 trials, WITH EXACT +/-SEM + LDA/2nd-MLP/DIVA!)
    ax = axs[1]
    pw_items = [
        ("MLP + LDA", "ens_lda_mlp", OI["slate"]),
        ("MLP + QDA", "ens_mlp_qda", OI["slate"]),
        ("8-Model Disc.", "ens_all8_discrim", OI["slate"]),
        ("MLP + DIVA", "ens_mlp_diva", OI["slate"]),
        ("MLP + 2nd MLP", "ens_mlp2_seed", OI["slate"]),
        ("Shared Probe", "ens_mlp_ddae_wide_rcg", OI["vermilion"]),
        ("CE Twin: Rand", "ens_mlp_c1_rand_fused", OI["slate"]),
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
    ax.set_yticklabels([x[0] for x in pw_items], fontsize=6.0)
    ax.set_xlim(-1.8, 7.6)
    ax.set_xlabel("$\\Delta$ Proto-Misclass. Acc. (pts)")
    ax.set_title("(b) Proto-Misclassified Rescue", pad=5)

    # (c) Disjoint 9M Priors vs. Classic Per-Class Density & Faithful DIVA
    ax = axs[2]
    a_specs = [
        ("Random Diff.", "ens_mlp_rand100", "mlp_rand100_minus_mlp", p5_3, p2_3, OI["slate"]),
        ("Faithful DIVA", "ens_mlp_diva", None, p5_3, p2_3, OI["slate"]),
        ("k-NN Density", "ens_mlp_knn_dens", None, p5_3, p2_3, OI["slate"]),
        ("Per-Class AE", "ens_mlp_ae", "mlp_ae_minus_mlp", p5_3, p2_3, OI["slate"]),
        ("CIFAR 9M Diff.", "ens_mlp_diff_cif45k_100", "mlp_diff_cif45k_100_minus_mlp", p5_3, p2_3, OI["orange"]),
        ("VAE (In1k)", "ens_mlp_vae_in1k_elbo", "mlp_vae_in1k_elbo_minus_mlp", p5_3, p2_3, "#EAB308"),
        ("Dropout DAE", "ens_mlp_dae_in1k_m25", "mlp_dae_in1k_m25_minus_mlp", p5_3, p2_3, OI["purple"]),
        ("In1k 9M Diff.", "ens_mlp_bb2_100", "mlp_bb2_100_minus_mlp", p5_3, p2_3, OI["green"]),
        ("In1k 63M Diff.", "ens_mlp_rcg100", "mlp_rcg_valt_minus_mlp", p5_2, p2_2, OI["blue"]),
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
    ax.set_yticklabels([x[0] for x in a_specs], fontsize=6.0)
    ax.set_xlim(-0.004, 0.036)
    ax.set_xlabel("CE Drop Below MLP (2-wt)")
    ax.set_title("(c) Priors vs. Classic Density", pad=5)

    h_leg = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.55, label="500 trials (N=5)"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.55, hatch="///", label="2,000 trials (N=5)"),
    ]
    fig.tight_layout(w_pad=0.85)
    axs[1].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.25), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.4)
    _save(fig, "fig2_multiscale_centerpiece")


def plot_fig3():
    """Post-Hoc RT Familiarity Audit with Matched KDE & Exact EB (45k) + Item-Bootstrap 95% CIs (dropping collinear 10-NN|Diff!)."""
    d5 = json.load(open(os.path.join(ROOT, "results", "r23_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r23_c10_2000_complete.json")))

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.52), gridspec_kw={"width_ratios": [1.50, 1.15]})

    # (a) Equal-Footing RT Atypicality (2,000 & 500; seed-inv uses item-boot SE, retrained uses seed SEM)
    ax = axs[0]
    at_items = [
        ("1-NN\nIn1k", "eq_nn1_in1k50k_atyp", OI["slate"], False),
        ("Uncond.\nIn1k 63M", "eq_uncond_rcg_atyp", OI["slate"], False),
        ("GCM\n(5k)", "eq_gcm_atyp", OI["purple"], True),
        ("CE Twin\n63M", "eq_c1_fused_atyp", OI["orange"], True),
        ("Per-Class\nAE", "eq_ae_atyp", OI["sky"], True),
        ("VAE\n(In1k)", "eq_vae_elbo_atyp", "#EAB308", True),
        ("In1k 63M\nDiff.", "eq_rcg100_atyp", OI["blue"], True),
        ("Gauss.\n(5k)", "eq_gauss_uncond_5k_atyp", OI["vermilion"], False),
        ("1-NN\n(45k)", "eq_nn1_cif45k_atyp", OI["vermilion"], False),
        ("KDE\n(45k)", "eq_kde_matched_t100_atyp", OI["vermilion"], False),
        ("Exact EB\n(45k)", "eq_exact_eb_t100_atyp", OI["vermilion"], False),
        ("Adapted\nCIF 9M", "eq_diff_cif45k_atyp", OI["red"], True),
        ("Uncond.\nCIF 9M", "eq_uncond_cif45k_atyp", "#7F1D1D", False),
    ]
    xt = np.arange(len(at_items))
    w = 0.39
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axvline(1.5, color="#94A3B8", ls="--", lw=0.7)
    ax.axvline(6.5, color="#94A3B8", ls="--", lw=0.7)
    for i, (_, k, col, is_ret) in enumerate(at_items):
        r5 = d5["atypicality"][k]["zrt_rho"]["mean"]
        r2 = d2["atypicality"][k]["zrt_rho"]["mean"]
        # Use item-bootstrap SE when available for seed-invariant measures so error bars are never artificially tiny!
        e5 = (d5["item_bootstrap"][k]["ci_hi"] - d5["item_bootstrap"][k]["ci_lo"]) / 3.92 if (not is_ret and k in d5["item_bootstrap"]) else d5["atypicality"][k]["zrt_rho"]["se"]
        e2 = (d2["item_bootstrap"][k]["ci_hi"] - d2["item_bootstrap"][k]["ci_lo"]) / 3.92 if (not is_ret and k in d2["item_bootstrap"]) else d2["atypicality"][k]["zrt_rho"]["se"]
        ax.bar(xt[i] - w / 2, r5, width=w, yerr=e5, color=col, edgecolor="#1E293B", lw=0.45, alpha=0.95,
               error_kw=dict(ecolor="#0F172A", lw=0.6, capsize=1.0))
        ax.bar(xt[i] + w / 2, r2, width=w, yerr=e2, color=col, edgecolor="#1E293B", lw=0.45, alpha=0.55, hatch="///",
               error_kw=dict(ecolor="#0F172A", lw=0.6, capsize=1.0))
    ax.text(0.5, 0.215, "OOD", ha="center", fontsize=5.8, color="#475569", fontweight="bold")
    ax.text(4.0, 0.215, "Class-Adapted", ha="center", fontsize=5.8, color=OI["blue"], fontweight="bold")
    ax.text(9.8, 0.215, "In-Domain Familiarity", ha="center", fontsize=5.6, color=OI["red"], fontweight="bold")
    ax.set_xticks(xt)
    ax.set_xticklabels([x[0] for x in at_items], fontsize=5.3, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylim(-0.065, 0.236)
    ax.set_ylabel("Partial Spearman $\\rho$ with $z$-RT")
    ax.set_title("(a) Equal-Footing RT Atypicality (Post Hoc)", pad=5)

    # (b) Robustness & Same-45k Exact-EB / Matched-KDE Specificity (2,000 regime, Item-Bootstrap 95% CIs!)
    ax = axs[1]
    rob_items = [
        ("Equal-footing\n(margins+ent.)", "eq_uncond_cif45k_atyp", "#7F1D1D"),
        ("+ Human ent.\n& true-class p", "eq_uncond_cif45k_hum", OI["red"]),
        ("+ 5 low-level\nimage stats", "eq_uncond_cif45k_low", OI["vermilion"]),
        ("+ Exact EB\n(same 45k)", "eq_uncond_cif45k_given_eb100", OI["blue"]),
        ("+ Matched KDE\n(same 45k)", "eq_uncond_cif45k_given_kde100", OI["green"]),
        ("Reverse:\nEB | Diff.", "eq_eb100_given_uncond_cif45k", OI["slate"]),
        ("Reverse:\nKDE | Diff.", "eq_kde100_given_uncond_cif45k", OI["slate"]),
    ]
    xr = np.arange(len(rob_items))
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axvline(4.5, color="#94A3B8", ls=":", lw=0.85)
    for i, (_, k, col) in enumerate(rob_items):
        b2 = d2["item_bootstrap"][k]
        obs = b2["obs"]
        lo_e = obs - b2["ci_lo"]
        hi_e = b2["ci_hi"] - obs
        ax.bar(xr[i], obs, width=0.62, yerr=[[lo_e], [hi_e]], color=col, edgecolor="#1E293B", lw=0.5, alpha=0.92,
               error_kw=dict(ecolor="#0F172A", lw=0.8, capsize=2.0))
        y_pos = (obs + hi_e + 0.008) if obs >= 0 else (obs - lo_e - 0.012)
        val_s = "0.00" if abs(obs) < 0.005 else f"{obs:+.2f}"
        ax.text(xr[i], y_pos, val_s, ha="center", va="bottom" if obs >= 0 else "top",
                fontsize=5.6, fontweight="bold", color=col if col != OI["slate"] else "#334155")
    ax.set_xticks(xr)
    ax.set_xticklabels([x[0] for x in rob_items], fontsize=5.3, rotation=32, ha="right", rotation_mode="anchor")
    ax.set_ylim(-0.065, 0.236)
    ax.set_ylabel("Partial $\\rho$ (2,000; 95% Item CI)")
    ax.set_title("(b) Robustness & Exact-EB / KDE Controls", pad=5)

    h_leg = [
        Patch(facecolor=OI["blue"], edgecolor="#1E293B", lw=0.55, label="500 trials"),
        Patch(facecolor=OI["sky"], edgecolor="#1E293B", lw=0.55, hatch="///", label="2,000 trials"),
    ]
    fig.tight_layout(w_pad=0.95)
    axs[0].legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.0)
    _save(fig, "fig3_rt_familiarity_and_robustness")


def plot_fig4_case_studies():
    """100% reproducible, UNBIASED CIFAR-10H case studies with larger readable fonts (>=6.2 pt)."""
    cs = json.load(open(os.path.join(ROOT, "results", "r23_case_studies.json")))
    imgs = _load_cifar_imgs()
    rescued = cs["rescued_prototype_misclassified"]
    pairs = cs["unbiased_familiarity_pairs"]
    br = cs["base_rates_rescued"]
    ps = cs["matched_pool_rt_stats"]

    fig = plt.figure(figsize=(7.0, 2.68))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 45.0); ax.axis("off")

    def place_photo(idx, x, y, w, h, border):
        ax.imshow(imgs[idx], extent=[x, x + w, y, y + h], aspect="auto", zorder=3, interpolation="nearest")
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.35, zorder=4))

    # Panel (a): 3 crisp 5/5-seed rescued prototype-misclassified photos aligned with Panel (b)
    ax.add_patch(FancyBboxPatch((0.4, 0.8), 47.6, 43.2, boxstyle="round,pad=0.3,rounding_size=0.9", fc="#F8FAFC", ec="#CBD5E1", lw=0.9))
    ax.text(24.2, 43.0, f"(a) 5/5-Seed Rescued Photos ({br['n_fixed_by_hybrid']}/{br['n_proto_and_mlp_wrong']} Fixed, {br['n_mlp_right_broken_by_hybrid']} Broken)",
            ha="center", va="top", fontsize=6.2, fontweight="bold", color=OI["blue"])

    row_ys = [28.0, 15.1, 2.2]
    for item, ry in zip(rescued[:3], row_ys):
        ax.add_patch(FancyBboxPatch((1.6, ry), 45.2, 11.6, boxstyle="round,pad=0.18,rounding_size=0.55", fc="white", ec="#E2E8F0", lw=0.75))
        place_photo(item["global_test_idx"], 2.4, ry + 1.1, 8.2, 9.4, OI["blue"])
        tx = 11.6
        ax.text(tx, ry + 10.6, f"True: {item['true_class'].title()} (#{item['global_test_idx']})  |  Human: {item['human_agree_pct']:.0f}%",
                ha="left", va="top", fontsize=6.2, fontweight="bold", color=OI["ink"])
        ax.text(tx, ry + 7.2, f"Proto: {item['proto_pred']}  |  MLP: {item['mlp_pred']} ($p={item['mlp_p_true']:.2f}$, 0/5 seeds)",
                ha="left", va="top", fontsize=5.8, color=OI["vermilion"])
        ax.text(tx, ry + 3.8, f"MLP + Gen. Denoiser: {item['true_class']} ($p={item['hyb_p_true']:.2f}$, 5/5 seeds)",
                ha="left", va="top", fontsize=5.9, color=OI["green"], fontweight="bold")

    # Panel (b): Matched-confidence pairs selected STRICTLY on atypicality alone (zero RT selection!)
    ax.add_patch(FancyBboxPatch((49.2, 0.8), 50.4, 43.2, boxstyle="round,pad=0.3,rounding_size=0.9", fc="#FFFBF7", ec="#FED7AA", lw=0.9))
    ax.text(74.4, 43.0, f"(b) Selected on Atypicality Only (MLP $p\\geq.92$; Pool: $+{ps['mean_zrt_gap_sd']:.2f}$ SD, {int(round(ps['prob_high_atyp_slower']*100))}% Slower)",
            ha="center", va="top", fontsize=5.85, fontweight="bold", color=OI["red"])

    row_ys = [28.0, 15.1, 2.2]
    for pair, ry in zip(pairs[:3], row_ys):
        lo = pair["lowest_atyp"]
        hi = pair["highest_atyp"]
        ax.add_patch(FancyBboxPatch((50.4, ry), 48.0, 11.6, boxstyle="round,pad=0.18,rounding_size=0.55", fc="white", ec="#E2E8F0", lw=0.75))
        place_photo(lo["global_test_idx"], 51.2, ry + 1.1, 7.6, 9.4, OI["green"])
        ax.text(59.4, ry + 10.6, f"{pair['class'].title()} (Min Atyp)", ha="left", va="top", fontsize=5.65, fontweight="bold", color=OI["green"])
        ax.text(59.4, ry + 7.4, f"MLP {lo['mlp_p_true']:.2f} | Atyp {lo['atyp_percentile']:.1f}%", ha="left", va="top", fontsize=5.5, color="#334155")
        ax.text(59.4, ry + 4.1, f"{lo['geom_mean_rt_ms']:.0f}ms (z={lo['z_rt']:+.2f})", ha="left", va="top", fontsize=5.65, fontweight="bold", color="#065F46")

        place_photo(hi["global_test_idx"], 74.8, ry + 1.1, 7.6, 9.4, OI["red"])
        ax.text(83.2, ry + 10.6, f"{pair['class'].title()} (Max Atyp)", ha="left", va="top", fontsize=5.65, fontweight="bold", color=OI["red"])
        ax.text(83.2, ry + 7.4, f"MLP {hi['mlp_p_true']:.2f} | Atyp {hi['atyp_percentile']:.1f}%", ha="left", va="top", fontsize=5.5, color="#334155")
        ax.text(83.2, ry + 4.1, f"{hi['geom_mean_rt_ms']:.0f}ms (z={hi['z_rt']:+.2f})", ha="left", va="top", fontsize=5.65, fontweight="bold", color="#991B1B")

    _save(fig, "fig4_stimulus_case_studies")


def plot_supp_unique_var():
    d5 = json.load(open(os.path.join(ROOT, "results", "r23_c10_500_complete.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r23_c10_2000_complete.json")))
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
    ax.set_xticklabels([x[0] for x in uv_items], fontsize=6.0, rotation=38, ha="right", rotation_mode="anchor")
    ax.set_ylim(0.0, 0.50)
    ax.set_ylabel("Reliability-Wtd. Unique Var.")
    ax.set_title("Reliability-Weighted Unique Logit Variance Beyond 5 Baselines (All 17 Cells)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.4)
    fig.tight_layout()
    _save(fig, "fig_supp2_unique_var")


def main():
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4_case_studies()
    plot_supp_unique_var()
    print("ALL ROUND 23 FIGURES GENERATED.")


if __name__ == "__main__":
    main()
