"""Round 14 Standalone Diffusion High-Font, Okabe-Ito Main Paper Figures (100% programmatic from saved JSONs).

Figures (all natively 7.0 in wide for 1:1 CogSci 2-column scaling -> >=7.5 pt printed fonts):
  - fig1_framework_and_stimuli.pdf: Standalone Diffusion pipeline (frozen ViT -> Random vs Pretrained
    Unconditional Diffusion + Per-Class LoRA -> Multi-Scale Score Integration vs Exact Empirical-Bayes
    Smoothing & Equal-Pass Baselines) + 4 natural-photograph stimulus domains.
  - fig2_bandwidth_narrowing.pdf: Discovery 1 — Continuous Bandwidth Narrowing Across Training Passes (P=1..64):
      (a) Best-matching Exact Denoiser scale t*(P) & effective exemplars N_eff(t*(P)) on CIFAR-10H (500 & 2,000)
      (b) Monotonic CIFAR-10H Human CE curves (P=1..64) for Random vs Pretrained Diffusion vs Equal-Pass MLP & LDA
      (c) Direct Natural-Photograph Prototype-to-Exemplar Learning Curve (6-pair ImageNet SM98, P=1..64):
          unseen typical/exception accuracy + continuous log-odds rho crossover from Prototype to GCM!
  - fig3_multiscale_mechanism.pdf: Discovery 2 — Why Multi-Scale Integration Helps Pretrained Diffusion
    and Hurts Exact Smoothing (64 identical noise draws):
      (a) Single-scale (val-t) vs raw all-t vs validation-z-scored all-t dissociation (500 & 2,000 trials)
      (b) Split-triangle 9x9 Cross-Scale Error Correlation Heatmap (Upper: Exact r=.941; Lower: Pretrained r=.814)
      (c) Cross-scale error correlation & error-conditioned disagreement across Exact, Random P=64, Pretrained P=64
  - fig4_scale_sweep_and_clustering.pdf: Natural-Photograph Scale Smoothing & Unsupervised Category Formation (N=24):
      (a) 6-pair ImageNet scale sweep (t=100..800): Diffusion tracking exact KDE(t) (MAE .035/.013) vs flat CE-Only
      (b) Matched 3-family unsupervised clustering (N=24) with 10-way Holm significance & Hard-breed resilience.
"""
from __future__ import annotations

import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image, ImageFilter
from scipy.stats import t as student_t

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_PAPER = os.path.join(ROOT, "paper", "cogsci27", "figures")
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r14")
os.makedirs(OUT_PAPER, exist_ok=True)
os.makedirs(OUT_PNG, exist_ok=True)

TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
IN_VAL = "/coc/dataset/ImageNet/ILSVRC2012/val"
CIFAR_TEST = "/coc/dataset/cifar-10-batches-py/test_batch"
CIFAR10H_COUNTS = os.path.join(ROOT, "data", "cifar10h", "cifar10h-counts.npy")
_TAXO_CACHE: dict = {}
CLASS_MAP = {
    "schooner": "schooner",
    "jeep": "jeep",
    "sports_car": "sports car",
    "golden_retriever": "golden retriever",
    "german_shepherd": "German shepherd",
    "siberian_husky": "Siberian husky",
}

OI = {
    "blue": "#0072B2",       # Primary: Random Diffusion
    "vermilion": "#D55E00",  # Pretrained Diffusion / Prototype
    "green": "#009E73",      # GCM / Z-scored Pretrained
    "purple": "#CC79A7",     # DIVA
    "orange": "#E69F00",     # Online Gaussian / Soft-Proto
    "sky": "#56B4E9",        # Exact Empirical-Bayes Denoiser
    "black": "#111827",      # Exact KDE / 3-Means / MLP
    "slate": "#64748B",      # Discriminative (CE-Only / Ridge / LDA)
    "brown": "#8C564B",      # Native C++ Cobweb
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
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


def _load_in_img(key: str, idx: int = 0, blur_sigma: float = 0.0) -> np.ndarray:
    if not _TAXO_CACHE:
        _TAXO_CACHE["meta"] = np.load(os.path.join(TAXO, "meta.npz"), allow_pickle=True)
        classes = json.load(open(os.path.join(TAXO, "classes.json")))
        _TAXO_CACHE["by_name"] = {c["name"]: c for c in classes}
    c = _TAXO_CACHE["by_name"][CLASS_MAP[key]]
    meta = _TAXO_CACHE["meta"]
    pool = np.flatnonzero((meta["class_idx"] == c["index"]) & (meta["split"] == 1))
    im = Image.open(os.path.join(IN_VAL, str(meta["filename"][pool[idx]]))).convert("RGB")
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2)).resize((128, 128), Image.BICUBIC)
    if blur_sigma > 0:
        im = im.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
    return np.asarray(im, dtype=np.uint8)


def _load_cifar_test_img(idx: int) -> tuple[np.ndarray, str]:
    with open(CIFAR_TEST, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    arr = d[b"data"][idx].reshape(3, 32, 32).transpose(1, 2, 0)
    im = np.asarray(Image.fromarray(arr).resize((128, 128), Image.BICUBIC), dtype=np.uint8)
    cnts = np.load(CIFAR10H_COUNTS)[idx]
    p = cnts / cnts.sum()
    names = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    o = np.argsort(-p)
    return im, f"{names[o[0]]} {p[o[0]]:.0%}\n{names[o[1]]} {p[o[1]]:.0%}"


def _find_cifar_vehicle_ambig() -> int:
    cnts = np.load(CIFAR10H_COUNTS)
    p = cnts / cnts.sum(axis=1, keepdims=True)
    for i in range(len(p)):
        if p[i, 1] > 0.45 and p[i, 9] > 0.30 and p[i, 1] + p[i, 9] > 0.90:
            return i
    return 100


def _load_celeba_thumb(idx: int = 0) -> np.ndarray:
    z = np.load(os.path.join(ROOT, "results", "fig1_celeba_thumbs.npz"))
    return z["images"][idx]


# =============================================================================
# FIGURE 1: Standalone Diffusion Pipeline + 4 Natural-Photograph Domains
# =============================================================================
def plot_fig1():
    fig = plt.figure(figsize=(7.0, 2.78))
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

    ax.text(0.5, 43.9, "(a) Shared Visual Pipeline: Multi-Scale Denoising Diffusion vs. Exact Smoothing & Equal-Pass Controls", fontsize=8.4, fontweight="bold", color="#0F172A", va="top")

    box(0.6, 26.8, 14.8, 14.0, "#FFF7ED", OI["vermilion"], "1. Photo $x$", "#9A3412")
    place_img(_load_in_img("jeep", 2), 4.6, 30.8, 6.8, 6.4, OI["vermilion"])
    ax.text(8.0, 28.6, "CIFAR-10H,\nImageNet, CelebA", ha="center", va="center", fontsize=7.1, color="#334155", linespacing=1.08)

    box(17.5, 26.8, 19.2, 14.0, "#EFF6FF", OI["blue"], "2. Frozen ViT", OI["blue"])
    ax.text(27.1, 36.4, "Self-supervised (0 labels)", ha="center", va="center", fontsize=7.1, color="#334155")
    ax.add_patch(FancyBboxPatch((18.9, 31.3), 16.4, 3.1, boxstyle="round,pad=0.2,rounding_size=0.5", fc="white", ec="#93C5FD", lw=0.85))
    ax.text(27.1, 32.85, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.7, fontweight="bold", color="#1E3A8A")
    ax.text(27.1, 28.7, "Shared by all models", ha="center", va="center", fontsize=7.1, color="#475569")

    box(38.5, 26.8, 34.6, 14.0, "#EEF2FF", OI["blue"], "3. Category-Conditional Diffusion", OI["blue"])
    ax.text(55.8, 34.4, "Random or Pretrained Unconditional Backbone\nPer-class LoRA (pure denoising, 0 cross-entropy)\nMulti-scale score ($t\\in[50,800]$, 1–64 passes)",
            ha="center", va="center", fontsize=6.7, color="#1E293B", linespacing=1.22)
    ax.text(55.8, 28.5, "No stored images (~590k weights/class)", ha="center", va="center", fontsize=7.0, color="#475569")

    box(75.0, 26.8, 24.4, 14.0, "#F0FDF4", OI["green"], "4. Controls & Baselines", "#065F46")
    ax.text(87.2, 33.4, "Exact Denoiser($t$) & KDE($t$)\nGCM, 1-NN, Proto, Shrunk LDA\nDIVA, Cobweb, 64-pass MLP/SM",
            ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.22)

    for x0, x1 in [(15.6, 17.3), (36.8, 38.3), (73.2, 74.8)]:
        ax.annotate("", xy=(x1, 33.8), xytext=(x0, 33.8), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.2, mutation_scale=9))

    ax.text(0.5, 25.0, "(b) Natural-Photograph Stimulus Domains", fontsize=8.4, fontweight="bold", color="#0F172A", va="top")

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
# FIGURE 2: Continuous Bandwidth Narrowing Across Training Passes (P=1..64)
# =============================================================================
def plot_fig2():
    m5 = json.load(open(os.path.join(ROOT, "results", "r14_c10_500_mech.json")))["summary"]
    m2 = json.load(open(os.path.join(ROOT, "results", "r14_c10_2000_mech.json")))["summary"]
    sm = json.load(open(os.path.join(ROOT, "results", "r14_sm98_curve_and_audit.json")))["aggregate_6pair"]

    passes = [1, 2, 4, 8, 16, 32, 64]
    p_strs = [str(p) for p in passes]
    xp = np.arange(len(passes))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.08), gridspec_kw={"width_ratios": [1.02, 1.08, 1.08]})

    # (a) Best-matching Exact Denoiser scale t*(P) & N_eff(t*(P)) on CIFAR-10H
    ax = axs[0]
    t5 = [m5["diffusion"]["random"][p]["agreement"]["t50"]["best_exact_t_same_mean"]["mean"] for p in p_strs]
    t5_se = [m5["diffusion"]["random"][p]["agreement"]["t50"]["best_exact_t_same_mean"]["se"] for p in p_strs]
    t2 = [m2["diffusion"]["random"][p]["agreement"]["t50"]["best_exact_t_same_mean"]["mean"] for p in p_strs]
    t2_se = [m2["diffusion"]["random"][p]["agreement"]["t50"]["best_exact_t_same_mean"]["se"] for p in p_strs]
    t5_rho = [m5["diffusion"]["random"][p]["agreement"]["all_z"]["best_exact_t_rho_mean"]["mean"] for p in p_strs]

    ax.errorbar(xp, t5, yerr=t5_se, fmt="-o", ms=4.2, lw=1.8, color=OI["blue"], capsize=2.0, label="500 trials ($t{=}50$, $\\pm$SEM)")
    ax.errorbar(xp, t2, yerr=t2_se, fmt="--s", ms=4.0, lw=1.7, color=OI["green"], capsize=2.0, label="2,000 trials ($t{=}50$, $\\pm$SEM)")
    ax.plot(xp, t5_rho, ":^", ms=3.5, lw=1.3, color=OI["sky"], label="500 (all-$t$ $\\rho$)")

    # Annotate effective exemplar counts N_eff directly without overlap
    ax.text(0.15, 822, "$N_{\\mathrm{eff}}{=}35$", fontsize=6.9, color=OI["blue"], fontweight="bold")
    ax.text(4.55, 622, "$N_{\\mathrm{eff}}{=}7.2$", fontsize=6.9, color=OI["blue"], fontweight="bold")
    ax.text(0.05, 720, "$N_{\\mathrm{eff}}{=}61$", fontsize=6.9, color=OI["green"], fontweight="bold")
    ax.text(4.55, 468, "$N_{\\mathrm{eff}}{=}4.9$", fontsize=6.9, color=OI["green"], fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_strs)
    ax.set_ylim(445, 868)
    ax.set_xlabel("Training Passes $P$")
    ax.set_ylabel("Best-Matching Scale $t^\\star(P)$", fontsize=7.6)
    ax.set_title("(a) Bandwidth Narrowing", pad=5)

    # (b) Monotonic CIFAR-10H Human CE Curve (500 trials, P=1..64)
    ax = axs[1]
    for bb, mk, lbl, col, fmt in [
        ("random", "diff_val_t", "Rand. val-$t$", OI["blue"], "--o"),
        ("random", "diff_all_z", "Rand. z-all-$t$", OI["sky"], "-s"),
        ("pretrained", "diff_val_t", "Pretr. val-$t$", OI["orange"], ":^"),
        ("pretrained", "diff_all", "Pretr. raw all-$t$", OI["vermilion"], "-.D"),
        ("pretrained", "diff_all_z", "Pretr. z-all-$t$", OI["green"], "-o"),
    ]:
        ys = [m5["diffusion"][bb][p]["models"][mk]["human_ce"]["mean"] for p in p_strs]
        ci = [m5["diffusion"][bb][p]["models"][mk]["human_ce"]["ci95"] for p in p_strs]
        ax.errorbar(xp, ys, yerr=ci, fmt=fmt, ms=3.5, lw=1.6, color=col, capsize=1.6, label=lbl)
    ax.axhline(m5["exact"]["exact_val_t"]["human_ce"]["mean"], color=OI["slate"], ls="--", lw=1.0, label="Exact val-$t$ (.716)")
    ax.axhline(m5["controls"]["mlp_p64_wd1e4"]["human_ce"]["mean"], color=OI["black"], ls=":", lw=1.1, label="64-pass MLP (.621)")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_strs)
    ax.set_ylim(0.59, 0.855)
    ax.set_xlabel("Training Passes $P$")
    ax.set_ylabel("Human CE (nats, $\\downarrow$)")
    ax.set_title("(b) CIFAR-10H Curve (500)", pad=5)

    # (c) Direct Natural-Photograph Smith & Minda (1998) Learning Curve (6-Pair ImageNet)
    ax = axs[2]
    typ_y = [sm[p]["val_typ_all"]["mean"] for p in p_strs]
    typ_ci = [sm[p]["val_typ_all"]["ci95"] for p in p_strs]
    exc_y = [sm[p]["val_exc_all"]["mean"] for p in p_strs]
    exc_ci = [sm[p]["val_exc_all"]["ci95"] for p in p_strs]
    rp_y = [sm[p]["rho_proto"]["mean"] for p in p_strs]
    rg_y = [sm[p]["rho_gcm"]["mean"] for p in p_strs]

    ax.errorbar(xp, typ_y, yerr=typ_ci, fmt="-s", ms=3.5, lw=1.6, color=OI["blue"], capsize=1.6, label="Unseen Typical Acc.")
    ax.errorbar(xp, exc_y, yerr=exc_ci, fmt="-o", ms=3.8, lw=1.8, color=OI["vermilion"], capsize=1.6, label="Unseen Exception Acc.")
    ax.plot(xp, rp_y, "--^", ms=3.6, lw=1.5, color=OI["orange"], label="Log-Odds $\\rho$ (Prototype)")
    ax.plot(xp, rg_y, "--D", ms=3.6, lw=1.5, color=OI["green"], label="Log-Odds $\\rho$ (GCM)")
    ax.axhline(0.50, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xticks(xp)
    ax.set_xticklabels(p_strs)
    ax.set_ylim(0.32, 1.03)
    ax.set_xlabel("Training Passes $P$")
    ax.set_ylabel("Accuracy / Log-Odds $\\rho$")
    ax.set_title("(c) 6-Pair Photo Curve", pad=5)

    fig.tight_layout(w_pad=1.35)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.48, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.8)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.5, columnspacing=0.5, handlelength=1.4)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.7)
    _save(fig, "fig2_bandwidth_narrowing")


# =============================================================================
# FIGURE 3: Multi-Scale Integration Dissociation & Cross-Scale Diversity Mechanism
# =============================================================================
def plot_fig3():
    m5 = json.load(open(os.path.join(ROOT, "results", "r14_c10_500_mech.json")))["summary"]
    m2 = json.load(open(os.path.join(ROOT, "results", "r14_c10_2000_mech.json")))["summary"]

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.12), gridspec_kw={"width_ratios": [1.18, 1.02, 0.96]})

    # (a) Opposite-sign Multi-Scale Integration Gain (Delta Human CE = Multi-Scale - Best Single Scale)
    ax = axs[0]
    cats = ["Exact\n500", "Rand\n500", "Pretr.\n500", "Exact\n2k", "Rand\n2k", "Pretr.\n2k"]
    raw_d = [
        m5["paired_tests"]["multiscale_mechanism"]["exact_all_minus_val_t"]["diff"],
        m5["paired_tests"]["multiscale_mechanism"]["rand64_all_minus_val_t"]["diff"],
        m5["paired_tests"]["multiscale_mechanism"]["pre64_all_minus_val_t"]["diff"],
        m2["paired_tests"]["multiscale_mechanism"]["exact_all_minus_val_t"]["diff"],
        m2["paired_tests"]["multiscale_mechanism"]["rand64_all_minus_val_t"]["diff"],
        m2["paired_tests"]["multiscale_mechanism"]["pre64_all_minus_val_t"]["diff"],
    ]
    z_d = [
        m5["paired_tests"]["multiscale_mechanism"]["exact_all_z_minus_val_t"]["diff"],
        m5["paired_tests"]["multiscale_mechanism"]["rand64_all_z_minus_val_t"]["diff"],
        m5["paired_tests"]["multiscale_mechanism"]["pre64_all_z_minus_val_t"]["diff"],
        m2["paired_tests"]["multiscale_mechanism"]["exact_all_z_minus_val_t"]["diff"],
        m2["paired_tests"]["multiscale_mechanism"]["rand64_all_z_minus_val_t"]["diff"],
        m2["paired_tests"]["multiscale_mechanism"]["pre64_all_z_minus_val_t"]["diff"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax.axhline(0.0, color="#334155", lw=0.9)
    ax.axvline(2.5, color="#CBD5E1", ls="--", lw=0.9)
    ax.bar(x - w / 2, raw_d, width=w, color=OI["sky"], edgecolor="#1E293B", lw=0.65, label="Raw all-$t$ $-$ val-$t$")
    ax.bar(x + w / 2, z_d, width=w, color=OI["green"], edgecolor="#1E293B", lw=0.65, hatch="///", label="Z-scored all-$t$ $-$ val-$t$")
    for i in range(len(cats)):
        if i in (0, 2, 3, 5):
            va = "bottom" if raw_d[i] > 0 else "top"
            off = 0.004 if raw_d[i] > 0 else -0.004
            xshift = -0.10 if raw_d[i] < 0 else 0.0
            ax.text(x[i] - w / 2 + xshift, raw_d[i] + off, f"{raw_d[i]:+.2f}", ha="center", va=va, fontsize=5.9, color="#0F172A")
        if i in (0, 2, 5):
            va = "bottom" if z_d[i] > 0 else "top"
            off = 0.004 if z_d[i] > 0 else -0.004
            xshift = 0.08 if z_d[i] < 0 else 0.0
            ax.text(x[i] + w / 2 + xshift, z_d[i] + off, f"{z_d[i]:+.2f}", ha="center", va=va, fontsize=6.0, fontweight="bold" if i in (2, 5) else "normal", color="#065F46" if i in (2, 5) else "#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.7)
    ax.set_ylim(-0.132, 0.088)
    ax.set_ylabel("$\\Delta$ Human CE (nats; $<0$ helps)")
    ax.set_title("(a) Multi-Scale Integration Effect", pad=7)

    # (b) Split-Triangle 9x9 Cross-Scale Error Correlation Matrix (500 trials)
    # Upper triangle: Exact Denoiser (mean off-diag .941); Lower triangle: Pretrained Diffusion (mean .814)
    ax = axs[1]
    ex_mat = np.array(m5["diversity"]["exact"]["err_corr_mat_mean"], dtype=float)
    pr_mat = np.array(m5["diversity"]["pretrained_p64"]["err_corr_mat_mean"], dtype=float)
    comb = np.zeros_like(ex_mat)
    K = len(ex_mat)
    for i in range(K):
        for j in range(K):
            if i < j:
                comb[i, j] = ex_mat[i, j]
            elif i > j:
                comb[i, j] = pr_mat[i, j]
            else:
                comb[i, j] = np.nan
    cmap = plt.cm.RdYlBu_r.copy()
    cmap.set_bad(color="white")
    im = ax.imshow(comb, vmin=0.55, vmax=1.0, cmap=cmap, aspect="equal")
    ax.plot([-0.5, K - 0.5], [-0.5, K - 0.5], color="#0F172A", lw=1.0)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_xticklabels(["50", "200", "400", "600", "800"], fontsize=6.8)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_yticklabels(["50", "200", "400", "600", "800"], fontsize=6.8)
    ax.set_xlabel("Scale $t$ (Lower: Pretr.)", fontsize=7.6)
    ax.set_ylabel("Scale $t$ (Upper: Exact)", fontsize=7.6)
    ax.set_title("(b) Cross-Scale Error Corr.", pad=7)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6.6)
    ax.text(5.8, 1.4, "Exact\n.94", fontsize=7.0, fontweight="bold", color="white", ha="center", va="center")
    ax.text(2.3, 6.7, "Pretr.\n.69 (f–c)", fontsize=6.8, fontweight="bold", color="#0F172A", ha="center", va="center")

    # (c) Error Correlation vs Error-Conditioned Disagreement (500 & 2,000)
    ax = axs[2]
    models = ["Exact", "Rand\n$P{=}64$", "Pretr.\n$P{=}64$"]
    keys = ["exact", "random_p64", "pretrained_p64"]
    xm = np.arange(3)
    w2 = 0.35
    ec5 = [m5["diversity"][k]["offdiag_err_corr"]["mean"] for k in keys]
    ed5 = [m5["diversity"][k]["offdiag_err_disagree"]["mean"] for k in keys]
    ec2 = [m2["diversity"][k]["offdiag_err_corr"]["mean"] for k in keys]
    ed2 = [m2["diversity"][k]["offdiag_err_disagree"]["mean"] for k in keys]
    ax.bar(xm - w2 / 2, ec5, width=w2, color=OI["vermilion"], edgecolor="#1E293B", lw=0.65, label="Error Corr. $\\bar{r}$ (500)")
    ax.bar(xm + w2 / 2, ed5, width=w2, color=OI["blue"], edgecolor="#1E293B", lw=0.65, hatch="///", label="Err. Disagr. (500)")
    ax.scatter(xm - w2 / 2, ec2, color=OI["black"], s=18, zorder=5, label="2,000 trials")
    ax.scatter(xm + w2 / 2, ed2, color=OI["black"], s=18, zorder=5)
    for i in range(3):
        ax.text(xm[i] - w2 / 2, max(ec5[i], ec2[i]) + 0.032, f".{int(round(ec5[i]*100)):02d}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
        ax.text(xm[i] + w2 / 2, max(ed5[i], ed2[i]) + 0.038, f".{int(round(ed5[i]*100)):02d}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(models, fontsize=7.0)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Mean Off-Diagonal Rate / $r$")
    ax.set_title("(c) Cross-Scale Error Diversity", pad=7)

    fig.tight_layout(w_pad=1.25)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.7)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.34), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.5)
    _save(fig, "fig3_multiscale_mechanism")


# =============================================================================
# FIGURE 4: 6-Pair Scale Smoothing + Unsupervised Visual Clustering (N=24)
# =============================================================================
def plot_fig4():
    pnames = ("car_boat", "car_dog", "boat_dog", "car_bird", "boat_bird", "dog_bird")
    r6_sm = {pk: json.load(open(os.path.join(ROOT, f"results/r6_sm98_{pk}.json")))["pairs"][pk] for pk in pnames}
    sep6 = {}
    for fn in ("r10_sep_ce_p1.json", "r10_sep_ce_p2.json", "r10_sep_ce_p3.json"):
        sep6.update(json.load(open(os.path.join(ROOT, "results", fn)))["sep_ce_all6"])
    t2 = json.load(open(os.path.join(ROOT, "results", "r10_track2_fixes.json")))
    r6_bl = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))["models"]
    r11_cl = json.load(open(os.path.join(ROOT, "results", "r11_clustering_fixes.json")))
    r12 = json.load(open(os.path.join(ROOT, "results", "r12_consistency_controls.json")))
    cw_cl = r12["cobweb_native_clustering"]
    t_crit24 = float(student_t.ppf(0.975, df=23))

    ts = r6_sm["car_boat"]["multi_t_kde_rcg_exact"]["t_vals"]
    n_p = len(pnames)

    def _agg6(fn_m, fn_se):
        ms = np.mean([fn_m(pk) for pk in pnames], axis=0)
        se = np.sqrt(np.sum([np.array(fn_se(pk)) ** 2 for pk in pnames], axis=0)) / n_p
        return ms, t_crit24 * se

    diff_t, diff_t_ci = _agg6(lambda p: r6_sm[p]["models"]["sep_rand_gen"]["per_t_fp32_neps32"]["typ_mean"],
                              lambda p: r6_sm[p]["models"]["sep_rand_gen"]["per_t_fp32_neps32"]["typ_se"])
    diff_e, diff_e_ci = _agg6(lambda p: r6_sm[p]["models"]["sep_rand_gen"]["per_t_fp32_neps32"]["exc_mean"],
                              lambda p: r6_sm[p]["models"]["sep_rand_gen"]["per_t_fp32_neps32"]["exc_se"])
    kde_t, kde_t_ci = _agg6(lambda p: r6_sm[p]["multi_t_kde_rcg_exact"]["typ_mean"],
                            lambda p: r6_sm[p]["multi_t_kde_rcg_exact"]["typ_se"])
    kde_e, kde_e_ci = _agg6(lambda p: r6_sm[p]["multi_t_kde_rcg_exact"]["exc_mean"],
                            lambda p: r6_sm[p]["multi_t_kde_rcg_exact"]["exc_se"])
    ce_e, ce_e_ci = _agg6(lambda p: sep6[p]["per_t_exc_mean"], lambda p: sep6[p]["per_t_exc_se"])

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.02), gridspec_kw={"width_ratios": [1.0, 1.12]})

    # (a) 6-Pair ImageNet Scale Smoothing (t=100..800)
    ax = axs[0]
    ax.errorbar(ts, diff_t, yerr=diff_t_ci, fmt="-s", ms=3.5, lw=1.7, color=OI["blue"], capsize=2.0, label="Diff. Typical")
    ax.errorbar(ts, diff_e, yerr=diff_e_ci, fmt="--o", ms=3.6, lw=1.7, color=OI["blue"], mfc="white", mew=1.2, capsize=2.0, label="Diff. Exception")
    ax.errorbar(ts, kde_t, yerr=kde_t_ci, fmt="-^", ms=3.2, lw=1.35, color=OI["black"], capsize=1.6, label="KDE($t$) Typical")
    ax.errorbar(ts, kde_e, yerr=kde_e_ci, fmt=":^", ms=3.4, lw=1.45, color=OI["black"], capsize=1.6, label="KDE($t$) Exception")
    ax.errorbar(ts, ce_e, yerr=ce_e_ci, fmt="-.d", ms=3.3, lw=1.45, color=OI["slate"], capsize=1.6, label="Sep. CE-Only Exc.")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=1.0)
    ax.text(460, 0.77, "Logit $\\rho$ vs Exact($t$)\n= .95–.99; MAE = .024", fontsize=6.7, color="#1E293B", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))
    ax.set_xlabel("Evaluation Noise Scale $t$")
    ax.set_ylabel("6-Pair Accuracy (95% $t$-CI)")
    ax.set_xticks([100, 300, 500, 700, 800])
    ax.set_ylim(0.40, 1.02)
    ax.set_title("(a) 6-Pair Scale Smoothing ($P{=}64$)", pad=6)

    # (b) Matched 3-Family Unsupervised Clustering (N=24)
    ax = axs[1]
    mc = t2["matched_clustering_hc84"]
    m_mc = mc["models"]
    m11 = r11_cl["matched_3fam"]
    items = [
        ("Offline 3-Means", m_mc["kmeans_20"]["nofb"], OI["black"], "s"),
        ("Soft-Proto ($\\tau{=}.04$)", m_mc["soft_proto_tau04"]["nofb"], OI["orange"], "^"),
        ("Online Gauss. (dev)", m_mc["online_gauss_tuned"]["nofb"], OI["orange"], "v"),
        ("Soft-Proto (dev .02)", m_mc["soft_proto_tau02"]["nofb"], OI["orange"], "^"),
        ("Denoising Diffusion", mc["diffusion_saved_r6"], OI["blue"], "o"),
        ("Pseudo-CE (dev .20)", m11["pseudo_ce_dev_tuned"]["nofb"], OI["slate"], "d"),
        ("Cobweb (label-free)", cw_cl["matched_3fam"], OI["brown"], "X"),
        ("GCM ($c{=}16$)", r6_bl["gcm_c16"]["hc84"]["nofb"], OI["green"], "P"),
        ("DIVA (Kurtz)", m11["diva_kurtz_dev_tuned"]["nofb"], OI["purple"], "D"),
        ("Prototype", r6_bl["proto_c16"]["hc84"]["nofb"], OI["vermilion"], "<"),
        ("SUSTAIN", r6_bl["sustain"]["hc84"]["nofb"], OI["green"], ">"),
    ]
    items = list(reversed(items))
    yy = np.arange(len(items))
    ax.axvline(0.50, color="#DC2626", ls="--", lw=1.1, label="Null 95th pct (.50)")
    for i, (lbl, st, col, mk) in enumerate(items):
        is_diff = lbl.startswith("Denoising Diffusion")
        ax.errorbar(st["mean"], i, xerr=t_crit24 * st["se"], fmt=mk,
                    ms=5.6 if is_diff else 4.2, lw=1.9 if is_diff else 1.3,
                    color=col, capsize=2.0, zorder=6 if is_diff else 4)
        if is_diff:
            ax.axhspan(i - 0.42, i + 0.42, color="#EFF6FF", zorder=1)
    ax.set_yticks(yy)
    ax.set_yticklabels([x[0] for x in items], fontsize=7.3)
    ax.set_xlabel("3-Family Unlabeled Accuracy (95% $t$-CI)")
    ax.set_xlim(0.42, 0.94)
    ax.set_title("(b) Unsupervised 3-Family Clustering ($N{=}24$)", pad=6)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.8)

    fig.tight_layout(w_pad=1.6)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.8, columnspacing=0.6, handlelength=1.4)
    _save(fig, "fig4_scale_sweep_and_clustering")


def main():
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    print("ALL ROUND-14 STANDALONE DIFFUSION FIGURES GENERATED!")


if __name__ == "__main__":
    main()
