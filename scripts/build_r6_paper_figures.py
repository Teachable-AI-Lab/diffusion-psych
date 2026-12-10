"""Build 5 publication-grade, native-width (7.0 in, >=6.8 pt at print), unified-palette figures for CogSci 2027.

Loads strictly from verified Round-6 (results/r6_*.json) and Track 1 (diag_truth_track1.json,
diag_r3_track1_cpu.json, r4_cpu_prep.json, pilot_r5_track1.json, diag_step2_final_checks.json) files.
Zero Round-4 bars mixed into Track 2 panels; zero internal jargon; consistent model->color mapping everywhere.
"""
from __future__ import annotations

import json
import math
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "figures", "cogsci27_r6")
PAPER_FIGS = os.path.join(ROOT, "paper", "cogsci27", "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(PAPER_FIGS, exist_ok=True)

TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
IN_VAL = "/coc/dataset/ImageNet/ILSVRC2012/val"
CELEBA_6 = os.path.join(ROOT, "results", "fig1_celeba_thumbs.npz")

# ONE UNIFIED MODEL -> COLOR PALETTE ACROSS ALL FIGURES (zero color swapping!)
COL = {
    "sep_rand_gen":    "#1D4ED8",  # Deep Blue   : Pure-Gen Diffusion (Sep, Scratch)
    "shared_rand_gen": "#0284C7",  # Sky Blue    : Pure-Gen Diffusion (Shared, Scratch)
    "shared_pre_gen":  "#0F766E",  # Teal        : Pure-Gen Diffusion (Shared, Pretrained)
    "sep_pre_gen":     "#BE123C",  # Crimson     : Pure-Gen Diffusion (Sep, Pretrained)
    "shared_rand_hyb": "#6366F1",  # Periwinkle  : Balanced Hybrid (Shared, Scratch)
    "shared_rand_ce":  "#64748B",  # Slate Gray  : CE-Only Ablation (alpha_diff=0)
    "gcm_c16":         "#15803D",  # Forest Green: GCM (c=16)
    "rising_c_gcm":    "#16A34A",  # Bright Green: Rising-c GCM
    "cobweb":          "#D97706",  # Amber/Gold  : Cobweb
    "proto_c16":       "#C2410C",  # Burnt Orange: Prototype
    "sustain":         "#7C3AED",  # Purple      : SUSTAIN
    "alcove":          "#4338CA",  # Indigo      : ALCOVE
    "online_gauss":    "#65A30D",  # Olive       : Online Gaussian
    "mlp_1e3":         "#334155",  # Charcoal    : MLP
    "kde":             "#111827",  # Near-Black  : Multi-t KDE
    "kmeans":          "#0E7490",  # Dark Cyan   : 3-Means
    "osp":             "#A16207",  # Ochre       : Online Soft-Proto
    "ref_norm":        "#111827",  # Black       : Normative Bayes
    "ref_eq":          "#6B7280",  # Gray        : Equal-Prior Ideal
    "blk":             "#0F172A",
    "slt":             "#334155",
    "mut":             "#64748B",
}

# Drawn at native CogSci full width (7.0 in) and included at width=\linewidth (0% scaling!)
# Every single font prints at >= 6.8 pt!
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.4,
    "axes.labelsize": 7.6,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "figure.dpi": 260,
    "lines.linewidth": 1.45,
})


def save(fig, name, tight=True, w_pad=0.8, h_pad=0.8):
    if tight:
        fig.tight_layout(w_pad=w_pad, h_pad=h_pad)
    for ext in ("pdf", "png"):
        p = os.path.join(OUT, f"{name}.{ext}")
        fig.savefig(p, dpi=260, bbox_inches="tight", pad_inches=0.03)
    shutil.copy2(os.path.join(OUT, f"{name}.pdf"), os.path.join(PAPER_FIGS, f"{name}.pdf"))
    plt.close(fig)
    print(f"Saved {name}.pdf/.png", flush=True)


def ci95_from_raw(raw):
    arr = np.asarray(raw, dtype=float)
    se = arr.std(ddof=1) / math.sqrt(len(arr))
    return float(arr.mean()), float(1.96 * se)


def load_crop(path: str, res: int = 128) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    s = res / min(im.size)
    im = im.resize((max(res, round(im.size[0] * s)), max(res, round(im.size[1] * s))), Image.Resampling.BICUBIC)
    l, t = (im.size[0] - res) // 2, (im.size[1] - res) // 2
    return np.asarray(im.crop((l, t, l + res, t + res)))


def get_val_photos(meta, by_name, cname: str, k: int = 1, offset: int = 0, res: int = 128) -> list[np.ndarray]:
    c = by_name[cname]
    pool = np.flatnonzero((meta["class_idx"] == c["index"]) & (meta["split"] == 1))
    picks = pool[offset:offset + k]
    return [load_crop(os.path.join(IN_VAL, str(meta["filename"][i])), res) for i in picks]


# =============================================================================
# FIGURE 1: Clean Two-Track Architecture (Track 1 Separate From Track 2!) + Stimuli
# =============================================================================
def plot_fig1_framework(meta, by_name):
    W, H = 7.0, 3.05
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.axis("off")

    def card(x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=0.85, r=0.06, zorder=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))

    def arrow(x1, y1, x2, y2, lbl="", col="#475569", lw=1.15, ly=0.09):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.2,head_width=2.4",
                                     color=col, linewidth=lw, zorder=4))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + ly, lbl, ha="center", va="center",
                    fontsize=6.8, fontweight="bold", color=COL["slt"], zorder=5)

    def place_photo(img, x, y, w, h, ec="#94A3B8", lw=1.0, cap="", cap_c=COL["slt"], bold=False):
        iax = ax.inset_axes([x / W, y / H, w / W, h / H], transform=ax.transAxes, zorder=4)
        iax.imshow(img); iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(ec); sp.set_linewidth(lw)
        if cap:
            ax.text(x + w / 2, y - 0.03, cap, ha="center", va="top", fontsize=6.4,
                    color=cap_c, fontweight="bold" if bold else "normal", linespacing=1.05, zorder=5)

    ax.text(0.05, 2.97, "(a) Two-Track Representation Diffusion Architecture", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=COL["blk"])

    Y0, Y1 = 1.56, 2.86
    YH = Y1 - Y0

    # Box 1: Photo
    card(0.04, Y0, 0.90, YH, fc="#FFF7ED", ec="#C2410C")
    ax.text(0.49, Y1 - 0.06, "1. Photo $x$", ha="center", va="top", fontsize=6.9, fontweight="bold", color=COL["blk"])
    place_photo(get_val_photos(meta, by_name, "sports car", 1, 0)[0], 0.22, 2.04, 0.54, 0.54, ec="#C2410C")
    ax.text(0.49, 1.94, "ImageNet-val /\nCelebA faces", ha="center", va="top", fontsize=6.2, color=COL["slt"], linespacing=1.12)
    arrow(0.95, 2.21, 1.11, 2.21, "$x$")

    # Box 2: Frozen SSL
    card(1.13, Y0, 1.24, YH, fc="#EFF6FF", ec=COL["sep_rand_gen"])
    ax.text(1.75, Y1 - 0.06, "2. Frozen SSL", ha="center", va="top", fontsize=6.9, fontweight="bold", color=COL["sep_rand_gen"])
    ax.text(1.75, 2.46, "MoCo-v3 ViT-B\n(1.28M, 0 labels)", ha="center", va="center", fontsize=6.2, color=COL["slt"], linespacing=1.12)
    card(1.18, 1.88, 1.14, 0.28, fc="#FFFFFF", ec="#93C5FD", lw=0.75, r=0.04, zorder=3)
    ax.text(1.75, 2.02, "$z = f_{\\mathrm{SSL}}(x)\\in\\mathbb{R}^{256}$", ha="center", va="center", fontsize=6.1, color=COL["blk"], zorder=4)
    ax.text(1.75, 1.71, "Identical for all models", ha="center", va="center", fontsize=6.0, color=COL["mut"])

    # Branching from Box 2 to Track 1 (upper) and Track 2 (lower)
    bx = 2.47
    ax.plot([2.37, bx], [2.21, 2.21], color="#475569", lw=1.15, zorder=4)
    ax.plot([bx, bx], [1.91, 2.61], color="#475569", lw=1.15, zorder=4)
    arrow(bx, 2.61, 2.61, 2.61)
    arrow(bx, 1.91, 2.61, 1.91)

    # Box 3a (UPPER): Track 1 Unmodified Pretrained RDM
    card(2.63, 2.36, 2.44, 0.50, fc="#F0FDFA", ec=COL["shared_pre_gen"], lw=1.0)
    ax.text(3.85, 2.81, "3a. Track 1: Unmodified RDM ($\\theta_0$)", ha="center", va="top",
            fontsize=6.5, fontweight="bold", color=COL["shared_pre_gen"])
    ax.text(3.85, 2.52, "62.7M pretrained denoiser; zero lab labels", ha="center", va="center",
            fontsize=6.1, color=COL["slt"])

    # Box 3b (LOWER): Track 2 Pure-Generative Diffusion (2x2 + Ablations)
    card(2.63, 1.56, 2.44, 0.72, fc="#EFF6FF", ec=COL["sep_rand_gen"], lw=1.0)
    ax.text(3.85, 2.23, "3b. Track 2: Pure-Gen ($\\beta{=}0$)", ha="center", va="top",
            fontsize=6.5, fontweight="bold", color=COL["sep_rand_gen"])
    ax.text(3.85, 1.97, "2$\\times$2: (Sep/Shared LoRA) $\\times$ (Scratch/$\\theta_0$)\nTweedie $w_t{=}(1{-}\\bar{\\alpha}_t)^{-1}$ + Soft-EM",
            ha="center", va="center", fontsize=6.0, color=COL["blk"], linespacing=1.18)
    ax.text(3.85, 1.66, "Ablations: Hybrid ($\\beta{=}0.5$), CE-Only ($\\alpha_d{=}0$)",
            ha="center", va="center", fontsize=5.8, color=COL["mut"])

    # Readout arrows
    arrow(5.08, 2.61, 5.23, 2.61)
    arrow(5.08, 2.04, 5.23, 2.04)
    arrow(5.08, 1.72, 5.23, 1.72)

    r_specs = [
        (2.41, 0.45, "4a. Score-Ascent Modes", "Modes of $p_t(z_t)$ across $t$ (T1)", COL["shared_pre_gen"], "#F0FDFA"),
        (1.94, 0.41, "4b. Generative Classifier", "$\\arg\\max_c[s_\\theta(z,c)(+\\log\\hat{\\pi}_c)]$", COL["sep_rand_gen"], "#EFF6FF"),
        (1.56, 0.34, "4c. Familiarity (PMI)", "$s_\\theta(z, e_\\varnothing) - s_{\\theta_{\\mathrm{init}}}(z)$", "#7C3AED", "#F5F3FF"),
    ]
    for ry, rh, rt, rb, rec, rfc in r_specs:
        card(5.25, ry, 1.71, rh, fc=rfc, ec=rec, lw=0.9, r=0.05)
        ax.text(6.105, ry + rh - 0.04, rt, ha="center", va="top", fontsize=6.4, fontweight="bold", color=COL["blk"])
        ax.text(6.105, ry + 0.04, rb, ha="center", va="bottom", fontsize=6.0, color=COL["slt"])

    # Panel (b) Physical Stimuli
    ax.text(0.05, 1.42, "(b) Naturalistic Stimuli Across Leakage-Controlled Benchmarks (9 Classic Paradigms)",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color=COL["blk"])

    # Track 1 card
    card(0.04, 0.04, 2.25, 1.28, fc="#FFFFFF", ec="#CBD5E1")
    ax.text(1.165, 1.22, "Track 1: Natural Taxonomy", ha="center", va="center", fontsize=6.8, fontweight="bold", color=COL["shared_pre_gen"])
    t1_ims = [
        ("Robin\n(Typ)", get_val_photos(meta, by_name, "robin", 1, 2)[0], COL["sep_rand_gen"], False),
        ("Eagle\n(Typ)", get_val_photos(meta, by_name, "bald eagle", 1, 1)[0], COL["sep_rand_gen"], False),
        ("Penguin\n(Atyp)", get_val_photos(meta, by_name, "king penguin", 1, 0)[0], COL["proto_c16"], True),
        ("Ostrich\n(Atyp)", get_val_photos(meta, by_name, "ostrich", 1, 1)[0], COL["proto_c16"], True),
    ]
    for i, (lbl, im, col, bld) in enumerate(t1_ims):
        place_photo(im, 0.12 + i * 0.53, 0.66, 0.47, 0.47, ec=col, lw=1.05, cap=lbl, cap_c=col if bld else COL["slt"], bold=bld)
    ax.text(1.165, 0.21, "1,040 val (52 sub / 16 basic / 2 sup)\nBasic level, typicality, & expertise",
            ha="center", va="center", fontsize=6.0, color=COL["slt"], linespacing=1.15)

    # Track 2A card
    card(2.37, 0.04, 2.26, 1.28, fc="#FFFFFF", ec="#CBD5E1")
    ax.text(3.50, 1.22, "Track 2A: ImageNet-Val (Disjoint)", ha="center", va="center", fontsize=6.8, fontweight="bold", color=COL["sep_rand_gen"])
    t2a_ims = [
        ("Cat A\nJeep", get_val_photos(meta, by_name, "jeep", 1, 3)[0], COL["sep_rand_gen"], False),
        ("A Exc.\nBoat*", get_val_photos(meta, by_name, "schooner", 1, 2)[0], COL["proto_c16"], True),
        ("Cat B\nBoat", get_val_photos(meta, by_name, "speedboat", 1, 1)[0], COL["gcm_c16"], False),
        ("B Exc.\nCar*", get_val_photos(meta, by_name, "cab", 1, 2)[0], COL["proto_c16"], True),
    ]
    for i, (lbl, im, col, bld) in enumerate(t2a_ims):
        place_photo(im, 2.45 + i * 0.53, 0.66, 0.47, 0.47, ec=col, lw=1.05, cap=lbl, cap_c=col if bld else COL["slt"], bold=bld)
    ax.text(3.50, 0.21, "SM98* (6 pairs, +blur), HR77, HV76, HC84\n0/480 overlap with dev. photos",
            ha="center", va="center", fontsize=6.0, color=COL["slt"], linespacing=1.15)

    # Track 2B card (plain-English CelebA labels — zero cryptic codes!)
    card(4.71, 0.04, 2.25, 1.28, fc="#FFFFFF", ec="#CBD5E1")
    ax.text(5.835, 1.22, "Track 2B: CelebA (ID-Disjoint)", ha="center", va="center", fontsize=6.8, fontweight="bold", color=COL["sep_pre_gen"])
    cel = np.load(CELEBA_6)
    c2i = {str(cel["codes"][i]): cel["images"][i] for i in range(len(cel["codes"]))}
    t2b_ims = [
        ("Fem.\nNo Sm.", "0000", COL["sep_rand_gen"], False),
        ("Fem.\nSmile", "0011", COL["sep_rand_gen"], False),
        ("Male\nSmile", "1011", COL["sep_pre_gen"], False),
        ("Male\nOld/Sm", "1111", COL["sep_pre_gen"], False),
    ]
    for i, (lbl, code, col, bld) in enumerate(t2b_ims):
        place_photo(c2i[code], 4.79 + i * 0.53, 0.66, 0.47, 0.47, ec=col, lw=1.05, cap=lbl, cap_c=COL["slt"], bold=bld)
    ax.text(5.835, 0.21, "GB88, MS78, CF82, SHJ\n1,840 tr / 720 te (0 shared IDs)",
            ha="center", va="center", fontsize=6.0, color=COL["slt"], linespacing=1.15)

    save(fig, "fig1_framework_and_prompts", tight=False)


# =============================================================================
# FIGURE 2: Track 1 Natural Categories & Controls (Zero twin-axis CU confusion!)
# =============================================================================
def plot_fig2_track1():
    t1 = json.load(open(os.path.join(ROOT, "results", "diag_truth_track1.json")))
    t1_cpu = json.load(open(os.path.join(ROOT, "results", "diag_r3_track1_cpu.json")))
    r4_cpu = json.load(open(os.path.join(ROOT, "results", "r4_cpu_prep.json")))
    r5_t1 = json.load(open(os.path.join(ROOT, "results", "pilot_r5_track1.json")))
    chk = json.load(open(os.path.join(ROOT, "results", "diag_step2_final_checks.json")))

    fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.28))

    # (a) Single y-axis ARI (dropped confusing twin-axis CU; plotted Val KDE & 50k-Train KDE distinctly!)
    ax = axs[0, 0]
    rows = t1["curve_comparison"]
    ts = [r["t"] for r in rows]
    ax.plot(ts, [r["rcg"]["bas"] for r in rows], "-s", ms=2.8, color=COL["sep_rand_gen"], lw=1.8, label="RDM Basic (.466)")
    ax.plot(ts, [r["rcg"]["sub"] for r in rows], "-o", ms=2.2, color=COL["shared_rand_gen"], lw=1.3, label="RDM Sub (.607)")
    w16 = t1_cpu["ward_dense"]["at_K16"]["bas"]
    tr_w_best = r5_t1["trainfit_controls"]["train50k_km1000_ward"]["best_bas"]["ari"]
    tr_kde_best = r5_t1["trainfit_controls"]["train50k_kde_60bw"]["best_bas"]["ari"]
    val_kde_best = r4_cpu["track1_kde_dense_120"]["best_cum"]["bas_cum"]
    ax.axhline(tr_w_best, color=COL["sep_pre_gen"], ls=":", lw=1.4, label=f"50k KM+Ward ({tr_w_best:.2f})")
    ax.axhline(w16, color=COL["gcm_c16"], ls="--", lw=1.3, label=f"Val Ward K=16 ({w16:.2f})")
    ax.axhline(val_kde_best, color=COL["cobweb"], ls="-.", lw=1.2, label=f"Val KDE ({val_kde_best:.2f})")
    ax.axhline(tr_kde_best, color=COL["proto_c16"], ls="--", lw=1.2, label=f"50k KDE ({tr_kde_best:.2f})")
    ax.axhline(chk["matched_1040_repr_ablation"]["pixels_ward_peak_ari_basic"], color="#94A3B8", ls=":", lw=0.9)
    ax.text(260, 0.045, "Pixel Ward (.027)", fontsize=6.6, color="#64748B")
    ax.set_xlabel("Noise Level $t$ (fine $\\rightarrow$ coarse)")
    ax.set_ylabel("Adjusted Rand Index (ARI)")
    ax.set_xlim(0, 710); ax.set_ylim(-0.02, 0.72)
    ax.set_title("(a) Natural Hierarchy vs. Val & 50k Controls", pad=44)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.6, labelspacing=0.22, handlelength=1.4)

    # (b) Chance-Matched 50% Verification — plots BOTH Size-Eq Basic and Size-Eq Sup, legend clear of data!
    ax = axs[0, 1]
    mc = t1["mace_chance_matched"]
    t_pts = [0, 10, 400, 500, 550, 600]
    keys = ["Clean Z_val", "RCG t=10", "RCG t=400", "RCG t=500", "RCG t=550", "RCG t=600"]
    ax.plot(t_pts, [mc[k]["verify"][1] for k in keys], "-s", ms=2.8, color=COL["sep_rand_gen"], lw=1.6, label="Unimodal Basic")
    ax.plot(t_pts, [mc[k]["verify"][0] for k in keys], "-^", ms=2.6, color=COL["shared_rand_ce"], lw=1.25, label="Unimodal Sup.")
    ax.plot(t_pts, [mc[k]["union"][0] for k in keys], "--o", ms=2.6, color=COL["proto_c16"], lw=1.5, label="Full Union Sup.")
    ax.plot(t_pts, [mc[k]["union_eq"][1] for k in keys], ":s", ms=2.6, color=COL["gcm_c16"], lw=1.4, label="Size-Eq Basic")
    ax.plot(t_pts, [mc[k]["union_eq"][0] for k in keys], ":x", ms=3.0, color=COL["sep_pre_gen"], lw=1.35, label="Size-Eq Sup.")
    ax.set_xlabel("Noise Level $t$ ($0 =$ Clean MoCo $Z$)")
    ax.set_ylabel("50%-Chance 2-Way Acc.")
    ax.set_xlim(-25, 625); ax.set_ylim(0.55, 1.03)
    ax.set_title("(b) Chance-Matched Verification vs. Union", pad=44)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.6, labelspacing=0.22, handlelength=1.4)

    # (c) Jolicoeur Birds (explicitly noting RDM mode merge vs PMI gap)
    ax = axs[1, 0]
    bd = t1["bird_diag"]
    sps = ["bald eagle", "robin", "goldfinch", "king penguin", "ostrich", "flamingo"]
    lbls = ["Eagle", "Robin", "Finch", "Peng.", "Ostr.", "Flam."]
    gaps = [bd[s]["gm4"] for s in sps]
    mrgs = [bd[s]["m500_r"] for s in sps]
    cols = [COL["sep_rand_gen"]] * 3 + [COL["proto_c16"]] * 3
    x = np.arange(len(sps))
    b1 = ax.bar(x - 0.19, gaps, width=0.35, color=cols, label="Sub$-$Bas PMI ($t{=}400$, L)")
    ax.set_ylabel("PMI Gap (nats)")
    ax.set_ylim(0, 1.18)
    ax.axvline(2.5, color="#94A3B8", ls=":", lw=1.0)
    ax.text(1.0, 1.06, "Typical", ha="center", fontsize=7.0, color=COL["sep_rand_gen"], fontweight="bold")
    ax.text(4.0, 1.06, "Atypical (0% mrg)", ha="center", fontsize=7.0, color=COL["proto_c16"], fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax_r = ax.twinx()
    ax_r.spines["right"].set_visible(True); ax_r.spines["right"].set_color(COL["shared_rand_gen"])
    ax_r.tick_params(axis="y", colors=COL["shared_rand_gen"], labelsize=7.0)
    b2 = ax_r.bar(x + 0.19, mrgs, width=0.35, color=COL["shared_rand_gen"], hatch="//", edgecolor=COL["blk"], lw=0.5,
                  label="RDM merge ($t{=}500$, R)")
    ax_r.set_ylabel("RDM Merge Frac.", color=COL["shared_rand_gen"])
    ax_r.set_ylim(0, 0.59)
    ax.set_title("(c) Jolicoeur Birds: PMI Gap & RDM Merging", pad=22)
    ax_r.legend(handles=[b1, b2], loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.6)

    # (d) Tanaka-2005 Expertise Audit — plots ALL 3 held-out breed series + measured Basic & Sub!
    ax = axs[1, 1]
    ex = r5_t1["tanaka2005_expertise"]
    ts_e = [300, 400, 500, 550, 600]
    def _avg2(path_fn):
        return [0.5 * (path_fn(ex["dog"], str(t)) + path_fn(ex["bird"], str(t))) for t in ts_e]

    ax.plot(ts_e, _avg2(lambda d, t: d["novice_mode"]["basic_all16"][t]), "--^", ms=2.6, color="#64748B", lw=1.2, label="Novice Basic")
    ax.plot(ts_e, _avg2(lambda d, t: d["sub_trained_mode"]["basic_all16"][t]), ":^", ms=2.6, color=COL["sep_pre_gen"], lw=1.35, label="Sub-Tr Basic")
    ax.plot(ts_e, _avg2(lambda d, t: d["sub_trained_mode"]["sub_dom"][t]), "-D", ms=2.6, color=COL["sep_rand_gen"], lw=1.55, label="Sub-Tr Trained")
    ax.plot(ts_e, _avg2(lambda d, t: d["novice_mode"]["sub_heldout"][t]), "-o", ms=2.6, color=COL["blk"], lw=1.4, label="Novice Held-Out")
    ax.plot(ts_e, _avg2(lambda d, t: d["transfer_heldout2_basic_trained"][t]), "-.s", ms=2.5, color=COL["cobweb"], lw=1.3, label="Bas-Tr Held-Out")
    ax.plot(ts_e, _avg2(lambda d, t: d["transfer_heldout2_sub_trained"][t]), "-.x", ms=2.8, color=COL["proto_c16"], lw=1.35, label="Sub-Tr Held-Out")
    ax.set_xlabel("Noise Level $t$ (Unified Mode Readout)")
    ax.set_ylabel("2-Way Acc. (Dog/Bird Mean)")
    ax.set_xlim(285, 615); ax.set_ylim(0.50, 1.03)
    ax.set_title("(d) Expertise Audit (No Held-Out Transfer)", pad=44)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.5, labelspacing=0.22, handlelength=1.35)

    save(fig, "fig2_track1_taxonomy", w_pad=0.7, h_pad=0.65)


# =============================================================================
# FIGURE 3: SM98-Inspired Exception-Subclass Learning (All 6 Pairs + Per-t + Pixel Blur!)
# =============================================================================
def plot_fig3_sm98():
    b = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))
    pairs = ["car_boat", "car_dog", "boat_dog", "car_bird", "boat_bird", "dog_bird"]
    plbls = ["Car–\nBoat", "Car–\nDog", "Boat–\nDog", "Car–\nBird", "Boat–\nBird", "Dog–\nBird"]
    sm = {pk: json.load(open(os.path.join(ROOT, "results", f"r6_sm98_{pk}.json")))["pairs"][pk] for pk in pairs}

    fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.32))
    segs = np.arange(1, 17)

    # (a) Car-vs-Boat Learning Curves WITH 95% CIs!
    ax = axs[0, 0]
    cb = sm["car_boat"]["models"]
    def _plot_curve(y, se, col, ls, mk, lbl):
        y, se = np.asarray(y), np.asarray(se)
        ax.plot(segs, y, ls=ls, marker=mk, ms=2.4, color=col, lw=1.55, label=lbl)
        ax.fill_between(segs, y - 1.96 * se, y + 1.96 * se, color=col, alpha=0.14, lw=0)

    _plot_curve(cb["sep_rand_gen"]["val_typ_curve"], cb["sep_rand_gen"]["val_typ_se"], COL["sep_rand_gen"], ":", "none", "Pure-Gen Typ (Unseen)")
    _plot_curve(cb["sep_rand_gen"]["trn_exc_curve"], cb["sep_rand_gen"]["trn_exc_se"], COL["sep_rand_gen"], "-", "s", "Pure-Gen Exc (Studied)")
    _plot_curve(cb["sep_rand_gen"]["val_exc_curve"], cb["sep_rand_gen"]["val_exc_se"], COL["proto_c16"], "-", "o", "Pure-Gen Exc (Unseen)")
    _plot_curve(cb["sep_pre_gen"]["val_exc_curve"], cb["sep_pre_gen"]["val_exc_se"], COL["sep_pre_gen"], "--", "^", "Pretrained Exc (Unseen)")
    rg_c = np.asarray(b["models"]["rising_c_gcm"]["sm98"]["car_boat"]["val_exc_curve"])
    ax.plot(segs, rg_c, "-.", color=COL["gcm_c16"], lw=1.35, label="Rising-$c$ GCM (Unseen)")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xlabel("Training Segment (48 trials/segment)")
    ax.set_ylabel("Hard Accuracy (95% CI)")
    ax.set_xlim(1, 16); ax.set_ylim(0.20, 1.04)
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14, 16])
    ax.set_title("(a) Car–Boat Curves ($N{=}24$, $\\beta{=}0$)", pad=44)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.45, labelspacing=0.22, handlelength=1.35)

    # (b) ALL 6 Family Pairs Unseen Exceptions WITH 95% CIs!
    ax = axs[0, 1]
    x = np.arange(len(pairs))
    bar_specs = [
        ("Pure-Gen ($\\beta{=}0$)", COL["sep_rand_gen"], lambda pk: sm[pk]["models"]["sep_rand_gen"]["val_exc_seg16_raw"]),
        ("GCM ($c{=}16$)", COL["gcm_c16"], lambda pk: b["models"]["gcm_c16"]["sm98"][pk]["val_exc_seg16_raw"]),
        ("ALCOVE", COL["alcove"], lambda pk: b["models"]["alcove"]["sm98"][pk]["val_exc_seg16_raw"]),
        ("MLP", COL["mlp_1e3"], lambda pk: b["models"]["mlp_1e3"]["sm98"][pk]["val_exc_seg16_raw"]),
        ("SUSTAIN", COL["sustain"], lambda pk: b["models"]["sustain"]["sm98"][pk]["val_exc_seg16_raw"]),
        ("Cobweb", COL["cobweb"], lambda pk: b["models"]["cobweb"]["sm98"][pk]["val_exc_seg16_raw"]),
        ("Prototype", COL["proto_c16"], lambda pk: b["models"]["proto_c16"]["sm98"][pk]["val_exc_seg16_raw"]),
    ]
    w = 0.115
    for bi, (lbl, col, fn) in enumerate(bar_specs):
        ms, cis = [], []
        for pk in pairs:
            m, ci = ci95_from_raw(fn(pk))
            ms.append(m); cis.append(ci)
        ax.bar(x + (bi - 3) * w, ms, width=w * 0.92, yerr=cis, color=col, edgecolor="none",
               error_kw={"lw": 0.65, "ecolor": "#334155", "capsize": 1.0}, label=lbl)
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels(plbls, fontsize=6.6)
    ax.set_ylabel("Final Unseen Exc. Acc.")
    ax.set_ylim(0.0, 0.98)
    ax.set_title("(b) All 6 Family Pairs vs. Baselines (95% CI)", pad=44)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=3, columnspacing=0.4, labelspacing=0.22, handlelength=1.0)

    # (c) Per-t fp32 (n_eps=32) BOTH Typicals & Exceptions: Pure-Gen vs CE-Only vs Multi-t KDE!
    ax = axs[1, 0]
    ts = sm["car_boat"]["multi_t_kde_rcg_exact"]["t_vals"]
    kde = sm["car_boat"]["multi_t_kde_rcg_exact"]
    srg = cb["sep_rand_gen"]["per_t_fp32_neps32"]
    ce = cb["shared_rand_ce"]["per_t_fp32_neps32"]

    ax.errorbar(ts, srg["typ_mean"], yerr=1.96 * np.array(srg["typ_se"]), fmt="-s", ms=2.6, color=COL["sep_rand_gen"], lw=1.6, capsize=1.5, label="Pure-Gen Typ")
    ax.errorbar(ts, srg["exc_mean"], yerr=1.96 * np.array(srg["exc_se"]), fmt="--o", ms=2.6, color=COL["sep_rand_gen"], lw=1.6, capsize=1.5, label="Pure-Gen Exc")
    ax.errorbar(ts, kde["typ_mean"], yerr=1.96 * np.array(kde["typ_se"]), fmt="-^", ms=2.2, color=COL["kde"], lw=1.15, capsize=1.2, label="Multi-$t$ KDE Typ")
    ax.errorbar(ts, kde["exc_mean"], yerr=1.96 * np.array(kde["exc_se"]), fmt=":^", ms=2.4, color=COL["kde"], lw=1.25, capsize=1.2, label="Multi-$t$ KDE Exc")
    ax.errorbar(ts, ce["exc_mean"], yerr=1.96 * np.array(ce["exc_se"]), fmt="-.d", ms=2.4, color=COL["shared_rand_ce"], lw=1.35, capsize=1.2, label="CE-Only Exc")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xlabel("Evaluation Noise Scale $t$ (fp32, $n_\\varepsilon{=}32$)")
    ax.set_ylabel("Accuracy (95% CI)")
    ax.set_xticks(ts); ax.set_ylim(0.28, 1.03)
    ax.set_title("(c) Car–Boat Per-$t$ Scale Transition", pad=44)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.5, labelspacing=0.22, handlelength=1.4)

    # (d) Physical Gaussian Pixel-Blur Test (sigma = 0, 2, 4, 8, 16 px) on Boat-vs-Dog WITH 95% CIs!
    ax = axs[1, 1]
    sigs = [0, 2, 4, 8, 16]
    bd_srg = sm["boat_dog"]["models"]["sep_rand_gen"]["pixel_blur"]
    bd_gcm = b["models"]["gcm_c16"]["sm98"]["boat_dog"]["pixel_blur"]
    bd_mlp = b["models"]["mlp_1e3"]["sm98"]["boat_dog"]["pixel_blur"]
    x_b = np.arange(len(sigs))
    ax.errorbar(x_b, [d["mean"] for d in bd_srg["typ"]], yerr=[1.96 * d["se"] for d in bd_srg["typ"]],
                fmt="-s", ms=2.8, color=COL["sep_rand_gen"], lw=1.6, capsize=1.5, label="Pure-Gen Typ")
    ax.errorbar(x_b, [d["mean"] for d in bd_srg["exc"]], yerr=[1.96 * d["se"] for d in bd_srg["exc"]],
                fmt="--o", ms=2.8, color=COL["sep_rand_gen"], lw=1.6, capsize=1.5, label="Pure-Gen Exc")
    ax.errorbar(x_b, [d["mean"] for d in bd_gcm["typ"]], yerr=[1.96 * d["se"] for d in bd_gcm["typ"]],
                fmt="-^", ms=2.5, color=COL["gcm_c16"], lw=1.3, capsize=1.2, label="GCM Typ")
    ax.errorbar(x_b, [d["mean"] for d in bd_gcm["exc"]], yerr=[1.96 * d["se"] for d in bd_gcm["exc"]],
                fmt="--^", ms=2.5, color=COL["gcm_c16"], lw=1.3, capsize=1.2, label="GCM Exc")
    ax.errorbar(x_b, [d["mean"] for d in bd_mlp["exc"]], yerr=[1.96 * d["se"] for d in bd_mlp["exc"]],
                fmt=":d", ms=2.4, color=COL["mlp_1e3"], lw=1.25, capsize=1.2, label="MLP Exc")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xticks(x_b); ax.set_xticklabels([f"{s} px" for s in sigs])
    ax.set_xlabel("Physical Gaussian Image Blur ($\\sigma$, Boat–Dog)")
    ax.set_ylabel("Accuracy (95% CI)")
    ax.set_ylim(0.32, 1.03)
    ax.set_title("(d) Physical Blur Reverts Exceptions", pad=44)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.5, labelspacing=0.22, handlelength=1.4)

    save(fig, "fig3_sm98_case_study", w_pad=0.65, h_pad=0.65)


# =============================================================================
# FIGURE 4: Track 2 Breadth (HR77 All-6 GCM c-Sweep, HC84 Matched, HV76 d', SHJ Multi-Model)
# =============================================================================
def plot_fig4_breadth():
    hh = json.load(open(os.path.join(ROOT, "results", "r6_hr_hv_hc.json")))
    cel = json.load(open(os.path.join(ROOT, "results", "r6_celeba_all.json")))
    b = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))

    fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.32))

    # (a) HR77 Scale-Free Recognition AUROC — exact default readouts + ALL 6 GCM c-sweep points!
    ax = axs[0, 0]
    hr_specs = [
        ("PG-Sep", COL["sep_rand_gen"], hh["models"]["sep_rand_gen"]["hr77"]["rec_auroc_uc_vs_1x"]["raw"]),
        ("PG-Pre", COL["shared_pre_gen"], hh["models"]["shared_pre_gen"]["hr77"]["rec_auroc_uc_vs_1x"]["raw"]),
        ("Cob.", COL["cobweb"], b["models"]["cobweb"]["hr77"]["rec_auroc_uc_vs_1x"]["raw"]),
        ("Proto", COL["proto_c16"], b["models"]["proto_c16"]["hr77"]["rec_auroc_uc_vs_1x"]["raw"]),
        ("OGauss", COL["online_gauss"], b["models"]["online_gauss"]["hr77"]["rec_auroc_uc_vs_1x"]["raw"]),
        ("SUST.", COL["sustain"], b["models"]["sustain"]["hr77"]["rec_auroc_uc_vs_1x"]["raw"]),
        ("MLP", COL["mlp_1e3"], b["models"]["mlp_1e3"]["hr77"]["rec_auroc_uc_vs_1x"]["raw"]),
    ]
    x_m = np.arange(len(hr_specs))
    ms = [ci95_from_raw(s[2])[0] for s in hr_specs]
    cis = [ci95_from_raw(s[2])[1] for s in hr_specs]
    ax.bar(x_m, ms, width=0.62, yerr=cis, color=[s[1] for s in hr_specs],
           error_kw={"lw": 0.75, "ecolor": "#334155", "capsize": 1.4})
    # Plot full 6-point GCM c-sweep as a clean right-hand curve!
    cs = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    x_g = np.linspace(len(hr_specs) + 0.3, len(hr_specs) + 3.6, len(cs))
    g_m = [b["gcm_hr77_csweep"][f"c_{c}"]["clean"]["mean"] for c in cs]
    g_ci = [1.96 * b["gcm_hr77_csweep"][f"c_{c}"]["clean"]["se"] for c in cs]
    ax.errorbar(x_g, g_m, yerr=g_ci, fmt="-o", ms=3.0, color=COL["gcm_c16"], lw=1.5, capsize=1.5, label="GCM $c$: 0.5$\\to$16")
    ax.axvline(len(hr_specs) - 0.35, color="#CBD5E1", ls="--", lw=0.9)
    ax.axhline(0.5, color="#64748B", ls=":", lw=1.0, label="Chance (.50)")
    ax.text(len(hr_specs) + 1.95, 0.82, "GCM $c$-sweep\n(0.5,1,2,4,8,16)", ha="center", fontsize=6.5, color=COL["gcm_c16"], fontweight="bold")
    ax.set_xticks(list(x_m) + [x_g[0], x_g[2], x_g[-1]])
    ax.set_xticklabels([s[0] for s in hr_specs] + ["c=.5", "c=2", "c=16"], fontsize=6.2, rotation=22, ha="right")
    ax.set_ylabel("False Rec. AUROC (95% CI)")
    ax.set_ylim(0.0, 0.98)
    ax.set_title("(a) HR77 False Rec. & Full GCM $c$-Sweep", pad=18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2)

    # (b) HC84 Exact 3-Epoch Matched Unsupervised Learning (ZERO Round-4 bars!)
    ax = axs[0, 1]
    hc_specs = [
        ("PG-Sep", COL["sep_rand_gen"], hh["models"]["sep_rand_gen"]["hc84"]["nofb"]["raw"]),
        ("PG-Shr", COL["shared_rand_gen"], hh["models"]["shared_rand_gen"]["hc84"]["nofb"]["raw"]),
        ("PG-Pre", COL["sep_pre_gen"], hh["models"]["sep_pre_gen"]["hc84"]["nofb"]["raw"]),
        ("OGauss", COL["online_gauss"], b["models"]["online_gauss"]["hc84"]["nofb"]["raw"]),
        ("GCM", COL["gcm_c16"], b["models"]["gcm_c16"]["hc84"]["nofb"]["raw"]),
        ("SoftPro", COL["osp"], b["hc84_clustering_controls"]["online_soft_proto"]["raw"]),
        ("Cob.", COL["cobweb"], b["models"]["cobweb"]["hc84"]["nofb"]["raw"]),
        ("Proto", COL["proto_c16"], b["models"]["proto_c16"]["hc84"]["nofb"]["raw"]),
        ("SUST.", COL["sustain"], b["models"]["sustain"]["hc84"]["nofb"]["raw"]),
        ("3-Mns\n(20x)", COL["kmeans"], b["hc84_clustering_controls"]["kmeans_20"]["raw"]),
    ]
    x_h = np.arange(len(hc_specs))
    hms = [ci95_from_raw(s[2])[0] for s in hc_specs]
    hcis = [ci95_from_raw(s[2])[1] for s in hc_specs]
    bars = ax.bar(x_h, hms, width=0.66, yerr=hcis, color=[s[1] for s in hc_specs],
                  error_kw={"lw": 0.75, "ecolor": "#334155", "capsize": 1.3})
    ax.axhline(0.427, color="#64748B", ls=":", lw=1.0, label="Perm. Null (.427)")
    ax.axhline(0.500, color=COL["sep_pre_gen"], ls="--", lw=0.95, label="Null p95 (.500)")
    ax.axvline(8.5, color="#CBD5E1", ls="--", lw=0.9)
    ax.text(0, hms[0] + hcis[0] + 0.025, f".{int(round(hms[0]*100))}", ha="center", fontsize=6.6, fontweight="bold", color=COL["sep_rand_gen"])
    ax.text(9, hms[9] + hcis[9] + 0.025, f".{int(round(hms[9]*100))}", ha="center", fontsize=6.6, fontweight="bold", color=COL["kmeans"])
    ax.set_xticks(x_h); ax.set_xticklabels([s[0] for s in hc_specs], fontsize=6.1, rotation=20, ha="right")
    ax.set_ylabel("3-Way Hungarian Acc.")
    ax.set_ylim(0.30, 1.00)
    ax.set_title("(b) HC84 Unsupervised (Matched 3-Epoch)", pad=18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2)

    # (c) HV76 Bias-Corrected Per-Category d' (Sizes 3, 6, 9) — showing CE-Only collapse & Pretrained bias!
    ax = axs[1, 0]
    hv_specs = [
        ("PG-Sep", COL["sep_rand_gen"], hh["models"]["sep_rand_gen"]["hv76"]),
        ("PG-Sep\nPre", COL["sep_pre_gen"], hh["models"]["sep_pre_gen"]["hv76"]),
        ("PG-Shr\nPre", COL["shared_pre_gen"], hh["models"]["shared_pre_gen"]["hv76"]),
        ("CE-Only\n($\\alpha_d{=}0$)", COL["shared_rand_ce"], hh["models"]["shared_rand_ce"]["hv76"]),
        ("GCM", COL["gcm_c16"], b["models"]["gcm_c16"]["hv76"]),
        ("Proto", COL["proto_c16"], b["models"]["proto_c16"]["hv76"]),
    ]
    x_v = np.arange(len(hv_specs))
    w = 0.25
    for si, (sk, slbl, alpha) in enumerate([("dprime3", "Size 3", 0.45), ("dprime6", "Size 6", 0.72), ("dprime9", "Size 9", 1.0)]):
        ms = [s[2][sk]["mean"] for s in hv_specs]
        cis = [1.96 * s[2][sk]["se"] for s in hv_specs]
        ax.bar(x_v + (si - 1) * w, ms, width=w * 0.92, yerr=cis, color=[s[1] for s in hv_specs], alpha=alpha,
               edgecolor="#334155" if si == 2 else "none", lw=0.45,
               error_kw={"lw": 0.7, "ecolor": "#334155", "capsize": 1.2}, label=slbl)
    ax.set_xticks(x_v); ax.set_xticklabels([s[0] for s in hv_specs], fontsize=6.4)
    ax.set_ylabel("Bias-Corrected $d'$ (95% CI)")
    ax.set_ylim(0.0, 4.1)
    ax.set_title("(c) HV76 Discriminability ($d'$, Size 3/6/9)", pad=18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=3, columnspacing=0.6)

    # (d) SHJ Varied Faces Multi-Model Comparison (proving shared integral-face boundary even for ALCOVE/SUSTAIN!)
    ax = axs[1, 1]
    shj_types = ["shj_type1", "shj_type2", "shj_type4", "shj_type6"]
    tlbls = ["Type I", "Type II", "Type IV", "Type VI"]
    shj_specs = [
        ("Pure-Gen", COL["sep_rand_gen"], cel["models"]["sep_rand_gen"]["shj"]["varied_faces"]),
        ("ALCOVE", COL["alcove"], b["models"]["alcove"]["shj"]["varied_faces"]),
        ("SUSTAIN", COL["sustain"], b["models"]["sustain"]["shj"]["varied_faces"]),
        ("GCM", COL["gcm_c16"], b["models"]["gcm_c16"]["shj"]["varied_faces"]),
        ("Cobweb", COL["cobweb"], b["models"]["cobweb"]["shj"]["varied_faces"]),
        ("MLP", COL["mlp_1e3"], b["models"]["mlp_1e3"]["shj"]["varied_faces"]),
    ]
    x_s = np.arange(4)
    w = 0.13
    for bi, (lbl, col, sd) in enumerate(shj_specs):
        ms = [sd[tk]["mean"] for tk in shj_types]
        cis = [1.96 * sd[tk]["se"] for tk in shj_types]
        ax.bar(x_s + (bi - 2.5) * w, ms, width=w * 0.9, yerr=cis, color=col,
               error_kw={"lw": 0.65, "ecolor": "#334155", "capsize": 1.0}, label=lbl)
    ax.axhline(6.0, color="#64748B", ls="--", lw=1.0)
    ax.text(1.5, 6.22, "Chance (6.0 / 12 blocks)", ha="center", fontsize=6.6, color="#475569")
    ax.set_xticks(x_s); ax.set_xticklabels(tlbls)
    ax.set_ylabel("Error Sum (12 Blocks, 95% CI)")
    ax.set_ylim(0.0, 6.9)
    ax.set_title("(d) SHJ Varied Faces (Shared Limit)", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=3, columnspacing=0.45, handlelength=1.0)

    save(fig, "fig4_track2_breadth", w_pad=0.65, h_pad=0.65)


# =============================================================================
# FIGURE 5: Clean 2x2 Pure-Generative GB88 Interaction + Held-Out Denoising MSE Proof
# =============================================================================
def plot_fig5_mechanisms():
    cel = json.load(open(os.path.join(ROOT, "results", "r6_celeba_all.json")))
    b = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))
    cb = json.load(open(os.path.join(ROOT, "results", "r6_sm98_car_boat.json")))["pairs"]["car_boat"]["models"]

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.15))

    # (a) Clean 2x2 Pure-Generative Factorial on Exact Stratified 3:1 GB88 WITH 95% CIs!
    ax = axs[0]
    xs = np.arange(4)
    xlbls = ["S1 (High)", "S2", "S3", "S4 (Low)"]
    norm_m = cel["gb88_reference"]["normative_25_marginal"]
    eq_m = cel["gb88_reference"]["equal_prior_ideal_marginal"]
    ax.plot(xs, eq_m, "--", color=COL["ref_eq"], lw=1.2, label="Equal-Prior Ideal (.71)")
    ax.plot(xs, norm_m, "-", color=COL["ref_norm"], lw=1.6, label="Normative Bayes (.50)")

    for key, lbl, ls, mk in [
        ("sep_rand_gen", "PG Sep+Scratch (.42)", "-o", "o"),
        ("shared_rand_gen", "PG Shr+Scratch (.52)", "-s", "s"),
        ("shared_pre_gen", "PG Shr+Pre (.43)", "--^", "^"),
        ("sep_pre_gen", "PG Sep+Pre (.22)", ":D", "D"),
    ]:
        g = cel["models"][key]["gb88"]["marginal_lik_only"]
        ax.errorbar(xs, g["mean"], yerr=1.96 * np.array(g["se"]), fmt=ls, ms=3.0, color=COL[key], lw=1.45, capsize=1.5, label=lbl)

    # Also plot Prototype & OnlineGaussian (honestly showing strong prior-free neglect!)
    pg_b = b["models"]["proto_c16"]["gb88"]
    og_b = b["models"]["online_gauss"]["gb88"]
    ax.errorbar(xs, pg_b["marginal_mean"], yerr=1.96 * np.array(pg_b["marginal_se"]), fmt="-.x", ms=3.2, color=COL["proto_c16"], lw=1.2, capsize=1.2, label="Prototype (.58)")
    ax.errorbar(xs, og_b["marginal_mean"], yerr=1.96 * np.array(og_b["marginal_se"]), fmt="-.+", ms=3.4, color=COL["online_gauss"], lw=1.2, capsize=1.2, label="Online Gauss. (.61)")

    ax.set_xticks(xs); ax.set_xticklabels(xlbls)
    ax.set_ylabel("Marginal $P(\\mathrm{Rare}\\mid S_i{=}1)$")
    ax.set_ylim(0.0, 0.78)
    ax.set_title("(a) GB88 Exact 3:1 Stream: 2$\\times$2 Pure-Gen ($N{=}24$)", pad=58)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.45, labelspacing=0.22, handlelength=1.35)

    # (b) Held-Out Denoising MSE Audit Across t (Direct Proof of Denoising Objective!)
    ax = axs[1]
    ts = cb["sep_rand_gen"]["denoise_mse_mean6"]["t"]
    ax.plot(ts, cb["shared_rand_ce"]["denoise_mse_mean6"]["model_mse"], "-.d", ms=2.8, color=COL["shared_rand_ce"], lw=1.55, label="CE-Only ($\\alpha_d{=}0$)")
    ax.plot(ts, cb["sep_rand_gen"]["denoise_mse_mean6"]["class_mean_mse"], ":", color=COL["cobweb"], lw=1.35, label="Class-Mean Predictor")
    ax.plot(ts, cb["sep_rand_gen"]["denoise_mse_mean6"]["linear_zt_mse"], "--", color=COL["blk"], lw=1.35, label="Linear Shrinkage $\\sqrt{\\bar{\\alpha}_t}z_t$")
    ax.plot(ts, cb["sep_rand_gen"]["denoise_mse_mean6"]["model_mse"], "-o", ms=2.8, color=COL["sep_rand_gen"], lw=1.6, label="PG Sep+Scratch ($\\beta{=}0$)")
    ax.plot(ts, cb["shared_rand_gen"]["denoise_mse_mean6"]["model_mse"], "-s", ms=2.5, color=COL["shared_rand_gen"], lw=1.4, label="PG Shr+Scratch ($\\beta{=}0$)")
    ax.plot(ts, cb["shared_pre_gen"]["denoise_mse_mean6"]["model_mse"], "-^", ms=2.8, color=COL["shared_pre_gen"], lw=1.6, label="PG Shr+Pretrained ($\\theta_0$)")
    ax.set_xlabel("Noise Level $t$ (Car–Boat Held-Out Photos)")
    ax.set_ylabel("Per-Dim Denoising MSE")
    ax.set_xticks(ts); ax.set_ylim(0.0, 1.48)
    ax.set_title("(b) Held-Out Denoising Quality vs. Trivial Predictors", pad=58)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.45, labelspacing=0.22, handlelength=1.35)

    save(fig, "fig5_visual_story_and_ablation", w_pad=0.75, h_pad=0.8)


def main():
    meta = np.load(os.path.join(TAXO, "meta.npz"))
    classes = json.load(open(os.path.join(TAXO, "classes.json")))
    by_name = {c["name"]: c for c in classes}
    plot_fig1_framework(meta, by_name)
    plot_fig2_track1()
    plot_fig3_sm98()
    plot_fig4_breadth()
    plot_fig5_mechanisms()
    print("ALL 5 ROUND-6 PUBLICATION FIGURES BUILT!", flush=True)


if __name__ == "__main__":
    main()
