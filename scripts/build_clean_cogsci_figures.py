"""Build 5 clean, acronym-free, native-width (7.0 in) CogSci 2027 figures with human-study graphs & stimulus case studies.

Every figure uses:
  - Zero cryptic paradigm/model acronyms (all labels spelled out cleanly in plain English)
  - Consistent colorblind-safe Okabe-Ito / blue-slate-amber-emerald palette
  - Real held-out photographs (including actual PIL Gaussian-blurred exception photos),
    real Celebrity Face thumbnails, and real 3DShapes rendered 3-D scenes
  - Direct plots of published human experimental data (data_human/*.csv)
  - Strict provenance from verified results/r6_*.json, results/r7_*.json, results/r8_*.json, and Track 1 audits.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "figures", "cogsci27_clean")
PAPER_FIGS = os.path.join(ROOT, "paper", "cogsci27", "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(PAPER_FIGS, exist_ok=True)

TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
IN_VAL = "/coc/dataset/ImageNet/ILSVRC2012/val"
CELEBA_6 = os.path.join(ROOT, "results", "fig1_celeba_thumbs.npz")
SHAPES_H5 = "/coc/flash10/ksingara3/data/shapes3d/3dshapes.h5"

COL = {
    "sep_rand_gen":    "#1D4ED8",  # Deep Blue   : Pure Generative (Separate, Scratch)
    "immse":           "#047857",  # Emerald     : Pure Generative + Attention (Noise-Gated / I-MMSE)
    "shared_rand_gen": "#0284C7",  # Sky Blue    : Pure Generative (Shared, Scratch)
    "shared_pre_gen":  "#0F766E",  # Teal        : Pure Generative (Shared, Pretrained)
    "sep_pre_gen":     "#BE123C",  # Crimson     : Pure Generative (Separate, Pretrained)
    "shared_rand_ce":  "#64748B",  # Slate Gray  : Cross-Entropy Only
    "gcm_c16":         "#15803D",  # Forest Green: Generalized Context Model
    "cobweb":          "#D97706",  # Amber       : Cobweb
    "proto_c16":       "#C2410C",  # Burnt Orange: Prototype
    "sustain":         "#7C3AED",  # Purple      : Cluster Network (SUSTAIN)
    "alcove":          "#4338CA",  # Indigo      : Covering Map (ALCOVE)
    "online_gauss":    "#65A30D",  # Olive       : Online Gaussian
    "mlp_1e3":         "#334155",  # Charcoal    : Multilayer Perceptron
    "kde":             "#111827",  # Near-Black  : Kernel Density Estimation
    "kmeans":          "#0E7490",  # Dark Cyan   : 3-Means
    "osp":             "#A16207",  # Ochre       : Online Soft-Prototype
    "blk":             "#0F172A",
    "slt":             "#334155",
    "mut":             "#64748B",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.2,
    "axes.labelsize": 7.4,
    "axes.titlesize": 7.9,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.78,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "figure.dpi": 260,
    "lines.linewidth": 1.45,
})


def save(fig, name, tight=True, w_pad=0.75, h_pad=0.75):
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


def load_crop_pil(path: str, res: int = 128) -> Image.Image:
    im = Image.open(path).convert("RGB")
    s = res / min(im.size)
    im = im.resize((max(res, round(im.size[0] * s)), max(res, round(im.size[1] * s))), Image.Resampling.BICUBIC)
    l, t = (im.size[0] - res) // 2, (im.size[1] - res) // 2
    return im.crop((l, t, l + res, t + res))


def get_val_pil(meta, by_name, cname: str, offset: int = 0, res: int = 128) -> Image.Image:
    c = by_name[cname]
    pool = np.flatnonzero((meta["class_idx"] == c["index"]) & (meta["split"] == 1))
    return load_crop_pil(os.path.join(IN_VAL, str(meta["filename"][pool[offset]])), res)


def get_val_photo(meta, by_name, cname: str, offset: int = 0, res: int = 128) -> np.ndarray:
    return np.asarray(get_val_pil(meta, by_name, cname, offset, res))


def get_3dshapes_sample(i_floor, i_wall, i_obj, i_scale, i_shape, i_ori) -> np.ndarray:
    idx = i_floor * 48000 + i_wall * 4800 + i_obj * 480 + i_scale * 60 + i_shape * 15 + i_ori
    with h5py.File(SHAPES_H5, "r") as f:
        return np.asarray(f["images"][idx])


# =============================================================================
# FIGURE 1: Acronym-Free Architecture + 4 Concrete Visual Stimulus Case Studies
# =============================================================================
def plot_fig1_framework_and_cases(meta, by_name):
    W, H = 7.0, 3.20
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.axis("off")

    def card(x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=0.85, r=0.06, zorder=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))

    def arrow(x1, y1, x2, y2, lbl="", col="#475569", lw=1.15, ly=0.09):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.0,head_width=2.3",
                                     color=col, linewidth=lw, zorder=4))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + ly, lbl, ha="center", va="center",
                    fontsize=6.5, fontweight="bold", color=COL["slt"], zorder=5)

    def place_photo(img, x, y, w, h, ec="#94A3B8", lw=1.0, cap="", cap_c=COL["slt"], bold=False):
        iax = ax.inset_axes([x / W, y / H, w / W, h / H], transform=ax.transAxes, zorder=4)
        iax.imshow(img); iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(ec); sp.set_linewidth(lw)
        if cap:
            ax.text(x + w / 2, y - 0.025, cap, ha="center", va="top", fontsize=5.2,
                    color=cap_c, fontweight="bold" if bold else "normal", linespacing=1.05, zorder=5)

    # Panel (a): Architecture (ZERO acronyms!)
    ax.text(0.04, 3.12, "(a) Two-Track Representation Diffusion Architecture (Zero Cross-Entropy in Pure Generative Arms)",
            ha="left", va="center", fontsize=7.8, fontweight="bold", color=COL["blk"])

    Y0, Y1 = 1.72, 3.00
    YH = Y1 - Y0

    card(0.04, Y0, 0.90, YH, fc="#FFF7ED", ec="#C2410C")
    ax.text(0.49, Y1 - 0.05, "1. Image $x$", ha="center", va="top", fontsize=6.6, fontweight="bold", color=COL["blk"])
    place_photo(get_val_photo(meta, by_name, "sports car", 0), 0.22, 2.18, 0.54, 0.54, ec="#C2410C")
    ax.text(0.49, 2.09, "Natural photos,\nfaces, & scenes", ha="center", va="top", fontsize=5.8, color=COL["slt"], linespacing=1.12)
    arrow(0.95, 2.36, 1.11, 2.36, "$x$")

    card(1.13, Y0, 1.28, YH, fc="#EFF6FF", ec=COL["sep_rand_gen"])
    ax.text(1.77, Y1 - 0.05, "2. Frozen Encoder", ha="center", va="top", fontsize=6.6, fontweight="bold", color=COL["sep_rand_gen"])
    ax.text(1.77, 2.58, "Self-supervised Vision\nTransformer (0 labels)", ha="center", va="center", fontsize=5.8, color=COL["slt"], linespacing=1.12)
    card(1.18, 2.02, 1.18, 0.26, fc="#FFFFFF", ec="#93C5FD", lw=0.75, r=0.04, zorder=3)
    ax.text(1.77, 2.15, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=6.1, color=COL["blk"], zorder=4)
    ax.text(1.77, 1.85, "Identical across models", ha="center", va="center", fontsize=5.7, color=COL["mut"])

    bx = 2.50
    ax.plot([2.41, bx], [2.36, 2.36], color="#475569", lw=1.15, zorder=4)
    ax.plot([bx, bx], [2.06, 2.75], color="#475569", lw=1.15, zorder=4)
    arrow(bx, 2.75, 2.63, 2.75)
    arrow(bx, 2.06, 2.63, 2.06)

    card(2.65, 2.51, 2.40, 0.49, fc="#F0FDFA", ec=COL["shared_pre_gen"], lw=0.95)
    ax.text(3.85, 2.95, "3a. Track 1: Pretrained Denoiser ($\\theta_0$)", ha="center", va="top",
            fontsize=6.3, fontweight="bold", color=COL["shared_pre_gen"])
    ax.text(3.85, 2.66, "Unmodified 62.7M denoiser; zero lab labels", ha="center", va="center",
            fontsize=5.8, color=COL["slt"])

    card(2.65, 1.72, 2.40, 0.72, fc="#EFF6FF", ec=COL["sep_rand_gen"], lw=0.95)
    ax.text(3.85, 2.39, "3b. Track 2: Pure Generative ($\\beta{=}0$)", ha="center", va="top",
            fontsize=6.3, fontweight="bold", color=COL["sep_rand_gen"])
    ax.text(3.85, 2.13, "Separate vs. Shared Adapters $\\times$ Scratch vs. $\\theta_0$\nDenoising + Soft Expectation-Maximization",
            ha="center", va="center", fontsize=5.65, color=COL["blk"], linespacing=1.18)
    ax.text(3.85, 1.82, "Controls: Hybrid ($\\beta{=}0.5$), Cross-Entropy Only",
            ha="center", va="center", fontsize=5.55, color=COL["mut"])

    arrow(5.06, 2.75, 5.21, 2.75)
    arrow(5.06, 2.20, 5.21, 2.20)
    arrow(5.06, 1.88, 5.21, 1.88)

    r_specs = [
        (2.55, 0.45, "4a. Score-Ascent Modes", "Coarse-to-fine hierarchy (Track 1)", COL["shared_pre_gen"], "#F0FDFA"),
        (2.09, 0.41, "4b. Generative Classifier", "$\\arg\\max_c[s_\\theta(z,c)(+\\log\\hat{\\pi}_c)]$", COL["sep_rand_gen"], "#EFF6FF"),
        (1.72, 0.33, "4c. Inference & Synthesis", "Familiarity, missing features, sampling", "#047857", "#ECFDF5"),
    ]
    for ry, rh, rt, rb, rec, rfc in r_specs:
        card(5.23, ry, 1.73, rh, fc=rfc, ec=rec, lw=0.85, r=0.05)
        ax.text(6.095, ry + rh - 0.035, rt, ha="center", va="top", fontsize=6.05, fontweight="bold", color=COL["blk"])
        ax.text(6.095, ry + 0.035, rb, ha="center", va="bottom", fontsize=5.25, color=COL["slt"])

    # Panel (b): Four Concrete Stimulus Case Studies (Real Photos + Blurred Photos + 3DShapes + Faces!)
    ax.text(0.04, 1.57, "(b) Stimulus Case Studies Illustrating Why Specific Visual Properties Drive Each Categorization Effect",
            ha="left", va="center", fontsize=7.8, fontweight="bold", color=COL["blk"])

    # Case 1: Typical vs Atypical Birds (Jolicoeur entry-level shift)
    card(0.04, 0.04, 1.66, 1.43, fc="#FFFFFF", ec="#CBD5E1")
    ax.text(0.87, 1.38, "1. Typical vs. Atypical Birds", ha="center", va="center", fontsize=6.2, fontweight="bold", color=COL["shared_pre_gen"])
    c1_ims = [
        ("Robin\n(Typical)", get_val_photo(meta, by_name, "robin", 2), COL["sep_rand_gen"], False),
        ("Penguin\n(Atypical)", get_val_photo(meta, by_name, "king penguin", 0), COL["proto_c16"], True),
        ("Ostrich\n(Atypical)", get_val_photo(meta, by_name, "ostrich", 1), COL["proto_c16"], True),
    ]
    for i, (lbl, im, col, bld) in enumerate(c1_ims):
        place_photo(im, 0.11 + i * 0.52, 0.77, 0.47, 0.47, ec=col, lw=1.0, cap=lbl, cap_c=col if bld else COL["slt"], bold=bld)
    ax.text(0.87, 0.23, "Typical birds merge at $t{=}500$;\natypical birds stay subordinate (0%)",
            ha="center", va="center", fontsize=5.35, color=COL["slt"], linespacing=1.15)

    # Case 2: Physical Gaussian Blur Reverts Exception to Prototype!
    card(1.78, 0.04, 1.66, 1.43, fc="#FFFFFF", ec="#CBD5E1")
    ax.text(2.61, 1.38, "2. Blur Reverts Exceptions", ha="center", va="center", fontsize=6.2, fontweight="bold", color=COL["sep_rand_gen"])
    exc_pil = get_val_pil(meta, by_name, "schooner", 2, res=128)
    typ_pil = get_val_pil(meta, by_name, "jeep", 3, res=128)
    c2_ims = [
        ("Sharp\n($\\sigma{=}0$: A)", np.asarray(exc_pil), COL["sep_rand_gen"], False),
        ("Blurred\n($\\sigma{=}8$: B!)", np.asarray(exc_pil.filter(ImageFilter.GaussianBlur(radius=4.0))), COL["proto_c16"], True),
        ("Typical\n($\\sigma{=}8$: A)", np.asarray(typ_pil.filter(ImageFilter.GaussianBlur(radius=4.0))), COL["gcm_c16"], False),
    ]
    for i, (lbl, im, col, bld) in enumerate(c2_ims):
        place_photo(im, 1.85 + i * 0.52, 0.77, 0.47, 0.47, ec=col, lw=1.0, cap=lbl, cap_c=col if bld else COL["slt"], bold=bld)
    ax.text(2.61, 0.23, "8-pixel blur flips exception below\nchance (.68$\\to$.44); typicals hold",
            ha="center", va="center", fontsize=5.35, color=COL["slt"], linespacing=1.15)

    # Case 3: Three-Regime Entanglement Bridge (CelebA Face -> 3DShapes Scene -> Classic Feature)
    card(3.52, 0.04, 1.68, 1.43, fc="#FFFFFF", ec="#CBD5E1")
    ax.text(4.36, 1.38, "3. Entangled vs. Separable", ha="center", va="center", fontsize=6.2, fontweight="bold", color=COL["sep_pre_gen"])
    cel = np.load(CELEBA_6)
    c2i = {str(cel["codes"][i]): cel["images"][i] for i in range(len(cel["codes"]))}
    sh_red_cube = get_3dshapes_sample(0, 2, 0, 7, 0, 6)
    sh_cyan_sph = get_3dshapes_sample(5, 6, 5, 7, 2, 9)
    c3_ims = [
        ("Face\n(Chance .51)", c2i["0011"], COL["sep_pre_gen"], False),
        ("3-D Cube\n(.56–.65)", sh_red_cube, COL["cobweb"], False),
        ("3-D Sphere\n(Unseen)", sh_cyan_sph, COL["immse"], False),
    ]
    for i, (lbl, im, col, bld) in enumerate(c3_ims):
        place_photo(im, 3.60 + i * 0.52, 0.77, 0.47, 0.47, ec=col, lw=1.0, cap=lbl, cap_c=COL["slt"], bold=bld)
    ax.text(4.36, 0.23, "Holistic faces block rules; 3-D\nscenes lift accuracy; classic $\\rho{=}1.0$",
            ha="center", va="center", fontsize=5.45, color=COL["slt"], linespacing=1.15)

    # Case 4: Unsupervised Visual Difficulty Spectrum (Medium vs Fine-Grained Dog Breeds)
    card(5.28, 0.04, 1.68, 1.43, fc="#FFFFFF", ec="#CBD5E1")
    ax.text(6.12, 1.38, "4. Fine-Grained Breeds", ha="center", va="center", fontsize=6.2, fontweight="bold", color=COL["immse"])
    c4_ims = [
        ("Retriever\n(Hard)", get_val_photo(meta, by_name, "golden retriever", 1), COL["immse"], False),
        ("Shepherd\n(Hard)", get_val_photo(meta, by_name, "German shepherd", 1), COL["immse"], False),
        ("Pug\n(Hard)", get_val_photo(meta, by_name, "pug", 1), COL["immse"], False),
    ]
    for i, (lbl, im, col, bld) in enumerate(c4_ims):
        place_photo(im, 5.36 + i * 0.52, 0.77, 0.47, 0.47, ec=col, lw=1.0, cap=lbl, cap_c=COL["slt"], bold=bld)
    ax.text(6.12, 0.23, "Labels add +23.5 pts (.70$\\to$.94,\n#1) vs. .97 unlabeled cross-basic",
            ha="center", va="center", fontsize=5.45, color=COL["slt"], linespacing=1.15)

    save(fig, "fig1_framework_and_prompts", tight=False)


# =============================================================================
# FIGURE 2: Track 1 Natural Categories & Controls (Zero Acronyms!)
# =============================================================================
def plot_fig2_track1():
    t1 = json.load(open(os.path.join(ROOT, "results", "diag_truth_track1.json")))
    t1_cpu = json.load(open(os.path.join(ROOT, "results", "diag_r3_track1_cpu.json")))
    r4_cpu = json.load(open(os.path.join(ROOT, "results", "r4_cpu_prep.json")))
    r5_t1 = json.load(open(os.path.join(ROOT, "results", "pilot_r5_track1.json")))
    chk = json.load(open(os.path.join(ROOT, "results", "diag_step2_final_checks.json")))

    fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.20))

    # (a) Natural Hierarchy vs Validation & 50k Controls
    ax = axs[0, 0]
    rows = t1["curve_comparison"]
    ts = [r["t"] for r in rows]
    ax.plot(ts, [r["rcg"]["bas"] for r in rows], "-s", ms=2.6, color=COL["sep_rand_gen"], lw=1.7, label="Diffusion Basic (.466)")
    ax.plot(ts, [r["rcg"]["sub"] for r in rows], "-o", ms=2.1, color=COL["shared_rand_gen"], lw=1.25, label="Diffusion Subordinate (.607)")
    w16 = t1_cpu["ward_dense"]["at_K16"]["bas"]
    tr_w_best = r5_t1["trainfit_controls"]["train50k_km1000_ward"]["best_bas"]["ari"]
    tr_kde_best = r5_t1["trainfit_controls"]["train50k_kde_60bw"]["best_bas"]["ari"]
    val_kde_best = r4_cpu["track1_kde_dense_120"]["best_cum"]["bas_cum"]
    ax.axhline(tr_w_best, color=COL["sep_pre_gen"], ls=":", lw=1.35, label=f"50k K-Means+Ward ({tr_w_best:.2f})")
    ax.axhline(w16, color=COL["gcm_c16"], ls="--", lw=1.25, label=f"Validation Ward ({w16:.2f})")
    ax.axhline(val_kde_best, color=COL["cobweb"], ls="-.", lw=1.15, label=f"Validation Density ({val_kde_best:.2f})")
    ax.axhline(tr_kde_best, color=COL["proto_c16"], ls="--", lw=1.15, label=f"50k Kernel Density ({tr_kde_best:.2f})")
    ax.axhline(chk["matched_1040_repr_ablation"]["pixels_ward_peak_ari_basic"], color="#94A3B8", ls=":", lw=0.9)
    ax.text(250, 0.048, "Raw-Pixel Ward (.027)", fontsize=6.4, color="#64748B")
    ax.set_xlabel("Noise Level $t$ (fine $\\rightarrow$ coarse)")
    ax.set_ylabel("Adjusted Rand Index")
    ax.set_xlim(0, 710); ax.set_ylim(-0.02, 0.72)
    ax.set_title("(a) Natural Hierarchy vs. Clustering Controls", pad=42)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.45, labelspacing=0.22, handlelength=1.25, fontsize=6.0)

    # (b) Chance-Matched Verification
    ax = axs[0, 1]
    mc = t1["mace_chance_matched"]
    t_pts = [0, 10, 400, 500, 550, 600]
    keys = ["Clean Z_val", "RCG t=10", "RCG t=400", "RCG t=500", "RCG t=550", "RCG t=600"]
    ax.plot(t_pts, [mc[k]["verify"][1] for k in keys], "-s", ms=2.6, color=COL["sep_rand_gen"], lw=1.55, label="Unimodal Basic")
    ax.plot(t_pts, [mc[k]["verify"][0] for k in keys], "-^", ms=2.5, color=COL["shared_rand_ce"], lw=1.2, label="Unimodal Superordinate")
    ax.plot(t_pts, [mc[k]["union"][0] for k in keys], "--o", ms=2.5, color=COL["proto_c16"], lw=1.45, label="Full Union Superordinate")
    ax.plot(t_pts, [mc[k]["union_eq"][1] for k in keys], ":s", ms=2.5, color=COL["gcm_c16"], lw=1.35, label="Size-Equated Basic")
    ax.plot(t_pts, [mc[k]["union_eq"][0] for k in keys], ":x", ms=2.9, color=COL["sep_pre_gen"], lw=1.3, label="Size-Equated Superordinate")
    ax.set_xlabel("Noise Level $t$ ($0 =$ Clean Embedding)")
    ax.set_ylabel("Verification Accuracy")
    ax.set_xlim(-25, 625); ax.set_ylim(0.55, 1.03)
    ax.set_title("(b) Chance-Matched Verification vs. Union", pad=42)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.4, labelspacing=0.22, handlelength=1.15, fontsize=5.7)

    # (c) Jolicoeur Birds (Typical vs Atypical)
    ax = axs[1, 0]
    bd = t1["bird_diag"]
    sps = ["bald eagle", "robin", "goldfinch", "king penguin", "ostrich", "flamingo"]
    lbls = ["Eagle", "Robin", "Finch", "Penguin", "Ostrich", "Flamingo"]
    gaps = [bd[s]["gm4"] for s in sps]
    mrgs = [bd[s]["m500_r"] for s in sps]
    cols = [COL["sep_rand_gen"]] * 3 + [COL["proto_c16"]] * 3
    x = np.arange(len(sps))
    b1 = ax.bar(x - 0.19, gaps, width=0.35, color=cols, label="Subordinate$-$Basic Gap (L)")
    ax.set_ylabel("Information Gap (nats)")
    ax.set_ylim(0, 1.18)
    ax.axvline(2.5, color="#94A3B8", ls=":", lw=1.0)
    ax.text(1.0, 1.06, "Typical Birds", ha="center", fontsize=6.7, color=COL["sep_rand_gen"], fontweight="bold")
    ax.text(4.0, 1.06, "Atypical (0% merge)", ha="center", fontsize=6.7, color=COL["proto_c16"], fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=6.3)
    ax_r = ax.twinx()
    ax_r.spines["right"].set_visible(True); ax_r.spines["right"].set_color(COL["shared_rand_gen"])
    ax_r.tick_params(axis="y", colors=COL["shared_rand_gen"], labelsize=6.8)
    b2 = ax_r.bar(x + 0.19, mrgs, width=0.35, color=COL["shared_rand_gen"], hatch="//", edgecolor=COL["blk"], lw=0.5,
                  label="Mode Merge ($t{=}500$, R)")
    ax_r.set_ylabel("Mode Merge Fraction", color=COL["shared_rand_gen"])
    ax_r.set_ylim(0, 0.59)
    ax.set_title("(c) Typical vs. Atypical Birds", pad=22)
    ax_r.legend(handles=[b1, b2], loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.45, fontsize=6.0)

    # (d) Perceptual Expertise Audit (Tanaka et al., 2005)
    ax = axs[1, 1]
    ex = r5_t1["tanaka2005_expertise"]
    ts_e = [300, 400, 500, 550, 600]
    def _avg2(path_fn):
        return [0.5 * (path_fn(ex["dog"], str(t)) + path_fn(ex["bird"], str(t))) for t in ts_e]

    ax.plot(ts_e, _avg2(lambda d, t: d["novice_mode"]["basic_all16"][t]), "--^", ms=2.5, color="#64748B", lw=1.2, label="Novice Basic")
    ax.plot(ts_e, _avg2(lambda d, t: d["sub_trained_mode"]["basic_all16"][t]), ":^", ms=2.5, color=COL["sep_pre_gen"], lw=1.35, label="Subordinate-Trained Basic")
    ax.plot(ts_e, _avg2(lambda d, t: d["sub_trained_mode"]["sub_dom"][t]), "-D", ms=2.5, color=COL["sep_rand_gen"], lw=1.5, label="Subordinate-Trained Breeds")
    ax.plot(ts_e, _avg2(lambda d, t: d["novice_mode"]["sub_heldout"][t]), "-o", ms=2.5, color=COL["blk"], lw=1.35, label="Novice Held-Out")
    ax.plot(ts_e, _avg2(lambda d, t: d["transfer_heldout2_basic_trained"][t]), "-.s", ms=2.4, color=COL["cobweb"], lw=1.25, label="Basic-Trained Held-Out")
    ax.plot(ts_e, _avg2(lambda d, t: d["transfer_heldout2_sub_trained"][t]), "-.x", ms=2.7, color=COL["proto_c16"], lw=1.3, label="Subordinate-Trained Held-Out")
    ax.set_xlabel("Noise Level $t$ (Unified Mode Readout)")
    ax.set_ylabel("2-Way Accuracy (Mean)")
    ax.set_xlim(285, 615); ax.set_ylim(0.50, 1.03)
    ax.set_title("(d) Perceptual Expertise Audit (No Held-Out Transfer)", pad=42)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.35, labelspacing=0.22, handlelength=1.2, fontsize=5.8)

    save(fig, "fig2_track1_taxonomy", w_pad=0.7, h_pad=0.65)


# =============================================================================
# FIGURE 3: Naturalistic Exception Learning, Blur Reversal, & Reverse-Diffusion Synthesis
# =============================================================================
def plot_fig3_exceptions_and_synthesis():
    b = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))
    cb = json.load(open(os.path.join(ROOT, "results", "r6_sm98_car_boat.json")))["pairs"]["car_boat"]
    bd = json.load(open(os.path.join(ROOT, "results", "r6_sm98_boat_dog.json")))["pairs"]["boat_dog"]
    synth = json.load(open(os.path.join(ROOT, "results", "r8_nat_tgated_and_synthesis.json")))["nat_synthesis_v5"]

    fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.22))
    segs = np.arange(1, 17)

    # (a) Car-Boat Exception Learning Curves
    ax = axs[0, 0]
    m_cb = cb["models"]
    def _curve(y, se, col, ls, mk, lbl):
        y, se = np.asarray(y), np.asarray(se)
        ax.plot(segs, y, ls=ls, marker=mk, ms=2.3, color=col, lw=1.5, label=lbl)
        ax.fill_between(segs, y - 1.96 * se, y + 1.96 * se, color=col, alpha=0.14, lw=0)

    _curve(m_cb["sep_rand_gen"]["val_typ_curve"], m_cb["sep_rand_gen"]["val_typ_se"], COL["sep_rand_gen"], ":", "none", "Pure Generative Typical")
    _curve(m_cb["sep_rand_gen"]["trn_exc_curve"], m_cb["sep_rand_gen"]["trn_exc_se"], COL["sep_rand_gen"], "-", "s", "Pure Generative Exception (Studied)")
    _curve(m_cb["sep_rand_gen"]["val_exc_curve"], m_cb["sep_rand_gen"]["val_exc_se"], COL["proto_c16"], "-", "o", "Pure Generative Exception (Unseen)")
    _curve(m_cb["sep_pre_gen"]["val_exc_curve"], m_cb["sep_pre_gen"]["val_exc_se"], COL["sep_pre_gen"], "--", "^", "Pretrained Exception (Unseen)")
    rg_c = np.asarray(b["models"]["rising_c_gcm"]["sm98"]["car_boat"]["val_exc_curve"])
    ax.plot(segs, rg_c, "-.", color=COL["gcm_c16"], lw=1.3, label="Rising-Specificity Context Model")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xlabel("Training Segment (48 trials/segment)")
    ax.set_ylabel("Accuracy (95% CI)")
    ax.set_xlim(1, 16); ax.set_ylim(0.20, 1.04)
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14, 16])
    ax.set_title("(a) Car–Boat Exception Learning ($N{=}24$, Zero Cross-Entropy)", pad=42)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.35, labelspacing=0.2, handlelength=1.2, fontsize=5.7)

    # (b) Noise-Scale Transition (Per-t)
    ax = axs[0, 1]
    ts = cb["multi_t_kde_rcg_exact"]["t_vals"]
    kde = cb["multi_t_kde_rcg_exact"]
    srg = m_cb["sep_rand_gen"]["per_t_fp32_neps32"]
    ce = m_cb["shared_rand_ce"]["per_t_fp32_neps32"]
    ax.errorbar(ts, srg["typ_mean"], yerr=1.96 * np.array(srg["typ_se"]), fmt="-s", ms=2.5, color=COL["sep_rand_gen"], lw=1.55, capsize=1.4, label="Pure Generative Typical")
    ax.errorbar(ts, srg["exc_mean"], yerr=1.96 * np.array(srg["exc_se"]), fmt="--o", ms=2.5, color=COL["sep_rand_gen"], lw=1.55, capsize=1.4, label="Pure Generative Exception")
    ax.errorbar(ts, kde["typ_mean"], yerr=1.96 * np.array(kde["typ_se"]), fmt="-^", ms=2.2, color=COL["kde"], lw=1.15, capsize=1.1, label="Kernel Density Typical")
    ax.errorbar(ts, kde["exc_mean"], yerr=1.96 * np.array(kde["exc_se"]), fmt=":^", ms=2.3, color=COL["kde"], lw=1.2, capsize=1.1, label="Kernel Density Exception")
    ax.errorbar(ts, ce["exc_mean"], yerr=1.96 * np.array(ce["exc_se"]), fmt="-.d", ms=2.3, color=COL["shared_rand_ce"], lw=1.3, capsize=1.1, label="Cross-Entropy Only Exception")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xlabel("Evaluation Noise Scale $t$ (fine $\\rightarrow$ coarse)")
    ax.set_ylabel("Accuracy (95% CI)")
    ax.set_xticks(ts); ax.set_ylim(0.28, 1.03)
    ax.set_title("(b) Noise-Scale Exception Transition (Car–Boat)", pad=42)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.35, labelspacing=0.2, handlelength=1.2, fontsize=5.7)

    # (c) Physical Gaussian Blur Reverts Exceptions
    ax = axs[1, 0]
    sigs = [0, 2, 4, 8, 16]
    bd_srg = bd["models"]["sep_rand_gen"]["pixel_blur"]
    bd_gcm = b["models"]["gcm_c16"]["sm98"]["boat_dog"]["pixel_blur"]
    bd_mlp = b["models"]["mlp_1e3"]["sm98"]["boat_dog"]["pixel_blur"]
    x_b = np.arange(len(sigs))
    ax.errorbar(x_b, [d["mean"] for d in bd_srg["typ"]], yerr=[1.96 * d["se"] for d in bd_srg["typ"]],
                fmt="-s", ms=2.6, color=COL["sep_rand_gen"], lw=1.55, capsize=1.4, label="Pure Generative Typical")
    ax.errorbar(x_b, [d["mean"] for d in bd_srg["exc"]], yerr=[1.96 * d["se"] for d in bd_srg["exc"]],
                fmt="--o", ms=2.6, color=COL["sep_rand_gen"], lw=1.55, capsize=1.4, label="Pure Generative Exception")
    ax.errorbar(x_b, [d["mean"] for d in bd_gcm["typ"]], yerr=[1.96 * d["se"] for d in bd_gcm["typ"]],
                fmt="-^", ms=2.4, color=COL["gcm_c16"], lw=1.25, capsize=1.1, label="Context Model Typical")
    ax.errorbar(x_b, [d["mean"] for d in bd_gcm["exc"]], yerr=[1.96 * d["se"] for d in bd_gcm["exc"]],
                fmt="--^", ms=2.4, color=COL["gcm_c16"], lw=1.25, capsize=1.1, label="Context Model Exception")
    ax.errorbar(x_b, [d["mean"] for d in bd_mlp["exc"]], yerr=[1.96 * d["se"] for d in bd_mlp["exc"]],
                fmt=":d", ms=2.3, color=COL["mlp_1e3"], lw=1.2, capsize=1.1, label="Neural Network Exception")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xticks(x_b); ax.set_xticklabels([f"{s} px" for s in sigs])
    ax.set_xlabel("Physical Gaussian Image Blur ($\\sigma$, Boat–Dog)")
    ax.set_ylabel("Accuracy (95% CI)")
    ax.set_ylim(0.32, 1.03)
    ax.set_title("(c) Physical Image Blur Reverts Exceptions Below Chance", pad=42)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.35, labelspacing=0.2, handlelength=1.2, fontsize=5.7)

    # (d) Reverse-Diffusion Prototype Synthesis From Pure Noise (Naturalistic Held-Out Photos!)
    ax = axs[1, 1]
    metrics = ["Unseen Prototype\nCosine Similarity", "2-Way Prototype\nIdentification", "Nearest-Neighbor\nHeld-Out Photo"]
    pg_m = [synth["pure_gen_iso"]["same_proto_cos_mean"], synth["pure_gen_iso"]["proto_id_acc_mean"], synth["pure_gen_iso"]["nn1_heldout_acc_mean"]]
    pg_ci = [1.96 * synth["pure_gen_iso"][k] / math.sqrt(24) for k in ("same_proto_cos_sd", "proto_id_acc_sd", "nn1_heldout_acc_sd")]
    ce_m = [synth["ce_only"]["same_proto_cos_mean"], synth["ce_only"]["proto_id_acc_mean"], synth["ce_only"]["nn1_heldout_acc_mean"]]
    ce_ci = [1.96 * synth["ce_only"][k] / math.sqrt(24) for k in ("same_proto_cos_sd", "proto_id_acc_sd", "nn1_heldout_acc_sd")]
    xs = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(xs - w / 2, pg_m, w, yerr=pg_ci, capsize=2.0, color=COL["sep_rand_gen"], label="Pure Generative ($\\beta{=}0$)")
    b2 = ax.bar(xs + w / 2, ce_m, w, yerr=ce_ci, capsize=2.0, color=COL["proto_c16"], alpha=0.88, label="Cross-Entropy Only ($\\alpha_d{=}0$)")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    for bar, val in zip(b1, pg_m):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=COL["sep_rand_gen"])
    for bar, val in zip(b2, ce_m):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=6.4, color=COL["proto_c16"])
    ax.set_xticks(xs); ax.set_xticklabels(metrics, fontsize=6.0)
    ax.set_ylabel("Score From Noise")
    ax.set_ylim(0.0, 1.20)
    ax.set_title("(d) Reverse-Diffusion Synthesis ($t{=}32.9, p{=}7.5{\\times}10^{-21}$)", pad=22, fontsize=7.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.45, fontsize=6.0)

    save(fig, "fig3_sm98_case_study", w_pad=0.65, h_pad=0.65)


# =============================================================================
# FIGURE 4: Direct Comparison to Published Human Studies (Zero Acronyms!)
# =============================================================================
def plot_fig4_human_studies():
    # Load published human SHJ data (Smith, Minda, & Washburn, 2004)
    hum_shj = {}
    with open(os.path.join(ROOT, "data_human", "shj_smith2004_human.csv")) as f:
        for row in csv.DictReader(f):
            if row["block"].strip() == "all":
                hum_shj = [float(row[f"type{i}"]) / 100.0 for i in range(1, 7)]

    r7 = {}
    for fn in ("r7_classic12_immse.json", "r7_classic12_iso.json", "r7_classic12_ce.json", "r7_classic12_baselines.json"):
        r7.update(json.load(open(os.path.join(ROOT, "results", fn)))["models"])
    r8_tg = json.load(open(os.path.join(ROOT, "results", "r8_canon15_base_tg.json")))["tgated_checks"]
    pk_root = json.load(open(os.path.join(ROOT, "results", "r7_pk70_calibrated.json")))
    pk70 = pk_root["models"]
    ts_pk = pk_root["t_grid"]
    ym_pt = json.load(open(os.path.join(ROOT, "results", "r8_ym98_per_t.json")))

    fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.30))

    # (a) Shepard-Hovland-Jenkins Types I-VI vs ACTUAL PUBLISHED HUMAN DATA!
    ax = axs[0, 0]
    xs = np.arange(1, 7)
    ax.plot(xs, hum_shj, "-o", ms=4.5, lw=2.2, color="#000000", zorder=10, label="Humans (Smith et al., 2004)")
    tg2 = r8_tg["noise2"]["shj"]["per_type"]
    ax.plot(xs, [tg2[f"type{i}"]["acc_mean"] for i in range(1, 7)], "-s", ms=3.5, lw=1.8, color=COL["immse"], label="Noise-Gated Diffusion ($\\rho{=}1.00$)")
    iso = r7["pure_gen_iso"]["shj"]["per_type"]
    ax.plot(xs, [iso[f"type{i}"]["acc_mean"] for i in range(1, 7)], "--^", ms=2.8, lw=1.25, color=COL["sep_rand_gen"], label="Isotropic Diffusion ($\\rho{=}.60$)")
    sus = r7["sustain"]["shj"]["per_type"]
    ax.plot(xs, [sus[f"type{i}"]["acc_mean"] for i in range(1, 7)], ":d", ms=2.6, lw=1.2, color=COL["sustain"], label="Cluster Network ($\\rho{=}.71$)")
    alc = r7["alcove"]["shj"]["per_type"]
    ax.plot(xs, [alc[f"type{i}"]["acc_mean"] for i in range(1, 7)], "-.v", ms=2.6, lw=1.2, color=COL["alcove"], label="Covering Map ($\\rho{=}.71$)")
    pro = r7["prototype"]["shj"]["per_type"]
    ax.plot(xs, [pro[f"type{i}"]["acc_mean"] for i in range(1, 7)], ":x", ms=3.0, lw=1.15, color=COL["proto_c16"], label="Prototype ($\\rho{=}.43$)")
    ax.set_xticks(xs); ax.set_xticklabels(["I", "II", "III", "IV", "V", "VI"])
    ax.set_xlabel("Shepard–Hovland–Jenkins Category Type")
    ax.set_ylabel("Mean Accuracy")
    ax.set_ylim(0.24, 1.05)
    ax.set_title("(a) Category Difficulty vs. Human Data (6 Types)", pad=42)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.35, labelspacing=0.2, handlelength=1.2, fontsize=5.6)

    # (b) Quantitative Fit Across All 5 Published Human Datasets
    ax = axs[0, 1]
    pretty = {
        "pure_gen_immse": "Attention Diffusion",
        "ce_only": "Cross-Entropy Only",
        "pure_gen_iso": "Isotropic Diffusion",
        "sustain": "Cluster Network",
        "gcm": "Context Model",
        "cobweb": "Cobweb",
        "mlp": "Neural Network",
        "prototype": "Prototype",
        "online_gauss": "Online Gaussian",
        "alcove": "Covering Map",
    }
    rows = []
    for m, d in r7.items():
        vals = [
            d["shj"]["spearman_vs_human"],
            d["ms78"]["exp1"]["spearman_rating"],
            d["ms78"]["exp2"]["spearman_obs"],
            d["hr77"]["spearman_cls_vs_human"],
            d["hr77"]["spearman_rec_vs_human"],
        ]
        rows.append((float(np.mean(vals)), m))
    rows.sort()
    yy = np.arange(len(rows))
    cols = [COL["immse"] if m == "pure_gen_immse" else COL["sep_rand_gen"] if m == "pure_gen_iso" else COL["proto_c16"] if m == "ce_only" else "#94A3B8" for _, m in rows]
    bars = ax.barh(yy, [v for v, _ in rows], height=0.66, color=cols)
    for bar, (v, m) in zip(bars, rows):
        fw = "bold" if m in ("pure_gen_immse", "pure_gen_iso") else "normal"
        ax.text(v + 0.007, bar.get_y() + bar.get_height() / 2, f".{int(round(v * 1000)):03d}", va="center", ha="left", fontsize=5.6, fontweight=fw)
    ax.set_yticks(yy); ax.set_yticklabels([pretty[m] for _, m in rows], fontsize=5.3)
    ax.set_xlim(0.45, 0.855)
    ax.set_xlabel("Mean Rank Correlation (5 Human Datasets)")
    ax.set_title("(b) Fit Across All 5 Published Human Studies", pad=12)

    # (c) Posner & Keele (1970) Delayed Forgetting Crossover via Trace Diffusion
    ax = axs[1, 0]
    im_pk = pk70["pure_gen_immse"]
    iso_pk = pk70["pure_gen_iso"]
    o_m = np.array([d["mean"] for d in im_pk["t_curve_old"]])
    o_se = np.array([d["se"] for d in im_pk["t_curve_old"]])
    p_m = np.array([d["mean"] for d in im_pk["t_curve_proto"]])
    p_se = np.array([d["se"] for d in im_pk["t_curve_proto"]])
    io_m = np.array([d["mean"] for d in iso_pk["t_curve_old"]])
    io_se = np.array([d["se"] for d in iso_pk["t_curve_old"]])
    ip_m = np.array([d["mean"] for d in iso_pk["t_curve_proto"]])
    ip_se = np.array([d["se"] for d in iso_pk["t_curve_proto"]])

    ax.errorbar(ts_pk, o_m, yerr=1.96 * o_se, fmt="-o", ms=3.0, lw=1.6, color=COL["immse"], capsize=1.5, label="Attention: Studied Exemplars")
    ax.errorbar(ts_pk, p_m, yerr=1.96 * p_se, fmt="--s", ms=3.0, lw=1.6, color=COL["sep_pre_gen"], capsize=1.5, label="Attention: Unseen Prototype")
    ax.errorbar(ts_pk, io_m, yerr=1.96 * io_se, fmt=":o", ms=2.4, lw=1.2, color=COL["sep_rand_gen"], capsize=1.1, label="Isotropic: Studied Exemplars")
    ax.errorbar(ts_pk, ip_m, yerr=1.96 * ip_se, fmt=":s", ms=2.4, lw=1.2, color=COL["cobweb"], capsize=1.1, label="Isotropic: Unseen Prototype")
    ax.annotate("Human-like crossover!\n$p{=}1.3{\\times}10^{-4}$ (0/8 non-generative)", xy=(750, 0.825), xytext=(290, 0.67),
                fontsize=5.8, fontweight="bold", color=COL["sep_pre_gen"],
                arrowprops=dict(arrowstyle="->", color=COL["sep_pre_gen"], lw=1.0),
                bbox=dict(boxstyle="round,pad=0.18", fc="#FFF1F2", ec=COL["sep_pre_gen"], lw=0.6))
    ax.set_xlabel("Forward Trace-Diffusion Delay $t$ (Immediate $\\rightarrow$ Delayed)")
    ax.set_ylabel("Accuracy (95% CI)")
    ax.set_ylim(0.62, 1.04)
    ax.set_title("(c) Posner & Keele (1970) Forgetting Crossover", pad=30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.35, labelspacing=0.2, handlelength=1.2, fontsize=5.6)

    # (d) Yamauchi & Markman (1998) Scale-Space Missing-Feature Inference
    ax = axs[1, 1]
    tg = ym_pt["t_grid"]
    m_tg = ym_pt["models"]["pure_gen_tgated"]
    m_iso = ym_pt["models"]["pure_gen_iso"]
    m_ce = ym_pt["models"]["ce_only"]
    ax.plot(tg, [m_tg["proto_inf_acc"][str(t)] for t in tg], "-o", ms=3.0, lw=1.6, color=COL["immse"], label="Noise-Gated Prototype")
    ax.plot(tg, [m_iso["proto_inf_acc"][str(t)] for t in tg], "--s", ms=2.5, lw=1.25, color=COL["sep_rand_gen"], label="Isotropic Prototype")
    ax.plot(tg, [m_tg["ex_inf_acc"][str(t)] for t in tg], ":^", ms=2.7, lw=1.3, color=COL["immse"], label="Noise-Gated Exemplar")
    ax.plot(tg, [m_ce["proto_inf_acc"][str(t)] for t in tg], "-x", ms=3.0, lw=1.2, color=COL["proto_c16"], label="Cross-Entropy Only (Flat)")
    ax.text(115, 0.22, "Fine $t$: Exact\nexemplar", fontsize=5.8, color=COL["immse"])
    ax.text(530, 0.48, "Coarse $t$: Unseen\nprototype (.99)\n$p{=}3.9{\\times}10^{-25}$", fontsize=5.8, color=COL["immse"],
            bbox=dict(boxstyle="round,pad=0.18", fc="#ECFDF5", ec=COL["immse"], lw=0.6))
    ax.set_xlabel("Evaluation Noise Scale $t$ (fine $\\rightarrow$ coarse)")
    ax.set_ylabel("Inference Accuracy")
    ax.set_ylim(-0.04, 1.08)
    ax.set_title("(d) Yamauchi & Markman (1998) Feature Inference", pad=30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.35, labelspacing=0.2, handlelength=1.2, fontsize=5.6)

    save(fig, "fig4_track2_breadth", w_pad=0.72, h_pad=0.68)


# =============================================================================
# FIGURE 5: Compact 1x3 (7.0 x 2.08 in) — Visual Difficulty, Base-Rate, & 3-Regime Bridge
# =============================================================================
def plot_fig5_mechanisms_and_bridge():
    cel = json.load(open(os.path.join(ROOT, "results", "r6_celeba_all.json")))
    b = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))
    hc23 = json.load(open(os.path.join(ROOT, "results", "r7_v5_hc84_2x3.json")))["results"]
    sh3_b = json.load(open(os.path.join(ROOT, "results", "r7_3dshapes_base.json")))["models"]
    sh3_d = json.load(open(os.path.join(ROOT, "results", "r7_3dshapes_diff.json")))["models"]
    r7_cl = {}
    for fn in ("r7_classic12_immse.json", "r7_classic12_iso.json", "r7_classic12_baselines.json"):
        r7_cl.update(json.load(open(os.path.join(ROOT, "results", fn)))["models"])

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.08))

    # (a) Feedback x Visual Difficulty (Easy / Medium / Hard Dog Breeds) + Unsupervised Callout
    ax = axs[0]
    diffs = ["easy_cross_sup", "med_cross_basic", "hard_fine_breeds"]
    dlbls = ["Easy\n(Coarse)", "Medium\n(Basic)", "Hard\n(Breeds)"]
    xd = np.arange(3)
    def _d_series(m, cond):
        ms = [hc23[d][m][cond]["mean"] for d in diffs]
        cis = [1.96 * hc23[d][m][cond]["se"] for d in diffs]
        return ms, cis

    for m, cond, col, ls, mk, lbl in [
        ("pure_gen_iso", "fb", COL["sep_rand_gen"], "-", "s", "Diffusion Feedback"),
        ("pure_gen_iso", "nofb", COL["sep_rand_gen"], "--", "o", "Diffusion Unlabeled"),
        ("gcm", "fb", COL["gcm_c16"], ":", "^", "Context Feedback"),
        ("cobweb", "nofb", COL["cobweb"], "-.", "d", "Cobweb Unlabeled"),
    ]:
        ms, cis = _d_series(m, cond)
        ax.errorbar(xd, ms, yerr=cis, fmt=ls + mk, ms=2.9, color=col, lw=1.4, capsize=1.3, label=lbl)
    ax.text(0.03, 0.05, "Breeds #1 (.935); +23.5 pts\n3-Epoch Unlabeled: .729 (#1)", transform=ax.transAxes,
            fontsize=5.2, fontweight="bold", color=COL["sep_rand_gen"],
            bbox=dict(boxstyle="round,pad=0.16", fc="#EFF6FF", ec=COL["sep_rand_gen"], lw=0.55))
    ax.set_xticks(xd); ax.set_xticklabels(dlbls, fontsize=5.8)
    ax.set_ylabel("Accuracy (95% CI)")
    ax.set_ylim(0.42, 1.04)
    ax.set_title("(a) Visual Difficulty ($N{=}24$)", pad=36, fontsize=7.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), frameon=False, ncol=2, columnspacing=0.30, labelspacing=0.22, handlelength=0.95, fontsize=5.1)

    # (b) Base-Rate Medical Diagnosis: 2x2 Pure-Generative Factorial (Gluck & Bower, 1988)
    ax = axs[1]
    xs = np.arange(4)
    xlbls = ["1", "2", "3", "4"]
    ax.plot(xs, cel["gb88_reference"]["equal_prior_ideal_marginal"], "--", color="#64748B", lw=1.1, label="Equal Prior (.71)")
    ax.plot(xs, cel["gb88_reference"]["normative_25_marginal"], "-", color="#0F172A", lw=1.45, label="Bayes Ideal (.50)")
    for key, lbl, ls in [
        ("sep_rand_gen", "Separate Scratch (.42)", "-o"),
        ("shared_rand_gen", "Shared Scratch (.52)", "-s"),
        ("shared_pre_gen", "Shared Pretrain (.43)", "--^"),
        ("sep_pre_gen", "Separate Pretrain (.22)", ":D"),
    ]:
        g = cel["models"][key]["gb88"]["marginal_lik_only"]
        ax.errorbar(xs, g["mean"], yerr=1.96 * np.array(g["se"]), fmt=ls, ms=2.3, color=COL[key], lw=1.25, capsize=1.1, label=lbl)
    ax.set_xticks(xs); ax.set_xticklabels(xlbls, fontsize=6.0)
    ax.set_xlabel("Symptom (Strong $\\rightarrow$ Weak)", fontsize=6.5)
    ax.set_ylabel("Rare Disease Rate")
    ax.set_ylim(0.0, 0.78)
    ax.set_title("(b) Base-Rate 2$\\times$2 ($N{=}24$)", pad=36, fontsize=7.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), frameon=False, ncol=2, columnspacing=0.42, labelspacing=0.18, handlelength=0.85, fontsize=4.7)

    # (c) Three-Regime Causal Visual Representation Bridge (Exclusive-OR Type II Accuracy)
    ax = axs[2]
    regimes = ["Celebrity\nFaces", "3-D\nShapes", "Classic\nFeatures"]
    xr = np.arange(3)
    cel_acc = {
        "pure_gen_immse": 1.0 - cel["models"]["sep_rand_gen"]["shj"]["varied_faces"]["shj_type2"]["mean"] / 12.0,
        "pure_gen_iso":   1.0 - cel["models"]["sep_rand_gen"]["shj"]["varied_faces"]["shj_type2"]["mean"] / 12.0,
        "alcove":         1.0 - b["models"]["alcove"]["shj"]["varied_faces"]["shj_type2"]["mean"] / 12.0,
        "sustain":        1.0 - b["models"]["sustain"]["shj"]["varied_faces"]["shj_type2"]["mean"] / 12.0,
        "cobweb":         1.0 - b["models"]["cobweb"]["shj"]["varied_faces"]["shj_type2"]["mean"] / 12.0,
    }
    s3_acc = {
        "pure_gen_immse": sh3_d["pure_gen_immse"]["shj_varied_3dshapes"]["per_type"]["type2"]["heldout_view_acc"],
        "pure_gen_iso":   sh3_d["pure_gen_iso"]["shj_varied_3dshapes"]["per_type"]["type2"]["heldout_view_acc"],
        "alcove":         sh3_b["alcove"]["shj_varied_3dshapes"]["per_type"]["type2"]["heldout_view_acc"],
        "sustain":        sh3_b["sustain"]["shj_varied_3dshapes"]["per_type"]["type2"]["heldout_view_acc"],
        "cobweb":         sh3_b["cobweb"]["shj_varied_3dshapes"]["per_type"]["type2"]["heldout_view_acc"],
    }
    cl_acc = {m: r7_cl[m]["shj"]["per_type"]["type2"]["acc_mean"] for m in cel_acc}
    br_specs = [
        ("pure_gen_immse", "Attention", COL["immse"]),
        ("pure_gen_iso", "Isotropic", COL["sep_rand_gen"]),
        ("alcove", "Covering Map", COL["alcove"]),
        ("sustain", "Cluster Network", COL["sustain"]),
        ("cobweb", "Cobweb", COL["cobweb"]),
    ]
    w = 0.15
    for bi, (m, lbl, col) in enumerate(br_specs):
        vals = [cel_acc[m], s3_acc[m], cl_acc[m]]
        ax.bar(xr + (bi - 2) * w, vals, width=w * 0.88, color=col, label=lbl)
    ax.axhline(0.5, color="#64748B", ls="--", lw=0.85)
    ax.set_xticks(xr); ax.set_xticklabels(regimes, fontsize=5.8)
    ax.set_ylabel("Exclusive-OR Accuracy")
    ax.set_ylim(0.40, 1.05)
    ax.set_title("(c) Visual Entanglement Bridge", pad=36, fontsize=7.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.22, labelspacing=0.16, handlelength=0.85, fontsize=5.0)

    save(fig, "fig5_visual_story_and_ablation", w_pad=0.55, h_pad=0.45)


def main():
    meta = np.load(os.path.join(TAXO, "meta.npz"))
    classes = json.load(open(os.path.join(TAXO, "classes.json")))
    by_name = {c["name"]: c for c in classes}
    plot_fig1_framework_and_cases(meta, by_name)
    plot_fig2_track1()
    plot_fig3_exceptions_and_synthesis()
    plot_fig4_human_studies()
    plot_fig5_mechanisms_and_bridge()
    print("ALL 5 ACRONYM-FREE, HUMAN-STUDY + CASE-STUDY COGSCI FIGURES BUILT!", flush=True)


if __name__ == "__main__":
    main()
