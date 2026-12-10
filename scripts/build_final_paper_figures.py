"""Build 5 print-legible full-width (7.2 in) publication figures for CogSci 2027 (Round-5 Pre-Registered Suite).

Loads strictly from verified Round-5 (r5_*, pilot_r5_track1.json) and Track 1 / Round-4 ablation JSONs:
  - Fig 1: Two-Track Architecture (Track 1 unmodified prior theta_0; Track 2 Shared-Backbone Prior-Factored Cond-RDM)
           + Leak-Free Physical Stimuli (explicitly noting disjunctive subordinate-class exceptions on SM98)
  - Fig 2: Track 1 Hierarchy (with 50k ImageNet-train KM1000+Ward & 50k-train KDE controls!), Verification/Union,
           Jolicoeur Birds (twin y-axis), and Unified-Readout Tanaka et al. (2005) Expertise Audit across all t=300..600
  - Fig 3: SM98 Pre-Registered All-3-Pairs Suite (60000+, N=24): (a) Car-vs-Boat learning curves (Tabula vs Pre),
           (b) All 3 pre-tested pairs vs matched baselines, (c) Per-t fp32/n_eps=32 UNSEEN EXCEPTIONS ONLY vs exact
           RCG-schedule Multi-t KDE, (d) Per-t fp32/n_eps=32 TYPICALS ONLY (zero overlap!)
  - Fig 4: Track 2 Breadth (62000-68000): (a) HR77 scale-free false-recognition AUROC with .5 chance line in legend
           & explicit GCM c-sweep (c=0.5, 2, 16), (b) HC84 Feedback vs Soft-EM No-FB vs .427 permutation null,
           (c) MS78 Exp 2 Bal 5:5 (all 16 items labeled; Tabula rho=.884, Pre rho=.892), (d) SHJ Varied vs Can-8
  - Fig 5: (a) Visual Mode Merging in Unmodified RDM (theta_0), (b) GB88 Mechanistic Dissection on Exact 3:1 Stream
           (Old Sep-Adapter .125 anti-neglect -> Shared-Backbone Prior-Factored Likelihood .529 neglect & +Prior .279)
"""
from __future__ import annotations

import glob
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "figures", "cogsci27_final")
PAPER_FIGS = os.path.join(ROOT, "paper", "cogsci27", "figures")
FONT_DIR = os.path.join(ROOT, "paper", "cogsci27", "fonts")
os.makedirs(OUT, exist_ok=True)
os.makedirs(PAPER_FIGS, exist_ok=True)

for _fp in sorted(glob.glob(os.path.join(FONT_DIR, "Inter-*.ttf"))):
    fm.fontManager.addfont(_fp)

TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
IN_VAL = "/coc/dataset/ImageNet/ILSVRC2012/val"
CELEBA_6 = os.path.join(ROOT, "results", "fig1_celeba_thumbs.npz")

C_BLK = "#0F172A"
C_SLT = "#334155"
C_MUT = "#64748B"
C_BLU = "#0072B2"
C_VER = "#D55E00"
C_GRN = "#009E73"
C_ORG = "#E69F00"
C_SKY = "#56B4E9"
C_PNK = "#CC79A7"
C_GRY = "#6B7280"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Inter"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.5,
    "axes.labelsize": 7.7,
    "axes.titlesize": 8.0,
    "axes.titleweight": "semibold",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "figure.dpi": 260,
    "lines.linewidth": 1.5,
})


def save(fig, name, tight=True, w_pad=0.9, h_pad=0.85):
    if tight:
        fig.tight_layout(w_pad=w_pad, h_pad=h_pad)
    for ext in ("pdf", "png"):
        p = os.path.join(OUT, f"{name}.{ext}")
        fig.savefig(p, dpi=260, bbox_inches="tight", pad_inches=0.04)
    shutil.copy2(os.path.join(OUT, f"{name}.pdf"), os.path.join(PAPER_FIGS, f"{name}.pdf"))
    plt.close(fig)
    print(f"Saved {name}.pdf/.png")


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
# FIGURE 1: Two-Track Diffusion Architecture + Leak-Free Naturalistic Stimuli
# =============================================================================
def plot_fig1_framework(meta, by_name):
    W, H = 7.2, 3.55
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.axis("off")

    def card(x, y, w, h, fc="#FFFFFF", ec="#CBD5E1", lw=0.85, r=0.07, zorder=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))

    def arrow(x1, y1, x2, y2, lbl="", col="#475569", lw=1.2, ly=0.10):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.5,head_width=2.6",
                                     color=col, linewidth=lw, zorder=4))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + ly, lbl, ha="center", va="center",
                    fontsize=7.0, fontweight="semibold", color=C_SLT, zorder=5)

    def place_photo(img, x, y, w, h, ec="#94A3B8", lw=1.1, cap="", cap_c=C_SLT, bold=False):
        iax = ax.inset_axes([x / W, y / H, w / W, h / H], transform=ax.transAxes, zorder=4)
        iax.imshow(img); iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(ec); sp.set_linewidth(lw)
        if cap:
            ax.text(x + w / 2, y - 0.035, cap, ha="center", va="top", fontsize=6.5,
                    color=cap_c, fontweight="bold" if bold else "medium", linespacing=1.06, zorder=5)

    ax.text(0.06, 3.45, "(a) Two-Track Representation Diffusion Architecture (Zero External Classifier Head)",
            ha="left", va="center", fontsize=8.1, fontweight="bold", color=C_BLK)

    Y0, Y1 = 1.92, 3.34
    YH = Y1 - Y0

    card(0.06, Y0, 1.06, YH, fc="#FFF7ED", ec=C_VER)
    ax.text(0.59, Y1 - 0.08, "1. Photo $x$", ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_BLK)
    place_photo(get_val_photos(meta, by_name, "sports car", 1, 0)[0], 0.27, 2.38, 0.64, 0.64, ec=C_VER, lw=1.0)
    ax.text(0.59, 2.28, "ImageNet-val /\nCelebA (disjoint)", ha="center", va="top", fontsize=6.4, color=C_SLT, linespacing=1.12)
    arrow(1.13, 2.63, 1.33, 2.63, "$x$")

    card(1.35, Y0, 1.30, YH, fc="#EFF6FF", ec=C_BLU)
    ax.text(2.00, Y1 - 0.08, "2. Frozen SSL", ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_BLU)
    ax.text(2.00, 2.92, "MoCo-v3 ViT-B\n(1.28M, 0 labels)", ha="center", va="center", fontsize=6.6, color=C_SLT, linespacing=1.15)
    ax.add_patch(FancyBboxPatch((1.43, 2.28), 1.14, 0.30, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor="#FFFFFF", edgecolor="#93C5FD", lw=0.8, zorder=3))
    ax.text(2.00, 2.43, "$z = f_{\\mathrm{SSL}}(x)\\in\\mathbb{R}^{256}$", ha="center", va="center", fontsize=6.6, color=C_BLK, zorder=4)
    ax.text(2.00, 2.07, "Perceptual space", ha="center", va="center", fontsize=6.5, color=C_MUT)
    arrow(2.66, 2.63, 2.86, 2.63, "$z_t$")

    card(2.88, Y0, 2.24, YH, fc="#F0FDF4", ec=C_GRN, lw=1.1)
    ax.text(4.00, Y1 - 0.08, "3. Shared-Backbone Cond-RDM", ha="center", va="top", fontsize=7.1, fontweight="bold", color=C_GRN)
    ax.text(4.00, 2.96, "Track 1: Pretrained $\\theta_0$ (62.7M) taxonomy\nTrack 2: Shared LoRA $r=8$ + $(t,c)$ tokens",
            ha="center", va="center", fontsize=5.85, color=C_SLT, linespacing=1.18)
    ax.plot([2.98, 5.02], [2.69, 2.69], color="#BBF7D0", lw=0.9, ls="--", zorder=3)
    ax.text(4.00, 2.50, "Tweedie $w_t=(1-\\bar{\\alpha}_t)^{-1}$ + Prior-Factored\n(Unlabeled: Soft-EM diffusion mixture)",
            ha="center", va="center", fontsize=5.8, color=C_BLK, linespacing=1.16)
    ax.add_patch(FancyBboxPatch((2.96, 1.98), 2.08, 0.30, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor="#FFFFFF", edgecolor="#86EFAC", lw=0.8, zorder=3))
    ax.text(4.00, 2.13, "$\\mathcal{L}_{\\mathrm{diff}}(z,c)+\\beta\\,\\mathrm{CE}(s(z,\\cdot)+\\log\\hat{\\pi},c)$",
            ha="center", va="center", fontsize=5.95, color=C_BLK, zorder=4)

    bx = 5.23
    ax.plot([5.12, bx], [2.63, 2.63], color="#475569", lw=1.15, zorder=4)
    ax.plot([bx, bx], [2.14, 3.12], color="#475569", lw=1.15, zorder=4)
    for yk in (3.12, 2.63, 2.14):
        arrow(bx, yk, 5.36, yk)

    r_specs = [
        (2.90, "4a. Diffusion Classifier", "$\\mathrm{softmax}_c\\,[s(z,c)\\,(+\\log\\hat{\\pi}_c)]$", C_BLU, "#EFF6FF"),
        (2.41, "4b. Familiarity (PMI)", "$s(z, e_\\varnothing) - s(z, \\theta_{\\mathrm{init}})$ (HR77/CF82)", C_PNK, "#FDF4FF"),
        (1.92, "4c. Score-Ascent Modes", "Modes of $p_t(z_t)$ across $t$ (Track 1)", C_GRN, "#F0FDF4"),
    ]
    for ry, rt, rb, rec, rfc in r_specs:
        card(5.37, ry, 1.78, 0.43, fc=rfc, ec=rec, lw=0.9, r=0.06)
        ax.text(6.26, ry + 0.37, rt, ha="center", va="top", fontsize=6.9, fontweight="bold", color=C_BLK)
        ax.text(6.26, ry + 0.05, rb, ha="center", va="bottom", fontsize=6.25, color=C_SLT)

    ax.text(0.06, 1.76, "(b) Physical Stimuli Across Leakage-Controlled Naturalistic Regimes (9 Classic Paradigms)",
            ha="left", va="center", fontsize=8.1, fontweight="bold", color=C_BLK)

    card(0.06, 0.05, 2.30, 1.60, fc="#FFFFFF", ec="#CBD5E1")
    ax.text(1.21, 1.54, "Track 1 · Natural Taxonomy", ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_BLU)
    t1_ims = [
        ("Robin\n(Typ)", get_val_photos(meta, by_name, "robin", 1, 2)[0], C_BLU, False),
        ("Eagle\n(Typ)", get_val_photos(meta, by_name, "bald eagle", 1, 0)[0], C_BLU, False),
        ("Penguin\n(Atyp)", get_val_photos(meta, by_name, "king penguin", 1, 1)[0], C_VER, True),
        ("Ostrich\n(Atyp)", get_val_photos(meta, by_name, "ostrich", 1, 2)[0], C_VER, True),
    ]
    for i, (lbl, im, col, bld) in enumerate(t1_ims):
        place_photo(im, 0.13 + i * 0.55, 0.86, 0.48, 0.48, ec=col, lw=1.2, cap=lbl, cap_c=col, bold=bld)
    ax.text(1.21, 0.27, "1,040 val (52 sub / 16 basic / 2 sup)\nBasic level · Typicality · Expertise",
            ha="center", va="center", fontsize=6.35, color=C_SLT, linespacing=1.18)

    card(2.45, 0.05, 2.34, 1.60, fc="#FFFFFF", ec="#CBD5E1")
    ax.text(3.62, 1.54, "Track 2A · ImageNet-Val (0% Pilot Ov.)", ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_GRN)
    t2a_ims = [
        ("Cat A\nJeep", get_val_photos(meta, by_name, "jeep", 1, 4)[0], C_BLU, False),
        ("A Exc.\nBoat*", get_val_photos(meta, by_name, "schooner", 1, 1)[0], C_VER, True),
        ("Cat B\nBoat", get_val_photos(meta, by_name, "speedboat", 1, 1)[0], C_GRN, False),
        ("B Exc.\nCar*", get_val_photos(meta, by_name, "pickup", 1, 2)[0], C_VER, True),
    ]
    for i, (lbl, im, col, bld) in enumerate(t2a_ims):
        place_photo(im, 2.52 + i * 0.56, 0.86, 0.49, 0.49, ec=col, lw=1.3 if bld else 1.1, cap=lbl, cap_c=col, bold=bld)
    ax.text(3.62, 0.27, "SM98 (*subclass exc., 3 pairs) · HR77\nHV76 · HC84 (15 tr / 15 te, 0 pilot ov.)",
            ha="center", va="center", fontsize=6.3, color=C_SLT, linespacing=1.18)

    card(4.88, 0.05, 2.27, 1.60, fc="#FFFFFF", ec="#CBD5E1")
    ax.text(6.01, 1.54, "Track 2B · CelebA ID-Disjoint", ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_PNK)
    cf = np.load(CELEBA_6)
    c2i = {str(c): cf["images"][i] for i, c in enumerate(cf["codes"])}
    face_specs = [
        ("0000\nF·Y·N", "0000", "#64748B", False),
        ("0011\nF·A·S", "0011", C_BLU, False),
        ("1011\nM·A·S", "1011", C_BLU, False),
        ("1111\nM·O·S", "1111", C_VER, True),
    ]
    for i, (lbl, code, col, bld) in enumerate(face_specs):
        place_photo(c2i[code], 4.95 + i * 0.54, 0.86, 0.48, 0.48, ec=col, lw=1.2, cap=lbl, cap_c=C_SLT, bold=bld)
    ax.text(6.01, 0.27, "MS78 (E1/E2) · SHJ · CF82 · GB88\n1,840 tr / 720 te (0 shared celebs)",
            ha="center", va="center", fontsize=6.35, color=C_SLT, linespacing=1.18)

    save(fig, "fig1_framework_and_prompts", tight=False)


# =============================================================================
# FIGURE 2: Track 1 Natural Categories, 50k Train-Fit Controls & Tanaka-2005 Audit
# =============================================================================
def plot_fig2_track1():
    t1 = json.load(open(os.path.join(ROOT, "results", "diag_truth_track1.json")))
    t1_cpu = json.load(open(os.path.join(ROOT, "results", "diag_r3_track1_cpu.json")))
    r4_cpu = json.load(open(os.path.join(ROOT, "results", "r4_cpu_prep.json")))
    r5_t1 = json.load(open(os.path.join(ROOT, "results", "pilot_r5_track1.json")))
    chk = json.load(open(os.path.join(ROOT, "results", "diag_step2_final_checks.json")))

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.05))

    # (a) RDM vs Val Ward, 50k-Train KM1000+Ward, Val KDE & 50k-Train KDE — TWIN Y-AXIS!
    ax = axs[0, 0]
    rows = t1["curve_comparison"]
    ts = [r["t"] for r in rows]
    l1, = ax.plot(ts, [r["rcg"]["sub"] for r in rows], "-o", ms=2.3, color=C_SKY, lw=1.3, label="RDM Sub ARI")
    l2, = ax.plot(ts, [r["rcg"]["bas"] for r in rows], "-s", ms=2.7, color=C_BLU, lw=1.9, label="RDM Bas (.466; 5sd .458)")
    w16 = t1_cpu["ward_dense"]["at_K16"]["bas"]
    tr_w_best = r5_t1["trainfit_controls"]["train50k_km1000_ward"]["best_bas"]["ari"]
    tr_kde_best = r5_t1["trainfit_controls"]["train50k_kde_60bw"]["best_bas"]["ari"]
    val_kde_best = r4_cpu["track1_kde_dense_120"]["best_cum"]["bas_cum"]
    l3 = ax.axhline(w16, color=C_GRN, ls="--", lw=1.25, label=f"Val Ward K=16 ({w16:.3f})")
    l4 = ax.axhline(tr_w_best, color=C_PNK, ls=":", lw=1.35, label=f"50k-Tr Ward ({tr_w_best:.3f}@K36)")
    l5 = ax.axhline(tr_kde_best, color=C_ORG, ls="-.", lw=1.25, label=f"50k-Tr KDE ({tr_kde_best:.3f}; Val {val_kde_best:.2f})")
    ax.axhline(chk["matched_1040_repr_ablation"]["pixels_ward_peak_ari_basic"], color=C_GRY, ls=":", lw=0.95)
    ax.text(275, 0.045, "Pixel Ward (.027)", fontsize=6.1, color=C_GRY)
    ax.set_xlabel("Noise Level $t$ (fine $\\rightarrow$ coarse)")
    ax.set_ylabel("Adjusted Rand Index (ARI)", color=C_BLU)
    ax.set_xlim(0, 710); ax.set_ylim(-0.02, 0.78)

    ax_r = ax.twinx()
    ax_r.spines["right"].set_visible(True); ax_r.spines["right"].set_color(C_VER)
    ax_r.tick_params(axis="y", colors=C_VER, labelsize=6.7)
    l6, = ax_r.plot(ts, [r["rcg"]["cu"] for r in rows], ":", color=C_VER, lw=1.55, label="RDM Held-Out CU (right)")
    ax_r.set_ylabel("Held-Out CU (nats/dim)", color=C_VER, fontsize=7.0)
    ax_r.set_ylim(-0.02, 0.78)
    ax.set_title("(a) Hierarchy: RDM vs. Val & 50k-Train Controls", pad=34)
    ax_r.legend(handles=[l2, l3, l4, l5, l1, l6], loc="lower center", bbox_to_anchor=(0.48, 1.00),
                frameon=False, fontsize=5.0, ncol=2, columnspacing=0.45, labelspacing=0.22, handlelength=1.15)

    # (b) Chance-Matched (50%) Verification vs. Union
    ax = axs[0, 1]
    mc = t1["mace_chance_matched"]
    t_pts = [0, 10, 400, 500, 550, 600]
    keys = ["Clean Z_val", "RCG t=10", "RCG t=400", "RCG t=500", "RCG t=550", "RCG t=600"]
    ax.plot(t_pts, [mc[k]["verify"][1] for k in keys], "-s", ms=2.8, color=C_BLU, lw=1.75, label="Unimodal 2-way: Basic")
    ax.plot(t_pts, [mc[k]["verify"][0] for k in keys], "-^", ms=2.5, color=C_GRY, lw=1.25, label="Unimodal 2-way: Sup.")
    ax.plot(t_pts, [mc[k]["union"][0] for k in keys], "--o", ms=2.7, color=C_VER, lw=1.65, label="Union 2-way: Sup.")
    ax.plot(t_pts, [mc[k]["union"][1] for k in keys], "--s", ms=2.3, color=C_ORG, lw=1.25, label="Union 2-way: Basic")
    ax.plot(t_pts, [mc[k]["union_eq"][0] for k in keys], ":x", ms=2.8, color=C_PNK, lw=1.25, label="Size-Eq Union: Sup.")
    ax.set_xlabel("Noise Level $t$ (0 = Clean MoCo $Z$)")
    ax.set_ylabel("50%-Chance 2-Way Accuracy")
    ax.set_title("(b) Chance-Matched Verification vs. Union")
    ax.set_xlim(-25, 625); ax.set_ylim(0.55, 1.03)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="none", fontsize=6.1, handlelength=1.5)

    # (c) Jolicoeur All 6 Birds — TWIN Y-AXIS
    ax = axs[1, 0]
    bd = t1["bird_diag"]
    sps = ["bald eagle", "robin", "goldfinch", "king penguin", "ostrich", "flamingo"]
    lbls = ["Eagle", "Robin", "Finch", "Peng.", "Ostr.", "Flam."]
    gaps = [bd[s]["gm4"] for s in sps]
    mrgs = [bd[s]["m500_r"] for s in sps]
    cols = [C_BLU, C_BLU, C_BLU, C_VER, C_VER, C_VER]
    x = np.arange(len(sps))
    b1 = ax.bar(x - 0.19, gaps, width=0.35, color=cols, label="Mode PMI gap ($t=400$, left)")
    ax.set_ylabel("Sub $-$ Basic PMI Gap (nats)", color=C_BLK); ax.set_ylim(0, 1.18)
    ax.axvline(2.5, color=C_GRY, ls=":", lw=1.0)
    ax.text(1.0, 1.06, "Typical", ha="center", fontsize=6.8, color=C_BLU, fontweight="bold")
    ax.text(4.0, 1.06, "Atypical (0% merge)", ha="center", fontsize=6.8, color=C_VER, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls)

    ax_r2 = ax.twinx()
    ax_r2.spines["right"].set_visible(True); ax_r2.spines["right"].set_color(C_BLU)
    ax_r2.tick_params(axis="y", colors=C_BLU, labelsize=6.7)
    b2 = ax_r2.bar(x + 0.19, mrgs, width=0.35, color=C_SKY, hatch="//", edgecolor=C_BLK, lw=0.5, label="Bird merge ($t=500$, right)")
    ax_r2.set_ylabel("Merge Fraction ($t=500$)", color=C_BLU, fontsize=7.0); ax_r2.set_ylim(0, 0.59)
    ax.set_title("(c) Jolicoeur Birds: PMI Gap & Merging")
    ax.legend(handles=[b1, b2], loc="upper left", bbox_to_anchor=(0.0, 0.90), frameon=True, framealpha=0.92, edgecolor="none", fontsize=5.9)

    # (d) Unified-Readout Tanaka et al. (2005) Expertise Audit Across ALL t=300..600 (Dog & Bird Mean)
    ax = axs[1, 1]
    ex = r5_t1["tanaka2005_expertise"]
    ts_e = [300, 400, 500, 550, 600]
    def _avg2(path_fn):
        return [0.5 * (path_fn(ex["dog"], str(t)) + path_fn(ex["bird"], str(t))) for t in ts_e]

    nov_sub = _avg2(lambda d, t: d["novice_mode"]["sub_dom"][t])
    bas_sub = _avg2(lambda d, t: d["basic_trained_mode"]["sub_dom"][t])
    sub_sub = _avg2(lambda d, t: d["sub_trained_mode"]["sub_dom"][t])
    nov_bas = _avg2(lambda d, t: d["novice_mode"]["basic_all16"][t])
    sub_bas = _avg2(lambda d, t: d["sub_trained_mode"]["basic_all16"][t])
    ho_sub = _avg2(lambda d, t: d["transfer_heldout2_sub_trained"][t])
    ax.plot(ts_e, nov_bas, "--^", ms=2.4, color=C_GRY, lw=1.1, label="Novice Basic (meas.)")
    ax.plot(ts_e, sub_bas, ":^", ms=2.4, color=C_PNK, lw=1.25, label="Sub-Tr Basic (meas.)")
    ax.plot(ts_e, nov_sub, "-o", ms=2.6, color=C_BLK, lw=1.45, label="Novice Sub (mode)")
    ax.plot(ts_e, bas_sub, "-s", ms=2.6, color=C_ORG, lw=1.45, label="Basic-Tr Sub (mode)")
    ax.plot(ts_e, sub_sub, "-D", ms=2.6, color=C_BLU, lw=1.6, label="Sub-Tr Sub (mode)")
    ax.plot(ts_e, ho_sub, "-.x", ms=2.8, color=C_VER, lw=1.25, label="Sub-Tr Held-Out Breeds")
    ax.set_xlabel("Noise Level $t$ (Unified Mode Readout)")
    ax.set_ylabel("2-Way Verification (Dog/Bird Mean)")
    ax.set_xlim(285, 615); ax.set_ylim(0.52, 1.03)
    ax.set_title("(d) Tanaka-2005 Expertise Audit (All $t$, 5 Seeds)", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=5.1, ncol=2, columnspacing=0.5, labelspacing=0.2, handlelength=1.25)

    save(fig, "fig2_track1_taxonomy")


# =============================================================================
# FIGURE 3: SM98 Pre-Registered Suite (All 3 Pairs + Split Per-t Exceptions & Typicals!)
# =============================================================================
def plot_fig3_sm98():
    sm = json.load(open(os.path.join(ROOT, "results", "r5_sm98_all.json")))
    bs = json.load(open(os.path.join(ROOT, "results", "r5_baselines.json")))["models"]
    r4_cb = json.load(open(os.path.join(ROOT, "results", "r4_sm98_cb_p1.json")))["pretrained_nls"]

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.15))
    segs = np.arange(1, 17)
    t_grid = [100, 200, 300, 400, 500, 600, 700, 800]

    # (a) Car-vs-Boat Learning Curves (N=24, fresh seeds 60000+)
    ax = axs[0, 0]
    cb = sm["pairs"]["car_boat"]
    tb = cb["tabula_cond_rdm"]; pr = cb["pre_cond_rdm"]
    ax.axhline(0.5, color="#CBD5E1", ls=":", lw=0.9)
    ax.plot(segs, tb["val_typ"]["mean"], "-o", ms=2.3, color=C_BLU, lw=1.6, label="Tabula Typ (Val)")
    ax.plot(segs, cb["tabula_ls_ctrl"]["val_typ"]["mean"], "--", color=C_GRN, lw=1.15, label=f"LS Ctrl ({cb['tabula_ls_ctrl']['val_typ']['mean'][-1]:.3f})")
    ax.plot(segs, cb["tabula_shuf_ctrl"]["val_typ"]["mean"], ":", color=C_GRY, lw=1.15, label=f"Shuffled ({cb['tabula_shuf_ctrl']['val_typ']['mean'][-1]:.2f})")
    ax.plot(segs, tb["trn_exc"]["mean"], "-s", ms=2.5, color=C_ORG, lw=1.75, label="Tabula Exc Stud. (.41$\\to$.86)")
    ax.fill_between(segs, np.array(tb["trn_exc"]["mean"]) - 1.96 * np.array(tb["trn_exc"]["se"]),
                    np.array(tb["trn_exc"]["mean"]) + 1.96 * np.array(tb["trn_exc"]["se"]), color=C_ORG, alpha=0.14)
    ax.plot(segs, tb["val_exc"]["mean"], "-D", ms=2.5, color=C_VER, lw=1.9, label="Tabula Exc Unseen (.34$\\to$.68)")
    ax.fill_between(segs, np.array(tb["val_exc"]["mean"]) - 1.96 * np.array(tb["val_exc"]["se"]),
                    np.array(tb["val_exc"]["mean"]) + 1.96 * np.array(tb["val_exc"]["se"]), color=C_VER, alpha=0.16)
    ax.plot(segs, pr["val_exc"]["mean"], "-.^", ms=2.2, color=C_PNK, lw=1.35, label="Pretrained Cond-RDM (.56$\\to$.57)")
    ax.set_xlabel("Training Segment (4 blocks/seg)"); ax.set_ylabel("Hard (Argmax) Accuracy")
    ax.set_ylim(0.18, 1.05); ax.set_xlim(0.7, 16.3)
    ax.set_title("(a) SM98 Car-vs-Boat ($N=24$, Seeds 60000+)", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=5.1, ncol=2, columnspacing=0.5, labelspacing=0.22, handlelength=1.25)

    # (b) All 3 Pre-Tested Pairs: Unseen Exception Accuracy at Seg 16 vs Matched Baselines
    ax = axs[0, 1]
    p_names = ["car_boat", "car_dog", "boat_dog"]
    p_lbls = ["Car-vs-Boat", "Car-vs-Dog", "Boat-vs-Dog"]
    x = np.arange(3); w = 0.13
    m_specs = [
        ("Tabula Cond-RDM", [sm["pairs"][p]["tabula_cond_rdm"]["val_exc"]["mean"][-1] for p in p_names], C_BLU),
        ("MLP (1e-3)", [bs["mlp_1e3"]["sm98"][p]["val_exc"][-1] for p in p_names], C_GRY),
        ("GCM (c=16)", [bs["gcm_c16"]["sm98"][p]["val_exc"][-1] for p in p_names], C_GRN),
        ("Slow-MLP", [bs["slow_mlp_1e4"]["sm98"][p]["val_exc"][-1] for p in p_names], C_PNK),
        ("Cobweb", [bs["cobweb"]["sm98"][p]["val_exc"][-1] for p in p_names], C_ORG),
        ("Proto (c=16)", [bs["proto_c16"]["sm98"][p]["val_exc"][-1] for p in p_names], C_VER),
    ]
    ax.axhline(0.5, color="#CBD5E1", ls=":", lw=0.9)
    for mi, (mlbl, vals, col) in enumerate(m_specs):
        ax.bar(x + (mi - 2.5) * w, vals, width=w, color=col, edgecolor=C_BLK, lw=0.3, label=mlbl)
    ax.set_xticks(x); ax.set_xticklabels(p_lbls, fontsize=7.0)
    ax.set_ylabel("Seg-16 Unseen Exc. Acc."); ax.set_ylim(0.0, 1.02)
    ax.set_title("(b) All 3 Pre-Tested Pairs vs. Baselines ($N=24$)", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=5.2, ncol=3, columnspacing=0.45, labelspacing=0.22, handlelength=1.0)

    # (c) Per-t fp32 / n_eps=32 UNSEEN EXCEPTIONS ONLY vs Exact RCG-Schedule Multi-t KDE!
    ax = axs[1, 0]
    ax.axhline(0.5, color="#CBD5E1", ls=":", lw=0.9)
    for pname, plbl, col, mk in [("car_boat", "CB", C_BLU, "o"), ("car_dog", "CD", C_VER, "s"), ("boat_dog", "BD", C_GRN, "^")]:
        pt = sm["pairs"][pname]["tabula_cond_rdm"]["per_t_fp32_neps32"]
        kde = sm["pairs"][pname]["multiscale_controls"]["multi_t_kde_rcg_exact"]
        ax.plot(t_grid, pt["exc_val_mean"], f"-{mk}", ms=2.6, color=col, lw=1.7, label=f"Cond-RDM {plbl}")
        ax.plot(t_grid, kde["exc_val_mean"], f"--{mk}", ms=2.1, color=col, lw=1.1, alpha=0.75, label=f"RCG-KDE {plbl}")
    ax.set_xlabel("Noise Level $t$ (Seg 16, fp32, $n_\\varepsilon=32$)")
    ax.set_ylabel("Unseen Exception Acc.")
    ax.set_ylim(0.18, 1.02); ax.set_xlim(75, 825)
    ax.set_title("(c) Per-$t$ Unseen Exceptions vs. Exact RCG KDE", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=5.1, ncol=3, columnspacing=0.45, labelspacing=0.2, handlelength=1.25)

    # (d) Per-t fp32 / n_eps=32 TYPICALS ONLY (cleanly separated from exceptions — zero overlap!)
    ax = axs[1, 1]
    for pname, plbl, col, mk in [("car_boat", "CB", C_BLU, "o"), ("car_dog", "CD", C_VER, "s")]:
        pt = sm["pairs"][pname]["tabula_cond_rdm"]["per_t_fp32_neps32"]
        kde = sm["pairs"][pname]["multiscale_controls"]["multi_t_kde_rcg_exact"]
        ax.plot(t_grid, pt["typ_mean"], f"-{mk}", ms=2.6, color=col, lw=1.7, label=f"Cond-RDM {plbl}")
        ax.plot(t_grid, kde["typ_mean"], f"--{mk}", ms=2.1, color=col, lw=1.1, alpha=0.75, label=f"RCG-KDE {plbl}")
    ax.plot(t_grid, r4_cb["per_t"]["typ_hard_mean"][15], ":x", ms=2.8, color=C_GRY, lw=1.35, label="Old Sep-Adapter RDM (CB)")
    ax.set_xlabel("Noise Level $t$ (Seg 16, fp32, $n_\\varepsilon=32$)")
    ax.set_ylabel("Typical Accuracy")
    ax.set_ylim(0.55, 1.03); ax.set_xlim(75, 825)
    ax.set_title("(d) Per-$t$ Typical Accuracy (Fixes Fine-$t$ Drop)", pad=33)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=5.1, ncol=2, columnspacing=0.5, labelspacing=0.2, handlelength=1.3)

    save(fig, "fig3_sm98_case_study")


# =============================================================================
# FIGURE 4: Track 2 Breadth (HR77 + GCM c-sweep, HC84 Soft-EM, MS78, SHJ)
# =============================================================================
def plot_fig4_breadth():
    hh = json.load(open(os.path.join(ROOT, "results", "r5_hr_hv_hc.json")))["models"]
    t2b = json.load(open(os.path.join(ROOT, "results", "r5_track2b_celeba.json")))["models"]
    bs_all = json.load(open(os.path.join(ROOT, "results", "r5_baselines.json")))
    bs = bs_all["models"]
    csweep = bs_all["hr77_gcm_csweep"]
    r4b = json.load(open(os.path.join(ROOT, "results", "r4_baselines.json")))["models"]
    r4h = json.load(open(os.path.join(ROOT, "results", "r4_hr_hv_hc.json")))["hc84"]
    r4_cpu = json.load(open(os.path.join(ROOT, "results", "r4_cpu_prep.json")))

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.10))

    # (a) HR77 Scale-Free Recognition AUROC + Chance Line in Legend + GCM c-sweep (0.5, 2, 16)
    ax = axs[0, 0]
    mlbls = ["Tab.\nCond", "Pre\nCond", "Cob.", "Proto", "MLP", "GCM\nc=.5", "GCM\nc=2", "GCM\nc=16"]
    auc_u1 = [
        hh["tabula_cond_rdm"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"],
        hh["pre_cond_rdm"]["hr77"]["rec_auroc_uc_vs_1x_coarse500_700"]["mean"],
        bs["cobweb"]["hr77"]["rec_uc_1x"],
        bs["proto_c16"]["hr77"]["rec_uc_1x"],
        bs["mlp_1e3"]["hr77"]["rec_uc_1x"],
        csweep["0.5"]["exact_studied_cen"],
        csweep["2.0"]["exact_studied_cen"],
        csweep["16.0"]["exact_studied_cen"],
    ]
    auc_101 = [
        hh["tabula_cond_rdm"]["hr77"]["rec_auroc_10x_vs_1x"]["mean"],
        hh["pre_cond_rdm"]["hr77"]["rec_auroc_10x_vs_1x"]["mean"],
        bs["cobweb"]["hr77"]["rec_10_1x"],
        bs["proto_c16"]["hr77"]["rec_10_1x"],
        bs["mlp_1e3"]["hr77"]["rec_10_1x"],
        np.nan, np.nan, bs["gcm_c16"]["hr77"]["rec_10_1x"],
    ]
    x = np.arange(len(mlbls)); w = 0.34
    ax.axhline(0.5, color=C_GRY, ls="--", lw=1.0, label="Chance AUROC (0.50)")
    ax.bar(x[:5] - w / 2, auc_101[:5], width=w, color=C_BLU, edgecolor=C_BLK, lw=0.35, label="10$\\times$ > 1$\\times$ (Freq)")
    ax.bar(x[:5] + w / 2, auc_u1[:5], width=w, color=C_VER, edgecolor=C_BLK, lw=0.35, label="Unseen Cen > 1$\\times$ (False Rec)")
    ax.bar(x[5:7], auc_u1[5:7], width=w * 1.15, color=C_VER, edgecolor=C_BLK, lw=0.35)
    ax.bar(x[7] - w / 2, auc_101[7], width=w, color=C_BLU, edgecolor=C_BLK, lw=0.35)
    ax.bar(x[7] + w / 2, auc_u1[7], width=w, color=C_VER, edgecolor=C_BLK, lw=0.35)
    ax.text(7 + w / 2, 0.07, ".04*", ha="center", va="bottom", fontsize=5.8, color=C_VER, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(mlbls, fontsize=5.8)
    ax.set_ylim(0.0, 1.08); ax.set_ylabel("Recognition AUROC")
    ax.set_title("(a) HR77 False Recognition & GCM $c$-Sweep ($N=24$)", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=5.2, ncol=2, columnspacing=0.5, handlelength=1.2)

    # (b) HC84 Feedback vs Soft-EM No-Feedback vs 50k Permutation Null (.427)
    ax = axs[0, 1]
    null_m = r4_cpu["hc84_perm_null"]["mean"]
    mlbls_hc = ["Tab.\nCond", "Pre\nCond", "Old\nSep", "Cob.", "GCM\n(fix)", "Proto", "MLP"]
    fb_v = [
        hh["tabula_cond_rdm"]["hc84"]["feedback"]["mean"],
        hh["pre_cond_rdm"]["hc84"]["feedback"]["mean"],
        r4h["pretrained_lora"]["feedback"]["hard_all"]["mean"],
        bs["cobweb"]["hc84"]["fb"],
        bs["gcm_c16"]["hc84"]["fb"],
        bs["proto_c16"]["hc84"]["fb"],
        bs["mlp_1e3"]["hc84"]["fb"],
    ]
    nf_v = [
        hh["tabula_cond_rdm"]["hc84"]["nofeedback"]["mean"],
        hh["pre_cond_rdm"]["hc84"]["nofeedback"]["mean"],
        r4h["pretrained_lora"]["nofeedback"]["hard_all"]["mean"],
        r4b["cobweb"]["hc84"]["nofeedback"]["hard_all"]["mean"],
        r4b["gcm_c16"]["hc84"]["nofeedback_fixed_empty"]["hard_all"]["mean"],
        r4b["proto_c16"]["hc84"]["nofeedback"]["hard_all"]["mean"],
        np.nan,
    ]
    x = np.arange(len(mlbls_hc)); w = 0.34
    ax.axhline(null_m, color=C_BLK, ls="--", lw=1.0, label=f"Perm. Null ({null_m:.3f})")
    ax.axhline(0.50, color=C_GRY, ls=":", lw=0.9, label="Null p95 (0.500)")
    ax.bar(x - w / 2, fb_v, width=w, color=C_BLU, edgecolor=C_BLK, lw=0.35, label="Feedback")
    ax.bar(x + w / 2, nf_v, width=w, color=C_GRN, edgecolor=C_BLK, lw=0.35, label="No-FB (Soft-EM / Stoch.)")
    ax.text(6 + w / 2, 0.24, "n/a", ha="center", va="bottom", fontsize=5.8, color=C_MUT)
    ax.text(0 + w / 2, nf_v[0] + 0.02, ".57", ha="center", va="bottom", fontsize=6.0, color=C_GRN, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(mlbls_hc, fontsize=6.0)
    ax.set_ylim(0.20, 1.05); ax.set_ylabel("3-Way Hard / Hung. Acc.")
    ax.set_title("(b) HC84 Feedback vs. Soft-EM No-FB ($N=24$)", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=5.1, ncol=2, columnspacing=0.5, handlelength=1.2)

    # (c) MS78 Exp 2 Balanced 5:5 (All 16 Items Labeled)
    ax = axs[1, 0]
    ms2_h = pd.read_csv(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv"), dtype={"Item": str})
    ms2_ac = {r.Item: (r.Rating if r.Category == "A" else 7 - r.Rating) for r in ms2_h.itertuples()}
    ord16 = sorted(ms2_ac.keys(), key=lambda k: ms2_ac[k])
    h_norm = [(ms2_ac[k] - 1.0) / 6.0 for k in ord16]
    tab_m = t2b["tabula_cond_rdm"]["ms78_exp2"]["balanced_5A5B"]
    pre_m = t2b["pre_cond_rdm"]["ms78_exp2"]["balanced_5A5B"]
    xs = np.arange(len(ord16))
    ax.plot(xs, h_norm, "-o", ms=2.8, color=C_BLK, lw=1.6, label="Human (MS78)")
    ax.plot(xs, [tab_m["all_items_mean"][k] for k in ord16], "-s", ms=2.4, color=C_BLU, lw=1.55, label=f"Tab. Cond ($\\rho$={tab_m['spearman_human']:.2f})")
    ax.plot(xs, [pre_m["all_items_mean"][k] for k in ord16], "--^", ms=2.3, color=C_VER, lw=1.35, label=f"Pre Cond ($\\rho$={pre_m['spearman_human']:.2f})")
    ax.set_xticks(xs); ax.set_xticklabels(ord16, fontsize=5.6)
    ax.set_xlabel("All 16 MS78 Items (ordered by human A confidence)")
    ax.set_ylabel("$P(\\mathrm{Cat\\ A})$ / Norm. Rating"); ax.set_ylim(-0.04, 1.08)
    ax.set_title("(c) MS78 Exp. 2 Bal. (Floor $\\rho$=0.86; 7 vs 4 n.s.)", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=5.4, ncol=3, columnspacing=0.45, handlelength=1.2)

    # (d) SHJ Varied Faces vs Canonical-8 (N=16, fresh seeds 68000+)
    ax = axs[1, 1]
    tkeys = ["shj_type1", "shj_type2", "shj_type4", "shj_type6"]
    tlbls = ["Type I", "Type II", "Type IV", "Type VI"]
    tab_v = [t2b["tabula_cond_rdm"]["shj"]["varied_faces"][k]["mean"] for k in tkeys]
    tab_ve = [t2b["tabula_cond_rdm"]["shj"]["varied_faces"][k]["ci95"] for k in tkeys]
    tab_c = [t2b["tabula_cond_rdm"]["shj"]["canonical_8faces"][k]["mean"] for k in tkeys]
    x = np.arange(4); w = 0.34
    ax.axhline(6.0, color=C_GRY, ls="--", lw=1.0)
    ax.text(1.5, 6.22, "Chance (6.0)", ha="center", fontsize=6.1, color=C_GRY)
    ax.bar(x - w / 2, tab_v, yerr=tab_ve, capsize=1.8, width=w, color=C_VER, edgecolor=C_BLK, lw=0.4, label="Tab. Cond Varied Faces ($N=16$)")
    ax.bar(x + w / 2, tab_c, width=w, color=C_BLU, edgecolor=C_BLK, lw=0.4, label="Tab. Cond Canonical-8 (Ceiling)")
    for i, (vv, cc) in enumerate(zip(tab_v, tab_c)):
        ax.text(i - w / 2, vv + tab_ve[i] + 0.14, f"{vv:.2f}", ha="center", va="bottom", fontsize=5.8, color=C_VER, fontweight="bold")
        ax.text(i + w / 2, cc + 0.14, f"{cc:.2f}", ha="center", va="bottom", fontsize=5.8, color=C_BLU, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(tlbls)
    ax.set_ylabel("Error Sum (12 Probes, Max 12)"); ax.set_ylim(0, 7.6)
    ax.set_title("(d) SHJ Audit: Varied Faces vs. Can-8 Ceiling", pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=5.3, ncol=2, columnspacing=0.45, handlelength=1.1)

    save(fig, "fig4_track2_breadth")


# =============================================================================
# FIGURE 5: Visual Mode Tree + GB88 Mechanistic Dissection on Exact 3:1 Stream!
# =============================================================================
def plot_fig5_visual_story(meta, by_name):
    t2b = json.load(open(os.path.join(ROOT, "results", "r5_track2b_celeba.json")))
    bs = json.load(open(os.path.join(ROOT, "results", "r5_baselines.json")))["models"]
    r4_gb = json.load(open(os.path.join(ROOT, "results", "r4_track2b_fixes.json")))["gb88"]

    fig = plt.figure(figsize=(7.2, 2.38))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.22)

    # (a) Emergent Mode Tree in Unmodified RDM (theta_0)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 7.6); ax.set_ylim(0, 4.4); ax.axis("off")
    ax.set_title("(a) Mode Merging in Unmodified RDM ($\\theta_0$)", fontsize=8.0, fontweight="semibold", pad=3)

    ax.add_patch(FancyArrowPatch((0.66, 0.65), (0.66, 4.05), arrowstyle="-|>,head_length=4,head_width=2.3", color=C_MUT, lw=1.1))
    ax.text(0.28, 3.92, "$t=700$", ha="center", va="center", fontsize=6.4, fontweight="semibold", color=C_SLT)
    ax.text(0.28, 2.52, "$t=500$", ha="center", va="center", fontsize=6.4, fontweight="semibold", color=C_BLU)
    ax.text(0.28, 1.00, "$t=400$", ha="center", va="center", fontsize=6.4, fontweight="semibold", color=C_GRN)

    ax.add_patch(FancyBboxPatch((1.75, 3.68), 4.90, 0.50, boxstyle="round,pad=0,rounding_size=0.09",
                                facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.95))
    ax.text(4.20, 3.93, "Global Prior Root ($t=700$, 1 mode)", ha="center", va="center", fontsize=6.7, fontweight="semibold", color=C_BLK)

    yb = 3.26
    ax.plot([4.20, 4.20], [yb, 3.68], color="#94A3B8", lw=1.0)
    mids = [
        (0.86, 2.18, 2.02, 0.64, "Bird Basin\n(25–30% mrg)", C_BLU),
        (3.02, 2.18, 1.38, 0.64, "Penguin\n(0% mrg)", C_VER),
        (4.54, 2.18, 1.38, 0.64, "Car Basin\n(SM98 A)", C_GRN),
        (6.06, 2.18, 1.42, 0.64, "Boat Basin\n(SM98 Exc)", C_PNK),
    ]
    cxs = [b[0] + b[2] / 2 for b in mids]
    ax.plot([cxs[0], cxs[-1]], [yb, yb], color="#94A3B8", lw=1.0)
    for bx, by, bw, bh, lbl, ec in mids:
        cx = bx + bw / 2
        ax.plot([cx, cx], [by + bh, yb], color="#94A3B8", lw=1.0)
        ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor="#FFFFFF", edgecolor=ec, lw=1.1, zorder=3))
        ax.text(cx, by + bh / 2, lbl, ha="center", va="center", fontsize=6.5, fontweight="semibold", color=C_BLK, linespacing=1.15, zorder=4)

    subs = [
        (0.88, "Robin", get_val_photos(meta, by_name, "robin", 1, 2, res=112)[0], C_BLU, 1.87),
        (1.94, "Finch", get_val_photos(meta, by_name, "goldfinch", 1, 1, res=112)[0], C_BLU, 1.87),
        (3.22, "Penguin", get_val_photos(meta, by_name, "king penguin", 1, 1, res=112)[0], C_VER, 3.71),
        (4.74, "Car", get_val_photos(meta, by_name, "sports car", 1, 0, res=112)[0], C_GRN, 5.23),
        (6.28, "Schooner", get_val_photos(meta, by_name, "schooner", 1, 1, res=112)[0], C_PNK, 6.77),
    ]
    ym = 1.80
    ax.plot([1.36, 1.36, 2.42, 2.42], [1.46, ym, ym, 1.46], color=C_BLU, lw=1.0)
    ax.add_patch(FancyArrowPatch((1.87, ym), (1.87, 2.16), arrowstyle="-|>,head_length=3.5,head_width=2.1", color=C_BLU, lw=1.0))
    for i, (sx, lbl, im, col, tx) in enumerate(subs):
        iax = ax.inset_axes([sx / 7.6, 0.50 / 4.4, 0.96 / 7.6, 0.96 / 4.4])
        iax.imshow(im); iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(col); sp.set_linewidth(1.2)
        ax.text(sx + 0.48, 0.36, lbl, ha="center", va="top", fontsize=6.6, color=C_SLT, fontweight="semibold")
        if i >= 2:
            ax.add_patch(FancyArrowPatch((sx + 0.48, 1.48), (tx, 2.16), arrowstyle="-|>,head_length=3.5,head_width=2.1", color=col, lw=1.0))

    # (b) GB88 Mechanistic Dissection on Exact 3:1 Stream (Marginal P(Rare | S_i = 1))
    ax = fig.add_subplot(gs[0, 1])
    xs = np.arange(4)
    norm_m = t2b["gb88_normative_marginal"]
    ax.plot(xs, norm_m, "k--o", ms=2.5, lw=1.2, label="Norm. Marg. (.50)")

    tab_lik = t2b["models"]["tabula_cond_rdm"]["gb88"]["marginal_lik_only"]
    tab_pri = t2b["models"]["tabula_cond_rdm"]["gb88"]["marginal_with_prior"]
    old_sep = [r4_gb["models"]["rdm_lik_only"]["marginal_given_Si"][f"S{i}"]["mean"] for i in range(1, 5)]

    ax.errorbar(xs, tab_lik["mean"], yerr=1.96 * np.array(tab_lik["se"]), fmt="-s", ms=2.8, capsize=1.5, color=C_BLU, lw=1.7, label="Cond-RDM Lik. (.53)")
    ax.errorbar(xs, tab_pri["mean"], yerr=1.96 * np.array(tab_pri["se"]), fmt="-^", ms=2.5, capsize=1.4, color=C_SKY, lw=1.35, label="Cond-RDM +Prior (.28)")
    ax.plot(xs, old_sep, "-.v", ms=2.5, color=C_PNK, lw=1.35, label="Old Sep-Adapter (.13)")
    ax.plot(xs, bs["proto_c16"]["gb88_marginal"], ":x", ms=2.8, color=C_VER, lw=1.35, label="Proto (c=16) (.55)")
    ax.plot(xs, bs["cobweb"]["gb88_marginal"], "--d", ms=2.3, color=C_GRN, lw=1.15, label="Cobweb (.34)")
    ax.plot(xs, bs["gcm_c16"]["gb88_marginal"], "--p", ms=2.3, color=C_ORG, lw=1.15, label="GCM (c=16) (.30)")
    ax.set_xticks(xs); ax.set_xticklabels(["S1 (High)", "S2", "S3", "S4 (Low)"])
    ax.set_ylim(0.0, 0.78); ax.set_ylabel("Marginal $P(\\mathrm{Rare} \\,|\\, S_i = 1)$")
    ax.set_title("(b) GB88 Exact 3:1 Stream ($N=24$, Mechanistic Fix)", fontsize=7.8, fontweight="semibold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="none", fontsize=4.9, ncol=2, columnspacing=0.4, handlelength=1.15)

    save(fig, "fig5_visual_story_and_ablation", tight=False)


def main():
    meta = np.load(os.path.join(TAXO, "meta.npz"))
    classes = json.load(open(os.path.join(TAXO, "classes.json")))
    by_name = {c["name"]: c for c in classes}

    plot_fig1_framework(meta, by_name)
    plot_fig2_track1()
    plot_fig3_sm98()
    plot_fig4_breadth()
    plot_fig5_visual_story(meta, by_name)


if __name__ == "__main__":
    main()
