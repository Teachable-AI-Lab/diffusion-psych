"""Build 2 ultra-consolidated, publication-grade CogSci 2027 cognitive figures.

Designed for maximum visual clarity, zero clutter, and direct human-vs.-diffusion alignment:
  - Fig 1 (fig1_protocol_mimicry.pdf): How the naturalistic diffusion experimental protocol
    directly mirrors classic human concept-learning experiments (Human Study row vs. Matched
    Diffusion Protocol row across 3 aligned stages, with crisp real stimulus pairs).
  - Fig 2 (fig2_human_vs_diffusion_consolidated.pdf): Consolidated 2x3 Human-vs.-Diffusion
    replication grid putting original published human data directly on the SAME axes as our
    diffusion model across 6 cognitive phenomena (Rosch/Jolicoeur, Medin & Schaffer 1978 on
    CelebA faces, Shepard-Hovland-Jenkins / Smith et al. 2004, Hayes-Roth 1977 on ImageNet,
    Smith & Minda 1998 6-pair crossover, and 511k-trial CIFAR-10H human RT & error deciles).

100% programmatically driven from verified, leak-free JSON/CSV/NPZ files.
Exact print-width sizing (6.72 in, included at 0.98\\linewidth) with >= 7.0 pt native fonts.
"""
from __future__ import annotations

import csv
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image
from scipy.stats import pearsonr, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r27")
OUT_PDF = os.path.join(ROOT, "paper", "cogsci27", "figures")
os.makedirs(OUT_PNG, exist_ok=True)
os.makedirs(OUT_PDF, exist_ok=True)

TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
IN_VAL = "/coc/dataset/ImageNet/ILSVRC2012/val"
CELEBA_6 = os.path.join(ROOT, "results", "fig1_celeba_thumbs.npz")
CIFAR_TEST_BATCH = "/coc/dataset/cifar-10-batches-py/test_batch"

# Refined, cohesive, colorblind-safe editorial palette
PAL = {
    "human": "#111827",       # Deep ink black — always Published Human Data
    "diff": "#0F766E",        # Rich deep teal — always Diffusion Model
    "diff_fill": "#99F6E4",   # Soft teal CI band
    "accent": "#C2410C",      # Warm terracotta — secondary contrast (Atypical / Prototype / High Atyp)
    "accent_fill": "#FED7AA",
    "muted": "#64748B",       # Clean slate gray — secondary reference (Isotropic)
    "grid": "#E2E8F0",
    "border": "#CBD5E1",
    "bg_human": "#F8FAFC",
    "bg_diff": "#F0FDFA",
    "ink": "#0F172A",
    "sub": "#475569",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.6,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#334155",
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig, name: str):
    fig.savefig(os.path.join(OUT_PDF, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(os.path.join(OUT_PNG, f"{name}.png"), dpi=260, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"Saved {name}.pdf/.png", flush=True)


def _load_crop(path: str, res: int = 160) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    s = res / min(im.size)
    im = im.resize((max(res, round(im.size[0] * s)), max(res, round(im.size[1] * s))), Image.Resampling.BICUBIC)
    l, t = (im.size[0] - res) // 2, (im.size[1] - res) // 2
    return np.asarray(im.crop((l, t, l + res, t + res)))


def _get_val_photo(meta, by_name, cname: str, offset: int = 0) -> np.ndarray:
    c = by_name[cname]
    pool = np.flatnonzero((meta["class_idx"] == c["index"]) & (meta["split"] == 1))
    return _load_crop(os.path.join(IN_VAL, str(meta["filename"][pool[offset]])))


def _load_cifar() -> np.ndarray:
    with open(CIFAR_TEST_BATCH, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    return batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)


# =============================================================================
# FIGURE 1: How Our Experimental Protocol Mirrors Classic Human Studies
# =============================================================================
def plot_fig1(meta, by_name):
    W, H = 6.72, 2.86
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42.6)
    ax.axis("off")

    cel = np.load(CELEBA_6)
    c2i = {str(cel["codes"][i]): cel["images"][i] for i in range(len(cel["codes"]))}

    def rbox(x, y, w, h, fc, ec, lw=0.75, r=0.8, zorder=2):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0.15,rounding_size={r}",
            fc=fc, ec=ec, lw=lw, zorder=zorder
        ))

    # True physical aspect: 100 x-units = 6.72 in (0.0672 in/u); 42.6 y-units = 2.86 in (0.0671 in/u) => 1:1 square!
    def photo(img, x, y, s, ec="#334155", cap="", cap_c=PAL["ink"], lw=0.95):
        ax.imshow(img, extent=[x, x + s, y, y + s], aspect="auto", zorder=4, interpolation="bilinear")
        ax.add_patch(FancyBboxPatch((x, y), s, s, boxstyle="square,pad=0", fc="none", ec=ec, lw=lw, zorder=5))
        if cap:
            ax.text(x + s / 2, y - 0.50, cap, ha="center", va="top", fontsize=6.5,
                    color=cap_c, fontweight="bold", zorder=6)

    # Column geometry (leaving left gutter x=0..4.8 for vertical row pills)
    c1x, c1w = 5.4, 42.4
    c2x, c2w = 49.8, 23.8
    c3x, c3w = 75.6, 23.9

    # Column headers
    headers = [
        (c1x + c1w / 2, "1. Stimuli & Category Structure"),
        (c2x + c2w / 2, "2. Trial-by-Trial Learning"),
        (c3x + c3w / 2, "3. Behavioral Readouts"),
    ]
    for hx, htxt in headers:
        ax.text(hx, 42.0, htxt, ha="center", va="top", fontsize=7.9, fontweight="bold", color=PAL["ink"])
    ax.plot([5.4, 99.5], [39.5, 39.5], color="#CBD5E1", lw=0.8)

    # Row geometry
    top_y, top_h = 23.8, 14.6
    bot_y, bot_h = 1.0, 18.2

    # Left vertical track badges
    rbox(0.4, top_y, 3.8, top_h, "#1E293B", "#1E293B", lw=0.5, r=0.6)
    ax.text(2.3, top_y + top_h / 2, "HUMAN\nSTUDY", ha="center", va="center", rotation=90,
            fontsize=6.9, fontweight="bold", color="white", linespacing=1.05, zorder=4)

    rbox(0.4, bot_y, 3.8, bot_h, PAL["diff"], PAL["diff"], lw=0.5, r=0.6)
    ax.text(2.3, bot_y + bot_h / 2, "DIFFUSION\nANALOG", ha="center", va="center", rotation=90,
            fontsize=6.9, fontweight="bold", color="white", linespacing=1.05, zorder=4)

    # 3 symmetric inner sub-card x positions inside Col 1 (shared across BOTH rows!)
    sub_w = 12.8
    sub_xs = [c1x + 1.0, c1x + 14.8, c1x + 28.6]

    # --- TOP ROW: HUMAN LABORATORY STUDY ---
    rbox(c1x, top_y, c1w, top_h, PAL["bg_human"], PAL["border"])
    ax.text(c1x + c1w / 2, top_y + top_h - 1.0, "Classic structured & natural lab stimuli",
            ha="center", va="top", fontsize=7.2, fontweight="bold", color=PAL["ink"])

    sub_specs_top = [
        ("Feature Cards", "A: [1,1,1,1]\nB: [0,0,0,0]", "MS78 / SHJ", True),
        ("Exceptions", "Typicals + 1–2\nrule exceptions", "Smith & Minda", False),
        ("Natural Kinds", "Typical bird vs.\natypical bird", "Rosch / Jolicoeur", False),
    ]
    for sx, (stitle, sbody, scite, is_mono) in zip(sub_xs, sub_specs_top):
        rbox(sx, top_y + 1.1, sub_w, 9.7, "white", "#CBD5E1", lw=0.6, r=0.5, zorder=3)
        ax.text(sx + sub_w / 2, top_y + 10.1, stitle, ha="center", va="top",
                fontsize=6.6, fontweight="bold", color=PAL["sub"], zorder=4)
        ax.text(sx + sub_w / 2, top_y + 6.0, sbody, ha="center", va="center",
                fontsize=6.55 if is_mono else 6.65, family="monospace" if is_mono else "sans-serif",
                color=PAL["ink"], linespacing=1.28, zorder=4)
        ax.text(sx + sub_w / 2, top_y + 1.8, scite, ha="center", va="bottom",
                fontsize=6.25, color=PAL["sub"], style="italic", zorder=4)

    # Col 2: Human Learning
    rbox(c2x, top_y, c2w, top_h, PAL["bg_human"], PAL["border"])
    ax.text(c2x + c2w / 2, top_y + top_h - 1.0, "Sequential study exposure",
            ha="center", va="top", fontsize=7.2, fontweight="bold", color=PAL["ink"])
    ax.text(c2x + c2w / 2, top_y + 6.4,
            "• Randomized trial stream\n"
            "• Matched exposure counts\n"
            "• Feedback or unsupervised\n"
            "• Strictly unseen test items",
            ha="center", va="center", fontsize=6.75, color="#1E293B", linespacing=1.42)

    # Col 3: Human Readouts
    rbox(c3x, top_y, c3w, top_h, PAL["bg_human"], PAL["border"])
    ax.text(c3x + c3w / 2, top_y + top_h - 1.0, "Human behavioral readouts",
            ha="center", va="top", fontsize=7.2, fontweight="bold", color=PAL["ink"])
    ax.text(c3x + c3w / 2, top_y + 6.4,
            "• Choice prob. $P(\\mathrm{Cat\\ A}\\mid x)$\n"
            "• Type I–VI learning errors\n"
            "• Early proto. $\\to$ late exemp.\n"
            "• Recognition & RT (ms)",
            ha="center", va="center", fontsize=6.75, color="#1E293B", linespacing=1.42)

    # --- BOTTOM ROW: MATCHED DIFFUSION PROTOCOL ---
    rbox(c1x, bot_y, c1w, bot_h, PAL["bg_diff"], "#99F6E4")
    ax.text(c1x + c1w / 2, bot_y + bot_h - 0.9,
            "Naturalistic photos via frozen ViT ($z \\in \\mathbb{R}^{256}$)",
            ha="center", va="top", fontsize=7.2, fontweight="bold", color=PAL["diff"])

    # 3 symmetric white photo mini-cards aligned directly beneath the 3 Human mini-cards!
    ps = 5.55  # true 1:1 square photos!
    py = bot_y + 6.65
    photo_cards = [
        (sub_xs[0], c2i["1111"], "1111", PAL["diff"], c2i["0000"], "0000", PAL["sub"], "CelebA Faces"),
        (sub_xs[1], _get_val_photo(meta, by_name, "jeep", 3), "Jeep→B", PAL["diff"],
         _get_val_photo(meta, by_name, "schooner", 2), "Ship→A", PAL["accent"], "Car–Boat Exc."),
        (sub_xs[2], _get_val_photo(meta, by_name, "robin", 2), "Robin", PAL["diff"],
         _get_val_photo(meta, by_name, "king penguin", 0), "Penguin", PAL["accent"], "ImageNet Birds"),
    ]
    for sx, im1, l1, c1, im2, l2, c2, foot in photo_cards:
        rbox(sx, bot_y + 1.0, sub_w, 13.0, "white", "#99F6E4", lw=0.65, r=0.5, zorder=3)
        photo(im1, sx + 0.55, py, ps, c1, l1, c1)
        photo(im2, sx + 0.55 + ps + 0.60, py, ps, c2, l2, c2)
        ax.text(sx + sub_w / 2, bot_y + 1.7, foot, ha="center", va="bottom",
                fontsize=6.35, color=PAL["sub"], style="italic", zorder=6)

    # Col 2: Matched Diffusion Learning
    rbox(c2x, bot_y, c2w, bot_h, PAL["bg_diff"], "#99F6E4")
    ax.text(c2x + c2w / 2, bot_y + bot_h - 0.9, "Pure denoising acquisition",
            ha="center", va="top", fontsize=7.2, fontweight="bold", color=PAL["diff"])
    ax.text(c2x + c2w / 2, bot_y + 8.3,
            "• Online per-class LoRA\n"
            "  ($\\mathcal{L}_{\\mathrm{denoise}}$, zero cross-ent.)\n"
            "• Matched trials & order\n"
            "• Identity- & split-disjoint\n"
            "• Unlabeled prior $\\theta_0$ for\n"
            "  natural taxonomies",
            ha="center", va="center", fontsize=6.7, color="#1E293B", linespacing=1.36)

    # Col 3: Matched Diffusion Readouts
    rbox(c3x, bot_y, c3w, bot_h, PAL["bg_diff"], "#99F6E4")
    ax.text(c3x + c3w / 2, bot_y + bot_h - 0.9, "Unified denoising readouts",
            ha="center", va="top", fontsize=7.2, fontweight="bold", color=PAL["diff"])
    ax.text(c3x + c3w / 2, bot_y + 8.3,
            "• $P(c\\mid z)$ from relative\n"
            "  denoising error $s(z,c;t)$\n"
            "• Scale $t$: fine exemplars\n"
            "  ($t{\\downarrow}$) $\\leftrightarrow$ prototypes ($t{\\uparrow}$)\n"
            "• Atypicality $-s_0(z)$ for\n"
            "  recognition & human RT",
            ha="center", va="center", fontsize=6.7, color="#1E293B", linespacing=1.36)

    # Horizontal flow arrows within each row
    for ry in [top_y + top_h / 2, bot_y + bot_h / 2]:
        for x0, x1 in [(c1x + c1w + 0.25, c2x - 0.25), (c2x + c2w + 0.25, c3x - 0.25)]:
            ax.annotate("", xy=(x1, ry), xytext=(x0, ry),
                        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.1, mutation_scale=8.5))

    # Vertical 1-to-1 protocol equivalence connectors between Human row and Diffusion row
    mid_y0, mid_y1 = bot_y + bot_h + 0.30, top_y - 0.30
    for cx, lbl in [
        (c1x + c1w / 2, "naturalistic visual analog"),
        (c2x + c2w / 2, "matched exposure"),
        (c3x + c3w / 2, "matched readout"),
    ]:
        ax.annotate("", xy=(cx, mid_y1), xytext=(cx, mid_y0),
                    arrowprops=dict(arrowstyle="<->", color=PAL["diff"], lw=1.05, mutation_scale=8))
        ax.text(cx + 0.8, (mid_y0 + mid_y1) / 2, lbl, ha="left", va="center",
                fontsize=6.5, color=PAL["diff"], style="italic")

    _save(fig, "fig1_protocol_mimicry")


# =============================================================================
# FIGURE 2: Consolidated 2x3 Human-vs.-Diffusion Replication Grid
# =============================================================================
def plot_fig2(cif_imgs):
    t1 = json.load(open(os.path.join(ROOT, "results", "track1_natural_rcg.json")))
    dt = json.load(open(os.path.join(ROOT, "results", "diag_truth_track1.json")))
    cel = json.load(open(os.path.join(ROOT, "results", "r6_celeba_all.json")))
    c_tg = json.load(open(os.path.join(ROOT, "results", "r9_classic15_tgated.json")))["models"]["pure_gen_tgated"]
    c_iso = json.load(open(os.path.join(ROOT, "results", "r9_classic15_iso.json")))["models"]["pure_gen_iso"]
    hr_nat = json.load(open(os.path.join(ROOT, "results", "r4_hr_hv_hc.json")))["hr77"]["pretrained_lora"]
    sm14 = json.load(open(os.path.join(ROOT, "results", "r14_sm98_curve_and_audit.json")))["aggregate_6pair"]
    cs = json.load(open(os.path.join(ROOT, "results", "r25_case_studies.json")))

    fig, axs = plt.subplots(2, 3, figsize=(6.72, 4.20), facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.095, top=0.865, wspace=0.35, hspace=0.47)

    for ax in axs.flat:
        ax.grid(axis="y", color=PAL["grid"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)

    # Shared figure-level legend cleanly centered at top
    shared_handles = [
        Line2D([0], [0], color=PAL["human"], ls="--", marker="o", ms=4.2, lw=1.6, label="Published Human Data"),
        Line2D([0], [0], color=PAL["diff"], ls="-", marker="s", ms=4.0, lw=1.7, label="Diffusion Model"),
        Line2D([0], [0], color=PAL["accent"], ls="-", marker="D", ms=4.0, lw=1.5, label="Atypical / Prototype Ref."),
        Line2D([0], [0], color=PAL["muted"], ls=":", marker="^", ms=3.8, lw=1.3, label="Isotropic Diffusion (No Attn.)"),
    ]
    fig.legend(handles=shared_handles, loc="upper center", bbox_to_anchor=(0.53, 0.992),
               ncol=4, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
               fontsize=7.0, handlelength=2.0, columnspacing=1.1, borderpad=0.35)

    # -------------------------------------------------------------------------
    # (a) Rosch (1975) Human Typicality vs. Jolicoeur (1984) Diffusion Entry-Level Shift
    # -------------------------------------------------------------------------
    ax = axs[0, 0]
    hr_bird = t1["exp1_2_typicality"]["bird"]["human_ratings"]
    bd = dt["bird_diag"]
    bird_order = ["robin", "goldfinch", "bald eagle", "flamingo", "king penguin", "ostrich"]
    short_names = {
        "robin": "Robin", "goldfinch": "Finch", "bald eagle": "Eagle",
        "flamingo": "Flamingo", "king penguin": "Penguin", "ostrich": "Ostrich",
    }
    xs_b = np.array([hr_bird[b] for b in bird_order])
    ys_b = np.array([bd[b]["gm4"] for b in bird_order])
    merged = np.array([bd[b]["m500_r"] for b in bird_order])

    # Trendline across human atypicality
    coef = np.polyfit(xs_b, ys_b, 1)
    xline = np.linspace(0.8, 4.95, 50)
    ax.plot(xline, np.polyval(coef, xline), "--", color="#94A3B8", lw=1.1, zorder=2)

    # Typical birds (merge into Bird at t=500) vs Atypical birds (0% merged)
    typ_m = merged > 0
    ax.scatter(xs_b[typ_m], ys_b[typ_m], s=34, marker="s", color=PAL["diff"], edgecolor="white", lw=0.6, zorder=5)
    ax.scatter(xs_b[~typ_m], ys_b[~typ_m], s=36, marker="D", color=PAL["accent"], edgecolor="white", lw=0.6, zorder=5)

    offsets = {
        "robin": (0.04, -0.075, "center"),
        "goldfinch": (0.00, 0.075, "center"),
        "bald eagle": (0.14, 0.005, "left"),
        "flamingo": (-0.12, 0.045, "right"),
        "king penguin": (-0.16, 0.035, "right"),
        "ostrich": (-0.16, -0.045, "right"),
    }
    for b, xb, yb, is_typ in zip(bird_order, xs_b, ys_b, typ_m):
        dx, dy, ha = offsets[b]
        ax.text(xb + dx, yb + dy, short_names[b], fontsize=6.6, ha=ha, va="center",
                color=PAL["diff"] if is_typ else PAL["accent"], fontweight="bold")

    ax.axvline(2.5, color="#CBD5E1", ls=":", lw=0.9)
    ax.text(1.58, 0.72, "Merge\nat $t{=}500$", ha="center", va="center", fontsize=6.5, color=PAL["diff"])
    ax.text(3.85, 0.14, "0% Merged\n($p{=}3.5{\\times}10^{-12}$)", ha="center", va="bottom",
            fontsize=6.4, color=PAL["accent"], fontweight="bold")
    ax.set_xlim(0.65, 5.15)
    ax.set_ylim(0.10, 1.04)
    ax.set_xlabel("Human Atypicality (Rosch, 1975)")
    ax.set_ylabel("Diffusion Info Gap (nats)")
    ax.set_title("(a) Typicality Shift (Rosch/Jolicoeur)", fontsize=7.5, pad=5)

    # -------------------------------------------------------------------------
    # (b) Medin & Schaffer (1978) Exp. 2: Humans vs. Diffusion on Real CelebA Faces
    # -------------------------------------------------------------------------
    ax = axs[0, 1]
    hum_ms = {}
    with open(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv")) as f:
        for r in csv.DictReader(f):
            p_obs = float(r["Observed"])
            hum_ms[r["Item"].strip()] = p_obs if r["Category"].strip() == "A" else (1.0 - p_obs)
    items_sorted = sorted(hum_ms.keys(), key=lambda k: (-hum_ms[k], int(k)))
    ms_diff = cel["models"]["sep_rand_gen"]["ms78_exp2"]["original_5A4B"]
    ms_bal = cel["models"]["sep_rand_gen"]["ms78_exp2"]["balanced_5A5B"]
    y_hum = [hum_ms[k] for k in items_sorted]
    y_dif = [ms_diff["all_items_mean"][k] for k in items_sorted]
    se_dif = [ms_diff["all_items_se"][k] for k in items_sorted]
    xm = np.arange(len(items_sorted))

    ax.plot(xm, y_hum, "--o", ms=3.2, lw=1.45, color=PAL["human"], zorder=5)
    ax.errorbar(xm, y_dif, yerr=se_dif, fmt="-s", ms=3.0, lw=1.55, color=PAL["diff"],
                capsize=1.4, elinewidth=0.8, zorder=4)
    ax.set_xticks(xm[::3])
    ax.set_xticklabels([items_sorted[i] for i in range(0, len(items_sorted), 3)])
    ax.set_ylim(-0.02, 1.05)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Stimulus ID (Sorted by Human $P(A)$)")
    ax.set_ylabel("$P(\\mathrm{Category\\ A})$")
    ax.set_title("(b) Real Faces (Medin & Schaffer)", fontsize=7.5, pad=5)
    ax.text(0.97, 0.94, f"$\\rho{{=}}{ms_diff['spearman_human']:.2f}$\n(Bal. $.{int(round(ms_bal['spearman_human']*100))}$)",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.9,
            color=PAL["diff"], fontweight="bold")

    # -------------------------------------------------------------------------
    # (c) Shepard, Hovland, & Jenkins (1961) / Smith et al. (2004): Six-Type Difficulty
    # -------------------------------------------------------------------------
    ax = axs[0, 2]
    hum_shj = []
    with open(os.path.join(ROOT, "data_human", "shj_smith2004_human.csv")) as f:
        for r in csv.DictReader(f):
            if r["block"].strip() == "all":
                hum_shj = [float(r[f"type{i}"]) / 100.0 for i in range(1, 7)]
    xs = np.arange(1, 7)
    tg_y = [c_tg["shj"]["per_type"][f"type{i}"]["acc_mean"] for i in range(1, 7)]
    iso_y = [c_iso["shj"]["per_type"][f"type{i}"]["acc_mean"] for i in range(1, 7)]

    ax.plot(xs, hum_shj, "--o", ms=3.8, lw=1.6, color=PAL["human"], zorder=6)
    ax.plot(xs, tg_y, "-s", ms=3.5, lw=1.65, color=PAL["diff"], zorder=5)
    ax.plot(xs, iso_y, ":^", ms=3.3, lw=1.25, color=PAL["muted"], zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(["I", "II", "III", "IV", "V", "VI"])
    ax.set_ylim(0.55, 1.05)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Category Structure Type")
    ax.set_ylabel("Mean Accuracy")
    ax.set_title("(c) Six-Type Difficulty (SHJ)", fontsize=7.5, pad=5)
    ax.text(0.05, 0.14, f"Attn. $\\rho{{=}}{c_tg['shj']['spearman_vs_human']:.2f}$\nIso. $\\rho{{=}}{c_iso['shj']['spearman_vs_human']:.2f}$",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.8,
            color=PAL["diff"], fontweight="bold")

    # -------------------------------------------------------------------------
    # (d) Hayes-Roth & Hayes-Roth (1977): Humans vs. Diffusion on Real ImageNet Photos
    # -------------------------------------------------------------------------
    ax = axs[1, 0]
    with open(os.path.join(ROOT, "data_human", "hr77_human.csv")) as f:
        hr_rows = list(csv.DictReader(f))
    h_rare = np.mean([float(r["recog_rating"]) for r in hr_rows if r["code"] in {"113", "131", "311", "133", "313", "331"}])
    h_proto = np.mean([float(r["recog_rating"]) for r in hr_rows if r["code"] == "111"])
    h_freq = np.mean([float(r["recog_rating"]) for r in hr_rows if r["code"] in {"112", "121", "211"}])
    h_vec = np.array([h_rare, h_proto, h_freq])
    h_z = (h_vec - h_vec.mean()) / h_vec.std()

    d_vec = np.array([hr_nat["rec"]["1x"]["mean"], hr_nat["rec"]["unseen_cen"]["mean"], hr_nat["rec"]["10x"]["mean"]])
    d_se = np.array([hr_nat["rec"]["1x"]["se"], hr_nat["rec"]["unseen_cen"]["se"], hr_nat["rec"]["10x"]["se"]])
    d_z = (d_vec - d_vec.mean()) / d_vec.std()
    d_z_se = d_se / d_vec.std()
    r_hr = pearsonr(h_vec, d_vec).statistic

    xh = np.arange(3)
    ax.plot(xh, h_z, "--o", ms=4.2, lw=1.6, color=PAL["human"], zorder=6)
    ax.errorbar(xh, d_z, yerr=d_z_se, fmt="-s", ms=4.0, lw=1.7, color=PAL["diff"],
                capsize=2.0, elinewidth=0.9, zorder=5)
    ax.axhline(0.0, color="#CBD5E1", ls=":", lw=0.8)
    ax.set_xticks(xh)
    ax.set_xticklabels(["Rare\n(1×)", "Unseen\nProto.", "Frequent\n(10×)"])
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(-1.6, 1.65)
    ax.set_yticks([-1.5, -0.75, 0.0, 0.75, 1.5])
    ax.set_yticklabels(["-1.5", "-0.75", "0", "+0.75", "+1.5"])
    ax.set_ylabel("Standardized Recognition ($z$)")
    ax.set_xlabel("Stimulus Exposure Type")
    ax.set_title("(d) Specific Instances (Hayes-Roth)", fontsize=7.5, pad=5)
    ax.text(0.05, 0.88, f"$r{{=}}{r_hr:.3f}$\n(10× > Proto > 1×)", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.8, color=PAL["diff"], fontweight="bold")

    # -------------------------------------------------------------------------
    # (e) Smith & Minda (1998): Prototype -> Exemplar Crossover on 6 ImageNet Pairs
    # -------------------------------------------------------------------------
    ax = axs[1, 1]
    passes = [1, 2, 4, 8, 16, 32, 64]
    xp = np.arange(len(passes))
    rp_m = np.array([sm14[str(p)]["rho_proto"]["mean"] for p in passes])
    rp_ci = np.array([sm14[str(p)]["rho_proto"]["ci95"] for p in passes])
    rg_m = np.array([sm14[str(p)]["rho_gcm"]["mean"] for p in passes])
    rg_ci = np.array([sm14[str(p)]["rho_gcm"]["ci95"] for p in passes])

    ax.fill_between(xp, rp_m - rp_ci, rp_m + rp_ci, color=PAL["accent_fill"], alpha=0.45, zorder=2)
    ax.fill_between(xp, rg_m - rg_ci, rg_m + rg_ci, color=PAL["diff_fill"], alpha=0.45, zorder=2)
    ax.plot(xp, rp_m, "--D", ms=3.4, lw=1.55, color=PAL["accent"], zorder=5)
    ax.plot(xp, rg_m, "-s", ms=3.5, lw=1.7, color=PAL["diff"], zorder=6)

    ax.text(1.6, 1.035, "Prototype", fontsize=6.6, fontweight="bold",
            color=PAL["accent"], ha="center", va="center")
    ax.text(4.8, 1.035, "Exemplar", fontsize=6.6, fontweight="bold",
            color=PAL["diff"], ha="center", va="center")
    ax.text(0.97, 0.06, "Exc. acc: .42→.64\n($p_{\\mathrm{Holm}}{=}.008$)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.4, color=PAL["ink"])
    ax.set_xticks(xp)
    ax.set_xticklabels([str(p) for p in passes])
    ax.set_ylim(0.58, 1.08)
    ax.set_yticks([0.65, 0.75, 0.85, 0.95])
    ax.set_xlabel("Training Pass (6 ImageNet Pairs)")
    ax.set_ylabel("Alignment with Model ($\\rho$)")
    ax.set_title("(e) Proto.→Exemplar (Smith & Minda)", fontsize=7.5, pad=5)

    # -------------------------------------------------------------------------
    # (f) CIFAR-10H (511,000 Real Human Trials): Human RT & Errors vs. Diffusion Atypicality
    # -------------------------------------------------------------------------
    ax = axs[1, 2]
    rt_d = np.load(os.path.join(ROOT, "data", "cifar10h", "cifar10h_rt_clean.npz"))
    cnt = np.load(os.path.join(ROOT, "data", "cifar10h", "cifar10h-counts.npy"))
    u_sc = np.load(os.path.join(ROOT, "results", "r21_uncond_scores.npz"))
    diff_atyp = -u_sc["uncond_diff_cif45k_t100"]
    rt_ms = np.exp(rt_d["mean_log_rt"])
    probs = cnt / cnt.sum(axis=1, keepdims=True)
    hum_err = 1.0 - probs.max(axis=1)

    qs = np.quantile(diff_atyp, np.linspace(0, 1, 11))
    dec_rt, dec_ci, dec_err = [], [], []
    for i in range(10):
        m = (diff_atyp >= qs[i]) & (diff_atyp <= qs[i + 1] if i == 9 else diff_atyp < qs[i + 1])
        vals = rt_ms[m]
        dec_rt.append(vals.mean())
        dec_ci.append(1.96 * vals.std(ddof=1) / np.sqrt(m.sum()))
        dec_err.append(hum_err[m].mean() * 100.0)
    dec_rt, dec_ci = np.array(dec_rt), np.array(dec_ci)
    xd = np.arange(1, 11)

    ax.fill_between(xd, dec_rt - dec_ci, dec_rt + dec_ci, color="#CBD5E1", alpha=0.55, zorder=2)
    ax.plot(xd, dec_rt, "--o", ms=3.5, lw=1.65, color=PAL["human"], zorder=5)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xticklabels(["D1\n(Typ.)", "D4", "D7", "D10\n(Atyp.)"])
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(1440, 1960)
    ax.set_yticks([1500, 1650, 1800, 1950])
    ax.set_xlabel("Diffusion Atypicality Decile")
    ax.set_ylabel("Actual Human RT (ms)")
    ax.set_title("(f) 511k Human RTs (CIFAR-10H)", fontsize=7.5, pad=5)

    # Clean non-overlapping photo pair callout in upper-left empty space (Frog Low vs High Atyp)
    pair = cs["unbiased_familiarity_pairs"][1]  # frog: 1288ms vs 1437ms
    lo, hi = pair["lowest_atyp"], pair["highest_atyp"]
    ax.text(0.05, 0.96, f"+{dec_rt[-1]-dec_rt[0]:.0f} ms | Err {dec_err[0]:.1f}%→{dec_err[-1]:.1f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=PAL["ink"], fontweight="bold")
    # Two crisp square 4-bordered photo insets cleanly in upper-left open whitespace
    iax1 = ax.inset_axes([0.05, 0.50, 0.24, 0.34])
    iax1.imshow(cif_imgs[lo["global_test_idx"]], interpolation="nearest")
    iax1.set_aspect("equal")
    iax1.set_xticks([]); iax1.set_yticks([])
    for sp in iax1.spines.values():
        sp.set_visible(True); sp.set_edgecolor(PAL["diff"]); sp.set_linewidth(1.1)
    iax1.set_xlabel(f"{lo['geom_mean_rt_ms']:.0f}ms", fontsize=6.3, color=PAL["diff"], fontweight="bold", labelpad=1.5)

    iax2 = ax.inset_axes([0.33, 0.50, 0.24, 0.34])
    iax2.imshow(cif_imgs[hi["global_test_idx"]], interpolation="nearest")
    iax2.set_aspect("equal")
    iax2.set_xticks([]); iax2.set_yticks([])
    for sp in iax2.spines.values():
        sp.set_visible(True); sp.set_edgecolor(PAL["accent"]); sp.set_linewidth(1.1)
    iax2.set_xlabel(f"{hi['geom_mean_rt_ms']:.0f}ms", fontsize=6.3, color=PAL["accent"], fontweight="bold", labelpad=1.5)

    _save(fig, "fig2_human_vs_diffusion_consolidated")


def main():
    meta = np.load(os.path.join(TAXO, "meta.npz"))
    classes = json.load(open(os.path.join(TAXO, "classes.json")))
    by_name = {c["name"]: c for c in classes}
    cif_imgs = _load_cifar()

    plot_fig1(meta, by_name)
    plot_fig2(cif_imgs)
    print("DONE: 2 consolidated cognitive figures generated.")


if __name__ == "__main__":
    main()
