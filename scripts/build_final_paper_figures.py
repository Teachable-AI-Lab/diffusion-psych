"""Build the 5 consolidated full-width publication figures for the CogSci 2027 paper.

Outputs (to figures/cogsci27_final/ and paper/cogsci27/figures/):
  fig1_framework_and_prompts.{pdf,png}  -- Architecture + Physical Stimuli & Trial Prompts (Page 2)
  fig2_track1_taxonomy.{pdf,png}        -- Track 1 zero-shot natural categories (2x2, Page 3)
  fig3_sm98_case_study.{pdf,png}        -- Track 2A SM98 case study + wave + modes (2x2, Page 4)
  fig4_track2_breadth.{pdf,png}         -- Track 2 breadth: HR77, HV76, MS78, SHJ (2x2, Page 5)
  fig5_visual_story_and_ablation.{pdf,png} -- Real-photo RCG noise hierarchy + capacity ablation + SHJ control (Page 6)
"""
from __future__ import annotations

import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "figures", "cogsci27_final")
PAPER_FIGS = os.path.join(ROOT, "paper", "cogsci27", "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(PAPER_FIGS, exist_ok=True)

TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
IN_VAL = "/coc/dataset/ImageNet/ILSVRC2012/val"
CELEBA_6 = "/nethome/ksingara3/.gemini/antigravity/brain/c755cdbe-3468-4bb2-b000-255d51451262/scratch/celeba_6faces.npz"

# Okabe-Ito palette
C_BLK = "#111827"
C_BLU = "#0072B2"
C_VER = "#D55E00"
C_GRN = "#009E73"
C_ORG = "#E69F00"
C_SKY = "#56B4E9"
C_PNK = "#CC79A7"
C_GRY = "#6B7280"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.labelsize": 8.8,
    "axes.titlesize": 9.3,
    "legend.fontsize": 7.3,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "figure.dpi": 220,
    "lines.linewidth": 1.7,
})


def save(fig, name, tight=True, w_pad=1.0, h_pad=0.9):
    if tight:
        fig.tight_layout(w_pad=w_pad, h_pad=h_pad)
    for ext in ("pdf", "png"):
        p = os.path.join(OUT, f"{name}.{ext}")
        fig.savefig(p, dpi=220, bbox_inches="tight", pad_inches=0.05)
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


def _load_step1_rdm():
    p = os.path.join(ROOT, "results", "track2_step1_lora_k2_x0norm.json")
    return json.load(open(p)) if os.path.exists(p) else None


# =============================================================================
# FIGURE 1: Consolidated Architecture + Physical Stimuli & Trial Prompts (Page 2)
# =============================================================================
def plot_fig1_framework(meta, by_name):
    W, H = 12.6, 6.25
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec=C_BLU, lw=1.6, title_fs=8.8, body_fs=7.5, title_c=C_BLK):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        if title:
            n_t = title.count("\n") + 1
            ty = y + h - 0.14
            ax.text(x + w / 2, ty, title, ha="center", va="top", fontsize=title_fs, fontweight="bold",
                    color=title_c, linespacing=1.18)
            by = ty - (0.28 * n_t + 0.08)
        else:
            by = y + h - 0.16
        if body:
            ax.text(x + w / 2, by, body, ha="center", va="top", fontsize=body_fs,
                    color="#334155", linespacing=1.35)

    def arrow(x1, y1, x2, y2, lbl="", col="#475569", ly=0.17):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6.2,head_width=3.6",
                              color=col, linewidth=1.6)
        ax.add_patch(arr)
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + ly, lbl, ha="center", va="center", fontsize=8.0, color=col,
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.9))

    def place_photo(img, x, y, w, h, ec="#334155", lw=1.6, caption="", cap_c="#1E293B", cap_fs=6.5):
        iax = ax.inset_axes([x / W, y / H, w / W, h / H], transform=ax.transAxes)
        iax.imshow(img); iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(ec); sp.set_linewidth(lw)
        if caption:
            ax.text(x + w / 2, y - 0.06, caption, ha="center", va="top", fontsize=cap_fs,
                    color=cap_c, fontweight="bold" if ec == C_VER else "normal", linespacing=1.08)

    # ---- TOP HALF (y = 3.10 .. 6.18): Architecture & Cobweb <-> Diffusion Bridge ----
    ax.text(0.14, 6.08, "(a) End-to-End Representation Diffusion Proxy Architecture",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color=C_BLK)

    # Stage 1: Photo
    car_img = get_val_photos(meta, by_name, "sports car", 1, 0)[0]
    box(0.14, 3.88, 1.72, 2.02, "1. Raw Photo $x$", "ImageNet / CelebA\n(fresh each trial)",
        fc="#FFF7ED", ec=C_VER)
    place_photo(car_img, 0.56, 4.00, 0.88, 0.88, ec=C_VER, lw=1.2)

    # Stage 2: Frozen SSL
    box(2.22, 3.88, 2.28, 2.02, "2. Perceptual Front-End\n(Frozen · Label-Free)",
        "MoCo-v3 ViT-B (SSL)\n1.28M unlabeled photos\n$z = f_{\\mathrm{SSL}}(x) \\in \\mathbb{R}^{256}$\n(ventral-stream invariance)",
        fc="#EFF6FF", ec=C_BLU)
    arrow(1.90, 4.89, 2.18, 4.89, "$x$")

    # Stage 3: Developmental Prior + Lab Adaptation
    box(4.86, 3.88, 3.68, 2.02, "3. Developmental Prior $\\theta_0$ + Adaptation $\\Delta\\theta_c$",
        "Unconditional RCG SimpleMLP (12 blocks, 56M)\n"
        "• Track 1: $\\theta_0$ unmodified (zero labels)\n"
        "• Track 2: Zero-init rank-2 LoRA $\\Delta\\theta_c$ (or 0-param FT)\n"
        "  2 Adam steps/trial on native $x_0$-loss + prior anchor:\n"
        "$\\mathcal{L}_c(z) = \\mathbb{E}_{t,\\varepsilon}\\|z - D_{\\theta_0+\\Delta\\theta_c}(z_t,t)\\|^2 + \\lambda\\|\\Delta\\theta_c\\|^2$",
        fc="#F0FDF4", ec=C_GRN, lw=1.8, body_fs=7.3)
    arrow(4.54, 4.89, 4.82, 4.89, "$z_t$")

    # Stage 4: Three Readouts
    box(8.92, 5.10, 3.54, 0.80, "4a. Pure Diffusion Classifier",
        "$p(c\\mid z) = \\mathrm{softmax}_c[-\\frac{1}{2}\\sum_t w_t\\|z - D_c(z_t,t)\\|^2]$",
        fc="#EFF6FF", ec=C_BLU, title_fs=8.2, body_fs=7.2)
    box(8.92, 4.18, 3.54, 0.80, "4b. Recognition Familiarity (PMI)",
        "$\\mathrm{PMI}(z;\\mathrm{lab}) = s(z,\\mathrm{lab}) - s(z,\\theta_0)$ (HR77)",
        fc="#FDF4FF", ec=C_PNK, title_fs=8.2, body_fs=7.2)
    box(8.92, 3.26, 3.54, 0.80, "4c. Score-Ascent Mode Hierarchy",
        "Modes of $p_t(z_t)$ across $t$ (Track 1 tree · Track 2 dynamics)",
        fc="#FFFBEB", ec=C_ORG, title_fs=8.2, body_fs=7.1)

    arrow(8.58, 5.26, 8.88, 5.50)
    arrow(8.58, 4.78, 8.88, 4.58)
    arrow(8.58, 4.25, 8.88, 3.68)

    # Theoretical Motivation Strip (concise citation of prior Cobweb <-> Diffusion theory)
    box(0.14, 3.06, 8.40, 0.68, "",
        "Why Diffusion? (Wang et al., 2026a,b):  Noise $t$ ↔ Abstraction Depth  ·  Modes of $p_t(z_t)$ ↔ Prototypes\n"
        "Integrated Denoising ↔ Category Utility (I-MMSE)  ·  Prior Anchor + $x_0$-Loss → Coarse-to-Fine Wave",
        fc="#F1F5F9", ec="#64748B", lw=1.2, body_fs=6.8)
    arrow(6.70, 3.76, 6.70, 3.86, "", col="#64748B")
    arrow(8.56, 3.40, 8.88, 3.56, "", col="#64748B")

    # ---- BOTTOM HALF (y = 0.08 .. 2.90): Physical Stimuli & Concrete Trial Prompts ----
    ax.text(0.14, 2.82, "(b) Naturalistic Physical Stimuli & Trial-by-Trial Experimental Prompts Across Both Tracks",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color=C_BLK)

    # Card 1: Track 1 Natural Categories (x = 0.14 .. 4.02)
    p1 = FancyBboxPatch((0.14, 0.08), 3.86, 2.56, boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.2)
    ax.add_patch(p1)
    ax.text(2.07, 2.55, "Track 1: ImageNet Taxonomy (Zero Labels)",
            ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_BLU)
    t1_ims = [
        ("Robin\n(Typical)", get_val_photos(meta, by_name, "robin", 1, 2)[0], C_BLU),
        ("Goldfinch\n(Typical)", get_val_photos(meta, by_name, "goldfinch", 1, 1)[0], C_BLU),
        ("Penguin\n(Atypical)", get_val_photos(meta, by_name, "king penguin", 1, 1)[0], C_VER),
        ("Ostrich\n(Atypical)", get_val_photos(meta, by_name, "ostrich", 1, 2)[0], C_VER),
    ]
    for i, (lbl, im, col) in enumerate(t1_ims):
        place_photo(im, 0.28 + i * 0.91, 1.38, 0.82, 0.82, ec=col, lw=1.8, caption=lbl, cap_c=col, cap_fs=6.4)
    pr1 = FancyBboxPatch((0.24, 0.17), 3.66, 0.72, boxstyle="round,pad=0.03,rounding_size=0.08",
                         facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9)
    ax.add_patch(pr1)
    ax.text(2.07, 0.83, "Task Prompt (Rosch 76 · Jolicoeur 84 · Tanaka 91):",
            ha="center", va="top", fontsize=6.7, fontweight="bold", color=C_BLK)
    ax.text(2.07, 0.60, "Given unseen photo $x$, compare basic vs. subordinate density.\nUnlabeled expertise: expose $\\theta_0$ to 1,500 dog or bird photos.",
            ha="center", va="top", fontsize=6.25, color="#334155", linespacing=1.28)

    # Card 2: Track 2A Varied ImageNet SM98 Case Study (x = 4.24 .. 8.54)
    p2 = FancyBboxPatch((4.24, 0.08), 4.30, 2.56, boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.2)
    ax.add_patch(p2)
    ax.text(6.39, 2.55, "Track 2A: Varied ImageNet (Fresh Photo / Trial)",
            ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_GRN)
    t2a_ims = [
        ("Cat A: Jeep\n(Typical)", get_val_photos(meta, by_name, "jeep", 1, 4)[0], C_BLU),
        ("Cat A: Schooner\n(EXCEPTION)", get_val_photos(meta, by_name, "schooner", 1, 1)[0], C_VER),
        ("Cat B: Boat\n(Typical)", get_val_photos(meta, by_name, "speedboat", 1, 1)[0], C_GRN),
        ("Cat B: Pickup\n(EXCEPTION)", get_val_photos(meta, by_name, "pickup", 1, 2)[0], C_VER),
    ]
    for i, (lbl, im, col) in enumerate(t2a_ims):
        place_photo(im, 4.41 + i * 1.02, 1.38, 0.84, 0.84, ec=col, lw=1.9 if col == C_VER else 1.5,
                    caption=lbl, cap_c=col, cap_fs=6.3)
    pr2 = FancyBboxPatch((4.34, 0.17), 4.10, 0.72, boxstyle="round,pad=0.03,rounding_size=0.08",
                         facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9)
    ax.add_patch(pr2)
    ax.text(6.39, 0.83, "Study / Test Trial Prompt (SM98 · HR77 · HV76):",
            ha="center", va="top", fontsize=6.7, fontweight="bold", color=C_BLK)
    ax.text(6.39, 0.60, "Study: Fresh photo (Schooner #1) + label Cat A → 2 Adam steps.\nTest: Unseen val photo (Schooner #2) → predict $p(\\text{Cat A}\\mid z)$.",
            ha="center", va="top", fontsize=6.25, color="#334155", linespacing=1.28)

    # Card 3: Track 2B Varied CelebA-6 Real Human Faces (x = 8.76 .. 12.46)
    p3 = FancyBboxPatch((8.76, 0.08), 3.70, 2.56, boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.2)
    ax.add_patch(p3)
    ax.text(10.61, 2.56, "Track 2B: Varied CelebA Faces (MS78 · SHJ)",
            ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_PNK)
    cf = np.load(CELEBA_6)
    c2i = {str(c): cf["images"][i] for i, c in enumerate(cf["codes"])}
    face_specs = [
        ("0000\nF·Yng\nNoAcc·Neut", "0000", "#475569"),
        ("0011\nF·Yng\nAcc·Smile", "0011", C_BLU),
        ("1011\nM·Yng\nAcc·Smile", "1011", C_BLU),
        ("1111\nM·Old\nAcc·Smile", "1111", C_VER),
    ]
    for i, (lbl, code, col) in enumerate(face_specs):
        place_photo(c2i[code], 8.91 + i * 0.87, 1.50, 0.76, 0.76, ec=col, lw=1.6, caption=lbl, cap_c="#1E293B", cap_fs=5.7)
    pr3 = FancyBboxPatch((8.86, 0.16), 3.50, 0.72, boxstyle="round,pad=0.03,rounding_size=0.08",
                         facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9)
    ax.add_patch(pr3)
    ax.text(10.61, 0.82, "Out-of-Domain Face Prompt (4 Binary Features):",
            ha="center", va="top", fontsize=6.6, fontweight="bold", color=C_BLK)
    ax.text(10.61, 0.59, "Code = (Sex, Age, Accessory, Smile) → unique celebrity/trial.\nStudy 9 faces (MS78) or 8/block (SHJ); test unseen faces.",
            ha="center", va="top", fontsize=6.15, color="#334155", linespacing=1.28)

    save(fig, "fig1_framework_and_prompts", tight=False)


# =============================================================================
# FIGURE 2: Track 1 Zero-Shot Natural Categories (2x2 full-width, Page 3)
# =============================================================================
def plot_fig2_track1():
    d = json.load(open(os.path.join(ROOT, "results", "track1_natural_rcg.json")))
    cb = json.load(open(os.path.join(ROOT, "results", "track1_cobweb_bridge.json")))
    fig, axs = plt.subplots(2, 2, figsize=(10.6, 4.65))

    # (a) Basic-level emergence + Corter-Gluck inset
    ax = axs[0, 0]
    curve = d["exp1_1_curve"]
    ts = [r["t"] for r in curve]
    ax.plot(ts, [r["ari_sub"] for r in curve], "-o", ms=3.0, color=C_SKY, label="RCG ARI: Subordinate")
    ax.plot(ts, [r["ari_basic"] for r in curve], "-s", ms=3.4, color=C_BLU, lw=2.1, label="RCG ARI: Basic")
    ax.plot(ts, [r["ari_sup"] for r in curve], "-^", ms=2.8, color=C_GRY, label="RCG ARI: Superordinate")
    ax.plot(ts, [r["CU_ho"] for r in curve], "--", color=C_VER, lw=2.0, label="Held-out CU $I_{\\mathrm{HO}}(Z;C)$")
    for fn, lbl, col in [("zw_basic_idiff.json", "Pixel Diff ARI (Basic)", C_GRN),
                         ("zw_basic_edm2.json", "SD-VAE Diff ARI (Basic)", C_PNK)]:
        fp = os.path.join(ROOT, "results", fn)
        if os.path.exists(fp):
            jd = json.load(open(fp))
            ax.plot(jd["t_ref"], jd["ari"]["basic"], ":", color=col, lw=1.4, label=lbl)
    ax.set_xlabel("Diffusion Noise Level $t$ (fine $\\rightarrow$ coarse)")
    ax.set_ylabel("ARI / Held-Out CU (nats/dim)")
    ax.set_title("(a) Emergent Hierarchy & Basic-Level Peak (Rosch 1976)")
    ax.set_xlim(0, 720); ax.set_ylim(-0.03, 0.92)
    ax.legend(loc="upper left", frameon=False, fontsize=6.5)

    gt = d["exp1_1_gt_levels"]
    ins = ax.inset_axes([0.62, 0.59, 0.35, 0.36])
    vals = [gt[k]["mean_pD"] * 1000 for k in ("subordinate", "basic", "superordinate")]
    ins.bar([0, 1, 2], vals, color=[C_SKY, C_BLU, C_GRY], width=0.58)
    ins.set_xticks([0, 1, 2]); ins.set_xticklabels(["Sub", "Basic", "Sup"])
    ins.set_title("Corter-Gluck $p(c)D(c)$", fontsize=6.6, pad=2)
    ins.set_ylabel("$\\times 10^{-3}$", fontsize=6.2)
    ins.tick_params(labelsize=6.3); ins.patch.set_alpha(0.92)

    # (b) Reconciling Rosch (1976) & Mace (2009)
    ax = axs[0, 1]
    mace = sorted(d["exp1_4_mace"], key=lambda r: r["t"])
    tm = [r["t"] for r in mace]
    ax.plot(tm, [r["acc2_basic"] for r in mace], "-s", ms=3.2, color=C_BLU, lw=2.1, label="Verify (Prototype): Basic")
    ax.plot(tm, [r["acc2_sub"] for r in mace], "-o", ms=2.6, color=C_SKY, label="Verify (Prototype): Subordinate")
    ax.plot(tm, [r["acc2_sup"] for r in mace], "-^", ms=2.6, color=C_GRY, label="Verify (Prototype): Superordinate")
    ax.plot(ts, [r["nn_sup"] for r in curve], "--", color=C_VER, lw=1.9, label="Nearest-Mode (Macé): Superord.")
    ax.plot(ts, [r["nn_basic"] for r in curve], "--", color=C_ORG, lw=1.6, label="Nearest-Mode (Macé): Basic")
    ax.invert_xaxis()
    ax.set_xlabel("Reverse Denoising Time $t$ (coarse/fast $\\rightarrow$ fine/slow)")
    ax.set_ylabel("Accuracy")
    ax.set_title("(b) Reconciling Rosch (1976) & Macé et al. (2009)")
    ax.set_ylim(0.35, 1.02)
    ax.legend(loc="lower right", frameon=False, fontsize=6.8)

    # (c) Case Study 1a: Jolicoeur Atypical Entry-Level Shift + Rosch 75 Inset
    ax = axs[1, 0]
    jgk = d["exp1_3_jolicoeur"]
    sps = ["bald eagle", "robin", "goldfinch", "king penguin", "ostrich", "flamingo"]
    gaps = [jgk[s]["sub_minus_basic_pmi"] for s in sps]
    merges = [jgk[s]["merged_with_other_birds_by_t"]["500"] for s in sps]
    bar_c = [C_BLU if jgk[s]["group"] == "typical" else C_VER for s in sps]
    x = np.arange(len(sps))
    ax.bar(x - 0.18, gaps, width=0.35, color=bar_c, label="Sub $-$ Basic PMI gap")
    ax.bar(x + 0.18, merges, width=0.35, color=C_SKY, alpha=0.88, hatch="//", edgecolor=C_BLK, lw=0.5,
           label="Merged w/ birds ($t=500$)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Eagle\n(typ)", "Robin\n(typ)", "Finch\n(typ)", "Penguin\n(atyp)", "Ostrich\n(atyp)", "Flamingo\n(atyp)"], fontsize=7.3)
    ax.set_ylabel("PMI Gap / Merge Fraction")
    ax.set_ylim(0, 0.88)
    ax.set_title("(c) Case Study: Typical vs. Atypical Birds (Jolicoeur 1984)")
    ax.axvline(2.5, color=C_GRY, ls=":", lw=1.1)
    ax.legend(loc="upper right", frameon=False, fontsize=6.7)

    veh = d["exp1_2_typicality"]["vehicle"]
    ins2 = ax.inset_axes([0.11, 0.54, 0.36, 0.36])
    vnames = veh["names"]
    hx = [-veh["human_ratings"][k] for k in vnames]
    my = [veh["scores_t500"][k] for k in vnames]
    ins2.scatter(hx, my, color=C_BLU, s=16)
    for k, xi, yi in zip(vnames, hx, my):
        if k in ("car", "truck", "boat", "two_wheeler"):
            ins2.annotate(k.replace("two_wheeler", "bike"), (xi, yi), fontsize=5.8, xytext=(2, 1), textcoords="offset points")
    ins2.set_title(f"Vehicle Typ. ($\\rho={veh['clean_z_rho']:.2f}$)", fontsize=6.4, pad=2)
    ins2.set_xlabel("Human (Rosch 75)", fontsize=5.8); ins2.set_ylabel("RDM", fontsize=5.8)
    ins2.tick_params(labelsize=5.6); ins2.patch.set_alpha(0.92)

    # (d) Case Study 1b: 3-Seed Unlabeled Expertise Crossover
    ax = axs[1, 1]
    ms = cb["exp1_5_multiseed_expertise"]
    models = ["novice", "dog_expert", "bird_expert"]
    mlbls = ["Novice\n(Base RCG)", "Dog-Expert\n(Unlabeled, 3s)", "Bird-Expert\n(Unlabeled, 3s)"]
    x = np.arange(len(models))
    w = 0.34
    dog_v = [ms[m]["dog"]["sub_ver_550"]["mean"] if isinstance(ms[m]["dog"]["sub_ver_550"], dict) else ms[m]["dog"]["sub_ver_550"] for m in models]
    dog_se = [ms[m]["dog"]["sub_ver_550"]["se"] if isinstance(ms[m]["dog"]["sub_ver_550"], dict) else 0.0 for m in models]
    bird_v = [ms[m]["bird"]["sub_ver_550"]["mean"] if isinstance(ms[m]["bird"]["sub_ver_550"], dict) else ms[m]["bird"]["sub_ver_550"] for m in models]
    bird_se = [ms[m]["bird"]["sub_ver_550"]["se"] if isinstance(ms[m]["bird"]["sub_ver_550"], dict) else 0.0 for m in models]
    dog_sep = [ms[m]["dog"]["sep500"]["mean"] if isinstance(ms[m]["dog"]["sep500"], dict) else ms[m]["dog"]["sep500"] for m in models]
    bird_sep = [ms[m]["bird"]["sep500"]["mean"] if isinstance(ms[m]["bird"]["sep500"], dict) else ms[m]["bird"]["sep500"] for m in models]
    ax.bar(x - w / 2, dog_v, yerr=dog_se, capsize=2.8, width=w, color=C_ORG, label="Held-out Dogs (Sub. Ver. @ $t=550$)")
    ax.bar(x + w / 2, bird_v, yerr=bird_se, capsize=2.8, width=w, color=C_GRN, label="Held-out Birds (Sub. Ver. @ $t=550$)")
    for i, (dv, dse, bv, bse, ds, bs) in enumerate(zip(dog_v, dog_se, bird_v, bird_se, dog_sep, bird_sep)):
        ax.text(i - w / 2, dv + dse + 0.015, f"{dv:.2f}\n(sep {ds:.1f})", ha="center", va="bottom", fontsize=6.6)
        ax.text(i + w / 2, bv + bse + 0.015, f"{bv:.2f}\n(sep {bs:.1f})", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x); ax.set_xticklabels(mlbls)
    ax.set_ylim(0.40, 1.18)
    ax.set_ylabel("Coarse Sub. Verification ($t=550$)")
    ax.set_title("(d) Case Study: Unlabeled Expertise (Tanaka & Taylor 1991)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.7)

    save(fig, "fig2_track1_taxonomy")


# =============================================================================
# FIGURE 3: Track 2A Case Study — SM98 Transition, Wave & Modes (Page 4)
# =============================================================================
def plot_fig3_sm98(meta, by_name):
    d = json.load(open(os.path.join(ROOT, "results", "track2_imagenet_suite.json")))["exp2_1_sm98"]
    s1 = _load_step1_rdm()
    if s1 and "exp2_1_sm98" in s1:
        for k in ("rdm_nls", "rdm_ls", "rdm_shuf", "rdm_untrained"):
            if k in s1["exp2_1_sm98"]:
                d[k] = s1["exp2_1_sm98"][k]
    segs = np.arange(1, 11)
    fig, axs = plt.subplots(2, 2, figsize=(10.6, 4.65))

    # (a) End-to-End RDM vs Controls
    ax = axs[0, 0]
    for key, lbl, col, ls in [("rdm_nls", "RDM NLS: Typical", C_BLU, "-"),
                              ("rdm_ls", "RDM LS Control", C_GRN, "--"),
                              ("rdm_shuf", "RDM Shuffled", C_GRY, ":")]:
        m, ci = np.array(d[key]["typ"]["mean"]), np.array(d[key]["typ"]["ci95"])
        ax.plot(segs, m, ls, color=col, label=lbl)
        ax.fill_between(segs, m - ci, m + ci, color=col, alpha=0.14)
    m, ci = np.array(d["rdm_nls"]["exc"]["mean"]), np.array(d["rdm_nls"]["exc"]["ci95"])
    ax.plot(segs, m, "-^", ms=4.2, color=C_VER, lw=2.1, label="RDM NLS: Exception")
    ax.fill_between(segs, m - ci, m + ci, color=C_VER, alpha=0.18)
    ax.plot(segs, d["rdm_untrained"]["exc"]["mean"], "-.", color=C_PNK, lw=1.5, label="Untrained Prior (Exc)")
    ax.axhline(0.5, color=C_BLK, ls=":", lw=0.8, alpha=0.6)
    ax.set_xlabel("Training Segment (4 blocks/seg)"); ax.set_ylabel("Held-Out Val Accuracy")
    ax.set_title("(a) End-to-End RDM on Varied ImageNet SM98 ($N=16$)")
    ax.set_ylim(0.32, 1.05)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.67), frameon=True, framealpha=0.92, edgecolor="none", fontsize=6.4, ncol=2)

    # (b) Matched Baselines
    ax = axs[0, 1]
    for key, lbl, col in [("cobweb", "Continuous Cobweb", C_BLU),
                          ("mlp", "Discriminative MLP", C_VER),
                          ("gcm", "GCM (Exemplar)", C_GRN),
                          ("prototype", "Prototype", C_ORG)]:
        ax.plot(segs, d[key]["typ"]["mean"], "-", color=col, alpha=0.42, lw=1.2)
        ax.plot(segs, d[key]["exc"]["mean"], "-^", ms=3.8, color=col, lw=1.9, label=f"{lbl} (Exc)")
    ax.axhline(0.5, color=C_BLK, ls=":", lw=0.8, alpha=0.6)
    ax.set_xlabel("Training Segment"); ax.set_ylabel("Held-Out Val Acc (faint=Typ, bold=Exc)")
    ax.set_title("(b) Reference Models on Same 256-d Embeddings")
    ax.set_ylim(0.32, 1.04)
    ax.legend(loc="lower right", frameon=True, framealpha=0.90, edgecolor="none", fontsize=6.8, ncol=2)

    # (c) Coarse-to-Fine Learning Wave inside One RDM
    ax = axs[1, 0]
    pt = d["rdm_nls"]["per_t"]
    ts = pt["ts"]; pt_t = np.array(pt["typ"]); pt_e = np.array(pt["exc"])
    for tv, col, lbl in [(700, C_BLU, "$t=700$ (Coarse Prototype)"),
                         (500, C_GRN, "$t=500$ (Mid Basic/Sub)"),
                         (400, C_VER, "$t=400$ (Fine Subordinate)")]:
        i = ts.index(tv)
        ax.plot(segs, pt_t[:, i], "--", color=col, lw=1.3, alpha=0.65)
        ax.plot(segs, pt_e[:, i], "-o", ms=3.4, color=col, lw=1.9, label=f"{lbl} (Exc)")
    ax.axhline(0.5, color=C_BLK, ls=":", lw=0.8, alpha=0.6)
    ax.set_xlabel("Training Segment"); ax.set_ylabel("Band-Restricted Acc (dashed=Typ)")
    ax.set_title("(c) Coarse-to-Fine Wave Inside One Unsplit Network")
    ax.set_ylim(0.28, 1.04)
    ax.legend(loc="upper left", frameon=True, framealpha=0.90, edgecolor="none", fontsize=6.7)

    # (d) Case Study: Dynamic Mode Reorganization of Held-Out Schooner Exception
    ax = axs[1, 1]
    dm = d["rdm_nls"]["dynamic_modes_t500"]
    sgs = [1, 5, 10]; x = np.arange(len(sgs))
    own = [dm[str(s)]["exc_to_own"] for s in sgs]
    oth = [dm[str(s)]["exc_to_other"] for s in sgs]
    w = 0.34
    ax.bar(x - w / 2, own, width=w, color=C_BLU, label="Dist to OWN Cat. Mode")
    ax.bar(x + w / 2, oth, width=w, color=C_VER, label="Dist to OTHER Cat. Mode")
    for i, (o1, o2) in enumerate(zip(own, oth)):
        ax.text(i, max(o1, o2) + 0.10, f"gap {o2 - o1:+.2f}", ha="center", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["Seg 1\n(Opposing Basin)", "Seg 5\n(Crossover)", "Seg 10\n(Own Mode)"])
    ax.set_ylabel("Mode Distance @ $t=500$ (lower = closer)")
    ax.set_ylim(0, 6.5)
    ax.set_title("(d) Case Study: Exception Mode Reorganization ($t=500$)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.8)

    # Clean real Schooner photo badge in clear upper-center headroom
    sch = get_val_photos(meta, by_name, "schooner", 1, 3, res=112)[0]
    ins_s = ax.inset_axes([0.55, 0.74, 0.13, 0.22])
    ins_s.imshow(sch); ins_s.set_xticks([]); ins_s.set_yticks([])
    for sp in ins_s.spines.values():
        sp.set_visible(True); sp.set_edgecolor(C_VER); sp.set_linewidth(1.5)
    ins_s.set_title("Held-out Schooner", fontsize=5.8, color=C_VER, pad=2)

    save(fig, "fig3_sm98_case_study")


# =============================================================================
# FIGURE 4: Consolidated Track 2 Breadth — HR77, HV76, MS78, SHJ (Page 5)
# =============================================================================
def plot_fig4_breadth():
    in_full = json.load(open(os.path.join(ROOT, "results", "track2_imagenet_suite.json")))
    ce_full = json.load(open(os.path.join(ROOT, "results", "track2_celeba_suite.json")))
    hr, hv = in_full["exp2_2_hr77"], in_full["exp2_3_hv76"]
    ms, shj = ce_full["exp2_4a_ms78_exp2"], ce_full["exp2_4b_shj"]
    s1 = _load_step1_rdm()
    if s1:
        hr["rdm"] = s1["exp2_2_hr77"]; hv["rdm"] = s1["exp2_3_hv76"]
        ms["rdm"] = s1["exp2_4a_ms78_exp2"]; shj["rdm"] = s1["exp2_4b_shj"]

    models = ["rdm", "cobweb", "gcm", "prototype", "mlp"]
    mlbls = ["RDM\n(E2E)", "Cobweb\n(Cont.)", "GCM", "Proto", "MLP\n(Disc.)"]
    fig, axs = plt.subplots(2, 2, figsize=(10.6, 4.65))
    x = np.arange(len(models))

    # (a) HR77 Frequency Dissociation
    ax = axs[0, 0]
    ax.bar(x - 0.18, [hr[m]["freq_rec_z"] for m in models], width=0.34, color=C_GRN, label="Recognition PMI Freq. ($z$)")
    ax.bar(x + 0.18, [hr[m]["freq_cls_diff"] for m in models], width=0.34, color=C_ORG, label="Classification Freq. ($\\Delta P$)")
    ax.axhline(0, color=C_BLK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(mlbls)
    ax.set_ylim(-0.05, 2.75); ax.set_ylabel("10$\\times$ minus 1$\\times$ Effect")
    ax.set_title("(a) HR77 Frequency Dissociation (ImageNet, $N=24$)")
    ax.legend(loc="upper right", frameon=False, fontsize=6.7)
    ax.text(0.02, 0.90, "RDM Cls: Unseen (.411) > 1× (.394)", transform=ax.transAxes,
            fontsize=6.6, color=C_BLU, fontweight="bold")

    # (b) HV76 Category Size (3, 6, 9) + Distortion Gradient annotation
    ax = axs[0, 1]
    w = 0.25
    for off, key, col, lbl in [(-w, "size3", C_SKY, "Size 3"),
                               (0, "size6", C_BLU, "Size 6"),
                               (w, "size9", C_GRN, "Size 9")]:
        vals = [hv[m][key]["mean"] for m in models]
        cis = [hv[m][key]["ci95"] for m in models]
        ax.bar(x + off, vals, width=w, yerr=cis, color=col, capsize=2, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(mlbls)
    ax.set_ylim(0, 1.24); ax.set_ylabel("Transfer Accuracy on Unseen Val")
    ax.set_title("(b) HV76 Category Size & Distortion (ImageNet, $N=24$)")
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=6.7)
    ax.text(0.98, 0.91, "Distortion Low > High:\nRDM .721>.581 | Cobweb .727>.573",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.3, color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))

    # (c) MS78 Exp 2 on Varied Real Human Faces
    ax = axs[1, 0]
    ms_h = pd.read_csv(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv"), dtype={"Item": str})
    aconf = {r.Item: (r.Rating if r.Category == "A" else 7 - r.Rating) for r in ms_h.itertuples()}
    order = sorted(aconf.keys(), key=lambda k: aconf[k])
    xs = np.arange(len(order))
    h_vals = [(aconf[k] - 1.0) / 5.0 for k in order]
    ax.plot(xs, h_vals, "k--o", ms=3.5, lw=1.4, label="Human (Medin & Schaffer 78)")
    for key, lbl, col in [("rdm", f"End-to-End RDM ($\\rho={ms['rdm']['spearman_human']:.2f}$, Cobweb $r=.991$)", C_BLU),
                          ("cobweb", f"Continuous Cobweb ($\\rho={ms['cobweb']['spearman_human']:.2f}$)", C_GRN)]:
        vals = [ms[key]["pA_items"][k]["mean"] for k in order]
        cis = [ms[key]["pA_items"][k]["ci95"] for k in order]
        ax.errorbar(xs, vals, yerr=cis, fmt="-s", ms=3.2, capsize=2, color=col, label=lbl)
    ax.set_xticks(xs); ax.set_xticklabels(order, fontsize=7.0)
    ax.set_xlabel("MS78 Item (ordered by human Category A confidence)")
    ax.set_ylabel("P(Category A) / Normalized Rating")
    ax.set_title("(c) Case Study: MS78 Exp. 2 on Varied CelebA Faces ($N=24$)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.6)

    # (d) SHJ Learning Curves on Varied Real Faces
    ax = axs[1, 1]
    blks = np.arange(2, 25, 2)
    for tk, lbl, col in [("shj_type1", "Type I", C_BLU),
                         ("shj_type4", "Type IV", C_GRN),
                         ("shj_type2", "Type II", C_VER),
                         ("shj_type6", "Type VI", C_ORG)]:
        m = shj["rdm"][tk]["curve"]["mean"]
        ax.plot(blks, m, color=col, lw=1.9, label=f"RDM {lbl} (err={shj['rdm'][tk]['error_sum']:.1f})")
    ax.axhline(0.5, color=C_BLK, ls=":", lw=0.8, alpha=0.6)
    ax.set_xlabel("Training Block (24 blocks $\\times$ 16 varied real faces)")
    ax.set_ylabel("Held-Out Val Accuracy")
    ax.set_title("(d) Case Study: SHJ Ordering on Holistic Faces ($N=12$)")
    ax.set_ylim(0.45, 0.90)
    ax.legend(loc="upper left", frameon=False, fontsize=7.0, ncol=2)

    save(fig, "fig4_track2_breadth")


# =============================================================================
# FIGURE 5: Visual Diffusion Story + Adaptation Ablation + SHJ Control (Page 6)
# =============================================================================
def plot_fig5_visual_story(meta, by_name):
    sd = json.load(open(os.path.join(ROOT, "results", "shj_separable_vs_integral.json")))
    lora = json.load(open(os.path.join(ROOT, "results", "track2_step1_lora_k2_x0norm.json")))
    dft = json.load(open(os.path.join(ROOT, "results", "track2_step1_direct_ft_x0norm.json")))
    emb = json.load(open(os.path.join(ROOT, "results", "track2_step1_emb_only_x0norm.json")))

    fig = plt.figure(figsize=(11.4, 3.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.65, 1.0, 0.95], wspace=0.28)

    # ---- (a) Visual Story: Real Photos Merging Across RCG's Unconditional Noise Hierarchy ----
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10.4); ax.set_ylim(0, 5.25)
    ax.axis("off")
    ax.set_title("(a) Emergent Concept Hierarchy in Unconditional RCG", fontsize=8.9, fontweight="bold", pad=5)

    def slim_arrow(x1, y1, x2, y2, col="#64748B", lw=1.25):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.5,head_width=2.5",
                              color=col, linewidth=lw)
        ax.add_patch(arr)

    # Left noise-level rail
    slim_arrow(0.78, 0.70, 0.78, 4.78, col="#475569", lw=1.35)
    ax.text(0.32, 4.60, "$t\\!=\\!700$\nRoot", ha="center", va="center", fontsize=6.2, color="#334155", fontweight="bold")
    ax.text(0.32, 2.86, "$t\\!=\\!500$\nBasic", ha="center", va="center", fontsize=6.2, color=C_BLU, fontweight="bold")
    ax.text(0.32, 1.12, "$t\\!=\\!400$\nSub.", ha="center", va="center", fontsize=6.2, color=C_GRN, fontweight="bold")

    # Top Root Node (t=700, 1 mode)
    root_p = FancyBboxPatch((2.65, 4.35), 5.85, 0.62, boxstyle="round,pad=0.04,rounding_size=0.14",
                            facecolor="#F1F5F9", edgecolor="#475569", lw=1.3)
    ax.add_patch(root_p)
    ax.text(5.575, 4.66, "Global Visual Prior ($t=700$, 1 mode)", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_BLK)

    # Middle Basic Tier (t=500-550)
    mid_boxes = [
        (1.04, 2.50, 2.74, 0.72, "Shared 'Bird' Basin\n(30–40% typ. merge)", "#EFF6FF", C_BLU),
        (3.96, 2.50, 1.38, 0.72, "Penguin\n(0% mrg)", "#FFF7ED", C_VER),
        (5.52, 2.50, 1.38, 0.72, "Ostrich\n(0% mrg)", "#FFF7ED", C_VER),
        (7.08, 2.50, 1.48, 0.72, "Car Basin\n(SM98 A)", "#F0FDF4", C_GRN),
        (8.74, 2.50, 1.54, 0.72, "Boat Basin\n(SM98 Exc)", "#FDF4FF", C_PNK),
    ]
    for bx, by, bw, bh, lbl, fc, ec in mid_boxes:
        p = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.03,rounding_size=0.12",
                           facecolor=fc, edgecolor=ec, lw=1.3)
        ax.add_patch(p)
        ax.text(bx + bw / 2, by + bh / 2, lbl, ha="center", va="center", fontsize=5.45, fontweight="bold", color=ec, linespacing=1.18)
        slim_arrow(bx + bw / 2, by + bh + 0.05, 5.575, 4.30, col="#94A3B8", lw=1.05)

    # Bottom Subordinate Tier (t=400): 6 crisp real photos!
    sub_items = [
        (1.16, "Robin",      get_val_photos(meta, by_name, "robin", 1, 2, res=112)[0],        C_BLU, 2.15),
        (2.54, "Goldfinch",  get_val_photos(meta, by_name, "goldfinch", 1, 1, res=112)[0],    C_BLU, 2.68),
        (4.07, "Penguin",    get_val_photos(meta, by_name, "king penguin", 1, 1, res=112)[0], C_VER, 4.63),
        (5.63, "Ostrich",    get_val_photos(meta, by_name, "ostrich", 1, 2, res=112)[0],      C_VER, 6.19),
        (7.26, "Sports Car", get_val_photos(meta, by_name, "sports car", 1, 0, res=112)[0],   C_GRN, 7.82),
        (8.94, "Schooner",   get_val_photos(meta, by_name, "schooner", 1, 1, res=112)[0],     C_PNK, 9.50),
    ]
    for sx, lbl, im, col, target_x in sub_items:
        iax = ax.inset_axes([sx / 10.4, 0.54 / 5.25, 1.12 / 10.4, 1.12 / 5.25])
        iax.imshow(im); iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(col); sp.set_linewidth(1.5)
        ax.text(sx + 0.56, 0.42, lbl, ha="center", va="top", fontsize=6.0, color=col, fontweight="bold")
        slim_arrow(sx + 0.56, 1.72, target_x, 2.45, col=col, lw=1.25)

    # ---- (b) Adaptation Capacity Ablation (How Little Adaptation Is Needed?) ----
    ax = fig.add_subplot(gs[0, 1])
    metrics = ["SM98\nExc", "HV76\nLow", "HV76\nSz 9", "MS78\n($\\rho$)"]
    v_emb = [emb["exp2_1_sm98"]["rdm_nls"]["exc"]["mean"][-1], emb["exp2_3_hv76"]["low_dist"]["mean"],
             emb["exp2_3_hv76"]["size9"]["mean"], emb["exp2_4a_ms78_exp2"]["spearman_human"]]
    v_dft = [dft["exp2_1_sm98"]["rdm_nls"]["exc"]["mean"][-1], dft["exp2_3_hv76"]["low_dist"]["mean"],
             dft["exp2_3_hv76"]["size9"]["mean"], dft["exp2_4a_ms78_exp2"]["spearman_human"]]
    v_lor = [lora["exp2_1_sm98"]["rdm_nls"]["exc"]["mean"][-1], lora["exp2_3_hv76"]["low_dist"]["mean"],
             lora["exp2_3_hv76"]["size9"]["mean"], lora["exp2_4a_ms78_exp2"]["spearman_human"]]
    x = np.arange(len(metrics)); w = 0.25
    ax.bar(x - w, v_emb, width=w, color=C_SKY, label="Emb-Only (0.0004%)")
    ax.bar(x,     v_dft, width=w, color=C_GRN, label="Direct-FT (0 added)")
    ax.bar(x + w, v_lor, width=w, color=C_BLU, label="LoRA $r\\!=\\!2$ (0.26%)")
    ax.axhline(0.5, color=C_BLK, ls=":", lw=0.8, alpha=0.6)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=7.2)
    ax.set_ylim(0.35, 1.12); ax.set_ylabel("Accuracy / Correlation")
    ax.set_title("(b) Adaptation Capacity Ablation", fontsize=9.0, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=6.2, ncol=1)

    # ---- (c) Separable 3-Bit vs. Integral Holistic Face SHJ Control ----
    ax = fig.add_subplot(gs[0, 2])
    sep, intg = sd["separable_3bit"], sd["integral_celeba"]["varied_faces"]
    lbls = ["Proto\n(iso)", "Proto\n(+Attn)", "GCM\n(iso)", "GCM\n(+Attn)"]
    keys = ["proto_iso", "proto_attn", "gcm_iso", "gcm_attn"]
    ik = ["prototype_iso", "prototype_attn", "gcm_iso", "gcm_attn"]
    x2 = np.arange(len(lbls))
    ax.bar(x2 - 0.19, [sep[k]["II"] - sep[k]["IV"] for k in keys], width=0.36, color=C_BLU, label="Separable 3-bit")
    ax.bar(x2 + 0.19, [intg[k]["II"] - intg[k]["IV"] for k in ik], width=0.36, color=C_VER, label="Integral Faces (256-d)")
    ax.axhline(0, color=C_BLK, lw=0.9)
    ax.axhspan(-1.3, 0.0, color=C_GRN, alpha=0.09)
    ax.text(-0.35, -0.78, "Human II < IV", ha="left", va="center", fontsize=6.7, color=C_GRN, fontweight="bold")
    ax.set_xticks(x2); ax.set_xticklabels(lbls, fontsize=7.2)
    ax.set_ylim(-1.15, 4.0); ax.set_ylabel("Type II $-$ Type IV Error")
    ax.set_title("(c) Holistic Face SHJ Diagnosis", fontsize=9.0, fontweight="bold")
    ax.legend(loc="upper right", frameon=False, fontsize=6.4)

    save(fig, "fig5_visual_story_and_ablation", tight=False)


def main():
    meta = np.load(os.path.join(TAXO, "meta.npz"))
    classes = json.load(open(os.path.join(TAXO, "classes.json")))
    by_name = {c["name"]: c for c in classes}

    plot_fig1_framework(meta, by_name)
    plot_fig2_track1()
    plot_fig3_sm98(meta, by_name)
    plot_fig4_breadth()
    plot_fig5_visual_story(meta, by_name)


if __name__ == "__main__":
    main()
