"""Generate publication-grade visual figures for CogSci 2027 + base64 thumbnails for the interactive blog:
  1. figures/cogsci27_e2e/fig0_stimuli_regime.{pdf,png}
     Real physical photographs from all three naturalistic regimes:
       (a) Track 1: ImageNet Roschian taxonomy + Jolicoeur typical vs. atypical birds
       (b) Track 2A: Varied ImageNet SM98 (Category A: 6 Cars + 1 Boat exception; Category B: 6 Boats + 1 Land exception)
       (c) Track 2B: Varied CelebA-6 real human faces mapped to classic binary codes (MS78 / SHJ)
  2. figures/cogsci27_e2e/fig0_architecture_diagram.{pdf,png}
     Clean vector architecture diagram of the End-to-End RDM Proxy & Cobweb <-> Diffusion neurosymbolic bridge.
  3. Optionally writes resized base64 JPEG thumbnails JSON for self-contained HTML artifact embedding.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "figures", "cogsci27_e2e")
os.makedirs(OUT, exist_ok=True)
TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
IN_VAL = "/coc/dataset/ImageNet/ILSVRC2012/val"

plt.rcParams.update({
    "font.size": 8,
    "pdf.fonttype": 42,
    "figure.dpi": 220,
})


def load_crop(path: str, res: int = 160) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    s = res / min(im.size)
    im = im.resize((max(res, round(im.size[0] * s)), max(res, round(im.size[1] * s))), Image.BICUBIC)
    l, t = (im.size[0] - res) // 2, (im.size[1] - res) // 2
    return np.asarray(im.crop((l, t, l + res, t + res)))


def arr_to_b64(arr: np.ndarray, size: int = 112, quality: int = 78) -> str:
    im = Image.fromarray(arr).resize((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    meta = np.load(os.path.join(TAXO, "meta.npz"))
    classes = json.load(open(os.path.join(TAXO, "classes.json")))
    by_name = {c["name"]: c for c in classes}

    def get_val_photos(cname: str, k: int = 1, offset: int = 0) -> list[np.ndarray]:
        c = by_name[cname]
        pool = np.flatnonzero((meta["class_idx"] == c["index"]) & (meta["split"] == 1))
        picks = pool[offset:offset + k]
        return [load_crop(os.path.join(IN_VAL, str(meta["filename"][i])), 160) for i in picks]

    # ---- 1. Gather real ImageNet val photos ----
    # Track 1: Birds (typical vs atypical) & Dogs/Vehicles
    t1_birds = [
        ("Robin\n(Typical)", get_val_photos("robin", 1, 2)[0], "#0072B2"),
        ("Goldfinch\n(Typical)", get_val_photos("goldfinch", 1, 1)[0], "#0072B2"),
        ("Bald Eagle\n(Typical)", get_val_photos("bald eagle", 1, 0)[0], "#0072B2"),
        ("King Penguin\n(Atypical)", get_val_photos("king penguin", 1, 1)[0], "#D55E00"),
        ("Ostrich\n(Atypical)", get_val_photos("ostrich", 1, 2)[0], "#D55E00"),
        ("Flamingo\n(Atypical)", get_val_photos("flamingo", 1, 0)[0], "#D55E00"),
    ]
    t1_dogs = [
        ("G. Shepherd", get_val_photos("German shepherd", 1, 1)[0]),
        ("Beagle", get_val_photos("beagle", 1, 2)[0]),
        ("Golden Retr.", get_val_photos("golden retriever", 1, 0)[0]),
        ("Husky", get_val_photos("Siberian husky", 1, 1)[0]),
    ]

    # Track 2A: Varied ImageNet SM98 (Category A: 6 Cars + 1 Boat exc; Category B: 6 Boats + 1 Land exc)
    sm98_A = [
        ("Sports Car", get_val_photos("sports car", 1, 0)[0], False),
        ("Jeep", get_val_photos("jeep", 1, 4)[0], False),
        ("Cab", get_val_photos("cab", 1, 2)[0], False),
        ("Limousine", get_val_photos("limousine", 1, 3)[0], False),
        ("Convertible", get_val_photos("convertible", 1, 1)[0], False),
        ("Minivan", get_val_photos("minivan", 1, 0)[0], False),
        ("Schooner\n(EXCEPTION)", get_val_photos("schooner", 1, 1)[0], True),
    ]
    sm98_B = [
        ("Canoe", get_val_photos("canoe", 1, 0)[0], False),
        ("Speedboat", get_val_photos("speedboat", 1, 1)[0], False),
        ("Catamaran", get_val_photos("catamaran", 1, 0)[0], False),
        ("Yawl", get_val_photos("yawl", 1, 1)[0], False),
        ("Lifeboat", get_val_photos("lifeboat", 1, 0)[0], False),
        ("Container", get_val_photos("container ship", 1, 1)[0], False),
        ("Pickup\n(EXCEPTION)", get_val_photos("pickup", 1, 2)[0], True),
    ]
    varied_schooner = get_val_photos("schooner", 4, 3)

    # Track 2B: Varied CelebA-6 real human faces (160px extracted from parquet)
    celeba_specs = [
        ("0000\nF·Yng·NoAcc·Neut", "0000"),
        ("0001\nF·Yng·NoAcc·Smil", "0001"),
        ("0011\nF·Yng·Acc·Smil",   "0011"),
        ("1000\nM·Yng·NoAcc·Neut", "1000"),
        ("1011\nM·Yng·Acc·Smil",   "1011"),
        ("1111\nM·Old·Acc·Smil",   "1111"),
    ]
    cf = np.load("/nethome/ksingara3/.gemini/antigravity/brain/c755cdbe-3468-4bb2-b000-255d51451262/scratch/celeba_6faces.npz")
    code_to_img = {str(c): cf["images"][i] for i, c in enumerate(cf["codes"])}
    celeba_imgs = [(lbl, code_to_img[code]) for lbl, code in celeba_specs]

    # ==========================================================================
    # FIGURE 0A: Publication Real-Photograph Stimuli Showcase (fig0_stimuli_regime)
    # ==========================================================================
    fig = plt.figure(figsize=(10.5, 8.2))

    # Row 0: Track 1 (Jolicoeur Typical vs Atypical Birds + Dog Subordinates)
    fig.text(0.045, 0.966, "(a) Track 1 — Natural Categories (ImageNet Val): Typical vs. Atypical Birds (Jolicoeur et al. 1984)",
             fontsize=9.5, fontweight="bold", color="#0F172A")
    gs_a = fig.add_gridspec(1, 7, top=0.910, bottom=0.752, left=0.045, right=0.985, wspace=0.12)
    for i, (lbl, im, col) in enumerate(t1_birds):
        ax = fig.add_subplot(gs_a[0, i])
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(2.0)
        ax.set_title(lbl, fontsize=7.6, color=col, pad=4)
    ax_d = fig.add_subplot(gs_a[0, 6])
    quad = np.vstack([np.hstack([t1_dogs[0][1], t1_dogs[1][1]]), np.hstack([t1_dogs[2][1], t1_dogs[3][1]])])
    ax_d.imshow(quad); ax_d.set_xticks([]); ax_d.set_yticks([])
    for sp in ax_d.spines.values():
        sp.set_edgecolor("#009E73"); sp.set_linewidth(2.0)
    ax_d.set_title("Dog Subordinates\n(Expertise Pool)", fontsize=7.4, color="#009E73", pad=4)

    # Row 1 & Row 2: Track 2A Varied ImageNet SM98 (Cat A & Cat B)
    fig.text(0.045, 0.706, "(b) Track 2A — Varied ImageNet SM98: Cat A (6 Typical Cars + 1 Boat Exception) vs. Cat B (6 Typical Boats + 1 Land Exception)",
             fontsize=9.5, fontweight="bold", color="#0F172A")
    gs_b1 = fig.add_gridspec(1, 7, top=0.650, bottom=0.492, left=0.045, right=0.985, wspace=0.12)
    for i, (lbl, im, is_exc) in enumerate(sm98_A):
        ax = fig.add_subplot(gs_b1[0, i])
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        col = "#D55E00" if is_exc else "#0072B2"
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(2.4 if is_exc else 1.5)
        ax.set_title(lbl, fontsize=7.4, color=col, fontweight="bold" if is_exc else "normal", pad=3.5)
        if i == 0:
            ax.set_ylabel("Cat A", fontsize=8.5, fontweight="bold", color="#0072B2")

    gs_b2 = fig.add_gridspec(1, 7, top=0.432, bottom=0.274, left=0.045, right=0.985, wspace=0.12)
    for i, (lbl, im, is_exc) in enumerate(sm98_B):
        ax = fig.add_subplot(gs_b2[0, i])
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        col = "#D55E00" if is_exc else "#009E73"
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(2.4 if is_exc else 1.5)
        ax.set_title(lbl, fontsize=7.4, color=col, fontweight="bold" if is_exc else "normal", pad=3.5)
        if i == 0:
            ax.set_ylabel("Cat B", fontsize=8.5, fontweight="bold", color="#009E73")

    # Row 3: Track 2B Varied CelebA-6 Real Faces + Varied-Trial Showcase
    fig.text(0.045, 0.230, "(c) Track 2B — Varied CelebA-6 Real Human Faces (MS78 / SHJ Binary Codes) & Fresh-Photo Trial Variation",
             fontsize=9.5, fontweight="bold", color="#0F172A")
    gs_c = fig.add_gridspec(1, 7, top=0.174, bottom=0.016, left=0.045, right=0.985, wspace=0.12)
    for i, (lbl, im) in enumerate(celeba_imgs):
        ax = fig.add_subplot(gs_c[0, i])
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#475569"); sp.set_linewidth(1.3)
        ax.set_title(lbl, fontsize=7.0, color="#1E293B", pad=3.5)
    ax_v = fig.add_subplot(gs_c[0, 6])
    vquad = np.vstack([np.hstack([varied_schooner[0], varied_schooner[1]]),
                       np.hstack([varied_schooner[2], varied_schooner[3]])])
    ax_v.imshow(vquad); ax_v.set_xticks([]); ax_v.set_yticks([])
    for sp in ax_v.spines.values():
        sp.set_edgecolor("#D55E00"); sp.set_linewidth(2.0)
    ax_v.set_title("Varied Trials:\n4 Fresh Schooners", fontsize=7.2, color="#D55E00", fontweight="bold", pad=3.5)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig0_stimuli_regime.{ext}"), dpi=250, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {OUT}/fig0_stimuli_regime.pdf/.png")

    # ==========================================================================
    # FIGURE 0B: Publication Vector Architecture Diagram (fig0_architecture_diagram)
    # ==========================================================================
    W, H = 12.2, 5.4
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#0072B2", lw=1.7, title_c="#0F172A", title_fs=8.8, body_fs=7.4):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        n_t = title.count("\n") + 1
        title_y = y + h - 0.18
        ax.text(x + w / 2, title_y, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=title_c, linespacing=1.22)
        body_y = title_y - (0.30 * n_t + 0.10)
        ax.text(x + w / 2, body_y, body, ha="center", va="top",
                fontsize=body_fs, color="#334155", linespacing=1.40)

    def arrow(x1, y1, x2, y2, lbl="", col="#475569", rad=0.0, ly=0.17):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6.5,head_width=3.8",
                              connectionstyle=f"arc3,rad={rad}", color=col, linewidth=1.6)
        ax.add_patch(arr)
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + ly, lbl, ha="center", va="center", fontsize=7.8, color=col,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9))

    # Top Title Banner
    ax.text(W / 2, 5.14, "End-to-End Representation Diffusion Proxy & Cobweb ↔ Diffusion Neurosymbolic Architecture",
            ha="center", va="center", fontsize=11.4, fontweight="bold", color="#0F172A")

    # Stage 1: Raw Image + thumbnail
    box(0.18, 2.05, 1.82, 2.68, "1. Naturalistic\nPhotograph", "ImageNet / CelebA\n(fresh each trial)",
        fc="#FFF7ED", ec="#D55E00")
    ax_im = ax.inset_axes([0.52 / W, 2.18 / H, 1.14 / W, 1.14 / H], transform=ax.transAxes)
    ax_im.imshow(sm98_A[0][1]); ax_im.set_xticks([]); ax_im.set_yticks([])
    for sp in ax_im.spines.values():
        sp.set_edgecolor("#D55E00"); sp.set_linewidth(1.1)

    # Stage 2: Frozen SSL Perceptual Front-End
    box(2.38, 2.05, 2.26, 2.68, "2. Perceptual Front-End\n(Frozen · Label-Free)",
        "MoCo-v3 ViT-B (SSL)\n1.28M unlabeled photos\n\n$z = f_{\\mathrm{SSL}}(x) \\in \\mathbb{R}^{256}$\n(IT-like invariance)",
        fc="#EFF6FF", ec="#0072B2")
    arrow(2.04, 3.39, 2.34, 3.39, "$x$")

    # Stage 3: Developmental Prior + Minimal Trial-by-Trial Adaptation
    box(5.02, 2.05, 3.34, 2.68, "3. Developmental Diffusion Prior $\\theta_0$\n+ Minimal Lab Adaptation $\\Delta\\theta_c$",
        "Unconditional RCG SimpleMLP (12 blk, 56M)\n• Track 1: $\\theta_0$ unmodified (zero labels)\n• Track 2: Zero-init rank-2 LoRA $\\Delta\\theta_c$\n  (0.26% params; ablated vs. 0-param FT)\n  2 Adam steps/trial on native $x_0$-loss:\n$\\mathcal{L} = \\|z - D_{\\theta_0+\\Delta\\theta_c}(z_t,t)\\|^2 + \\lambda\\|\\Delta\\theta_c\\|^2$",
        fc="#F0FDF4", ec="#009E73", lw=1.9, body_fs=7.2)
    arrow(4.68, 3.39, 4.98, 3.39, "$z_t$")

    # Stage 4: Pure Density Readout (3 stacked outputs)
    box(8.80, 3.63, 3.22, 1.10, "4a. Pure Diffusion Classifier",
        "$p(c\\mid z) = \\mathrm{softmax}_c[-\\frac{1}{2|T|}\\sum_t w_t\\|z - D_c(z_t,t)\\|^2]$\n$w_t \\propto (1-\\bar\\alpha_t)^{-1}$ · High-$t$: Proto · Low-$t$: Exemp",
        fc="#EFF6FF", ec="#0072B2", title_fs=8.5, body_fs=6.9)
    box(8.80, 2.34, 3.22, 1.10, "4b. Recognition Familiarity (PMI)",
        "$\\mathrm{PMI}(z;\\mathrm{lab}) = \\log p(z\\mid\\mathrm{lab}) - \\log p_{\\theta_0}(z)$\n(HR77 frequency dissociation)",
        fc="#FDF4FF", ec="#CC79A7", title_fs=8.5, body_fs=7.2)
    box(8.80, 1.05, 3.22, 1.10, "4c. Score-Ascent Mode Hierarchy",
        "Modes of $p_t(z_t)$ across $t$ (2605.07078)\nTrack 1 taxonomy · Track 2 dynamic trees",
        fc="#FFFBEB", ec="#E69F00", title_fs=8.5, body_fs=7.2)

    arrow(8.41, 3.85, 8.75, 4.16)
    arrow(8.41, 3.35, 8.75, 2.89)
    arrow(8.41, 2.75, 8.75, 1.65)

    # Bottom Neurosymbolic Equivalence Bar (Cobweb <-> Diffusion)
    box(0.18, 0.16, 8.18, 1.54, "Neurosymbolic Bridge: Symbolic Cobweb (2603.29895)  ↔  Neural Diffusion (2609.13047)",
        "• Tree Depth  ↔  Diffusion Noise Level $t$  (coarse $t\\!\\approx\\!700$ prototypes → fine $t\\!\\approx\\!300$–$400$ subordinates)\n"
        "• Node Gaussians  ↔  Local Modes of Noisy Marginals $p_t(z_t)$   |   Category Utility $I(Z;C)$  ↔  Denoising / I-MMSE\n"
        "• Count-Dependent Prior $\\alpha$  ↔  Prior Anchor $\\lambda\\|\\Delta\\theta_c\\|^2$ + Native $x_0$-Loss Spectral Bias (coarse learned before fine)",
        fc="#F8FAFC", ec="#64748B", lw=1.4, title_fs=8.7, body_fs=7.3)

    # Connecting arrows from Neurosymbolic Bridge to Stage 3 & 4c
    arrow(6.69, 1.74, 6.69, 2.01, "", col="#64748B")
    arrow(8.40, 0.92, 8.76, 1.32, "", col="#64748B")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig0_architecture_diagram.{ext}"), dpi=250, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {OUT}/fig0_architecture_diagram.pdf/.png")

    # ==========================================================================
    # Export compact base64 JPEG thumbnails for the interactive HTML blog artifact
    # ==========================================================================
    b64_out = {
        "t1_birds": [{"name": lbl.replace("\n", " "), "group": "typical" if col == "#0072B2" else "atypical",
                      "src": arr_to_b64(im, 108, 76)} for lbl, im, col in t1_birds],
        "t1_dogs": [{"name": lbl, "src": arr_to_b64(im, 96, 75)} for lbl, im in t1_dogs],
        "sm98_A": [{"name": lbl.replace("\n", " "), "exc": is_exc, "src": arr_to_b64(im, 100, 75)} for lbl, im, is_exc in sm98_A],
        "sm98_B": [{"name": lbl.replace("\n", " "), "exc": is_exc, "src": arr_to_b64(im, 100, 75)} for lbl, im, is_exc in sm98_B],
        "varied_schooner": [arr_to_b64(im, 96, 75) for im in varied_schooner],
        "celeba": [{"name": lbl.split("\n")[0], "desc": lbl.split("\n")[1], "src": arr_to_b64(im, 100, 78)} for lbl, im in celeba_imgs],
    }
    scratch_dir = "/nethome/ksingara3/.gemini/antigravity/brain/c755cdbe-3468-4bb2-b000-255d51451262/scratch"
    os.makedirs(scratch_dir, exist_ok=True)
    b64_path = os.path.join(scratch_dir, "stimuli_b64.json")
    json.dump(b64_out, open(b64_path, "w"))
    print(f"Saved base64 thumbnails ({os.path.getsize(b64_path) / 1024:.1f} KB) to {b64_path}")


if __name__ == "__main__":
    main()
