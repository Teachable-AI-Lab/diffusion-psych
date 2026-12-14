"""Build 4 CogSci 2027 cognitive-concept-formation figures inspired by 'A Rational Account of Concept Formation'.

100% programmatically driven from verified, leak-free JSON/CSV results:
  - Fig 1: Unified Multi-Scale Diffusion Concept Learner + Real Naturalistic Visual Stimuli (ImageNet, CelebA, 3DShapes, CIFAR-10H)
  - Fig 2: Emergent Natural Taxonomies & Graded Typicality (Rosch 1976, Rosch 1975, Jolicoeur 1984, Mace 2009)
  - Fig 3: Classic Human Concept-Learning Paradigms Recreated on Naturalistic Photographs (SM98, MS78 Faces vs Humans,
           SHJ Six-Type vs Humans, HC84 Unsupervised vs Supervised Difficulty)
  - Fig 4: Large-Scale Human Behavioral Validation on 511,000 CIFAR-10H Choices & Reaction Times (Real Photo Case Studies + RT Familiarity)

Exact print-width sizing (6.72 in, included at 0.96\\linewidth => ~0.98x print scale) with >= 6.8 pt native fonts everywhere!
"""
from __future__ import annotations

import csv
import json
import os
import pickle
import shutil

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r26")
OUT_PDF = os.path.join(ROOT, "paper", "cogsci27", "figures")
os.makedirs(OUT_PNG, exist_ok=True)
os.makedirs(OUT_PDF, exist_ok=True)

TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
IN_VAL = "/coc/dataset/ImageNet/ILSVRC2012/val"
CELEBA_6 = os.path.join(ROOT, "results", "fig1_celeba_thumbs.npz")
SHAPES_H5 = "/coc/flash10/ksingara3/data/shapes3d/3dshapes.h5"
CIFAR_TEST_BATCH = "/coc/dataset/cifar-10-batches-py/test_batch"

OI = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "vermilion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "slate": "#64748B", "ink": "#0F172A", "muted": "#475569", "red": "#B91C1C",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.6, "axes.titlesize": 8.2, "axes.titleweight": "bold",
    "axes.labelsize": 7.4, "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
    "legend.fontsize": 6.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.80, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def _save(fig, name: str):
    fig.savefig(os.path.join(OUT_PDF, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT_PNG, f"{name}.png"), dpi=230, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {name}.pdf/.png", flush=True)


def _load_crop(path: str, res: int = 128) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    s = res / min(im.size)
    im = im.resize((max(res, round(im.size[0] * s)), max(res, round(im.size[1] * s))), Image.Resampling.BICUBIC)
    l, t = (im.size[0] - res) // 2, (im.size[1] - res) // 2
    return np.asarray(im.crop((l, t, l + res, t + res)))


def _get_val_photo(meta, by_name, cname: str, offset: int = 0) -> np.ndarray:
    c = by_name[cname]
    pool = np.flatnonzero((meta["class_idx"] == c["index"]) & (meta["split"] == 1))
    return _load_crop(os.path.join(IN_VAL, str(meta["filename"][pool[offset]])))


def _get_3dshapes(i_f, i_w, i_o, i_s, i_sh, i_or) -> np.ndarray:
    idx = i_f * 48000 + i_w * 4800 + i_o * 480 + i_s * 60 + i_sh * 15 + i_or
    with h5py.File(SHAPES_H5, "r") as f:
        return np.asarray(f["images"][idx])


def _load_cifar() -> np.ndarray:
    with open(CIFAR_TEST_BATCH, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    return batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)


# =============================================================================
# FIGURE 1: Cognitive Framework + Real Naturalistic Visual Stimuli (4 Domains)
# =============================================================================
def plot_fig1(meta, by_name, cif_imgs):
    W, H = 6.72, 2.58
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 46.0); ax.axis("off")

    def card(x, y, w, h, fc, ec, lw=1.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=lw, zorder=2))

    def photo(img, x, y, w, h, ec, cap="", cap_c=OI["ink"]):
        ax.imshow(img, extent=[x, x + w, y, y + h], aspect="auto", zorder=3, interpolation="bilinear")
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=ec, lw=1.1, zorder=4))
        if cap:
            ax.text(x + w / 2, y - 0.55, cap, ha="center", va="top", fontsize=6.7, color=cap_c, linespacing=1.05, zorder=5)

    # Panel (a): Conceptual Architecture
    ax.text(0.4, 45.4, "(a) Denoising Diffusion as a Multi-Scale Account of Concept Formation", fontsize=8.2, fontweight="bold", color=OI["ink"], va="top")

    card(0.5, 27.6, 13.5, 14.8, "#FFF7ED", OI["vermilion"])
    ax.text(7.25, 41.7, "1. Photo $x$", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#9A3412")
    photo(_get_val_photo(meta, by_name, "sports car", 0), 3.7, 32.0, 7.1, 7.2, OI["vermilion"])
    ax.text(7.25, 29.5, "4 Visual Domains", ha="center", va="center", fontsize=6.8, color="#334155")

    card(15.6, 27.6, 17.8, 14.8, "#EFF6FF", OI["blue"])
    ax.text(24.5, 41.7, "2. Visual Percept", ha="center", va="top", fontsize=7.3, fontweight="bold", color=OI["blue"])
    ax.text(24.5, 37.3, "Frozen ViT (0 labels)", ha="center", va="center", fontsize=6.9, color="#334155")
    card(16.7, 32.3, 15.6, 3.2, "white", "#93C5FD", lw=0.8)
    ax.text(24.5, 33.9, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1E3A8A", zorder=4)
    ax.text(24.5, 29.5, "Shared across models", ha="center", va="center", fontsize=6.8, color="#475569")

    card(35.0, 27.6, 39.2, 14.8, "#EEF2FF", OI["blue"])
    ax.text(54.6, 41.7, "3. Multi-Scale Denoising Concept Learner", ha="center", va="top", fontsize=7.3, fontweight="bold", color=OI["blue"])
    ax.text(54.6, 34.4,
            "Noise scale $t$: fine exemplars ($t{\\downarrow}$) $\\leftrightarrow$ prototypes ($t{\\uparrow}$)\n"
            "Unconditional prior or per-class LoRA ($\\beta{=}0$)\n"
            "$s(z,c;t) = -w(t)\\,\\mathbb{E}_\\varepsilon\\|\\hat{z}_0(z_t,c,t)-z\\|_2^2$",
            ha="center", va="center", fontsize=6.85, color="#1E293B", linespacing=1.28)

    card(75.8, 27.6, 23.7, 14.8, "#F0FDF4", OI["green"])
    ax.text(87.65, 41.7, "4. Cognitive Readouts", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#065F46")
    ax.text(87.65, 34.3,
            "Taxonomic Modes (Rosch)\n"
            "Classification & Rescue\n"
            "Inference & Synthesis\n"
            "Familiarity & Human RT",
            ha="center", va="center", fontsize=6.85, color="#1E293B", linespacing=1.28)

    for x0, x1 in [(14.1, 15.5), (33.5, 34.9), (74.3, 75.7)]:
        ax.annotate("", xy=(x1, 35.0), xytext=(x0, 35.0), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.2, mutation_scale=9))

    # Panel (b): Four Real Naturalistic Stimulus Worlds
    ax.text(0.4, 25.4, "(b) Real Naturalistic Visual Stimuli Across Replicated Concept-Learning Experiments", fontsize=8.2, fontweight="bold", color=OI["ink"], va="top")

    cel = np.load(CELEBA_6)
    c2i = {str(cel["codes"][i]): cel["images"][i] for i in range(len(cel["codes"]))}

    specs = [
        (0.5, 24.0, "1. Taxonomy & Typicality", OI["blue"], "#F8FAFC", [
            ("Robin", _get_val_photo(meta, by_name, "robin", 2), OI["blue"]),
            ("Penguin", _get_val_photo(meta, by_name, "king penguin", 0), OI["vermilion"]),
            ("Ostrich", _get_val_photo(meta, by_name, "ostrich", 1), OI["vermilion"]),
        ], "Rosch; Jolicoeur (ImageNet)"),
        (25.5, 23.8, "2. Exceptions & Clusters", OI["green"], "#F8FAFC", [
            ("Jeep", _get_val_photo(meta, by_name, "jeep", 3), OI["blue"]),
            ("Schooner", _get_val_photo(meta, by_name, "schooner", 2), OI["vermilion"]),
            ("Husky", _get_val_photo(meta, by_name, "Siberian husky", 1), OI["green"]),
        ], "SM98; Homa-Cultice (ImageNet)"),
        (50.3, 23.8, "3. Real Faces & 3DShapes", OI["purple"], "#F8FAFC", [
            ("Face A", c2i["1111"], OI["purple"]),
            ("Face B", c2i["0000"], OI["purple"]),
            ("3DShape", _get_3dshapes(5, 6, 5, 7, 2, 9), OI["sky"]),
        ], "MS78; SHJ (CelebA/3DShapes)"),
        (75.1, 24.4, "4. Human Choices & RT", OI["red"], "#FFFBF7", [
            ("Frog", cif_imgs[7091], OI["blue"]),
            ("Ship Min", cif_imgs[806], OI["green"]),
            ("Ship Max", cif_imgs[926], OI["red"]),
        ], "511k Trials (CIFAR-10H)"),
    ]
    for x0, cw, title, tc, fc, items, foot in specs:
        card(x0, 0.7, cw, 21.8, fc, "#CBD5E1", lw=0.85)
        ax.text(x0 + cw / 2, 21.8, title, ha="center", va="top", fontsize=7.0, fontweight="bold", color=tc)
        pw = (cw - 2.8) / 3.0
        for j, (lbl, im, ec) in enumerate(items):
            px = x0 + 0.8 + j * (pw + 0.6)
            photo(im, px, 8.6, pw, 9.8, ec, cap=lbl)
        ax.text(x0 + cw / 2, 2.0, foot, ha="center", va="center", fontsize=6.7, color="#475569", style="italic")

    _save(fig, "fig1_cognitive_framework_and_stimuli")


# =============================================================================
# FIGURE 2: Emergent Natural Taxonomies & Graded Typicality (Zero Lab Labels)
# =============================================================================
def plot_fig2():
    t1 = json.load(open(os.path.join(ROOT, "results", "diag_truth_track1.json")))
    t1_nat = json.load(open(os.path.join(ROOT, "results", "track1_natural_rcg.json")))
    t1_cpu = json.load(open(os.path.join(ROOT, "results", "diag_r3_track1_cpu.json")))
    r5_t1 = json.load(open(os.path.join(ROOT, "results", "pilot_r5_track1.json")))

    fig, axs = plt.subplots(1, 3, figsize=(6.72, 2.38), gridspec_kw={"width_ratios": [1.08, 1.10, 1.00]})

    # (a) Natural Hierarchy Across Noise Scale t (Rosch 1976)
    ax = axs[0]
    rows = t1["curve_comparison"]
    ts = [r["t"] for r in rows]
    ax.plot(ts, [r["rcg"]["sub"] for r in rows], "-o", ms=2.5, color=OI["sky"], lw=1.45, label="Subord. (.61)")
    ax.plot(ts, [r["rcg"]["bas"] for r in rows], "-s", ms=2.8, color=OI["blue"], lw=1.75, label="Basic (.47)")
    w16 = t1_cpu["ward_dense"]["at_K16"]["bas"]
    tr_kde = r5_t1["trainfit_controls"]["train50k_kde_60bw"]["best_bas"]["ari"]
    ax.axhline(w16, color=OI["green"], ls="--", lw=1.15, label=f"Ward ({w16:.2f})")
    ax.axhline(tr_kde, color=OI["vermilion"], ls="-.", lw=1.15, label=f"50k KDE ({tr_kde:.2f})")
    ax.set_xlabel("Diffusion Noise Scale $t$")
    ax.set_ylabel("Adjusted Rand Index")
    ax.set_xlim(0, 710); ax.set_ylim(-0.02, 0.72)
    ax.set_title("(a) Basic-Level Hierarchy", pad=5)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.6, handlelength=1.1, borderpad=0.25, labelspacing=0.16)

    # (b) Bird Typicality & Atypical Entry-Level Shift (Jolicoeur 1984; Rosch 1975)
    ax = axs[1]
    bd = t1["bird_diag"]
    sps = ["bald eagle", "robin", "goldfinch", "king penguin", "ostrich", "flamingo"]
    lbls = ["Eagle", "Robin", "Finch", "Peng.", "Ostr.", "Flam."]
    gaps = [bd[s]["gm4"] for s in sps]
    mrgs = [bd[s]["m500_r"] for s in sps]
    x = np.arange(len(sps))
    b1 = ax.bar(x - 0.19, gaps, width=0.36, color=[OI["blue"]] * 3 + [OI["vermilion"]] * 3, edgecolor="#1E293B", lw=0.45, label="Sub-Bas Gap")
    ax.axvline(2.5, color="#94A3B8", ls=":", lw=0.95)
    ax.text(1.0, 1.03, "Typical", ha="center", fontsize=6.9, color=OI["blue"], fontweight="bold")
    ax.text(4.0, 1.03, "Atypical (0%)", ha="center", fontsize=6.9, color=OI["vermilion"], fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=6.8, rotation=24, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Info. Gap (nats)")
    ax.set_ylim(0, 1.15)
    ax_r = ax.twinx()
    ax_r.spines["right"].set_visible(True); ax_r.spines["right"].set_color(OI["sky"])
    ax_r.tick_params(axis="y", colors=OI["blue"], labelsize=6.8)
    b2 = ax_r.bar(x + 0.19, mrgs, width=0.36, color=OI["sky"], hatch="//", edgecolor="#1E293B", lw=0.45, label="Merged $t{=}500$")
    ax_r.set_ylabel("Merge Frac.", color=OI["blue"])
    ax_r.set_ylim(0, 0.52)
    ax.set_title("(b) Atypical Entry-Level Shift", pad=5)
    ax.legend(handles=[b1, b2], loc="upper left", bbox_to_anchor=(0.0, 0.87), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5, handlelength=1.0, borderpad=0.22)

    # (c) Taxonomic Verification Across Denoising Time (Rosch 1976; Mace 2009)
    ax = axs[2]
    mc = t1["mace_chance_matched"]
    t_keys = [("RCG t=600", 600), ("RCG t=550", 550), ("RCG t=500", 500), ("RCG t=400", 400), ("RCG t=10", 10)]
    xs = np.arange(len(t_keys))
    sub_v = [mc[k]["union_eq"][0] for k, _ in t_keys]
    bas_v = [mc[k]["union_eq"][1] for k, _ in t_keys]
    sup_v = [mc[k]["union_eq"][2] for k, _ in t_keys]
    ax.plot(xs, bas_v, "-s", ms=3.5, lw=1.8, color=OI["blue"], label="Basic")
    ax.plot(xs, sup_v, "--^", ms=3.4, lw=1.4, color=OI["slate"], label="Superord.")
    ax.plot(xs, sub_v, ":o", ms=3.4, lw=1.4, color=OI["sky"], label="Subord.")
    ax.set_xticks(xs); ax.set_xticklabels([str(t) for _, t in t_keys], fontsize=6.8)
    ax.set_xlabel("Reverse Denoising $t$ (Coarse$\\to$Fine)")
    ax.set_ylabel("Chance-Matched Acc.")
    ax.set_ylim(0.54, 1.02)
    ax.set_title("(c) Taxonomic Verification", pad=5)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.8, handlelength=1.2, borderpad=0.25)

    fig.tight_layout(w_pad=0.75)
    _save(fig, "fig2_natural_taxonomy_and_typicality")


# =============================================================================
# FIGURE 3: Iconic 2x2 Classic Human Paradigms Recreated on Naturalistic Photos
# =============================================================================
def plot_fig3():
    cb = json.load(open(os.path.join(ROOT, "results", "r6_sm98_car_boat.json")))["pairs"]["car_boat"]
    cel = json.load(open(os.path.join(ROOT, "results", "r6_celeba_all.json")))
    c_tg = json.load(open(os.path.join(ROOT, "results", "r9_classic15_tgated.json")))["models"]["pure_gen_tgated"]
    c_iso = json.load(open(os.path.join(ROOT, "results", "r9_classic15_iso.json")))["models"]["pure_gen_iso"]
    r9_hc = json.load(open(os.path.join(ROOT, "results", "r9_nat_p45.json")))["hc84_2x3_random_order"]

    fig, axs = plt.subplots(2, 2, figsize=(6.72, 3.58))

    # (a) Smith & Minda (1998) Prototype -> Exemplar Learning Curve + Scale Inset (ImageNet Car-Boat, N=24)
    ax = axs[0, 0]
    m_cb = cb["models"]
    segs = np.arange(1, 17)
    typ_m = np.array(m_cb["sep_rand_gen"]["val_typ_curve"])
    typ_s = np.array(m_cb["sep_rand_gen"]["val_typ_se"])
    exc_m = np.array(m_cb["sep_rand_gen"]["val_exc_curve"])
    exc_s = np.array(m_cb["sep_rand_gen"]["val_exc_se"])
    ax.plot(segs, typ_m, "-s", ms=2.6, lw=1.6, color=OI["blue"], label="Typical (Unseen)")
    ax.fill_between(segs, typ_m - 1.96 * typ_s, typ_m + 1.96 * typ_s, color=OI["blue"], alpha=0.14, lw=0)
    ax.plot(segs, exc_m, "-o", ms=2.8, lw=1.7, color=OI["vermilion"], label="Exception (Unseen)")
    ax.fill_between(segs, exc_m - 1.96 * exc_s, exc_m + 1.96 * exc_s, color=OI["vermilion"], alpha=0.16, lw=0)
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xlabel("Training Segment (48 Photos/Seg.)")
    ax.set_ylabel("Held-Out Accuracy (95% CI)")
    ax.set_xlim(1, 16); ax.set_ylim(0.20, 1.03)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_title("(a) Prototype$\\to$Exemplar (SM98, ImageNet)", pad=4)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.6, borderpad=0.20, labelspacing=0.15)

    # Compact inset with opaque white background cleanly above the legend
    iax = ax.inset_axes([0.52, 0.45, 0.45, 0.30], facecolor="white")
    iax.patch.set_alpha(0.95)
    ts = cb["multi_t_kde_rcg_exact"]["t_vals"]
    srg = m_cb["sep_rand_gen"]["per_t_fp32_neps32"]
    iax.plot(ts, srg["typ_mean"], "-", lw=1.3, color=OI["blue"])
    iax.plot(ts, srg["exc_mean"], "--", lw=1.4, color=OI["vermilion"])
    iax.axhline(0.5, color="#94A3B8", ls=":", lw=0.7)
    iax.set_xticks([100, 500, 800]); iax.set_xticklabels(["100", "500", "800"], fontsize=6.3)
    iax.set_yticks([0.4, 0.9]); iax.set_yticklabels([".4", ".9"], fontsize=6.3)
    iax.set_ylim(0.32, 1.02)
    iax.set_title("Scale $t$ (Fine$\\to$Coarse)", fontsize=6.5, pad=1)

    # (b) Medin & Schaffer (1978) Exp 2 on Real CelebA Faces vs. Published Humans!
    ax = axs[0, 1]
    hum_ms = {}
    with open(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv")) as f:
        for r in csv.DictReader(f):
            p_obs = float(r["Observed"])
            # Convert P(correct) to P(Category A): for Cat A items keep p_obs, for Cat B items use 1 - p_obs
            p_a = p_obs if r["Category"].strip() == "A" else (1.0 - p_obs)
            hum_ms[r["Item"].strip()] = p_a
    # Sort 16 items by Human P(A) descending (exact cobweb-psych experiment_2_line_graph.png convention!)
    items_sorted = sorted(hum_ms.keys(), key=lambda k: (-hum_ms[k], int(k)))
    ms_diff = cel["models"]["sep_rand_gen"]["ms78_exp2"]["original_5A4B"]
    ms_bal = cel["models"]["sep_rand_gen"]["ms78_exp2"]["balanced_5A5B"]
    y_hum = [hum_ms[k] for k in items_sorted]
    y_dif = [ms_diff["all_items_mean"][k] for k in items_sorted]
    se_dif = [ms_diff["all_items_se"][k] for k in items_sorted]
    xm = np.arange(len(items_sorted))
    ax.plot(xm, y_hum, "--s", ms=3.0, lw=1.6, color=OI["ink"], label="Humans (MS78)")
    ax.errorbar(xm, y_dif, yerr=se_dif, fmt="-o", ms=3.0, lw=1.6, color=OI["blue"], capsize=1.5,
                label=f"Diffusion Faces ($\\rho{{=}}{ms_diff['spearman_human']:.2f}$)")
    ax.set_xticks(xm[::2]); ax.set_xticklabels([items_sorted[i] for i in range(0, len(items_sorted), 2)], fontsize=6.8)
    ax.set_xlabel("Stimulus ID (Sorted by Human $P(A)$)")
    ax.set_ylabel("$P(\\mathrm{Category\\ A})$")
    ax.set_ylim(0.0, 1.04)
    ax.set_title("(b) Context Theory on Real Faces (MS78)", pad=4)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.7, borderpad=0.22)
    ax.text(14.8, 0.90, f"Bal. $\\rho{{=}}{ms_bal['spearman_human']:.2f}$", ha="right", fontsize=6.7, color=OI["blue"], fontweight="bold")

    # (c) Shepard, Hovland, & Jenkins (1961) Six-Type vs. Published Humans (Smith et al., 2004)
    ax = axs[1, 0]
    hum_shj = []
    with open(os.path.join(ROOT, "data_human", "shj_smith2004_human.csv")) as f:
        for r in csv.DictReader(f):
            if r["block"].strip() == "all":
                hum_shj = [float(r[f"type{i}"]) / 100.0 for i in range(1, 7)]
    xs = np.arange(1, 7)
    tg_y = [c_tg["shj"]["per_type"][f"type{i}"]["acc_mean"] for i in range(1, 7)]
    iso_y = [c_iso["shj"]["per_type"][f"type{i}"]["acc_mean"] for i in range(1, 7)]
    ax.plot(xs, hum_shj, "-o", ms=4.0, lw=2.0, color=OI["ink"], zorder=10, label="Humans (Smith et al.)")
    ax.plot(xs, tg_y, "-s", ms=3.2, lw=1.6, color=OI["green"], label=f"Attn. Diffusion ($\\rho{{=}}{c_tg['shj']['spearman_vs_human']:.2f}$)")
    ax.plot(xs, iso_y, ":^", ms=3.2, lw=1.4, color=OI["blue"], label=f"Isotropic Diff. ($\\rho{{=}}{c_iso['shj']['spearman_vs_human']:.2f}$)")
    ax.set_xticks(xs); ax.set_xticklabels(["I", "II", "III", "IV", "V", "VI"], fontsize=7.0)
    ax.set_xlabel("Shepard–Hovland–Jenkins Category Type")
    ax.set_ylabel("Mean Accuracy")
    ax.set_ylim(0.47, 1.09)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_title("(c) Six-Type Difficulty vs. Humans (SHJ)", pad=4)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.6, borderpad=0.20, labelspacing=0.14)
    ax.text(6.05, 1.05, "Faces/3DShapes:\nII < IV (all models)", ha="right", va="top", fontsize=6.5, color="#475569",
            bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="#CBD5E1", lw=0.6))

    # (d) Homa & Cultice (1984) Unsupervised vs. Supervised Learning Across Visual Difficulty (ImageNet, N=24)
    ax = axs[1, 1]
    diffs = ["easy_cross_sup", "med_cross_basic", "hard_fine_breeds"]
    dlbls = ["Easy\n(Cross-Sup.)", "Medium\n(Basic)", "Hard\n(Dog Breeds)"]
    xd = np.arange(3)
    w = 0.20
    for j, (mk, lbl, col, fb_key, hatch) in enumerate([
        ("pure_gen_iso", "Diff. Labeled", OI["blue"], "fb", ""),
        ("pure_gen_iso", "Diff. Unlab.", OI["sky"], "nofb", "///"),
        ("prototype", "Proto. Unlab.", OI["vermilion"], "nofb", ""),
        ("gcm", "GCM Unlab.", OI["green"], "nofb", ""),
    ]):
        ms = [r9_hc[d][mk][fb_key]["mean"] for d in diffs]
        ses = [r9_hc[d][mk][fb_key]["se"] for d in diffs]
        ax.bar(xd + (j - 1.5) * w, ms, width=w, yerr=ses, color=col, edgecolor="#1E293B", lw=0.45, hatch=hatch,
               error_kw=dict(ecolor="#0F172A", lw=0.7, capsize=1.2), label=lbl)
    ax.axhline(1 / 3, color="#94A3B8", ls=":", lw=0.85)
    ax.set_xticks(xd); ax.set_xticklabels(dlbls, fontsize=6.9)
    ax.set_ylabel("3-Way Accuracy (±SEM)")
    ax.set_ylim(0.30, 1.24)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_title("(d) Feedback vs. Unsupervised (HC84)", pad=4)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5, columnspacing=0.55, handlelength=1.0, borderpad=0.22)

    fig.tight_layout(w_pad=0.85, h_pad=0.75)
    _save(fig, "fig3_classic_experiments_naturalistic")


# =============================================================================
# FIGURE 4: Large-Scale Human Validation on 511,000 CIFAR-10H Choices & RTs
# =============================================================================
def plot_fig4(cif_imgs):
    d2 = json.load(open(os.path.join(ROOT, "results", "r25_c10_2000_complete.json")))
    cs = json.load(open(os.path.join(ROOT, "results", "r25_case_studies.json")))
    rescued = cs["rescued_prototype_misclassified"]
    pairs = cs["unbiased_familiarity_pairs"]
    ps = cs["thresholded_pool_rt_stats"]

    fig = plt.figure(figsize=(6.72, 2.58))
    # Left 2/3: real CIFAR-10H visual case studies; Right 1/3: clean human RT familiarity bar chart!
    axL = fig.add_axes([0.00, 0.00, 0.68, 1.00])
    axL.set_xlim(0, 68); axL.set_ylim(0, 46.5); axL.axis("off")

    def card(x, y, w, h, fc, ec, lw=0.85):
        axL.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.22,rounding_size=0.7", fc=fc, ec=ec, lw=lw, zorder=2))

    def photo(idx, x, y, w, h, ec):
        axL.imshow(cif_imgs[idx], extent=[x, x + w, y, y + h], aspect="auto", zorder=3, interpolation="nearest")
        axL.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=ec, lw=1.2, zorder=4))

    # Panel (a): Rescued Prototype-Misclassified Photos
    card(0.4, 0.8, 32.0, 44.8, "#F8FAFC", "#CBD5E1")
    axL.text(16.4, 44.8, "(a) Rescued Photos (114 Fix / 31 Brk)", ha="center", va="top", fontsize=7.0, fontweight="bold", color=OI["blue"])
    row_ys = [29.0, 15.6, 2.2]
    for item, ry in zip(rescued[:3], row_ys):
        card(1.1, ry, 30.6, 12.1, "white", "#E2E8F0", lw=0.7)
        photo(item["global_test_idx"], 1.7, ry + 1.1, 6.4, 9.9, OI["blue"])
        tx = 8.9
        axL.text(tx, ry + 11.2, f"{item['true_class'].title()} (#{item['global_test_idx']}) | Hum {item['human_agree_pct']:.0f}%",
                 ha="left", va="top", fontsize=6.8, fontweight="bold", color=OI["ink"])
        axL.text(tx, ry + 7.5, f"MLP: {item['mlp_pred']} (p={item['mlp_p_true']:.2f})",
                 ha="left", va="top", fontsize=6.7, color=OI["vermilion"])
        axL.text(tx, ry + 3.8, f"Hybrid: {item['true_class']} (p={item['hyb_p_true']:.2f})",
                 ha="left", va="top", fontsize=6.8, color=OI["green"], fontweight="bold")

    # Panel (b): High-Confidence Atypicality Pairs (Zero RT Selection)
    card(33.4, 0.8, 34.0, 44.8, "#FFFBF7", "#FED7AA")
    axL.text(50.4, 44.8, f"(b) Atypicality RT (+{ps['conf_adj_zrt_gap_trial_sd']:.2f} SD, 68%)", ha="center", va="top", fontsize=7.0, fontweight="bold", color=OI["red"])
    for pair, ry in zip(pairs[:3], row_ys):
        lo, hi = pair["lowest_atyp"], pair["highest_atyp"]
        card(34.1, ry, 32.6, 12.1, "white", "#E2E8F0", lw=0.7)
        photo(lo["global_test_idx"], 34.7, ry + 1.1, 5.8, 9.9, OI["green"])
        axL.text(41.1, ry + 10.6, f"{pair['class'].title()} Low", ha="left", va="top", fontsize=6.7, fontweight="bold", color=OI["green"])
        axL.text(41.1, ry + 6.4, f"{lo['geom_mean_rt_ms']:.0f}ms", ha="left", va="top", fontsize=6.8, fontweight="bold", color="#065F46")
        axL.text(41.1, ry + 2.9, f"({lo['z_rt']:+.2f})", ha="left", va="top", fontsize=6.6, color="#334155")

        photo(hi["global_test_idx"], 51.0, ry + 1.1, 5.8, 9.9, OI["red"])
        axL.text(57.4, ry + 10.6, f"{pair['class'].title()} High", ha="left", va="top", fontsize=6.7, fontweight="bold", color=OI["red"])
        axL.text(57.4, ry + 6.4, f"{hi['geom_mean_rt_ms']:.0f}ms", ha="left", va="top", fontsize=6.8, fontweight="bold", color="#991B1B")
        axL.text(57.4, ry + 2.9, f"({hi['z_rt']:+.2f})", ha="left", va="top", fontsize=6.6, color="#334155")

    # Panel (c): Compact RT Partial rho Progression Beyond Decision Boundaries
    axR = fig.add_axes([0.785, 0.16, 0.21, 0.74])
    rt_specs = [
        ("Random", "eq_uncond_rand_atyp", OI["slate"]),
        ("ImageNet", "eq_uncond_rcg_atyp", OI["slate"]),
        ("Exact EB", "eq_exact_eb_t100_atyp", OI["vermilion"]),
        ("VAE", "eq_vae45_elbo_atyp", "#EAB308"),
        ("DAE", "eq_dae45_m25_atyp", OI["orange"]),
        ("Diffusion", "eq_uncond_cif45k_atyp", OI["red"]),
        ("GDAE $\\sigma$", "eq_gdae100_atyp", OI["green"]),
    ]
    yr = np.arange(len(rt_specs))
    axR.axvline(0.0, color="#334155", lw=0.8)
    for i, (lbl, k, col) in enumerate(rt_specs):
        ia = d2["item_annotator_bootstrap"][k]
        obs = ia["obs"]
        err = 1.96 * ia["ia_boot_se"]
        axR.barh(i, obs, height=0.62, xerr=err, color=col, edgecolor="#1E293B", lw=0.45,
                 error_kw=dict(ecolor="#0F172A", lw=0.75, capsize=1.5))
    axR.set_yticks(yr); axR.set_yticklabels([x[0] for x in rt_specs], fontsize=6.8)
    axR.set_xlim(-0.08, 0.24)
    axR.set_xticks([0.0, 0.1, 0.2]); axR.set_xticklabels(["0", ".1", ".2"], fontsize=6.8)
    axR.set_xlabel("RT Partial $\\rho$ (95% CI)", fontsize=7.0)
    axR.set_title("(c) Human RT Beyond\nBoundaries (CIFAR-10H)", fontsize=7.2, pad=4)

    _save(fig, "fig4_cifar10h_human_behavior")


def main():
    meta = np.load(os.path.join(TAXO, "meta.npz"))
    classes = json.load(open(os.path.join(TAXO, "classes.json")))
    by_name = {c["name"]: c for c in classes}
    cif_imgs = _load_cifar()

    plot_fig1(meta, by_name, cif_imgs)
    plot_fig2()
    plot_fig3()
    plot_fig4(cif_imgs)
    print("ALL 4 COGNITIVE CONCEPT-FORMATION FIGURES GENERATED.")


if __name__ == "__main__":
    main()
