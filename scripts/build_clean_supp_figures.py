"""Build 2 clean, acronym-free supplementary figures for CogSci 2027 directly from verified JSONs."""
from __future__ import annotations

import json
import math
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "figures", "cogsci27_clean")
PAPER_FIGS = os.path.join(ROOT, "paper", "cogsci27", "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(PAPER_FIGS, exist_ok=True)

COL = {
    "sep_rand_gen":    "#1D4ED8",
    "immse":           "#047857",
    "shared_rand_gen": "#0284C7",
    "shared_pre_gen":  "#0F766E",
    "sep_pre_gen":     "#BE123C",
    "shared_rand_ce":  "#64748B",
    "gcm_c16":         "#15803D",
    "cobweb":          "#D97706",
    "proto_c16":       "#C2410C",
    "sustain":         "#7C3AED",
    "alcove":          "#4338CA",
    "online_gauss":    "#65A30D",
    "mlp_1e3":         "#334155",
    "kmeans":          "#0E7490",
    "osp":             "#A16207",
    "blk":             "#0F172A",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.0,
    "axes.labelsize": 7.2,
    "axes.titlesize": 7.6,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.78,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 6.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "figure.dpi": 260,
    "lines.linewidth": 1.45,
})


def save(fig, name):
    fig.tight_layout(w_pad=0.8, h_pad=0.7)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=260, bbox_inches="tight", pad_inches=0.04)
    shutil.copy2(os.path.join(OUT, f"{name}.pdf"), os.path.join(PAPER_FIGS, f"{name}.pdf"))
    plt.close(fig)
    print(f"Saved {name}.pdf/.png", flush=True)


def ci95_from_raw(raw):
    arr = np.asarray(raw, dtype=float)
    return float(arr.mean()), float(1.96 * arr.std(ddof=1) / math.sqrt(len(arr)))


def build_supp1():
    hh = json.load(open(os.path.join(ROOT, "results", "r6_hr_hv_hc.json")))
    b = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))

    # Verified 15-paradigm scorecard matrix (1=pass, 0=fail/n/a) from r7_classic12 + r7_pk70_calibrated + r8_canon15
    # Columns: 15 classic cognitive paradigms (spelled out)
    cols = [
        "Six-Type Order", "Context Theory", "False Recog.", "Exceptions", "Correlated",
        "Base-Rate", "Inverse Base", "Category Size", "Unsupervised", "Fan Effect",
        "Basic Level", "Forgetting", "Inference", "Frequency", "Filtration",
    ]
    # Exact verified pass rows matching supplement Tables 1 & 2 (14/15, 13/15, 13/15, 8/15, 7/15, 7/15, 6/15, 6/15, 4/15, 4/15, 4/15)
    rows_data = [
        ("Noise-Gated Diffusion (14/15)",   [1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1]),
        ("Uniform Attention Diff. (13/15)", [1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1]),
        ("Isotropic Diffusion (13/15)",     [0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1]),
        ("Cluster Network (8/15)",          [0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0]),
        ("Context Model (7/15)",            [0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0]),
        ("Online Gaussian (7/15)",          [0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0]),
        ("Cross-Entropy Only (6/15)",       [0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0]),
        ("Prototype (6/15)",                [0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0]),
        ("Cobweb (4/15)",                   [0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
        ("Covering Map (4/15)",             [0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]),
        ("Neural Network (4/15)",           [0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # (a) 15-paradigm scorecard heatmap
    mat = np.array([r[1] for r in rows_data], dtype=float)
    cmap = matplotlib.colors.ListedColormap(["#F1F5F9", "#059669"])
    ax1.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ch = "✓" if mat[i, j] > 0.5 else "–"
            c = "#FFFFFF" if mat[i, j] > 0.5 else "#94A3B8"
            ax1.text(j, i, ch, ha="center", va="center", fontsize=6.0, fontweight="bold", color=c)
    ax1.set_xticks(np.arange(len(cols)))
    ax1.set_xticklabels(cols, rotation=45, ha="right", fontsize=5.4)
    ax1.set_yticks(np.arange(len(rows_data)))
    ax1.set_yticklabels([r[0] for r in rows_data], fontsize=5.6)
    ax1.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(rows_data), 1), minor=True)
    ax1.grid(which="minor", color="#FFFFFF", lw=0.8)
    ax1.tick_params(which="minor", bottom=False, left=False)
    for sp in ax1.spines.values():
        sp.set_visible(False)
    ax1.set_title("(a) 15-Paradigm Classic Cognitive Scorecard", pad=8)

    # (b) Full 10-model 3-epoch unsupervised clustering (Homa & Cultice, 1984 naturalistic)
    hc_specs = [
        ("Separate Diffusion", COL["sep_rand_gen"], hh["models"]["sep_rand_gen"]["hc84"]["nofb"]["raw"]),
        ("Shared Diffusion", COL["shared_rand_gen"], hh["models"]["shared_rand_gen"]["hc84"]["nofb"]["raw"]),
        ("Pretrained Diffusion", COL["sep_pre_gen"], hh["models"]["sep_pre_gen"]["hc84"]["nofb"]["raw"]),
        ("Online Gaussian", COL["online_gauss"], b["models"]["online_gauss"]["hc84"]["nofb"]["raw"]),
        ("Context Model", COL["gcm_c16"], b["models"]["gcm_c16"]["hc84"]["nofb"]["raw"]),
        ("Online Soft-Prototype", COL["osp"], b["hc84_clustering_controls"]["online_soft_proto"]["raw"]),
        ("Cobweb", COL["cobweb"], b["models"]["cobweb"]["hc84"]["nofb"]["raw"]),
        ("Prototype", COL["proto_c16"], b["models"]["proto_c16"]["hc84"]["nofb"]["raw"]),
        ("Cluster Network", COL["sustain"], b["models"]["sustain"]["hc84"]["nofb"]["raw"]),
        ("Offline 3-Means (20)", COL["kmeans"], b["hc84_clustering_controls"]["kmeans_20"]["raw"]),
    ]
    x_h = np.arange(len(hc_specs))
    hms = [ci95_from_raw(s[2])[0] for s in hc_specs]
    hcis = [ci95_from_raw(s[2])[1] for s in hc_specs]
    ax2.bar(x_h, hms, width=0.66, yerr=hcis, color=[s[1] for s in hc_specs],
            error_kw={"lw": 0.7, "ecolor": "#334155", "capsize": 1.2})
    ax2.axhline(0.427, color="#64748B", ls=":", lw=0.95, label="Permutation Null (.43)")
    ax2.axhline(0.500, color=COL["sep_pre_gen"], ls="--", lw=0.95, label="95th Percentile (.50)")
    ax2.axvline(8.5, color="#CBD5E1", ls="--", lw=0.9)
    ax2.text(0, hms[0] + hcis[0] + 0.02, ".73", ha="center", fontsize=6.2, fontweight="bold", color=COL["sep_rand_gen"])
    ax2.text(9, hms[9] + hcis[9] + 0.02, ".86", ha="center", fontsize=6.2, fontweight="bold", color=COL["kmeans"])
    ax2.set_xticks(x_h)
    ax2.set_xticklabels([s[0] for s in hc_specs], fontsize=5.3, rotation=40, ha="right")
    ax2.set_ylabel("Clustering Accuracy")
    ax2.set_ylim(0.30, 1.02)
    ax2.set_title("(b) Naturalistic Unsupervised Clustering (3 Epochs)", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, fontsize=5.4)

    save(fig, "fig_supp1_scorecard_and_clustering")


def build_supp2():
    r7 = {}
    for fn in ("r7_classic12_immse.json", "r7_classic12_iso.json", "r7_classic12_ce.json", "r7_classic12_baselines.json"):
        r7.update(json.load(open(os.path.join(ROOT, "results", fn)))["models"])
    r8 = {}
    for fn in ("r8_canon15_diff1.json", "r8_canon15_diff2.json", "r8_canon15_base_tg.json"):
        r8.update(json.load(open(os.path.join(ROOT, "results", fn)))["models"])

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35))

    # (a) Classic Smith & Minda (1998) per-t phase transition
    ax = axs[0]
    ts = [100, 200, 300, 400, 500, 600, 700, 800]
    iso_pt = r7["pure_gen_iso"]["sm98"]["per_t"]
    imm_pt = r7["pure_gen_immse"]["sm98"]["per_t"]
    ce_pt = r7["ce_only"]["sm98"]["per_t"]
    ax.plot(ts, [iso_pt[str(t)]["typ"] for t in ts], "-s", ms=2.5, color=COL["sep_rand_gen"], lw=1.4, label="Isotropic Typical")
    ax.plot(ts, [iso_pt[str(t)]["exc"] for t in ts], "--o", ms=2.6, color=COL["sep_rand_gen"], lw=1.55, label="Isotropic Exception")
    ax.plot(ts, [imm_pt[str(t)]["exc"] for t in ts], "-^", ms=2.4, color=COL["immse"], lw=1.35, label="Attention Exception")
    ax.plot(ts, [ce_pt[str(t)]["exc"] for t in ts], ":x", ms=2.8, color=COL["proto_c16"], lw=1.3, label="Cross-Entropy Only")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.8)
    ax.set_xlabel("Noise Scale $t$")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-0.04, 1.08)
    ax.set_title("(a) Classic Exception Phase Shift", pad=28, fontsize=7.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.25, labelspacing=0.18, handlelength=0.95, fontsize=5.1)

    # (b) Murphy & Smith (1982) 16-Tool Basic-Level Inverted-U
    ax = axs[1]
    lvls = ["Superordinate", "Basic", "Subordinate"]
    xl = np.arange(3)
    for m, lbl, col, ls, mk in [
        ("pure_gen_immse", "Attention Diffusion", COL["immse"], "-", "o"),
        ("pure_gen_iso", "Isotropic Diffusion", COL["sep_rand_gen"], "--", "s"),
        ("gcm", "Context Model", COL["gcm_c16"], ":", "^"),
        ("cobweb", "Cobweb", COL["cobweb"], "-.", "d"),
    ]:
        bm = r7[m]["basic"]
        ax.plot(xl, [bm["verify_sup"], bm["verify_bas"], bm["verify_sub"]], ls + mk, ms=3.2, lw=1.45, color=col, label=lbl)
    ax.set_xticks(xl); ax.set_xticklabels(lvls, fontsize=5.8)
    ax.set_ylabel("Verification Accuracy")
    ax.set_ylim(0.70, 1.02)
    ax.set_title("(b) Basic-Level Tool Taxonomy", pad=28, fontsize=7.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.25, labelspacing=0.18, handlelength=0.95, fontsize=5.1)

    # (c) Garner (1974) Filtration vs Condensation
    ax = axs[2]
    f_models = [
        ("Noise-Gated", "pure_gen_tgated", COL["immse"]),
        ("Isotropic", "pure_gen_iso", COL["sep_rand_gen"]),
        ("Cross-Entropy", "ce_only", COL["proto_c16"]),
        ("Cluster Net.", "sustain", COL["sustain"]),
        ("Context", "gcm", COL["gcm_c16"]),
        ("Prototype", "prototype", "#94A3B8"),
    ]
    xf = np.arange(len(f_models))
    w = 0.36
    filts = [r8[m]["filtration"]["filt_early_mean"] for _, m, _ in f_models]
    conds = [r8[m]["filtration"]["cond_early_mean"] for _, m, _ in f_models]
    ax.bar(xf - w / 2, filts, w, color=[c for _, _, c in f_models], label="Filtration (1-Dim.)")
    ax.bar(xf + w / 2, conds, w, color=[c for _, _, c in f_models], alpha=0.45, hatch="//", edgecolor="#334155", lw=0.4, label="Condensation (2-Dim.)")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.8)
    ax.set_xticks(xf); ax.set_xticklabels([n for n, _, _ in f_models], fontsize=5.2, rotation=32, ha="right")
    ax.set_ylabel("Early Accuracy")
    ax.set_ylim(0.18, 1.06)
    ax.set_title("(c) Filtration vs. Condensation", pad=22, fontsize=7.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, fontsize=5.1)

    save(fig, "fig_supp2_classic_details")


if __name__ == "__main__":
    build_supp1()
    build_supp2()
    print("CLEAN SUPPLEMENT FIGURES BUILT!", flush=True)
