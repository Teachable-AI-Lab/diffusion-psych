"""Build 2 100% programmatic, JSON-driven supplementary figures for CogSci 2027 (Round 9).

ZERO hand-typed scorecard matrices: fig_supp1(a) loads results/r9_master_audit.json directly,
explicitly distinguishing pass (emerald checkmark), fail (light slate dot), and n/a (hatched gray).
"""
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
OUT = os.path.join(ROOT, "figures", "cogsci27_r9")
PAPER_FIGS = os.path.join(ROOT, "paper", "cogsci27", "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(PAPER_FIGS, exist_ok=True)

COL = {
    "sep_rand_gen":    "#1D4ED8",
    "tgated":          "#047857",
    "shared_rand_gen": "#0284C7",
    "sep_pre_gen":     "#BE123C",
    "ce_only":         "#64748B",
    "ce_only_att":     "#1E293B",
    "diva":            "#DB2777",
    "gcm":             "#15803D",
    "sustain":         "#7C3AED",
    "alcove":          "#4338CA",
    "cobweb":          "#D97706",
    "prototype":       "#C2410C",
    "online_gauss":    "#65A30D",
    "osp":             "#A16207",
    "kmeans":          "#0E7490",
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
    "legend.fontsize": 5.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "figure.dpi": 260,
    "lines.linewidth": 1.45,
})


def save(fig, name):
    fig.tight_layout(w_pad=0.75, h_pad=0.65)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=260, bbox_inches="tight", pad_inches=0.04)
    shutil.copy2(os.path.join(OUT, f"{name}.pdf"), os.path.join(PAPER_FIGS, f"{name}.pdf"))
    plt.close(fig)
    print(f"Saved {name}.pdf/.png", flush=True)


def ci95(raw):
    arr = np.asarray(raw, dtype=float)
    return float(arr.mean()), float(1.96 * arr.std(ddof=1) / math.sqrt(len(arr)))


def build_supp1():
    audit = json.load(open(os.path.join(ROOT, "results", "r9_master_audit.json")))
    p_keys = [k for k, _ in audit["paradigms"]]
    p_lbls = [lbl for _, lbl in audit["paradigms"]]
    scores = audit["scores"]

    pretty = {
        "ce_only_att": "CE-Only + Attention",
        "pure_gen_tgated": "Noise-Gated Diffusion",
        "pure_gen_immse": "Uniform Att. Diffusion",
        "pure_gen_iso": "Isotropic Diffusion",
        "ce_only": "CE-Only",
        "sustain": "SUSTAIN",
        "sustain_pub": "SUSTAIN (Love04)",
        "gcm_c2": "GCM (c=2.0)",
        "gcm": "GCM (c=3.5)",
        "online_gauss": "Online Gaussian",
        "alcove": "ALCOVE",
        "mlp": "MLP",
        "prototype": "Prototype",
        "cobweb": "Cobweb",
        "diva": "DIVA (Kurtz, 2007)",
    }
    ordered = sorted(scores.keys(), key=lambda m: (-scores[m]["n_pass"], -scores[m]["mean5_argmax"]))

    hh = json.load(open(os.path.join(ROOT, "results", "r6_hr_hv_hc.json")))
    b = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))
    diva_hc = json.load(open(os.path.join(ROOT, "results", "r9_nat_diva.json")))["diva_naturalistic"]["hc84"]["nofb"]["raw"]
    dev_t = json.load(open(os.path.join(ROOT, "results", "r9_nat_gpu_controls.json")))["dev_tuned_hc84"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.10), gridspec_kw={"width_ratios": [1.40, 1.0]})

    # (a) 100% Programmatic Model-Neutral Scorecard Heatmap (-1=n/a, 0=fail, 1=pass)
    mat = np.array([[scores[m]["cells"][k] for k in p_keys] for m in ordered], dtype=float)
    # Map -1 -> 0 (gray n/a), 0 -> 1 (slate fail), 1 -> 2 (emerald pass)
    disp = mat + 1.0
    cmap = matplotlib.colors.ListedColormap(["#E2E8F0", "#F8FAFC", "#059669"])
    ax1.imshow(disp, aspect="auto", cmap=cmap, vmin=0, vmax=2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = int(mat[i, j])
            if v == 1:
                ax1.text(j, i, "✓", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#FFFFFF")
            elif v == 0:
                ax1.text(j, i, "·", ha="center", va="center", fontsize=7.5, color="#94A3B8")
            else:
                ax1.text(j, i, "n/a", ha="center", va="center", fontsize=4.3, color="#64748B")
    ax1.set_xticks(np.arange(len(p_lbls)))
    ax1.set_xticklabels(p_lbls, rotation=45, ha="right", fontsize=5.3)
    ax1.set_yticks(np.arange(len(ordered)))
    ax1.set_yticklabels([f"{pretty.get(m, m)} ({scores[m]['n_pass']}/{scores[m]['n_applicable']})" for m in ordered], fontsize=5.4)
    ax1.set_xticks(np.arange(-0.5, len(p_lbls), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(ordered), 1), minor=True)
    ax1.grid(which="minor", color="#CBD5E1", lw=0.6)
    ax1.tick_params(which="minor", bottom=False, left=False)
    for sp in ax1.spines.values():
        sp.set_visible(False)
    ax1.set_title("(a) Model-Neutral 15-Paradigm Scorecard", pad=8)

    # (b) Naturalistic 3-Epoch Unsupervised Clustering (with DIVA, Dev-Tuned Baselines, & True-Zero CE-Only!)
    hc_specs = [
        ("Sep. Diffusion", COL["sep_rand_gen"], hh["models"]["sep_rand_gen"]["hc84"]["nofb"]["raw"]),
        ("Soft-Proto (dev)", COL["osp"], dev_t["online_soft_proto_tuned"]["v5"]["raw"]),
        ("Online Gauss (dev)", COL["online_gauss"], dev_t["online_gauss_tuned"]["v5"]["raw"]),
        ("GCM", COL["gcm"], b["models"]["gcm_c16"]["hc84"]["nofb"]["raw"]),
        ("DIVA", COL["diva"], diva_hc),
        ("Cobweb", COL["cobweb"], b["models"]["cobweb"]["hc84"]["nofb"]["raw"]),
        ("Prototype", COL["prototype"], b["models"]["proto_c16"]["hc84"]["nofb"]["raw"]),
        ("SUSTAIN", COL["sustain"], b["models"]["sustain"]["hc84"]["nofb"]["raw"]),
        ("CE-Only (0-den.)", COL["ce_only"], dev_t["sep_rand_ce_zero_denoise_hc84"]["raw"]),
        ("3-Means (Off.)", COL["kmeans"], b["hc84_clustering_controls"]["kmeans_20"]["raw"]),
    ]
    xh = np.arange(len(hc_specs))
    hms = [ci95(s[2])[0] for s in hc_specs]
    hcis = [ci95(s[2])[1] for s in hc_specs]
    ax2.bar(xh, hms, width=0.66, yerr=hcis, color=[s[1] for s in hc_specs],
            error_kw={"lw": 0.7, "ecolor": "#334155", "capsize": 1.2})
    ax2.axhline(0.427, color="#64748B", ls=":", lw=0.9, label="Null (.43)")
    ax2.axhline(0.500, color=COL["sep_pre_gen"], ls="--", lw=0.9, label="95th pct (.50)")
    ax2.axvline(8.5, color="#CBD5E1", ls="--", lw=0.9)
    ax2.text(0, hms[0] + hcis[0] + 0.02, f".{int(round(hms[0]*100)):02d}", ha="center", fontsize=6.0, fontweight="bold", color=COL["sep_rand_gen"])
    ax2.text(9, hms[9] + hcis[9] + 0.02, f".{int(round(hms[9]*100)):02d}", ha="center", fontsize=6.0, fontweight="bold", color=COL["kmeans"])
    ax2.set_xticks(xh)
    ax2.set_xticklabels([s[0] for s in hc_specs], fontsize=5.3, rotation=42, ha="right")
    ax2.set_ylabel("Clustering Accuracy")
    ax2.set_ylim(0.25, 1.02)
    ax2.set_title("(b) 3-Epoch Naturalistic Clustering", pad=20)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, fontsize=5.4)

    save(fig, "fig_supp1_scorecard_and_clustering")


def build_supp2():
    c15 = {}
    for fn in ("r9_classic15_tgated.json", "r9_classic15_immse.json", "r9_classic15_iso.json",
               "r9_classic15_ce.json", "r9_classic15_ceatt.json", "r9_classic15_base.json"):
        p = os.path.join(ROOT, "results", fn)
        if os.path.exists(p):
            c15.update(json.load(open(p))["models"])

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.38))

    # (a) Classic Exceptions: Online Learning Curves (HONEST — showing ALCOVE/CE/DIVA master while diffusion stays ~.40!)
    ax = axs[0]
    segs = np.arange(1, 11)
    for m, lbl, col, ls, mk in [
        ("pure_gen_tgated", "Noise-Gated Diff.", COL["tgated"], "-", "s"),
        ("pure_gen_iso", "Isotropic Diff.", COL["sep_rand_gen"], "--", "o"),
        ("ce_only_att", "CE-Only + Att.", COL["ce_only_att"], "-.", "d"),
        ("alcove", "ALCOVE", COL["alcove"], ":", "^"),
        ("diva", "DIVA", COL["diva"], "-", "D"),
    ]:
        if m not in c15:
            continue
        ax.plot(segs, c15[m]["sm98"]["exc_curve"], ls + mk, ms=2.4, lw=1.35, color=col, label=lbl)
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.8)
    ax.set_xlabel("Training Segment")
    ax.set_ylabel("Online Exception Acc.")
    ax.set_ylim(-0.04, 1.06)
    ax.set_title("(a) Classic Exceptions (Online)", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.25, labelspacing=0.14, handlelength=0.95, fontsize=5.0)

    # (b) Basic-Level Tool Taxonomy (ALL Inverted-U Models Shown Honestly!)
    ax = axs[1]
    lvls = ["Super.", "Basic", "Subord."]
    xl = np.arange(3)
    for m, lbl, col, ls, mk in [
        ("pure_gen_tgated", "Noise-Gated", COL["tgated"], "-", "s"),
        ("ce_only_att", "CE+Att.", COL["ce_only_att"], "--", "d"),
        ("sustain", "SUSTAIN", COL["sustain"], ":", "v"),
        ("alcove", "ALCOVE", COL["alcove"], "-.", "^"),
        ("online_gauss", "Online Gauss.", COL["online_gauss"], ":", "o"),
    ]:
        if m not in c15:
            continue
        bm = c15[m]["basic"]
        ax.plot(xl, [bm["verify_sup"], bm["verify_bas"], bm["verify_sub"]], ls + mk, ms=2.8, lw=1.35, color=col, label=lbl)
    ax.set_xticks(xl); ax.set_xticklabels(lvls, fontsize=6.0)
    ax.set_ylabel("Verification Accuracy")
    ax.set_ylim(0.62, 1.02)
    ax.set_title("(b) Basic-Level Tools", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.25, labelspacing=0.14, handlelength=0.95, fontsize=5.0)

    # (c) Gottwald & Garner Linear Diagonal Filtration vs Condensation
    ax = axs[2]
    f_models = [
        ("Noise-Gated", "pure_gen_tgated", COL["tgated"]),
        ("CE+Att.", "ce_only_att", COL["ce_only_att"]),
        ("SUSTAIN", "sustain", COL["sustain"]),
        ("ALCOVE", "alcove", COL["alcove"]),
        ("DIVA", "diva", COL["diva"]),
        ("GCM", "gcm", COL["gcm"]),
    ]
    f_models = [(n, m, c) for n, m, c in f_models if m in c15]
    xf = np.arange(len(f_models))
    w = 0.36
    filts = [c15[m]["filtration"]["linear_diagonal"]["filt_mean"] for _, m, _ in f_models]
    conds = [c15[m]["filtration"]["linear_diagonal"]["cond_mean"] for _, m, _ in f_models]
    ax.bar(xf - w / 2, filts, w, color=[c for _, _, c in f_models], label="Filtration")
    ax.bar(xf + w / 2, conds, w, color=[c for _, _, c in f_models], alpha=0.45, hatch="//", edgecolor="#334155", lw=0.4, label="Linear Cond.")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.8)
    ax.set_xticks(xf); ax.set_xticklabels([n for n, _, _ in f_models], fontsize=5.3, rotation=32, ha="right")
    ax.set_ylabel("Early Accuracy")
    ax.set_ylim(0.45, 1.05)
    ax.set_title("(c) Filtration vs. Condensation", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, fontsize=5.2)

    save(fig, "fig_supp2_classic_details")


if __name__ == "__main__":
    build_supp1()
    build_supp2()
    print("ROUND-9 PROGRAMMATIC SUPPLEMENT FIGURES BUILT!", flush=True)
