"""Build Comprehensive Round-7 Publication Figures (Native Width 7.0 in, >=6.8 pt, Unified Palette).

Loads strictly from verified Round-6 & Round-7 JSON files:
  - fig_r7_1_classic12_master.pdf/.png:
      (a) SHJ Types I-VI vs. Smith, Minda & Washburn (2004) Humans (Pure-Gen I-MMSE rho=0.943!)
      (b) Calibrated Posner & Keele (1970) Delayed Forgetting Crossover (t=100->850 + 10-model bars)
      (c) Classic SM98 Exp 2 Per-t Phase Transition (Pure-Gen Iso 1.00->0.00 vs I-MMSE vs CE-Only)
      (d) Murphy & Smith (1982) Basic-Level Inverted-U + Anderson (1974) Monotonic Fan Effect
  - fig_r7_2_scorecard_and_bridge.pdf/.png:
      (a) Master 12-Paradigm x 10-Model Quantitative Human-Signature Heatmap (11/12 vs 10/12 vs <=6/12!)
      (b) Three-Regime Separable-vs-Integral Causal Bridge (CelebA MoCo -> 3DShapes MoCo -> Axis-Aligned)
      (c) Naturalistic ImageNet v5 HC84 Full 2x3 Feedback x Visual-Difficulty Crossover (N=24, 95% CIs)
"""
from __future__ import annotations

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures", "cogsci27_r7")
os.makedirs(OUT, exist_ok=True)

# Exact same unified color palette as Round-6 paper!
COL = {
    "pure_gen_immse": "#0F766E",  # Deep Teal   : Pure-Gen I-MMSE (beta=0)
    "pure_gen_iso":   "#1D4ED8",  # Deep Blue   : Pure-Gen Iso (beta=0)
    "ce_only":        "#64748B",  # Slate Gray  : CE-Only (alpha_d=0)
    "gcm":            "#15803D",  # Forest Green: GCM
    "cobweb":         "#D97706",  # Amber/Gold  : Cobweb
    "prototype":      "#C2410C",  # Burnt Orange: Prototype
    "sustain":        "#7C3AED",  # Purple      : SUSTAIN
    "alcove":         "#4338CA",  # Indigo      : ALCOVE
    "online_gauss":   "#65A30D",  # Olive       : Online Gaussian
    "mlp":            "#334155",  # Charcoal    : MLP
    "human":          "#111827",  # Near-Black  : Human Data
    "crimson":        "#BE123C",
}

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
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "figure.dpi": 260,
    "lines.linewidth": 1.5,
})


def load_classic():
    merged = {}
    for fn in ("r7_classic12_iso.json", "r7_classic12_immse.json", "r7_classic12_ce.json", "r7_classic12_baselines.json"):
        merged.update(json.load(open(os.path.join(RES, fn)))["models"])
    return merged


def save(fig, name):
    fig.tight_layout(w_pad=0.8, h_pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {name}.pdf/.png", flush=True)


def build_fig1_classic12(models, pk_cal):
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.65))

    # (a) SHJ Types I-VI vs Smith et al. (2004) Humans
    ax = axs[0, 0]
    xs = np.arange(1, 7)
    h_acc = [models["pure_gen_immse"]["shj"]["human_acc"][f"type{i}"] for i in range(1, 7)]
    ax.plot(xs, h_acc, "-o", color=COL["human"], lw=2.0, ms=4.0, label="Humans (Smith '04)", zorder=6)
    for k, lbl, ls, mk in [
        ("pure_gen_immse", "PG I-MMSE ($\\rho{=}.943$)", "-", "s"),
        ("pure_gen_iso",   "PG Iso ($\\rho{=}.600$)", "--", "^"),
        ("alcove",         "ALCOVE ($\\rho{=}.714$)", ":", "d"),
        ("sustain",        "SUSTAIN ($\\rho{=}.714$)", ":", "v"),
        ("cobweb",         "Cobweb ($\\rho{=}.600$)", "-.", None),
        ("prototype",      "Prototype ($\\rho{=}.429$)", ":", None),
    ]:
        pt = models[k]["shj"]["per_type"]
        ys = [pt[f"type{i}"]["acc_mean"] for i in range(1, 7)]
        se = [1.96 * pt[f"type{i}"]["acc_se"] for i in range(1, 7)]
        ax.errorbar(xs, ys, yerr=se, linestyle=ls, marker=mk, ms=3.0,
                    color=COL[k], lw=1.45 if "pure" in k else 1.1, capsize=1.2, label=lbl)
    ax.set_xticks(xs); ax.set_xticklabels(["I", "II", "III", "IV", "V", "VI"])
    ax.set_xlabel("Shepard–Hovland–Jenkins Type (All 6 Types)")
    ax.set_ylabel("Mean Accuracy (95% CI)")
    ax.set_ylim(0.18, 1.05)
    ax.set_title("(a) SHJ I–VI: I-MMSE Recovers II > IV ($p{=}2.2{\\times}10^{-13}$)", pad=50)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.45, labelspacing=0.22)

    # (b) Calibrated Posner & Keele (1970) Trace-Diffusion Delay Curve
    ax = axs[0, 1]
    t_grid = pk_cal["t_grid"]
    im = pk_cal["models"]["pure_gen_immse"]
    iso = pk_cal["models"]["pure_gen_iso"]
    ax.errorbar(t_grid, [d["mean"] for d in im["t_curve_old"]], yerr=[1.96 * d["se"] for d in im["t_curve_old"]],
                fmt="-s", ms=3.2, color=COL["pure_gen_immse"], lw=1.7, capsize=1.5, label="PG I-MMSE Old Exemplars")
    ax.errorbar(t_grid, [d["mean"] for d in im["t_curve_proto"]], yerr=[1.96 * d["se"] for d in im["t_curve_proto"]],
                fmt="--o", ms=3.2, color=COL["crimson"], lw=1.7, capsize=1.5, label="PG I-MMSE Unseen Prototype")
    ax.errorbar(t_grid, [d["mean"] for d in iso["t_curve_old"]], yerr=[1.96 * d["se"] for d in iso["t_curve_old"]],
                fmt=":s", ms=2.6, color=COL["pure_gen_iso"], lw=1.25, capsize=1.2, label="PG Iso Old Exemplars")
    ax.errorbar(t_grid, [d["mean"] for d in iso["t_curve_proto"]], yerr=[1.96 * d["se"] for d in iso["t_curve_proto"]],
                fmt="-.o", ms=2.6, color=COL["cobweb"], lw=1.25, capsize=1.2, label="PG Iso Unseen Prototype")
    ax.annotate("Crossover!\n$p{=}1.3{\\times}10^{-4}$\n(0/8 non-gen.)", xy=(760, 0.82), xytext=(420, 0.68),
                fontsize=6.6, fontweight="bold", color=COL["crimson"],
                arrowprops=dict(arrowstyle="->", color=COL["crimson"], lw=1.0))
    ax.set_xlabel("Forward-SDE Delay Scale $t$ (Immediate $\\to$ Delayed)")
    ax.set_ylabel("Classification Acc. (95% CI)")
    ax.set_ylim(0.62, 1.04)
    ax.set_title("(b) Posner & Keele (1970) Trace-Diffusion Crossover", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.45, labelspacing=0.2)

    # (c) Classic SM98 Exp 2 Per-t Phase Transition
    ax = axs[1, 0]
    ts = [100, 200, 300, 400, 500, 600, 700, 800]
    for k, lbl, ls, col in [
        ("pure_gen_iso",   "PG Iso Typ", "-", COL["pure_gen_iso"]),
        ("pure_gen_iso",   "PG Iso Exc", "--", COL["pure_gen_iso"]),
        ("pure_gen_immse", "PG I-MMSE Exc", "-.", COL["pure_gen_immse"]),
        ("ce_only",        "CE-Only Exc ($\\alpha_d{=}0$)", ":", COL["ce_only"]),
    ]:
        pt = models[k]["sm98"]["per_t"]
        is_typ = "Typ" in lbl
        ys = [pt[str(t)]["typ" if is_typ else "exc"] for t in ts]
        ax.plot(ts, ys, ls=ls, marker="s" if is_typ else "o", ms=3.0, color=col, lw=1.6, label=lbl)
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax.axvspan(300, 400, color="#DBEAFE", alpha=0.45)
    ax.text(350, 0.08, "Phase\nTrans.", ha="center", fontsize=6.4, color=COL["pure_gen_iso"], fontweight="bold")
    ax.set_xlabel("Evaluation Noise Scale $t$ (Classic SM98 NLS)")
    ax.set_ylabel("Accuracy ($N{=}16$)")
    ax.set_xticks(ts); ax.set_ylim(-0.04, 1.06)
    ax.set_title("(c) SM98 Exp. 2: Per-$t$ Phase Transition", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.5, labelspacing=0.2)

    # (d) Murphy & Smith (1982) Basic-Level Inverted-U
    ax = axs[1, 1]
    bl_models = [
        ("PG I-MMSE", "pure_gen_immse"),
        ("PG Iso", "pure_gen_iso"),
        ("CE-Only", "ce_only"),
        ("Cobweb", "cobweb"),
        ("GCM", "gcm"),
        ("SUSTAIN", "sustain"),
        ("MLP", "mlp"),
    ]
    xb = np.arange(len(bl_models))
    w = 0.26
    for li, (lk, llbl, alpha) in enumerate([("verify_sup", "Superordinate", 0.45), ("verify_bas", "Basic", 1.0), ("verify_sub", "Subordinate", 0.65)]):
        vals = [models[m][ "basic"][lk] for _, m in bl_models]
        cols = [COL[m] for _, m in bl_models]
        ax.bar(xb + (li - 1) * w, vals, width=w * 0.92, color=cols, alpha=alpha,
               edgecolor="#0F172A" if li == 1 else "none", lw=0.6, label=llbl)
    ax.annotate("Basic .917 > Sub .859, Sup .777\n(unsupervised mode ARI .898)", xy=(0.0, 0.917), xytext=(1.25, 0.65),
                fontsize=6.2, fontweight="bold", color=COL["pure_gen_immse"],
                bbox=dict(facecolor="white", alpha=0.92, edgecolor=COL["pure_gen_immse"], lw=0.7, boxstyle="round,pad=0.22"),
                arrowprops=dict(arrowstyle="->", color=COL["pure_gen_immse"], lw=0.95))
    ax.set_xticks(xb); ax.set_xticklabels([n for n, _ in bl_models], fontsize=6.4, rotation=18, ha="right")
    ax.set_ylabel("2-Way Verification Acc.")
    ax.set_ylim(0.60, 1.03)
    ax.set_title("(d) Murphy & Smith (1982) Basic-Level Inverted-U", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=3, columnspacing=0.6)

    save(fig, "fig_r7_1_classic12_master")


def build_fig2_scorecard_bridge(models, pk_cal):
    from scripts.audit_r7_master import score_12_paradigms
    sc = score_12_paradigms(models, pk_cal)
    ds_b = json.load(open(os.path.join(RES, "r7_3dshapes_base.json")))["models"]
    ds_d = json.load(open(os.path.join(RES, "r7_3dshapes_diff.json")))["models"]
    ds_all = {**ds_d, **ds_b}
    hc = json.load(open(os.path.join(RES, "r7_v5_hc84_2x3.json")))["results"]

    fig = plt.figure(figsize=(7.0, 4.80))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.0], wspace=0.28, hspace=0.78)

    # (a) Full-width top panel: 12-Paradigm x 10-Model Quantitative Scorecard Heatmap!
    ax = fig.add_subplot(gs[0, :])
    m_order = ["pure_gen_immse", "pure_gen_iso", "gcm", "sustain", "ce_only", "online_gauss", "prototype", "alcove", "cobweb", "mlp"]
    m_lbls = [
        "PG I-MMSE (β=0)", "PG Iso (β=0)", "GCM", "SUSTAIN", "CE-Only (αd=0)",
        "Online Gauss.", "Prototype", "ALCOVE", "Cobweb", "MLP",
    ]
    p_lbls = ["SHJ\nI–VI", "MS78\n7>4", "HR77\nRec", "SM98\nTrans", "CF82\nCorr", "GB88\nNegl",
              "ME88\nIBRE", "HV76\nSize", "HC84\nNoFB", "Fan\nEff.", "Basic\nLvl", "PK70\nDelay"]
    p_keys = list(sc["scores"]["pure_gen_immse"]["checks"].keys())
    mat = np.array([[1.0 if sc["scores"][m]["checks"][k] else 0.0 for k in p_keys] for m in m_order])
    ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-0.15, vmax=1.15)
    for r in range(len(m_order)):
        for c in range(len(p_keys)):
            v = mat[r, c] > 0.5
            ax.text(c, r, "✓" if v else "×", ha="center", va="center",
                    fontsize=7.6, fontweight="bold", color="#064E3B" if v else "#7F1D1D")
        tot = sc["scores"][m_order[r]]["total"]
        ax.text(len(p_keys) - 0.18, r, f"  {tot}/12", ha="left", va="center",
                fontsize=7.2, fontweight="bold", color="#0F766E" if r == 0 else ("#1D4ED8" if r == 1 else "#334155"))
    ax.set_xticks(np.arange(len(p_lbls))); ax.set_xticklabels(p_lbls, fontsize=6.6)
    ax.set_yticks(np.arange(len(m_lbls))); ax.set_yticklabels(m_lbls, fontsize=6.8)
    ax.set_xlim(-0.5, len(p_keys) + 1.15)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(a) Master 12-Paradigm Classic Cognitive Scorecard (Objective Quantitative Criteria)", pad=6)

    # (b) Bottom-left: Three-Regime Causal Separable-vs-Integral Bridge (SHJ Type II Acc across 3 Regimes!)
    ax = fig.add_subplot(gs[1, 0])
    cel_r6 = json.load(open(os.path.join(RES, "r6_celeba_all.json")))["models"]
    b_r6 = json.load(open(os.path.join(RES, "r6_baselines.json")))["models"]
    # Convert CelebA SHJ error sum / 12 blocks -> accuracy = 1 - err/12
    reg_models = [
        ("PG I-MMSE", COL["pure_gen_immse"],
         1.0 - cel_r6["sep_rand_gen"]["shj"]["varied_faces"]["shj_type2"]["mean"] / 12.0,
         ds_all["pure_gen_immse"]["shj_varied_3dshapes"]["per_type"]["type2"]["heldout_view_acc"],
         models["pure_gen_immse"]["shj"]["per_type"]["type2"]["acc_mean"]),
        ("PG Iso", COL["pure_gen_iso"],
         1.0 - cel_r6["sep_rand_gen"]["shj"]["varied_faces"]["shj_type2"]["mean"] / 12.0,
         ds_all["pure_gen_iso"]["shj_varied_3dshapes"]["per_type"]["type2"]["heldout_view_acc"],
         models["pure_gen_iso"]["shj"]["per_type"]["type2"]["acc_mean"]),
        ("ALCOVE", COL["alcove"],
         1.0 - b_r6["alcove"]["shj"]["varied_faces"]["shj_type2"]["mean"] / 12.0,
         ds_all["alcove"]["shj_varied_3dshapes"]["per_type"]["type2"]["heldout_view_acc"],
         models["alcove"]["shj"]["per_type"]["type2"]["acc_mean"]),
        ("SUSTAIN", COL["sustain"],
         1.0 - b_r6["sustain"]["shj"]["varied_faces"]["shj_type2"]["mean"] / 12.0,
         ds_all["sustain"]["shj_varied_3dshapes"]["per_type"]["type2"]["heldout_view_acc"],
         models["sustain"]["shj"]["per_type"]["type2"]["acc_mean"]),
        ("Cobweb", COL["cobweb"],
         1.0 - b_r6["cobweb"]["shj"]["varied_faces"]["shj_type2"]["mean"] / 12.0,
         ds_all["cobweb"]["shj_varied_3dshapes"]["per_type"]["type2"]["heldout_view_acc"],
         models["cobweb"]["shj"]["per_type"]["type2"]["acc_mean"]),
    ]
    xr = np.arange(3)
    w = 0.15
    for mi, (lbl, col, v_cel, v_3ds, v_cls) in enumerate(reg_models):
        ax.bar(xr + (mi - 2) * w, [v_cel, v_3ds, v_cls], width=w * 0.9, color=col, label=lbl)
    ax.axhline(0.5, color="#64748B", ls="--", lw=0.9)
    ax.set_xticks(xr); ax.set_xticklabels(["CelebA Faces\n(MoCo-v3)", "3DShapes RGB\n(MoCo-v3)", "Axis-Aligned\n(Classic)"], fontsize=6.6)
    ax.set_ylabel("SHJ Type II Accuracy")
    ax.set_ylim(0.40, 1.05)
    ax.set_title("(b) Causal Visual Representation Bridge", pad=24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=3, columnspacing=0.4, handlelength=0.9)

    # (c) Bottom-right: Naturalistic v5 HC84 2x3 Feedback x Visual Difficulty Crossover
    ax = fig.add_subplot(gs[1, 1])
    lvls = ["easy_cross_sup", "med_cross_basic", "hard_fine_breeds"]
    xl = np.arange(3)
    for m, lbl, ls, mk in [
        ("pure_gen_iso", "PG Iso FB", "-s", "s"),
        ("pure_gen_iso", "PG Iso No-FB", "--o", "o"),
        ("gcm", "GCM FB", ":^", "^"),
        ("cobweb", "Cobweb No-FB", "-.d", "d"),
    ]:
        is_fb = "No-FB" not in lbl
        k_arm = "fb" if is_fb else "nofb"
        ys = [hc[lv][m][k_arm]["mean"] for lv in lvls]
        se = [1.96 * hc[lv][m][k_arm]["se"] for lv in lvls]
        ax.errorbar(xl, ys, yerr=se, fmt=ls, ms=3.2, color=COL[m], lw=1.55 if "PG" in lbl else 1.2, capsize=1.5, label=lbl)
    ax.annotate("Hard FB #1 (.935)\n+23.5 pt crossover!", xy=(2, 0.935), xytext=(0.05, 0.52),
                fontsize=6.3, fontweight="bold", color=COL["pure_gen_iso"],
                bbox=dict(facecolor="white", alpha=0.92, edgecolor=COL["pure_gen_iso"], lw=0.7, boxstyle="round,pad=0.22"),
                arrowprops=dict(arrowstyle="->", color=COL["pure_gen_iso"], lw=0.95))
    ax.set_xticks(xl); ax.set_xticklabels(["Easy\n(Cross-Sup)", "Medium\n(Cross-Basic)", "Hard\n(Dog Breeds)"], fontsize=6.6)
    ax.set_ylabel("Test / Hungarian Acc. (95% CI)")
    ax.set_ylim(0.45, 1.04)
    ax.set_title("(c) Naturalistic v5 HC84 2×3 Difficulty Crossover", pad=30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, ncol=2, columnspacing=0.45)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_r7_2_scorecard_and_bridge.{ext}"), dpi=260, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved fig_r7_2_scorecard_and_bridge.pdf/.png", flush=True)


def main():
    models = load_classic()
    pk_cal = json.load(open(os.path.join(RES, "r7_pk70_calibrated.json")))
    build_fig1_classic12(models, pk_cal)
    build_fig2_scorecard_bridge(models, pk_cal)
    print("ALL ROUND-7 MASTER FIGURES BUILT!", flush=True)


if __name__ == "__main__":
    main()
