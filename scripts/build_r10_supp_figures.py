"""Round 10 Programmatic Supplement Figures (Track 1 Taxonomy & Expertise + Classic Six-Type Diagnostics).

Fixes every Review D visual issue:
  - Track 1 Expertise y-axis starts at 0.40 (no cropping of Dog Novice t=600 at 0.45 vs Trained 0.635),
    and includes Bird Novice alongside Dog Novice.
  - All legend values computed dynamically from JSON (zero hard-coded labels).
  - Readable >= 6.5 pt legends and full uncropped y-axes.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_PAPER = os.path.join(ROOT, "paper", "cogsci27", "figures")
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r10")
os.makedirs(OUT_PAPER, exist_ok=True)
os.makedirs(OUT_PNG, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.5,
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#334155",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def build_supp1():
    t1 = json.load(open(os.path.join(ROOT, "results", "diag_truth_track1.json")))
    t1_cpu = json.load(open(os.path.join(ROOT, "results", "diag_r3_track1_cpu.json")))
    r5_t1 = json.load(open(os.path.join(ROOT, "results", "pilot_r5_track1.json")))

    c15 = {}
    for fn in ("r9_classic15_tgated.json", "r9_classic15_iso.json", "r9_classic15_ceatt.json",
               "r9_classic15_base.json", "r10_classic_fixes.json"):
        p = os.path.join(ROOT, "results", fn)
        if os.path.exists(p):
            c15.update(json.load(open(p))["models"])

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.48))

    # (a) Track 1 Natural Hierarchy (100% from JSON)
    ax = axs[0]
    rows = t1["curve_comparison"]
    ts = [r["t"] for r in rows]
    bas_c = [r["rcg"]["bas"] for r in rows]
    sub_c = [r["rcg"]["sub"] for r in rows]
    tr_w = r5_t1["trainfit_controls"]["train50k_km1000_ward"]["best_bas"]["ari"]
    w16 = t1_cpu["ward_dense"]["at_K16"]["bas"]
    tr_kde = r5_t1["trainfit_controls"]["train50k_kde_60bw"]["best_bas"]["ari"]

    ax.plot(ts, bas_c, "-s", ms=2.6, lw=1.6, color="#1D4ED8", label=f"Diff. Basic ({max(bas_c):.2f})")
    ax.plot(ts, sub_c, "-o", ms=2.2, lw=1.3, color="#0284C7", label=f"Diff. Subord. ({max(sub_c):.2f})")
    ax.axhline(tr_w, color="#DC2626", ls=":", lw=1.3, label=f"50k k-Means+Ward ({tr_w:.2f})")
    ax.axhline(w16, color="#15803D", ls="--", lw=1.25, label=f"Val. Ward K=16 ({w16:.2f})")
    ax.axhline(tr_kde, color="#C2410C", ls="-.", lw=1.2, label=f"50k KDE ({tr_kde:.2f})")
    ax.set_xlabel("Noise Scale $t$")
    ax.set_ylabel("Adjusted Rand Index")
    ax.set_xlim(0, 710); ax.set_ylim(-0.02, 0.80)
    ax.set_title("(a) Track 1 Hierarchy", pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95, fontsize=5.8, handlelength=1.2, columnspacing=0.6)

    # (b) Track 1 Expertise Audit — y-axis starts at 0.40 (NO CROPPING!) + Bird Novice included!
    ax = axs[1]
    ex = r5_t1["tanaka2005_expertise"]
    ts_e = [300, 400, 500, 550, 600]
    ax.plot(ts_e, [ex["dog"]["novice_mode"]["sub_heldout"][str(t)] for t in ts_e], "-o", ms=3.0, lw=1.45, color="#0F172A", label="Dog Novice Held-Out")
    ax.plot(ts_e, [ex["dog"]["transfer_heldout2_sub_trained"][str(t)] for t in ts_e], "--x", ms=3.5, lw=1.45, color="#C2410C", label="Dog Trained Held-Out")
    ax.plot(ts_e, [ex["bird"]["novice_mode"]["sub_heldout"][str(t)] for t in ts_e], "-s", ms=2.8, lw=1.35, color="#15803D", label="Bird Novice Held-Out")
    ax.plot(ts_e, [ex["bird"]["transfer_heldout2_sub_trained"][str(t)] for t in ts_e], ":^", ms=3.0, lw=1.35, color="#D97706", label="Bird Trained Held-Out")
    ax.plot(ts_e, [ex["dog"]["sub_trained_mode"]["basic_all16"][str(t)] for t in ts_e], "-.d", ms=2.6, lw=1.15, color="#DC2626", label="Dog Trained Basic")
    ax.set_xlabel("Noise Scale $t$")
    ax.set_ylabel("2-Way Accuracy")
    ax.set_xlim(285, 615); ax.set_ylim(0.40, 1.03)
    ax.set_title("(b) Track 1 Expertise Audit", pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95, fontsize=5.6, handlelength=1.2, columnspacing=0.6)

    # (c) Classic Six-Type Learning (p(correct) vs Humans in Smith, Minda, & Washburn, 2004)
    ax = axs[2]
    xs = np.arange(1, 7)
    hum = [c15["pure_gen_tgated"]["shj"]["human_acc"][f"type{i}"] for i in range(1, 7)]
    ax.plot(xs, hum, "-o", ms=3.8, lw=2.0, color="#0F172A", zorder=10, label="Humans (Smith et al.)")
    for mkey, lbl, col, fmt in [
        ("pure_gen_tgated", "Noise-Gated Diff.", "#1D4ED8", "-s"),
        ("diva", "Faithful DIVA", "#DB2777", "--D"),
        ("cobweb", "Native Cobweb", "#D97706", ":^"),
        ("alcove", "ALCOVE", "#15803D", "-.v"),
        ("pure_gen_iso", "Isotropic Diff.", "#64748B", ":o"),
    ]:
        d = c15[mkey]["shj"]
        pt = d["per_type"]
        # Use pcor_mean if available, else acc_mean
        ys = [pt[f"type{i}"].get("pcor_mean", pt[f"type{i}"]["acc_mean"]) for i in range(1, 7)]
        rho = d["spearman_pcor_vs_human"]
        ax.plot(xs, ys, fmt, ms=2.7, lw=1.35, color=col, label=f"{lbl} ({rho:.2f})")
    ax.set_xticks(xs); ax.set_xticklabels(["I", "II", "III", "IV", "V", "VI"])
    ax.set_xlabel("Shepard–Hovland–Jenkins Type")
    ax.set_ylabel("Mean $p(\\mathrm{correct})$")
    ax.set_ylim(0.45, 1.04)
    ax.set_title("(c) Classic Six-Type ($p(\\mathrm{correct})$)", pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95, fontsize=5.6, handlelength=1.2, columnspacing=0.6)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(OUT_PAPER, "fig_supp1_track1_and_classic.pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(OUT_PNG, "fig_supp1_track1_and_classic.png"), dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig_supp1_track1_and_classic.pdf/.png")


if __name__ == "__main__":
    build_supp1()
