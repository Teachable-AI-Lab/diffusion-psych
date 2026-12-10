"""Build Round-8 Publication Figure: Generative Advantage, Scale-Space Inference, & Quantitative Human Fit."""
from __future__ import annotations

import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_DIR = os.path.join(ROOT, "figures", "cogsci27_r8")
PAPER_FIG_DIR = os.path.join(ROOT, "paper", "cogsci27", "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    synth = json.load(open(os.path.join(ROOT, "results", "r8_nat_tgated_and_synthesis.json")))["nat_synthesis_v5"]
    ym_pt = json.load(open(os.path.join(ROOT, "results", "r8_ym98_per_t.json")))
    d1 = json.load(open(os.path.join(ROOT, "results", "r8_canon15_diff1.json")))
    d2 = json.load(open(os.path.join(ROOT, "results", "r8_canon15_diff2.json")))
    d3 = json.load(open(os.path.join(ROOT, "results", "r8_canon15_base_tg.json")))
    c15 = {}
    c15.update(d1["models"])
    c15.update(d2["models"])
    c15.update(d3["models"])

    # Load human fit across all 5 published human CSV datasets from Round 7 JSONs
    r7 = {}
    for fn in ("r7_classic12_immse.json", "r7_classic12_iso.json", "r7_classic12_ce.json", "r7_classic12_baselines.json"):
        r7.update(json.load(open(os.path.join(ROOT, "results", fn)))["models"])

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.7), dpi=300)
    plt.subplots_adjust(left=0.085, right=0.975, top=0.91, bottom=0.11, wspace=0.36, hspace=0.48)

    # ------------------------------------------------------------------
    # (a) Naturalistic v5 Reverse-SDE Mental Prototype Synthesis (N=24)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    metrics = ["Unseen Proto.\nCosine Sim.", "2-Way Unseen\nProto. ID", "1-NN Held-Out\nPhoto Retrieval"]
    pg_m = [synth["pure_gen_iso"]["same_proto_cos_mean"], synth["pure_gen_iso"]["proto_id_acc_mean"], synth["pure_gen_iso"]["nn1_heldout_acc_mean"]]
    pg_ci = [1.96 * synth["pure_gen_iso"][k] / np.sqrt(24) for k in ("same_proto_cos_sd", "proto_id_acc_sd", "nn1_heldout_acc_sd")]
    ce_m = [synth["ce_only"]["same_proto_cos_mean"], synth["ce_only"]["proto_id_acc_mean"], synth["ce_only"]["nn1_heldout_acc_mean"]]
    ce_ci = [1.96 * synth["ce_only"][k] / np.sqrt(24) for k in ("same_proto_cos_sd", "proto_id_acc_sd", "nn1_heldout_acc_sd")]

    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(x - w / 2, pg_m, w, yerr=pg_ci, capsize=2.5, color="#0072B2", label=r"Pure-Gen ($\beta{=}0$)", edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x + w / 2, ce_m, w, yerr=ce_ci, capsize=2.5, color="#D55E00", alpha=0.85, label=r"CE-Only ($\alpha_d{=}0$)", edgecolor="white", linewidth=0.5)
    ax.axhline(0.5, color="#777777", ls="--", lw=0.7, alpha=0.7)
    for bar, val in zip(b1, pg_m):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.035, f"{val:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#004c77")
    for bar, val in zip(b2, ce_m):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.035, f"{val:.2f}", ha="center", va="bottom", fontsize=6.7, color="#8a3c00")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=6.9)
    ax.set_ylim(0.0, 1.26)
    ax.set_ylabel("Score from Pure Noise", fontsize=7.6)
    ax.set_title("(a) v5 DDIM Prototype Synthesis ($N{=}24$)", fontweight="bold", fontsize=8.3, pad=5)
    ax.legend(frameon=False, loc="upper center", ncol=2, columnspacing=0.8, fontsize=6.6)
    ax.text(0.98, 0.06, "Cos: $t{=}32.9$\n$p{=}7.5{\\times}10^{-21}$", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.3, bbox=dict(boxstyle="round,pad=0.2", fc="#f0f6fa", ec="#0072B2", lw=0.6))

    # ------------------------------------------------------------------
    # (b) Yamauchi & Markman (1998) Scale-Space Feature Inference (N=24)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    tg = ym_pt["t_grid"]
    m_tg = ym_pt["models"]["pure_gen_tgated"]
    m_iso = ym_pt["models"]["pure_gen_iso"]
    m_ce = ym_pt["models"]["ce_only"]
    ax.plot(tg, [m_tg["proto_inf_acc"][str(t)] for t in tg], "-o", ms=3.5, lw=1.6, color="#009E73", label="PG t-Gated: Proto. Inf.")
    ax.plot(tg, [m_iso["proto_inf_acc"][str(t)] for t in tg], "--s", ms=3.0, lw=1.3, color="#0072B2", label="PG Iso: Proto. Inf.")
    ax.plot(tg, [m_tg["ex_inf_acc"][str(t)] for t in tg], ":^", ms=3.0, lw=1.3, color="#009E73", alpha=0.85, label="PG t-Gated: Exemp. Inf.")
    ax.plot(tg, [m_ce["proto_inf_acc"][str(t)] for t in tg], "-x", ms=3.5, lw=1.2, color="#D55E00", label="CE-Only: Proto. Inf.")
    ax.axhline(0.0, color="#666666", ls=":", lw=0.7)
    ax.text(110, 0.16, "Fine $t$: Exact\nexemplar (0111)", fontsize=6.2, color="#005544")
    ax.text(535, 0.62, "Coarse $t$: Unseen\nprototype (1111)\n$p{=}3.9{\\times}10^{-25}$", fontsize=6.2, color="#005544",
            bbox=dict(boxstyle="round,pad=0.2", fc="#eef9f5", ec="#009E73", lw=0.6))
    ax.set_xlabel("Evaluation Noise Scale $t$ (Fine $\\to$ Coarse)", fontsize=7.6)
    ax.set_ylabel("Missing-Feature Inference Acc.", fontsize=7.6)
    ax.set_ylim(-0.04, 1.09)
    ax.set_title("(b) YM98 Scale-Space Feature Inference", fontweight="bold", fontsize=8.3, pad=5)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=6.1)

    # ------------------------------------------------------------------
    # (c) Kruschke/Garner Filtration vs Condensation (N=24)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    order_fc = [
        ("pure_gen_tgated", "PG t-Gated"),
        ("pure_gen_immse", "PG I-MMSE"),
        ("pure_gen_iso", "PG Iso"),
        ("ce_only", "CE-Only"),
        ("gcm", "GCM"),
        ("sustain", "SUSTAIN"),
        ("cobweb", "Cobweb"),
        ("alcove", "ALCOVE"),
        ("mlp", "MLP"),
        ("prototype", "Proto.*"),
    ]
    labels_fc = [lbl for _, lbl in order_fc]
    filt_v = [c15[m]["filtration"]["filt_early_mean"] for m, _ in order_fc]
    cond_v = [c15[m]["filtration"]["cond_early_mean"] for m, _ in order_fc]
    xx = np.arange(len(order_fc))
    w2 = 0.36
    ax.bar(xx - w2 / 2, filt_v, w2, color="#0072B2", label="Filtration (1 rel. dim)")
    ax.bar(xx + w2 / 2, cond_v, w2, color="#E69F00", label="Condensation (XOR)")
    ax.axhline(0.5, color="#888888", ls="--", lw=0.7)
    ax.set_xticks(xx)
    ax.set_xticklabels(labels_fc, rotation=32, ha="right", fontsize=6.5)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Early-Block Acc. (Blks 1–4)", fontsize=7.6)
    ax.set_title("(c) Filtration vs. Condensation ($w_{\\mathrm{rel}}/w_{\\mathrm{irr}}{=}2818\\times$)", fontweight="bold", fontsize=8.0, pad=5)
    ax.legend(frameon=False, loc="upper center", fontsize=6.4, ncol=2, columnspacing=0.8)
    ax.text(0.98, 0.05, "*Proto fails XOR", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.0, bbox=dict(boxstyle="round,pad=0.18", fc="#fff8eb", ec="#E69F00", lw=0.6))

    # ------------------------------------------------------------------
    # (d) Mean Quantitative Human Fit Across All 5 Human CSV Benchmarks
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    pretty = {
        "pure_gen_immse": "PG I-MMSE ($\\beta{=}0$)",
        "ce_only": "CE-Only ($\\alpha_d{=}0$)",
        "pure_gen_iso": "PG Iso ($\\beta{=}0$)",
        "sustain": "SUSTAIN",
        "gcm": "GCM",
        "cobweb": "Cobweb",
        "mlp": "MLP",
        "prototype": "Prototype",
        "online_gauss": "Online Gauss.",
        "alcove": "ALCOVE",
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
    cols = []
    for _, m in rows:
        if m == "pure_gen_immse":
            cols.append("#009E73")
        elif m == "pure_gen_iso":
            cols.append("#0072B2")
        elif m == "ce_only":
            cols.append("#D55E00")
        else:
            cols.append("#8c96a0")
    bars = ax.barh(yy, [v for v, _ in rows], height=0.66, color=cols, edgecolor="white", linewidth=0.4)
    for bar, (v, m) in zip(bars, rows):
        fw = "bold" if m in ("pure_gen_immse", "pure_gen_iso") else "normal"
        ax.text(v + 0.008, bar.get_y() + bar.get_height() / 2, f".{int(round(v*1000)):03d}", va="center", ha="left", fontsize=6.6, fontweight=fw)
    ax.set_yticks(yy)
    ax.set_yticklabels([pretty[m] for _, m in rows], fontsize=6.8)
    ax.set_xlim(0.45, 0.86)
    ax.set_xlabel("Mean Spearman $\\rho$ (5 Published Human CSVs)", fontsize=7.6)
    ax.set_title("(d) Quantitative Fit to 5 Human Datasets", fontweight="bold", fontsize=8.3, pad=5)

    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, f"fig_r8_generative_advantage.{ext}")
        fig.savefig(p, dpi=300)
        if ext == "pdf":
            shutil.copy2(p, os.path.join(PAPER_FIG_DIR, f"fig_r8_generative_advantage.{ext}"))
    plt.close(fig)
    print("BUILT fig_r8_generative_advantage.{pdf,png} successfully!", flush=True)


if __name__ == "__main__":
    main()
