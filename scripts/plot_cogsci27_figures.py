"""Generate publication-ready CogSci 2027 figures for the End-to-End Neurosymbolic Diffusion-Psych paper.

Reads:
  results/track1_natural_rcg.json
  results/zw_basic_idiff.json, results/zw_basic_edm2.json (pixel / VAE diffusion ablations)
  results/track2_imagenet_suite.json
  results/track2_celeba_suite.json
  data_human/ms78_exp2_human.csv, data_human/shj_smith2004_human.csv

Writes (to figures/cogsci27_e2e/):
  fig1_track1_natural_taxonomy.{pdf,png}
  fig2_sm98_transition_and_modes.{pdf,png}
  fig3_hr77_and_hv76_imagenet.{pdf,png}
  fig4_ms78_and_shj_celeba.{pdf,png}
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "figures", "cogsci27_e2e")
os.makedirs(OUT, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_BLK = "#111111"
C_BLU = "#0072B2"
C_VER = "#D55E00"
C_GRN = "#009E73"
C_ORG = "#E69F00"
C_SKY = "#56B4E9"
C_PNK = "#CC79A7"
C_GRY = "#777777"

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "figure.dpi": 200,
    "lines.linewidth": 1.6,
})


def save(fig, name, w_pad=1.08):
    fig.tight_layout(w_pad=w_pad)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {os.path.join(OUT, name)}.pdf/.png")


def plot_fig1_track1():
    p = os.path.join(ROOT, "results", "track1_natural_rcg.json")
    if not os.path.exists(p):
        print("Skipping fig1 (missing track1_natural_rcg.json)")
        return
    d = json.load(open(p))
    fig, axs = plt.subplots(2, 2, figsize=(9.8, 5.4))

    # (a) Basic-level emergence: Held-out CU(t) + Mode-tree ARI(t) + Pixel/VAE comparison
    ax = axs[0, 0]
    curve = d["exp1_1_curve"]
    ts = [r["t"] for r in curve]
    cu = [r["CU_ho"] for r in curve]
    ari_sub = [r["ari_sub"] for r in curve]
    ari_bas = [r["ari_basic"] for r in curve]
    ari_sup = [r["ari_sup"] for r in curve]

    ax.plot(ts, ari_sub, "-o", ms=3, color=C_SKY, label="RCG ARI: Subordinate")
    ax.plot(ts, ari_bas, "-s", ms=3.5, color=C_BLU, lw=2.0, label="RCG ARI: Basic")
    ax.plot(ts, ari_sup, "-^", ms=3, color=C_GRY, label="RCG ARI: Superordinate")
    ax.plot(ts, cu, "--", color=C_VER, lw=2.0, label="Held-out CU $I_{HO}(Z;C)$")

    # Overlay pixel/VAE diffusion flat ARI if present
    for fn, lbl, col in [("zw_basic_idiff.json", "Pixel Diff ARI (Basic)", C_GRN),
                         ("zw_basic_edm2.json", "SD-VAE Diff ARI (Basic)", C_PNK)]:
        fp = os.path.join(ROOT, "results", fn)
        if os.path.exists(fp):
            jd = json.load(open(fp))
            ax.plot(jd["t_ref"], jd["ari"]["basic"], ":", color=col, lw=1.3, label=lbl)

    ax.set_xlabel("Diffusion Noise Level $t$ (fine $\\rightarrow$ coarse)")
    ax.set_ylabel("ARI / Held-Out CU (nats/dim)")
    ax.set_title("(a) Emergent Hierarchy & Basic-Level Peak (Rosch 1976)")
    ax.set_xlim(0, 720)
    ax.set_ylim(-0.03, 0.92)
    ax.legend(loc="upper left", frameon=False, ncol=1, fontsize=6.2)

    # Inset: Corter-Gluck p(c)*D(c) across ground-truth levels (top-right clear area)
    gt = d["exp1_1_gt_levels"]
    ins = ax.inset_axes([0.62, 0.61, 0.35, 0.34])
    lvls = ["subordinate", "basic", "superordinate"]
    vals = [gt[k]["mean_pD"] * 1000 for k in lvls]
    cols = [C_SKY, C_BLU, C_GRY]
    ins.bar([0, 1, 2], vals, color=cols, width=0.58)
    ins.set_xticks([0, 1, 2])
    ins.set_xticklabels(["Sub", "Basic", "Sup"])
    ins.set_title("Corter-Gluck $p(c)D(c)$", fontsize=6.4, pad=2)
    ins.set_ylabel("$\\times 10^{-3}$", fontsize=6)
    ins.tick_params(labelsize=6)
    ins.patch.set_alpha(0.92)

    # (b) Reconciling Rosch (1976) & Mace (2009)
    ax = axs[0, 1]
    mace = sorted(d["exp1_4_mace"], key=lambda r: r["t"])
    tm = [r["t"] for r in mace]
    ax.plot(tm, [r["acc2_basic"] for r in mace], "-s", ms=3, color=C_BLU, lw=2.0, label="Verify (Prototype): Basic")
    ax.plot(tm, [r["acc2_sub"] for r in mace], "-o", ms=2.5, color=C_SKY, label="Verify (Prototype): Subordinate")
    ax.plot(tm, [r["acc2_sup"] for r in mace], "-^", ms=2.5, color=C_GRY, label="Verify (Prototype): Superordinate")
    # Overlay nearest-mode superordinate vs basic (Mace go/no-go union-of-modes readout)
    ax.plot(ts, [r["nn_sup"] for r in curve], "--", color=C_VER, lw=1.8, label="Nearest-Mode (Mace): Superord.")
    ax.plot(ts, [r["nn_basic"] for r in curve], "--", color=C_ORG, lw=1.5, label="Nearest-Mode (Mace): Basic")
    ax.invert_xaxis()  # reverse denoising time: coarse (700) -> fine (10)
    ax.set_xlabel("Reverse Denoising Time $t$ (coarse/fast $\\rightarrow$ fine/slow)")
    ax.set_ylabel("Accuracy")
    ax.set_title("(b) Reconciling Rosch (1976) & Macé et al. (2009)")
    ax.set_ylim(0.35, 1.02)
    ax.legend(loc="lower right", frameon=False, fontsize=6.4)

    # (c) Jolicoeur et al. (1984) Atypical Entry-Level Shift + Rosch (1975) Vehicle Typicality
    ax = axs[1, 0]
    jgk = d["exp1_3_jolicoeur"]
    sps = ["bald eagle", "robin", "goldfinch", "king penguin", "ostrich", "flamingo"]
    gaps = [jgk[s]["sub_minus_basic_pmi"] for s in sps]
    merges = [jgk[s]["merged_with_other_birds_by_t"]["500"] for s in sps]
    bar_c = [C_BLU if jgk[s]["group"] == "typical" else C_VER for s in sps]
    x = np.arange(len(sps))
    ax.bar(x - 0.18, gaps, width=0.35, color=bar_c, label="Sub $-$ Basic PMI gap")
    ax.bar(x + 0.18, merges, width=0.35, color=C_SKY, alpha=0.85, hatch="//", edgecolor=C_BLK, lw=0.5,
           label="Merged w/ other birds ($t=500$)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Eagle\n(typ)", "Robin\n(typ)", "Finch\n(typ)", "Penguin\n(atyp)", "Ostrich\n(atyp)", "Flamingo\n(atyp)"], fontsize=7)
    ax.set_ylabel("PMI Gap / Merge Fraction")
    ax.set_ylim(0, 0.88)
    ax.set_title("(c) Atypical Entry-Level Shift (Jolicoeur et al. 1984)")
    ax.axvline(2.5, color=C_GRY, ls=":", lw=1)
    ax.legend(loc="upper right", frameon=False, fontsize=6.4)

    # Inset: Rosch (1975) Vehicle Typicality rho=0.75 (cleanly in upper-left headroom above typical bars)
    veh = d["exp1_2_typicality"]["vehicle"]
    ins2 = ax.inset_axes([0.11, 0.56, 0.36, 0.34])
    vnames = veh["names"]
    hx = [-veh["human_ratings"][k] for k in vnames]
    my = [veh["scores_t500"][k] for k in vnames]
    ins2.scatter(hx, my, color=C_BLU, s=15)
    for k, xi, yi in zip(vnames, hx, my):
        if k in ("car", "truck", "boat", "two_wheeler"):
            ins2.annotate(k.replace("two_wheeler", "bike"), (xi, yi), fontsize=5.3, xytext=(2, 1), textcoords="offset points")
    ins2.set_title(f"Vehicle Typ. ($\\rho={veh['clean_z_rho']:.2f}$)", fontsize=6.2, pad=2)
    ins2.set_xlabel("Human (Rosch 75)", fontsize=5.4)
    ins2.set_ylabel("RDM", fontsize=5.4)
    ins2.tick_params(labelsize=5.4)
    ins2.patch.set_alpha(0.92)

    # (d) Tanaka & Taylor (1991) Unlabeled Perceptual Expertise 2x2 Crossover (3-seed mean ± SE)
    ax = axs[1, 1]
    p_cb = os.path.join(ROOT, "results", "track1_cobweb_bridge.json")
    models = ["novice", "dog_expert", "bird_expert"]
    mlbls = ["Novice\n(Base RCG)", "Dog-Expert\n(Unlabeled, 3s)", "Bird-Expert\n(Unlabeled, 3s)"]
    x = np.arange(len(models))
    w = 0.34
    if os.path.exists(p_cb):
        ms = json.load(open(p_cb))["exp1_5_multiseed_expertise"]
        dog_v = [ms[m]["dog"]["sub_ver_550"]["mean"] if isinstance(ms[m]["dog"]["sub_ver_550"], dict) else ms[m]["dog"]["sub_ver_550"] for m in models]
        dog_se = [ms[m]["dog"]["sub_ver_550"]["se"] if isinstance(ms[m]["dog"]["sub_ver_550"], dict) else 0.0 for m in models]
        bird_v = [ms[m]["bird"]["sub_ver_550"]["mean"] if isinstance(ms[m]["bird"]["sub_ver_550"], dict) else ms[m]["bird"]["sub_ver_550"] for m in models]
        bird_se = [ms[m]["bird"]["sub_ver_550"]["se"] if isinstance(ms[m]["bird"]["sub_ver_550"], dict) else 0.0 for m in models]
        dog_sep = [ms[m]["dog"]["sep500"]["mean"] if isinstance(ms[m]["dog"]["sep500"], dict) else ms[m]["dog"]["sep500"] for m in models]
        bird_sep = [ms[m]["bird"]["sep500"]["mean"] if isinstance(ms[m]["bird"]["sep500"], dict) else ms[m]["bird"]["sep500"] for m in models]
        ax.bar(x - w / 2, dog_v, yerr=dog_se, capsize=2.5, width=w, color=C_ORG, label="Held-out Dogs (Sub. Ver. @ t=550)")
        ax.bar(x + w / 2, bird_v, yerr=bird_se, capsize=2.5, width=w, color=C_GRN, label="Held-out Birds (Sub. Ver. @ t=550)")
        for i, (dv, dse, bv, bse, ds, bs) in enumerate(zip(dog_v, dog_se, bird_v, bird_se, dog_sep, bird_sep)):
            ax.text(i - w / 2, dv + dse + 0.015, f"{dv:.2f}\n(sep {ds:.1f})", ha="center", va="bottom", fontsize=6.1)
            ax.text(i + w / 2, bv + bse + 0.015, f"{bv:.2f}\n(sep {bs:.1f})", ha="center", va="bottom", fontsize=6.1)
        ax.set_ylim(0.40, 1.16)
        ax.set_ylabel("Coarse Sub. Verification (t=550)")
    else:
        exp = d["exp1_5_expertise"]
        dog_sep = [exp[m]["dog"]["sep_t500"] for m in models]
        bird_sep = [exp[m]["bird"]["sep_t500"] for m in models]
        dog_ari = [exp[m]["dog"]["peak_ari_sub"] for m in models]
        bird_ari = [exp[m]["bird"]["peak_ari_sub"] for m in models]
        ax.bar(x - w / 2, dog_ari, width=w, color=C_ORG, label="Held-out Dogs (Sub. ARI)")
        ax.bar(x + w / 2, bird_ari, width=w, color=C_GRN, label="Held-out Birds (Sub. ARI)")
        for i, (da, ba, ds, bs) in enumerate(zip(dog_ari, bird_ari, dog_sep, bird_sep)):
            ax.text(i - w / 2, da + 0.02, f"{da:.2f}\n(sep {ds:.1f})", ha="center", va="bottom", fontsize=6.2)
            ax.text(i + w / 2, ba + 0.02, f"{ba:.2f}\n(sep {bs:.1f})", ha="center", va="bottom", fontsize=6.2)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Subordinate Mode ARI (Held-Out Val)")
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls)
    ax.set_title("(d) Unlabeled Expertise Shift (Tanaka & Taylor 1991)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.4)

    save(fig, "fig1_track1_natural_taxonomy")


def _load_step1_rdm():
    """Return the upgraded uniform zero-hack RDM run (lora_k2_x0norm) if finished, else None."""
    p = os.path.join(ROOT, "results", "track2_step1_lora_k2_x0norm.json")
    if os.path.exists(p):
        return json.load(open(p))
    return None


def plot_fig2_sm98():
    p = os.path.join(ROOT, "results", "track2_imagenet_suite.json")
    if not os.path.exists(p):
        print("Skipping fig2 (missing track2_imagenet_suite.json)")
        return
    d = json.load(open(p))["exp2_1_sm98"]
    s1 = _load_step1_rdm()
    if s1 and "exp2_1_sm98" in s1:
        for k in ("rdm_nls", "rdm_ls", "rdm_shuf", "rdm_untrained"):
            if k in s1["exp2_1_sm98"]:
                d[k] = s1["exp2_1_sm98"][k]
    segs = np.arange(1, 11)
    fig, axs = plt.subplots(2, 2, figsize=(9.8, 5.3))

    # (a) End-to-End RDM vs Controls (NLS, LS, Shuffled, Untrained)
    ax = axs[0, 0]
    for key, lbl, col, ls in [
        ("rdm_nls", "RDM NLS: Typical", C_BLU, "-"),
        ("rdm_ls", "RDM LS Control", C_GRN, "--"),
        ("rdm_shuf", "RDM Shuffled Control", C_GRY, ":"),
    ]:
        if key in d:
            m = np.array(d[key]["typ"]["mean"])
            ci = np.array(d[key]["typ"]["ci95"])
            ax.plot(segs, m, ls, color=col, label=lbl)
            ax.fill_between(segs, m - ci, m + ci, color=col, alpha=0.14)
    if "rdm_nls" in d and d["rdm_nls"]["exc"]:
        m = np.array(d["rdm_nls"]["exc"]["mean"])
        ci = np.array(d["rdm_nls"]["exc"]["ci95"])
        ax.plot(segs, m, "-^", ms=4, color=C_VER, lw=2.0, label="RDM NLS: Exception")
        ax.fill_between(segs, m - ci, m + ci, color=C_VER, alpha=0.18)
    if "rdm_untrained" in d and d["rdm_untrained"].get("exc"):
        m = np.array(d["rdm_untrained"]["exc"]["mean"])
        ax.plot(segs, m, "-.", color=C_PNK, lw=1.4, label="Untrained Prior: Exception")
    ax.axhline(0.5, color=C_BLK, ls=":", lw=0.8, alpha=0.6)
    ax.set_xlabel("Training Segment (4 blocks/seg)")
    ax.set_ylabel("Held-Out Val Accuracy")
    ax.set_title("(a) End-to-End RDM on Varied ImageNet SM98 (N=16)")
    ax.set_ylim(0.32, 1.05)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.67), frameon=True, framealpha=0.92, edgecolor="none", fontsize=6.0, ncol=2)

    # (b) Baselines comparison (Cobweb, GCM, Prototype, Discriminative MLP)
    ax = axs[0, 1]
    for key, lbl, col in [
        ("cobweb", "Continuous Cobweb", C_BLU),
        ("mlp", "Discriminative MLP", C_VER),
        ("gcm", "GCM (Exemplar)", C_GRN),
        ("prototype", "Prototype", C_ORG),
    ]:
        if key in d and d[key]["exc"]:
            ax.plot(segs, d[key]["typ"]["mean"], "-", color=col, alpha=0.45, lw=1.2)
            ax.plot(segs, d[key]["exc"]["mean"], "-^", ms=3.5, color=col, lw=1.8, label=f"{lbl} (Exc)")
    ax.axhline(0.5, color=C_BLK, ls=":", lw=0.8, alpha=0.6)
    ax.set_xlabel("Training Segment")
    ax.set_ylabel("Held-Out Val Accuracy (faint=Typ, bold=Exc)")
    ax.set_title("(b) Neurosymbolic & Neural Baselines on Same Embeddings")
    ax.set_ylim(0.32, 1.04)
    ax.legend(loc="lower right", frameon=True, framealpha=0.88, edgecolor="none", fontsize=6.5, ncol=2)

    # (c) Per-t Coarse-to-Fine Spectral Learning Wave inside ONE unsplit RDM!
    ax = axs[1, 0]
    pt = d["rdm_nls"].get("per_t")
    if pt:
        ts = pt["ts"]
        pt_t = np.array(pt["typ"])  # (10, S)
        pt_e = np.array(pt["exc"])
        for tv, col, lbl in [(700, C_BLU, "t=700 (Coarse Prototype)"),
                             (500, C_GRN, "t=500 (Mid Basic/Sub)"),
                             (400, C_VER, "t=400 (Fine Subordinate)")]:
            if tv in ts:
                i = ts.index(tv)
                ax.plot(segs, pt_t[:, i], "--", color=col, lw=1.2, alpha=0.65)
                ax.plot(segs, pt_e[:, i], "-o", ms=3.2, color=col, lw=1.8, label=f"{lbl} (Exc)")
    ax.axhline(0.5, color=C_BLK, ls=":", lw=0.8, alpha=0.6)
    ax.set_xlabel("Training Segment")
    ax.set_ylabel("Band-Restricted Accuracy (dashed=Typ, solid=Exc)")
    ax.set_title("(c) Coarse-to-Fine Learning Wave Inside One RDM")
    ax.set_ylim(0.28, 1.04)
    ax.legend(loc="upper left", frameon=True, framealpha=0.88, edgecolor="none", fontsize=6.4)

    # (d) Dynamic Mode-Hierarchy Reorganization (2605.07078) + Direct-FT (0 added params)
    ax = axs[1, 1]
    dm = d["rdm_nls"].get("dynamic_modes_t500")
    if dm:
        sgs = [1, 5, 10]
        x = np.arange(len(sgs))
        own = [dm[str(s)]["exc_to_own"] for s in sgs]
        oth = [dm[str(s)]["exc_to_other"] for s in sgs]
        w = 0.34
        ax.bar(x - w / 2, own, width=w, color=C_BLU, label="Dist to OWN Cat. Mode")
        ax.bar(x + w / 2, oth, width=w, color=C_VER, label="Dist to OTHER Cat. Mode")
        for i, (o1, o2) in enumerate(zip(own, oth)):
            ax.text(i, max(o1, o2) + 0.08, f"gap {o2 - o1:+.2f}", ha="center", fontsize=7.2, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["Seg 1\n(Early)", "Seg 5\n(Mid)", "Seg 10\n(Late)"])
        ax.set_ylabel("Mode Distance @ $t=500$ (lower = closer)")
        ax.set_ylim(0, max(own + oth) + 1.15)
        ax.set_title("(d) Dynamic Mode Reorganization (Score Ascent, $t=500$)")
        ax.legend(loc="upper left", frameon=False, fontsize=6.8)

    save(fig, "fig2_sm98_transition_and_modes")


def plot_fig3_hr77_hv76():
    p = os.path.join(ROOT, "results", "track2_imagenet_suite.json")
    if not os.path.exists(p):
        print("Skipping fig3 (missing track2_imagenet_suite.json)")
        return
    full = json.load(open(p))
    hr = full["exp2_2_hr77"]
    hv = full["exp2_3_hv76"]
    s1 = _load_step1_rdm()
    if s1:
        if "exp2_2_hr77" in s1:
            hr["rdm"] = s1["exp2_2_hr77"]
        if "exp2_3_hv76" in s1:
            hv["rdm"] = s1["exp2_3_hv76"]
    models = ["rdm", "cobweb", "gcm", "prototype", "mlp"]
    mlbls = ["RDM\n(E2E)", "Cobweb\n(Cont.)", "GCM", "Proto", "MLP\n(Disc.)"]
    fig, axs = plt.subplots(2, 2, figsize=(9.8, 5.1))
    x = np.arange(len(models))
    w = 0.25

    # (a) HR77 Classification
    ax = axs[0, 0]
    for off, key, col, lbl in [(-w, "cls_unseen_proto", C_BLU, "Unseen Prototype"),
                               (0, "cls_10x", C_VER, "Old 10$\\times$"),
                               (w, "cls_1x", C_SKY, "Old 1$\\times$")]:
        vals = [hr[m][key]["mean"] for m in models]
        cis = [hr[m][key]["ci95"] for m in models]
        ax.bar(x + off, vals, width=w, yerr=cis, color=col, capsize=2, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(mlbls)
    ax.set_ylim(0, 1.22); ax.set_ylabel("Classification Accuracy")
    ax.set_title("(a) HR77 Naturalistic Classification (ImageNet, N=24)")
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=6.5)

    # (b) HR77 Frequency Dissociation (Recognition z-effect vs Classification diff)
    ax = axs[0, 1]
    rec_z = [hr[m]["freq_rec_z"] for m in models]
    cls_d = [hr[m]["freq_cls_diff"] for m in models]
    ax.bar(x - 0.18, rec_z, width=0.34, color=C_GRN, label="Recognition Freq. Effect ($z$)")
    ax.bar(x + 0.18, cls_d, width=0.34, color=C_ORG, label="Classification Freq. Effect ($\\Delta P$)")
    ax.axhline(0, color=C_BLK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(mlbls)
    ax.set_ylim(-0.05, 2.75)
    ax.set_ylabel("10$\\times$ minus 1$\\times$ Effect")
    ax.set_title("(b) HR77 Frequency Dissociation: Recognition vs. Classification")
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=6.5)

    # (c) HV76 Distortion Gradient
    ax = axs[1, 0]
    for off, key, col, lbl in [(-0.18, "low_dist", C_BLU, "Low Distortion (Studied Sub.)"),
                               (0.18, "high_dist", C_VER, "High Distortion (Unseen Sub.)")]:
        vals = [hv[m][key]["mean"] for m in models]
        cis = [hv[m][key]["ci95"] for m in models]
        ax.bar(x + off, vals, width=0.34, yerr=cis, color=col, capsize=2, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(mlbls)
    ax.set_ylim(0, 1.22); ax.set_ylabel("Held-Out Val Accuracy")
    ax.set_title("(c) HV76 Distortion Gradient (Varied ImageNet, N=24)")
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=6.5)

    # (d) HV76 Category Size Effect (3, 6, 9)
    ax = axs[1, 1]
    for off, key, col, lbl in [(-w, "size3", C_SKY, "Size 3"),
                               (0, "size6", C_BLU, "Size 6"),
                               (w, "size9", C_GRN, "Size 9")]:
        vals = [hv[m][key]["mean"] for m in models]
        cis = [hv[m][key]["ci95"] for m in models]
        ax.bar(x + off, vals, width=w, yerr=cis, color=col, capsize=2, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(mlbls)
    ax.set_ylim(0, 1.22); ax.set_ylabel("Transfer Accuracy on Unseen Val")
    ax.set_title("(d) HV76 Category-Size Effect (3 vs. 6 vs. 9)")
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=6.5)

    save(fig, "fig3_hr77_and_hv76_imagenet")


def plot_fig4_celeba():
    p = os.path.join(ROOT, "results", "track2_celeba_suite.json")
    if not os.path.exists(p):
        print("Skipping fig4 (missing track2_celeba_suite.json)")
        return
    full = json.load(open(p))
    ms = full["exp2_4a_ms78_exp2"]
    shj = full["exp2_4b_shj"]
    s1 = _load_step1_rdm()
    if s1:
        if "exp2_4a_ms78_exp2" in s1:
            ms["rdm"] = s1["exp2_4a_ms78_exp2"]
        if "exp2_4b_shj" in s1:
            shj["rdm"] = s1["exp2_4b_shj"]

    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.05))

    # (a) MS78 Exp 2 item ordering vs Human data
    ax = axs[0]
    ms_h = pd.read_csv(os.path.join(ROOT, "data_human", "ms78_exp2_human.csv"), dtype={"Item": str})
    aconf = {r.Item: (r.Rating if r.Category == "A" else 7 - r.Rating) for r in ms_h.itertuples()}
    order = sorted(aconf.keys(), key=lambda k: aconf[k])
    xs = np.arange(len(order))
    # Human scaled to [0, 1] for visual comparison
    h_vals = [(aconf[k] - 1.0) / 5.0 for k in order]
    ax.plot(xs, h_vals, "k--o", ms=3.5, lw=1.4, label="Human (Medin & Schaffer 78)")
    for key, lbl, col in [("rdm", f"End-to-End RDM ($\\rho={ms['rdm']['spearman_human']:.2f}$)", C_BLU),
                          ("cobweb", f"Continuous Cobweb ($\\rho={ms['cobweb']['spearman_human']:.2f}$)", C_GRN)]:
        vals = [ms[key]["pA_items"][k]["mean"] for k in order]
        cis = [ms[key]["pA_items"][k]["ci95"] for k in order]
        ax.errorbar(xs, vals, yerr=cis, fmt="-s", ms=3.2, capsize=2, color=col, label=lbl)
    ax.set_xticks(xs); ax.set_xticklabels(order, fontsize=6.5)
    ax.set_xlabel("MS78 Exp 2 Item (ordered by human Category A confidence)")
    ax.set_ylabel("P(Category A) / Normalized Human Rating")
    ax.set_title("(a) MS78 Exp 2 on Varied CelebA Real Faces (N=24)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.6)

    # (b) SHJ Types I, II, IV, VI learning curves (RDM vs Cobweb)
    ax = axs[1]
    blks = np.arange(2, 25, 2)
    t_styles = [("shj_type1", "Type I", C_BLU, "-"),
                ("shj_type2", "Type II", C_VER, "-"),
                ("shj_type4", "Type IV", C_GRN, "-"),
                ("shj_type6", "Type VI", C_ORG, "-")]
    for tk, lbl, col, ls in t_styles:
        m = shj["rdm"][tk]["curve"]["mean"]
        ax.plot(blks, m, ls, color=col, lw=1.8, label=f"RDM {lbl} (err={shj['rdm'][tk]['error_sum']:.1f})")
    ax.axhline(0.5, color=C_BLK, ls=":", lw=0.8, alpha=0.6)
    ax.set_xlabel("Training Block (24 blocks $\\times$ 16 varied real faces)")
    ax.set_ylabel("Held-Out Val Accuracy")
    ax.set_title("(b) SHJ Category Structures on Varied CelebA Faces")
    ax.set_ylim(0.45, 0.92)
    ax.legend(loc="upper left", frameon=False, fontsize=6.8)

    save(fig, "fig4_ms78_and_shj_celeba")


def plot_fig5_neurosymbolic_bridge():
    """Direct empirical proof of Cobweb <-> Diffusion correspondence on ImageNet Val +
    Separable vs. Integral SHJ diagnosis (Garner 1974 / Kurtz et al. 2013)."""
    p_cpu = os.path.join(ROOT, "results", "cpu_neurosymbolic_checks.json")
    p_t1b = os.path.join(ROOT, "results", "track1_cobweb_bridge.json")
    p_t1 = os.path.join(ROOT, "results", "track1_natural_rcg.json")
    p_shj = os.path.join(ROOT, "results", "shj_separable_vs_integral.json")
    src = p_t1b if os.path.exists(p_t1b) else p_cpu
    if not os.path.exists(src):
        print("Skipping fig5 (missing cobweb bridge JSON)")
        return
    cb = json.load(open(src))
    t1 = json.load(open(p_t1))
    t_ref = t1["t_ref"]

    fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.0))

    # (a) Direct Depth x Noise ARI Alignment Heatmap (Cobweb depth 1..8 vs RDM noise t)
    ax = axs[0]
    mat = np.array(cb["cobweb_rdm_ari_matrix"])[1:, :]  # depths 1..8 x 19 noise levels
    # Show subset of noise levels up to t=600 (after t=600 RDM collapses to root)
    keep_ti = [i for i, t in enumerate(t_ref) if 50 <= t <= 600]
    mat_sub = mat[:, keep_ti]
    ts_sub = [t_ref[i] for i in keep_ti]
    im = ax.imshow(mat_sub, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=0.65, origin="upper")
    # Overlay argmax star for each Cobweb depth
    best_x = [int(np.argmax(mat_sub[r])) for r in range(mat_sub.shape[0])]
    ax.plot(best_x, np.arange(mat_sub.shape[0]), "-o", color=C_VER, lw=1.6, ms=4, label="Best-matching $t$")
    ax.set_yticks(np.arange(8))
    ax.set_yticklabels([f"d={d}" for d in range(1, 9)], fontsize=7)
    xt_pos = list(range(0, len(ts_sub), 3))
    ax.set_xticks(xt_pos)
    ax.set_xticklabels([str(ts_sub[i]) for i in xt_pos], fontsize=7)
    ax.set_xlabel("Diffusion Noise Level $t$ (fine $\\rightarrow$ coarse)")
    ax.set_ylabel("Unsupervised Cobweb Depth $d$")
    rho_dt = cb["depth_vs_noise_spearman"]["rho"]
    p_dt = cb["depth_vs_noise_spearman"]["p"]
    ax.set_title(f"(a) Depth $\\leftrightarrow$ Noise Alignment ($\\rho={rho_dt:.2f}$, $p={p_dt:.3f}$)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Partition ARI", fontsize=7)
    cbar.ax.tick_params(labelsize=6.5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.88, edgecolor="none", fontsize=6.4)

    # (b) Dual-Model Jolicoeur Atypical-Bird Isolation: Unconditional RCG vs Unsupervised Cobweb
    ax = axs[1]
    sps = ["bald eagle", "robin", "goldfinch", "king penguin", "ostrich", "flamingo"]
    rdm_mrg = [t1["exp1_3_jolicoeur"][s]["merged_with_other_birds_by_t"]["500"] for s in sps]
    cob_mrg = [cb["cobweb_jolicoeur_merge"][s] for s in sps]
    x = np.arange(len(sps))
    w = 0.36
    ax.bar(x - w / 2, rdm_mrg, width=w, color=C_BLU, label="Unconditional RCG ($t=500$)")
    ax.bar(x + w / 2, cob_mrg, width=w, color=C_GRN, label="Unsupervised Cobweb (basic depth)")
    ax.axvline(2.5, color=C_GRY, ls=":", lw=1.1)
    ax.text(1.0, 0.80, "Typical Birds\n(merge into 'bird')", ha="center", fontsize=6.6, color=C_BLU, fontweight="bold")
    ax.text(4.0, 0.32, "Atypical Birds\n(0–1% merged!)", ha="center", fontsize=6.8, color=C_VER, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Eagle", "Robin", "Finch", "Penguin", "Ostrich", "Flamingo"], fontsize=6.8, rotation=18)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("Fraction Merged w/ Other Birds")
    ax.set_title("(b) Parallel Jolicoeur Isolation in Both Models")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="none", fontsize=6.0)

    # (c) Separable 3-Bit vs Integral CelebA Face SHJ (Type II minus Type IV Error Gap)
    ax = axs[2]
    if os.path.exists(p_shj):
        sd = json.load(open(p_shj))
        sep = sd["separable_3bit"]
        intg = sd["integral_celeba"]["varied_faces"]
        lbls = ["Proto\n(iso)", "Proto\n(+Attn)", "GCM\n(iso)", "GCM\n(+Attn)", "Cobweb\n(iso)"]
        keys = ["proto_iso", "proto_attn", "gcm_iso", "gcm_attn", "cobweb_iso"]
        ik = ["prototype_iso", "prototype_attn", "gcm_iso", "gcm_attn", "cobweb_iso"]
        # Gap = Err(Type II) - Err(Type IV); negative = human II < IV advantage!
        sep_gap = [sep[k]["II"] - sep[k]["IV"] for k in keys]
        int_gap = [intg[k]["II"] - intg[k]["IV"] for k in ik]
        x2 = np.arange(len(lbls))
        ax.bar(x2 - 0.19, sep_gap, width=0.36, color=C_BLU, label="Separable 3-bit Features")
        ax.bar(x2 + 0.19, int_gap, width=0.36, color=C_VER, label="Integral Real Faces (256-d)")
        ax.axhline(0, color=C_BLK, lw=0.9)
        ax.axhspan(-2.0, 0.0, color=C_GRN, alpha=0.07)
        ax.text(-0.35, -0.58, "Human II < IV", ha="left", va="center", fontsize=6.8, color=C_GRN, fontweight="bold")
        ax.set_xticks(x2)
        ax.set_xticklabels(lbls, fontsize=6.6)
        ax.set_ylim(-1.2, 4.0)
        ax.set_ylabel("Type II $-$ Type IV Error")
        ax.set_title("(c) Separable vs. Integral SHJ Boundary")
        ax.legend(loc="upper right", frameon=True, framealpha=0.88, edgecolor="none", fontsize=6.0)

    save(fig, "fig5_neurosymbolic_bridge", w_pad=1.8)


if __name__ == "__main__":
    plot_fig1_track1()
    plot_fig2_sm98()
    plot_fig3_hr77_hv76()
    plot_fig4_celeba()
    plot_fig5_neurosymbolic_bridge()
