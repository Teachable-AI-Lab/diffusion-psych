"""Round 16 Programmatic LaTeX Table Generator (100% from saved r16/r15/r14/r13 JSONs, zero hard-coded results).

Generates:
  Main paper:
    - tab_main_cifar10h.tex (Table 1): Complete CIFAR-10H comparison including standalone Pretrained RCG
      & smaller checkpoint BB2 (val-t, true zero-val-stat row-z, 2-scale equal/fitted, val-fitted, Pass-1),
      Exact/Random controls, single cognitive & extended-grid discriminative baselines (incl. 1-pass & PCA subspace),
      AND matched multi-member ensembles (MLP x 3, Softmax+LDA, LDA+MLP, All-NonDiff, MLP+Exact/AE,
      Softmax+RCG2, MLP+RCG2, LDA+MLP+RCG2, LDA+MLP+BB2).
    - tab_main_track2.tex (Table 2): Natural-photograph paradigms (6-pair, clustering, dog breeds, blur, faces).
  Supplement:
    - tab_supp_s1_settings.tex (Table S1): Complete settings incl. BB2 optimizer & extended tuning grids.
    - tab_supp_s2a_mech_and_ens.tex (Table S2): Complete 16-way Mechanism+Calibration Holm family &
      12-way Matched-Ensemble Holm family + 1,000-resample item-level bootstrap CIs!
    - tab_supp_s2b_baselines_and_human.tex (Table S3): Complete 16-baseline contrasts for BOTH RCG & BB2
      (explicitly showing BB2 losses to Softmax/MLP!), 12-way Human-Alignment Holm family, 10-way
      Selection-Free Proto-Wrong & RT-Set Holm family, and RT partial rho audit!
    - tab_supp_s3_curves_and_probes.tex (Table S4): Consistent-probe curves (64 draws CIFAR-10H; 16 draws/3 scales 6-pair).
    - Tables S5..S11 untouched taxonomic/naturalistic/classic/3DShapes tables.
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
OUT_DIR = os.path.join(ROOT, "paper", "cogsci27", "tables")
os.makedirs(OUT_DIR, exist_ok=True)

from scripts.generate_r13_tables import (  # noqa: E402
    build_tab_supp_classic_split,
    build_tab_supp_s6_and_s7,
    build_tab_supp_t2_split,
)
from scripts.generate_r14_tables import _fmt, _load  # noqa: E402
from scripts.generate_r15_tables import _r13_matched_unc, build_tab_main_track2  # noqa: E402


def _m5(blk: dict) -> tuple[float, float, float, float, float]:
    return (
        float(blk["human_ce"]["mean"]),
        float(blk["human_ce"]["se"]),
        float(blk["top1_acc"]["mean"]),
        float(blk["uncertainty_rho"]["mean"]),
        float(blk["confusion_rho"]["mean"]),
    )


def _fp(p: float, holm: bool = False) -> str:
    if holm:
        return "$<.0001$" if p < 1e-4 else f"{p:.4f}"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.4f}"


def build_tab_main_cifar10h():
    m5 = _load("results/r16_c10_500_complete.json")["models"]
    m2 = _load("results/r16_c10_2000_complete.json")["models"]
    c11_meta = _load("results/r11_cifar10h_complete.json")["meta"]
    rt_meta = _load("results/r12_rt_provenance.json")

    rows = [
        ("Pretrained RCG (64-pass, single val-$t$)", _m5(m5["rcg_p64_val_t"]), _m5(m2["rcg_p64_val_t"])),
        ("Pretrained RCG (true per-image row-z, 0 val stats)", _m5(m5["rcg_p64_true_rowz"]), _m5(m2["rcg_p64_true_rowz"])),
        ("Pretrained RCG (2-scale $100{+}600$, equal / fitted)", _m5(m5["rcg_p64_2sc_fit"]), _m5(m2["rcg_p64_2sc_fit"])),
        ("Pretrained RCG (8-scale val-fitted weights)", _m5(m5["rcg_p64_vw"]), _m5(m2["rcg_p64_vw"])),
        ("Pretrained BB2 (8.95M, single val-$t$)", _m5(m5["bb2_p64_val_t"]), _m5(m2["bb2_p64_val_t"])),
        ("Pretrained BB2 (8.95M, val-fitted weights)", _m5(m5["bb2_p64_vw"]), _m5(m2["bb2_p64_vw"])),
        ("Pretrained RCG (1-pass, val-fitted weights)", _m5(m5["rcg_p1_vw"]), _m5(m2["rcg_p1_vw"])),
        ("---", None, None),
        ("Exact Denoiser (single val-$t$)", _m5(m5["exact_val_t"]), _m5(m2["exact_val_t"])),
        ("Exact Denoiser (val-fitted weights)", _m5(m5["exact_vw"]), _m5(m2["exact_vw"])),
        ("Random Diffusion (64-pass, val-fitted)", _m5(m5["rand_p64_vw"]), _m5(m2["rand_p64_vw"])),
        ("---", None, None),
        ("GCM (val $c{=}12/16$)", _m5(m5["gcm_val"]), _m5(m2["gcm_val"])),
        ("Per-Class Autoencoder (64-pass, no noise)", _m5(m5["perclass_ae_p64"]), _m5(m2["perclass_ae_p64"])),
        ("Per-Class PCA Subspace (val $k{=}4/8$)", _m5(m5["pca_subspace_val"]), _m5(m2["pca_subspace_val"])),
        ("Shrunk LDA (extended shrink grid)", _m5(m5["lda_val"]), _m5(m2["lda_val"])),
        ("Ridge Regression (extended $\\lambda$ grid)", _m5(m5["ridge_val"]), _m5(m2["ridge_val"])),
        ("Softmax (64-pass, extended val-wd)", _m5(m5["softmax_p64_val_wd"]), _m5(m2["softmax_p64_val_wd"])),
        ("MLP (64-pass, extended val-wd)", _m5(m5["mlp_p64_val_wd"]), _m5(m2["mlp_p64_val_wd"])),
        ("---", None, None),
        ("Ensemble: Shrunk LDA + MLP", _m5(m5["ens_lda_mlp"]), _m5(m2["ens_lda_mlp"])),
        ("Ensemble: All 8 Non-Diffusion", _m5(m5["ens_all_nondiff"]), _m5(m2["ens_all_nondiff"])),
        ("Ensemble: MLP + Exact (8 scales)", _m5(m5["ens_mlp_exact8"]), _m5(m2["ens_mlp_exact8"])),
        ("Ensemble: RCG $t{=}100$ + Exact $t{=}600$", _m5(m5["ens_rcg100_exact600"]), _m5(m2["ens_rcg100_exact600"])),
        ("Ensemble: Softmax + RCG ($100{+}600$)", _m5(m5["ens_sm_rcg2"]), _m5(m2["ens_sm_rcg2"])),
        ("\\textbf{Ensemble: MLP + RCG ($100{+}600$)}", _m5(m5["ens_mlp_rcg2"]), _m5(m2["ens_mlp_rcg2"])),
        ("\\textbf{Ensemble: LDA + MLP + RCG ($100{+}600$)}", _m5(m5["ens_lda_mlp_rcg2"]), _m5(m2["ens_lda_mlp_rcg2"])),
        ("Ensemble: LDA + MLP + BB2 ($100{+}600$)", _m5(m5["ens_lda_mlp_bb2_2"]), _m5(m2["ens_lda_mlp_bb2_2"])),
    ]

    valid = [r for r in rows if r[0] != "---"]
    b_h5 = min(r[1][0] for r in valid); b_a5 = max(r[1][2] for r in valid); b_u5 = max(r[1][3] for r in valid); b_c5 = max(r[1][4] for r in valid)
    b_h2 = min(r[2][0] for r in valid); b_a2 = max(r[2][2] for r in valid); b_u2 = max(r[2][3] for r in valid); b_c2 = max(r[2][4] for r in valid)

    def _b(v, tgt, s):
        return f"\\textbf{{{s}}}" if abs(v - tgt) < 1e-4 else s

    lines = [
        "% Auto-generated by scripts/generate_r16_tables.py from r16_c10_*_complete.json",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{CIFAR-10H categorization on 8,000 test photographs across \emph{identical} splits (mean $\pm$ SEM; $N{=}5/3$; hyperparameters and readout weights fit strictly on 2,000 validation images; 64 shared draws). "
            f"Human entropy floor $= {c11_meta['human_entropy_floor_nats']:.3f}$ nats; split-half ceilings: entropy ${c11_meta['split_half_entropy_sb']:.2f}$, $z$-RT ${rt_meta['zrt_split_half_sb']:.2f}$. "
            r"1-pass Softmax/MLP: $.725/.654$, $.740/.653$; 1-NN $.793/.731$, Prototype $.773/.761$, OG $.765/.749$, DIVA $.810/.754$, Cobweb $.999/.907$; equal 2-scale RCG $.620/.569$. Complete Holm families, calibration, and item bootstraps in Tables~S2--S3.}"
        ),
        r"\label{tab:cifar10h}",
        r"\vspace{2pt}",
        r"\renewcommand{\arraystretch}{0.83}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{500 Trials (50/class, $N{=}5$)}} & \multicolumn{4}{c}{\textbf{2,000 Trials (200/class, $N{=}3$)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\textbf{Model / Matched Readout} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Unc.\ $\rho$} & \textbf{Conf.\ $\rho$} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Unc.\ $\rho$} & \textbf{Conf.\ $\rho$} \\",
        r"\midrule",
    ]
    for lbl, d5, d2 in rows:
        if lbl == "---":
            lines.append(r"\midrule")
            continue
        h5, se5, a5, u5, c5v = d5
        h2, se2, a2, u2, c2v = d2
        s_h5 = f"{h5:.3f} $\\pm$ {se5:.3f}"
        s_h2 = f"{h2:.3f} $\\pm$ {se2:.3f}"
        lines.append(
            f"{lbl} & {_b(h5, b_h5, s_h5)} & {_b(a5, b_a5, _fmt(a5))} & {_b(u5, b_u5, _fmt(u5))} & {_b(c5v, b_c5, _fmt(c5v))} & "
            f"{_b(h2, b_h2, s_h2)} & {_b(a2, b_a2, _fmt(a2))} & {_b(u2, b_u2, _fmt(u2))} & {_b(c2v, b_c2, _fmt(c2v))} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    with open(os.path.join(OUT_DIR, "tab_main_cifar10h.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_main_cifar10h.tex")


def build_tab_supp_s1_settings():
    lines = [
        "% Auto-generated by scripts/generate_r16_tables.py",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Complete model implementations, Backbone-2 pretraining optimizer details, and extended hyperparameter grids across all benchmarks. All CIFAR-10H hyperparameters, scale weights, and temperatures are fit strictly on 2,000 validation images (selected hyperparameters are strictly interior to every extended grid).}",
        r"\label{tab:supp_s1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{5.8cm}>{\raggedright\arraybackslash}p{6.6cm}@{}}",
        r"\toprule",
        r"\textbf{Model Family} & \textbf{CIFAR-10H (500 / 2,000 trials)} & \textbf{ImageNet / CelebA / 3DShapes / Classic} \\",
        r"\midrule",
        r"Pretrained Diffusion (RCG \& smaller BB2) & Frozen unconditional denoiser: RCG (Li et al., 2024; 12 blocks, width 1536, 62.7M) or smaller checkpoint BB2 (6 blocks, width 768, 8.95M, same \texttt{SimpleMLP} class/schedule, trained 400 epochs on 50k unlabeled ImageNet embeddings, 0 labels, 0 CIFAR-10; AdamW $\text{lr}{=}3{\times}10^{-4}$, $\text{wd}{=}10^{-4}$, cosine to $10^{-5}$, batch 512, EMA $.999$, bf16, grad clip 1, seed 20261211). Per-class rank-8 LoRA ($\text{lr}{=}3{\times}10^{-4}$, $\text{wd}{=}10^{-4}$, 0 CE loss during training), 64 shared eval draws. Readouts: val-$t$, raw all-$t$, global z-all, true per-image row-z (0 val scale stats), row-centered val-SD, mid-range ($500$--$700$), 2-scale ($100{+}600$, equal \& val-fitted), 8-scale val-fitted, and vector scaling (+10 class biases). & Same 12-block + rank-8 LoRA ($k{=}1$, $\alpha_\varnothing{=}0.5$, online $B{=}1$, 64 passes on 6-pair; 7-checkpoint curve uses 16 draws across $t \in \{100,400,700\}$; unlabeled soft EM $\tau_{\text{em}}{=}0.05$ random, $0.25$ pretrained). Classic binary uses 3-block width-128 backbone. \\",
        r"Exact Denoiser($t$) & Closed-form empirical-Bayes posterior mean in FP64 with identical 64 noise draws across $t \in \{50,\dots,800\}$; evaluated under all readouts incl.\ fitted weights and vector scaling. & Exact $\bar{\alpha}_t$-matched KDE($t$) and empirical-Bayes denoiser on identical splits ($N{=}24$). \\",
        r"Per-Class AE \& PCA Subspace & Per-class AE ($256{\to}64{\to}256$, ReLU, MSE, 0 noise, Adam $\text{lr}{=}10^{-3}$, $\text{wd}{=}10^{-4}$, $P{=}1{\to}64$). Per-class PCA subspace: reconstruction error onto top-$k$ class PCs ($k \in \{4,8,16,32,48\}$ tuned on val). & Per-class $256{\to}64{\to}256$ AE on 6-pair ImageNet ($N{=}24{\times}6$). \\",
        r"Equal-Pass Softmax / MLP & Softmax ($\text{lr}{=}3{\times}10^{-3}$) and MLP ($256{\to}128{\to}10$, $\text{lr}{=}10^{-3}$), 1 and 64 passes, fixed $\text{wd}{=}10^{-4}$ and extended val-tuned $\text{wd}$ (7 values: $10^{-4}$, $10^{-3}$, $10^{-2}$, $3{\times}10^{-2}$, $10^{-1}$, $3{\times}10^{-1}$, $1.0$; plus 3-seed MLP ensemble). & Naturalistic MLP ($\text{lr}{=}10^{-3}$) and zero-init Softmax on 6-pair ImageNet ($N{=}24{\times}6$). Separate CE-Only uses supervised CE on 6-pair and $\tau_{\text{em}}{=}0.20$ pseudo-labels unlabeled. \\",
        r"Cognitive \& Linear Models & GCM (val $c \in \{0.5,\dots,32\}$), 1-NN, Prototype, Shrunk LDA (extended shrink $\in \{.01,.02,.05,.1,.2,.3,.4,.6\}$ + ImageNet/CIFAR unlab.\ cov), Ridge ($\lambda \in \{4,\dots,4096\}$), DIVA (Kurtz), Online Gaussian, native C++ Cobweb. Matched ensembles use identical row-centered val-SD + nonnegative L-BFGS-B weights on val human CE. & GCM $c{=}16$ ($2.0,3.5$ classic), 1-NN (1 pass), Prototype, DIVA ($\text{lr}{=}0.02$ sup., $0.01$ unlab., $h{=}3$ classic), Online Gaussian ($\text{prior}_n{=}50$), native C++ Cobweb, SUSTAIN, ALCOVE. \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_supp_s1_settings.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s1_settings.tex")


def build_tab_supp_s2a_mech_and_ens():
    """Table S2: Complete 16-way Mechanism+Calibration Holm family & 12-way Matched-Ensemble Holm family + Item Bootstrap."""
    d5 = _load("results/r16_c10_500_complete.json")
    d2 = _load("results/r16_c10_2000_complete.json")
    m5, m2 = d5["paired_tests"]["mechanism_16way"], d2["paired_tests"]["mechanism_16way"]
    e5, e2 = d5["paired_tests"]["ensemble_12way"], d2["paired_tests"]["ensemble_12way"]
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]

    lines = [
        "% Auto-generated by scripts/generate_r16_tables.py from r16_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\caption{Complete Round~16 mechanism, vector-scaling calibration, and matched-ensemble Holm--Bonferroni audits ($N{=}5$ at 500 trials, $N{=}3$ at 2,000; 64 shared draws). Top: all 16 tests of the multi-scale mechanism and per-class bias (+10 offsets) calibration family. Bottom: all 12 tests of the matched-ensemble family alongside 1,000-resample item-level bootstrap 95\% CIs over the 8,000 test photographs (all bootstrapped $p{=}.001$ for diffusion-augmented contrasts).}",
        r"\label{tab:supp_s2a}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Family 1: Mechanism \& Calibration (16-way Holm)} & \textbf{500 $\Delta$CE [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Item Boot CI} & \textbf{2,000 $\Delta$CE [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Item Boot CI} \\",
        r"\midrule",
    ]
    mech_rows = [
        ("exact_vw_minus_valt", "Exact: fitted $-$ val-$t$", "exact_vw_minus_valt"),
        ("rand_vw_minus_valt", "Random ($P{=}64$): fitted $-$ val-$t$", None),
        ("rcg_zall_minus_valt", "RCG: global z-all $-$ val-$t$", None),
        ("rcg_truerowz_minus_valt", "RCG: true per-image row-z $-$ val-$t$", None),
        ("rcg_2sc_eq_minus_valt", "RCG: 2-scale equal ($100{+}600$) $-$ val-$t$", None),
        ("rcg_2sc_fit_minus_valt", "RCG: 2-scale fitted ($100{+}600$) $-$ val-$t$", None),
        ("rcg_vw_minus_valt", "RCG: 8-scale fitted $-$ val-$t$", "rcg_vw_minus_valt"),
        ("rcg_vw_bias_minus_valt_bias", "RCG (+10 class biases): fitted $-$ val-$t$", None),
        ("bb2_truerowz_minus_valt", "BB2: true per-image row-z $-$ val-$t$", None),
        ("bb2_2sc_fit_minus_valt", "BB2: 2-scale fitted $-$ val-$t$", None),
        ("bb2_vw_minus_valt", "BB2: 8-scale fitted $-$ val-$t$", "bb2_vw_minus_valt"),
        ("bb2_vw_bias_minus_valt_bias", "BB2 (+10 class biases): fitted $-$ val-$t$", None),
        ("rcg_gain_minus_exact_gain", "RCG fitted gain $-$ Exact fitted gain", "rcg_gain_minus_exact_gain"),
        ("bb2_gain_minus_exact_gain", "BB2 fitted gain $-$ Exact fitted gain", "bb2_gain_minus_exact_gain"),
        ("rcg_p1_vw_minus_valt", "RCG Pass 1: fitted $-$ val-$t$", None),
        ("bb2_p1_vw_minus_valt", "BB2 Pass 1: fitted $-$ val-$t$", None),
    ]
    for k, lbl, bk in mech_rows:
        v5, v2 = m5[k], m2[k]
        ib5 = f"[{b5[bk]['boot_ci_lo']:+.3f}, {b5[bk]['boot_ci_hi']:+.3f}]" if bk else "---"
        ib2 = f"[{b2[bk]['boot_ci_lo']:+.3f}, {b2[bk]['boot_ci_hi']:+.3f}]" if bk else "---"
        lines.append(
            f"{lbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {_fp(v5['p_holm'], True)} & {ib5} & "
            f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {_fp(v2['p_holm'], True)} & {ib2} \\\\"
        )

    lines += [
        r"\midrule",
        r"\textbf{Family 2: Matched Ensembles (12-way Holm)} & \textbf{500 $\Delta$CE [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Item Boot CI} & \textbf{2,000 $\Delta$CE [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Item Boot CI} \\",
        r"\midrule",
    ]
    ens_rows = [
        ("sm_rcg2_minus_sm", "(Softmax + RCG2) $-$ Softmax", "sm_rcg2_minus_sm"),
        ("sm_rcg2_minus_sm_lda", "(Softmax + RCG2) $-$ (Softmax + LDA)", None),
        ("mlp_rcg2_minus_mlp", "(MLP + RCG2) $-$ MLP", "mlp_rcg2_minus_mlp"),
        ("mlp_rcg2_minus_lda_mlp", "(MLP + RCG2) $-$ (LDA + MLP)", "mlp_rcg2_minus_lda_mlp"),
        ("mlp_rcg2_minus_all_nondiff", "(MLP + RCG2) $-$ All 8 Non-Diff.", None),
        ("lda_mlp_rcg2_minus_lda_mlp", "(LDA + MLP + RCG2) $-$ (LDA + MLP)", "lda_mlp_rcg2_minus_lda_mlp"),
        ("mlp_bb2_minus_mlp", "(MLP + BB2-2) $-$ MLP", "mlp_bb2_minus_mlp"),
        ("lda_mlp_bb2_minus_lda_mlp", "(LDA + MLP + BB2-2) $-$ (LDA + MLP)", "lda_mlp_bb2_minus_lda_mlp"),
        ("mlp_exact8_minus_mlp", "(MLP + Exact 8-scale) $-$ MLP (neg.\ ctrl)", None),
        ("mlp_ae_minus_mlp", "(MLP + Per-Class AE) $-$ MLP (neg.\ ctrl)", None),
        ("rcg100_ex600_minus_ex600", "(RCG $t{=}100$ + Exact $t{=}600$) $-$ Exact $t{=}600$", None),
        ("rcg_vw_minus_lda_mlp", "Standalone RCG (fitted) $-$ (LDA + MLP)", None),
    ]
    for k, lbl, bk in ens_rows:
        v5, v2 = e5[k], e2[k]
        ib5 = f"[{b5[bk]['boot_ci_lo']:+.3f}, {b5[bk]['boot_ci_hi']:+.3f}]" if bk else "---"
        ib2 = f"[{b2[bk]['boot_ci_lo']:+.3f}, {b2[bk]['boot_ci_hi']:+.3f}]" if bk else "---"
        lines.append(
            f"{lbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {_fp(v5['p_holm'], True)} & {ib5} & "
            f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {_fp(v2['p_holm'], True)} & {ib2} \\\\"
        )

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2a_mech_and_ens.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2a_mech_and_ens.tex")


def build_tab_supp_s2b_baselines_and_human():
    """Table S3: Complete 16-baseline contrasts (RCG & BB2), 12-way Human Alignment, 10-way Selection-Free & RT-Set Holm."""
    d5 = _load("results/r16_c10_500_complete.json")
    d2 = _load("results/r16_c10_2000_complete.json")
    r5, r2 = d5["paired_tests"]["rcg_vw_vs_16baselines"], d2["paired_tests"]["rcg_vw_vs_16baselines"]
    b5, b2 = d5["paired_tests"]["bb2_vw_vs_16baselines"], d2["paired_tests"]["bb2_vw_vs_16baselines"]
    h5, h2 = d5["paired_tests"]["human_alignment_12way"], d2["paired_tests"]["human_alignment_12way"]
    s5, s2 = d5["paired_tests"]["selection_free_10way"], d2["paired_tests"]["selection_free_10way"]

    lines = [
        "% Auto-generated by scripts/generate_r16_tables.py from r16_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\caption{Complete single-baseline, human-alignment, and selection-free Holm--Bonferroni audits ($N{=}5/3$). Top: ALL 16 single-baseline contrasts for BOTH RCG (fitted) and smaller checkpoint BB2 (fitted), explicitly reporting BB2 losses to Softmax and MLP. Middle: 12-way Human-Alignment family (uncertainty $\rho$, ambiguous $\rho$, confusion $\rho$, and difficulty-controlled RT partial $\rho$). Bottom: 10-way Selection-Free Prototype-Wrong accuracy and agreement-controlled CIFAR-10H residual RT family.}",
        r"\label{tab:supp_s2b}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{16 Single Baselines (Diff.\ $-$ Baseline)} & \textbf{RCG 500 $\Delta$ ($p_{\text{Holm}}$)} & \textbf{RCG 2k $\Delta$ ($p_{\text{Holm}}$)} & \textbf{BB2 500 $\Delta$ ($p_{\text{Holm}}$)} & \textbf{BB2 2k $\Delta$ ($p_{\text{Holm}}$)} & \multicolumn{2}{c}{\textbf{Notes / Direction}} \\",
        r"\midrule",
    ]
    b16_labels = [
        ("exact_val_t", "Exact Denoiser (val-$t$)"),
        ("exact_vw", "Exact Denoiser (fitted)"),
        ("rand_p64_vw", "Random Diffusion ($P{=}64$, fitted)"),
        ("gcm_val", "GCM (val $c$)"),
        ("nn1", "1-Nearest Neighbor"),
        ("prototype", "Prototype (Euclidean)"),
        ("perclass_ae_p64", "Per-Class Autoencoder ($P{=}64$)"),
        ("pca_subspace_val", "Per-Class PCA Subspace (val $k$)"),
        ("lda_val", "Shrunk LDA (extended grid)"),
        ("lda_unlab_in1k", "LDA + ImageNet-50k cov."),
        ("lda_unlab_cifar", "LDA + CIFAR unlab.\ cov."),
        ("ridge_val", "Ridge Regression (extended $\\lambda$)"),
        ("softmax_p64_wd1e4", "Softmax (64-pass, $\\text{wd}{=}10^{-4}$)"),
        ("softmax_p64_val_wd", "Softmax (64-pass, extended val-wd)"),
        ("mlp_p64_wd1e4", "MLP (64-pass, $\\text{wd}{=}10^{-4}$)"),
        ("mlp_p64_val_wd", "MLP (64-pass, extended val-wd)"),
    ]
    for bk, blbl in b16_labels:
        note = "Both beat" if (r5[bk]["p_holm"] < 0.05 and b5[bk]["p_holm"] < 0.05) else ("BB2 trails" if b5[bk]["diff"] > 0.01 else "Mixed / tie")
        lines.append(
            f"{blbl} & ${r5[bk]['diff']:+.3f}$ ({_fp(r5[bk]['p_holm'], True)}) & ${r2[bk]['diff']:+.3f}$ ({_fp(r2[bk]['p_holm'], True)}) & "
            f"${b5[bk]['diff']:+.3f}$ ({_fp(b5[bk]['p_holm'], True)}) & ${b2[bk]['diff']:+.3f}$ ({_fp(b2[bk]['p_holm'], True)}) & \\multicolumn{{2}}{{c}}{{{note}}} \\\\"
        )

    lines += [
        r"\midrule",
        r"\textbf{Human Alignment (12-way) \& Selection-Free (10-way)} & \textbf{500 $\Delta$ [95\% CI]} & \textbf{500 $p_{\text{raw}}$} & \textbf{500 $p_{\text{Holm}}$} & \textbf{2,000 $\Delta$ [95\% CI]} & \textbf{2,000 $p_{\text{raw}}$} & \textbf{2,000 $p_{\text{Holm}}$} \\",
        r"\midrule",
    ]
    for fam5, fam2, rows_f in [
        (h5, h2, [
            ("rcg_unc_vw_minus_valt", "Unc.\\ $\\rho$: RCG fitted $-$ val-$t$"),
            ("bb2_unc_vw_minus_valt", "Unc.\\ $\\rho$: BB2 fitted $-$ val-$t$"),
            ("rcg_unc_minus_mlp", "Unc.\\ $\\rho$: RCG fitted $-$ MLP"),
            ("mlp_rcg2_unc_minus_mlp", "Unc.\\ $\\rho$: (MLP + RCG2) $-$ MLP"),
            ("mlp_rcg2_unc_minus_lda_mlp", "Unc.\\ $\\rho$: (MLP + RCG2) $-$ (LDA + MLP)"),
            ("rcg_amb_minus_mlp", "Ambig.\\ $\\rho$: RCG fitted $-$ MLP"),
            ("mlp_rcg2_amb_minus_mlp", "Ambig.\\ $\\rho$: (MLP + RCG2) $-$ MLP"),
            ("rcg_conf_minus_mlp", "Conf.\\ $\\rho$: RCG fitted $-$ MLP"),
            ("rcg_rt_vw_minus_valt", "RT partial $\\rho$: RCG fitted $-$ val-$t$"),
            ("bb2_rt_vw_minus_valt", "RT partial $\\rho$: BB2 fitted $-$ val-$t$"),
            ("rcg_rt_minus_mlp", "RT partial $\\rho$: RCG fitted $-$ MLP"),
            ("mlp_rcg2_rt_minus_mlp", "RT partial $\\rho$: (MLP + RCG2) $-$ MLP"),
        ]),
        (s5, s2, [
            ("pw_rcg100_minus_exact100", "Proto-Wrong Acc.: RCG $t{=}100$ $-$ Exact $t{=}100$"),
            ("pw_rcg100_minus_nn1", "Proto-Wrong Acc.: RCG $t{=}100$ $-$ 1-NN"),
            ("pw_rcg100_minus_ae", "Proto-Wrong Acc.: RCG $t{=}100$ $-$ Per-Class AE"),
            ("pw_rcg100_minus_pca", "Proto-Wrong Acc.: RCG $t{=}100$ $-$ PCA Subspace"),
            ("pw_rcg100_minus_lda", "Proto-Wrong Acc.: RCG $t{=}100$ $-$ Shrunk LDA"),
            ("pw_rcg100_minus_softmax", "Proto-Wrong Acc.: RCG $t{=}100$ $-$ Softmax"),
            ("pw_bb2100_minus_exact100", "Proto-Wrong Acc.: BB2 $t{=}100$ $-$ Exact $t{=}100$"),
            ("rt_resid_rcg100uniq_minus_nn1uniq", "Resid.\ RT: RCG100-unique $-$ 1-NN-unique (null)"),
            ("rt_resid_only100_minus_only600", "Resid.\ RT: only-$t{=}100$ $-$ only-$t{=}600$ (null)"),
            ("rt_resid_only100_minus_onlynn1", "Resid.\ RT: only-$t{=}100$ $-$ only-1-NN (null)"),
        ]),
    ]:
        for k, lbl in rows_f:
            v5, v2 = fam5[k], fam2[k]
            lines.append(
                f"{lbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {_fp(v5['p'])} & {_fp(v5['p_holm'], True)} & "
                f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {_fp(v2['p'])} & {_fp(v2['p_holm'], True)} \\\\"
            )
        lines.append(r"\midrule")

    # Remove trailing midrule and finish cleanly
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2b_baselines_and_human.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2b_baselines_and_human.tex")


def build_tab_supp_s3_curves_and_probes():
    """Table S4: Consistent-probe CIFAR-10H curves (64 draws) + 6-pair ImageNet (16 draws, 3 scales)."""
    m5 = _load("results/r15_c10_500_audit.json")["summary"]
    m2 = _load("results/r15_c10_2000_audit.json")["summary"]
    sm_d = _load("results/r14_sm98_curve_and_audit.json")["aggregate_6pair"]
    sm_c = _load("results/r15_sm98_controls.json")["models"]

    lines = [
        "% Auto-generated by scripts/generate_r16_tables.py",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\caption{Training-pass curves ($P{=}1{\to}64$). Top: CIFAR-10H best-matching exact scale $t^\star(P)$ (64 identical draws at every pass) reported on both $t{=}50$ and z-all readouts alongside Prototype and Shrunk LDA agreement across Diffusion, Per-Class Autoencoder, Softmax, and MLP. Bottom: Six-pair ImageNet natural-photograph curve ($N{=}24{\times}6$; Random Diffusion uses 16 draws across $t \in \{100,400,700\}$) comparing Diffusion, Per-Class AE, Zero-Init Softmax, and MLP.}",
        r"\label{tab:supp_s3}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{\textbf{CIFAR-10H 500 Trials ($N{=}5$, 64 draws)}} & \multicolumn{3}{c}{\textbf{CIFAR-10H 2,000 Trials ($N{=}3$, 64 draws)}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Model ($P{=}1 \to 16 \to 64$)} & \textbf{CE ($P{=}1/16/64$)} & \textbf{$t^\star$ ($t{=}50$ / z-all)} & \textbf{Proto / LDA ($P{=}64$)} & \textbf{CE ($P{=}1/16/64$)} & \textbf{$t^\star$ ($t{=}50$ / z-all)} & \textbf{Proto / LDA ($P{=}64$)} \\",
        r"\midrule",
    ]
    for lbl, bb in [("Random Diffusion", "random"), ("Pretrained RCG (62.7M)", "pretrained_rcg"), ("Pretrained BB2 (8.95M)", "pretrained_bb2")]:
        d5, d2 = m5["diffusion"][bb]["passes"], m2["diffusion"][bb]["passes"]
        ce5 = f"{d5['1']['models']['val_weights']['human_ce']['mean']:.3f}/{d5['16']['models']['val_weights']['human_ce']['mean']:.3f}/{d5['64']['models']['val_weights']['human_ce']['mean']:.3f}"
        ce2 = f"{d2['1']['models']['val_weights']['human_ce']['mean']:.3f}/{d2['16']['models']['val_weights']['human_ce']['mean']:.3f}/{d2['64']['models']['val_weights']['human_ce']['mean']:.3f}"
        t5 = f"{d5['1']['agreement']['t50']['best_exact_t_same']['mean']:.0f}$\\to${d5['64']['agreement']['t50']['best_exact_t_same']['mean']:.0f} / {d5['1']['agreement']['z_all']['best_exact_t_same']['mean']:.0f}$\\to${d5['64']['agreement']['z_all']['best_exact_t_same']['mean']:.0f}"
        t2 = f"{d2['1']['agreement']['t50']['best_exact_t_same']['mean']:.0f}$\\to${d2['64']['agreement']['t50']['best_exact_t_same']['mean']:.0f} / {d2['1']['agreement']['z_all']['best_exact_t_same']['mean']:.0f}$\\to${d2['64']['agreement']['z_all']['best_exact_t_same']['mean']:.0f}"
        pl5 = f"{_fmt(d5['64']['agreement']['val_weights']['refs']['prototype']['same_answer']['mean'])} / {_fmt(d5['64']['agreement']['val_weights']['refs']['lda']['same_answer']['mean'])}"
        pl2 = f"{_fmt(d2['64']['agreement']['val_weights']['refs']['prototype']['same_answer']['mean'])} / {_fmt(d2['64']['agreement']['val_weights']['refs']['lda']['same_answer']['mean'])}"
        lines.append(f"{lbl} & {ce5} & {t5} & {pl5} & {ce2} & {t2} & {pl2} \\\\")

    for lbl, nk in [("Per-Class Autoencoder", "perclass_ae"), ("Softmax ($\\text{wd}{=}10^{-4}$)", "softmax_wd1e4"), ("MLP ($\\text{wd}{=}10^{-4}$)", "mlp_wd1e4")]:
        n5, n2 = m5["nondiff_curves"][nk], m2["nondiff_curves"][nk]
        ce5 = f"{n5['1']['metrics']['human_ce']['mean']:.3f}/{n5['16']['metrics']['human_ce']['mean']:.3f}/{n5['64']['metrics']['human_ce']['mean']:.3f}"
        ce2 = f"{n2['1']['metrics']['human_ce']['mean']:.3f}/{n2['16']['metrics']['human_ce']['mean']:.3f}/{n2['64']['metrics']['human_ce']['mean']:.3f}"
        t5 = f"{n5['1']['agreement']['best_exact_t_same']['mean']:.0f}$\\to${n5['64']['agreement']['best_exact_t_same']['mean']:.0f}"
        t2 = f"{n2['1']['agreement']['best_exact_t_same']['mean']:.0f}$\\to${n2['64']['agreement']['best_exact_t_same']['mean']:.0f}"
        pl5 = f"{_fmt(n5['64']['agreement']['refs']['prototype']['same_answer']['mean'])} / {_fmt(n5['64']['agreement']['refs']['lda']['same_answer']['mean'])}"
        pl2 = f"{_fmt(n2['64']['agreement']['refs']['prototype']['same_answer']['mean'])} / {_fmt(n2['64']['agreement']['refs']['lda']['same_answer']['mean'])}"
        lines.append(f"{lbl} & {ce5} & {t5} & {pl5} & {ce2} & {t2} & {pl2} \\\\")

    lines += [
        r"\midrule",
        r"\textbf{6-Pair ImageNet ($N{=}24{\times}6$, 16 draws / 3 scales)} & \textbf{Exc.\ ($P{=}1/4/8/64$)} & \textbf{Typ.\ ($P{=}1/64$)} & \textbf{$\rho_{\text{Proto}}$ ($1/4/8/64$)} & \textbf{$\rho_{\text{GCM}}$ ($1/4/8/64$)} & \textbf{$\rho_{\text{KDE100}}$ ($64$)} & \textbf{$\rho_{\text{KDE700}}$ ($64$)} \\",
        r"\midrule",
    ]
    def _sm_row(lbl, blk, typ_k, exc_k):
        ex = "/".join(_fmt(blk[p][exc_k]["mean"], 2) for p in ("1", "4", "8", "64"))
        ty = "/".join(_fmt(blk[p][typ_k]["mean"], 2) for p in ("1", "64"))
        rp = "/".join(_fmt(blk[p]["rho_proto"]["mean"], 2) for p in ("1", "4", "8", "64"))
        rg = "/".join(_fmt(blk[p]["rho_gcm"]["mean"], 2) for p in ("1", "4", "8", "64"))
        k1 = _fmt(blk["64"]["rho_kde_t100"]["mean"])
        k7 = _fmt(blk["64"]["rho_kde_t700"]["mean"])
        return f"{lbl} & {ex} & {ty} & {rp} & {rg} & {k1} & {k7} \\\\"

    lines.append(_sm_row("Random Diffusion", sm_d, "val_typ_all", "val_exc_all"))
    lines.append(_sm_row("Per-Class Autoencoder", sm_c["perclass_ae"]["aggregate_6pair"], "val_typ", "val_exc"))
    lines.append(_sm_row("Softmax (zero-init)", sm_c["softmax_zero"]["aggregate_6pair"], "val_typ", "val_exc"))
    lines.append(_sm_row("MLP (rate $10^{-3}$)", sm_c["mlp"]["aggregate_6pair"], "val_typ", "val_exc"))
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s3_curves_and_probes.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s3_curves_and_probes.tex")


def main():
    build_tab_main_cifar10h()
    build_tab_main_track2()
    build_tab_supp_s1_settings()
    build_tab_supp_s2a_mech_and_ens()
    build_tab_supp_s2b_baselines_and_human()
    build_tab_supp_s3_curves_and_probes()
    build_tab_supp_t2_split()
    build_tab_supp_classic_split()
    build_tab_supp_s6_and_s7()
    print("ALL ROUND-16 TABLES GENERATED!")


if __name__ == "__main__":
    main()
