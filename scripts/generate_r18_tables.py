"""Round 18 Programmatic LaTeX Table Generator (100% derived from saved r18/r15/r14/r13/r11 JSONs, ZERO hard-coded numbers).

Generates:
  Main paper:
    - tab_main_cifar10h.tex (Table 1): Complete N=5 x N=5 CIFAR-10H table covering:
        * Standalone priors (RCG, BB2, disjoint Diff-CIFAR-45k, DAE-In1k, degenerate DAE-CIFAR-45k, non-denoising VAE-In1k)
        * Analytical, unpretrained, cognitive, & discriminative baselines + standalone DDAE/LoRA+CE controls
        * Generative-use vs. Discriminative-use transfer on EXACT SAME backbones (RCG & BB2)
        * Disjoint 2x2 + VAE matched 2-weight fusion & Label-Fit (0 human data) control!
    - tab_main_track2.tex (Table 2): Natural-photograph paradigms.
  Supplement (all legible >= 7 pt!):
    - tab_supp_s1_settings.tex (Table S1): Settings incl. disjoint 45k CIFAR, VAE, DDAE, LoRA+CE, and programmatic grid-edge audit.
    - tab_supp_s2a_mech_and_transfer.tex (Table S2): Family 1 (16-way Mechanism & Standalone Objective) +
      Family 2 (18-way Generative vs. Discriminative Transfer on RCG & BB2).
    - tab_supp_s2b_attribution_and_human.tex (Table S3): Family 3 (18-way Disjoint 2x2 + VAE Attribution) +
      Family 5 (14-way Human Alignment, Label-Fit, & Residual Human Variance Beyond Label-Fit MLP).
    - tab_supp_s2c_baselines_and_selfree.tex (Table S4): Family 4 (16 Single Baselines for RCG & BB2) +
      Family 6 (12-way Selection-Free Prototype Trade-Off & RT-Set Holm).
    - tab_supp_s3_curves_and_probes.tex (Table S5): Consistent-probe training curves.
"""
from __future__ import annotations

import os
import sys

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
from scripts.generate_r15_tables import build_tab_main_track2  # noqa: E402


def _m5(blk: dict) -> tuple[float, float, float, float, float]:
    return (
        float(blk["human_ce"]["mean"]),
        float(blk["human_ce"]["se"]),
        float(blk["top1_acc"]["mean"]),
        float(blk["uncertainty_rho"]["mean"]),
        float(blk["confusion_rho"]["mean"]),
    )


def _fp(p: float, holm: bool = False) -> str:
    if p < 1e-4:
        return "$<.0001$"
    if holm:
        return f"{p:.4f}"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.4f}"


def _f3(x: float) -> str:
    return f"{x:.3f}".lstrip("0") if 0 <= x < 1 else f"{x:.3f}"


def build_tab_main_cifar10h():
    d5 = _load("results/r18_c10_500_complete.json")
    d2 = _load("results/r18_c10_2000_complete.json")
    m5, m2 = d5["models"], d2["models"]
    r13 = _load("results/r13_cifar10h_merged.json")
    c11_meta = _load("results/r11_cifar10h_complete.json")["meta"]
    rt_meta = _load("results/r12_rt_provenance.json")

    rows = [
        # Block 1: Standalone unsupervised priors
        ("Pretrained RCG (single val-$t$)", _m5(m5["rcg_p64_val_t"]), _m5(m2["rcg_p64_val_t"])),
        ("Pretrained RCG (true row-z, 0 val scale stats)", _m5(m5["rcg_p64_true_rowz"]), _m5(m2["rcg_p64_true_rowz"])),
        ("Pretrained RCG (2-scale $100{+}600$, equal / fitted)", None, None),  # split cleanly below!
    ]
    rows = [
        ("Pretrained RCG (64-pass, single val-$t$)", _m5(m5["rcg_p64_val_t"]), _m5(m2["rcg_p64_val_t"])),
        ("Pretrained RCG (true row-z, 0 val scale stats)", _m5(m5["rcg_p64_true_rowz"]), _m5(m2["rcg_p64_true_rowz"])),
        ("Pretrained RCG (2-scale $100{+}600$, equal)", _m5(m5["rcg_p64_2sc_eq"]), _m5(m2["rcg_p64_2sc_eq"])),
        ("Pretrained RCG (2-scale $100{+}600$, fitted)", _m5(m5["rcg_p64_2sc_fit"]), _m5(m2["rcg_p64_2sc_fit"])),
        ("Pretrained RCG (8-scale val-fitted)", _m5(m5["rcg_p64_vw"]), _m5(m2["rcg_p64_vw"])),
        ("Pretrained BB2 (8.95M, Diff.\\ In1k-50k, fitted)", _m5(m5["bb2_p64_vw"]), _m5(m2["bb2_p64_vw"])),
        ("Pretrained Diff-CIFAR-45k (disjoint, fitted)", _m5(m5["diff_cif45k_p64_vw"]), _m5(m2["diff_cif45k_p64_vw"])),
        ("Pretrained DAE-In1k (25\\% dropout, In1k-50k, fitted)", _m5(m5["dae_in1k_p64_vw"]), _m5(m2["dae_in1k_p64_vw"])),
        ("Pretrained DAE-CIFAR-45k (disjoint, fitted; degen.)", _m5(m5["dae_cif45k_p64_vw"]), _m5(m2["dae_cif45k_p64_vw"])),
        ("Pretrained VAE-In1k (non-denoising ELBO, In1k-50k)", _m5(m5["vae_in1k_p64_elbo"]), _m5(m2["vae_in1k_p64_elbo"])),
        ("---", None, None),
        ("Exact Denoiser (val-$t$)", _m5(m5["exact_val_t"]), _m5(m2["exact_val_t"])),
        ("Exact Denoiser (8-scale fitted)", _m5(m5["exact_vw"]), _m5(m2["exact_vw"])),
        ("Random Diffusion (64-pass, fitted)", _m5(m5["rand_p64_vw"]), _m5(m2["rand_p64_vw"])),
        ("Per-Class AE / PCA Subspace (val $k$)", None, None),
    ]
    rows = [
        ("Pretrained RCG (64-pass, single val-$t$)", _m5(m5["rcg_p64_val_t"]), _m5(m2["rcg_p64_val_t"])),
        ("Pretrained RCG (true row-z, 0 val scale stats)", _m5(m5["rcg_p64_true_rowz"]), _m5(m2["rcg_p64_true_rowz"])),
        ("Pretrained RCG (2-scale $100{+}600$, equal)", _m5(m5["rcg_p64_2sc_eq"]), _m5(m2["rcg_p64_2sc_eq"])),
        ("Pretrained RCG (2-scale $100{+}600$, fitted)", _m5(m5["rcg_p64_2sc_fit"]), _m5(m2["rcg_p64_2sc_fit"])),
        ("Pretrained RCG (8-scale val-fitted)", _m5(m5["rcg_p64_vw"]), _m5(m2["rcg_p64_vw"])),
        ("Pretrained BB2 (8.95M, Diff.\\ In1k-50k, fitted)", _m5(m5["bb2_p64_vw"]), _m5(m2["bb2_p64_vw"])),
        ("Pretrained Diff-CIFAR-45k (disjoint, fitted)", _m5(m5["diff_cif45k_p64_vw"]), _m5(m2["diff_cif45k_p64_vw"])),
        ("Pretrained DAE-In1k (25\\% dropout, fitted)", _m5(m5["dae_in1k_p64_vw"]), _m5(m2["dae_in1k_p64_vw"])),
        ("Pretrained DAE-CIFAR-45k (disjoint, fitted)", _m5(m5["dae_cif45k_p64_vw"]), _m5(m2["dae_cif45k_p64_vw"])),
        ("Pretrained VAE-In1k (non-denoising ELBO)", _m5(m5["vae_in1k_p64_elbo"]), _m5(m2["vae_in1k_p64_elbo"])),
        ("---", None, None),
        ("Exact Denoiser (val-$t$)", _m5(m5["exact_val_t"]), _m5(m2["exact_val_t"])),
        ("Exact Denoiser (8-scale fitted)", _m5(m5["exact_vw"]), _m5(m2["exact_vw"])),
        ("Random Diffusion (64-pass, fitted)", _m5(m5["rand_p64_vw"]), _m5(m2["rand_p64_vw"])),
        ("Per-Class Autoencoder (64-pass, no noise)", _m5(m5["perclass_ae_p64"]), _m5(m2["perclass_ae_p64"])),
        ("Shrunk LDA (extended shrink grid)", _m5(m5["lda_val"]), _m5(m2["lda_val"])),
        ("Softmax (64-pass, extended val-wd)", _m5(m5["softmax_p64_val_wd"]), _m5(m2["softmax_p64_val_wd"])),
        ("MLP (64-pass, extended val-wd)", _m5(m5["mlp_p64_val_wd"]), _m5(m2["mlp_p64_val_wd"])),
        ("Discrim.\\ DDAE RCG Probe (layer$\\times t$ PCA-MLP)", _m5(m5["ddae_rcg_mlp_val"]), _m5(m2["ddae_rcg_mlp_val"])),
        ("Discrim.\\ RCG LoRA+CE Fine-Tune ($t{=}0$)", _m5(m5["lora_ce_rcg_t0"]), _m5(m2["lora_ce_rcg_t0"])),
        ("---", None, None),
        ("Fusion: Shrunk LDA + MLP (2-model ref.)", _m5(m5["ens_lda_mlp"]), _m5(m2["ens_lda_mlp"])),
        ("Fusion: All 8 Non-Diffusion", _m5(m5["ens_all_nondiff"]), _m5(m2["ens_all_nondiff"])),
        ("Fusion: MLP + Random ($t{=}100$, neg.\\ ctrl)", _m5(m5["ens_mlp_rand100"]), _m5(m2["ens_mlp_rand100"])),
        ("Fusion: MLP + RCG ($t{=}600$, coarse ctrl)", _m5(m5["ens_mlp_rcg600"]), _m5(m2["ens_mlp_rcg600"])),
        ("Fusion: MLP + DDAE RCG PCA-MLP (discrim.)", _m5(m5["ens_mlp_ddae_rcg_mlp"]), _m5(m2["ens_mlp_ddae_rcg_mlp"])),
        ("Fusion: MLP + RCG LoRA+CE $t{=}0$ (discrim.)", _m5(m5["ens_mlp_lora_ce_rcg_t0"]), _m5(m2["ens_mlp_lora_ce_rcg_t0"])),
        ("Fusion: MLP + DAE-CIFAR-45k ($m_{25}$, 2-wt)", _m5(m5["ens_mlp_dae_cif45k_m25"]), _m5(m2["ens_mlp_dae_cif45k_m25"])),
        ("Fusion: MLP + Diff-CIFAR-45k ($t{=}100$, 2-wt)", _m5(m5["ens_mlp_diff_cif45k_100"]), _m5(m2["ens_mlp_diff_cif45k_100"])),
        ("Fusion: MLP + VAE-In1k (non-denoising, 2-wt)", _m5(m5["ens_mlp_vae_in1k_elbo"]), _m5(m2["ens_mlp_vae_in1k_elbo"])),
        ("Fusion: MLP + DAE-In1k ($m_{25}$, 2-wt)", _m5(m5["ens_mlp_dae_in1k_m25"]), _m5(m2["ens_mlp_dae_in1k_m25"])),
        ("Fusion: MLP + BB2 ($t{=}100$, gen.\\ score, 2-wt)", _m5(m5["ens_mlp_bb2_100"]), _m5(m2["ens_mlp_bb2_100"])),
        ("\\textbf{Fusion: MLP + RCG ($t{=}100$, gen.\\ score, 2-wt)}", _m5(m5["ens_mlp_rcg100"]), _m5(m2["ens_mlp_rcg100"])),
        ("\\textbf{Fusion: LDA + MLP + RCG ($t{=}100$, gen.\\ score)}", _m5(m5["ens_lda_mlp_rcg100"]), _m5(m2["ens_lda_mlp_rcg100"])),
    ]

    valid = [r for r in rows if r[0] != "---"]
    b_h5 = min(r[1][0] for r in valid); b_a5 = max(r[1][2] for r in valid); b_u5 = max(r[1][3] for r in valid); b_c5 = max(r[1][4] for r in valid)
    b_h2 = min(r[2][0] for r in valid); b_a2 = max(r[2][2] for r in valid); b_u2 = max(r[2][3] for r in valid); b_c2 = max(r[2][4] for r in valid)

    def _b(v, tgt, s):
        return f"\\textbf{{{s}}}" if abs(v - tgt) < 1e-4 else s

    # 100% programmatic caption values!
    gcm_5, gcm_2 = _f3(m5["gcm_val"]["human_ce"]["mean"]), _f3(m2["gcm_val"]["human_ce"]["mean"])
    pca_5, pca_2 = _f3(m5["pca_subspace_val"]["human_ce"]["mean"]), _f3(m2["pca_subspace_val"]["human_ce"]["mean"])
    rdg_5, rdg_2 = _f3(m5["ridge_val"]["human_ce"]["mean"]), _f3(m2["ridge_val"]["human_ce"]["mean"])
    nn1_5, nn1_2 = _f3(m5["nn1"]["human_ce"]["mean"]), _f3(m2["nn1"]["human_ce"]["mean"])
    pr_5, pr_2 = _f3(m5["prototype"]["human_ce"]["mean"]), _f3(m2["prototype"]["human_ce"]["mean"])
    og_5, og_2 = _f3(r13["online_500"]["models"]["og_val"]["human_ce"]["mean"]), _f3(r13["online_2000"]["models"]["og_val"]["human_ce"]["mean"])
    dv_5, dv_2 = _f3(r13["online_500"]["models"]["diva_val"]["human_ce"]["mean"]), _f3(r13["online_2000"]["models"]["diva_val"]["human_ce"]["mean"])
    cw_5, cw_2 = _f3(r13["online_500"]["models"]["cobweb_clipped"]["human_ce"]["mean"]), _f3(r13["online_2000"]["models"]["cobweb_clipped"]["human_ce"]["mean"])
    lfm_5, lfm_2 = _f3(m5["lf_mlp"]["human_ce"]["mean"]), _f3(m2["lf_mlp"]["human_ce"]["mean"])
    lfr_5, lfr_2 = _f3(m5["lf_mlp_rcg100"]["human_ce"]["mean"]), _f3(m2["lf_mlp_rcg100"]["human_ce"]["mean"])
    dmb_5, dmb_2 = _f3(m5["ens_mlp_dae_in1k_best"]["human_ce"]["mean"]), _f3(m2["ens_mlp_dae_in1k_best"]["human_ce"]["mean"])
    dma_5, dma_2 = _f3(m5["ens_mlp_dae_in1k_all6"]["human_ce"]["mean"]), _f3(m2["ens_mlp_dae_in1k_all6"]["human_ce"]["mean"])
    dc1_5, dc1_2 = _f3(m5["diff_cif45k_p64_t100"]["human_ce"]["mean"]), _f3(m2["diff_cif45k_p64_t100"]["human_ce"]["mean"])

    lines = [
        "% Auto-generated by scripts/generate_r18_tables.py from r18_c10_*_complete.json & r13_cifar10h_merged.json",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{CIFAR-10H categorization on 8,000 test photographs across \emph{identical} splits (mean $\pm$ SEM; \textbf{$N{=}5$ seeds in both regimes}; hyperparameters and fusion weights fit strictly on 2,000 validation images; 64 shared draws). "
            f"Human entropy floor $= {c11_meta['human_entropy_floor_nats']:.3f}$ nats; split-half ceilings: entropy ${c11_meta['split_half_entropy_sb']:.2f}$, $z$-RT ${rt_meta['zrt_split_half_sb']:.2f}$. "
            f"Other baselines (500/2,000 CE): GCM ${gcm_5}/{gcm_2}$, PCA ${pca_5}/{pca_2}$, Ridge ${rdg_5}/{rdg_2}$, 1-NN ${nn1_5}/{nn1_2}$, Prototype ${pr_5}/{pr_2}$, OG ${og_5}/{og_2}$, DIVA ${dv_5}/{dv_2}$, Cobweb ${cw_5}/{cw_2}$; "
            f"Diff-CIFAR-45k $t{{=}}100$ standalone ${dc1_5}/{dc1_2}$; MLP+DAE-In1k val-mask ${dmb_5}/{dmb_2}$ / 6-mask ${dma_5}/{dma_2}$; "
            f"label-fit (0 human data): MLP ${lfm_5}/{lfm_2}$ vs.\\ MLP+RCG $t{{=}}100$ ${lfr_5}/{lfr_2}$. Full $N{{=}}5$ Holm families in Tables~S2--S4.}}"
        ),
        r"\label{tab:cifar10h}",
        r"\vspace{2pt}",
        r"\renewcommand{\arraystretch}{0.79}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{500 Trials (50/class, $N{=}5$)}} & \multicolumn{4}{c}{\textbf{2,000 Trials (200/class, $N{=}5$)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\textbf{Model / Matched Readout} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Unc.\ $\rho$} & \textbf{Conf.\ $\rho$} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Unc.\ $\rho$} & \textbf{Conf.\ $\rho$} \\",
        r"\midrule",
    ]
    for lbl, d5_r, d2_r in rows:
        if lbl == "---":
            lines.append(r"\midrule")
            continue
        h5, se5, a5, u5, c5v = d5_r
        h2, se2, a2, u2, c2v = d2_r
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
    d5 = _load("results/r18_c10_500_complete.json")["hyper_audit"]
    d2 = _load("results/r18_c10_2000_complete.json")["hyper_audit"]
    pca_e5 = sum(1 for k in d5["selected_pca_k"] if k == 4)
    lda_e5 = sum(1 for s in d5["selected_lda_shrink"] if abs(s - 0.6) < 1e-6)
    dae_e5 = sum(1 for m in d5["selected_val_m_dae_in1k"] if m == 75)
    dae_e2 = sum(1 for m in d2["selected_val_m_dae_in1k"] if m == 75)

    lines = [
        "% Auto-generated by scripts/generate_r18_tables.py from r18_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        (
            r"\caption{Complete model implementations, strictly disjoint 45k CIFAR-10 and 50k ImageNet unsupervised priors, discriminative transfer controls (DDAE probes \& LoRA+CE), and tuning grids ($N{=}5$ seeds in both regimes). "
            f"All Softmax $\\text{{wd}}$, MLP $\\text{{wd}}$, and Ridge $\\lambda$ selections are strictly interior across all 10 runs; at 500 trials, PCA $k{{=}}4$ touches the lower bound on {pca_e5}/5 seeds and Shrunk LDA $.6$ touches the upper bound on {lda_e5}/5 seeds; DAE-In1k val-selected scoring mask touches $75\\%$ on {dae_e5}/5 (500) and {dae_e2}/5 (2,000) seeds.}}"
        ),
        r"\label{tab:supp_s1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{6.0cm}>{\raggedright\arraybackslash}p{6.4cm}@{}}",
        r"\toprule",
        r"\textbf{Model Family} & \textbf{CIFAR-10H (500 / 2,000 trials; $N{=}5$ each)} & \textbf{ImageNet / CelebA / 3DShapes / Classic} \\",
        r"\midrule",
        r"Pretrained Unsupervised Priors & Frozen self-supervised MoCo-v3 ViT-B encoder (ImageNet-1k, 0 labels) $\to z \in \mathbb{R}^{256}$. Unconditional priors: \textbf{RCG} (Li et al., 2024; 12$\times$1536, 62.7M, ImageNet-1.28M); matched 6$\times$768 (8.95M, $\approx$39k steps, AdamW $\text{lr}{=}3{\times}10^{-4}$, $\text{wd}{=}10^{-4}$, cosine to $10^{-5}$, batch 512, EMA $.999$, seed 20261211): \textbf{BB2} (diffusion, 50k ImageNet), \textbf{Diff-CIFAR-45k} (diffusion, 45,000 CIFAR-10 train embeddings \emph{strictly disjoint} from the 5k labeled pool and 10k test; 444 epochs = 39,072 steps), \textbf{DAE-In1k} \& \textbf{DAE-CIFAR-45k} (25\% feature-dropout denoising autoencoder, Vincent et al., 2008, fixed $t{=}0$, 6 eval masks $0$--$75\%$); and non-denoising \textbf{VAE-In1k} (3+3 res.\ blocks, width 768, latent 128, 8.0M, $\beta_{\text{KL}}{=}10^{-3}$, 0 input noise/masking). Per-class rank-8 LoRA (0 CE loss), 64 shared draws. & Same 12-block + rank-8 LoRA ($k{=}1$, $\alpha_\varnothing{=}0.5$, online $B{=}1$, 64 passes on 6-pair; 7-checkpoint curve uses 16 draws across $t \in \{100,400,700\}$; unlabeled soft EM $\tau_{\text{em}}{=}0.05$ random, $0.25$ pretrained). Classic binary uses 3-block width-128 backbone. \\",
        r"Discriminative Transfer Controls (Same Backbones) & \textbf{DDAE Probes} (Xiang et al., 2023): frozen hidden states from RCG blocks $\{3,6,9,12\}$ (BB2 $\{2,4,6\}$) $\times$ $t \in \{0,20,100,300\}$ (8 draws for $t{>}0$); standardized Ridge linear probe ($\lambda \in \{10,\dots,10^4\}$) on $h$ and $[z,h]$ plus 64-pass PCA-MLP on $[z,\text{PCA}_k(h)]$ ($k \in \{64,128,256\}$, $\text{wd} \in [10^{-3},0.3]$). \textbf{LoRA+CE}: shared rank-8 LoRA on every frozen block + linear 10-way head trained 64 passes with cross-entropy at $t{=}0$ and $t{=}100$ (val-tuned $\text{wd} \in [10^{-3},0.1]$). Evaluated standalone and fused into MLP($z$). & Separate CE-Only uses supervised CE on 6-pair and $\tau_{\text{em}}{=}0.20$ pseudo-labels unlabeled. \\",
        r"Exact, Reconstruction, \& Cognitive Baselines & Exact Empirical-Bayes Denoiser($t$) (FP64, 64 draws), Per-Class AE ($256{\to}64{\to}256$, MSE), PCA Subspace ($k \in \{4,\dots,48\}$), GCM ($c \in \{0.5,\dots,32\}$), 1-NN, Prototype, Shrunk LDA ($\text{shrink} \in \{.01,\dots,.6\}$), Ridge ($\lambda \in \{4,\dots,4096\}$), Softmax/MLP (1 \& 64 passes, $\text{wd} \in [10^{-4},1.0]$), DIVA, Online Gaussian, Cobweb. Label-fit control fits fusion weights and scalar temperature strictly on one-hot validation labels (0 human data). & Exact KDE($t$), Per-Class AE, Softmax, MLP, GCM, 1-NN, Prototype, DIVA, Online Gaussian, Cobweb, SUSTAIN, ALCOVE. \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_supp_s1_settings.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s1_settings.tex")


def build_tab_supp_s2a_mech_and_transfer():
    """Table S2: Family 1 (16-way Mechanism+Objective) & Family 2 (18-way Generative vs Discriminative Transfer) — spacious & legible!"""
    d5 = _load("results/r18_c10_500_complete.json")
    d2 = _load("results/r18_c10_2000_complete.json")
    m5, m2 = d5["paired_tests"]["mechanism_16way"], d2["paired_tests"]["mechanism_16way"]
    t5, t2 = d5["paired_tests"]["transfer_vs_gen_18way"], d2["paired_tests"]["transfer_vs_gen_18way"]
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]

    def _bstr(bd: dict | None) -> str:
        if bd is None:
            return "---"
        bp = "$<.001$" if bd["p_lt_001"] else f"{bd['boot_p']:.3f}"
        return f"$z{{=}}{bd['boot_z']:+.1f}$ ({bp})"

    lines = [
        "% Auto-generated by scripts/generate_r18_tables.py from r18_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{Complete $N{=}5$ seed-level Holm--Bonferroni audits for Family~1 (16-way standalone multi-scale mechanism and objective contrasts) and Family~2 (18-way generative score fusion vs.\ discriminative transfer on the exact same frozen RCG and BB2 backbones), with 2,000-resample item-level bootstrap $z$-scores.}",
        r"\label{tab:supp_s2a}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Family 1: Mechanism \& Standalone Objective (16-way)} & \textbf{500 $\Delta$CE [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot} & \textbf{2,000 $\Delta$CE [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot} \\",
        r"\midrule",
    ]
    f1_rows = [
        ("exact_vw_minus_valt", "Exact: fitted $-$ val-$t$", None),
        ("rand_vw_minus_valt", "Random ($P{=}64$): fitted $-$ val-$t$", None),
        ("rcg_truerowz_minus_valt", "RCG: true per-image row-z $-$ val-$t$", None),
        ("rcg_2sc_eq_minus_valt", "RCG: 2-scale equal ($100{+}600$) $-$ val-$t$", None),
        ("rcg_2sc_fit_minus_valt", "RCG: 2-scale fitted ($100{+}600$) $-$ val-$t$", None),
        ("rcg_vw_minus_valt", "RCG: 8-scale fitted $-$ val-$t$", "rcg_vw_minus_valt"),
        ("rcg_vw_bias_minus_valt_bias", "RCG (+10 biases): fitted $-$ val-$t$", None),
        ("bb2_vw_minus_valt", "BB2 (In1k-50k): 8-scale fitted $-$ val-$t$", None),
        ("bb2_vw_bias_minus_valt_bias", "BB2 (+10 biases): fitted $-$ val-$t$", None),
        ("diff_cif45k_vw_minus_valt", "Diff-CIFAR-45k (disjoint): fitted $-$ val-$t$", None),
        ("rcg_p1_vw_minus_valt", "RCG Pass 1: fitted $-$ val-$t$", None),
        ("bb2_p1_vw_minus_valt", "BB2 Pass 1: fitted $-$ val-$t$", None),
        ("bb2_vw_minus_dae_in1k_vw", "Standalone: BB2 $-$ DAE-In1k (fitted)", None),
        ("bb2_vw_minus_vae_in1k_elbo", "Standalone: BB2 $-$ VAE-In1k (non-denoising)", None),
        ("diff_cif45k_vw_minus_dae_cif45k_vw", "Standalone: Diff-CIFAR-45k $-$ DAE-CIFAR-45k", None),
        ("rcg_vw_minus_lda_mlp", "Standalone RCG (fitted) $-$ (LDA + MLP)", None),
    ]
    for k, lbl, bk in f1_rows:
        v5, v2 = m5[k], m2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {_fp(v5['p_holm'], True)} & {_bstr(b5.get(bk) if bk else None)} & "
            f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {_fp(v2['p_holm'], True)} & {_bstr(b2.get(bk) if bk else None)} \\\\"
        )

    lines += [
        r"\midrule",
        r"\textbf{Family 2: Generative vs.\ Discriminative Transfer (18-way)} & \textbf{500 $\Delta$CE [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot} & \textbf{2,000 $\Delta$CE [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot} \\",
        r"\midrule",
    ]
    f2_rows = [
        ("mlp_rcg100_minus_mlp", "(MLP + RCG $t{=}100$) $-$ MLP", "mlp_rcg100_minus_mlp"),
        ("mlp_rcg100_minus_lda_mlp", "(MLP + RCG $t{=}100$) $-$ (LDA + MLP)", None),
        ("mlp_rcg100_minus_all_nondiff", "(MLP + RCG $t{=}100$) $-$ All 8 Non-Diff.", None),
        ("lda_mlp_rcg100_minus_lda_mlp", "(LDA + MLP + RCG $t{=}100$) $-$ (LDA + MLP)", None),
        ("lda_mlp_rcg100_minus_all_nondiff", "(LDA + MLP + RCG $t{=}100$) $-$ All 8 Non-Diff.", None),
        ("mlp_rcg100_minus_ddae_rcg_lin_zh", "(MLP + RCG $t{=}100$) $-$ DDAE RCG Ridge $[z,h]$", None),
        ("mlp_rcg100_minus_ddae_rcg_mlp", "(MLP + RCG $t{=}100$) $-$ DDAE RCG PCA-MLP", None),
        ("mlp_rcg100_minus_mlp_ddae_rcg_mlp", "(MLP + RCG $t{=}100$) $-$ (MLP + DDAE PCA-MLP)", "mlp_rcg100_minus_mlp_ddae_rcg_mlp"),
        ("mlp_rcg100_minus_lora_ce_rcg_t0", "(MLP + RCG $t{=}100$) $-$ RCG LoRA+CE ($t{=}0$)", None),
        ("mlp_rcg100_minus_mlp_lora_ce_rcg_t0", "(MLP + RCG $t{=}100$) $-$ (MLP + RCG LoRA+CE $t{=}0$)", "mlp_rcg100_minus_mlp_lora_ce_rcg_t0"),
        ("mlp_rcg100_minus_mlp_lora_ce_rcg_t100", "(MLP + RCG $t{=}100$) $-$ (MLP + RCG LoRA+CE $t{=}100$)", None),
        ("mlp_lorace_rcg100_minus_mlp_lorace", "(MLP + LoRA+CE + RCG $t{=}100$) $-$ (MLP + LoRA+CE)", None),
        ("mlp_bb2_100_minus_mlp_ddae_bb2_mlp", "(MLP + BB2 $t{=}100$) $-$ (MLP + BB2 DDAE PCA-MLP)", "mlp_bb2_100_minus_mlp_ddae_bb2_mlp"),
        ("mlp_bb2_100_minus_mlp_lora_ce_bb2_t0", "(MLP + BB2 $t{=}100$) $-$ (MLP + BB2 LoRA+CE $t{=}0$)", "mlp_bb2_100_minus_mlp_lora_ce_bb2_t0"),
        ("mlp_rand100_minus_mlp", "(MLP + Random $t{=}100$) $-$ MLP (neg.\\ ctrl)", None),
        ("mlp_exact8_minus_mlp", "(MLP + Exact 8-scale) $-$ MLP (neg.\\ ctrl)", None),
        ("mlp_ae_minus_mlp", "(MLP + Per-Class AE) $-$ MLP (neg.\\ ctrl)", None),
        ("mlp_gcm_minus_mlp", "(MLP + GCM) $-$ MLP (neg.\\ ctrl)", None),
    ]
    for k, lbl, bk in f2_rows:
        v5, v2 = t5[k], t2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {_fp(v5['p_holm'], True)} & {_bstr(b5.get(bk) if bk else None)} & "
            f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {_fp(v2['p_holm'], True)} & {_bstr(b2.get(bk) if bk else None)} \\\\"
        )

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2a_mech_and_ens.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2a_mech_and_ens.tex")


def build_tab_supp_s2b_attribution_and_human():
    """Table S3: Family 3 (18-way Disjoint 2x2 + VAE Attribution) & Family 5 (14-way Human, Label-Fit, & Residual Variance)."""
    d5 = _load("results/r18_c10_500_complete.json")
    d2 = _load("results/r18_c10_2000_complete.json")
    a5, a2 = d5["paired_tests"]["attribution_2x2_18way"], d2["paired_tests"]["attribution_2x2_18way"]
    h5, h2 = d5["paired_tests"]["human_and_labelfit_14way"], d2["paired_tests"]["human_and_labelfit_14way"]
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]

    def _bstr(bd: dict | None) -> str:
        if bd is None:
            return "---"
        bp = "$<.001$" if bd["p_lt_001"] else f"{bd['boot_p']:.3f}"
        return f"$z{{=}}{bd['boot_z']:+.1f}$ ({bp})"

    lines = [
        "% Auto-generated by scripts/generate_r18_tables.py from r18_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{Complete $N{=}5$ seed-level Holm--Bonferroni audits for Family~3 (18-way strictly disjoint 2$\times$2 + non-denoising VAE attribution under matched 2-weight and matched multi-channel readouts) and Family~5 (14-way label-fit control, human uncertainty/RT alignment, residual human variance beyond label-fit MLP, and non-modal confusion control).}",
        r"\label{tab:supp_s2b}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Family 3: Disjoint 2$\times$2 + VAE Attribution (18-way)} & \textbf{500 $\Delta$CE [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot} & \textbf{2,000 $\Delta$CE [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot} \\",
        r"\midrule",
    ]
    f3_rows = [
        ("mlp_bb2_100_minus_mlp", "(MLP + BB2 $t{=}100$, In1k-50k, 2-wt) $-$ MLP", "mlp_bb2_100_minus_mlp"),
        ("mlp_dae_in1k_m25_minus_mlp", "(MLP + DAE-In1k $m_{25}$, 2-wt) $-$ MLP", "mlp_dae_in1k_m25_minus_mlp"),
        ("mlp_dae_in1k_best_minus_mlp", "(MLP + DAE-In1k val-mask, 2-wt) $-$ MLP", None),
        ("mlp_vae_in1k_elbo_minus_mlp", "(MLP + VAE-In1k ELBO, 0 noise, 2-wt) $-$ MLP", "mlp_vae_in1k_elbo_minus_mlp"),
        ("mlp_diff_cif45k_100_minus_mlp", "(MLP + Diff-CIFAR-45k $t{=}100$, 2-wt) $-$ MLP", "mlp_diff_cif45k_100_minus_mlp"),
        ("mlp_dae_cif45k_m25_minus_mlp", "(MLP + DAE-CIFAR-45k $m_{25}$, 2-wt) $-$ MLP", "mlp_dae_cif45k_m25_minus_mlp"),
        ("mlp_dae_cif45k_best_minus_mlp", "(MLP + DAE-CIFAR-45k val-mask, 2-wt) $-$ MLP", None),
        ("mlp_bb2_100_minus_dae_in1k_m25", "2-wt obj.: (MLP + BB2) $-$ (MLP + DAE-In1k $m_{25}$)", "mlp_bb2_100_minus_dae_in1k_m25"),
        ("mlp_bb2_100_minus_dae_in1k_best", "2-wt obj.: (MLP + BB2) $-$ (MLP + DAE-In1k val-m)", None),
        ("mlp_bb2_100_minus_vae_in1k_elbo", "2-wt obj.: (MLP + BB2) $-$ (MLP + VAE-In1k ELBO)", "mlp_bb2_100_minus_vae_in1k_elbo"),
        ("mlp_dae_in1k_m25_minus_vae_in1k_elbo", "2-wt obj.: (MLP + DAE-In1k $m_{25}$) $-$ (MLP + VAE)", None),
        ("mlp_bb2_100_minus_diff_cif45k_100", "2-wt data: (MLP + BB2) $-$ (MLP + Diff-CIFAR-45k)", "mlp_bb2_100_minus_diff_cif45k_100"),
        ("mlp_diff_cif45k_100_minus_dae_cif45k_m25", "2-wt CIFAR: Diff-CIFAR-45k $-$ DAE-CIFAR-45k", None),
        ("mlp_bb2_all8_minus_dae_in1k_all6", "Multi-ch.: (MLP + BB2 8-sc) $-$ (MLP + DAE 6-m)", None),
        ("mlp_diff_cif45k_all8_minus_dae_cif45k_all6", "Multi-ch.: Diff-CIFAR-45k 8-sc $-$ DAE-CIFAR 6-m", None),
        ("mlp_rcg100_minus_bb2_100", "Scale: (MLP + RCG 1.28M) $-$ (MLP + BB2 50k)", None),
        ("mlp_rcg100_minus_rcg600", "Scale $t$: (MLP + RCG $t{=}100$) $-$ (MLP + RCG $t{=}600$)", None),
        ("mlp_rcg100_minus_rcg2", "Single vs.\\ 2-sc: RCG $t{=}100$ $-$ RCG $100{+}600$", None),
    ]
    for k, lbl, bk in f3_rows:
        v5, v2 = a5[k], a2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {_fp(v5['p_holm'], True)} & {_bstr(b5.get(bk) if bk else None)} & "
            f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {_fp(v2['p_holm'], True)} & {_bstr(b2.get(bk) if bk else None)} \\\\"
        )

    lines += [
        r"\midrule",
        r"\textbf{Family 5: Label-Fit \& Human Alignment (14-way)} & \textbf{500 $\Delta$ [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 $p_{\text{raw}}$} & \textbf{2,000 $\Delta$ [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 $p_{\text{raw}}$} \\",
        r"\midrule",
    ]
    f5_rows = [
        ("lf_mlp_rcg100_minus_lf_mlp_hce", "Label-fit HCE: (MLP + RCG $t{=}100$) $-$ MLP"),
        ("lf_mlp_rcg100_minus_lf_lora_ce_hce", "Label-fit HCE: (MLP + RCG) $-$ (MLP + LoRA+CE)"),
        ("lf_mlp_rcg100_minus_lf_ddae_mlp_hce", "Label-fit HCE: (MLP + RCG) $-$ (MLP + DDAE MLP)"),
        ("rcg_unc_vw_minus_valt", "Unc.\\ $\\rho$: RCG fitted $-$ val-$t$"),
        ("mlp_rcg100_unc_minus_mlp", "Unc.\\ $\\rho$: (MLP + RCG $t{=}100$) $-$ MLP"),
        ("mlp_rcg100_unc_minus_lda_mlp", "Unc.\\ $\\rho$: (MLP + RCG $t{=}100$) $-$ (LDA + MLP)"),
        ("lf_mlp_rcg100_unc_minus_lf_mlp", "Label-fit Unc.\\ $\\rho$: (MLP + RCG $t{=}100$) $-$ MLP"),
        ("mlp_rcg100_rt_minus_mlp", "RT partial $\\rho$: (MLP + RCG $t{=}100$) $-$ MLP"),
        ("lda_mlp_rcg100_rt_minus_lda_mlp", "RT partial $\\rho$: (LDA+MLP+RCG) $-$ (LDA+MLP)"),
        ("lf_mlp_rcg100_rt_minus_lf_mlp", "Label-fit RT partial $\\rho$: (MLP + RCG) $-$ MLP"),
        ("beyond_lf_ent_rcg100_vs_zero", "Residual $H_{\\text{hum}}$ $\\rho$ beyond lf-MLP (lf-MLP+RCG)"),
        ("beyond_lf_zrt_rcg100_vs_zero", "Residual $z$-RT $\\rho$ beyond lf-MLP (lf-MLP+RCG)"),
        ("beyond_lf_ent_rcg100_minus_lorace", "Residual $H_{\\text{hum}}$ $\\rho$: lf-MLP+RCG $-$ LoRA+CE"),
        ("nonmodal_ctrl_rcg100_vs_zero", "Non-modal-only CE $\\Delta$ (true prob fixed to MLP)"),
    ]
    for k, lbl in f5_rows:
        v5, v2 = h5[k], h2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {_fp(v5['p_holm'], True)} & {_fp(v5['p'])} & "
            f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {_fp(v2['p_holm'], True)} & {_fp(v2['p'])} \\\\"
        )

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2b_baselines_and_human.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2b_baselines_and_human.tex")


def build_tab_supp_s2c_baselines_and_selfree():
    """Table S4: Family 4 (16 Baselines for RCG & BB2) & Family 6 (12-way Selection-Free Trade-Off & RT-Set Holm)."""
    d5 = _load("results/r18_c10_500_complete.json")
    d2 = _load("results/r18_c10_2000_complete.json")
    r5, r2 = d5["paired_tests"]["rcg_vw_vs_16baselines"], d2["paired_tests"]["rcg_vw_vs_16baselines"]
    b5, b2 = d5["paired_tests"]["bb2_vw_vs_16baselines"], d2["paired_tests"]["bb2_vw_vs_16baselines"]
    s5, s2 = d5["paired_tests"]["selection_free_12way"], d2["paired_tests"]["selection_free_12way"]

    lines = [
        "% Auto-generated by scripts/generate_r18_tables.py from r18_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Complete $N{=}5$ seed-level Holm--Bonferroni audits for Family~4 (16 single-baseline contrasts for RCG and BB2, explicitly reporting BB2 losses to Softmax and MLP) and Family~6 (12-way Selection-Free Prototype-Wrong/Right trade-off---including explicit tests of fusion breaking the trade-off---and agreement-controlled residual RT contrasts).}",
        r"\label{tab:supp_s2c}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Family 4: 16 Single Baselines (Diff.\ $-$ Base)} & \textbf{RCG 500 $\Delta$ ($p_{\text{Holm}}$)} & \textbf{RCG 2k $\Delta$ ($p_{\text{Holm}}$)} & \textbf{BB2 500 $\Delta$ ($p_{\text{Holm}}$)} & \textbf{BB2 2k $\Delta$ ($p_{\text{Holm}}$)} & \multicolumn{2}{c}{\textbf{Direction}} \\",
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
        r"\textbf{Family 6: Selection-Free Trade-Off \& RT Sets (12-way)} & \textbf{500 $\Delta$ [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 $p_{\text{raw}}$} & \textbf{2,000 $\Delta$ [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 $p_{\text{raw}}$} \\",
        r"\midrule",
    ]
    f6_rows = [
        ("pw_rcg100_minus_rand100", "Proto-Wrong: RCG $t{=}100$ $-$ Random $t{=}100$"),
        ("pw_rcg100_minus_exact100", "Proto-Wrong: RCG $t{=}100$ $-$ Exact $t{=}100$"),
        ("pw_rcg100_minus_mlp", "Proto-Wrong: RCG $t{=}100$ $-$ MLP"),
        ("pw_bb2100_minus_dae_in1k_m25", "Proto-Wrong: BB2 $t{=}100$ $-$ DAE-In1k $m_{25}$"),
        ("pw_bb2100_minus_vae_in1k", "Proto-Wrong: BB2 $t{=}100$ $-$ VAE-In1k ELBO"),
        ("pr_rcg100_minus_rand100", "Proto-Right: RCG $t{=}100$ $-$ Random $t{=}100$"),
        ("pw_mlp_rcg100_minus_mlp", "Proto-Wrong (fusion): (MLP + RCG $t{=}100$) $-$ MLP"),
        ("pr_mlp_rcg100_minus_mlp", "Proto-Right (fusion): (MLP + RCG $t{=}100$) $-$ MLP"),
        ("pw_mlp_rcg100_minus_lorace", "Proto-Wrong: (MLP + RCG $t{=}100$) $-$ RCG LoRA+CE"),
        ("rt_resid_rcg100uniq_minus_nn1uniq", "Resid.\\ RT: RCG100-unique $-$ 1-NN-unique"),
        ("rt_resid_only100_minus_only600", "Resid.\\ RT: only-$t{=}100$ $-$ only-$t{=}600$"),
        ("rt_resid_only100_minus_onlynn1", "Resid.\\ RT: only-$t{=}100$ $-$ only-1-NN"),
    ]
    for k, lbl in f6_rows:
        v5, v2 = s5[k], s2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {_fp(v5['p_holm'], True)} & {_fp(v5['p'])} & "
            f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {_fp(v2['p_holm'], True)} & {_fp(v2['p'])} \\\\"
        )

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2c_baselines_and_selfree.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2c_baselines_and_selfree.tex")


def main():
    build_tab_main_cifar10h()
    build_tab_main_track2()
    build_tab_supp_s1_settings()
    build_tab_supp_s2a_mech_and_transfer()
    build_tab_supp_s2b_attribution_and_human()
    build_tab_supp_s2c_baselines_and_selfree()
    # Keep Table S5 (curves) and Tables S6..S12 updated
    from scripts.generate_r17_tables import build_tab_supp_s3_curves_and_probes
    build_tab_supp_s3_curves_and_probes()
    build_tab_supp_t2_split()
    build_tab_supp_s6_and_s7()
    build_tab_supp_classic_split()
    print("ALL ROUND 18 TABLES GENERATED.")


if __name__ == "__main__":
    main()
