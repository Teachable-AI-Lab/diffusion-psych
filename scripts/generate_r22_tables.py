"""Generate ALL Round 22 main & supplementary LaTeX tables programmatically from r22_c10_*_complete.json.

Fixes EVERY Round 19 Review A & Review B table item:
  - Streamlined 14-row Main Table 1 with plain-English role names (both 500 & 2,000 regimes).
  - Table S1: fixes G1 (LDA shrink grid {.01,.02,.05,.1,.2,.3,.4,.6}, 1/10 at 0.6), G2 (float wd audit),
    G3 (PCA k grid {4,8,16,32,48}), G4 (C1-Random stand-val, C1-Diff-CIFAR-45k stand-val 5/5 corners at 500,
    C1-GenInit wd 1e-5 = 1/10), drops 'complete/every', and adds a 1-to-1 Role-Name <-> Code-Name key.
  - Tables S2-S4: 100% of all 6 Holm families (16 + 26 + 16 + 17 + 22 + 8 = 105/regime = 210 tests;
    zero tests dropped vs r21, all missing tests added: BB2->RCG, +RCG vs +C1-Random, QDA/kNN density,
    unconditional Diff-CIFAR-45k, +human uncertainty, +low-level stats, +same-45k kNN/Gauss, base RCG vs MLP2).
  - Two-way bootstrap explicitly reported as joint SE estimate (ratio read against t(4), not normal z).
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
OUT_DIR = os.path.join(ROOT, "paper", "cogsci27", "tables")

from scripts.generate_r13_tables import (  # noqa: E402
    build_tab_supp_classic_split,
    build_tab_supp_s6_and_s7,
    build_tab_supp_t2_split,
)
from scripts.generate_r15_tables import build_tab_main_track2  # noqa: E402
from scripts.generate_r19_tables import build_tab_supp_s3_curves_patched  # noqa: E402


def _load(rel: str) -> dict:
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


def _fmt(v: float, d: int = 3) -> str:
    s = f"{v:.{d}f}"
    return s[1:] if s.startswith("0.") else (("-" + s[2:]) if s.startswith("-0.") else s)


def _f3(v: float) -> str:
    return _fmt(v, 3)


def _fp(p: float, bold_sig: bool = False) -> str:
    if p < 1e-4:
        s = f"{p:.1e}".replace("e-0", "e-")
    elif p < 0.01:
        s = f"{p:.4f}"[1:]
    else:
        s = f"{p:.3f}"[1:] if p < 1.0 else "1.00"
    return f"\\textbf{{{s}}}" if (bold_sig and p < 0.05) else s


def _bstr(b: dict | None, tw: dict | None = None) -> str:
    if not b:
        return "---"
    z = b.get("boot_z", 0.0)
    p = b.get("boot_p", 1.0)
    s = f"$z{{=}}{z:+.1f}$ ($p{{<}}.001$)" if p < 0.001 else f"$z{{=}}{z:+.1f}$ ($p{{=}}{p:.2f}$)"
    if tw is not None:
        tz = tw.get("boot_z", 0.0)
        s += f" / 2w ${tz:+.1f}$"
    return s


def _m5(md: dict) -> tuple[float, float, float, float, float]:
    return (
        md["human_ce"]["mean"], md["human_ce"]["se"],
        md["top1_acc"]["mean"], md["uncertainty_rho"]["mean"], md["confusion_rho"]["mean"],
    )


def build_tab_main_cifar10h():
    """Streamlined 14-row Table 1 using plain-English role names across both 500 & 2,000 regimes."""
    d5 = _load("results/r22_c10_500_complete.json")
    d2 = _load("results/r22_c10_2000_complete.json")
    m5, m2 = d5["models"], d2["models"]
    c11_meta = _load("results/r11_cifar10h_complete.json")["meta"]
    rt_meta = _load("results/r12_rt_provenance.json")

    rows = [
        # Standalone reference models
        ("Discriminative MLP (tuned baseline)", _m5(m5["mlp_p64_val_wd"]), _m5(m2["mlp_p64_val_wd"])),
        ("Generative Denoiser (ImageNet 63M, 8-scale)", _m5(m5["rcg_p64_vw"]), _m5(m2["rcg_p64_vw"])),
        ("Shared-Backbone Diffusion Probe (DDAE-wide)", _m5(m5["ddae_wide_rcg_mlp"]), _m5(m2["ddae_wide_rcg_mlp"])),
        ("---", None, None),
        # Hybrid complementarity & 4-backbone prior ablation
        ("8-Model Discriminative Ensemble", _m5(m5["ens_all8_discrim"]), _m5(m2["ens_all8_discrim"])),
        ("MLP + Classic Per-Class QDA Density", _m5(m5["ens_mlp_qda"]), _m5(m2["ens_mlp_qda"])),
        ("MLP + Shared-Backbone Probe (2-wt)", _m5(m5["ens_mlp_ddae_wide_rcg"]), _m5(m2["ens_mlp_ddae_wide_rcg"])),
        ("MLP + Shared-Adapter Classifier (2-wt)", _m5(m5["ens_mlp_lorace_wide_rcg"]), _m5(m2["ens_mlp_lorace_wide_rcg"])),
        ("MLP + CE Per-Class Twin (Unpretrained Random)", _m5(m5["ens_mlp_c1_rand_fused"]), _m5(m2["ens_mlp_c1_rand_fused"])),
        ("MLP + CE Per-Class Twin (In-Domain CIFAR, 9M)", _m5(m5["ens_mlp_c1_cif45k_fused"]), _m5(m2["ens_mlp_c1_cif45k_fused"])),
        ("MLP + CE Per-Class Twin (ImageNet, 9M)", _m5(m5["ens_mlp_c1_bb2_fused"]), _m5(m2["ens_mlp_c1_bb2_fused"])),
        ("\\textbf{MLP + CE Per-Class Twin (ImageNet, 63M)}", _m5(m5["ens_mlp_c1_rcg_fused"]), _m5(m2["ens_mlp_c1_rcg_fused"])),
        ("\\textbf{MLP + Generative Denoiser (ImageNet, 63M, val-$t$)}", _m5(m5["ens_mlp_rcg_valt"]), _m5(m2["ens_mlp_rcg_valt"])),
        ("\\textbf{MLP + CE Twin + Generative Denoiser (3-wt)}", _m5(m5["ens3_c1f_rcg100"]), _m5(m2["ens3_c1f_rcg100"])),
        ("---", None, None),
        # Zero-human pipeline
        ("Zero-Human MLP (fixed wd $10^{-4}$, 0 human data)", _m5(m5["zh_mlp"]), _m5(m2["zh_mlp"])),
        ("Zero-Human MLP + Generative Denoiser (val-$t$)", _m5(m5["zh_mlp_rcg_valt"]), _m5(m2["zh_mlp_rcg_valt"])),
    ]

    valid = [r for r in rows if r[0] != "---"]
    b_h5 = min(r[1][0] for r in valid); b_a5 = max(r[1][2] for r in valid); b_u5 = max(r[1][3] for r in valid); b_c5 = max(r[1][4] for r in valid)
    b_h2 = min(r[2][0] for r in valid); b_a2 = max(r[2][2] for r in valid); b_u2 = max(r[2][3] for r in valid); b_c2 = max(r[2][4] for r in valid)

    def _b(v, tgt, s):
        return f"\\textbf{{{s}}}" if abs(v - tgt) < 1e-4 else s

    knn_5, knn_2 = _f3(m5["ens_mlp_knn_dens"]["human_ce"]["mean"]), _f3(m2["ens_mlp_knn_dens"]["human_ce"]["mean"])
    bb2_5, bb2_2 = _f3(m5["ens_mlp_bb2_100"]["human_ce"]["mean"]), _f3(m2["ens_mlp_bb2_100"]["human_ce"]["mean"])
    vae_5, vae_2 = _f3(m5["ens_mlp_vae_in1k_elbo"]["human_ce"]["mean"]), _f3(m2["ens_mlp_vae_in1k_elbo"]["human_ce"]["mean"])
    dae_5, dae_2 = _f3(m5["ens_mlp_dae_in1k_m25"]["human_ce"]["mean"]), _f3(m2["ens_mlp_dae_in1k_m25"]["human_ce"]["mean"])
    zhc_5, zhc_2 = _f3(m5["zh_mlp_c1_rcg_fused"]["human_ce"]["mean"]), _f3(m2["zh_mlp_c1_rcg_fused"]["human_ce"]["mean"])
    zhr_5, zhr_2 = _f3(m5["zh_mlp_c1_rand_fused"]["human_ce"]["mean"]), _f3(m2["zh_mlp_c1_rand_fused"]["human_ce"]["mean"])

    lines = [
        "% Auto-generated by scripts/generate_r22_tables.py from r22_c10_*_complete.json",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{CIFAR-10H categorization on 8,000 test photographs across identical splits (mean $\pm$ SEM; $N{=}5$ seeds/regime; 2,000-photo validation split). "
            f"Human entropy floor $= {c11_meta['human_entropy_floor_nats']:.3f}$ nats; split-half ceilings: entropy ${c11_meta['split_half_entropy_sb']:.2f}$, $z$-RT ${rt_meta['zrt_split_half_sb']:.2f}$. "
            f"Additional 2-weight fusions (500/2,000 CE): class-conditional $k$-NN density ${knn_5}/{knn_2}$, matched ImageNet 9M denoiser ${bb2_5}/{bb2_2}$, non-denoising VAE ${vae_5}/{vae_2}$, dropout DAE ${dae_5}/{dae_2}$; "
            f"zero-human CE twin: ImageNet 63M ${zhc_5}/{zhc_2}$ vs.\\ Random ${zhr_5}/{zhr_2}$. All standalone controls and 6 Holm families appear in Tables~S1--S4.}}"
        ),
        r"\label{tab:cifar10h}",
        r"\vspace{2pt}",
        r"\renewcommand{\arraystretch}{0.86}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{500 Trials (50/class, $N{=}5$)}} & \multicolumn{4}{c}{\textbf{2,000 Trials (200/class, $N{=}5$)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\textbf{Model / Role} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Unc.\ $\rho$} & \textbf{Conf.\ $\rho$} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Unc.\ $\rho$} & \textbf{Conf.\ $\rho$} \\",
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
    print("Wrote streamlined tab_main_cifar10h.tex (15 rows)")


def build_tab_supp_s1_settings():
    """Fixes G1 (LDA shrink 1/10 at 0.6), G2 (float wd audit), G3 (PCA k {4..48}), G4 (stand-val & GenInit wd)."""
    d5 = _load("results/r22_c10_500_complete.json")
    d2 = _load("results/r22_c10_2000_complete.json")
    h5, h2 = d5["hyper_audit"], d2["hyper_audit"]

    def _cnt(keys, pred):
        return sum(1 for h in (h5, h2) for k in keys for x in h[k] if pred(x))

    # G1-G4 100% FIXED programmatic edge counts!
    sm_wd_e = sum(1 for h in (h5, h2) for v in h["selected_sm_wd"] if abs(float(v) - 1e-4) < 1e-12 or abs(float(v) - 1.0) < 1e-9)
    mlp_wd_e = sum(1 for h in (h5, h2) for v in h["selected_mlp_wd"] if abs(float(v) - 1e-4) < 1e-12 or abs(float(v) - 1.0) < 1e-9)
    lda_lo = sum(1 for h in (h5, h2) for v in h["selected_lda_shrink"] if abs(float(v) - 0.01) < 1e-9)
    lda_hi = sum(1 for h in (h5, h2) for v in h["selected_lda_shrink"] if abs(float(v) - 0.6) < 1e-9)
    pca_lo = sum(1 for h in (h5, h2) for v in h["selected_pca_k"] if int(v) == 4)
    pca_hi = sum(1 for h in (h5, h2) for v in h["selected_pca_k"] if int(v) == 48)

    ddae_wd = _cnt(("ddae_wide_rcg_cfg", "ddae_wide_bb2_cfg"), lambda x: abs(float(x["wd"]) - 1e-3) < 1e-12 or abs(float(x["wd"]) - 0.3) < 1e-9)
    ddae_k16 = _cnt(("ddae_wide_rcg_cfg", "ddae_wide_bb2_cfg"), lambda x: int(x["pca_k"]) == 16)
    ddae_k128 = _cnt(("ddae_wide_rcg_cfg", "ddae_wide_bb2_cfg"), lambda x: int(x["pca_k"]) == 128)
    ddae_p8 = _cnt(("ddae_wide_rcg_cfg", "ddae_wide_bb2_cfg"), lambda x: int(x["pass"]) == 8)
    ddae_p64 = _cnt(("ddae_wide_rcg_cfg", "ddae_wide_bb2_cfg"), lambda x: int(x["pass"]) == 64)

    lora_wd = _cnt(("lorace_wide_rcg_cfg", "lorace_wide_bb2_cfg"), lambda x: abs(float(x["wd"]) - 1e-4) < 1e-12 or abs(float(x["wd"]) - 0.3) < 1e-9)
    lora_lr = _cnt(("lorace_wide_rcg_cfg", "lorace_wide_bb2_cfg"), lambda x: abs(float(x["lr"]) - 1e-3) < 1e-9)
    lora_p64 = _cnt(("lorace_wide_rcg_cfg", "lorace_wide_bb2_cfg"), lambda x: int(x["pass"]) == 64)

    def _c1_edges(key: str) -> str:
        lr_lo = _cnt((key,), lambda x: abs(float(x["lr"]) - 3e-4) < 1e-9)
        lr_hi = _cnt((key,), lambda x: abs(float(x["lr"]) - 1e-3) < 1e-9)
        wd_lo = _cnt((key,), lambda x: abs(float(x["wd"]) - 1e-5) < 1e-12)
        wd_hi = _cnt((key,), lambda x: abs(float(x["wd"]) - 1e-2) < 1e-12)
        p_lo = _cnt((key,), lambda x: int(x["pass"]) == 8)
        p_hi = _cnt((key,), lambda x: int(x["pass"]) == 64)
        return f"lr $3{{\\times}}10^{{-4}}/10^{{-3}}$={lr_lo}/{lr_hi}, wd $10^{{-5}}/10^{{-2}}$={wd_lo}/{wd_hi}, pass 8/64={p_lo}/{p_hi}"

    gi_lr_lo = _cnt(("c1_geninit_rcg_cfg",), lambda x: abs(float(x["lr"]) - 1e-4) < 1e-9)
    gi_lr_hi = _cnt(("c1_geninit_rcg_cfg",), lambda x: abs(float(x["lr"]) - 3e-4) < 1e-9)
    gi_wd_lo = _cnt(("c1_geninit_rcg_cfg",), lambda x: abs(float(x["wd"]) - 1e-5) < 1e-12)
    gi_wd_hi = _cnt(("c1_geninit_rcg_cfg",), lambda x: abs(float(x["wd"]) - 1e-2) < 1e-12)
    gi_p32 = _cnt(("c1_geninit_rcg_cfg",), lambda x: int(x["pass"]) == 32)
    ft_100 = sum(1 for h in (h5, h2) for x in h["selected_fuse_t"] if x["rcg_hum"] == 100)
    ft_zh = sum(1 for h in (h5, h2) for x in h["selected_fuse_t"] if x["rcg_zero_human"] == 100)

    # 500-trial corner disclosure for C1-Diff-CIFAR-45k stand-val
    c45_500_c = sum(
        1 for x in h5["c1_cif45k_stand_cfg"]
        if abs(float(x["lr"]) - 3e-4) < 1e-9 and abs(float(x["wd"]) - 1e-2) < 1e-12 and int(x["pass"]) == 64
    )

    lines = [
        "% Auto-generated by scripts/generate_r22_tables.py from r22_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        (
            r"\caption{Model implementations, plain-English role-name key, five matched 9M priors, 4-backbone CE per-class twin controls (C1), widened discriminative controls, and programmatic grid-edge counts for all audited dimensions listed below ($N{=}5$ seeds/regime; total 10 or 20 runs). "
            f"Baselines: Softmax/MLP $\\text{{wd}}$ (grid $\\{{10^{{-4}},\\dots,1.0\\}}$) {sm_wd_e}/10, {mlp_wd_e}/10; LDA shrink (grid $\\{{.01,.02,.05,.1,.2,.3,.4,.6\\}}$) low/high={lda_lo}/{lda_hi} (1/10 at top $.6$); PCA $k$ (grid $\\{{4,8,16,32,48\\}}$) low/high={pca_lo}/{pca_hi}. "
            f"DDAE-wide (20 runs): $\\text{{wd}}$ {ddae_wd}/20, $k{{=}}16/128$={ddae_k16}/{ddae_k128}, pass $8/64$={ddae_p8}/{ddae_p64}. "
            f"LoRA+CE-wide (20 runs): $\\text{{wd}}$ {lora_wd}/20, top $\\text{{lr}}{{=}}10^{{-3}}$ {lora_lr}/20, pass $64$={lora_p64}/20. "
            f"C1 uses a 2-point $\\text{{lr}} \\in \\{{3{{\\times}}10^{{-4}}, 10^{{-3}}\\}}$, so all 10 runs lie on an lr endpoint: "
            f"C1-RCG stand ({_c1_edges('c1_rcg_stand_cfg')}); C1-RCG fused ({_c1_edges('c1_rcg_fused_cfg')}); "
            f"C1-BB2 fused ({_c1_edges('c1_bb2_fused_cfg')}); "
            f"C1-Diff-CIF45k stand ({_c1_edges('c1_cif45k_stand_cfg')}; note {c45_500_c}/5 runs at 500 sit at the corner lr=$3{{\\times}}10^{{-4}}$, wd=$10^{{-2}}$, pass=64); "
            f"C1-Diff-CIF45k fused ({_c1_edges('c1_cif45k_fused_cfg')}); "
            f"C1-Random stand ({_c1_edges('c1_rand_stand_cfg')}); C1-Random fused ({_c1_edges('c1_rand_fused_cfg')}); "
            f"C1-GenInit RCG (2-pt lr $10^{{-4}}/3{{\\times}}10^{{-4}}$={gi_lr_lo}/{gi_lr_hi}, wd $10^{{-5}}/10^{{-2}}$={gi_wd_lo}/{gi_wd_hi}, pass 32={gi_p32}/10). "
            f"Val-selected fusion picks $t{{=}}100$ on {ft_100}/10 human-val and {ft_zh}/10 zero-human runs. "
            r"While the zero-human pipeline touches zero human data in selection/fitting, the base generative recipe (rank-8, 64 passes, $t \in [50,900]$) was developed across earlier rounds with CIFAR-10H validation visible.}"
        ),
        r"\label{tab:supp_s1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{6.3cm}>{\raggedright\arraybackslash}p{6.1cm}@{}}",
        r"\toprule",
        r"\textbf{Model Family / Role Key} & \textbf{CIFAR-10H (500 / 2,000 trials; $N{=}5$ each)} & \textbf{Auxiliary Domains (ImageNet / CelebA / 3DShapes / Classic)} \\",
        r"\midrule",
        r"Pretrained Unsupervised Priors (\emph{ImageNet 63M} = RCG; \emph{ImageNet 9M} = BB2; \emph{In-Domain CIFAR 9M} = Diff-CIFAR-45k) & Frozen MoCo-v3 ViT-B (ImageNet-1k, 0 labels) $\to z \in \mathbb{R}^{256}$. Unconditional priors: \textbf{RCG} (Li et al., 2024; 12$\times$1536, 62.7M, In1k-1.28M); five matched $\approx$8--9M priors ($\approx$39k steps, AdamW, EMA $.999$, single seed 20261211, prior $t \in [1, 1000)$): \textbf{BB2} (6$\times$768 diffusion, 50k In1k), \textbf{Diff-CIFAR-45k} (diffusion, 45k CIFAR-10 embeddings disjoint from 5k pool and 10k test; near-duplicates not purged per Barz \& Denzler, 2020), \textbf{DAE-In1k} \& \textbf{DAE-CIFAR-45k} (25\% feature dropout, $t{=}0$, 6 masks $0$--$75\%$), \textbf{VAE-In1k} (8.0M, latent 128, $\beta_{\text{KL}}{=}10^{-3}$, 0 noise). Per-class rank-8 LoRA (adapter $t \in [50,900]$, 16 train draws, online pass-1, fp32 eval, 0 CE), 64 shared eval draws. & Same 12-block + rank-8 LoRA ($k{=}1$, $\alpha_\varnothing{=}0.5$, online $B{=}1$, 64 passes on 6-pair; 7-checkpoint curve uses 16 draws across $t \in \{100,400,700\}$; unlabeled soft EM $\tau_{\text{em}}{=}0.05$ random, $0.25$ pretrained). Classic binary uses 3-block width-128 backbone. \\",
        r"4-Backbone CE Per-Class Twin (\emph{CE Twin} = C1; \emph{C1-GenInit}) & \textbf{C1}: identical 10 per-class rank-8 LoRA + FiLM architecture and $-\text{MSE}(t{=}100)$ scoring rule, trained with CE across the 10 scores ($\text{lr} \in \{3{\times}10^{-4}, 10^{-3}\}$, $\text{wd} \in \{10^{-5},\dots,10^{-2}\}$, passes $\{8,16,32,64\}$, 2 noise draws/step, minibatch pass-1, bf16 scoring). Evaluated on four frozen backbones: ImageNet 63M (RCG), ImageNet 9M (BB2), In-Domain CIFAR 9M (Diff-CIFAR-45k), and unpretrained Random (`seed*10+1`), under standalone-val, fused-val, and fixed $\text{lr}{=}3{\times}10^{-4}$ selection. \textbf{C1-GenInit}: initializes C1 from 64-pass generative adapters, fine-tunes with CE (passes $\{4,8,16,32\}$). & Separate CE-Only uses supervised CE on 6-pair and $\tau_{\text{em}}{=}0.20$ pseudo-labels unlabeled. \\",
        r"Shared-Transfer, Classic Density, \& Discriminative Controls & \textbf{Shared-Backbone Probe (DDAE-wide)}: fits 4 (block, $t$) pairs---RCG $\{(1,0),(2,0),(1,20),(12,100)\}$, BB2 $\{(1,0),(2,0),(1,20),(6,100)\}$---PCA $k \in \{16..128\}$ concatenated with $z$, coupled-L2 128-unit MLP ($\text{wd} \in [10^{-3}, 0.3]$). \textbf{Shared-Adapter Classifier (LoRA+CE-wide)}: shared rank-8 LoRA + $z$-skip + early/final block ($\text{wd} \in [10^{-4}, 0.3]$). \textbf{8-Model Discriminative Ensemble (All-8)}: MLP, LDA, DDAE-wide, DDAE Ridge $[z,h]$, LoRA+CE-wide, LoRA+CE $t{=}100$, 2 extra MLP seeds. \textbf{Classic Per-Class Density}: shrunk full-cov QDA ($\lambda \in \{.05..0.8\}$), diagonal Gaussian, class-conditional $k$-NN density ($k \in \{1,3,5,10\}$). & Exact KDE($t$), Per-Class AE, Softmax, MLP, GCM, 1-NN, Prototype, DIVA, Online Gaussian, Cobweb, SUSTAIN, ALCOVE. \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_supp_s1_settings.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote fixed tab_supp_s1_settings.tex")


def build_tab_supp_s2a():
    """Table S2: 100% of Family 1 (16-way) + 100% of Family 2 (26-way, incl. BB2->RCG, QDA/kNN, +RCG vs +C1-Rand)."""
    d5 = _load("results/r22_c10_500_complete.json")
    d2 = _load("results/r22_c10_2000_complete.json")
    f1_5, f1_2 = d5["paired_tests"]["f1_mechanism_16way"], d2["paired_tests"]["f1_mechanism_16way"]
    f2_5, f2_2 = d5["paired_tests"]["f2_complementarity_26way"], d2["paired_tests"]["f2_complementarity_26way"]
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]
    tw5, tw2 = d5["twoway_bootstrap"], d2["twoway_bootstrap"]

    f1_labels = {
        "exact_vw_minus_valt": ("Exact KDE: 8-scale fitted $-$ val-$t$", None),
        "rand_vw_minus_valt": ("Unpretrained Random ($P{=}64$): 8-scale $-$ val-$t$", None),
        "rcg_truerowz_minus_valt": ("ImageNet 63M (RCG): per-image row-z $-$ val-$t$", None),
        "rcg_2sc_eq_minus_valt": ("ImageNet 63M (RCG): 2-scale equal ($100{+}600$) $-$ val-$t$", None),
        "rcg_vw_minus_valt": ("ImageNet 63M (RCG): 8-scale fitted $-$ val-$t$", None),
        "rcg_vw_bias_minus_valt_bias": ("ImageNet 63M (+10 biases): 8-scale $-$ val-$t$", None),
        "bb2_vw_minus_valt": ("ImageNet 9M (BB2): 8-scale fitted $-$ val-$t$", None),
        "diff_cif45k_vw_minus_valt": ("In-Domain CIFAR 9M: 8-scale fitted $-$ val-$t$", None),
        "bb2_vw_minus_dae_in1k_vw": ("Standalone: ImageNet 9M Diff.\\ $-$ DAE-In1k", None),
        "bb2_vw_minus_vae_in1k_elbo": ("Standalone: ImageNet 9M Diff.\\ $-$ VAE-In1k", None),
        "diff_cif45k_vw_minus_dae_cif45k_vw": ("Standalone: CIFAR 9M Diff.\\ $-$ DAE-CIFAR", None),
        "rcg_vw_minus_ddae_wide": ("Standalone: ImageNet 63M (8-scale) $-$ DDAE-wide", None),
        "rcg_vw_minus_lorace_wide": ("Standalone: ImageNet 63M (8-scale) $-$ LoRA+CE-wide", None),
        "rcg_vw_minus_c1_fused": ("Standalone: ImageNet 63M (8-scale) $-$ CE Twin (C1$_{\\mathrm{fus}}$)", None),
        "bb2_vw_minus_ddae_wide_bb2": ("Standalone: ImageNet 9M (8-scale) $-$ DDAE-wide BB2", None),
        "rcg_vw_minus_lda_mlp": ("Standalone: ImageNet 63M (8-scale) $-$ (LDA + MLP)", None),
    }
    c1r_raw5 = f2_5["mlp_c1_rand_fused_minus_mlp"]["p"]
    c1r_raw2 = f2_2["mlp_c1_rand_fused_minus_mlp"]["p"]
    f2_labels = {
        "mlp_rcg_valt_minus_mlp": ("(MLP + Gen.\\ Denoiser val-$t$) $-$ MLP", "mlp_rcg_valt_minus_mlp"),
        "mlp_rcg_valt_minus_all8_discrim": ("(MLP + Gen.\\ Denoiser val-$t$) $-$ 8-Model Discrim.", "mlp_rcg_valt_minus_all8"),
        "lda_mlp_rcg100_minus_all8_discrim": ("(LDA + MLP + Gen.\\ Denoiser) $-$ 8-Model Discrim.", None),
        "mlp_rcg_valt_minus_mlp_ddae_wide": ("(MLP + Gen.\\ Denoiser val-$t$) $-$ (MLP + DDAE-wide)", None),
        "mlp_rcg_valt_minus_mlp_lorace_wide": ("(MLP + Gen.\\ Denoiser val-$t$) $-$ (MLP + LoRA+CE-wide)", None),
        "mlp_rcg_valt_minus_mlp_qda": ("(MLP + Gen.\\ Denoiser val-$t$) $-$ (MLP + Shrunk QDA)", None),
        "mlp_rcg_valt_minus_mlp_knn_dens": ("(MLP + Gen.\\ Denoiser val-$t$) $-$ (MLP + $k$-NN Density)", None),
        "mlp_c1_rand_fused_minus_mlp": (f"(MLP + CE Twin Random) $-$ MLP (raw $p{{=}}{c1r_raw5:.3f}/{c1r_raw2:.3f}$)", None),
        "mlp_c1_cif45k_fused_minus_mlp": ("(MLP + CE Twin CIFAR 9M) $-$ MLP", None),
        "mlp_c1_cif45k_fused_minus_c1_rand_fused": ("Step 1: CE Twin CIFAR 9M $-$ CE Twin Random", "mlp_c1_cif45k_fused_minus_c1_rand"),
        "mlp_c1_bb2_fused_minus_c1_cif45k_fused": ("Step 2: CE Twin ImageNet 9M $-$ CE Twin CIFAR 9M", "mlp_c1_bb2_fused_minus_c1_cif45k"),
        "mlp_c1_rcg_fused_minus_c1_bb2_fused": ("Step 3: CE Twin ImageNet 63M $-$ CE Twin ImageNet 9M", "mlp_c1_rcg_fused_minus_c1_bb2"),
        "mlp_c1_rcg_fused_minus_mlp": ("(MLP + CE Twin ImageNet 63M) $-$ MLP", None),
        "mlp_c1_rcg_fused_minus_c1_rand_fused": ("(MLP + CE Twin ImageNet 63M) $-$ (MLP + CE Twin Random)", "mlp_c1_rcg_fused_minus_c1_rand"),
        "mlp_c1_bb2_fused_minus_c1_rand_fused": ("(MLP + CE Twin ImageNet 9M) $-$ (MLP + CE Twin Random)", None),
        "mlp_c1_rcg_lr3e4_minus_mlp": ("(MLP + CE Twin ImageNet 63M, lr $3{\\times}10^{-4}$) $-$ MLP", None),
        "mlp_rcg_valt_minus_c1_rcg_fused": ("(MLP + Gen.\\ Denoiser val-$t$) $-$ (MLP + CE Twin 63M)", "mlp_rcg_valt_minus_c1_fused"),
        "mlp_rcg_valt_minus_c1_geninit": ("(MLP + Gen.\\ Denoiser val-$t$) $-$ (MLP + C1-GenInit)", None),
        "mlp_bb2_100_minus_c1_bb2_fused": ("(MLP + Gen.\\ Denoiser 9M) $-$ (MLP + CE Twin 9M)", None),
        "ens3_c1s_rcg_minus_c1s": ("3-wt (MLP + C1$_{\\mathrm{std}}$ + Gen.) $-$ (MLP + C1$_{\\mathrm{std}}$)", "ens3_c1s_rcg_minus_c1s"),
        "ens3_c1s_rcg_minus_c1s_lda": ("3-wt atop C1$_{\\mathrm{std}}$: +Gen.\\ $-$ +LDA", None),
        "ens3_c1s_rcg_minus_c1s_ddae": ("3-wt atop C1$_{\\mathrm{std}}$: +Gen.\\ $-$ +DDAE-wide", None),
        "ens3_c1f_rcg_minus_c1f": ("3-wt (MLP + CE Twin + Gen.) $-$ (MLP + CE Twin)", "ens3_c1f_rcg_minus_c1f"),
        "ens3_c1f_rcg_minus_c1f_lda": ("3-wt atop CE Twin: +Gen.\\ $-$ +LDA", None),
        "ens3_c1f_rcg_minus_c1f_c1rand": ("3-wt atop CE Twin: +Gen.\\ $-$ +CE Twin Random", None),
        "ens3_c1f_c1rand_minus_c1f": ("3-wt atop CE Twin: +CE Twin Random $-$ base (null ctrl)", None),
    }
    assert set(f1_labels.keys()) == set(f1_5.keys())
    assert set(f2_labels.keys()) == set(f2_5.keys())

    lines = [
        "% Auto-generated by scripts/generate_r22_tables.py from r22_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\caption{Complete (100\% printed) $N{=}5$ two-sided paired $t$-tests ($\text{df}{=}4$, adapter-seed/subsample stability over fixed prior/items) with within-family Holm--Bonferroni correction for Family~1 (16-way) and Family~2 (26-way, incl.\ classic per-class density controls, all 3 adjacent 4-backbone steps, and 3-weight contrasts). Boot column reports item-level bootstrap $z$ / two-way (seed$\times$item) ratio $\Delta/\text{SE}_{\text{2w}}$ ($B{=}2{,}000$; two-way ratios over $S{=}5$ seeds are joint SE estimates to be read against $t(4)$, not normal $z$). Across all 6 families (sizes 8--26; 105 tests/regime = 210 total; consolidated from 288 tests across 8 families in earlier exploratory rounds), all tests are exploratory.}",
        r"\label{tab:supp_s2a}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Family 1: Standalone Mechanism \& Gen.\ vs.\ Discrim.\ (16/16)} & \textbf{500 $\Delta$CE [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot / 2w} & \textbf{2,000 $\Delta$CE [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot / 2w} \\",
        r"\midrule",
    ]
    for k, (lbl, bk) in f1_labels.items():
        v5, v2 = f1_5[k], f1_2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {_fp(v5['p_holm'], True)} & {_bstr(b5.get(bk) if bk else None, tw5.get(bk) if bk else None)} & "
            f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {_fp(v2['p_holm'], True)} & {_bstr(b2.get(bk) if bk else None, tw2.get(bk) if bk else None)} \\\\"
        )
    lines += [
        r"\midrule",
        r"\textbf{Family 2: Complementarity, 4-Backbone Ablation, \& 3-Weight Audit (26/26)} & \textbf{500 $\Delta$CE [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot / 2w} & \textbf{2,000 $\Delta$CE [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot / 2w} \\",
        r"\midrule",
    ]
    for k, (lbl, bk) in f2_labels.items():
        v5, v2 = f2_5[k], f2_2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {_fp(v5['p_holm'], True)} & {_bstr(b5.get(bk) if bk else None, tw5.get(bk) if bk else None)} & "
            f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {_fp(v2['p_holm'], True)} & {_bstr(b2.get(bk) if bk else None, tw2.get(bk) if bk else None)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2a_mech_and_ens.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2a_mech_and_ens.tex (16 + 26)")


def build_tab_supp_s2b():
    """Table S3: 100% of Family 3 (16-way) + 100% of Family 4 (17-way, incl. ZH staircase steps)."""
    d5 = _load("results/r22_c10_500_complete.json")
    d2 = _load("results/r22_c10_2000_complete.json")
    f3_5, f3_2 = d5["paired_tests"]["f3_attribution_16way"], d2["paired_tests"]["f3_attribution_16way"]
    f4_5, f4_2 = d5["paired_tests"]["f4_zerohuman_and_tradeoff_17way"], d2["paired_tests"]["f4_zerohuman_and_tradeoff_17way"]
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]
    tw5, tw2 = d5["twoway_bootstrap"], d2["twoway_bootstrap"]

    f3_labels = {
        "mlp_bb2_100_minus_mlp": "(MLP + ImageNet 9M $t{=}100$, 2-wt) $-$ MLP",
        "mlp_dae_in1k_m25_minus_mlp": "(MLP + DAE-In1k $m_{25}$, 2-wt) $-$ MLP",
        "mlp_vae_in1k_elbo_minus_mlp": "(MLP + VAE-In1k ELBO, 2-wt) $-$ MLP",
        "mlp_diff_cif45k_100_minus_mlp": "(MLP + In-Domain CIFAR 9M $t{=}100$, 2-wt) $-$ MLP",
        "mlp_dae_cif45k_m25_minus_mlp": "(MLP + DAE-CIFAR 9M $m_{25}$, 2-wt) $-$ MLP",
        "mlp_bb2_100_minus_dae_in1k_m25": "Objective (2-wt): ImageNet 9M Diff.\\ $-$ DAE-In1k $m_{25}$",
        "mlp_bb2_100_minus_dae_in1k_best": "Objective (2-wt): ImageNet 9M Diff.\\ $-$ DAE-In1k val-mask",
        "mlp_bb2_100_minus_vae_in1k_elbo": "Objective (2-wt): ImageNet 9M Diff.\\ $-$ VAE-In1k ELBO",
        "mlp_bb2_100_minus_diff_cif45k_100": "Domain (2-wt, fixed $t{=}100$): ImageNet 9M $-$ CIFAR 9M",
        "mlp_bb2_all8_minus_diff_cif45k_all8": "Domain (8-scale): ImageNet 9M all-8 $-$ CIFAR 9M all-8",
        "mlp_bb2_all8_minus_dae_in1k_all6": "Multi-channel: ImageNet 9M all-8 $-$ DAE-In1k all-6",
        "mlp_rcg100_minus_bb2_100": "Scale: ImageNet 63M $-$ ImageNet 9M",
        "mlp_rcg100_minus_rcg600": "Scale specificity: ImageNet 63M $t{=}100$ $-$ $t{=}600$",
        "mlp_rand100_minus_mlp": "(MLP + Random $t{=}100$) $-$ MLP (neg.\\ ctrl)",
        "mlp_exact8_minus_mlp": "(MLP + Exact KDE 8-scale) $-$ MLP (neg.\\ ctrl)",
        "mlp_ae_minus_mlp": "(MLP + Per-Class AE) $-$ MLP (neg.\\ ctrl)",
    }
    f4_labels = {
        "zh_mlp_rcg_valt_minus_zh_mlp": ("Zero-Human (wd $10^{-4}$): +Gen.\\ Denoiser val-$t$ $-$ MLP", "zh_mlp_rcg_valt_minus_zh_mlp"),
        "zh_mlp_rcg_valt_minus_zh_c1_fused": ("Zero-Human: +Gen.\\ Denoiser $-$ +CE Twin 63M", None),
        "zh_mlp_c1_fused_minus_zh_c1_rand": ("Zero-Human: +CE Twin 63M $-$ +CE Twin Random", None),
        "zh_mlp_c1_cif45k_minus_zh_mlp": ("Zero-Human: +CE Twin CIFAR 9M $-$ MLP", None),
        "zh_mlp_c1_cif45k_minus_zh_c1_rand": ("Zero-Human Step 1: +CE Twin CIFAR 9M $-$ +CE Twin Random", None),
        "zh_mlp_c1_rcg_minus_zh_c1_cif45k": ("Zero-Human Step 2: +CE Twin 63M $-$ +CE Twin CIFAR 9M", None),
        "zh_mlp_rcg_valt_minus_zh_lorace_wide": ("Zero-Human: +Gen.\\ Denoiser $-$ +LoRA+CE-wide", None),
        "zh_mlp_rcg_valt_minus_zh_ddae_wide": ("Zero-Human: +Gen.\\ Denoiser $-$ +DDAE-wide", None),
        "mlp_rcg100_unc_minus_mlp": ("Human Uncertainty $\\rho$: (MLP + Gen.) $-$ MLP", None),
        "zh_mlp_rcg_valt_unc_minus_zh_mlp": ("Zero-Human Uncertainty $\\rho$: +Gen.\\ $-$ MLP", None),
        "mlp_rcg100_rt_minus_mlp": ("Difficulty-Ctrl RT $\\rho$: (MLP + Gen.) $-$ MLP", None),
        "zh_mlp_rcg_valt_rt_minus_zh_mlp": ("Zero-Human Diff.-Ctrl RT $\\rho$: +Gen.\\ $-$ MLP", None),
        "nonmodal_ctrl_rcg100_vs_zero": ("Non-Modal-Only CE $\\Delta$ (holding $p_{\\text{true}}$ fixed)", None),
        "pw_mlp_rcg100_minus_mlp": ("Fused Proto-Wrong Acc.: (MLP + Gen.) $-$ MLP", None),
        "pw_mlp_rcg100_minus_all8": ("Fused Proto-Wrong Acc.: (MLP + Gen.) $-$ 8-Model Discrim.", None),
        "pr_mlp_rcg100_minus_mlp": ("Fused Proto-Right Acc.: (MLP + Gen.) $-$ MLP", None),
        "rt_resid_only100_minus_only600": ("Resid.\\ $z$-RT: Only-$t{=}100$ $-$ Only-$t{=}600$", None),
    }
    assert set(f3_labels.keys()) == set(f3_5.keys())
    assert set(f4_labels.keys()) == set(f4_5.keys())

    lines = [
        "% Auto-generated by scripts/generate_r22_tables.py from r22_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\caption{Complete (100\% printed) $N{=}5$ Holm--Bonferroni audits for Family~3 (16-way disjoint 2$\times$2 + VAE attribution \& negative controls) and Family~4 (17-way zero-human pipeline, uncertainty/RT alignment, non-modal mass, and fused Prototype trade-off).}",
        r"\label{tab:supp_s2b}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Family 3: Disjoint 2$\times$2 + VAE Attribution (16/16)} & \textbf{500 $\Delta$CE [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot / 2w} & \textbf{2,000 $\Delta$CE [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot / 2w} \\",
        r"\midrule",
    ]
    for k, lbl in f3_labels.items():
        v5, v2 = f3_5[k], f3_2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {_fp(v5['p_holm'], True)} & --- & "
            f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {_fp(v2['p_holm'], True)} & --- \\\\"
        )
    lines += [
        r"\midrule",
        r"\textbf{Family 4: Zero-Human Pipeline, Alignment, \& Trade-Off (17/17)} & \textbf{500 $\Delta$ [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot / 2w} & \textbf{2,000 $\Delta$ [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot / 2w} \\",
        r"\midrule",
    ]
    for k, (lbl, bk) in f4_labels.items():
        v5, v2 = f4_5[k], f4_2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.4f}$ [${v5['ci_lo']:+.4f}, {v5['ci_hi']:+.4f}$] & {_fp(v5['p_holm'], True)} & {_bstr(b5.get(bk) if bk else None, tw5.get(bk) if bk else None)} & "
            f"${v2['diff']:+.4f}$ [${v2['ci_lo']:+.4f}, {v2['ci_hi']:+.4f}$] & {_fp(v2['p_holm'], True)} & {_bstr(b2.get(bk) if bk else None, tw2.get(bk) if bk else None)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2b_attribution_and_human.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2b_attribution_and_human.tex (16 + 17)")


def build_tab_supp_s2c():
    """Table S4: 100% of Family 5 (22-way Post-Hoc RT Atypicality, Robustness & Margins) + Family 6 (8-way JSD)."""
    d5 = _load("results/r22_c10_500_complete.json")
    d2 = _load("results/r22_c10_2000_complete.json")
    f5_5, f5_2 = d5["paired_tests"]["f5_atypicality_and_margins_22way"], d2["paired_tests"]["f5_atypicality_and_margins_22way"]
    f6_5, f6_2 = d5["paired_tests"]["f6_jsd_specificity_8way"], d2["paired_tests"]["f6_jsd_specificity_8way"]
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]
    tw5, tw2 = d5["twoway_bootstrap"], d2["twoway_bootstrap"]
    a5, a2 = d5["atypicality"], d2["atypicality"]
    dc5, dc2 = d5["decomposition"], d2["decomposition"]

    f5_labels = {
        "eq_uncond_cif45k_vs_zero_zrt": ("Equal-footing: Frozen uncond.\\ CIFAR 9M Diff.\\ vs.\\ 0", "eq_uncond_cif45k_atyp"),
        "eq_uncond_cif45k_hum_vs_zero_zrt": ("Robustness (+human unc.\\ \\& $p_{\\text{true}}$): Uncond.\\ CIFAR 9M", "eq_uncond_cif45k_hum"),
        "eq_uncond_cif45k_low_vs_zero_zrt": ("Robustness (+5 low-level image stats): Uncond.\\ CIFAR 9M", None),
        "eq_uncond_cif45k_given_same45k_vs_zero_zrt": ("Same-45k specificity (+1-NN/10-NN/Gauss.\\ 45k): Uncond.\\ CIFAR 9M", "eq_uncond_cif45k_given_same45k"),
        "eq_nn10_45k_given_uncond_cif45k_vs_zero_zrt": ("Reverse partial: 10-NN (45k) given Uncond.\\ CIFAR 9M", None),
        "eq_diff_cif45k_vs_zero_zrt": ("Equal-footing: Adapted CIFAR 9M Diff.\\ ($-\\max_c s$) vs.\\ 0", "eq_diff_cif45k_atyp"),
        "eq_nn1_cif5k_vs_zero_zrt": ("Equal-footing: 1-NN $L_2$ to 5k CIFAR pool vs.\\ 0", "eq_nn1_cif5k_atyp"),
        "eq_gauss_uncond_5k_vs_zero_zrt": ("Equal-footing: Class-agnostic Gaussian (5k pool) vs.\\ 0", "eq_gauss_uncond_5k_atyp"),
        "eq_rcg100_vs_zero_zrt": ("Equal-footing: ImageNet 63M Diff.\\ ($-\\max_c s$) vs.\\ 0", "eq_rcg100_atyp"),
        "eq_bb2_vs_zero_zrt": ("Equal-footing: ImageNet 9M Diff.\\ ($-\\max_c s$) vs.\\ 0", None),
        "eq_vae_vs_zero_zrt": ("Equal-footing: VAE-In1k ($-\\max_c$ ELBO) vs.\\ 0", "eq_vae_elbo_atyp"),
        "eq_gcm_vs_zero_zrt": ("Equal-footing: GCM ($-\\max_c$ sim) vs.\\ 0", "eq_gcm_atyp"),
        "eq_ae_vs_zero_zrt": ("Equal-footing: Per-Class AE ($-\\max_c s$) vs.\\ 0", None),
        "eq_diff_cif45k_minus_rcg100_zrt": ("Equal-footing: Adapted CIFAR 9M $-$ ImageNet 63M", "eq_diff_cif45k_minus_rcg100"),
        "eq_rcg100_given_nn1_vs_zero_zrt": ("Equal-footing + 1-NN 5k: ImageNet 63M vs.\\ 0", None),
        "eq_rcg100_given_cif45k_vs_zero_zrt": ("Equal-footing + CIFAR 9M: ImageNet 63M vs.\\ 0", None),
        "eq_rcg100_minus_gcm_zrt": ("Equal-footing: ImageNet 63M $-$ GCM", None),
        "eq_rcg100_marg_minus_c1_fused_zrt": ("Relative margin ($\\mathrm{cov}_{\\mathrm{eq}}$): Gen.\\ Denoiser $-$ CE Twin (n.s.)", None),
        "eq_rcg100_marg_minus_lorace_w_zrt": ("Relative margin ($\\mathrm{cov}_{\\mathrm{eq}}$): Gen.\\ Denoiser $-$ LoRA+CE-wide", None),
        "eq_c1_fused_marg_minus_lorace_w_zrt": ("Relative margin ($\\mathrm{cov}_{\\mathrm{eq}}$): CE Twin $-$ LoRA+CE-wide", None),
        "base_rcg100_marg_minus_mlp2_zrt": ("Base cov.\\ margin: Gen.\\ Denoiser $-$ 2nd MLP seed", None),
        "base_c1_fused_marg_minus_mlp2_zrt": ("Base cov.\\ margin: CE Twin $-$ 2nd MLP seed", None),
    }
    f6_labels = {
        "jsd_ent_rcg100_vs_zero": ("JSD(MLP, Gen.\\ Denoiser $t{=}100$) $\\to$ Human Entropy", "jsd_rcg100_ent"),
        "jsd_rt_rcg100_vs_zero": ("JSD(MLP, Gen.\\ Denoiser $t{=}100$) $\\to$ Human $z$-RT", None),
        "jsd_ent_rcg100_minus_mlp2": ("JSD Entropy: Gen.\\ Denoiser $-$ 2nd MLP seed (n.s.)", "jsd_rcg100_minus_mlp2_ent"),
        "jsd_rt_rcg100_minus_mlp2": ("JSD $z$-RT: Gen.\\ Denoiser $-$ 2nd MLP seed (n.s.)", None),
        "jsd_ent_rcg100_minus_c1_fused": ("JSD Entropy: Gen.\\ Denoiser $-$ CE Twin (n.s.)", None),
        "jsd_rt_rcg100_minus_c1_fused": ("JSD $z$-RT: Gen.\\ Denoiser $-$ CE Twin (n.s.)", None),
        "jsd_ent_rcg100_minus_lda": ("JSD Entropy: Gen.\\ Denoiser $-$ LDA", None),
        "jsd_ent_rcg8_vs_zero": ("JSD(MLP, Gen.\\ Denoiser 8-scale) $\\to$ Human Entropy (null)", None),
    }
    assert set(f5_labels.keys()) == set(f5_5.keys())
    assert set(f6_labels.keys()) == set(f6_5.keys())

    def _a(k): return f"${a5[k]['zrt_rho']['mean']:+.3f}/{a2[k]['zrt_rho']['mean']:+.3f}$"
    def _ae(k): return f"${a5[k]['ent_rho']['mean']:+.3f}/{a2[k]['ent_rho']['mean']:+.3f}$"
    def _dc(dk, fld): return f"${dc5[dk][fld]['mean']:+.3f}/{dc2[dk][fld]['mean']:+.3f}$"
    def _sr(dk): return f"${dc5[dk]['sd_level_over_sd_rel']['mean']:.1f}\\times/{dc2[dk]['sd_level_over_sd_rel']['mean']:.1f}\\times$"

    lines = [
        "% Auto-generated by scripts/generate_r22_tables.py from r22_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.3pt}",
        (
            r"\caption{Post-hoc exploratory $N{=}5$ Holm--Bonferroni audits for Family~5 (22-way equal-footing atypicality $-\max_c s$, robustness checks, and relative margins on held-out human $z$-RT; positive $\rho$ = atypical items slower) and Family~6 (8-way JSD disagreement specificity). "
            r"Equal-footing covariates ($\mathrm{cov}_{\mathrm{eq}}$): $\|z\|_2$, MLP1+MLP2 margins/entropies, LDA/Softmax entropies, MLP1 correctness, and class. "
            f"Additional $\\mathrm{{cov}}_{{\\mathrm{{eq}}}}$ $z$-RT $\\rho$ (500/2,000): CE Twin CIFAR 9M {_a('eq_c1_cif45k_atyp')}, Same-45k 1-NN {_a('eq_nn1_cif45k_atyp')} / 10-NN {_a('eq_nn10_cif45k_atyp')} / Gaussian {_a('eq_gauss_uncond_45k_atyp')}, Per-class Gaussian 5k {_a('eq_gauss_perclass_5k_atyp')}, Exact KDE $t{{=}}400$ {_a('eq_exact400_atyp')} / $t{{=}}100$ {_a('eq_exact100_atyp')}, CE Twin 63M {_a('eq_c1_fused_atyp')}, Frozen uncond.\\ ImageNet 63M {_a('eq_uncond_rcg_atyp')} (strict {_a('strict_uncond_rcg_atyp')}), 1-NN ImageNet-50k {_a('eq_nn1_in1k50k_atyp')}, ImageNet 63M given own frozen prior {_a('eq_rcg100_given_uncond_rcg')}, Random generative adapters {_a('eq_rand100_atyp')} vs.\\ Random CE twin {_a('eq_c1_rand_atyp')}. "
            f"Human entropy partial $\\rho$ ($\\mathrm{{cov}}_{{\\mathrm{{eq}}}}$): Uncond.\\ CIFAR 9M {_ae('eq_uncond_cif45k_atyp')}, 1-NN 5k {_ae('eq_nn1_cif5k_atyp')}. "
            f"Level/relative decomposition ($\\mathrm{{cov}}_{{\\mathrm{{strict}}}}$; level $-\\mathrm{{mean}}_c s$ alone / level given own margin+spread / SD ratio $\\mathrm{{sd}}(\\mathrm{{lvl}})/\\mathrm{{sd}}(\\mathrm{{rel}})$): "
            f"ImageNet 63M {_dc('rcg100','level_strict')} / {_dc('rcg100','level_given_own_rel_strict')} ({_sr('rcg100')}); "
            f"CE Twin 63M {_dc('c1_fused','level_strict')} / {_dc('c1_fused','level_given_own_rel_strict')} ({_sr('c1_fused')}); "
            f"CE Twin CIFAR 9M {_dc('c1_cif45k','level_strict')} / {_dc('c1_cif45k','level_given_own_rel_strict')} (raw $-\\max$ {_dc('c1_cif45k','max_strict')}; {_sr('c1_cif45k')}); "
            f"Adapted CIFAR 9M {_dc('diff_cif45k','level_strict')} / {_dc('diff_cif45k','level_given_own_rel_strict')} ({_sr('diff_cif45k')}).}}"
        ),
        r"\label{tab:supp_s2c}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Family 5: Post-Hoc RT Atypicality, Robustness, \& Margins (22/22)} & \textbf{500 Effect [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot / 2w} & \textbf{2,000 Effect [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot / 2w} \\",
        r"\midrule",
    ]
    for k, (lbl, bk) in f5_labels.items():
        v5, v2 = f5_5[k], f5_2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.4f}$ [${v5['ci_lo']:+.4f}, {v5['ci_hi']:+.4f}$] & {_fp(v5['p_holm'], True)} & {_bstr(b5.get(bk) if bk else None, tw5.get(bk) if bk else None)} & "
            f"${v2['diff']:+.4f}$ [${v2['ci_lo']:+.4f}, {v2['ci_hi']:+.4f}$] & {_fp(v2['p_holm'], True)} & {_bstr(b2.get(bk) if bk else None, tw2.get(bk) if bk else None)} \\\\"
        )
    lines += [
        r"\midrule",
        r"\textbf{Family 6: Honest JSD Disagreement Specificity (8/8)} & \textbf{500 Effect [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot / 2w} & \textbf{2,000 Effect [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot / 2w} \\",
        r"\midrule",
    ]
    for k, (lbl, bk) in f6_labels.items():
        v5, v2 = f6_5[k], f6_2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.4f}$ [${v5['ci_lo']:+.4f}, {v5['ci_hi']:+.4f}$] & {_fp(v5['p_holm'], True)} & {_bstr(b5.get(bk) if bk else None, tw5.get(bk) if bk else None)} & "
            f"${v2['diff']:+.4f}$ [${v2['ci_lo']:+.4f}, {v2['ci_hi']:+.4f}$] & {_fp(v2['p_holm'], True)} & {_bstr(b2.get(bk) if bk else None, tw2.get(bk) if bk else None)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2c_baselines_and_selfree.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2c_baselines_and_selfree.tex (22 + 8)")


def main():
    build_tab_main_cifar10h()
    build_tab_main_track2()
    build_tab_supp_s1_settings()
    build_tab_supp_s2a()
    build_tab_supp_s2b()
    build_tab_supp_s2c()
    build_tab_supp_s3_curves_patched()
    build_tab_supp_t2_split()
    build_tab_supp_s6_and_s7()
    build_tab_supp_classic_split()
    print("ALL ROUND 22 TABLES GENERATED.")


if __name__ == "__main__":
    main()
