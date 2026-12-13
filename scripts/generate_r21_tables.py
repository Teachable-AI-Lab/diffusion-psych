"""Generate ALL Round 21 main & supplementary LaTeX tables programmatically from saved JSONs.

Fixes every Round 18 Review A & Review B table item:
  - 4-backbone C1 prior ablation (Random, Diff-CIFAR-45k, BB2, RCG) in Table 1 & Table S2.
  - 100% complete programmatic grid-edge audit across ALL tuned dimensions of ALL models in Table S1
    (never calling lr=3e-4 'interior' on a 2-point {3e-4, 1e-3} grid!).
  - 100% of every row in all 6 non-redundant Holm families (16 + 22 + 16 + 15 + 16 + 8 = 93/regime = 186 total),
    with explicit disclosure of prior 8-family / 288-test exploratory development history and what variance
    source each test (seed df=4 paired t, item bootstrap, two-way seed x item bootstrap) covers.
  - Complete equal-footing post-hoc exploratory RT atypicality table (negative max score = atypicality,
    positive rho = more atypical items slower) + complete level vs. relative decomposition summary in Table S4!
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
    d5 = _load("results/r21_c10_500_complete.json")
    d2 = _load("results/r21_c10_2000_complete.json")
    m5, m2 = d5["models"], d2["models"]
    r13 = _load("results/r13_cifar10h_merged.json")
    c11_meta = _load("results/r11_cifar10h_complete.json")["meta"]
    rt_meta = _load("results/r12_rt_provenance.json")

    rows = [
        # Block 1: Standalone Generative Priors vs. Discriminative & Objective-Swap Controls
        ("Pretrained RCG ($t{=}100$, standalone)", _m5(m5["rcg_p64_t100"]), _m5(m2["rcg_p64_t100"])),
        ("Pretrained RCG (8-scale val-fitted)", _m5(m5["rcg_p64_vw"]), _m5(m2["rcg_p64_vw"])),
        ("Pretrained BB2 (8.95M, Diff.\\ In1k-50k, 8-scale)", _m5(m5["bb2_p64_vw"]), _m5(m2["bb2_p64_vw"])),
        ("Pretrained VAE-In1k (non-denoising ELBO)", _m5(m5["vae_in1k_p64_elbo"]), _m5(m2["vae_in1k_p64_elbo"])),
        ("Shrunk LDA (extended shrink grid)", _m5(m5["lda_val"]), _m5(m2["lda_val"])),
        ("MLP (64-pass, extended val-wd; disc.\\ ref.)", _m5(m5["mlp_p64_val_wd"]), _m5(m2["mlp_p64_val_wd"])),
        ("Discrim.\\ DDAE-wide RCG Probe (4 pairs)", _m5(m5["ddae_wide_rcg_mlp"]), _m5(m2["ddae_wide_rcg_mlp"])),
        ("Discrim.\\ LoRA+CE-wide RCG ($z$-skip)", _m5(m5["lorace_wide_rcg"]), _m5(m2["lorace_wide_rcg"])),
        ("Matched Swap C1 RCG (fused-val CE)", _m5(m5["c1_rcg_fused"]), _m5(m2["c1_rcg_fused"])),
        ("Matched Swap C1 Random (stand-val CE)", _m5(m5["c1_rand_val"]), _m5(m2["c1_rand_val"])),
        ("---", None, None),
        # Block 2: Hybrid Complementarity, 4-Backbone C1 Prior Ablation, & Matched 3-Weight Fusion
        ("Fusion: Shrunk LDA + MLP (2-model ref.)", _m5(m5["ens_lda_mlp"]), _m5(m2["ens_lda_mlp"])),
        ("Fusion: All-8 Discriminative (8 distinct)", _m5(m5["ens_all8_discrim"]), _m5(m2["ens_all8_discrim"])),
        ("Fusion: MLP + DDAE-wide RCG (2-wt)", _m5(m5["ens_mlp_ddae_wide_rcg"]), _m5(m2["ens_mlp_ddae_wide_rcg"])),
        ("Fusion: MLP + LoRA+CE-wide RCG (2-wt)", _m5(m5["ens_mlp_lorace_wide_rcg"]), _m5(m2["ens_mlp_lorace_wide_rcg"])),
        ("Fusion: MLP + C1 Random (fused-val, 2-wt)", _m5(m5["ens_mlp_c1_rand_fused"]), _m5(m2["ens_mlp_c1_rand_fused"])),
        ("Fusion: MLP + C1 Diff-CIFAR-45k (fused-val)", _m5(m5["ens_mlp_c1_cif45k_fused"]), _m5(m2["ens_mlp_c1_cif45k_fused"])),
        ("Fusion: MLP + C1 BB2 (fused-val, 2-wt)", _m5(m5["ens_mlp_c1_bb2_fused"]), _m5(m2["ens_mlp_c1_bb2_fused"])),
        ("Fusion: MLP + C1 RCG (stand-val, 2-wt)", _m5(m5["ens_mlp_c1_rcg_stand"]), _m5(m2["ens_mlp_c1_rcg_stand"])),
        ("\\textbf{Fusion: MLP + C1 RCG (fused-val, 2-wt)}", _m5(m5["ens_mlp_c1_rcg_fused"]), _m5(m2["ens_mlp_c1_rcg_fused"])),
        ("Fusion: MLP + C1-GenInit RCG (2-wt)", _m5(m5["ens_mlp_c1_geninit_rcg"]), _m5(m2["ens_mlp_c1_geninit_rcg"])),
        ("\\textbf{Fusion: MLP + RCG val-$t$ (2-wt; $t{=}100$)}", _m5(m5["ens_mlp_rcg_valt"]), _m5(m2["ens_mlp_rcg_valt"])),
        ("\\textbf{Fusion: MLP + C1$_{\\mathrm{fus}}$ + RCG ($t{=}100$, 3-wt)}", _m5(m5["ens3_c1f_rcg100"]), _m5(m2["ens3_c1f_rcg100"])),
        ("---", None, None),
        # Block 3: Disjoint 2x2 + VAE Attribution & Zero-Human-Data Pipeline
        ("Fusion: MLP + Diff-CIFAR-45k ($t{=}100$, 2-wt)", _m5(m5["ens_mlp_diff_cif45k_100"]), _m5(m2["ens_mlp_diff_cif45k_100"])),
        ("Fusion: MLP + VAE-In1k (non-denoising, 2-wt)", _m5(m5["ens_mlp_vae_in1k_elbo"]), _m5(m2["ens_mlp_vae_in1k_elbo"])),
        ("Fusion: MLP + DAE-In1k ($m_{25}$, 2-wt)", _m5(m5["ens_mlp_dae_in1k_m25"]), _m5(m2["ens_mlp_dae_in1k_m25"])),
        ("Fusion: MLP + BB2 ($t{=}100$, 2-wt)", _m5(m5["ens_mlp_bb2_100"]), _m5(m2["ens_mlp_bb2_100"])),
        ("Zero-Human Pipeline: Fixed-wd MLP ($10^{-4}$)", _m5(m5["zh_mlp"]), _m5(m2["zh_mlp"])),
        ("Zero-Human Pipeline: + RCG val-$t$ (0 hum.\\ data)", _m5(m5["zh_mlp_rcg_valt"]), _m5(m2["zh_mlp_rcg_valt"])),
    ]

    valid = [r for r in rows if r[0] != "---"]
    b_h5 = min(r[1][0] for r in valid); b_a5 = max(r[1][2] for r in valid); b_u5 = max(r[1][3] for r in valid); b_c5 = max(r[1][4] for r in valid)
    b_h2 = min(r[2][0] for r in valid); b_a2 = max(r[2][2] for r in valid); b_u2 = max(r[2][3] for r in valid); b_c2 = max(r[2][4] for r in valid)

    def _b(v, tgt, s):
        return f"\\textbf{{{s}}}" if abs(v - tgt) < 1e-4 else s

    rcg_vt5, rcg_vt2 = _f3(m5["rcg_p64_val_t"]["human_ce"]["mean"]), _f3(m2["rcg_p64_val_t"]["human_ce"]["mean"])
    rnd_vt5, rnd_vt2 = _f3(m5["rand_p64_val_t"]["human_ce"]["mean"]), _f3(m2["rand_p64_val_t"]["human_ce"]["mean"])
    sm_5, sm_2 = _f3(m5["softmax_p64_val_wd"]["human_ce"]["mean"]), _f3(m2["softmax_p64_val_wd"]["human_ce"]["mean"])
    ae_5, ae_2 = _f3(m5["perclass_ae_p64"]["human_ce"]["mean"]), _f3(m2["perclass_ae_p64"]["human_ce"]["mean"])
    gcm_5, gcm_2 = _f3(m5["gcm_val"]["human_ce"]["mean"]), _f3(m2["gcm_val"]["human_ce"]["mean"])
    cw_5, cw_2 = _f3(r13["online_500"]["models"]["cobweb_clipped"]["human_ce"]["mean"]), _f3(r13["online_2000"]["models"]["cobweb_clipped"]["human_ce"]["mean"])
    c1lr_5, c1lr_2 = _f3(m5["ens_mlp_c1_rcg_lr3e4"]["human_ce"]["mean"]), _f3(m2["ens_mlp_c1_rcg_lr3e4"]["human_ce"]["mean"])
    lmr_5, lmr_2 = _f3(m5["ens_lda_mlp_rcg100"]["human_ce"]["mean"]), _f3(m2["ens_lda_mlp_rcg100"]["human_ce"]["mean"])
    zhc_5, zhc_2 = _f3(m5["zh_mlp_c1_rcg_fused"]["human_ce"]["mean"]), _f3(m2["zh_mlp_c1_rcg_fused"]["human_ce"]["mean"])
    zh45_5, zh45_2 = _f3(m5["zh_mlp_c1_cif45k_fused"]["human_ce"]["mean"]), _f3(m2["zh_mlp_c1_cif45k_fused"]["human_ce"]["mean"])
    zhr_5, zhr_2 = _f3(m5["zh_mlp_c1_rand_fused"]["human_ce"]["mean"]), _f3(m2["zh_mlp_c1_rand_fused"]["human_ce"]["mean"])

    lines = [
        "% Auto-generated by scripts/generate_r21_tables.py from r21_c10_*_complete.json",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{CIFAR-10H categorization on 8,000 test photographs across \emph{identical} splits (mean $\pm$ SEM; \textbf{$N{=}5$ seeds per regime}; validation tuning on 2,000 images; 64 shared draws). "
            f"Human entropy floor $= {c11_meta['human_entropy_floor_nats']:.3f}$ nats; split-half ceilings: entropy ${c11_meta['split_half_entropy_sb']:.2f}$, $z$-RT ${rt_meta['zrt_split_half_sb']:.2f}$. "
            f"Other standalone CEs (500/2,000): RCG val-$t$ ${rcg_vt5}/{rcg_vt2}$, Random val-$t$ ${rnd_vt5}/{rnd_vt2}$, Softmax ${sm_5}/{sm_2}$, AE ${ae_5}/{ae_2}$, GCM ${gcm_5}/{gcm_2}$, Cobweb ${cw_5}/{cw_2}$. "
            f"Other fusions: MLP+C1 ($\\text{{lr}}\\,3{{\\times}}10^{{-4}}$) ${c1lr_5}/{c1lr_2}$; LDA+MLP+RCG ${lmr_5}/{lmr_2}$; Zero-Human +C1$_{{\\mathrm{{fus}}}}$ RCG ${zhc_5}/{zhc_2}$, Diff-CIF45k ${zh45_5}/{zh45_2}$, Random ${zhr_5}/{zhr_2}$. All 6 Holm families in Tables~S2--S4.}}"
        ),
        r"\label{tab:cifar10h}",
        r"\vspace{2pt}",
        r"\renewcommand{\arraystretch}{0.75}",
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
    h5 = _load("results/r21_c10_500_complete.json")["hyper_audit"]
    h2 = _load("results/r21_c10_2000_complete.json")["hyper_audit"]

    def _cnt(keys, pred):
        return sum(1 for h in (h5, h2) for k in keys for x in h[k] if pred(x))

    # 100% programmatic edge counts across EVERY tuned dimension of EVERY model!
    sm_wd_e = sum(1 for h in (h5, h2) for v in h["selected_sm_wd"] if v in (1e-6, 1.0))
    mlp_wd_e = sum(1 for h in (h5, h2) for v in h["selected_mlp_wd"] if v in (1e-6, 1.0))
    lda_sh_e = sum(1 for h in (h5, h2) for v in h["selected_lda_shrink"] if v in (0.01, 0.9))
    pca_k_e = sum(1 for h in (h5, h2) for v in h["selected_pca_k"] if v in (4, 64))
    ddae_wd = _cnt(("ddae_wide_rcg_cfg", "ddae_wide_bb2_cfg"), lambda x: x["wd"] in (1e-3, 0.3))
    ddae_k128 = _cnt(("ddae_wide_rcg_cfg", "ddae_wide_bb2_cfg"), lambda x: x["pca_k"] == 128)
    ddae_k16 = _cnt(("ddae_wide_rcg_cfg", "ddae_wide_bb2_cfg"), lambda x: x["pca_k"] == 16)
    ddae_p8 = _cnt(("ddae_wide_rcg_cfg", "ddae_wide_bb2_cfg"), lambda x: x["pass"] == 8)
    ddae_p64 = _cnt(("ddae_wide_rcg_cfg", "ddae_wide_bb2_cfg"), lambda x: x["pass"] == 64)
    lora_wd = _cnt(("lorace_wide_rcg_cfg", "lorace_wide_bb2_cfg"), lambda x: x["wd"] in (1e-4, 0.3))
    lora_lr = _cnt(("lorace_wide_rcg_cfg", "lorace_wide_bb2_cfg"), lambda x: x["lr"] == 1e-3)
    lora_p64 = _cnt(("lorace_wide_rcg_cfg", "lorace_wide_bb2_cfg"), lambda x: x["pass"] == 64)

    def _c1_edges(key: str) -> str:
        # 2-point lr grid {3e-4, 1e-3}: BOTH values are endpoints (report split explicitly!)
        lr_lo = _cnt((key,), lambda x: abs(x["lr"] - 3e-4) < 1e-9)
        lr_hi = _cnt((key,), lambda x: abs(x["lr"] - 1e-3) < 1e-9)
        wd_lo = _cnt((key,), lambda x: abs(x["wd"] - 1e-5) < 1e-12)
        wd_hi = _cnt((key,), lambda x: abs(x["wd"] - 1e-2) < 1e-12)
        p_lo = _cnt((key,), lambda x: x["pass"] == 8)
        p_hi = _cnt((key,), lambda x: x["pass"] == 64)
        return f"lr $3{{\\times}}10^{{-4}}/{10}^{{-3}}$={lr_lo}/{lr_hi}, wd $10^{{-5}}/10^{{-2}}$={wd_lo}/{wd_hi}, pass 8/64={p_lo}/{p_hi}"

    gi_lr_lo = _cnt(("c1_geninit_rcg_cfg",), lambda x: abs(x["lr"] - 1e-4) < 1e-9)
    gi_lr_hi = _cnt(("c1_geninit_rcg_cfg",), lambda x: abs(x["lr"] - 3e-4) < 1e-9)
    gi_wd_hi = _cnt(("c1_geninit_rcg_cfg",), lambda x: abs(x["wd"] - 1e-2) < 1e-12)
    gi_p32 = _cnt(("c1_geninit_rcg_cfg",), lambda x: x["pass"] == 32)
    ft_100 = sum(1 for h in (h5, h2) for x in h["selected_fuse_t"] if x["rcg_hum"] == 100)
    ft_zh = sum(1 for h in (h5, h2) for x in h["selected_fuse_t"] if x["rcg_zero_human"] == 100)

    lines = [
        "% Auto-generated by scripts/generate_r21_tables.py from r21_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        (
            r"\caption{Complete model implementations, five matched 9M priors, 4-backbone objective-swap controls (C1 on RCG, BB2, Diff-CIFAR-45k, Random; standalone-val and fused-val), widened discriminative controls, and \emph{complete} programmatic grid-edge counts across EVERY tuned dimension ($N{=}5$ seeds/regime; total 10 or 20 runs). "
            f"Baselines: Softmax/MLP $\\text{{wd}}$ {sm_wd_e}/10, {mlp_wd_e}/10; LDA shrink (grid $\\{{.01,.02,.05,.1,.2,.4,.6,.9\\}}$) {lda_sh_e}/10; PCA $k$ (grid $\\{{4..64\\}}$) {pca_k_e}/10. "
            f"DDAE-wide (20 runs): $\\text{{wd}}$ {ddae_wd}/20, $k{{=}}16/128$={ddae_k16}/{ddae_k128}, pass $8/64$={ddae_p8}/{ddae_p64}. "
            f"LoRA+CE-wide (20 runs): $\\text{{wd}}$ {lora_wd}/20, top $\\text{{lr}}{{=}}10^{{-3}}$ {lora_lr}/20, pass $64$={lora_p64}/20. "
            f"C1 uses 2-point $\\text{{lr}} \\in \\{{3{{\\times}}10^{{-4}}, 10^{{-3}}\\}}$, so all 10 runs lie on an lr endpoint: "
            f"C1-RCG stand ({_c1_edges('c1_rcg_stand_cfg')}); C1-RCG fused ({_c1_edges('c1_rcg_fused_cfg')}); "
            f"C1-BB2 fused ({_c1_edges('c1_bb2_fused_cfg')}); C1-Diff-CIF45k fused ({_c1_edges('c1_cif45k_fused_cfg')}); "
            f"C1-Random fused ({_c1_edges('c1_rand_fused_cfg')}); C1-GenInit RCG (2-pt lr $10^{{-4}}/3{{\\times}}10^{{-4}}$={gi_lr_lo}/{gi_lr_hi}, wd $10^{{-2}}$={gi_wd_hi}/10, pass 32={gi_p32}/10). "
            f"Val-selected fusion picks $t{{=}}100$ on {ft_100}/10 human-val and {ft_zh}/10 zero-human runs. Note: while the zero-human pipeline touches zero human data in selection/fitting, the generative learner's base recipe (rank-8, 64 passes, $t \\in [50,900]$) was developed across earlier rounds with CIFAR-10H validation visible.}}"
        ),
        r"\label{tab:supp_s1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{6.3cm}>{\raggedright\arraybackslash}p{6.1cm}@{}}",
        r"\toprule",
        r"\textbf{Model Family} & \textbf{CIFAR-10H (500 / 2,000 trials; $N{=}5$ each)} & \textbf{ImageNet / CelebA / 3DShapes / Classic} \\",
        r"\midrule",
        r"Pretrained Unsupervised Priors & Frozen MoCo-v3 ViT-B (ImageNet-1k, 0 labels) $\to z \in \mathbb{R}^{256}$. Unconditional priors: \textbf{RCG} (Li et al., 2024; 12$\times$1536, 62.7M, In1k-1.28M); five matched $\approx$8--9M priors ($\approx$39k steps, AdamW, EMA $.999$, seed 20261211, prior $t \in [1, 1000)$): \textbf{BB2} (6$\times$768 diffusion, 50k In1k), \textbf{Diff-CIFAR-45k} (diffusion, 45k CIFAR-10 embeddings disjoint from 5k pool and 10k test; near-duplicates not purged per Barz \& Denzler, 2020), \textbf{DAE-In1k} \& \textbf{DAE-CIFAR-45k} (25\% feature dropout, $t{=}0$, 6 masks $0$--$75\%$), \textbf{VAE-In1k} (8.0M, latent 128, $\beta_{\text{KL}}{=}10^{-3}$, 0 noise). Per-class rank-8 LoRA (adapter $t \in [50,900]$, 16 train draws, online pass-1, fp32 eval, 0 CE), 64 shared eval draws. & Same 12-block + rank-8 LoRA ($k{=}1$, $\alpha_\varnothing{=}0.5$, online $B{=}1$, 64 passes on 6-pair; 7-checkpoint curve uses 16 draws across $t \in \{100,400,700\}$; unlabeled soft EM $\tau_{\text{em}}{=}0.05$ random, $0.25$ pretrained). Classic binary uses 3-block width-128 backbone. \\",
        r"4-Backbone Objective-Swap (C1 on RCG, BB2, Diff-CIF45k, Random; C1-GenInit) & \textbf{C1}: \emph{same} 10 per-class rank-8 LoRA + FiLM architecture and $-\text{MSE}(t{=}100)$ scoring rule, trained with CE across the 10 scores ($\text{lr} \in \{3{\times}10^{-4}, 10^{-3}\}$, $\text{wd} \in \{10^{-5},\dots,10^{-2}\}$, passes $\{8,16,32,64\}$, 2 noise draws/step, minibatch pass-1, bf16 scoring). Evaluated on four frozen backbones: RCG, BB2, \textbf{Diff-CIFAR-45k} (in-domain 9M), and unpretrained \textbf{Random} (`seed*10+1`), under standalone-val, \textbf{fused-val}, and fixed $\text{lr}{=}3{\times}10^{-4}$ selection. \textbf{C1-GenInit}: initializes C1 from 64-pass generative adapters, fine-tunes with CE (passes $\{4,8,16,32\}$). & Separate CE-Only uses supervised CE on 6-pair and $\tau_{\text{em}}{=}0.20$ pseudo-labels unlabeled. \\",
        r"Widened Discriminative Controls \& All-8 & \textbf{DDAE-wide}: fits 4 (block, $t$) pairs: RCG $\{(1,0),(2,0),(1,20),(12,100)\}$, BB2 $\{(1,0),(2,0),(1,20),(6,100)\}$; PCA $k \in \{16,32,64,128\}$ concatenated with $z$; 128-unit MLP ($\text{lr}{=}10^{-3}$, coupled L2 $\text{wd} \in [10^{-3}, 0.3]$, passes $\{8,16,32,64\}$). \textbf{LoRA+CE-wide}: shared rank-8 LoRA + $z$-skip + early/final readout block $\times \text{lr} \in \{10^{-4}, 3{\times}10^{-4}, 10^{-3}\} \times$ coupled L2 $\text{wd} \in [10^{-4}, 0.3]$ + early stopping. \textbf{All-8 Discrim.}: 8 distinct members (MLP, LDA, DDAE-wide, DDAE Ridge $[z,h]$, LoRA+CE-wide, LoRA+CE $t{=}100$, and 2 distinct extra MLP seeds). & Exact KDE($t$), Per-Class AE, Softmax, MLP, GCM, 1-NN, Prototype, DIVA, Online Gaussian, Cobweb, SUSTAIN, ALCOVE. \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_supp_s1_settings.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s1_settings.tex")


def build_tab_supp_s2a():
    """Table S2: 100% of Family 1 (16-way) + 100% of Family 2 (22-way)."""
    d5 = _load("results/r21_c10_500_complete.json")
    d2 = _load("results/r21_c10_2000_complete.json")
    f1_5, f1_2 = d5["paired_tests"]["f1_mechanism_16way"], d2["paired_tests"]["f1_mechanism_16way"]
    f2_5, f2_2 = d5["paired_tests"]["f2_complementarity_22way"], d2["paired_tests"]["f2_complementarity_22way"]
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]
    tw5, tw2 = d5["twoway_bootstrap"], d2["twoway_bootstrap"]

    f1_labels = {
        "exact_vw_minus_valt": ("Exact: 8-scale fitted $-$ val-$t$", None),
        "rand_vw_minus_valt": ("Random ($P{=}64$): 8-scale fitted $-$ val-$t$", None),
        "rcg_truerowz_minus_valt": ("RCG: true per-image row-z $-$ val-$t$", None),
        "rcg_2sc_eq_minus_valt": ("RCG: 2-scale equal ($100{+}600$) $-$ val-$t$", None),
        "rcg_vw_minus_valt": ("RCG: 8-scale fitted $-$ val-$t$", None),
        "rcg_vw_bias_minus_valt_bias": ("RCG (+10 biases): 8-scale fitted $-$ val-$t$", None),
        "bb2_vw_minus_valt": ("BB2 (In1k-50k): 8-scale fitted $-$ val-$t$", None),
        "diff_cif45k_vw_minus_valt": ("Diff-CIFAR-45k (disjoint): 8-scale fitted $-$ val-$t$", None),
        "bb2_vw_minus_dae_in1k_vw": ("Standalone: BB2 $-$ DAE-In1k", None),
        "bb2_vw_minus_vae_in1k_elbo": ("Standalone: BB2 $-$ VAE-In1k", None),
        "diff_cif45k_vw_minus_dae_cif45k_vw": ("Standalone: Diff-CIFAR-45k $-$ DAE-CIFAR-45k", None),
        "rcg_vw_minus_ddae_wide": ("Standalone: RCG (8-scale) $-$ DDAE-wide RCG", None),
        "rcg_vw_minus_lorace_wide": ("Standalone: RCG (8-scale) $-$ LoRA+CE-wide RCG", None),
        "rcg_vw_minus_c1_fused": ("Standalone: RCG (8-scale) $-$ C1$_{\\mathrm{fus}}$ RCG", None),
        "bb2_vw_minus_ddae_wide_bb2": ("Standalone: BB2 (8-scale) $-$ DDAE-wide BB2", None),
        "rcg_vw_minus_lda_mlp": ("Standalone: RCG (8-scale) $-$ (LDA + MLP)", None),
    }
    f2_labels = {
        "mlp_rcg_valt_minus_mlp": ("(MLP + RCG val-$t$) $-$ MLP", "mlp_rcg_valt_minus_mlp"),
        "mlp_rcg_valt_minus_all8_discrim": ("(MLP + RCG val-$t$) $-$ All-8 Discrim.", "mlp_rcg_valt_minus_all8"),
        "lda_mlp_rcg100_minus_all8_discrim": ("(LDA + MLP + RCG $t{=}100$) $-$ All-8 Discrim.", None),
        "mlp_rcg_valt_minus_mlp_ddae_wide": ("(MLP + RCG val-$t$) $-$ (MLP + DDAE-wide)", None),
        "mlp_rcg_valt_minus_mlp_lorace_wide": ("(MLP + RCG val-$t$) $-$ (MLP + LoRA+CE-wide)", None),
        "mlp_c1_rand_fused_minus_mlp": ("(MLP + C1$_{\\mathrm{fus}}$ Random) $-$ MLP (unpretr.\\ abl.)", None),
        "mlp_c1_cif45k_fused_minus_mlp": ("(MLP + C1$_{\\mathrm{fus}}$ Diff-CIF45k) $-$ MLP (in-domain)", None),
        "mlp_c1_cif45k_fused_minus_c1_rand_fused": ("(MLP + C1$_{\\mathrm{fus}}$ Diff-CIF45k) $-$ (MLP + C1$_{\\mathrm{fus}}$ Random)", "mlp_c1_cif45k_fused_minus_c1_rand"),
        "mlp_c1_bb2_fused_minus_c1_cif45k_fused": ("(MLP + C1$_{\\mathrm{fus}}$ BB2) $-$ (MLP + C1$_{\\mathrm{fus}}$ Diff-CIF45k)", "mlp_c1_bb2_fused_minus_c1_cif45k"),
        "mlp_c1_rcg_fused_minus_mlp": ("(MLP + C1$_{\\mathrm{fus}}$ RCG) $-$ MLP", None),
        "mlp_c1_rcg_fused_minus_c1_rand_fused": ("(MLP + C1$_{\\mathrm{fus}}$ RCG) $-$ (MLP + C1$_{\\mathrm{fus}}$ Random)", "mlp_c1_rcg_fused_minus_c1_rand"),
        "mlp_c1_bb2_fused_minus_c1_rand_fused": ("(MLP + C1$_{\\mathrm{fus}}$ BB2) $-$ (MLP + C1$_{\\mathrm{fus}}$ Random)", None),
        "mlp_c1_rcg_lr3e4_minus_mlp": ("(MLP + C1 RCG lr $3{\\times}10^{-4}$) $-$ MLP", None),
        "mlp_rcg_valt_minus_c1_rcg_fused": ("(MLP + RCG val-$t$) $-$ (MLP + C1$_{\\mathrm{fus}}$ RCG)", "mlp_rcg_valt_minus_c1_fused"),
        "mlp_rcg_valt_minus_c1_geninit": ("(MLP + RCG val-$t$) $-$ (MLP + C1-GenInit)", None),
        "mlp_bb2_100_minus_c1_bb2_fused": ("(MLP + BB2 $t{=}100$) $-$ (MLP + C1$_{\\mathrm{fus}}$ BB2)", None),
        "ens3_c1s_rcg_minus_c1s": ("3-wt (MLP + C1$_{\\mathrm{std}}$ + RCG) $-$ (MLP + C1$_{\\mathrm{std}}$)", "ens3_c1s_rcg_minus_c1s"),
        "ens3_c1s_rcg_minus_c1s_lda": ("3-wt atop C1$_{\\mathrm{std}}$: +RCG $-$ +LDA", None),
        "ens3_c1s_rcg_minus_c1s_ddae": ("3-wt atop C1$_{\\mathrm{std}}$: +RCG $-$ +DDAE-wide", None),
        "ens3_c1f_rcg_minus_c1f": ("3-wt (MLP + C1$_{\\mathrm{fus}}$ + RCG) $-$ (MLP + C1$_{\\mathrm{fus}}$)", "ens3_c1f_rcg_minus_c1f"),
        "ens3_c1f_rcg_minus_c1f_lda": ("3-wt atop C1$_{\\mathrm{fus}}$: +RCG $-$ +LDA", None),
        "ens3_c1f_c1rand_minus_c1f": ("3-wt atop C1$_{\\mathrm{fus}}$: +C1-Random $-$ base (null ctrl)", None),
    }
    assert set(f1_labels.keys()) == set(f1_5.keys())
    assert set(f2_labels.keys()) == set(f2_5.keys())

    lines = [
        "% Auto-generated by scripts/generate_r21_tables.py from r21_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\caption{Complete (100\% printed) $N{=}5$ two-sided paired $t$-tests ($\text{df}{=}4$, measuring adapter-seed/subsample stability over fixed prior/items) with Holm--Bonferroni correction for Family~1 (16-way) and Family~2 (22-way, incl.\ 4-backbone C1 prior ablation and 3-weight null contrasts). Boot column reports item-level bootstrap $z$ / two-way (seed$\times$item) bootstrap $z$ ($B{=}2{,}000$). Earlier exploratory rounds evaluated 288 tests across 8 families, consolidated here into 6 non-redundant families (93/regime = 186 tests; all exploratory).}",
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
        r"\textbf{Family 2: Complementarity, 4-Backbone C1 Ablation, \& 3-Weight Audit (22/22)} & \textbf{500 $\Delta$CE [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot / 2w} & \textbf{2,000 $\Delta$CE [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot / 2w} \\",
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
    print("Wrote tab_supp_s2a_mech_and_ens.tex")


def build_tab_supp_s2b():
    """Table S3: 100% of Family 3 (16-way) + 100% of Family 4 (15-way)."""
    d5 = _load("results/r21_c10_500_complete.json")
    d2 = _load("results/r21_c10_2000_complete.json")
    f3_5, f3_2 = d5["paired_tests"]["f3_attribution_16way"], d2["paired_tests"]["f3_attribution_16way"]
    f4_5, f4_2 = d5["paired_tests"]["f4_zerohuman_and_tradeoff_15way"], d2["paired_tests"]["f4_zerohuman_and_tradeoff_15way"]
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]
    tw5, tw2 = d5["twoway_bootstrap"], d2["twoway_bootstrap"]

    f3_labels = {
        "mlp_bb2_100_minus_mlp": "(MLP + BB2 $t{=}100$, 2-wt) $-$ MLP",
        "mlp_dae_in1k_m25_minus_mlp": "(MLP + DAE-In1k $m_{25}$, 2-wt) $-$ MLP",
        "mlp_vae_in1k_elbo_minus_mlp": "(MLP + VAE-In1k ELBO, 2-wt) $-$ MLP",
        "mlp_diff_cif45k_100_minus_mlp": "(MLP + Diff-CIFAR-45k $t{=}100$, 2-wt) $-$ MLP",
        "mlp_dae_cif45k_m25_minus_mlp": "(MLP + DAE-CIFAR-45k $m_{25}$, 2-wt) $-$ MLP",
        "mlp_bb2_100_minus_dae_in1k_m25": "Objective (2-wt): BB2 $t{=}100$ $-$ DAE-In1k $m_{25}$",
        "mlp_bb2_100_minus_dae_in1k_best": "Objective (2-wt): BB2 $t{=}100$ $-$ DAE-In1k val-mask",
        "mlp_bb2_100_minus_vae_in1k_elbo": "Objective (2-wt): BB2 $t{=}100$ $-$ VAE-In1k ELBO",
        "mlp_bb2_100_minus_diff_cif45k_100": "Domain (2-wt): BB2 In1k-50k $-$ Diff-CIFAR-45k",
        "mlp_bb2_all8_minus_diff_cif45k_all8": "Domain (8-scale): BB2 all-8 $-$ Diff-CIFAR-45k all-8",
        "mlp_bb2_all8_minus_dae_in1k_all6": "Multi-channel: BB2 all-8 $-$ DAE-In1k all-6",
        "mlp_rcg100_minus_bb2_100": "Scale: RCG (1.28M/63M) $-$ BB2 (50k/9M)",
        "mlp_rcg100_minus_rcg600": "Scale specificity: RCG $t{=}100$ $-$ RCG $t{=}600$",
        "mlp_rand100_minus_mlp": "(MLP + Random $t{=}100$) $-$ MLP (neg.\\ ctrl)",
        "mlp_exact8_minus_mlp": "(MLP + Exact 8-scale) $-$ MLP (neg.\\ ctrl; hurts 2k)",
        "mlp_ae_minus_mlp": "(MLP + Per-Class AE) $-$ MLP (neg.\\ ctrl; hurts 2k)",
    }
    f4_labels = {
        "zh_mlp_rcg_valt_minus_zh_mlp": ("Zero-Human (wd $10^{-4}$): +RCG val-$t$ $-$ MLP", "zh_mlp_rcg_valt_minus_zh_mlp"),
        "zh_mlp_rcg_valt_minus_zh_c1_fused": ("Zero-Human: +RCG val-$t$ $-$ +C1$_{\\mathrm{fus}}$ RCG", None),
        "zh_mlp_c1_fused_minus_zh_c1_rand": ("Zero-Human: +C1$_{\\mathrm{fus}}$ RCG $-$ +C1$_{\\mathrm{fus}}$ Random", None),
        "zh_mlp_c1_cif45k_minus_zh_mlp": ("Zero-Human: +C1$_{\\mathrm{fus}}$ Diff-CIF45k $-$ MLP", None),
        "zh_mlp_rcg_valt_minus_zh_lorace_wide": ("Zero-Human: +RCG val-$t$ $-$ +LoRA+CE-wide", None),
        "zh_mlp_rcg_valt_minus_zh_ddae_wide": ("Zero-Human: +RCG val-$t$ $-$ +DDAE-wide", None),
        "mlp_rcg100_unc_minus_mlp": ("Human Uncertainty $\\rho$: (MLP + RCG) $-$ MLP", None),
        "zh_mlp_rcg_valt_unc_minus_zh_mlp": ("Zero-Human Uncertainty $\\rho$: +RCG val-$t$ $-$ MLP", None),
        "mlp_rcg100_rt_minus_mlp": ("Difficulty-Ctrl RT $\\rho$: (MLP + RCG) $-$ MLP", None),
        "zh_mlp_rcg_valt_rt_minus_zh_mlp": ("Zero-Human Diff.-Ctrl RT $\\rho$: +RCG val-$t$ $-$ MLP", None),
        "nonmodal_ctrl_rcg100_vs_zero": ("Non-Modal-Only CE $\\Delta$ (holding $p_{\\text{true}}$ fixed)", None),
        "pw_mlp_rcg100_minus_mlp": ("Fused Proto-Wrong Acc.: (MLP + RCG) $-$ MLP", None),
        "pw_mlp_rcg100_minus_all8": ("Fused Proto-Wrong Acc.: (MLP + RCG) $-$ All-8 Discrim.", None),
        "pr_mlp_rcg100_minus_mlp": ("Fused Proto-Right Acc.: (MLP + RCG) $-$ MLP", None),
        "rt_resid_only100_minus_only600": ("Resid.\\ $z$-RT: Only-$t{=}100$ $-$ Only-$t{=}600$", None),
    }
    assert set(f3_labels.keys()) == set(f3_5.keys())
    assert set(f4_labels.keys()) == set(f4_5.keys())

    lines = [
        "% Auto-generated by scripts/generate_r21_tables.py from r21_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\caption{Complete (100\% printed) $N{=}5$ Holm--Bonferroni audits for Family~3 (16-way disjoint 2$\times$2 + VAE attribution \& negative controls) and Family~4 (15-way zero-human pipeline, uncertainty/RT alignment, non-modal mass, and fused Prototype trade-off).}",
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
        r"\textbf{Family 4: Zero-Human Pipeline, Alignment, \& Trade-Off (15/15)} & \textbf{500 $\Delta$ [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot / 2w} & \textbf{2,000 $\Delta$ [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot / 2w} \\",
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
    print("Wrote tab_supp_s2b_attribution_and_human.tex")


def build_tab_supp_s2c():
    """Table S4: 100% of Family 5 (16-way Post-Hoc Exploratory Equal-Footing RT Atypicality & Margins) + Family 6 (8-way JSD) + Level/Relative Decomposition."""
    d5 = _load("results/r21_c10_500_complete.json")
    d2 = _load("results/r21_c10_2000_complete.json")
    f5_5, f5_2 = d5["paired_tests"]["f5_atypicality_and_margins_16way"], d2["paired_tests"]["f5_atypicality_and_margins_16way"]
    f6_5, f6_2 = d5["paired_tests"]["f6_jsd_specificity_8way"], d2["paired_tests"]["f6_jsd_specificity_8way"]
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]
    tw5, tw2 = d5["twoway_bootstrap"], d2["twoway_bootstrap"]
    a5, a2 = d5["atypicality"], d2["atypicality"]
    dc5, dc2 = d5["decomposition"], d2["decomposition"]

    f5_labels = {
        "eq_diff_cif45k_vs_zero_zrt": ("Equal-footing: Diff-CIFAR-45k atyp.\\ ($-\\max_c s$) vs.\\ 0", "eq_diff_cif45k_atyp"),
        "eq_nn1_cif5k_vs_zero_zrt": ("Equal-footing: 1-NN $L_2$ to 5k CIFAR pool vs.\\ 0", "eq_nn1_cif5k_atyp"),
        "eq_gauss_uncond_5k_vs_zero_zrt": ("Equal-footing: Class-agnostic Gaussian (5k pool) vs.\\ 0", "eq_gauss_uncond_5k_atyp"),
        "eq_rcg100_vs_zero_zrt": ("Equal-footing: RCG $t{=}100$ atyp.\\ ($-\\max_c s$) vs.\\ 0", "eq_rcg100_atyp"),
        "eq_bb2_vs_zero_zrt": ("Equal-footing: BB2 $t{=}100$ atyp.\\ ($-\\max_c s$) vs.\\ 0", None),
        "eq_vae_vs_zero_zrt": ("Equal-footing: VAE-In1k atyp.\\ ($-\\max_c$ ELBO) vs.\\ 0", "eq_vae_elbo_atyp"),
        "eq_gcm_vs_zero_zrt": ("Equal-footing: GCM atyp.\\ ($-\\max_c$ sim) vs.\\ 0", "eq_gcm_atyp"),
        "eq_ae_vs_zero_zrt": ("Equal-footing: Per-Class AE atyp.\\ ($-\\max_c s$) vs.\\ 0", None),
        "eq_diff_cif45k_minus_rcg100_zrt": ("Equal-footing: Diff-CIFAR-45k $-$ RCG $t{=}100$", "eq_diff_cif45k_minus_rcg100"),
        "eq_rcg100_given_nn1_vs_zero_zrt": ("Equal-footing + 1-NN 5k: RCG $t{=}100$ vs.\\ 0", None),
        "eq_rcg100_given_cif45k_vs_zero_zrt": ("Equal-footing + Diff-CIF45k: RCG $t{=}100$ vs.\\ 0", None),
        "eq_rcg100_minus_gcm_zrt": ("Equal-footing: RCG $t{=}100$ $-$ GCM", None),
        "eq_rcg100_marg_minus_c1_fused_zrt": ("Relative margin: RCG $t{=}100$ $-$ C1$_{\\mathrm{fus}}$ (n.s.\\ on $\\mathrm{cov}_{\\mathrm{eq}}$)", None),
        "eq_rcg100_marg_minus_lorace_w_zrt": ("Relative margin: RCG $t{=}100$ $-$ LoRA+CE-wide", None),
        "eq_c1_fused_marg_minus_lorace_w_zrt": ("Relative margin: C1$_{\\mathrm{fus}}$ $-$ LoRA+CE-wide", None),
        "base_c1_fused_marg_minus_mlp2_zrt": ("Base cov.\\ margin: C1$_{\\mathrm{fus}}$ $-$ 2nd MLP seed", None),
    }
    f6_labels = {
        "jsd_ent_rcg100_vs_zero": ("JSD(MLP, RCG $t{=}100$) $\\to$ Human Entropy (vs.\\ 0)", "jsd_rcg100_ent"),
        "jsd_rt_rcg100_vs_zero": ("JSD(MLP, RCG $t{=}100$) $\\to$ Human $z$-RT (vs.\\ 0)", None),
        "jsd_ent_rcg100_minus_mlp2": ("JSD Entropy: RCG $t{=}100$ $-$ 2nd MLP seed (n.s.)", "jsd_rcg100_minus_mlp2_ent"),
        "jsd_rt_rcg100_minus_mlp2": ("JSD $z$-RT: RCG $t{=}100$ $-$ 2nd MLP seed (n.s.)", None),
        "jsd_ent_rcg100_minus_c1_fused": ("JSD Entropy: RCG $t{=}100$ $-$ C1$_{\\mathrm{fus}}$ (n.s.)", None),
        "jsd_rt_rcg100_minus_c1_fused": ("JSD $z$-RT: RCG $t{=}100$ $-$ C1$_{\\mathrm{fus}}$ (n.s.)", None),
        "jsd_ent_rcg100_minus_lda": ("JSD Entropy: RCG $t{=}100$ $-$ LDA", None),
        "jsd_ent_rcg8_vs_zero": ("JSD(MLP, RCG 8-scale) $\\to$ Human Entropy (null)", None),
    }
    assert set(f5_labels.keys()) == set(f5_5.keys())
    assert set(f6_labels.keys()) == set(f6_5.keys())

    # Programmatic summary of extra familiarity baselines & level/relative decomposition!
    def _a(k): return f"${a5[k]['zrt_rho']['mean']:+.3f}/{a2[k]['zrt_rho']['mean']:+.3f}$"
    def _dc(dk, fld): return f"${dc5[dk][fld]['mean']:+.3f}/{dc2[dk][fld]['mean']:+.3f}$"
    def _sr(dk): return f"${dc5[dk]['sd_level_over_sd_rel']['mean']:.1f}\\times/{dc2[dk]['sd_level_over_sd_rel']['mean']:.1f}\\times$"

    lines = [
        "% Auto-generated by scripts/generate_r21_tables.py from r21_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.4pt}",
        (
            r"\caption{Post-hoc exploratory $N{=}5$ Holm--Bonferroni audits for Family~5 (16-way equal-footing atypicality $-{\max_c s}$ and relative margins on held-out human $z$-RT; positive $\rho$ means more atypical items elicit slower RTs) and Family~6 (8-way JSD disagreement specificity). "
            r"Equal-footing covariates ($\mathrm{cov}_{\mathrm{eq}}$): $\|z\|_2$, MLP1+MLP2 margins/entropies, LDA/Softmax entropies, MLP1 correctness, and class (no GCM/Prototype columns). "
            f"Other $\\mathrm{{cov}}_{{\\mathrm{{eq}}}}$ atypicality $\\rho$ (500/2,000): Frozen uncond.\\ Diff-CIFAR-45k {_a('eq_uncond_cif45k_atyp')}, Per-class Gaussian (5k) {_a('eq_gauss_perclass_5k_atyp')}, Exact KDE $t{{=}}400$ {_a('eq_exact400_atyp')} / $t{{=}}100$ {_a('eq_exact100_atyp')}, Prototype {_a('eq_proto_atyp')}, C1$_{{\\mathrm{{fus}}}}$ {_a('eq_c1_fused_atyp')}, Frozen uncond.\\ RCG {_a('eq_uncond_rcg_atyp')}, RCG logsumexp {_a('eq_rcg100_lse_atyp')}, RCG mean {_a('eq_rcg100_mean_atyp')}, 1-NN ImageNet-50k {_a('eq_nn1_in1k50k_atyp')}. "
            f"Level/relative decomposition ($\\mathrm{{cov}}_{{\\mathrm{{strict}}}}$; level $-\\mathrm{{mean}}_c s$ alone / level given own margin+spread / $\\mathrm{{sd}}(\\mathrm{{lvl}})/\\mathrm{{sd}}(\\mathrm{{rel}})$): "
            f"RCG {_dc('rcg100','level_strict')} / {_dc('rcg100','level_given_own_rel_strict')} ({_sr('rcg100')}); "
            f"C1$_{{\\mathrm{{fus}}}}$ {_dc('c1_fused','level_strict')} / {_dc('c1_fused','level_given_own_rel_strict')} ({_sr('c1_fused')}); "
            f"Diff-CIF45k {_dc('diff_cif45k','level_strict')} / {_dc('diff_cif45k','level_given_own_rel_strict')} ({_sr('diff_cif45k')}); "
            f"BB2 {_dc('bb2','level_strict')} / {_dc('bb2','level_given_own_rel_strict')} ({_sr('bb2')}); "
            f"VAE {_dc('vae','level_strict')} / {_dc('vae','level_given_own_rel_strict')} ({_sr('vae')}).}}"
        ),
        r"\label{tab:supp_s2c}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Family 5: Post-Hoc Exploratory Atypicality \& Margins (16/16)} & \textbf{500 Effect [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot / 2w} & \textbf{2,000 Effect [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot / 2w} \\",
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
    print("Wrote tab_supp_s2c_baselines_and_selfree.tex")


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
    print("ALL ROUND 21 TABLES GENERATED.")


if __name__ == "__main__":
    main()
