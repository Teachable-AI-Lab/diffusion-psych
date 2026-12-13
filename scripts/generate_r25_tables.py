"""Generate ALL Round 25 main & supplementary LaTeX tables from r25_c10_*_complete.json & r25_case_studies.json.

Addresses EVERY Round 22 Review A & Review B table item:
  - Removes revision-history phrase ("consolidated from 144/288") from Table S2.
  - Fixes Table S1 embedding description ("per-sample standardized, constant ||z||_2 = sqrt(255) = 15.97")
    and documents the decisive single-sigma_100 Gaussian DAE (GDAE-CIFAR-45k) control.
  - Refines Table S4 CI-centering wording (location shift + BC CI note).
  - Table S5 (tab_supp_s2d_r25_rt_and_cases.tex) adds:
      * Single-sigma_100 Gaussian DAE (GDAE-100 = +.192, clean = +.191), beating multi-scale diffusion
        (-.018 [-.025, -.012]), exact EB (+.044), and dropout DAE (+.025), and subsuming diffusion
        (GDAE | Diff = +.096; Diff | GDAE = -.048).
      * Complete DAE mask sweep (m=0%, 15%, 25%, 40%) and omitted Diff - DAE(m=0%) contrast (+.005, n.s.).
      * Full all-readouts learned control: Diff | (EB + all 4 DAE + both VAE) = +.026 [+.002, +.049],
        and Diff | (All Learned + GDAE) = -.015 (n.s.).
      * Committed score rank correlations (1-NN cos .912, EB .913, DAE m25 .976, GDAE .977, 3-seed .997)
        and single-estimator human entropy rho (+.065 [+.044, +.086] at 2,000; +.069 at 500).
      * Explicit unequal pool sizes (n=166 top-12% vs. n=654 bottom-12%) and 8/10 sign-test note (p=.055).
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


def _cistr(b: dict | None, use_se_ci: bool = False) -> str:
    if not b:
        return "---"
    lo = b["se_ci_lo"] if (use_se_ci and "se_ci_lo" in b) else b["ci_lo"]
    hi = b["se_ci_hi"] if (use_se_ci and "se_ci_hi" in b) else b["ci_hi"]
    return f"[${lo:+.3f}, {hi:+.3f}$]"


def _m6(md: dict) -> tuple[float, float, float, float, float, float]:
    return (
        md["human_ce"]["mean"], md["human_ce"]["se"],
        md["label_ce"]["mean"],
        md["top1_acc"]["mean"], md["uncertainty_rho"]["mean"], md["confusion_rho"]["mean"],
    )


def build_tab_main_cifar10h():
    d5 = _load("results/r25_c10_500_complete.json")
    d2 = _load("results/r25_c10_2000_complete.json")
    m5, m2 = d5["models"], d2["models"]
    c11_meta = _load("results/r11_cifar10h_complete.json")["meta"]
    rt_meta = _load("results/r12_rt_provenance.json")

    rows = [
        ("Discriminative MLP (tuned baseline)", _m6(m5["mlp_p64_val_wd"]), _m6(m2["mlp_p64_val_wd"])),
        ("Generative Denoiser (ImageNet 63M, 8-scale)", _m6(m5["rcg_p64_vw"]), _m6(m2["rcg_p64_vw"])),
        ("Shared-Backbone Diffusion Probe", _m6(m5["ddae_wide_rcg_mlp"]), _m6(m2["ddae_wide_rcg_mlp"])),
        ("---", None, None),
        ("8-Model Discriminative Ensemble", _m6(m5["ens_all8_discrim"]), _m6(m2["ens_all8_discrim"])),
        ("MLP + Classic Per-Class QDA Density", _m6(m5["ens_mlp_qda"]), _m6(m2["ens_mlp_qda"])),
        ("MLP + Faithful DIVA (reconstruction-only)", _m6(m5["ens_mlp_diva"]), _m6(m2["ens_mlp_diva"])),
        ("MLP + Shared-Backbone Probe (2-wt)", _m6(m5["ens_mlp_ddae_wide_rcg"]), _m6(m2["ens_mlp_ddae_wide_rcg"])),
        ("MLP + Shared-Adapter Classifier (2-wt)", _m6(m5["ens_mlp_lorace_wide_rcg"]), _m6(m2["ens_mlp_lorace_wide_rcg"])),
        ("MLP + CE Per-Class Twin (Unpretrained Random)", _m6(m5["ens_mlp_c1_rand_fused"]), _m6(m2["ens_mlp_c1_rand_fused"])),
        ("MLP + CE Per-Class Twin (In-Domain CIFAR, 9M)", _m6(m5["ens_mlp_c1_cif45k_fused"]), _m6(m2["ens_mlp_c1_cif45k_fused"])),
        ("MLP + CE Per-Class Twin (ImageNet, 9M)", _m6(m5["ens_mlp_c1_bb2_fused"]), _m6(m2["ens_mlp_c1_bb2_fused"])),
        ("\\textbf{MLP + CE Per-Class Twin (ImageNet, 63M)}", _m6(m5["ens_mlp_c1_rcg_fused"]), _m6(m2["ens_mlp_c1_rcg_fused"])),
        ("\\textbf{MLP + Generative Denoiser (ImageNet, 63M, val-$t$)}", _m6(m5["ens_mlp_rcg_valt"]), _m6(m2["ens_mlp_rcg_valt"])),
        ("\\textbf{MLP + CE Twin + Generative Denoiser (3-wt)}", _m6(m5["ens3_c1f_rcg100"]), _m6(m2["ens3_c1f_rcg100"])),
        ("---", None, None),
        ("Zero-Human MLP (fixed wd $10^{-4}$, 0 human data)", _m6(m5["zh_mlp"]), _m6(m2["zh_mlp"])),
        ("Zero-Human MLP + Generative Denoiser (val-$t$)", _m6(m5["zh_mlp_rcg_valt"]), _m6(m2["zh_mlp_rcg_valt"])),
    ]

    valid = [r for r in rows if r[0] != "---"]
    b_h5 = min(r[1][0] for r in valid); b_l5 = min(r[1][2] for r in valid); b_a5 = max(r[1][3] for r in valid); b_u5 = max(r[1][4] for r in valid); b_c5 = max(r[1][5] for r in valid)
    b_h2 = min(r[2][0] for r in valid); b_l2 = min(r[2][2] for r in valid); b_a2 = max(r[2][3] for r in valid); b_u2 = max(r[2][4] for r in valid); b_c2 = max(r[2][5] for r in valid)

    def _b(v, tgt, s):
        return f"\\textbf{{{s}}}" if abs(v - tgt) < 1e-4 else s

    knn_5, knn_2 = _f3(m5["ens_mlp_knn_dens"]["human_ce"]["mean"]), _f3(m2["ens_mlp_knn_dens"]["human_ce"]["mean"])
    bb2_5, bb2_2 = _f3(m5["ens_mlp_bb2_100"]["human_ce"]["mean"]), _f3(m2["ens_mlp_bb2_100"]["human_ce"]["mean"])
    vae_5, vae_2 = _f3(m5["ens_mlp_vae_in1k_elbo"]["human_ce"]["mean"]), _f3(m2["ens_mlp_vae_in1k_elbo"]["human_ce"]["mean"])
    dae_5, dae_2 = _f3(m5["ens_mlp_dae_in1k_m25"]["human_ce"]["mean"]), _f3(m2["ens_mlp_dae_in1k_m25"]["human_ce"]["mean"])
    diva_s5, diva_s2 = _f3(m5["diva_cifar_val"]["human_ce"]["mean"]), _f3(m2["diva_cifar_val"]["human_ce"]["mean"])
    diva_l5, diva_l2 = _f3(m5["ens_mlp_diva_luce"]["human_ce"]["mean"]), _f3(m2["ens_mlp_diva_luce"]["human_ce"]["mean"])
    zhc_5, zhc_2 = _f3(m5["zh_mlp_c1_rcg_fused"]["human_ce"]["mean"]), _f3(m2["zh_mlp_c1_rcg_fused"]["human_ce"]["mean"])
    zhr_5, zhr_2 = _f3(m5["zh_mlp_c1_rand_fused"]["human_ce"]["mean"]), _f3(m2["zh_mlp_c1_rand_fused"]["human_ce"]["mean"])

    lines = [
        "% Auto-generated by scripts/generate_r25_tables.py from r25_c10_*_complete.json",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{CIFAR-10H categorization on 8,000 test photographs across identical splits (mean $\pm$ SEM; $N{=}5$ seeds/regime; 2,000-photo validation split). "
            f"Human CE = soft-label cross-entropy (floor ${c11_meta['human_entropy_floor_nats']:.3f}$ nats); Lbl CE = one-hot label cross-entropy; split-half ceilings: entropy ${c11_meta['split_half_entropy_sb']:.2f}$, $z$-RT ${rt_meta['zrt_split_half_sb']:.2f}$. "
            f"Other 2-wt fusions (500/2,000 Human CE): $k$-NN density ${knn_5}/{knn_2}$, Faithful DIVA Luce ($1/\\text{{MSE}}$) ${diva_l5}/{diva_l2}$ (standalone $-\\text{{MSE}}$ ${diva_s5}/{diva_s2}$), ImageNet 9M denoiser ${bb2_5}/{bb2_2}$, VAE ${vae_5}/{vae_2}$, dropout DAE ${dae_5}/{dae_2}$; "
            f"zero-human CE twin: ImageNet 63M ${zhc_5}/{zhc_2}$ vs.\\ Random ${zhr_5}/{zhr_2}$. All standalone controls and 6 Holm families appear in Tables~S1--S5.}}"
        ),
        r"\label{tab:cifar10h}",
        r"\vspace{2pt}",
        r"\renewcommand{\arraystretch}{0.84}",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{5}{c}{\textbf{500 Trials (50/class, $N{=}5$)}} & \multicolumn{5}{c}{\textbf{2,000 Trials (200/class, $N{=}5$)}} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        r"\textbf{Model / Role} & \textbf{Human CE} & \textbf{Lbl CE} & \textbf{Acc.} & \textbf{Unc.\ $\rho$} & \textbf{Conf.\ $\rho$} & \textbf{Human CE} & \textbf{Lbl CE} & \textbf{Acc.} & \textbf{Unc.\ $\rho$} & \textbf{Conf.\ $\rho$} \\",
        r"\midrule",
    ]
    for lbl, d5_r, d2_r in rows:
        if lbl == "---":
            lines.append(r"\midrule")
            continue
        h5, se5, l5, a5, u5, c5v = d5_r
        h2, se2, l2, a2, u2, c2v = d2_r
        s_h5 = f"{h5:.3f} $\\pm$ {se5:.3f}"
        s_h2 = f"{h2:.3f} $\\pm$ {se2:.3f}"
        lines.append(
            f"{lbl} & {_b(h5, b_h5, s_h5)} & {_b(l5, b_l5, _fmt(l5))} & {_b(a5, b_a5, _fmt(a5))} & {_b(u5, b_u5, _fmt(u5))} & {_b(c5v, b_c5, _fmt(c5v))} & "
            f"{_b(h2, b_h2, s_h2)} & {_b(l2, b_l2, _fmt(l2))} & {_b(a2, b_a2, _fmt(a2))} & {_b(u2, b_u2, _fmt(u2))} & {_b(c2v, b_c2, _fmt(c2v))} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    with open(os.path.join(OUT_DIR, "tab_main_cifar10h.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_main_cifar10h.tex (16 rows + Label CE)")


def build_tab_supp_s1_settings():
    d5 = _load("results/r25_c10_500_complete.json")
    d2 = _load("results/r25_c10_2000_complete.json")
    ge = d2["grid_edge_audit_pooled"]
    h5, h2 = d5["hyper_audit"], d2["hyper_audit"]

    def _c1_str(k: str) -> str:
        c = ge[k]
        return (f"lr $3{{\\times}}10^{{-4}}/10^{{-3}}$={c['lr']['at_lo']}/{c['lr']['at_hi']}, "
                f"wd $10^{{-5}}/10^{{-2}}$={c['wd']['at_lo']}/{c['wd']['at_hi']}, "
                f"pass 8/64={c['passes']['at_lo']}/{c['passes']['at_hi']}")

    gi = ge["c1_geninit_rcg"]
    c45s5 = ge["c1_cif45k_stand"]["at_500_corners"]
    c45f5 = ge["c1_cif45k_fused"]["at_500_corners"]
    ft_100 = sum(1 for h in (h5, h2) for x in h["selected_fuse_t"] if x["rcg_hum"] == 100)
    ft_zh = sum(1 for h in (h5, h2) for x in h["selected_fuse_t"] if x["rcg_zero_human"] == 100)

    lines = [
        "% Auto-generated by scripts/generate_r25_tables.py from r25_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        (
            r"\caption{Model implementations, plain-English role-name key, seven matched 8--9M priors (including VAE-CIFAR-45k, single-$\sigma_{100}$ Gaussian DAE-CIFAR-45k, and three independent Diff-CIFAR-45k training seeds), 4-backbone CE per-class twin controls (C1), Faithful DIVA (standard and Luce $1/\text{MSE}$) and classic density controls, and programmatic grid-edge counts for all audited dimensions ($N{=}5$ seeds/regime; total 10 or 20 runs). "
            f"Baselines: Softmax/MLP $\\text{{wd}}$ ($\\{{10^{{-4}},\\dots,1.0\\}}$) {ge['softmax_wd']['at_lo']+ge['softmax_wd']['at_hi']}/10, {ge['mlp_wd']['at_lo']+ge['mlp_wd']['at_hi']}/10; "
            f"LDA shrink ($\\{{.01,.02,.05,.1,.2,.3,.4,.6\\}}$) low/high={ge['lda_shrink']['at_lo']}/{ge['lda_shrink']['at_hi']} (1/10 at $.6$); "
            f"PCA $k$ ($\\{{4,8,16,32,48\\}}$) low/high={ge['pca_k']['at_lo']}/{ge['pca_k']['at_hi']}. "
            f"DDAE-wide (20 runs): $\\text{{wd}}$ {ge['ddae_wide']['wd']['at_lo']+ge['ddae_wide']['wd']['at_hi']}/20, $k{{=}}16/128$={ge['ddae_wide']['pca_k']['at_lo']}/{ge['ddae_wide']['pca_k']['at_hi']}, pass $8/64$={ge['ddae_wide']['passes']['at_lo']}/{ge['ddae_wide']['passes']['at_hi']}. "
            f"LoRA+CE-wide (20 runs): $\\text{{wd}}$ {ge['lorace_wide']['wd']['at_lo']+ge['lorace_wide']['wd']['at_hi']}/20, top $\\text{{lr}}{{=}}10^{{-3}}$ {ge['lorace_wide']['lr']['at_hi']}/20, pass $64$={ge['lorace_wide']['passes']['at_hi']}/20. "
            f"C1 (2-point $\\text{{lr}} \\in \\{{3{{\\times}}10^{{-4}}, 10^{{-3}}\\}}$, so all 10 runs lie on an lr endpoint): "
            f"C1-RCG stand ({_c1_str('c1_rcg_stand')}); C1-RCG fused ({_c1_str('c1_rcg_fused')}); "
            f"C1-BB2 fused ({_c1_str('c1_bb2_fused')}); "
            f"C1-Diff-CIF45k stand ({_c1_str('c1_cif45k_stand')}; at 500: {c45s5['lr_lo']}/5 lr-low, {c45s5['wd_hi']}/5 wd-top, {c45s5['passes_hi']}/5 pass-top); "
            f"C1-Diff-CIF45k fused ({_c1_str('c1_cif45k_fused')}; at 500: {c45f5['lr_lo']}/5 lr-low, {c45f5['wd_hi']}/5 wd-top, {c45f5['passes_hi']}/5 pass-top); "
            f"C1-Random stand ({_c1_str('c1_rand_stand')}); C1-Random fused ({_c1_str('c1_rand_fused')}); "
            f"C1-GenInit RCG (2-pt lr $10^{{-4}}/3{{\\times}}10^{{-4}}$={gi['lr']['at_lo']}/{gi['lr']['at_hi']}, wd $10^{{-5}}/10^{{-2}}$={gi['wd']['at_lo']}/{gi['wd']['at_hi']}, pass 32={gi['passes']['at_hi']}/10). "
            f"Val-selected fusion picks $t{{=}}100$ on {ft_100}/10 human-val and {ft_zh}/10 zero-human runs.}}"
        ),
        r"\label{tab:supp_s1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{6.3cm}>{\raggedright\arraybackslash}p{6.1cm}@{}}",
        r"\toprule",
        r"\textbf{Model Family / Role Key} & \textbf{CIFAR-10H (500 / 2,000 trials; $N{=}5$ each)} & \textbf{Auxiliary Domains (ImageNet / CelebA / 3DShapes / Classic)} \\",
        r"\midrule",
        r"Pretrained Unsupervised Priors (\emph{ImageNet 63M} = RCG; \emph{ImageNet 9M} = BB2; \emph{In-Domain CIFAR 9M} = Diff-CIFAR-45k; \emph{Gaussian DAE} = GDAE-CIFAR-45k) & Frozen MoCo-v3 ViT-B (ImageNet-1k, 0 labels) $\to z \in \mathbb{R}^{256}$ (per-sample standardized across 256 dims, constant $\|z\|_2{=}\sqrt{255}{=}15.97$, so $\|z\|_2$ is omitted from RT covariates). Unconditional priors: \textbf{RCG} (Li et al., 2024; 12$\times$1536, 62.7M, In1k-1.28M); matched $\approx$8--9M priors ($\approx$39k steps, AdamW, EMA $.999$): \textbf{BB2} (6$\times$768 diffusion, $t \in [1,1000)$, 50k In1k), \textbf{Diff-CIFAR-45k} (diffusion, 45k CIFAR-10 embeddings disjoint from 5k pool and 10k test; 3 independent training seeds 20261211--20261213 and $t \in \{25,50,100,200,400,600\}$ sweep; near-duplicates audited via $\max\cos{\le}.95$), \textbf{GDAE-CIFAR-45k} (identical 6$\times$768 architecture and 45k embeddings trained strictly at single Gaussian noise scale $t{=}100$, $\sigma_{100}$ only, 0 multi-scale schedule; scored at $t{=}100$ with 64 draws and clean $t{=}0$), \textbf{DAE-In1k} \& \textbf{DAE-CIFAR-45k} (25\% feature dropout, $t{=}0$, unconditional eval at $m \in \{0,15,25,40\}\%$), \textbf{VAE-In1k} \& \textbf{VAE-CIFAR-45k} (8.0M, latent 128, $\beta_{\text{KL}}{=}10^{-3}$, 0 noise, 64 latent draws). Per-class rank-8 LoRA (adapter $t \in [50,900]$, 16 train draws, online pass-1, fp32 eval, 0 CE), 64 shared eval draws. & Same 12-block + rank-8 LoRA ($k{=}1$, $\alpha_\varnothing{=}0.5$, online $B{=}1$, 64 passes on 6-pair; 7-checkpoint curve uses 16 draws across $t \in \{100,400,700\}$; unlabeled soft EM $\tau_{\text{em}}{=}0.05$ random, $0.25$ pretrained). Classic binary uses 3-block width-128 backbone. \\",
        r"4-Backbone CE Per-Class Twin (\emph{CE Twin} = C1; \emph{C1-GenInit}) & \textbf{C1}: identical 10 per-class rank-8 LoRA + FiLM architecture and $-\text{MSE}(t{=}100)$ scoring rule, trained with CE across the 10 scores ($\text{lr} \in \{3{\times}10^{-4}, 10^{-3}\}$, $\text{wd} \in \{10^{-5},\dots,10^{-2}\}$, passes $\{8,16,32,64\}$, 2 noise draws/step, minibatch pass-1, bf16 scoring). Evaluated on four frozen backbones: ImageNet 63M (RCG), ImageNet 9M (BB2), In-Domain CIFAR 9M (Diff-CIFAR-45k), and unpretrained Random (\texttt{seed*10+1}), under standalone-val, fused-val, and fixed $\text{lr}{=}3{\times}10^{-4}$ selection. \textbf{C1-GenInit}: initializes C1 from 64-pass generative adapters, fine-tunes with CE (passes $\{4,8,16,32\}$). & Separate CE-Only uses supervised CE on 6-pair and $\tau_{\text{em}}{=}0.20$ pseudo-labels unlabeled. \\",
        r"Shared-Transfer, Faithful DIVA, Classic Density, \& Discriminative Controls & \textbf{Shared-Backbone Probe (DDAE-wide)}: 4 (block, $t$) pairs---RCG $\{(1,0),(2,0),(1,20),(12,100)\}$, BB2 $\{(1,0),(2,0),(1,20),(6,100)\}$---PCA $k \in \{16..128\}$ concatenated with $z$, coupled-L2 128-unit MLP ($\text{wd} \in [10^{-3}, 0.3]$). \textbf{Shared-Adapter Classifier (LoRA+CE-wide)}: shared rank-8 LoRA + $z$-skip + early/final block ($\text{wd} \in [10^{-4}, 0.3]$). \textbf{8-Model Discriminative Ensemble (All-8)}: MLP, LDA, DDAE-wide, DDAE Ridge $[z,h]$, LoRA+CE-wide, LoRA+CE $t{=}100$, 2 extra MLP seeds. \textbf{Faithful DIVA} (Kurtz, 2007): shared $\tanh$ hidden layer ($h \in \{64, 128\}$ selected on human val) + 10 per-class linear decoders, AdamW $\text{lr}{=}10^{-3}$, 64 epochs, strict class-reconstruction MSE (0 CE; differs from Kurtz's online sigmoid SGD with Luce $1/\text{SSE}$); we check both $\text{softmax}(-\text{MSE})$ (standalone CE $.758/.788$, fused $.612/.545$) and Luce $1/\text{MSE}$ via $-\log\text{MSE}$ (standalone $.696/.623$, fused $.608/.541$, still $6$--$8{\times}$ below pretrained diffusion). \textbf{Classic Density}: shrunk QDA, diagonal Gaussian, $k$-NN density; same-45k Exact EB denoiser ($t{=}100,200$; 16 draws) and Gaussian KDE ($h{=}\sigma_{100}$ and val-selected). & Exact KDE($t$), Per-Class AE, Softmax, MLP, GCM, 1-NN, Prototype, DIVA, Online Gaussian, Cobweb, SUSTAIN, ALCOVE. \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_supp_s1_settings.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s1_settings.tex")


def build_tab_supp_s2a():
    d5 = _load("results/r25_c10_500_complete.json")
    d2 = _load("results/r25_c10_2000_complete.json")
    f1_5, f1_2 = d5["paired_tests"]["f1_mechanism_16way"], d2["paired_tests"]["f1_mechanism_16way"]
    f2_5, f2_2 = d5["paired_tests"]["f2_complementarity_27way"], d2["paired_tests"]["f2_complementarity_27way"]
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
        "mlp_rcg_valt_minus_mlp_diva": ("(MLP + Gen.\\ Denoiser val-$t$) $-$ (MLP + Faithful DIVA)", None),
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
        "% Auto-generated by scripts/generate_r25_tables.py from r25_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\caption{Complete (100\% printed) $N{=}5$ two-sided paired $t$-tests ($\text{df}{=}4$, adapter-seed/subsample stability over fixed prior/items) with within-family Holm--Bonferroni correction for Family~1 (16-way) and Family~2 (27-way, incl.\ classic QDA/$k$-NN density, Faithful DIVA, all 3 adjacent 4-backbone steps, and 3-weight contrasts). Boot column reports item-level bootstrap $z$ / two-way (seed$\times$item) ratio $\Delta/\text{SE}_{\text{2w}}$ ($B{=}2{,}000$; two-way ratios over $S{=}5$ seeds are joint SE estimates read against $t(4)$). Across all 6 families (sizes 8--27; 106 tests/regime = 212 total), all tests are exploratory.}",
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
        r"\textbf{Family 2: Complementarity, 4-Backbone Ablation, \& 3-Weight Audit (27/27)} & \textbf{500 $\Delta$CE [95\% CI]} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Boot / 2w} & \textbf{2,000 $\Delta$CE [95\% CI]} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Boot / 2w} \\",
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
    print("Wrote tab_supp_s2a_mech_and_ens.tex (16 + 27)")


def build_tab_supp_s2b():
    d5 = _load("results/r25_c10_500_complete.json")
    d2 = _load("results/r25_c10_2000_complete.json")
    f3_5, f3_2 = d5["paired_tests"]["f3_attribution_16way"], d2["paired_tests"]["f3_attribution_16way"]
    f4_5, f4_2 = d5["paired_tests"]["f4_zerohuman_and_tradeoff_17way"], d2["paired_tests"]["f4_zerohuman_and_tradeoff_17way"]
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]
    tw5, tw2 = d5["twoway_bootstrap"], d2["twoway_bootstrap"]
    mc5 = d5["tradeoff"]["proto_audit_tests"]
    mc2 = d2["tradeoff"]["proto_audit_tests"]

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
        "pw_mlp_rcg100_minus_mlp": ("Fused Proto-Misclass.\\ Acc.: (MLP + Gen.) $-$ MLP", None),
        "pw_mlp_rcg100_minus_all8": ("Fused Proto-Misclass.\\ Acc.: (MLP + Gen.) $-$ 8-Model Discrim.", None),
        "pr_mlp_rcg100_minus_mlp": ("Fused Proto-Correct Acc.: (MLP + Gen.) $-$ MLP", None),
        "rt_resid_only100_minus_only600": ("Resid.\\ $z$-RT: Only-$t{=}100$ $-$ Only-$t{=}600$", None),
    }
    assert set(f3_labels.keys()) == set(f3_5.keys())
    assert set(f4_labels.keys()) == set(f4_5.keys())

    r2m, c2m = mc2["rcg_matched_conf_diff_vs_zero"], mc2["c1_matched_conf_diff_vs_zero"]
    r5m, c5m = mc5["rcg_matched_conf_diff_vs_zero"], mc5["c1_matched_conf_diff_vs_zero"]
    lines = [
        "% Auto-generated by scripts/generate_r25_tables.py from r25_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        (
            r"\caption{Complete (100\% printed) $N{=}5$ Holm--Bonferroni audits for Family~3 (16-way disjoint 2$\times$2 + VAE attribution \& negative controls) and Family~4 (17-way zero-human pipeline, uncertainty/RT alignment, non-modal mass, and prototype-misclassified rescue). "
            f"Decile-matched MLP-confidence control ($N{{=}}5$ paired $t$ vs.\\ 0, pts; uncorrected raw $p$): at 2,000 trials Gen.\\ Denoiser ${r2m['diff']*100:+.1f}$ [${r2m['ci_lo']*100:+.1f}, {r2m['ci_hi']*100:+.1f}$] (raw $p{{=}}{r2m['p']:.4f}$), CE Twin ${c2m['diff']*100:+.1f}$ [${c2m['ci_lo']*100:+.1f}, {c2m['ci_hi']*100:+.1f}$] (raw $p{{=}}{c2m['p']:.5f}$); "
            f"at 500 trials neither is detected: Gen.\\ Denoiser ${r5m['diff']*100:+.1f}$ [${r5m['ci_lo']*100:+.1f}, {r5m['ci_hi']*100:+.1f}$] (raw $p{{=}}{r5m['p']:.2f}$, n.s.), CE Twin ${c5m['diff']*100:+.1f}$ [${c5m['ci_lo']*100:+.1f}, {c5m['ci_hi']*100:+.1f}$] (raw $p{{=}}{c5m['p']:.2f}$, n.s.).}}"
        ),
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
    d5 = _load("results/r25_c10_500_complete.json")
    d2 = _load("results/r25_c10_2000_complete.json")
    f5_5, f5_2 = d5["paired_tests"]["f5_atypicality_and_margins_22way"], d2["paired_tests"]["f5_atypicality_and_margins_22way"]
    f6_5, f6_2 = d5["paired_tests"]["f6_jsd_specificity_8way"], d2["paired_tests"]["f6_jsd_specificity_8way"]
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]
    ia5, ia2 = d5["item_annotator_bootstrap"], d2["item_annotator_bootstrap"]
    at2 = d2["atypicality"]

    seed_inv_keys = {
        "eq_uncond_cif45k_vs_zero_zrt", "eq_uncond_cif45k_hum_vs_zero_zrt",
        "eq_uncond_cif45k_low_vs_zero_zrt", "eq_uncond_cif45k_given_eb100_vs_zero_zrt",
        "eq_uncond_cif45k_given_kde100_vs_zero_zrt", "eq_nn1_cif5k_vs_zero_zrt", "eq_gauss_uncond_5k_vs_zero_zrt",
    }

    f5_labels = {
        "eq_uncond_cif45k_vs_zero_zrt": ("Seed-inv.: Frozen uncond.\\ CIFAR 9M Diff.\\ vs.\\ 0", "eq_uncond_cif45k_atyp"),
        "eq_uncond_cif45k_hum_vs_zero_zrt": ("Seed-inv.\\ (+human unc.\\ \\& $p_{\\text{true}}$): Uncond.\\ CIFAR 9M", "eq_uncond_cif45k_hum"),
        "eq_uncond_cif45k_low_vs_zero_zrt": ("Seed-inv.\\ (+5 low-level stats): Uncond.\\ CIFAR 9M", "eq_uncond_cif45k_low"),
        "eq_uncond_cif45k_given_eb100_vs_zero_zrt": ("Seed-inv.\\ (+Exact EB denoiser $t{=}100$, 45k): Uncond.\\ CIFAR 9M", "eq_uncond_cif45k_given_eb100"),
        "eq_uncond_cif45k_given_kde100_vs_zero_zrt": ("Seed-inv.\\ (+Matched KDE $h{=}\\sigma_{100}$, 45k): Uncond.\\ CIFAR 9M", "eq_uncond_cif45k_given_kde100"),
        "eq_diff_cif45k_vs_zero_zrt": ("Retrained: Adapted CIFAR 9M Diff.\\ ($-\\max_c s$) vs.\\ 0", "eq_diff_cif45k_atyp"),
        "eq_nn1_cif5k_vs_zero_zrt": ("Seed-inv.: 1-NN $L_2$ to 5k CIFAR pool vs.\\ 0", "eq_nn1_cif5k_atyp"),
        "eq_gauss_uncond_5k_vs_zero_zrt": ("Seed-inv.: Class-agnostic Gaussian (5k pool) vs.\\ 0", "eq_gauss_uncond_5k_atyp"),
        "eq_rcg100_vs_zero_zrt": ("Retrained: ImageNet 63M Diff.\\ ($-\\max_c s$) vs.\\ 0", "eq_rcg100_atyp"),
        "eq_bb2_vs_zero_zrt": ("Retrained: ImageNet 9M Diff.\\ ($-\\max_c s$) vs.\\ 0", "eq_bb2_atyp"),
        "eq_vae_vs_zero_zrt": ("Retrained: VAE-In1k ($-\\max_c$ ELBO) vs.\\ 0", "eq_vae_elbo_atyp"),
        "eq_gcm_vs_zero_zrt": ("Retrained: GCM ($-\\max_c$ sim) vs.\\ 0", "eq_gcm_atyp"),
        "eq_ae_vs_zero_zrt": ("Retrained: Per-Class AE ($-\\max_c s$) vs.\\ 0", "eq_ae_atyp"),
        "eq_diff_cif45k_minus_rcg100_zrt": ("Retrained: Adapted CIFAR 9M $-$ ImageNet 63M", "eq_diff_cif45k_minus_rcg100"),
        "eq_rcg100_given_nn1_vs_zero_zrt": ("Retrained (+1-NN 5k): ImageNet 63M vs.\\ 0", None),
        "eq_rcg100_given_cif45k_vs_zero_zrt": ("Retrained (+CIFAR 9M): ImageNet 63M vs.\\ 0", None),
        "eq_rcg100_minus_gcm_zrt": ("Retrained: ImageNet 63M $-$ GCM", None),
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

    u_rcg = b2["eq_uncond_rcg_atyp"]["obs"]
    u_rnd = b2["eq_uncond_rand_atyp"]["obs"]
    nn_in = at2["eq_nn1_in1k50k_atyp"]["zrt_rho"]["mean"]
    rcg_g_u = at2["eq_rcg100_given_uncond_rcg"]["zrt_rho"]["mean"]

    lines = [
        "% Auto-generated by scripts/generate_r25_tables.py from r25_c10_*_complete.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.1pt}",
        (
            r"\caption{Post-hoc exploratory RT atypicality, OOD comparators, and JSD audits (Family~5: 22-way; Family~6: 8-way; constant $\|z\|_2$ dropped from $\mathrm{cov}_{\mathrm{eq}}$). "
            r"\textbf{Single-estimator \& two-way CI note:} Every row with a bootstrap key reports the \emph{single} averaged-covariate partial Spearman $\rho$ (\texttt{obs}), paired with its \textbf{two-way Item$\times$Annotator SE-based 95\% CI} ($\text{obs} \pm 1.96\,\text{SE}_{\text{ia}}$, $B{=}500$ resamples over all 2,555 annotators and 8,000 items; centering on \texttt{obs} removes the downward location shift of raw annotator-resampled percentile intervals, while Efron bias-corrected 95\% CIs are ${\approx}.01$ higher at the lower bound; Table~\ref{tab:supp_s2d}). "
            f"Additional OOD / unconditional 2,000-trial comparators ($\\mathrm{{cov}}_{{\\mathrm{{eq}}}}$): frozen Uncond.\\ ImageNet 63M ${u_rcg:+.3f}$ (strict $+.022$), frozen Uncond.\\ Random ${u_rnd:+.3f}$, 1-NN to ImageNet-50k ${nn_in:+.3f}$; conditioning adapted ImageNet 63M on its own frozen prior leaves $+{rcg_g_u:.3f}$ intact (confirming its RT signal arises from CIFAR-adapted adapters, not the ImageNet prior). "
            r"Same-45k learned non-diffusion controls (GDAE-$\sigma_{100}$, DAE mask sweep, VAE), 3-checkpoint/$t$-sweep robustness, joint controls, rank correlations, near-duplicate checks, and all-10-class case studies appear in Table~\ref{tab:supp_s2d}.}"
        ),
        r"\label{tab:supp_s2c}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Family 5: Post-Hoc RT Atypicality, OOD Comparators, \& Margins (22/22)} & \textbf{500 $\rho$} & \textbf{500 Item CI / $p_{\text{Holm}}$} & \textbf{500 Item$\times$Ann CI} & \textbf{2,000 $\rho$} & \textbf{2,000 Item CI / $p_{\text{Holm}}$} & \textbf{2,000 Item$\times$Ann CI} \\",
        r"\midrule",
    ]
    for k, (lbl, bk) in f5_labels.items():
        v5, v2 = f5_5[k], f5_2[k]
        e5 = (b5[bk].get("obs", b5[bk].get("diff")) if (bk and bk in b5) else v5["diff"])
        e2 = (b2[bk].get("obs", b2[bk].get("diff")) if (bk and bk in b2) else v2["diff"])
        i5 = _cistr(ia5.get(bk), use_se_ci=True) if (bk and bk in ia5) else "---"
        i2 = _cistr(ia2.get(bk), use_se_ci=True) if (bk and bk in ia2) else "---"
        if k in seed_inv_keys:
            c5 = _cistr(b5.get(bk))
            c2 = _cistr(b2.get(bk))
            lines.append(f"{lbl} & ${e5:+.3f}$ & {c5} & {i5} & ${e2:+.3f}$ & {c2} & {i2} \\\\")
        else:
            p5s = f"$p_{{\\text{{Holm}}}}{{=}}${_fp(v5['p_holm'], True)}"
            p2s = f"$p_{{\\text{{Holm}}}}{{=}}${_fp(v2['p_holm'], True)}"
            lines.append(f"{lbl} & ${e5:+.3f}$ & {p5s} & {i5} & ${e2:+.3f}$ & {p2s} & {i2} \\\\")
    lines += [
        r"\midrule",
        r"\textbf{Family 6: Honest JSD Disagreement Specificity (8/8)} & \textbf{500 $\rho$} & \textbf{500 $p_{\text{Holm}}$} & \textbf{500 Item CI} & \textbf{2,000 $\rho$} & \textbf{2,000 $p_{\text{Holm}}$} & \textbf{2,000 Item CI} \\",
        r"\midrule",
    ]
    for k, (lbl, bk) in f6_labels.items():
        v5, v2 = f6_5[k], f6_2[k]
        lines.append(
            f"{lbl} & ${v5['diff']:+.4f}$ & {_fp(v5['p_holm'], True)} & {_cistr(b5.get(bk) if bk else None)} & "
            f"${v2['diff']:+.4f}$ & {_fp(v2['p_holm'], True)} & {_cistr(b2.get(bk) if bk else None)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2c_baselines_and_selfree.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2c_baselines_and_selfree.tex")


def build_tab_supp_s2d_r25_rt_and_cases():
    """Table S5: Decisive Single-sigma_100 GDAE + Same-45k Learned Non-Diffusion + Complete Mask/t Sweeps + Joint Controls + Rank Corrs + All-10-Class Cases."""
    d5 = _load("results/r25_c10_500_complete.json")
    d2 = _load("results/r25_c10_2000_complete.json")
    cs = _load("results/r25_case_studies.json")
    b5, b2 = d5["item_bootstrap"], d2["item_bootstrap"]
    ia5, ia2 = d5["item_annotator_bootstrap"], d2["item_annotator_bootstrap"]
    nd2 = d2["nodup_cos95"]
    dc5, dc2 = d5["decomposition"], d2["decomposition"]
    rc = d2["score_rank_corrs_uncond_cif45k"]
    ent5, ent2 = b5["eq_uncond_cif45k_ent"], b2["eq_uncond_cif45k_ent"]

    def _row_rt(lbl, k):
        o5 = b5[k].get("obs", b5[k].get("diff"))
        o2 = b2[k].get("obs", b2[k].get("diff"))
        c5 = _cistr(b5[k])
        c2 = _cistr(b2[k])
        i5 = _cistr(ia5.get(k), use_se_ci=True) if k in ia5 else "---"
        i2 = _cistr(ia2.get(k), use_se_ci=True) if k in ia2 else "---"
        return f"{lbl} & ${o5:+.3f}$ & {c5} & {i5} & ${o2:+.3f}$ & {c2} & {i2} \\\\"

    def _dc(dk, fld): return f"${dc5[dk][fld]['mean']:+.3f}/{dc2[dk][fld]['mean']:+.3f}$"
    def _sr(dk): return f"${dc5[dk]['sd_level_over_sd_rel']['mean']:.1f}\\times/{dc2[dk]['sd_level_over_sd_rel']['mean']:.1f}\\times$"

    ps = cs["thresholded_pool_rt_stats"]
    br = cs["base_rates_rescued"]

    lines = [
        "% Auto-generated by scripts/generate_r25_tables.py from r25_c10_*_complete.json & r25_case_studies.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.0pt}",
        (
            r"\caption{\textbf{Top:} Complete same-45k learned in-domain familiarity audit: decisive single-$\sigma_{100}$ Gaussian DAE (\textbf{GDAE-CIFAR-45k}), multi-scale diffusion (3 checkpoints and $t$-sweep), complete dropout-DAE mask sweep ($m \in \{0,15,25,40\}\%$), VAE-CIFAR-45k, exact EB/KDE/1-NN, full joint controls, and paired contrasts (single averaged-covariate $\mathrm{cov}_{\mathrm{eq}}$ estimator; Item 95\% CIs $B{=}2{,}000$; two-way Item$\times$Ann SE-CIs $\text{obs}\pm 1.96\,\text{SE}_{\text{ia}}$). "
            f"Committed score rank correlations with Uncond.\\ Diff.\\ ($t{{=}}100$, 8,000 test photos): 1-NN cosine distance $\\rho{{=}}{rc['uncond_cif45k_vs_nn1_cos_45k']:.3f}$, Exact EB ${rc['uncond_cif45k_vs_exact_eb_t100']:.3f}$, DAE ($m{{=}}25\\%$) ${rc['uncond_cif45k_vs_dae45_m25']:.3f}$, DAE ($m{{=}}0\\%$) ${rc['uncond_cif45k_vs_dae45_m0']:.3f}$, VAE ELBO ${rc['uncond_cif45k_vs_vae45_elbo']:.3f}$, GDAE-$\\sigma_{{100}}$ ${rc['uncond_cif45k_vs_gdae100']:.3f}$; across 3 independent diffusion seeds $\\rho \\in [{min(rc['diff_s1_vs_s2_t100'], rc['diff_s1_vs_s3_t100'], rc['diff_s2_vs_s3_t100']):.3f}, {max(rc['diff_s1_vs_s2_t100'], rc['diff_s1_vs_s3_t100'], rc['diff_s2_vs_s3_t100']):.3f}]$. "
            f"Single-estimator human entropy partial $\\rho$ (Uncond.\\ Diff.\\, $\\mathrm{{cov}}_{{\\mathrm{{eq}}}}$): 500 ${ent5['obs']:+.3f}$ {_cistr(ent5)}, 2,000 ${ent2['obs']:+.3f}$ {_cistr(ent2)}. "
            f"Near-duplicate-filtered subset ($\\max\\cos_{{\\text{{45k}}}}{{\\le}}.95$, $n{{=}}{nd2['n_items_kept']}$, 2,000 regime, item CI): Uncond.\\ Diff.\\ ${nd2['eq_uncond_cif45k_atyp']['obs']:+.3f}$ {_cistr(nd2['eq_uncond_cif45k_atyp'])}, Exact EB ${nd2['eq_exact_eb_t100_atyp']['obs']:+.3f}$, Diff.\\ $|$ EB ${nd2['eq_uncond_cif45k_given_eb100']['obs']:+.3f}$ {_cistr(nd2['eq_uncond_cif45k_given_eb100'])}, Joint all ${nd2['eq_uncond_cif45k_joint_all']['obs']:+.3f}$ {_cistr(nd2['eq_uncond_cif45k_joint_all'])}, paired Diff.\\ $-$ EB ${nd2['diff_uncond_minus_eb100']['diff']:+.3f}$ {_cistr(nd2['diff_uncond_minus_eb100'])}. "
            f"Level/relative decomposition ($\\mathrm{{cov}}_{{\\mathrm{{strict}}}}$, level $= -\\bar{{s}}(z)$, spread $= -(\\max_c s - \\bar{{s}})$; level / level $|$ spread / SD ratio): "
            f"ImageNet 63M {_dc('rcg100','level_strict')} / {_dc('rcg100','level_given_own_rel_strict')} ({_sr('rcg100')}); CE Twin 63M {_dc('c1_fused','level_strict')} / {_dc('c1_fused','level_given_own_rel_strict')} ({_sr('c1_fused')}); CE Twin CIFAR 9M {_dc('c1_cif45k','level_strict')} / {_dc('c1_cif45k','level_given_own_rel_strict')} ({_sr('c1_cif45k')}). "
            f"\\textbf{{Bottom:}} Complete all-10-class illustrative extreme-atypicality pairs in the thresholded pool (MLP $p_{{\\text{{true}}}}{{\\ge}}.92$, human ${{\\ge}}95\\%$, $n{{=}}{ps['n_thresholded_pool']}$, zero RT selection; {cs['all_10_classes_n_slower']}/{cs['all_10_classes_total']} classes slower, one-sided sign-test $p{{=}}.055$). "
            f"Pool gap compares full-test top-12\\% atypicality ($n{{=}}{ps['n_high_atyp_12pct']}$ in pool) vs.\\ bottom-12\\% ($n{{=}}{ps['n_low_atyp_12pct']}$ in pool; trial-level within-annotator log-RT SD; item-level pool SD $= {ps['item_level_sd_zrt_in_pool']:.3f}$): raw $+{ps['mean_zrt_gap_trial_sd']:.3f}$ [$+{ps['mean_zrt_gap_ci_lo']:.3f}, +{ps['mean_zrt_gap_ci_hi']:.3f}$], $P(\\text{{slower}}){{=}}{ps['prob_high_atyp_slower']*100:.1f}\\%$; "
            f"confidence-adjusted (residualizing MLP $p_{{\\text{{true}}}}$, $\\log(1{{-}}p_{{\\text{{true}}}})$, class): $+{ps['conf_adj_zrt_gap_trial_sd']:.3f}$ [$+{ps['conf_adj_zrt_gap_ci_lo']:.3f}, +{ps['conf_adj_zrt_gap_ci_hi']:.3f}$], $P(\\text{{slower}}){{=}}{ps['conf_adj_prob_slower']*100:.1f}\\%$. "
            f"Fig.~4a base rates (seed-avg, 2,000): inside prototype-misclassified ($n{{=}}{br['n_proto_wrong_total']}$): {br['n_fixed_in_proto_wrong']}/{br['n_proto_and_mlp_wrong']} MLP errors fixed, {br['n_broken_in_proto_wrong']} broken (net $+{br['net_gain_in_proto_wrong']}$); all 8,000: {br['n_fixed_all_8000']} fixed, {br['n_broken_all_8000']} broken (net $+{br['net_gain_all_8000']}$).}}"
        ),
        r"\label{tab:supp_s2d}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Part A: Same-45k Single-$\sigma$ GDAE, Multi-Scale Diffusion, DAE/VAE, \& Joint Controls} & \textbf{500 $\rho$} & \textbf{500 Item CI} & \textbf{500 Item$\times$Ann CI} & \textbf{2,000 $\rho$} & \textbf{2,000 Item CI} & \textbf{2,000 Item$\times$Ann CI} \\",
        r"\midrule",
        _row_rt("\\textbf{Single-$\\sigma_{100}$ Gaussian DAE (GDAE-CIFAR-45k, $t{=}100$)}", "eq_gdae100_atyp"),
        _row_rt("Single-$\\sigma_{100}$ Gaussian DAE (GDAE-CIFAR-45k, clean eval)", "eq_gdae_clean_atyp"),
        _row_rt("Uncond.\\ Multi-Scale Diff.\\ CIFAR 9M ($t{=}100$, seed 1)", "eq_uncond_cif45k_atyp"),
        _row_rt("Uncond.\\ Multi-Scale Diff.\\ CIFAR 9M ($t{=}100$, 3-seed mean)", "eq_diff_3seed_mean_t100"),
        _row_rt("Diff.\\ $t$-sweep: $t{=}25$ / $50$ / $200$ (row shows $t{=}50$; $25$: $+.168$, $200$: $+.170$)", "eq_diff_s1_t50"),
        _row_rt("Diff.\\ $t$-sweep: $t{=}400$ ($t{=}600$: $+.029$)", "eq_diff_s1_t400"),
        r"\midrule",
        _row_rt("Dropout DAE-CIFAR-45k ($m{=}0\\%$ clean / $m{=}15\\%$: $+.169$)", "eq_dae45_m0_atyp"),
        _row_rt("Dropout DAE-CIFAR-45k ($m{=}25\\%$ / $m{=}40\\%$: $+.165$)", "eq_dae45_m25_atyp"),
        _row_rt("VAE-CIFAR-45k (uncond.\\ ELBO / $-\\text{MSE}$ recon: $+.164$)", "eq_vae45_elbo_atyp"),
        _row_rt("Exact EB Denoiser ($t{=}100$, same 45k, med.\\ eff.\\ $N{=}1.25$)", "eq_exact_eb_t100_atyp"),
        _row_rt("Matched-Bandwidth KDE ($h{=}\\sigma_{100}$, same 45k) / 1-NN ($+.149$)", "eq_kde_matched_t100_atyp"),
        r"\midrule",
        _row_rt("\\textbf{Joint All:} Diff.\\ $|$ (margins + hum.\\ unc.\\ + 5 low-level + EB)", "eq_uncond_cif45k_joint_all"),
        _row_rt("Diff.\\ $|$ DAE ($m{=}25\\%$) [Diff.\\ $|$ DAE ($m{=}0\\%$): $+.043$]", "eq_uncond_cif45k_given_dae25"),
        _row_rt("Diff.\\ $|$ (Exact EB + DAE $m_{25}$ + VAE ELBO)", "eq_uncond_cif45k_given_eb_dae_vae"),
        _row_rt("\\textbf{Diff.\\ $|$ (EB + all 4 DAE masks + both VAE readouts)}", "eq_uncond_cif45k_given_all_learned"),
        _row_rt("\\textbf{Reverse: GDAE-$\\sigma_{100}$ $|$ Multi-Scale Diff.}", "eq_gdae100_given_uncond_cif45k"),
        _row_rt("\\textbf{Multi-Scale Diff.\\ $|$ GDAE-$\\sigma_{100}$ (subsumed)}", "eq_uncond_cif45k_given_gdae100"),
        _row_rt("Multi-Scale Diff.\\ $|$ (All Learned + GDAE, n.s.)", "eq_uncond_cif45k_given_all_learned_gdae"),
        _row_rt("Reverse: EB $|$ Diff.\\ ($-.005$), DAE $|$ Diff.\\ ($-.002$), VAE $|$ Diff.\\ ($-.039$)", "eq_eb100_given_uncond_cif45k"),
        r"\midrule",
        _row_rt("\\textbf{Paired $\\Delta\\rho$: Multi-Scale Diff.\\ $-$ GDAE-$\\sigma_{100}$}", "diff_uncond_minus_gdae100"),
        _row_rt("\\textbf{Paired $\\Delta\\rho$: GDAE-$\\sigma_{100}$ $-$ Exact EB (45k)}", "diff_gdae100_minus_eb100"),
        _row_rt("\\textbf{Paired $\\Delta\\rho$: GDAE-$\\sigma_{100}$ $-$ Dropout DAE ($m{=}25\\%$)}", "diff_gdae100_minus_dae25"),
        _row_rt("Paired $\\Delta\\rho$: Diff.\\ $-$ Exact EB (45k)", "diff_uncond_minus_eb100"),
        _row_rt("Paired $\\Delta\\rho$: Diff.\\ $-$ Dropout DAE ($m{=}25\\%$)", "diff_uncond_minus_dae25"),
        _row_rt("Paired $\\Delta\\rho$: Diff.\\ $-$ Dropout DAE ($m{=}0\\%$ clean, n.s.)", "diff_uncond_minus_dae0"),
        _row_rt("Paired $\\Delta\\rho$: Diff.\\ $-$ VAE-CIFAR-45k (ELBO)", "diff_uncond_minus_vae45"),
        _row_rt("Paired $\\Delta\\rho$: Uncond.\\ Diff.\\ $-$ Adapted / CE Twin CIFAR", "diff_uncond_minus_adapted"),
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Part B: All 10 CIFAR-10 Classes (Thresholded Pool, Zero RT Selection)} & \textbf{Pool $n_c$} & \textbf{Min-Atyp ID (MLP $p$)} & \textbf{Min RT (ms / $z$)} & \textbf{Max-Atyp ID (MLP $p$)} & \textbf{Max RT (ms / $z$)} & \textbf{$\Delta z$-RT (Slower?)} \\",
        r"\midrule",
    ]
    top3_names = {d["class"] for d in cs["unbiased_familiarity_pairs"]}
    for p in sorted(cs["all_10_classes_pairs"], key=lambda d: (-d["n_pool_c"], d["class_idx"])):
        lo, hi = p["lowest_atyp"], p["highest_atyp"]
        cname = p["class"].title() + ("$^*$" if p["class"] in top3_names else "")
        sl = "\\textbf{Yes}" if p["atyp_slower"] else "No"
        lines.append(
            f"{cname} & {p['n_pool_c']} & \\#{lo['global_test_idx']} ({lo['mlp_p_true']:.2f}) & "
            f"{lo['geom_mean_rt_ms']:.0f}\\,ms (${lo['z_rt']:+.2f}$) & \\#{hi['global_test_idx']} ({hi['mlp_p_true']:.2f}) & "
            f"{hi['geom_mean_rt_ms']:.0f}\\,ms (${hi['z_rt']:+.2f}$) & ${p['diff_zrt']:+.2f}$ ({sl}) \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2d_r25_rt_and_cases.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2d_r25_rt_and_cases.tex")


def main():
    build_tab_main_cifar10h()
    build_tab_main_track2()
    build_tab_supp_s1_settings()
    build_tab_supp_s2a()
    build_tab_supp_s2b()
    build_tab_supp_s2c()
    build_tab_supp_s2d_r25_rt_and_cases()
    build_tab_supp_s3_curves_patched()
    build_tab_supp_t2_split()
    build_tab_supp_s6_and_s7()
    build_tab_supp_classic_split()
    print("ALL ROUND 25 TABLES GENERATED.")


if __name__ == "__main__":
    main()
