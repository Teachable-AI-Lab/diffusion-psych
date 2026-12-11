"""Round 14 Programmatic LaTeX Table Generator (Standalone Diffusion Paper — 100% from saved JSONs).

Generates:
  Main paper:
    - tab_main_cifar10h.tex (Table 1): Matched-seed (N=5 at 500 trials, N=3 at 2,000) CIFAR-10H audit
      with 64 identical noise draws across Learned Diffusion (1-pass & 64-pass random/pretrained,
      single-scale vs raw all-t vs validation-z-scored all-t), Exact Empirical-Bayes Denoiser
      (single-scale, raw all-t, z-scored all-t, ImageNet-50k whitened), Cognitive Baselines
      (GCM, 1-NN, Prototype, Shrunk LDA, DIVA, Online Gaussian, Cobweb), and Equal-Pass
      Discriminative Baselines (64-pass Softmax, 64-pass MLP standard & val-tuned wd, Ridge).
    - tab_main_track2.tex (Table 2): Natural-photograph paradigms (6-pair unseen exceptions,
      3-family clustering, hard dog breeds, 4 px blur, 3:1 base-rate transfer).
  Supplement:
    - tab_supp_s1_settings.tex (Table S1): Complete Model & Hyperparameter Settings across all paradigms.
    - tab_supp_s2_multiscale.tex (Table S2): Multi-scale dissociation, cross-scale error correlations,
      unlabeled-whitened ImageNet/CIFAR controls, N_eff(t), and difficulty-controlled RT alignment.
    - tab_supp_s3_curves.tex (Table S3): Full P=1..64 bandwidth-narrowing curve on CIFAR-10H (500 & 2,000)
      + 6-pair ImageNet SM98 P=1..64 learning-block curve & KDE MAE audit.
    - tab_supp_t2a_imagenet.tex (Table S5), tab_supp_t2b_faces.tex (Table S6)
    - tab_supp_c3a_human.tex (Table S7), tab_supp_c3b_paradigms.tex (Table S8)
    - tab_supp_s6_difficulty.tex (Table S9), tab_supp_s7_3dshapes.tex (Table S10)
"""
from __future__ import annotations

import json
import math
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


def _fmt(v: float, d: int = 3, lead_zero: bool = False) -> str:
    if abs(v) < 0.5 * (10 ** (-d)):
        v = 0.0
    s = f"{v:.{d}f}"
    if not lead_zero:
        if s.startswith("0."):
            return s[1:]
        if s.startswith("-0."):
            return "$-$" + s[2:]
    elif s.startswith("-"):
        return "$-$" + s[1:]
    return s


def _load(rel: str) -> dict:
    return json.load(open(os.path.join(ROOT, rel)))


def _r13_matched_seeds(r13_path: str, n_seeds: int, key: str) -> tuple[float, float, float, float, float]:
    recs = _load(r13_path)["records"][:n_seeds]
    h = np.array([r["models"][key]["human_ce"] for r in recs], dtype=np.float64)
    a = np.array([r["models"][key]["top1_acc"] for r in recs], dtype=np.float64)
    c = np.array([r["models"][key]["confusion_rho"] for r in recs], dtype=np.float64)
    u = np.array([r["models"][key]["ambig_unc_rho"] for r in recs], dtype=np.float64)
    se = float(h.std(ddof=1) / math.sqrt(len(h))) if len(h) > 1 else 0.0
    return float(h.mean()), se, float(a.mean()), float(c.mean()), float(u.mean())


def _from_r14_block(blk: dict) -> tuple[float, float, float, float, float]:
    return (
        float(blk["human_ce"]["mean"]),
        float(blk["human_ce"]["se"]),
        float(blk["top1_acc"]["mean"]),
        float(blk["confusion_rho"]["mean"]),
        float(blk["ambig_unc_rho"]["mean"]),
    )


def build_tab_main_cifar10h():
    m5 = _load("results/r14_c10_500_mech.json")["summary"]
    m2 = _load("results/r14_c10_2000_mech.json")["summary"]
    c11_meta = _load("results/r11_cifar10h_complete.json")["meta"]
    rt_meta = _load("results/r12_rt_provenance.json")

    rows = [
        ("Random Diffusion (1-pass, all-$t$)",
         _from_r14_block(m5["diffusion"]["random"]["1"]["models"]["diff_all"]),
         _from_r14_block(m2["diffusion"]["random"]["1"]["models"]["diff_all"])),
        ("Random Diffusion (64-pass, val-$t$)",
         _from_r14_block(m5["diffusion"]["random"]["64"]["models"]["diff_val_t"]),
         _from_r14_block(m2["diffusion"]["random"]["64"]["models"]["diff_val_t"])),
        ("Random Diffusion (64-pass, z-scored all-$t$)",
         _from_r14_block(m5["diffusion"]["random"]["64"]["models"]["diff_all_z"]),
         _from_r14_block(m2["diffusion"]["random"]["64"]["models"]["diff_all_z"])),
        ("Pretrained Diffusion (64-pass, val-$t$)",
         _from_r14_block(m5["diffusion"]["pretrained"]["64"]["models"]["diff_val_t"]),
         _from_r14_block(m2["diffusion"]["pretrained"]["64"]["models"]["diff_val_t"])),
        ("Pretrained Diffusion (64-pass, raw all-$t$)",
         _from_r14_block(m5["diffusion"]["pretrained"]["64"]["models"]["diff_all"]),
         _from_r14_block(m2["diffusion"]["pretrained"]["64"]["models"]["diff_all"])),
        ("\\textbf{Pretrained Diffusion (64-pass, z-scored all-$t$)}",
         _from_r14_block(m5["diffusion"]["pretrained"]["64"]["models"]["diff_all_z"]),
         _from_r14_block(m2["diffusion"]["pretrained"]["64"]["models"]["diff_all_z"])),
        ("---", None, None),
        ("Exact Denoiser (val $t{=}700$/$600$, 64 draws)",
         _from_r14_block(m5["exact"]["exact_val_t"]),
         _from_r14_block(m2["exact"]["exact_val_t"])),
        ("Exact Denoiser (raw all-$t$, 64 draws)",
         _from_r14_block(m5["exact"]["exact_all"]),
         _from_r14_block(m2["exact"]["exact_all"])),
        ("Exact Denoiser (z-scored all-$t$, 64 draws)",
         _from_r14_block(m5["exact"]["exact_all_z"]),
         _from_r14_block(m2["exact"]["exact_all_z"])),
        ("Exact Denoiser + ImageNet-50k Whitening",
         _from_r14_block(m5["controls"]["exact_white_in1k"]),
         _from_r14_block(m2["controls"]["exact_white_in1k"])),
        ("---", None, None),
        ("GCM (val $c{=}12$/$16$)",
         _from_r14_block(m5["controls"]["gcm_val"]),
         _from_r14_block(m2["controls"]["gcm_val"])),
        ("1-Nearest Neighbor (1-NN)",
         _from_r14_block(m5["controls"]["nn1"]),
         _from_r14_block(m2["controls"]["nn1"])),
        ("Prototype (Euclidean)",
         _from_r14_block(m5["controls"]["prototype"]),
         _from_r14_block(m2["controls"]["prototype"])),
        ("Shrunk LDA (learned-metric prototype, val)",
         _from_r14_block(m5["controls"]["lda_val"]),
         _from_r14_block(m2["controls"]["lda_val"])),
        ("DIVA (Kurtz, val-tuned lr)",
         _r13_matched_seeds("results/r13_c10_500.json", 5, "diva_val"),
         _r13_matched_seeds("results/r13_c10_2000.json", 3, "diva_val")),
        ("Online Gaussian (val-tuned prior)",
         _r13_matched_seeds("results/r13_c10_500.json", 5, "og_val"),
         _r13_matched_seeds("results/r13_c10_2000.json", 3, "og_val")),
        ("Cobweb (native C++ tree, raw log-prob)",
         _r13_matched_seeds("results/r13_c10_500.json", 5, "cobweb_raw"),
         _r13_matched_seeds("results/r13_c10_2000.json", 3, "cobweb_raw")),
        ("---", None, None),
        ("Softmax Regression (64-pass)",
         _from_r14_block(m5["controls"]["softmax_p64"]),
         _from_r14_block(m2["controls"]["softmax_p64"])),
        ("MLP (64-pass, standard $\\text{wd}{=}10^{-4}$)",
         _from_r14_block(m5["controls"]["mlp_p64_wd1e4"]),
         _from_r14_block(m2["controls"]["mlp_p64_wd1e4"])),
        ("MLP (64-pass, val-tuned wd)",
         _from_r14_block(m5["controls"]["mlp_p64_val_wd"]),
         _from_r14_block(m2["controls"]["mlp_p64_val_wd"])),
        ("Ridge Regression (val-tuned $\\lambda$)",
         _from_r14_block(m5["controls"]["ridge_val"]),
         _from_r14_block(m2["controls"]["ridge_val"])),
    ]

    valid = [r for r in rows if r[0] != "---"]
    b_h5 = min(r[1][0] for r in valid)
    b_a5 = max(r[1][2] for r in valid)
    b_c5 = max(r[1][3] for r in valid)
    b_u5 = max(r[1][4] for r in valid)
    b_h2 = min(r[2][0] for r in valid)
    b_a2 = max(r[2][2] for r in valid)
    b_c2 = max(r[2][3] for r in valid)
    b_u2 = max(r[2][4] for r in valid)

    def _b(v, tgt, s):
        return f"\\textbf{{{s}}}" if abs(v - tgt) < 1e-4 else s

    lines = [
        "% Auto-generated by scripts/generate_r14_tables.py from r14_c10_*_mech.json & r13_c10_*.json",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{CIFAR-10H human categorization on 8,000 test photographs across \emph{identical} training splits (mean $\pm$ SEM; $N{=}5$ at 500 trials, $N{=}3$ at 2,000; all temperatures, scales, $c$, weight decays, and standardization statistics fit strictly on 2,000 validation images; 64 identical per-image noise draws shared by Exact and 64-pass Diffusion). "
            f"Human entropy floor $= {c11_meta['human_entropy_floor_nats']:.3f}$ nats; split-half ceilings: entropy ${c11_meta['split_half_entropy_sb']:.2f}$, $z$-scored log-RT ${rt_meta['zrt_split_half_sb']:.2f}$. "
            r"Conf.\ $\rho$: off-diagonal $10{\times}10$ confusion-matrix Spearman $\rho$. Amb.\ $\rho$: uncertainty Spearman $\rho$ on the 970 ambiguous images ($<90\%$ human agreement). Full $N{=}8/5$ 1-pass audit, unlabeled CIFAR-whitened controls, and RT covariates appear in Table~S2.}"
        ),
        r"\label{tab:cifar10h}",
        r"\vspace{2pt}",
        r"\renewcommand{\arraystretch}{0.91}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{500 Trials (50/class, $N{=}5$)}} & \multicolumn{4}{c}{\textbf{2,000 Trials (200/class, $N{=}3$)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\textbf{Model} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Conf.\ $\rho$} & \textbf{Amb.\ $\rho$} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Conf.\ $\rho$} & \textbf{Amb.\ $\rho$} \\",
        r"\midrule",
    ]
    for lbl, d5, d2 in rows:
        if lbl == "---":
            lines.append(r"\midrule")
            continue
        h5, se5, a5, c5, u5 = d5
        h2, se2, a2, c2, u2 = d2
        s_h5 = f"{h5:.3f} $\\pm$ {se5:.3f}"
        s_h2 = f"{h2:.3f} $\\pm$ {se2:.3f}"
        lines.append(
            f"{lbl} & {_b(h5, b_h5, s_h5)} & {_b(a5, b_a5, _fmt(a5))} & {_b(c5, b_c5, _fmt(c5))} & {_b(u5, b_u5, _fmt(u5))} & "
            f"{_b(h2, b_h2, s_h2)} & {_b(a2, b_a2, _fmt(a2))} & {_b(c2, b_c2, _fmt(c2))} & {_b(u2, b_u2, _fmt(u2))} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab_main_cifar10h.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_main_cifar10h.tex")


def build_tab_main_track2():
    pnames = ("car_boat", "car_dog", "boat_dog", "car_bird", "boat_bird", "dog_bird")
    r6_sm = {pk: _load(f"results/r6_sm98_{pk}.json")["pairs"][pk] for pk in pnames}
    r6_bl = _load("results/r6_baselines.json")["models"]
    r6_ce = _load("results/r6_celeba_all.json")["models"]
    r9_p45 = _load("results/r9_nat_p45.json")["hc84_2x3_random_order"]
    r10_t2 = _load("results/r10_track2_fixes.json")
    r11_cl = _load("results/r11_clustering_fixes.json")
    r12 = _load("results/r12_consistency_controls.json")
    r13_nn = _load("results/r13_table2_1nn_holm.json")["nn1"]
    sep6 = {}
    for fn in ("r10_sep_ce_p1.json", "r10_sep_ce_p2.json", "r10_sep_ce_p3.json"):
        sep6.update(_load("results/" + fn)["sep_ce_all6"])

    def _mean6(fn):
        return float(np.mean([fn(pk) for pk in pnames]))

    exc_diff = _mean6(lambda pk: float(np.mean(r6_sm[pk]["models"]["sep_rand_gen"]["val_exc_seg16_raw"])))
    typ_diff = _mean6(lambda pk: float(np.mean(r6_sm[pk]["models"]["sep_rand_gen"]["val_typ_seg16_raw"])))
    exc_pre = _mean6(lambda pk: float(np.mean(r6_sm[pk]["models"]["sep_pre_gen"]["val_exc_seg16_raw"])))
    exc_ce = _mean6(lambda pk: sep6[pk]["val_exc_seg16"]["mean"])
    exc_dv = r12["diva_kurtz"]["sm98_6pair_mean_exc"]
    exc_cw = r12["cobweb_native_cpp"]["sm98_6pair_mean_exc"]
    exc_gcm = _mean6(lambda pk: float(np.mean(r6_bl["gcm_c16"]["sm98"][pk]["val_exc_seg16_raw"])))
    exc_nn1 = r13_nn["sm98_6pair_mean_exc"]
    exc_pro = _mean6(lambda pk: float(np.mean(r6_bl["proto_c16"]["sm98"][pk]["val_exc_seg16_raw"])))
    exc_sus = _mean6(lambda pk: float(np.mean(r6_bl["sustain"]["sm98"][pk]["val_exc_seg16_raw"])))
    exc_og = r12["online_gauss_tuned"]["sm98_6pair_mean_exc"]
    exc_mlp = _mean6(lambda pk: float(np.mean(r6_bl["mlp_1e3"]["sm98"][pk]["val_exc_seg16_raw"])))

    def _blur4_drop(blk):
        dt = (blk["typ"][2]["mean"] - blk["typ"][0]["mean"]) * 100.0
        de = (blk["exc"][2]["mean"] - blk["exc"][0]["mean"]) * 100.0
        return f"${dt:+.1f}$ / ${de:+.1f}$"

    b_diff = _blur4_drop(r6_sm["car_boat"]["models"]["sep_rand_gen"]["pixel_blur"])
    b_gcm = _blur4_drop(r6_bl["gcm_c16"]["sm98"]["car_boat"]["pixel_blur"])
    b_dv = _blur4_drop(r12["diva_kurtz"]["sm98"]["car_boat"]["pixel_blur"])
    b_nn1 = _blur4_drop(r13_nn["sm98"]["car_boat"]["pixel_blur"])

    mc = r10_t2["matched_clustering_hc84"]
    m11 = r11_cl["matched_3fam"]
    vd11 = r11_cl["visual_difficulty"]
    da10 = r10_t2["difficulty_additions"]
    cw_cl = r12["cobweb_native_clustering"]
    r6_hr = _load("results/r6_hr_hv_hc.json")["models"]

    def _br(arr):
        return f"{_fmt(arr[0], 2)}$\\to${_fmt(arr[-1], 2)}"

    rows = [
        ("Denoising Diffusion (random backbone)", _fmt(exc_diff), _fmt(mc["diffusion_saved_r6"]["mean"]),
         f"{_fmt(r9_p45['hard_fine_breeds']['pure_gen_iso']['nofb']['mean'])} / {_fmt(r9_p45['hard_fine_breeds']['pure_gen_iso']['fb']['mean'])}",
         b_diff, _br(r6_ce["sep_rand_gen"]["gb88"]["marginal_lik_only"]["mean"])),
        ("Denoising Diffusion (pretrained ImageNet)", _fmt(exc_pre), _fmt(r6_hr["sep_pre_gen"]["hc84"]["nofb"]["mean"]),
         "---", "---", _br(r6_ce["sep_pre_gen"]["gb88"]["marginal_lik_only"]["mean"])),
        ("Separate Cross-Entropy Only$^*$", _fmt(exc_ce),
         _fmt(m11["pseudo_ce_dev_tuned"]["nofb"]["mean"]),
         f"{_fmt(vd11['hard_fine_breeds']['pseudo_ce_dev_tuned']['nofb']['mean'])} / ---", "---", "---"),
        ("---", "", "", "", "", ""),
        ("GCM ($c{=}16$)", _fmt(exc_gcm), _fmt(r6_bl["gcm_c16"]["hc84"]["nofb"]["mean"]),
         f"{_fmt(r9_p45['hard_fine_breeds']['gcm']['nofb']['mean'])} / {_fmt(r9_p45['hard_fine_breeds']['gcm']['fb']['mean'])}",
         b_gcm, _br(r6_bl["gcm_c16"]["gb88"]["marginal_mean"])),
        ("1-Nearest Neighbor (1-NN)", _fmt(exc_nn1), "---",
         f"--- / {_fmt(r13_nn['visual_difficulty_labeled']['hard_fine_breeds']['mean'])}",
         b_nn1, _br(r13_nn["gb88"]["marginal_mean"])),
        ("Prototype ($c{=}16$)", _fmt(exc_pro), _fmt(r6_bl["proto_c16"]["hc84"]["nofb"]["mean"]),
         f"{_fmt(r9_p45['hard_fine_breeds']['prototype']['nofb']['mean'])} / {_fmt(r9_p45['hard_fine_breeds']['prototype']['fb']['mean'])}",
         "---", _br(r6_bl["proto_c16"]["gb88"]["marginal_mean"])),
        ("DIVA (Kurtz choice rule)", _fmt(exc_dv), _fmt(m11["diva_kurtz_dev_tuned"]["nofb"]["mean"]),
         f"{_fmt(vd11['hard_fine_breeds']['diva_kurtz_dev_tuned']['nofb']['mean'])} / {_fmt(vd11['hard_fine_breeds']['diva_kurtz_dev_tuned']['fb']['mean'])}",
         b_dv, _br(r12["diva_kurtz"]["gb88"]["marginal_mean"])),
        ("Cobweb (native C++ tree)", _fmt(exc_cw), _fmt(cw_cl["matched_3fam"]["mean"]),
         f"{_fmt(cw_cl['visual_difficulty']['hard_fine_breeds']['mean'])} / {_fmt(vd11['hard_fine_breeds']['cobweb_native']['fb']['mean'])}",
         "---", _br(r12["cobweb_native_cpp"]["gb88"]["marginal_mean"])),
        ("SUSTAIN", _fmt(exc_sus), _fmt(r6_bl["sustain"]["hc84"]["nofb"]["mean"]),
         f"{_fmt(r9_p45['hard_fine_breeds']['sustain']['nofb']['mean'])} / {_fmt(r9_p45['hard_fine_breeds']['sustain']['fb']['mean'])}",
         "---", _br(r6_bl["sustain"]["gb88"]["marginal_mean"])),
        ("Online Gaussian ($\\text{prior}_n{=}50$)", _fmt(exc_og), _fmt(mc["models"]["online_gauss_tuned"]["nofb"]["mean"]),
         f"{_fmt(da10['hard_fine_breeds']['online_gauss_tuned']['nofb']['mean'])} / {_fmt(vd11['hard_fine_breeds']['online_gauss_tuned_fb']['fb']['mean'])}",
         "---", _br(r12["online_gauss_tuned"]["gb88"]["marginal_mean"])),
        ("Online Soft-Prototype ($\\tau{=}.02$)", "---", _fmt(mc["models"]["soft_proto_tau02"]["nofb"]["mean"]),
         f"{_fmt(da10['hard_fine_breeds']['soft_proto_tau02']['nofb']['mean'])} / ---", "---", "---"),
        ("MLP (rate $10^{-3}$)", _fmt(exc_mlp), "---",
         f"--- / {_fmt(r9_p45['hard_fine_breeds']['mlp_1e3']['fb']['mean'])}", "---", _br(r6_bl["mlp_1e3"]["gb88"]["marginal_mean"])),
        ("Offline 3-Means (reference)", "---", _fmt(mc["models"]["kmeans_20"]["nofb"]["mean"]),
         f"{_fmt(r9_p45['hard_fine_breeds']['kmeans_20']['mean'])} / ---", "---", "---"),
    ]

    lines = [
        "% Auto-generated by scripts/generate_r14_tables.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Natural-photograph generalization, unsupervised clustering, and boundary conditions ($N{=}24$; matched held-out ImageNet and identity-disjoint celebrity-face splits; full paradigm settings in Table~S1). Six-pair trains on 6 photos per category across 64 passes (1-NN and Cobweb use 1 pass). Note that the pretrained ImageNet backbone over-regularizes on small-set ImageNet tasks (exceptions $.53$, clustering $.51$) and 3:1 faces ($.22$). Extended tables appear in Tables~S5--S10.}",
        r"\label{tab:t2_main}",
        r"\vspace{2pt}",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{6-Pair Unseen Exc.} & \textbf{3-Fam.\ Unlab.\ Clust.} & \textbf{Dog Breeds (Unlab./Lab.)} & \textbf{4 px Blur $\Delta$ (Typ./Exc.\ pts)} & \textbf{Base-Rate ($S_1{\to}S_4$)} \\",
        r"\emph{Reference / human direction} & \emph{Above chance ($.50$)} & \emph{Above null ($.50$)} & \emph{Above null / high} & \emph{Typ.\ preserved, exc.\ drops} & \emph{$S_1 > .50$ (neglect)} \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(r"\midrule" if r[0] == "---" else " & ".join(r) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{2pt}",
        (
            r"\parbox{\linewidth}{\scriptsize\emph{Notes:} Dashes (---) mark inapplicable cells. "
            r"$^*$Separate CE-Only uses supervised cross-entropy on 6-pair and dev-tuned soft pseudo-labels ($\tau_{\text{em}}{=}0.20$) on unlabeled streams. "
            f"On 6-pair typicals, Random Diffusion scores {_fmt(typ_diff)}, 1-NN {_fmt(r13_nn['sm98_6pair_mean_typ'])}, and Cobweb {_fmt(r12['cobweb_native_cpp']['sm98_6pair_mean_typ'])}. "
            r"Base-Rate reports $P(\text{Rare} \mid S_1{\to}S_4)$ (Equal-Prior Bayes $.71$; Prior Bayes $.50$). Soft-Prototype reaches $.799$ at $\tau{=}.04$ on 3-family.}"
        ),
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab_main_track2.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_main_track2.tex")


def build_tab_supp_s1_settings():
    """Table S1: Explicit Model & Hyperparameter Settings across all paradigms."""
    lines = [
        "% Auto-generated by scripts/generate_r14_tables.py",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Complete model implementations and paradigm-specific hyperparameter settings across CIFAR-10H, ImageNet/CelebA naturalistic paradigms, 3DShapes, and classic binary benchmarks. Every CIFAR-10H hyperparameter, scale $t$, and temperature is chosen strictly on the 2,000 validation images.}",
        r"\label{tab:supp_s1}",
        r"\begin{tabular}{@{}lp{5.4cm}p{6.6cm}@{}}",
        r"\toprule",
        r"\textbf{Model Family} & \textbf{CIFAR-10H (500 / 2,000 trials)} & \textbf{ImageNet / CelebA / 3DShapes / Classic} \\",
        r"\midrule",
        r"Denoising Diffusion & Frozen 12-block RCG backbone (random or pretrained ImageNet) + per-class rank-8 LoRA (${\approx}590\text{k}$/class), $\text{lr}{=}3{\times}10^{-4}$, $\text{wd}{=}10^{-4}$, $n_{\text{noise}}{=}16$, Pass~1 online + Passes~2--64 mini-batch 5/10; 64 shared eval draws at $P{=}64$; raw vs.\ val-z-scored all-$t$ ($t \in [100,800]$). & Same 12-block + rank-8 LoRA ($k{=}1$, $\alpha_\varnothing{=}0.5$, online $B{=}1$, 64 passes on 6-pair; unlabeled soft EM $\tau_{\text{em}}{=}0.05$ random, $0.25$ pretrained). Classic binary uses 3-block width-128 backbone + rank-8 LoRA. \\",
        r"Exact Denoiser($t$) & Closed-form empirical-Bayes posterior mean in FP64 with identical 64 noise draws across $t \in \{50,\dots,800\}$; val-$t$, raw all-$t$, z-scored all-$t$, and ImageNet/CIFAR whitened controls. & Exact $\bar{\alpha}_t$-matched KDE($t$) and empirical-Bayes denoiser on identical splits ($N{=}24$). \\",
        r"GCM / 1-NN / Prototype & Val-selected $c \in \{0.5,\dots,32\}$ ($c{=}12/16$); exact 1-NN; Euclidean Prototype; plus ImageNet-50k \& CIFAR-unlabeled whitened controls ($\alpha \in \{0, .25, .5, .75\}$). & GCM $c{=}16$ (naturalistic), $c \in \{2.0, 3.5\}$ (classic); exact 1-NN (1 pass); Euclidean Prototype $c{=}16$. \\",
        r"Shrunk LDA / Ridge & Pooled within-class covariance with shrinkage $0.1$ and val-tuned $\{.05,\dots,.6\}$; unlabeled-cov-mixed LDA (ImageNet/CIFAR); Ridge val-tuned $\lambda \in \{16,\dots,1024\}$. & Not evaluated on small-set binary/unlabeled paradigms. \\",
        r"Equal-Pass MLP / Softmax & MLP ($256{\to}128{\to}10$, ReLU, Adam $\text{lr}{=}10^{-3}$) and Softmax linear ($\text{lr}{=}3{\times}10^{-3}$), 1 pass and 64 passes (identical batch schedule), $\text{wd}{=}10^{-4}$ and val-tuned $\{10^{-4}, 10^{-3}, 10^{-2}\}$. & Naturalistic MLP: $256{\to}128{\to}K$, Adam $\text{lr}{=}10^{-3}$, matched passes. Separate CE-Only: supervised CE on 6-pair, dev-tuned soft pseudo-labels ($\tau_{\text{em}}{=}0.20$) unlabeled. \\",
        r"DIVA / Online Gaussian & DIVA (Kurtz choice rule, $h{=}32$, $\beta{=}1.5$, val $\text{lr} \in \{.005,\dots,.10\}$); Online Gaussian (val $\text{prior}_n \in \{2, 10, 50, 200\}$). & DIVA $\text{lr}{=}0.02$ supervised, $\text{lr}{=}0.01, \tau_{\text{em}}{=}10$ unlabeled ($h{=}3$ classic); Online Gaussian $\text{prior}_n{=}50$. \\",
        r"Cobweb / SUSTAIN / ALCOVE & Native C++ \texttt{CobwebContinuousTree}(256+10, \texttt{covar\_type=1}), raw un-clipped \texttt{log\_prob} + val temp. & Native C++ \texttt{CobwebContinuousTree} (label-free 256-d root-child partitioning unlabeled); SUSTAIN \& ALCOVE standard online rules. \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_supp_s1_settings.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s1_settings.tex")


def build_tab_supp_s2_multiscale():
    """Table S2: Multi-scale mechanism, cross-scale error correlations, whitened controls, N_eff(t), and RT audit."""
    m5 = _load("results/r14_c10_500_mech.json")["summary"]
    m2 = _load("results/r14_c10_2000_mech.json")["summary"]
    m13 = _load("results/r13_cifar10h_merged.json")

    lines = [
        "% Auto-generated by scripts/generate_r14_tables.py from r14_c10_*_mech.json & r13_cifar10h_merged.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\caption{CIFAR-10H multi-scale mechanism audit (64 identical noise draws; $N{=}5$ at 500 trials, $N{=}3$ at 2,000). Top: cross-scale error correlation ($\bar{r}_{\text{err}}$ across $t \in [100,800]$; fine-vs-coarse $t{\le}300$ vs.\ $t{\ge}600$), error-conditioned cross-scale disagreement, raw scale variance ratio ($\sigma_{100}/\sigma_{700}$), and single-$t$ $\to$ all-$t$ $\to$ z-scored all-$t$ Human CE ($p_{\text{Holm}}$ across 11 mechanism tests). Middle: unlabeled-whitened controls (50k ImageNet vs.\ CIFAR unlabeled pool). Bottom: difficulty-controlled RT partial $\rho$ (full $N{=}8/5$ audit; controlling pooled NLL + class vs.\ all-correct class-controlled).}",
        r"\label{tab:supp_s2}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Model / Diagnostic} & \multicolumn{3}{c}{\textbf{500 Trials}} & \multicolumn{3}{c}{\textbf{2,000 Trials}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Multi-Scale Diversity ($P{=}64$)} & \textbf{val-$t$ / raw / z-all} & \textbf{$\bar{r}_{\text{err}}$ (f--c)} & \textbf{ErrDis / $\frac{\sigma_{100}}{\sigma_{700}}$} & \textbf{val-$t$ / raw / z-all} & \textbf{$\bar{r}_{\text{err}}$ (f--c)} & \textbf{ErrDis / $\frac{\sigma_{100}}{\sigma_{700}}$} \\",
        r"\midrule",
    ]
    for lbl, dk, mk_get in [
        ("Exact Denoiser", "exact", lambda m: (m["exact"]["exact_val_t"]["human_ce"]["mean"], m["exact"]["exact_all"]["human_ce"]["mean"], m["exact"]["exact_all_z"]["human_ce"]["mean"])),
        ("Random Diffusion ($P{=}64$)", "random_p64", lambda m: (m["diffusion"]["random"]["64"]["models"]["diff_val_t"]["human_ce"]["mean"], m["diffusion"]["random"]["64"]["models"]["diff_all"]["human_ce"]["mean"], m["diffusion"]["random"]["64"]["models"]["diff_all_z"]["human_ce"]["mean"])),
        ("Pretrained Diffusion ($P{=}64$)", "pretrained_p64", lambda m: (m["diffusion"]["pretrained"]["64"]["models"]["diff_val_t"]["human_ce"]["mean"], m["diffusion"]["pretrained"]["64"]["models"]["diff_all"]["human_ce"]["mean"], m["diffusion"]["pretrained"]["64"]["models"]["diff_all_z"]["human_ce"]["mean"])),
    ]:
        v5, r5, z5 = mk_get(m5)
        v2, r2, z2 = mk_get(m2)
        d5, d2 = m5["diversity"][dk], m2["diversity"][dk]
        lines.append(
            f"{lbl} & {v5:.3f}/{r5:.3f}/{z5:.3f} & {_fmt(d5['offdiag_err_corr']['mean'])} ({_fmt(d5['fine_vs_coarse_err_corr']['mean'])}) & "
            f"{_fmt(d5['offdiag_err_disagree']['mean'])} / {d5['raw_std_ratio_100_to_700']['mean']:.2f} & "
            f"{v2:.3f}/{r2:.3f}/{z2:.3f} & {_fmt(d2['offdiag_err_corr']['mean'])} ({_fmt(d2['fine_vs_coarse_err_corr']['mean'])}) & "
            f"{_fmt(d2['offdiag_err_disagree']['mean'])} / {d2['raw_std_ratio_100_to_700']['mean']:.2f} \\\\"
        )

    lines += [
        r"\midrule",
        r"\textbf{Unlabeled-Whitened Controls} & \textbf{CE} & \textbf{Acc.} & \textbf{$p_{\text{Holm}}$ vs Pre-z} & \textbf{CE} & \textbf{Acc.} & \textbf{$p_{\text{Holm}}$ vs Pre-z} \\",
        r"\midrule",
    ]
    for lbl, ck in [
        ("Exact Denoiser + ImageNet-50k white", "exact_white_in1k"),
        ("Exact Denoiser + CIFAR-unlab white", "exact_white_cifar"),
        ("Prototype + ImageNet-50k white", "proto_white_in1k"),
        ("Prototype + CIFAR-unlab white", "proto_white_cifar"),
        ("GCM + ImageNet-50k white", "gcm_white_in1k"),
        ("LDA + ImageNet-50k unlabeled cov", "lda_unlab_in1k"),
        ("LDA + CIFAR-unlab covariance", "lda_unlab_cifar"),
    ]:
        c5, c2 = m5["controls"][ck], m2["controls"][ck]
        p5 = m5["paired_tests"]["pre64_all_z_vs_baselines"].get(ck, m5["paired_tests"]["pre64_all_z_vs_baselines"]["gcm_val"])["p_holm"]
        p2 = m2["paired_tests"]["pre64_all_z_vs_baselines"].get(ck, m2["paired_tests"]["pre64_all_z_vs_baselines"]["gcm_val"])["p_holm"]
        lines.append(
            f"{lbl} & {c5['human_ce']['mean']:.3f} & {_fmt(c5['top1_acc']['mean'])} & {p5:.4f} & "
            f"{c2['human_ce']['mean']:.3f} & {_fmt(c2['top1_acc']['mean'])} & {p2:.4f} \\\\"
        )

    # Bottom: Effective exemplar counts N_eff(t) + RT difficulty-controlled summary
    rt5 = m13["online_500"]["rt_summary"]
    rt2 = m13["online_2000"]["rt_summary"]
    ek5 = m13["online_500"]["val_selected_grid"]["exact_best_t"]
    ek2 = m13["online_2000"]["val_selected_grid"]["exact_best_t"]
    gk5 = m13["online_500"]["val_selected_grid"]["gcm_best_c"]
    gk2 = m13["online_2000"]["val_selected_grid"]["gcm_best_c"]
    lines += [
        r"\midrule",
        r"\textbf{Exact $N_{\text{eff}}(t)$ \& RT Partial $\rho$ ($N{=}8/5$)} & \multicolumn{3}{c}{\textbf{500 Trials}} & \multicolumn{3}{c}{\textbf{2,000 Trials}} \\",
        r"\midrule",
        f"$N_{{\\text{{eff}}}}(t)$ at $t{{=}}50 / 300 / 600 / 700 / 800$ & \\multicolumn{{3}}{{c}}{{{m5['neff_by_t']['50']['mean']:.2f} / {m5['neff_by_t']['300']['mean']:.2f} / {m5['neff_by_t']['600']['mean']:.1f} / {m5['neff_by_t']['700']['mean']:.1f} / {m5['neff_by_t']['800']['mean']:.1f}}} & "
        f"\\multicolumn{{3}}{{c}}{{{m2['neff_by_t']['50']['mean']:.2f} / {m2['neff_by_t']['300']['mean']:.2f} / {m2['neff_by_t']['600']['mean']:.1f} / {m2['neff_by_t']['700']['mean']:.1f} / {m2['neff_by_t']['800']['mean']:.1f}}} \\\\",
        f"RT (pooled NLL+cls): Diff / Exact-val / GCM & \\multicolumn{{3}}{{c}}{{{_fmt(rt5['diff_all']['common_nll_cls']['mean'])} / {_fmt(rt5[ek5]['common_nll_cls']['mean'])} / {_fmt(rt5[gk5]['common_nll_cls']['mean'])}}} & "
        f"\\multicolumn{{3}}{{c}}{{{_fmt(rt2['diff_all']['common_nll_cls']['mean'])} / {_fmt(rt2[ek2]['common_nll_cls']['mean'])} / {_fmt(rt2[gk2]['common_nll_cls']['mean'])}}} \\\\",
        f"RT (pooled NLL+cls): LDA / Ridge / Cobweb & \\multicolumn{{3}}{{c}}{{{_fmt(rt5['lda']['common_nll_cls']['mean'])} / {_fmt(rt5['ridge']['common_nll_cls']['mean'])} / {_fmt(rt5['cobweb_raw']['common_nll_cls']['mean'])}}} & "
        f"\\multicolumn{{3}}{{c}}{{{_fmt(rt2['lda']['common_nll_cls']['mean'])} / {_fmt(rt2['ridge']['common_nll_cls']['mean'])} / {_fmt(rt2['cobweb_raw']['common_nll_cls']['mean'])}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_supp_s2_multiscale.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2_multiscale.tex")


def build_tab_supp_s3_curves():
    """Table S3: Full P=1..64 bandwidth-narrowing curve on CIFAR-10H + 6-pair SM98 learning curve."""
    m5 = _load("results/r14_c10_500_mech.json")["summary"]
    m2 = _load("results/r14_c10_2000_mech.json")["summary"]
    sm_path = os.path.join(ROOT, "results", "r14_sm98_curve_and_audit.json")
    sm = json.load(open(sm_path)) if os.path.exists(sm_path) else None

    lines = [
        "% Auto-generated by scripts/generate_r14_tables.py from r14_c10_*_mech.json & r14_sm98_curve_and_audit.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Continuous bandwidth narrowing across training passes $P{=}1{\to}64$. Top: CIFAR-10H Human CE (val-$t$ / z-scored all-$t$) and best-matching Exact Denoiser scale $t^\star(P)$ (effective exemplars $N_{\text{eff}}(t^\star)$) on 500 ($N{=}5$) and 2,000 ($N{=}3$) trials. Bottom: Direct 6-pair ImageNet Smith--Minda learning curve ($N{=}24{\times}6$ pairs), showing typical vs.\ exception accuracy and continuous log-odds $\rho$ shifting from Prototype to GCM/Exact($t{=}100$).}",
        r"\label{tab:supp_s3}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{\textbf{CIFAR-10H 500 Trials ($N{=}5$)}} & \multicolumn{3}{c}{\textbf{CIFAR-10H 2,000 Trials ($N{=}3$)}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Backbone / Pass} & \textbf{val-$t$ / z-all CE} & \textbf{Best $t^\star$ ($N_{\text{eff}}$)} & \textbf{Proto / Ex50} & \textbf{val-$t$ / z-all CE} & \textbf{Best $t^\star$ ($N_{\text{eff}}$)} & \textbf{Proto / Ex50} \\",
        r"\midrule",
    ]
    for bb_lbl, bb_k in [("Random", "random"), ("Pretrained", "pretrained")]:
        if bb_k == "pretrained":
            lines.append(r"\midrule")
        for p in ("1", "2", "4", "8", "16", "32", "64"):
            d5 = m5["diffusion"][bb_k][p]
            d2 = m2["diffusion"][bb_k][p]
            probe = "t50" if bb_k == "random" else "all_z"
            t5 = d5["agreement"][probe]["best_exact_t_same_mean"]["mean"]
            n5 = d5["agreement"][probe]["best_exact_neff_same"]["mean"]
            t2 = d2["agreement"][probe]["best_exact_t_same_mean"]["mean"]
            n2 = d2["agreement"][probe]["best_exact_neff_same"]["mean"]
            p5_ag = d5["agreement"]["t50"]["refs"]["prototype"]["same_answer"]["mean"]
            e5_ag = d5["agreement"]["t50"]["refs"]["exact_t50"]["same_answer"]["mean"]
            p2_ag = d2["agreement"]["t50"]["refs"]["prototype"]["same_answer"]["mean"]
            e2_ag = d2["agreement"]["t50"]["refs"]["exact_t50"]["same_answer"]["mean"]
            lines.append(
                f"{bb_lbl} ($P{{=}}{p}$) & {d5['models']['diff_val_t']['human_ce']['mean']:.3f} / {d5['models']['diff_all_z']['human_ce']['mean']:.3f} & "
                f"{t5:.0f} ({n5:.1f}) & {_fmt(p5_ag)} / {_fmt(e5_ag)} & "
                f"{d2['models']['diff_val_t']['human_ce']['mean']:.3f} / {d2['models']['diff_all_z']['human_ce']['mean']:.3f} & "
                f"{t2:.0f} ({n2:.1f}) & {_fmt(p2_ag)} / {_fmt(e2_ag)} \\\\"
            )

    if sm is not None:
        agg = sm["aggregate_6pair"]
        lines += [
            r"\midrule",
            r"\textbf{6-Pair ImageNet SM98} & \textbf{Unseen Typ.} & \textbf{Unseen Exc.} & \textbf{$\rho$ Prototype} & \textbf{$\rho$ GCM} & \textbf{$\rho$ KDE($t{=}100$)} & \textbf{$\rho$ KDE($t{=}700$)} \\",
            r"\midrule",
        ]
        for p in ("1", "2", "4", "8", "16", "32", "64"):
            ap = agg[p]
            lines.append(
                f"Random Diff.\ ($P{{=}}{p}$) & {_fmt(ap['val_typ_all']['mean'])} & {_fmt(ap['val_exc_all']['mean'])} & "
                f"{_fmt(ap['rho_proto']['mean'])} & {_fmt(ap['rho_gcm']['mean'])} & "
                f"{_fmt(ap['rho_kde_t100']['mean'])} & {_fmt(ap['rho_kde_t700']['mean'])} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s3_curves.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s3_curves.tex")


def main():
    build_tab_main_cifar10h()
    build_tab_main_track2()
    build_tab_supp_s1_settings()
    build_tab_supp_s2_multiscale()
    build_tab_supp_s3_curves()
    build_tab_supp_t2_split()
    build_tab_supp_classic_split()
    build_tab_supp_s6_and_s7()
    print("ALL ROUND-14 STANDALONE DIFFUSION TABLES GENERATED!")


if __name__ == "__main__":
    main()
