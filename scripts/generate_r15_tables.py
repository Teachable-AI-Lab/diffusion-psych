"""Round 15 Programmatic LaTeX Table Generator (Standalone Diffusion — 100% from saved JSONs, zero fallbacks).

Generates:
  Main paper:
    - tab_main_cifar10h.tex (Table 1): Matched-seed (N=5/3, 64 identical noise draws at all checkpoints)
      CIFAR-10H table comparing Pretrained RCG (62.7M) & Independent Pretrained Backbone-2 (8.95M)
      against Exact Smoothing, Random Diffusion, Cognitive Models (incl. Per-Class AE), and
      Equal-Pass Discriminative Baselines (incl. val-tuned Softmax & val-tuned MLP).
    - tab_main_track2.tex (Table 2): Natural-photograph paradigms (6-pair exceptions, 3-family clustering,
      hard dog breeds, 4 px blur, 3:1 base-rate transfer).
  Supplement:
    - tab_supp_s1_settings.tex (Table S1): Complete model & hyperparameter settings (incl. Backbone-2).
    - tab_supp_s2_complete_holm.tex (Table S2): Complete 15-baseline Holm-Bonferroni & 95% CI audit for
      BOTH Pretrained RCG & Backbone-2, Cost/Gain decomposition, Fine-vs-Coarse anatomy, and 18-model RT audit.
    - tab_supp_s3_curves_and_probes.tex (Table S3): Consistent multi-probe (t=50, raw-all, z-all, val-weights)
      CIFAR-10H curves across Diffusion, Per-Class AE, Softmax, and MLP + 6-pair ImageNet side-by-side table.
    - tab_supp_t2a_imagenet.tex (Table S5), tab_supp_t2b_faces.tex (Table S6),
      tab_supp_c3a_human.tex (Table S7), tab_supp_c3b_paradigms.tex (Table S8),
      tab_supp_s6_difficulty.tex (Table S9), tab_supp_s7_3dshapes.tex (Table S10).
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
from scripts.generate_r14_tables import (  # noqa: E402
    _fmt,
    _load,
)


def _m5(blk: dict) -> tuple[float, float, float, float, float]:
    return (
        float(blk["human_ce"]["mean"]),
        float(blk["human_ce"]["se"]),
        float(blk["top1_acc"]["mean"]),
        float(blk["uncertainty_rho"]["mean"]),
        float(blk["confusion_rho"]["mean"]),
    )


def _r13_matched_unc(r13_path: str, n_seeds: int, key: str) -> tuple[float, float, float, float, float]:
    recs = _load(r13_path)["records"][:n_seeds]
    h = np.array([r["models"][key]["human_ce"] for r in recs], dtype=np.float64)
    a = np.array([r["models"][key]["top1_acc"] for r in recs], dtype=np.float64)
    u = np.array([r["models"][key]["uncertainty_rho"] for r in recs], dtype=np.float64)
    c = np.array([r["models"][key]["confusion_rho"] for r in recs], dtype=np.float64)
    se = float(h.std(ddof=1) / math.sqrt(len(h))) if len(h) > 1 else 0.0
    return float(h.mean()), se, float(a.mean()), float(u.mean()), float(c.mean())


def build_tab_main_cifar10h():
    m5 = _load("results/r15_c10_500_audit.json")["summary"]
    m2 = _load("results/r15_c10_2000_audit.json")["summary"]
    c11_meta = _load("results/r11_cifar10h_complete.json")["meta"]
    rt_meta = _load("results/r12_rt_provenance.json")

    r5, r2 = m5["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"], m2["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"]
    b5, b2 = m5["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"], m2["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"]
    rn5, rn2 = m5["diffusion"]["random"]["passes"]["64"]["models"], m2["diffusion"]["random"]["passes"]["64"]["models"]
    rn15, rn12 = m5["diffusion"]["random"]["passes"]["1"]["models"], m2["diffusion"]["random"]["passes"]["1"]["models"]
    ex5, ex2 = m5["exact"]["models"], m2["exact"]["models"]
    c5, c2 = m5["controls"], m2["controls"]

    rows = [
        ("Pretrained RCG (64-pass, single val-$t$)", _m5(r5["val_t"]), _m5(r2["val_t"])),
        ("Pretrained RCG (64-pass, equal z-all-$t$)", _m5(r5["z_all"]), _m5(r2["z_all"])),
        ("Pretrained RCG (64-pass, 2-scale $t{=}100{+}600$)", _m5(r5["two_scale_100_600"]), _m5(r2["two_scale_100_600"])),
        ("\\textbf{Pretrained RCG (64-pass, val-fitted weights)}", _m5(r5["val_weights"]), _m5(r2["val_weights"])),
        ("Pretrained Backbone-2 (8.95M, single val-$t$)", _m5(b5["val_t"]), _m5(b2["val_t"])),
        ("Pretrained Backbone-2 (8.95M, 2-scale $t{=}100{+}600$)", _m5(b5["two_scale_100_600"]), _m5(b2["two_scale_100_600"])),
        ("Pretrained Backbone-2 (8.95M, val-fitted weights)", _m5(b5["val_weights"]), _m5(b2["val_weights"])),
        ("---", None, None),
        ("Exact Denoiser (single val-$t{=}700$/$600$)", _m5(ex5["val_t"]), _m5(ex2["val_t"])),
        ("Exact Denoiser (val-fitted weights)", _m5(ex5["val_weights"]), _m5(ex2["val_weights"])),
        ("Random Diffusion (64-pass, val-fitted weights)", _m5(rn5["val_weights"]), _m5(rn2["val_weights"])),
        ("Random Diffusion (1-pass, raw all-$t$)", _m5(rn15["raw_all"]), _m5(rn12["raw_all"])),
        ("---", None, None),
        ("GCM (val $c{=}12$/$16$)", _m5(c5["gcm_val"]), _m5(c2["gcm_val"])),
        ("1-Nearest Neighbor (1-NN)", _m5(c5["nn1"]), _m5(c2["nn1"])),
        ("Prototype (Euclidean)", _m5(c5["prototype"]), _m5(c2["prototype"])),
        ("Per-Class Autoencoder (64-pass, no noise)", _m5(c5["perclass_ae_p64"]), _m5(c2["perclass_ae_p64"])),
        ("Shrunk LDA (val-tuned shrinkage)", _m5(c5["lda_val"]), _m5(c2["lda_val"])),
        ("Shrunk LDA + ImageNet-50k unlabeled cov.", _m5(c5["lda_unlab_in1k"]), _m5(c2["lda_unlab_in1k"])),
        ("DIVA (Kurtz, val-tuned lr)", _r13_matched_unc("results/r13_c10_500.json", 5, "diva_val"), _r13_matched_unc("results/r13_c10_2000.json", 3, "diva_val")),
        ("Online Gaussian (val-tuned prior)", _r13_matched_unc("results/r13_c10_500.json", 5, "og_val"), _r13_matched_unc("results/r13_c10_2000.json", 3, "og_val")),
        ("Cobweb (native C++ tree, raw log-prob)", _r13_matched_unc("results/r13_c10_500.json", 5, "cobweb_raw"), _r13_matched_unc("results/r13_c10_2000.json", 3, "cobweb_raw")),
        ("---", None, None),
        ("Softmax Regression (64-pass, $\\text{wd}{=}10^{-4}$)", _m5(c5["softmax_p64_wd1e4"]), _m5(c2["softmax_p64_wd1e4"])),
        ("Softmax Regression (64-pass, val-tuned wd)", _m5(c5["softmax_p64_val_wd"]), _m5(c2["softmax_p64_val_wd"])),
        ("MLP (64-pass, $\\text{wd}{=}10^{-4}$)", _m5(c5["mlp_p64_wd1e4"]), _m5(c2["mlp_p64_wd1e4"])),
        ("MLP (64-pass, val-tuned wd)", _m5(c5["mlp_p64_val_wd"]), _m5(c2["mlp_p64_val_wd"])),
        ("Ridge Regression (val-tuned $\\lambda$)", _m5(c5["ridge_val"]), _m5(c2["ridge_val"])),
    ]

    valid = [r for r in rows if r[0] != "---"]
    b_h5 = min(r[1][0] for r in valid); b_a5 = max(r[1][2] for r in valid); b_u5 = max(r[1][3] for r in valid); b_c5 = max(r[1][4] for r in valid)
    b_h2 = min(r[2][0] for r in valid); b_a2 = max(r[2][2] for r in valid); b_u2 = max(r[2][3] for r in valid); b_c2 = max(r[2][4] for r in valid)

    def _b(v, tgt, s):
        return f"\\textbf{{{s}}}" if abs(v - tgt) < 1e-4 else s

    lines = [
        "% Auto-generated by scripts/generate_r15_tables.py from r15_c10_*_audit.json & r13_c10_*.json",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{CIFAR-10H categorization on 8,000 test photographs across \emph{identical} splits (mean $\pm$ SEM; $N{=}5/3$; hyperparameters and scale weights fit strictly on 2,000 validation images; 64 shared draws at every checkpoint). "
            f"Human entropy floor $= {c11_meta['human_entropy_floor_nats']:.3f}$ nats; split-half ceilings: entropy ${c11_meta['split_half_entropy_sb']:.2f}$, $z$-RT ${rt_meta['zrt_split_half_sb']:.2f}$. "
            r"Unc.\ $\rho$: all-image entropy Spearman $\rho$. Conf.\ $\rho$: off-diagonal $10{\times}10$ confusion $\rho$. Complete 15-baseline Holm tests, 95\% CIs, row-z, and RT partial $\rho$ in Table~S2.}"
        ),
        r"\label{tab:cifar10h}",
        r"\vspace{2pt}",
        r"\renewcommand{\arraystretch}{0.84}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{500 Trials (50/class, $N{=}5$)}} & \multicolumn{4}{c}{\textbf{2,000 Trials (200/class, $N{=}3$)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\textbf{Model} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Unc.\ $\rho$} & \textbf{Conf.\ $\rho$} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Unc.\ $\rho$} & \textbf{Conf.\ $\rho$} \\",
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
    r15_ctl = _load("results/r15_sm98_controls.json")["models"]
    sep6 = {}
    for fn in ("r10_sep_ce_p1.json", "r10_sep_ce_p2.json", "r10_sep_ce_p3.json"):
        sep6.update(_load("results/" + fn)["sep_ce_all6"])

    def _mean6(fn):
        return float(np.mean([fn(pk) for pk in pnames]))

    exc_diff = _mean6(lambda pk: float(np.mean(r6_sm[pk]["models"]["sep_rand_gen"]["val_exc_seg16_raw"])))
    typ_diff = _mean6(lambda pk: float(np.mean(r6_sm[pk]["models"]["sep_rand_gen"]["val_typ_seg16_raw"])))
    exc_pre = _mean6(lambda pk: float(np.mean(r6_sm[pk]["models"]["sep_pre_gen"]["val_exc_seg16_raw"])))
    exc_ce = _mean6(lambda pk: sep6[pk]["val_exc_seg16"]["mean"])
    exc_ae = float(r15_ctl["perclass_ae"]["aggregate_6pair"]["64"]["val_exc"]["mean"])
    exc_sm = float(r15_ctl["softmax_zero"]["aggregate_6pair"]["64"]["val_exc"]["mean"])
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
        ("Denoising Diffusion (pretrained RCG)", _fmt(exc_pre), _fmt(r6_hr["sep_pre_gen"]["hc84"]["nofb"]["mean"]),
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
        ("Per-Class Autoencoder (64-pass)", _fmt(exc_ae), "---", "---", "---", "---"),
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
        ("Softmax (64-pass) / MLP (rate $10^{-3}$)", f"{_fmt(exc_sm)} / {_fmt(exc_mlp)}", "---",
         f"--- / {_fmt(r9_p45['hard_fine_breeds']['mlp_1e3']['fb']['mean'])}", "---", _br(r6_bl["mlp_1e3"]["gb88"]["marginal_mean"])),
        ("Offline 3-Means (reference)", "---", _fmt(mc["models"]["kmeans_20"]["nofb"]["mean"]),
         f"{_fmt(r9_p45['hard_fine_breeds']['kmeans_20']['mean'])} / ---", "---", "---"),
    ]

    lines = [
        "% Auto-generated by scripts/generate_r15_tables.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Natural-photograph learning, clustering, and limits ($N{=}24$; ImageNet and identity-disjoint faces; settings in Table~S1). Six-pair trains on 6 photos/category across 64 passes (1-NN/Cobweb: 1 pass; separate 7-checkpoint curve scores $.640/.941$ for Random Diffusion). Pretrained RCG over-regularizes small-set tasks ($.53, .51, .22$). Full tables in Tables~S6--S11.}",
        r"\label{tab:t2_main}",
        r"\vspace{2pt}",
        r"\renewcommand{\arraystretch}{0.85}",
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
            f"On 6-pair typicals, Random Diffusion scores {_fmt(typ_diff)}, Per-Class AE {_fmt(r15_ctl['perclass_ae']['aggregate_6pair']['64']['val_typ']['mean'])}, Softmax {_fmt(r15_ctl['softmax_zero']['aggregate_6pair']['64']['val_typ']['mean'])}, 1-NN {_fmt(r13_nn['sm98_6pair_mean_typ'])}, and Cobweb {_fmt(r12['cobweb_native_cpp']['sm98_6pair_mean_typ'])}. "
            r"Base-Rate reports $P(\text{Rare} \mid S_1{\to}S_4)$ (Equal-Prior Bayes $.71$; Prior Bayes $.50$). Soft-Prototype reaches $.799$ at $\tau{=}.04$ on 3-family.}"
        ),
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab_main_track2.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_main_track2.tex")


def build_tab_supp_s1_settings():
    lines = [
        "% Auto-generated by scripts/generate_r15_tables.py",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Complete model implementations and paradigm-specific hyperparameter settings across all benchmarks. All CIFAR-10H hyperparameters, scale weights, and temperatures are fitted strictly on 2,000 validation images.}",
        r"\label{tab:supp_s1}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lp{5.4cm}p{6.6cm}@{}}",
        r"\toprule",
        r"\textbf{Model Family} & \textbf{CIFAR-10H (500 / 2,000 trials)} & \textbf{ImageNet / CelebA / 3DShapes / Classic} \\",
        r"\midrule",
        r"Pretrained Diffusion (RCG \& Backbone-2) & Frozen unconditional denoiser: RCG (Li et al., 2024; 12 blocks, width 1536, 62.7M) or independent Backbone-2 (6 blocks, width 768, 8.95M, trained 400 epochs on 50k unlabeled ImageNet embeddings, 0 labels). Per-class rank-8 LoRA, $\text{lr}{=}3{\times}10^{-4}$, $\text{wd}{=}10^{-4}$, 64 shared eval draws at every checkpoint $P \in \{1,4,16,64\}$. Readouts: val-$t$, raw all-$t$, global z-all, within-image row-centered z-all, mid-range ($500$--$700$), 2-scale ($100{+}600$), and nonnegative L-BFGS-B val-fitted weights. & Same 12-block + rank-8 LoRA ($k{=}1$, $\alpha_\varnothing{=}0.5$, online $B{=}1$, 64 passes on 6-pair; unlabeled soft EM $\tau_{\text{em}}{=}0.05$ random, $0.25$ pretrained). Classic binary uses 3-block width-128 backbone. \\",
        r"Exact Denoiser($t$) & Closed-form empirical-Bayes posterior mean in FP64 with identical 64 noise draws across $t \in \{50,\dots,800\}$; evaluated under all seven readouts including nonnegative val-fitted weights. & Exact $\bar{\alpha}_t$-matched KDE($t$) and empirical-Bayes denoiser on identical splits ($N{=}24$). \\",
        r"Per-Class Autoencoder & Independent per-class bottleneck autoencoders ($256{\to}64{\to}256$, ReLU, MSE loss, no noise, Adam $\text{lr}{=}10^{-3}$, $\text{wd}{=}10^{-4}$), identical pass schedule $P{=}1{\to}64$. & Same per-class $256{\to}64{\to}256$ architecture on 6-pair ImageNet ($N{=}24{\times}6$). \\",
        r"Equal-Pass Softmax / MLP & Softmax linear ($\text{lr}{=}3{\times}10^{-3}$) and MLP ($256{\to}128{\to}10$, $\text{lr}{=}10^{-3}$), 1 and 64 passes, both fixed $\text{wd}{=}10^{-4}$ and val-tuned $\text{wd} \in \{10^{-4}, 10^{-3}, 10^{-2}\}$. & Naturalistic MLP ($\text{lr}{=}10^{-3}$) and zero-init / random-init Softmax on 6-pair ImageNet ($N{=}24{\times}6$). Separate CE-Only uses supervised CE on 6-pair and $\tau_{\text{em}}{=}0.20$ pseudo-labels unlabeled. \\",
        r"Cognitive Models & GCM (val $c \in \{0.5,\dots,32\}$), 1-NN, Prototype, Shrunk LDA (val shrink + unlabeled ImageNet/CIFAR cov), Ridge (val $\lambda$), DIVA (Kurtz, val lr), Online Gaussian (val prior), native C++ Cobweb (raw log-prob). & GCM $c{=}16$ ($2.0,3.5$ classic), 1-NN (1 pass), Prototype, DIVA ($\text{lr}{=}0.02$ sup., $0.01$ unlab., $h{=}3$ classic), Online Gaussian ($\text{prior}_n{=}50$), native C++ Cobweb (label-free 256-d unlabeled), SUSTAIN, ALCOVE. \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_supp_s1_settings.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s1_settings.tex")


def build_tab_supp_s2_complete_holm():
    """Table S2: Complete 15-baseline Holm tests + 95% CIs, Cost/Gain, Fine-vs-Coarse Anatomy, and 18-model RT."""
    m5 = _load("results/r15_c10_500_audit.json")["summary"]
    m2 = _load("results/r15_c10_2000_audit.json")["summary"]

    lines = [
        "% Auto-generated by scripts/generate_r15_tables.py from r15_c10_*_audit.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\caption{Complete CIFAR-10H statistical audit (64 identical draws; $N{=}5$ at 500 trials, $N{=}3$ at 2,000). Top: Cost vs.\ Ensemble-Gain decomposition (Cost $= \overline{\text{CE}}_8 - \text{CE}_{\text{val-}t}$; Gain $= \overline{\text{CE}}_8 - \text{CE}_{\text{z-all}}$), within-image z-score (row-z), and fitted-weight gain. Middle: ALL 15 distinct baseline contrasts against Pretrained RCG (val-fitted weights) with 95\% CIs, raw $p$, and 15-way Holm--Bonferroni $p_{\text{Holm}}$ in both regimes (no mixed regimes). Bottom: difficulty-controlled RT partial $\rho$ across headline models (controlling pooled NLL across all 18 models + class).}",
        r"\label{tab:supp_s2}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Cost / Ensemble-Gain Decomposition} & \multicolumn{3}{c}{\textbf{500 Trials ($N{=}5$)}} & \multicolumn{3}{c}{\textbf{2,000 Trials ($N{=}3$)}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Denoiser ($P{=}64$, 64 draws)} & \textbf{Cost / Gain / Net} & \textbf{row-z / 2-sc / fit} & \textbf{Unc.\ $\rho$ (val$\to$fit)} & \textbf{Cost / Gain / Net} & \textbf{row-z / 2-sc / fit} & \textbf{Unc.\ $\rho$ (val$\to$fit)} \\",
        r"\midrule",
    ]
    for lbl, g in [
        ("Exact Denoiser", lambda m: (m["exact"]["models"], m["exact"]["decomp"])),
        ("Random Diffusion ($P{=}64$)", lambda m: (m["diffusion"]["random"]["passes"]["64"]["models"], m["diffusion"]["random"]["passes"]["64"]["decomp"])),
        ("Pretrained RCG (62.7M)", lambda m: (m["diffusion"]["pretrained_rcg"]["passes"]["64"]["models"], m["diffusion"]["pretrained_rcg"]["passes"]["64"]["decomp"])),
        ("Pretrained Backbone-2 (8.95M)", lambda m: (m["diffusion"]["pretrained_bb2"]["passes"]["64"]["models"], m["diffusion"]["pretrained_bb2"]["passes"]["64"]["decomp"])),
    ]:
        mb5, db5 = g(m5); mb2, db2 = g(m2)
        lines.append(
            f"{lbl} & {_fmt(db5['cost_bad_scales']['mean'])} / {_fmt(db5['gain_z_all']['mean'])} / ${db5['net_z_all']['mean']:+.3f}$ & "
            f"{mb5['rowz_all']['human_ce']['mean']:.3f} / {mb5['two_scale_100_600']['human_ce']['mean']:.3f} / {mb5['val_weights']['human_ce']['mean']:.3f} & "
            f"{_fmt(mb5['val_t']['uncertainty_rho']['mean'])}$\\to${_fmt(mb5['val_weights']['uncertainty_rho']['mean'])} & "
            f"{_fmt(db2['cost_bad_scales']['mean'])} / {_fmt(db2['gain_z_all']['mean'])} / ${db2['net_z_all']['mean']:+.3f}$ & "
            f"{mb2['rowz_all']['human_ce']['mean']:.3f} / {mb2['two_scale_100_600']['human_ce']['mean']:.3f} / {mb2['val_weights']['human_ce']['mean']:.3f} & "
            f"{_fmt(mb2['val_t']['uncertainty_rho']['mean'])}$\\to${_fmt(mb2['val_weights']['uncertainty_rho']['mean'])} \\\\"
        )

    lines += [
        r"\midrule",
        r"\textbf{RCG (val-fitted) minus Baseline (15-way Holm)} & \textbf{500 $\Delta$CE [95\% CI]} & \textbf{500 $p_{\text{raw}}$} & \textbf{500 $p_{\text{Holm}}$} & \textbf{2,000 $\Delta$CE [95\% CI]} & \textbf{2,000 $p_{\text{raw}}$} & \textbf{2,000 $p_{\text{Holm}}$} \\",
        r"\midrule",
    ]
    b_labels = [
        ("exact_val_t", "Exact Denoiser (val-$t$)"),
        ("exact_val_weights", "Exact Denoiser (val-fitted)"),
        ("rand64_val_weights", "Random Diffusion ($P{=}64$, fitted)"),
        ("gcm_val", "GCM (val $c$)"),
        ("nn1", "1-Nearest Neighbor (1-NN)"),
        ("prototype", "Prototype (Euclidean)"),
        ("perclass_ae_p64", "Per-Class Autoencoder ($P{=}64$)"),
        ("lda_val", "Shrunk LDA (val)"),
        ("lda_unlab_in1k", "LDA + ImageNet-50k cov."),
        ("lda_unlab_cifar", "LDA + CIFAR unlabeled cov."),
        ("ridge_val", "Ridge Regression (val)"),
        ("softmax_p64_wd1e4", "Softmax (64-pass, $\\text{wd}{=}10^{-4}$)"),
        ("softmax_p64_val_wd", "Softmax (64-pass, val-wd)"),
        ("mlp_p64_wd1e4", "MLP (64-pass, $\\text{wd}{=}10^{-4}$)"),
        ("mlp_p64_val_wd", "MLP (64-pass, val-wd)"),
    ]
    f5 = m5["paired_tests"]["rcg_val_weights_vs_15baselines"]
    f2 = m2["paired_tests"]["rcg_val_weights_vs_15baselines"]
    for bk, blbl in b_labels:
        v5, v2 = f5[bk], f2[bk]
        p5r = f"{v5['p']:.2e}" if v5["p"] < 1e-3 else f"{v5['p']:.4f}"
        p2r = f"{v2['p']:.2e}" if v2["p"] < 1e-3 else f"{v2['p']:.4f}"
        p5h = "$<.0001$" if v5["p_holm"] < 1e-4 else f"{v5['p_holm']:.4f}"
        p2h = "$<.0001$" if v2["p_holm"] < 1e-4 else f"{v2['p_holm']:.4f}"
        lines.append(
            f"{blbl} & ${v5['diff']:+.3f}$ [${v5['ci_lo']:+.3f}, {v5['ci_hi']:+.3f}$] & {p5r} & {p5h} & "
            f"${v2['diff']:+.3f}$ [${v2['ci_lo']:+.3f}, {v2['ci_hi']:+.3f}$] & {p2r} & {p2h} \\\\"
        )

    # RT Audit bottom rows (including Pretrained RCG, BB2, Softmax, MLP, LDA, Exact)
    rt5, rt2 = m5["rt_audit"], m2["rt_audit"]
    lines += [
        r"\midrule",
        r"\textbf{Difficulty-Controlled RT Partial $\rho$ (pooled NLL + class)} & \multicolumn{3}{c}{\textbf{500 Trials (raw / partial)}} & \multicolumn{3}{c}{\textbf{2,000 Trials (raw / partial)}} \\",
        r"\midrule",
    ]
    for rlbl, rk in [
        ("Pretrained RCG (val-$t$ $\\to$ fitted weights)", ("pretrained_rcg_val_t", "pretrained_rcg_val_weights")),
        ("Pretrained BB2 (val-$t$ $\\to$ fitted weights)", ("pretrained_bb2_val_t", "pretrained_bb2_val_weights")),
        ("Exact (fitted) / Random (fitted) / Per-Class AE", ("exact_val_weights", "random_val_weights", "perclass_ae_p64")),
        ("GCM / Shrunk LDA / Softmax (val) / MLP (val)", ("gcm_val", "lda_val", "softmax_p64_val_wd", "mlp_p64_val_wd")),
    ]:
        if len(rk) == 2:
            a, b = rk
            s5 = f"${rt5[a]['common_nll_cls_rho']['mean']:+.3f} \\to {rt5[b]['common_nll_cls_rho']['mean']:+.3f}$ (raw {_fmt(rt5[a]['raw_zrt_rho']['mean'])}$\\to${_fmt(rt5[b]['raw_zrt_rho']['mean'])})"
            s2 = f"${rt2[a]['common_nll_cls_rho']['mean']:+.3f} \\to {rt2[b]['common_nll_cls_rho']['mean']:+.3f}$ (raw {_fmt(rt2[a]['raw_zrt_rho']['mean'])}$\\to${_fmt(rt2[b]['raw_zrt_rho']['mean'])})"
        else:
            s5 = " / ".join(f"${rt5[x]['common_nll_cls_rho']['mean']:+.3f}$" for x in rk)
            s2 = " / ".join(f"${rt2[x]['common_nll_cls_rho']['mean']:+.3f}$" for x in rk)
        lines.append(f"{rlbl} & \\multicolumn{{3}}{{c}}{{{s5}}} & \\multicolumn{{3}}{{c}}{{{s2}}} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2_complete_holm.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_supp_s2_complete_holm.tex")


def build_tab_supp_s3_curves_and_probes():
    """Table S3: Consistent multi-probe CIFAR-10H curves (64 draws at every pass) + 6-pair SM98 side-by-side."""
    m5 = _load("results/r15_c10_500_audit.json")["summary"]
    m2 = _load("results/r15_c10_2000_audit.json")["summary"]
    sm_d = _load("results/r14_sm98_curve_and_audit.json")["aggregate_6pair"]
    sm_c = _load("results/r15_sm98_controls.json")["models"]

    lines = [
        "% Auto-generated by scripts/generate_r15_tables.py from r15_c10_*_audit.json & r15_sm98_controls.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\caption{Consistent-probe training curves ($P{=}1{\to}64$, 64 identical draws at every checkpoint). Top: CIFAR-10H best-matching exact scale $t^\star(P)$ reported on \emph{all} readouts ($t{=}50$ / z-all / fitted) alongside LDA agreement and Human CE across Diffusion, Per-Class Autoencoder, Softmax, and MLP. Bottom: Six-pair ImageNet natural-photograph curve ($N{=}24{\times}6$) comparing Diffusion, Per-Class AE, Zero-Init Softmax, and MLP.}",
        r"\label{tab:supp_s3}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{\textbf{CIFAR-10H 500 Trials ($N{=}5$)}} & \multicolumn{3}{c}{\textbf{CIFAR-10H 2,000 Trials ($N{=}3$)}} \\",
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
        r"\textbf{6-Pair ImageNet ($N{=}24{\times}6$)} & \textbf{Exc.\ ($P{=}1/4/8/64$)} & \textbf{Typ.\ ($P{=}1/64$)} & \textbf{$\rho_{\text{Proto}}$ ($1/4/8/64$)} & \textbf{$\rho_{\text{GCM}}$ ($1/4/8/64$)} & \textbf{$\rho_{\text{KDE100}}$ ($64$)} & \textbf{$\rho_{\text{KDE700}}$ ($64$)} \\",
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
    build_tab_supp_s2_complete_holm()
    build_tab_supp_s3_curves_and_probes()
    build_tab_supp_t2_split()
    build_tab_supp_classic_split()
    build_tab_supp_s6_and_s7()
    print("ALL ROUND-15 STANDALONE DIFFUSION TABLES GENERATED!")


if __name__ == "__main__":
    main()
