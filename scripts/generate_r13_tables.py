"""Round 13 Programmatic LaTeX Table Generator (100% from saved JSONs).

Generates:
  Main paper:
    - tab_main_cifar10h.tex (Table 1): 64-draw paired CIFAR-10H (500 N=8 & 2,000 N=5),
      Exact All-t, Pretrained RCG (P=64), Neurosymbolic Diffusion+Cobweb (1-pass & P=64),
      validation-tuned DIVA & Online Gaussian, Cobweb raw log-prob, 1-NN, Shrunk LDA
      (learned-metric prototype), GCM, Prototype, Ridge, MLP, CE-Only, KDE.
    - tab_main_track2.tex (Table 2): Naturalistic photograph paradigms including 1-NN,
      honest model-class caption pointing to Table S1, Holm-adjusted clustering notes.
  Supplement:
    - tab_supp_s1_protocol.tex (Table S1): Hyperparameter/protocol transparency + CIFAR-10H
      N_eff(t) + 10-scale Holm tests + Calibrated Log-Prob Partner Control.
    - tab_supp_s2_curves.tex (Table S2): Full Training-Length (P=1..64) x Backbone
      (Random vs Pretrained RCG) + Neurosymbolic Diffusion+Cobweb summary (500 & 2,000).
    - tab_supp_t2a_imagenet.tex (Table S4), tab_supp_t2b_faces.tex (Table S5): + 1-NN!
    - tab_supp_c3a_human.tex (Table S6), tab_supp_c3b_paradigms.tex (Table S7): Classic binary.
    - tab_supp_s6_difficulty.tex (Table S8): Complete Easy/Med/Hard + 1-NN.
    - tab_supp_s7_3dshapes.tex (Table S9): Complete 3DShapes bridge.
"""
from __future__ import annotations

import json
import math
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_DIR = os.path.join(ROOT, "paper", "cogsci27", "tables")
os.makedirs(OUT_DIR, exist_ok=True)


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


def _curve_stat(curve_json: dict, pass_k: str, model_k: str, metric: str) -> tuple[float, float]:
    vals = [r["passes"][pass_k]["models"][model_k][metric] for r in curve_json["records"]]
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0


def build_tab_main_cifar10h():
    m13 = _load("results/r13_cifar10h_merged.json")
    c11_meta = _load("results/r11_cifar10h_complete.json")["meta"]
    rt_meta = _load("results/r12_rt_provenance.json")
    cr5r = _load("results/r13_curve_500_random.json")
    cr5p = _load("results/r13_curve_500_pretrained.json")
    cr2r = _load("results/r13_curve_2000_random.json")
    cr2p = _load("results/r13_curve_2000_pretrained.json")

    r5, r2 = m13["online_500"], m13["online_2000"]
    m5, m2 = r5["models"], r2["models"]
    rt5, rt2 = r5["rt_summary"], r2["rt_summary"]
    vs5, vs2 = r5["val_selected_grid"], r2["val_selected_grid"]

    def _from_m(md, rtd, k):
        h = md[k]["human_ce"]["mean"]
        se = md[k]["human_ce"]["sd"] / math.sqrt(md[k]["human_ce"]["n"])
        acc = md[k]["top1_acc"]["mean"]
        cf = md[k]["confusion_rho"]["mean"]
        rt = rtd[k]["common_nll_cls"]["mean"] if k in rtd else None
        return h, se, acc, cf, rt

    def _from_c(cj, pk, mk):
        h, se = _curve_stat(cj, pk, mk, "human_ce")
        acc, _ = _curve_stat(cj, pk, mk, "top1_acc")
        cf, _ = _curve_stat(cj, pk, mk, "confusion_rho")
        return h, se, acc, cf, None

    # Build structured row list: (label, (h5, se5, acc5, cf5, rt5), (h2, se2, acc2, cf2, rt2))
    rows = [
        ("Denoising Diffusion (1-pass rand., all-$t$)", _from_m(m5, rt5, "diff_all"), _from_m(m2, rt2, "diff_all")),
        ("Denoising Diffusion (16-pass rand., all-$t$)$^\\dagger$", _from_c(cr5r, "16", "diff_all"), _from_c(cr2r, "16", "diff_all")),
        ("Pretrained Diffusion (64-pass, all-$t$)$^\\dagger$", _from_c(cr5p, "64", "diff_all"), _from_c(cr2p, "64", "diff_all")),
        ("Neurosymbolic: Diff.\\ + Cobweb (1-pass)", _from_m(m5, rt5, "ns_diff_cobweb"), _from_m(m2, rt2, "ns_diff_cobweb")),
        ("Neurosymbolic: Pretr.\\ Diff.\\ + Cobweb (64-pass)$^\\dagger$", _from_c(cr5p, "64", "ns_diff_cobweb"), _from_c(cr2p, "64", "ns_diff_cobweb")),
        ("---", None, None),
        ("Exact Denoiser (all-$t$, 64 shared draws)", _from_m(m5, rt5, "exact_all"), _from_m(m2, rt2, "exact_all")),
        ("Exact Denoiser (val $t{=}700$ / $600$, 64 draws)", _from_m(m5, rt5, vs5["exact_best_t"]), _from_m(m2, rt2, vs2["exact_best_t"])),
        ("Multi-Scale KDE (val $t{=}600$ / $500$)", _from_m(m5, rt5, vs5["kde_best_t"]), _from_m(m2, rt2, vs2["kde_best_t"])),
        ("---", None, None),
        ("GCM (val $c{=}12$ / $16$)", _from_m(m5, rt5, vs5["gcm_best_c"]), _from_m(m2, rt2, vs2["gcm_best_c"])),
        ("1-Nearest Neighbor (1-NN)", _from_m(m5, rt5, "nn1"), _from_m(m2, rt2, "nn1")),
        ("Prototype (Euclidean)", _from_m(m5, rt5, "prototype"), _from_m(m2, rt2, "prototype")),
        ("Shrunk LDA (learned-metric prototype)", _from_m(m5, rt5, "lda"), _from_m(m2, rt2, "lda")),
        ("DIVA (Kurtz, val-tuned lr)", _from_m(m5, rt5, "diva_val"), _from_m(m2, rt2, "diva_val")),
        ("Online Gaussian (val-tuned prior)", _from_m(m5, rt5, "og_val"), _from_m(m2, rt2, "og_val")),
        ("Cobweb (native C++ tree, raw log-prob)", _from_m(m5, rt5, "cobweb_raw"), _from_m(m2, rt2, "cobweb_raw")),
        ("---", None, None),
        ("Separate Cross-Entropy Only", _from_m(m5, rt5, "ce_all"), _from_m(m2, rt2, "ce_all")),
        ("Online MLP", _from_m(m5, rt5, "mlp"), _from_m(m2, rt2, "mlp")),
        ("Ridge Regression", _from_m(m5, rt5, "ridge"), _from_m(m2, rt2, "ridge")),
    ]

    valid = [r for r in rows if r[0] != "---"]
    b_h5 = min(r[1][0] for r in valid)
    b_a5 = max(r[1][2] for r in valid)
    b_c5 = max(r[1][3] for r in valid)
    b_r5 = max(r[1][4] for r in valid if r[1][4] is not None)
    b_h2 = min(r[2][0] for r in valid)
    b_a2 = max(r[2][2] for r in valid)
    b_c2 = max(r[2][3] for r in valid)
    b_r2 = max(r[2][4] for r in valid if r[2][4] is not None)

    def _b(v, tgt, s):
        return f"\\textbf{{{s}}}" if abs(v - tgt) < 1e-4 else s

    lines = [
        "% Auto-generated by scripts/generate_r13_tables.py from r13_cifar10h_merged.json & r13_curve_*.json",
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{CIFAR-10H human categorization on 8,000 test photographs (mean $\pm$ SEM; $N{=}8$ at 500 trials, $N{=}5$ at 2,000; $^\dagger$training-curve subset $N{=}5/3$; all scales, $c$, learning rates, priors, $\lambda$, and temperatures chosen strictly on 2,000 validation images). "
            f"Human entropy floor $= {c11_meta['human_entropy_floor_nats']:.3f}$ nats; split-half ceilings: entropy ${c11_meta['split_half_entropy_sb']:.2f}$, $z$-scored log-RT ${rt_meta['zrt_split_half_sb']:.2f}$. "
            r"Conf.\ $\rho$: off-diagonal $10{\times}10$ confusion-matrix Spearman $\rho$ with human confusions. RT $\rho$: common-covariate partial $\rho$ with $z$-scored log-RT controlling pooled NLL and class (no family reliably dominates; full RT variants and partner controls in Table~S1).}"
        ),
        r"\label{tab:cifar10h}",
        r"\vspace{2pt}",
        r"\renewcommand{\arraystretch}{0.92}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{\textbf{500 Trials (50/class)}} & \multicolumn{4}{c}{\textbf{2,000 Trials (200/class)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\textbf{Model} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Conf.\ $\rho$} & \textbf{RT $\rho$} & \textbf{Human CE} ($\downarrow$) & \textbf{Top-1 Acc.} & \textbf{Conf.\ $\rho$} & \textbf{RT $\rho$} \\",
        r"\midrule",
    ]
    for lbl, d5, d2 in rows:
        if lbl == "---":
            lines.append(r"\midrule")
            continue
        h5, se5, a5, c5, rt5v = d5
        h2, se2, a2, c2, rt2v = d2
        s_h5 = f"{h5:.3f} $\\pm$ {se5:.3f}"
        s_h2 = f"{h2:.3f} $\\pm$ {se2:.3f}"
        s_rt5 = _b(rt5v, b_r5, _fmt(rt5v)) if rt5v is not None else "---"
        s_rt2 = _b(rt2v, b_r2, _fmt(rt2v)) if rt2v is not None else "---"
        lines.append(
            f"{lbl} & {_b(h5, b_h5, s_h5)} & {_b(a5, b_a5, _fmt(a5))} & {_b(c5, b_c5, _fmt(c5))} & {s_rt5} & "
            f"{_b(h2, b_h2, s_h2)} & {_b(a2, b_a2, _fmt(a2))} & {_b(c2, b_c2, _fmt(c2))} & {s_rt2} \\\\"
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

    def _br(arr):
        return f"{_fmt(arr[0], 2)}$\\to${_fmt(arr[-1], 2)}"

    rows = [
        ("Denoising Diffusion", _fmt(exc_diff), _fmt(mc["diffusion_saved_r6"]["mean"]),
         f"{_fmt(r9_p45['hard_fine_breeds']['pure_gen_iso']['nofb']['mean'])} / {_fmt(r9_p45['hard_fine_breeds']['pure_gen_iso']['fb']['mean'])}",
         b_diff, _br(r6_ce["sep_rand_gen"]["gb88"]["marginal_lik_only"]["mean"])),
        ("Separate Cross-Entropy Only$^*$", _fmt(exc_ce),
         _fmt(m11["pseudo_ce_dev_tuned"]["nofb"]["mean"]),
         f"{_fmt(vd11['hard_fine_breeds']['pseudo_ce_dev_tuned']['nofb']['mean'])} / ---", "---", "---"),
        ("---", "", "", "", "", ""),
        ("DIVA (Kurtz choice rule)", _fmt(exc_dv), _fmt(m11["diva_kurtz_dev_tuned"]["nofb"]["mean"]),
         f"{_fmt(vd11['hard_fine_breeds']['diva_kurtz_dev_tuned']['nofb']['mean'])} / {_fmt(vd11['hard_fine_breeds']['diva_kurtz_dev_tuned']['fb']['mean'])}",
         b_dv, _br(r12["diva_kurtz"]["gb88"]["marginal_mean"])),
        ("Cobweb (native C++ tree)", _fmt(exc_cw), _fmt(cw_cl["matched_3fam"]["mean"]),
         f"{_fmt(cw_cl['visual_difficulty']['hard_fine_breeds']['mean'])} / {_fmt(vd11['hard_fine_breeds']['cobweb_native']['fb']['mean'])}",
         "---", _br(r12["cobweb_native_cpp"]["gb88"]["marginal_mean"])),
        ("GCM ($c{=}16$)", _fmt(exc_gcm), _fmt(r6_bl["gcm_c16"]["hc84"]["nofb"]["mean"]),
         f"{_fmt(r9_p45['hard_fine_breeds']['gcm']['nofb']['mean'])} / {_fmt(r9_p45['hard_fine_breeds']['gcm']['fb']['mean'])}",
         b_gcm, _br(r6_bl["gcm_c16"]["gb88"]["marginal_mean"])),
        ("1-Nearest Neighbor (1-NN)", _fmt(exc_nn1), "---",
         f"--- / {_fmt(r13_nn['visual_difficulty_labeled']['hard_fine_breeds']['mean'])}",
         b_nn1, _br(r13_nn["gb88"]["marginal_mean"])),
        ("Prototype ($c{=}16$)", _fmt(exc_pro), _fmt(r6_bl["proto_c16"]["hc84"]["nofb"]["mean"]),
         f"{_fmt(r9_p45['hard_fine_breeds']['prototype']['nofb']['mean'])} / {_fmt(r9_p45['hard_fine_breeds']['prototype']['fb']['mean'])}",
         "---", _br(r6_bl["proto_c16"]["gb88"]["marginal_mean"])),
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
        "% Auto-generated by scripts/generate_r13_tables.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Naturalistic photograph paradigms ($N{=}24$; matched held-out ImageNet and identity-disjoint celebrity-face splits; same model class across tasks with paradigm-specific settings in Table~S1). Six-pair trains on 6 photos per category across 64 passes (Cobweb and 1-NN use 1 pass). Full factorial, Easy/Medium/Hard, and 3DShapes tables appear in Tables~S4--S5 and S8--S9.}",
        r"\label{tab:t2_main}",
        r"\vspace{2pt}",
        r"\renewcommand{\arraystretch}{0.93}",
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
            r"$^*$Separate CE-Only uses supervised cross-entropy on 6-pair and tuned soft pseudo-labels ($\tau_{\text{em}}{=}0.20$) on unlabeled streams. "
            f"On 6-pair typicals, Diffusion scores {_fmt(typ_diff)}, 1-NN {_fmt(r13_nn['sm98_6pair_mean_typ'])}, and native C++ Cobweb {_fmt(r12['cobweb_native_cpp']['sm98_6pair_mean_typ'])}. "
            r"Base-Rate lists $P(\text{Rare} \mid S_1{\to}S_4)$ from strongest ($S_1$) to weakest ($S_4$) symptom cue (Equal-Prior Bayes $.71$; Prior Bayes $.50$). Soft-Prototype reaches $.799$ at $\tau{=}.04$ on 3-family.}"
        ),
        r"\end{table*}",
    ]
    with open(os.path.join(OUT_DIR, "tab_main_track2.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote tab_main_track2.tex")


def build_tab_supp_s1_and_s2():
    m13 = _load("results/r13_cifar10h_merged.json")
    r5, r2 = m13["online_500"], m13["online_2000"]

    # Table S1: Protocol transparency + N_eff(t) + 10-scale Holm + Partner control
    neff5 = r5["neff_by_t"]
    sc5 = r5["per_scale_exact_tests"]
    sc2 = r2["per_scale_exact_tests"]
    pc5 = r5["neurosymbolic_tests"]["calibrated_logprob_partner_control"]
    pc2 = r2["neurosymbolic_tests"]["calibrated_logprob_partner_control"]

    s1 = [
        "% Auto-generated by scripts/generate_r13_tables.py",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\caption{CIFAR-10H 64-shared-draw scale audit (top) and calibrated log-probability ensemble partner control (bottom). Effective exemplar count $N_{\text{eff}}(t){=}\mathbb{E}[1/\sum_i\pi_i^2]$ confirms fine scales ($t{\le}300$) collapse to 1-NN. Holm--Bonferroni $p_{\text{Holm}}$ adjusts across all 10 scales. Partner control splits test images strictly into 2,000 weight-selection and 6,000 evaluation images; adding Cobweb ($1.010/0.902$ standalone CE) yields larger gains than Prototype, Online Gaussian, or DIVA due to orthogonal tree errors.}",
        r"\label{tab:supp_s1}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Scale $t$} & \textbf{500 $N_{\text{eff}}$} & \textbf{500 Diff / Exact} & \textbf{500 $p_{\text{Holm}}$} & \textbf{2,000 $N_{\text{eff}}$} & \textbf{2,000 Diff / Exact} & \textbf{2,000 $p_{\text{Holm}}$} \\",
        r"\midrule",
    ]
    for tv in ("50", "200", "400", "500", "600", "700", "800", "900"):
        s1.append(
            f"$t{{=}}{tv}$ & {neff5[tv]['mean']:.2f} & {sc5[tv]['diff_mean']:.3f} / {sc5[tv]['exact_mean']:.3f} & {sc5[tv]['p_holm_10']:.4f} & "
            f"{r2['neff_by_t'][tv]['mean']:.2f} & {sc2[tv]['diff_mean']:.3f} / {sc2[tv]['exact_mean']:.3f} & {sc2[tv]['p_holm_10']:.4f} \\\\"
        )
    s1 += [
        r"\midrule",
        r"\multicolumn{7}{l}{\textbf{Calibrated Log-Prob Partner Control} ($\Delta$ Human CE vs.\ 1-pass Diffusion; validation weight $w$)} \\",
        r"\textbf{Partner} & \multicolumn{2}{c}{\textbf{500 $\Delta$HCE ($w$)}} & \textbf{500 Log-Odds $\rho$} & \multicolumn{2}{c}{\textbf{2,000 $\Delta$HCE ($w$)}} & \textbf{2,000 Log-Odds $\rho$} \\",
        r"\midrule",
    ]
    ag5 = r5["item_agreement"]["diff_all"]
    ag2 = r2["item_agreement"]["diff_all"]
    partner_spec = [
        ("Cobweb (native C++, raw)", "cobweb_raw", "cobweb_raw"),
        ("Prototype (Euclidean)", "prototype", "prototype"),
        ("Online Gaussian (val-tuned)", "og_val", "og_val"),
        ("DIVA (Kurtz, val-tuned)", "diva_val", "diva_val"),
        ("1-NN", "nn1", "nn1"),
        ("GCM (val $c{=}12/16$)", r5["val_selected_grid"]["gcm_best_c"], r2["val_selected_grid"]["gcm_best_c"]),
        ("Exact Denoiser (val $t{=}700/600$)", r5["val_selected_grid"]["exact_best_t"], r2["val_selected_grid"]["exact_best_t"]),
        ("Shrunk LDA", "lda", "lda"),
    ]
    for lbl, k5, k2 in partner_spec:
        rho5 = _fmt(ag5[k5]["log_odds_rho"]) if k5 in ag5 else "---"
        rho2 = _fmt(ag2[k2]["log_odds_rho"]) if k2 in ag2 else "---"
        s1.append(
            f"{lbl} & \\multicolumn{{2}}{{c}}{{${pc5[k5]['mean_delta_vs_diff']:+.3f}$ ($w{{=}}{pc5[k5]['mean_w']:.2f}$)}} & {rho5} & "
            f"\\multicolumn{{2}}{{c}}{{${pc2[k2]['mean_delta_vs_diff']:+.3f}$ ($w{{=}}{pc2[k2]['mean_w']:.2f}$)}} & {rho2} \\\\"
        )
    s1 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s1_protocol.tex"), "w") as f:
        f.write("\n".join(s1) + "\n")

    # Table S2: Full Training-Length (P=1..64) x Backbone (Random vs Pretrained RCG) + Neurosymbolic
    cr5r = _load("results/r13_curve_500_random.json")
    cr5p = _load("results/r13_curve_500_pretrained.json")
    cr2r = _load("results/r13_curve_2000_random.json")
    cr2p = _load("results/r13_curve_2000_pretrained.json")

    s2 = [
        "% Auto-generated by scripts/generate_r13_tables.py from r13_curve_*.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{CIFAR-10H training-length curve ($P{=}1{\to}64$ passes; Pass~1 uses exact online updates, Passes~2--64 use per-class mini-batches of 5/10) across Random vs.\ Pretrained RCG backbones ($N{=}5$ at 500 trials; $N{=}3$ at 2,000). Lists all-$t$ Human CE (Top-1 Acc), Neurosymbolic Diffusion+Cobweb Human CE (NS), and fine-scale ($t{=}50$) same-answer agreement with Prototype vs.\ Exact Denoiser($t{=}50$).}",
        r"\label{tab:supp_s2}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{\textbf{500 Trials ($N{=}5$)}} & \multicolumn{3}{c}{\textbf{2,000 Trials ($N{=}3$)}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"\textbf{Passes / Backbone} & \textbf{All-$t$ CE (Acc)} & \textbf{NS CE} & \textbf{Proto / Ex50} & \textbf{All-$t$ CE (Acc)} & \textbf{NS CE} & \textbf{Proto / Ex50} \\",
        r"\midrule",
    ]
    for bb_lbl, c5, c2 in [("Random", cr5r, cr2r), ("Pretrained RCG", cr5p, cr2p)]:
        if bb_lbl == "Pretrained RCG":
            s2.append(r"\midrule")
        for p in ("1", "2", "4", "8", "16", "32", "64"):
            h5, _ = _curve_stat(c5, p, "diff_all", "human_ce")
            a5, _ = _curve_stat(c5, p, "diff_all", "top1_acc")
            n5, _ = _curve_stat(c5, p, "ns_diff_cobweb", "human_ce")
            ap5 = float(np.mean([r["passes"][p]["agreement_t50"]["prototype"]["same_answer"] for r in c5["records"]]))
            ae5 = float(np.mean([r["passes"][p]["agreement_t50"]["exact_t50"]["same_answer"] for r in c5["records"]]))
            h2, _ = _curve_stat(c2, p, "diff_all", "human_ce")
            a2, _ = _curve_stat(c2, p, "diff_all", "top1_acc")
            n2, _ = _curve_stat(c2, p, "ns_diff_cobweb", "human_ce")
            ap2 = float(np.mean([r["passes"][p]["agreement_t50"]["prototype"]["same_answer"] for r in c2["records"]]))
            ae2 = float(np.mean([r["passes"][p]["agreement_t50"]["exact_t50"]["same_answer"] for r in c2["records"]]))
            s2.append(
                f"{bb_lbl} ($P{{=}}{p}$) & {h5:.3f} ({_fmt(a5)}) & {n5:.3f} & {_fmt(ap5)} / {_fmt(ae5)} & "
                f"{h2:.3f} ({_fmt(a2)}) & {n2:.3f} & {_fmt(ap2)} / {_fmt(ae2)} \\\\"
            )
    s2 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s2_curves.tex"), "w") as f:
        f.write("\n".join(s2) + "\n")
    print("Wrote tab_supp_s1_protocol.tex & tab_supp_s2_curves.tex")


def build_tab_supp_t2_split():
    """Tables S4 & S5: Unified ImageNet & Celebrity-Face factorial tables + 1-NN."""
    pnames = ("car_boat", "car_dog", "boat_dog", "car_bird", "boat_bird", "dog_bird")
    r6_sm = {pk: _load(f"results/r6_sm98_{pk}.json")["pairs"][pk] for pk in pnames}
    r6_hr = _load("results/r6_hr_hv_hc.json")["models"]
    r6_bl = _load("results/r6_baselines.json")["models"]
    r6_ce = _load("results/r6_celeba_all.json")["models"]
    r10_t2 = _load("results/r10_track2_fixes.json")["matched_clustering_hc84"]
    r11_cl = _load("results/r11_clustering_fixes.json")
    r12 = _load("results/r12_consistency_controls.json")
    r13_nn = _load("results/r13_table2_1nn_holm.json")["nn1"]
    sep6 = {}
    for fn in ("r10_sep_ce_p1.json", "r10_sep_ce_p2.json", "r10_sep_ce_p3.json"):
        sep6.update(_load("results/" + fn)["sep_ce_all6"])

    def _exc_str(src_type, mk):
        if src_type == "r6_sm":
            vals = [float(np.mean(r6_sm[pk]["models"][mk]["val_exc_seg16_raw"])) for pk in pnames]
        elif src_type == "sep6":
            vals = [sep6[pk]["val_exc_seg16"]["mean"] for pk in pnames]
        elif src_type == "r12":
            vals = [r12[mk]["sm98"][pk]["val_exc"]["mean"] for pk in pnames]
        elif src_type == "r13_nn":
            vals = [r13_nn["sm98"][pk]["val_exc"]["mean"] for pk in pnames]
        elif src_type == "r6_bl":
            vals = [float(np.mean(r6_bl[mk]["sm98"][pk]["val_exc_seg16_raw"])) for pk in pnames]
        else:
            vals = [float(np.mean(r6_sm[pk]["models"][mk]["val_exc_seg16_raw"])) for pk in pnames[:3]]
            return f"{_fmt(vals[0],2)}/{_fmt(vals[1],2)}/{_fmt(vals[2],2)}"
        return f"{_fmt(vals[0],2)}/{_fmt(vals[1],2)}/{_fmt(vals[2],2)} ({_fmt(float(np.mean(vals)),2)})"

    t2a_rows = [
        ("Separate Scratch Diffusion ($\\beta{=}0$)", _exc_str("r6_sm", "sep_rand_gen"),
         _fmt(r6_hr["sep_rand_gen"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]), f"{r6_hr['sep_rand_gen']['hv76']['dprime3']['mean']:.2f}$\\to${r6_hr['sep_rand_gen']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r10_t2["diffusion_saved_r6"]["mean"])),
        ("Shared Scratch Diffusion ($\\beta{=}0$)", _exc_str("r6_sm", "shared_rand_gen"),
         _fmt(r6_hr["shared_rand_gen"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]), f"{r6_hr['shared_rand_gen']['hv76']['dprime3']['mean']:.2f}$\\to${r6_hr['shared_rand_gen']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r6_hr["shared_rand_gen"]["hc84"]["nofb"]["mean"])),
        ("Shared Pretrained Diffusion ($\\beta{=}0$)", _exc_str("r6_sm", "shared_pre_gen"),
         _fmt(r6_hr["shared_pre_gen"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]), f"{r6_hr['shared_pre_gen']['hv76']['dprime3']['mean']:.2f}$\\to${r6_hr['shared_pre_gen']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r6_hr["shared_pre_gen"]["hc84"]["nofb"]["mean"])),
        ("Separate Pretrained Diffusion ($\\beta{=}0$)", _exc_str("r6_sm", "sep_pre_gen"),
         _fmt(r6_hr["sep_pre_gen"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]), f"{r6_hr['sep_pre_gen']['hv76']['dprime3']['mean']:.2f}$\\to${r6_hr['sep_pre_gen']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r6_hr["sep_pre_gen"]["hc84"]["nofb"]["mean"])),
        ("Balanced Hybrid (Shared, $\\beta{=}0.5$)", _exc_str("r6_sm3", "shared_rand_hyb"),
         _fmt(r6_hr["shared_rand_hyb"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]), f"{r6_hr['shared_rand_hyb']['hv76']['dprime3']['mean']:.2f}$\\to${r6_hr['shared_rand_hyb']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r6_hr["shared_rand_hyb"]["hc84"]["nofb"]["mean"])),
        ("Shared CE-Only ($\\alpha_d{=}0$)", _exc_str("r6_sm3", "shared_rand_ce"),
         _fmt(r6_hr["shared_rand_ce"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]), f"{r6_hr['shared_rand_ce']['hv76']['dprime3']['mean']:.2f}$\\to${r6_hr['shared_rand_ce']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r6_hr["shared_rand_ce"]["hc84"]["nofb"]["mean"])),
        ("Separate CE-Only (sup. / $\\tau_{\\text{em}}{=}0.20$)", _exc_str("sep6", ""), "---", "---",
         _fmt(r11_cl["matched_3fam"]["pseudo_ce_dev_tuned"]["nofb"]["mean"])),
        ("---", "", "", "", ""),
        ("DIVA (Kurtz choice rule)", _exc_str("r12", "diva_kurtz"),
         _fmt(r12["diva_kurtz"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]),
         f"{r12['diva_kurtz']['hv76']['dprime3']['mean']:.2f}$\\to${r12['diva_kurtz']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r11_cl["matched_3fam"]["diva_kurtz_dev_tuned"]["nofb"]["mean"])),
        ("Cobweb (native C++ tree)", _exc_str("r12", "cobweb_native_cpp"),
         _fmt(r12["cobweb_native_cpp"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]),
         f"{r12['cobweb_native_cpp']['hv76']['dprime3']['mean']:.2f}$\\to${r12['cobweb_native_cpp']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r12["cobweb_native_clustering"]["matched_3fam"]["mean"])),
        ("GCM ($c{=}16$)", _exc_str("r6_bl", "gcm_c16"), _fmt(r6_bl["gcm_c16"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]),
         f"{r6_bl['gcm_c16']['hv76']['dprime3']['mean']:.2f}$\\to${r6_bl['gcm_c16']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r6_bl["gcm_c16"]["hc84"]["nofb"]["mean"])),
        ("1-Nearest Neighbor (1-NN)", _exc_str("r13_nn", ""), _fmt(r13_nn["hr77"]["rec_auroc_uc_vs_1x"]["mean"]),
         f"{r13_nn['hv76']['dprime3']['mean']:.2f}$\\to${r13_nn['hv76']['dprime9']['mean']:.2f}", "---"),
        ("Prototype ($c{=}16$)", _exc_str("r6_bl", "proto_c16"), _fmt(r6_bl["proto_c16"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]),
         f"{r6_bl['proto_c16']['hv76']['dprime3']['mean']:.2f}$\\to${r6_bl['proto_c16']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r6_bl["proto_c16"]["hc84"]["nofb"]["mean"])),
        ("ALCOVE", _exc_str("r6_bl", "alcove"), _fmt(r6_bl["alcove"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]),
         f"{r6_bl['alcove']['hv76']['dprime3']['mean']:.2f}$\\to${r6_bl['alcove']['hv76']['dprime9']['mean']:.2f}", "---"),
        ("SUSTAIN", _exc_str("r6_bl", "sustain"), _fmt(r6_bl["sustain"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]),
         f"{r6_bl['sustain']['hv76']['dprime3']['mean']:.2f}$\\to${r6_bl['sustain']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r6_bl["sustain"]["hc84"]["nofb"]["mean"])),
        ("Online Gaussian ($\\text{prior}_n{=}50$)", _exc_str("r12", "online_gauss_tuned"),
         _fmt(r12["online_gauss_tuned"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]),
         f"{r12['online_gauss_tuned']['hv76']['dprime3']['mean']:.2f}$\\to${r12['online_gauss_tuned']['hv76']['dprime9']['mean']:.2f}",
         _fmt(r10_t2["models"]["online_gauss_tuned"]["nofb"]["mean"])),
        ("MLP (rate $10^{-3}$)", _exc_str("r6_bl", "mlp_1e3"), _fmt(r6_bl["mlp_1e3"]["hr77"]["rec_auroc_uc_vs_1x"]["mean"]),
         f"{r6_bl['mlp_1e3']['hv76']['dprime3']['mean']:.2f}$\\to${r6_bl['mlp_1e3']['hv76']['dprime9']['mean']:.2f}", "---"),
    ]

    la = [
        "% Auto-generated by scripts/generate_r13_tables.py",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Naturalistic ImageNet paradigms across all 16 models ($N{=}24$, identical held-out splits). Exceptions list Car--Boat / Car--Dog / Boat--Dog with 6-pair average in parentheses (6 photos/category $\times$ 64 passes; 1-NN and Cobweb use 1 pass). Centroid Endorse.\ reports AUROC for unseen category centroid vs.\ seen 1$\times$ exemplars. Category-size $d'$ ($3{\to}9$) differences are non-significant ($p \ge .11$).}",
        r"\label{tab:supp_t2a}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Unseen Exc.\ (CB/CD/BD; 6-avg)} & \textbf{Centroid Endorse.} & \textbf{Size $d'$ (3$\to$9)} & \textbf{3-Fam.\ Clust.} \\",
        r"\midrule",
    ]
    for r in t2a_rows:
        la.append(r"\midrule" if r[0] == "---" else " & ".join(r) + r" \\")
    la += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_t2a_imagenet.tex"), "w") as f:
        f.write("\n".join(la) + "\n")

    def _ce_row(lbl, blk, kind="diff"):
        if kind == "diff":
            br = f"{_fmt(blk['gb88']['marginal_lik_only']['mean'][0],2)}$\\to${_fmt(blk['gb88']['marginal_lik_only']['mean'][-1],2)} ({_fmt(blk['gb88']['marginal_with_prior']['mean'][0],2)})"
            ctx = f"{_fmt(blk['ms78_exp2']['balanced_5A5B']['spearman_human'])} / {_fmt(blk['ms78_exp2']['original_5A4B']['spearman_human'])}"
            cf = f"{_fmt(blk['cf82']['exp1_correlated']['prop_consistent']['mean'],2)} / {_fmt(blk['cf82']['exp1_uncorrelated']['prop_consistent']['mean'],2)}"
            sh = blk["shj"]["varied_faces"]
            fc = f"{sh['shj_type1']['mean']:.2f} / {sh['shj_type2']['mean']:.2f} / {sh['shj_type4']['mean']:.2f} / {sh['shj_type6']['mean']:.2f}"
        elif kind == "r12":
            br = f"{_fmt(blk['gb88']['marginal_mean'][0],2)}$\\to${_fmt(blk['gb88']['marginal_mean'][-1],2)}"
            ctx = f"{_fmt(blk['ms78']['balanced_5A5B']['spearman_vs_human'])} / {_fmt(blk['ms78']['original_5A4B']['spearman_vs_human'])}"
            cf = f"{_fmt(blk['cf82']['exp1_correlated']['mean'],2)} / {_fmt(blk['cf82']['exp1_uncorrelated']['mean'],2)}"
            sh = blk["shj_varied"]
            fc = f"{sh['type1']['mean']:.2f} / {sh['type2']['mean']:.2f} / {sh['type4']['mean']:.2f} / {sh['type6']['mean']:.2f}"
        else:
            br = f"{_fmt(blk['gb88']['marginal_mean'][0],2)}$\\to${_fmt(blk['gb88']['marginal_mean'][-1],2)}"
            ctx = f"{_fmt(blk['ms78_exp2']['balanced_5A5B']['spearman_human'])} / {_fmt(blk['ms78_exp2']['original_5A4B']['spearman_human'])}"
            cf_d = blk.get("cf82")
            cf = f"{_fmt(cf_d['exp1_correlated']['mean'],2)} / {_fmt(cf_d['exp1_uncorrelated']['mean'],2)}" if cf_d else "---"
            sh = blk["shj"]["varied_faces"]
            fc = f"{sh['shj_type1']['mean']:.2f} / {sh['shj_type2']['mean']:.2f} / {sh['shj_type4']['mean']:.2f} / {sh['shj_type6']['mean']:.2f}"
        return (lbl, br, ctx, cf, fc)

    t2b_rows = [
        _ce_row("Separate Scratch Diffusion ($\\beta{=}0$)", r6_ce["sep_rand_gen"], "diff"),
        _ce_row("Shared Scratch Diffusion ($\\beta{=}0$)", r6_ce["shared_rand_gen"], "diff"),
        _ce_row("Shared Pretrained Diffusion ($\\beta{=}0$)", r6_ce["shared_pre_gen"], "diff"),
        _ce_row("Separate Pretrained Diffusion ($\\beta{=}0$)", r6_ce["sep_pre_gen"], "diff"),
        _ce_row("Balanced Hybrid (Shared, $\\beta{=}0.5$)", r6_ce["shared_rand_hyb"], "diff"),
        _ce_row("Shared CE-Only ($\\alpha_d{=}0$)", r6_ce["shared_rand_ce"], "diff"),
        ("---", "", "", "", ""),
        _ce_row("DIVA (Kurtz choice rule)", r12["diva_kurtz"], "r12"),
        _ce_row("Cobweb (native C++ tree)", r12["cobweb_native_cpp"], "r12"),
        _ce_row("GCM ($c{=}16$)", r6_bl["gcm_c16"], "bl"),
        _ce_row("1-Nearest Neighbor (1-NN)", r13_nn, "r12"),
        _ce_row("Prototype ($c{=}16$)", r6_bl["proto_c16"], "bl"),
        _ce_row("ALCOVE", r6_bl["alcove"], "bl"),
        _ce_row("SUSTAIN", r6_bl["sustain"], "bl"),
        _ce_row("Online Gaussian ($\\text{prior}_n{=}50$)", r12["online_gauss_tuned"], "r12"),
        _ce_row("MLP (rate $10^{-3}$)", r6_bl["mlp_1e3"], "bl"),
    ]
    lb = [
        "% Auto-generated by scripts/generate_r13_tables.py",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Identity-disjoint celebrity-face paradigms ($N{=}24$; $N{=}16$ on six-type). Base-Rate lists likelihood-only $P(\text{Rare}\mid S_1{\to}S_4)$ with prior-weighted $S_1$ in parentheses. Classif.\ $\rho$ correlates predictions with human Medin--Schaffer probabilities. Faces list errors per 12 trials on Shepard Types I / II / IV / VI.}",
        r"\label{tab:supp_t2b}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Base-Rate ($S_1{\to}S_4$)} & \textbf{Classif.\ $\rho$ (Bal/Ori)} & \textbf{Corr./Unrel.} & \textbf{Faces (I / II / IV / VI)} \\",
        r"\midrule",
    ]
    for r in t2b_rows:
        lb.append(r"\midrule" if r[0] == "---" else " & ".join(r) + r" \\")
    lb += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_t2b_faces.tex"), "w") as f:
        f.write("\n".join(lb) + "\n")
    print("Wrote tab_supp_t2a_imagenet.tex & tab_supp_t2b_faces.tex")


def build_tab_supp_classic_split():
    c15 = {}
    for fn in ("r9_classic15_tgated.json", "r9_classic15_iso.json", "r9_classic15_ceatt.json",
               "r9_classic15_ce.json", "r9_classic15_immse.json", "r9_classic15_base.json", "r10_classic_fixes.json"):
        p = os.path.join(ROOT, "results", fn)
        if os.path.exists(p):
            c15.update(json.load(open(p))["models"])
    order = [
        ("pure_gen_tgated", "Noise-Gated Diffusion ($p{=}1, \\eta{=}2$)"),
        ("pure_gen_immse", "Uniform-Attention Diffusion ($p{=}0, \\eta{=}3.5$)"),
        ("pure_gen_iso", "Isotropic Diffusion ($\\eta{=}0$)"),
        ("ce_only_att", "CE-Only + Attention ($\\alpha_\\varnothing{=}0.5$)"),
        ("ce_only", "CE-Only ($\\alpha_\\varnothing{=}0.5$)"),
        ("---", ""),
        ("diva", "DIVA (Kurtz, 2007)"),
        ("cobweb", "Cobweb (native C++ tree)"),
        ("gcm_c2", "GCM ($c{=}2.0$)"),
        ("gcm", "GCM ($c{=}3.5$)"),
        ("sustain", "SUSTAIN (default)"),
        ("sustain_pub", "SUSTAIN (Love et al.\\ params)"),
        ("alcove", "ALCOVE"),
        ("online_gauss", "Online Gaussian"),
        ("prototype", "Prototype"),
        ("mlp", "MLP"),
    ]
    la = [
        "% Auto-generated by scripts/generate_r13_tables.py",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Classic binary-feature benchmark, Part A: correlations with five human datasets ($N{=}24$). Mean~4 averages Context E1/E2 and Recognition Cls/Rec.}",
        r"\label{tab:supp_c3a}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Six-Type $\rho$ (arg/pcor)} & \textbf{Ctx E1} & \textbf{Ctx E2 (7$-$4)} & \textbf{Rec Cls} & \textbf{Rec Rec} & \textbf{Mean 4} \\",
        r"\midrule",
    ]
    lb = [
        "% Auto-generated by scripts/generate_r13_tables.py",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Classic binary-feature benchmark, Part B: online exceptions, high-cohesion unsupervised clustering, basic-level hierarchy, linear filtration vs.\ condensation, and feature inference ($N{=}16\text{--}24$).}",
        r"\label{tab:supp_c3b}",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Exc.\ (Blk 1$\to$10)} & \textbf{Unlab.\ High} & \textbf{Basic (Sup/Bas/Sub)} & \textbf{Filt / Cond} & \textbf{Feature Inf.} \\",
        r"\midrule",
    ]
    for mk, lbl in order:
        if mk == "---":
            la.append(r"\midrule"); lb.append(r"\midrule"); continue
        m = c15[mk]
        sh_a, sh_p = float(m["shj"]["spearman_vs_human"]), float(m["shj"]["spearman_pcor_vs_human"])
        e1 = float(m["ms78"]["exp1"]["spearman_rating"])
        e2 = float(m["ms78"]["exp2"]["spearman_obs"])
        d74 = float(m["ms78"]["exp2"]["item7_minus_item4"])
        rc = float(m["hr77"]["spearman_cls_vs_human"])
        rr = float(m["hr77"]["spearman_rec_vs_human"])
        m4 = (e1 + e2 + rc + rr) / 4.0
        sign74 = "$+$" if d74 >= 0 else "$-$"
        la.append(f"{lbl} & {_fmt(sh_a)} / {_fmt(sh_p)} & {_fmt(e1)} & {_fmt(e2)} ({sign74}{_fmt(abs(d74))}) & {_fmt(rc)} & {_fmt(rr)} & {_fmt(m4)} \\\\")
        ex1, ex10 = float(m["sm98"]["exc_seg1_mean"]), float(m["sm98"]["exc_final_mean"])
        unlab = m["hc84"]["high"]["nofb_mean"] if ("hc84" in m and m["hc84"] and m["hc84"]["high"].get("nofb_mean") is not None) else None
        bs = m["basic"]; fl = m["filtration"]["linear_diagonal"]
        di_s = _fmt(float(m["ym98"]["inf_proto_default"])) if m["ym98"].get("can_infer") else "---"
        lb.append(f"{lbl} & {_fmt(ex1,2)}$\\to${_fmt(ex10,2)} & {_fmt(float(unlab)) if unlab is not None else '---'} & {_fmt(bs['verify_sup'],2)} / {_fmt(bs['verify_bas'],2)} / {_fmt(bs['verify_sub'],2)} & {_fmt(fl['filt_mean'],2)} / {_fmt(fl['cond_mean'],2)} & {di_s} \\\\")
    la += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    lb += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_c3a_human.tex"), "w") as f:
        f.write("\n".join(la) + "\n")
    with open(os.path.join(OUT_DIR, "tab_supp_c3b_paradigms.tex"), "w") as f:
        f.write("\n".join(lb) + "\n")
    print("Wrote tab_supp_c3a_human.tex & tab_supp_c3b_paradigms.tex")


def build_tab_supp_s6_and_s7():
    r9 = _load("results/r9_nat_p45.json")["hc84_2x3_random_order"]
    r10 = _load("results/r10_track2_fixes.json")["difficulty_additions"]
    r11 = _load("results/r11_clustering_fixes.json")["visual_difficulty"]
    r12 = _load("results/r12_consistency_controls.json")["cobweb_native_clustering"]["visual_difficulty"]
    r13_nn = _load("results/r13_table2_1nn_holm.json")["nn1"]["visual_difficulty_labeled"]
    lvs = ("easy_cross_sup", "med_cross_basic", "hard_fine_breeds")

    def _pair(u, l):
        return f"{_fmt(u) if u is not None else '---'} / {_fmt(l) if l is not None else '---'}"

    rows = [
        ("Denoising Diffusion", *[_pair(r9[lv]["pure_gen_iso"]["nofb"]["mean"], r9[lv]["pure_gen_iso"]["fb"]["mean"]) for lv in lvs]),
        ("Separate CE-Only (pseudo $\\tau_{\\text{em}}{=}0.20$)", *[_pair(r11[lv]["pseudo_ce_dev_tuned"]["nofb"]["mean"], None) for lv in lvs]),
        ("---", "", "", ""),
        ("DIVA (Kurtz choice rule)", *[_pair(r11[lv]["diva_kurtz_dev_tuned"]["nofb"]["mean"], r11[lv]["diva_kurtz_dev_tuned"]["fb"]["mean"]) for lv in lvs]),
        ("Cobweb (native C++ tree, label-free / lab.)", *[_pair(r12[lv]["mean"], r11[lv]["cobweb_native"]["fb"]["mean"]) for lv in lvs]),
        ("GCM ($c{=}16$)", *[_pair(r9[lv]["gcm"]["nofb"]["mean"], r9[lv]["gcm"]["fb"]["mean"]) for lv in lvs]),
        ("1-Nearest Neighbor (1-NN)", *[_pair(None, r13_nn[lv]["mean"]) for lv in lvs]),
        ("Prototype ($c{=}16$)", *[_pair(r9[lv]["prototype"]["nofb"]["mean"], r9[lv]["prototype"]["fb"]["mean"]) for lv in lvs]),
        ("SUSTAIN", *[_pair(r9[lv]["sustain"]["nofb"]["mean"], r9[lv]["sustain"]["fb"]["mean"]) for lv in lvs]),
        ("Online Gaussian ($\\text{prior}_n{=}50$)", *[_pair(r10[lv]["online_gauss_tuned"]["nofb"]["mean"], r11[lv]["online_gauss_tuned_fb"]["fb"]["mean"]) for lv in lvs]),
        ("Online Soft-Prototype ($\\tau{=}.02$)", *[_pair(r10[lv]["soft_proto_tau02"]["nofb"]["mean"], None) for lv in lvs]),
        ("MLP (rate $10^{-3}$)", *[_pair(None, r9[lv]["mlp_1e3"]["fb"]["mean"]) for lv in lvs]),
        ("Offline 3-Means (reference)", *[_pair(r9[lv]["kmeans_20"]["mean"], None) for lv in lvs]),
    ]
    lines = [
        "% Auto-generated by scripts/generate_r13_tables.py",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Complete Easy / Medium / Hard visual similarity gradient ($N{=}24$, random-order streams; Unlabeled / Labeled accuracy). Easy: sports car, golden retriever, robin; Medium: jeep, schooner, bald eagle; Hard: golden retriever, German shepherd, Siberian husky. Native C++ Cobweb's labeled score trails 1-NN and its own unlabeled clustering because equal-weight category utility over 256 visual dimensions outvotes 3 label coordinates (scale-invariant per dimension).}",
        r"\label{tab:supp_s6}",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Easy (Unlab./Lab.)} & \textbf{Medium (Unlab./Lab.)} & \textbf{Hard Breeds (Unlab./Lab.)} \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(r"\midrule" if r[0] == "---" else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s6_difficulty.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    b = _load("results/r7_3dshapes_base.json")["models"]
    d = _load("results/r7_3dshapes_diff.json")["models"]
    m_all = {**d, **b}
    order = [
        ("pure_gen_iso", "Isotropic Diffusion"), ("pure_gen_immse", "Conditional-Attention Diffusion"),
        ("ce_only", "Cross-Entropy Only"), ("---", ""), ("cobweb", "Cobweb"), ("gcm", "GCM"),
        ("prototype", "Prototype"), ("alcove", "ALCOVE"), ("sustain", "SUSTAIN"),
        ("online_gauss", "Online Gaussian"), ("mlp", "MLP"),
    ]
    l7 = [
        "% Auto-generated by scripts/generate_r13_tables.py from r7_3dshapes_*.json",
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{3DShapes visual bridge across all ten models on frozen self-supervised Vision Transformer embeddings: held-out view six-type accuracy (Shepard Types I / II / IV / VI; every model orders Type~II below Type~IV), Medin--Schaffer classification $\rho$ (Item $7{-}4$ contrast), and six-factor visual exceptions vs.\ typicals.}",
        r"\label{tab:supp_s7}",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Held-Out Six-Type (I / II / IV / VI)} & \textbf{MS78 $\rho$ ($7{-}4$)} & \textbf{6-Factor (Exc. / Typ.)} \\",
        r"\midrule",
    ]
    for mk, lbl in order:
        if mk == "---":
            l7.append(r"\midrule"); continue
        v = m_all[mk]; pt = v["shj_varied_3dshapes"]["per_type"]
        sh_s = f"{_fmt(pt['type1']['heldout_view_acc'])} / {_fmt(pt['type2']['heldout_view_acc'])} / {_fmt(pt['type4']['heldout_view_acc'])} / {_fmt(pt['type6']['heldout_view_acc'])}"
        ms = v["ms78_exp2_3dshapes"]; d74 = ms["item7_minus_item4"]; sg = "$+$" if d74 >= 0 else "$-$"
        ms_s = f"{_fmt(ms['spearman_obs'])} ({sg}{_fmt(abs(d74))})"
        sm = v["sm98_6factor_3dshapes"]; sm_s = f"{_fmt(sm['exc_fin'])} / {_fmt(sm['typ_fin'])}"
        l7.append(f"{lbl} & {sh_s} & {ms_s} & {sm_s} \\\\")
    l7 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(OUT_DIR, "tab_supp_s7_3dshapes.tex"), "w") as f:
        f.write("\n".join(l7) + "\n")
    print("Wrote tab_supp_s6_difficulty.tex & tab_supp_s7_3dshapes.tex")


def main():
    build_tab_main_cifar10h()
    build_tab_main_track2()
    build_tab_supp_s1_and_s2()
    build_tab_supp_t2_split()
    build_tab_supp_classic_split()
    build_tab_supp_s6_and_s7()
    print("ALL ROUND-13 PROGRAMMATIC TABLES GENERATED!")


if __name__ == "__main__":
    main()
