"""Round 13 High-Font, Okabe-Ito Main Paper Figures (100% programmatic from saved JSONs).

Figures:
  - fig1_framework_and_stimuli.pdf: Shared frozen ViT pipeline (explicitly listing Random vs Pretrained
    Diffusion, Exact Denoiser, Shrunk LDA, 1-NN, Cobweb, and Neurosymbolic pairing) + 4 visual domains.
  - fig2_cifar10h_human.pdf: 3-panel 4.5/5 centerpiece:
      (a) 64-shared-draw scale sweep (t=50..900) with effective exemplar counts N_eff(t)
      (b) Training-length curve (P=1..64) for Random vs Pretrained RCG + Neurosymbolic Diffusion+Cobweb
      (c) Prototype -> Exact-Smoothing crossover (same-answer agreement at t=50, P=1..64)
  - fig3_exceptions_and_item_agreement.pdf: 6-pair ImageNet (6 photos/class x 64 passes) scale sweep & unclamped logit agreement.
  - fig4_clustering_controls.pdf: Matched 3-family clustering + Easy/Medium/Hard visual similarity gradient.
  - fig5_neurosymbolic_and_baserate.pdf:
      (a) Neurosymbolic Partner Control (Delta HCE vs log-odds correlation on CIFAR-10H 500 & 2,000)
      (b) Base-rate transfer on identity-disjoint faces (incl. 1-NN & DIVA 0.49 clearly shown).
"""
from __future__ import annotations

import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image, ImageFilter
from scipy.stats import t as student_t

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_PAPER = os.path.join(ROOT, "paper", "cogsci27", "figures")
OUT_PNG = os.path.join(ROOT, "figures", "cogsci27_r13")
os.makedirs(OUT_PAPER, exist_ok=True)
os.makedirs(OUT_PNG, exist_ok=True)

TAXO = "/coc/flash10/ksingara3/data/imagenet_taxo64"
IN_VAL = "/coc/dataset/ImageNet/ILSVRC2012/val"
CIFAR_TEST = "/coc/dataset/cifar-10-batches-py/test_batch"
CIFAR10H_COUNTS = os.path.join(ROOT, "data", "cifar10h", "cifar10h-counts.npy")
_TAXO_CACHE: dict = {}
CLASS_MAP = {
    "schooner": "schooner",
    "jeep": "jeep",
    "sports_car": "sports car",
    "golden_retriever": "golden retriever",
    "german_shepherd": "German shepherd",
    "siberian_husky": "Siberian husky",
}

OI = {
    "blue": "#0072B2",       # Primary: Denoising Diffusion (Random)
    "vermilion": "#D55E00",  # Prototype / Pretrained RCG
    "green": "#009E73",      # GCM / Neurosymbolic Pairing
    "purple": "#CC79A7",     # DIVA
    "orange": "#E69F00",     # Online Gaussian / Soft-Proto
    "sky": "#56B4E9",        # Exact Empirical-Bayes Denoiser
    "black": "#111827",      # Exact KDE / 3-Means / Ideal Bayes
    "slate": "#64748B",      # Discriminative (CE-Only / MLP / Ridge / LDA)
    "brown": "#8C564B",      # Native C++ Cobweb
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#334155",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig, name: str, tight: bool = True):
    kw = dict(bbox_inches="tight", pad_inches=0.03) if tight else {}
    fig.savefig(os.path.join(OUT_PAPER, f"{name}.pdf"), **kw)
    fig.savefig(os.path.join(OUT_PNG, f"{name}.png"), dpi=220, **kw)
    plt.close(fig)
    print(f"Saved {name}.pdf/.png")


def _load_in_img(key: str, idx: int = 0, blur_sigma: float = 0.0) -> np.ndarray:
    if not _TAXO_CACHE:
        _TAXO_CACHE["meta"] = np.load(os.path.join(TAXO, "meta.npz"), allow_pickle=True)
        classes = json.load(open(os.path.join(TAXO, "classes.json")))
        _TAXO_CACHE["by_name"] = {c["name"]: c for c in classes}
    c = _TAXO_CACHE["by_name"][CLASS_MAP[key]]
    meta = _TAXO_CACHE["meta"]
    pool = np.flatnonzero((meta["class_idx"] == c["index"]) & (meta["split"] == 1))
    im = Image.open(os.path.join(IN_VAL, str(meta["filename"][pool[idx]]))).convert("RGB")
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2)).resize((128, 128), Image.BICUBIC)
    if blur_sigma > 0:
        im = im.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
    return np.asarray(im, dtype=np.uint8)


def _load_cifar_test_img(idx: int) -> tuple[np.ndarray, str]:
    with open(CIFAR_TEST, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    arr = d[b"data"][idx].reshape(3, 32, 32).transpose(1, 2, 0)
    im = np.asarray(Image.fromarray(arr).resize((128, 128), Image.BICUBIC), dtype=np.uint8)
    cnts = np.load(CIFAR10H_COUNTS)[idx]
    p = cnts / cnts.sum()
    names = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    o = np.argsort(-p)
    return im, f"{names[o[0]]} {p[o[0]]:.0%}\n{names[o[1]]} {p[o[1]]:.0%}"


def _find_cifar_vehicle_ambig() -> int:
    cnts = np.load(CIFAR10H_COUNTS)
    p = cnts / cnts.sum(axis=1, keepdims=True)
    for i in range(len(p)):
        if p[i, 1] > 0.45 and p[i, 9] > 0.30 and p[i, 1] + p[i, 9] > 0.90:
            return i
    return 100


def _load_celeba_thumb(idx: int = 0) -> np.ndarray:
    z = np.load(os.path.join(ROOT, "results", "fig1_celeba_thumbs.npz"))
    return z["images"][idx]


# =============================================================================
# FIGURE 1: Architecture + Neurosymbolic Pairing + 4 Natural-Photograph Domains
# =============================================================================
def plot_fig1():
    fig = plt.figure(figsize=(7.0, 2.82))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44.5)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, title, tc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9", fc=fc, ec=ec, lw=1.15))
        ax.text(x + w / 2, y + h - 1.25, title, ha="center", va="top", fontsize=7.7, fontweight="bold", color=tc)

    def place_img(img, x, y, w, h, border="#CBD5E1"):
        ax.imshow(img, extent=[x, x + w, y, y + h], aspect="auto", zorder=3)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=border, lw=1.0, zorder=4))

    ax.text(0.5, 43.8, "(a) Shared Visual Pipeline: Diffusion Prior, Symbolic Tree, and Exact Smoothing Controls", fontsize=8.5, fontweight="bold", color="#0F172A", va="top")

    box(0.6, 26.8, 14.8, 14.0, "#FFF7ED", OI["vermilion"], "1. Photo $x$", "#9A3412")
    place_img(_load_in_img("jeep", 2), 4.6, 30.8, 6.8, 6.4, OI["vermilion"])
    ax.text(8.0, 28.6, "CIFAR-10H,\nImageNet, CelebA", ha="center", va="center", fontsize=7.2, color="#334155", linespacing=1.08)

    box(17.5, 26.8, 19.6, 14.0, "#EFF6FF", OI["blue"], "2. Frozen ViT", OI["blue"])
    ax.text(27.3, 36.3, "Self-supervised (0 labels)", ha="center", va="center", fontsize=7.2, color="#334155")
    ax.add_patch(FancyBboxPatch((18.9, 31.3), 16.8, 3.1, boxstyle="round,pad=0.2,rounding_size=0.5", fc="white", ec="#93C5FD", lw=0.85))
    ax.text(27.3, 32.85, "$z = f(x) \\in \\mathbb{R}^{256}$", ha="center", va="center", fontsize=7.7, fontweight="bold", color="#1E3A8A")
    ax.text(27.3, 28.7, "Shared by all models", ha="center", va="center", fontsize=7.2, color="#475569")

    box(39.2, 26.8, 33.4, 14.0, "#EEF2FF", OI["blue"], "3. Diffusion + Cobweb Pairing", OI["blue"])
    ax.text(55.9, 34.4, "Per-class LoRA (random or pretrained RCG)\nMulti-scale denoising ($t\\in[50,900]$, 1–64 passes)\nNeurosymbolic readout: Diffusion + Cobweb",
            ha="center", va="center", fontsize=6.9, color="#1E293B", linespacing=1.22)
    ax.text(55.9, 28.5, "No stored images (~590k weights/class)", ha="center", va="center", fontsize=7.1, color="#475569")

    box(74.7, 26.8, 24.7, 14.0, "#F0FDF4", OI["green"], "4. Controls & Baselines", "#065F46")
    ax.text(87.05, 33.4, "Exact Denoiser($t$) & KDE($t$)\nGCM, 1-NN, Proto, Shrunk LDA\nDIVA, Gauss., CE-Only, MLP, Ridge",
            ha="center", va="center", fontsize=7.2, color="#1E293B", linespacing=1.22)

    for x0, x1 in [(15.6, 17.3), (37.3, 39.0), (72.8, 74.5)]:
        ax.annotate("", xy=(x1, 33.8), xytext=(x0, 33.8), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.2, mutation_scale=9))

    ax.text(0.5, 25.0, "(b) Natural-Photograph Stimulus Case Studies", fontsize=8.5, fontweight="bold", color="#0F172A", va="top")

    panels = [
        (0.6, 23.6, "1. CIFAR-10H Human", OI["blue"]),
        (25.2, 24.6, "2. 6-Pair Exceptions", OI["vermilion"]),
        (50.8, 24.6, "3. Similarity Levels", OI["green"]),
        (76.4, 23.0, "4. Celebrity Faces", OI["purple"]),
    ]
    for x, w, title, col in panels:
        ax.add_patch(FancyBboxPatch((x, 0.7), w, 21.5, boxstyle="round,pad=0.3,rounding_size=0.8", fc="#FAFAFA", ec="#CBD5E1", lw=0.85))
        ax.text(x + w / 2, 21.4, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=col)

    c_im1, c_lb1 = _load_cifar_test_img(200)
    c_im2, c_lb2 = _load_cifar_test_img(_find_cifar_vehicle_ambig())
    place_img(c_im1, 2.4, 10.6, 8.6, 8.2, OI["blue"])
    ax.text(6.7, 7.2, c_lb1, ha="center", va="center", fontsize=7.2, color="#1E293B", linespacing=1.10)
    place_img(c_im2, 13.8, 10.6, 8.6, 8.2, OI["blue"])
    ax.text(18.1, 7.2, c_lb2, ha="center", va="center", fontsize=7.2, color="#1E293B", linespacing=1.10)
    ax.text(12.4, 2.7, "511k ratings + clean RTs", ha="center", va="center", fontsize=7.2, color="#475569")

    b_imgs = [
        (_load_in_img("schooner", 1, 0), "Boat\nTyp.", OI["blue"]),
        (_load_in_img("schooner", 1, 8), "Boat\n8 px", OI["blue"]),
        (_load_in_img("jeep", 2, 0), "Car\nExc.", OI["vermilion"]),
        (_load_in_img("jeep", 2, 8), "Car\n8 px", OI["vermilion"]),
    ]
    for i, (im, lb, bd) in enumerate(b_imgs):
        xi = 26.2 + i * 5.85
        place_img(im, xi, 11.2, 5.2, 7.4, bd)
        ax.text(xi + 2.6, 7.6, lb, ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.06)
    ax.text(37.5, 2.7, "6 photos/cat x 64 passes + blur", ha="center", va="center", fontsize=7.1, color="#475569")

    d_imgs = [
        (_load_in_img("sports_car", 0), "Easy\nCar"),
        (_load_in_img("schooner", 1), "Medium\nBoat"),
        (_load_in_img("siberian_husky", 2), "Hard\nHusky"),
    ]
    for i, (im, lb) in enumerate(d_imgs):
        xi = 51.8 + i * 7.75
        place_img(im, xi, 11.0, 6.9, 7.6, OI["green"])
        ax.text(xi + 3.45, 7.4, lb, ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.06)
    ax.text(63.1, 2.7, "Easy / Med / Hard streams", ha="center", va="center", fontsize=7.2, color="#475569")

    place_img(_load_celeba_thumb(0), 78.6, 10.8, 7.8, 7.8, OI["purple"])
    ax.text(82.5, 7.4, "Train ID\n(Set A)", ha="center", va="center", fontsize=7.2, color="#1E293B", linespacing=1.06)
    place_img(_load_celeba_thumb(1), 89.2, 10.8, 7.8, 7.8, OI["purple"])
    ax.text(93.1, 7.4, "Held-Out\n(Set B)", ha="center", va="center", fontsize=7.2, color="#1E293B", linespacing=1.06)
    ax.text(87.9, 2.7, "3:1 base rate & six-type", ha="center", va="center", fontsize=7.2, color="#475569")

    _save(fig, "fig1_framework_and_stimuli", tight=False)


# =============================================================================
# FIGURE 2: 3-Panel CIFAR-10H Centerpiece (Scale + N_eff, Training Curve, Crossover)
# =============================================================================
def plot_fig2():
    m13 = json.load(open(os.path.join(ROOT, "results", "r13_cifar10h_merged.json")))["online_500"]
    cr5r = json.load(open(os.path.join(ROOT, "results", "r13_curve_500_random.json")))
    cr5p = json.load(open(os.path.join(ROOT, "results", "r13_curve_500_pretrained.json")))

    ts = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900]
    m5 = m13["models"]
    neff = m13["neff_by_t"]
    t_crit5 = float(student_t.ppf(0.975, df=4))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw={"width_ratios": [1.08, 1.16, 1.0]})

    # (a) 64-Draw Scale Sweep + Effective Exemplar Count N_eff(t)
    ax = axs[0]
    for pfx, lbl, col, fmt in [
        ("diff_t", "1-Pass Diff.", OI["blue"], "-o"),
        ("exact_denoise_t", "Exact Den.($t$)", OI["sky"], "-.^"),
        ("kde_t", "KDE($t$)", OI["black"], "--s"),
    ]:
        ys = [m5[f"{pfx}{t}"]["human_ce"]["mean"] for t in ts]
        ci = [m5[f"{pfx}{t}"]["human_ce"]["ci95"] for t in ts]
        ax.errorbar(ts, ys, yerr=ci, fmt=fmt, ms=3.2, lw=1.55, color=col, capsize=1.6, label=lbl)
    ax.axhline(m5["nn1"]["human_ce"]["mean"], color=OI["slate"], ls=":", lw=1.1, label="1-NN (.798)")
    ax.axhline(m5["prototype"]["human_ce"]["mean"], color=OI["vermilion"], ls=(0, (1, 1.5)), lw=1.1, label="Proto (.774)")
    # Annotate N_eff(t) cleanly at t=50, 500, 700, 900
    ax.text(175, 0.862, "$N_{\\mathrm{eff}}\\approx 1.0$\n(1-NN)", fontsize=6.7, color="#334155", ha="center")
    ax.annotate("$N_{\\mathrm{eff}}{=}18$", xy=(700, 0.715), xytext=(640, 0.655),
                fontsize=6.7, color=OI["blue"], ha="center", arrowprops=dict(arrowstyle="->", lw=0.7, color=OI["blue"]))
    ax.set_xlabel("Evaluation Scale $t$")
    ax.set_ylabel("Human CE (nats, $\\downarrow$)")
    ax.set_xticks([100, 400, 700, 900])
    ax.set_ylim(0.63, 0.90)
    ax.set_title("(a) 64-Draw Scale Sweep", pad=6)

    # (b) Training-Length (P=1..64) x Backbone (Random vs Pretrained RCG) + Neurosymbolic Pairing
    ax = axs[1]
    ps = [1, 2, 4, 8, 16, 32, 64]
    xs = np.arange(len(ps))

    def _c_arr(cj, mk):
        ms, cis = [], []
        for p in ps:
            vals = np.array([r["passes"][str(p)]["models"][mk]["human_ce"] for r in cj["records"]])
            ms.append(float(vals.mean()))
            cis.append(t_crit5 * float(vals.std(ddof=1) / np.sqrt(len(vals))))
        return ms, cis

    r_m, r_ci = _c_arr(cr5r, "diff_all")
    rns_m, rns_ci = _c_arr(cr5r, "ns_diff_cobweb")
    p_m, p_ci = _c_arr(cr5p, "diff_all")
    pns_m, pns_ci = _c_arr(cr5p, "ns_diff_cobweb")

    ax.errorbar(xs, r_m, yerr=r_ci, fmt="-o", ms=3.5, lw=1.65, color=OI["blue"], capsize=1.6, label="Rand. Diff.")
    ax.errorbar(xs, rns_m, yerr=rns_ci, fmt="--^", ms=3.4, lw=1.45, color=OI["green"], capsize=1.5, label="Rand.+Cobweb")
    ax.errorbar(xs, p_m, yerr=p_ci, fmt="-s", ms=3.5, lw=1.75, color=OI["vermilion"], capsize=1.6, label="Pretr. Diff.")
    ax.errorbar(xs, pns_m, yerr=pns_ci, fmt=":d", ms=3.3, lw=1.35, color=OI["brown"], capsize=1.4, label="Pretr.+Cobweb")

    ex700_ref = float(np.mean([r["ref_metrics"]["exact_t700"]["human_ce"] for r in cr5r["records"]]))
    lda_ref = float(np.mean([r["ref_metrics"]["lda"]["human_ce"] for r in cr5r["records"]]))
    ax.axhline(ex700_ref, color=OI["sky"], ls="-.", lw=1.15, label=f"Exact $t{{=}}700$ ({ex700_ref:.3f})")
    ax.axhline(lda_ref, color=OI["slate"], ls=":", lw=1.15, label=f"Shrunk LDA ({lda_ref:.3f})")

    ax.set_xticks(xs)
    ax.set_xticklabels([str(p) for p in ps])
    ax.set_xlabel("Training Passes ($P$, 500 trials)")
    ax.set_ylabel("All-$t$ Human CE ($\\downarrow$)")
    ax.set_ylim(0.62, 0.828)
    ax.set_title("(b) Passes & Pretrained Prior", pad=6)

    # (c) Prototype -> Exact-Smoothing Crossover (Random Backbone, t=50, P=1..64)
    ax = axs[2]
    for rk, lbl, col, fmt in [
        ("prototype", "vs. Prototype", OI["vermilion"], "-s"),
        ("exact_t50", "vs. Exact $t{=}50$", OI["sky"], "-^"),
        ("exact_t700", "vs. Exact $t{=}700$", OI["blue"], "--o"),
    ]:
        ms, cis = [], []
        for p in ps:
            vals = np.array([r["passes"][str(p)]["agreement_t50"][rk]["same_answer"] for r in cr5r["records"]])
            ms.append(float(vals.mean()))
            cis.append(t_crit5 * float(vals.std(ddof=1) / np.sqrt(len(vals))))
        ax.errorbar(xs, ms, yerr=cis, fmt=fmt, ms=3.3, lw=1.55, color=col, capsize=1.6, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(p) for p in ps])
    ax.set_xlabel("Training Passes ($P$, Rand.)")
    ax.set_ylabel("Same-Answer Share ($t{=}50$)")
    ax.set_ylim(0.74, 0.99)
    ax.set_title("(c) Proto $\\to$ Exact Crossover", pad=6)

    fig.tight_layout(w_pad=1.0)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.48, -0.33), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.7, columnspacing=0.45, handlelength=1.3)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.33), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.7, columnspacing=0.45, handlelength=1.3)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.33), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=1, fontsize=6.7, handlelength=1.4)
    _save(fig, "fig2_cifar10h_human")


# =============================================================================
# FIGURE 3: 6-Pair Scale Smoothing + 6-Pair Unclamped Logit Agreement (6 photos x 64 passes)
# =============================================================================
def plot_fig3():
    pnames = ("car_boat", "car_dog", "boat_dog", "car_bird", "boat_bird", "dog_bird")
    pairs_r6 = [json.load(open(os.path.join(ROOT, "results", f"r6_sm98_{pk}.json")))["pairs"][pk] for pk in pnames]
    sep_ce_6 = {}
    for fn in ("r10_sep_ce_p1.json", "r10_sep_ce_p2.json", "r10_sep_ce_p3.json"):
        sep_ce_6.update(json.load(open(os.path.join(ROOT, "results", fn)))["sep_ce_all6"])
    ia_all = {}
    for fn in ("r11_item_agree_p1.json", "r11_item_agree_p2.json", "r11_item_agree_db.json"):
        p = os.path.join(ROOT, "results", fn)
        if os.path.exists(p):
            ia_all.update(json.load(open(p))["pairs"])
    ia_keys = [k for k in pnames if k in ia_all]
    n_p = len(ia_keys)
    ts = pairs_r6[0]["multi_t_kde_rcg_exact"]["t_vals"]
    t_crit24 = float(student_t.ppf(0.975, df=23))

    def _pooled6(arr_m, arr_se):
        m = np.mean(arr_m, axis=0)
        se = np.sqrt(np.sum(np.array(arr_se) ** 2, axis=0)) / len(arr_m)
        return m, t_crit24 * se

    diff_t, diff_t_ci = _pooled6([p["models"]["sep_rand_gen"]["per_t_fp32_neps32"]["typ_mean"] for p in pairs_r6],
                                 [p["models"]["sep_rand_gen"]["per_t_fp32_neps32"]["typ_se"] for p in pairs_r6])
    diff_e, diff_e_ci = _pooled6([p["models"]["sep_rand_gen"]["per_t_fp32_neps32"]["exc_mean"] for p in pairs_r6],
                                 [p["models"]["sep_rand_gen"]["per_t_fp32_neps32"]["exc_se"] for p in pairs_r6])
    kde_t, kde_t_ci = _pooled6([p["multi_t_kde_rcg_exact"]["typ_mean"] for p in pairs_r6],
                               [p["multi_t_kde_rcg_exact"]["typ_se"] for p in pairs_r6])
    kde_e, kde_e_ci = _pooled6([p["multi_t_kde_rcg_exact"]["exc_mean"] for p in pairs_r6],
                               [p["multi_t_kde_rcg_exact"]["exc_se"] for p in pairs_r6])
    ce_e, ce_e_ci = _pooled6([sep_ce_6[k]["per_t_exc_mean"] for k in pnames],
                             [sep_ce_6[k]["per_t_exc_se"] for k in pnames])

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.12))
    ax = axs[0]
    ax.errorbar(ts, diff_t, yerr=diff_t_ci, fmt="-s", ms=3.5, lw=1.7, color=OI["blue"], capsize=2.0, label="Diff. Typical")
    ax.errorbar(ts, diff_e, yerr=diff_e_ci, fmt="--o", ms=3.6, lw=1.7, color=OI["blue"], mfc="white", mew=1.2, capsize=2.0, label="Diff. Exception")
    ax.errorbar(ts, kde_t, yerr=kde_t_ci, fmt="-^", ms=3.3, lw=1.4, color=OI["black"], capsize=1.8, label="KDE($t$) Typical")
    ax.errorbar(ts, kde_e, yerr=kde_e_ci, fmt=":^", ms=3.5, lw=1.5, color=OI["black"], capsize=1.8, label="KDE($t$) Exception")
    ax.errorbar(ts, ce_e, yerr=ce_e_ci, fmt="-.d", ms=3.4, lw=1.5, color=OI["slate"], capsize=1.8, label="Sep. CE-Only Exc.")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=1.0)
    ax.set_xlabel("Evaluation Noise Scale $t$")
    ax.set_ylabel("6-Pair Accuracy (95% $t$-CI)")
    ax.set_xticks([100, 300, 500, 700, 800])
    ax.set_ylim(0.40, 1.02)
    ax.set_title("(a) 6-Pair Scale Smoothing (6 photos/cat)", pad=6)

    ax = axs[1]
    t_crit16 = float(student_t.ppf(0.975, df=15))
    t_ia = ia_all[ia_keys[0]]["t_vals"]
    for key, lbl, col, fmt in [
        ("exact_denoise_t", "Exact Denoiser($t$)", OI["sky"], "-s"),
        ("kde_matched_t", "Matched KDE($t$)", OI["black"], "--v"),
        ("gcm_c16", "GCM ($c{=}16$)", OI["green"], "-o"),
        ("proto", "Prototype", OI["vermilion"], "--^"),
        ("mlp", "MLP", OI["slate"], ":d"),
        ("cobweb", "Cobweb", OI["brown"], "-.D"),
    ]:
        ms = np.mean([ia_all[pk]["spearman_all"][key]["mean"] for pk in ia_keys], axis=0)
        se = np.sqrt(np.sum([np.array(ia_all[pk]["spearman_all"][key]["se"]) ** 2 for pk in ia_keys], axis=0)) / n_p
        ax.errorbar(t_ia, ms, yerr=t_crit16 * se, fmt=fmt, ms=3.5, lw=1.6, color=col, capsize=1.8, label=lbl)
    ax.set_xlabel("Diffusion Evaluation Scale $t$")
    ax.set_ylabel("Unclamped Logit $\\rho$ (95% $t$-CI)")
    ax.set_xticks([100, 300, 500, 700, 800])
    ax.set_ylim(0.65, 1.01)
    ax.set_title("(b) Memorizing Regime Logit Agreement", pad=6)

    fig.tight_layout(w_pad=1.5)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=7.2, columnspacing=0.6, handlelength=1.5)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.32), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=7.2, columnspacing=0.6, handlelength=1.5)
    _save(fig, "fig3_exceptions_and_item_agreement")


# =============================================================================
# FIGURE 4: Dot-Whisker 3-Family Clustering + Visual Similarity Gradient
# =============================================================================
def plot_fig4():
    t2 = json.load(open(os.path.join(ROOT, "results", "r10_track2_fixes.json")))
    r6_bl = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))["models"]
    r9_p45 = json.load(open(os.path.join(ROOT, "results", "r9_nat_p45.json")))["hc84_2x3_random_order"]
    r11_cl = json.load(open(os.path.join(ROOT, "results", "r11_clustering_fixes.json")))
    r12 = json.load(open(os.path.join(ROOT, "results", "r12_consistency_controls.json")))
    cw_cl = r12["cobweb_native_clustering"]
    t_crit24 = float(student_t.ppf(0.975, df=23))

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.08), gridspec_kw={"width_ratios": [1.08, 1.0]})

    ax = axs[0]
    mc = t2["matched_clustering_hc84"]
    m_mc = mc["models"]
    m11 = r11_cl["matched_3fam"]
    items = [
        ("Offline 3-Means", m_mc["kmeans_20"]["nofb"], OI["black"], "s"),
        ("Soft-Proto ($\\tau{=}.04$)", m_mc["soft_proto_tau04"]["nofb"], OI["orange"], "^"),
        ("Online Gauss. (dev)", m_mc["online_gauss_tuned"]["nofb"], OI["orange"], "v"),
        ("Soft-Proto (dev .02)", m_mc["soft_proto_tau02"]["nofb"], OI["orange"], "^"),
        ("Denoising Diffusion", mc["diffusion_saved_r6"], OI["blue"], "o"),
        ("Pseudo-CE (dev .20)", m11["pseudo_ce_dev_tuned"]["nofb"], OI["slate"], "d"),
        ("Cobweb (label-free)", cw_cl["matched_3fam"], OI["brown"], "X"),
        ("GCM ($c{=}16$)", r6_bl["gcm_c16"]["hc84"]["nofb"], OI["green"], "P"),
        ("DIVA (Kurtz)", m11["diva_kurtz_dev_tuned"]["nofb"], OI["purple"], "D"),
        ("Prototype", r6_bl["proto_c16"]["hc84"]["nofb"], OI["vermilion"], "<"),
        ("SUSTAIN", r6_bl["sustain"]["hc84"]["nofb"], OI["green"], ">"),
    ]
    items = list(reversed(items))
    yy = np.arange(len(items))
    ax.axvline(0.50, color="#DC2626", ls="--", lw=1.1, label="Null 95th pct (.50)")
    for i, (lbl, st, col, mk) in enumerate(items):
        is_diff = lbl.startswith("Denoising Diffusion")
        ax.errorbar(st["mean"], i, xerr=t_crit24 * st["se"], fmt=mk,
                    ms=5.8 if is_diff else 4.4, lw=1.9 if is_diff else 1.3,
                    color=col, capsize=2.0, zorder=6 if is_diff else 4)
        if is_diff:
            ax.axhspan(i - 0.42, i + 0.42, color="#EFF6FF", zorder=1)
    ax.set_yticks(yy)
    ax.set_yticklabels([x[0] for x in items], fontsize=7.5)
    ax.set_xlabel("3-Family Accuracy (95% $t$-CI)")
    ax.set_xlim(0.42, 0.94)
    ax.set_title("(a) 3-Family Clustering ($N{=}24$)", pad=6)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.0)

    ax = axs[1]
    lvs = ["easy_cross_sup", "med_cross_basic", "hard_fine_breeds"]
    xd = np.arange(3)
    da = t2["difficulty_additions"]
    vd = r11_cl["visual_difficulty"]
    series = [
        ("Offline 3-Means", [r9_p45[l]["kmeans_20"] for l in lvs], OI["black"], "-+", 1.4),
        ("Online Gauss. (dev)", [da[l]["online_gauss_tuned"]["nofb"] for l in lvs], OI["orange"], "--^", 1.55),
        ("Soft-Proto (dev .02)", [da[l]["soft_proto_tau02"]["nofb"] for l in lvs], OI["vermilion"], "-.o", 1.45),
        ("Denoising Diffusion", [r9_p45[l]["pure_gen_iso"]["nofb"] for l in lvs], OI["blue"], "-s", 2.0),
        ("Pseudo-CE (dev .20)", [vd[l]["pseudo_ce_dev_tuned"]["nofb"] for l in lvs], OI["slate"], "--d", 1.55),
        ("DIVA (Kurtz)", [vd[l]["diva_kurtz_dev_tuned"]["nofb"] for l in lvs], OI["purple"], ":D", 1.4),
        ("Cobweb (label-free)", [cw_cl["visual_difficulty"][l] for l in lvs], OI["brown"], ":X", 1.65),
    ]
    for lbl, st, col, fmt, lw in series:
        ax.errorbar(xd, [x["mean"] for x in st], yerr=[t_crit24 * x["se"] for x in st],
                    fmt=fmt, ms=4.2, lw=lw, color=col, capsize=2.0, label=lbl)
    ax.set_xticks(xd)
    ax.set_xticklabels(["Easy\n(Car/Dog/Bird)", "Medium\n(Jeep/Boat/Eagle)", "Hard\n(3 Dog Breeds)"], fontsize=7.4)
    ax.set_ylabel("Unlabeled Accuracy (95% $t$-CI)")
    ax.set_ylim(0.36, 1.03)
    ax.set_title("(b) Visual Similarity Gradient", pad=6)

    fig.tight_layout(w_pad=1.75)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.48, -0.35), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=7.2, columnspacing=0.6, handlelength=1.5)
    _save(fig, "fig4_clustering_controls")


# =============================================================================
# FIGURE 5: Neurosymbolic Partner Control + Base-Rate Transfer on Faces
# =============================================================================
def plot_fig5():
    m13 = json.load(open(os.path.join(ROOT, "results", "r13_cifar10h_merged.json")))
    pc5 = m13["online_500"]["neurosymbolic_tests"]["calibrated_logprob_partner_control"]
    pc2 = m13["online_2000"]["neurosymbolic_tests"]["calibrated_logprob_partner_control"]
    ag5 = m13["online_500"]["item_agreement"]["diff_all"]
    ag2 = m13["online_2000"]["item_agreement"]["diff_all"]

    r6_bl = json.load(open(os.path.join(ROOT, "results", "r6_baselines.json")))["models"]
    r12 = json.load(open(os.path.join(ROOT, "results", "r12_consistency_controls.json")))
    r6_ce = json.load(open(os.path.join(ROOT, "results", "r6_celeba_all.json")))["models"]
    r13_nn = json.load(open(os.path.join(ROOT, "results", "r13_table2_1nn_holm.json")))["nn1"]
    gb_meta = json.load(open(os.path.join(ROOT, "results", "r6_celeba_all.json")))["gb88_reference"]
    t_crit24 = float(student_t.ppf(0.975, df=23))

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.04), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # (a) Neurosymbolic Partner Control: Pairing 1-pass Diffusion with Comparable/Weaker Cognitive Models
    ax = axs[0]
    partners = [
        ("Cobweb\nCE 1.01/.90\n$\\rho{=}.70$", "cobweb_raw", OI["brown"]),
        ("Online Gauss.\nCE .76/.75\n(tuned)", "og_val", OI["orange"]),
        ("Prototype\nCE .77/.76\n$\\rho{=}.95$", "prototype", OI["vermilion"]),
        ("DIVA\nCE .82/.76\n(tuned)", "diva_val", OI["purple"]),
    ]
    x = np.arange(len(partners))
    w = 0.36
    v5 = [-pc5[k]["mean_delta_vs_diff"] for _, k, _ in partners]
    v2 = [-pc2[k]["mean_delta_vs_diff"] for _, k, _ in partners]
    ax.bar(x - w / 2, v5, width=w, color=OI["blue"], edgecolor="#1E293B", lw=0.7, label="500 trials ($N{=}8$)")
    ax.bar(x + w / 2, v2, width=w, color=OI["green"], edgecolor="#1E293B", lw=0.7, hatch="///", label="2,000 trials ($N{=}5$)")
    for i, (_, k, _) in enumerate(partners):
        ax.text(i - w / 2, v5[i] + 0.0018, f"{v5[i]:.3f}", ha="center", va="bottom", fontsize=6.8, color="#0F172A")
        ax.text(i + w / 2, v2[i] + 0.0018, f"{v2[i]:.3f}", ha="center", va="bottom", fontsize=6.8, color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in partners], fontsize=6.8)
    ax.set_ylabel("CE Gain ($-\\Delta$ HCE, $\\uparrow$)")
    ax.set_ylim(0.0, 0.064)
    ax.set_title("(a) Neurosymbolic Partner Gain vs. Overlap", pad=6)

    # (b) Base-Rate Transfer on Identity-Disjoint Faces (3:1)
    ax = axs[1]
    sx = np.arange(4)
    ax.plot(sx, gb_meta["equal_prior_ideal_marginal"], "-k", lw=2.0, label=f"Equal-Prior Bayes ({gb_meta['equal_prior_ideal_marginal'][0]:.2f})")
    ax.plot(sx, gb_meta["normative_25_marginal"], "--", color=OI["slate"], lw=1.5, label=f"Prior Bayes ({gb_meta['normative_25_marginal'][0]:.2f})")
    for m, se, name, col, fmt in [
        (r6_bl["proto_c16"]["gb88"]["marginal_mean"], r6_bl["proto_c16"]["gb88"]["marginal_se"], "Prototype", OI["vermilion"], "--s"),
        (r12["online_gauss_tuned"]["gb88"]["marginal_mean"], r12["online_gauss_tuned"]["gb88"]["marginal_se"], "Online Gauss.", OI["orange"], "-^"),
        (r12["diva_kurtz"]["gb88"]["marginal_mean"], r12["diva_kurtz"]["gb88"]["marginal_se"], "DIVA", OI["purple"], "-.D"),
        (r6_ce["sep_rand_gen"]["gb88"]["marginal_lik_only"]["mean"], r6_ce["sep_rand_gen"]["gb88"]["marginal_lik_only"]["se"], "Diffusion", OI["blue"], "-o"),
        (r13_nn["gb88"]["marginal_mean"], r13_nn["gb88"]["marginal_se"], "1-NN", OI["sky"], ":P"),
        (r6_bl["gcm_c16"]["gb88"]["marginal_mean"], r6_bl["gcm_c16"]["gb88"]["marginal_se"], "GCM", OI["green"], ":v"),
        (r6_ce["sep_pre_gen"]["gb88"]["marginal_lik_only"]["mean"], r6_ce["sep_pre_gen"]["gb88"]["marginal_lik_only"]["se"], "Pretr. Diff.", OI["brown"], ":X"),
    ]:
        ax.errorbar(sx, m, yerr=t_crit24 * np.array(se), fmt=fmt, ms=3.5, lw=1.45, color=col, capsize=1.6, label=f"{name} ({m[0]:.2f})")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=0.9)
    ax.set_xticks(sx)
    ax.set_xticklabels(["S1\n(Strong)", "S2", "S3", "S4\n(Weak)"])
    ax.set_xlabel("Symptom Predictive Strength")
    ax.set_ylabel("P(Rare Disease) (95% $t$-CI)")
    ax.set_ylim(0.02, 0.78)
    ax.set_title("(b) Base-Rate Transfer on Faces (3:1)", pad=6)

    fig.tight_layout(w_pad=1.5)
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.50, -0.44), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=7.0, columnspacing=0.6, handlelength=1.4)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.50, -0.46), frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=2, fontsize=6.7, columnspacing=0.45, handlelength=1.3)
    _save(fig, "fig5_neurosymbolic_and_baserate")


def main():
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    print("ALL 5 ROUND-13 HIGH-FONT OKABE-ITO FIGURES BUILT!")


if __name__ == "__main__":
    main()
