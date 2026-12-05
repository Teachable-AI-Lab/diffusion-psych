"""Analysis and figures for the diffusion-psych CogSci 2027 paper.

  python scripts/analyze.py --tag main --learners modes,gcm,prototype,cobweb_photo --conditions canonical,varied

Reads results/<design>/<learner>_<condition>_<tag>/subj_XXX.json (written by scripts/run_experiment.py), human data from
data_human/*.csv (never typed into code), and writes
  figures/<design>_<condition>.pdf/.png     one panel per learner (shj also figures/shj_all_<condition>)
  results/summary_<tag>.json, docs/RESULTS_<tag>.md
Missing designs, learners or conditions are skipped. Each signature check is pass / fail / n.a. with its numbers.
All statistics are over simulated participants (mean of per-participant proportions, 95% t interval).
Responses are the sampled choices (Luce rule); the mean posterior is a secondary measure.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import traceback

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
from dpsych import designs as D  # noqa: E402

HUMAN = os.path.join(ROOT, "data_human")
FIGS = os.path.join(ROOT, "figures")
LEARNER_NAME = {"modes": "Diffusion (modes)", "diffusion": "Diffusion (gradient)", "gcm": "GCM",
                "prototype": "Prototype", "cobweb_photo": "Cobweb (photo)"}
# Okabe-Ito (colorblind safe)
C_BLACK, C_ORANGE, C_SKY, C_GREEN, C_VERM, C_BLUE, C_PINK = ("#000000", "#E69F00", "#56B4E9", "#009E73", "#D55E00",
                                                              "#0072B2", "#CC79A7")
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "figure.dpi": 120, "lines.linewidth": 1.0})

SHJ = {}  # (condition, learner) -> {type: dict} filled by an_shj, used by an_shj_all


# ------------------------------------------------------------------ helpers
def lname(l):
    return LEARNER_NAME.get(l, l)


def load(design, learner, cond, tag):
    d = os.path.join(ROOT, "results", design, f"{learner}_{cond}_{tag}")
    recs = []
    for f in sorted(glob.glob(os.path.join(d, "subj_*.json"))):
        try:
            recs.append(json.load(open(f)))
        except Exception as e:  # truncated file etc.
            print(f"  skip unreadable {f}: {e}")
    return recs


def ci_mean(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (float("nan"),) * 3
    m = float(x.mean())
    if len(x) < 2:
        return m, float("nan"), float("nan")
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return m, m - h, m + h


def subj_p(a):  # a: (S, 2) = (num, den) per participant
    a = np.asarray(a, dtype=float)
    return a[..., 0] / np.where(a[..., 1] > 0, a[..., 1], np.nan)


def est(a):
    return ci_mean(subj_p(a))


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan")
    return float(stats.spearmanr(x[ok], y[ok])[0])


def fmt(v, d=3):
    return "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def chk(name, ok, detail):
    return {"name": name, "passed": None if ok is None else bool(ok), "detail": detail}


def row_key(row):
    return "same" if "same" in row else "fresh"


def collect(recs, tkey, group, stat):
    """group(row, rec) -> key or None; stat(row, rec, r) -> (num, den). Returns {key: (S, 2) array}."""
    out = {}
    for si, rec in enumerate(recs):
        for row in rec["tests"].get(tkey, []):
            g = group(row, rec)
            if g is None:
                continue
            n, d = stat(row, rec, row[row_key(row)])
            out.setdefault(g, np.zeros((len(recs), 2)))[si] += (n, d)
    return out


def st_choice(label):
    return lambda row, rec, r: (sum(c == label for c in r["choice"]), len(r["choice"]))


def st_post(labels, label):
    i = list(labels).index(label)
    return lambda row, rec, r: (float(np.asarray(r["post"])[:, i].sum()), len(r["post"]))


def new_fig(n, ncols=2, w=3.3, h=2.5):
    ncols = max(1, min(n, ncols))
    nrows = math.ceil(n / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    axs = axs.ravel()
    for ax in axs[n:]:
        ax.axis("off")
    return fig, axs[:n]


def save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def errbar(ax, x, e, **kw):
    m, lo, hi = e
    if math.isnan(m):
        return
    yerr = None if math.isnan(lo) else [[m - lo], [hi - m]]
    ax.errorbar([x], [m], yerr=yerr, **kw)


# ------------------------------------------------------------------ Medin & Schaffer 1978
def an_ms(design, data, cond, tag):
    exp = design.name
    h = pd.read_csv(os.path.join(HUMAN, f"{exp}_human.csv"), dtype={"Item": str})
    # Human A-confidence: rating of the item's own category for A items, 7 - rating for B items (the rating scale is
    # 1-6; judgement call, validated below against the design's human_order, which is the paper's x-axis order).
    aconf = {r.Item: (r.Rating if r.Category == "A" else 7 - r.Rating) for r in h.itertuples()}
    order = [i for i in design.extra["human_order"] if i in aconf]
    odd = rho([aconf[i] for i in order], list(range(len(order))))
    kinds = {it.name: it.kind for it in design.test}
    lab = {it.name: it.label for it in design.test}
    fig, axs = new_fig(len(data))
    res = {}
    for ax, (learner, recs) in zip(axs, data.items()):
        pc = collect(recs, "transfer", lambda row, rec: row["item"], st_choice("A"))
        pp = collect(recs, "transfer", lambda row, rec: row["item"], st_post(design.labels, "A"))
        pa = {i: est(a) for i, a in pc.items()}
        pb = {i: est(a) for i, a in pp.items()}
        items = [i for i in order if i in pa]
        r1 = rho([pa[i][0] for i in items], [aconf[i] for i in items])
        r2 = rho([pb[i][0] for i in items], [aconf[i] for i in items])
        acc = {i: (pa[i][0] if lab[i] == "A" else 1 - pa[i][0]) for i in items}
        checks = []
        if exp == "ms78_exp1" and len(items) == 12:
            top2 = set(sorted(acc, key=acc.get, reverse=True)[:2])
            checks.append(chk("1: prototypes 6 and 10 most accurate", top2 == {"6", "10"},
                              f"acc6={fmt(acc['6'])} acc10={fmt(acc['10'])} top2={sorted(top2)}"))
            checks.append(chk("2: item 10 more accurate than 6", acc["10"] > acc["6"],
                              f"acc10={fmt(acc['10'])} acc6={fmt(acc['6'])}"))
            old = {i: acc[i] for i in items if kinds[i].endswith("Old")}
            checks.append(chk("3: item 15 least accurate old item", min(old, key=old.get) == "15",
                              f"acc15={fmt(acc['15'])} lowest old={min(old, key=old.get)}={fmt(min(old.values()))}"))
            pairs = [("5", "3"), ("13", "8"), ("4", "14")]  # novel A vs matching novel B (pairing = listed order)
            checks.append(chk("4: novel A items (5,13,4) more accurate than novel B (3,8,14)",
                              all(acc[a] > acc[b] for a, b in pairs),
                              " ".join(f"{a}:{fmt(acc[a], 2)}>{b}:{fmt(acc[b], 2)}" for a, b in pairs)))
        elif exp == "ms78_exp2" and "7" in pa and "4" in pa:
            checks.append(chk("item 7 more accurate than item 4", pa["7"][0] > pa["4"][0],
                              f"P(A)7={fmt(pa['7'][0])} P(A)4={fmt(pa['4'][0])}"))
        plot_ms(ax, design, items, pa, r1, learner)
        res[learner] = {"n": len(recs), "rho": {"human_aconf_choice": r1, "human_aconf_post": r2},
                        "checks": checks, "p_a": {i: pa[i][0] for i in items},
                        "p_a_post": {i: pb[i][0] for i in items}, "human_order_check_rho": odd}
    save(fig, f"{exp}_{cond}")
    return res


def headroom(ax, frac=0.42):
    """Extend the y axis upward so a legend sits above the data (ticks stay within the data range)."""
    lo, hi = ax.get_ylim()
    ticks = [t for t in ax.get_yticks() if lo - 1e-9 <= t <= hi + 1e-9]
    ax.set_ylim(lo, hi + frac * (hi - lo))
    ax.set_yticks(ticks)
    ax.spines["left"].set_bounds(lo, hi)


def plot_ms(ax, design, items, pa, r, learner):
    x = {i: k for k, i in enumerate(items)}
    kinds = {it.name: it.kind for it in design.test}
    handles = []
    for kind in ("A-Old", "A-New", "B-Old", "B-New"):
        its = [i for i in items if kinds[i] == kind]
        fill = "white" if kind[0] == "A" else "black"
        mk = "o" if kind.endswith("Old") else "^"
        xs = [x[i] for i in its]
        ax.plot(xs, [pa[i][0] for i in its], color="0.4", lw=0.7, zorder=1)
        for i in its:
            errbar(ax, x[i], (pa[i][0], max(pa[i][1], 0.0), min(pa[i][2], 1.0)), fmt="none", ecolor="0.3", elinewidth=0.7, capsize=1.5, zorder=2)
        ax.scatter(xs, [pa[i][0] for i in its], marker=mk, s=22, facecolor=fill, edgecolor="black", zorder=3, lw=0.8)
        handles.append(Line2D([], [], marker=mk, ls="", mfc=fill, mec="black", ms=4.5, label=kind))
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels(items)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Items ordered by human Category A confidence")
    ax.set_ylabel("P(Category A)")
    ax.set_title(lname(learner))
    headroom(ax)
    ax.legend(handles=handles, title=f"Spearman $\\rho$ = {fmt(r, 2)}", loc="upper left", frameon=False, ncol=4,
              handlelength=1, columnspacing=0.8)


# ------------------------------------------------------------------ Hayes-Roth & Hayes-Roth 1977
def an_hr77(design, data, cond, tag):
    h = pd.read_csv(os.path.join(HUMAN, "hr77_human.csv"), dtype={"code": str}).set_index("code")
    kinds = {it.name: it.kind for it in design.test}
    lab = {it.name: it.label for it in design.test}
    L = list(design.labels)
    i1, i2 = L.index("1"), L.index("2")

    def st_c(row, rec, r):
        c = r["choice"]
        return sum(x == "1" for x in c), sum(x in ("1", "2") for x in c)

    def st_p(row, rec, r):
        p = np.asarray(r["post"])
        den = p[:, i1] + p[:, i2]
        ok = den > 0
        return float((p[ok, i1] / den[ok]).sum()), int(ok.sum())

    def st_f(row, rec, r):
        f = np.asarray(r.get("fam", [np.nan]), dtype=float)
        f = f[np.isfinite(f)]
        return float(f.sum()), len(f)

    grp = lambda row, rec: row["item"]  # noqa: E731
    fig, axs = new_fig(2 * len(data))
    res = {}
    hc = {c: -h.loc[c, "classification_rating"] for c in h.index}  # positive = Club 1
    hr = {c: h.loc[c, "recog_rating"] for c in h.index}
    G = {"proto": lambda k: k == "Prototype", "t1hi": lambda k: k == "1 Transform (Freq=10)",
         "t1lo": lambda k: k == "1 Transform (Freq=1)", "t2": lambda k: k.startswith("2 Transform")}
    gitems = {g: [c for c in kinds if f(kinds[c]) and lab[c] in ("1", "2")] for g, f in G.items()}
    hacc = lambda c: hc[c] if lab[c] == "1" else -hc[c]  # noqa: E731
    h_rec = np.mean([hr[c] for c in gitems["t1hi"]]) - np.mean([hr[c] for c in gitems["t1lo"]])
    h_cls = np.mean([hacc(c) for c in gitems["t1hi"]]) - np.mean([hacc(c) for c in gitems["t1lo"]])
    for k, (learner, recs) in enumerate(data.items()):
        pc = collect(recs, "final", grp, st_c)
        pp = collect(recs, "final", grp, st_p)
        pf = collect(recs, "final", grp, st_f)
        P1 = {c: est(a) for c, a in pc.items()}
        P1p = {c: est(a) for c, a in pp.items()}
        F = {c: est(a) for c, a in pf.items()}
        codes = [c for c in h.index if c in P1]
        r_cls = rho([P1[c][0] for c in codes], [hc[c] for c in codes])
        r_cls_p = rho([P1p[c][0] for c in codes if c in P1p], [hc[c] for c in codes if c in P1p])
        fc = [c for c in codes if c in F and not math.isnan(F[c][0])]
        r_rec = rho([F[c][0] for c in fc], [hr[c] for c in fc]) if len(fc) >= 3 else float("nan")
        # per-participant group accuracy / familiarity
        sp = {c: subj_p(a) for c, a in pc.items()}
        sf = {c: subj_p(a) for c, a in pf.items()}
        gacc = {g: np.nanmean([sp[c] if lab[c] == "1" else 1 - sp[c] for c in its if c in sp], axis=0)
                if any(c in sp for c in its) else None for g, its in gitems.items()}
        grec = {g: np.nanmean([sf[c] for c in its if c in sf], axis=0) if any(c in sf for c in its) else None
                for g, its in gitems.items()}
        checks = []
        if all(gacc[g] is not None for g in G):
            m = {g: float(np.nanmean(v)) for g, v in gacc.items()}
            checks.append(chk("prototype classified best (never seen)", m["proto"] > max(m["t1hi"], m["t1lo"], m["t2"]),
                              " ".join(f"{g}={fmt(v, 2)}" for g, v in m.items())))
            t1 = np.nanmean([gacc["t1hi"], gacc["t1lo"]], axis=0)
            checks.append(chk("1-transform > 2-transform", float(np.nanmean(t1)) > m["t2"],
                              f"1T={fmt(float(np.nanmean(t1)), 2)} 2T={fmt(m['t2'], 2)}"))
            dc = ci_mean(gacc["t1hi"] - gacc["t1lo"])
            if grec["t1hi"] is not None and np.isfinite(grec["t1hi"]).any():
                dr = ci_mean(grec["t1hi"] - grec["t1lo"])
                ok = None if any(math.isnan(v) for v in dr + dc) else (dr[1] > 0 and dc[1] <= 0 <= dc[2])
                checks.append(chk("frequency raises recognition, not classification (10 vs 1 presentations, 1-transforms)",
                                  ok, f"recog diff {fmt(dr[0], 2)} [{fmt(dr[1], 2)},{fmt(dr[2], 2)}]; "
                                      f"class acc diff {fmt(dc[0], 3)} [{fmt(dc[1], 3)},{fmt(dc[2], 3)}]; "
                                      f"human recog diff {fmt(h_rec, 2)}, human class diff {fmt(h_cls, 2)} (rating units)"))
            else:
                checks.append(chk("frequency raises recognition, not classification", None, "no recognition values"))
        # figure
        a1, a2 = axs[2 * k], axs[2 * k + 1]
        plot_hr(a1, design, h, P1, "classification_rating", -1, "P(Club 1 | Club 1 or 2)", r_cls, kinds, lab, (0, 1))
        plot_hr(a2, design, h, F, "recog_rating", 1, "Familiarity (model units)", r_rec, kinds, lab, None)
        a1.set_title(f"{lname(learner)}: classification")
        a2.set_title(f"{lname(learner)}: recognition")
        res[learner] = {"n": len(recs), "rho": {"classification": r_cls, "classification_post": r_cls_p,
                                                "recognition": r_rec},
                        "checks": checks, "p_club1": {c: P1[c][0] for c in codes}}
    save(fig, f"hr77_{cond}")
    return res


HR_STYLE = [("Prototype", "*", C_BLACK), ("1 Transform", "o", C_BLUE), ("2 Transform", "s", C_GREEN),
            ("Either", "D", C_ORANGE), ("Neither", "P", C_VERM)]


def plot_hr(ax, design, h, vals, hcol, sign, ylabel, r, kinds, lab, ylim):
    codes = [c for c in h.sort_values(hcol, ascending=(sign < 0)).index if c in vals and not math.isnan(vals[c][0])]
    if not codes:
        ax.axis("off")
        ax.text(0.5, 0.5, "no recognition measure for this learner", ha="center", va="center", transform=ax.transAxes)
        return
    for gname, mk, col in HR_STYLE:
        its = [c for c in codes if kinds[c].startswith(gname)]
        for c in its:
            e = vals[c] if not ylim else (vals[c][0], max(vals[c][1], ylim[0]), min(vals[c][2], ylim[1]))
            errbar(ax, codes.index(c), e, fmt="none", ecolor=col, elinewidth=0.6, capsize=1)
        filled = [lab[c] == "1" for c in its]
        ax.scatter([codes.index(c) for c in its], [vals[c][0] for c in its], marker=mk, s=18,
                   facecolor=[col if f else "white" for f in filled], edgecolor=col, lw=0.8, zorder=3)
    ax.set_xticks(range(len(codes)))
    ax.set_xticklabels(codes, rotation=90, fontsize=5)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Items ordered by human " + ("classification" if "class" in hcol else "recognition") + " rating")
    ax.set_ylabel(ylabel)
    hs = [Line2D([], [], marker=mk, ls="", mfc="white", mec=col, ms=4, label=g) for g, mk, col in HR_STYLE]
    headroom(ax, 0.38)
    ax.legend(handles=hs, title=f"Spearman $\\rho$ = {fmt(r, 2)}", frameon=False, loc="upper left", ncol=3,
              handlelength=0.8, columnspacing=0.6)


# ------------------------------------------------------------------ Smith & Minda 1998
def an_sm98(design, data, cond, tag):
    bps = design.extra["blocks_per_segment"]
    kinds = {it.name: it.kind for it in design.train}
    order = ["A-prototype", "A-standard", "A-exception", "B-prototype", "B-standard", "B-exception"]
    style = {"prototype": (C_BLUE, "o"), "standard": (C_GREEN, "s"), "exception": (C_VERM, "^")}
    fig, axs = new_fig(len(data))
    res = {}
    for ax, (learner, recs) in zip(axs, data.items()):
        nseg = max(t["block"] for r in recs for t in r["trials"]) // bps + 1
        S = len(recs)
        pa = {k: np.zeros((S, nseg, 2)) for k in order}
        ac = {g: np.zeros((S, nseg, 2)) for g in style}
        for si, rec in enumerate(recs):
            for t in rec["trials"]:
                k, sg = kinds[t["item"]], t["block"] // bps
                pa[k][si, sg] += (t["choice"] == "A", 1)
                ac[k.split("-")[1]][si, sg] += (t["correct"], 1)
        for k in order:
            g = k.split("-")[1]
            col, mk = style[g]
            e = [est(pa[k][:, s]) for s in range(nseg)]
            m = np.array([v[0] for v in e])
            ax.plot(range(1, nseg + 1), m, color=col, marker=mk, ms=3, ls="-" if k[0] == "A" else "--", lw=0.9)
            lo = np.array([v[1] for v in e])
            hi = np.array([v[2] for v in e])
            if not np.isnan(lo).all():
                ax.fill_between(range(1, nseg + 1), lo, hi, color=col, alpha=0.12, lw=0)
        ax.axhline(0.5, color="0.6", lw=0.5, ls=":")
        ax.set_ylim(0, 1)
        ax.set_xlabel(f"Segment ({bps} blocks)")
        ax.set_ylabel("P(Category A)")
        ax.set_title(lname(learner))
        hs = [Line2D([], [], color=style[k.split("-")[1]][0], marker=style[k.split("-")[1]][1], ms=3,
                     ls="-" if k[0] == "A" else "--", label=k) for k in order]
        ax.legend(handles=hs, frameon=False, ncol=2, loc="center right", handlelength=1.6, columnspacing=0.8)
        checks = []
        if nseg >= 6:
            acc = {g: subj_p(v) for g, v in ac.items()}  # (S, nseg)
            ex_e, ex_l = acc["exception"][:, :3].mean(1), acc["exception"][:, -3:].mean(1)
            ee, ll = ci_mean(ex_e), ci_mean(ex_l)
            dd = ci_mean(ex_l - ex_e)
            checks.append(chk("exceptions below .5 early (segments 1-3)", ee[0] < 0.5, f"exception acc {fmt(ee[0], 2)}"))
            checks.append(chk("exceptions rise later (last 3 > first 3 segments)", dd[0] > 0,
                              f"{fmt(ee[0], 2)} -> {fmt(ll[0], 2)}, diff {fmt(dd[0], 2)} [{fmt(dd[1], 2)},{fmt(dd[2], 2)}]"))
            ps_e = np.mean([acc["prototype"][:, :3].mean(1), acc["standard"][:, :3].mean(1)], axis=0)
            checks.append(chk("prototypes and standards correct early (> .5)", ci_mean(ps_e)[0] > 0.5,
                              f"acc {fmt(ci_mean(ps_e)[0], 2)}"))
        else:
            checks.append(chk("segment signature", None, f"only {nseg} segments"))
        res[learner] = {"n": S, "rho": {}, "checks": checks,
                        "p_a_by_segment": {k: [est(pa[k][:, s])[0] for s in range(nseg)] for k in order}}
    save(fig, f"sm98_{cond}")
    return res


# ------------------------------------------------------------------ Shepard, Hovland & Jenkins 1961
def shj_human():
    h = pd.read_csv(os.path.join(HUMAN, "shj_smith2004_human.csv"), dtype={"block": str})
    return h


def an_shj(design, data, cond, tag):
    T = int(design.name[-1])
    h = shj_human()
    hb = h[h.block != "all"].copy()
    hb["b"] = hb.block.astype(int)
    hcurve = dict(zip(hb.b, hb[f"type{T}"]))
    hall = float(h[h.block == "all"][f"type{T}"].iloc[0])
    fig, axs = new_fig(len(data))
    res = {}
    for ax, (learner, recs) in zip(axs, data.items()):
        S = len(recs)
        nb = max(t["block"] for r in recs for t in r["trials"]) + 1
        a = np.zeros((S, (nb + 1) // 2, 2))
        tot = np.zeros((S, 2))
        for si, rec in enumerate(recs):
            for t in rec["trials"]:
                a[si, t["block"] // 2] += (t["correct"], 1)
                tot[si] += (t["correct"], 1)
        labs = [2 * k + 1 for k in range(a.shape[1])]  # human block labels: pair (2k+1, 2k+2) -> 2k+1
        e = [est(a[:, k]) for k in range(len(labs))]
        m = np.array([100 * v[0] for v in e])
        lo = np.array([100 * v[1] for v in e])
        hi = np.array([100 * v[2] for v in e])
        common = [k for k, b in enumerate(labs) if b in hcurve]
        r = rho(m[common], [hcurve[labs[k]] for k in common])
        rmse = float(np.sqrt(np.mean((m[common] - np.array([hcurve[labs[k]] for k in common])) ** 2))) if common else float("nan")
        ax.plot(labs, m, color=C_BLUE, marker="o", ms=2.5, label="model")
        if not np.isnan(lo).all():
            ax.fill_between(labs, lo, hi, color=C_BLUE, alpha=0.15, lw=0)
        ax.plot(sorted(hcurve), [hcurve[b] for b in sorted(hcurve)], color="black", ls="--", marker="s", ms=2.5,
                label="human (Smith et al. 2004)")
        ax.axhline(50, color="0.6", lw=0.5, ls=":")
        ax.set_ylim(35, 100)
        ax.set_xlabel("Block (pairs of blocks)")
        ax.set_ylabel("Percent correct")
        ax.set_title(f"{lname(learner)}, type {T}")
        ax.legend(title=f"curve $\\rho$ = {fmt(r, 2)}", frameon=False, loc="lower right")
        ov = ci_mean(subj_p(tot))
        SHJ.setdefault((cond, learner), {})[T] = {"err": 100 - 100 * ov[0], "human_err": 100 - hall, "curve": m.tolist(),
                                                  "labs": labs, "human_curve": [hcurve.get(b, np.nan) for b in labs],
                                                  "n": S}
        res[learner] = {"n": S, "rho": {"curve_vs_human": r}, "checks": [], "rmse_pct": rmse,
                        "overall_pct_correct": 100 * ov[0], "human_overall_pct_correct": hall}
    save(fig, f"{design.name}_{cond}")
    return res


def an_shj_all(cond, learners):
    """Ordering I < II < (III,IV,V) < VI and Spearman over types of the overall error; one figure per condition."""
    avail = [l for l in learners if (cond, l) in SHJ]
    if not avail:
        return {}
    cols = {1: C_BLACK, 2: C_ORANGE, 3: C_SKY, 4: C_GREEN, 5: C_VERM, 6: C_BLUE}
    fig, axs = new_fig(len(avail))
    res = {}
    for ax, learner in zip(axs, avail):
        d = SHJ[(cond, learner)]
        for T, v in sorted(d.items()):
            ax.plot(v["labs"], v["curve"], color=cols[T], marker="o", ms=2, label=f"type {T}")
            ax.plot(v["labs"], v["human_curve"], color=cols[T], ls="--", lw=0.7)
        ax.set_ylim(35, 100)
        ax.set_xlabel("Block (pairs of blocks)")
        ax.set_ylabel("Percent correct")
        ax.set_title(f"{lname(learner)} (solid) vs human (dashed)")
        ax.legend(frameon=False, ncol=3, loc="lower right", handlelength=1.2)
        err = {T: v["err"] for T, v in d.items()}
        r = rho([err[T] for T in sorted(err)], [d[T]["human_err"] for T in sorted(err)]) if len(err) >= 3 else float("nan")
        g = lambda ts: [err[t] for t in ts if t in err]  # noqa: E731
        checks = []
        if 1 in err and 2 in err:
            checks.append(chk("I < II (error)", err[1] < err[2], f"I={fmt(err[1], 1)} II={fmt(err[2], 1)}"))
        if 2 in err and g((3, 4, 5)):
            m345 = float(np.mean(g((3, 4, 5))))
            checks.append(chk("II < mean(III,IV,V) (error)", err[2] < m345, f"II={fmt(err[2], 1)} III-V={fmt(m345, 1)}"))
        if 6 in err and g((3, 4, 5)):
            m345 = float(np.mean(g((3, 4, 5))))
            checks.append(chk("mean(III,IV,V) < VI (error)", m345 < err[6], f"III-V={fmt(m345, 1)} VI={fmt(err[6], 1)}"))
        if not checks:
            checks.append(chk("ordering I<II<(III,IV,V)<VI", None, f"types present: {sorted(err)}"))
        res[learner] = {"n": min(v["n"] for v in d.values()), "rho": {"overall_error_over_types": r},
                        "checks": checks, "types": sorted(err), "error_pct": err}
    save(fig, f"shj_all_{cond}")
    return res


# ------------------------------------------------------------------ Medin et al. 1982
def an_cf_pairs(design, data, cond, tag):
    fig, axs = new_fig(len(data))
    res = {}
    for ax, (learner, recs) in zip(axs, data.items()):
        types = []
        for r in recs:
            for p in r.get("pair_choices", []):
                if p["type"] not in types:
                    types.append(p["type"])
        a = {t: np.zeros((len(recs), 2)) for t in types}
        for si, r in enumerate(recs):
            for p in r.get("pair_choices", []):
                if p["choose_a"] in (0, 1):
                    a[p["type"]][si] += (p["choose_a"], 1)
        e = {t: est(v) for t, v in a.items()}
        checks = []
        for t in types:
            if math.isnan(e[t][0]):
                checks.append(chk(f"{t}: prefers the correlated-consistent case (> .5)", None,
                                  "no pair scores (learner has no familiarity)"))
            else:
                checks.append(chk(f"{t}: prefers the correlated-consistent case (> .5)", e[t][0] > 0.5,
                                  f"P(choose consistent) = {fmt(e[t][0], 3)} [{fmt(e[t][1], 3)},{fmt(e[t][2], 3)}]"))
        if design.extra["cond"] == "uncorrelated":  # no correlation to exploit: report only
            checks = [chk(c["name"].replace("prefers the correlated-consistent case (> .5)", "preference (control, report only)"),
                          None, c["detail"]) for c in checks]
        for k, t in enumerate(types):
            errbar(ax, k, e[t], fmt="o", color=C_BLUE, ms=4, capsize=2)
        ax.axhline(0.5, color="0.5", ls=":", lw=0.6)
        ax.set_xticks(range(len(types)))
        ax.set_xticklabels(types)
        ax.set_xlim(-0.6, len(types) - 0.4)
        ax.set_ylim(0, 1)
        ax.set_ylabel("P(choose consistent case)")
        ax.set_title(f"{lname(learner)}: {design.name}")
        res[learner] = {"n": len(recs), "rho": {}, "checks": checks, "p_consistent": {t: e[t][0] for t in types}}
    save(fig, f"{design.name}_{cond}")
    return res


def an_cf4(design, data, cond, tag):
    L = list(design.labels)
    kinds = {it.name: it.kind for it in design.test}
    lab = {it.name: it.label for it in design.test}
    fig, axs = new_fig(len(data))
    res = {}
    for ax, (learner, recs) in zip(axs, data.items()):
        pc = collect(recs, "final", lambda row, rec: row["item"], st_choice(L[0]))
        e = {i: est(a) for i, a in pc.items()}
        names = [it.name for it in design.test if it.name in e]
        for k, i in enumerate(names):
            errbar(ax, k, e[i], fmt="none", ecolor="0.4", elinewidth=0.6, capsize=1)
            ax.scatter([k], [e[i][0]], marker="o" if kinds[i] == "Old" else "^", s=20, zorder=3,
                       facecolor="white" if lab[i] == L[1] or kinds[i] == "New" else "black", edgecolor="black")
        ax.axhline(0.5, color="0.5", ls=":", lw=0.6)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=5)
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"P({L[0]})")
        ax.set_xlabel("Test pattern (circle = old: filled " + L[0] + ", open " + L[1] + "; triangle = new)")
        ax.set_title(lname(learner))
        accs = [e[i][0] if lab[i] == L[0] else 1 - e[i][0] for i in names if kinds[i] == "Old"]
        checks = [chk("old patterns classified above chance", bool(accs) and float(np.mean(accs)) > 0.5,
                      f"old accuracy {fmt(float(np.mean(accs)) if accs else float('nan'), 3)} (sanity check; no human data)")]
        res[learner] = {"n": len(recs), "rho": {}, "checks": checks}
    save(fig, f"{design.name}_{cond}")
    return res


def an_cf_contrast(cond, learners, tag):
    """correlated > uncorrelated preference (Medin et al. 1982 Exp 1) when both designs are present."""
    out = {}
    for l in learners:
        a, b = load("cf82_exp1_correlated", l, cond, tag), load("cf82_exp1_uncorrelated", l, cond, tag)
        if not a or not b:
            continue
        f = lambda recs: ci_mean([np.mean([p["choose_a"] for p in r["pair_choices"] if p["choose_a"] in (0, 1)] or [np.nan])  # noqa: E731
                                 for r in recs])
        fa, fb = f(a), f(b)
        out[l] = chk("Exp 1: preference correlated > uncorrelated condition",
                     None if math.isnan(fa[0]) or math.isnan(fb[0]) else fa[0] > fb[0],
                     f"correlated {fmt(fa[0], 3)} vs uncorrelated {fmt(fb[0], 3)}")
    return out


# ------------------------------------------------------------------ Gluck & Bower 1988
def an_gb88(design, data, cond, tag):
    pp = design.extra["pattern_prob"]
    prare = design.extra["p_rare"]
    L = list(design.labels)
    true = design.extra["true_p_rare"]
    neglect = [s_r / (s_r + s_c) for s_r, s_c in zip(D.GB_SYM_RARE, D.GB_SYM_COMMON)]  # equal-base-rate likelihood ratio
    fig, axs = new_fig(len(data))
    res = {}
    for ax, (learner, recs) in zip(axs, data.items()):
        out = {}
        for nm, stat in (("choice", st_choice("Rare")), ("post", st_post(L, "Rare"))):
            c = collect(recs, "single_symptom", lambda row, rec: row["item"], stat)
            sp = {k: subj_p(v) for k, v in c.items()}
            per = []
            for i in range(4):
                pats = [k for k in sp if k[i] == "1"]
                w = np.array([prare * pp[k]["rare"] + (1 - prare) * pp[k]["common"] for k in pats])
                w = w / w.sum()
                per.append(np.nansum([wi * sp[k] for wi, k in zip(w, pats)], axis=0))
            out[nm] = [ci_mean(x) for x in per]
        e = out["choice"]
        m = [v[0] for v in e]
        r_true = rho(m, true)
        r_post = rho([v[0] for v in out["post"]], true)
        x = np.arange(4)
        for i in range(4):
            errbar(ax, i, e[i], fmt="o", color=C_BLUE, ms=4, capsize=2, zorder=3)
        ax.plot(x, true, color="black", marker="s", ms=3, label="normative (generating)")
        ax.plot(x, neglect, color=C_VERM, ls="--", marker="^", ms=3, label="base-rate neglect")
        ax.plot(x, [v[0] for v in out["post"]], color=C_GREEN, ls=":", marker="x", ms=3, label="model (posterior)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"S{i + 1}" for i in x])
        ax.set_ylim(0, 1)
        ax.set_ylabel("P(Rare | symptom)")
        ax.set_title(f"{lname(learner)}")
        ax.legend(title=f"model (choice, dots): $\\rho$ = {fmt(r_true, 2)}", frameon=False, loc="upper right")
        d_true = float(np.mean(np.abs(np.array(m) - true)))
        d_neg = float(np.mean(np.abs(np.array(m) - neglect)))
        checks = [chk("P(Rare|S_i) ordered S1 > S2 > S3 > S4", all(m[i] > m[i + 1] for i in range(3)),
                      "model " + ", ".join(fmt(v, 2) for v in m)),
                  chk("closer to base-rate-neglect curve than to normative (human pattern: qualitative)", d_neg < d_true,
                      f"mean |model-neglect|={fmt(d_neg, 3)}, mean |model-normative|={fmt(d_true, 3)}")]
        res[learner] = {"n": len(recs), "rho": {"normative_choice": r_true, "normative_post": r_post}, "checks": checks,
                        "p_rare_given_symptom": m, "true_p_rare": true, "neglect_curve": neglect}
    save(fig, f"gb88_{cond}")
    return res


# ------------------------------------------------------------------ hv76, hc84, me88
def hungarian_map(rec, labels):
    L = len(labels)
    conf = np.zeros((L, L))
    for row in rec["tests"]["transfer"]:
        if row["label"] in labels:
            for c in row[row_key(row)]["choice"]:
                conf[labels.index(row["label"]), labels.index(c)] += 1
    r, c = linear_sum_assignment(-conf)
    return {labels[ci]: labels[ri] for ri, ci in zip(r, c)}


def matched_chance(rec, labels, n_perm=200, seed=0):
    """Label-matched chance level for one no-feedback participant: accuracy after the Hungarian label match when the
    participant's own choices are shuffled across the labelled transfer items (permutation null). Matching labels after
    the fact lifts chance above 1/L; the no-feedback check compares against this level (2026-12-05)."""
    rows = [row for row in rec["tests"]["transfer"] if row["label"] in labels]
    truth = [labels.index(row["label"]) for row in rows for _ in row[row_key(row)]["choice"]]
    ch = [labels.index(c) for row in rows for c in row[row_key(row)]["choice"]]
    truth, ch = np.array(truth), np.array(ch)
    rng = np.random.default_rng(seed)
    L = len(labels)
    acc = []
    for _ in range(n_perm):
        sh = rng.permutation(ch)
        conf = np.zeros((L, L))
        np.add.at(conf, (truth, sh), 1)
        r, c = linear_sum_assignment(-conf)
        acc.append(conf[r, c].sum() / len(sh))
    return float(np.mean(acc))


def an_distort(design, data, cond, tag):
    kind = design.extra["kind"]
    labels = list(design.labels)
    nofb = kind == "hc84" and not design.extra["feedback"]
    fig, axs = new_fig(len(data))
    res = {}
    if kind == "me88":
        return an_me88(design, data, cond, tag, fig, axs)
    order = ["Prototype", "Old", "Low", "Medium", "High"]
    for ax, (learner, recs) in zip(axs, data.items()):
        for rec in recs:
            rec["_map"] = hungarian_map(rec, labels) if nofb else None

        def stat(row, rec, r):
            mp = rec["_map"] or {}
            return sum(mp.get(c, c) == row["label"] for c in r["choice"]), len(r["choice"])

        gk = lambda row, rec: row["kind"].replace("New_", "") if row["label"] in labels else None  # noqa: E731
        a = collect(recs, "transfer", gk, stat)
        e = {k: est(v) for k, v in a.items()}

        def gs(row, rec):
            if row["label"] not in labels or row["kind"] in ("Old", "Prototype"):
                return None
            return f"size{rec['plan']['sizes'][labels.index(row['label'])]}"

        sz = {k: est(v) for k, v in collect(recs, "transfer", gs, stat).items()}
        ks = [k for k in order if k in e]
        for i, k in enumerate(ks):
            errbar(ax, i, e[k], fmt="o", color=C_BLUE, ms=4, capsize=2)
        ax.axhline(1 / len(labels), color="0.5", ls=":", lw=0.6)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(ks)
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.5, len(ks) - 0.5)
        ax.set_ylabel("Accuracy" + (" (labels matched by Hungarian)" if nofb else ""))
        ax.set_title(f"{lname(learner)}: {design.name}")
        checks = []
        if "Prototype" in e and "High" in e:
            checks.append(chk("prototype more accurate than high distortions", e["Prototype"][0] > e["High"][0],
                              f"P={fmt(e['Prototype'][0], 2)} H={fmt(e['High'][0], 2)}"))
        if "Low" in e and "High" in e:
            checks.append(chk("accuracy falls with distortion (Low > High, new items)", e["Low"][0] > e["High"][0],
                              f"L={fmt(e['Low'][0], 2)} M={fmt(e.get('Medium', (float('nan'),))[0], 2)} H={fmt(e['High'][0], 2)}"))
        if "size3" in sz and "size9" in sz:
            checks.append(chk("new items: category size 9 more accurate than size 3 (judgement call)",
                              sz["size9"][0] > sz["size3"][0],
                              " ".join(f"{k}={fmt(sz[k][0], 2)}" for k in sorted(sz))))
        if kind == "hc84":
            allv = ci_mean(np.nanmean([subj_p(v) for v in a.values()], axis=0))
            chance = float(np.mean([matched_chance(r, labels, seed=i) for i, r in enumerate(recs)])) if nofb else 1 / len(labels)
            checks.append(chk("learning above chance" + (" without feedback (vs label-matched chance)" if nofb else ""),
                              allv[0] > chance, f"mean accuracy {fmt(allv[0], 3)} (chance {chance:.3f})"))
        res[learner] = {"n": len(recs), "rho": {}, "checks": checks, "accuracy": {k: e[k][0] for k in ks},
                        "mean_runs": float(np.mean([r.get("n_runs", np.nan) for r in recs]))}
    save(fig, f"{design.name}_{cond}")
    return res


def an_me88(design, data, cond, tag, fig, axs):
    res = {}
    names = ["I+PC", "I+PR", "I", "PC", "PR", "PC+PR"]
    for ax, (learner, recs) in zip(axs, data.items()):
        pc = collect(recs, "final", lambda row, rec: row["item"], st_choice("R"))
        e = {k: est(v) for k, v in pc.items()}
        for i, k in enumerate([n for n in names if n in e]):
            errbar(ax, i, e[k], fmt="o", color=C_VERM if k == "PC+PR" else C_BLUE, ms=4, capsize=2)
        ax.axhline(0.5, color="0.5", ls=":", lw=0.6)
        ax.set_xticks(range(len([n for n in names if n in e])))
        ax.set_xticklabels([n for n in names if n in e])
        ax.set_ylim(0, 1)
        ax.set_ylabel("P(rare disease R)")
        ax.set_title(f"{lname(learner)}: me88")
        checks = []
        if "PC+PR" in e:
            checks.append(chk("inverse base-rate effect: P(R | PC+PR) > .5", e["PC+PR"][0] > 0.5,
                              f"P(R)={fmt(e['PC+PR'][0], 3)} [{fmt(e['PC+PR'][1], 3)},{fmt(e['PC+PR'][2], 3)}]"))
        if "I" in e:
            checks.append(chk("base rate respected on shared cue: P(R | I) < .5", e["I"][0] < 0.5, f"P(R|I)={fmt(e['I'][0], 3)}"))
        if "I+PC" in e and "I+PR" in e:
            checks.append(chk("training items learned (I+PC -> C, I+PR -> R above chance)",
                              (1 - e["I+PC"][0]) > 0.5 and e["I+PR"][0] > 0.5,
                              f"acc I+PC={fmt(1 - e['I+PC'][0], 2)} I+PR={fmt(e['I+PR'][0], 2)}"))
        res[learner] = {"n": len(recs), "rho": {}, "checks": checks, "p_rare": {k: v[0] for k, v in e.items()}}
    save(fig, f"{design.name}_{cond}")
    return res


# ------------------------------------------------------------------ driver
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(o) or math.isinf(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def pick_analysis(name):
    if name.startswith("ms78"):
        return an_ms
    if name == "hr77":
        return an_hr77
    if name == "sm98":
        return an_sm98
    if name.startswith("shj"):
        return an_shj
    if name.startswith(("cf82_exp1", "cf82_exp3")):
        return an_cf_pairs
    if name == "cf82_exp4":
        return an_cf4
    if name == "gb88":
        return an_gb88
    if name.startswith(("hv76", "hc84", "me88")):
        return an_distort
    return None


def write_md(path, tag, summary, learners, conds):
    L = [f"# Results ({tag})", ""]
    if tag == "draft":
        L += ["**DRAFT: development data used only to test the analysis pipeline; never reported.**", ""]
    L += ["Generated by scripts/analyze.py. Statistics over simulated participants; responses are sampled choices; ",
          "Spearman rho against the human item ratings in data_human/ (blank where no human numbers exist). "
          "Signature checks are pass/fail on point estimates (numbers below).", "",
          "## Summary by design", "", "| design | condition | learner | N | Spearman rho | signatures passed |",
          "|---|---|---|---|---|---|"]
    tot = {}
    for dn, byc in summary.items():
        for c, byl in byc.items():
            for l, r in byl.items():
                if "error" in r:
                    L.append(f"| {dn} | {c} | {lname(l)} | | error | |")
                    continue
                chs = [k for k in r["checks"] if k["passed"] is not None]
                p = sum(k["passed"] for k in chs)
                rr = ", ".join(f"{k}={fmt(v, 2) if v is not None else 'n.a.'}" for k, v in r["rho"].items()
                               if not k.endswith("post"))
                L.append(f"| {dn} | {c} | {lname(l)} | {r['n']} | {rr} | {p}/{len(chs)} |")
                t = tot.setdefault((c, l), [0, 0])
                t[0] += p
                t[1] += len(chs)
    L += ["", "## Signature totals", "", "| condition | learner | passed | checked |", "|---|---|---|---|"]
    for (c, l), (p, n) in sorted(tot.items()):
        L.append(f"| {c} | {lname(l)} | {p} | {n} |")
    L += ["", "## Signature checks", ""]
    for dn, byc in summary.items():
        for c, byl in byc.items():
            for l, r in byl.items():
                if "error" in r or not r["checks"]:
                    continue
                L.append(f"### {dn} / {c} / {lname(l)}")
                for k in r["checks"]:
                    s = {True: "PASS", False: "FAIL", None: "n.a."}[k["passed"]]
                    L.append(f"- **{s}** {k['name']}: {k['detail']}")
                L.append("")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


# ------------------------------------------------------------------ paper-style figures (--paper)
PAPER = os.path.join(FIGS, "paper")


def psave(fig, name):
    os.makedirs(PAPER, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(PAPER, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _hr_type(kind, lab):
    return kind if lab in ("Either", "Neither") else f"{kind}|Club {lab}"


def paper_hr77(cond, tag, learner="modes"):
    design = D.DESIGNS["hr77"]()
    recs = load("hr77", learner, cond, tag)
    if not recs:
        print("paper hr77: no results")
        return
    h = pd.read_csv(os.path.join(HUMAN, "hr77_human.csv"), dtype={"code": str}).set_index("code")
    kinds = {it.name: it.kind for it in design.test}
    lab = {it.name: it.label for it in design.test}
    hcls = {c: -h.loc[c, "classification_rating"] for c in h.index}  # positive = Club 1 (negative rating = Club 1)
    hrec = {c: h.loc[c, "recog_rating"] for c in h.index}

    def st_c(row, rec, r):
        c = r["choice"]
        return sum(x == "1" for x in c), sum(x in ("1", "2") for x in c)

    def st_f(row, rec, r):
        f = np.asarray(r.get("fam", [np.nan]), dtype=float)
        f = f[np.isfinite(f)]
        return float(f.sum()), len(f)

    grp = lambda row, rec: row["item"]  # noqa: E731
    sp = {c: subj_p(a) for c, a in collect(recs, "final", grp, st_c).items()}
    sf = {c: subj_p(a) for c, a in collect(recs, "final", grp, st_f).items()}
    types = {}
    for c in kinds:
        types.setdefault(_hr_type(kinds[c], lab[c]), []).append(c)
    cols = {"1": C_BLUE, "2": C_ORANGE, "E": C_GREEN}
    mk = {"1": "o", "2": "s", "E": "D"}
    light = {"1": "#9DC3E6", "2": "#F6D58A", "E": "#8FD3BE"}

    def style(t):
        kind = t.split("|")[0]
        g = t.split("|")[1][-1] if "|" in t else "E"
        fr = int(kind.split("Freq=")[1].rstrip(")")) if "Freq=" in kind else 0
        return g, fr

    def short(t):
        k = t.split("|")[0].replace("Transforms", "Transf.").replace("Transform", "Transf.")
        k = k.replace("(Freq=", "(F=")
        return k + (" C" + t.split("|")[1][-1] if "|" in t else "")

    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9))
    out = {}
    for ax, (panel, sub, hum, ylab, ylim) in zip(axs, [("class", sp, hcls, "P(Club 1 | Club 1 or 2)", (0, 1)),
                                                    ("recog", sf, hrec, "Familiarity (model units)", None)]):
        stats_t = {}
        for t, its in types.items():
            its = [c for c in its if c in sub]
            if not its:
                continue
            per = np.nanmean([sub[c] for c in its], axis=0)
            stats_t[t] = (ci_mean(per), float(np.mean([hum[c] for c in its if c in hum])))
        stats_t = {t: v for t, v in stats_t.items() if not math.isnan(v[0][0])}
        if not stats_t:
            ax.axis("off")
            ax.text(0.5, 0.5, "no values", ha="center", va="center", transform=ax.transAxes)
            continue
        order = sorted(stats_t, key=lambda t: stats_t[t][1])
        r = rho([stats_t[t][0][0] for t in order], [stats_t[t][1] for t in order])
        out[panel] = r
        for x, t in enumerate(order):
            m, lo, hi = stats_t[t][0]
            g, fr = style(t)
            col = cols[g]
            fc = "white" if fr == 0 else (col if fr == 10 else light[g])
            if not math.isnan(lo):
                ax.errorbar([x], [m], yerr=[[m - lo], [hi - m]], fmt="none", ecolor=col, elinewidth=0.7, capsize=1.5)
            ax.scatter([x], [m], marker=mk[g], s=26, facecolor=fc, edgecolor=col, lw=0.9, zorder=3)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([short(t) for t in order], rotation=55, ha="right", fontsize=5.5)
        ax.set_ylabel(ylab)
        ax.set_xlabel("Item types ordered by mean human " + ("classification" if panel == "class" else "recognition") +
                      " rating")
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xlim(-0.6, len(order) - 0.4)
        hs = [Line2D([], [], marker="o", ls="", mfc="white", mec=C_BLUE, ms=4, label="Club 1 (C1)"),
              Line2D([], [], marker="s", ls="", mfc="white", mec=C_ORANGE, ms=4, label="Club 2 (C2)"),
              Line2D([], [], marker="D", ls="", mfc="white", mec=C_GREEN, ms=4, label="Either/Neither"),
              Line2D([], [], marker="o", ls="", mfc="white", mec="0.2", ms=4, label="never seen"),
              Line2D([], [], marker="o", ls="", mfc="0.7", mec="0.2", ms=4, label="seen once"),
              Line2D([], [], marker="o", ls="", mfc="0.2", mec="0.2", ms=4, label="seen 10x")]
        ax.legend(handles=hs, title=f"Spearman $\\rho$ = {fmt(r, 2)}", loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  ncol=3, frameon=False, handlelength=1, columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.28)
    psave(fig, "hr77_paper")
    print(f"paper hr77: n={len(recs)} rho={out}")


def _ms_series(ax, items, kinds, x, pa, lo=None, hi=None):
    for kind in ("A-Old", "A-New", "B-Old", "B-New"):
        its = [i for i in items if kinds[i] == kind and i in pa]
        fill = "white" if kind[0] == "A" else "black"
        mk = "o" if kind.endswith("Old") else "^"
        xs = [x[i] for i in its]
        ax.plot(xs, [pa[i] for i in its], color="0.45", lw=0.7, zorder=1)
        if lo is not None:
            for i in its:
                if not math.isnan(lo[i]):
                    ax.errorbar([x[i]], [pa[i]], yerr=[[pa[i] - max(lo[i], 0)], [min(hi[i], 1) - pa[i]]], fmt="none",
                                ecolor="0.3", elinewidth=0.7, capsize=1.5, zorder=2)
        ax.scatter(xs, [pa[i] for i in its], marker=mk, s=24, facecolor=fill, edgecolor="black", zorder=3, lw=0.8)


def paper_ms78(exp, cond, tag, learner="modes"):
    design = D.DESIGNS[exp]()
    recs = load(exp, learner, cond, tag)
    if not recs:
        print(f"paper {exp}: no results")
        return
    h = pd.read_csv(os.path.join(HUMAN, f"{exp}_human.csv"), dtype={"Item": str}).set_index("Item")
    aconf = {i: (r.Rating if r.Category == "A" else 7 - r.Rating) for i, r in h.iterrows()}
    order = [i for i in design.extra["human_order"] if i in aconf]
    kinds = {it.name: it.kind for it in design.test}
    pc = collect(recs, "transfer", lambda row, rec: row["item"], st_choice("A"))
    est_ = {i: est(a) for i, a in pc.items()}
    items = [i for i in order if i in est_]
    x = {i: k for k, i in enumerate(items)}
    pm = {i: est_[i][0] for i in items}
    lo = {i: est_[i][1] for i in items}
    hi = {i: est_[i][2] for i in items}
    if exp == "ms78_exp1":
        comp = {i: float(h.loc[i, "Prediction"]) for i in items}
        cname = "RMC (Anderson, 1991)"
    else:
        comp = {i: float(h.loc[i, "Prediction"]) if h.loc[i, "Category"] == "A" else 1 - float(h.loc[i, "Prediction"])
                for i in items}
        cname = "Context model (M&S, 1978)"
    ckinds = {i: f"{h.loc[i, 'Category']}-{h.loc[i, 'Type']}" for i in items}
    r_m = rho([pm[i] for i in items], [aconf[i] for i in items])
    r_c = rho([comp[i] for i in items], [aconf[i] for i in items])
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    _ms_series(axs[0], items, kinds, x, pm, lo, hi)
    _ms_series(axs[1], items, ckinds, x, comp)
    for ax, ttl, r in zip(axs, ("Diffusion (modes)", cname), (r_m, r_c)):
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels(items)
        ax.set_xlabel("Items ordered by human Category A confidence")
        ax.set_title(f"{ttl}, Spearman $\\rho$ = {fmt(r, 2)} vs human", fontsize=6.5)
    axs[0].set_ylabel("P(Category A)")
    axs[0].set_ylim(0, 1)
    hs = [Line2D([], [], marker=m, ls="", mfc=f, mec="black", ms=4.5, label=l)
          for l, m, f in (("Category A, training", "o", "white"), ("Category A, novel", "^", "white"),
                          ("Category B, training", "o", "black"), ("Category B, novel", "^", "black"))]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False, handlelength=1,
               columnspacing=1.2)
    fig.tight_layout()
    psave(fig, f"{exp}_paper")
    print(f"paper {exp}: n={len(recs)} rho_model={fmt(r_m, 3)} rho_comparator={fmt(r_c, 3)}")


def paper_sm98(cond, tag, learner="modes"):
    design = D.DESIGNS["sm98"]()
    recs = load("sm98", learner, cond, tag)
    if not recs:
        print("paper sm98: no results")
        return
    bps = design.extra["blocks_per_segment"]
    kinds = {it.name: it.kind for it in design.train}
    nseg = max(t["block"] for r in recs for t in r["trials"]) // bps + 1
    acc = {}
    for rec in recs:
        for t in rec["trials"]:
            a = acc.setdefault(t["item"], np.zeros((nseg, 2)))
            a[t["block"] // bps] += (t["choice"] == "A", 1)
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    xs = np.arange(1, nseg + 1)
    for it, a in sorted(acc.items()):
        k = kinds[it]
        ca = k[0] == "A"
        exc = k.endswith("exception")
        y = a[:, 0] / np.maximum(a[:, 1], 1)
        ax.plot(xs, y, color="0.5", lw=0.6, zorder=1)
        ax.plot(xs, y, ls="", marker="^" if exc else "o", ms=3.2, mfc="white" if ca else "black", mec="black",
                mew=0.6, zorder=2)
    ax.axhline(0.5, color="0.7", lw=0.5, ls=":")
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"Segment ({bps} blocks)")
    ax.set_ylabel("P(Category A)")
    hs = [Line2D([], [], marker=m, ls="", mfc=f, mec="black", ms=4.5, label=l)
          for l, m, f in (("Category A", "o", "white"), ("Category B", "o", "black"),
                          ("exception stimuli", "^", "0.6"))]
    ax.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handlelength=1,
              columnspacing=1.0)
    fig.tight_layout()
    psave(fig, "sm98_paper")
    print(f"paper sm98: n={len(recs)} segments={nseg} stimuli={len(acc)}")


def paper_shj(cond, tag, learner="modes"):
    h = shj_human()
    hb = h[h.block != "all"].copy()
    hb["b"] = hb.block.astype(int)
    cols = {1: C_BLACK, 2: C_ORANGE, 3: C_SKY, 4: C_GREEN, 5: C_VERM, 6: C_BLUE}
    mks = {1: "o", 2: "s", 3: "^", 4: "D", 5: "v", 6: "P"}
    rom = ["I", "II", "III", "IV", "V", "VI"]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    n = 0
    for T in range(1, 7):
        axs[0].plot(hb.b, hb[f"type{T}"], color=cols[T], marker=mks[T], ms=3, label=f"Type {rom[T - 1]}")
        recs = load(f"shj_type{T}", learner, cond, tag)
        if not recs:
            continue
        n = len(recs)
        nb = max(t["block"] for r in recs for t in r["trials"]) + 1
        a = np.zeros((len(recs), (nb + 1) // 2, 2))
        for si, rec in enumerate(recs):
            for t in rec["trials"]:
                a[si, t["block"] // 2] += (t["correct"], 1)
        labs = [2 * k + 1 for k in range(a.shape[1])]
        axs[1].plot(labs, [100 * est(a[:, k])[0] for k in range(len(labs))], color=cols[T], marker=mks[T], ms=3)
    for ax, ttl in zip(axs, ("Human (Smith et al., 2004)", f"Diffusion (modes), n = {n}")):
        ax.set_ylim(35, 100)
        ax.set_xlabel("Block (pairs of blocks)")
        ax.set_title(ttl, fontsize=6.5)
        ax.axhline(50, color="0.7", lw=0.5, ls=":")
    axs[0].set_ylabel("Percent correct")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=6, frameon=False, handlelength=1.5,
               columnspacing=1.2)
    fig.tight_layout()
    psave(fig, "shj_paper")
    print(f"paper shj: n={n}")


def run_paper(conds, tag):
    cond = "canonical" if "canonical" in conds else conds[0]
    for f, args in ((paper_hr77, ()), (paper_ms78, ("ms78_exp1",)), (paper_ms78, ("ms78_exp2",)),
                    (paper_sm98, ()), (paper_shj, ())):
        try:
            f(*args, cond, tag)
        except Exception:
            traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--learners", default="modes,gcm,prototype,cobweb_photo")
    ap.add_argument("--conditions", default="canonical,varied")
    ap.add_argument("--designs", default="", help="comma list; default every design with results")
    ap.add_argument("--paper", action="store_true", help="additionally write paper-style figures to figures/paper/")
    a = ap.parse_args()
    learners, conds = a.learners.split(","), a.conditions.split(",")
    names = a.designs.split(",") if a.designs else [n for n in D.DESIGNS if not n.startswith("rule1d")]
    summary = {}
    for dn in names:
        fn = pick_analysis(dn)
        if fn is None or dn not in D.DESIGNS:
            continue
        design = D.DESIGNS[dn]()
        for cond in conds:
            data = {l: r for l in learners if (r := load(dn, l, cond, a.tag))}
            if not data:
                continue
            print(f"{dn} {cond}: " + ", ".join(f"{l} n={len(r)}" for l, r in data.items()), flush=True)
            try:
                summary.setdefault(dn, {})[cond] = fn(design, data, cond, a.tag)
            except Exception as e:  # skip gracefully, keep going
                traceback.print_exc()
                summary.setdefault(dn, {})[cond] = {l: {"error": repr(e)} for l in data}
    for cond in conds:
        try:
            r = an_shj_all(cond, learners)
            if r:
                summary.setdefault("shj_all", {})[cond] = r
            c = an_cf_contrast(cond, learners, a.tag)
            for l, k in c.items():
                s = summary.setdefault("cf82_exp1_correlated", {}).setdefault(cond, {}).get(l)
                if s and "checks" in s:
                    s["checks"].append(k)
        except Exception as e:
            traceback.print_exc()
    summary = clean(summary)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    suffix = a.tag + ("_subset" if a.designs else "")  # a subset never overwrites the full summary
    json.dump(summary, open(os.path.join(ROOT, "results", f"summary_{suffix}.json"), "w"), indent=1)
    write_md(os.path.join(ROOT, "docs", f"RESULTS_{suffix}.md"), a.tag, summary, learners, conds)
    print("wrote summary and docs/RESULTS", a.tag, "; designs:", list(summary))
    if a.paper:
        run_paper(conds, a.tag)


if __name__ == "__main__":
    main()
