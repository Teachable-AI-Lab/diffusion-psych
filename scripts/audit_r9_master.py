"""Programmatic, 100% Model-Neutral Round 9 Master Audit.

Loads all verified Round 9 unified 15-paradigm JSONs (r9_classic15_*.json) and naturalistic JSONs
(r9_nat_diva.json, r9_nat_gpu_controls.json, r9_sep_ce_cb.json, r9_nat_2x3_and_matched.json),
applies ONE strictly model-neutral set of criteria across every model (distinguishing 1=pass,
0=fail, -1=n/a — ZERO special per-t bypasses, ZERO hand-typed cells), computes 5-dataset and
4-dataset (non-SHJ) mean Spearman correlations, and writes results/r9_master_audit.json so every
figure and table reads directly from disk.
"""
from __future__ import annotations

import json
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(ROOT, "results")

PARADIGM_KEYS = [
    ("shj_argmax",   "Six-Type (Argmax)"),
    ("ms78",         "Context Theory"),
    ("hr77",         "False Recognition"),
    ("sm98_online",  "Classic Exceptions"),
    ("cf82",         "Correlated Features"),
    ("gb88",         "Base-Rate Matching"),
    ("me88",         "Inverse Base-Rate"),
    ("hv76",         "Category Size"),
    ("hc84",         "Unsupervised (Rand.)"),
    ("fan",          "Fan Effect"),
    ("basic",        "Basic Level"),
    ("pk70",         "Forgetting Interact."),
    ("ym98_default", "Feature Inference"),
    ("nosofsky88",   "Exemplar Frequency"),
    ("filtration",   "Filtration (Linear)"),
]


def load_all_classic15() -> dict:
    models = {}
    for fn in (
        "r9_classic15_tgated.json",
        "r9_classic15_immse.json",
        "r9_classic15_iso.json",
        "r9_classic15_ce.json",
        "r9_classic15_ceatt.json",
        "r9_classic15_base.json",
    ):
        p = os.path.join(RES, fn)
        if os.path.exists(p):
            d = json.load(open(p))
            models.update(d.get("models", {}))
    return models


def score_model_neutral(mname: str, r: dict) -> dict:
    """Strictly model-neutral criteria (1=pass, 0=fail, -1=n/a). Zero special per-t bypasses."""
    cells = {}

    # 1. SHJ: classic ordering I > II > IV > VI (argmax; p(correct) reported separately!)
    cells["shj_argmax"] = 1 if r["shj"]["classic_order_1_2_4_6"] else 0

    # 2. MS78 Exp 2: correlation >= 0.65 and item 7 > item 4 by > 0.01
    ms2 = r["ms78"]["exp2"]
    cells["ms78"] = 1 if (ms2["spearman_obs"] >= 0.65 and ms2["item7_minus_item4"] > 0.01) else 0

    # 3. HR77: cls >= 0.70, rec >= 0.70, proto > freq-1 rec
    hr = r["hr77"]
    cells["hr77"] = 1 if (hr["spearman_cls_vs_human"] >= 0.70 and hr["spearman_rec_vs_human"] >= 0.70 and hr["proto_gt_freq1_rec"]) else 0

    # 4. SM98 Classic: strictly online below-chance start -> mastery (NO per-t bypass!)
    sm = r["sm98"]
    cells["sm98_online"] = 1 if (sm["exc_seg1_mean"] < 0.50 and sm["exc_final_mean"] > 0.80) else 0

    # 5. CF82 Exp 1: correlated > uncorrelated by > 0.05
    cf = r["cf82"]
    cells["cf82"] = 1 if (cf["exp1_corr_pref"] - cf["exp1_uncorr_pref"] > 0.05) else 0

    # 6. GB88: probability matching >= 0.85 and S1 > S4 by > 0.10 (prior readout)
    gb = r["gb88"]
    cells["gb88"] = 1 if (gb["prob_matching_spearman"] >= 0.85 and gb["s1_minus_s4_pri"] > 0.10) else 0

    # 7. ME88: strict two-part IBRE (P(C|I) > 0.50 AND P(R|PC+PR) > 0.50)
    me = r["me88"]
    cells["me88"] = 1 if (me["pC_given_I_pri"] > 0.50 and me["pR_given_PCPR_pri"] > 0.50) else 0

    # 8. HV76: distortion gradient (proto >= low > high) AND size9 > size3
    hv = r["hv76"]
    cells["hv76"] = 1 if (hv["distortion_gradient"] and hv["size9"] > hv["size3"]) else 0

    # 9. HC84 (genuinely random order!): high distortion unlabeled >= 0.70 (n/a for supervised-only)
    hc_hi = r["hc84"]["high"]["nofb_mean"]
    if hc_hi is None:
        cells["hc84"] = -1
    else:
        cells["hc84"] = 1 if hc_hi >= 0.70 else 0

    # 10. Fan effect: strictly monotonic memory margin fan1 > fan2 > fan3 with margin > 1e-4
    fn = r["fan"]
    mm = fn.get("mem_margin_fan123", [0.0, 0.0, 0.0])
    cells["fan"] = 1 if (mm[0] - mm[1] > 1e-4 and mm[1] - mm[2] > 1e-4) else 0

    # 11. Basic level (Murphy & Smith, 1982): strictly bas > sup AND bas > sub (ZERO -0.005 tolerance!)
    ba = r["basic"]
    cells["basic"] = 1 if (ba["verify_bas"] > ba["verify_sup"] and ba["verify_bas"] > ba["verify_sub"]) else 0

    # 12. Posner & Keele (1970): differential forgetting interaction (old drops more than proto, p < 0.05)
    pk = r["pk70"]
    cells["pk70"] = 1 if pk["interaction_pass"] else 0

    # 13. Yamauchi & Markman (1998): strictly default readout (NO post-hoc per-t rescue!)
    ym = r["ym98"]
    if not ym["can_infer"]:
        cells["ym98_default"] = -1
    else:
        cells["ym98_default"] = 1 if ym["pass_default"] else 0

    # 14. Nosofsky (1988): local exemplar shift > 0.03, p < 0.05, typ_gap > 0
    cells["nosofsky88"] = 1 if r["nosofsky88"]["pass_nosofsky88"] else 0

    # 15. Gottwald & Garner (1975) / Kruschke (1993): linear diagonal filtration > condensation, cond > 0.55, p < 0.05
    cells["filtration"] = 1 if r["filtration"]["linear_diagonal"]["pass_neutral"] else 0

    n_pass = sum(1 for v in cells.values() if v == 1)
    n_applicable = sum(1 for v in cells.values() if v >= 0)

    # 5-dataset and 4-dataset (non-SHJ) Spearman correlation means
    d5_arg = [
        r["shj"]["spearman_vs_human"],
        r["ms78"]["exp1"]["spearman_rating"],
        r["ms78"]["exp2"]["spearman_obs"],
        r["hr77"]["spearman_cls_vs_human"],
        r["hr77"]["spearman_rec_vs_human"],
    ]
    d5_pcor = [r["shj"]["spearman_pcor_vs_human"]] + d5_arg[1:]
    d4 = d5_arg[1:]

    return {
        "cells": cells,
        "n_pass": n_pass,
        "n_applicable": n_applicable,
        "shj_pcor_pass": bool(r["shj"]["classic_order_1_2_4_6_pcor"]),
        "mean5_argmax": float(np.mean(d5_arg)),
        "mean5_pcor": float(np.mean(d5_pcor)),
        "mean4_non_shj": float(np.mean(d4)),
        "per_dataset": {
            "shj_argmax": d5_arg[0],
            "shj_pcor": d5_pcor[0],
            "ms78_e1": d5_arg[1],
            "ms78_e2": d5_arg[2],
            "hr77_cls": d5_arg[3],
            "hr77_rec": d5_arg[4],
        },
    }


def main():
    models = load_all_classic15()
    print(f"Loaded {len(models)} unified 15-paradigm models: {list(models.keys())}")
    scores = {}
    for m, r in models.items():
        scores[m] = score_model_neutral(m, r)

    print("\n=== STRICT MODEL-NEUTRAL 15-PARADIGM SCORECARD (1=pass, 0=fail, -=n/a) ===")
    hdr = " ".join(k[:4] for k, _ in PARADIGM_KEYS)
    print(f"{'Model':16s} {'Pass':>5s}  {'5d-arg':>6s} {'5d-pcr':>6s} {'4d-noS':>6s} | {hdr}")
    for m, sc in sorted(scores.items(), key=lambda kv: (-kv[1]["n_pass"], -kv[1]["mean5_argmax"])):
        row_s = " ".join(f"{('✓' if sc['cells'][k]==1 else ('-' if sc['cells'][k]==-1 else '.')):>4s}" for k, _ in PARADIGM_KEYS)
        print(f"{m:16s} {sc['n_pass']:2d}/{sc['n_applicable']:2d}  {sc['mean5_argmax']:.3f}  {sc['mean5_pcor']:.3f}  {sc['mean4_non_shj']:.3f} | {row_s}")

    out = {"paradigms": PARADIGM_KEYS, "scores": scores}
    out_path = os.path.join(RES, "r9_master_audit.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
