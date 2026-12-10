"""Focused Classic SM98 Exp 2 NLS + Per-t Scale-Space Verification (Pure-Gen beta=0 vs CE-Only).

Checks whether Pure-Gen Diffusion (beta=0, zero CE) with sufficient adapter capacity (rank=16, lr=5e-3, k=4)
reproduces BOTH classic Smith & Minda (1998) signatures simultaneously:
  1. Learning trajectory: early exception accuracy < 0.30 -> late exception mastery > 0.85 across 10 segments!
  2. Per-t scale space (t=100..800): fine t=100 preserves exceptions (>0.85) & typicals (>0.95),
     while coarse t=800 reverts exceptions below chance (<0.30) while preserving typicals (>0.90)!
"""
from __future__ import annotations

import json
import os
import time
import torch

from dpsych.classic_suite import run_sm98_classic

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for tag, mname, kw in [
        ("pure_gen_iso_k4", "pure_gen_iso", {"lr": 5e-3, "k_steps": 4}),
        ("pure_gen_immse_k4", "pure_gen_immse", {"lr": 5e-3, "k_steps": 4, "immse_eta": 2.0}),
        ("ce_only_k4", "ce_only", {"lr": 5e-3, "k_steps": 4}),
    ]:
        r = run_sm98_classic(mname, n_seeds=16, n_segs=10, device=dev, **kw)
        out[tag] = r
        pt = r.get("per_t", {})
        print(f"[{tag:18s}] exc: s1={r['exc_seg1_mean']:.3f} -> fin={r['exc_final_mean']:.3f} (shift={r['transition_shift']:+.3f}) | curve={[round(x,2) for x in r['exc_curve']]}", flush=True)
        if pt:
            print(f"    per_t typ: {[round(pt[str(t)]['typ'],2) for t in (100,200,300,400,500,600,700,800)]}", flush=True)
            print(f"    per_t exc: {[round(pt[str(t)]['exc'],2) for t in (100,200,300,400,500,600,700,800)]}", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(ROOT, "results", "r7_sm98_classic_scale.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED r7_sm98_classic_scale.json in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
