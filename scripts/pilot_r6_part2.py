"""Round-6 STRICTLY PILOT-ONLY Part 2: Complete 2x2 Factorial + Clean Objective Ablation + Exact-ELBO GB88 + Denoising MSE."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.rcg_adapter import load_rcg  # noqa: E402
from scripts.pilot_r6_mechanisms import dev, eval_arm_pilot  # noqa: E402


def main():
    t0 = time.time()
    rdm_eps, enc = load_rcg(dev, verbose=False)
    del enc; torch.cuda.empty_cache()
    ac = rdm_eps.scheduler.alphas_cumprod.to(dev)
    pools = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_pools.npz")))
    all_cls = sorted([k[4:] for k in pools if k.startswith("tr::")])
    cel = np.load(os.path.join(ROOT, "results", "rcg_celeba6_128_z.npz"))
    Z_cel, B_cel = cel["Z"].astype(np.float32), cel["B"]

    base_common = dict(
        use_t_mod=True, n_noise=16, prior_wd=1e-4, loss_weight="inv_var",
        score_reduction="mean", eval_fp32=True, n_eps=4, prior_factor_train=True,
    )

    # Note: score_scale=256.0 with score_reduction="mean" equals EXACT Gaussian ELBO (-0.5 * sum_d / (1-ab)),
    # and setting post_temp=1/16 keeps CE training logits O(1) so beta_post=0.5 has TRUE ~1:1 gradient weight!
    arms = [
        # --- Clean 2x2 Factorial (100% Pure Generative beta=0, IDENTICAL hyperparams!) ---
        ("2x2_shared_pre_gen",  False, dict(**base_common, shared_backbone=True,  rank=8, lr=3e-4, cond_lr_mult=3.0, k_steps=1, alpha_diff=1.0, beta_post=0.0, score_scale=256.0, em_temp=0.25)),
        ("2x2_sep_pre_gen",     False, dict(**base_common, shared_backbone=False, rank=8, lr=3e-4, cond_lr_mult=3.0, k_steps=1, alpha_diff=1.0, beta_post=0.0, score_scale=256.0, em_temp=0.25)),
        ("2x2_shared_rand_gen", True,  dict(**base_common, shared_backbone=True,  rank=8, lr=3e-4, cond_lr_mult=3.0, k_steps=1, alpha_diff=1.0, beta_post=0.0, score_scale=256.0, em_temp=0.05)),
        ("2x2_sep_rand_gen",    True,  dict(**base_common, shared_backbone=False, rank=8, lr=3e-4, cond_lr_mult=3.0, k_steps=1, alpha_diff=1.0, beta_post=0.0, score_scale=256.0, em_temp=0.05)),
        # --- Clean Objective Ablation (TRUE 1:1 mean-scaled CE vs Pure-Gen vs CE-Only!) ---
        ("pre_bal_hyb_b05",     False, dict(**base_common, shared_backbone=True,  rank=8, lr=3e-4, cond_lr_mult=3.0, k_steps=1, alpha_diff=1.0, beta_post=0.5, score_scale=256.0, post_temp=1.0/16.0, em_temp=0.25)),
        ("pre_ce_only",         False, dict(**base_common, shared_backbone=True,  rank=8, lr=3e-4, cond_lr_mult=3.0, k_steps=1, alpha_diff=0.0, beta_post=1.0, score_scale=256.0, post_temp=1.0/16.0, em_temp=0.25)),
        ("rand_bal_hyb_b05",    True,  dict(**base_common, shared_backbone=True,  rank=8, lr=3e-4, cond_lr_mult=3.0, k_steps=1, alpha_diff=1.0, beta_post=0.5, score_scale=256.0, post_temp=1.0/16.0, em_temp=0.05)),
        ("rand_ce_only",        True,  dict(**base_common, shared_backbone=True,  rank=8, lr=3e-4, cond_lr_mult=3.0, k_steps=1, alpha_diff=0.0, beta_post=1.0, score_scale=256.0, post_temp=1.0/16.0, em_temp=0.05)),
    ]

    results = {"arms": {}}
    for name, is_rand, cfg in arms:
        results["arms"][name] = eval_arm_pilot(name, rdm_eps.mlp, ac, pools, all_cls, Z_cel, B_cel, cfg, is_rand, N=6)
    results["elapsed_s"] = round(time.time() - t0, 1)

    out_path = os.path.join(ROOT, "results", "pilot_r6_part2.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"DONE pilot_r6_part2 in {results['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
