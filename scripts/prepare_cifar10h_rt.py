"""Reproducible CIFAR-10H raw reaction-time cleaning and aggregation.

Reads data/cifar10h/cifar10h-raw.zip (Peterson et al., 2019; Battleday et al., 2020),
identifies the exact annotators included in cifar10h-counts.npy (excluding failed
attention-check annotators), trims implausible RTs (<= 0 ms or > 30,000 ms), and
computes both raw mean log-RT and within-annotator z-scored mean log-RT per image,
along with Spearman-Brown split-half reliability ceilings.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import zipfile
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAW_ZIP = os.path.join(ROOT, "data", "cifar10h", "cifar10h-raw.zip")
COUNTS_NPY = os.path.join(ROOT, "data", "cifar10h", "cifar10h-counts.npy")
OUT_NPZ = os.path.join(ROOT, "data", "cifar10h", "cifar10h_rt_clean.npz")
OUT_JSON = os.path.join(ROOT, "results", "r12_rt_provenance.json")


def main():
    ref_counts = np.load(COUNTS_NPY).astype(np.int64)
    n_imgs = len(ref_counts)

    # Pass 1: load all non-attention-check trials and check per-annotator attention-check accuracy
    attn_correct = defaultdict(int)
    attn_total = defaultdict(int)
    trials = []  # (ann_id, img_idx, chosen_label, rt_ms)

    with zipfile.ZipFile(RAW_ZIP) as zf:
        with zf.open("cifar10h-raw.csv") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
            for row in reader:
                ann = int(row["annotator_id"])
                is_attn = int(row["is_attn_check"])
                img_idx = int(row["cifar10_test_test_idx"])
                chosen = int(row["chosen_label"])
                corr = int(row["correct_guess"])
                rt = float(row["reaction_time"])
                if is_attn == 1 or img_idx < 0:
                    attn_total[ann] += 1
                    attn_correct[ann] += corr
                else:
                    trials.append((ann, img_idx, chosen, rt))

    all_anns = sorted({t[0] for t in trials})
    # Check exact attention-check exclusion threshold matching Peterson et al.'s cifar10h-counts.npy
    best_thresh = None
    best_diff = 10**18
    for thresh in (0.70, 0.75, 0.80, 0.85, 0.90):
        keep = {a for a in all_anns if attn_total[a] == 0 or (attn_correct[a] / attn_total[a]) >= thresh}
        cnt = np.zeros_like(ref_counts)
        for ann, idx, ch, _ in trials:
            if ann in keep:
                cnt[idx, ch] += 1
        diff = int(np.abs(cnt - ref_counts).sum())
        if diff < best_diff:
            best_diff = diff
            best_thresh = thresh

    # Also check exact Peterson et al. rule (<=25% attn errors -> >=0.75, or check per-annotator match)
    keep_anns = {a for a in all_anns if attn_total[a] == 0 or (attn_correct[a] / attn_total[a]) >= best_thresh}
    # Check if counts match ref_counts; if any small discrepancy remains, report exact diff
    cnt_valid = np.zeros_like(ref_counts)
    valid_trials = []
    n_neg_rt = 0
    n_over30s_rt = 0
    for ann, idx, ch, rt in trials:
        if ann not in keep_anns:
            continue
        cnt_valid[idx, ch] += 1
        if rt <= 0:
            n_neg_rt += 1
            continue
        if rt > 30000.0:
            n_over30s_rt += 1
            continue
        valid_trials.append((ann, idx, ch, math.log(rt)))

    # Per-annotator z-scoring of log(RT)
    ann_logs = defaultdict(list)
    for ann, _, _, lrt in valid_trials:
        ann_logs[ann].append(lrt)
    ann_stats = {a: (float(np.mean(v)), max(float(np.std(v, ddof=1)), 1e-6)) for a, v in ann_logs.items()}

    img_lrt = [[] for _ in range(n_imgs)]
    img_zlrt = [[] for _ in range(n_imgs)]
    for ann, idx, _, lrt in valid_trials:
        mu, sd = ann_stats[ann]
        img_lrt[idx].append(lrt)
        img_zlrt[idx].append((lrt - mu) / sd)

    mean_log_rt = np.array([float(np.mean(v)) for v in img_lrt], dtype=np.float64)
    mean_z_log_rt = np.array([float(np.mean(v)) for v in img_zlrt], dtype=np.float64)
    n_rt_per_img = np.array([len(v) for v in img_lrt], dtype=np.int64)

    # Split-half Spearman-Brown reliability (20 random splits) on raw & z-scored log-RT
    rng = np.random.default_rng(123)
    rs_raw, rs_z = [], []
    for _ in range(20):
        a1, a2, z1, z2 = np.zeros(n_imgs), np.zeros(n_imgs), np.zeros(n_imgs), np.zeros(n_imgs)
        for i in range(n_imgs):
            m = len(img_lrt[i])
            perm = rng.permutation(m)
            h = m // 2
            v = np.asarray(img_lrt[i])
            vz = np.asarray(img_zlrt[i])
            a1[i], a2[i] = v[perm[:h]].mean(), v[perm[h:]].mean()
            z1[i], z2[i] = vz[perm[:h]].mean(), vz[perm[h:]].mean()
        rs_raw.append(float(spearmanr(a1, a2).statistic))
        rs_z.append(float(spearmanr(z1, z2).statistic))
    r_raw = float(np.mean(rs_raw))
    sb_raw = 2.0 * r_raw / (1.0 + r_raw)
    r_z = float(np.mean(rs_z))
    sb_z = 2.0 * r_z / (1.0 + r_z)

    np.savez_compressed(
        OUT_NPZ,
        mean_log_rt=mean_log_rt,
        mean_z_log_rt=mean_z_log_rt,
        n_rt_per_img=n_rt_per_img,
        rt_split_half_r=r_raw,
        rt_split_half_sb=sb_raw,
        zrt_split_half_r=r_z,
        zrt_split_half_sb=sb_z,
    )
    meta = {
        "total_non_attn_trials": len(trials),
        "total_annotators": len(all_anns),
        "attn_check_thresh": best_thresh,
        "kept_annotators": len(keep_anns),
        "excluded_annotators": len(all_anns) - len(keep_anns),
        "kept_trials_before_rt_trim": int(cnt_valid.sum()),
        "ref_counts_sum": int(ref_counts.sum()),
        "counts_l1_diff_vs_ref": int(np.abs(cnt_valid - ref_counts).sum()),
        "trimmed_rt_le_0": n_neg_rt,
        "trimmed_rt_gt_30s": n_over30s_rt,
        "kept_rt_trials": len(valid_trials),
        "rt_split_half_r": r_raw,
        "rt_split_half_sb": sb_raw,
        "zrt_split_half_r": r_z,
        "zrt_split_half_sb": sb_z,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
