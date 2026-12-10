"""Build mathematically verified 0%-pilot-overlap Track 2A cache (v5) + physical pixel-blur MoCo cache.

1. Excludes ALL 20/20 pilot photos per piloted class by exact embedding match (L2 < 0.5; verified gap:
   matched photos < 0.15, distinct photos > 0.75), hard-asserting len(unused) == 30 for all 26 piloted
   classes and min L2 distance > 0.70 between every v5 study/test photo and every pilot photo.
2. Runs SM98 Prototype pre-test strictly on the pilot pool (rcg_track2_pools.npz), never on v5.
3. Applies real 2D Gaussian pixel blur (sigma in {0, 2, 4, 8, 16} px) to the actual ImageNet-val JPEGs
   of all v5 test photos in {car, boat, dog, bird} and encodes with frozen MoCo-v3 ViT-B -> rcg_v5_blur_z.npz.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageFilter
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from dpsych.rcg_adapter import load_rcg, rcg_reps  # noqa: E402
from scripts.diag_step1_truth_t2 import NpProto  # noqa: E402
from scripts.run_track2_clean_validation import DeckSampler  # noqa: E402

IN_VAL = "/coc/dataset/ImageNet/ILSVRC2012/val"
LAND = ["sports car", "jeep", "cab", "limousine", "convertible", "minivan", "pickup"]
BOAT = ["schooner", "canoe", "speedboat", "catamaran", "yawl", "lifeboat", "container ship"]
DOGS = ["German shepherd", "beagle", "golden retriever", "Chihuahua", "Siberian husky", "pug"]
CATS = ["Siamese cat", "Persian cat", "tabby", "Egyptian cat", "lion", "tiger"]
BIRDS = ["bald eagle", "flamingo", "goldfinch", "king penguin", "ostrich", "robin"]
ALL_CLS = LAND + BOAT + DOGS + CATS + BIRDS
SM98_FAMS = {"car": LAND, "boat": BOAT, "dog": DOGS, "bird": BIRDS}
BLUR_SIGMAS = [0, 2, 4, 8, 16]


def load_crop_256(path: str, sigma: float = 0.0) -> np.ndarray:
    """Exact match to build_hygienic_caches.py: resize(256) + center-crop(256), then optional Gaussian pixel blur."""
    im = Image.open(path).convert("RGB")
    s = 256.0 / min(im.size)
    im = im.resize((max(256, round(im.size[0] * s)), max(256, round(im.size[1] * s))), Image.Resampling.BICUBIC)
    l = (im.size[0] - 256) // 2
    t = (im.size[1] - 256) // 2
    im = im.crop((l, t, l + 256, t + 256))
    if sigma > 0:
        im = im.filter(ImageFilter.GaussianBlur(radius=float(sigma)))
    return np.asarray(im, dtype=np.uint8)


def build_v5_exact_zero_overlap() -> tuple[dict, dict]:
    v3 = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v3.npz"), allow_pickle=True))
    pilot = dict(np.load(os.path.join(ROOT, "results", "rcg_track2_pools.npz"), allow_pickle=True))

    rng = np.random.default_rng(2030)
    v5: dict[str, np.ndarray] = {}
    audit = {
        "n_classes": len(ALL_CLS),
        "n_piloted_classes": 0,
        "pilot_matched_per_class": {},
        "max_matched_l2": 0.0,
        "min_unmatched_l2": float("inf"),
        "min_v5_tr_to_pilot_l2": float("inf"),
        "min_v5_va_to_pilot_l2": float("inf"),
        "v5_tr_va_filename_overlap": 0,
    }

    for cname in ALL_CLS:
        Z50 = np.concatenate([v3[f"tr::{cname}"], v3[f"va::{cname}"]], axis=0).astype(np.float32)
        fn50 = np.concatenate([v3[f"fn_tr::{cname}"], v3[f"fn_va::{cname}"]], axis=0)
        assert len(Z50) == 50 and len(set(fn50.tolist())) == 50, f"Duplicate filenames in {cname}"

        if f"va::{cname}" in pilot:
            audit["n_piloted_classes"] += 1
            pva = pilot[f"va::{cname}"].astype(np.float32)
            d_l2 = np.sqrt(np.maximum(0.0, ((Z50[:, None, :] - pva[None, :, :]) ** 2).sum(-1))).min(axis=1)
            is_pilot = d_l2 < 0.5
            n_match = int(is_pilot.sum())
            audit["pilot_matched_per_class"][cname] = n_match
            assert n_match == len(pva), f"Expected exact {len(pva)} pilot matches for {cname}, got {n_match} (sorted d={np.sort(d_l2)[:25]})"
            audit["max_matched_l2"] = max(audit["max_matched_l2"], float(d_l2[is_pilot].max()))
            audit["min_unmatched_l2"] = min(audit["min_unmatched_l2"], float(d_l2[~is_pilot].min()))
            unused = np.flatnonzero(~is_pilot)
            assert len(unused) == 30, f"Expected 30 unused val photos for {cname}, got {len(unused)}"
        else:
            unused = np.arange(50)

        rng.shuffle(unused)
        tr_idx = unused[:15]
        va_idx = unused[15:30]

        if f"va::{cname}" in pilot:
            pva = pilot[f"va::{cname}"].astype(np.float32)
            d_tr = float(np.sqrt(np.maximum(0.0, ((Z50[tr_idx, None, :] - pva[None, :, :]) ** 2).sum(-1))).min())
            d_va = float(np.sqrt(np.maximum(0.0, ((Z50[va_idx, None, :] - pva[None, :, :]) ** 2).sum(-1))).min())
            assert d_tr > 0.70 and d_va > 0.70, f"Pilot proximity violation in {cname}: d_tr={d_tr}, d_va={d_va}"
            audit["min_v5_tr_to_pilot_l2"] = min(audit["min_v5_tr_to_pilot_l2"], d_tr)
            audit["min_v5_va_to_pilot_l2"] = min(audit["min_v5_va_to_pilot_l2"], d_va)

        ov_fn = len(set(fn50[tr_idx].tolist()) & set(fn50[va_idx].tolist()))
        assert ov_fn == 0
        audit["v5_tr_va_filename_overlap"] += ov_fn

        v5[f"tr::{cname}"] = Z50[tr_idx]
        v5[f"va::{cname}"] = Z50[va_idx]
        v5[f"fn_tr::{cname}"] = fn50[tr_idx]
        v5[f"fn_va::{cname}"] = fn50[va_idx]

    out_npz = os.path.join(ROOT, "results", "rcg_track2_valonly_disjoint_v5.npz")
    np.savez_compressed(out_npz, **v5)
    print(
        f"Built {out_npz}: piloted_cls={audit['n_piloted_classes']}, "
        f"max_matched_l2={audit['max_matched_l2']:.4f}, min_unmatched_l2={audit['min_unmatched_l2']:.4f}, "
        f"min_v5_tr_l2={audit['min_v5_tr_to_pilot_l2']:.4f}, min_v5_va_l2={audit['min_v5_va_to_pilot_l2']:.4f}",
        flush=True,
    )

    # Pilot-only SM98 Prototype pre-test (strictly on rcg_track2_pools.npz, NEVER on v5!)
    pilot_pretest = {}
    pilot_fams = {"car": LAND, "boat": BOAT, "dog": DOGS, "cat": CATS}
    for (fa, la), (fb, lb) in itertools.combinations(pilot_fams.items(), 2):
        accs = []
        for s in range(24):
            rng_p = np.random.default_rng(19000 + s)
            a_o = list(rng_p.permutation(la)); b_o = list(rng_p.permutation(lb))
            m = NpProto(["A", "B"], spec=16.0)
            for c in a_o[:5]:
                for z in pilot[f"tr::{c}"][:10]:
                    m.study(z, "A")
            for z in pilot[f"tr::{b_o[5]}"][:10]:
                m.study(z, "A")
            for c in b_o[:5]:
                for z in pilot[f"tr::{c}"][:10]:
                    m.study(z, "B")
            for z in pilot[f"tr::{a_o[5]}"][:10]:
                m.study(z, "B")
            va_ea = pilot[f"va::{b_o[5]}"]; va_eb = pilot[f"va::{a_o[5]}"]
            pa = (m.classify(va_ea).argmax(1) == 0).mean()
            pb = (m.classify(va_eb).argmax(1) == 1).mean()
            accs.append(float(0.5 * (pa + pb)))
        pilot_pretest[f"{fa}_{fb}"] = {"proto_unseen_exc_mean": float(np.mean(accs)), "proto_unseen_exc_se": float(np.std(accs, ddof=1) / np.sqrt(len(accs)))}
    audit["pilot_only_sm98_pretest"] = pilot_pretest

    # Audit CelebA ID-disjoint split (honestly verifying train/test ID disjointness = 0)
    c_id = np.load(os.path.join(ROOT, "results", "rcg_celeba6_id_disjoint_z.npz"), allow_pickle=True)
    shared_cids = len(set(c_id["cid_tr"].tolist()) & set(c_id["cid_va"].tolist()))
    assert shared_cids == 0, f"Shared CelebA IDs: {shared_cids}"
    audit["celeba_id_disjoint"] = {
        "n_tr": int(len(c_id["Z_tr"])),
        "n_va": int(len(c_id["Z_va"])),
        "n_unique_cid_tr": int(len(set(c_id["cid_tr"].tolist()))),
        "n_unique_cid_va": int(len(set(c_id["cid_va"].tolist()))),
        "shared_cids": int(shared_cids),
    }
    return v5, audit


def build_v5_blur_cache(v5: dict, audit: dict):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdm_eps, enc = load_rcg(dev, verbose=False)
    del rdm_eps; torch.cuda.empty_cache()

    blur_cls = LAND + BOAT + DOGS + BIRDS
    blur_dict: dict[str, np.ndarray] = {"sigmas": np.array(BLUR_SIGMAS, dtype=np.float32)}
    s0_diffs = []
    for cname in blur_cls:
        fns = [str(x) for x in v5[f"fn_va::{cname}"]]
        for sig in BLUR_SIGMAS:
            imgs = np.stack([load_crop_256(os.path.join(IN_VAL, fn), sigma=sig) for fn in fns], axis=0)
            Z_b = rcg_reps(enc, imgs, dev, batch=32).squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32)
            blur_dict[f"s{sig}::{cname}"] = Z_b
            if sig == 0:
                s0_diffs.append(float(np.linalg.norm(Z_b - v5[f"va::{cname}"], axis=1).mean()))
    out_blur = os.path.join(ROOT, "results", "rcg_v5_blur_z.npz")
    np.savez_compressed(out_blur, **blur_dict)
    audit["blur_cache"] = {
        "n_classes": len(blur_cls),
        "sigmas": BLUR_SIGMAS,
        "mean_l2_sigma0_vs_v5_va": float(np.mean(s0_diffs)),
    }
    print(f"Built {out_blur}: {len(blur_cls)} classes x {len(BLUR_SIGMAS)} sigmas, mean_l2(s0 vs v5_va)={np.mean(s0_diffs):.4f}", flush=True)


def main():
    t0 = time.time()
    v5, audit = build_v5_exact_zero_overlap()
    build_v5_blur_cache(v5, audit)
    audit["elapsed_s"] = round(time.time() - t0, 1)
    out_json = os.path.join(ROOT, "results", "v5_cache_audit.json")
    with open(out_json, "w") as f:
        json.dump(audit, f, indent=2)
    print(f"Saved {out_json} in {audit['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
