"""Build 3DShapes Separable-Visual Bridge Cache (frozen MoCo-v3 ViT-B + RGB16 embeddings).

Encodes:
  1. cube64: all 2^6 = 64 binary combinations of (floor_hue, wall_hue, object_hue, scale, shape, orientation)
     with exact maximal visual contrast per factor (supports SHJ I-VI, MS78, SM98 6-bit, CF82, GB88, ME88).
  2. varied16: all 2^4 = 16 binary combinations of (object_hue, shape, scale, floor_hue) x 16 disjoint
     nuisance views (4 wall hues x 4 orientations) = 256 real rendered images for varied-view generalization.
"""
from __future__ import annotations

import os
import time
import h5py
import numpy as np
import torch
from PIL import Image

from dpsych.rcg_adapter import load_rcg, rcg_reps

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
H5_PATH = "/coc/flash10/ksingara3/data/shapes3d/3dshapes.h5"

# 3dshapes flat index = i0*48000 + i1*4800 + i2*480 + i3*60 + i4*15 + i5
STRIDES = (48000, 4800, 480, 60, 15, 1)


def idx_3dshapes(i0, i1, i2, i3, i4, i5) -> int:
    return i0 * 48000 + i1 * 4800 + i2 * 480 + i3 * 60 + i4 * 15 + i5


def upsample_256(imgs_u8: np.ndarray) -> np.ndarray:
    out = []
    for im in imgs_u8:
        pil = Image.fromarray(im).resize((256, 256), Image.Resampling.BICUBIC)
        out.append(np.asarray(pil, dtype=np.uint8))
    return np.stack(out, axis=0)


def downsample_16(imgs_u8: np.ndarray) -> np.ndarray:
    x = imgs_u8.astype(np.float32) / 255.0
    B = x.shape[0]
    f = x.reshape(B, 16, 4, 16, 4, 3).mean(axis=(2, 4)).reshape(B, -1)
    f = (f - f.mean(axis=1, keepdims=True)) / np.maximum(f.std(axis=1, keepdims=True), 1e-6)
    return f.astype(np.float32)


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdm_eps, enc = load_rcg(dev, verbose=False)
    del rdm_eps
    torch.cuda.empty_cache()

    # Exact binary index choices (maximally distinct visual values)
    BIN = {
        "floor": (0, 5),   # red vs cyan floor
        "wall":  (1, 7),   # orange vs blue wall
        "obj":   (0, 5),   # red vs cyan object
        "scale": (0, 7),   # small vs large
        "shape": (0, 2),   # cube vs sphere
        "ori":   (0, 14),  # -30 deg vs +30 deg
    }
    NUIS_WALL = (2, 4, 6, 8)
    NUIS_ORI = (2, 6, 9, 12)

    with h5py.File(H5_PATH, "r") as f:
        imgs_ds = f["images"]
        # 1. Full 64-item 6-factor binary cube
        c64_idx, c64_codes = [], []
        for mask in range(64):
            bits = [(mask >> b) & 1 for b in range(6)]
            # Order: (obj, shape, scale, floor, wall, ori) so first 3/4/6 dims are most salient object factors!
            b_obj, b_shp, b_scl, b_flr, b_wal, b_ori = bits
            c64_idx.append(idx_3dshapes(
                BIN["floor"][b_flr], BIN["wall"][b_wal], BIN["obj"][b_obj],
                BIN["scale"][b_scl], BIN["shape"][b_shp], BIN["ori"][b_ori]
            ))
            c64_codes.append(bits)
        c64_imgs = np.stack([imgs_ds[i] for i in c64_idx], axis=0)
        c64_codes = np.array(c64_codes, dtype=np.int32)

        # 2. 16 cells x 16 disjoint nuisance views (wall x orientation)
        v16_imgs_list, v16_codes = [], []
        for mask in range(16):
            b_obj, b_shp, b_scl, b_flr = [(mask >> b) & 1 for b in range(4)]
            v16_codes.append([b_obj, b_shp, b_scl, b_flr])
            cell_imgs = []
            for nw in NUIS_WALL:
                for no in NUIS_ORI:
                    ii = idx_3dshapes(
                        BIN["floor"][b_flr], nw, BIN["obj"][b_obj],
                        BIN["scale"][b_scl], BIN["shape"][b_shp], no
                    )
                    cell_imgs.append(imgs_ds[ii])
            v16_imgs_list.append(np.stack(cell_imgs, axis=0))
        v16_imgs = np.stack(v16_imgs_list, axis=0)  # (16, 16, 64, 64, 3)
        v16_codes = np.array(v16_codes, dtype=np.int32)

    # Encode with exact frozen MoCo-v3 ViT-B
    c64_moco = rcg_reps(enc, upsample_256(c64_imgs), dev, batch=32).squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32)
    c64_rgb16 = downsample_16(c64_imgs)

    v16_flat = v16_imgs.reshape(256, 64, 64, 3)
    v16_moco = rcg_reps(enc, upsample_256(v16_flat), dev, batch=32).squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float32).reshape(16, 16, 256)
    v16_rgb16 = downsample_16(v16_flat).reshape(16, 16, 768)

    out_path = os.path.join(ROOT, "results", "rcg_3dshapes_visual_z.npz")
    np.savez_compressed(
        out_path,
        cube64_moco=c64_moco,
        cube64_rgb16=c64_rgb16,
        cube64_codes=c64_codes,
        varied16_moco=v16_moco,
        varied16_rgb16=v16_rgb16,
        varied16_codes=v16_codes,
    )
    print(f"Saved {out_path} in {time.time() - t0:.1f}s! shapes: c64_moco={c64_moco.shape}, v16_moco={v16_moco.shape}", flush=True)


if __name__ == "__main__":
    main()
