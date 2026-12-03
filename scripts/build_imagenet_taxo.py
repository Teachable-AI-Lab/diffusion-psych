"""Build the 64x64 ImageNet subset for the taxonomy feasibility test (docs/PLAN_TAXONOMY.md).

Reads dpsych/taxonomy_feasibility.json. Train images come from the per-class tars
/coc/dataset/ImageNet/ILSVRC2012/train/<wnid>.tar; held-out val images come from
ILSVRC2012/val/*.JPEG labelled by imagenet_2012_validation_synset_labels.txt (line i = val image i).
Center-crop to a square, resize to 64x64 (PIL Lanczos, antialiased). Resumable: per-class shards in
<out>/shards/<wnid>.npz (written .tmp then renamed), then concatenated into
  images.npy (uint8 N,64,64,3), meta.npz (class_idx, wnid, split[0=train,1=val], filename), classes.json.
Run on a compute node only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

SRC = "/coc/dataset/ImageNet/ILSVRC2012"
VAL_LABELS = "/coc/dataset/ImageNet/imagenet_2012_validation_synset_labels.txt"
OUT = "/coc/flash10/ksingara3/data/imagenet_taxo64"
TAXO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dpsych", "taxonomy_feasibility.json")
RES = 64


def prep(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    l, t = (w - s) // 2, (h - s) // 2
    img = img.crop((l, t, l + s, t + s)).resize((RES, RES), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def save_atomic(path: str, **arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def do_class(args):
    wnid, val_files, shard_dir = args
    path = os.path.join(shard_dir, wnid + ".npz")
    if os.path.exists(path):
        return wnid, "cached"
    imgs, split, names = [], [], []
    with tarfile.open(os.path.join(SRC, "train", wnid + ".tar")) as tf:
        for m in tf:
            if not m.isfile():
                continue
            try:
                imgs.append(prep(Image.open(tf.extractfile(m))))
            except Exception as e:  # corrupt file: skip, record nothing
                print("skip", wnid, m.name, e, flush=True)
                continue
            split.append(0)
            names.append(m.name)
    for f in val_files:
        imgs.append(prep(Image.open(os.path.join(SRC, "val", f))))
        split.append(1)
        names.append(f)
    save_atomic(path, images=np.stack(imgs), split=np.array(split, np.uint8), filename=np.array(names))
    return wnid, f"{len(imgs)} images"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    taxo = json.load(open(TAXO, encoding="utf-8"))
    classes = taxo["classes"]
    wnids = [c["wnid"] for c in classes]
    assert len(set(wnids)) == len(wnids)

    # verify WNIDs and indices against the on-disk class tars
    all_w = sorted(f[:-4] for f in os.listdir(os.path.join(SRC, "train")) if f.startswith("n") and f.endswith(".tar"))
    assert len(all_w) == 1000, len(all_w)
    for c in classes:
        assert all_w[c["imagenet_index"]] == c["wnid"], c

    labels = [l.strip() for l in open(VAL_LABELS, encoding="utf-8")]
    assert len(labels) == 50000
    val_by = {w: [] for w in wnids}
    for i, w in enumerate(labels, 1):
        if w in val_by:
            val_by[w].append("ILSVRC2012_val_%08d.JPEG" % i)

    os.makedirs(a.out, exist_ok=True)
    shard_dir = os.path.join(a.out, "shards")
    os.makedirs(shard_dir, exist_ok=True)
    free = shutil.disk_usage(a.out).free
    print("free GB", free / 1e9, flush=True)
    assert free > 3e9

    jobs = [(w, val_by[w], shard_dir) for w in wnids]
    with ProcessPoolExecutor(a.workers) as ex:
        for w, msg in ex.map(do_class, jobs):
            print(w, msg, flush=True)

    # concatenate in taxonomy order
    shards = [np.load(os.path.join(shard_dir, w + ".npz")) for w in wnids]
    n = sum(len(s["split"]) for s in shards)
    tmp = os.path.join(a.out, "images.npy.tmp")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, RES, RES, 3))
    cls_idx, split, fn = [], [], []
    o = 0
    out_classes = []
    for k, (c, s) in enumerate(zip(classes, shards)):
        im = s["images"]
        mm[o:o + len(im)] = im
        o += len(im)
        sp = s["split"]
        cls_idx.append(np.full(len(sp), k, np.int32))
        split.append(sp)
        fn.append(s["filename"])
        out_classes.append({**c, "index": k, "n_train": int((sp == 0).sum()), "n_val": int((sp == 1).sum())})
    mm.flush()
    del mm
    os.replace(tmp, os.path.join(a.out, "images.npy"))
    cls_idx = np.concatenate(cls_idx)
    save_atomic(
        os.path.join(a.out, "meta.npz"),
        class_idx=cls_idx,
        wnid=np.array([wnids[i] for i in cls_idx]),
        split=np.concatenate(split),
        filename=np.concatenate(fn),
    )
    with open(os.path.join(a.out, "classes.json"), "w", encoding="utf-8") as f:
        json.dump(out_classes, f, indent=1)
    for c in out_classes:
        print(f"{c['index']:2d} {c['wnid']} {c['name']:20s} {c['basic']:12s} {c['superordinate']:8s} train={c['n_train']} val={c['n_val']}")
    print("total", n)


if __name__ == "__main__":
    main()
