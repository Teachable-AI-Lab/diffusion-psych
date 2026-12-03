"""Checks the imagenet_taxo64 data built by scripts/build_imagenet_taxo.py. Skipped if the data is missing."""
import json
import os

import numpy as np
import pytest

ROOT = "/coc/flash10/ksingara3/data/imagenet_taxo64"
TAXO = os.path.join(os.path.dirname(__file__), "..", "dpsych", "taxonomy_feasibility.json")
pytestmark = pytest.mark.skipif(
    not all(os.path.exists(os.path.join(ROOT, f)) for f in ("images.npy", "meta.npz", "classes.json")),
    reason="imagenet_taxo64 data not built",
)


def test_taxo_data():
    ims = np.load(os.path.join(ROOT, "images.npy"), mmap_mode="r")
    meta = np.load(os.path.join(ROOT, "meta.npz"))
    taxo = json.load(open(TAXO, encoding="utf-8"))["classes"]
    n = len(meta["split"])
    assert ims.shape == (n, 64, 64, 3) and ims.dtype == np.uint8
    for k in ("class_idx", "wnid", "split", "filename"):
        assert len(meta[k]) == n
    wnid, split, fn = meta["wnid"], meta["split"], meta["filename"]
    assert set(np.unique(split)) <= {0, 1}
    for c in taxo:
        m = wnid == c["wnid"]
        assert (m & (split == 0)).sum() >= 500, c["name"]
        assert (m & (split == 1)).sum() > 0, c["name"]
    assert set(wnid.tolist()) == {c["wnid"] for c in taxo}
    train = set(zip(wnid[split == 0].tolist(), fn[split == 0].tolist()))
    val = set(zip(wnid[split == 1].tolist(), fn[split == 1].tolist()))
    assert not (train & val)
    assert not ({f for _, f in train} & {f for _, f in val})
    assert float(np.asarray(ims[::max(1, n // 200)]).std()) > 10  # not blank
