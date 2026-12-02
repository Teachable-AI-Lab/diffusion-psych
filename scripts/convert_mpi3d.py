"""Convert mpi3d_real.npz to a memory-mappable uint8 .npy (run on a compute node with >= 32 GB RAM)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dpsych import data  # noqa: E402

if os.path.exists(data.NPY):
    a = np.load(data.NPY, mmap_mode="r")
    print("exists", a.shape, a.dtype)
    sys.exit(0)
z = np.load(data.NPZ)
print("keys", z.files)
x = z[z.files[0]]
print("shape", x.shape, x.dtype)
x = x.reshape(-1, 64, 64, 3)
assert x.shape[0] == data.N_IMAGES, x.shape
tmp = data.NPY + ".tmp.npy"
np.save(tmp, x)
os.replace(tmp, data.NPY)
a = np.load(data.NPY, mmap_mode="r")
print("wrote", a.shape, a.dtype, "mean", float(a[::997].mean()))
