"""Study C, step 1 (CPU): Camelyon17-WILDS v1.0 archive -> one uint8 array.

Streams the published archive without unpacking it, decodes every 96 x 96
patch and writes
    <out>/images_u8.bin   uint8, shape (n, 96, 96, 3), in archive order
    <out>/meta.npz        y (tumour), center (hospital), split, slide, patient, n
split: 0 training, 1 held-out patches of the training hospitals,
       2 hospital 2 (official test), 3 hospital 1 (official validation).

Usage: python -I code/camelyon_prepare.py <camelyon17_v1.0.tar.gz> <out dir>
"""
import io
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

src, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
CHUNK = 20000                      # patches held in memory between sequential writes
buf = np.empty((CHUNK, 96, 96, 3), np.uint8)
names, meta = [], None
fh = open(out / "images_u8.bin", "wb")
with tarfile.open(src, "r|*") as tf:
    for m in tf:
        if not m.isfile():
            continue
        base = os.path.basename(m.name)
        if base == "metadata.csv":
            meta = pd.read_csv(io.BytesIO(tf.extractfile(m).read()), index_col=0, dtype={"patient": str})
        elif base.endswith(".png"):
            a = np.asarray(Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB"))
            assert a.shape == (96, 96, 3), (m.name, a.shape)
            buf[len(names) % CHUNK] = a
            names.append(base)
            if len(names) % CHUNK == 0:
                fh.write(buf.tobytes())
                print(len(names), flush=True)
n = len(names)
fh.write(buf[: n % CHUNK].tobytes())
fh.close()
assert os.path.getsize(out / "images_u8.bin") == n * 96 * 96 * 3
assert meta is not None and len(meta) == n, (None if meta is None else len(meta), n)
key = ("patch_patient_" + meta.patient + "_node_" + meta.node.astype(str) + "_x_" + meta.x_coord.astype(str)
       + "_y_" + meta.y_coord.astype(str) + ".png")
meta = meta.set_index(key)
assert meta.index.is_unique and set(names) == set(meta.index)
meta = meta.loc[names]
center = meta.center.values.astype(np.int64)
split = meta.split.values.astype(np.int64)          # 0 training, 1 held-out, as published
split[center == 1] = 3
split[center == 2] = 2
np.savez(out / "meta.npz", y=meta.tumor.values.astype(np.int64), center=center, split=split,
         slide=meta.slide.values.astype(np.int64), patient=meta.patient.values.astype(np.int64), n=n)
print("patches", n, "per split", np.bincount(split).tolist(), "per hospital", np.bincount(center).tolist())
