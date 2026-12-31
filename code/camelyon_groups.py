"""Study C2, step 0 (CPU): slide and patient of every evaluated patch.

Reads the metadata array written by camelyon_prepare.py and the row index
stored with the logits, and writes cache_cam/outputs/groups.npz with
    row      index of the patch in the archive order (as in every <model>.npz)
    slide    slide identifier of the patch, as published with the dataset
    patient  patient identifier of the patch, as published with the dataset

Usage: python code/camelyon_groups.py
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
meta = np.load(ROOT / "cache_cam/data/meta.npz")
out = ROOT / "cache_cam/outputs"
row = np.load(out / "resnet50_v1.npz")["row"]
np.savez(out / "groups.npz", row=row, slide=meta["slide"][row].astype(np.int32),
         patient=meta["patient"][row].astype(np.int32))
print("patches", len(row), "slides", len(np.unique(meta["slide"][row])), "patients", len(np.unique(meta["patient"][row])))
