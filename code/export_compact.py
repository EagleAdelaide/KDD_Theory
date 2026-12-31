"""Writes the compact subset of the model outputs that the package ships.

Usage: python code/export_compact.py OUT_DIR [INC_OUT_DIR]
Copies, from the full model-output cache (BLINDSPOT_CACHE), the per-image scalars
of the 18 source classifiers and the confidence and correctness of the six
primary classifiers on the natural targets; for the witness bound also the
predicted class on ImageNet-Sketch and ImageNetV2 and, with INC_OUT_DIR, the
same three arrays for the 75 ImageNet-C domains (from cache_inc). Logits and
features are not copied.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import ALL, PRIMARY, ROOT, SRC, model_dir

out = Path(sys.argv[1])
for model in ALL:
    z = np.load(model_dir(model) / "scalars.npz")
    d = out / model_dir(model).relative_to(SRC)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "scalars.npz", **{k: z[k] for k in
                        ("ground_truth", "predicted_class", "correct", "confidence", "margin", "entropy")})
nat = SRC / "natural_shift/cache"
(out / "natural_shift/cache").mkdir(parents=True, exist_ok=True)
files = sorted(nat.glob("*__full.npz")) + [nat / "imagenet_r__imagenet_r.npz", nat / "imagenet_a__imagenet_a.npz"]
for f in files:
    z = np.load(f)
    meta = json.loads(str(z["meta"]))
    keep = {"meta": np.array(json.dumps({k: meta[k] for k in ("domain", "dataset", "severity", "n")}))}
    for m in PRIMARY:
        keep[f"{m}__conf"] = z[f"{m}__conf"]
        keep[f"{m}__correct"] = z[f"{m}__correct"]
    np.savez_compressed(out / "natural_shift/cache" / f.name, **keep)


def copy_target(src, dst):
    """confidence (as stored), correctness and predicted class of one classifier on one target."""
    z = np.load(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    assert z["predicted"].max() < 2 ** 15 and set(np.unique(z["correct"])) <= {0.0, 1.0}
    np.savez_compressed(dst, confidence=z["confidence"], correct=z["correct"].astype(np.uint8), predicted=z["predicted"].astype(np.int16))


e3 = "empirical_extension/e3_revised_natural_shift/cache"
for name in ("imagenet_sketch", "imagenetv2"):
    for m in PRIMARY:
        copy_target(SRC / e3 / name / f"{m}.npz", out / e3 / name / f"{m}.npz")
n_inc = 0
if len(sys.argv) > 2:
    for dom in sorted(p.name for p in (ROOT / "cache_inc").iterdir() if p.is_dir()):
        for m in PRIMARY:
            copy_target(ROOT / "cache_inc" / dom / f"{m}.npz", Path(sys.argv[2]) / dom / f"{m}.npz")
        n_inc += 1
print("exported", len(ALL), "classifiers,", len(files), "natural targets, 2 targets with predicted classes and", n_inc, "ImageNet-C domains to", out)
