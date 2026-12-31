"""Logits and penultimate features of the six primary classifiers on ImageNet-C.

Usage: python code/extract_inc_features.py GROUP      (GROUP: noise, blur, weather, digital)
Environment: INC_TARBALLS = directory with the four ImageNet-C tarballs;
BLINDSPOT_CACHE = root of the model outputs (for the image list of each domain).

For every domain (corruption and severity) the tarball is read as a stream and
only the 5,000 validation images that the natural-shift study used are decoded,
in the same order. Writes, per domain and classifier,
cache_inc/<domain>/<model>.npz, <model>__logits.npy, <model>__penultimate.npy
and cache_inc/<domain>/integrity.json (agreement with the cached confidences).
"""
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import (ConvNeXt_Tiny_Weights, EfficientNet_B0_Weights, ResNet50_Weights,
                                Swin_T_Weights, ViT_B_16_Weights, convnext_tiny, efficientnet_b0,
                                resnet50, swin_t, vit_b_16)

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("BLINDSPOT_CACHE", ROOT / "model_outputs"))
NAT = SRC / "natural_shift/cache"
OUT = ROOT / "cache_inc"
TAR = Path(os.environ["INC_TARBALLS"])
MODELS = {
    "resnet50_v1": (resnet50, ResNet50_Weights.IMAGENET1K_V1, "fc"),
    "resnet50_v2": (resnet50, ResNet50_Weights.IMAGENET1K_V2, "fc"),
    "convnext_tiny": (convnext_tiny, ConvNeXt_Tiny_Weights.IMAGENET1K_V1, "classifier.2"),
    "vit_b_16": (vit_b_16, ViT_B_16_Weights.IMAGENET1K_V1, "heads.head"),
    "swin_t": (swin_t, Swin_T_Weights.IMAGENET1K_V1, "head"),
    "efficientnet_b0": (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier.1"),
}
BATCH, WORKERS = 250, 7


class Decoded(Dataset):
    """Decodes an image once and applies the preprocessing of every classifier."""

    def __init__(self, blobs, transforms):
        self.blobs, self.transforms = blobs, transforms

    def __len__(self):
        return len(self.blobs)

    def __getitem__(self, i):
        img = Image.open(io.BytesIO(self.blobs[i])).convert("RGB")
        return tuple(t(img) for t in self.transforms)


def head_of(model, name):
    m = model
    for part in name.split("."):
        m = m[int(part)] if part.isdigit() else getattr(m, part)
    return m


def load_models():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20270214)
    models, transforms = {}, []
    for key, (builder, weights, head) in MODELS.items():
        m = builder(weights=weights).eval().cuda()
        h = head_of(m, head)
        assert h.out_features == 1000
        buf = {}
        h.register_forward_hook(lambda mod, inp, out, buf=buf: buf.__setitem__("z", inp[0].detach()))
        transforms.append(weights.transforms())
        models[key] = (m, buf)
    return models, transforms


def domains_of(tar_path, keep):
    """Yields (domain, {val_id: jpeg bytes}); members of a domain are contiguous in the tarball."""
    cur, buf = None, {}
    with tarfile.open(tar_path, "r|*") as tf:      # the published archives are gzip-compressed
        for m in tf:
            parts = m.name.split("/")
            if not m.isfile() or len(parts) != 4 or not parts[3].startswith("ILSVRC2012_val_"):
                continue
            vid = int(parts[3][len("ILSVRC2012_val_"):-len(".JPEG")])
            if vid not in keep:
                continue
            key = f"{parts[0]}_s{int(parts[1])}"
            if cur is not None and key != cur:
                yield cur, buf
                buf = {}
            cur = key
            buf[vid] = tf.extractfile(m).read()
    if buf:
        yield cur, buf


def run_domain(models, transforms, domain, blobs_by_id):
    ref = np.load(NAT / f"{domain}__full.npz")
    vids, labels = ref["val_id"], ref["labels"]
    blobs = [blobs_by_id[int(v)] for v in vids]
    n = len(blobs)
    store = {k: ([], []) for k in models}
    loader = DataLoader(Decoded(blobs, transforms), batch_size=BATCH, shuffle=False, num_workers=WORKERS,
                        worker_init_fn=lambda _: torch.set_num_threads(1))
    with torch.no_grad():
        for batch in loader:
            for (key, (m, buf)), x in zip(models.items(), batch):
                out = m(x.cuda(non_blocking=True))
                store[key][0].append(out.float().cpu().numpy())
                store[key][1].append(buf["z"].float().cpu().numpy())
    od = OUT / domain
    od.mkdir(parents=True, exist_ok=True)
    report = {}
    for key, (L, P) in store.items():
        lg, pen = np.concatenate(L), np.concatenate(P)
        assert lg.shape == (n, 1000) and pen.shape[0] == n
        z = lg.astype(np.float64)
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        srt = np.sort(p, 1)
        pred = p.argmax(1)
        conf, corr = srt[:, -1], (pred == labels)
        report[key] = dict(n=int(n), top1=float(corr.mean()),
                           conf_agree=float((np.abs(conf - ref[f"{key}__conf"]) <= 1e-3).mean()),
                           correct_agree=float((corr == (ref[f"{key}__correct"] > 0)).mean()))
        np.savez_compressed(od / f"{key}.npz", confidence=conf.astype(np.float32),
                            margin=(srt[:, -1] - srt[:, -2]).astype(np.float32),
                            entropy=(-(p * np.log(p + 1e-30)).sum(1)).astype(np.float32),
                            correct=corr.astype(np.float32), predicted=pred.astype(np.int32),
                            labels=labels.astype(np.int32))
        np.save(od / f"{key}__penultimate.npy", pen.astype(np.float32))
        np.save(od / f"{key}__logits.npy", lg.astype(np.float32))
    json.dump(report, open(od / "integrity.json", "w"), indent=1)   # written last: marks the domain as complete
    return report


if __name__ == "__main__":
    group = sys.argv[1]
    assert torch.cuda.is_available()
    models, transforms = load_models()
    keep = set(int(v) for v in np.load(next(NAT.glob("*_s1__full.npz")))["val_id"])
    t0 = time.time()
    for domain, blobs in domains_of(TAR / f"{group}.tar", keep):
        if (OUT / domain / "integrity.json").exists():
            print(domain, "already done", flush=True)
            continue
        rep = run_domain(models, transforms, domain, blobs)
        worst = min(min(r["conf_agree"], r["correct_agree"]) for r in rep.values())
        print(f"{domain} n={len(blobs)} {time.time() - t0:.0f}s worst agreement {worst:.4f}", flush=True)
    print("done", group, flush=True)
