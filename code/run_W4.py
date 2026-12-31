"""Study W4 (protocol amendment 10): the offset of the witness bound when fitting has no labels.

The offset is d = (r - q) / 2 for a guess r of the bin accuracy (q: bin mean of the auxiliary
score). Two guesses need no labels: the bin confidence (amendment 9) and q itself, which gives
d = 0. `combined` is the larger of the two bounds, each at half the level.

Parts (python code/run_W4.py <part> [n_workers]):
  inc      75 ImageNet-C domains, six classifiers, ten random splits (exploratory; the
           comparison of the two offsets was first made on these data by a reader).
  other    ImageNet validation set, ImageNet-Sketch, ImageNetV2, income task (exploratory).
  confirm  populations on which no witness bound had been computed: tumour detection
           (three populations, six classifiers) and the income models on 50 other states.
  pool     the 118 pairs of `confirm` as fixed pools (amendment 11): everything fitted on
           the unlabelled outputs of all rows, labels of a uniform random half.
  splits   tumour detection on the two hospitals with the procedure of `confirm`: 20 random
           splits, and each slide or patient left out in turn.
Writes ext/results/W4_inc.csv, W4_other.csv, W4_confirm.csv, W4_pool.csv, W4_splits.csv.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import halves, to_bins
from frozen_outputs import STATES, income_ca, income_state
from pipeline import ALL, PRIMARY, ROOT
from run_W import E3, INC, J, RHO, one_arm, random_halves, target_arrays, val_data
from witness_nolabel import bound, combined, fit_unlabelled, pool_bounds

OUT = ROOT / "ext/results"
CAM = ROOT / "cache_cam/outputs"
CAM_MODELS = ["resnet50_v1", "resnet50_v2", "densenet121", "efficientnet_b0", "convnext_tiny", "swin_t"]
CAM_POPULATIONS = {"source_heldout": 1, "hospital_1": 3, "hospital_2": 2}          # value of `split` in the stored outputs


def compare(conf, c, h, fit, ev, alpha):
    """Bounds on the labelled rows `ev` with everything fitted on `fit` without labels, for both offsets."""
    out = dict(n_labelled=len(ev))
    for o in ("confidence", "zero"):
        fz = fit_unlabelled(conf[fit], h[fit], len(ev), alpha, J, offset=o)
        r = bound(fz, conf[ev], c[ev], h[ev], alpha, RHO, J)
        out[f"{o}_plain"], out[f"{o}_adaptive"] = r["plain"], r["adaptive"]
        if o == "confidence":                                   # labelled estimates of loss(confidence) - loss(zero):
            for key, rows in (("loss_difference", ev), ("loss_difference_fit", fit)):       # on the labelled rows, and on the other half
                w = (c[rows] - h[rows]) / 2
                out[key] = float(np.mean((w - fz["d"][to_bins(conf[rows], fz["edges"])]) ** 2 - w ** 2))
    r = combined(conf, c, h, fit, ev, alpha, RHO, J)
    out["combined_plain"], out["combined_adaptive"] = r["plain"], r["adaptive"]
    return out


def inc_unit(dom):
    alpha = 0.05 / 450
    arrays = [target_arrays(INC / dom, m) for m in PRIMARY]
    rows = []
    for i, m in enumerate(PRIMARY):
        conf, c, pred = arrays[i]
        h = (arrays[(i + 1) % len(PRIMARY)][2] == pred).astype(float)
        for rep in range(10):
            f, e = halves(0, len(c), seed=20270311 + rep)           # rep 0 is the split of the earlier studies
            row = dict(population=dom, model=m, rep=rep, **compare(conf, c, h, f, e, alpha))
            back = compare(conf, c, h, e, f, alpha)
            for k in ("confidence", "zero", "combined"):
                for t in ("plain", "adaptive"):
                    row[f"{k}_{t}_both"] = min(row[f"{k}_{t}"], back[f"{k}_{t}"])
            lab = one_arm(conf, c, h, f, e, alpha, rhos=(RHO,), with_cp=False)             # 2,500 further labels for fitting
            eq = one_arm(conf, c, h, e[: len(e) // 2], e[len(e) // 2:], alpha, rhos=(RHO,), with_cp=False)   # the labelled rows split equally
            row.update(labelled_plain=lab[f"plain_{RHO}"], labelled_adaptive=lab[f"adaptive_{RHO}"],
                       equal_plain=eq[f"plain_{RHO}"], equal_adaptive=eq[f"adaptive_{RHO}"])
            rows.append(row)
    return rows


def other_rows():
    D, _ = val_data()
    for i, m in enumerate(ALL):
        h = (D[ALL[(i + 1) % len(ALL)]]["predicted_class"] == D[m]["predicted_class"]).astype(float)
        yield "imagenet_val", m, D[m]["confidence"], D[m]["correct"].astype(float), h, 0.05 / 18
    for pop in ("imagenet_sketch", "imagenetv2"):
        for i, m in enumerate(PRIMARY):
            conf, c, pred = target_arrays(E3 / pop, m)
            yield pop, m, conf, c, (target_arrays(E3 / pop, PRIMARY[(i + 1) % len(PRIMARY)])[2] == pred).astype(float), 0.05 / 14
    out = income_ca()
    for name, other in (("logistic", "boosting"), ("boosting", "logistic")):
        yield "income", name, out[name][0], out[name][1], (out[other][2] == out[name][2]).astype(float), 0.05 / 14


def cam_arrays(model):
    z = np.load(CAM / f"{model}.npz")
    lg = z["logits"].astype(np.float64)
    pred = lg.argmax(1)
    conf = 1.0 / (1.0 + np.exp(-np.abs(lg[:, 1] - lg[:, 0])))
    return conf, (pred == z["y"]).astype(float), pred, z["split"]


def confirm_rows():
    """(family, population, model, confidence, correctness, agreement with the partner, level)."""
    A = {m: cam_arrays(m) for m in CAM_MODELS}
    for pop, code in CAM_POPULATIONS.items():
        for i, m in enumerate(CAM_MODELS):
            conf, c, pred, split = A[m]
            sel = split == code
            h = (A[CAM_MODELS[(i + 1) % len(CAM_MODELS)]][2] == pred).astype(float)
            yield "tumour", pop, m, conf[sel], c[sel], h[sel], 0.05 / 18
    for st in STATES:
        out = income_state(st)
        for name, other in (("logistic", "boosting"), ("boosting", "logistic")):
            yield "income_states", st, name, out[name][0], out[name][1], (out[other][2] == out[name][2]).astype(float), 0.05 / 100


def confirm_unit(args):
    fam, pop, m, conf, c, h, alpha = args
    f, e = random_halves(len(c))[0]
    row = dict(family=fam, population=pop, model=m, acc=c.mean(), mean_conf=conf.mean(), agreement=h.mean(), **compare(conf, c, h, f, e, alpha))
    back = compare(conf, c, h, e, f, alpha)
    for k in ("confidence", "zero", "combined"):
        for t in ("plain", "adaptive"):
            row[f"{k}_{t}_both"] = min(row[f"{k}_{t}"], back[f"{k}_{t}"])
    noise = np.random.default_rng(20270312 + len(c)).integers(0, 2, len(c)).astype(float)
    row["combined_plain_noise"] = combined(conf, c, noise, f, e, alpha, RHO, J)["plain"]
    return row


def pool_unit(args):
    fam, pop, m, conf, c, h, alpha = args
    sample = random_halves(len(c))[0][1]                       # the labelled half of `confirm`
    r = pool_bounds(conf, c, h, sample, alpha, RHO, J)
    b = to_bins(conf, fit_unlabelled(conf, h, len(sample), alpha, J)["edges"])
    q = np.bincount(b, weights=h, minlength=J) / np.maximum(np.bincount(b, minlength=J), 1)
    theta = float(np.mean(c * (h - q[b])))                     # all labels: the target, for checking only
    noise = np.random.default_rng(20270312 + len(c)).integers(0, 2, len(c)).astype(float)
    return dict(family=fam, population=pop, model=m, n_pool=len(c), theta_pool=theta, **r,
                combined_exact_noise=pool_bounds(conf, c, noise, sample, alpha, RHO, J)["combined_exact"])


def splits_unit(i):
    """Hospital pairs of one classifier: 20 random splits; each slide and each patient removed from both halves."""
    A = {m: cam_arrays(m) for m in (CAM_MODELS[i], CAM_MODELS[(i + 1) % len(CAM_MODELS)])}
    conf, c, pred, split = A[CAM_MODELS[i]]
    h = (A[CAM_MODELS[(i + 1) % len(CAM_MODELS)]][2] == pred).astype(float)
    groups = np.load(CAM / "groups.npz")
    alpha = 0.05 / 18
    rows = []
    for pop in ("hospital_1", "hospital_2"):
        sel = split == CAM_POPULATIONS[pop]
        S, C, H = conf[sel], c[sel], h[sel]

        def add(f, e, kind, k):
            r = compare(S, C, H, f, e, alpha)
            rows.append(dict(population=pop, model=CAM_MODELS[i], kind=kind, rep=k, n_labelled=len(e),
                             confidence_plain=r["confidence_plain"], zero_plain=r["zero_plain"]))
        for rep in range(20):
            add(*halves(0, len(S), seed=20270311 + rep), "split", rep)
        f, e = halves(0, len(S))
        for kind in ("slide", "patient"):
            ids = groups[kind][sel]
            for k, key in enumerate(np.unique(ids)):
                add(f[ids[f] != key], e[ids[e] != key], kind, k)
    return rows


if __name__ == "__main__":
    part = sys.argv[1]
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if part == "inc":
        with Pool(nw) as pool:
            rows = [r for u in pool.map(inc_unit, sorted(p.name for p in INC.iterdir() if p.is_dir()), chunksize=1) for r in u]
    elif part == "other":
        rows = []
        for pop, m, conf, c, h, alpha in other_rows():
            f, e = random_halves(len(c))[0]
            rows.append(dict(population=pop, model=m, **compare(conf, c, h, f, e, alpha)))
    elif part == "confirm":
        with Pool(nw) as pool:
            rows = pool.map(confirm_unit, list(confirm_rows()), chunksize=1)
    elif part == "pool":
        with Pool(nw) as pool:
            rows = pool.map(pool_unit, list(confirm_rows()), chunksize=1)
    elif part == "splits":
        with Pool(nw) as pool:
            rows = [r for u in pool.map(splits_unit, range(len(CAM_MODELS))) for r in u]
    pd.DataFrame(rows).to_csv(OUT / f"W4_{part}.csv", index=False)
    print("done", part)
