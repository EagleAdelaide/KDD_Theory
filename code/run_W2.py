"""Study W2 (protocol amendment 8): how large the witness bound is for a given number of labelled rows.

Parts (python code/run_W2.py <part> [n_workers]):
  val      ImageNet validation set, 18 classifiers: the subsamples of run_W.py `size`
           (same seeds), with the sample quantities of the size proposition, the two
           deterministic sides and the planning formula (development data).
  confirm  ImageNet-Sketch, ImageNetV2 and the income task: the same on populations
           whose dependence on the number of rows had not been computed before the
           predictions of amendment 8 were fixed.
Writes ext/results/W2_val.csv and W2_confirm.csv (one row per subsample).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import quantile_edges, to_bins
from frozen_outputs import income_ca
from pipeline import ALL, PRIMARY, ROOT
from run_W import E3, J, RHO, balanced_halves, random_halves, target_arrays, val_data
from witness import bin_means, cov_lcb, fit_nuisance, lam_rule, log_product, scale, var_ucb
from witness_size import population_terms, predicted, rows_needed, sandwich, terms

OUT = ROOT / "ext/results"
SIZES = (500, 1000, 2500, 5000, 10000)
REPS = 20
BETA = 0.5
ONE_POINT = 0.01


def curves(tag, conf, c, h, fit, ev, alpha, rng):
    """Bound, its two deterministic sides and the planning formula for subsamples of the labelled half."""
    b = to_bins(conf, quantile_edges(conf[fit], J))
    res_fit = c[fit] - bin_means(b[fit], c[fit], J)[b[fit]]
    if np.dot(res_fit, h[fit]) < 0:
        h = 1 - h
    d, centre, m2 = fit_nuisance(b[fit], c[fit], h[fit], J)
    pop = population_terms(b[ev], c[ev], h[ev], d, J)
    need = rows_needed(pop, alpha, BETA, ONE_POINT / scale(RHO), J)
    rows = []
    for n in [s for s in SIZES if s < len(ev)] + [len(ev)]:
        for rep in range(1 if n == len(ev) else REPS):
            sub = ev if n == len(ev) else rng.choice(ev, size=n, replace=False)
            lam = lam_rule(n, alpha, m2)
            ell = log_product(b[sub], c[sub], h[sub], d, lam, J)
            L = cov_lcb(ell, n, alpha, lam)
            t = terms(b[sub], c[sub], h[sub], d, J)
            lo, up = sandwich(t, n, alpha, lam)
            L2 = max(0.0, cov_lcb(ell, n, 0.8 * alpha, lam))
            vbar = var_ucb(b[sub], h[sub], centre, 0.2 * alpha)
            rows.append(dict(**tag, n=n, full=int(n == len(ev)), rep=rep, lam=lam, L=L, lower=lo, upper=up,
                             predicted=predicted(pop, n, alpha, lam), plain=scale(RHO) * max(L, 0.0),
                             adaptive=scale(RHO, vbar) * L2, **t, **pop, rows_sufficient=need))
    return rows


def val_unit(i):
    D, y = val_data()
    m = ALL[i]
    d = D[m]
    c, conf = d["correct"].astype(float), d["confidence"]
    h = (D[ALL[(i + 1) % len(ALL)]]["predicted_class"] == d["predicted_class"]).astype(float)
    fit, ev = balanced_halves(y)[0]
    return curves(dict(population="imagenet_val", model=m), conf, c, h, fit, ev, 0.05 / 18,
                  np.random.default_rng(20270110 + i))


def image_rows(name, alpha, seed):
    rows = []
    for i, m in enumerate(PRIMARY):
        conf, c, pred = target_arrays(E3 / name, m)
        h = (target_arrays(E3 / name, PRIMARY[(i + 1) % len(PRIMARY)])[2] == pred).astype(float)
        fit, ev = random_halves(len(c))[0]
        rows += curves(dict(population=name, model=m), conf, c, h, fit, ev, alpha, np.random.default_rng(seed + i))
    return rows


def income_rows(alpha, seed):
    out = income_ca()                 # stored outputs of the two models (code/frozen_outputs.py)
    rows = []
    fit, ev = random_halves(len(out["logistic"][1]))[0]
    for i, (name, other) in enumerate((("logistic", "boosting"), ("boosting", "logistic"))):
        conf, c, pred = out[name]
        h = (out[other][2] == pred).astype(float)
        rows += curves(dict(population="income", model=name), conf, c, h, fit, ev, alpha, np.random.default_rng(seed + i))
    return rows


if __name__ == "__main__":
    part = sys.argv[1]
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if part == "val":
        with Pool(nw) as pool:
            rows = [r for u in pool.map(val_unit, range(len(ALL))) for r in u]
        pd.DataFrame(rows).to_csv(OUT / "W2_val.csv", index=False)
    elif part == "confirm":
        alpha = 0.05 / 14
        rows = image_rows("imagenet_sketch", alpha, 20270131) + image_rows("imagenetv2", alpha, 20270141)
        rows += income_rows(alpha, 20270151)
        pd.DataFrame(rows).to_csv(OUT / "W2_confirm.csv", index=False)
    print("done", part)
