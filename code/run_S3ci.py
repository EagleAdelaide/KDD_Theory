"""Study S3 with intervals: the optimal downward weights are frozen, then applied
to held-out labels; 1,000 bootstrap resamples of the evaluation images.

Usage: python code/run_S3ci.py [n_workers]
Writes ext/results/S3_ci.csv (one row per checkpoint, fold and budget).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import pooled_curve, roles
from pipeline import ALL, ROOT, load_scalars, plug_in, readout_features, readout_score, tables

OUT = ROOT / "ext/results"
RHOS = (0.03, 0.1, 0.3, 1.0)
J, M, K, NB = 20, 5, 8, 1000


def unit(model):
    sc = load_scalars(model)
    correct = sc["correct"].astype(float)
    rows = []
    for f in range(5):
        fit, rate, ev = roles(f)
        X, conf, _ = readout_features(model, "raw", fit, f"f{f}")
        score = readout_score(X, correct, fit)
        tb = tables(conf, score, correct, fit, rate, ev, J, M, K)
        T, Pk, Pb = plug_in(tb)
        c = correct[ev]
        rng = np.random.default_rng([20261229, ALL.index(model), f])
        idx = rng.integers(0, len(c), size=(NB, len(c)))
        for rho in RHOS:
            val, W = pooled_curve(T, Pk, Pb, rho, -1, return_weights=True)
            w = np.array(W)[tb["be"], tb["ge"]]
            w = w / w.mean()
            real = float(np.average(c, weights=w) - c.mean())
            wb, cb = w[idx], c[idx]
            boot = (wb * cb).sum(1) / wb.sum(1) - cb.mean(1)
            rows.append(dict(model=model, fold=f, rho=rho, predicted=-val, realised=real,
                             lo=float(np.quantile(boot, 0.025)), hi=float(np.quantile(boot, 0.975)),
                             chi2_eval=float(np.mean((w - 1) ** 2))))
    print(model, flush=True)
    return rows


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    with Pool(nw) as pool:
        rows = sum(pool.map(unit, ALL), [])
    pd.DataFrame(rows).to_csv(OUT / "S3_ci.csv", index=False)
    print("done")
