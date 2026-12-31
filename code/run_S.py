"""Study S2 and S3: source-side estimates and the held-out stress test on real labels.

Usage: python code/run_S.py [n_workers]
Writes ext/results/S_folds.csv, S_cert.csv, S_stress.csv (one row per unit).
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import halves, roles
from pipeline import (ALL, ROOT, certificate, estimates, load_scalars, readout_features,
                      readout_score, stress, tables)

MAIN = (20, 5, 8)
SENS = [(20, 1, 8), (20, 2, 8), (20, 10, 8), (20, 5, 2), (20, 5, 4), (10, 5, 8), (40, 5, 8)]
OUT = ROOT / "ext/results"


def unit(args):
    model, state = args
    t0 = time.time()
    sc = load_scalars(model)
    correct = sc["correct"].astype(float)
    rows_f, rows_c, rows_s = [], [], []
    for f in range(5):
        fit, rate, ev = roles(f)
        X, conf, T = readout_features(model, state, fit, f"f{f}")
        score = readout_score(X, correct, fit)
        for (J, m, K) in [MAIN] + SENS:
            tb = tables(conf, score, correct, fit, rate, ev, J, m, K)
            r = dict(model=model, state=state, fold=f, J=J, m=m, K=K, T=T,
                     acc=float(correct[ev].mean()), min_rate=float(tb["nr"].min()),
                     min_eval=float(tb["ne"].min()))
            r.update(estimates(tb))
            rows_f.append(r)
            if (J, m, K) in (MAIN, (20, 1, 8)) and state == "raw":
                s = dict(model=model, state=state, fold=f, J=J, m=m, K=K)
                s.update(stress(tb, conf[ev], correct[ev], conf[rate], correct[rate]))
                rows_s.append(s)
    for arm in range(2):
        a, b = halves(arm)
        X, conf, T = readout_features(model, state, a, f"h{arm}")
        score = readout_score(X, correct, a)
        for (J, m, K) in [MAIN] + SENS:
            c, _ = certificate(conf, score, correct, a, b, J, m, K)
            r = dict(model=model, state=state, arm=arm, J=J, m=m, K=K, T=T)
            r.update(c)
            rows_c.append(r)
    print(model, state, round(time.time() - t0, 1), "s", flush=True)
    return rows_f, rows_c, rows_s


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s) for m in ALL for s in ("raw", "ts")]
    F, C, S = [], [], []
    with Pool(nw) as pool:
        for rf, rc, rs in pool.imap_unordered(unit, jobs):
            F += rf
            C += rc
            S += rs
            key = ["model", "state"]
            pd.DataFrame(F).sort_values(key + ["fold", "J", "m", "K"]).to_csv(OUT / "S_folds.csv", index=False)
            pd.DataFrame(C).sort_values(key + ["arm", "J", "m", "K"]).to_csv(OUT / "S_cert.csv", index=False)
            if S:
                pd.DataFrame(S).sort_values(key + ["fold", "m"]).to_csv(OUT / "S_stress.csv", index=False)
    print("done")
