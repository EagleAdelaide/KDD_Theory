"""Study M on the 75 ImageNet-C targets (protocol amendment 3).

The code path is that of run_M.py with the target list replaced by the domains
in cache_inc/ (written by extract_inc_features.py). A (domain, classifier) pair
enters only if the new confidences agree with those of the natural-shift study.

Usage: python code/run_M2.py [n_workers]
Writes ext/results/M2_integrity.csv and M2_targets.csv.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_M
from pipeline import PRIMARY, ROOT

INC = ROOT / "cache_inc"
OUT = ROOT / "ext/results"

if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    domains = sorted(d.name for d in INC.iterdir() if (d / "integrity.json").exists())
    rows = []
    for d in domains:
        rep = json.load(open(INC / d / "integrity.json"))
        for m in PRIMARY:
            r = rep[m]
            rows.append(dict(target=d, model=m, n=r["n"], top1=r["top1"], conf_agree=r["conf_agree"],
                             correct_agree=r["correct_agree"],
                             passed=bool(r["conf_agree"] >= 0.999 and r["correct_agree"] >= 0.999)))
    integ = pd.DataFrame(rows)
    integ.to_csv(OUT / "M2_integrity.csv", index=False)
    print(len(domains), "domains;", int(integ.passed.sum()), "of", len(integ), "pairs pass the integrity gate", flush=True)
    run_M.TARGETS, run_M.E3 = domains, INC          # inherited by the forked workers
    S, T = [], []
    with Pool(nw) as pool:
        for a, b in pool.map(run_M.unit, PRIMARY):
            S += a
            T += b
    # the source side must reproduce Study M exactly
    old = pd.read_csv(OUT / "M_source.csv").sort_values(["model", "stat", "fold"]).reset_index(drop=True)
    new = pd.DataFrame(S).sort_values(["model", "stat", "fold"]).reset_index(drop=True)
    assert np.allclose(old.GL_debiased, new.GL_debiased, atol=1e-10), "source side differs from Study M"
    T = pd.DataFrame(T).merge(integ[["target", "model", "passed"]], on=["target", "model"])
    partner = {m: PRIMARY[(PRIMARY.index(m) + 1) % len(PRIMARY)] for m in PRIMARY}
    ok = {(r.target, r.model): r.passed for r in integ.itertuples()}
    T["partner_passed"] = [ok[(t, partner[m])] for t, m in zip(T.target, T.model)]
    T.to_csv(OUT / "M2_targets.csv", index=False)
    print("done")
