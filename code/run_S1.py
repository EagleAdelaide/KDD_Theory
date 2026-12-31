"""Study S1: control in which correctness probability equals the score, so there
is no heterogeneity inside a score level and the exact blind spot is zero.

Usage: python code/run_S1.py
Writes ext/results/S1_control.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import ROOT, certificate, estimates, tables

OUT = ROOT / "ext/results"
J, K, REPS = 20, 8, 200
rows = []
for rep in range(REPS):
    rng = np.random.default_rng([20261229, rep])
    s = rng.uniform(0.05, 0.95, 50000)
    c = (rng.random(50000) < s).astype(float)
    fit, rate, ev = np.arange(20000), np.arange(20000, 40000), np.arange(40000, 50000)
    s2 = rng.uniform(0.05, 0.95, 50000)
    c2 = (rng.random(50000) < s2).astype(float)
    a, b = np.arange(25000), np.arange(25000, 50000)
    for m in (1, 5):
        e = estimates(tables(s, s, c, fit, rate, ev, J, m, K))
        cert, _ = certificate(s2, s2, c2, a, b, J, m, K, rhos=[1.0])
        rows.append(dict(rep=rep, m=m, GL_population=(0.9 / (J * m)) ** 2 * (1 - 1 / K ** 2) / 12,
                         GL_plugin=e["GL_plugin"], GL_debiased=e["GL_debiased"],
                         plug_down_1=e["down_1.0"], lcb_down_1=cert["lcb_down_1.0"]))
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(OUT / "S1_control.csv", index=False)
print("done")
