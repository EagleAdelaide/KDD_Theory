"""Upper bracket: refinement term E[mu(1-mu)] of the source reliability curve (100 bins).

Usage: python code/run_ref.py      Writes ext/results/S_refinement.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import quantile_edges, to_bins
from pipeline import ALL, ROOT, load_scalars

rows = []
for model in ALL:
    sc = load_scalars(model)
    conf, correct = sc["confidence"].astype(float), sc["correct"].astype(float)
    for J in (20, 100, 1000):
        b = to_bins(conf, quantile_edges(conf, J))
        n = np.bincount(b, minlength=J)
        mu = np.bincount(b, weights=correct, minlength=J) / np.maximum(n, 1)
        # mu(1-mu) estimated without bias inside a bin: k(n-k)/(n(n-1))
        k = mu * n
        ref = np.where(n > 1, k * (n - k) / (n * np.maximum(n - 1, 1)), 0.0)
        rows.append(dict(model=model, J=J, acc=correct.mean(), refinement=float(n / n.sum() @ ref)))
pd.DataFrame(rows).to_csv(ROOT / "ext/results/S_refinement.csv", index=False)
print(pd.DataFrame(rows).pivot(index="model", columns="J", values="refinement").round(4))
