"""Study M on the tabular task: the other model is the partner.

Usage: python code/run_T2.py data/acs_income
Writes ext/results/T_partner.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = sys.argv[:2]
import run_T as T
from blindspot import balanced_groups, cell_counts, debiased_G

OUT = T.ROOT / "ext/results"
Xs, ys = T.load("ca")
perm = np.random.default_rng(T.SEED).permutation(len(ys))
tr, fit, rate, ev = np.split(perm, (np.array([0.5, 0.65, 0.85]) * len(ys)).astype(int))
models = T.make_models()
for m in models.values():
    m.fit(Xs[tr], ys[tr])
states = sorted(p.stem for p in T.DATA.glob("*.npz") if p.stem != "ca")
rows = []


def stats(name, X, y):
    other = [k for k in models if k != name][0]
    p1 = models[name].predict_proba(X)[:, 1]
    pred = (p1 >= 0.5).astype(int)
    po = models[other].predict_proba(X)[:, 1]
    return np.maximum(p1, 1 - p1), (pred == y).astype(float), np.where(pred == 1, po, 1 - po)


for name in models:
    conf, correct, pp = stats(name, Xs, ys)
    assign = balanced_groups(pp[fit], conf[fit], T.J, T.M, T.K)
    b, g, _ = assign(pp[rate], conf[rate])
    nr, kr = cell_counts(b, g, correct[rate], T.J, T.K)
    b2, g2, _ = assign(pp[ev], conf[ev])
    ne, _ = cell_counts(b2, g2, correct[ev], T.J, T.K)
    theta, p, mu = T.group_stats(nr, kr)
    GL = float(ne.sum(1) / ne.sum() @ debiased_G(nr, kr, np.where(ne.sum(1, keepdims=True) > 0, ne, 1.0)))
    for st in states:
        Xt, yt = T.load(st)
        cf, cr, pt = stats(name, Xt, yt)
        bt, gt, _ = assign(pt, cf)
        nt, _ = cell_counts(bt, gt, cr, T.J, T.K)
        rows.append(dict(model=name, target=st, GL_debiased=GL,
                         I_20=cr.mean() - float(nt.sum(1) / nt.sum() @ mu),
                         I_R=cr.mean() - float((nt / nt.sum() * theta).sum())))
    print(name, flush=True)
pd.DataFrame(rows).to_csv(OUT / "T_partner.csv", index=False)
print("done")
