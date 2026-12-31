"""Study S4: a stress test that keeps the 100-bin confidence histogram exactly
(protocol amendment 4), and a finite-sample bound on fine cells.

Weights are chosen per (fine bin, group). Accuracies come from the coarse cells
of the rate set; the shares of the groups inside every fine bin and the fine-bin
masses come from the unlabelled evaluation sample; there is one equality
constraint per fine bin. The weights are then applied to the evaluation labels.

Usage: python code/run_S4.py [n_workers]
Writes ext/results/S4_exact.csv and S4_cert.csv.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import (accuracy_lcb, balanced_groups, cell_counts, halves, ks_distance, pooled_curve,
                       quantile_edges, roles, to_bins)
from pipeline import ALL, ROOT, load_scalars, readout_features, readout_score, tables

OUT = ROOT / "ext/results"
J, M_, K = 20, 5, 8
RHOS = (0.1, 1.0)


def tv(a, b):
    return 0.5 * float(np.abs(a - b).sum())


def unit(model):
    sc = load_scalars(model)
    correct = sc["correct"].astype(float)
    rows, cert = [], []
    for f in range(5):
        fit, rate, ev = roles(f)
        X, conf, _ = readout_features(model, "raw", fit, f"f{f}")
        score = readout_score(X, correct, fit)
        tb = tables(conf, score, correct, fit, rate, ev, J, M_, K)
        nr, kr = tb["nr"], tb["kr"]
        binrate = kr.sum(1) / np.maximum(nr.sum(1), 1)
        t = np.where(nr > 0, kr / np.maximum(nr, 1), binrate[:, None])        # coarse cells, rate set
        fe, ge = tb["fe"], tb["ge"]
        nf, _ = cell_counts(fe, ge, correct[ev], J * M_, K)                   # evaluation shares; labels unused
        Pb = nf.sum(1)
        T = [t[j // M_] for j in range(J * M_)]
        Pk = [nf[j] if Pb[j] > 0 else np.ones(K) for j in range(J * M_)]
        c, s = correct[ev], conf[ev]
        e1000 = quantile_edges(conf[fit], 1000)
        b1000 = to_bins(s, e1000)
        for rho in RHOS:
            val, W = pooled_curve(T, Pk, Pb, rho, -1, return_weights=True)
            w = np.array(W)[fe, ge]
            w = w / w.mean()
            m0 = np.bincount(fe, minlength=J * M_) / len(fe)
            m1 = np.bincount(fe, weights=w, minlength=J * M_) / w.sum()
            h0 = np.bincount(b1000, minlength=1000) / len(s)
            h1 = np.bincount(b1000, weights=w, minlength=1000) / w.sum()
            # reference for the 1,000-bin histogram: the same weights permuted inside every fine bin
            # (fine-bin masses are kept, any systematic link to the confidence is destroyed)
            rng = np.random.default_rng(20270105 + f)
            order = np.argsort(fe, kind="stable")
            starts = np.r_[0, np.cumsum(np.bincount(fe, minlength=J * M_))]
            ref = []
            for _ in range(20):
                wp = w.copy()
                for j in range(J * M_):
                    ix = order[starts[j]:starts[j + 1]]
                    wp[ix] = w[rng.permutation(ix)]
                ref.append(tv(h0, np.bincount(b1000, weights=wp, minlength=1000) / wp.sum()))
            # bootstrap of the evaluation set with the weights fixed
            idx = rng.integers(0, len(c), (1000, len(c)))
            boot = (w[idx] * c[idx]).sum(1) / w[idx].sum(1) - c[idx].mean(1)
            rows.append(dict(model=model, fold=f, rho=rho, predicted=-val, tv1000_ref=float(np.mean(ref)),
                             lo=float(np.quantile(boot, 0.025)), hi=float(np.quantile(boot, 0.975)),
                             realised=float(np.average(c, weights=w) - c.mean()),
                             max_fine_dev=float(np.abs(m1 - m0).max()), tv100=tv(m0, m1), tv1000=tv(h0, h1),
                             ks=ks_distance(s, s, w), conf_move=float(np.average(s, weights=w) - s.mean()),
                             budget=float(np.mean((w - 1) ** 2))))
    for arm in range(2):
        a, b = halves(arm)
        X, conf, _ = readout_features(model, "raw", a, f"h{arm}")
        score = readout_score(X, correct, a)
        assign = balanced_groups(score[a], conf[a], J, M_, K)
        _, g, fine = assign(score[b], conf[b])
        for groups, gg in ((8, g), (2, g // 4)):
            n, k = cell_counts(fine, gg, correct[b], J * M_, groups)
            cert.append(dict(model=model, arm=arm, groups=groups, min_cell=float(n.min()),
                             **{f"lcb_down_{r}": accuracy_lcb(n, k, r, -1) for r in RHOS}))
    print(model, flush=True)
    return rows, cert


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    A, B = [], []
    with Pool(nw) as pool:
        for r, c in pool.map(unit, ALL):
            A += r
            B += c
    pd.DataFrame(A).to_csv(OUT / "S4_exact.csv", index=False)
    pd.DataFrame(B).to_csv(OUT / "S4_cert.csv", index=False)
    print("done")
