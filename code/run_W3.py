"""Study W3 (protocol amendment 9): label accounting for the witness bound.

Parts (python code/run_W3.py <part> [n_workers]):
  grid        ImageNet validation set: number of bins crossed with the number of labelled rows
              (the subsamples of run_W.py `size`; 25,000 labelled rows for fitting).
  budget      ImageNet validation set: a total number of labels split equally between fitting
              and labelled rows, everything fitted again for every draw.
  plan        the planning formula with moments from the fitting half only (ImageNet-Sketch,
              ImageNetV2, income task), next to the values of Study W2.
  levels      the 14 pairs of the confirmation at levels 0.05/14, 0.05/28 and 0.05/56.
  nolabel     fitting without labels (code/witness_nolabel.py): ImageNet validation set by
              number of labelled rows; ImageNet-Sketch, ImageNetV2 and income task, first
              split direction.
  nolabel_inc fitting without labels on the 75 ImageNet-C domains (confirmation of amendment 9).
Writes ext/results/W3_grid.csv, W3_budget.csv, W3_plan.csv, W3_levels.csv, W3_nolabel.csv,
W3_nolabel_inc.csv.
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
from run_W import E3, INC, J, RHO, balanced_halves, one_arm, random_halves, target_arrays, val_data
from witness import bin_means, certificate, fit_nuisance, lam_rule
from witness_nolabel import bound, fit_unlabelled
from witness_size import population_terms, predicted

OUT = ROOT / "ext/results"
SIZES = (500, 1000, 2500, 5000, 10000)


def val_arrays(i):
    D, y = val_data()
    d = D[ALL[i]]
    h = (D[ALL[(i + 1) % len(ALL)]]["predicted_class"] == d["predicted_class"]).astype(float)
    return d["confidence"], d["correct"].astype(float), h, y


def oriented(conf, c, h, fit, Jb=J):
    b = to_bins(conf, quantile_edges(conf[fit], Jb))
    res = c[fit] - bin_means(b[fit], c[fit], Jb)[b[fit]]
    return b, (1 - h if np.dot(res, h[fit]) < 0 else h)


def confirm_pairs():
    """The 14 pairs of amendment 7: (population, model, confidence, correctness, agreement with the partner)."""
    for pop in ("imagenet_sketch", "imagenetv2"):
        for i, m in enumerate(PRIMARY):
            conf, c, pred = target_arrays(E3 / pop, m)
            yield pop, m, conf, c, (target_arrays(E3 / pop, PRIMARY[(i + 1) % len(PRIMARY)])[2] == pred).astype(float)
    out = income_ca()                 # stored outputs of the two models (code/frozen_outputs.py)
    for name, other in (("logistic", "boosting"), ("boosting", "logistic")):
        yield "income", name, out[name][0], out[name][1], (out[other][2] == out[name][2]).astype(float)


# ------------------------------------------------------------------ bins x labelled rows
def grid_unit(i):
    conf, c, h, y = val_arrays(i)
    fit, ev = balanced_halves(y)[0]
    rng = np.random.default_rng(20270110 + i)                       # the subsamples of run_W.py `size`
    subs = {n: [rng.choice(ev, size=n, replace=False) for _ in range(20)] for n in SIZES}
    rows = []
    for Jb in (20, 50, 100, 200, 500):
        for n in SIZES[1:]:
            for rep, sub in enumerate(subs[n]):
                r = one_arm(conf, c, h, fit, sub, 0.05 / 18, Jb=Jb, rhos=(RHO,), with_cp=False)
                rows.append(dict(model=ALL[i], bins=Jb, n=n, rep=rep, plain=r[f"plain_{RHO}"], adaptive=r[f"adaptive_{RHO}"]))
    return rows


# ------------------------------------------------------------------ total number of labels, split equally
def budget_unit(i):
    conf, c, h, y = val_arrays(i)
    a, e = balanced_halves(y)[0]
    g_ev, g_fit = np.random.default_rng(20270110 + i), np.random.default_rng(20271110 + i)
    rows = []
    for n in (250, 500, 1000, 1250, 2500, 5000, 10000, 25000):
        for rep in range(20 if n < len(e) else 1):
            f = g_fit.choice(a, n, replace=False) if n < len(a) else a
            v = g_ev.choice(e, n, replace=False) if n < len(e) else e
            r = one_arm(conf, c, h, f, v, 0.05 / 18, rhos=(RHO,), with_cp=False)
            rows.append(dict(model=ALL[i], n_fit=n, n_labelled=n, n_total=2 * n, rep=rep, plain=r[f"plain_{RHO}"], adaptive=r[f"adaptive_{RHO}"]))
    return rows


# ------------------------------------------------------------------ fitting without labels
def nolabel_val_unit(i):
    conf, c, h, _ = val_arrays(i)
    fit, ev = random_halves(len(c))[0]
    rng = np.random.default_rng(7871 + i)
    alpha = 0.05 / 18
    rows = []
    for n in SIZES + (len(ev),):
        fz = fit_unlabelled(conf[fit], h[fit], n, alpha, J)
        for rep in range(1 if n == len(ev) else 20):
            v = ev if n == len(ev) else rng.choice(ev, n, replace=False)
            r = bound(fz, conf[v], c[v], h[v], alpha, RHO, J)
            rows.append(dict(population="imagenet_val", model=ALL[i], n_unlabelled=len(fit), n_labelled=n, rep=rep, **r))
    return rows


def nolabel_inc_unit(dom):
    alpha = 0.05 / (6 * 75)
    rows = []
    for i, m in enumerate(PRIMARY):
        conf, c, pred = target_arrays(INC / dom, m)
        h = (target_arrays(INC / dom, PRIMARY[(i + 1) % len(PRIMARY)])[2] == pred).astype(float)
        noise = np.random.default_rng(20270108 + i).integers(0, 2, len(c)).astype(float)
        for probe, score in (("fixed", h), ("noise", noise)):
            arms = []
            for fit, ev in random_halves(len(c)):
                fz = fit_unlabelled(conf[fit], score[fit], len(ev), alpha, J)
                arms.append(bound(fz, conf[ev], c[ev], score[ev], alpha, RHO, J))
            rows.append(dict(population=dom, model=m, probe=probe, n_labelled=len(ev), acc=c.mean(), mean_conf=conf.mean(),
                             plain=min(a["plain"] for a in arms), adaptive=min(a["adaptive"] for a in arms),
                             plain_first=arms[0]["plain"], adaptive_first=arms[0]["adaptive"]))
    return rows


if __name__ == "__main__":
    part = sys.argv[1]
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if part in ("grid", "budget"):
        with Pool(nw) as pool:
            rows = [r for u in pool.map(grid_unit if part == "grid" else budget_unit, range(len(ALL))) for r in u]
        pd.DataFrame(rows).to_csv(OUT / f"W3_{part}.csv", index=False)
    elif part in ("plan", "levels"):
        alpha = 0.05 / 14
        W2 = pd.read_csv(OUT / "W2_confirm.csv")
        rows = []
        for pop, m, conf, c, h in confirm_pairs():
            arms = random_halves(len(c))
            if part == "plan":
                fit, ev = arms[0]
                b, hh = oriented(conf, c, h, fit)
                d, _, m2 = fit_nuisance(b[fit], c[fit], hh[fit], J)
                pilot = population_terms(b[fit], c[fit], hh[fit], d, J)
                for n, blk in W2[(W2.population == pop) & (W2.model == m)].groupby("n"):
                    rows.append(dict(population=pop, model=m, n=n, full=int(blk.full.iloc[0]), observed=blk.L.median(), whole_half=blk.predicted.iloc[0],
                                     fit_only=predicted(pilot, n, alpha, lam_rule(n, alpha, m2))))
            else:
                for div in (1, 2, 4):
                    for k, (f, v) in enumerate(arms):
                        b, hh = oriented(conf, c, h, f)
                        r = certificate(b[f], c[f], hh[f], b[v], c[v], hh[v], J, alpha / div, RHO)
                        rows.append(dict(population=pop, model=m, divisor=div, arm=k, plain=r["plain"], adaptive=r["adaptive"]))
        pd.DataFrame(rows).to_csv(OUT / f"W3_{part}.csv", index=False)
    elif part == "nolabel":
        with Pool(nw) as pool:
            rows = [r for u in pool.map(nolabel_val_unit, range(len(ALL))) for r in u]
        for pop, m, conf, c, h in confirm_pairs():
            fit, ev = random_halves(len(c))[0]
            fz = fit_unlabelled(conf[fit], h[fit], len(ev), 0.05 / 14, J)
            rows.append(dict(population=pop, model=m, n_unlabelled=len(fit), n_labelled=len(ev), rep=0,
                             **bound(fz, conf[ev], c[ev], h[ev], 0.05 / 14, RHO, J)))
        pd.DataFrame(rows).to_csv(OUT / "W3_nolabel.csv", index=False)
    elif part == "nolabel_inc":
        doms = sorted(p.name for p in INC.iterdir() if p.is_dir())
        with Pool(nw) as pool:
            rows = [r for u in pool.map(nolabel_inc_unit, doms) for r in u]
        pd.DataFrame(rows).to_csv(OUT / "W3_nolabel_inc.csv", index=False)
    print("done", part)
