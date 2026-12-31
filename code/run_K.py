"""Study K: known-answer check on real inputs.

Labels are drawn from a teacher checkpoint, so the probability that a student
is correct on each image is known. The pipeline sees only the drawn labels.

Usage: python code/run_K.py [n_workers]
Writes ext/results/K_truth.csv (one row per student and teacher) and
K_draws.csv (one row per student, teacher, draw and grouping).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import RHO_GRID, grouping_variance, halves, pooled_curve, quantile_edges, roles, to_bins
from pipeline import (PRIMARY, ROOT, accuracy_lcb, balanced_groups, cell_counts, estimates,
                      fit_temperature, load_logits, load_scalars, readout_features,
                      readout_score, tables)

OUT = ROOT / "ext/results"
TEACHERS = ["maxvit_tiny", "deit_small_p16"]
DRAWS = 20
J, K = 20, 8


def within_var(eta, conf, nb):
    b = to_bins(conf, quantile_edges(conf, nb))
    n = np.bincount(b, minlength=nb)
    s1 = np.bincount(b, weights=eta, minlength=nb)
    s2 = np.bincount(b, weights=eta ** 2, minlength=nb)
    keep = n > 0
    var = s2[keep] / n[keep] - (s1[keep] / n[keep]) ** 2
    return float((n[keep] / n.sum()) @ var)


def true_table(eta, b, g):
    n, s = cell_counts(b, g, eta, J, K)
    t = np.where(n > 0, s / np.maximum(n, 1), 0.0)
    return [t[i] for i in range(J)], [np.where(n[i].sum() > 0, n[i], 1.0) for i in range(J)], n.sum(1)


def unit(args):
    student, teacher = args
    sc = load_scalars(student)
    conf = sc["confidence"].astype(float)
    pred = sc["predicted_class"].astype(int)
    gt = load_scalars(teacher)["ground_truth"].astype(int)
    lt = load_logits(teacher)
    Tt = fit_temperature(lt, gt, np.arange(lt.shape[0]))
    eta = np.empty(lt.shape[0])
    for a in range(0, lt.shape[0], 5000):
        z = np.asarray(lt[a:a + 5000], np.float64) / Tt
        lp = z - logsumexp(z, axis=1, keepdims=True)
        eta[a:a + 5000] = np.exp(lp[np.arange(len(z)), pred[a:a + 5000]])
    truth = dict(student=student, teacher=teacher, T_teacher=Tt, acc_world=float(eta.mean()),
                 GL_exact=within_var(eta, conf, 1000), GL_100=within_var(eta, conf, 100),
                 GL_20=within_var(eta, conf, 20))
    # oracle pooled curve on 100 bins: every image is its own group
    b100 = to_bins(conf, quantile_edges(conf, 100))
    Tb = [eta[b100 == j] for j in range(100)]
    Pk = [np.ones(len(t)) for t in Tb]
    Pb = np.array([len(t) for t in Tb], float)
    for rho in RHO_GRID:
        truth[f"oracle_down_{rho}"] = pooled_curve(Tb, Pk, Pb, rho, -1)
    fit, rate, ev = roles(0)
    ha, hb = halves(0)
    Xf, _, _ = readout_features(student, "raw", fit, "f0")
    Xh, _, _ = readout_features(student, "raw", ha, "h0")
    pop = np.r_[rate, ev]
    rows = []
    for seed in range(DRAWS):
        rng = np.random.default_rng([20261229, PRIMARY.index(student), TEACHERS.index(teacher), seed])
        c = (rng.random(len(eta)) < eta).astype(float)
        sf = readout_score(Xf, c, fit)
        sh = readout_score(Xh, c, ha)
        for m in (5, 1):
            tb = tables(conf, sf, c, fit, rate, ev, J, m, K)
            est = estimates(tb)
            assign = balanced_groups(sf[fit], conf[fit], J, m, K)
            bp, gp, _ = assign(sf[pop], conf[pop])
            Tt_, Pk_, Pb_ = true_table(eta[pop], bp, gp)
            GLtrue, _ = grouping_variance(Tt_, Pk_, Pb_)
            r = dict(student=student, teacher=teacher, seed=seed, m=m, GL_true=GLtrue,
                     GL_plugin=est["GL_plugin"], GL_debiased=est["GL_debiased"])
            for rho in RHO_GRID:
                r[f"true_down_{rho}"] = pooled_curve(Tt_, Pk_, Pb_, rho, -1)
                r[f"plug_down_{rho}"] = est[f"down_{rho}"]
            # certificate arm 0 and the truth of its own partition
            assign_h = balanced_groups(sh[ha], conf[ha], J, m, K)
            bh, gh, _ = assign_h(sh[hb], conf[hb])
            n, k = cell_counts(bh, gh, c[hb], J, K)
            Th, Pkh, Pbh = true_table(eta[hb], bh, gh)
            for rho in (0.1, 1.0):
                r[f"lcb_down_{rho}"] = accuracy_lcb(n, k, rho, -1)
                r[f"cert_true_down_{rho}"] = pooled_curve(Th, Pkh, Pbh, rho, -1)
            rows.append(r)
    print(student, teacher, flush=True)
    return truth, rows


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, t) for t in TEACHERS for s in PRIMARY]
    TR, DR = [], []
    with Pool(nw) as pool:
        for tr, rows in pool.imap_unordered(unit, jobs):
            TR.append(tr)
            DR += rows
    pd.DataFrame(TR).sort_values(["teacher", "student"]).to_csv(OUT / "K_truth.csv", index=False)
    pd.DataFrame(DR).sort_values(["teacher", "student", "seed", "m"]).to_csv(OUT / "K_draws.csv", index=False)
    print("done")
