"""Study T: a tabular income task, source California, targets the other states.

Usage: python code/run_T.py data/acs_income
Writes ext/results/T_source.csv, T_targets.csv, T_readouts.csv, T_bins.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import (RHO_GRID, accuracy_lcb, atc_threshold, balanced_groups, cell_counts,
                       debiased_G, ks_distance, level_profile, pooled_curve, quantile_edges,
                       to_bins)
from pipeline import ROOT

OUT = ROOT / "ext/results"
DATA = Path(sys.argv[1])
FEATURES = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"]
IX = {f: i for i, f in enumerate(FEATURES)}
SEED, J, M, K = 20270214, 20, 5, 8
rng = np.random.default_rng(20261229)


def load(st):
    d = np.load(DATA / f"{st}.npz")
    return d["X"], d["y"].astype(int)


def make_models():
    cat = [IX[c] for c in ("COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "SEX", "RAC1P")]
    num = [IX["AGEP"], IX["WKHP"]]
    lr = make_pipeline(
        ColumnTransformer([("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), cat),
                           ("n", StandardScaler(), num)]),
        LogisticRegression(C=1.0, max_iter=2000))
    hgb = HistGradientBoostingClassifier(
        max_iter=200, random_state=SEED,
        categorical_features=[IX[c] for c in ("COW", "MAR", "RELP", "SEX", "RAC1P")])
    return {"logistic": lr, "boosting": hgb}


def attributes(X):
    age = np.digitize(X[:, IX["AGEP"]], [30, 45, 60])
    sch = np.digitize(X[:, IX["SCHL"]], [18, 21])
    cow = np.digitize(X[:, IX["COW"]], [3, 6])
    return {"sex": (X[:, IX["SEX"]] == 2).astype(int), "age": age, "education": sch, "worker": cow}


def group_stats(n, k):
    """Source cell rates, shares and bin rates from counts."""
    theta = np.where(n > 0, k / np.maximum(n, 1), (k.sum(1) / np.maximum(n.sum(1), 1))[:, None])
    p = n / np.maximum(n.sum(1, keepdims=True), 1)
    mu = k.sum(1) / np.maximum(n.sum(1), 1)
    return theta, p, mu


def main():
    Xs, ys = load("ca")
    perm = np.random.default_rng(SEED).permutation(len(ys))
    cut = (np.array([0.5, 0.65, 0.85]) * len(ys)).astype(int)
    tr, fit, rate, ev = np.split(perm, cut)
    states = sorted(p.stem for p in DATA.glob("*.npz") if p.stem != "ca")
    src_rows, tgt_rows, ro_rows, bin_rows = [], [], [], []
    for name, model in make_models().items():
        model.fit(Xs[tr], ys[tr])

        def outputs(X, y):
            p1 = model.predict_proba(X)[:, 1]
            return np.maximum(p1, 1 - p1), ((p1 >= 0.5).astype(int) == y).astype(float), p1
        conf, correct, p1 = outputs(Xs, ys)
        ref = np.r_[rate, ev]                               # labelled source reference, unseen in training
        accP, confP = correct[ref].mean(), conf[ref].mean()
        tau = atc_threshold(conf[ref], correct[ref])
        e100 = quantile_edges(conf[ref], 100)
        b100 = to_bins(conf[ref], e100)
        mu100 = np.bincount(b100, weights=correct[ref], minlength=100) / np.maximum(np.bincount(b100, minlength=100), 1)
        # learned readout: correctness from features, confidence and probability (fitting set only)
        ro = HistGradientBoostingClassifier(max_iter=100, random_state=SEED)
        ro.fit(np.column_stack([Xs[fit], conf[fit], p1[fit]]), correct[fit].astype(int))
        score_s = ro.predict_proba(np.column_stack([Xs, conf, p1]))[:, 1]
        learned = balanced_groups(score_s[fit], conf[fit], J, M, K)
        e20 = quantile_edges(conf[fit], J)
        att_s = attributes(Xs)

        def cells(readout, X, cf, p_1, sc_, idx=None):
            idx = np.arange(len(cf)) if idx is None else idx
            if readout == "learned":
                b, g, _ = learned(sc_[idx], cf[idx])
                return b, g, K
            a = attributes(X[idx])[readout]
            return to_bins(cf[idx], e20), a, int(att_s[readout].max()) + 1
        readouts = ["learned", "sex", "age", "education", "worker"]
        source = {}
        for r in readouts:
            b, g, kk = cells(r, Xs, conf, p1, score_s, rate)
            nr, kr = cell_counts(b, g, correct[rate], J, kk)
            b2, g2, _ = cells(r, Xs, conf, p1, score_s, ev)
            ne, ke = cell_counts(b2, g2, correct[ev], J, kk)
            theta, p, mu = group_stats(nr, kr)
            gdeb = debiased_G(nr, kr, np.where(ne.sum(1, keepdims=True) > 0, ne, 1.0))
            w = ne.sum(1) / ne.sum()
            row = dict(model=name, readout=r, groups=kk, acc_source=accP, n_train=len(tr),
                       GL_debiased=float(w @ gdeb),
                       refinement=float(np.mean(mu100[b100] * (1 - mu100[b100]))))
            nall, kall = nr + ne, kr + ke                   # counts that did not choose the cells
            for rho in RHO_GRID:
                row[f"lcb_down_{rho}"] = accuracy_lcb(nall, kall, rho, -1)
                row[f"plug_down_{rho}"] = pooled_curve([theta[i] for i in range(J)],
                                                       [np.where(ne[i].sum() > 0, ne[i], 1.0) for i in range(J)],
                                                       ne.sum(1), rho, -1)
            src_rows.append(row)
            source[r] = (theta, p, mu, kk)
        for st in states:
            Xt, yt = load(st)
            cf, cr, pt = outputs(Xt, yt)
            n = len(yt)
            tb = to_bins(cf, e100)
            transfer = mu100[tb].mean()
            code = tb * 2 + cr.astype(int)
            draw = rng.multinomial(n, np.bincount(code, minlength=200) / n, size=1000)
            Ib = draw @ (np.tile([0.0, 1.0], 100) - np.repeat(mu100, 2)) / n
            tgt_rows.append(dict(model=name, target=st, n=n, acc_source=accP, acc_target=cr.mean(),
                                 ks=ks_distance(conf[ref], cf), AC=cf.mean(),
                                 DoC=accP - (confP - cf.mean()), ATC=float(np.mean(cf >= tau)),
                                 TRANSFER_100=transfer, D=cr.mean() - accP, V=transfer - accP,
                                 I_100=cr.mean() - transfer, I_lo=np.quantile(Ib, 0.025),
                                 I_hi=np.quantile(Ib, 0.975),
                                 rho_min=(cr.mean() - transfer) ** 2 / np.mean(mu100[tb] * (1 - mu100[tb]))))
            st_score = ro.predict_proba(np.column_stack([Xt, cf, pt]))[:, 1]
            for r in readouts:
                theta, p, mu, kk = source[r]
                b, g, _ = cells(r, Xt, cf, pt, st_score)
                nt, _ = cell_counts(b, g, cr, J, kk)
                qb = nt.sum(1) / nt.sum()
                q = nt / np.maximum(nt.sum(1, keepdims=True), 1)
                t20 = float(qb @ mu)
                tR = float((nt / nt.sum() * theta).sum())
                rho_b = np.zeros(J)
                ok_all, n_checked = 0, 0
                for i in range(J):
                    if nt[i].sum() == 0 or np.any((p[i] == 0) & (q[i] > 0)):
                        continue
                    rho_b[i] = (p[i][p[i] > 0] * (q[i][p[i] > 0] / p[i][p[i] > 0] - 1) ** 2).sum()
                    comp = (q[i] - p[i]) @ theta[i]
                    bound = level_profile(np.sign(comp) * theta[i], p[i], rho_b[i])[0] if comp != 0 else 0.0
                    n_checked += 1
                    ok_all += abs(comp) <= bound + 1e-9
                    bin_rows.append(dict(model=name, target=st, readout=r, bin=i, comp=comp,
                                         bound=bound, rho=rho_b[i], q_bin=qb[i]))
                ro_rows.append(dict(model=name, target=st, readout=r, TRANSFER_20=t20, READOUT=tR,
                                    I_20=cr.mean() - t20, I_R=cr.mean() - tR,
                                    rho_obs=float(qb @ rho_b), bins_checked=n_checked, bins_within=ok_all))
        print(name, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src_rows).to_csv(OUT / "T_source.csv", index=False)
    pd.DataFrame(tgt_rows).to_csv(OUT / "T_targets.csv", index=False)
    pd.DataFrame(ro_rows).to_csv(OUT / "T_readouts.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(OUT / "T_bins.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
