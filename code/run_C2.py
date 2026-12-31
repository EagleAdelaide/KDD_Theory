"""Study C2 (protocol amendment 6): dependence between patches, resolution of
the confidence monitor and matched-resolution corrections on Camelyon17-WILDS.

Part A  slide-level and patient-level bootstrap of the within-score part
        (source slides and target slides resampled, reliability curve
        recomputed), leave-one-slide-out, jackknife t interval.
Part B  the within-score part with 20 to 1,000 confidence bins.
Part C  estimates of the target accuracy on matched splits: TRANSFER with 20
        and 100 bins, 100 bins with groups of an additional statistic, and
        curves without bins.

Usage: python code/run_C2.py [n_workers]
Reads cache_cam/outputs/ (logits, groups.npz and, if present, penultimate
features). With the logits only (as shipped in the package) every row that
does not need penultimate features is recomputed and the others are kept.
Writes ext/results/C2_dependence.csv, C2_pooled.csv, C2_bins.csv, C2_matched.csv.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import balanced_groups, cell_counts, quantile_edges, to_bins
from pipeline import ROOT, SEED
from run_C import CAM, TARGETS, load, logit, prob_of, roles_c, usable

OUT = ROOT / "ext/results"
B = 2000
BINS = (20, 50, 100, 200, 500, 1000)
JJ = 100
K = 4
NEED_FEATURES = ("T100+learned", "T100+both", "learned_mean", "both_mean")
ESTIMATORS = ("T20", "T100", "T100+learned", "T100+partner", "T100+both", "isotonic", "logistic",
              "logistic+partner", "learned_mean", "both_mean")


def groups():
    g = np.load(CAM / "groups.npz")
    return dict(slide=g["slide"], patient=g["patient"])


def draws(level, units):
    """Multiplicities of the resampled units; the same for every classifier."""
    rng = np.random.default_rng(20270106 + (0 if level == "slide" else 1))
    return {k: rng.multinomial(len(u), np.ones(len(u)) / len(u), size=B) for k, u in units.items()}


def weighted_edges(s_sorted, w_sorted, J):
    cw = np.cumsum(w_sorted)
    pos = np.searchsorted(cw, np.arange(1, J) / J * cw[-1], side="left")
    return s_sorted[np.minimum(pos, len(s_sorted) - 1)]


def split_parts(edges, s, c, ws, ts, tc, wt):
    """Within-score part and accuracy drop for weighted source and target patches."""
    J = len(edges) + 1
    b = to_bins(s, edges)
    den = np.bincount(b, weights=ws, minlength=J)
    num = np.bincount(b, weights=ws * c, minlength=J)
    acc_s = (ws * c).sum() / ws.sum()
    mu = np.where(den > 0, num / np.maximum(den, 1e-12), acc_s)
    acc_t = (wt * tc).sum() / wt.sum()
    return acc_t - (wt * mu[to_bins(ts, edges)]).sum() / wt.sum(), acc_t - acc_s


def dependence(model):
    d = load(model)
    g = groups()
    src = d["split"] == 1
    s, c = d["s"][src], d["correct"][src]
    order = np.argsort(s, kind="stable")
    s_sorted = s[order]
    one_s = np.ones(len(s))
    edges0 = quantile_edges(s, JJ)
    boot = {}
    rows = []
    for level in ("slide", "patient"):
        ids = {"source": g[level][src]}
        for name, code in TARGETS.items():
            ids[name] = g[level][d["split"] == code]
        units = {k: np.unique(v) for k, v in ids.items()}
        index = {k: np.searchsorted(units[k], v) for k, v in ids.items()}
        mult = draws(level, units)
        res = np.empty((B, len(TARGETS), 2))
        for r in range(B):
            ws = mult["source"][r][index["source"]].astype(float)
            e = weighted_edges(s_sorted, ws[order], JJ)
            for a, (name, code) in enumerate(TARGETS.items()):
                t = d["split"] == code
                res[r, a] = split_parts(e, s, c, ws, d["s"][t], d["correct"][t], mult[name][r][index[name]].astype(float))
        boot[level] = res
    # point values, leave-one-slide-out and jackknife (slides)
    sl_src = g["slide"][src]
    jack_s = {}
    for name, code in TARGETS.items():
        t = d["split"] == code
        ts, tc, sl = d["s"][t], d["correct"][t], g["slide"][t]
        point, drop = split_parts(edges0, s, c, one_s, ts, tc, np.ones(len(ts)))
        loo = np.array([split_parts(edges0, s, c, one_s, ts, tc, (sl != u).astype(float))[0] for u in np.unique(sl)])
        js = []
        for u in np.unique(sl_src):
            ws = (sl_src != u).astype(float)
            js.append(split_parts(weighted_edges(s_sorted, ws[order], JJ), s, c, ws, ts, tc, np.ones(len(ts)))[0])
        js = np.array(js)
        var_t = (len(loo) - 1) / len(loo) * ((loo - loo.mean()) ** 2).sum()
        var_s = (len(js) - 1) / len(js) * ((js - js.mean()) ** 2).sum()
        half = student_t.ppf(0.975, len(loo) - 1) * np.sqrt(var_t + var_s)
        a = list(TARGETS).index(name)
        row = dict(model=model, target=name, I=point, D=drop, n_slides=len(loo),
                   loo_min=loo.min(), loo_max=loo.max(), loo_negative=int((loo < 0).sum()),
                   se_target=np.sqrt(var_t), se_source=np.sqrt(var_s), t_lo=point - half, t_hi=point + half)
        for level in ("slide", "patient"):
            row[f"{level}_lo"], row[f"{level}_hi"] = np.quantile(boot[level][:, a, 0], [0.025, 0.975])
        rows.append(row)
    # Part B
    bins = []
    for J in BINS:
        e = quantile_edges(s, J)
        for name, code in TARGETS.items():
            t = d["split"] == code
            i_, d_ = split_parts(e, s, c, one_s, d["s"][t], d["correct"][t], np.ones(int(t.sum())))
            bins.append(dict(model=model, target=name, bins=J, I=i_, D=d_))
    return rows, bins, boot


def rate_table(b, g, c, J, Kk):
    n, k = cell_counts(b, g, c, J, Kk)
    nb, kb = n.sum(1), k.sum(1)
    mu = np.where(nb > 0, kb / np.maximum(nb, 1), c.mean())
    return mu, np.where(n > 0, k / np.maximum(n, 1), mu[:, None])


def matched(args):
    model, models, with_features = args
    d = load(model)
    src = np.flatnonzero(d["split"] == 1)
    tgt = {name: np.flatnonzero(d["split"] == code) for name, code in TARGETS.items()}
    s, correct, pred = d["s"], d["correct"], d["pred"]
    fixed = models[(models.index(model) + 1) % len(models)]
    partner = prob_of(load(fixed)["logits"], pred)
    pen = np.load(CAM / f"{model}__penultimate.npy", mmap_mode="r") if with_features else None
    rows = []
    for f in range(5):
        fit, rate, _ = (src[i] for i in roles_c(f, len(src)))
        stats = {"partner": partner}
        if with_features:
            pca = PCA(n_components=50, random_state=SEED).fit(np.asarray(pen[np.sort(fit)], np.float32))
            red = np.concatenate([pca.transform(np.asarray(pen[a:a + 8192], np.float32)) for a in range(0, len(s), 8192)])
            for name, extra in (("learned", None), ("both", logit(partner))):
                X = np.column_stack([s, red] + ([extra] if extra is not None else []))
                X = StandardScaler().fit(X[fit]).transform(X)
                clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(X[fit], correct[fit].astype(int))
                stats[name] = clf.predict_proba(X)[:, 1]
        est = {}
        fine = quantile_edges(s[fit], JJ)
        fr = to_bins(s[rate], fine)
        mu100, _ = rate_table(fr, np.zeros(len(rate), int), correct[rate], JJ, 1)
        mu20, _ = rate_table(fr // 5, np.zeros(len(rate), int), correct[rate], JJ // 5, 1)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s[rate], correct[rate])
        curves = {}
        for name, cols in (("logistic", [s]), ("logistic+partner", [s, logit(partner)])):
            X = np.column_stack(cols)
            sc = StandardScaler().fit(X[rate])
            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(sc.transform(X[rate]), correct[rate].astype(int))
            curves[name] = (sc, clf, X)
        cells = {}
        for name, r in stats.items():
            assign = balanced_groups(r[fit], s[fit], JJ, 1, K)
            br, gr, _ = assign(r[rate], s[rate])
            cells[name] = (assign, rate_table(br, gr, correct[rate], JJ, K)[1])
        for tname, ix in tgt.items():
            ft = to_bins(s[ix], fine)
            est = {"T20": mu20[ft // 5].mean(), "T100": mu100[ft].mean(), "isotonic": iso.predict(s[ix]).mean()}
            for name, (sc, clf, X) in curves.items():
                est[name] = clf.predict_proba(sc.transform(X[ix]))[:, 1].mean()
            for name, (assign, theta) in cells.items():
                bt, gt, _ = assign(stats[name][ix], s[ix])
                est[f"T100+{name}"] = theta[bt, gt].mean()
            if with_features:
                est["learned_mean"], est["both_mean"] = stats["learned"][ix].mean(), stats["both"][ix].mean()
            acc = correct[ix].mean()
            rows += [dict(model=model, fold=f, target=tname, estimator=k, I=acc - v) for k, v in est.items()]
    print(model, flush=True)
    return rows


def interval(x):
    return np.quantile(x, [0.025, 0.975])


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    models = usable()
    with Pool(nw) as pool:
        dep = pool.map(dependence, models)
    D = pd.DataFrame([r for a, _, _ in dep for r in a])
    D.to_csv(OUT / "C2_dependence.csv", index=False)
    pd.DataFrame([r for _, b, _ in dep for r in b]).to_csv(OUT / "C2_bins.csv", index=False)
    pooled = []
    names = list(TARGETS)
    for level in ("slide", "patient"):
        res = np.stack([bt[level] for _, _, bt in dep])           # classifier, replicate, target, (I, D)
        for label, sel in (("all", [0, 1]), (names[0], [0]), (names[1], [1])):
            I_ = res[:, :, sel, 0].mean((0, 2))
            D_ = res[:, :, sel, 1].mean((0, 2))
            sub = D[D.target.isin([names[i] for i in sel])]
            for q, x, point in (("I", I_, sub.I.mean()), ("D", D_, sub.D.mean()), ("share", I_ / D_, sub.I.sum() / sub.D.sum())):
                lo, hi = interval(x)
                pooled.append(dict(level=level, targets=label, quantity=q, estimate=point, lo=lo, hi=hi))
    pd.DataFrame(pooled).to_csv(OUT / "C2_pooled.csv", index=False)
    with_features = all((CAM / f"{m}__penultimate.npy").exists() for m in models)
    with Pool(nw) as pool:
        rows = [r for part in pool.map(matched, [(m, models, with_features) for m in models]) for r in part]
    Mx = pd.DataFrame(rows)
    path = OUT / "C2_matched.csv"
    if not with_features:
        print("penultimate features not found: rows of", ", ".join(NEED_FEATURES), "kept as shipped")
        Mx = pd.concat([Mx, pd.read_csv(path, float_precision="round_trip").query("estimator in @NEED_FEATURES")])
    Mx["estimator"] = pd.Categorical(Mx.estimator, ESTIMATORS)
    Mx["model"] = pd.Categorical(Mx.model, models)
    Mx.sort_values(["model", "fold", "target", "estimator"]).to_csv(path, index=False)
    print("done")
