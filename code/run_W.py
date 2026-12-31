"""Study W (protocol amendment 7): the finite-sample witness bound.

Parts (each can be run alone: python code/run_W.py <part> [n_workers]):
  val      ImageNet validation set, 18 classifiers, class-balanced halves, as in
           the exploratory analysis that proposed the bound (fixed bet 0.1,
           level 0.05/360): fixed partner and partner chosen on the fitting half.
  confirm  populations not used when the procedure was developed: ImageNet-Sketch
           and ImageNetV2 (six primary classifiers, fixed partner) and the
           income task (two models, each the other's partner); noise control.
  inc      75 ImageNet-C domains, six primary classifiers (descriptive).
  size     number of labelled rows needed (ImageNet validation set, descriptive).
  bins     number of histogram bins (ImageNet validation set, descriptive).
Writes ext/results/W_val.csv, W_confirm.csv, W_inc.csv, W_size.csv, W_bins.csv.

`confirm` and `inc` need the full model outputs (predicted classes on the
targets); `val`, `size` and `bins` run from the compact outputs in the package.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import accuracy_lcb, cell_counts, halves, quantile_edges, to_bins
from frozen_outputs import income_ca
from pipeline import ALL, PRIMARY, ROOT, SRC, load_scalars
from witness import bin_means, certificate, cov_lcb, fit_nuisance, lam_rule, log_product, scale, var_ucb

OUT = ROOT / "ext/results"
E3 = SRC / "empirical_extension/e3_revised_natural_shift/cache"
INC = ROOT / "cache_inc"
J = 100
RHO = 0.1
RHOS = (0.03, 0.1, 0.3, 1.0)


def linear_lcb(b, c, h, d, alpha, Jb):
    """Comparator: the same pooled score with Hoeffding's inequality instead of the log product."""
    u, v = (c + h) / 2, (c - h) / 2
    a = bin_means(b, u, Jb)
    f = (u - a[b]) ** 2 - (v - d[b]) ** 2
    return float(f.mean() - np.sqrt(2 * np.log(1 / alpha) / len(f)))


def one_arm(conf, c, h, fit, ev, alpha, Jb=J, lam=None, rhos=RHOS, with_cp=True):
    """All bounds for one fitted monitor: bins, orientation and nuisances from `fit`, counts from `ev`."""
    b = to_bins(conf, quantile_edges(conf[fit], Jb))
    res_fit = c[fit] - bin_means(b[fit], c[fit], Jb)[b[fit]]
    if np.dot(res_fit, h[fit]) < 0:                      # orientation from the fitting half
        h = 1 - h
    r = certificate(b[fit], c[fit], h[fit], b[ev], c[ev], h[ev], Jb, alpha, RHO, lam=lam)
    d, centre, m2 = fit_nuisance(b[fit], c[fit], h[fit], Jb)
    res_ev = c[ev] - bin_means(b[ev], c[ev], Jb)[b[ev]]
    cov = float((res_ev * h[ev]).mean())
    out = dict(n=len(ev), lam=r["lam"], covariance=cov, theta_lcb=r["theta_lcb"], var_ucb=r["var_ucb"],
               var_plugin=float(((h[ev] - bin_means(b[ev], h[ev], Jb, 0.5)[b[ev]]) ** 2).mean()),
               linear=scale(RHO) * max(0.0, linear_lcb(b[ev], c[ev], h[ev], d, alpha, Jb)))
    ell = log_product(b[ev], c[ev], h[ev], d, r["lam"], Jb)
    L2 = max(0.0, cov_lcb(ell, len(ev), 0.8 * alpha, r["lam"]))
    for rho in rhos:
        out[f"plain_{rho}"] = scale(rho) * max(0.0, r["theta_lcb"])
        out[f"adaptive_{rho}"] = scale(rho, r["var_ucb"]) * L2
        out[f"drop_{rho}"] = scale(rho) * cov                      # plug-in size of the constructed shift
    if with_cp and set(np.unique(h)) <= {0.0, 1.0}:
        N, K = cell_counts(b[ev], h[ev].astype(int), c[ev], Jb, 2)
        out["cp"] = accuracy_lcb(N, K, RHO, -1, alpha=alpha)
    return out


def both_arms(conf, c, h, splits, alpha, **kw):
    arms = [one_arm(conf, c, h, fit, ev, alpha, **kw) for fit, ev in splits]
    out = {k: min(a[k] for a in arms) for k in arms[0] if k.startswith(("plain", "adaptive", "drop")) or k in ("linear", "cp")}
    out.update(n=min(a["n"] for a in arms), covariance=float(np.mean([a["covariance"] for a in arms])),
               var_plugin=float(np.mean([a["var_plugin"] for a in arms])), lam=arms[0]["lam"])
    return out


def random_halves(n):
    return [halves(0, n), halves(1, n)]


def balanced_halves(y):
    order = np.random.default_rng(20270311).permutation(len(y))
    ix = order[np.argsort(y[order], kind="stable")].reshape(-1, 50)
    a, b = ix[:, :25].ravel(), ix[:, 25:].ravel()
    return [(a, b), (b, a)]


# ------------------------------------------------------------------ ImageNet validation set
def val_data():
    D = {m: load_scalars(m) for m in ALL}
    y = D[ALL[0]]["ground_truth"]
    assert all(np.array_equal(y, d["ground_truth"]) for d in D.values()) and (np.bincount(y) == 50).all()
    return D, y


def val_unit(i):
    D, y = val_data()
    m = ALL[i]
    d = D[m]
    c, conf = d["correct"].astype(float), d["confidence"]
    peers = [x for x in ALL if x != m]
    agree = np.stack([D[x]["predicted_class"] == d["predicted_class"] for x in peers]).astype(float)
    alpha = 0.05 / 360
    rows = []
    for arm, (fit, ev) in enumerate(balanced_halves(y)):
        b = to_bins(conf, quantile_edges(conf[fit], J))
        res_fit = c[fit] - bin_means(b[fit], c[fit], J)[b[fit]]
        chosen = int(np.argmax((agree[:, fit] * res_fit).mean(1)))
        noise = np.random.default_rng(50773 + 100 * i + arm).integers(0, 2, len(c)).astype(float)
        probes = {"fixed": (ALL[(i + 1) % len(ALL)], agree[peers.index(ALL[(i + 1) % len(ALL)])]),
                  "chosen": (peers[chosen], agree[chosen]), "noise": ("-", noise)}
        for name, (who, h) in probes.items():
            r = one_arm(conf, c, h, fit, ev, alpha, lam=0.1, rhos=(RHO,))
            rows.append(dict(model=m, arm=arm, probe=name, partner=who, **r))
    return rows


# ------------------------------------------------------------------ populations not used in development
def target_arrays(folder, model):
    z = np.load(folder / f"{model}.npz")
    return z["confidence"].astype(float), z["correct"].astype(float), z["predicted"]


def image_unit(args):
    name, folder, alpha = args
    rows = []
    for i, m in enumerate(PRIMARY):
        conf, c, pred = target_arrays(folder, m)
        partner = PRIMARY[(i + 1) % len(PRIMARY)]
        h = (target_arrays(folder, partner)[2] == pred).astype(float)
        noise = np.random.default_rng(20270108 + i).integers(0, 2, len(c)).astype(float)
        sp = random_halves(len(c))
        rows.append(dict(population=name, model=m, partner=partner, probe="fixed", acc=c.mean(), **both_arms(conf, c, h, sp, alpha)))
        rows.append(dict(population=name, model=m, partner="-", probe="noise", acc=c.mean(), **both_arms(conf, c, noise, sp, alpha)))
    return rows


def income_rows(alpha):
    out = income_ca()                 # stored outputs of the two models (code/frozen_outputs.py)
    rows = []
    sp = random_halves(len(out["logistic"][1]))
    for i, (name, other) in enumerate((("logistic", "boosting"), ("boosting", "logistic"))):
        conf, c, pred = out[name]
        h = (out[other][2] == pred).astype(float)
        noise = np.random.default_rng(20270109 + i).integers(0, 2, len(c)).astype(float)
        rows.append(dict(population="income", model=name, partner=other, probe="fixed", acc=c.mean(), **both_arms(conf, c, h, sp, alpha)))
        rows.append(dict(population="income", model=name, partner="-", probe="noise", acc=c.mean(), **both_arms(conf, c, noise, sp, alpha)))
    return rows


# ------------------------------------------------------------------ sample size and number of bins
def size_unit(i):
    D, y = val_data()
    m = ALL[i]
    d = D[m]
    c, conf = d["correct"].astype(float), d["confidence"]
    h = (D[ALL[(i + 1) % len(ALL)]]["predicted_class"] == d["predicted_class"]).astype(float)
    fit, ev = balanced_halves(y)[0]
    alpha = 0.05 / 18
    rng = np.random.default_rng(20270110 + i)
    rows = []
    for n in (500, 1000, 2500, 5000, 10000, 25000):
        for rep in range(1 if n == 25000 else 20):
            sub = ev if n == 25000 else rng.choice(ev, size=n, replace=False)
            r = one_arm(conf, c, h, fit, sub, alpha, rhos=(RHO,))
            rows.append(dict(model=m, n=n, rep=rep, plain=r[f"plain_{RHO}"], adaptive=r[f"adaptive_{RHO}"],
                             linear=r["linear"], cp=r["cp"], lam=r["lam"]))
    for Jb in (20, 50, 100, 200, 500):
        r = both_arms(conf, c, h, balanced_halves(y), alpha, Jb=Jb, rhos=(RHO,))
        rows.append(dict(model=m, n=-Jb, rep=0, plain=r[f"plain_{RHO}"], adaptive=r[f"adaptive_{RHO}"], linear=r["linear"], cp=r["cp"], lam=r["lam"]))
    return rows


if __name__ == "__main__":
    part = sys.argv[1]
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if part == "val":
        with Pool(nw) as pool:
            rows = [r for u in pool.map(val_unit, range(len(ALL))) for r in u]
        pd.DataFrame(rows).to_csv(OUT / "W_val.csv", index=False)
    elif part == "confirm":
        alpha = 0.05 / 14
        rows = image_unit(("imagenet_sketch", E3 / "imagenet_sketch", alpha)) + image_unit(("imagenetv2", E3 / "imagenetv2", alpha))
        rows += income_rows(alpha)
        pd.DataFrame(rows).to_csv(OUT / "W_confirm.csv", index=False)
    elif part == "inc":
        doms = sorted(p.name for p in INC.iterdir() if p.is_dir())
        with Pool(nw) as pool:
            rows = [r for u in pool.map(image_unit, [(dm, INC / dm, 0.05 / (6 * len(doms))) for dm in doms]) for r in u]
        pd.DataFrame(rows).to_csv(OUT / "W_inc.csv", index=False)
    elif part in ("size", "bins"):
        with Pool(nw) as pool:
            rows = [r for u in pool.map(size_unit, range(len(ALL))) for r in u]
        df = pd.DataFrame(rows)
        df[df.n > 0].to_csv(OUT / "W_size.csv", index=False)
        df[df.n < 0].assign(bins=lambda x: -x.n).drop(columns=["n", "rep"]).to_csv(OUT / "W_bins.csv", index=False)
    print("done", part)
