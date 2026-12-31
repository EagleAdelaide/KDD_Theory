"""Witness bound with a fitting sample that has no labels.

Proposition 3.1(ii) holds for any offsets d and bet lambda fixed before the
labelled rows are seen, and Corollary D.1 for any fixed centres c. Here all
of them are set from unlabelled rows (confidence and auxiliary score only):
  bins      quantiles of the confidence
  centres   bin means q of H
  offsets   d = (p - q) / 2 with p the bin mean of the confidence, which
            stands in for the unknown bin accuracy
  bet       the rule of witness.lam_rule with the working second moment
            mean of p (1 - p) q (1 - q)
The auxiliary score is used as given (no orientation step, which would need
labels). Miscalibrated confidence makes d worse and the bound smaller; it
does not affect the level.

In general d = (r - q) / 2 for a guess r of the bin accuracy, and the bound
loses the mean of (r - accuracy)^2 / 4 in signal. offset="confidence" is
r = p (the rule above); offset="zero" is r = q, i.e. d = 0 (amendment 10).
`combined` takes the larger of the two bounds, each at half the level.
"""
import numpy as np

from blindspot import quantile_edges, to_bins
from witness import bin_means, cov_lcb, lam_rule, log_product, scale, var_ucb


def fit_unlabelled(conf, h, n, alpha, J, offset="confidence"):
    """Everything the bound needs in advance, from unlabelled rows; n is the number of labelled rows to come."""
    edges = quantile_edges(conf, J)
    b = to_bins(conf, edges)
    p = bin_means(b, conf, J, 0.5)
    q = bin_means(b, h, J, 0.5)
    m2 = float(np.mean(p[b] * (1 - p[b]) * q[b] * (1 - q[b])))
    d = np.clip((p - q) / 2, -0.5, 0.5) if offset == "confidence" else np.zeros(J)
    return dict(edges=edges, d=d, centre=q, lam=lam_rule(n, alpha, m2))


def bound(fz, conf, c, h, alpha, rho, J, share_var=0.2):
    """Plain and variance-adaptive bound on labelled rows with the quantities of fit_unlabelled."""
    b = to_bins(conf, fz["edges"])
    n = len(c)
    ell = log_product(b, c, h, fz["d"], fz["lam"], J)
    L = cov_lcb(ell, n, alpha, fz["lam"])
    L2 = max(0.0, cov_lcb(ell, n, (1 - share_var) * alpha, fz["lam"]))
    vbar = var_ucb(b, h, fz["centre"], share_var * alpha)
    return dict(L=L, plain=scale(rho) * max(L, 0.0), adaptive=scale(rho, vbar) * L2, lam=fz["lam"])


def combined(conf, c, h, fit, ev, alpha, rho, J):
    """Larger of the bounds with the two offsets, each at level alpha / 2; `fit` rows are used without labels."""
    arms = [bound(fit_unlabelled(conf[fit], h[fit], len(ev), alpha / 2, J, offset=o), conf[ev], c[ev], h[ev], alpha / 2, rho, J)
            for o in ("confidence", "zero")]
    return dict(plain=max(a["plain"] for a in arms), adaptive=max(a["adaptive"] for a in arms))


def pool_bounds(conf, c, h, sample, alpha, rho, J):
    """Bounds for a fixed pool of rows whose labels are revealed on a uniform random subset `sample`.

    Bins, centres, offsets and bet come from the unlabelled outputs of all rows
    of the pool, so they do not depend on which rows are drawn; only c[sample]
    is used. The target is the pooled within-bin covariance of the pool itself
    (Proposition D.3), and the variance of H within bins is known exactly, so
    the `exact` versions use it as the scale. `combined`: larger of the two
    offsets, each at level alpha / 2.
    """
    n = len(sample)
    out = {}
    L_half = []
    for o in ("confidence", "zero"):
        for level, store in ((alpha, True), (alpha / 2, False)):
            fz = fit_unlabelled(conf, h, n, level, J, offset=o)
            b = to_bins(conf, fz["edges"])
            L = cov_lcb(log_product(b[sample], c[sample], h[sample], fz["d"], fz["lam"], J), n, level, fz["lam"])
            if store:
                out[o] = L
            else:
                L_half.append(L)
    out["combined"] = max(L_half)
    v = float(np.mean((h - fz["centre"][b]) ** 2))
    res = dict(n_labelled=n, variance=v, L_combined=out["combined"])
    for k, L in out.items():
        res[f"{k}_plain"] = scale(rho) * max(L, 0.0)
        res[f"{k}_exact"] = scale(rho, v) * max(L, 0.0)
    return res
