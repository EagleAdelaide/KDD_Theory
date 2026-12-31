"""Finite-sample lower bound on the blind spot of a histogram monitor from one
auxiliary score (the "witness" bound of Section 3).

M: bin of the monitored statistic, C: correctness, H = H(X) in [0, 1]: an
auxiliary score that the monitor does not record. With
theta = E[Cov(C, H | M)], the two targets with tilts 1 +- s (H - E[H | M]) have
the source histogram, within-score budget s^2 E[Var(H | M)] and accuracies
Acc +- s theta. Hence, for every budget rho, every estimator that sees the
target through the histogram has worst-case error at least
    min(1, sqrt(rho / V)) * |theta|,   V = E[Var(H | M)] <= 1/4.

theta is bounded from below with one pooled statistic. Write U = (C + H) / 2,
V_ = (C - H) / 2, so that Var(U | M) - Var(V_ | M) = Cov(C, H | M), and
    f_a = (U - a(M))^2 - (V_ - d(M))^2
for a fixed function d (from other data) and any function a. Then
E f_a <= theta at a = E[U | M], and the statistic is the smallest log product
over a, which needs no knowledge of that conditional mean.
"""
import numpy as np

LAM_MAX = 0.4
BISECT = 60


def log_product(b, c, h, d, lam, J, wt=None, per_bin=False):
    """inf over a: {bins} -> [0, 1] of sum_i wt_i log(1 + lam f_a(Z_i)), minus a rounding cushion.

    per_bin=True returns the contribution of every bin instead of the sum.
    b: bin of each row; c: correctness; h: auxiliary score in [0, 1]; d: array
    of J offsets in [-1/2, 1/2]; wt: optional non-negative row weights (counts).
    For lam <= 0.4 every term is convex in a, so bisection on the derivative
    brackets the minimiser of each bin. The value returned is not above the
    infimum: the bracket has width 2^-60, the derivative of a term is below 2
    in absolute value, and 1e-12 per unit of weight covers both this and the
    rounding of the sum.
    """
    assert 0 < lam <= LAM_MAX
    b = np.asarray(b)
    c = np.asarray(c, float)
    h = np.asarray(h, float)
    d = np.asarray(d, float)
    assert h.min() >= 0 and h.max() <= 1 and np.abs(d).max() <= 0.5
    wt = np.ones(len(b)) if wt is None else np.asarray(wt, float)
    u = (c + h) / 2
    q = ((c - h) / 2 - d[b]) ** 2
    lo, hi = np.zeros(J), np.ones(J)
    for _ in range(BISECT):
        a = (lo + hi) / 2
        x = a[b] - u
        slope = np.bincount(b, weights=wt * x / (1 + lam * (x * x - q)), minlength=J)
        neg = slope < 0
        lo, hi = np.where(neg, a, lo), np.where(neg, hi, a)
    x = ((lo + hi) / 2)[b] - u
    val = np.bincount(b, weights=wt * np.log1p(lam * (x * x - q)), minlength=J) - np.bincount(b, weights=wt, minlength=J) * 1e-12
    return val if per_bin else float(val.sum())


def cov_lcb(ell, n, alpha, lam):
    """Lower confidence bound (level 1 - alpha) on theta = E[Cov(C, H | M)]."""
    v = np.expm1((np.asarray(ell, float) + np.log(alpha)) / n) / lam
    return float(v) if v.ndim == 0 else v


def var_ucb(b, h, centre, alpha):
    """Upper confidence bound (level 1 - alpha, Hoeffding) on E[Var(H | M)], with fixed bin centres."""
    g = (np.asarray(h, float) - np.asarray(centre, float)[b]) ** 2
    return float(min(0.25, g.mean() + np.sqrt(np.log(1 / alpha) / (2 * len(g)))))


def scale(rho, v=0.25):
    """Size of the affine tilt along H that a budget rho allows when E[Var(H | M)] <= v."""
    return float(min(1.0, np.sqrt(rho / v))) if v > 0 else 1.0


def lam_rule(n, alpha, second_moment):
    """Bet size fixed before the labelled rows are seen: the minimiser of the two leading error terms."""
    return float(min(LAM_MAX, np.sqrt(2 * np.log(1 / alpha) / (n * max(second_moment, 1e-6)))))


def bin_means(b, x, J, default=0.0):
    n = np.bincount(b, minlength=J)
    return np.where(n > 0, np.bincount(b, weights=x, minlength=J) / np.maximum(n, 1), default)


def fit_nuisance(b, c, h, J):
    """From a fitting sample: offsets d, centres of H, and the second moment of f used by lam_rule."""
    c = np.asarray(c, float)
    h = np.asarray(h, float)
    d = np.clip(bin_means(b, (c - h) / 2, J), -0.5, 0.5)
    centre = np.clip(bin_means(b, h, J, default=0.5), 0, 1)
    a = bin_means(b, (c + h) / 2, J, default=0.5)
    f = ((c + h) / 2 - a[b]) ** 2 - ((c - h) / 2 - d[b]) ** 2
    return d, centre, float(np.mean(f * f))


def certificate(b_fit, c_fit, h_fit, b_ev, c_ev, h_ev, J, alpha, rho, lam=None, share_var=0.2):
    """Both versions of the bound for one fitted monitor and one auxiliary score.

    Returns the plain bound (scale 2 sqrt(rho), level alpha for theta) and the
    variance-adaptive bound (level (1 - share_var) alpha for theta and
    share_var alpha for the variance), as accuracy fractions, with the pieces.
    """
    d, centre, m2 = fit_nuisance(b_fit, c_fit, h_fit, J)
    n = len(b_ev)
    lam = lam_rule(n, alpha, m2) if lam is None else lam
    ell = log_product(b_ev, c_ev, h_ev, d, lam, J)
    L = cov_lcb(ell, n, alpha, lam)
    L2 = cov_lcb(ell, n, (1 - share_var) * alpha, lam)
    vbar = var_ucb(b_ev, h_ev, centre, share_var * alpha)
    return dict(lam=lam, theta_lcb=L, plain=scale(rho) * max(L, 0.0), var_ucb=vbar,
                adaptive=scale(rho, vbar) * max(L2, 0.0))
