"""Size of the witness bound (Proposition on the size of the bound, Appendix D).

With the notation of code/witness.py, for one labelled sample of n rows, bins
b, offsets d and bet lam, let a_hat be the bin means of U = (C + H) / 2,
r = (W - d(M))^2 with W = (C - H) / 2, and
    theta_hat = mean (U - a_hat(M))^2 - mean r        plug-in of E f at the bin means
    tau_hat   = mean (U - a_hat(M))^2 + mean r^2
    m2_hat    = mean f_{a_hat}^2 .
Because  x - K_HI x^2 <= log(1 + x) <= x - K_LO x^2  on [-0.4, 0.4],
    theta_hat - K_HI lam tau_hat - log(1/alpha) / (n lam)  <=  L
    L  <=  (exp(lam theta_hat - K_LO lam^2 m2_hat - log(1/alpha) / n) - 1) / lam
for every sample (no probability involved). `terms` returns the three sample
quantities, `sandwich` the two sides, and `predicted` the approximation used
to plan the number of labelled rows:
    L(n) ~ theta_d - sum_m v_m / n - lam m2 / 2 - log(1/alpha) / (n lam),
where theta_d = E f at the population bin means, v_m = Var(U | M = m) and
m2 = E f^2.
"""
import numpy as np

from witness import bin_means

K_HI = (-0.4 - np.log(0.6)) / 0.16       # 0.6927: x - K_HI x^2 <= log(1 + x) on [-0.4, 0.4]
K_LO = (0.4 - np.log(1.4)) / 0.16        # 0.3971: log(1 + x) <= x - K_LO x^2 on [-0.4, 0.4]


def terms(b, c, h, d, J):
    c = np.asarray(c, float)
    h = np.asarray(h, float)
    u = (c + h) / 2
    r = ((c - h) / 2 - np.asarray(d, float)[b]) ** 2
    e2 = (u - bin_means(b, u, J)[b]) ** 2
    f = e2 - r
    return dict(theta_hat=float(f.mean()), tau_hat=float(e2.mean() + (r * r).mean()), m2_hat=float((f * f).mean()))


def sandwich(t, n, alpha, lam):
    """Deterministic lower and upper side for L from the sample quantities of `terms`."""
    pen = np.log(1 / alpha) / n
    lower = t["theta_hat"] - K_HI * lam * t["tau_hat"] - pen / lam
    upper = np.expm1(lam * t["theta_hat"] - K_LO * lam ** 2 * t["m2_hat"] - pen) / lam
    return float(lower), float(upper)


def population_terms(b, c, h, d, J):
    """Plug-in values, from a large labelled sample, of the quantities that govern the size of the bound.

    theta_d: E Var(U | M) - E (W - d(M))^2 with the unbiased within-bin variance;
    sum_v: sum over bins of Var(U | M = m); m2: E f^2; tau: E Var(U | M) + E (W - d)^4.
    """
    c = np.asarray(c, float)
    h = np.asarray(h, float)
    u = (c + h) / 2
    r = ((c - h) / 2 - np.asarray(d, float)[b]) ** 2
    nb = np.bincount(b, minlength=J)
    e2 = (u - bin_means(b, u, J)[b]) ** 2
    ss = np.bincount(b, weights=e2, minlength=J)
    v = np.where(nb > 1, ss / np.maximum(nb - 1, 1), 0.0)
    vU = float((nb * v).sum() / nb.sum())
    f = e2 - r
    return dict(theta_d=vU - float(r.mean()), sum_v=float(v.sum()), m2=float((f * f).mean()),
                tau=vU + float((r * r).mean()), var_u=vU)


def predicted(p, n, alpha, lam):
    """Approximate value of L with n labelled rows: plug-in minus the bin term and the two betting terms."""
    return float(p["theta_d"] - p["sum_v"] / n - lam * p["m2"] / 2 - np.log(1 / alpha) / (n * lam))


def rows_needed(p, alpha, beta, eps, J, lam_max=0.4):
    """Number of labelled rows that suffices for L >= eps with probability 1 - beta (size proposition, i.i.d. rows).

    Uses the bet lam = min(lam_max, sqrt(log(1/alpha) / (K_HI tau n))) and returns the smallest n on a fine grid
    for which  theta_d - K_HI lam tau - log(1/alpha)/(n lam) - J/(4 n) - sqrt(2 log(1/beta)/n) >= eps.
    """
    la = np.log(1 / alpha)
    for n in np.unique(np.round(np.geomspace(50, 5e7, 4000)).astype(int)):
        lam = min(lam_max, np.sqrt(la / (K_HI * p["tau"] * n)))
        if p["theta_d"] - K_HI * lam * p["tau"] - la / (n * lam) - J / (4 * n) - np.sqrt(2 * np.log(1 / beta) / n) >= eps:
            return int(n)
    return -1
