"""Core routines: blind-spot curves for finite cell tables, data roles, bounds.

Notation (matches the paper):
  bin b            a confidence bin (the monitored statistic)
  group k          a readout group inside a bin
  P[b]             bin mass
  p[b][k]          group share inside bin b (sums to 1)
  t[b][k]          correctness rate of the cell
A reweighting w[b][k] >= 0 with sum_k p[b][k] w[b][k] = 1 keeps every bin mass.
Its cost is the chi-square divergence  sum_b P[b] sum_k p[b][k] (w-1)^2  and it
moves accuracy by  sum_b P[b] sum_k p[b][k] (w-1) t.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.stats import beta

RHO_GRID = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0])


# --------------------------------------------------------------------------
# one level, budget rho inside the level (Theorem 1 of the paper)
# --------------------------------------------------------------------------
def level_profile(t, p, rho):
    """Largest upward movement inside one level; returns (value, weights).

    Exact for a finite law: the optimiser is affine in t on a top set of cells
    and zero below it, so the suffixes of the sorted cells are enumerated.
    """
    t = np.asarray(t, float)
    p = np.asarray(p, float)
    p = p / p.sum()
    z = t - p @ t
    if rho <= 0 or np.ptp(z) < 1e-14:
        return 0.0, np.ones_like(p)
    o = np.argsort(z)
    zz, pp = z[o], p[o]
    best, bw = -np.inf, None
    for i in range(len(p)):
        a = pp[i:].sum()
        slack = a * (1 + rho) - 1
        if slack < -1e-12:
            continue
        q = pp[i:] / a
        m = q @ zz[i:]
        v = q @ (zz[i:] - m) ** 2
        if v < 1e-28:
            r = np.ones(len(p) - i) / a
        else:
            r = (1 + np.sqrt(max(0.0, slack) / v) * (zz[i:] - m)) / a
        if r.min() < -1e-9:
            continue
        w = np.zeros(len(p))
        w[i:] = np.maximum(0, r)
        w /= pp @ w
        if pp @ (w - 1) ** 2 > rho + 1e-7:
            continue
        val = pp @ (w * zz)
        if val > best:
            best, bw = val, w
    w = np.empty(len(p))
    w[o] = bw
    return float(best), w


# --------------------------------------------------------------------------
# all levels, one overall budget (pooled problem)
# --------------------------------------------------------------------------
def _bin_weights(t, p, lam):
    """Weights max(0, 1 + (t - nu)/(2 lam)) with nu set so that p @ w = 1."""
    o = np.argsort(-t, kind="stable")
    ts, ps = t[o], p[o]
    cp = np.cumsum(ps)
    cpt = np.cumsum(ps * ts)
    nu = (cpt + 2 * lam * (cp - 1)) / cp          # nu if the active set is the top i cells
    last = 1 + (ts - nu) / (2 * lam)              # smallest active weight
    nxt = np.r_[1 + (ts[1:] - nu[:-1]) / (2 * lam), -np.inf]   # first inactive weight
    ok = np.flatnonzero((last >= -1e-12) & (nxt <= 1e-12))
    w = np.zeros(len(ts))
    if len(ok):
        i = ok[0]
        w[: i + 1] = np.maximum(1 + (ts[: i + 1] - nu[i]) / (2 * lam), 0)
    else:                                         # numerical fall-back: all mass on the top cell
        w[0] = 1 / ps[0]
    out = np.empty(len(ts))
    out[o] = w
    return out


def pooled_curve(T, Pk, Pb, rho, direction=+1, return_weights=False):
    """Largest accuracy movement in `direction` under an overall budget rho.

    T, Pk : lists (one entry per bin) of cell rates and group shares.
    Pb    : bin masses (need not sum to one; they are normalised).
    """
    Pb = np.asarray(Pb, float)
    Pb = Pb / Pb.sum()
    T = [direction * np.asarray(t, float) for t in T]
    Pk = [np.asarray(p, float) / np.sum(p) for p in Pk]

    def at(lam):
        W = [_bin_weights(t, p, lam) for t, p in zip(T, Pk)]
        cost = sum(Pb[b] * (Pk[b] @ (W[b] - 1) ** 2) for b in range(len(T)))
        val = sum(Pb[b] * (Pk[b] @ ((W[b] - 1) * T[b])) for b in range(len(T)))
        return cost, val, W

    if rho <= 0 or all(np.ptp(t) < 1e-14 for t in T):
        W = [np.ones_like(p) for p in Pk]
        return (0.0, W) if return_weights else 0.0
    lo, hi = 1e-9, 1e-9
    c, v, W = at(lo)
    if c <= rho:                              # budget does not bind: saturated
        return (float(v), W) if return_weights else float(v)
    while at(hi)[0] > rho:
        hi *= 4
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if at(mid)[0] > rho:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-13:
            break
    c, v, W = at(hi)
    return (float(v), W) if return_weights else float(v)


def grouping_variance(T, Pk, Pb):
    Pb = np.asarray(Pb, float) / np.sum(Pb)
    g = []
    for t, p in zip(T, Pk):
        p = np.asarray(p, float) / np.sum(p)
        g.append(p @ (np.asarray(t, float) - p @ t) ** 2)
    return float(Pb @ np.array(g)), np.array(g)


def local_limit(T, Pk, Pb, direction=+1):
    """Largest overall budget for which sqrt(rho * GL) is exact (affine weights stay >= 0)."""
    GL, _ = grouping_variance(T, Pk, Pb)
    zmin = 0.0
    for t, p in zip(T, Pk):
        p = np.asarray(p, float) / np.sum(p)
        z = direction * (np.asarray(t, float) - p @ t)
        zmin = min(zmin, z[p > 0].min())
    return np.inf if zmin == 0 else GL / zmin ** 2


# --------------------------------------------------------------------------
# data roles (same generator as the frozen pipeline) and binning
# --------------------------------------------------------------------------
def folds(n=50000, seed=20270214):
    p = np.random.default_rng(seed).permutation(n)
    f = np.empty(n, int)
    for i, ix in enumerate(np.array_split(p, 5)):
        f[ix] = i
    return f


def roles(f, n=50000, seed=20270214):
    """fit / rate / eval index sets of outer fold f (20k / 20k / 10k for n=50k)."""
    ff = folds(n, seed)
    tr = np.flatnonzero(ff != f)
    ev = np.flatnonzero(ff == f)
    pm = np.random.default_rng(seed + 7 * f).permutation(len(tr))
    half = len(tr) // 2
    return tr[pm[:half]], tr[pm[half:]], ev


def halves(arm, n=50000, seed=20270311):
    """Two halves for the certificate; arm 0 fits on the first, bounds on the second."""
    p = np.random.default_rng(seed).permutation(n)
    a, b = p[: n // 2], p[n // 2:]
    return (a, b) if arm == 0 else (b, a)


def quantile_edges(x, J):
    return np.quantile(x, np.arange(1, J) / J)


def to_bins(x, edges):
    return np.searchsorted(edges, x, side="right")


def balanced_groups(score_fit, conf_fit, J, m, K):
    """Fit J coarse confidence bins, m fine sub-bins inside each, and K readout
    quantile groups inside every fine bin. Returns an assignment function.

    Every group then has (up to estimation of the thresholds) the same share of
    every fine bin, so a reweighting of groups inside a coarse bin leaves the
    J*m-bin confidence histogram unchanged.
    """
    fine = quantile_edges(conf_fit, J * m)
    fb = to_bins(conf_fit, fine)
    qs = np.arange(1, K) / K
    glob = np.quantile(score_fit, qs)
    thr = np.empty((J * m, K - 1))
    for j in range(J * m):
        s = score_fit[fb == j]
        thr[j] = np.quantile(s, qs) if len(s) >= 2 * K else glob

    def assign(score, conf):
        f = to_bins(conf, fine)
        g = (score[:, None] > thr[f]).sum(1)
        return f // m, g, f
    return assign


def cell_counts(b, g, c, J, K):
    n = np.bincount(b * K + g, minlength=J * K).reshape(J, K).astype(float)
    k = np.bincount(b * K + g, weights=c, minlength=J * K).reshape(J, K)
    return n, k


# --------------------------------------------------------------------------
# estimators
# --------------------------------------------------------------------------
def debiased_G(nr, kr, pk):
    """Per-bin grouping variance with the binomial-noise correction (unbiased
    for fixed shares pk and independent rate labels)."""
    t = kr / np.maximum(nr, 1)
    out = []
    for b in range(nr.shape[0]):
        p = pk[b] / pk[b].sum()
        g = p @ (t[b] - p @ t[b]) ** 2
        noise = (p * (1 - p)) @ (t[b] * (1 - t[b]) / np.maximum(nr[b] - 1, 1))
        out.append(g - noise)
    return np.array(out)


def cp_low(k, n, a):
    x = beta.ppf(a, k, n - k + 1)
    return np.where(k > 0, x, 0.0)


def cp_high(k, n, a):
    x = beta.ppf(1 - a, k + 1, n - k)
    return np.where(k < n, x, 1.0)


def accuracy_lcb(n, k, rho, direction=-1, alpha=0.05):
    """Lower confidence bound for the pooled blind spot of the cell table (n, k).

    n[b][k] cell counts, k[b][k] correct counts, all from data that did not
    choose the cells.  Simultaneous one-sided Clopper-Pearson bounds on
    2JK rates, JK group shares and 2J bin masses (Bonferroni).  On the event
    that all hold, moving mass d_b from group u_b to group v_b inside each bin
    is feasible, costs at most  sum_b U_b d_b^2 (1/l_u + 1/l_v)  and moves
    accuracy by at least  sum_b l_b d_b gap_b.
    """
    J, K = n.shape
    a = alpha / (3 * J * K + 2 * J)
    L, U = cp_low(k, n, a), cp_high(k, n, a)
    nb = n.sum(1)
    lp = cp_low(n, nb[:, None], a)                      # group shares, lower
    lb = cp_low(nb, np.full(J, nb.sum()), a)            # bin masses, lower
    ub = cp_high(nb, np.full(J, nb.sum()), a)           # bin masses, upper
    if direction > 0:
        gap = np.maximum(L[:, None, :] - U[:, :, None], 0)   # [b, u, v]: v up, u down
    else:
        gap = np.maximum(L[:, :, None] - U[:, None, :], 0)   # move mass from high-rate u to low-rate v
    best = np.zeros(J)
    cost = np.ones(J)
    cap = np.zeros(J)
    for b in range(J):
        bv = 0.0
        for u in range(K):
            for v in range(K):
                if u == v or gap[b, u, v] <= 0 or lp[b, u] <= 0 or lp[b, v] <= 0:
                    continue
                c = 1 / lp[b, u] + 1 / lp[b, v]
                # value of this pair if the bin received a unit of budget
                val = gap[b, u, v] / np.sqrt(c)
                if val > bv:
                    bv, best[b], cost[b], cap[b] = val, gap[b, u, v], c, lp[b, u]
    # choose d_b >= 0, d_b <= cap_b, sum_b ub_b cost_b d_b^2 <= rho, maximise sum_b lb_b best_b d_b
    A = lb * best
    C = ub * cost
    act = (A > 0) & (cap > 0)
    if not act.any():
        return 0.0
    def d_of(lam):
        d = np.zeros(J)
        d[act] = np.minimum(cap[act], A[act] / (2 * lam * C[act]))
        return d
    if (C * cap ** 2)[act].sum() <= rho:
        d = np.where(act, cap, 0.0)
    else:
        lo, hi = 1e-12, 1e12
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if (C * d_of(mid) ** 2).sum() > rho:
                lo = mid
            else:
                hi = mid
        d = d_of(hi)
    return float(A @ d)


# --------------------------------------------------------------------------
# score-only accuracy estimators
# --------------------------------------------------------------------------
def atc_threshold(conf_src, correct_src):
    """Maximum-confidence ATC: threshold whose source exceedance equals source accuracy."""
    return float(np.quantile(conf_src, 1 - np.mean(correct_src)))


def ks_distance(x, y, wy=None):
    x = np.sort(x)
    o = np.argsort(y)
    ys = y[o]
    w = np.ones(len(y)) if wy is None else np.asarray(wy, float)[o]
    cw = np.cumsum(w) / w.sum()
    u = np.unique(np.r_[x, ys])
    a = np.searchsorted(x, u, side="right") / len(x)
    j = np.searchsorted(ys, u, side="right") - 1
    b = np.where(j >= 0, cw[np.maximum(j, 0)], 0.0)
    return float(np.max(np.abs(a - b)))
