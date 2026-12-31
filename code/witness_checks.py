"""Numerical checks of the witness bound (code/witness.py). Writes ext/witness_checks.json.

1. Population: on random finite source laws the two tilts are non-negative,
   keep every bin mass, stay within the budget and move accuracy by the stated
   amount; the bound never exceeds the exact worst-case curves or sqrt(rho GL).
2. Exact coverage: for small samples every outcome is enumerated, so
   P(bound > theta) and E exp(ell) are computed without simulation, for laws
   found by random search and local search for the largest violation, with
   identically distributed rows and with rows from two different laws.
3. Simulation at realistic size (100 bins) with known theta, including a
   fitting sample, the bet size rule and the variance-adaptive scale.
4. Variance-adaptive bound, exact: for one bin and 60 or 120 rows every
   outcome is enumerated; probability that the adaptive bound exceeds the true
   blind spot along H for some budget of a grid, and that the variance bound
   is below the true variance, for laws with small variance of H and fixed
   centres that may be wrong.
5. Size of the bound: the two deterministic sides on simulated samples, and
   the frequency with which L falls below the right-hand side of the
   probability statement.
6. Fixed pool (Proposition D.3): for small pools of rows with arbitrary fixed
   values every subset of a given size is enumerated; bins, offsets and bet
   come from the unlabelled values of the whole pool. Expectation of exp(ell)
   against (1 + lambda theta_N)^n, probability that the bound exceeds the
   covariance of the pool, and the same for the larger of the bounds with the
   two offsets at half the level each.

Usage: python code/witness_checks.py
"""
import itertools
import json
import sys
from math import lgamma
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import pooled_curve, to_bins
from witness import bin_means, certificate, cov_lcb, fit_nuisance, lam_rule, log_product, scale
from witness_size import K_HI, sandwich, terms

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20270107)
res = {}

# ------------------------------------------------------------------ 1. population
viol_pos, viol_mass, viol_cost, err_move, viol_curve, viol_sqrt = [], [], [], [], [], []
for trial in range(400):
    J, K = int(rng.integers(1, 6)), int(rng.integers(2, 7))
    Pb = rng.dirichlet(np.ones(J))
    Pk = [rng.dirichlet(np.ones(K) * rng.choice([0.3, 1, 5])) for _ in range(J)]
    eta = [rng.uniform(0, 1, K) for _ in range(J)]                 # correctness probability of each atom
    H = [rng.uniform(0, 1, K) if trial % 2 else rng.integers(0, 2, K).astype(float) for _ in range(J)]
    hbar = [Pk[j] @ H[j] for j in range(J)]
    mu = [Pk[j] @ eta[j] for j in range(J)]
    theta = sum(Pb[j] * (Pk[j] @ ((eta[j] - mu[j]) * (H[j] - hbar[j]))) for j in range(J))
    V = sum(Pb[j] * (Pk[j] @ (H[j] - hbar[j]) ** 2) for j in range(J))
    GL = sum(Pb[j] * (Pk[j] @ (eta[j] - mu[j]) ** 2) for j in range(J))
    rho = float(rng.choice([0.01, 0.1, 0.3, 1.0, 3.0]))
    for s in (scale(rho), scale(rho, V)):
        for sign in (+1, -1):
            w = [1 + sign * s * (H[j] - hbar[j]) for j in range(J)]
            viol_pos.append(-min(x.min() for x in w))
            viol_mass.append(max(abs(Pk[j] @ w[j] - 1) for j in range(J)))
            viol_cost.append(sum(Pb[j] * (Pk[j] @ (w[j] - 1) ** 2) for j in range(J)) - rho)
            move = sum(Pb[j] * (Pk[j] @ ((w[j] - 1) * eta[j])) for j in range(J))
            err_move.append(abs(move - sign * s * theta))
        Fp, Fm = (pooled_curve(eta, Pk, Pb, rho, dd) for dd in (+1, -1))
        viol_curve.append(s * abs(theta) - min(Fp, Fm))
        viol_sqrt.append(s * abs(theta) - np.sqrt(rho * GL))
res["population_min_weight_violation"] = float(max(viol_pos))
res["population_bin_mass_max_abs"] = float(max(viol_mass))
res["population_budget_max_excess"] = float(max(viol_cost))
res["population_accuracy_move_max_abs"] = float(max(err_move))
res["population_bound_minus_exact_curve_max"] = float(max(viol_curve))
res["population_bound_minus_sqrt_max"] = float(max(viol_sqrt))

# ------------------------------------------------------------------ 2. exact coverage on small samples
CELL_C = np.array([0.0, 0.0, 1.0, 1.0])          # cells of a bin: (C, H) = 00, 01, 10, 11
CELL_H = np.array([0.0, 1.0, 0.0, 1.0])


def compositions(n, k):
    out = []
    for bars in itertools.combinations(range(n + k - 1), k - 1):
        prev, row = -1, []
        for x in bars + (n + k - 1,):
            row.append(x - prev - 1)
            prev = x
        out.append(row)
    return np.array(out)


def log_pmf(counts, p):
    n = counts.sum(1)
    lg = np.vectorize(lgamma)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(counts > 0, counts * np.log(np.maximum(p, 1e-300)), 0.0)
    return lg(n + 1) - lg(counts + 1).sum(1) + t.sum(1)


def theta_of(p, J):
    p = p.reshape(J, 4)
    th = 0.0
    for j in range(J):
        m = p[j].sum()
        if m > 0:
            q = p[j] / m
            th += m * (q[3] - (q[2] + q[3]) * (q[1] + q[3]))
    return th


def ells(counts, J, d, lam):
    """Statistic of every enumerated outcome (rows of counts over the 4 J cells)."""
    R = len(counts)
    b = (np.arange(R)[:, None] * J + np.repeat(np.arange(J), 4)[None, :]).ravel()
    v = log_product(b, np.tile(CELL_C, R * J), np.tile(CELL_H, R * J), np.tile(d, R), lam, R * J,
                    wt=counts.ravel().astype(float), per_bin=True)
    return v.reshape(R, J).sum(1)


def exact_iid(p, J, n, d, lam, alphas, comp):
    pr = np.exp(log_pmf(comp, p))
    assert abs(pr.sum() - 1) < 1e-9
    ell = ells(comp, J, d, lam)
    th = theta_of(p, J)
    return [float(pr[cov_lcb(ell, n, a, lam) > th].sum()) for a in alphas], float(pr @ np.exp(ell) / (1 + lam * th) ** n)


def random_law(J, kind):
    if kind == 0:
        p = rng.dirichlet(np.ones(4 * J))
    elif kind == 1:
        p = rng.dirichlet(np.ones(4 * J) * 0.2)                       # sparse
    elif kind == 2:                                                 # C = H in every bin: largest covariance
        p = np.zeros(4 * J)
        m = rng.dirichlet(np.ones(J))
        for j in range(J):
            t = rng.uniform(0.05, 0.95)
            p[4 * j], p[4 * j + 3] = m[j] * t, m[j] * (1 - t)
    else:                                                           # independence inside bins: theta = 0
        p = np.zeros(4 * J)
        m = rng.dirichlet(np.ones(J))
        for j in range(J):
            a, h = rng.uniform(0, 1, 2)
            p[4 * j:4 * j + 4] = m[j] * np.array([(1 - a) * (1 - h), (1 - a) * h, a * (1 - h), a * h])
    return p


ALPHAS = (0.05, 0.3, 0.7)
worst = {a: (-1.0, None) for a in ALPHAS}
worst_ratio = 0.0
n_laws = 0
for J, n in ((1, 6), (1, 16), (2, 8), (3, 5)):
    comp = compositions(n, 4 * J)
    for t in range(600 if J == 1 else 250):
        p = random_law(J, t % 4)
        d = rng.uniform(-0.5, 0.5, J) if t % 3 else np.zeros(J)
        lam = float(rng.choice([0.05, 0.1, 0.4]))
        pv, ratio = exact_iid(p, J, n, d, lam, ALPHAS, comp)
        n_laws += 1
        worst_ratio = max(worst_ratio, ratio)
        for a, v in zip(ALPHAS, pv):
            if v - a > worst[a][0]:
                worst[a] = (v - a, (J, n, p.copy(), d.copy(), lam))
# local search from the worst law of each level: multiplicative perturbations that are kept when they help
for a in ALPHAS:
    gap, (J, n, p, d, lam) = worst[a]
    comp = compositions(n, 4 * J)
    for step in range(300):
        p2 = p * np.exp(rng.normal(0, 0.3, len(p))) + 1e-4 * rng.uniform(size=len(p)) * (step % 5 == 0)
        p2 /= p2.sum()
        d2 = np.clip(d + rng.normal(0, 0.05, J), -0.5, 0.5)
        pv, ratio = exact_iid(p2, J, n, d2, lam, (a,), comp)
        worst_ratio = max(worst_ratio, ratio)
        if pv[0] - a > gap:
            gap, p, d = pv[0] - a, p2, d2
    worst[a] = (gap, None)
    n_laws += 300
res["exact_iid_laws"] = n_laws
res["exact_iid_max_excess_over_alpha"] = {str(a): float(worst[a][0]) for a in ALPHAS}
res["exact_iid_max_expectation_ratio"] = float(worst_ratio)

# rows from two different laws (n1 from the first, n2 from the second); theta refers to the mixture
worst2, ratio2 = {a: -1.0 for a in ALPHAS}, 0.0
for J, n1, n2 in ((1, 6, 6), (1, 3, 9), (2, 3, 3)):
    c1, c2 = compositions(n1, 4 * J), compositions(n2, 4 * J)
    i1, i2 = np.meshgrid(np.arange(len(c1)), np.arange(len(c2)), indexing="ij")
    tot = c1[i1.ravel()] + c2[i2.ravel()]
    n = n1 + n2
    for t in range(60):
        p1, p2 = random_law(J, t % 4), random_law(J, (t // 4) % 4)
        d = rng.uniform(-0.5, 0.5, J)
        lam = float(rng.choice([0.1, 0.4]))
        pr = np.exp(log_pmf(c1, p1))[i1.ravel()] * np.exp(log_pmf(c2, p2))[i2.ravel()]
        ell = ells(tot, J, d, lam)
        th = theta_of((n1 * p1 + n2 * p2) / n, J)
        ratio2 = max(ratio2, float(pr @ np.exp(ell) / (1 + lam * th) ** n))
        for a in ALPHAS:
            worst2[a] = max(worst2[a], float(pr[cov_lcb(ell, n, a, lam) > th].sum()) - a)
res["exact_two_laws_max_excess_over_alpha"] = {str(a): worst2[a] for a in ALPHAS}
res["exact_two_laws_max_expectation_ratio"] = ratio2

# ------------------------------------------------------------------ 3. simulation with 100 bins
def simulate(n, kind, reps=300, J=100, alpha=0.05, rho=0.1):
    over, over_var, over_adapt, pos, vals = 0, 0, 0, 0, []
    for _ in range(reps):
        pm = rng.dirichlet(np.ones(J) * (0.3 if kind == "sparse" else 5))
        base = rng.uniform(0.3, 0.9, J)
        if kind == "continuous":
            al, be = rng.uniform(0.5, 3, J), rng.uniform(0.5, 3, J)
            hm, hv = al / (al + be), al * be / ((al + be) ** 2 * (al + be + 1))
        else:
            hm = rng.uniform(0.2, 0.9, J)
            hv = hm * (1 - hm)
        room = np.minimum(base, 1 - base) / np.maximum(hm, 1 - hm)
        g = {"zero": 0.0, "negative": -0.5}.get(kind, 0.6) * room * (rng.uniform(0, 1, J) if kind != "zero" else 1)
        theta, V = float(pm @ (g * hv)), float(pm @ hv)

        def draw(size):
            b = rng.choice(J, size=size, p=pm)
            h = rng.beta(al[b], be[b]) if kind == "continuous" else (rng.uniform(size=size) < hm[b]).astype(float)
            c = (rng.uniform(size=size) < base[b] + g[b] * (h - hm[b])).astype(float)
            return b, c, h
        r = certificate(*draw(n), *draw(n), J, alpha, rho)
        over += r["theta_lcb"] > theta
        over_var += r["var_ucb"] < V
        over_adapt += r["adaptive"] > scale(rho, V) * abs(theta) + 1e-15
        pos += r["plain"] > 0
        vals.append(r["plain"] / (scale(rho) * theta) if theta > 0 else 0.0)
    return dict(n=n, kind=kind, reps=reps, theta_bound_above_truth=int(over), variance_bound_below_truth=int(over_var),
                adaptive_above_truth=int(over_adapt), positive=int(pos), median_ratio_to_truth=float(np.median(vals)))


res["simulation"] = [simulate(n, k) for n in (1000, 25000) for k in ("zero", "negative", "positive", "sparse", "continuous")]

# ------------------------------------------------------------------ 4. variance-adaptive bound, exact (one bin)
RHO_GRID = np.array([0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0])


def skewed_law(kind):
    """One bin, cells (C, H) = 00, 01, 10, 11, with H far from 1/2 so that the variance bound can act."""
    ph = rng.uniform(0.02, 0.25) if rng.uniform() < 0.5 else rng.uniform(0.75, 0.98)
    if kind == 0:                                   # C = H
        return np.array([1 - ph, 0.0, 0.0, ph])
    if kind == 1:                                   # strong positive dependence
        q1, q0 = rng.uniform(0.7, 1.0), rng.uniform(0.0, 0.3)
    elif kind == 2:                                 # independence: theta = 0
        q1 = q0 = rng.uniform(0.05, 0.95)
    else:                                           # negative dependence
        q1, q0 = rng.uniform(0.0, 0.3), rng.uniform(0.7, 1.0)
    return np.array([(1 - ph) * (1 - q0), ph * (1 - q1), (1 - ph) * q0, ph * q1])


def exact_adaptive(p, n, d, centre, lam, alpha, comp, ell=None):
    pr = np.exp(log_pmf(comp, p))
    ell = ells(comp, 1, np.array([d]), lam) if ell is None else ell
    L2 = np.maximum(cov_lcb(ell, n, 0.8 * alpha, lam), 0.0)
    nh = comp[:, 1] + comp[:, 3]
    vbar = np.minimum(0.25, (nh * (1 - centre) ** 2 + (n - nh) * centre ** 2) / n + np.sqrt(np.log(1 / (0.2 * alpha)) / (2 * n)))
    th, ph = theta_of(p, 1), p[1] + p[3]
    V = ph * (1 - ph)
    s_hat = np.minimum(1.0, np.sqrt(RHO_GRID[None, :] / vbar[:, None]))
    s_true = np.minimum(1.0, np.sqrt(RHO_GRID / V))
    bad = (s_hat * L2[:, None] > s_true[None, :] * abs(th) + 1e-12).any(1)
    return float(pr[bad].sum()), float(pr[vbar < V].sum()), float(pr[(L2 > 0) & (vbar < 0.25)].sum())


ad_excess, ad_var_excess, ad_active, ad_laws = -1.0, -1.0, 0.0, 0
for n, reps in ((60, 240), (120, 60)):
    comp = compositions(n, 4)
    for t in range(reps):
        p = skewed_law(t % 4)
        ph = p[1] + p[3]
        centre = float([ph, rng.uniform(0, 1), np.clip(ph + rng.normal(0, 0.05), 0, 1)][t % 3])
        d = float(np.clip((p[2] - p[1]) / 2 + rng.normal(0, 0.05) * (t % 2), -0.5, 0.5))
        lam = float(rng.choice([0.1, 0.4]))
        ell = ells(comp, 1, np.array([d]), lam)
        for a in ALPHAS:
            bad, low, act = exact_adaptive(p, n, d, centre, lam, a, comp, ell)
            ad_excess, ad_var_excess, ad_active = max(ad_excess, bad - a), max(ad_var_excess, low - 0.2 * a), max(ad_active, act)
        ad_laws += 1
res["exact_adaptive_laws"] = ad_laws
res["exact_adaptive_max_excess_over_alpha"] = ad_excess
res["exact_adaptive_variance_max_excess_over_its_level"] = ad_var_excess
res["exact_adaptive_max_probability_positive_with_scale_above_plain"] = ad_active


# ------------------------------------------------------------------ 5. size of the bound
def simulate_size(n, kind, reps=200, J=100, alpha=0.05, betas=(0.1, 0.5)):
    side_bad, below, slack = 0, {b: 0 for b in betas}, []
    for _ in range(reps):
        pm = rng.dirichlet(np.ones(J) * (0.3 if kind == "sparse" else 5))
        base, hm = rng.uniform(0.3, 0.9, J), rng.uniform(0.2, 0.9, J)
        g = 0.6 * np.minimum(base, 1 - base) / np.maximum(hm, 1 - hm) * rng.uniform(0, 1, J)

        def draw(size):
            b = rng.choice(J, size=size, p=pm)
            h = (rng.uniform(size=size) < hm[b]).astype(float)
            c = (rng.uniform(size=size) < base[b] + g[b] * (h - hm[b])).astype(float)
            return b, c, h
        bf, cf, hf = draw(n)
        d, _, m2 = fit_nuisance(bf, cf, hf, J)
        lam = lam_rule(n, alpha, m2)
        b, c, h = draw(n)
        L = cov_lcb(log_product(b, c, h, d, lam, J), n, alpha, lam)
        lo, up = sandwich(terms(b, c, h, d, J), n, alpha, lam)
        side_bad += (lo > L + 1e-9) or (L > up + 1e-9)
        # population values of theta_d and tau for this law and these offsets (cells 00, 01, 10, 11 of each bin)
        q1, q0 = base + g * (1 - hm), base - g * hm
        cell = np.stack([(1 - hm) * (1 - q0), hm * (1 - q1), (1 - hm) * q0, hm * q1], 1)
        u = np.array([0.0, 0.5, 0.5, 1.0])
        w = np.array([0.0, -0.5, 0.5, 0.0])
        var_u = (cell * u ** 2).sum(1) - (cell * u).sum(1) ** 2
        r = (w[None, :] - d[:, None]) ** 2
        theta_d = float(pm @ (var_u - (cell * r).sum(1)))
        tau = float(pm @ (var_u + (cell * r ** 2).sum(1)))
        rhs0 = theta_d - K_HI * lam * tau - np.log(1 / alpha) / (n * lam) - J / (4 * n)
        for be in betas:
            below[be] += L < rhs0 - np.sqrt(2 * np.log(1 / be) / n)
        slack.append(L - rhs0)
    return dict(n=n, kind=kind, reps=reps, sides_violated=int(side_bad), below_probability_statement={str(b): int(v) for b, v in below.items()},
                median_L_minus_statement_without_deviation_term=float(np.median(slack)))


res["size"] = [simulate_size(n, k) for n in (1000, 5000, 25000) for k in ("positive", "sparse")]



# ------------------------------------------------------------------ 6. fixed pool, labels of a uniform random subset
def exact_pool(rng, N, n, J=2, alphas=(0.05, 0.3, 0.7, 0.95)):
    from witness_nolabel import fit_unlabelled
    conf = rng.uniform(0.5, 1, N)
    kind = rng.integers(3)
    h = rng.integers(0, 2, N).astype(float)
    c = np.where(rng.random(N) < (0.9 if kind == 0 else 0.5), h, rng.integers(0, 2, N)).astype(float)    # kind 0: strong covariance
    if kind == 2:
        c = np.sort(c)[np.argsort(np.argsort(conf))]                                                      # correctness ordered by confidence
    fits = {o: fit_unlabelled(conf, h, n, 0.05, J, offset=o) for o in ("confidence", "zero")}             # from all rows, no labels
    b = to_bins(conf, fits["zero"]["edges"])
    q = bin_means(b, h, J, 0.5)
    theta = float(np.mean(c * (h - q[b])))                                                                # covariance of the pool
    cell = np.zeros((N, 4 * J))
    cell[np.arange(N), 4 * b + 2 * c.astype(int) + h.astype(int)] = 1
    counts = cell[np.array(list(itertools.combinations(range(N), n)))].sum(1)                             # every subset of size n
    worst_ratio, excess = 0.0, {a: -1.0 for a in alphas}
    for lam in (0.4, 0.1):
        ell = {o: ells(counts, J, fits[o]["d"], lam) for o in fits}
        worst_ratio = max(worst_ratio, max(float(np.exp(e).mean() / (1 + lam * theta) ** n) for e in ell.values()))
        for a in alphas:
            for o in fits:
                excess[a] = max(excess[a], float((cov_lcb(ell[o], n, a, lam) > theta + 1e-12).mean()) - a)
            both = np.maximum(cov_lcb(ell["confidence"], n, a / 2, lam), cov_lcb(ell["zero"], n, a / 2, lam))
            excess[a] = max(excess[a], float((both > theta + 1e-12).mean()) - a)
    return worst_ratio, excess


rng6 = np.random.default_rng(20270113)
pool_ratio, pool_excess, pools = 0.0, {}, 0
for N in (8, 10, 12, 14):
    for n in (N // 2 - 2, N // 2, N // 2 + 2):
        for _ in range(25):
            ratio, ex = exact_pool(rng6, N, n)
            pool_ratio = max(pool_ratio, ratio)
            pool_excess = {str(a): max(pool_excess.get(str(a), -1.0), v) for a, v in ex.items()}
            pools += 1
res["exact_pool_cases"] = pools
res["exact_pool_max_expectation_ratio"] = pool_ratio
res["exact_pool_max_excess_over_alpha"] = pool_excess

sim = res["simulation"]
checks = {
    "population_tilts": max(res["population_min_weight_violation"], res["population_bin_mass_max_abs"] - 1e-12,
                            res["population_budget_max_excess"], res["population_accuracy_move_max_abs"] - 1e-12) <= 1e-12,
    "population_below_exact_curves": res["population_bound_minus_exact_curve_max"] <= 1e-7 and res["population_bound_minus_sqrt_max"] <= 1e-12,
    "exact_coverage_iid": max(res["exact_iid_max_excess_over_alpha"].values()) <= 1e-9 and res["exact_iid_max_expectation_ratio"] <= 1 + 1e-9,
    "exact_coverage_two_laws": max(res["exact_two_laws_max_excess_over_alpha"].values()) <= 1e-9 and res["exact_two_laws_max_expectation_ratio"] <= 1 + 1e-9,
    "simulation_coverage": all(s["theta_bound_above_truth"] <= 0.05 * s["reps"] and s["adaptive_above_truth"] <= 0.05 * s["reps"] for s in sim),
    "simulation_null_never_positive": all(s["positive"] <= 0.05 * s["reps"] for s in sim if s["kind"] in ("zero", "negative")),
    "exact_adaptive_coverage": res["exact_adaptive_max_excess_over_alpha"] <= 1e-9 and res["exact_adaptive_variance_max_excess_over_its_level"] <= 1e-9,
    "size_sides": all(s["sides_violated"] == 0 for s in res["size"]),
    "size_probability_statement": all(v <= float(b) * s["reps"] for s in res["size"] for b, v in s["below_probability_statement"].items()),
    "exact_coverage_fixed_pool": max(res["exact_pool_max_excess_over_alpha"].values()) <= 1e-9 and res["exact_pool_max_expectation_ratio"] <= 1 + 1e-9,
}
res["checks"] = checks
(ROOT / "ext/witness_checks.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
sys.exit(0 if all(checks.values()) else 1)
