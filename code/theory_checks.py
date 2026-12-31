"""Numerical checks of the theoretical statements of the paper.

Run:  python code/theory_checks.py      (CPU, about a minute)
Writes ext/theory_checks.json; exits non-zero if any check fails.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import (accuracy_lcb, grouping_variance, level_profile, local_limit,
                       pooled_curve)

rng = np.random.default_rng(20261229)
ROOT = Path(__file__).resolve().parents[1]
res = {}


def random_table(J, K):
    Pb = rng.dirichlet(np.ones(J) * 3)
    Pk = [rng.dirichlet(np.ones(K) * 2) for _ in range(J)]
    T = [rng.uniform(0.05, 0.98, K) for _ in range(J)]
    return T, Pk, Pb


def slsqp_pooled(T, Pk, Pb, rho, score_fixed=True):
    J, K = len(T), len(T[0])
    t = np.concatenate(T)
    mass = np.concatenate([Pb[b] * Pk[b] for b in range(J)])
    cons = [{"type": "ineq", "fun": lambda w: rho - mass @ (w - 1) ** 2}]
    for b in range(J):
        sl = slice(b * K, (b + 1) * K)
        cons.append({"type": "eq", "fun": lambda w, sl=sl, b=b: Pk[b] @ w[sl] - 1})
    best = -np.inf
    for _ in range(6):
        w0 = np.clip(1 + 0.1 * rng.standard_normal(J * K), 0, None)
        r = minimize(lambda w: -(mass @ ((w - 1) * t)), w0, constraints=cons,
                     bounds=[(0, None)] * (J * K), method="SLSQP",
                     options={"maxiter": 500, "ftol": 1e-13})
        if r.success:
            best = max(best, -r.fun)
    return best


# 1. pooled solver against a generic constrained optimiser ------------------
err = []
for _ in range(60):
    J, K = rng.integers(2, 5), rng.integers(2, 5)
    T, Pk, Pb = random_table(J, K)
    rho = float(rng.choice([0.01, 0.05, 0.2, 1.0, 3.0]))
    a = pooled_curve(T, Pk, Pb, rho)
    b = slsqp_pooled(T, Pk, Pb, rho)
    err.append(abs(a - b))
res["pooled_solver_vs_slsqp_max_abs"] = float(np.max(err))

# 2. local law: value = sqrt(rho * GL) up to rho_loc, strictly below it after ----
gap_in, gap_out = [], []
for _ in range(200):
    T, Pk, Pb = random_table(rng.integers(2, 6), rng.integers(2, 6))
    GL, _ = grouping_variance(T, Pk, Pb)
    lim = local_limit(T, Pk, Pb, +1)
    for frac in (0.1, 0.5, 1.0):
        gap_in.append(abs(pooled_curve(T, Pk, Pb, frac * lim) - np.sqrt(frac * lim * GL)))
    gap_out.append(np.sqrt(2 * lim * GL) - pooled_curve(T, Pk, Pb, 2 * lim))
res["local_law_max_abs_inside"] = float(np.max(gap_in))
res["local_law_min_shortfall_outside"] = float(np.min(gap_out))

# 3. general covariate shift: accuracy = transfer estimate + within-score term ---
dev = []
for _ in range(200):
    nS, nX = 4, 5                       # score levels, input types per level
    P = rng.dirichlet(np.ones(nS * nX)).reshape(nS, nX)
    eta = rng.uniform(0, 1, (nS, nX))
    r = rng.gamma(2.0, 1.0, (nS, nX))
    r /= (P * r).sum()                  # density ratio of an arbitrary covariate shift
    Q = P * r
    PS, QS = P.sum(1), Q.sum(1)
    muP = (P * eta).sum(1) / PS
    muQ = (Q * eta).sum(1) / QS
    m = QS / PS                         # score-marginal density ratio
    rt = r / m[:, None]                 # within-score density ratio
    Z = eta - muP[:, None]
    delta = ((P / PS[:, None]) * (rt - 1) * Z).sum(1)
    rho_s = ((P / PS[:, None]) * (rt - 1) ** 2).sum(1)
    G = ((P / PS[:, None]) * Z ** 2).sum(1)
    accQ = (Q * eta).sum()
    transfer = QS @ muP
    dev.append(max(np.max(np.abs(muQ - muP - delta)), abs(accQ - transfer - QS @ delta)))
    assert np.all(np.abs(delta) <= np.sqrt(rho_s * G) + 1e-12)
    assert abs(accQ - transfer) <= np.sqrt((QS @ rho_s) * (QS @ G)) + 1e-12
res["covariate_shift_identity_max_abs"] = float(np.max(dev))

# 4. minimax: the two extreme shifts share every score-only observable -------
worst = []
for _ in range(100):
    T, Pk, Pb = random_table(3, 4)
    rho = 0.2
    up, Wu = pooled_curve(T, Pk, Pb, rho, +1, True)
    dn, Wd = pooled_curve(T, Pk, Pb, rho, -1, True)
    # both keep bin masses
    for W in (Wu, Wd):
        assert max(abs(Pk[b] @ W[b] - 1) for b in range(3)) < 1e-9
    worst.append((up + dn) / 2)         # no estimator can beat half the width
res["minimax_half_width_mean"] = float(np.mean(worst))

# 5. Pythagoras on the local range: F_B^2 = F_{B,R}^2 + rho * H_R -------------
d5 = []
for _ in range(200):
    K, n_in = 4, 3                       # groups, input types per group
    p_in = rng.dirichlet(np.ones(K * n_in))
    eta = rng.uniform(0.2, 0.9, K * n_in)
    grp = np.repeat(np.arange(K), n_in)
    pk = np.bincount(grp, weights=p_in)
    th = np.bincount(grp, weights=p_in * eta) / pk
    GP = p_in @ (eta - p_in @ eta) ** 2
    GR = pk @ (th - pk @ th) ** 2
    HR = GP - GR
    rho = 0.5 * min(GP / (eta - p_in @ eta).min() ** 2, GR / (th - pk @ th).min() ** 2)
    FB = level_profile(eta, p_in, rho)[0]
    FBR = level_profile(th, pk, rho)[0]
    d5.append(abs(FB ** 2 - FBR ** 2 - rho * HR))
res["pythagoras_local_max_abs"] = float(np.max(d5))

# 6. score-balanced groups: pooling fine bins is a restriction ----------------
viol = []
for _ in range(100):
    m, K = 4, 3
    pf = rng.dirichlet(np.ones(m) * 5)           # fine-bin masses inside one coarse bin
    th = rng.uniform(0.1, 0.95, (m, K))          # cell rates (fine bin, group)
    pk = np.full(K, 1 / K)                       # identical shares in every fine bin
    coarse_t = pf @ th                           # pooled group rates
    rho = float(rng.choice([0.05, 0.3, 1.0]))
    pooled = level_profile(coarse_t, pk, rho)[0]
    fine = pooled_curve([th[j] for j in range(m)], [pk] * m, pf, rho)
    viol.append(pooled - fine)
res["balanced_pooling_max_excess"] = float(np.max(viol))

# 7. certificate: never above the truth when all intervals hold; coverage ------
cover, ratio = [], []
for rep in range(400):
    J, K = 6, 4
    T, Pk, Pb = random_table(J, K)
    N = 20000
    nb = rng.multinomial(N, Pb)
    n = np.array([rng.multinomial(nb[b], Pk[b]) for b in range(J)]).astype(float)
    k = rng.binomial(n.astype(int), np.array(T)).astype(float)
    for rho in (0.1, 1.0):
        truth = pooled_curve(T, Pk, Pb, rho, -1)
        lcb = accuracy_lcb(n, k, rho, -1)
        cover.append(lcb <= truth + 1e-12)
        ratio.append(lcb / truth)
res["lcb_coverage"] = float(np.mean(cover))
res["lcb_over_truth_median"] = float(np.median(ratio))

# 8. any budget: identification interval, concavity, midpoint (Theorem 2.3) ---
viol_int, viol_conc, viol_bound, gain_mid, end_err = [], [], [], [], []
for _ in range(200):
    J, K = rng.integers(2, 5), rng.integers(2, 6)
    T, Pk, Pb = random_table(J, K)
    Pbn = Pb / Pb.sum()
    GL = sum(Pbn[b] * (Pk[b] @ (T[b] - Pk[b] @ T[b]) ** 2) for b in range(J))
    r1, r2 = np.sort(rng.uniform(0.01, 3.0, 2))
    for d in (+1, -1):
        f1, f2, fm = (pooled_curve(T, Pk, Pb, r, d) for r in (r1, r2, (r1 + r2) / 2))
        viol_conc.append((f1 + f2) / 2 - fm)
        viol_conc.append(f1 - f2)
        viol_bound.append(f2 - np.sqrt(r2 * GL))
    rho = float(rng.choice([0.05, 0.3, 1.0, 3.0]))
    Fp, Wp = pooled_curve(T, Pk, Pb, rho, +1, return_weights=True)
    Fm, Wm = pooled_curve(T, Pk, Pb, rho, -1, return_weights=True)
    move = lambda W: sum(Pbn[b] * (Pk[b] @ ((np.asarray(W[b]) - 1) * T[b])) for b in range(J))
    cost = lambda W: sum(Pbn[b] * (Pk[b] @ (np.asarray(W[b]) - 1) ** 2) for b in range(J))
    end_err += [abs(move(Wp) - Fp), abs(move(Wm) + Fm)]
    for _ in range(20):          # feasible tilts: mixtures of the two extremes and random directions
        lam = rng.uniform()
        W = [lam * np.asarray(Wp[b]) + (1 - lam) * np.asarray(Wm[b]) for b in range(J)]
        assert cost(W) <= rho + 1e-9
        viol_int.append(max(move(W) - Fp, -Fm - move(W)))
        Z = [rng.standard_normal(K) for b in range(J)]
        D = [z - Pk[b] @ z for b, z in enumerate(Z)]
        s = min(1 / max(1e-12, max(-d.min() for d in D)), np.sqrt(rho / cost([1 + d for d in D])))
        W = [1 + s * d for d in D]
        viol_int.append(max(move(W) - Fp, -Fm - move(W)))
    gain_mid.append(max(Fp, Fm) - (Fp + Fm) / 2)
res["interval_max_violation"] = float(np.max(viol_int))
res["interval_endpoint_max_abs"] = float(np.max(end_err))
res["curve_concavity_max_violation"] = float(np.max(viol_conc))
res["curve_sqrt_bound_max_violation"] = float(np.max(viol_bound))
res["midpoint_risk_reduction_max"] = float(np.max(gain_mid))

# 9. Range of attainment (Section 2.4): a level with eta in {0, 1}, each with probability 1/2, has GL = 1/4;
#    the square-root bound is attained up to rho = 1 = 4 GL and not beyond. A level without grouping loss gives zero.
ex = [level_profile([0.0, 1.0], [0.5, 0.5], r)[0] - np.sqrt(r * 0.25) for r in (0.25, 0.5, 1.0)]
res["example_attained_max_abs"] = float(np.max(np.abs(ex)))
res["example_shortfall_beyond"] = float(np.sqrt(2.0 * 0.25) - level_profile([0.0, 1.0], [0.5, 0.5], 2.0)[0])
res["example_zero_grouping_loss"] = float(level_profile([0.7, 0.7], [0.5, 0.5], 1.0)[0])

checks = {
    "attainment_range": res["example_attained_max_abs"] < 1e-9 and res["example_shortfall_beyond"] > 0.1
                        and res["example_zero_grouping_loss"] == 0.0,
    "interval": res["interval_max_violation"] < 1e-7 and res["interval_endpoint_max_abs"] < 1e-7,
    "curve_shape": res["curve_concavity_max_violation"] < 1e-7 and res["curve_sqrt_bound_max_violation"] < 1e-7,
    "midpoint": min(gain_mid) > -1e-12,
    "pooled_solver": res["pooled_solver_vs_slsqp_max_abs"] < 1e-5,
    "local_law_inside": res["local_law_max_abs_inside"] < 1e-7,
    "local_law_outside": res["local_law_min_shortfall_outside"] > 0,
    "covariate_identity": res["covariate_shift_identity_max_abs"] < 1e-12,
    "pythagoras": res["pythagoras_local_max_abs"] < 1e-10,
    "balanced_pooling": res["balanced_pooling_max_excess"] < 1e-9,
    "lcb_coverage": res["lcb_coverage"] >= 0.95,
}
res["checks"] = checks
(ROOT / "ext").mkdir(exist_ok=True)
(ROOT / "ext/theory_checks.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
sys.exit(0 if all(checks.values()) else 1)
