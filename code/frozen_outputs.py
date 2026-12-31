"""Stored outputs of the two income models, so that results do not depend on the library version.

python code/frozen_outputs.py   fits the logistic regression and the boosted trees of run_T.py on
the training half of the California sample and writes
  ext/frozen/income_ca.npz       probability of the positive class on the other half (float64), labels
  ext/frozen/income_states.npz   the same for each of the 50 other populations (float32), labels
income_ca() and income_state() read these files; without the files income_ca() fits the models.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "ext/frozen"
DATA = ROOT / "data/acs_income"
STATES = sorted(p.stem for p in DATA.glob("*.npz") if p.stem != "ca")
NAMES = ("logistic", "boosting")


def _run_T():
    argv, sys.argv = sys.argv, [sys.argv[0], str(DATA)]             # run_T reads its data folder from the command line
    import run_T
    sys.argv = argv
    return run_T


def _fit():
    T = _run_T()
    X, y = T.load("ca")
    perm = np.random.default_rng(T.SEED).permutation(len(y))
    tr, rest = perm[: int(0.5 * len(y))], perm[int(0.5 * len(y)):]
    models = T.make_models()
    for model in models.values():
        model.fit(X[tr], y[tr])
    return T, models, X[rest], y[rest]


def _triple(p1, y):
    """Confidence, correctness and predicted class, as in run_W.py."""
    pred = (p1 >= 0.5).astype(int)
    return np.maximum(p1, 1 - p1), (pred == y).astype(float), pred


def income_ca():
    f = FROZEN / "income_ca.npz"
    if f.exists():
        z = np.load(f)
        return {k: _triple(z[k], z["y"].astype(int)) for k in NAMES}
    _, models, X, y = _fit()
    return {k: _triple(models[k].predict_proba(X)[:, 1], y) for k in NAMES}


def income_state(st):
    z = np.load(FROZEN / "income_states.npz")
    y = z[f"{st}_y"].astype(int)
    return {k: _triple(z[f"{st}_{k}"].astype(np.float64), y) for k in NAMES}


if __name__ == "__main__":
    T, models, X, y = _fit()
    FROZEN.mkdir(exist_ok=True)
    np.savez_compressed(FROZEN / "income_ca.npz", y=y.astype(np.int8), **{k: models[k].predict_proba(X)[:, 1] for k in NAMES})
    out = {}
    for st in STATES:
        Xs, ys = T.load(st)
        out[f"{st}_y"] = ys.astype(np.int8)
        for k in NAMES:
            out[f"{st}_{k}"] = models[k].predict_proba(Xs)[:, 1].astype(np.float32)
    np.savez_compressed(FROZEN / "income_states.npz", **out)
    print("wrote", len(STATES), "populations,", sum(len(out[f"{s}_y"]) for s in STATES), "rows")
