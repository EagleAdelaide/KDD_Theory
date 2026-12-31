"""Study N: natural targets. Splits every accuracy change into the part a
confidence-only estimator can see and the within-score part it cannot.

Usage: python code/run_N.py
Writes ext/results/N_pairs.csv (one row per checkpoint and target) and
N_readout.csv (readout-corrected estimate, ImageNetV2 and ImageNet-Sketch).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import (atc_threshold, balanced_groups, cell_counts, ks_distance, quantile_edges,
                       roles, to_bins)
from pipeline import PRIMARY, ROOT, SEED, SRC, load_penultimate, load_scalars

OUT = ROOT / "ext/results"
NAT = SRC / "natural_shift/cache"
E3 = SRC / "empirical_extension/e3_revised_natural_shift/cache"
JS = (100, 20, 50, 200)
rng = np.random.default_rng(20261229)


def pair_rows():
    files = sorted(NAT.glob("*__full.npz")) + [NAT / "imagenet_r__imagenet_r.npz", NAT / "imagenet_a__imagenet_a.npz"]
    rows = []
    for model in PRIMARY:
        sc = load_scalars(model)
        conf, correct = sc["confidence"].astype(float), sc["correct"].astype(float)
        accP, confP = correct.mean(), conf.mean()
        tau = atc_threshold(conf, correct)
        curves = {}
        for J in JS:
            e = quantile_edges(conf, J)
            b = to_bins(conf, e)
            curves[J] = (e, np.bincount(b, weights=correct, minlength=J) / np.bincount(b, minlength=J))
        for f in files:
            d = np.load(f)
            meta = json.loads(str(d["meta"]))
            t = d[f"{model}__conf"].astype(float)
            c = d[f"{model}__correct"].astype(float)
            n = len(t)
            r = dict(model=model, target=meta["domain"], dataset=meta["dataset"],
                     severity=meta["severity"], n=n, acc_source=accP, acc_target=c.mean(),
                     ks=ks_distance(conf, t), AC=t.mean(), DoC=accP - (confP - t.mean()),
                     ATC=float(np.mean(t >= tau)))
            for J in JS:
                e, mu = curves[J]
                tb = to_bins(t, e)
                tr = mu[tb].mean()
                r[f"TRANSFER_{J}"] = tr
                r[f"I_{J}"] = c.mean() - tr
                if J == 100:
                    r["V"] = tr - accP
                    r["D"] = c.mean() - accP
                    ref = float(np.mean(mu[tb] * (1 - mu[tb])))
                    r["refinement_target"] = ref
                    r["rho_min"] = (c.mean() - tr) ** 2 / ref
                    # bootstrap of the target images over the (bin, correct) table
                    code = tb * 2 + c.astype(int)
                    cnt = np.bincount(code, minlength=2 * J)
                    draw = rng.multinomial(n, cnt / n, size=1000)
                    val = np.repeat(mu, 2)
                    cor = np.tile([0.0, 1.0], J)
                    Ib = draw @ (cor - val) / n
                    r["I_lo"], r["I_hi"] = np.quantile(Ib, [0.025, 0.975])
            rows.append(r)
        print("pairs", model, flush=True)
    return pd.DataFrame(rows)


def readout_rows(J=20, m=5, K=8):
    rows = []
    for model in PRIMARY:
        sc = load_scalars(model)
        conf, correct = sc["confidence"].astype(float), sc["correct"].astype(float)
        pen = load_penultimate(model)
        for f in range(5):
            fit, rate, ev = roles(f)
            fi = np.sort(fit)
            pca = PCA(n_components=50, random_state=SEED).fit(np.asarray(pen[fi], np.float32))

            def feats(cf, mg, en, pn):
                red = np.concatenate([pca.transform(np.asarray(pn[a:a + 5000], np.float32))
                                      for a in range(0, pn.shape[0], 5000)])
                return np.column_stack([cf, mg, en, red])
            Xs = feats(conf, sc["margin"], sc["entropy"], pen)
            scaler = StandardScaler().fit(Xs[fi])
            Xs = scaler.transform(Xs)
            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(Xs[fit], correct[fit].astype(int))
            score = clf.predict_proba(Xs)[:, 1]
            assign = balanced_groups(score[fit], conf[fit], J, m, K)
            br, gr, _ = assign(score[rate], conf[rate])
            nr, kr = cell_counts(br, gr, correct[rate], J, K)
            theta = kr / np.maximum(nr, 1)
            mu = kr.sum(1) / nr.sum(1)
            p = nr / nr.sum(1, keepdims=True)
            for ds in ("imagenetv2", "imagenet_sketch"):
                z = np.load(E3 / ds / f"{model}.npz")
                tp = np.load(E3 / ds / f"{model}__penultimate.npy", mmap_mode="r")
                Xt = scaler.transform(feats(z["confidence"], z["margin"], z["entropy"], tp))
                st = clf.predict_proba(Xt)[:, 1]
                tc = z["correct"].astype(float)
                bt, gt, _ = assign(st, z["confidence"].astype(float))
                nt, _ = cell_counts(bt, gt, tc, J, K)
                qb = nt.sum(1) / nt.sum()
                q = nt / np.maximum(nt.sum(1, keepdims=True), 1)
                t20 = float(qb @ mu)
                tR = float((nt / nt.sum() * theta).sum())
                with np.errstate(divide="ignore", invalid="ignore"):
                    rho_b = np.where(p > 0, p * (q / p - 1) ** 2, 0).sum(1)
                rows.append(dict(model=model, target=ds, fold=f, acc_target=tc.mean(),
                                 TRANSFER_20=t20, READOUT=tR, I_20=tc.mean() - t20,
                                 I_R=tc.mean() - tR, rho_obs=float(qb @ rho_b)))
        print("readout", model, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pair_rows().to_csv(OUT / "N_pairs.csv", index=False)
    if E3.exists():          # needs target features, which the compact package does not ship
        readout_rows().to_csv(OUT / "N_readout.csv", index=False)
    else:
        print("target features not found: N_readout.csv left as shipped")
    print("done")
