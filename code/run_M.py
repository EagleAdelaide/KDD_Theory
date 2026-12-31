"""Study M: which statistic to monitor next to the confidence.

For each candidate statistic R the grouping variance of R inside score levels
(GL_R, from labelled source data) is the amount by which logging R shrinks the
squared blind-spot coefficient. The study compares five candidates on the
source and checks the corrected accuracy estimate on two natural targets.

Usage: python code/run_M.py [n_workers]
Writes ext/results/M_source.csv and M_targets.csv.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import balanced_groups, cell_counts, debiased_G, pooled_curve, roles
from pipeline import (PRIMARY, ROOT, SEED, SRC, load_logits, load_penultimate, load_scalars,
                      plug_in, tables)

OUT = ROOT / "ext/results"
E3 = SRC / "empirical_extension/e3_revised_natural_shift/cache"
J, M_, K = 20, 5, 8
STATS = ["entropy", "margin", "learned", "partner", "both"]
TARGETS = ["imagenetv2", "imagenet_sketch"]


def partner_prob(logits, pred, chunk=5000):
    out = np.empty(len(pred))
    for a in range(0, len(pred), chunk):
        z = np.asarray(logits[a:a + chunk], np.float64)
        lp = z - logsumexp(z, axis=1, keepdims=True)
        out[a:a + chunk] = np.exp(lp[np.arange(len(z)), pred[a:a + chunk]])
    return out


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def unit(model):
    partner = PRIMARY[(PRIMARY.index(model) + 1) % len(PRIMARY)]
    sc = load_scalars(model)
    conf, correct = sc["confidence"].astype(float), sc["correct"].astype(float)
    pen = load_penultimate(model)
    pp = partner_prob(load_logits(partner), sc["predicted_class"].astype(int))
    tgt = {}
    for ds in TARGETS:
        z = np.load(E3 / ds / f"{model}.npz")
        tgt[ds] = dict(conf=z["confidence"].astype(float), margin=z["margin"].astype(float),
                       entropy=z["entropy"].astype(float), correct=z["correct"].astype(float),
                       pen=np.load(E3 / ds / f"{model}__penultimate.npy", mmap_mode="r"),
                       pp=partner_prob(np.load(E3 / ds / f"{partner}__logits.npy", mmap_mode="r"),
                                       z["predicted"].astype(int)))
    src_rows, tgt_rows = [], []
    for f in range(5):
        fit, rate, ev = roles(f)
        fi = np.sort(fit)
        pca = PCA(n_components=50, random_state=SEED).fit(np.asarray(pen[fi], np.float32))

        def feats(cf, mg, en, pn, extra=None):
            red = np.concatenate([pca.transform(np.asarray(pn[a:a + 5000], np.float32))
                                  for a in range(0, pn.shape[0], 5000)])
            cols = [cf, mg, en, red] + ([extra] if extra is not None else [])
            return np.column_stack(cols)
        scores_s, scores_t = {}, {ds: {} for ds in TARGETS}
        scores_s["entropy"], scores_s["margin"], scores_s["partner"] = -sc["entropy"], sc["margin"], pp
        for ds in TARGETS:
            scores_t[ds]["entropy"] = -tgt[ds]["entropy"]
            scores_t[ds]["margin"] = tgt[ds]["margin"]
            scores_t[ds]["partner"] = tgt[ds]["pp"]
        for name, extra in (("learned", False), ("both", True)):
            Xs = feats(conf, sc["margin"], sc["entropy"], pen, logit(pp) if extra else None)
            scaler = StandardScaler().fit(Xs[fi])
            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
            clf.fit(scaler.transform(Xs[fit]), correct[fit].astype(int))
            scores_s[name] = clf.predict_proba(scaler.transform(Xs))[:, 1]
            for ds in TARGETS:
                t = tgt[ds]
                Xt = feats(t["conf"], t["margin"], t["entropy"], t["pen"], logit(t["pp"]) if extra else None)
                scores_t[ds][name] = clf.predict_proba(scaler.transform(Xt))[:, 1]
        for name in STATS:
            s = np.asarray(scores_s[name], float)
            tb = tables(conf, s, correct, fit, rate, ev, J, M_, K)
            T, Pk, Pb = plug_in(tb)
            gdeb = debiased_G(tb["nr"], tb["kr"], np.array(Pk))
            val, W = pooled_curve(T, Pk, Pb, 0.1, -1, return_weights=True)
            w = np.array(W)[tb["be"], tb["ge"]]
            w = w / w.mean()
            src_rows.append(dict(model=model, partner=partner, stat=name, fold=f,
                                 GL_debiased=float((Pb / Pb.sum()) @ gdeb),
                                 **{"real_0.1": float(np.average(correct[ev], weights=w) - correct[ev].mean())}))
            assign = balanced_groups(s[fit], conf[fit], J, M_, K)
            nr, kr = tb["nr"], tb["kr"]
            theta = np.where(nr > 0, kr / np.maximum(nr, 1), (kr.sum(1) / nr.sum(1))[:, None])
            mu = kr.sum(1) / nr.sum(1)
            for ds in TARGETS:
                t = tgt[ds]
                bt, gt, _ = assign(np.asarray(scores_t[ds][name], float), t["conf"])
                nt, _ = cell_counts(bt, gt, t["correct"], J, K)
                acc = t["correct"].mean()
                tgt_rows.append(dict(model=model, stat=name, fold=f, target=ds,
                                     I_20=acc - float(nt.sum(1) / nt.sum() @ mu),
                                     I_R=acc - float((nt / nt.sum() * theta).sum())))
    print(model, flush=True)
    return src_rows, tgt_rows


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    S, T = [], []
    with Pool(nw) as pool:
        for a, b in pool.map(unit, PRIMARY):
            S += a
            T += b
    pd.DataFrame(S).to_csv(OUT / "M_source.csv", index=False)
    pd.DataFrame(T).to_csv(OUT / "M_targets.csv", index=False)
    print("done")
