"""Study C: an independent dataset (Camelyon17-WILDS, protocol amendment 5).

Source: held-out patches of the three training hospitals. Targets: the two
other hospitals. Repeats, with the settings fixed in the amendment, the split
of the accuracy change (Study N), the exact stress test (Study S4), the
correction by additional statistics (Study M) and, without predictions, the
selection among second models (Study P).

Usage: python code/run_C.py [n_workers]
Reads cache_cam/outputs/ (written by camelyon_train.py). With the logits only
(as shipped in the package) the split of the accuracy change is recomputed and
the two files that need penultimate features are left as they are.
Writes ext/results/C_models.csv, C_pairs.csv, C_source.csv, C_targets.csv.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import (atc_threshold, balanced_groups, cell_counts, debiased_G, ks_distance, pooled_curve,
                       quantile_edges, to_bins)
from pipeline import ROOT, SEED, plug_in, tables

OUT = ROOT / "ext/results"
CAM = ROOT / "cache_cam/outputs"
MODELS = ["resnet50_v1", "resnet50_v2", "densenet121", "efficientnet_b0", "convnext_tiny", "swin_t"]
TARGETS = {"hospital_1": 3, "hospital_2": 2}
J, M_, K = 20, 5, 4
MIN_ACC = 0.90


def load(model):
    z = np.load(CAM / f"{model}.npz")
    lg = z["logits"].astype(np.float64)
    pred = lg.argmax(1)
    s = np.abs(lg[:, 1] - lg[:, 0])                     # logit difference: monotone in the confidence
    return dict(logits=lg, pred=pred, s=s, conf=expit(s), correct=(pred == z["y"]).astype(float), split=z["split"])


def usable():
    ok = []
    for m in MODELS:
        if (CAM / f"{m}.npz").exists():
            d = load(m)
            if d["correct"][d["split"] == 1].mean() >= MIN_ACC:
                ok.append(m)
    return ok


def roles_c(f, n):
    p = np.random.default_rng(20270214 + f).permutation(n)
    a, b = int(0.4 * n), int(0.8 * n)
    return p[:a], p[a:b], p[b:]


def prob_of(logits, pred):
    lp = logits - logsumexp(logits, axis=1, keepdims=True)
    return np.exp(lp[np.arange(len(pred)), pred])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def exact_stress(tb, cell_rate, s_ev, c_ev, rho):
    """Worst weights per (fine bin, group) with every fine-bin mass fixed; applied to the evaluation labels."""
    fe, ge = tb["fe"], tb["ge"]
    nf, _ = cell_counts(fe, ge, c_ev, J * M_, K)
    Pb = nf.sum(1)
    T = [cell_rate[j // M_] for j in range(J * M_)]
    Pk = [nf[j] if Pb[j] > 0 else np.ones(K) for j in range(J * M_)]
    _, W = pooled_curve(T, Pk, Pb, rho, -1, return_weights=True)
    w = np.array(W)[fe, ge]
    w = w / w.mean()
    m0 = np.bincount(fe, minlength=J * M_) / len(fe)
    m1 = np.bincount(fe, weights=w, minlength=J * M_) / w.sum()
    return float(np.average(c_ev, weights=w) - c_ev.mean()), float(np.abs(m1 - m0).max()), ks_distance(s_ev, s_ev, w)


def pairs(models):
    rng = np.random.default_rng(20261230)
    rows = []
    for model in models:
        d = load(model)
        src = d["split"] == 1
        s, conf, correct = d["s"][src], d["conf"][src], d["correct"][src]
        accP, confP = correct.mean(), conf.mean()
        tau = atc_threshold(conf, correct)
        for name, code in TARGETS.items():
            t = d["split"] == code
            ts, tconf, c = d["s"][t], d["conf"][t], d["correct"][t]
            n = len(c)
            r = dict(model=model, target=name, n=n, acc_source=accP, acc_target=c.mean(), ks=ks_distance(conf, tconf),
                     AC=tconf.mean(), DoC=accP - (confP - tconf.mean()), ATC=float(np.mean(tconf >= tau)))
            for JJ in (100, 20):
                e = quantile_edges(s, JJ)
                b = to_bins(s, e)
                mu = np.bincount(b, weights=correct, minlength=JJ) / np.maximum(np.bincount(b, minlength=JJ), 1)
                tb = to_bins(ts, e)
                tr = mu[tb].mean()
                r[f"TRANSFER_{JJ}"], r[f"I_{JJ}"] = tr, c.mean() - tr
                if JJ == 100:
                    r["V"], r["D"] = tr - accP, c.mean() - accP
                    ref = float(np.mean(mu[tb] * (1 - mu[tb])))
                    r["rho_min"] = (c.mean() - tr) ** 2 / ref if ref > 0 else np.nan
                    cnt = np.bincount(tb * 2 + c.astype(int), minlength=2 * JJ)
                    draw = rng.multinomial(n, cnt / n, size=1000)
                    Ib = draw @ (np.tile([0.0, 1.0], JJ) - np.repeat(mu, 2)) / n
                    r["I_lo"], r["I_hi"] = np.quantile(Ib, [0.025, 0.975])
            rows.append(r)
    return pd.DataFrame(rows)


def unit(args):
    model, models = args
    d = load(model)
    src = np.flatnonzero(d["split"] == 1)
    tgt = {name: np.flatnonzero(d["split"] == code) for name, code in TARGETS.items()}
    s, correct, pred = d["s"], d["correct"], d["pred"]
    pen = np.load(CAM / f"{model}__penultimate.npy", mmap_mode="r")
    others = {m: prob_of(load(m)["logits"], pred) for m in models if m != model}
    fixed = models[(models.index(model) + 1) % len(models)]
    src_rows, tgt_rows = [], []
    for f in range(5):
        fit, rate, ev = (src[i] for i in roles_c(f, len(src)))
        pca = PCA(n_components=50, random_state=SEED).fit(np.asarray(pen[np.sort(fit)], np.float32))
        red = np.concatenate([pca.transform(np.asarray(pen[a:a + 8192], np.float32)) for a in range(0, len(s), 8192)])
        stats = {}
        for name, extra in (("learned", None), ("both", logit(others[fixed]))):
            X = np.column_stack([s, red] + ([extra] if extra is not None else []))
            X = StandardScaler().fit(X[fit]).transform(X)
            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(X[fit], correct[fit].astype(int))
            stats[name] = clf.predict_proba(X)[:, 1]
        stats["partner"] = others[fixed]
        for m, p in others.items():
            stats[f"second:{m}"] = p
        for name, r in stats.items():
            tb = tables(s, r, correct, fit, rate, ev, J, M_, K)
            _, Pk, Pb = plug_in(tb)
            nr, kr = tb["nr"], tb["kr"]
            mu = kr.sum(1) / np.maximum(nr.sum(1), 1)
            theta = np.where(nr > 0, kr / np.maximum(nr, 1), mu[:, None])
            row = dict(model=model, stat=name, fold=f,
                       GL_debiased=float((Pb / Pb.sum()) @ debiased_G(nr, kr, np.array(Pk))), min_rate=float(nr.min()))
            if not name.startswith("second:"):
                for rho in (0.1, 1.0):
                    real, dev, ks = exact_stress(tb, theta, s[ev], correct[ev], rho)
                    row[f"real_{rho}"], row[f"dev_{rho}"], row[f"ks_{rho}"] = real, dev, ks
            src_rows.append(row)
            assign = balanced_groups(r[fit], s[fit], J, M_, K)
            for tname, ix in tgt.items():
                bt, gt, _ = assign(r[ix], s[ix])
                nt, _ = cell_counts(bt, gt, correct[ix], J, K)
                acc = correct[ix].mean()
                tgt_rows.append(dict(model=model, stat=name, fold=f, target=tname,
                                     I_20=acc - float(nt.sum(1) / nt.sum() @ mu),
                                     I_R=acc - float((nt / nt.sum() * theta).sum())))
    print(model, flush=True)
    return src_rows, tgt_rows


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    info = pd.DataFrame([json.loads((CAM / f"{m}.json").read_text()) for m in MODELS if (CAM / f"{m}.json").exists()])
    models = usable()
    info["included"] = info.model.isin(models)
    info.drop(columns=["gpu"]).to_csv(OUT / "C_models.csv", index=False)
    print("included", models)
    pairs(models).to_csv(OUT / "C_pairs.csv", index=False)
    if not all((CAM / f"{m}__penultimate.npy").exists() for m in models):
        print("penultimate features not found: C_source.csv and C_targets.csv left as shipped")
        sys.exit(0)
    S, T = [], []
    with Pool(nw) as pool:
        for a, b in pool.map(unit, [(m, models) for m in models]):
            S += a
            T += b
    pd.DataFrame(S).to_csv(OUT / "C_source.csv", index=False)
    pd.DataFrame(T).to_csv(OUT / "C_targets.csv", index=False)
    print("done")
