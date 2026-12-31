"""Shared pipeline: cached model outputs -> readout scores -> cell tables -> estimates."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from blindspot import (RHO_GRID, accuracy_lcb, atc_threshold, balanced_groups, cell_counts,
                       debiased_G, ks_distance, pooled_curve, quantile_edges, to_bins)

ROOT = Path(__file__).resolve().parents[1]
# Cached outputs of the public checkpoints (set BLINDSPOT_CACHE to relocate).
# root of the cached model outputs (layout in README.md); the package ships a compact subset
SRC = Path(os.environ.get("BLINDSPOT_CACHE", Path(__file__).resolve().parents[1] / "model_outputs"))
PRIMARY = ["resnet50_v1", "resnet50_v2", "convnext_tiny", "vit_b_16", "swin_t", "efficientnet_b0"]
EXTRA = ["densenet201", "resnext50_32x4d", "regnetx_040", "mobilenetv3_large_100",
         "deit_small_p16", "xcit_small_12_p16", "poolformer_s24", "maxvit_tiny", "resmlp_12",
         "mvitv2_tiny", "convmixer_768_32", "pvt_v2_b2"]
ALL = PRIMARY + EXTRA
SEED = 20270214
CACHE = ROOT / "cache"


def model_dir(model):
    sub = "multiarch_fragility/cache" if model in PRIMARY else "architecture_breadth/cache"
    return SRC / sub / model


def load_scalars(model):
    return dict(np.load(model_dir(model) / "scalars.npz"))


def load_logits(model):
    return np.load(model_dir(model) / "logits.npy", mmap_mode="r")


def load_penultimate(model):
    return np.load(model_dir(model) / "penultimate.npy", mmap_mode="r")


def softmax_stats(logits, T=1.0, chunk=5000):
    """confidence, top-two margin, entropy, predicted class of softmax(logits / T)."""
    n = logits.shape[0]
    conf, mar, ent, pred = (np.empty(n), np.empty(n), np.empty(n), np.empty(n, int))
    for a in range(0, n, chunk):
        z = np.asarray(logits[a:a + chunk], np.float64) / T
        lp = z - logsumexp(z, axis=1, keepdims=True)
        p = np.exp(lp)
        top2 = np.partition(p, -2, axis=1)[:, -2:]
        conf[a:a + chunk] = top2[:, 1]
        mar[a:a + chunk] = top2[:, 1] - top2[:, 0]
        ent[a:a + chunk] = -(p * lp).sum(1)
        pred[a:a + chunk] = p.argmax(1)
    return conf, mar, ent, pred


def fit_temperature(logits, labels, idx, chunk=5000):
    idx = np.sort(idx)
    z = np.asarray(logits[idx], np.float64)
    y = np.asarray(labels)[idx]

    def nll(logT):
        zz = z / np.exp(logT)
        return float(np.mean(logsumexp(zz, axis=1) - zz[np.arange(len(y)), y]))
    r = minimize_scalar(nll, bounds=(-3, 3), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(r.x))


def readout_features(model, state, fit_idx, tag):
    """Standardised [confidence, margin, entropy, PCA-50] for all images.

    PCA and scaler are fitted on the fitting set and use no label; the
    temperature of state 'ts' uses the fitting labels. Cached on disk.
    """
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"feat_{model}_{state}_{tag}.npz"
    if f.exists():
        d = np.load(f)
        return d["X"], d["conf"], float(d["T"])
    sc = load_scalars(model)
    if state == "raw":
        conf, mar, ent, T = sc["confidence"], sc["margin"], sc["entropy"], 1.0
    else:
        logits = load_logits(model)
        T = fit_temperature(logits, sc["ground_truth"], fit_idx)
        conf, mar, ent, _ = softmax_stats(logits, T)
    pen = load_penultimate(model)
    fi = np.sort(fit_idx)
    pca = PCA(n_components=50, random_state=SEED).fit(np.asarray(pen[fi], np.float32))
    red = np.concatenate([pca.transform(np.asarray(pen[a:a + 5000], np.float32))
                          for a in range(0, pen.shape[0], 5000)])
    X = np.column_stack([conf, mar, ent, red])
    X = StandardScaler().fit(X[fi]).transform(X).astype(np.float32)
    np.savez(f, X=X, conf=conf, T=T)
    return X, conf, T


def readout_score(X, correct, fit_idx):
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
    clf.fit(X[fit_idx], np.asarray(correct)[fit_idx].astype(int))
    return clf.predict_proba(X)[:, 1]


def tables(conf, score, correct, fit, rate, ev, J, m, K):
    """Cell counts on the rate and evaluation sets for a partition fitted on `fit`."""
    assign = balanced_groups(score[fit], conf[fit], J, m, K)
    br, gr, fr = assign(score[rate], conf[rate])
    be, ge, fe = assign(score[ev], conf[ev])
    nr, kr = cell_counts(br, gr, correct[rate], J, K)
    ne, ke = cell_counts(be, ge, correct[ev], J, K)
    return dict(nr=nr, kr=kr, ne=ne, ke=ke, be=be, ge=ge, fe=fe, br=br, gr=gr, fr=fr)


def plug_in(tb):
    """Cell rates from the rate set (bin rate if a cell is empty), shares from the evaluation set."""
    nr, kr, ne = tb["nr"], tb["kr"], tb["ne"]
    binrate = kr.sum(1) / np.maximum(nr.sum(1), 1)
    t = np.where(nr > 0, kr / np.maximum(nr, 1), binrate[:, None])
    Pb = ne.sum(1)
    keep = Pb > 0
    Pk = np.where(keep[:, None], ne, 1.0)
    return [t[b] for b in range(len(Pb))], [Pk[b] for b in range(len(Pb))], Pb


def estimates(tb):
    T, Pk, Pb = plug_in(tb)
    w = Pb / Pb.sum()
    g_plug = np.array([(p / p.sum()) @ (t - (p / p.sum()) @ t) ** 2 for t, p in zip(T, Pk)])
    g_deb = debiased_G(tb["nr"], tb["kr"], np.array(Pk))
    out = {"GL_plugin": float(w @ g_plug), "GL_debiased": float(w @ g_deb)}
    for rho in RHO_GRID:
        out[f"up_{rho}"] = pooled_curve(T, Pk, Pb, rho, +1)
        out[f"down_{rho}"] = pooled_curve(T, Pk, Pb, rho, -1)
    return out


def stress(tb, conf_ev, correct_ev, conf_rate, correct_rate, rhos=(0.03, 0.1, 0.3, 1.0), Jt=100):
    """Freeze the optimal downward weights, then score them on the evaluation labels."""
    T, Pk, Pb = plug_in(tb)
    be, ge = tb["be"], tb["ge"]
    tau = atc_threshold(conf_rate, correct_rate)
    edges = quantile_edges(conf_rate, Jt)
    brate = to_bins(conf_rate, edges)
    mu = np.bincount(brate, weights=correct_rate, minlength=Jt) / np.maximum(np.bincount(brate, minlength=Jt), 1)
    bev = to_bins(conf_ev, edges)
    out = {}
    for rho in rhos:
        val, W = pooled_curve(T, Pk, Pb, rho, -1, return_weights=True)
        w = np.array(W)[be, ge]
        w = w / w.mean()
        out[f"pred_{rho}"] = -val
        out[f"real_{rho}"] = float(np.average(correct_ev, weights=w) - correct_ev.mean())
        out[f"ks_{rho}"] = ks_distance(conf_ev, conf_ev, w)
        out[f"ac_{rho}"] = float(np.average(conf_ev, weights=w) - conf_ev.mean())
        out[f"atc_{rho}"] = float(np.average(conf_ev >= tau, weights=w) - np.mean(conf_ev >= tau))
        q = np.bincount(bev, weights=w, minlength=Jt) / w.sum()
        p = np.bincount(bev, minlength=Jt) / len(bev)
        out[f"transfer_{rho}"] = float((q - p) @ mu)
        out[f"ess_{rho}"] = float(w.sum() ** 2 / (w @ w) / len(w))
    return out


def certificate(conf, score, correct, fit, other, J, m, K, rhos=RHO_GRID):
    assign = balanced_groups(score[fit], conf[fit], J, m, K)
    b, g, _ = assign(score[other], conf[other])
    n, k = cell_counts(b, g, correct[other], J, K)
    out = {}
    for rho in rhos:
        out[f"lcb_down_{rho}"] = accuracy_lcb(n, k, rho, -1)
        out[f"lcb_up_{rho}"] = accuracy_lcb(n, k, rho, +1)
    return out, (n, k)
