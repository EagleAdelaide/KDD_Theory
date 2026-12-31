"""Study P: choosing among second models (protocol amendment 4).

For each primary classifier, each of the five other primary classifiers is a
candidate second model; the statistic is the candidate's softmax probability of
the class the classifier predicts. Source: noise-corrected grouping loss of the
statistic inside confidence levels. Targets: ImageNetV2, ImageNet-Sketch and the
75 ImageNet-C domains: within-score part before and after the correction.

Usage: python code/run_P.py [n_workers]
Writes ext/results/P_source.csv and P_targets.csv.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blindspot import balanced_groups, cell_counts, debiased_G, roles
from pipeline import PRIMARY, ROOT, SRC, load_logits, load_scalars, plug_in, tables
from run_M import partner_prob

OUT = ROOT / "ext/results"
E3 = SRC / "empirical_extension/e3_revised_natural_shift/cache"
INC = ROOT / "cache_inc"
J, M_, K = 20, 5, 8


def target_dirs():
    d = {"imagenetv2": E3 / "imagenetv2", "imagenet_sketch": E3 / "imagenet_sketch"}
    d.update({p.name: p for p in sorted(INC.iterdir()) if (p / "integrity.json").exists()})
    return d


def unit(model):
    sc = load_scalars(model)
    conf, correct, pred = sc["confidence"].astype(float), sc["correct"].astype(float), sc["predicted_class"].astype(int)
    dirs = target_dirs()
    tgt = {}
    for name, d in dirs.items():
        z = np.load(d / f"{model}.npz")
        tgt[name] = (z["confidence"].astype(float), z["correct"].astype(float), z["predicted"].astype(int))
    src_rows, tgt_rows = [], []
    for cand in PRIMARY:
        if cand == model:
            continue
        cs = load_scalars(cand)
        s = partner_prob(load_logits(cand), pred)
        st = {name: partner_prob(np.load(d / f"{cand}__logits.npy", mmap_mode="r"), tgt[name][2]) for name, d in dirs.items()}
        for f in range(5):
            fit, rate, ev = roles(f)
            tb = tables(conf, s, correct, fit, rate, ev, J, M_, K)
            _, Pk, Pb = plug_in(tb)
            gdeb = debiased_G(tb["nr"], tb["kr"], np.array(Pk))
            src_rows.append(dict(model=model, candidate=cand, fold=f, GL_debiased=float((Pb / Pb.sum()) @ gdeb),
                                 cand_acc=float(cs["correct"].mean()),
                                 agree=float((cs["predicted_class"] == pred).mean())))
            assign = balanced_groups(s[fit], conf[fit], J, M_, K)
            nr, kr = tb["nr"], tb["kr"]
            theta = np.where(nr > 0, kr / np.maximum(nr, 1), (kr.sum(1) / nr.sum(1))[:, None])
            mu = kr.sum(1) / nr.sum(1)
            for name in dirs:
                tc, tcorr, _ = tgt[name]
                bt, gt, _ = assign(st[name], tc)
                nt, _ = cell_counts(bt, gt, tcorr, J, K)
                acc = tcorr.mean()
                tgt_rows.append(dict(model=model, candidate=cand, fold=f, target=name,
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
    pd.DataFrame(S).to_csv(OUT / "P_source.csv", index=False)
    pd.DataFrame(T).to_csv(OUT / "P_targets.csv", index=False)
    print("done")
