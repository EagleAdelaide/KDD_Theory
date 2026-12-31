"""Turns the result files into the numbers, tables and figures of the paper.

Usage: python code/make_paper_assets.py [--recompute-fig1] [--no-fig1]
Reads ext/results/*.csv and ext/results/fig1_data.npz (--recompute-fig1 rebuilds the latter from model outputs).
Writes paper/generated/*.tex and paper/figs/*.pdf. No number in the paper is typed by hand.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from blindspot import level_profile, quantile_edges, to_bins

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "ext/results"
GEN = ROOT / "paper/generated"
FIG = ROOT / "paper/figs"
GEN.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
COL_W, TEXT_W = 241.147 / 72.27, 506.295 / 72.27
BLUE, ORANGE, GREY, GREEN, PURPLE = "#0072B2", "#D55E00", "#555555", "#009E73", "#CC79A7"
PRIMARY = ["resnet50_v1", "resnet50_v2", "convnext_tiny", "vit_b_16", "swin_t", "efficientnet_b0"]
NAMES = {"resnet50_v1": "ResNet-50 (v1 weights)", "resnet50_v2": "ResNet-50 (v2 weights)",
         "convnext_tiny": "ConvNeXt-T", "vit_b_16": "ViT-B/16", "swin_t": "Swin-T",
         "efficientnet_b0": "EfficientNet-B0", "densenet201": "DenseNet-201",
         "resnext50_32x4d": "ResNeXt-50", "regnetx_040": "RegNetX-4GF",
         "mobilenetv3_large_100": "MobileNetV3-L", "deit_small_p16": "DeiT-S",
         "xcit_small_12_p16": "XCiT-S12", "poolformer_s24": "PoolFormer-S24",
         "maxvit_tiny": "MaxViT-T", "resmlp_12": "ResMLP-12", "mvitv2_tiny": "MViTv2-T",
         "convmixer_768_32": "ConvMixer-768/32", "pvt_v2_b2": "PVTv2-B2"}
macros = {}
preds = []          # (id, statement, outcome text, held)


def M(name, value):
    assert name.isalpha(), name
    macros[name] = value


def pp(x, d=1):
    v = f"{100 * x:.{d}f}"
    return v[1:] if float(v) == 0 and v.startswith("-") else v


def pc(x):
    """A share as a whole percentage, without a negative zero."""
    v = f"{100 * x:.0f}"
    return "0" if v == "-0" else v


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5,
                         "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(FIG / name, metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    plt.close(fig)


style()
# ------------------------------------------------------------------ Study S
F = pd.read_csv(R / "S_folds.csv")
C = pd.read_csv(R / "S_cert.csv")
S3 = pd.read_csv(R / "S3_ci.csv")
ST = pd.read_csv(R / "S_stress.csv")
main = F[(F.J == 20) & (F.K == 8)]
gl = main.groupby(["model", "state", "m"]).GL_debiased.mean().unstack("m")
acc = main[main.m == 5].groupby(["model", "state"]).acc.mean()
raw5 = gl.xs("raw", level="state")[5]
ratio = (gl[5] / gl[1]).xs("raw", level="state")
M("SratioMedian", f"{ratio.median():.2f}")
M("SratioMin", f"{ratio.min():.2f}")
M("SratioCount", str(int((ratio >= 0.5).sum())))
preds.append(("S2a", "noise-corrected $\\mathrm{GL}^{R}$ with $m=5$ is at least half of its $m=1$ value for at least 15 of 18 classifiers as released",
              f"{int((ratio >= 0.5).sum())} of 18; median ratio {ratio.median():.2f}", (ratio >= 0.5).sum() >= 15))
cm = C[(C.J == 20) & (C.K == 8) & (C.m == 5)]
cert = cm.pivot_table(index=["model", "state"], columns="arm", values="lcb_down_1.0")
both = (cert[0] > 0) & (cert[1] > 0)
nraw, nts = int(both.xs("raw", level="state").sum()), int(both.xs("ts", level="state").sum())
M("CertRaw", str(nraw))
M("CertTs", str(nts))
M("CertMax", pp(cert.xs("raw", level="state").min(axis=1).max(), 2))
preds.append(("S2b", "the cell-wise bound at $\\rho=1$ is positive in both arms for at least 9 of 18 classifiers as released, and for fewer after temperature scaling",
              f"{nraw} of 18 raw, {nts} of 18 scaled", nraw >= 9 and nts < nraw))
s3 = S3.groupby(["model", "rho"]).agg(pred=("predicted", "mean"), real=("realised", "mean"),
                                     se=("hi", lambda x: 0.0)).reset_index()
se = S3.assign(v=((S3.hi - S3.lo) / 3.92) ** 2).groupby(["model", "rho"]).v.sum().pow(0.5).div(5).reset_index(name="se")
s3 = s3.drop(columns="se").merge(se, on=["model", "rho"])
s3["lo"], s3["hi"] = s3.real - 1.96 * s3.se, s3.real + 1.96 * s3.se
r01 = s3[s3.rho == 0.1].set_index("model")
r1 = s3[s3.rho == 1.0].set_index("model")
loc = np.sqrt(0.1 * raw5.clip(lower=0))
ks = ST[ST.m == 5][["ks_0.03", "ks_0.1", "ks_0.3", "ks_1.0"]]
M("KSmax", f"{ks.max().max():.4f}")
M("StressMaxTenth", pp(-r01.real.min()))
M("StressMinTenth", pp(-r01.real.max(), 2))
M("StressMaxOne", pp(-r1.real.min()))
M("StressMedTenth", pp(-r01.real.median(), 2))
M("StressCIexcl", str(int((r01.hi < 0).sum())))
M("StressRatioMed", f"{(r01.real.abs() / loc).median():.2f}")
stm = ST[ST.m == 5].groupby("model").mean(numeric_only=True)
est_move = max(stm[c].abs().max() for c in ("ac_0.1", "atc_0.1", "transfer_0.1"))
M("EstMoveMax", pp(est_move, 2))
preds.append(("S3a", "the realised change is negative for all 18 classifiers at $\\rho=0.1$ and $\\rho=1$, and at least half of $\\sqrt{\\rho\\,\\mathrm{GL}^{R}}$ for at least 15 of 18 at $\\rho=0.1$",
              f"negative for 18 and 18; at least half for {int((r01.real.abs() >= 0.5 * loc).sum())} of 18",
              (r01.real < 0).all() and (r1.real < 0).all() and (r01.real.abs() >= 0.5 * loc).sum() >= 15))
preds.append(("S3b", "the KS distance between reweighted and unweighted confidences is at most 0.01 for all 18 at $\\rho\\le1$",
              f"largest value over checkpoints, folds and budgets {ks.max().max():.4f}", ks.max().max() <= 0.01))
okc = min(int((stm[c].abs() <= 0.2 * stm["real_0.1"].abs()).sum()) for c in ("ac_0.1", "atc_0.1", "transfer_0.1"))
preds.append(("S3c", "under the same weights AC, DoC, ATC and TRANSFER each move by at most 20\\% of the realised change for at least 15 of 18 classifiers",
              f"{okc} of 18 for every estimator; largest move {pp(est_move, 2)} points", okc >= 15))
c1 = pd.read_csv(R / "S1_control.csv").groupby("m").mean(numeric_only=True)
c1z = pd.read_csv(R / "S1_control.csv").groupby("m").lcb_down_1.apply(lambda x: (x == 0).mean())
M("CtrlCoarse", f"{1e4 * c1.GL_debiased[1]:.2f}")
M("CtrlBalanced", f"{1e4 * c1.GL_debiased[5]:.2f}")
M("CtrlPopCoarse", f"{1e4 * c1.GL_population[1]:.2f}")
M("CtrlPopBalanced", f"{1e4 * c1.GL_population[5]:.2f}")
M("CtrlPlug", f"{1e4 * c1.GL_plugin[5]:.1f}")
M("CtrlRatio", f"{c1.GL_debiased[5] / c1.GL_debiased[1]:.2f}")
preds.append(("S1", "with no within-score heterogeneity, the noise-corrected $\\mathrm{GL}^{R}$ with $m=5$ is below a tenth of its $m=1$ value, and the cell-wise bound is zero in at least 99\\% of repetitions",
              f"ratio of means {c1.GL_debiased[5] / c1.GL_debiased[1]:.2f} (population ratio 0.04); bound zero in {100 * c1z.min():.0f}\\%",
              c1.GL_debiased[5] / c1.GL_debiased[1] < 0.1 and c1z.min() >= 0.99))

# reliability upper bound (refinement term) needs the per-checkpoint curves: stored by Study N for the primaries
N = pd.read_csv(R / "N_pairs.csv")

# Table 1: source side, six primary checkpoints and a summary of the twelve others
WV = pd.read_csv(R / "W_val.csv")
wfix = WV[WV.probe == "fixed"].groupby("model")[["plain_0.1", "adaptive_0.1"]].min()
rows = []
for mname in PRIMARY:
    rows.append(f"{NAMES[mname]} & {pp(acc[(mname, 'raw')])} & {pp(np.sqrt(max(raw5[mname], 0)))} & "
                f"{pp(wfix['plain_0.1'][mname], 2)} & {pp(wfix['adaptive_0.1'][mname], 2)} & "
                f"${pp(r01.real[mname], 2)}\\pm{pp((r01.hi[mname] - r01.lo[mname]) / 2, 2)}$ & "
                f"${pp(r1.real[mname], 1)}$ \\\\")
extra = [m for m in raw5.index if m not in PRIMARY]
e = lambda s: f"{pp(np.median(s))} ({pp(np.min(s))}--{pp(np.max(s))})"
rows.append("\\midrule")
xs = {"acc": [acc[(m, 'raw')] for m in extra], "gl": [np.sqrt(max(raw5[m], 0)) for m in extra],
      "cert": [wfix['plain_0.1'][m] for m in extra], "cert2": [wfix['adaptive_0.1'][m] for m in extra], "s01": [r01.real[m] for m in extra], "s1": [r1.real[m] for m in extra]}
for lab_, fn in (("12 others: median", np.median), ("\\quad minimum", np.min), ("\\quad maximum", np.max)):
    rows.append(f"{lab_} & {pp(fn(xs['acc']))} & {pp(fn(xs['gl']))} & {pp(fn(xs['cert']), 2)} & {pp(fn(xs['cert2']), 2)} & "
                f"${pp(fn(xs['s01']), 2)}$ & ${pp(fn(xs['s1']), 1)}$ \\\\")
(GEN / "table_source.tex").write_text("\n".join(rows) + "\n")

# appendix table: all 18 checkpoints, both states
rows = []
for mname in PRIMARY + extra:
    for stt in ("raw", "ts"):
        g1, g5 = gl.loc[(mname, stt), 1], gl.loc[(mname, stt), 5]
        c0, c1_ = cert.loc[(mname, stt), 0], cert.loc[(mname, stt), 1]
        tail = (f"${pp(r01.real[mname], 2)}$ & ${pp(r1.real[mname], 2)}$" if stt == "raw" else "-- & --")
        rows.append(f"{NAMES[mname] if stt == 'raw' else ''} & {'released' if stt == 'raw' else 'scaled'} & {pp(acc[(mname, stt)])} & "
                    f"{1e3 * g1:.2f} & {1e3 * g5:.2f} & {pp(c0, 2)} & {pp(c1_, 2)} & {tail} \\\\")
(GEN / "table_source_all.tex").write_text("\n".join(rows) + "\n")

# sensitivity to J, m, K (raw, median over 18 checkpoints)
rows = []
for (J, m, K) in [(20, 5, 8), (20, 1, 8), (20, 2, 8), (20, 10, 8), (20, 5, 2), (20, 5, 4), (10, 5, 8), (40, 5, 8)]:
    sub = F[(F.J == J) & (F.m == m) & (F.K == K) & (F.state == "raw")].groupby("model").GL_debiased.mean()
    cc = C[(C.J == J) & (C.m == m) & (C.K == K) & (C.state == "raw")].pivot_table(index="model", columns="arm", values="lcb_down_1.0")
    rows.append(f"{J} & {m} & {K} & {J * m} & {1e3 * sub.median():.2f} & {pp(np.sqrt(sub.clip(lower=0)).median())} & {int(((cc[0] > 0) & (cc[1] > 0)).sum())} \\\\")
(GEN / "table_sens.tex").write_text("\n".join(rows) + "\n")

# ------------------------------------------------------------------ Study K
KT = pd.read_csv(R / "K_truth.csv")
KD = pd.read_csv(R / "K_draws.csv")
k5, k1 = KD[KD.m == 5], KD[KD.m == 1]
cover = float((k5["lcb_down_1.0"] <= k5["cert_true_down_1.0"] + 1e-12).mean())
kr = np.sqrt(k5.GL_debiased.clip(lower=0)) / np.sqrt(k5.GL_true)
kp = np.sqrt(k5.GL_plugin) / np.sqrt(k5.GL_true)
KT["cross"] = 1 - KT.GL_exact / KT.GL_100
kg = k5.groupby(["student", "teacher"]).agg(GL_true=("GL_true", "mean"), GL_deb=("GL_debiased", "mean")).reset_index().merge(KT, on=["student", "teacher"])
kg["capture"] = kg.GL_true / kg.GL_100
kmm = k5.merge(k1, on=["student", "teacher", "seed"], suffixes=("_5", "_1"))
k3b = (kmm.GL_true_5 / kmm.GL_true_1).median()
k5rho = spearmanr(kg.GL_deb, kg.GL_exact).statistic
M("KCover", f"{100 * cover:.0f}")
M("KRatio", f"{kr.median():.2f}")
M("KRatioLo", f"{kr.quantile(0.25):.2f}")
M("KRatioHi", f"{kr.quantile(0.75):.2f}")
M("KPlug", f"{kp.median():.2f}")
M("KCross", f"{100 * KT.cross.max():.1f}")
M("KCapLo", f"{100 * kg.capture.min():.0f}")
M("KCapHi", f"{100 * kg.capture.max():.0f}")
M("KCapBelowTen", str(int((kg.capture < 0.1).sum())))
M("KRank", f"{k5rho:.2f}")
M("KBal", f"{k3b:.2f}")
M("KLcbShare", f"{100 * (k5['lcb_down_1.0'] > 0).mean():.0f}")
M("KLcbTight", f"{100 * (k5['lcb_down_1.0'] / k5['cert_true_down_1.0']).median():.1f}")
preds += [
    ("K1", "the cell-wise bound at $\\rho=1$ is at or below the true restricted curve in at least 95\\% of the 240 cases", f"{100 * cover:.0f}\\%", cover >= 0.95),
    ("K2", "the noise-corrected $\\sqrt{\\mathrm{GL}^{R}}$ is within 10\\% of the truth in the median case; the uncorrected plug-in is above it",
     f"median ratio {kr.median():.2f}; plug-in {kp.median():.2f}", 0.9 <= kr.median() <= 1.1 and kp.median() > 1),
    ("K3", "the cross-score share of the 100-bin grouping loss is at most 5\\% for all twelve pairs", f"largest share {100 * KT.cross.max():.1f}\\%", KT.cross.max() <= 0.05),
    ("K3b", "true $\\mathrm{GL}^{R}$ with $m=5$ is at least 70\\% of its value with $m=1$ (median)", f"{100 * k3b:.0f}\\%", k3b >= 0.7),
    ("K4", "the learned statistic captures between 10\\% and 60\\% of the 100-bin grouping loss for all twelve pairs",
     f"{100 * kg.capture.min():.0f}\\% to {100 * kg.capture.max():.0f}\\%; below 10\\% for {int((kg.capture < 0.1).sum())} of 12", kg.capture.min() >= 0.1 and kg.capture.max() <= 0.6),
    ("K5", "estimated $\\mathrm{GL}^{R}$ and the exact grouping loss have Spearman correlation at least 0.6 over the twelve pairs", f"{k5rho:.2f}", k5rho >= 0.6),
]
rows = []
for _, r in kg.sort_values(["teacher", "student"]).iterrows():
    rows.append(f"{NAMES[r.student]} & {NAMES[r.teacher]} & {pp(r.acc_world)} & {1e3 * r.GL_exact:.1f} & {1e3 * r.GL_100:.1f} & "
                f"{1e3 * r.GL_true:.2f} & {1e3 * r.GL_deb:.2f} & {100 * r.capture:.0f} & {pp(r['oracle_down_0.1'])} \\\\")
(GEN / "table_known.tex").write_text("\n".join(rows) + "\n")

# ------------------------------------------------------------------ Study N and T
nat = N[N.dataset.isin(["imagenet_c", "imagenetv2", "imagenet_sketch"])].copy()
neg, pos = float((nat.I_hi < 0).mean()), float((nat.I_lo > 0).mean())
errs = {e: (nat[e] - nat.acc_target).abs() for e in ("AC", "DoC", "ATC", "TRANSFER_100")}
atc_rho = spearmanr(errs["ATC"], nat.I_100.abs()).statistic
v2 = nat[nat.dataset == "imagenetv2"]
M("NPairs", str(len(nat)))
M("NNeg", f"{100 * neg:.0f}")
M("NPos", f"{100 * pos:.0f}")
M("NPosCount", str(int((nat.I_lo > 0).sum())))
M("NMedI", pp(nat.I_100.abs().median()))
M("NVtwoLo", pp(v2.I_100.abs().min()))
M("NVtwoHi", pp(v2.I_100.abs().max()))
M("NVtwoTotal", pp(-v2.D.mean()))
M("NVtwoWithin", pp(-v2.I_100.mean()))
M("NVtwoShare", f"{100 * (v2.I_100.mean() / v2.D.mean()):.0f}")
M("NRhoMed", f"{nat.rho_min.median():.3f}")
M("NRhoVtwo", f"{v2.rho_min.median():.3f}")
M("NRhoSketch", f"{nat[nat.dataset == 'imagenet_sketch'].rho_min.median():.2f}")
M("NAtcRank", f"{atc_rho:.2f}")
for e, k in (("AC", "NErrAC"), ("DoC", "NErrDoC"), ("ATC", "NErrATC"), ("TRANSFER_100", "NErrTR")):
    M(k, pp(errs[e].median()))
posp, negp = nat[nat.I_100 > 0], nat[nat.I_100 <= 0]
M("NAtcWhenPos", pp((posp.ATC - posp.acc_target).abs().mean()))
M("NTrWhenPos", pp((posp.TRANSFER_100 - posp.acc_target).abs().mean()))
M("NAtcWhenNeg", pp((negp.ATC - negp.acc_target).abs().mean()))
M("NTrWhenNeg", pp((negp.TRANSFER_100 - negp.acc_target).abs().mean()))
M("NPosPairs", str(len(posp)))
for J in (20, 200):
    M("NMedIJ" + {20: "twenty", 200: "twohundred"}[J], pp(nat[f"I_{J}"].abs().median()))
NR = pd.read_csv(R / "N_readout.csv").groupby(["model", "target"])[["I_20", "I_R"]].mean()
NR["removed"] = 1 - NR.I_R.abs() / NR.I_20.abs()
M("NRemMed", f"{100 * NR.removed.median():.0f}")
M("NRemMax", f"{100 * NR.removed.max():.0f}")
M("NRemAbove", str(int((NR.removed > 0.25).sum())))
preds += [
    ("N1", "the within-score part is significantly negative in at least 70\\% of the 462 pairs and significantly positive in at most 5\\%",
     f"negative in {100 * neg:.0f}\\%, positive in {100 * pos:.0f}\\%", neg >= 0.7 and pos <= 0.05),
    ("N2", "its median absolute size is at least 2 points, and at least 3 points for all six classifiers on ImageNetV2",
     f"median {pp(nat.I_100.abs().median())}; ImageNetV2 {pp(v2.I_100.abs().min())} to {pp(v2.I_100.abs().max())}", nat.I_100.abs().median() >= 0.02 and v2.I_100.abs().min() >= 0.03),
    ("N3", "the absolute error of ATC and the size of the within-score part have Spearman correlation at least 0.7; the median errors of AC and DoC are at least the median within-score part",
     f"correlation {atc_rho:.2f}; AC {pp(errs['AC'].median())}, DoC {pp(errs['DoC'].median())} against {pp(nat.I_100.abs().median())}",
     atc_rho >= 0.7 and errs["AC"].median() >= nat.I_100.abs().median() and errs["DoC"].median() >= nat.I_100.abs().median()),
    ("N4", "the median implied budget lies between 0.001 and 0.3", f"{nat.rho_min.median():.3f}", 0.001 <= nat.rho_min.median() <= 0.3),
    ("N5", "the correction by the learned statistic removes at most 25\\% of the within-score part for all twelve pairs",
     f"median {100 * NR.removed.median():.0f}\\%, largest {100 * NR.removed.max():.0f}\\% ({int((NR.removed > 0.25).sum())} pair above 25\\%)", NR.removed.max() <= 0.25),
]
TT = pd.read_csv(R / "T_targets.csv")
TR = pd.read_csv(R / "T_readouts.csv")
TS = pd.read_csv(R / "T_source.csv")
TP = pd.read_csv(R / "T_partner.csv")
t1 = TT.groupby("model").I_100.apply(lambda x: (x.abs() >= 0.01).mean())
_a = TR.assign(aR=TR.I_R.abs(), a20=TR.I_20.abs()).groupby(["model", "readout"])[["aR", "a20"]].mean()
red = (1 - _a.aR / _a.a20).unstack("readout")
within = TR.bins_within.sum() / TR.bins_checked.sum()
rho_obs = TR[TR.readout == "learned"].groupby("model").rho_obs.median()
_b = TP.assign(aR=TP.I_R.abs(), a20=TP.I_20.abs()).groupby("model")[["aR", "a20"]].mean()
pred_red = 1 - _b.aR / _b.a20
for mdl, tag in (("logistic", "Lr"), ("boosting", "Gb")):
    g = TT[TT.model == mdl]
    M(f"T{tag}Share", f"{100 * t1[mdl]:.0f}")
    M(f"T{tag}Within", pp(-g.I_100.mean()))
    M(f"T{tag}Visible", pp(-g.V.mean()))
    M(f"T{tag}Total", pp(-g.D.mean()))
    M(f"T{tag}Neg", f"{100 * (g.I_hi < 0).mean():.0f}")
    M(f"T{tag}Red", pc(red.loc[mdl, 'learned']))
    M(f"T{tag}GL", f"{1e3 * TS[(TS.model == mdl) & (TS.readout == 'learned')].GL_debiased.iloc[0]:.2f}")
    M(f"T{tag}Cert", pp(TS[(TS.model == mdl) & (TS.readout == 'learned')]['lcb_down_1.0'].iloc[0], 2))
    M(f"T{tag}Partner", pc(pred_red[mdl]))
    M(f"T{tag}Acc", pp(g.acc_source.iloc[0]))
    M(f"T{tag}AtcErr", pp((g.ATC - g.acc_target).abs().mean()))
    M(f"T{tag}TrErr", pp((g.TRANSFER_100 - g.acc_target).abs().mean()))
preds += [
    ("T1", "the within-score part is at least 1 point for at least half of the 50 targets, for both models",
     f"{100 * t1['logistic']:.0f}\\% and {100 * t1['boosting']:.0f}\\% of targets", t1.min() >= 0.5),
    ("T2", "the correction by the learned statistic lowers the mean absolute error of TRANSFER by at least 20\\% for both models",
     f"{pc(red.loc['logistic', 'learned'])}\\% and {pc(red.loc['boosting', 'learned'])}\\%", red["learned"].min() >= 0.2),
    ("T3", "the observed composition part is within the source curve at the observed budget in at least 95\\% of (target, bin) pairs",
     f"{100 * within:.0f}\\%", within >= 0.95),
    ("T4", "the median observed budget along the learned statistic lies between 0.001 and 0.3",
     f"{rho_obs['logistic']:.3f} and {rho_obs['boosting']:.3f}", 0.001 <= rho_obs.min() and rho_obs.max() <= 0.3),
]

# Table 2: natural shifts
def nat_row(label, g, icol="I_100", tcol="TRANSFER_100"):
    return (f"{label} & {len(g)} & ${pp(g.D.mean())}$ & ${pp(g.V.mean())}$ & ${pp(g[icol].mean())}$ & "
            f"{100 * (g.I_hi < 0).mean():.0f} & {pp((g.AC - g.acc_target).abs().mean())} & "
            f"{pp((g.DoC - g.acc_target).abs().mean())} & {pp((g.ATC - g.acc_target).abs().mean())} & "
            f"{pp((g[tcol] - g.acc_target).abs().mean())} & {g.rho_min.median():.3f} \\\\")
rows = []
for sev in range(1, 6):
    rows.append(nat_row(f"ImageNet-C, severity {sev}", nat[(nat.dataset == "imagenet_c") & (nat.severity == sev)]))
rows.append(nat_row("ImageNetV2", v2))
rows.append(nat_row("ImageNet-Sketch", nat[nat.dataset == "imagenet_sketch"]))
rows.append("\\midrule")
rows.append(nat_row("Income, logistic regression", TT[TT.model == "logistic"]))
rows.append(nat_row("Income, gradient boosting", TT[TT.model == "boosting"]))
(GEN / "table_natural.tex").write_text("\n".join(rows) + "\n")
expl = N[N.dataset.isin(["imagenet_r", "imagenet_a"])].groupby("dataset")[["D", "V", "I_100"]].mean()
(GEN / "table_explore.tex").write_text("\n".join(
    f"{ {'imagenet_r': 'ImageNet-R', 'imagenet_a': 'ImageNet-A'}[d]} & ${pp(r.D)}$ & ${pp(r.V)}$ & ${pp(r.I_100)}$ \\\\" for d, r in expl.iterrows()) + "\n")
rows = []
for mdl in ("logistic", "boosting"):
    for ro in ("learned", "sex", "age", "education", "worker"):
        s = TS[(TS.model == mdl) & (TS.readout == ro)].iloc[0]
        g = TR[(TR.model == mdl) & (TR.readout == ro)]
        rows.append(f"{'Logistic regression' if (mdl == 'logistic' and ro == 'learned') else ('Gradient boosting' if ro == 'learned' else '')} & {ro} & {int(s.groups)} & "
                    f"${1e3 * s.GL_debiased:.2f}$ & {pp(s['lcb_down_1.0'], 2)} & {g.rho_obs.median():.3f} & ${pc(red.loc[mdl, ro])}$ \\\\")
    rows.append(f" & partner & 8 & {1e3 * TP[TP.model == mdl].GL_debiased.iloc[0]:.2f} & -- & -- & {pc(pred_red[mdl])} \\\\")
(GEN / "table_tabular.tex").write_text("\n".join(rows) + "\n")

# ------------------------------------------------------------------ Study M
MS = pd.read_csv(R / "M_source.csv").groupby(["model", "stat"])[["GL_debiased", "real_0.1"]].mean()
MT = pd.read_csv(R / "M_targets.csv").groupby(["model", "stat", "target"])[["I_20", "I_R"]].mean()
MT["removed"] = 1 - MT.I_R.abs() / MT.I_20.abs()
glm = MS.GL_debiased.unstack("stat")
rem = MT.removed.unstack("stat")
m1 = (glm.partner / glm.learned).median()
m2 = int((rem.partner >= 0.3).sum())
mv2 = MT.xs("imagenetv2", level="target").removed.reset_index().merge(MS.GL_debiased.reset_index(), on=["model", "stat"])
msk = MT.xs("imagenet_sketch", level="target").removed.reset_index().merge(MS.GL_debiased.reset_index(), on=["model", "stat"])
m3 = spearmanr(mv2.GL_debiased, mv2.removed).statistic
M("MRatio", f"{m1:.1f}")
M("MCount", str(m2))
M("MRank", f"{m3:.2f}")
M("MRankSketch", f"{spearmanr(msk.GL_debiased, msk.removed).statistic:.2f}")
M("MPartnerMed", f"{100 * rem.partner.median():.0f}")
M("MPartnerLo", f"{100 * rem.partner.min():.0f}")
M("MPartnerHi", f"{100 * rem.partner.max():.0f}")
M("MLearnedMed", f"{100 * rem.learned.median():.0f}")
M("MStressPartner", pp(-MS["real_0.1"].unstack("stat").partner.median()))
preds += [
    ("M1", "$\\mathrm{GL}^{R}$ of the partner statistic is at least five times that of the learned statistic (median over six classifiers)", f"{m1:.1f} times", m1 >= 5),
    ("M2", "the partner-corrected estimate removes at least 30\\% of the within-score part for at least 9 of 12 pairs", f"{m2} of 12; median {100 * rem.partner.median():.0f}\\%", m2 >= 9),
    ("M3", "over 30 (statistic, classifier) pairs, source $\\mathrm{GL}^{R}$ and the share removed on ImageNetV2 have Spearman correlation at least 0.5", f"{m3:.2f}", m3 >= 0.5),
    ("M4", "on the tabular task the partner correction lowers the error of TRANSFER by less than 10\\% for both models",
     f"{100 * pred_red['logistic']:.0f}\\% and {100 * pred_red['boosting']:.0f}\\%", pred_red.max() < 0.1),
]
# extension of Study M to the 75 ImageNet-C targets (amendment 3)
M2 = pd.read_csv(R / "M2_targets.csv")
M2 = M2[M2.passed & (M2.partner_passed | ~M2.stat.isin(["partner", "both"]))]
MT2 = M2.groupby(["model", "stat", "target"])[["I_20", "I_R"]].mean().abs().rename(columns={"I_20": "a20", "I_R": "aR"})
MT2["gain"] = MT2.a20 - MT2.aR
g2 = MT2.groupby(["model", "stat"]).agg(a20=("a20", "mean"), aR=("aR", "mean"), gain=("gain", "mean"))
g2["red"] = 1 - g2.aR / g2.a20
pool2 = MT2.groupby("stat")[["a20", "aR"]].mean()
pool2["red"] = 1 - pool2.aR / pool2.a20
j2 = g2.reset_index().merge(MS.GL_debiased.reset_index(), on=["model", "stat"])
m5 = spearmanr(j2.GL_debiased, j2.gain).statistic
red2 = g2.red.unstack("stat")
m6a, m6b = pool2.red["partner"], int((red2.partner > red2.learned).sum())
m7 = pool2.red["learned"]
inc = pd.read_csv(ROOT / "ext/M2_included_pairs.csv")
inc = inc[inc.included][["model", "target"]]
pi = MT2.xs("partner", level="stat").reset_index().merge(inc, on=["model", "target"])
m8 = float((pi.aR < pi.a20).mean())
integ = pd.read_csv(R / "M2_integrity.csv")
M("IncPairs", str(len(MT2.xs("partner", level="stat"))))
M("IncIntegPass", str(int(integ.passed.sum())))
M("IncIntegAll", str(len(integ)))
M("IncRank", f"{m5:.2f}")
M("IncPartner", pc(m6a))
M("IncLearned", pc(m7))
M("IncPartnerWins", str(m6b))
M("IncPartnerSign", pc(m8))
M("IncIncluded", str(len(pi)))
M("IncPartnerPts", pp(pool2.a20["partner"] - pool2.aR["partner"]))
M("IncBaselinePts", pp(pool2.a20["partner"]))
M("IncPartnerLo", pc(red2.partner.min()))
M("IncPartnerHi", pc(red2.partner.max()))
# not pre-specified: the partner correction by sign of the within-score part, and all statistics by severity
_sg = M2[M2.stat == "partner"].groupby(["model", "target"])[["I_20", "I_R"]].mean()
_pos = _sg.I_20 > 0
M("IncPosPairs", str(int(_pos.sum())))
M("IncPosBefore", pp(_sg[_pos].I_20.abs().mean()))
M("IncPosAfter", pp(_sg[_pos].I_R.abs().mean()))
M("IncNegBefore", pp(_sg[~_pos].I_20.abs().mean()))
M("IncNegAfter", pp(_sg[~_pos].I_R.abs().mean()))
_sv = MT2.reset_index()
_sv["sev"] = _sv.target.str[-1].astype(int)
_sv = _sv.groupby(["stat", "sev"])[["a20", "aR"]].mean()
_sv["red"] = 1 - _sv.aR / _sv.a20
_svt = _sv.red.unstack("sev")
_names = {"entropy": "Predictive entropy", "margin": "Top-two margin", "learned": "Learned (own features)",
          "partner": "Second model", "both": "Learned + second model"}
(GEN / "table_inc_severity.tex").write_text("\n".join(
    f"{_names[k]} & " + " & ".join(f"${pc(_svt.loc[k, v])}$" for v in range(1, 6)) + f" & ${pc(pool2.red[k])}$ \\\\"
    for k in ("entropy", "margin", "learned", "partner", "both")) + "\n")
M("IncOwnLowSev", pc(_svt.loc["learned", 1]))
M("IncOwnHighSev", pc(_svt.loc["learned", 5]))
preds += [
    ("M5", "over the 30 (statistic, classifier) pairs, source $\\mathrm{GL}^{R}$ and the mean gain $|I|-|I_R|$ over the 75 ImageNet-C targets have Spearman correlation at least 0.5", f"{m5:.2f}", m5 >= 0.5),
    ("M6", "pooled over the ImageNet-C pairs, the partner statistic lowers the mean of $|I|$ by at least 15\\%, and by more than the learned statistic for at least 5 of 6 classifiers", f"{pc(m6a)}\\%; more than the learned statistic for {m6b} of 6", m6a >= 0.15 and m6b >= 5),
    ("M7", "pooled over the ImageNet-C pairs, the learned statistic lowers the mean of $|I|$ by less than 10\\%", f"{pc(m7)}\\%", m7 < 0.10),
    ("M8", "among the ImageNet-C pairs with $|I|\\ge2$ points, the partner correction reduces $|I|$ in at least 70\\%", f"{pc(m8)}\\% of {len(pi)} pairs", m8 >= 0.70),
]
rows = []
lab = {"entropy": "Entropy", "margin": "Margin", "learned": "Learned",
       "partner": "Second model", "both": "Learned + second"}
st01 = MS["real_0.1"].unstack("stat")
for s_ in ("entropy", "margin", "learned", "partner", "both"):
    r2, rs = rem.xs("imagenetv2", level="target")[s_], rem.xs("imagenet_sketch", level="target")[s_]
    rows.append(f"{lab[s_]} & {pp(np.sqrt(glm[s_].clip(lower=0)).median())} & ${pp(st01[s_].median(), 2)}$ & "
                f"${pc(r2.median())}$ (${pc(r2.min())}$ to ${pc(r2.max())}$) & "
                f"${pc(rs.median())}$ (${pc(rs.min())}$ to ${pc(rs.max())}$) & "
                f"${pc(red2[s_].median())}$ (${pc(red2[s_].min())}$ to ${pc(red2[s_].max())}$) \\\\")
(GEN / "table_monitors.tex").write_text("\n".join(rows) + "\n")

# further descriptive numbers used in the text
_d = nat.ATC - nat.TRANSFER_100
M("NAtcBelow", pc((_d < 0).mean()))
M("NAtcGap", pp(-_d.mean()))
M("NNegPairs", str(len(negp)))
for e, k in (("AC", "NMaeAC"), ("DoC", "NMaeDoC"), ("ATC", "NMaeATC"), ("TRANSFER_100", "NMaeTR")):
    M(k, pp(errs[e].mean()))
bym = nat.assign(pos=nat.I_lo > 0).groupby("model").pos.sum()
M("NPosModels", str(int((bym > 0).sum())))
ts5 = gl.xs("ts", level="state")[5]
M("TsRatio", f"{(ts5 / raw5).median():.2f}")
M("TsLower", str(int((ts5 < raw5).sum())))
REF = pd.read_csv(R / "S_refinement.csv")
ref = REF[REF.J == 100].set_index("model").refinement
M("RefLo", pp(np.sqrt(ref.min()), 0))
M("RefHi", pp(np.sqrt(ref.max()), 0))
M("GLRLo", pp(np.sqrt(max(raw5.min(), 0))))
M("GLRHi", pp(np.sqrt(raw5.max())))
M("KTrueLo", pp(np.sqrt(KT.GL_exact.min()), 0))
M("KTrueHi", pp(np.sqrt(KT.GL_exact.max()), 0))
M("KOracleLo", pp(KT["oracle_down_0.1"].abs().min()))
M("KOracleHi", pp(KT["oracle_down_0.1"].abs().max()))
M("StressMedOne", pp(-r1.real.median()))
for mname, tag in (("resnet50_v2", "ExHi"), ("resnet50_v1", "ExLo")):
    g_ = max(raw5[mname], 0)
    M(tag + "Band", pp(np.sqrt(0.0625 * g_)))
    M(tag + "Robust", f"{1e-4 / g_:.3f}" if 1e-4 / g_ < 0.1 else f"{1e-4 / g_:.2f}")
    M(tag + "Coef", pp(np.sqrt(g_)))

# ------------------------------------------------------------------ amendment 4
# (a) post hoc: is the ranking of Study M explained by "uses a second model"?
def _conf(y):
    j = pd.concat([MS.GL_debiased, y.rename("y")], axis=1).reset_index()
    j["second"] = j.stat.isin(["partner", "both"]).astype(int)
    own = j[j.second == 0]
    hg = sum(d.loc[d.GL_debiased.idxmax(), "stat"] == d.loc[d.y.idxmax(), "stat"] for _, d in j.groupby("model"))
    hp = sum(d.loc[d.y.idxmax(), "stat"] == "partner" for _, d in j.groupby("model"))
    return spearmanr(j.second, j.y).statistic, spearmanr(own.GL_debiased, own.y).statistic, int(hg), int(hp)
for tag, y in (("Vtwo", MT.xs("imagenetv2", level="target").removed), ("Sk", MT.xs("imagenet_sketch", level="target").removed), ("Inc", g2.gain)):
    b_, o_, hg, hp = _conf(y)
    M("ConfBin" + tag, f"{b_:.2f}")
    M("ConfOwn" + tag, f"{o_:.2f}")
    M("ConfHitGL" + tag, str(hg))
    M("ConfHitSecond" + tag, str(hp))

# (b) Study P: choosing among second models
PS = pd.read_csv(R / "P_source.csv").groupby(["model", "candidate"])[["GL_debiased", "cand_acc"]].mean()
PT = pd.read_csv(R / "P_targets.csv").groupby(["model", "candidate", "target"])[["I_20", "I_R"]].mean().abs()
PT["gain"] = PT.I_20 - PT.I_R
PT = PT.reset_index()
PT["family"] = np.where(PT.target == "imagenetv2", "v2", np.where(PT.target == "imagenet_sketch", "sketch", "inc"))
PG = PT.groupby(["family", "model", "candidate"]).gain.mean().unstack("family").join(PS)
def _select(fam):
    out = []
    for mdl, d in PG.groupby(level="model"):
        d = d.droplevel("model")
        out.append(dict(model=mdl, rho=spearmanr(d.GL_debiased, d[fam]).statistic, gl=d[fam][d.GL_debiased.idxmax()],
                        acc=d[fam][d.cand_acc.idxmax()], rand=d[fam].mean(), oracle=d[fam].max(),
                        gl_pick=d.GL_debiased.idxmax(), acc_pick=d.cand_acc.idxmax(), best=d[fam].idxmax()))
    return pd.DataFrame(out).set_index("model")
sel = {fam: _select(fam) for fam in ("inc", "v2", "sketch")}
si = sel["inc"]
p1 = si.rho.mean()
p2a = int((si.gl >= si.rand).sum())
reg_gl, reg_rand, reg_acc = (si.oracle - si.gl).mean(), (si.oracle - si.rand).mean(), (si.oracle - si.acc).mean()
preds += [
    ("P1", "choosing among five second models: the Spearman correlation between source $\\mathrm{GL}^{R}$ and the ImageNet-C gain, averaged over the six classifiers, is at least 0.5", f"{p1:.2f}", p1 >= 0.5),
    ("P2", "selecting the second model by $\\mathrm{GL}^{R}$ is at least as good as a random candidate for at least 5 of 6 classifiers, with at most half of its mean regret",
     f"{p2a} of 6; regret {pp(reg_gl, 2)} against {pp(reg_rand, 2)} points", p2a >= 5 and reg_gl <= 0.5 * reg_rand),
    ("P3", "the mean gain of selecting by $\\mathrm{GL}^{R}$ is not below that of selecting the most accurate candidate",
     f"{pp(si.gl.mean(), 2)} against {pp(si.acc.mean(), 2)} points", si.gl.mean() >= si.acc.mean()),
]
M("PRank", f"{p1:.2f}")
M("PWins", str(p2a))
M("PRegGL", pp(reg_gl, 2))
M("PRegRand", pp(reg_rand, 2))
M("PRegAcc", pp(reg_acc, 2))
M("PHitGL", str(int((si.gl_pick == si.best).sum())))
M("PHitAcc", str(int((si.acc_pick == si.best).sum())))
rows = []
for lab_, col in (("Largest source $\\GL^R$", "gl"), ("Most accurate candidate", "acc"), ("Random candidate (expected)", "rand"), ("Oracle", "oracle")):
    hit = {"gl": f"{int((si.gl_pick == si.best).sum())}/6", "acc": f"{int((si.acc_pick == si.best).sum())}/6", "rand": "--", "oracle": "6/6"}[col]
    rows.append(f"{lab_} & {pp(sel['inc'][col].mean(), 2)} & {hit} & {pp(sel['v2'][col].mean(), 2)} & {pp(sel['sketch'][col].mean(), 2)} \\\\")
(GEN / "table_select.tex").write_text("\n".join(rows) + "\n")
rows = []
for mdl in PRIMARY:
    r = si.loc[mdl]
    rows.append(f"{NAMES[mdl]} & {NAMES[r.gl_pick]} & {NAMES[r.acc_pick]} & {NAMES[r.best]} & ${r.rho:.2f}$ & {pp(r.gl, 2)} & {pp(r.acc, 2)} & {pp(r.rand, 2)} & {pp(r.oracle, 2)} \\\\")
(GEN / "table_select_all.tex").write_text("\n".join(rows) + "\n")
M("PRankVtwo", f"{sel['v2'].rho.mean():.2f}")
M("PRankSk", f"{sel['sketch'].rho.mean():.2f}")

# (c) Study S4: exact preservation of the 100-bin histogram
E4 = pd.read_csv(R / "S4_exact.csv")
e01 = E4[E4.rho == 0.1].groupby("model").realised.mean()
e1 = E4[E4.rho == 1.0].groupby("model").realised.mean()
C4 = pd.read_csv(R / "S4_cert.csv").pivot_table(index=["model", "groups"], columns="arm", values="lcb_down_1.0")
c4 = ((C4[0] > 0) & (C4[1] > 0)).groupby("groups").sum()
ratio4 = e01.abs().median() / r01.real.abs().median()
preds += [
    ("S4a", "exact stress test: the largest deviation of a fine-bin mass is below $10^{-9}$ for every classifier and split", f"largest deviation {E4.max_fine_dev.max():.0e}", E4.max_fine_dev.max() < 1e-9),
    ("S4b", "exact stress test: the realised change at $\\rho=0.1$ is negative for all 18 classifiers and its median is at least 80\\% of that of the original stress test",
     f"negative for {int((e01 < 0).sum())} of 18; ratio of medians {ratio4:.2f}", (e01 < 0).all() and ratio4 >= 0.8),
    ("S4c", "a finite-sample bound on (fine bin, group) cells is positive in both arms for at most 3 of 18 classifiers with two groups and for none with eight",
     f"{int(c4[2])} of 18 with two groups, {int(c4[8])} with eight", c4[2] <= 3 and c4[8] == 0),
]
_se = E4.assign(v=((E4.hi - E4.lo) / 3.92) ** 2).groupby(["rho", "model"]).v.sum().pow(0.5).div(5)
M("ExactCIexcl", str(int(((e01 + 1.96 * _se.loc[0.1]) < 0).sum())))
M("ExactTVRatioMed", f"{(E4.tv1000 / E4.tv1000_ref).median():.2f}")
M("ExactTVRatioMax", f"{(E4.tv1000 / E4.tv1000_ref).max():.2f}")
M("ExactFineDev", f"{E4.max_fine_dev.max():.0e}".replace("e-", "\\times10^{-") + "}")
M("FineCertMax", pp(pd.read_csv(R / "S4_cert.csv").groupby(["model", "groups"])["lcb_down_1.0"].min().max(), 2))
M("ExactMedTenth", pp(-e01.median(), 2))
M("ExactMinTenth", pp(-e01.max(), 2))
M("ExactMaxTenth", pp(-e01.min()))
M("ExactMaxOne", pp(-e1.min()))
M("ExactRatio", f"{ratio4:.2f}")
M("ExactTVthousand", f"{E4.tv1000.max():.3f}")
M("ExactKS", f"{E4.ks.max():.4f}")
M("FineCertTwo", str(int(c4[2])))
M("FineCertEight", str(int(c4[8])))
(GEN / "table_exact.tex").write_text("\n".join(
    f"{NAMES[m_]} & ${pp(r01.real[m_], 2)}$ & ${pp(e01[m_], 2)}$ & ${pp(r1.real[m_], 2)}$ & ${pp(e1[m_], 2)}$ & {E4[E4.model == m_].tv1000.max():.3f} & {E4[E4.model == m_].ks.max():.4f} \\\\"
    for m_ in PRIMARY + extra) + "\n")

# (d) dependence: two-way cluster bootstrap and leave-one-out, ImageNet-C
_n = nat[nat.dataset == "imagenet_c"].assign(ctype=lambda d: d.target.str.replace(r"_s\d$", "", regex=True), aI=lambda d: d.I_100.abs())
_p = MT2.xs("partner", level="stat").reset_index().assign(ctype=lambda d: d.target.str.replace(r"_s\d$", "", regex=True))
_rng = np.random.default_rng(20270104)
_mods, _cts = sorted(_n.model.unique()), sorted(_n.ctype.unique())
_nI = {(m_, c_): g.aI.values for (m_, c_), g in _n.groupby(["model", "ctype"])}
_pp = {(m_, c_): (g.a20.values, g.aR.values) for (m_, c_), g in _p.groupby(["model", "ctype"])}
bm, br = [], []
for _ in range(2000):
    ms_, cs_ = _rng.choice(_mods, len(_mods)), _rng.choice(_cts, len(_cts))
    bm.append(np.median(np.concatenate([_nI[(a, b)] for a in ms_ for b in cs_])))
    x = np.concatenate([_pp[(a, b)][0] for a in ms_ for b in cs_]); y = np.concatenate([_pp[(a, b)][1] for a in ms_ for b in cs_])
    br.append(1 - y.mean() / x.mean())
M("ClMedLo", pp(np.quantile(bm, 0.025)))
M("ClMedHi", pp(np.quantile(bm, 0.975)))
M("ClMed", pp(_n.aI.median()))
M("ClRedLo", pc(np.quantile(br, 0.025)))
M("ClRedHi", pc(np.quantile(br, 0.975)))
loo_m = [1 - _p[_p.model != m_].aR.mean() / _p[_p.model != m_].a20.mean() for m_ in _mods]
loo_c = [1 - _p[_p.ctype != c_].aR.mean() / _p[_p.ctype != c_].a20.mean() for c_ in _cts]
M("LooModelLo", pc(min(loo_m)))
M("LooModelHi", pc(max(loo_m)))
M("LooTypeLo", pc(min(loo_c)))
M("LooTypeHi", pc(max(loo_c)))
# asymmetry of the worst-case curves along the learned statistic (post hoc)
_as = main[(main.m == 5) & (main.state == "raw")].groupby("model").mean(numeric_only=True)
M("AsymOne", pp(((_as["down_1.0"] - _as["up_1.0"]) / 2).median(), 2))
M("AsymThree", pp(((_as["down_3.0"] - _as["up_3.0"]) / 2).median(), 2))
M("AsymThreeMax", pp(((_as["down_3.0"] - _as["up_3.0"]) / 2).max()))

# ------------------------------------------------------------------ amendment 5: Study C (Camelyon17-WILDS)
CNAMES = {"resnet50_v1": "ResNet-50 (v1)", "resnet50_v2": "ResNet-50 (v2)", "densenet121": "DenseNet-121",
          "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T", "swin_t": "Swin-T"}
CM = pd.read_csv(R / "C_models.csv")
CP = pd.read_csv(R / "C_pairs.csv")
CS = pd.read_csv(R / "C_source.csv")
CT = pd.read_csv(R / "C_targets.csv")
cmods = [m_ for m_ in CNAMES if m_ in set(CM[CM.included].model)]
npair = len(CP)
need = int(np.ceil(8 * npair / 12))
c1 = int((CP.I_100.abs() >= 0.02).sum())
c2 = int((CP.I_hi < 0).sum())
cl = CS[CS.stat == "learned"].groupby("model").agg(real=("real_0.1", "mean"), real1=("real_1.0", "mean"), dev=("dev_0.1", "max"),
                                                   ks=("ks_1.0", "max"), gl=("GL_debiased", "mean"))
ct = CT.groupby(["model", "stat", "target"])[["I_20", "I_R"]].mean()
cta = ct.abs()
cpool = cta.groupby("stat").mean()
cred = 1 - cpool.I_R / cpool.I_20
preds += [
    ("C1", f"independent dataset: the within-score part is at least 2 points in absolute size for at least {need} of the {npair} classifier--hospital pairs", f"{c1} of {npair}", c1 >= need),
    ("C2", f"its 95\\% interval lies below zero for at least {need} of the {npair} pairs", f"{c2} of {npair}", c2 >= need),
    ("C3", "exact stress test at $\\rho=0.1$: fine-bin masses unchanged (deviation below $10^{-9}$) and the realised change negative for every classifier",
     f"negative for {int((cl.real < 0).sum())} of {len(cl)}; largest deviation {cl.dev.max():.0e}", bool((cl.real < 0).all() and cl.dev.max() < 1e-9)),
    ("C4", "pooled over the pairs, the second model's probability lowers the mean absolute within-score part by at least 15\\%", f"{100 * cred['partner']:.0f}\\%", cred["partner"] >= 0.15),
    ("C5", "the learned statistic of the classifier's own features lowers it by less than 10\\%", f"${100 * cred['learned']:.0f}$\\%", cred["learned"] < 0.10),
]
M("CamModels", str(len(cmods)))
M("CamPairs", str(npair))
M("CamAccSrcLo", pp(CM[CM.included].acc_heldout_source.min()))
M("CamAccSrcHi", pp(CM[CM.included].acc_heldout_source.max()))
for tag, tname in (("One", "hospital_1"), ("Two", "hospital_2")):
    d_ = CP[CP.target == tname]
    M(f"CamAccLo{tag}", pp(d_.acc_target.min()))
    M(f"CamAccHi{tag}", pp(d_.acc_target.max()))
    M(f"CamD{tag}", pp(d_.D.mean()))
    M(f"CamV{tag}", pp(d_.V.mean()))
    M(f"CamI{tag}", pp(d_.I_100.mean()))
M("CamMedI", pp(CP.I_100.abs().median()))
M("CamShare", pc(CP.I_100.sum() / CP.D.sum()))
M("CamDMean", pp(-CP.D.mean()))
M("CamVMean", pp(-CP.V.mean()))
M("CamIMean", pp(-CP.I_100.mean()))
M("CamSecGLLo", pp(np.sqrt(CS[CS.stat == "partner"].groupby("model").GL_debiased.mean().clip(lower=0).min())))
M("CamSecGLHi", pp(np.sqrt(CS[CS.stat == "partner"].groupby("model").GL_debiased.mean().clip(lower=0).max())))
M("CamILo", pp(CP.I_100.min()))
M("CamIHi", pp(CP.I_100.max()))
M("CamCOne", str(c1))
M("CamCTwo", str(c2))
M("CamPos", str(int((CP.I_lo > 0).sum())))
M("CamRhoMed", f"{CP.rho_min.median():.3f}")
for e in ("AC", "DoC", "ATC"):
    M(f"CamMae{e}", pp((CP[e] - CP.acc_target).abs().mean()))
M("CamMaeTR", pp(CP.I_100.abs().mean()))
M("CamStressLo", pp(-cl.real.max(), 2))
M("CamStressHi", pp(-cl.real.min(), 2))
M("CamStressMed", pp(-cl.real.median(), 2))
M("CamStressOneHi", pp(-cl.real1.min(), 2))
M("CamStressNeg", str(int((cl.real < 0).sum())))
M("CamKS", f"{cl.ks.max():.4f}")
M("CamGLLo", pp(np.sqrt(cl.gl.clip(lower=0).min())))
M("CamGLHi", pp(np.sqrt(cl.gl.clip(lower=0).max())))
M("CamBefore", pp(cpool.I_20["partner"]))
M("CamPartner", pc(cred["partner"]))
M("CamLearned", pc(cred["learned"]))
M("CamBoth", pc(cred["both"]))
cgain = (cta.I_20 - cta.I_R).unstack("stat")
M("CamPartnerWins", str(int((cgain.groupby("model").mean().partner > cgain.groupby("model").mean().learned).sum())))
# selection among the other classifiers as second model (descriptive)
csec = CS[CS.stat.str.startswith("second:")].groupby(["model", "stat"]).GL_debiased.mean()
cg = (cta.I_20 - cta.I_R).groupby(["model", "stat"]).mean()
cg = cg[cg.index.get_level_values("stat").str.startswith("second:")]
crho, creg_gl, creg_rand = [], [], []
for m_ in cmods:
    a_, b_ = csec[m_], cg[m_]
    crho.append(spearmanr(a_, b_.loc[a_.index]).statistic)
    creg_gl.append(b_.max() - b_[a_.idxmax()])
    creg_rand.append(b_.max() - b_.mean())
M("CamSelRank", f"{np.mean(crho):.2f}")
M("CamSelRegGL", pp(np.mean(creg_gl), 2))
M("CamSelRegRand", pp(np.mean(creg_rand), 2))
rows = []
for m_ in cmods:
    for tname, tl in (("hospital_1", "1"), ("hospital_2", "2")):
        r_ = CP[(CP.model == m_) & (CP.target == tname)].iloc[0]
        rows.append(f"{CNAMES[m_] if tl == '1' else ''} & {tl} & {pp(r_.acc_source)} & {pp(r_.acc_target)} & ${pp(r_.V)}$ & ${pp(r_.I_100)}$ & ${pp(ct.I_20[(m_, 'partner', tname)])}$ & "
                    f"${pp(ct.I_R[(m_, 'learned', tname)])}$ & ${pp(ct.I_R[(m_, 'partner', tname)])}$ & "
                    f"{pp(abs(r_.ATC - r_.acc_target))} & {pp(abs(r_.I_100))} \\\\")
(GEN / "table_cam.tex").write_text("\n".join(rows) + "\n")

# ------------------------------------------------------------------ amendment 6: Study C2 (dependence, resolution, matched splits)
CD = pd.read_csv(R / "C2_dependence.csv")
CPo = pd.read_csv(R / "C2_pooled.csv").set_index(["level", "targets", "quantity"])
CB = pd.read_csv(R / "C2_bins.csv")
CX = pd.read_csv(R / "C2_matched.csv")
assert np.allclose(CD.I.values, CP.I_100.values)
need6 = int(np.ceil(8 * npair / 12))
need7 = int(np.ceil(10 * npair / 12))
c6 = int((CD.slide_hi < 0).sum())
c7 = int((CD.loo_negative == CD.n_slides).sum())
share_lo, share_hi = CPo.lo[("slide", "all", "share")], CPo.hi[("slide", "all", "share")]
cx = CX.groupby(["model", "target", "estimator"]).I.mean().unstack().abs()
cmae = cx.mean()
cx_red = 1 - cmae / cmae["T100"]
cx_wins = cx.lt(cx["T100"], axis=0).sum()
preds += [
    ("C6", f"slides resampled instead of patches, source curve re-estimated: the 95\\% interval of the within-score part lies below zero for at least {need6} of the {npair} pairs", f"{c6} of {npair}", c6 >= need6),
    ("C7", f"the within-score part stays negative whichever target slide is removed, for at least {need7} of the {npair} pairs", f"{c7} of {npair}", c7 >= need7),
    ("C8", "the slide-level interval of the within-score share of the mean accuracy drop has its lower end above 40\\%", f"{pc(share_lo)}--{pc(share_hi)}\\%", share_lo > 0.40),
    ("C9", "with 100 bins on matched splits the second model's probability lowers the mean absolute error by less than 10\\%", f"{100 * cx_red['T100+partner']:.1f}\\%", cx_red["T100+partner"] < 0.10),
    ("C10", "the same for the learned statistic", f"${100 * cx_red['T100+learned']:.1f}$\\%", cx_red["T100+learned"] < 0.10),
    ("C11", "an isotonic reliability curve without bins has a mean absolute error within 0.5 points of the transfer with 100 bins", f"{pp(cmae['isotonic'], 2)} against {pp(cmae['T100'], 2)} points", abs(cmae["isotonic"] - cmae["T100"]) <= 0.005),
]
M("CamSlides", str(int(CD.n_slides.max())))
M("CamSlideNeg", str(c6))
M("CamPatientNeg", str(int((CD.patient_hi < 0).sum())))
M("CamJackNeg", str(int((CD.t_hi < 0).sum())))
M("CamLooNeg", str(c7))
M("CamShareLo", pc(share_lo))
M("CamShareHi", pc(share_hi))
for tag, tname in (("One", "hospital_1"), ("Two", "hospital_2")):
    M(f"CamShare{tag}", pc(CPo.estimate[("slide", tname, "share")]))
    M(f"CamShare{tag}Lo", pc(CPo.lo[("slide", tname, "share")]))
    M(f"CamShare{tag}Hi", pc(CPo.hi[("slide", tname, "share")]))
    M(f"CamIMean{tag}", pp(-CPo.estimate[("slide", tname, "I")]))
    M(f"CamIMean{tag}Lo", pp(-CPo.hi[("slide", tname, "I")]))
    M(f"CamIMean{tag}Hi", pp(-CPo.lo[("slide", tname, "I")]))
    M(f"CamDMean{tag}", pp(-CPo.estimate[("slide", tname, "D")]))
M("CamIMeanLo", pp(-CPo.hi[("slide", "all", "I")]))
M("CamIMeanHi", pp(-CPo.lo[("slide", "all", "I")]))
cb = CB.groupby("bins")[["I", "D"]].mean()
for tag, nb in (("Twenty", 20), ("Fifty", 50), ("Hundred", 100), ("TwoHundred", 200), ("FiveHundred", 500), ("Thousand", 1000)):
    M(f"CamBins{tag}", pp(-cb.I[nb], 2))
M("CamBinsShareThousand", pc(cb.I[1000] / cb.D[1000]))
M("CamBinsShareTwenty", pc(cb.I[20] / cb.D[20]))
XN = {"T20": "Twenty", "T100": "Hundred", "T100+learned": "Learned", "T100+partner": "Partner", "T100+both": "Both",
      "isotonic": "Iso", "logistic": "Logit", "logistic+partner": "LogitPartner", "learned_mean": "LearnedMean", "both_mean": "BothMean"}
for k_, tag in XN.items():
    M(f"CamMx{tag}", pp(cmae[k_], 2))
    if k_ != "T100":
        M(f"CamMx{tag}Red", f"{100 * cx_red[k_]:.0f}".replace("-0", "0") if abs(100 * cx_red[k_]) >= 0.5 else "0")
        M(f"CamMx{tag}Wins", str(int(cx_wins[k_])))
M("CamMxPartnerRedOne", f"{100 * cx_red['T100+partner']:.1f}")
M("CamMxPartnerTwenty", pp(cta.I_R.xs("partner", level="stat").mean(), 2))
M("CamMxLeft", pc(cmae["both_mean"] / cmae["T100"]))
XL = [("T20", "Reliability transfer, 20 bins", "no"), ("T100", "Reliability transfer, 100 bins", "no"),
      ("isotonic", "Isotonic curve", "no"), ("logistic", "Logistic curve", "no"),
      ("T100+learned", "100 bins $\\times$ 4 groups, learned statistic", "no"), ("learned_mean", "Logistic model, own features", "no"),
      ("T100+partner", "100 bins $\\times$ 4 groups, second model", "yes"), ("T100+both", "100 bins $\\times$ 4 groups, both", "yes"),
      ("logistic+partner", "Logistic curve, confidence and second model", "yes"), ("both_mean", "Logistic model, own features and second model", "yes")]
(GEN / "table_cam_matched.tex").write_text("\n".join(
    f"{lab} & {sec} & {pp(cmae[k_], 2)} & {'--' if k_ == 'T100' else f'${100 * cx_red[k_]:.0f}$'.replace('$-0$', '$0$')} & {'--' if k_ == 'T100' else int(cx_wins[k_])} \\\\"
    for k_, lab, sec in XL) + "\n")
rows = []
for m_ in cmods:
    for tname, tl in (("hospital_1", "1"), ("hospital_2", "2")):
        r_ = CD[(CD.model == m_) & (CD.target == tname)].iloc[0]
        q_ = CP[(CP.model == m_) & (CP.target == tname)].iloc[0]
        rows.append(f"{CNAMES[m_] if tl == '1' else ''} & {tl} & ${pp(r_.I)}$ & $[{pp(q_.I_lo)},{pp(q_.I_hi)}]$ & $[{pp(r_.slide_lo)},{pp(r_.slide_hi)}]$ & "
                    f"$[{pp(r_.patient_lo)},{pp(r_.patient_hi)}]$ & $[{pp(r_.t_lo)},{pp(r_.t_hi)}]$ & $[{pp(r_.loo_min)},{pp(r_.loo_max)}]$ \\\\")
(GEN / "table_cam_dep.tex").write_text("\n".join(rows) + "\n")
# the two hospitals as rows of the natural-shift table, with slide-level intervals
CPs = CP.copy()
CPs["I_lo"], CPs["I_hi"] = CD.slide_lo.values, CD.slide_hi.values
with open(GEN / "table_natural.tex", "a") as fh:
    fh.write("\\midrule\n" + nat_row("Tumour detection, hospital 1", CPs[CPs.target == "hospital_1"]) + "\n"
             + nat_row("Tumour detection, hospital 2", CPs[CPs.target == "hospital_2"]) + "\n")

# ------------------------------------------------------------------ amendment 7: Study W (finite-sample witness bound)
WC = pd.read_csv(R / "W_confirm.csv")
WI = pd.read_csv(R / "W_inc.csv")
WS = pd.read_csv(R / "W_size.csv")
WB = pd.read_csv(R / "W_bins.csv")
wval = WV.groupby(["probe", "model"])[["plain_0.1", "adaptive_0.1", "linear", "cp", "drop_0.1"]].min()
wc = WC[WC.probe == "fixed"]
wn = WC[WC.probe == "noise"]
sk, v2w, inc_ = (wc[wc.population == k] for k in ("imagenet_sketch", "imagenetv2", "income"))
one = lambda x: int((x >= 0.01).sum())
preds += [
    ("W1", "witness bound on a population not used in its development (ImageNet-Sketch): at least 1 point at $\\rho=0.1$ for at least 5 of 6 classifiers", f"{one(sk['plain_0.1'])} of 6", one(sk["plain_0.1"]) >= 5),
    ("W2", "ImageNetV2 (5,000 labelled images): positive for all 6 classifiers and at least 1 point for at least 4", f"positive for {int((v2w['plain_0.1'] > 0).sum())}, at least 1 point for {one(v2w['plain_0.1'])}",
     bool((v2w["plain_0.1"] > 0).all() and one(v2w["plain_0.1"]) >= 4)),
    ("W3", "income task: positive for both models", f"{pp(inc_['plain_0.1'].max(), 2)} and {pp(inc_['plain_0.1'].min(), 2)} points", bool((inc_["plain_0.1"] > 0).all())),
    ("W4", "over the 14 pairs it is at least as large as the cell-wise Clopper--Pearson bound for at least 12, and as the pooled Hoeffding bound for at least 12",
     f"{int((wc['plain_0.1'] >= wc.cp).sum())} and {int((wc['plain_0.1'] >= wc.linear).sum())} of 14", bool((wc["plain_0.1"] >= wc.cp).sum() >= 12 and (wc["plain_0.1"] >= wc.linear).sum() >= 12)),
    ("W5", "the variance-adaptive bound is larger than the plain bound for at least 10 of the 14 pairs", f"{int((wc['adaptive_0.1'] > wc['plain_0.1']).sum())} of 14", (wc["adaptive_0.1"] > wc["plain_0.1"]).sum() >= 10),
    ("W6", "noise control: with independent random bits as auxiliary score the bound is zero for all 14 pairs", f"zero for {int((wn['plain_0.1'] == 0).sum())} of 14", bool((wn["plain_0.1"] == 0).all())),
]
for tag, probe in (("Fixed", "fixed"), ("Chosen", "chosen")):
    a_ = wval.loc[probe]
    M(f"WVal{tag}Pos", str(int((a_["plain_0.1"] > 0).sum())))
    M(f"WVal{tag}One", str(one(a_["plain_0.1"])))
    M(f"WVal{tag}Med", pp(a_["plain_0.1"].median(), 2))
    M(f"WVal{tag}Max", pp(a_["plain_0.1"].max(), 2))
    M(f"WVal{tag}AdOne", str(one(a_["adaptive_0.1"])))
    M(f"WVal{tag}AdMed", pp(a_["adaptive_0.1"].median(), 2))
    M(f"WVal{tag}AdMax", pp(a_["adaptive_0.1"].max(), 2))
    M(f"WVal{tag}CpMed", pp(a_.cp.median(), 2))
    M(f"WVal{tag}CpOne", str(one(a_.cp)))
    M(f"WVal{tag}LinMed", pp(a_.linear.median(), 2))
    M(f"WVal{tag}LinOne", str(one(a_.linear)))
M("WValNoisePos", str(int((wval.loc["noise"]["plain_0.1"] > 0).sum())))
M("WValRatio", f"{wval.loc['chosen']['plain_0.1'].median() / wval.loc['chosen'].cp.median():.0f}")
M("WSkOne", str(one(sk["plain_0.1"])))
M("WSkLo", pp(sk["plain_0.1"].min(), 1))
M("WSkHi", pp(sk["plain_0.1"].max(), 1))
M("WVtwoPos", str(int((v2w["plain_0.1"] > 0).sum())))
M("WVtwoOne", str(one(v2w["plain_0.1"])))
M("WVtwoAdOne", str(one(v2w["adaptive_0.1"])))
M("WVtwoLo", pp(v2w["plain_0.1"].min(), 1))
M("WVtwoHi", pp(v2w["plain_0.1"].max(), 1))
M("WIncomeHi", pp(inc_["plain_0.1"].max(), 2))
M("WIncomeLo", pp(inc_["plain_0.1"].min(), 2))
M("WConfOne", str(one(wc["plain_0.1"])))
M("WConfAdOne", str(one(wc["adaptive_0.1"])))
M("WConfCpMax", pp(wc.cp.max(), 2))
M("WConfCpOne", str(one(wc.cp)))
M("WConfLinOne", str(one(wc.linear)))
M("WConfAdBetter", str(int((wc["adaptive_0.1"] > wc["plain_0.1"]).sum())))
wi = WI[WI.probe == "fixed"]
M("WIncPairs", str(len(wi)))
M("WIncPos", str(int((wi["plain_0.1"] > 0).sum())))
M("WIncOne", str(one(wi["plain_0.1"])))
M("WIncAdOne", str(one(wi["adaptive_0.1"])))
M("WIncMed", pp(wi["plain_0.1"].median(), 2))
M("WIncCpPos", str(int((wi.cp > 0).sum())))
M("WIncNoisePos", str(int((WI[WI.probe == "noise"]["plain_0.1"] > 0).sum())))
ws = WS.groupby(["n", "model"])[["plain", "adaptive", "linear", "cp"]].median()
wcount = (ws >= 0.01).groupby("n").sum()
wmed = ws.groupby("n").median()
for tag, n_ in (("A", 500), ("B", 1000), ("C", 2500), ("D", 5000), ("E", 10000), ("F", 25000)):
    M(f"WSize{tag}", str(int(wcount.plain[n_])))
    M(f"WSizeAd{tag}", str(int(wcount.adaptive[n_])))
M("WSizeCpMax", str(int(wcount.cp.max())))
M("WSizeLinMax", str(int(wcount.linear.max())))
wb = WB.groupby("bins")[["plain", "adaptive", "linear", "cp"]]
wbc = wb.agg(lambda a_: int((a_ >= 0.01).sum()))
M("WBinsLo", str(int(wbc.plain.min())))
M("WBinsHi", str(int(wbc.plain.max())))
M("WBinsCpTwenty", str(int(wbc.cp[20])))
M("WBinsCpHundred", str(int(wbc.cp[100])))
# body table
def wrow(label, pairs, n_, d_):
    return (f"{label} & {pairs} & {n_} & {one(d_['plain_0.1'])} & {pp(d_['plain_0.1'].median(), 2)} & {one(d_['adaptive_0.1'])} & "
            f"{pp(d_['adaptive_0.1'].median(), 2)} & {pp(d_.cp.median(), 2)} \\\\")
_w3n = pd.read_csv(R / "W3_nolabel.csv")
NTOT = {k_: int(g_.n_unlabelled.iloc[0] + g_.n_labelled.iloc[0]) for k_, g_ in _w3n[_w3n.population != "imagenet_val"].groupby("population")}
tot = lambda k_: f"{NTOT[k_]:,}".replace(",", "{,}")
rows = [wrow("ImageNet val., fixed partner$^\\dagger$", 18, "50{,}000", wval.loc["fixed"]),
        wrow("ImageNet val., chosen partner$^\\dagger$", 18, "50{,}000", wval.loc["chosen"]), "\\midrule",
        wrow("ImageNet-Sketch", 6, tot("imagenet_sketch"), sk),
        wrow("ImageNetV2", 6, tot("imagenetv2"), v2w),
        wrow("Income (California)", 2, tot("income"), inc_), "\\midrule",
        wrow("ImageNet-C, 75 domains", len(wi), f"{2 * int(wi.n.iloc[0]):,}".replace(",", "{,}"), wi)]
(GEN / "table_witness.tex").write_text("\n".join(rows) + "\n")
# appendix: the 14 confirmation pairs
PN = {"imagenet_sketch": "Sketch", "imagenetv2": "V2", "income": "Income"}
MN = dict(CNAMES, **{k_: v_.replace(" weights", "") for k_, v_ in NAMES.items()}, logistic="Logistic regression", boosting="Gradient boosting")
rows = []
for _, r_ in wc.iterrows():
    rows.append(f"{PN[r_.population]} & {MN[r_.model]} & {pp(r_.acc)} & {pp(r_.covariance, 2)} & {r_.var_plugin:.3f} & {pp(r_['plain_0.1'], 2)} & {pp(r_['adaptive_0.1'], 2)} & "
                f"{pp(r_.linear, 2)} & {pp(r_.cp, 2)} & {pp(r_['plain_1.0'], 2)} \\\\")
(GEN / "table_witness_pairs.tex").write_text("\n".join(rows) + "\n")
rows = []
for n_ in sorted(wcount.index):
    rows.append(f"{n_:,}".replace(",", "{,}") + f" labelled images & {int(wcount.plain[n_])} & {pp(wmed.plain[n_], 2)} & {int(wcount.adaptive[n_])} & {pp(wmed.adaptive[n_], 2)} & "
                f"{int(wcount.linear[n_])} & {int(wcount.cp[n_])} \\\\")
rows.append("\\midrule")
wbm = wb.median()
for b_ in sorted(wbc.index):
    rows.append(f"{b_} bins & {int(wbc.plain[b_])} & {pp(wbm.plain[b_], 2)} & {int(wbc.adaptive[b_])} & {pp(wbm.adaptive[b_], 2)} & {int(wbc.linear[b_])} & {int(wbc.cp[b_])} \\\\")
(GEN / "table_witness_size.tex").write_text("\n".join(rows) + "\n")
WCk = json.loads((ROOT / "ext/witness_checks.json").read_text())
assert all(WCk["checks"].values())
M("WCheckLaws", f"{WCk['exact_iid_laws']:,}".replace(",", "{,}"))
M("WCheckRatio", f"{max(WCk['exact_iid_max_expectation_ratio'], WCk['exact_two_laws_max_expectation_ratio']):.4f}")

# ------------------------------------------------------------------ amendment 8: Study W2 (size of the witness bound)
W2V = pd.read_csv(R / "W2_val.csv")
W2C = pd.read_csv(R / "W2_confirm.csv")
SC = float(np.sqrt(0.4))                                   # min(1, 2 sqrt(rho)) at rho = 0.1


def w2cells(d_):
    g_ = d_.groupby(["population", "model", "n"], sort=False).agg(L=("L", "median"), pred=("predicted", "first"),
                                                                 need=("rows_sufficient", "first"), full=("full", "first")).reset_index()
    g_["err"] = (g_.pred - g_.L).abs()
    g_["o"] = SC * g_.L >= 0.01
    g_["p"] = SC * g_.pred >= 0.01
    return g_


def w2first(g_):
    fo = g_[g_.o].groupby(["population", "model"]).n.min().rename("obs")
    fp = g_[g_.p].groupby(["population", "model"]).n.min().rename("plan")
    t_ = g_.groupby(["population", "model"]).agg(need=("need", "first"), nfull=("n", "max")).join(fo).join(fp)
    t_["full_one"] = g_[g_.full == 1].set_index(["population", "model"]).o
    return t_


gv, gc = w2cells(W2V), w2cells(W2C)
tv, tc = w2first(gv), w2first(gc)
cnt = gc.groupby(["population", "n"])[["o", "p"]].sum()
w7_in, w7_max = int((gc.err <= 0.003).sum()), float(gc.err.max())
w8_max = int((cnt.o - cnt.p).abs().max())
reach = tc[tc.obs.notna()]
suff_ok = int(((reach.need < 0) | (reach.obs <= reach.need)).sum())
within = tc[(tc.need > 0) & (tc.need <= tc.nfull)]
preds += [
    ("W7", "planning formula for the size of the witness bound (three populations, 72 classifier--size cells): within 0.3 points of the observed $L$ in at least 65 cells and within 0.6 points in all",
     f"{w7_in} of {len(gc)}; largest {100 * w7_max:.2f}", bool(w7_in >= 65 and w7_max <= 0.006 and len(gc) == 72)),
    ("W8", "the number of pairs that the formula puts at one point or more differs by at most one from the observed number in all 16 population--size combinations",
     f"largest difference {w8_max} (in {int(((cnt.o - cnt.p).abs() > 0).sum())} of {len(cnt)})", bool(w8_max <= 1 and len(cnt) == 16)),
    ("W9", "the sufficient number of rows of Proposition~\\ref{prop:size} is never below the smallest size at which the bound reaches one point, and pairs whose sufficient number is within the labelled half reach one point on it",
     f"{suff_ok} of {len(reach)} pairs; {int(within.full_one.sum())} of {len(within)}", bool(suff_ok == len(reach) and within.full_one.all())),
]
both = pd.concat([W2V, W2C])
assert ((both.lower <= both.L + 1e-10) & (both.L <= both.upper + 1e-10)).all()
M("WPlanSamples", f"{len(both):,}".replace(",", "{,}"))
M("WPlanLowerGapLo", pp((both.L - both.lower).min(), 1))
M("WPlanLowerGapHi", pp((both.L - both.lower).max(), 1))
M("WPlanUpperGapHi", pp((both.upper - both.L).max(), 2))
M("WPlanCells", str(len(gc)))
M("WPlanWithin", str(w7_in))
M("WPlanMax", f"{100 * w7_max:.2f}")
M("WPlanValCells", str(len(gv)))
M("WPlanValWithin", str(int((gv.err <= 0.003).sum())))
M("WPlanValMax", f"{100 * gv.err.max():.2f}")
M("WPlanCombos", str(len(cnt)))
M("WPlanCombosDiffer", str(int(((cnt.o - cnt.p).abs() > 0).sum())))
M("WPlanReach", str(len(reach)))
M("WPlanFirstSame", str(int((reach.obs == reach.plan).sum())))
rv = tv[tv.obs.notna()]
M("WPlanValReach", str(len(rv)))
M("WPlanValFirstSame", str(int((rv.obs == rv.plan).sum())))
rat = pd.concat([rv, reach])
rat = (rat.need / rat.obs)[rat.need > 0]
M("WPlanSuffRatioLo", f"{rat.min():.0f}")
M("WPlanSuffRatioHi", f"{rat.max():.0f}")
M("WPlanSuffWithin", str(len(within)))
M("WPlanFirstLo", f"{int(reach.obs.min()):,}".replace(",", "{,}"))
M("WPlanFirstHi", f"{int(reach.obs.max()):,}".replace(",", "{,}"))
# median over classifiers of the three terms of the planning formula (ImageNet validation set), in points of L
pv = W2V.drop_duplicates("model")
la18 = np.log(18 / 0.05)
for tag, n_ in (("A", 500), ("D", 5000)):
    lam_ = W2V[W2V.n == n_].groupby("model").lam.first().reindex(pv.model).values
    M(f"WPlanTermBins{tag}", pp(np.median(pv.sum_v.values / n_), 1))
    M(f"WPlanTermBet{tag}", pp(np.median(lam_ * pv.m2.values / 2 + la18 / (n_ * lam_)), 1))
M("WPlanThetaMed", pp(pv.theta_d.median(), 1))
M("WPlanNeedL", pp(0.01 / SC, 1))
rows = []
cv = gv.groupby("n")[["o", "p"]].sum()
GRID = (500, 1000, 2500, 5000, 10000)
half = {k_: int(gc[(gc.population == k_) & (gc.full == 1)].n.iloc[0]) for k_ in ("imagenet_sketch", "imagenetv2", "income")}
for n_ in GRID + ("full",):
    cells = [str(int(cv.o[25000 if n_ == "full" else n_])), str(int(cv.p[25000 if n_ == "full" else n_]))]
    for name in ("imagenet_sketch", "imagenetv2"):
        key = half[name] if n_ == "full" else n_
        show = (name, key) in cnt.index and not (n_ == "full" and half[name] in GRID)
        cells += [str(int(cnt.o[(name, key)])), str(int(cnt.p[(name, key)]))] if show else ["--", "--"]
    e_ = gc[(gc.full == 1) & ~gc.n.isin(GRID)].err if n_ == "full" else gc[gc.n == n_].err
    lab = "whole half" if n_ == "full" else f"{n_:,}".replace(",", "{,}")
    rows.append(f"{lab} & " + " & ".join(cells) + f" & {100 * e_.median():.2f} & {100 * e_.max():.2f} \\\\")
(GEN / "table_witness_plan.tex").write_text("\n".join(rows) + "\n")
M("WCheckAdLaws", str(WCk["exact_adaptive_laws"]))
M("WCheckSizeRuns", f"{sum(s_['reps'] for s_ in WCk['size']):,}".replace(",", "{,}"))

# ------------------------------------------------------------------ amendment 9: Study W3 (label accounting)
W3G = pd.read_csv(R / "W3_grid.csv")
W3B = pd.read_csv(R / "W3_budget.csv")
W3P = pd.read_csv(R / "W3_plan.csv")
W3L = pd.read_csv(R / "W3_levels.csv")
W3N = pd.read_csv(R / "W3_nolabel.csv")
W3I = pd.read_csv(R / "W3_nolabel_inc.csv")
cnt1 = lambda d_, keys: (d_.groupby(keys + ["model"])[["plain", "adaptive"]].median() >= 0.01).groupby(level=list(range(len(keys)))).sum()
gcount = cnt1(W3G, ["bins", "n"])
bcount = cnt1(W3B, ["n_total"])
ncount = cnt1(W3N[W3N.population == "imagenet_val"], ["n_labelled"])
nconf = cnt1(W3N[W3N.population != "imagenet_val"], ["population"])
nmed = W3N[W3N.population != "imagenet_val"].groupby("population")[["plain", "adaptive"]].median()
nif, nin = W3I[W3I.probe == "fixed"], W3I[W3I.probe == "noise"]
w10 = (int((nif.plain > 0).sum()), one(nif.plain))
preds += [
    ("W10", "witness bound with a fitting half that has no labels, 450 ImageNet-C pairs (2{,}500 labelled images per direction): positive for at least 300 pairs and at least 1 point for at least 140",
     f"positive for {w10[0]}, at least 1 point for {w10[1]}", bool(w10[0] >= 300 and w10[1] >= 140 and len(nif) == 450)),
    ("W11", "its median over the 450 pairs is at least 0.70 points", f"{pp(nif.plain.median(), 2)} points", bool(nif.plain.median() >= 0.0070)),
    ("W12", "noise control: zero for all 450 pairs", f"zero for {int((nin.plain == 0).sum())} of {len(nin)}", bool((nin.plain == 0).all() and len(nin) == 450)),
]
for tag, n_ in (("B", 1000), ("K", 2000), ("C", 2500), ("D", 5000), ("E", 10000), ("G", 20000), ("H", 50000)):
    M(f"WBud{tag}", str(int(bcount.plain[n_])))
    M(f"WBudAd{tag}", str(int(bcount.adaptive[n_])))
for tag, n_ in (("B", 1000), ("C", 2500), ("D", 5000), ("E", 10000), ("F", 25000)):
    M(f"WNol{tag}", str(int(ncount.plain[n_])))
    M(f"WNolAd{tag}", str(int(ncount.adaptive[n_])))
for tag, b_ in (("Twenty", 20), ("Hundred", 100), ("FiveHundred", 500)):
    for t2, n_ in (("C", 2500), ("D", 5000)):
        M(f"WGrid{tag}{t2}", str(int(gcount.plain[(b_, n_)])))
        M(f"WGridAd{tag}{t2}", str(int(gcount.adaptive[(b_, n_)])))
M("WNolIncPos", str(w10[0]))
M("WNolIncOne", str(w10[1]))
M("WNolIncAdOne", str(one(nif.adaptive)))
M("WNolIncMed", pp(nif.plain.median(), 2))
M("WNolIncFirstOne", str(one(nif.plain_first)))
mi = nif.merge(wi[["population", "model", "plain_0.1"]], on=["population", "model"])
assert len(mi) == 450
M("WNolIncAtLeast", str(int((mi.plain >= mi["plain_0.1"]).sum())))
M("WNolIncRatio", f"{100 * mi.plain.median() / mi['plain_0.1'].median():.0f}")
for tag, k_ in (("Sk", "imagenet_sketch"), ("Vtwo", "imagenetv2"), ("Income", "income")):
    M(f"WNol{tag}One", str(int(nconf.plain[k_])))
    M(f"WNol{tag}AdOne", str(int(nconf.adaptive[k_])))
    M(f"WNol{tag}Med", pp(nmed.plain[k_], 2))
e3 = (W3P.fit_only - W3P.observed).abs()
M("WPlanFitWithin", str(int((e3 <= 0.003).sum())))
M("WPlanFitWithinVtwo", str(int((e3[W3P.population == "imagenetv2"] <= 0.003).sum())))
M("WPlanFitMax", f"{100 * e3.max():.2f}")
assert len(W3P) == 72 and (e3 <= 0.006).all()
lv = (W3L.groupby(["divisor", "population", "model"])[["plain", "adaptive"]].min() >= 0.01).groupby(level=0).sum()
for tag, d_ in (("A", 1), ("B", 2), ("C", 4)):
    M(f"WLevel{tag}", str(int(lv.plain[d_])))
    M(f"WLevelAd{tag}", str(int(lv.adaptive[d_])))
w500 = WS[WS.n == 500].groupby("model").plain.median()
M("WSizeAPos", str(int((w500 > 0).sum())))
M("WSizeAPosMax", pp(w500.max(), 2))
TOT = {k_: int(g_.n_unlabelled.iloc[0] + g_.n_labelled.iloc[0]) for k_, g_ in W3N[W3N.population != "imagenet_val"].groupby("population")}
# appendix table: three ways of counting labels (ImageNet validation set)
rows = []
fmt = lambda a_, b_: f"{int(a_)} & {int(b_)}"
for n_ in (500, 1000, 2500, 5000, 10000):
    rows.append(f"{n_:,}".replace(",", "{,}") + f" & {fmt(bcount.plain[n_], bcount.adaptive[n_])} & {fmt(ncount.plain[n_], ncount.adaptive[n_])} & "
                f"{fmt(wcount.plain[n_], wcount.adaptive[n_])} \\\\")
(GEN / "table_witness_labels.tex").write_text("\n".join(rows) + "\n")
rows = []
for b_ in (20, 50, 100, 200, 500):
    cells = [f"{int(gcount.plain[(b_, n_)])}/{int(gcount.adaptive[(b_, n_)])}" for n_ in (1000, 2500, 5000, 10000)]
    cells.append(f"{int(wbc.plain[b_])}/{int(wbc.adaptive[b_])}")
    rows.append(f"{b_} & " + " & ".join(cells) + " \\\\")
(GEN / "table_witness_grid.tex").write_text("\n".join(rows) + "\n")

# ------------------------------------------------------------------ amendment 10: Study W4 (offset without labels)
W4I = pd.read_csv(R / "W4_inc.csv")
W4O = pd.read_csv(R / "W4_other.csv")
W4C = pd.read_csv(R / "W4_confirm.csv")
M("WNolIncLarger", str(int((mi.plain > mi["plain_0.1"]).sum())))
M("WNolIncTieZero", str(int(((mi.plain == mi["plain_0.1"]) & (mi.plain == 0)).sum())))
M("WNolIncSmaller", str(int((mi.plain < mi["plain_0.1"]).sum())))
assert int((mi.plain == mi["plain_0.1"]).sum()) == int(((mi.plain == mi["plain_0.1"]) & (mi.plain == 0)).sum())
M("WNolIncFirstMed", pp(nif.plain_first.median(), 2))
i0 = W4I[W4I.rep == 0]
assert len(i0) == 450 and np.allclose(i0.sort_values(["population", "model"]).confidence_plain_both.values, nif.sort_values(["population", "model"]).plain.values, atol=1e-12)
RULES = (("Conf", "confidence"), ("Zero", "zero"), ("Comb", "combined"), ("Lab", "labelled"), ("Eq", "equal"))
for tag, k_ in RULES:
    M(f"WOffInc{tag}", str(one(i0[f"{k_}_plain"])))
    M(f"WOffIncAd{tag}", str(one(i0[f"{k_}_adaptive"])))
    M(f"WOffInc{tag}Med", pp(i0[f"{k_}_plain"].median(), 2))
    per = W4I.groupby("rep")[f"{k_}_plain"].apply(one)
    M(f"WOffInc{tag}Lo", str(int(per.min())))
    M(f"WOffInc{tag}Hi", str(int(per.max())))
for tag, k_ in RULES[:3]:
    M(f"WOffInc{tag}Both", str(one(i0[f"{k_}_plain_both"])))
dz = i0.zero_plain - i0.confidence_plain
M("WOffIncZeroWin", str(int((dz > 0).sum())))
M("WOffIncTie", str(int((dz == 0).sum())))
M("WOffIncConfWin", str(int((dz < 0).sum())))
assert ((dz == 0) <= (i0.zero_plain == 0)).all()
ten = W4I.groupby("rep").confidence_plain_both
M("WTenOneLo", str(int(ten.apply(one).min())))
M("WTenOneHi", str(int(ten.apply(one).max())))
M("WTenMedLo", pp(ten.median().min(), 3))
M("WTenMedHi", pp(ten.median().max(), 3))
inc4 = W4O[W4O.population == "income"]
M("WOffIncomeConfMed", pp(inc4.confidence_plain.median(), 2))
M("WOffIncomeZeroMed", pp(inc4.zero_plain.median(), 2))
hosp = W4C[(W4C.family == "tumour") & (W4C.population != "source_heldout")]
srcp = W4C[(W4C.family == "tumour") & (W4C.population == "source_heldout")]
sta = W4C[W4C.family == "income_states"]
assert len(hosp) == 12 and len(sta) == 100 and len(W4C) == 118
dh = hosp.zero_plain - hosp.confidence_plain
ds = sta.confidence_plain - sta.zero_plain
mx4 = np.maximum(W4C.zero_plain, W4C.confidence_plain)
q4 = mx4 > 0
ratio4 = float((W4C.combined_plain[q4] / mx4[q4]).median())
share4 = float((W4C.combined_plain[q4] > 0).mean())
sgn = (W4C.zero_plain - W4C.confidence_plain)
ks = sgn != 0
preds += [
    ("W13", "witness bound fitted without labels, tumour detection on two unseen hospitals (12 pairs): the bound with zero offset is larger than the bound with the confidence offset for at least 8 pairs",
     f"larger for {int((dh > 0).sum())}, both zero for {int(((dh == 0) & (hosp.zero_plain == 0)).sum())}", bool((dh > 0).sum() >= 8)),
    ("W14", "income models on 50 other populations (100 pairs): the bound with the confidence offset is the larger one in at least 80\\% of the pairs in which the two differ, and they differ in at least 20",
     f"{int((ds > 0).sum())} of {int((ds != 0).sum())}", bool((ds != 0).sum() >= 20 and (ds > 0).sum() >= 0.8 * (ds != 0).sum())),
    ("W15", "the larger of the two bounds, each at half the level: positive for at least 85\\% of the pairs in which either bound at the full level is positive, median ratio to the larger one at least 0.90",
     f"{int((W4C.combined_plain[q4] > 0).sum())} of {int(q4.sum())}, ratio {ratio4:.2f}", bool(share4 >= 0.85 and ratio4 >= 0.90)),
    ("W16", "noise control: zero for all 118 pairs", f"zero for {int((W4C.combined_plain_noise == 0).sum())} of {len(W4C)}", bool((W4C.combined_plain_noise == 0).all())),
]
M("WOffHospZeroWin", str(int((dh > 0).sum())))
M("WOffHospTie", str(int((dh == 0).sum())))
assert int((dh < 0).sum()) == 0 and (hosp.zero_plain[dh == 0] == 0).all()
M("WOffHospConfMed", pp(hosp.confidence_plain.median(), 2))
M("WOffHospZeroMed", pp(hosp.zero_plain.median(), 2))
M("WOffHospOne", str(one(hosp.combined_plain)))
M("WOffHospAdOne", str(one(hosp.combined_adaptive)))
M("WOffSrcMax", pp(srcp[["confidence_plain", "zero_plain"]].max().max(), 1))
M("WOffStDiffer", str(int((ds != 0).sum())))
M("WOffStConfWin", str(int((ds > 0).sum())))
M("WOffStMax", pp(sta.combined_plain.max(), 2))
M("WOffCombBase", str(int(q4.sum())))
M("WOffCombPos", str(int((W4C.combined_plain[q4] > 0).sum())))
M("WOffCombRatio", f"{ratio4:.2f}")
M("WOffNoiseZero", str(int((W4C.combined_plain_noise == 0).sum())))
M("WOffSignAgree", str(int((np.sign(sgn[ks]) == np.sign(W4C.loss_difference[ks])).sum())))
M("WOffSignBase", str(int(ks.sum())))
lv4 = W3L.groupby(["divisor", "population", "model"]).adaptive.min().unstack(0)
edge = lv4[(lv4[1] >= 0.01)].sort_values(4).iloc[0]
M("WLevelEdgeA", pp(edge[1], 2))
M("WLevelEdgeC", pp(edge[4], 3))
# appendix table: the two offsets and the combined rule
def offrow(name, d_, labels):
    w_, l_ = int((d_.zero_plain > d_.confidence_plain).sum()), int((d_.zero_plain < d_.confidence_plain).sum())
    cells = " & ".join(f"{one(d_[k + '_plain'])} & {pp(d_[k + '_plain'].median(), 2)}" for k in ("confidence", "zero", "combined"))
    return f"{name} & {len(d_)} & {labels} & {cells} & {w_} & {l_} \\\\"
th = lambda n_: f"{int(n_):,}".replace(",", "{,}")
rng_ = lambda d_: th(d_.n_labelled.iloc[0]) if d_.n_labelled.nunique() == 1 else f"{th(d_.n_labelled.min())}--{th(d_.n_labelled.max())}"
rows = [offrow("ImageNet-C, 75 domains$^\\dagger$", i0, rng_(i0))]
for name, k_ in (("ImageNet validation set$^\\dagger$", "imagenet_val"), ("ImageNet-Sketch$^\\dagger$", "imagenet_sketch"), ("ImageNetV2$^\\dagger$", "imagenetv2"), ("Income (California)$^\\dagger$", "income")):
    rows.append(offrow(name, W4O[W4O.population == k_], rng_(W4O[W4O.population == k_])))
rows.append("\\midrule")
rows.append(offrow("Tumour, two hospitals", hosp, rng_(hosp)))
rows.append(offrow("Tumour, held-out source", srcp, rng_(srcp)))
rows.append(offrow("Income, 50 populations", sta, rng_(sta)))
(GEN / "table_witness_offset.tex").write_text("\n".join(rows) + "\n")

# ------------------------------------------------------------------ amendment 11: fixed pools and sensitivity of W13 (no prediction)
W4P = pd.read_csv(R / "W4_pool.csv")
W4S = pd.read_csv(R / "W4_splits.csv")
assert len(W4P) == 118 and len(W4S) == 6 * (2 * 20 + 20 + 17)      # per classifier: 20 splits of each hospital, 20 slides, 17 patients
M("WOffCombOne", str(one(W4C.combined_plain)))
assert one(W4C.combined_plain) == one(hosp.combined_plain)
ph = W4P[(W4P.family == "tumour") & (W4P.population != "source_heldout")]
ps = W4P[W4P.family == "income_states"]
dph, dps = ph.zero_plain - ph.confidence_plain, ps.confidence_plain - ps.zero_plain
assert (dph >= 0).all() and (ph.zero_plain[dph == 0] == 0).all() and (dps >= 0).all()
M("WPoolHospZeroWin", str(int((dph > 0).sum())))
M("WPoolHospTie", str(int((dph == 0).sum())))
M("WPoolStConfWin", str(int((dps > 0).sum())))
mxp = np.maximum(W4P.zero_plain, W4P.confidence_plain)
qp = mxp > 0
M("WPoolCombBase", str(int(qp.sum())))
M("WPoolCombPos", str(int((W4P.combined_plain[qp] > 0).sum())))
M("WPoolCombRatio", f"{float((W4P.combined_plain[qp] / mxp[qp]).median()):.2f}")
assert (W4P.combined_exact_noise == 0).all() and (W4P.L_combined <= W4P.theta_pool + 1e-12).all()
M("WPoolHospOne", str(one(ph.combined_plain)))
assert one(W4P.combined_plain) == one(ph.combined_plain)
M("WPoolHospExactOne", str(one(ph.combined_exact)))
M("WPoolStExactOne", str(one(ps.combined_exact)))
assert one(W4P.combined_exact) == one(ph.combined_exact) + one(ps.combined_exact)
W4S["win"] = W4S.zero_plain > W4S.confidence_plain
assert not (W4S.zero_plain < W4S.confidence_plain).any()
wins = W4S.groupby(["kind", "rep", "population"]).win.sum()
base_ = wins.loc["split", 0]
tot = list(wins.loc["split"].groupby(level=0).sum())
for kind in ("slide", "patient"):
    for pop_ in ("hospital_1", "hospital_2"):
        tot += list(wins.loc[kind, :, pop_] + int(base_.sum() - base_[pop_]))       # the other hospital as in the original split
assert len(tot) == 57
M("WSplitCases", str(len(tot)))
M("WSplitLo", str(int(min(tot))))
M("WSplitHi", str(int(max(tot))))
M("WSplitEvals", str(len(W4S)))
wc_ = json.loads((ROOT / "ext/witness_checks.json").read_text())
M("WCheckPoolCases", str(wc_["exact_pool_cases"]))
assert wc_["checks"]["exact_coverage_fixed_pool"]

# ------------------------------------------------------------------ predictions table
order = ["K1", "K2", "K3", "K3b", "K4", "K5", "S1", "S2a", "S2b", "S3a", "S3b", "S3c",
         "S4a", "S4b", "S4c", "N1", "N2", "N3", "N4", "N5", "T1", "T2", "T3", "T4", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "P1", "P2", "P3", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W10", "W11", "W12", "W13", "W14", "W15", "W16"]
pd_ = {p[0]: p for p in preds}
assert sorted(pd_) == sorted(order)
held = sum(bool(pd_[k][3]) for k in order)
M("PredTotal", str(len(order)))
M("PredHeld", str(held))
M("PredNot", str(len(order) - held))
cut = order.index("M1")
for tag, part in (("a", order[:cut]), ("b", order[cut:])):
    (GEN / f"table_predictions_{tag}.tex").write_text("\n".join(
        f"{k} & {pd_[k][1]} & {pd_[k][2]} & {'yes' if pd_[k][3] else 'no'} \\\\" for k in part) + "\n")
(ROOT / "ext/results/predictions.json").write_text(json.dumps(
    [dict(id=k, statement=pd_[k][1], outcome=pd_[k][2], held=bool(pd_[k][3])) for k in order], indent=1))

# ------------------------------------------------------------------ figures
# Figure 2: visible and within-score parts
fig, ax = plt.subplots(figsize=(COL_W, 1.75))
fig.subplots_adjust(left=0.16, right=0.99, top=0.86, bottom=0.14)
groups = [(f"C{s}", nat[(nat.dataset == "imagenet_c") & (nat.severity == s)]) for s in range(1, 6)]
groups += [("V2", v2), ("Sk", nat[nat.dataset == "imagenet_sketch"]),
           ("LR", TT[TT.model == "logistic"]), ("GB", TT[TT.model == "boosting"])]
x = np.arange(len(groups))
V = np.array([100 * g.V.mean() for _, g in groups])
I = np.array([100 * (g.I_100.mean()) for _, g in groups])
ax.bar(x, V, 0.62, color=GREY, label="visible part")
ax.bar(x, I, 0.62, bottom=V, color=ORANGE, label="within-score part")
ax.set_xticks(x)
ax.set_xticklabels([g for g, _ in groups])
ax.set_ylabel("accuracy change (points)")
ax.axhline(0, color="k", lw=0.6)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.2, borderaxespad=0.1, columnspacing=1.2)
save(fig, "fig_natural.pdf")

# Figure 3: known-answer check and monitor ranking
fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.65))
fig.subplots_adjust(left=0.13, right=0.985, top=0.88, bottom=0.25, wspace=0.52)
ax = axs[0]
tr_, es_ = 100 * np.sqrt(k5.GL_true), 100 * np.sqrt(k5.GL_debiased.clip(lower=0))
ax.plot([0, 13.5], [0, 13.5], color=GREY, lw=0.7)
ax.scatter(tr_, es_, s=5, color=BLUE, alpha=0.5, linewidths=0)
ax.set_xlabel("true $\\sqrt{\\mathrm{GL}^R}$ (points)")
ax.set_ylabel("estimated (points)")
ax.set_title("(a) known answers", loc="left")
ax = axs[1]
mk = {"entropy": ("v", PURPLE), "margin": ("^", GREEN), "learned": ("s", BLUE), "partner": ("o", ORANGE), "both": ("D", GREY)}
short = {"entropy": "entropy", "margin": "margin", "learned": "learned", "partner": "2nd model", "both": "both"}
for s_, (mkr, col) in mk.items():
    d = mv2[mv2.stat == s_]
    ax.scatter(100 * np.sqrt(d.GL_debiased.clip(lower=0)), 100 * d.removed, s=11, marker=mkr, color=col, label=short[s_], linewidths=0)
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("source $\\sqrt{\\mathrm{GL}^R}$ (points)")
ax.set_ylabel("share removed on V2 (%)")
ax.set_title("(b) what to monitor", loc="left")
ax.set_xlim(0, 21)
ax.set_ylim(-12, 92)
ax.set_yticks([0, 20, 40])
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.03, 1.0), ncol=2, handletextpad=0.0, borderaxespad=0.0, labelspacing=0.2, borderpad=0.1, columnspacing=0.2, handlelength=1.2)
save(fig, "fig_checks.pdf")

# Appendix figure: the level curve and two laws with equal mean and variance
fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.55))
fig.subplots_adjust(left=0.13, right=0.985, top=0.88, bottom=0.27, wspace=0.42)
rho = np.linspace(0, 4, 161)
A = (np.array([0.2, 0.6, 1.0]), np.array([0.25, 0.5, 0.25]))
t4 = np.array([0.0, 0.4, 0.7, 0.9])
# four-point law with mean 0.6 and variance 0.08 on {0, 0.4, 0.7, 0.9}: solve for its masses
Am = np.vstack([np.ones(4), t4, t4 ** 2, [1, 0, 0, 0]])
p4 = np.linalg.solve(Am[:3, 1:], np.array([1, 0.6, 0.08 + 0.36]) - Am[:3, 0] * 0.1)
p4 = np.r_[0.1, p4]
assert abs(p4.sum() - 1) < 1e-12 and p4.min() > 0 and abs(p4 @ t4 - 0.6) < 1e-12 and abs(p4 @ t4 ** 2 - 0.44) < 1e-12
fa = np.array([level_profile(A[0], A[1], r)[0] for r in rho])
fb = np.array([level_profile(t4, p4, r)[0] for r in rho])
axs[0].plot(rho, np.sqrt(rho * 0.08), color=GREY, lw=0.7, ls="--", label="$\\sqrt{\\rho\\,v}$")
axs[0].plot(rho, fa, color=BLUE, lw=1.2, label="exact curve")
for xv in (0.5, 3.0):
    axs[0].axvline(xv, color="k", lw=0.4, ls=":")
axs[0].set_ylim(0, 0.6)
axs[0].set_xlabel("budget $\\rho$")
axs[0].set_ylabel("largest upward move")
axs[0].set_title("(a) three regimes", loc="left")
axs[0].legend(frameon=False, loc="lower right")
axs[1].plot(rho, fa, color=BLUE, lw=1.2, label="three-point law")
axs[1].plot(rho, fb, color=ORANGE, lw=1.2, label="four-point law")
axs[1].set_xlabel("budget $\\rho$")
axs[1].set_title("(b) same mean, variance", loc="left")
axs[1].legend(frameon=False, loc="lower right")
save(fig, "fig_regimes.pdf")
M("RegGap", f"{abs(level_profile(A[0], A[1], 3.0)[0] - level_profile(t4, p4, 3.0)[0]):.3f}")
M("RegAgree", f"{min(0.08 / 0.4 ** 2, 0.08 / 0.6 ** 2):.2f}")   # smaller of the two local limits v / z_min^2

# Figure 1: one stress test in detail (needs the cached outputs of one checkpoint)
if "--recompute-fig1" in sys.argv:
    from blindspot import pooled_curve, roles
    from pipeline import load_scalars, plug_in, readout_features, readout_score, tables
    mname, rho_ = "resnet50_v2", 0.3
    sc = load_scalars(mname)
    correct = sc["correct"].astype(float)
    fit, rate, ev = roles(0)
    X, conf, _ = readout_features(mname, "raw", fit, "f0")
    tb = tables(conf, readout_score(X, correct, fit), correct, fit, rate, ev, 20, 5, 8)
    T_, Pk_, Pb_ = plug_in(tb)
    _, W = pooled_curve(T_, Pk_, Pb_, rho_, -1, return_weights=True)
    w = np.array(W)[tb["be"], tb["ge"]]
    w /= w.mean()
    c, s = correct[ev], conf[ev]
    edges = quantile_edges(conf[fit], 20)
    b = to_bins(s, edges)
    cen = np.bincount(b, weights=s, minlength=20) / np.bincount(b, minlength=20)
    r0 = np.bincount(b, weights=c, minlength=20) / np.bincount(b, minlength=20)
    r1_ = np.bincount(b, weights=w * c, minlength=20) / np.bincount(b, weights=w, minlength=20)
    np.savez_compressed(R / "fig1_data.npz", conf=s.astype(np.float32), correct=c.astype(np.int8),
                        weight=w.astype(np.float32), cen=cen, r0=r0, r1=r1_, rho=rho_)
if "--no-fig1" not in sys.argv:
    d1 = np.load(R / "fig1_data.npz")
    s, c, w, cen, r0, r1_ = (d1[k].astype(float) for k in ("conf", "correct", "weight", "cen", "r0", "r1"))
    json.dump(dict(model="resnet50_v2", rho=float(d1["rho"]), fold=0, acc=float(c.mean()), acc_w=float(np.average(c, weights=w)),
                   conf=float(s.mean()), conf_w=float(np.average(s, weights=w))), open(GEN / "fig1.json", "w"))
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.6))
    fig.subplots_adjust(left=0.14, right=0.965, top=0.88, bottom=0.26, wspace=0.45)
    o = np.argsort(s)
    axs[0].plot(s[o], np.arange(1, len(s) + 1) / len(s), color=BLUE, lw=2.2, label="held-out source")
    axs[0].plot(s[o], np.cumsum(w[o]) / w.sum(), color=ORANGE, lw=0.9, ls="--", label="reweighted")
    axs[0].set_xlabel("confidence")
    axs[0].set_ylabel("cumulative share")
    axs[0].set_title("(a) what the monitor sees", loc="left")
    axs[0].legend(frameon=False, loc="upper left", borderaxespad=0.1, handlelength=1.5)
    axs[0].set_xlim(0, 1)
    axs[1].plot([0, 1], [0, 1], color=GREY, lw=0.5, ls=":")
    axs[1].plot(cen, r0, color=BLUE, lw=1.1, marker="o", ms=2.2, label="held-out source")
    axs[1].plot(cen, r1_, color=ORANGE, lw=1.1, marker="s", ms=2.2, label="reweighted")
    axs[1].set_xlabel("confidence")
    axs[1].set_ylabel("accuracy")
    axs[1].set_title("(b) what happens", loc="left")
    axs[1].legend(frameon=False, loc="lower right", borderaxespad=0.1, handlelength=1.5)
    axs[1].set_xlim(0, 1)
    axs[1].set_ylim(0, 1)
    save(fig, "fig_blindspot.pdf")
f1 = json.load(open(GEN / "fig1.json"))
M("FigAcc", pp(f1["acc"]))
M("FigAccW", pp(f1["acc_w"]))
M("FigDrop", pp(f1["acc"] - f1["acc_w"]))
M("FigConfMove", pp(abs(f1["conf_w"] - f1["conf"]), 2))

(GEN / "macros.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))
print(json.dumps(macros, indent=1))
print("held", held, "of", len(order))
