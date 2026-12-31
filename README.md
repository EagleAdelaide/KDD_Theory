# What Confidence Monitoring Cannot See: code, protocol and results

Anonymous package for the submission. All analyses run on a CPU; a GPU is needed only to compute model outputs.

## Contents

| Path | What it is |
|---|---|
| `code/blindspot.py` | Core routines: score-balanced groups, noise-corrected grouping loss, worst-case reweighting (level curve and pooled budget), finite-sample bound, confidence-based accuracy estimators |
| `code/pipeline.py` | Data roles, learned statistic, cell tables, stress test |
| `code/theory_checks.py` | Numerical checks of the theorems (solver against a general solver, square-root law, decomposition identity, identification interval and midpoint for any budget, coverage of the bound) |
| `code/run_K.py` | Known-answer study with teacher-drawn labels |
| `code/run_S.py`, `run_S1.py`, `run_S3ci.py`, `run_ref.py` | Source-side estimates, control without grouping loss, stress-test intervals, upper bracket |
| `code/run_S4.py` | Stress test that keeps the 100-bin confidence histogram exactly; finite-sample bound on fine cells |
| `code/run_N.py` | Natural image shifts |
| `code/prep_T.py`, `run_T.py`, `run_T2.py` | Tabular income task |
| `code/run_M.py`, `run_M2.py` | Candidate monitor statistics on ImageNetV2 and ImageNet-Sketch, and the replication on 75 ImageNet-C domains |
| `code/run_P.py` | Selection among five candidate second models (ImageNetV2, ImageNet-Sketch, 75 ImageNet-C domains) |
| `code/extract_inc_features.py` | Forward pass of the six primary classifiers over ImageNet-C (GPU) for the replication |
| `code/camelyon_prepare.py`, `camelyon_train.py`, `run_C.py` | Independent dataset (Camelyon17-WILDS): archive to array, fine-tuning of six classifiers (GPU), analysis |
| `code/camelyon_groups.py`, `run_C2.py` | Same dataset: slide and patient of every evaluated patch; slide-level and patient-level intervals, leave-one-slide-out, 20 to 1,000 confidence bins, estimates on matched splits |
| `code/witness.py`, `witness_checks.py`, `run_W.py` | Finite-sample witness bound from one auxiliary score: the bound, its numerical checks (exact enumeration of small samples, simulations), and Study W (ImageNet validation set, ImageNet-Sketch, ImageNetV2, income task, 75 ImageNet-C domains, number of labelled rows, number of bins) |
| `code/run_W4.py`, `frozen_outputs.py` | The offset of the witness bound when fitting has no labels (offset from the bin confidence, zero offset, the larger of the two at half the level each): comparison on the image populations and the income task, confirmation on tumour detection and 50 further income populations; the same pairs as fixed pools of rows (Proposition D.3) and the sensitivity of the comparison on the hospitals to the split, to single slides and to single patients; stored outputs of the two income models (`ext/frozen/`) |
| `code/witness_nolabel.py`, `run_W3.py` | Label accounting for the witness bound: fitting without labels, a total number of labels split between fitting and labelled rows, bins crossed with labelled rows, the planning formula with moments from the fitting half, other levels; confirmation of the unlabelled fit on 75 ImageNet-C domains |
| `code/witness_size.py`, `run_W2.py` | Size of the witness bound (Proposition D.2): the two deterministic sides, the sufficient number of rows and the planning formula; Study W2 on the ImageNet validation set and on ImageNet-Sketch, ImageNetV2 and the income task |
| `code/make_paper_assets.py` | Every number, table and figure of the paper, from the result files |
| `code/export_compact.py` | How the compact model outputs in this package were written |
| `ext/PROTOCOL.md`, `ext/PROTOCOL_FREEZE.txt` | Protocol with all predictions, its freeze record, and eleven dated amendments |
| `ext/protocol_versions/` | The protocol as frozen and as it stood after each amendment, with the hash of every version |
| `ext/M2_included_pairs.csv` | Pairs used by prediction M8, fixed before the replication was run |
| `ext/results/` | All result files (CSV), `predictions.json`, data of Figure 1 |
| `ext/theory_checks.json`, `ext/witness_checks.json` | Output of the theory checks and of the checks of the witness bound |
| `model_outputs/` | Compact model outputs: per-image scalars of the 18 source classifiers; confidence and correctness of the six primary classifiers on 79 targets |
| `cache_cam/outputs/` | Logits, labels and splits of the six fine-tuned classifiers on all Camelyon17-WILDS patches outside the training split; training records |
| `data/acs_income/` | Processed income task, one file per state (from public census microdata) |
| `data/fetch_acs.sh` | Downloads the raw census files |
| `paper/` | LaTeX source of the paper |

## Requirements

Python 3.9 with the packages in `requirements.txt`
(numpy, scipy, pandas, scikit-learn, matplotlib). Set
`OMP_NUM_THREADS=1` on shared machines.

## What can be reproduced from this package alone

1. All numbers, tables and figures of the paper from the result files:
   `python code/make_paper_assets.py` writes `paper/generated/` and `paper/figs/`.
   `bash paper/build.sh` then builds the PDF (needs TeX Live with `acmart`).
2. Theory checks: `python code/theory_checks.py` (about a minute).
3. Natural image shifts, main table: `python code/run_N.py` rewrites
   `ext/results/N_pairs.csv` from `model_outputs/` (the part that needs target
   features is skipped and its shipped result file is kept).
4. Upper bracket and control: `python code/run_ref.py`, `python code/run_S1.py`.
5. Tabular task: `python code/run_T.py data/acs_income` and
   `python code/run_T2.py data/acs_income`. To rebuild `data/acs_income` from the
   raw public files: `bash data/fetch_acs.sh`, then
   `python -I code/prep_T.py data/raw/acs2018 data/acs_income`.

6. Histopathology task, split of the accuracy change: `python code/run_C.py`
   rewrites `ext/results/C_models.csv` and `C_pairs.csv` from `cache_cam/outputs/`.

7. Histopathology task, dependence between patches, resolution and matched
   splits: `python code/run_C2.py` (a few minutes with six processes) rewrites
   `ext/results/C2_dependence.csv`, `C2_pooled.csv`, `C2_bins.csv` and, in
   `C2_matched.csv`, every row that does not need penultimate features (the
   rows of four estimates that do are kept as shipped). The slide and patient
   of every patch are in `cache_cam/outputs/groups.npz`, in the row order of
   the logits; identifiers are those published with the dataset.

8. Witness bound: `python code/witness_checks.py` (about six minutes) rewrites
   `ext/witness_checks.json`. All five parts of Study W run from this package
   (a second argument sets the number of processes): `python code/run_W.py val`,
   `size` and `bins` rewrite `ext/results/W_val.csv`, `W_size.csv` and
   `W_bins.csv` from `model_outputs/`; `python code/run_W.py confirm` rewrites
   `W_confirm.csv` (ImageNet-Sketch, ImageNetV2, income task) and `python code/run_W.py inc` rewrites
   `W_inc.csv` (75 ImageNet-C domains); each part takes well under a minute. For these two
   parts the package holds the confidence, correctness and predicted class of
   the six primary classifiers on every target
   (`model_outputs/empirical_extension/e3_revised_natural_shift/cache/` and
   `cache_inc/`), which is all the bound uses. `python code/run_W2.py val` and
   `python code/run_W2.py confirm` rewrite `W2_val.csv` and `W2_confirm.csv`
   (size of the bound, planning formula). `python code/run_W3.py <part>` with
   `grid`, `budget`, `plan`, `levels`, `nolabel` and `nolabel_inc` rewrites
   `W3_grid.csv`, `W3_budget.csv`, `W3_plan.csv`, `W3_levels.csv`,
   `W3_nolabel.csv` and `W3_nolabel_inc.csv` (label accounting; each part takes
   under a minute with six processes).
   `python code/run_W4.py <part>` with `inc`, `other`, `confirm`, `pool` and
   `splits` rewrites `W4_inc.csv`, `W4_other.csv`, `W4_confirm.csv`,
   `W4_pool.csv` and `W4_splits.csv` (offset of the bound without fitting
   labels, fixed pools, sensitivity; under a minute each).
   All of these scripts read the outputs of the two income models from
   `ext/frozen/` (probability of the positive class and label for the
   California half and for the 50 other populations), so their results do not
   depend on the version of scikit-learn. `python code/frozen_outputs.py` fits
   the two models again and rewrites these files; with another library
   version the third digit of an income bound can then change.

## What needs the full model outputs

`run_K.py`, `run_S.py`, `run_S3ci.py`, `run_S4.py`, `run_M.py`, `run_M2.py`, `run_P.py` and the second part of
`run_N.py` need logits and penultimate features of the classifiers (about
11 GB for the source set), which are too large for this package. They are
obtained with one forward pass of each public checkpoint over the 50,000
ImageNet-1K validation images, with the preprocessing that belongs to the
checkpoint. Expected layout under the directory named by the environment
variable `BLINDSPOT_CACHE` (default `model_outputs/`):

```
multiarch_fragility/cache/<primary model>/{scalars.npz, logits.npy, penultimate.npy}
architecture_breadth/cache/<other model>/{scalars.npz, logits.npy, penultimate.npy}
natural_shift/cache/<target>__full.npz
empirical_extension/e3_revised_natural_shift/cache/<imagenetv2|imagenet_sketch>/<model>.npz,
    <model>__logits.npy, <model>__penultimate.npy
```

The ImageNet-C replication reads `cache_inc/<domain>/` in the package root, written by
`extract_inc_features.py` from the four published ImageNet-C archives (about 20 GB):

```
cache_inc/<corruption>_s<severity>/<model>.npz, <model>__logits.npy, <model>__penultimate.npy, integrity.json
```

The histopathology task needs the published Camelyon17-WILDS v1.0 archive
(about 10 GB): `python -I code/camelyon_prepare.py <archive> cache_cam/data`
(CPU), then `python code/camelyon_train.py <model> cache_cam/data cache_cam/outputs`
for each of the six models listed in the script (a few minutes each on one
GPU), then `python code/camelyon_groups.py`, `python code/run_C.py` and
`python code/run_C2.py`. The penultimate features written by the
training script (about 2 GB) are needed for the learned statistic and are not
in this package.

`logits.npy` is float32 of shape (50000, 1000); `penultimate.npy` is the input
of the final linear layer, float32 of shape (50000, d); `scalars.npz` holds
`ground_truth`, `predicted_class`, `correct`, `confidence` (largest softmax
probability), `margin` (top-two probability difference) and `entropy`, in the
order of the validation set. Model names are listed in `code/pipeline.py`; the
six primary classifiers are torchvision checkpoints and the twelve others are
timm checkpoints.

## Paper items and their sources

| Item | Script | Result files |
|---|---|---|
| Figure 1 | `run_S.py` pipeline, one split | `fig1_data.npz` |
| Figure 4a, known-answer table (appendix) | `run_K.py` | `K_truth.csv`, `K_draws.csv` |
| Table 1, appendix table of all classifiers | `run_S.py`, `run_S3ci.py`, `run_W.py` | `S_folds.csv`, `S_cert.csv`, `S_stress.csv`, `S3_ci.csv`, `W_val.csv` |
| Witness bound (Sections 3.3 and 4.2, Table 2, Appendix D) | `witness.py`, `witness_checks.py`, `run_W.py` | `W_val.csv`, `W_confirm.csv`, `W_inc.csv`, `W_size.csv`, `W_bins.csv`, `../witness_checks.json` |
| Size of the witness bound (Proposition D.2, Table 4) | `witness_size.py`, `run_W2.py` | `W2_val.csv`, `W2_confirm.csv` |
| Offset without labels (Section 4.2, Table 5, Appendix D) | `witness_nolabel.py`, `run_W4.py` | `W4_inc.csv`, `W4_other.csv`, `W4_confirm.csv`, `W4_pool.csv`, `W4_splits.csv` |
| Labels, bins and fitting without labels (Section 4.2, Tables 6 and 7, Appendix D) | `witness_nolabel.py`, `run_W3.py` | `W3_grid.csv`, `W3_budget.csv`, `W3_plan.csv`, `W3_levels.csv`, `W3_nolabel.csv`, `W3_nolabel_inc.csv` |
| Exact stress test and fine-cell bound (Section 4.2, appendix table) | `run_S4.py` | `S4_exact.csv`, `S4_cert.csv` |
| Control without grouping loss | `run_S1.py` | `S1_control.csv` |
| Table 3, Figure 2 | `run_N.py`, `run_T.py` | `N_pairs.csv`, `N_readout.csv`, `T_targets.csv` |
| Table of candidate statistics (appendix), Figure 4b, severity table | `run_M.py`, `run_M2.py`, `run_T2.py` | `M_source.csv`, `M_targets.csv`, `M2_targets.csv`, `M2_integrity.csv`, `T_partner.csv` |
| Selection among second models (Section 4.4, appendix table) | `run_P.py` | `P_source.csv`, `P_targets.csv` |
| Checks not pre-specified, cluster bootstrap, leave-one-out (Sections 4.3, 4.4) | `make_paper_assets.py` | the files above |
| Histopathology task (Section 4.3, Table 3, appendix tables) | `camelyon_train.py`, `run_C.py`, `run_C2.py` | `C_models.csv`, `C_pairs.csv`, `C_source.csv`, `C_targets.csv`, `C2_dependence.csv`, `C2_pooled.csv`, `C2_bins.csv`, `C2_matched.csv` |
| Predictions table | `make_paper_assets.py` | `predictions.json` |

## Protocol

`ext/PROTOCOL.md` fixes designs, thresholds and predictions. Its hash at the
time of the freeze is in `ext/PROTOCOL_FREEZE.txt` and refers to the file
before any amendment; that file and the file after each of the eleven amendments
are in `ext/protocol_versions/` with their hashes
(`cd ext/protocol_versions && sha256sum -c SHA256SUMS`). All 62 predictions and
their outcomes are in `ext/results/predictions.json`; 47 held and 15 did not.
