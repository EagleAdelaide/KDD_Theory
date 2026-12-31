# Protocol for the analyses added in the KDD version

Status: written before any of the outcomes below was computed. The freeze time
and the hash of this file are in `ext/PROTOCOL_FREEZE.txt` and in the git
history. Everything here runs on CPU from cached model outputs; no model is
trained on images and no GPU is used.

## What was already known when this was written

These analyses come after an earlier submission of the paper and its reviews,
so they are not blind to all outcomes. Known beforehand:

* the earlier coarse-bin estimates for the same eighteen checkpoints
  (grouping variance, the earlier lower bound: positive in both arms for 13 of
  18 raw and 3 of 18 temperature-scaled checkpoints);
* the earlier score-matched comparisons (target reweighted to the source
  80-bin histogram): accuracy 4.4 to 5.7 points lower than source on
  ImageNetV2 for the six primary models;
* the earlier negative control with correctness probability equal to the
  score, where the coarse-bin plug-in was positive;
* the earlier natural-shift decomposition by the old partition.

Not known beforehand: every quantity computed with score-balanced groups,
every accuracy-level (pooled-budget) quantity, the teacher-label study, the
errors of the label-free estimators on the raw targets, and all of Study T.

## Common pipeline

Source data: the 50,000 ImageNet-1K validation images; cached logits,
penultimate features and scalars of 6 primary and 12 additional public
checkpoints. Two states per checkpoint: as released (`raw`) and after
temperature scaling (`ts`, temperature fitted on the fitting set by negative
log-likelihood).

Roles: five outer folds (seed 20270214) with disjoint fitting (20,000), rate
(20,000) and evaluation (10,000) sets, the same index sets as the earlier
pipeline. For the confidence bound: two halves of 25,000 (seed 20270311),
partition fitted on one, counts taken on the other, both arms reported.

Fitted on the fitting set only: J = 20 equal-mass confidence bins; m = 5
equal-mass fine bins inside each (100 in total); the readout (logistic
regression, C = 1, on standardised confidence, top-two margin, entropy and 50
principal components of the penultimate features, target = correctness);
K = 8 quantile groups of the readout score inside every fine bin
("score-balanced groups"). m = 1 reproduces the grouping of the earlier
version and is reported for comparison. Sensitivities: m in {1, 2, 5, 10},
K in {2, 4, 8}, J in {10, 20, 40}.

Estimates: cell rates from the rate set, group shares and bin masses from the
unlabelled evaluation set. No cell is dropped. Reported quantities:

* `GL_R`: grouping variance of the cell table averaged over bins, with the
  binomial-noise correction; primary estimate of the blind-spot coefficient is
  sqrt(GL_R) (clipped at zero).
* pooled plug-in curve: largest accuracy movement over group reweightings that
  keep every bin mass, overall chi-square budget rho in
  {0.01, 0.03, 0.1, 0.3, 1, 3}, both directions.
* realised movement: the optimal downward weights are frozen, then applied to
  the evaluation labels.
* certificate: `accuracy_lcb` in `code/blindspot.py` (simultaneous
  Clopper-Pearson bounds, Bonferroni over 3JK + 2J statements, level 95%).

Label-free accuracy estimators, all functions of confidence only: average
confidence (AC), difference of confidences (DoC), average thresholded
confidence with the maximum-confidence score (ATC), and TRANSFER, the source
reliability curve on J' equal-mass source bins averaged over the target
confidence histogram.

## Study K: known-answer check on real inputs (teacher labels)

World: labels are drawn from the temperature-scaled softmax of a teacher
checkpoint (temperature fitted once on the real labels of all 50,000 images),
so the correctness probability of a student on every image is known exactly:
eta(x) = teacher probability of the class the student predicts. Teachers,
chosen by a rule on the published top-1 accuracy of the twelve additional
checkpoints: the highest (`maxvit_tiny`) and the sixth of twelve
(`deit_small_p16`). Students: the six primary checkpoints, raw. 20 label draws
(seeds 0 to 19) per student and teacher; fold 0 for estimates, arm 0 for the
certificate.

Known answers (from eta on all 50,000 images): within-score variance on 1,000
equal-mass score bins (`GL_exact`), on 100 bins (`GL_100`) and on 20 bins
(`GL_20`); for each fitted partition its true cell table (mean of eta over the
rate and evaluation images of the cell), giving the true `GL_R` and the true
pooled curve.

Predictions:

* K1. The certificate at rho = 1 (downward) is at or below the true pooled
  restricted curve in at least 95% of the 240 cases.
* K2. The noise-corrected sqrt(GL_R) is within 10% of the truth in the median
  case (ratio between 0.9 and 1.1); the uncorrected plug-in is above the truth
  in the median case.
* K3. Cross-score share: 1 - GL_exact / GL_100 is at most 5% for all twelve
  student and teacher pairs.
* K3b. True GL_R with score-balanced groups (m = 5) is at least 70% of true
  GL_R with coarse-bin groups (m = 1), median over the 240 cases.
* K4. The readout captures a minority of the heterogeneity: true GL_R / GL_100
  lies between 0.1 and 0.6 for all twelve pairs.
* K5. Across the twelve pairs, estimated GL_R (mean over draws) and GL_exact
  have Spearman correlation at least 0.6 (also reported within each teacher).

## Study S: source-side estimates on real labels

S1, control with no within-score heterogeneity. S uniform on [0.05, 0.95],
eta = S, readout score = S (the most unfavourable readout), 20,000 fitting,
20,000 rate and 10,000 evaluation points, 25,000 + 25,000 for the certificate,
200 repetitions. Prediction: mean noise-corrected GL_R with m = 5 is below
one tenth of its m = 1 value (population ratio 1/25), and the certificate at
rho = 1 equals zero in at least 99% of repetitions for both m.

S2, the eighteen checkpoints, raw and ts. Predictions:

* S2a. Noise-corrected GL_R with m = 5 is at least half of its m = 1 value for
  at least 15 of the 18 raw checkpoints.
* S2b. The downward certificate at rho = 1 is positive in both arms for at
  least 9 of the 18 raw checkpoints, and for fewer ts than raw checkpoints.

S3, held-out stress test, raw checkpoints, five folds. Predictions:

* S3a. Realised accuracy change is negative for all 18 checkpoints at
  rho = 0.1 and at rho = 1 (mean over folds), and at least half of
  sqrt(rho * GL_R) in size for at least 15 of 18 at rho = 0.1.
* S3b. The Kolmogorov-Smirnov distance between the reweighted and the
  unweighted evaluation confidences is at most 0.01 for all 18 at rho <= 1.
* S3c. Under the same weights, the change predicted by each of AC, DoC, ATC
  and TRANSFER (J' = 100) is at most 20% of the realised change in absolute
  value for at least 15 of 18 checkpoints at rho = 0.1.

## Study N: natural targets

Six primary raw checkpoints; 77 targets with cached confidences and
correctness (75 ImageNet-C domains of 5,000 images, ImageNetV2, ImageNet-
Sketch). ImageNet-R and ImageNet-A are reported separately as exploratory
because the cached predictions are 1000-way on 200-class subsets.

Source reliability curve from all 50,000 source images on J' = 100 equal-mass
bins (sensitivity 20, 50, 200). For every (checkpoint, target): total change
D = target accuracy - source accuracy; visible part V = TRANSFER - source
accuracy; within-score part I = target accuracy - TRANSFER; errors of AC, DoC
and ATC. Intervals: 1,000 bootstrap resamples of the target images (source
curve held fixed).

Implied budget: rho_min = I^2 / E_target[mu(1 - mu)], a lower bound on the
average within-bin chi-square divergence of any covariate shift that explains
I; it has this meaning only if the labelling of an input did not change.

Predictions:

* N1. I is negative with a 95% interval excluding zero in at least 70% of the
  462 pairs, and positive with an interval excluding zero in at most 5%.
* N2. The median of |I| over the 462 pairs is at least 2 points; |I| is at
  least 3 points for all six checkpoints on ImageNetV2.
* N3. Across the 462 pairs the absolute error of ATC and |I| have Spearman
  correlation at least 0.7, and the median absolute errors of AC and DoC are
  at least the median |I|.
* N4. The median rho_min lies between 0.001 and 0.3 (descriptive).
* N5. Readout-corrected estimate (cell rates from the source rate set applied
  to target cell shares; needs target features, available for ImageNetV2 and
  ImageNet-Sketch only; five folds): it removes at most 25% of |I| for all
  twelve (checkpoint, target) pairs. This predicts a weak correction.

## Study T: a tabular task with geographic shift

Data: American Community Survey public-use microdata, 2018 one-year person
files, income task as defined by Ding et al. (2021): adults with positive
income and working hours; ten features; label = income above 50,000 USD.
Source: California. Targets: the other 49 states and Puerto Rico.

Models, trained on 50% of the California rows: logistic regression on
one-hot and standardised features; histogram gradient boosting
(max_iter = 200, default depth). The remaining California rows are split into
fitting (15%), rate (20%) and evaluation (15%) sets (seed 20270214).
Confidence = max(p, 1 - p). J = 20, m = 5.

Readouts: (a) learned, histogram gradient boosting predicting correctness from
the features and the confidence, K = 8 score-balanced groups; (b) attributes,
used directly as groups inside coarse bins: sex (2), age band (4), education
(3), class of worker (3).

Per target state: D, V, I and the errors of AC, DoC, ATC as in Study N; the
observed within-bin chi-square of the group shares for each readout; the
readout-corrected estimate.

Predictions:

* T1. |I| is at least 1 point for at least half of the 50 targets, for both
  models.
* T2. The learned-readout correction lowers the mean absolute error of
  TRANSFER by at least 20% for both models.
* T3. The observed composition part is within the source curve evaluated at
  the observed budget for at least 95% of (target, bin) pairs (a consequence
  of the decomposition; checked with estimated quantities).
* T4. The median observed pooled budget along the learned readout lies between
  0.001 and 0.3 (descriptive).

It is known from the literature that part of the shift between states changes
the label given the features; the within-score part is therefore not
attributed to covariate shift alone in this study.

## Reporting rules

Every prediction is reported as held or not held, with its number. No
prediction, model, target or repetition is dropped after the fact. Any change
to this protocol after the freeze is recorded as a dated amendment below, with
the reason and with what was already known.

## Amendments

Amendment 1, 2026-12-29T13:38:18Z. Added before the results of S3 (the held-out
stress test) were looked at; the outcomes of S1, S2, Study N and Study T were
known. For S3, a 95% interval is added to every realised accuracy change: 1,000
bootstrap resamples of the evaluation images with the weights held fixed
(script `code/run_S3ci.py`). Reason: the Clopper-Pearson certificate of S2
turned out to stop growing beyond a small budget, because it moves mass
between one pair of groups per bin only; the stress test with an interval is
the stronger of the two checks and is reported next to it. No prediction is
changed.

Amendment 2, 2026-12-29T13:40:08Z. Study M (which statistic to monitor next), added
after all results of Studies K, S, N and T were known. Motivation: K4 and N5
showed that the readout built from the classifier's own features captures a
small share of the heterogeneity and corrects little on natural targets. By
the variance decomposition in the paper, the grouping variance of a statistic
R inside score levels is exactly the amount by which logging R shrinks the
squared blind-spot coefficient, so candidate statistics can be compared on
source data. Nothing of Study M had been computed when this was written.

Design. Six primary raw checkpoints, five folds, J = 20, m = 5, K = 8
score-balanced groups, same roles as the common pipeline. Each checkpoint has
a fixed partner, the next one in the list (resnet50_v1 -> resnet50_v2 ->
convnext_tiny -> vit_b_16 -> swin_t -> efficientnet_b0 -> resnet50_v1).
Candidate statistics, all label-free at deployment:
`entropy` (negative predictive entropy), `margin` (top-two margin), `learned`
(the readout of the common pipeline), `partner` (the partner's softmax
probability of the class the checkpoint predicts), `both` (the readout
refitted with the logit of `partner` added to its features).
Outcomes: noise-corrected GL_R on the source; realised held-out accuracy change
under the frozen optimal downward weights at rho = 0.1; on ImageNetV2 and
ImageNet-Sketch, the share of |I| (J = 20) removed by the corrected estimate.
Tabular counterpart: for each of the two models of Study T, the other model is
the partner; statistic `partner` only.

Predictions:

* M1. GL_R of `partner` is at least five times GL_R of `learned`, in the
  median over the six checkpoints.
* M2. The `partner`-corrected estimate removes at least 30% of |I| for at
  least 9 of the 12 (checkpoint, target) pairs.
* M3. Over the 30 (statistic, checkpoint) pairs, source GL_R and the share of
  |I| removed on ImageNetV2 have Spearman correlation at least 0.5.
* M4. On the tabular task the `partner` correction lowers the mean absolute
  error of TRANSFER by less than 10% for both models (expected because that
  shift changes the labels given the features).


Amendment 3, 2026-12-30T00:20:31Z. Extension of Study M to the 75 ImageNet-C targets, added
after every result above was known (including M1 to M4 and the per-pair values
of D, V and I on ImageNet-C from Study N) and after a first complete draft of
the paper. Nothing of this extension had been computed when this was written:
no features of the classifiers on ImageNet-C existed. Motivation: M3, the only
test of whether the source-side ranking of statistics transfers to real
targets, rests on two targets.

Design. One GPU job extracts logits and penultimate features of the six primary
classifiers on the same 5,000 images per ImageNet-C domain that Study N used
(same image order; `code/extract_inc_features.py`). Integrity gate per
(domain, classifier): the new confidences must agree with the cached ones of
Study N to within 1e-3 for at least 99.9% of images and correctness must agree
for at least 99.9%; a pair that fails is reported and excluded. The analysis is
the code path of Study M unchanged (`code/run_M.py` with the target list
replaced; five statistics, fixed partners, five folds, J = 20, m = 5, K = 8).

Outcomes per (classifier, statistic, target), mean over folds: the absolute
within-score part before and after the correction, |I_20| and |I_R|; the gain
|I_20| - |I_R| in points. Because the ratio 1 - |I_R|/|I_20| is unstable when
|I_20| is small, shares are computed as ratios of means over targets, and the
tests that use single pairs are restricted to pairs with |I_20| >= 2 points in
Study N (`ext/M2_included_pairs.csv`, written before the job was submitted:
379 of 450 pairs).

Predictions:

* M5. Over the 30 (statistic, classifier) pairs, source GL_R and the mean gain
  over the 75 targets have Spearman correlation at least 0.5.
* M6. Pooled over the 450 (classifier, target) pairs, the partner statistic
  lowers the mean of |I| by at least 15% (1 - mean|I_R| / mean|I_20|), and by
  more than the learned statistic does for at least 5 of the 6 classifiers.
* M7. Pooled over the 450 pairs, the learned statistic lowers the mean of |I|
  by less than 10%.
* M8. Among the included pairs, the partner correction reduces |I| in at least
  70%.

Budget: at most 3 GPU-hours.

Amendment 4, 2026-12-30T02:19:09Z. Added after an external critical reading of the complete
draft and of the package. Two of its points are taken up with new analyses; all
results above were known, and nothing below had been computed.

(a) Post hoc checks suggested by that reading, computed from the existing
result files before this amendment and reported in the paper as not
pre-specified: among the five candidate statistics of Study M, the two that use
a second model also have the largest source GL_R, so the rule "does the
statistic use a second model" ranks the candidates about as well as GL_R does
(Spearman 0.76 / 0.81 / 0.65 against 0.82 / 0.75 / 0.58 on ImageNetV2,
ImageNet-Sketch and ImageNet-C); among the three statistics of the classifier's
own output the correlation is 0.46 / 0.19 / -0.06; choosing the statistic with
the largest GL_R picks the best one for 3 / 3 / 1 of 6 classifiers, always
choosing the second model's probability for 5 / 5 / 5. M3 and M5 therefore do
not show that GL_R adds information beyond that rule.

(b) Study P: choosing among second models. Candidates of one family and equal
cost: for each of the six primary classifiers, the five other primary
classifiers as second model; statistic = the second model's softmax probability
of the class the classifier predicts. Source: noise-corrected GL_R (five folds,
J = 20, m = 5, K = 8, as in Study M). Targets: ImageNetV2, ImageNet-Sketch and
the 75 ImageNet-C domains; outcome per (classifier, candidate, target): gain
|I_20| - |I_R| in points (fold means), averaged over the 75 domains for
ImageNet-C. Known beforehand: 6 of the 30 (classifier, candidate) cells, namely
the fixed partners of Study M. Selection rules compared: largest source GL_R;
most accurate candidate on source; uniformly random candidate (expected value);
oracle. Primary target family: ImageNet-C.

Predictions:

* P1. The Spearman correlation between source GL_R and the ImageNet-C gain
  across the five candidates, averaged over the six classifiers, is at least 0.5.
* P2. Selecting by GL_R gives a gain at least as large as the expected gain of
  a random candidate for at least 5 of 6 classifiers, and its mean regret
  against the oracle is at most half of the mean regret of random selection.
* P3. The mean gain of selecting by GL_R is not below the mean gain of
  selecting the most accurate candidate. (The author of this amendment has no
  strong expectation here; the outcome is reported either way, together with
  the same comparisons on ImageNetV2 and ImageNet-Sketch.)

(c) Study S4: a stress test that keeps the 100-bin confidence histogram of the
evaluation sample exactly. The reweighting of Study S3 keeps coarse-bin masses
and keeps fine-bin masses only up to sampling error, because groups are fitted
on other data. New version: weights per (fine bin, group), accuracies from the
coarse cells of the rate set, shares of the groups inside every fine bin and
fine-bin masses from the unlabelled evaluation sample, one equality constraint
per fine bin, overall budget rho in {0.1, 1}; weights then applied to the
evaluation labels. 18 classifiers as released, five folds. Reported: largest
deviation of a fine-bin mass, total variation of the 100-bin and of a 1,000-bin
histogram, Kolmogorov-Smirnov distance, realised accuracy change.

Predictions:

* S4a. The largest fine-bin mass deviation is below 1e-9 for every classifier
  and fold (a check of the construction).
* S4b. The realised change at rho = 0.1 is negative for all 18 classifiers, and
  its median is at least 80% of the median of Study S3 in size.
* S4c. A finite-sample bound computed on cells (fine bin, group), which would
  certify a shift invisible to the 100-bin histogram, is positive in both arms
  for at most 3 of the 18 classifiers with two groups per fine bin (groups 1-4
  and 5-8 merged) and for none with eight groups: at this sample size the bound
  certifies invisibility to the 20-bin histogram only.

(d) Descriptive, no predictions: two-way cluster bootstrap (classifiers and
corruption types resampled) for the median within-score part on ImageNet-C and
for the pooled reduction by the second model; leave-one-classifier-out and
leave-one-corruption-type-out ranges of the same quantities.

Note to Amendment 4, 2026-12-30T02:41:42Z, written after the outcomes of Studies P and S4 were
seen. The script of Study S4 was extended after its first run by two reported
quantities that enter no prediction: a bootstrap interval of the realised
change, and a reference value for the 1,000-bin total variation (the same
weights permuted at random inside every fine bin). The realised changes of the
second run are identical to those of the first. Outcomes: S4a held, S4b held,
S4c not held (the bound with eight groups is positive for one classifier); P1,
P2 and P3 not held.

Amendment 5, 2026-12-30T03:22:35Z. An independent dataset outside ImageNet (Study C), added
after the second revision of the draft was complete. Nothing of what follows
had been computed; the download of the data had been started and no file of it
had been opened. Known beforehand: published accuracies of standard training on
this benchmark (roughly 93-98% on held-out patches of the training hospitals,
lower and strongly seed-dependent on the two other hospitals), and all results
above.

Data: Camelyon17-WILDS v1.0, tumour against normal tissue in 96 x 96 patches of
lymph-node slides from five hospitals, with the official splits: training
(three hospitals), held-out patches of the same hospitals (33,560), and the two
other hospitals as targets (34,904 and 85,054 patches). The shift is a change
of hospital (staining and scanner); the labelling rule is the same.

Classifiers: six, fine-tuned from the public ImageNet checkpoints of ResNet-50
(two checkpoints), DenseNet-121, EfficientNet-B0, ConvNeXt-T and Swin-T, with
one recipe fixed here: two output classes, 96 x 96 inputs, AdamW, learning rate
1e-4, weight decay 0.01, batch size 256, two epochs with a cosine schedule,
random flips and quarter turns, one seed, last checkpoint. No data of the two
target hospitals is used for training or for any choice. A classifier whose
accuracy on the held-out source patches is below 90%, or whose architecture
does not run at this input size, is reported as a training failure and left
out; the predictions then refer to the remaining classifiers, with the counts
below scaled in proportion and rounded up.

Source set of the analysis: the 33,560 held-out patches of the training
hospitals, five random splits into fitting (40%), rate (40%) and evaluation
(20%) sets. Confidence levels are binned on the logit difference, a monotone
function of the confidence. J = 20, m = 5 and K = 4 (four groups instead of
eight because the source set is smaller than for ImageNet; fixed here, no other
value is tried). Learned statistic: logistic regression on the logit difference
and 50 principal components of the penultimate features. Second model: each
classifier is paired with the next one in the list above (the last with the
first); statistic = the second model's probability of the class the classifier
predicts. Entropy and top-two margin are functions of the confidence for two
classes and are not candidates.

Targets: the two other hospitals, 12 classifier-target pairs. Within-score part
with 100 bins and its bootstrap interval as in Study N; corrections as in Study
M (20 bins, cells from the rate set, mean of five splits). Stress test: the
exact variant of Study S4 on the source evaluation sets.

Predictions:

* C1. The within-score part is at least 2 points in absolute size for at least
  8 of the 12 pairs.
* C2. Its 95% interval lies below zero for at least 8 of the 12 pairs.
* C3. In the exact stress test at rho = 0.1 the largest fine-bin mass deviation
  is below 1e-9 and the realised accuracy change (mean of five splits) is
  negative for every classifier.
* C4. Pooled over the pairs, the second model's probability lowers the mean
  absolute within-score part by at least 15%.
* C5. The learned statistic of the classifier's own features lowers it by less
  than 10%.

Reported without predictions: errors of AC, DoC, ATC and TRANSFER; implied
budgets; the source estimates; and the selection among the five other
classifiers as second model (the corresponding predictions of Study P failed,
so none is made here).

Note to Amendment 5, 2026-12-30T04:36:16Z, written after the outcomes of Study C were seen.
All six classifiers passed the inclusion rule (accuracy on the held-out source
patches 98.8-99.4%). Two implementation choices were made before any training
and are not in the amendment: the final forward pass that writes the logits
runs in full precision, and the archive was converted to one array on a
compute node. Outcomes: C1 held (12 of 12 pairs), C2 held (12 of 12), C3 not
held (fine-bin masses unchanged, but the realised change is negative for 4 of
6 classifiers only), C4 not held (6%), C5 held (-1%).

Amendment 6, 2026-12-30T08:30:07Z. Dependence between patches, resolution of the confidence
monitor and matched-resolution corrections on the histopathology task (Study
C2), added after a second external critical reading of the draft. CPU only; no
model is trained.

Known beforehand, and therefore not the subject of any prediction: all results
above; the number of slides and patients behind each patch set, read from the
metadata to design this study (held-out source patches: 30 slides of 26
patients; hospital 1: 10 slides of 8 patients; hospital 2: 10 slides of 9
patients); and two results that the external reader computed from the shipped
logits and reported to us: (i) the mean within-score part for 20, 50, 100,
200, 500 and 1,000 confidence bins (reported as 8.70, 8.05, 7.90, 7.87, 7.86,
7.87 points), and (ii) that TRANSFER with 100 bins on the splits of Study C
has a smaller mean absolute error (reported as 7.94 points) than the 20-bin
correction by the second model (8.23), which it beats on 9 of the 12 pairs.
Both are recomputed here and reported as descriptive, without predictions.
Nothing else of what follows had been computed.

Part A, dependence. The patches of one slide are not independent, and the
intervals of Study C resample patches with the source reliability curve held
fixed. Here whole slides are resampled with replacement, 2,000 times: the 30
source slides (bin edges and reliability curve with 100 bins recomputed from
the resampled source patches; an empty bin takes the overall source accuracy)
and, independently, the 10 slides of each target hospital. The same draws are
used for all six classifiers. Reported: the percentile 95% interval of the
within-score part for each of the 12 pairs, of its mean per hospital, and of
its share of the mean accuracy drop over the 12 pairs. The same with patients
as the resampled unit. Leave-one-slide-out: the within-score part of each pair
with each of its 10 target slides removed in turn. Because ten clusters are
few for a percentile bootstrap, a second interval is reported without a
prediction: delete-one-slide jackknife standard errors over the target slides
and over the source slides, variances added, Student t with 9 degrees of
freedom.

* C6. The slide-level bootstrap interval of the within-score part lies below
  zero for at least 8 of the 12 pairs.
* C7. For at least 10 of the 12 pairs the within-score part stays negative
  whichever target slide is removed.
* C8. The lower end of the slide-level interval of the within-score share of
  the mean accuracy drop is above 40%.

Part B, resolution (descriptive). The within-score part with 20, 50, 100, 200,
500 and 1,000 quantile bins of the source logit difference, reliability curve
from all held-out source patches, per hospital.

Part C, matched resolution. On the five splits of Study C (fitting, rate and
evaluation sets as there; bin edges and group thresholds from the fitting set,
rates from the rate set), the following estimates of the target accuracy are
compared by the mean absolute error over the 12 pairs (mean of five splits per
pair): TRANSFER with 20 bins; TRANSFER with 100 bins; 100 bins with K = 4
score-balanced groups of an additional statistic inside every bin (a cell
without rate-set patches takes the rate of its bin), for the three statistics
of Study C (learned, second model, both); and curves without bins fitted on
the rate set: isotonic regression of correctness on the logit difference
(clipped outside the source range), logistic regression on the logit
difference, and logistic regression on the logit difference and the logit of
the second model's probability. The mean of the learned statistic itself over
the target (a logistic model fitted on the fitting set) is reported as well.

* C9. With 100 bins on matched splits, the second model's probability lowers
  the mean absolute error by less than 10% of that of TRANSFER with 100 bins
  (a negative value counts as held).
* C10. The same for the learned statistic.
* C11. The isotonic curve has a mean absolute error within 0.5 points of
  TRANSFER with 100 bins on the same splits.

Reported without predictions: the number of the 12 pairs on which each
estimate has a smaller error than TRANSFER with 100 bins. The predictions C1
to C5 and their outcomes stay as recorded.

Note to Amendment 6, 2026-12-30T08:34:10Z, written after the outcomes of Study C2 were seen.
The two results reported by the external reader were reproduced (within-score
part for 20 to 1,000 bins: 8.70, 8.05, 7.90, 7.87, 7.86, 7.87 points; mean
absolute error of TRANSFER with 100 bins on matched splits 7.94 points against
8.23 for the 20-bin correction by the second model). Outcomes: C6 held (slide
level: 11 of 12 intervals below zero; patient level 12 of 12; jackknife t
interval 10 of 12), C7 held (12 of 12 pairs negative under every deletion), C8
held (share 67%, slide-level interval 53-77%), C9 held (5.5%), C10 held (-1%),
C11 held (7.82 against 7.94 points). Not predicted, and against the direction
in which C9 was written: the logistic curve in the logit difference and the
second model's logit has a mean absolute error of 6.31 points, 20% below
TRANSFER with 100 bins, and is better on 12 of 12 pairs; the mean of the
logistic model with features and second model has 5.92 points. These two are
reported as not pre-specified.

Amendment 7, 2026-12-30T09:43:00Z. A finite-sample lower bound on the blind spot of a histogram
monitor from one auxiliary score (Study W), proposed by an external reader of
the third revision together with a derivation, code and an exploratory
analysis.

The bound. M is the bin of the monitored confidence histogram, C correctness
and H = H(X) in [0, 1] a score that the monitor does not record. With
theta = E[Cov(C, H | M)] and V = E[Var(H | M)], the two targets with tilts
1 +- s (H - E[H | M]) have the source histogram and budget s^2 V, and their
accuracies differ from the source accuracy by +- s theta; so for every budget
rho the worst-case error of every histogram-only estimate is at least
min(1, sqrt(rho / V)) |theta|, and at least min(1, 2 sqrt(rho)) |theta|
because V <= 1/4. theta is bounded from below by one pooled statistic (the
smallest log product over the unknown bin means of (C + H) / 2), V from above
by Hoeffding's inequality with fixed bin centres.

Known when this amendment was written, and therefore not the subject of any
prediction: the reader's results on the ImageNet validation set for all 18
classifiers (two split designs, five auxiliary scores, bet size 0.1, level
0.05/360), which we reproduced with our own implementation to 6e-9 points;
our analytic check of both propositions; and our numerical checks
(code/witness_checks.py: exact enumeration of small samples for 2,600 source
laws with local search for violations, rows from two different laws, and
simulations with 100 bins), which found no violation. The variance-adaptive
scale min(1, sqrt(rho / V)) is our addition and has been checked on simulated
data only. No quantity of this study had been computed on ImageNetV2,
ImageNet-Sketch, the ImageNet-C domains or the income task.

Procedure, fixed here. Monitor: 100 quantile bins of the confidence, fitted on
the fitting half. Auxiliary score: 1 if the classifier and its partner predict
the same class, else 0; the partner is the next primary classifier in the
list of Study M (for the income task, the other model); the score is
replaced by its complement if its pooled within-bin covariance with
correctness is negative on the fitting half. Halves: one random permutation
(seed 20270311), each half serves once as fitting and once as labelled half,
and the smaller of the two results is reported. From the fitting half: the
offsets d (bin means of (C - H) / 2), the bin centres of H, and the bet size
lambda = min(0.4, sqrt(2 log(1/alpha) / (n m))) with m the mean square of the
score on the fitting half. Plain bound: scale min(1, 2 sqrt(rho)), level alpha
for theta. Variance-adaptive bound: level 0.8 alpha for theta and 0.2 alpha
for V. Budget rho = 0.1 (0.03, 0.3 and 1 are reported). Comparators on the
same cells, halves and level: the cell-wise Clopper-Pearson bound of the
protocol with the two groups H = 0 and H = 1, and the pooled score with
Hoeffding's inequality.

Confirmation on populations not used in developing the procedure. ImageNet-
Sketch (50,889 images) and ImageNetV2 (10,000) with the six primary
classifiers, and the income task (the California rows not used for training,
two models): 14 classifier-population pairs, alpha = 0.05/14 each. A labelled
population here is the population whose histogram would be monitored; the
bound concerns shifts away from it.

* W1. ImageNet-Sketch: the plain bound is at least 1 point for at least 5 of
  the 6 classifiers.
* W2. ImageNetV2 (5,000 labelled rows per half): the plain bound is positive
  for all 6 classifiers and at least 1 point for at least 4.
* W3. Income task: the plain bound is positive for both models.
* W4. Over the 14 pairs the plain bound is at least as large as the
  Clopper-Pearson bound for at least 12, and at least as large as the pooled
  Hoeffding bound for at least 12.
* W5. The variance-adaptive bound is larger than the plain bound for at least
  10 of the 14 pairs.
* W6. Noise control: with independent random bits as auxiliary score the
  plain bound is zero for all 14 pairs.

Reported without predictions: the 75 ImageNet-C domains with the six primary
classifiers (2,500 labelled rows per half, alpha = 0.05/450); on the ImageNet
validation set, which was used to develop the procedure: the reader's two
main settings recomputed (fixed partner, partner chosen on the fitting half),
the bound as a function of the number of labelled rows (500 to 25,000; 20
random subsamples each; alpha = 0.05/18; fixed partner) and of the number of
bins (20 to 500). The histopathology task is not analysed with this bound:
its guarantee needs independent rows, and patches of one slide are not.

Note to Amendment 7, 2026-12-30T09:45:57Z, written after the outcomes of Study W were seen.
The first run of the confirmation part stopped with a file-path error in the
income task before any result was written or inspected; the path was
corrected and the part was run again without any other change. Outcomes: W1
held (ImageNet-Sketch: at least 1 point for 6 of 6), W2 held (ImageNetV2:
positive for 6 of 6, at least 1 point for 4), W3 held (income task: positive
for both models, 0.65 and 0.14 points), W4 held (at least as large as the
Clopper-Pearson bound and as the pooled Hoeffding bound for 14 of 14), W5 held
(variance-adaptive bound larger for 14 of 14), W6 held (noise control zero for
14 of 14). Descriptive: on the 75 ImageNet-C domains with 2,500 labelled rows
the plain bound is positive for 371 of 450 pairs and at least 1 point for 230
(noise control: positive for none); on the ImageNet validation set with the
fixed partner it is at least 1 point for 0, 3, 8, 12, 14 and 14 of 18
classifiers with 500, 1,000, 2,500, 5,000, 10,000 and 25,000 labelled rows
(Clopper-Pearson: none at any size), and for 14 of 18 with 20 to 500 bins.

Clarification to Amendment 7, 2026-12-30T12:24:44Z. The "external reader" of Amendment 7 was
not a person: the construction of the bound, its derivation, the code and the
exploratory analysis came from a conversation of the authors with a
generative AI assistant (OpenAI ChatGPT) about the third revision. Our own
implementation, the analytic and numerical checks, the variance-adaptive
scale, the rule for the bet size and Study W were produced with a second
assistant (Anthropic Claude) under the authors' direction. The text of
Amendment 7 is left as it was written.

Amendment 8, 2026-12-30T12:24:44Z. Size of the witness bound for a given number of labelled
rows (Study W2), a further numerical check of the variance-adaptive bound,
and model outputs added to the package.

Statement examined. For one labelled sample of n rows let a^ be the bin means
of U = (C + H) / 2, r = (W - d(M))^2 with W = (C - H) / 2, and
theta^ = mean((U - a^)^2) - mean(r), tau^ = mean((U - a^)^2) + mean(r^2),
m^ = mean(((U - a^)^2 - r)^2). Because x - 0.693 x^2 <= log(1 + x) <=
x - 0.397 x^2 on [-0.4, 0.4], for every sample
  theta^ - 0.693 lambda tau^ - log(1/alpha) / (n lambda) <= L and
  L <= (exp(lambda theta^ - 0.397 lambda^2 m^ - log(1/alpha) / n) - 1) / lambda.
For independent identically distributed rows and B bins, with theta_d =
theta - E (d - d*)^2 and tau = E Var(U | M) + E (W - d)^4, the bounded-
difference inequality gives, with probability 1 - beta,
  L >= theta_d - 0.693 lambda tau - log(1/alpha) / (n lambda) - B / (4 n)
       - sqrt(2 log(1/beta) / n),
hence a number of rows that suffices for L >= eps ("sufficient size"; code:
witness_size.rows_needed, beta = 0.5, eps = 1 point / min(1, 2 sqrt(0.1))).
Planning formula (an approximation, not a guarantee):
  L(n) ~ theta_d - (sum over bins of Var(U | M = m)) / n - lambda m2 / 2
         - log(1/alpha) / (n lambda),   m2 = E f^2,
with the population quantities replaced by their values on the whole labelled
half and lambda the bet of Amendment 7 for n rows.

Known when this amendment was written (ImageNet validation set, the data on
which the procedure was developed; 18 classifiers, the subsamples of Study W,
alpha = 0.05/18; ext/results/W2_val.csv): both deterministic sides hold in
1,818 of 1,818 subsamples (L exceeds the lower side by 0.005 to 0.019 and is
below the upper side by at most 0.0009); the planning formula is within 0.003
of the median bound over subsamples in 104 of 108 (classifier, size) cells,
largest difference 0.0049; it gives 0, 3, 9, 12, 14, 14 classifiers with a
plain bound of at least one point at 500 to 25,000 rows against 0, 3, 8, 12,
14, 14 observed (median over subsamples); the smallest size at which the
median bound reaches one point equals the predicted one for 13 of the 14
classifiers that reach it; the sufficient size is 5 to 14 times that size.
Not computed on any other population: the bound, or any quantity of this
amendment, as a function of the number of rows.

Confirmation. ImageNet-Sketch, ImageNetV2 and the income task, the 14 pairs,
partners, bins, bet rule and level (0.05/14) of Amendment 7; first split
direction (fit on the first half, labelled rows from the second); labelled
subsamples of 500, 1,000, 2,500, 5,000 and 10,000 rows drawn without
replacement (20 each, where smaller than the half) and the whole half: 72
(pair, size) cells. "Observed" is the median of L over the subsamples of a
cell; a cell reaches one point if min(1, 2 sqrt(0.1)) times that median is at
least 0.01.

* W7. The planning formula is within 0.003 of the observed value in at least
  65 of the 72 cells and within 0.006 in all.
* W8. For each population and size (16 combinations), the number of pairs
  that the planning formula puts at one point or more differs by at most one
  from the number observed.
* W9. For no pair is the smallest size at which the bound reaches one point
  larger than the sufficient size, and every pair whose sufficient size is at
  most the labelled half reaches one point on that half.
Check, not a prediction (it is a theorem): the two deterministic sides hold
in every subsample.

Further numerical check of the variance-adaptive bound (witness_checks.py,
appended after the existing parts so that their random streams are
unchanged): exact enumeration, for one bin and 60 or 120 rows, of the
probability that the adaptive bound exceeds the true blind spot along H for
some budget in a grid, and of the probability that the variance bound is
below the true variance, for laws with small variance of H and fixed centres
that may be wrong; and the frequency with which L falls below the right-hand
side of the probability statement above in the 100-bin simulations.

Package. The confidence, correctness and predicted class of the six primary
classifiers on ImageNet-Sketch, ImageNetV2 and the 75 ImageNet-C domains are
added to the compact model outputs, so that the parts `confirm` and `inc` of
run_W.py, which is unchanged, run from the package.

Note to Amendment 8, 2026-12-30T12:26:05Z, written after the outcomes of Study W2 were seen
(ext/results/W2_confirm.csv, 1,174 subsamples). W7 held: the planning formula
is within 0.003 of the observed value in 69 of 72 cells and within 0.006 in
all (largest difference 0.0059, ImageNet-Sketch, 500 rows). W8 held: the
predicted and observed numbers of pairs at one point or more differ by at
most one in all 16 combinations (they differ in one: ImageNetV2 with 2,500
rows, 3 predicted and 4 observed). W9 held: the smallest size at which the
bound reaches one point (1,000 to 10,000 rows for the 10 pairs that reach it)
is below the sufficient size for every pair, and the four pairs whose
sufficient size is at most the labelled half (all on ImageNet-Sketch) reach
one point on it. The two deterministic sides hold in 1,174 of 1,174
subsamples. On the income task the bound does not reach one point at any
size, as the planning formula says.

Amendment 9, 2026-12-30T23:37:49Z. Label accounting for the witness bound (Study W3), after a
further critical reading of the fourth revision, carried out with a
generative AI assistant (OpenAI ChatGPT), which ran the package and reported
four additional analyses with code and result tables.

Corrections to the description of Study W, no new computation. (a) The
"labelled rows" of Amendments 7 and 8 are the rows of the labelled half. The
fitting half is labelled as well: the offsets, the orientation of H and the
second moment for the bet use its labels. With both split directions a
population of N rows uses N labels (ImageNet-Sketch 50,889, ImageNetV2
10,000, income task 97,833, each ImageNet-C domain 5,000, ImageNet validation
set 50,000). The size and bin analyses of Amendment 7 used 25,000 labelled
rows for fitting in addition to the stated number. (b) The planning formula
of Amendment 8 was evaluated with moments from the whole labelled half, from
which the subsamples were drawn; W7 to W9 therefore test how well it
describes the curve, not how well it forecasts from data available before
labels are collected. (c) With 500 labelled rows the plain bound of
Amendment 7 is positive for one of the 18 classifiers (median over
subsamples 0.12 points); it reaches one point for none.

Known when this amendment was written, reproduced with our own code
(code/run_W3.py; differences from the reader's tables at most 4e-5, on the
income task) and carrying no prediction:
* Bins crossed with labelled rows (ImageNet validation set, fitting on 25,000
  labelled rows): classifiers of 18 with a plain bound of at least one point
  at 2,500 labelled rows: 12, 9, 8, 7, 3 for 20, 50, 100, 200, 500 bins; at
  5,000 rows: 12, 12, 12, 10, 7. The statement of Amendment 7 that the bound
  does not depend on the number of bins holds at 25,000 labelled rows only.
* Total number of labels split equally between fitting and labelled rows
  (100 bins): plain / adaptive bound at one point or more for 0/0, 0/0, 0/3,
  3/5, 7/12, 12/14, 14/15, 14/15 of 18 classifiers with 500, 1,000, 2,000,
  2,500, 5,000, 10,000, 20,000, 50,000 labels.
* Planning formula with moments from the fitting half only: within 0.3
  points in 61 of 72 cells (ImageNet-Sketch 34 of 36, ImageNetV2 15 of 24,
  income 12 of 12), within 0.6 in all. It would not have met the first
  threshold of W7.
* Levels 0.05/14, 0.05/28, 0.05/56: plain bound at one point or more for 10,
  10, 10 of the 14 pairs.
* Fitting without labels (rule below), proposed and tried by the reader on
  the ImageNet validation set (plain / adaptive at one point or more for 0/0,
  2/3, 7/10, 9/12, 10/13, 12/14 of 18 with 500 to 25,000 labelled rows and
  25,000 unlabelled rows) and, first split direction, on ImageNet-Sketch
  (5/5 of 6), ImageNetV2 (3/4 of 6) and the income task (0/1 of 2).

Fitting without labels, rule fixed here as the reader stated it
(code/witness_nolabel.py). From unlabelled rows: 100 quantile bins of the
confidence; centres q = bin means of H; offsets d = (p - q) / 2 with p the
bin mean of the confidence; bet from the rule of Amendment 7 with the working
second moment mean(p (1 - p) q (1 - q)); H is the agreement with the partner
as given, without an orientation step. Proposition 3.1(ii) and Corollary D.1
apply because nothing depends on the labelled rows.

Confirmation on data on which no result of this variant exists: the 75
ImageNet-C domains with the six primary classifiers (450 pairs), partner,
halves, level (0.05/450) and aggregation (smaller of the two split
directions) of Amendment 7; in each direction 2,500 rows without labels for
fitting and 2,500 labelled rows. Known for these pairs: the bound with
labelled fitting (plain: positive for 371, at least one point for 230,
median 1.09 points). Confidence is expected to be less well calibrated under
corruption, which makes the offsets worse.
* W10. The plain bound with unlabelled fitting is positive for at least 300
  of the 450 pairs and at least one point for at least 140.
* W11. Its median over the 450 pairs is at least 0.70 points.
* W12. Noise control (random bits as score): zero for all 450 pairs.

Note to Amendment 9, 2026-12-30T23:38:45Z, written after the outcomes of the confirmation were
seen (ext/results/W3_nolabel_inc.csv). W10 held: with unlabelled fitting the
plain bound is positive for 345 of the 450 pairs and at least one point for
181. W11 held, narrowly: the median is 0.71 points against a threshold of
0.70. W12 held: zero for all 450 pairs with random bits. Against labelled
fitting on the same pairs (230 at one point or more, median 1.09 points,
with twice as many labels) the bound with unlabelled fitting is at least as
large for 157 pairs, and its median is 65% of the other.

Amendment 10, 2026-12-31T04:06:32Z. The offset of the witness bound when fitting has no labels
(Study W4), after a further critical reading of the fifth revision, carried
out with a generative AI assistant (OpenAI ChatGPT), which ran the package
again and reported three corrections and one ablation with code and result
tables. The code of this study (code/run_W4.py, code/frozen_outputs.py, the
option `offset` and the function `combined` of code/witness_nolabel.py) was
written with a generative AI assistant (Anthropic Claude) under the authors'
direction; the reader's script was read and not run.

Corrections to the description of Study W3, no new computation. (a)
Amendment 9 states that the bound without fitting labels is "at least as
large" as the bound with labelled fitting for 157 of the 450 ImageNet-C
pairs. Of these, it is larger for 80 and both bounds are zero for 77; it is
smaller for 293. (b) The outcome of W10 to W12 is the smaller bound of the
two split directions; computing it uses the labels of all 5,000 images of a
domain, 2,500 in each direction. One direction alone uses 2,500 labels and
gives a plain bound of at least one point for 194 pairs (median 0.84
points). (c) The estimate of GL^R is a point estimate and can exceed GL^R;
only the population quantity is a lower bound on GL.

Computing note. The outputs of the two income models on the California
half are now stored (ext/frozen/income_ca.npz, written by
code/frozen_outputs.py) and read by run_W.py, run_W2.py and run_W3.py in
place of a new fit, because a reader with another library version obtained
1.000 in place of 1.005 points for one bound. With the stored outputs all
result files of these scripts are byte-identical to the earlier ones.

Known when this amendment was written, reproduced with our own code
(code/run_W4.py parts `inc` and `other`; differences from the reader's
table at most 1e-16) and carrying no prediction:
* Ten random splits of each ImageNet-C domain (the first is the split of
  Amendment 9). Outcome of W10 and W11 over the ten splits: 181 to 189 pairs
  at one point or more, median 0.704 to 0.726 points.
* The offset. For a guess r of the bin accuracy mu the offset is
  d = (r - q) / 2, and by the identity behind Proposition D.2 the bound
  targets theta_H - E (r - mu)^2 / 4. Amendment 9 uses r = p (bin
  confidence), which loses a quarter of the squared calibration error of the
  bins. The reader tried r = q, that is d = 0, which loses E (q - mu)^2 / 4.
  ImageNet-C, first split direction, 2,500 labels per domain, plain /
  adaptive bound at one point or more: 194 / 210 pairs with r = p, 258 / 276
  with d = 0 (medians 0.84 / 0.90 and 1.25 / 1.37 points); over the ten
  splits 194 to 210 against 244 to 266 (plain). Pair by pair on the first
  split the plain bound with d = 0 is larger for 355, equal for 51 (all
  zero) and smaller for 44. Smaller of two directions: 181 / 193 against
  236 / 249. Labelled fitting, which uses 5,000 labels: 244 / 261 in the
  first direction. The 2,500 labels split equally between fitting and
  labelled rows: 157 / 160.
* Other populations, first direction, r = p against d = 0, plain bound at
  one point or more: ImageNet validation set 12 against 14 of 18,
  ImageNet-Sketch 5 against 5 of 6, ImageNetV2 3 against 4 of 6, income task
  0 against 0 of 2 with medians 0.41 against 0.21 points (adaptive: 1
  against 0). On the income task d = 0 is the worse choice: the two models
  agree on 92% of the rows and are correct on 82%, so q is far from mu,
  while the confidence is calibrated.
* The sign of the difference between the two plain bounds equals the sign
  of the labelled estimate of the difference in loss, mean of
  (W - d)^2 - W^2 over the labelled rows, in 398 of the 399 ImageNet-C pairs
  in which the bounds differ. The two quantities share the labelled rows, so
  this checks the identity and is not an independent test. The same
  estimate from the fitting half is biased at 25 rows per bin and agrees in
  253 of 399.

Rule fixed here (code/witness_nolabel.py, function `combined`). Both
offsets are computed from the same unlabelled rows, each bound at half the
level, and the larger bound is reported. It is valid at the full level by
the union bound. On the development data above (ImageNet-C, first
direction) it reaches one point for 251 / 266 pairs, is positive for 394 of
the 399 pairs in which either single bound at the full level is positive,
and its median ratio to the larger single bound is 0.97.

Confirmation on populations on which no witness bound of any kind and no
agreement rate between models had been computed.
* Tumour detection (Study C): the six fine-tuned classifiers in the order
  of code/run_C.py, each with the next one as partner; three populations:
  held-out source hospitals (33,560 patches), hospital 1 (34,904) and
  hospital 2 (85,054); 18 pairs, level 0.05/18. Known: accuracies (0.99 on
  the source, 0.90 to 0.92 and 0.81 to 0.89 on the two hospitals) and the
  results of Study C. Patches of one slide are dependent; the bound refers
  to the population of patches from which the two halves are drawn at
  random.
* Income: the two California models applied to each of the 50 other
  populations of Study T (49 states and Puerto Rico, 3,064 to 135,924
  rows), each model with the other as partner; 100 pairs, level 0.05/100;
  outputs stored in ext/frozen/income_states.npz before any bound was
  computed. Known: the results of Study T and of the California half above.
* Each population is split once (the first split of Amendment 7): one half
  is used without labels for fitting, the other half with labels; 100 bins,
  rho = 0.1. Outcomes refer to this direction and the plain bound; the
  smaller of two directions and the adaptive bound are reported as well.
* W13. On the two unseen hospitals (12 pairs) the bound with d = 0 is
  larger than the bound with r = p for at least 8 pairs. Reason: a binary
  classifier under shift is expected to be overconfident by more than its
  agreement with a second classifier exceeds its accuracy.
* W14. On the 50 income populations the bound with r = p is the larger one
  in at least 80% of the pairs in which the two bounds differ, and they
  differ in at least 20 pairs. Reason: as on the California half, two models
  of a noisy binary label agree far more often than they are correct.
* W15. Over all pairs in which either single bound at the full level is
  positive, the combined bound is positive for at least 85% and the median
  of its ratio to the larger single bound is at least 0.90.
* W16. With H replaced by random bits (seed 20270312 plus the number of
  rows) the combined bound is zero for all 118 pairs.
Reported without prediction: the held-out source population, the number of
pairs at one point or more, and the agreement in sign with the labelled
estimate of the difference in loss.

Note to Amendment 10, 2026-12-31T04:07:44Z, written after its outcomes
(ext/results/W4_confirm.csv). All four predictions held; W13 met its
threshold exactly.
* W13 held: on the two hospitals the bound with d = 0 is larger for 8 of the
  12 pairs; for the other 4 both bounds are zero. In the smaller of two
  directions: larger for 8, both zero for 4. Median over the 12 pairs 0.48
  against 0.40 points; one point or more for 3 against 3 pairs (adaptive: 5
  against 3).
* W14 held: on the 50 income populations the bounds differ in 61 pairs and
  the bound with r = p is the larger one in all 61 (positive for 61 against
  24 pairs; largest bound 0.65 against 0.42 points; none reaches one point).
* W15 held: either single bound is positive in 74 of the 118 pairs; the
  combined bound is positive in 72 of them (97%; the other two are bounds
  below 0.005 points on the held-out source population) and the median
  ratio to the larger single bound is 0.965.
* W16 held: zero for all 118 pairs.
Without prediction: on the held-out source population (accuracy 0.99) the
bounds are positive for 3 of 6 pairs and at most 0.2 points. The sign of the
difference between the two bounds equals the sign of the labelled estimate
of the difference in loss in all 74 pairs in which they differ.
Correction of a statement of Amendment 10: the accuracies quoted there for
the two hospitals (0.90 to 0.92 and 0.81 to 0.89) were those of three of
the six classifiers; over all six they are 0.90 to 0.92 and 0.75 to 0.93.
Mean confidence is 0.94 to 0.97 on both hospitals and the agreement with the
partner 0.87 to 0.96; on the income populations accuracy is 0.70 to 0.82,
mean confidence 0.79 to 0.83 and agreement 0.88 to 0.92.

Amendment 11, 2026-12-31T04:52:55Z. A fixed pool of rows for the witness bound, after a
further critical reading of the sixth revision, carried out with a
generative AI assistant (OpenAI ChatGPT), which ran the package again and
reported one gap in the guarantee, a proposition that closes it, and
sensitivity checks, with code and result tables. Our code for this
amendment (parts `pool` and `splits` of code/run_W4.py, the function
`pool_bounds` of code/witness_nolabel.py, part 6 of code/witness_checks.py)
was written with a generative AI assistant (Anthropic Claude) under the
authors' direction; the reader's scripts were read and not run. This
amendment records analyses whose outcomes were known when it was written. It
contains no prediction, and none of its numbers is counted with the
predictions.

The gap. Proposition 3.1(ii) needs independent labelled rows and offsets
fixed before they are seen. Patches of one slide are dependent, so for the
tumour populations of Amendment 10 the bound was said to refer to the
patches at hand. For a fixed set of rows, however, the procedure of
Amendment 10 fits bins and offsets on the complement of the labelled half,
so they depend on which rows were drawn, and the proof does not cover that.
The outcomes of W13 to W16 stand as the pre-specified comparison of the two
offsets; the level of those bounds is not established for the tumour
populations.

The statement (Proposition D.3 of the paper). For a fixed pool of N rows
with bins, score, offsets and bet computed from the unlabelled outputs of
all N rows, and labels revealed on n rows drawn uniformly without
replacement, the bound L of Proposition 3.1(ii) is at most the pooled
within-bin covariance theta_N of the pool with probability at least
1 - alpha over the draw. Proof: at the bin means of the pool the numbers
y_i = 1 + lambda f(Z_i) are fixed and non-negative with mean at most
1 + lambda theta_N; the mean of their products over subsets of size n is at
most the n-th power of their mean (Maclaurin's inequality; equivalently
Hoeffding's comparison of sampling without and with replacement for the
convex function exp of a sum of logarithms); Markov's inequality finishes.
The statement concerns the rows of the pool and says nothing about other
slides, patients or populations. The variance of the score within bins is
known for the pool, so the scale min(1, sqrt(rho / V_N)) needs no
confidence bound.

Reproduced with our own code (ext/results/W4_pool.csv, W4_splits.csv;
differences from the reader's tables at most 1e-16):
* The 118 pairs of Amendment 10 as fixed pools, the labelled half of
  Amendment 10 as the draw, same levels: on the two hospitals the bound with
  d = 0 is larger for 8 of 12 pairs and both are zero for 4; on the 50
  income populations the bound with r = p is larger in all 66 pairs in which
  the two differ; the combined bound is positive in 74 of the 79 pairs in
  which either single bound is positive (median ratio 0.963) and zero for
  all 118 pairs with random bits; it reaches one point for 3 hospital pairs
  and no other pair, and with the known variance as scale for 5 hospital
  pairs and 2 income pairs (largest income value 1.01 points). With all
  labels, which the procedure does not use, the bound is below theta_N in
  all 118 pairs.
* W13 with the procedure of Amendment 10 under 20 random splits (the first
  is the original), with each of the 20 slides removed, and with each of the
  17 patients removed: the bound with d = 0 is larger for 8 or 9 of the 12
  pairs in every case and smaller in none of the 462 evaluations. These
  repetitions share the data and are a description of sensitivity.
* Part 6 of code/witness_checks.py enumerates every subset for 300 small
  pools (8 to 14 rows): the expectation of exp(ell) is at most
  (1 + lambda theta_N)^n (largest ratio 0.995) and the probability that the
  bound exceeds theta_N never exceeds alpha, for each offset and for the
  larger of the two at half the level each.
