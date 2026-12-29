# Experiment log

Hypothesis and decision criterion are written here before each run. Results are
added afterwards, including the ones that contradict earlier claims.

That rule applies from R01 on. The competition entries below (C01-C06) were
reconstructed afterwards from the author's notes (`docs/methodology.md` in the
initial commit, 206551d): **no adoption criterion was fixed before those runs**,
and each change was judged on the public leaderboard, which is noisy and was
read many times.

## Competition (2026, reconstructed; criteria not fixed before)

Problem framing, from the author's notes: each sample is one pixel with 12 bands
x 12 months and no coordinates; training pixels are complete, and each test
pixel observes one window of 4-6 consecutive months plus optical-only gaps
(`results/test_missingness_summary.csv`). Diagnoses recorded at the time:

- Internal cross-validation on complete training pixels read about 0.97-0.99
  while the public leaderboard read 0.80-0.91, so source-only validation was not
  a reliable guide (author's notes; the individual runs were not kept).
- An adversarial classifier separates training from test pixels almost
  perfectly (reimplementation: AUC 0.9985, `results/reimplementation_original/adversarial.csv`).

Public leaderboard history (`results/leaderboard.csv`; C01-C05 in the order of the author's notes):

| ID | Change | Criterion fixed before | Public score | Decision |
|---|---|---|---|---|
| C00 | Raw 144 bands into LightGBM (position in the sequence not recorded) | none | 0.570 | Rejected |
| C01 | Initial baseline | none | 0.777 | Starting point |
| C02 | `-9999` to NaN, NaN-aware features, fixed 0.5 threshold | none | 0.803 | Adopted |
| C03 | Transferability selection, top 18 (transductive) | none | 0.881 | Adopted |
| C04 | Percentiles instead of mean-type statistics | none | 0.907 | Adopted |
| C05 | Confident self-training, 4 iterations, threshold 0.85 | none | 0.9109 (private 0.9092) | Adopted, final |

Notes on these entries:
- C03-C04: the largest gain came from the selection (+0.078), not from the
  percentiles (+0.026). It is not recorded whether C03 already used the
  missing-data augmentation; C04 did. The C04 gain may therefore mix
  percentiles and augmentation. R01 does not confirm either the percentiles
  (under augmentation) or the top-18 selection.
- N = 18 and the 0.85 threshold: selection procedure not recorded.
- The augmentation drops each month independently at the test set's monthly
  rate; it does not reproduce the test's consecutive windows.

Tried during the competition, not reproducible here (no code or identifiable
submission in this repository; no scores are reported): covariance alignment
(CORAL), domain-adversarial training (DANN), a temporal Transformer with
self-supervised pre-training, harmonic regression features, probability
calibration (Saerens EM, isotonic) and ensembles of HistGBM / random forest
with LightGBM.

Post-mortem (author's notes): final rank 123 of 604; public 0.9109, private
0.9092. Several teams scored higher on the private split and kept their scores
from public to private, so there was generalisable signal this approach did not
capture. Revisiting the published top solutions is the open lead.

## R01 — Multi-seed rerun of the controlled experiment (reimplementation)

Date written: 2026-12-28, before running.

**Context.** The original script of the controlled experiment (SBSR 2027 paper,
Section 2.4) was lost. `scripts/experiments/controlled_experiment.py` is a
reimplementation from the paper's description. A single-seed run (seed 42)
differed from the paper's values by up to 0.008. A single seed cannot tell
whether the differences claimed in the paper exceed split, mask and model
noise.

**Questions.**
1. Do the paper's comparisons hold over 10 seeds: percentiles vs. means,
   top-18 vs. all 85 features, consecutive windows vs. independent months, and
   all 85 + windows vs. means + windows?
2. Does the top-18 selection change when it is computed inside each training
   fold (no validation labels) instead of once on the full training set?
3. Does correcting the water-frequency features (divide by the observed months
   instead of 12) change any of the above?

**Design.**
- Seeds 42-51 (10). Each seed sets the stratified 5-fold split, the 3
  test-like validation masks per fold, the augmentation masks and the LightGBM
  `random_state`. Seed 42 reproduces the single-seed run.
- Seed score = mean over 5 folds x 3 masks of 0.6 F1 (threshold 0.5) + 0.4 ROC-AUC.
- Feature sets: raw 144 bands; mean/min/max/std + water; percentiles + water;
  all 85; top-18 global (ranking on the full Train vs. Test, as in the
  submitted pipeline); top-18 per fold (ranking on the training fold vs. Test,
  without validation labels).
- Augmentation: none; independent months; consecutive windows.
- Two variants: `original` (features as submitted, frequencies over 12
  months) and `fixed` (frequencies over observed months).

**Decision criterion (fixed before running).**
- For each comparison A vs. B, within one augmentation and one variant, the
  paired difference d_s = score(A) - score(B) uses the same folds and masks.
  Report mean(d), s.d.(d), the 95 % t-interval mean ± 2.262 · s.d. / sqrt(10),
  and the number of seeds with d > 0.
- "A better than B": interval entirely above 0.
- "B better than A": interval entirely below 0.
- "No practical difference": interval entirely inside ±0.005. The margin is
  about half of the fold s.d. seen in the single-seed run (0.003-0.016).
- Anything else: "unresolved". "Do not differ" is never written for an
  unresolved comparison.
- Paper sentence "two leaderboard gains are not confirmed by the controlled
  validation": it holds if neither percentiles vs. means nor top-18 vs. all is
  "A better than B" under independent-month augmentation (the augmentation of
  the submitted pipeline). The other augmentations are reported as well.
- Paper sentence "the best combination is all 85 features with consecutive
  windows": supported if it has the highest mean and is "better than" the
  runner-up; compatible if it has the highest mean but the comparison is
  unresolved or shows no practical difference; contradicted if another
  combination is "better than" it.

**Caveat.** All seeds use the same 1,821 training pixels. The interval covers
split, mask and model variability only. It says nothing about the residual
period/region shift between Train and Test.

**Result** (run 2026-12-28; files in `results/reimplementation_original/` and
`results/reimplementation_fixed/`; 10-seed mean ± s.d. across seeds).

Score under test-like masks, `original` variant (features as submitted):

| Feature set | No augmentation | Independent months | Consecutive windows |
|---|---|---|---|
| Raw 144 bands | 0.716 ± 0.007 | 0.960 ± 0.001 | 0.965 ± 0.001 |
| Means + water | 0.929 ± 0.003 | 0.965 ± 0.002 | 0.966 ± 0.002 |
| Percentiles + water | 0.943 ± 0.003 | 0.962 ± 0.002 | 0.963 ± 0.002 |
| All 85 | 0.940 ± 0.003 | 0.965 ± 0.002 | 0.966 ± 0.002 |
| Top-18, global | 0.933 ± 0.002 | 0.949 ± 0.001 | 0.951 ± 0.002 |
| Top-18, per fold | 0.933 ± 0.003 | 0.949 ± 0.001 | 0.950 ± 0.002 |

The reimplementation differs from the paper's values by up to 0.010
(means + water, no augmentation: 0.929 vs. 0.939).

Paired differences (A − B, mean over 10 seeds; `original` / `fixed`):

| Comparison | No augmentation | Independent months | Consecutive windows |
|---|---|---|---|
| Percentiles − means | +0.013 / +0.017, A better (10/10 seeds) | −0.004 / −0.003, B better, inside margin | −0.003 / −0.003, B better, inside margin |
| Top-18 global − all 85 | −0.007 / −0.013, B better | −0.016 / −0.020, B better | −0.016 / −0.019, B better |
| Top-18 per fold − all 85 | −0.007 / −0.010, B better | −0.016 / −0.018, B better | −0.016 / −0.017, B better |
| Top-18 per fold − global | +0.001 / +0.003 | 0.000 / +0.003 | 0.000 / +0.002 |
| All 85 + windows − means + windows | | | 0.000 / −0.001, no practical difference |

Windows − independent months: raw bands +0.005 (A better); every other
feature set between +0.001 and +0.002, inside the margin, never B better.

Adversarial AUC (mean ± s.d. over 10 seeds; `original` / `fixed`):
train vs. test 0.9985 ± 0.0003 / 0.9938 ± 0.0003; train vs. window-masked
train 0.987 ± 0.001 / 0.951 ± 0.002; window-masked train vs. test
0.972 ± 0.002 / 0.971 ± 0.002.

**Decision.**
- Percentiles: not confirmed under augmentation, the setting of the final
  pipeline; without augmentation they outperform means by 0.013 (10/10 seeds).
  It is not recorded whether the 0.881 submission already used augmentation;
  the 0.907 submission did (docstring of `src/aquaponds/pipeline.py`). The leaderboard
  gain 0.881 → 0.907 may therefore mix percentiles and augmentation.
- Top-18: not confirmed in any setting; using all features scores higher in
  the controlled validation. Choosing the top-18 inside each training fold
  does not change this.
- Best combination: means + water and all features tie under window
  augmentation. No winner is declared.
- Water-frequency fix: no conclusion above changes sign. The AUC between
  complete and window-masked training (missingness only) drops from 0.987 to
  0.951, so part of that separability came from the error itself (see Known
  issues in the README).

**Amendment (2026-12-28, written after seeing the results).** The criterion
above did not say how to label an interval that excludes 0 and also lies
entirely inside ±0.005. Such comparisons are reported with both facts, for
example "B better than A (inside 0.005 margin)". The original criterion is
left unchanged above.

**Note on the final paper (2026-12-28).** The paper (final version) says that,
offline, percentiles and mean-type statistics "did not differ" (0.965 vs.
0.967, one run, consecutive-window augmentation). Over 10 seeds with
consecutive windows, means + water score 0.0034 higher than percentiles + water
(95 % CI [0.0022, 0.0045], 10/10 seeds; `results/reimplementation_original/paired_differences.csv`),
below the 0.005 margin fixed beforehand. The conclusion does not change:
percentiles are not confirmed under augmentation.

## X01 — Engineered features vs. raw bands under window augmentation (exploratory)

Date: 2026-12-28. **Exploratory, defined after seeing the results** of R01,
where raw bands with consecutive-window augmentation (0.965) scored close to
the best feature sets (0.966). Not pre-registered; the R01 criterion above is
unchanged. No new training: `scripts/experiments/exploratory_raw_vs_features.py`
reads `seed_scores.csv` of both variants and applies the same paired interval
and labels as `paired_differences.csv` (10 seeds, t-interval, ±0.005 margin).
Output: `results/exploratory_raw_vs_features.csv`.

Paired difference A − B, both with consecutive-window augmentation:

| Variant | A − B | Mean | 95 % CI | Seeds A higher | Label |
|---|---|---|---|---|---|
| original | all 85 − raw 144 | +0.0010 | [0.0000, 0.0020] | 7/10 | A better than B (inside 0.005 margin) |
| original | means + water − raw 144 | +0.0010 | [−0.0002, 0.0021] | 7/10 | no practical difference |
| fixed | all 85 − raw 144 | +0.0007 | [−0.0004, 0.0018] | 6/10 | no practical difference |
| fixed | means + water − raw 144 | +0.0014 | [0.0002, 0.0026] | 8/10 | A better than B (inside 0.005 margin) |

(The lower bound of the first row is +0.000008, so the interval excludes 0.)

Reading: with window augmentation, the engineered feature sets beat the raw
bands by at most 0.0014 on average, and every interval lies inside ±0.005 in
both variants. In this validation the difference is below the margin; it says
nothing about the residual period or region shift.
