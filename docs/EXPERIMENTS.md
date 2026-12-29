# Experiment log

Hypothesis and decision criterion are written here before each run. Results are
added afterwards, including the ones that contradict earlier claims.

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
| Raw 144 bands | 0.716 ± 0.007 | 0.960 ± 0.001 | 0.965 ± 0.002 |
| Means + water | 0.929 ± 0.003 | 0.965 ± 0.002 | 0.966 ± 0.002 |
| Percentiles + water | 0.943 ± 0.003 | 0.962 ± 0.002 | 0.963 ± 0.002 |
| All 85 | 0.940 ± 0.003 | 0.965 ± 0.002 | 0.966 ± 0.002 |
| Top-18, global | 0.933 ± 0.002 | 0.949 ± 0.001 | 0.951 ± 0.002 |
| Top-18, per fold | 0.933 ± 0.003 | 0.949 ± 0.002 | 0.950 ± 0.003 |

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
  the 0.907 submission did (docstring of `src/pipeline.py`). The leaderboard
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
