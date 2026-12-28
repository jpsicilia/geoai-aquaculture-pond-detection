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

**Result.** Pending.
