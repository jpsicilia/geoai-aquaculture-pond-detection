# Results

Paper values and reimplementation values are kept in separate files on
purpose. Do not merge them: they come from different code.

## `paper_values.csv`

Values reported in the SBSR 2027 paper (controlled experiment and adversarial
AUCs). They were produced by the original experiment script, which was lost.
Checked on 2026-12-28 against the final version of the paper, the one in
Galoá (`SBSR2027_FINAL_v3_PerezCicilia.pdf`, 3 pages, SHA-256
`13565affdb68261b904828e4afd4d7b088be4ba5dd32689b65b17bbff4ad173e`): every
value in this file appears unchanged there.
`top18` is the competition's global top-18 selection.

## `test_*.csv`

Aggregate description of the observation pattern of `Test.csv` (no pixel
values), written by `make missingness`:
`test_observed_windows.csv` (pixels per start month and length of the observed
window), `test_missingness_by_month.csv` and `test_missingness_summary.csv`.

## `exploratory_raw_vs_features.csv`

Exploratory, defined after seeing the results (docs/EXPERIMENTS.md, X01): paired
differences all 85 − raw 144 and means + water − raw 144, both with consecutive-window
augmentation, for both variants. Computed from `seed_scores.csv` without retraining by
`scripts/experiments/exploratory_raw_vs_features.py`, with the same interval as
`paired_differences.csv`.

## `reimplementation_original/` and `reimplementation_fixed/`

Output of `scripts/experiments/controlled_experiment.py` (a reimplementation;
see its docstring) with `configs/controlled_experiment.toml` (seeds 42-51) and
the folds in `data/splits/controlled_experiment_folds.csv`, on `Train.csv` and
the unlabelled `Test.csv` features.

- `original`: features exactly as in the submitted pipeline (`build_features`, `water_frequency="submitted"`;
  the water frequencies are divided by 12 months; see Known issues in the
  README).
- `fixed`: `water_frequency="observed"`, the water frequencies are divided by the number of observed months.

Files in each folder:

| File | Content |
|---|---|
| `summary.csv` | Mean over 10 seeds of the score under test-like masks (`score`), its s.d. across seeds, F1, AUC and the score on complete series |
| `seed_scores.csv` | One row per seed, feature set and augmentation |
| `paired_differences.csv` | Paired differences A − B over seeds, 95 % t-interval and verdict (rule in `docs/EXPERIMENTS.md`, R01) |
| `adversarial.csv` | Adversarial AUCs and median domain AUCs by feature family, per seed |
| `transferability_rank.csv` | Global ranking (full Train vs. Test) of the 85 features |
| `top18_fold.csv` | Top-18 chosen inside each training fold, per seed and fold |

Regenerate with `make experiment` (about 15-25 min per variant on a 16-core
CPU), then copy `outputs/r01/<variant>/` here. Seed 42 alone
(`--seeds 42`) takes about 1.5 min per variant.

The 10-seed means of the reimplementation differ from `paper_values.csv` by
up to 0.010 (means + water, no augmentation: 0.929 vs. 0.939).
