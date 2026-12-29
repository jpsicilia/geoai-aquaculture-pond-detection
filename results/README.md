# Results

Paper values and reimplementation values are kept in separate files on
purpose. Do not merge them: they come from different code.

## `paper_values.csv`

Values reported in the SBSR 2027 paper (controlled experiment and adversarial
AUCs). They were produced by the original experiment script, which was lost.
Source: the accepted PDF (`SBSR2027_FINAL_PerezCicilia.pdf`, 3 pages,
SHA-256 `32280b35f0da0a7a4f06db60f0395e376910df21b586a01636f25fab226f13b5`).
Check them again if the final camera-ready version changes.
`top18` is the competition's global top-18 selection.

## `reimplementation_original/` and `reimplementation_fixed/`

Output of `scripts/experiments/controlled_experiment.py` (a reimplementation;
see its docstring), seeds 42-51, on `Train.csv` and the unlabelled `Test.csv`
features.

- `original`: features exactly as in the submitted pipeline (`src/features.py`;
  the water frequencies are divided by 12 months; see Known issues in the
  README).
- `fixed`: the water frequencies are divided by the number of observed months.

Files in each folder:

| File | Content |
|---|---|
| `summary.csv` | Mean over 10 seeds of the score under test-like masks (`score`), its s.d. across seeds, F1, AUC and the score on complete series |
| `seed_scores.csv` | One row per seed, feature set and augmentation |
| `paired_differences.csv` | Paired differences A − B over seeds, 95 % t-interval and verdict (rule in `docs/EXPERIMENTS.md`, R01) |
| `adversarial.csv` | Adversarial AUCs and median domain AUCs by feature family, per seed |
| `transferability_rank.csv` | Global ranking (full Train vs. Test) of the 85 features |
| `top18_fold.csv` | Top-18 chosen inside each training fold, per seed and fold |

Regenerate (about 15-25 min each on a 16-core CPU):

```bash
python scripts/experiments/controlled_experiment.py --variant original --out outputs/r01/original
python scripts/experiments/controlled_experiment.py --variant fixed --out outputs/r01/fixed
```

The 10-seed means of the reimplementation differ from `paper_values.csv` by
up to 0.010 (means + water, no augmentation: 0.929 vs. 0.939).
