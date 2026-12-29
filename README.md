# Aquaculture pond detection under temporal domain shift

Pixel-level detection of aquaculture ponds from monthly Sentinel-1/2 time series, when the test pixels come from another period or region and observe only 4-6 consecutive months.

**Paper:** accepted at SBSR 2027 (not yet published; see [How to cite](#how-to-cite)) · **Data:** [FAO/ITU challenge on Zindi](https://zindi.world/competitions/geoai-aquaculture-pond-identification-challenge) · **Experiment log:** [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) · **Tables:** [`results/`](results/)

## Main findings

- Without augmentation, raw bands drop from 0.983 on complete series to 0.716 under test-like gaps.
- With consecutive-window augmentation they reach 0.965, close to the best feature sets (0.966).
- Percentiles and the top-18 selection raised the public leaderboard, but the controlled experiment does not confirm them under augmentation.
- After the gaps are reproduced, a difference between training and test pixels remains (adversarial AUC 0.972).

Scores are 10-seed means of the controlled experiment (reimplementation, `results/reimplementation_original/`); details below.

```bash
pip install -e ".[dev,figures]"   # Python 3.12 or 3.14
make test                         # synthetic pixels, no challenge data needed
make verify-submission            # needs the data in data/raw/: rebuilds the submitted file and checks its SHA-256
```

## Result

Competition: GeoAI Aquaculture Pond Identification Challenge (FAO and ITU, hosted on Zindi). Metric: **0.6 × F1 + 0.4 × ROC-AUC**, with F1 computed at a fixed 0.5 probability threshold (challenge rule).

| Submission | Public | Private | Rank |
|---|---|---|---|
| Final pipeline (`src/aquaponds/pipeline.py`) | 0.9109 | 0.9092 | 123 of 604 |

Source: Zindi leaderboards, as recorded in `results/leaderboard.csv`. With the environment in `requirements.txt`, the pipeline in this repository rebuilds the submitted file byte for byte (CPython 3.14.4, Linux x86_64, checked 2026-12-28). SHA-256 of `submission.csv`:

```
8d4e7c10ed2060b294023296d4a0f87e17b57381226d5b6cf47a6453dbd85df9
```

Public leaderboard history (`results/leaderboard.csv`; no adoption criterion was fixed before these submissions):

| Step | Public score |
|---|---|
| Initial baseline | 0.777 |
| + `-9999` to NaN, NaN-aware features, fixed 0.5 threshold | 0.803 |
| + transferability selection, top 18 | 0.881 |
| + percentiles instead of mean-type statistics | 0.907 |
| + confident self-training (final) | 0.9109 |

Feeding the 144 raw bands to LightGBM scored 0.570 (when, relative to these steps, is not recorded). The largest gain came from the selection (+0.078), not from the percentiles (+0.026). It is not recorded whether the 0.881 submission already used the missing-data augmentation; the 0.907 one did, so that gain may mix percentiles and augmentation. Both the percentiles and the top-18 selection improved the leaderboard, but the controlled experiment below does not confirm either of them.

## The problem

Training pixels (1,821; 40.4 % ponds) have all 12 months. Each test pixel (1,030) observes **one window of 4, 5 or 6 consecutive months** (345, 343 and 342 pixels), starting between January and September without wrapping past December; the other 6-8 months have all 12 bands missing (`-9999`). Inside the window, 26.5 % of test pixels also have 1-3 months where only the 10 Sentinel-2 bands are missing. Overall, 60.5 % of the test values are missing. Source: `results/test_missingness_summary.csv`.

<p align="center"><img src="figures/test_observed_windows.png" width="820"></p>

The higher all-band missing rates at the start and end of the year follow from the window design: January can only be observed by windows that start there, and December only by windows that end there.

## Approach

```mermaid
flowchart TD
    A["Train.csv: 1,821 complete pixels<br/>Test.csv: 1,030 pixels, 4-6 observed months"] --> B["-9999 to NaN<br/>11 monthly indices (water, vegetation, red-edge, SAR)"]
    B --> C["85 features: 7 NaN-aware statistics x 11 indices<br/>+ 8 water descriptors (known issue: frequencies divided by 12)"]
    C --> D["Transferability ranking: label AUC − 2 (domain AUC − 0.5)<br/>uses the unlabelled test features (transductive)"]
    D --> E["Top 18 features"]
    E --> F["LightGBM, 3 seeds x 5 stratified folds<br/>each fold: complete + 2 copies with independent-month gaps"]
    F --> G["Confident self-training, 4 iterations<br/>pseudo-labels with p ≥ 0.85 or p ≤ 0.15, weighted by confidence"]
    G --> H["submission.csv<br/>TargetF1 at 0.5, TargetRAUC"]
```

1. **Features** (`src/aquaponds/features.py`). `-9999` becomes NaN. For 11 monthly indices (NDWI, MNDWI, AWEI, red-edge NDWI, NDVI, NDRE, red-edge chlorophyll index, a red-green turbidity index, VV−VH, VV, VH), the mean, minimum, maximum, standard deviation and 25th/50th/75th percentiles are taken over the observed months; 8 water descriptors are added. 85 features in total.
2. **Transferability ranking.** Each feature gets a label AUC (ponds vs. other, training pixels) and a domain AUC (training vs. test pixels); the score is label AUC − 2 × (domain AUC − 0.5), and the top 18 are kept. The ranking uses the unlabelled test features, so it is **transductive**. How N = 18 was chosen: selection procedure not recorded.
3. **Model and augmentation** (`src/aquaponds/pipeline.py`). LightGBM (400 trees, depth 4, 15 leaves, balanced class weights), 3 seeds × 5 stratified folds. Each training fold is used once complete and in **two masked copies**. In the submitted pipeline each month is dropped independently, with all its bands, at the test set's monthly missing rate: **independent months, not the consecutive windows of the test set**.
4. **Confident self-training.** **Four iterations**: test pixels with probability ≥ 0.85 or ≤ 0.15 are added as pseudo-labels weighted by confidence, and the ensemble is retrained. How the 0.85 threshold was chosen: selection procedure not recorded.

<p align="center"><img src="figures/transferability_map.png" width="620"></p>

The standard-deviation features reveal the domain most strongly: `VH_std`, `NDVI_std` and `water_stability` have a domain AUC of about 0.82, with label AUCs of only 0.72, 0.64 and 0.57 (`results/reimplementation_original/transferability_rank.csv`).

## Controlled experiment

The leaderboard cannot separate the effect of missing months from the change of period or region. The paper's controlled experiment uses only `Train.csv`: 5-fold cross-validation where each validation fold is scored on three test-like masks (one window of 4-6 consecutive observed months plus optical-only gaps at the test set's per-month rate). The original script was lost; `scripts/experiments/controlled_experiment.py` is a **reimplementation**, run over 10 seeds (folds, masks and model). Its means differ from the paper's values by up to 0.010; both are kept apart in `results/`. Criterion and full results: `docs/EXPERIMENTS.md` (R01).

<p align="center"><img src="figures/controlled_experiment.png" width="760"></p>

Score under test-like masks, mean ± s.d. over 10 seeds, features as submitted (`results/reimplementation_original/summary.csv`):

| Feature set | No augmentation | Independent months | Consecutive windows |
|---|---|---|---|
| Raw 144 bands | 0.716 ± 0.007 | 0.960 ± 0.001 | 0.965 ± 0.001 |
| Means + water | 0.929 ± 0.003 | 0.965 ± 0.002 | 0.966 ± 0.002 |
| Percentiles + water | 0.943 ± 0.003 | 0.962 ± 0.002 | 0.963 ± 0.002 |
| All 85 | 0.940 ± 0.003 | 0.965 ± 0.002 | 0.966 ± 0.002 |
| Top 18 (as submitted) | 0.933 ± 0.002 | 0.949 ± 0.001 | 0.951 ± 0.002 |

What it supports (paired differences over the same seeds, folds and masks; `paired_differences.csv`):

- Raw bands collapse under test-like gaps without augmentation (0.716; 0.983 on complete series). NaN-aware descriptors keep 0.929-0.943 without augmentation, and augmentation lifts every feature set.
- **Raw bands with window augmentation:** 0.965 ± 0.001, close to all 85 features (0.966 ± 0.002) and means + water (0.966 ± 0.002). Exploratory, defined after seeing the results (`results/exploratory_raw_vs_features.csv`, X01 in the log): the paired differences are +0.0010 (95 % CI [0.0000, 0.0020]) for all 85 and +0.0010 ([−0.0002, 0.0021]) for means + water, both inside the 0.005 margin; with the corrected water frequencies, +0.0007 and +0.0014, also inside it.
- **Percentiles:** not confirmed under augmentation, the setting of the final pipeline; without augmentation they outperform means by 0.013 (10/10 seeds).
- **Top 18:** not confirmed in any setting; using all features scores higher in the controlled validation. Choosing the 18 inside each training fold does not change this.
- **Windows vs. independent months:** windows score higher on average for every feature set: +0.0053 for raw bands (95 % CI [0.0038, 0.0068]), just above the 0.005 margin, which lies inside the interval; about +0.001 for the other sets, below the margin. The submitted pipeline used independent months.
- **Best combination:** means + water and all features tie under window augmentation.
- **Residual shift:** an adversarial classifier separates training from test pixels with AUC 0.9985, complete from window-masked training pixels with 0.987, and window-masked training from test pixels with 0.972. Reproducing the gaps does not remove the difference in period or region, and without test labels its effect on the score cannot be measured offline.

## Known issues

- **Water-frequency features divide by 12 months, not by the observed months.** In `build_features`, `np.nanmean(x > 0)` counts a missing month as "not water", so `freq_ndwi`, `freq_mndwi`, `freq_awei`, `water_persist`, and the two interactions built on `freq_ndwi` (`permwater_x_max`, `algae_in_water`) shrink as months go missing. Complete training pixels are not affected, but their masked copies are: the two augmentation copies in the pipeline (`mask_like_test`, then `build_features`) and, in the controlled experiment, the augmentation copies and the test-like validation masks. `freq_ndwi` changes for 68.4 % of test pixels (`results/test_missingness_summary.csv`). The paper declares this error: these six water descriptors divide by twelve months, and correcting them lowers the missingness-only adversarial AUC from 0.987 to 0.951. The submitted pipeline keeps the error so that it reproduces the submission; the corrected version is `build_features(..., water_frequency="observed")`. In the controlled experiment (10 seeds) none of the conclusions above changes with the correction, but the adversarial AUC between complete and window-masked training pixels drops from 0.987 to 0.951 (`results/reimplementation_fixed/`), so part of that separability came from the error. The corrected pipeline has not been scored on the hidden test set.

## Limitations

- The test labels are hidden: the controlled experiment measures robustness to missing months, not to the change of period or region, which remains (adversarial AUC 0.972).
- The experiment is a reimplementation; it differs from the paper's values by up to 0.010.
- The transferability ranking uses the unlabelled test features (transductive). N = 18 and the 0.85 self-training threshold were chosen during the competition by a procedure that was not recorded.
- The competition steps were judged on single public-leaderboard submissions, without criteria fixed beforehand.
- Consecutive-window augmentation and the corrected water frequencies were never evaluated on the hidden test set.
- Pixels carry no coordinates, so spatial context and pond shape cannot be used.
- The byte-for-byte reproduction holds for the pinned environment on Linux x86_64; LightGBM can differ slightly on other machines.
- Several teams scored higher on the private leaderboard; this is not the top solution.
- Covariance alignment (CORAL), domain-adversarial training (DANN), a temporal Transformer with self-supervised pre-training, harmonic regression, probability calibration and mixed ensembles were tried during the competition and are not reproducible here.

## Installation

Python 3.12 or 3.14 (the versions tested in CI).

```bash
git clone https://github.com/jpsicilia/geoai-aquaculture-pond-detection.git
cd geoai-aquaculture-pond-detection
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,figures]"      # dependency ranges, for development
pip install -r requirements.txt      # exact environment that rebuilt the submission (CPython 3.14.4)
```

Data: download it from the challenge page and put `Train.csv`, `Test.csv` and `SampleSubmission.csv` in `data/raw/` (see `docs/DATASETS.md`).

## Minimal example

```python
import pandas as pd

from aquaponds.features import build_features

test = pd.read_csv("data/raw/Test.csv")
raw_cols = [c for c in test.columns if c != "ID"]
X = build_features(test, raw_cols)  # 85 features, as submitted
X_fixed = build_features(test, raw_cols, water_frequency="observed")  # corrected water frequencies
print(X.shape, (X["freq_ndwi"] != X_fixed["freq_ndwi"]).mean())  # (1030, 85) 0.684...
```

## Reproduce

Measured on a 16-core CPU, no GPU.

| Step | Command | Data needed | Time |
|---|---|---|---|
| Lint and tests (what CI runs) | `make lint test` | no | about 45 s |
| Rebuild the submission and check its SHA-256 | `make verify-submission` | yes | about 5 min |
| Test observation pattern tables | `make missingness` | yes | seconds |
| Controlled experiment, both variants | `make experiment` | yes | about 15-25 min per variant |
| Figures from `results/` | `make figures` | no | seconds |

`make experiment` writes to `outputs/r01/`; copy the folders to `results/reimplementation_<variant>/` to update the tables. Settings are in `configs/controlled_experiment.toml` and the folds in `data/splits/`.

## Repository structure

```
├── src/aquaponds/          package: features, pipeline (as submitted), masks, metric
├── scripts/
│   ├── data/               test observation pattern tables
│   ├── experiments/        controlled experiment (reimplementation)
│   └── figures/            README figures from results/
├── configs/                controlled experiment settings
├── data/                   README and versioned folds (IDs only); the challenge data goes in data/raw/ (ignored)
├── results/                paper values, reimplementation tables, leaderboard history
├── figures/                generated figures
├── tests/                  synthetic-pixel tests and frozen references
└── docs/                   EXPERIMENTS.md (experiment log), DATASETS.md (data contract)
```

## How to cite

The paper has been accepted at SBSR 2027 (Simpósio Brasileiro de Sensoriamento Remoto, Fortaleza, 25-28 April 2027) and is not yet published:

```bibtex
@inproceedings{perezcicilia2027aquaculture,
  author    = {P{\'e}rez Cicilia, Jos{\'e} Pablo},
  title     = {Temporal domain shift and structured missingness in {Sentinel-1/2} time series for aquaculture pond detection},
  booktitle = {Simp{\'o}sio Brasileiro de Sensoriamento Remoto (SBSR 2027)},
  address   = {Fortaleza, Brazil},
  year      = {2027},
  note      = {Accepted}
}
```

Software citation metadata: `CITATION.cff`.

## Licences and attributions

- Code: MIT (`LICENSE`).
- Data: GeoAI Aquaculture Pond Identification Challenge, FAO and ITU, CC-BY-SA 4.0, hosted on Zindi. It is not redistributed here; `data/splits/` contains only training pixel IDs.
- LightGBM (Ke et al., 2017) is the classifier.

## Use of AI

<!-- Draft written by the author; pending the author's confirmation. -->
Code in this repository was developed with the help of Claude (Anthropic), including the re-implementation of the controlled experiment and the draft of its decision criterion. I reviewed the results and take responsibility for the content.

## Acknowledgements

To FAO and ITU for releasing the data, and to Zindi for hosting the challenge.
