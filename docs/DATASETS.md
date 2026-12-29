# Datasets

## GeoAI Aquaculture Pond Identification Challenge (FAO / ITU, Zindi)

- Page: https://zindi.world/competitions/geoai-aquaculture-pond-identification-challenge
- Licence: CC-BY-SA 4.0 (FAO and ITU). The data is **not redistributed** here.
- Obtain: download the data archive from the challenge's data tab (a Zindi
  account is needed) and place `Train.csv`, `Test.csv` and
  `SampleSubmission.csv` in `data/raw/` (ignored by git).

## Data contract

What the code expects (checked on the copy used for this repository; the
aggregate numbers are in `results/test_missingness_summary.csv`):

| Item | Value |
|---|---|
| Unit of analysis | one pixel; no coordinates, no neighbourhood, no CRS |
| Rows | Train 1,821 labelled pixels (40.4 % ponds); Test 1,030 unlabelled pixels |
| Columns | `ID`, `label` (Train only), then 144 columns `<band>_<MM>` for months 01-12 |
| Bands per month | Sentinel-1 `VH`, `VV`; Sentinel-2 `blue`, `green`, `nir`, `nira`, `re1`, `re2`, `re3`, `red`, `swir1`, `swir2` |
| Sentinel-1 values | backscatter in dB (range about −48 to +6; dB inferred from the range and the code's convention) |
| Sentinel-2 values | integers 0-7882, consistent with reflectance x 10 000 (inferred from the range; not documented here) |
| No observation | `-9999`; the code turns it into NaN before computing any index |
| Train missingness | none: every training pixel has all 12 months |
| Test missingness | each pixel observes one window of 4, 5 or 6 consecutive months (345, 343 and 342 pixels), starting between January and September without wrapping past December; the other months have all 12 bands missing. 26.5 % of test pixels also have 1-3 months inside the window where only the 10 Sentinel-2 bands are missing. Overall, 60.5 % of test values are missing. |
| Submission | `ID`, `TargetF1` (0/1 at the fixed 0.5 threshold), `TargetRAUC` (probability) |
| Metric | 0.6 * F1 + 0.4 * ROC-AUC |

Pixel size: the repository's earlier README described each row as a
10 m x 10 m patch; this was not re-checked against the organisers' documentation.

## Derived files in this repository

- `data/splits/controlled_experiment_folds.csv` — fold of each training `ID`
  for seeds 42-51 (IDs only).
- `results/test_*.csv` — aggregate counts of the test observation pattern.
- `tests/data/` — synthetic pixels only; no challenge data.
