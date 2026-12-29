"""Test-like masks and test-set missingness statistics.

In Test.csv every pixel observes one window of 4, 5 or 6 consecutive months
(starting between January and September, without wrapping past December); the
other months have all 12 bands missing. Inside the window, some months lack only
the 10 Sentinel-2 bands (optical gaps). Training pixels are complete.
"""

import numpy as np
import pandas as pd

NODATA = -9999
S1_BANDS = ["VH", "VV"]
S2_BANDS = ["blue", "green", "nir", "nira", "re1", "re2", "re3", "red", "swir1", "swir2"]
MONTHS = range(1, 13)


def _cols(bands, m):
    return [f"{b}_{m:02d}" for b in bands]


def missingness_rates(te: pd.DataFrame, raw_cols: list[str]) -> tuple[dict, dict]:
    """Return (monthly missing rate over all 12 bands, per-month optical gap rate).

    The monthly missing rate is the one used by the submitted pipeline. The optical
    gap rate of month m is P(all S2 bands missing | S1 observed in month m).
    """
    test_miss = {m: (te[[c for c in raw_cols if c.endswith(f"_{m:02d}")]] == NODATA).values.mean() for m in MONTHS}
    cloud_rate = {}
    for m in MONTHS:
        s1_obs = ~(te[_cols(S1_BANDS, m)] == NODATA).all(axis=1)
        s2_miss = (te[_cols(S2_BANDS, m)] == NODATA).all(axis=1)
        cloud_rate[m] = float((s2_miss & s1_obs).sum() / max(s1_obs.sum(), 1))
    return test_miss, cloud_rate


def mask_windows(
    df: pd.DataFrame, raw_cols: list[str], cloud_rate: dict, rng: np.random.Generator, lengths=(4, 5, 6)
) -> pd.DataFrame:
    """Test-like mask: keep one window of consecutive months per pixel, plus optical gaps.

    The window length is drawn uniformly from `lengths`; the start is drawn uniformly
    among the months that keep the window inside January-December. Months outside the
    window lose all 12 bands. Inside it, the 10 Sentinel-2 bands of month m are removed
    with probability cloud_rate[m].
    """
    d = df.copy()
    n = len(d)
    length = rng.choice(list(lengths), size=n)
    start = rng.integers(1, 14 - length)  # last start is 13 - length: no wrap-around
    vals = d[raw_cols].to_numpy(dtype=float, copy=True)
    col_idx = {c: i for i, c in enumerate(raw_cols)}
    for m in MONTHS:
        all_cols = [col_idx[c] for c in _cols(S1_BANDS + S2_BANDS, m)]
        s2_cols = [col_idx[c] for c in _cols(S2_BANDS, m)]
        outside = (m < start) | (m >= start + length)
        cloud = (~outside) & (rng.random(n) < cloud_rate[m])
        vals[np.ix_(outside, all_cols)] = NODATA
        vals[np.ix_(cloud, s2_cols)] = NODATA
    d[raw_cols] = vals
    return d


def observed_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Describe each pixel's observation pattern.

    Columns: n_s1_observed, contiguous (S1-observed months form one block),
    start, length, s2_only_gaps (months with S1 but without S2).
    """
    s1_obs = np.column_stack([~(df[_cols(S1_BANDS, m)] == NODATA).all(axis=1) for m in MONTHS])
    s2_miss = np.column_stack([(df[_cols(S2_BANDS, m)] == NODATA).all(axis=1) for m in MONTHS])
    rows = []
    for obs, gaps in zip(s1_obs, s2_miss & s1_obs):
        idx = np.flatnonzero(obs)
        contiguous = bool(len(idx)) and bool(np.all(np.diff(idx) == 1))
        rows.append(
            dict(
                n_s1_observed=len(idx),
                contiguous=contiguous,
                start=int(idx[0]) + 1 if len(idx) else 0,
                length=len(idx),
                s2_only_gaps=int(gaps.sum()),
            )
        )
    return pd.DataFrame(rows, index=df.index)
