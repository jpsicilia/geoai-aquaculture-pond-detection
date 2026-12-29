"""Summarise the observation pattern of Test.csv into small tables in results/.

Writes aggregate counts only (no pixel values):
- test_observed_windows.csv: pixels per (start month, length) of the observed window
- test_missingness_by_month.csv: per-month rates of all-band gaps and optical-only gaps
- test_missingness_summary.csv: headline numbers quoted in the README (including how many\n  test pixels change freq_ndwi when the water frequencies divide by observed months)

Usage:
    python scripts/data/01_test_missingness.py --data-dir data/raw --out results
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aquaponds.features import build_features
from aquaponds.masks import MONTHS, NODATA, S1_BANDS, S2_BANDS, observed_windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    te = pd.read_csv(args.data_dir / "Test.csv")
    tr = pd.read_csv(args.data_dir / "Train.csv")
    raw_cols = [c for c in te.columns if c != "ID"]
    args.out.mkdir(parents=True, exist_ok=True)

    w = observed_windows(te)
    if not w.contiguous.all():
        raise ValueError("some test pixels do not observe one contiguous window")
    windows = w.groupby(["start", "length"]).size().rename("n_pixels").reset_index()
    windows.to_csv(args.out / "test_observed_windows.csv", index=False)

    rows = []
    for m in MONTHS:
        s1 = (te[[f"{b}_{m:02d}" for b in S1_BANDS]] == NODATA).all(axis=1)
        s2 = (te[[f"{b}_{m:02d}" for b in S2_BANDS]] == NODATA).all(axis=1)
        rows.append(
            dict(
                month=m,
                all_bands_missing=float((s1 & s2).mean()),
                optical_only_missing=float((s2 & ~s1).mean()),
                any_value_missing=float((te[[c for c in raw_cols if c.endswith(f"_{m:02d}")]] == NODATA).values.mean()),
            )
        )
    pd.DataFrame(rows).to_csv(args.out / "test_missingness_by_month.csv", index=False)

    summary = {
        "train_pixels": len(tr),
        "train_pond_fraction": float(tr["label"].mean()),
        "train_missing_values": int((tr[raw_cols].to_numpy() == NODATA).sum()),
        "test_pixels": len(te),
        "test_missing_value_fraction": float((te[raw_cols].to_numpy() == NODATA).mean()),
        "test_pixels_window_4": int((w.length == 4).sum()),
        "test_pixels_window_5": int((w.length == 5).sum()),
        "test_pixels_window_6": int((w.length == 6).sum()),
        "test_window_start_min": int(w.start.min()),
        "test_window_start_max": int(w.start.max()),
        "test_pixels_with_optical_only_gaps": int((w.s2_only_gaps > 0).sum()),
        "test_fraction_with_optical_only_gaps": float((w.s2_only_gaps > 0).mean()),
        "test_max_optical_only_gaps_per_pixel": int(w.s2_only_gaps.max()),
    }
    # Known issue: how many test pixels change freq_ndwi when it divides by observed months.
    sub = build_features(te, raw_cols)["freq_ndwi"]
    obs = build_features(te, raw_cols, water_frequency="observed")["freq_ndwi"]
    summary["test_fraction_freq_ndwi_changed_by_fix"] = float(((sub - obs).abs() > 1e-12).mean())
    pd.Series(summary, name="value").rename_axis("quantity").to_csv(args.out / "test_missingness_summary.csv")
    print(pd.Series(summary).to_string())
    assert np.isclose(windows.n_pixels.sum(), len(te))


if __name__ == "__main__":
    main()
