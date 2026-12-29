"""Synthetic pixels with the layout of the challenge CSV files (no Zindi data)."""

import numpy as np
import pandas as pd

from aquaponds.masks import NODATA, S1_BANDS, S2_BANDS, mask_windows

BANDS = S1_BANDS + S2_BANDS  # VH, VV, blue, green, nir, nira, re1, re2, re3, red, swir1, swir2
RAW_COLS = [f"{b}_{m:02d}" for m in range(1, 13) for b in BANDS]

# Mean reflectance (x 10 000) or backscatter (dB) for a water-like and a vegetation-like pixel.
WATER = dict(VH=-22, VV=-15, blue=1300, green=1500, nir=900, nira=950, re1=1100, re2=1000, re3=950, red=1200,
             swir1=700, swir2=600)  # fmt: skip
VEGETATION = dict(VH=-15, VV=-8, blue=1100, green=1300, nir=3500, nira=3600, re1=1700, re2=2800, re3=3300, red=1000,
                  swir1=2500, swir2=1600)  # fmt: skip


def complete_pixels(n: int, seed: int) -> pd.DataFrame:
    """n complete pixels (12 months observed); about 40 % ponds."""
    rng = np.random.default_rng(seed)
    label = (rng.random(n) < 0.4).astype(int)
    data = {}
    for m in range(1, 13):
        season = np.sin(2 * np.pi * m / 12)
        for b in BANDS:
            base = np.where(label == 1, WATER[b], VEGETATION[b]).astype(float)
            if b in S1_BANDS:
                v = base + rng.normal(0, 2.5, n)
                data[f"{b}_{m:02d}"] = np.round(v, 3)
            else:
                v = base * (1 + 0.1 * season) + rng.normal(0, 250, n)
                data[f"{b}_{m:02d}"] = np.clip(np.round(v), 1, None)
    df = pd.DataFrame(data)[RAW_COLS]
    df.insert(0, "label", label)
    df.insert(0, "ID", [f"ID_{seed}_{i:04d}" for i in range(n)])
    return df


def masked_like_test(n: int, seed: int, cloud: float = 0.15) -> pd.DataFrame:
    """n pixels with the test design: one observed window of 4-6 months plus optical gaps."""
    df = complete_pixels(n, seed).drop(columns="label")
    rates = {m: cloud for m in range(1, 13)}
    return mask_windows(df, RAW_COLS, rates, np.random.default_rng(seed + 1))


def single_pixel(observed_months, wet=True, s2_missing_months=()) -> pd.DataFrame:
    """One noise-free pixel observed only in `observed_months` (1-12)."""
    ref = WATER if wet else VEGETATION
    row = {}
    for m in range(1, 13):
        for b in BANDS:
            missing = m not in observed_months or (b in S2_BANDS and m in s2_missing_months)
            row[f"{b}_{m:02d}"] = NODATA if missing else float(ref[b])
    return pd.DataFrame([row])[RAW_COLS]
