import numpy as np
import pytest
from synthetic import RAW_COLS, complete_pixels

from aquaponds.masks import NODATA, S1_BANDS, S2_BANDS, mask_windows, missingness_rates, observed_windows

RATES = {m: 0.3 for m in range(1, 13)}


@pytest.fixture(scope="module")
def masked():
    df = complete_pixels(900, 3)
    return mask_windows(df, RAW_COLS, RATES, np.random.default_rng(0))


def missing(df, bands, m):
    return (df[[f"{b}_{m:02d}" for b in bands]] == NODATA).to_numpy()


def test_one_window_of_4_to_6_consecutive_months_without_wrap(masked):
    w = observed_windows(masked)
    assert w.contiguous.all()
    assert set(w.length) == {4, 5, 6}
    assert (w.start >= 1).all()
    assert (w.start + w.length - 1 <= 12).all()
    assert w.start[w.length == 4].max() == 9  # January-September for 4-month windows


def test_months_outside_the_window_lose_all_bands(masked):
    w = observed_windows(masked)
    for m in range(1, 13):
        outside = ((m < w.start) | (m >= w.start + w.length)).to_numpy()
        both = missing(masked, S1_BANDS + S2_BANDS, m)
        assert both[outside].all()
        assert not missing(masked, S1_BANDS, m)[~outside].any()


def test_optical_gaps_only_inside_the_window_and_whole_month(masked):
    w = observed_windows(masked)
    for m in range(1, 13):
        inside = ((m >= w.start) & (m < w.start + w.length)).to_numpy()
        s2 = missing(masked, S2_BANDS, m)
        assert (s2.all(axis=1) | ~s2.any(axis=1)).all()  # all 10 optical bands, or none
        assert s2[inside].all(axis=1).mean() == pytest.approx(0.3, abs=0.1)
    assert (w.s2_only_gaps > 0).any()


def test_missingness_rates_recover_the_optical_gap_rate(masked):
    test_miss, cloud = missingness_rates(masked, RAW_COLS)
    assert all(0 <= v <= 1 for v in test_miss.values())
    assert np.mean(list(cloud.values())) == pytest.approx(0.3, abs=0.05)


def test_no_optical_gaps_when_rate_is_zero():
    df = mask_windows(complete_pixels(100, 4), RAW_COLS, dict.fromkeys(range(1, 13), 0.0), np.random.default_rng(1))
    assert (observed_windows(df).s2_only_gaps == 0).all()


def test_same_seed_same_mask():
    df = complete_pixels(50, 5)
    a = mask_windows(df, RAW_COLS, RATES, np.random.default_rng(7))
    b = mask_windows(df, RAW_COLS, RATES, np.random.default_rng(7))
    assert a.equals(b)


def test_input_is_not_modified():
    df = complete_pixels(20, 6)
    before = df.copy()
    mask_windows(df, RAW_COLS, RATES, np.random.default_rng(2))
    assert df.equals(before)
