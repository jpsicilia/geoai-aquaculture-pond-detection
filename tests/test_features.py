import numpy as np
import pytest
from synthetic import RAW_COLS, WATER, complete_pixels, single_pixel

from aquaponds.features import build_features


def ndwi(green, nir):
    return (green - nir) / (green + nir + 1e-6)


def test_85_features():
    assert build_features(complete_pixels(5, 0), RAW_COLS).shape == (5, 85)


def test_nodata_becomes_nan_before_statistics():
    # Observed in May-August only; -9999 elsewhere must not reach any statistic.
    f = build_features(single_pixel(observed_months=[5, 6, 7, 8]), RAW_COLS).iloc[0]
    expected = ndwi(WATER["green"], WATER["nir"])
    for stat in ["mean", "min", "max", "p25", "p50", "p75"]:
        assert f[f"NDWI_{stat}"] == pytest.approx(expected)
    assert f["NDWI_std"] == pytest.approx(0.0, abs=1e-12)
    assert f["VV_mean"] == pytest.approx(WATER["VV"])


def test_submitted_water_frequency_divides_by_12():
    # Wet in all 4 observed months: the submitted features count the 8 missing months as dry.
    f = build_features(single_pixel(observed_months=[3, 4, 5, 6]), RAW_COLS).iloc[0]
    assert f["freq_ndwi"] == pytest.approx(4 / 12)
    assert f["freq_mndwi"] == pytest.approx(4 / 12)
    assert f["water_persist"] == pytest.approx(4 / 12)
    assert f["permwater_x_max"] == pytest.approx(4 / 12 * f["NDWI_max"])


def test_observed_water_frequency_divides_by_observed_months():
    f = build_features(single_pixel(observed_months=[3, 4, 5, 6]), RAW_COLS, water_frequency="observed").iloc[0]
    assert f["freq_ndwi"] == pytest.approx(1.0)
    assert f["freq_awei"] == pytest.approx(1.0)
    assert f["water_persist"] == pytest.approx(1.0)
    assert f["algae_in_water"] == pytest.approx(f["NDRE_mean"])


def test_observed_frequency_ignores_optical_gaps():
    # Six months with radar, two of them without optical bands: four optical observations, all wet.
    px = single_pixel(observed_months=range(2, 8), s2_missing_months=[3, 6])
    sub = build_features(px, RAW_COLS).iloc[0]
    obs = build_features(px, RAW_COLS, water_frequency="observed").iloc[0]
    assert sub["freq_ndwi"] == pytest.approx(4 / 12)
    assert obs["freq_ndwi"] == pytest.approx(1.0)


def test_dry_pixel_has_zero_frequency_in_both_variants():
    px = single_pixel(observed_months=[1, 2, 3, 4, 5], wet=False)
    for variant in ["submitted", "observed"]:
        assert build_features(px, RAW_COLS, water_frequency=variant).iloc[0]["freq_ndwi"] == 0.0


def test_no_optical_month_gives_nan_when_observed():
    px = single_pixel(observed_months=[4, 5, 6, 7], s2_missing_months=[4, 5, 6, 7])
    assert build_features(px, RAW_COLS).iloc[0]["freq_ndwi"] == 0.0
    assert np.isnan(build_features(px, RAW_COLS, water_frequency="observed").iloc[0]["freq_ndwi"])


def test_complete_pixels_identical_in_both_variants():
    df = complete_pixels(30, 1)
    a = build_features(df, RAW_COLS)
    b = build_features(df, RAW_COLS, water_frequency="observed")
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-12, equal_nan=True)


def test_unknown_water_frequency_option():
    with pytest.raises(ValueError):
        build_features(complete_pixels(2, 0), RAW_COLS, water_frequency="twelve")
