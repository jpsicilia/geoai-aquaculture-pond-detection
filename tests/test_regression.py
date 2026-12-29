"""Non-regression against frozen synthetic references in tests/data/ (made by tests/make_reference.py).

The references establish parity, not accuracy. LightGBM can differ slightly across machines,
so predictions are compared with a tolerance; the byte-for-byte check of the real submission
is local only (make verify-submission).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from synthetic import RAW_COLS

from aquaponds import pipeline
from aquaponds.features import build_features

DATA = Path(__file__).resolve().parent / "data"
INPUT = DATA / "pipeline_input"


@pytest.mark.parametrize("variant", ["submitted", "observed"])
def test_features_match_reference(variant):
    got = build_features(pd.read_csv(INPUT / "Test.csv"), RAW_COLS, water_frequency=variant)
    ref = pd.read_csv(DATA / f"features_reference_{variant}.csv")
    assert list(got.columns) == list(ref.columns)
    np.testing.assert_allclose(got.to_numpy(), ref.to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True)


def test_pipeline_matches_reference(tmp_path):
    out = tmp_path / "submission.csv"
    pipeline.main(INPUT, out)
    got, ref = pd.read_csv(out), pd.read_csv(DATA / "submission_reference.csv")
    assert list(got.columns) == ["ID", "TargetF1", "TargetRAUC"]
    assert got["ID"].tolist() == ref["ID"].tolist()
    np.testing.assert_allclose(got["TargetRAUC"], ref["TargetRAUC"], atol=1e-3)
    clear = (ref["TargetRAUC"] - 0.5).abs() > 1e-3
    assert (got.loc[clear, "TargetF1"] == ref.loc[clear, "TargetF1"]).all()
