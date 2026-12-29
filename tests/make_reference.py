"""Write the frozen synthetic inputs and reference outputs in tests/data/.

Run once, by hand, and commit the result. Never re-run it just to make a failing
test pass: a difference means the behaviour changed (see AGENTS.md).

    python tests/make_reference.py
"""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from synthetic import RAW_COLS, complete_pixels, masked_like_test  # noqa: E402

from aquaponds import pipeline  # noqa: E402
from aquaponds.features import build_features  # noqa: E402

INPUT = HERE / "data" / "pipeline_input"


def main():
    INPUT.mkdir(parents=True, exist_ok=True)
    complete_pixels(150, seed=10).to_csv(INPUT / "Train.csv", index=False)
    te = masked_like_test(60, seed=20)
    te.to_csv(INPUT / "Test.csv", index=False)
    pd.DataFrame({"ID": te["ID"], "TargetF1": 0, "TargetRAUC": 0}).to_csv(INPUT / "SampleSubmission.csv", index=False)

    te = pd.read_csv(INPUT / "Test.csv")  # reference built from the file, exactly as the test reads it
    for variant in ["submitted", "observed"]:
        build_features(te, RAW_COLS, water_frequency=variant).to_csv(
            HERE / "data" / f"features_reference_{variant}.csv", index=False
        )
    pipeline.main(INPUT, HERE / "data" / "submission_reference.csv")


if __name__ == "__main__":
    main()
