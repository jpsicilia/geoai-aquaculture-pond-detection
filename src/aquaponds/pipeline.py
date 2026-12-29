"""
pipeline.py — the pipeline submitted to the challenge, kept as submitted.

With the environment in requirements.txt it writes the submitted file byte for
byte (SHA-256 8d4e7c10ed2060b294023296d4a0f87e17b57381226d5b6cf47a6453dbd85df9;
check with `make verify-submission`). That file scored 0.9109 on the public
and 0.9092 on the private leaderboard.

Run:
    python -m aquaponds.pipeline --data-dir data/raw --out outputs/submission.csv
Without arguments it reads Train.csv, Test.csv and SampleSubmission.csv from the
current folder and writes submission.csv there (the original behaviour).

Pipeline:
    1. Build the 85 features (features.build_features). The water frequencies
       are kept as submitted, divided by 12 months (Known issues, README).
    2. Rank the features by transferability and keep the top 18. The ranking
       uses the unlabelled test features, so it is transductive. How N = 18 was
       chosen was not recorded.
    3. LightGBM, 3 seeds x 5 stratified folds. Each training fold is used once
       complete and twice with artificial gaps: each month is dropped
       independently, all 12 bands at once, at the test set's missing rate for
       that month. This is not the test design (one window of 4-6 consecutive
       observed months plus optical-only gaps; see masks.mask_windows).
    4. Confident self-training, 4 iterations: test pixels with probability
       >= 0.85 or <= 0.15 are added as pseudo-labels weighted by confidence and
       the ensemble is retrained. How the 0.85 threshold was chosen was not
       recorded. Public leaderboard before and after this step: 0.907 and 0.9109.
    5. Submission with the fixed 0.5 threshold required by the rules.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold

from aquaponds.features import build_features, rank_transferability

SEED = 42
N_FEATURES = 18
SEEDS = [42, 7, 2024]  # ensemble over 3 seeds x 5 folds
SELF_TRAINING = True  # False skips step 4

LGBM_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.03,
    max_depth=4,
    num_leaves=15,
    min_child_samples=30,
    subsample=0.7,
    colsample_bytree=0.7,
    class_weight="balanced",
    reg_alpha=2.0,
    reg_lambda=2.0,
    n_jobs=-1,
    verbose=-1,
)


def mask_like_test(df, raw_cols, test_miss, rng):
    """Drop months from a training copy, each month independently and with all
    12 bands at once, with probability equal to the test set's missing rate
    for that month. Independent months, not the consecutive windows of the
    test set (see masks.mask_windows)."""
    d = df.copy()
    for m in range(1, 13):
        cols = [c for c in raw_cols if c.endswith(f"_{m:02d}")]
        drop = rng.random(len(d)) < test_miss[m]
        d.loc[d.index[drop], cols] = -9999
    return d


def train_and_predict(tr, te, cols, raw_cols, y, test_miss, extra_X=None, extra_y=None, extra_w=None):
    """3-seed x 5-fold LightGBM with missing-data augmentation.
    Optionally appends pseudo-labelled test rows (self-training)."""
    X_test = build_features(te, raw_cols)[cols]
    pred = np.zeros(len(te))
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for seed in SEEDS:
        for fold, (ti, _) in enumerate(skf.split(tr, y)):
            rng = np.random.default_rng(seed * 1000 + fold)
            # clean fold + two test-like masked copies
            a = build_features(mask_like_test(tr.iloc[ti], raw_cols, test_miss, rng), raw_cols)[cols]
            b = build_features(mask_like_test(tr.iloc[ti], raw_cols, test_miss, rng), raw_cols)[cols]
            base = build_features(tr.iloc[ti], raw_cols)[cols]
            X = pd.concat([base, a, b])
            yy = np.concatenate([y[ti]] * 3)
            w = np.ones(len(yy))
            if extra_X is not None:
                X = pd.concat([X, extra_X])
                yy = np.concatenate([yy, extra_y])
                w = np.concatenate([w, extra_w])
            model = LGBMClassifier(**LGBM_PARAMS, random_state=seed).fit(X, yy, sample_weight=w)
            pred += model.predict_proba(X_test)[:, 1]
    return pred / (len(SEEDS) * 5)


def self_train(tr, te, cols, raw_cols, y, test_miss, base_pred, threshold=0.85, iters=4, weight_scale=0.5):
    """Confident self-training (pseudo-labelling): for `iters` iterations, add
    the test pixels with probability >= threshold or <= 1 - threshold as
    pseudo-labels, weighted by confidence, and retrain the whole ensemble."""
    X_test = build_features(te, raw_cols)[cols]
    p = base_pred.copy()
    for _ in range(iters):
        confident = np.where((p >= threshold) | (p <= 1 - threshold))[0]
        pseudo_y = (p[confident] >= 0.5).astype(int)
        pseudo_w = np.abs(p[confident] - 0.5) * 2 * weight_scale
        p = train_and_predict(tr, te, cols, raw_cols, y, test_miss, X_test.iloc[confident], pseudo_y, pseudo_w)
    return p


def main(data_dir=Path("."), out_path=Path("submission.csv")):
    data_dir = Path(data_dir)
    tr = pd.read_csv(data_dir / "Train.csv")
    te = pd.read_csv(data_dir / "Test.csv")
    ss = pd.read_csv(data_dir / "SampleSubmission.csv")
    y = tr["label"].values
    raw_cols = [c for c in te.columns if c != "ID"]

    # Monthly missing-data rate in the test set (drives the augmentation).
    test_miss = {m: (te[[c for c in raw_cols if c.endswith(f"_{m:02d}")]] == -9999).values.mean() for m in range(1, 13)}

    # 1-2. Features + transferability-ranked selection.
    X_tr = build_features(tr, raw_cols)
    X_te = build_features(te, raw_cols)
    rank = rank_transferability(X_tr, X_te, y)
    cols = rank["feature"].tolist()[:N_FEATURES]
    print(f"Selected {N_FEATURES} most transferable features:\n{cols}")

    # 3. Base model.
    pred = train_and_predict(tr, te, cols, raw_cols, y, test_miss)
    print(f"Base model — predicted pond rate: {(pred >= 0.5).mean():.1%}")

    # 4. Optional self-training.
    if SELF_TRAINING:
        pred = self_train(tr, te, cols, raw_cols, y, test_miss, pred)
        print(f"After self-training — pond rate: {(pred >= 0.5).mean():.1%}")

    # 5. Submission with the mandatory 0.5 threshold.
    out = pd.DataFrame({"ID": te["ID"], "TargetRAUC": pred, "TargetF1": (pred >= 0.5).astype(int)})
    sub = ss[["ID"]].merge(out, on="ID", how="left")[["ID", "TargetF1", "TargetRAUC"]]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(sub)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the submitted pipeline and write the submission CSV.")
    parser.add_argument("--data-dir", type=Path, default=Path("."), help="folder with the three challenge CSV files")
    parser.add_argument("--out", type=Path, default=Path("submission.csv"), help="path of the submission to write")
    args = parser.parse_args()
    main(args.data_dir, args.out)
