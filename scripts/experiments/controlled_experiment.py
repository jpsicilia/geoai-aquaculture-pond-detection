"""REIMPLEMENTATION of the controlled experiment of the SBSR 2027 paper (Section 2.4).

The original script used for the paper was lost. This file was rewritten from
the paper's description and the author's specification. It does not reproduce
the paper's values exactly: the mean over seeds 42-51 differs from them by up
to 0.010 (seed 42 alone: up to 0.008). Paper values and reimplementation values
are kept in separate files under results/. Design:

- Train.csv only; stratified 5-fold CV. Seeds 42-51 by default: each seed sets
  the fold split, the validation masks, the augmentation masks and the
  LightGBM random_state. Seed 42 reproduces the first single-seed run.
- Each validation fold is scored on 3 test-like masks and on complete series.
  Test-like mask: keep one window of 4, 5 or 6 consecutive months (length drawn
  uniformly, start uniformly between January and the last start that does not
  wrap past December, i.e. January-September for length 4); every other month
  loses all 12 bands. Inside the window, the 10 Sentinel-2 bands of month m are
  removed with the per-month cloud-gap rate of Test.csv
  (P[S2 missing | S1 observed in month m]).
- Metric: 0.6 * F1 (threshold 0.5) + 0.4 * ROC-AUC. The fold score is the mean
  over the 3 masks; the seed score is the mean over the 5 folds.
- Feature sets: raw 144 bands; mean/min/max/std + 8 water descriptors;
  p25/p50/p75 + 8 water descriptors; all 85 features; top-18 by the
  transferability ranking, either computed once on full Train vs. Test, as in
  the competition pipeline (top18_global; it sees the validation labels), or
  inside each training fold vs. Test (top18_fold; no validation labels). Both
  use the unlabelled test features, so both are transductive.
- Augmentation: none; independent months (pipeline.mask_like_test at the test
  monthly missing rates); consecutive windows (the mask above). With
  augmentation, each training fold is used once complete and twice masked.
- Adversarial AUC: LightGBM, stratified 5-fold, on the 85 features; mean AUC
  over folds for train vs. test, train vs. window-masked train and
  window-masked train vs. test.
- Paired differences between configurations use the same seeds, folds and
  masks; the decision rule is in docs/EXPERIMENTS.md (R01).

--variant original uses src/features.py unchanged (water frequencies divided
by 12). --variant fixed divides them by the number of observed months.

Usage:
    python scripts/experiments/controlled_experiment.py --data-dir data/raw \
        --variant original --out outputs/r01/original [--seeds 42 43]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from features import _monthly_indices, build_features, rank_transferability  # noqa: E402
from pipeline import LGBM_PARAMS, N_FEATURES, mask_like_test  # noqa: E402

S1_BANDS = ["VH", "VV"]
S2_BANDS = ["blue", "green", "nir", "nira", "re1", "re2", "re3", "red", "swir1", "swir2"]
INDICES = ["NDWI", "MNDWI", "AWEI", "NDWIre", "NDVI", "NDRE", "CIRE", "turb", "VVmVH", "VV", "VH"]
WATER = [
    "freq_ndwi",
    "freq_mndwi",
    "freq_awei",
    "water_persist",
    "water_stability",
    "permwater_x_max",
    "algae_in_water",
    "cv_water",
]
N_MASKS = 3
N_FOLDS = 5
DEFAULT_SEEDS = list(range(42, 52))
AUGS = ["none", "independent_months", "consecutive_windows"]
T_975_DF9 = 2.262  # two-sided 95 % t quantile for 10 seeds (df = 9)


def score(y, p):
    f1 = f1_score(y, (p >= 0.5).astype(int))
    auc = roc_auc_score(y, p)
    return 0.6 * f1 + 0.4 * auc, f1, auc


def fix_water_frequencies(df: pd.DataFrame, raw_cols: list[str], feats: pd.DataFrame) -> pd.DataFrame:
    """Recompute the water-frequency features over the observed months only."""
    d = df.copy()
    d[raw_cols] = d[raw_cols].where(d[raw_cols] != -9999, np.nan)
    st = _monthly_indices(d)
    ndwi, mndwi, awei = st["NDWI"], st["MNDWI"], st["AWEI"]

    def frac(wet, observed):
        n = observed.sum(axis=1)
        return np.where(n > 0, (wet & observed).sum(axis=1) / np.maximum(n, 1), np.nan)

    on, om, oa = ~np.isnan(ndwi), ~np.isnan(mndwi), ~np.isnan(awei)
    out = feats.copy()
    out["freq_ndwi"] = frac(ndwi > 0, on)
    out["freq_mndwi"] = frac(mndwi > 0, om)
    out["freq_awei"] = frac(awei > 0, oa)
    out["water_persist"] = frac((ndwi > 0) & (mndwi > 0), on & om)
    out["permwater_x_max"] = out["freq_ndwi"] * out["NDWI_max"]
    out["algae_in_water"] = out["freq_ndwi"] * out["NDRE_mean"]
    return out


def make_featurizer(variant: str, raw_cols: list[str]):
    def featurize(df: pd.DataFrame) -> pd.DataFrame:
        f = build_features(df, raw_cols)
        if variant == "fixed":
            f = fix_water_frequencies(df, raw_cols, f)
        raw = df[raw_cols].where(df[raw_cols] != -9999, np.nan)
        return pd.concat([f, raw.set_axis(raw_cols, axis=1)], axis=1)

    return featurize


def mask_windows(df: pd.DataFrame, raw_cols: list[str], cloud_rate: dict, rng) -> pd.DataFrame:
    """Test-like mask: one window of 4-6 consecutive observed months + S2 cloud gaps."""
    d = df.copy()
    n = len(d)
    length = rng.choice([4, 5, 6], size=n)
    start = rng.integers(1, 14 - length)  # inclusive upper bound 13 - length: no wrap-around
    vals = d[raw_cols].to_numpy(dtype=float, copy=True)
    col_idx = {c: i for i, c in enumerate(raw_cols)}
    for m in range(1, 13):
        all_cols = [col_idx[f"{b}_{m:02d}"] for b in S1_BANDS + S2_BANDS]
        s2_cols = [col_idx[f"{b}_{m:02d}"] for b in S2_BANDS]
        outside = (m < start) | (m >= start + length)
        cloud = (~outside) & (rng.random(n) < cloud_rate[m])
        vals[np.ix_(outside, all_cols)] = -9999
        vals[np.ix_(cloud, s2_cols)] = -9999
    d[raw_cols] = vals
    return d


def test_missingness(te: pd.DataFrame, raw_cols: list[str]):
    """Monthly missing rate (as in the pipeline) and per-month S2 cloud-gap rate."""
    test_miss = {
        m: (te[[c for c in raw_cols if c.endswith(f"_{m:02d}")]] == -9999).values.mean() for m in range(1, 13)
    }
    cloud_rate = {}
    for m in range(1, 13):
        s1_obs = ~(te[[f"{b}_{m:02d}" for b in S1_BANDS]] == -9999).all(axis=1)
        s2_miss = (te[[f"{b}_{m:02d}" for b in S2_BANDS]] == -9999).all(axis=1)
        cloud_rate[m] = float((s2_miss & s1_obs).sum() / max(s1_obs.sum(), 1))
    return test_miss, cloud_rate


def feature_sets(all_cols: list[str], raw_cols: list[str], top18_global: list[str]) -> dict:
    stats = lambda suffixes: [f"{i}_{s}" for i in INDICES for s in suffixes]  # noqa: E731
    sets = {
        "raw_144": raw_cols,
        "means_water": stats(["mean", "min", "max", "std"]) + WATER,
        "percentiles_water": stats(["p25", "p50", "p75"]) + WATER,
        "all_85": [c for c in all_cols if c not in raw_cols],
        "top18_global": top18_global,
    }
    assert len(sets["all_85"]) == 85, len(sets["all_85"])
    return sets


def adversarial_auc(a: pd.DataFrame, b: pd.DataFrame, seed: int) -> float:
    X = pd.concat([a, b], ignore_index=True)
    dom = np.r_[np.zeros(len(a)), np.ones(len(b))]
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    aucs = []
    for ti, vi in skf.split(X, dom):
        m = LGBMClassifier(**LGBM_PARAMS, random_state=seed).fit(X.iloc[ti], dom[ti])
        aucs.append(roc_auc_score(dom[vi], m.predict_proba(X.iloc[vi])[:, 1]))
    return float(np.mean(aucs))


def mask_seed(seed: int, base: int) -> int:
    """RNG seed for a mask; seed 42 gives the values of the first single-seed run."""
    return (seed - 42) * 1_000_000 + base


def run_seed(seed, tr, te, y, raw_cols, featurize, sets, F_te, eng, test_miss, cloud_rate):
    rows, folds_rows, sel_rows = [], [], []
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    for k, (ti, vi) in enumerate(skf.split(tr, y)):
        folds_rows += [(tr["ID"].iloc[i], seed, k) for i in vi]
        va = tr.iloc[vi]
        val_feats = {"complete": featurize(va)}
        for j in range(N_MASKS):
            rng = np.random.default_rng(mask_seed(seed, 10_000 + 100 * k + j))
            val_feats[f"mask{j}"] = featurize(mask_windows(va, raw_cols, cloud_rate, rng))
        base = featurize(tr.iloc[ti])
        rank_fold = rank_transferability(base[eng], F_te[eng], y[ti])
        fold_sets = dict(sets, top18_fold=rank_fold["feature"].tolist()[:N_FEATURES])
        sel_rows.append((seed, k, ";".join(fold_sets["top18_fold"])))
        train_feats = {"none": [base]}
        rng = np.random.default_rng(seed * 1000 + k)
        train_feats["independent_months"] = [base] + [
            featurize(mask_like_test(tr.iloc[ti], raw_cols, test_miss, rng)) for _ in range(2)
        ]
        rng = np.random.default_rng(seed * 1000 + k)
        train_feats["consecutive_windows"] = [base] + [
            featurize(mask_windows(tr.iloc[ti], raw_cols, cloud_rate, rng)) for _ in range(2)
        ]
        for aug, parts in train_feats.items():
            yy = np.concatenate([y[ti]] * len(parts))
            for fs, cols in fold_sets.items():
                X = pd.concat([p[cols] for p in parts])
                model = LGBMClassifier(**LGBM_PARAMS, random_state=seed).fit(X, yy)
                for vname, vf in val_feats.items():
                    s, f1, auc = score(y[vi], model.predict_proba(vf[cols])[:, 1])
                    rows.append(
                        dict(seed=seed, fold=k, augmentation=aug, feature_set=fs, val=vname, score=s, f1=f1, auc=auc)
                    )
    return rows, folds_rows, sel_rows


def adversarial_for_seed(seed, tr, y, raw_cols, featurize, F_tr, F_te, eng, cloud_rate, rank):
    rng = np.random.default_rng(mask_seed(seed, 20_000))
    F_trm = featurize(mask_windows(tr, raw_cols, cloud_rate, rng))
    adv = {
        "seed": seed,
        "train_vs_test": adversarial_auc(F_tr[eng], F_te[eng], seed),
        "train_vs_masked_train": adversarial_auc(F_tr[eng], F_trm[eng], seed),
        "masked_train_vs_test": adversarial_auc(F_trm[eng], F_te[eng], seed),
    }
    rank_m = rank_transferability(F_trm[eng], F_te[eng], y)
    is_std = lambda r: r.feature.str.endswith("_std")  # noqa: E731
    is_pct = lambda r: r.feature.str.contains(r"_p(?:25|50|75)$")  # noqa: E731
    adv["median_domain_auc_std_train_vs_test"] = rank[is_std(rank)].domain_auc.median()
    adv["median_domain_auc_std_masked_vs_test"] = rank_m[is_std(rank_m)].domain_auc.median()
    adv["median_domain_auc_pct_train_vs_test"] = rank[is_pct(rank)].domain_auc.median()
    adv["median_domain_auc_pct_masked_vs_test"] = rank_m[is_pct(rank_m)].domain_auc.median()
    return adv


def interval(d: np.ndarray):
    n = len(d)
    m, sd = float(np.mean(d)), float(np.std(d, ddof=1)) if n > 1 else float("nan")
    half = T_975_DF9 * sd / np.sqrt(n) if n == 10 else float("nan")
    lo, hi = m - half, m + half
    inside_margin = bool(lo >= -0.005 and hi <= 0.005)
    if lo > 0:
        verdict = "A better than B"
    elif hi < 0:
        verdict = "B better than A"
    elif inside_margin:
        verdict = "no practical difference"
    else:
        verdict = "unresolved"
    # The pre-registered rule did not say what to call an interval that excludes 0 and also lies
    # inside +/-0.005; both facts are reported (see docs/EXPERIMENTS.md, R01 amendment).
    if inside_margin and verdict != "no practical difference":
        verdict += " (inside 0.005 margin)"
    return m, sd, lo, hi, int((d > 0).sum()), verdict, inside_margin


def paired_differences(seed_scores: pd.DataFrame, set_names: list[str]) -> pd.DataFrame:
    piv = seed_scores.pivot_table(index="seed", columns=["feature_set", "augmentation"], values="score")
    pairs = []
    for aug in AUGS:
        pairs += [
            ("percentiles_water", aug, "means_water", aug),
            ("top18_global", aug, "all_85", aug),
            ("top18_fold", aug, "all_85", aug),
            ("top18_fold", aug, "top18_global", aug),
        ]
    pairs += [(fs, "consecutive_windows", fs, "independent_months") for fs in set_names]
    means = piv.mean()
    best = means.idxmax()
    runner_up = means.drop(best).idxmax()
    pairs += [("all_85", "consecutive_windows", "means_water", "consecutive_windows"), (*best, *runner_up)]
    out = []
    for a_fs, a_aug, b_fs, b_aug in pairs:
        d = (piv[(a_fs, a_aug)] - piv[(b_fs, b_aug)]).to_numpy()
        m, sd, lo, hi, npos, verdict, inside = interval(d)
        out.append(
            dict(
                A=f"{a_fs}+{a_aug}",
                B=f"{b_fs}+{b_aug}",
                mean_diff=m,
                sd_diff=sd,
                ci95_low=lo,
                ci95_high=hi,
                seeds_A_higher=npos,
                n_seeds=len(d),
                inside_margin=inside,
                verdict=verdict,
            )
        )
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--variant", choices=["original", "fixed"], default="original")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tr = pd.read_csv(args.data_dir / "Train.csv")
    te = pd.read_csv(args.data_dir / "Test.csv")
    y = tr["label"].to_numpy()
    raw_cols = [c for c in te.columns if c != "ID"]
    featurize = make_featurizer(args.variant, raw_cols)
    test_miss, cloud_rate = test_missingness(te, raw_cols)

    # Global transferability ranking on full Train vs Test (as in the submitted pipeline).
    F_tr, F_te = featurize(tr), featurize(te)
    eng = [c for c in F_tr.columns if c not in raw_cols]
    rank = rank_transferability(F_tr[eng], F_te[eng], y)
    rank.to_csv(args.out / "transferability_rank.csv", index=False)
    sets = feature_sets(list(F_tr.columns), raw_cols, rank["feature"].tolist()[:N_FEATURES])

    rows, folds_rows, sel_rows, adv_rows = [], [], [], []
    for seed in args.seeds:
        r, f, sel = run_seed(seed, tr, te, y, raw_cols, featurize, sets, F_te, eng, test_miss, cloud_rate)
        rows += r
        folds_rows += f
        sel_rows += sel
        adv_rows.append(adversarial_for_seed(seed, tr, y, raw_cols, featurize, F_tr, F_te, eng, cloud_rate, rank))
        print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)

    per = pd.DataFrame(rows)
    per.to_csv(args.out / "scores_per_fold.csv", index=False)
    pd.DataFrame(folds_rows, columns=["ID", "seed", "fold"]).to_csv(args.out / "folds.csv", index=False)
    pd.DataFrame(sel_rows, columns=["seed", "fold", "top18_fold"]).to_csv(args.out / "top18_fold.csv", index=False)

    keys = ["seed", "feature_set", "augmentation"]
    masked = per[per.val.str.startswith("mask")].groupby(keys)[["score", "f1", "auc"]].mean()
    complete = per[per.val == "complete"].groupby(keys)["score"].mean().rename("score_complete")
    seed_scores = masked.join(complete).reset_index()
    seed_scores.to_csv(args.out / "seed_scores.csv", index=False)
    summary = (
        seed_scores.groupby(["feature_set", "augmentation"])
        .agg(
            score=("score", "mean"),
            score_sd_seeds=("score", "std"),
            f1=("f1", "mean"),
            auc=("auc", "mean"),
            score_complete=("score_complete", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(args.out / "summary.csv", index=False)
    set_names = list(sets) + ["top18_fold"]
    paired = paired_differences(seed_scores, set_names) if len(args.seeds) > 1 else pd.DataFrame()
    paired.to_csv(args.out / "paired_differences.csv", index=False)

    adv = pd.DataFrame(adv_rows)
    adv.to_csv(args.out / "adversarial.csv", index=False)

    pd.set_option("display.width", 220)
    print(summary.round(4).to_string(index=False))
    if len(paired):
        print(paired.round(4).to_string(index=False))
    print(adv.drop(columns="seed").agg(["mean", "std"]).T.round(4).to_string())
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
