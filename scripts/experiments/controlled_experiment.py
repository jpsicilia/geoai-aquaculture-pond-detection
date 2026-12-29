"""REIMPLEMENTATION of the controlled experiment of the SBSR 2027 paper (Section 2.4).

The original script used for the paper was lost. This file was rewritten from
the paper's description and the author's specification. It does not reproduce
the paper's values exactly: the mean over seeds 42-51 differs from them by up
to 0.010 (seed 42 alone: up to 0.008). Paper values and reimplementation values
are kept in separate files under results/.

Settings (seeds, folds, masks, augmented copies, window lengths, splits file and
decision rule) are read from configs/controlled_experiment.toml. Design:

- Train.csv only; stratified k-fold CV. Each seed sets the fold split, the
  validation masks, the augmentation masks and the LightGBM random_state.
  The folds are read from the versioned splits file (IDs only) if it exists.
- Each validation fold is scored on test-like masks (aquaponds.masks.mask_windows:
  one window of 4-6 consecutive observed months plus optical gaps at the test
  set's per-month rate) and on complete series.
- Metric: aquaponds.metrics.challenge_score (0.6 F1 at 0.5 + 0.4 ROC-AUC). The
  fold score is the mean over the masks; the seed score is the mean over folds.
- Feature sets: raw 144 bands; mean/min/max/std + 8 water descriptors;
  p25/p50/p75 + 8 water descriptors; all 85 features; top-18 by the
  transferability ranking, either computed once on full Train vs. Test, as in
  the competition pipeline (top18_global; it sees the validation labels), or
  inside each training fold vs. Test (top18_fold; no validation labels). Both
  use the unlabelled test features, so both are transductive.
- Augmentation: none; independent months (pipeline.mask_like_test at the test
  monthly missing rates); consecutive windows (mask_windows). With
  augmentation, each training fold is used once complete and N times masked.
- Adversarial AUC: LightGBM, stratified k-fold, on the 85 features; mean AUC
  over folds for train vs. test, train vs. window-masked train and
  window-masked train vs. test.
- Paired differences between configurations use the same seeds, folds and
  masks; the decision rule is in docs/EXPERIMENTS.md (R01).

--variant original uses the features as submitted (water frequencies divided
by 12); --variant fixed uses build_features(water_frequency="observed").

Usage:
    python scripts/experiments/controlled_experiment.py --variant original --out outputs/r01/original
"""

from __future__ import annotations

import argparse
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from aquaponds.features import build_features, rank_transferability
from aquaponds.masks import NODATA, mask_windows, missingness_rates
from aquaponds.metrics import challenge_score
from aquaponds.pipeline import LGBM_PARAMS, N_FEATURES, mask_like_test

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "controlled_experiment.toml"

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
AUGS = ["none", "independent_months", "consecutive_windows"]
WATER_FREQUENCY = {"original": "submitted", "fixed": "observed"}


def make_featurizer(variant: str, raw_cols: list[str]):
    def featurize(df: pd.DataFrame) -> pd.DataFrame:
        f = build_features(df, raw_cols, water_frequency=WATER_FREQUENCY[variant])
        raw = df[raw_cols].where(df[raw_cols] != NODATA, np.nan)
        return pd.concat([f, raw.set_axis(raw_cols, axis=1)], axis=1)

    return featurize


def feature_sets(all_cols: list[str], raw_cols: list[str], top18_global: list[str]) -> dict:
    def stats(suffixes):
        return [f"{i}_{s}" for i in INDICES for s in suffixes]

    sets = {
        "raw_144": raw_cols,
        "means_water": stats(["mean", "min", "max", "std"]) + WATER,
        "percentiles_water": stats(["p25", "p50", "p75"]) + WATER,
        "all_85": [c for c in all_cols if c not in raw_cols],
        "top18_global": top18_global,
    }
    assert len(sets["all_85"]) == 85, len(sets["all_85"])
    return sets


def load_folds(cfg: dict, tr: pd.DataFrame, y: np.ndarray) -> dict:
    """Return {seed: [(train_idx, val_idx), ...]} from the splits file, or create it."""
    path = ROOT / cfg["splits_file"]
    if not path.exists():
        rows = []
        for seed in cfg["seeds"]:
            skf = StratifiedKFold(cfg["n_folds"], shuffle=True, random_state=seed)
            rows += [(tr["ID"].iloc[i], seed, k) for k, (_, vi) in enumerate(skf.split(tr, y)) for i in vi]
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["ID", "seed", "fold"]).sort_values(["seed", "fold", "ID"]).to_csv(path, index=False)
        print(f"wrote {path}")
    splits = pd.read_csv(path)
    folds = {}
    for seed in cfg["seeds"]:
        s = splits[splits.seed == seed].set_index("ID")["fold"]
        if len(s) != len(tr) or not s.index.isin(tr["ID"]).all():
            raise ValueError(f"{path}: seed {seed} does not cover the {len(tr)} training IDs")
        fold_of = tr["ID"].map(s).to_numpy()
        folds[seed] = [(np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)) for k in range(cfg["n_folds"])]
    return folds


def adversarial_auc(a: pd.DataFrame, b: pd.DataFrame, seed: int, n_folds: int) -> float:
    X = pd.concat([a, b], ignore_index=True)
    dom = np.r_[np.zeros(len(a)), np.ones(len(b))]
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    aucs = []
    for ti, vi in skf.split(X, dom):
        m = LGBMClassifier(**LGBM_PARAMS, random_state=seed).fit(X.iloc[ti], dom[ti])
        aucs.append(roc_auc_score(dom[vi], m.predict_proba(X.iloc[vi])[:, 1]))
    return float(np.mean(aucs))


def mask_seed(seed: int, base: int) -> int:
    """RNG seed for a mask; seed 42 gives the values of the first single-seed run."""
    return (seed - 42) * 1_000_000 + base


def run_seed(seed, folds, cfg, tr, y, raw_cols, featurize, sets, F_te, eng, test_miss, cloud_rate):
    rows, sel_rows = [], []
    lengths = cfg["window_lengths"]
    for k, (ti, vi) in enumerate(folds):
        va = tr.iloc[vi]
        val_feats = {"complete": featurize(va)}
        for j in range(cfg["n_validation_masks"]):
            rng = np.random.default_rng(mask_seed(seed, 10_000 + 100 * k + j))
            val_feats[f"mask{j}"] = featurize(mask_windows(va, raw_cols, cloud_rate, rng, lengths))
        base = featurize(tr.iloc[ti])
        rank_fold = rank_transferability(base[eng], F_te[eng], y[ti])
        fold_sets = dict(sets, top18_fold=rank_fold["feature"].tolist()[:N_FEATURES])
        sel_rows.append((seed, k, ";".join(fold_sets["top18_fold"])))
        train_feats = {"none": [base]}
        rng = np.random.default_rng(seed * 1000 + k)
        train_feats["independent_months"] = [base] + [
            featurize(mask_like_test(tr.iloc[ti], raw_cols, test_miss, rng)) for _ in range(cfg["augmented_copies"])
        ]
        rng = np.random.default_rng(seed * 1000 + k)
        train_feats["consecutive_windows"] = [base] + [
            featurize(mask_windows(tr.iloc[ti], raw_cols, cloud_rate, rng, lengths))
            for _ in range(cfg["augmented_copies"])
        ]
        for aug, parts in train_feats.items():
            yy = np.concatenate([y[ti]] * len(parts))
            for fs, cols in fold_sets.items():
                X = pd.concat([p[cols] for p in parts])
                model = LGBMClassifier(**LGBM_PARAMS, random_state=seed).fit(X, yy)
                for vname, vf in val_feats.items():
                    s, f1, auc = challenge_score(y[vi], model.predict_proba(vf[cols])[:, 1])
                    rows.append(
                        dict(seed=seed, fold=k, augmentation=aug, feature_set=fs, val=vname, score=s, f1=f1, auc=auc)
                    )
    return rows, sel_rows


def adversarial_for_seed(seed, cfg, tr, y, raw_cols, featurize, F_tr, F_te, eng, cloud_rate, rank):
    rng = np.random.default_rng(mask_seed(seed, 20_000))
    F_trm = featurize(mask_windows(tr, raw_cols, cloud_rate, rng, cfg["window_lengths"]))
    n = cfg["n_folds"]
    adv = {
        "seed": seed,
        "train_vs_test": adversarial_auc(F_tr[eng], F_te[eng], seed, n),
        "train_vs_masked_train": adversarial_auc(F_tr[eng], F_trm[eng], seed, n),
        "masked_train_vs_test": adversarial_auc(F_trm[eng], F_te[eng], seed, n),
    }
    rank_m = rank_transferability(F_trm[eng], F_te[eng], y)

    def is_std(r):
        return r.feature.str.endswith("_std")

    def is_pct(r):
        return r.feature.str.contains(r"_p(?:25|50|75)$")

    adv["median_domain_auc_std_train_vs_test"] = rank[is_std(rank)].domain_auc.median()
    adv["median_domain_auc_std_masked_vs_test"] = rank_m[is_std(rank_m)].domain_auc.median()
    adv["median_domain_auc_pct_train_vs_test"] = rank[is_pct(rank)].domain_auc.median()
    adv["median_domain_auc_pct_masked_vs_test"] = rank_m[is_pct(rank_m)].domain_auc.median()
    return adv


def interval(d: np.ndarray, decision: dict):
    n = len(d)
    m = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else float("nan")
    half = decision["t_quantile"] * sd / np.sqrt(n) if n - 1 == decision["t_df"] else float("nan")
    lo, hi = m - half, m + half
    margin = decision["margin"]
    inside_margin = bool(lo >= -margin and hi <= margin)
    if lo > 0:
        verdict = "A better than B"
    elif hi < 0:
        verdict = "B better than A"
    elif inside_margin:
        verdict = "no practical difference"
    else:
        verdict = "unresolved"
    # The pre-registered rule did not say what to call an interval that excludes 0 and also lies
    # inside the margin; both facts are reported (see docs/EXPERIMENTS.md, R01 amendment).
    if inside_margin and verdict != "no practical difference":
        verdict += f" (inside {margin} margin)"
    return m, sd, lo, hi, int((d > 0).sum()), verdict, inside_margin


def paired_differences(seed_scores: pd.DataFrame, set_names: list[str], decision: dict) -> pd.DataFrame:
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
        m, sd, lo, hi, npos, verdict, inside = interval(d, decision)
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
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--variant", choices=["original", "fixed"], default="original")
    ap.add_argument("--seeds", type=int, nargs="+", help="subset of the configured seeds (for quick checks)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with open(args.config, "rb") as fh:
        cfg = tomllib.load(fh)
    seeds = args.seeds or cfg["seeds"]
    if not set(seeds) <= set(cfg["seeds"]):
        raise ValueError(f"seeds {seeds} are not all in {args.config}")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tr = pd.read_csv(args.data_dir / "Train.csv")
    te = pd.read_csv(args.data_dir / "Test.csv")
    y = tr["label"].to_numpy()
    raw_cols = [c for c in te.columns if c != "ID"]
    featurize = make_featurizer(args.variant, raw_cols)
    test_miss, cloud_rate = missingness_rates(te, raw_cols)
    folds = load_folds(cfg, tr, y)

    # Global transferability ranking on full Train vs Test (as in the submitted pipeline).
    F_tr, F_te = featurize(tr), featurize(te)
    eng = [c for c in F_tr.columns if c not in raw_cols]
    rank = rank_transferability(F_tr[eng], F_te[eng], y)
    rank.to_csv(args.out / "transferability_rank.csv", index=False)
    sets = feature_sets(list(F_tr.columns), raw_cols, rank["feature"].tolist()[:N_FEATURES])

    rows, sel_rows, adv_rows = [], [], []
    for seed in seeds:
        r, sel = run_seed(seed, folds[seed], cfg, tr, y, raw_cols, featurize, sets, F_te, eng, test_miss, cloud_rate)
        rows += r
        sel_rows += sel
        adv_rows.append(adversarial_for_seed(seed, cfg, tr, y, raw_cols, featurize, F_tr, F_te, eng, cloud_rate, rank))
        print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)

    per = pd.DataFrame(rows)
    per.to_csv(args.out / "scores_per_fold.csv", index=False)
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
    paired = paired_differences(seed_scores, set_names, cfg["decision"]) if len(seeds) > 1 else pd.DataFrame()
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
