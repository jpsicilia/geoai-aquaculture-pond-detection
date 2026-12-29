"""Exploratory paired differences: engineered features vs. raw bands under window augmentation.

EXPLORATORY, defined after seeing the R01 results (docs/EXPERIMENTS.md, X01); not part of the
pre-registered comparisons. No model is trained: the script reads the per-seed scores already in
results/reimplementation_<variant>/seed_scores.csv and applies the same paired interval as
paired_differences.csv (controlled_experiment.interval, decision settings from the config).

    python scripts/experiments/exploratory_raw_vs_features.py
"""

import argparse
import sys
import tomllib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from controlled_experiment import interval  # noqa: E402

PAIRS = [("all_85", "raw_144"), ("means_water", "raw_144")]
AUG = "consecutive_windows"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "controlled_experiment.toml")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "exploratory_raw_vs_features.csv")
    args = ap.parse_args()
    decision = tomllib.loads(args.config.read_text())["decision"]
    rows = []
    for variant in ["original", "fixed"]:
        s = pd.read_csv(args.results / f"reimplementation_{variant}" / "seed_scores.csv")
        piv = s[s.augmentation == AUG].pivot(index="seed", columns="feature_set", values="score")
        for a, b in PAIRS:
            d = (piv[a] - piv[b]).to_numpy()
            m, sd, lo, hi, npos, verdict, inside = interval(d, decision)
            rows.append(
                dict(
                    variant=variant,
                    A=f"{a}+{AUG}",
                    B=f"{b}+{AUG}",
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
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
