"""Make the README figures from the tables in results/ (no challenge data needed).

python scripts/figures/make_figures.py --results results --out figures
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, TEXT_2, GRID, CONTEXT = "#191919", "#666666", "#e5e5e5", "#b3b3b3"
SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3 (dataviz reference palette)
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def test_observed_windows(results: Path, out: Path):
    w = pd.read_csv(results / "test_observed_windows.csv")
    by_month = pd.read_csv(results / "test_missingness_by_month.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.5]})

    grid = w.pivot(index="length", columns="start", values="n_pixels").reindex(columns=range(1, 10))
    ax1.imshow(grid.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=grid.max().max() * 1.6, aspect="auto")
    for i, length in enumerate(grid.index):
        for j, start in enumerate(grid.columns):
            v = grid.loc[length, start]
            ax1.text(j, i, "–" if np.isnan(v) else f"{int(v)}", ha="center", va="center", color=TEXT, fontsize=9)
    ax1.set_xticks(range(9), MONTHS[:9])
    ax1.set_yticks(range(len(grid.index)), [f"{n} months" for n in grid.index])
    ax1.set_xlabel("First observed month")
    ax1.set_title("Test pixels per observed window", loc="left", fontsize=10)
    ax1.grid(False)

    x = np.arange(12)
    all_b = by_month["all_bands_missing"].to_numpy() * 100
    opt = by_month["optical_only_missing"].to_numpy() * 100
    ax2.bar(x, all_b, width=0.7, color=SERIES[0], label="All 12 bands missing (outside the window)")
    ax2.bar(x, opt, width=0.7, bottom=all_b, color=SERIES[1], edgecolor="white", linewidth=1,
            label="Only the 10 Sentinel-2 bands missing")  # fmt: skip
    ax2.set_xticks(x, MONTHS)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Test pixels (%)")
    ax2.set_title("Missing months by calendar month", loc="left", fontsize=10)
    ax2.legend(frameon=False, loc="upper center", fontsize=9)
    ax2.grid(axis="x", visible=False)
    fig.suptitle(
        "Test set: each pixel observes one window of 4-6 consecutive months; training pixels are complete",
        x=0.01, y=1.06, ha="left", fontsize=11,
    )  # fmt: skip
    fig.savefig(out / "test_observed_windows.png")
    plt.close(fig)


def transferability_map(results: Path, out: Path):
    r = pd.read_csv(results / "reimplementation_original" / "transferability_rank.csv")
    top = r.head(18)
    rest = r.iloc[18:]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(rest.label_auc, rest.domain_auc, s=36, color=CONTEXT, edgecolor="white", linewidth=1,
               label="Other features (67)")  # fmt: skip
    ax.scatter(top.label_auc, top.domain_auc, s=48, color=SERIES[0], edgecolor="white", linewidth=1,
               label="Top 18 by score (submitted)")  # fmt: skip
    for name in ["VH_std", "NDVI_std", "water_stability", "permwater_x_max"]:
        row = r[r.feature == name].iloc[0]
        ax.annotate(name, (row.label_auc, row.domain_auc), xytext=(6, 4), textcoords="offset points",
                    fontsize=8.5, color=TEXT)  # fmt: skip
    ax.set_xlabel("Label AUC (ponds vs. other, training pixels)")
    ax.set_ylabel("Domain AUC (training vs. test pixels)")
    ax.axhline(0.5, color=TEXT_2, linewidth=0.8, linestyle=":")
    ax.set_title(
        "Transferability of the 85 features: score = label AUC − 2 (domain AUC − 0.5)\n"
        "Ranking as submitted (water frequencies divided by 12 months; see Known issues)",
        loc="left", fontsize=10,
    )  # fmt: skip
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.savefig(out / "transferability_map.png")
    plt.close(fig)


def controlled_experiment(results: Path, out: Path):
    s = pd.read_csv(results / "reimplementation_original" / "summary.csv")
    sets = ["raw_144", "means_water", "percentiles_water", "all_85", "top18_global", "top18_fold"]
    names = ["Raw 144\nbands", "Means\n+ water", "Percentiles\n+ water", "All 85", "Top-18\n(global)",
             "Top-18\n(per fold)"]  # fmt: skip
    augs = [("none", "No augmentation"), ("independent_months", "Independent months"),
            ("consecutive_windows", "Consecutive windows")]  # fmt: skip
    lo, hi = 0.90, 0.98
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k, (aug, label) in enumerate(augs):
        d = s[s.augmentation == aug].set_index("feature_set").loc[sets]
        x = np.arange(len(sets)) + (k - 1) * 0.22
        y = d.score.to_numpy()
        inside = y >= lo
        ax.errorbar(x[inside], y[inside], yerr=d.score_sd_seeds.to_numpy()[inside], fmt="o", ms=6, color=SERIES[k],
                    elinewidth=1.5, capsize=3, markeredgecolor="white", label=label)  # fmt: skip
        for xi, yi in zip(x[~inside], y[~inside]):
            ax.annotate(f"{yi:.3f} (off scale)", (xi, lo + 0.0005), xytext=(xi + 0.1, lo + 0.008), ha="left",
                        fontsize=8.5, color=TEXT, arrowprops=dict(arrowstyle="->", color=SERIES[k]))  # fmt: skip
    ax.set_xticks(np.arange(len(sets)), names)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("0.6 F1 + 0.4 ROC-AUC under test-like masks")
    ax.grid(axis="x", visible=False)
    ax.set_title(
        "Controlled experiment (reimplementation, features as submitted): mean ± s.d. over 10 seeds",
        loc="left", fontsize=10,
    )  # fmt: skip
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.32), fontsize=9)
    fig.savefig(out / "controlled_experiment.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    test_observed_windows(args.results, args.out)
    transferability_map(args.results, args.out)
    controlled_experiment(args.results, args.out)
    print(f"wrote 3 figures to {args.out}")


if __name__ == "__main__":
    main()
