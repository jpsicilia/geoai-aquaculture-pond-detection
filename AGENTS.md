# AGENTS.md

Guidance for AI coding agents (Claude Code, Copilot, Cursor, Codex) working in this repository.

## What this project is
Pixel-level aquaculture pond detection from monthly Sentinel-1/2 time series (FAO/ITU GeoAI challenge on Zindi).
Training pixels have 12 complete months; each test pixel observes one window of 4-6 consecutive months, plus
optical-only gaps. Metric: 0.6 * F1 (threshold 0.5) + 0.4 * ROC-AUC. Status: the competition is over; the repository
backs a paper accepted at SBSR 2027 and keeps the submitted pipeline reproducible.

## Working principles
- Make the smallest change that solves the task. Match the surrounding style. Do not refactor, rename or reformat code you were not asked to touch.
- Do not invent facts. Label claims as Fact, Estimate, Inference or Hypothesis; verify against primary sources. If something cannot be verified, ask Pablo.
- Do not modify the environment (install, upgrade or remove packages) without asking.

## Environment and commands (exactly what CI runs)
- `make install` — `pip install -e ".[dev,figures]"`
- `make lint` / `make format`
- `make test` — full suite; `make test-one TEST=tests/test_x.py` while iterating
- Local only (need the challenge data in `data/raw/`): `make verify-submission`, `make missingness`, `make experiment`.
  `make figures` reads only `results/`.

## What fails CI
- ruff check and ruff format --check
- pytest

## Architecture
- `src/aquaponds/features.py` — 85 NaN-aware temporal features and the transferability ranking
- `src/aquaponds/pipeline.py` — the submitted pipeline (selection, LightGBM, augmentation, self-training)
- `src/aquaponds/masks.py` — test-like window masks and test missingness statistics
- `src/aquaponds/metrics.py` — challenge metric
- `scripts/experiments/controlled_experiment.py` + `configs/controlled_experiment.toml` — reimplementation of the paper's controlled experiment
- `scripts/data/`, `scripts/figures/` — missingness tables and figures
- New experiments: a config in `configs/`, a script in `scripts/experiments/`, an entry in `docs/EXPERIMENTS.md`, tables in `results/`.

## Scientific rules
- Hypothesis and adoption criterion written in docs/EXPERIMENTS.md BEFORE each run.
- Leak-free validation; never use test labels. Any use of unlabelled test features (the transferability ranking does) must be declared as transductive.
- New methods need a peer-reviewed reference; otherwise they go under `experimental/`.
- External weights and data only with a verified licence, and declared.

## Scientific invariants (project-specific)
- The submitted pipeline must keep producing the submitted file byte for byte (SHA-256 in the README and Makefile) with the environment in `requirements.txt`. Do not change `pipeline.py` or the default (`water_frequency="submitted"`) path of `build_features` unless the task explicitly asks for a scientific change.
- `-9999` is the no-observation code; it becomes NaN before any index is computed.
- The submitted water frequencies divide by 12 months (known issue, kept on purpose). The corrected version is `water_frequency="observed"`.
- Fixed 0.5 probability threshold for F1 (challenge rule).
- Paper values (`results/paper_values.csv`) and reimplementation values (`results/reimplementation_*`) are never merged or adjusted to match.
- Reference outputs in tests/data/ establish parity, not accuracy. Never regenerate them just to make a failing test pass: explain the difference and ask.
- Tests never depend on live services, downloads or the challenge data: CI uses synthetic pixels with numerical tolerance.

## Gotchas
- LightGBM results can differ slightly across machines and thread counts; byte-for-byte checks are local only.
- `pipeline.main()` reads the CSV files from the current folder by default (original behaviour); pass `--data-dir`.
- A full `make experiment` takes about 15-25 min per variant on a 16-core CPU.

## Data and security
- Never commit data/ (except data/README.md and data/splits/), outputs/, model weights or credentials.
- The challenge data is CC-BY-SA 4.0 and is not redistributed.

## Commits
- Conventional Commits (feat, fix, docs, test, refactor, ci, chore, style, build).
- Add a `Co-Authored-By:` trailer for the agent.

## Responsibility
- Pablo must be able to explain every line. After each task, summarise what changed and why, in plain language.
