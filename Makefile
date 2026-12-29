PYTHON ?= python

.PHONY: install lint format test test-one

install:
	$(PYTHON) -m pip install -e ".[dev,figures]"

lint:
	$(PYTHON) -m ruff check . && $(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff check --fix . && $(PYTHON) -m ruff format .

test:
	$(PYTHON) -m pytest -q

test-one:
	$(PYTHON) -m pytest -q $(TEST)

# The targets below need the challenge data in $(DATA_DIR) (see docs/DATASETS.md).
DATA_DIR ?= data/raw
SUBMISSION_SHA256 := 8d4e7c10ed2060b294023296d4a0f87e17b57381226d5b6cf47a6453dbd85df9

.PHONY: submission verify-submission

submission:
	$(PYTHON) -m aquaponds.pipeline --data-dir $(DATA_DIR) --out outputs/submission.csv

# Byte-for-byte check against the submitted file. Local only: it needs the real data and
# the exact environment of requirements.txt (LightGBM can differ slightly across machines).
verify-submission: submission
	echo "$(SUBMISSION_SHA256)  outputs/submission.csv" | sha256sum -c -
