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
